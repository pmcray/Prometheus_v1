"""Lean 4 prover evaluation harness (Goedel-Prover-V2-8B, Lean 4.9 + Mathlib & pass@k).

Given a Hidden-Law Lab world whose ground-truth statements are emitted with
``sorry`` placeholders, asks a prover model (e.g. Goedel-Prover-V2-8B or the
cortex candidate) to supply tactic proofs, checks that:
  1. No cheating or metaprogramming primitives appear anywhere outside comments
     (``sorry``, ``admit``, ``axiom``, ``unsafe``, ``implemented_by``,
     ``extern``, ``native_decide``, ``set_option``, ``macro``, ``elab``,
     ``syntax``, ``attribute``, ``opaque``, ``partial``, ``noncomputable``).
  2. Imports (when present) are strictly restricted to safe math libraries
     (``Mathlib``, ``Aesop``, ``Std``, ``Init``) — never ``Lean``/``Lake`` or
     arbitrary modules.
  3. Every world definition / instance (``abbrev``, ``def``, ``private def``,
     ``instance``) matches the target template verbatim.
  4. Every required ``theorem`` header matches the target statement verbatim
     (normalized across multi-line whitespace so valid line wraps pass while
     any weakened, altered, or omitted statement is rejected).
  5. Lean 4 compiles the completed source cleanly.

Supports:
  - ``prompt_style="goedel_v2"`` (official Goedel-Prover-V2 proof-plan + code
    template) and ``"standard"`` (auto-selected from ``client.model_id``).
  - ``prove_mode="per_theorem"`` (proves each law theorem individually and
    assembles + re-verifies the full world certificate) and ``"whole_file"``.
  - ``repair_rounds`` (multi-turn Lean 4 compiler-error self-correction).
  - ``use_mathlib=True`` (Lean 4.9 + Mathlib v4.9.0 via cached ``LEAN_PATH``).
"""

from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..lab.lean_layer import (
    assemble_world_proof_file,
    extract_theorem_blocks,
    verify_lean_source,
    world_lean_source,
    world_lean_theorem_sources,
)
from ..lab.world import HiddenLawWorld
from .client import ModelClient, ModelClientError

# Soundness-bypassing and metaprogramming primitives banned outside comments.
_CHEAT_PATTERN = re.compile(
    r"\b(?:"
    r"sorry|admit|axiom|unsafe|implemented_by|extern|native_decide|"
    r"set_option|macro|macro_rules|elab|elab_rules|syntax|declare_syntax_cat|"
    r"attribute|opaque|partial|noncomputable|run_cmd|deriving|"
    r"Classical\.choice|Classical\.choose|Classical\.em|"
    r"local\s+macro|local\s+elab|local\s+syntax|local\s+notation|notation|"
    r"infix|infixl|infixr|prefix|postfix"
    r")\b"
)
_HASH_META_PATTERN = re.compile(r"(?:^|\s)(#(?:eval|check_failure|print|reduce))\b")

_ALLOWED_IMPORT_PREFIXES: tuple[str, ...] = (
    "Mathlib",
    "Aesop",
    "Std",
    "Init",
    "Batteries",
)

PROVER_SYSTEM_PROMPT = """\
You are a Lean 4 theorem prover. You will be given a self-contained Lean 4 file
defining a finite algebraic structure (carrier `Fin N`, binary `op`, unary `f`)
and theorems whose proofs are replaced by `sorry`.

Replace every `sorry` with a valid Lean 4 proof (without using `sorry`, `admit`,
`axiom`, `unsafe`, `set_option`, or `native_decide`), keeping every `abbrev`,
`def`, and `theorem` statement identical. Reply ONLY with the complete Lean 4 file.
"""

GOEDEL_V2_USER_TEMPLATE = """\
Complete the following Lean 4 code:
```lean4
{template}
```
Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies. The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof. Keep every existing `abbrev`, `def`, and `theorem` statement verbatim and do not use `sorry`, `admit`, `axiom`, `unsafe`, `set_option`, or `native_decide`."""

REPAIR_USER_TEMPLATE = """\
The previous proof attempt failed with the following Lean 4 compiler error:
```error
{error}
```
{hint}Please analyze the error, diagnose the issue, and provide the complete, revised Lean 4 code inside a single ```lean4 ... ``` block. Keep every `abbrev`, `def`, and `theorem` statement identical and do not use `sorry`, `admit`, `axiom`, `unsafe`, `set_option`, or `native_decide`."""

_REPAIR_HINTS: dict[str, str] = {
    "tactic_timeout": (
        "Diagnostic hint (tactic_timeout): avoid slow recursive `simp [*]` or `omega` loops on `Fin N`. "
        "For finite algebraic tables, prefer `decide`, explicit witnesses `⟨⟨k, by decide⟩, ...⟩`, "
        "or `intro`/`fin_cases` with `decide`.\n"
    ),
    "type_mismatch": (
        "Diagnostic hint (type_mismatch): check `Fin N` coercions (`⟨k, by decide⟩` vs `Nat`) "
        "and ensure existential witnesses match the exact goal shape.\n"
    ),
    "unknown_identifier": (
        "Diagnostic hint (unknown_identifier): ensure all tactics and lemma names exist in the "
        "active Lean {lean_compat}{ml_tag} environment (do not import `Lean` or `Lake`).\n"
    ),
    "unsolved_goals": (
        "Diagnostic hint (unsolved_goals): close all remaining subgoals explicitly (e.g. `by decide`, "
        "or `constructor <;> decide` for conjunctions, or explicit witnesses for `∃`).\n"
    ),
    "syntax_error": (
        "Diagnostic hint (syntax_error): verify balanced parentheses/brackets/chevrons `⟨...⟩` "
        "and ensure the complete Lean 4 file is inside a single ```lean4 ... ``` block.\n"
    ),
    "lean_compile_error": "",
}


def classify_lean_error(error: str) -> str:
    """Classify Lean 4 compiler stderr into a diagnostic repair category."""
    low = (error or "").lower()
    if any(k in low for k in ("deterministic timeout", "maximum recursion depth", "heartbeat", "timed out")):
        return "tactic_timeout"
    if any(k in low for k in ("type mismatch", "application type mismatch", "has type", "expected type")):
        return "type_mismatch"
    if any(k in low for k in ("unknown identifier", "unknown constant", "unknown tactic", "unknown namespace")):
        return "unknown_identifier"
    if any(k in low for k in ("unsolved goals", "tactic 'decide' failed", "goals accomplished")):
        return "unsolved_goals"
    if any(k in low for k in ("expected token", "unexpected token", "unexpected end of input", "expected '")):
        return "syntax_error"
    return "lean_compile_error"


def build_repair_message(
    error: str,
    *,
    lean_compat: str = "4.9",
    use_mathlib: bool = False,
) -> str:
    """Build an error-classified diagnostic repair prompt for Lean 4 self-correction."""
    err_cls = classify_lean_error(error)
    ml_tag = " + Mathlib" if use_mathlib else " stdlib"
    hint = _REPAIR_HINTS.get(err_cls, "").format(lean_compat=lean_compat, ml_tag=ml_tag)
    return REPAIR_USER_TEMPLATE.format(error=(error or "").strip()[:1200], hint=hint)


@dataclass
class ProverResult:
    seed: int
    family: str
    proved: bool
    latency_s: float = 0.0
    error: str | None = None
    attempts: int = 1
    winning_attempt: int | None = None
    error_kind: str | None = None
    lean_error_class: str | None = None
    lean_compat: str = "4.34"
    theorems_proved: int = 0
    theorems_total: int = 0
    per_theorem_status: dict[str, bool] = field(default_factory=dict)
    per_theorem_repairs: dict[str, int] = field(default_factory=dict)
    per_theorem_winning_turn: dict[str, int] = field(default_factory=dict)
    repairs_used: int = 0
    used_mathlib: bool = False
    prove_mode: str = "whole_file"
    prompt_style: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_prompt_style(prompt_style: str, client: Any | None = None) -> str:
    """Resolve ``'auto'`` to ``'goedel_v2'`` for Goedel-Prover models, else ``'standard'``."""
    style = (prompt_style or "auto").strip().lower()
    if style in ("standard", "goedel_v2"):
        return style
    if style != "auto":
        raise ValueError(f"unsupported prompt_style {prompt_style!r}; expected 'auto', 'standard', or 'goedel_v2'")
    model_id = str(getattr(client, "model_id", "") or "").lower()
    if "goedel" in model_id:
        return "goedel_v2"
    return "standard"


def build_prover_messages(
    template: str,
    *,
    prompt_style: str = "auto",
    client: Any | None = None,
) -> list[dict[str, str]]:
    """Build chat messages tailored to *prompt_style* (``'goedel_v2'`` or ``'standard'``)."""
    resolved = resolve_prompt_style(prompt_style, client)
    if resolved == "goedel_v2":
        return [
            {
                "role": "user",
                "content": GOEDEL_V2_USER_TEMPLATE.format(template=template.strip()),
            }
        ]
    return [
        {"role": "system", "content": PROVER_SYSTEM_PROMPT},
        {"role": "user", "content": template},
    ]


def _strip_lean_comments(source: str) -> str:
    """Strip Lean 4 line comments (``-- ...``) and nested block comments (``/- ... -/``).

    Preserves string literals so comment tokens inside strings do not confuse
    scanning, and replaces comment spans with whitespace so token boundaries
    cannot merge across stripped comments.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_lean_fences(raw: str) -> str:
    # Remove completed <think>...</think> reasoning blocks.
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Handle truncated unclosed <think> if a final lean fence still follows
    if "<think>" in text and "```" in text:
        text = text[text.find("```"):].strip()
    # Extract fenced Lean blocks; prefer the last block containing `theorem ` if present.
    fenced = re.findall(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    if fenced:
        with_thm = [blk.strip() for blk in fenced if "theorem " in blk]
        if with_thm:
            return with_thm[-1]
        return fenced[-1].strip()
    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(inner).strip()
    return text


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _theorem_signatures(source: str) -> list[str]:
    """Extract normalized ``theorem <name> : <prop>`` signatures (supports multi-line headers)."""
    clean = _strip_lean_comments(source)
    sigs: list[str] = []
    lines = clean.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith(("theorem ", "private theorem ", "protected theorem ")):
            buf = [s]
            while ":=" not in buf[-1] and i + 1 < len(lines):
                i += 1
                buf.append(lines[i].strip())
            joined = " ".join(buf)
            if ":=" in joined:
                sigs.append(_normalize_ws(joined.split(":=", 1)[0]))
        i += 1
    return sigs


def _definition_lines(source: str) -> list[str]:
    """Extract normalized world definition/instance lines so the prover cannot alter op/f/instances."""
    clean = _strip_lean_comments(source)
    prefixes = (
        "abbrev ",
        "def ",
        "private def ",
        "protected def ",
        "private instance ",
        "instance ",
        "local instance ",
        "scoped instance ",
        "noncomputable ",
        "partial ",
        "opaque ",
    )
    out: list[str] = []
    for line in clean.splitlines():
        s = line.strip()
        if s.startswith(prefixes):
            out.append(_normalize_ws(s))
    return out


def _extract_imports(source: str) -> list[str]:
    clean = _strip_lean_comments(source)
    imports: list[str] = []
    for line in clean.splitlines():
        s = line.strip()
        if s.startswith("import "):
            for mod in s[len("import "):].split():
                imports.append(mod.strip())
    return imports


def _is_allowed_import(module_name: str) -> bool:
    for pref in _ALLOWED_IMPORT_PREFIXES:
        if module_name == pref or module_name.startswith(pref + "."):
            return True
    return False


def validate_prover_source(target_template: str, candidate_source: str) -> str | None:
    """Return an error reason if *candidate_source* cheats or alters definitions/statements."""
    if not candidate_source or not candidate_source.strip():
        return "empty prover output"

    no_comments = _strip_lean_comments(candidate_source)
    m = _CHEAT_PATTERN.search(no_comments)
    if m:
        return f"forbidden proof primitive: {m.group(0)!r}"
    mh = _HASH_META_PATTERN.search(no_comments)
    if mh:
        return f"forbidden proof primitive: {mh.group(1)!r}"

    # Check imports against the strict math-library allowlist
    for mod in _extract_imports(candidate_source):
        if not _is_allowed_import(mod):
            return f"forbidden import: {mod!r}"

    if _definition_lines(candidate_source) != _definition_lines(target_template):
        return "world definitions (N/op/f) altered"

    expected = _theorem_signatures(target_template)
    actual = _theorem_signatures(candidate_source)
    if actual != expected:
        return (
            f"theorem statements altered (expected {len(expected)}, got {len(actual)})"
        )
    return None


def _classify_validation_error(reason: str) -> str:
    if "forbidden proof primitive" in reason or "forbidden import" in reason:
        return "cheat_rejected"
    return "statement_altered"


def _extract_import_and_open_lines(source: str) -> tuple[list[str], list[str]]:
    clean = _strip_lean_comments(source)
    imports: list[str] = []
    opens: list[str] = []
    for line in clean.splitlines():
        s = line.strip()
        if s.startswith("import "):
            imports.append(s)
        elif s.startswith("open "):
            opens.append(s)
    return imports, opens


def _attempt_prove_template(
    template: str,
    client: ModelClient,
    *,
    prompt_style: str,
    attempts: int,
    sample_temperature: float,
    repair_rounds: int,
    lean_timeout: int,
    project_dir: str | Any | None,
    use_lake_env: bool | None,
    max_tokens_override: int | None = None,
) -> tuple[bool, str | None, int, int | None, str | None, str | None, int, int | None]:
    """Run pass@k + optional compiler-feedback repair rounds for one Lean template.

    Returns ``(proved, verified_source, attempts_used, winning_attempt, last_error, last_kind, repairs_used, winning_turn)``.
    ``winning_turn`` is ``0`` on first-shot success, ``1`` after 1st repair round, etc.
    """
    n_attempts = max(1, int(attempts))
    n_repairs = max(0, int(repair_rounds))
    orig_temp = getattr(client, "temperature", 0.0)
    last_error: str | None = None
    last_kind: str | None = None
    total_repairs = 0

    try:
        for attempt in range(1, n_attempts + 1):
            if attempt > 1 and hasattr(client, "temperature"):
                client.temperature = sample_temperature

            messages = build_prover_messages(template, prompt_style=prompt_style, client=client)

            for r_idx in range(n_repairs + 1):
                if r_idx > 0:
                    total_repairs += 1
                try:
                    if max_tokens_override is not None and isinstance(client, ModelClient):
                        raw = client.chat(messages, max_tokens=max_tokens_override)
                    else:
                        raw = client.chat(messages)
                except ModelClientError as exc:
                    last_error = str(exc)
                    last_kind = "client_error"
                    break

                candidate = _strip_lean_fences(raw)
                reason = validate_prover_source(template, candidate)
                if reason is not None:
                    last_error = reason
                    last_kind = _classify_validation_error(reason)
                    # Never enter repair loop on cheat attempts; burn the attempt cleanly.
                    break

                ok, err = verify_lean_source(
                    candidate,
                    timeout=lean_timeout,
                    project_dir=project_dir,
                    use_lake_env=use_lake_env,
                )
                if ok:
                    return (True, candidate, attempt, attempt, None, None, total_repairs, r_idx)

                last_error = err.strip()[:500]
                last_kind = "lean_compile_error"
                if r_idx < n_repairs:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": build_repair_message(
                                err,
                                lean_compat="4.9" if project_dir is not None else "4.34",
                                use_mathlib=bool(use_lake_env),
                            ),
                        },
                    ]
    finally:
        if hasattr(client, "temperature"):
            client.temperature = orig_temp

    return (False, None, n_attempts, None, last_error, last_kind, total_repairs, None)


def run_prover_episode(
    world: HiddenLawWorld,
    client: ModelClient,
    *,
    lean_timeout: int = 60,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
    project_dir: str | Any | None = None,
    attempts: int = 1,
    sample_temperature: float = 0.6,
    prove_mode: str = "whole_file",
    prompt_style: str = "auto",
    repair_rounds: int = 0,
    per_theorem_max_tokens: int | None = None,
    on_theorem: Any = None,
) -> ProverResult:
    """Run one Lean proof-generation episode against *client* and verify with Lean.

    Supports:
      - ``pass@k`` via *attempts* (attempt 1 uses ``client.temperature``,
        typically ``0.0``; subsequent attempts sample at *sample_temperature*).
      - ``repair_rounds`` multi-turn Lean compiler-error self-correction.
      - ``prove_mode="whole_file"`` (default) or ``"per_theorem"`` (recommended
        for Goedel-Prover-V2-8B).
      - ``use_mathlib=True`` (Lean 4.9 + Mathlib).
      - ``per_theorem_max_tokens`` cap per single theorem (T4-friendly).
      - ``on_theorem(thm_idx, n_total, thm_name, ok, repairs_used, err_kind)``
        live progress callback in ``per_theorem`` mode.
    """
    if prove_mode not in ("whole_file", "per_theorem"):
        raise ValueError(f"unsupported prove_mode {prove_mode!r}; expected 'whole_file' or 'per_theorem'")

    resolved_style = resolve_prompt_style(prompt_style, client)
    use_lake_env = True if use_mathlib else None
    t0 = time.monotonic()

    if prove_mode == "whole_file":
        template = world_lean_source(
            world, include_proofs=False, lean_compat=lean_compat, use_mathlib=use_mathlib
        )
        thm_names = [
            sig.split()[1] for sig in _theorem_signatures(template) if len(sig.split()) >= 2
        ]
        ok, _src, used_att, win_att, last_err, last_kind, repairs, win_turn = _attempt_prove_template(
            template,
            client,
            prompt_style=resolved_style,
            attempts=attempts,
            sample_temperature=sample_temperature,
            repair_rounds=repair_rounds,
            lean_timeout=lean_timeout,
            project_dir=project_dir,
            use_lake_env=use_lake_env,
        )
        return ProverResult(
            seed=world.seed,
            family=world.family,
            proved=ok,
            latency_s=time.monotonic() - t0,
            error=None if ok else last_err,
            attempts=used_att,
            winning_attempt=win_att,
            error_kind=None if ok else last_kind,
            lean_error_class=None if ok else (classify_lean_error(last_err or "") if last_kind == "lean_compile_error" else None),
            lean_compat=lean_compat,
            theorems_proved=len(thm_names) if ok else 0,
            theorems_total=len(thm_names),
            per_theorem_status={name: ok for name in thm_names},
            per_theorem_repairs={name: repairs for name in thm_names} if ok else {},
            per_theorem_winning_turn={name: win_turn for name in thm_names} if (ok and win_turn is not None) else {},
            repairs_used=repairs,
            used_mathlib=use_mathlib,
            prove_mode=prove_mode,
            prompt_style=resolved_style,
        )

    # Per-theorem mode: prove each law theorem independently, then assemble & verify the full file.
    thm_sources = world_lean_theorem_sources(
        world, include_proofs=False, lean_compat=lean_compat, use_mathlib=use_mathlib
    )
    proved_blocks: dict[str, str] = {}
    per_status: dict[str, bool] = {}
    per_repairs: dict[str, int] = {}
    per_win_turn: dict[str, int] = {}
    extra_imports: list[str] = []
    extra_opens: list[str] = []
    total_attempts = 0
    total_repairs = 0
    max_win_attempt = 1
    first_err: str | None = None
    first_kind: str | None = None
    n_total = len(thm_sources)

    for thm_idx, (thm_name, thm_tpl) in enumerate(thm_sources, start=1):
        ok, verified_src, used_att, win_att, err, kind, repairs, win_turn = _attempt_prove_template(
            thm_tpl,
            client,
            prompt_style=resolved_style,
            attempts=attempts,
            sample_temperature=sample_temperature,
            repair_rounds=repair_rounds,
            lean_timeout=lean_timeout,
            project_dir=project_dir,
            use_lake_env=use_lake_env,
            max_tokens_override=per_theorem_max_tokens,
        )
        total_attempts += used_att
        total_repairs += repairs
        per_repairs[thm_name] = repairs
        thm_ok = False
        thm_err_kind = kind
        if ok and verified_src is not None:
            blocks = extract_theorem_blocks(verified_src)
            if thm_name in blocks:
                proved_blocks[thm_name] = blocks[thm_name]
                per_status[thm_name] = True
                thm_ok = True
                thm_err_kind = None
                if win_turn is not None:
                    per_win_turn[thm_name] = win_turn
                if win_att is not None:
                    max_win_attempt = max(max_win_attempt, win_att)
                imps, ops = _extract_import_and_open_lines(verified_src)
                extra_imports.extend(imps)
                extra_opens.extend(ops)
            else:
                per_status[thm_name] = False
                thm_err_kind = "statement_altered"
                if first_err is None:
                    first_err = f"failed to extract theorem block {thm_name!r}"
                    first_kind = "statement_altered"
        else:
            per_status[thm_name] = False
            if first_err is None:
                first_err = f"{thm_name}: {err}"
                first_kind = kind
        if on_theorem is not None:
            on_theorem(thm_idx, n_total, thm_name, thm_ok, repairs, thm_err_kind)
        if (
            not thm_ok
            and kind == "client_error"
            and err
            and (
                "error code: 400" in err.lower()
                or "badrequesterror" in err.lower()
                or "maximum context length" in err.lower()
            )
        ):
            # Fatal client configuration error (e.g. max_tokens > max_model_len):
            # abort remaining theorems for this world rather than repeating doomed 400s.
            break

    n_proved = sum(1 for v in per_status.values() if v)
    if n_proved == n_total and n_total > 0:
        assembled = assemble_world_proof_file(
            world,
            proved_blocks,
            lean_compat=lean_compat,
            use_mathlib=use_mathlib,
            extra_imports=extra_imports,
            extra_opens=extra_opens,
        )
        whole_template = world_lean_source(
            world, include_proofs=False, lean_compat=lean_compat, use_mathlib=use_mathlib
        )
        val_err = validate_prover_source(whole_template, assembled)
        if val_err is not None:
            return ProverResult(
                seed=world.seed,
                family=world.family,
                proved=False,
                latency_s=time.monotonic() - t0,
                error=f"assembled validation failed: {val_err}",
                attempts=total_attempts,
                winning_attempt=None,
                error_kind=_classify_validation_error(val_err),
                lean_compat=lean_compat,
                theorems_proved=n_proved,
                theorems_total=n_total,
                per_theorem_status=per_status,
                per_theorem_repairs=per_repairs,
                per_theorem_winning_turn=per_win_turn,
                repairs_used=total_repairs,
                used_mathlib=use_mathlib,
                prove_mode=prove_mode,
                prompt_style=resolved_style,
            )
        ok_all, err_all = verify_lean_source(
            assembled,
            timeout=lean_timeout,
            project_dir=project_dir,
            use_lake_env=use_lake_env,
        )
        if ok_all:
            return ProverResult(
                seed=world.seed,
                family=world.family,
                proved=True,
                latency_s=time.monotonic() - t0,
                error=None,
                attempts=total_attempts,
                winning_attempt=max_win_attempt,
                error_kind=None,
                lean_compat=lean_compat,
                theorems_proved=n_proved,
                theorems_total=n_total,
                per_theorem_status=per_status,
                per_theorem_repairs=per_repairs,
                per_theorem_winning_turn=per_win_turn,
                repairs_used=total_repairs,
                used_mathlib=use_mathlib,
                prove_mode=prove_mode,
                prompt_style=resolved_style,
            )
        return ProverResult(
            seed=world.seed,
            family=world.family,
            proved=False,
            latency_s=time.monotonic() - t0,
            error=f"assembled lean verify failed: {err_all.strip()[:450]}",
            attempts=total_attempts,
            winning_attempt=None,
            error_kind="lean_compile_error",
            lean_compat=lean_compat,
            theorems_proved=n_proved,
            theorems_total=n_total,
            per_theorem_status=per_status,
            per_theorem_repairs=per_repairs,
            per_theorem_winning_turn=per_win_turn,
            repairs_used=total_repairs,
            used_mathlib=use_mathlib,
            prove_mode=prove_mode,
            prompt_style=resolved_style,
        )

    return ProverResult(
        seed=world.seed,
        family=world.family,
        proved=False,
        latency_s=time.monotonic() - t0,
        error=first_err,
        attempts=total_attempts,
        winning_attempt=None,
        error_kind=first_kind,
        lean_error_class=classify_lean_error(first_err or "") if first_kind == "lean_compile_error" else None,
        lean_compat=lean_compat,
        theorems_proved=n_proved,
        theorems_total=n_total,
        per_theorem_status=per_status,
        per_theorem_repairs=per_repairs,
        per_theorem_winning_turn=per_win_turn,
        repairs_used=total_repairs,
        used_mathlib=use_mathlib,
        prove_mode=prove_mode,
        prompt_style=resolved_style,
    )
