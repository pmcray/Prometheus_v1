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
from typing import Any, Sequence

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
    structural_hint: str | None = None,
) -> str:
    """Build an error-classified diagnostic repair prompt for Lean 4 self-correction."""
    err_cls = classify_lean_error(error)
    ml_tag = " + Mathlib" if use_mathlib else " stdlib"
    hint = _REPAIR_HINTS.get(err_cls, "").format(lean_compat=lean_compat, ml_tag=ml_tag)
    if structural_hint and structural_hint.strip():
        hint = f"{hint}{structural_hint.strip()}\n"
    return REPAIR_USER_TEMPLATE.format(error=(error or "").strip()[:1200], hint=hint)


@dataclass(frozen=True)
class StructuralProofHints:
    """Concrete algebraic witnesses & structural tags for Lean 4 proof-plan guidance.

    Hints are strictly advisory prompt context: :func:`validate_prover_source`
    never weakens anti-cheat or statement-immutability validation.
    """

    n: int
    identity_elem: int | None = None
    inverse_map: dict[int, int] = field(default_factory=dict)
    comm_counterexample: tuple[int, int] | None = None
    assoc_counterexample: tuple[int, int, int] | None = None
    idemp_counterexample: int | None = None
    no_identity_witnesses: dict[int, tuple[int, str]] = field(default_factory=dict)
    no_inverse_elem: int | None = None
    f_involution_counterexample: int | None = None
    f_homomorphism_counterexample: tuple[int, int] | None = None
    f_bijective_collision: tuple[int, int] | None = None
    f_missing_image: int | None = None
    left_alt_counterexample: tuple[int, int] | None = None
    right_alt_counterexample: tuple[int, int] | None = None
    flexible_counterexample: tuple[int, int] | None = None
    medial_counterexample: tuple[int, int, int, int] | None = None
    cancellative_counterexample: tuple[str, int, int, int] | None = None
    f_anti_homo_counterexample: tuple[int, int] | None = None
    op_fixed_points: tuple[int, ...] = ()
    f_fixed_points: tuple[int, ...] = ()
    is_latin: bool = False
    source_kind: str = "table"


def extract_structural_hints_from_tables(
    op_table: Sequence[Sequence[int | None]],
    f_table: Sequence[int | None],
    *,
    source_kind: str = "table",
) -> StructuralProofHints:
    """Extract verifiable finite-algebra witnesses from complete or partial ``(op, f)`` tables.

    Works identically on complete Cayley tables (prover bake-off) and partial
    Markov-blanket reconstructions (closed-loop Formalizer, where unobserved
    cells are ``None``).
    """
    n = len(op_table)
    if n == 0:
        return StructuralProofHints(n=0, source_kind=source_kind)

    op_complete = all(
        len(op_table[a]) == n and all(op_table[a][b] is not None for b in range(n))
        for a in range(n)
    )
    f_complete = len(f_table) == n and all(f_table[a] is not None for a in range(n))

    op_fixed = tuple(a for a in range(n) if op_table[a][a] == a)
    f_fixed = tuple(a for a in range(n) if a < len(f_table) and f_table[a] == a)

    is_latin = False
    if op_complete:
        target = set(range(n))
        rows_ok = all(set(op_table[a]) == target for a in range(n))
        cols_ok = all({op_table[a][b] for a in range(n)} == target for b in range(n))
        is_latin = rows_ok and cols_ok

    # Identity & per-candidate refuters
    identity_elem: int | None = None
    no_id_witnesses: dict[int, tuple[int, str]] = {}
    possible_ids: list[int] = []
    for e in range(n):
        refuted = False
        all_id_obs = True
        for a in range(n):
            ea = op_table[e][a]
            ae = op_table[a][e]
            if ea is not None and ea != a:
                no_id_witnesses[e] = (a, "left")
                refuted = True
                break
            if ae is not None and ae != a:
                no_id_witnesses[e] = (a, "right")
                refuted = True
                break
            if ea is None or ae is None:
                all_id_obs = False
        if not refuted:
            possible_ids.append(e)
            if all_id_obs and identity_elem is None:
                identity_elem = e

    # Inverses (relative to confirmed identity_elem)
    inv_map: dict[int, int] = {}
    no_inv_elem: int | None = None
    if identity_elem is not None:
        e = identity_elem
        for a in range(n):
            all_checked = True
            found: int | None = None
            for b in range(n):
                ab = op_table[a][b]
                ba = op_table[b][a]
                if ab is None or ba is None:
                    all_checked = False
                    continue
                if ab == e and ba == e:
                    found = b
                    break
            if found is not None:
                inv_map[a] = found
            elif all_checked and no_inv_elem is None:
                no_inv_elem = a

    # Commutativity counterexample
    comm_ce: tuple[int, int] | None = None
    for a in range(n):
        for b in range(a + 1, n):
            ab, ba = op_table[a][b], op_table[b][a]
            if ab is not None and ba is not None and ab != ba:
                comm_ce = (a, b)
                break
        if comm_ce is not None:
            break

    # Associativity counterexample
    assoc_ce: tuple[int, int, int] | None = None
    for a in range(n):
        for b in range(n):
            ab = op_table[a][b]
            if ab is None:
                continue
            for c in range(n):
                bc = op_table[b][c]
                if bc is None:
                    continue
                lhs = op_table[ab][c]
                rhs = op_table[a][bc]
                if lhs is not None and rhs is not None and lhs != rhs:
                    assoc_ce = (a, b, c)
                    break
            if assoc_ce is not None:
                break
        if assoc_ce is not None:
            break

    # Idempotence counterexample
    idemp_ce: int | None = None
    for a in range(n):
        aa = op_table[a][a]
        if aa is not None and aa != a:
            idemp_ce = a
            break

    # Unary counterexamples
    finv_ce: int | None = None
    for a in range(min(n, len(f_table))):
        fa = f_table[a]
        if fa is not None and fa < len(f_table):
            ffa = f_table[fa]
            if ffa is not None and ffa != a:
                finv_ce = a
                break

    fhomo_ce: tuple[int, int] | None = None
    for a in range(min(n, len(f_table))):
        fa = f_table[a]
        if fa is None:
            continue
        for b in range(min(n, len(f_table))):
            fb = f_table[b]
            ab = op_table[a][b]
            if fb is None or ab is None or ab >= len(f_table):
                continue
            fab = f_table[ab]
            fafb = op_table[fa][fb]
            if fab is not None and fafb is not None and fab != fafb:
                fhomo_ce = (a, b)
                break
        if fhomo_ce is not None:
            break

    fbij_col: tuple[int, int] | None = None
    for a in range(min(n, len(f_table))):
        fa = f_table[a]
        if fa is None:
            continue
        for b in range(a + 1, min(n, len(f_table))):
            if f_table[b] is not None and f_table[b] == fa:
                fbij_col = (a, b)
                break
        if fbij_col is not None:
            break

    f_missing: int | None = None
    if f_complete:
        img = {int(v) for v in f_table if v is not None}
        for target_val in range(n):
            if target_val not in img:
                f_missing = target_val
                break

    # Tier-3 extra law counterexamples (work on both complete and partial tables)
    lalt_ce: tuple[int, int] | None = None
    for a in range(n):
        aa = op_table[a][a]
        if aa is None:
            continue
        for b in range(n):
            ab = op_table[a][b]
            if ab is None:
                continue
            lhs, rhs = op_table[aa][b], op_table[a][ab]
            if lhs is not None and rhs is not None and lhs != rhs:
                lalt_ce = (a, b)
                break
        if lalt_ce is not None:
            break

    ralt_ce: tuple[int, int] | None = None
    for a in range(n):
        for b in range(n):
            ab, bb = op_table[a][b], op_table[b][b]
            if ab is None or bb is None:
                continue
            lhs, rhs = op_table[ab][b], op_table[a][bb]
            if lhs is not None and rhs is not None and lhs != rhs:
                ralt_ce = (a, b)
                break
        if ralt_ce is not None:
            break

    flex_ce: tuple[int, int] | None = None
    for a in range(n):
        for b in range(n):
            ab, ba = op_table[a][b], op_table[b][a]
            if ab is None or ba is None:
                continue
            lhs, rhs = op_table[ab][a], op_table[a][ba]
            if lhs is not None and rhs is not None and lhs != rhs:
                flex_ce = (a, b)
                break
        if flex_ce is not None:
            break

    medial_ce: tuple[int, int, int, int] | None = None
    for a in range(n):
        for b in range(n):
            ab = op_table[a][b]
            if ab is None:
                continue
            for c in range(n):
                if c == b:
                    continue
                ac = op_table[a][c]
                if ac is None:
                    continue
                for d in range(n):
                    cd, bd = op_table[c][d], op_table[b][d]
                    if cd is None or bd is None:
                        continue
                    lhs, rhs = op_table[ab][cd], op_table[ac][bd]
                    if lhs is not None and rhs is not None and lhs != rhs:
                        medial_ce = (a, b, c, d)
                        break
                if medial_ce is not None:
                    break
            if medial_ce is not None:
                break
        if medial_ce is not None:
            break

    canc_ce: tuple[str, int, int, int] | None = None
    for a in range(n):
        for b in range(n):
            for c in range(b + 1, n):
                ab, ac = op_table[a][b], op_table[a][c]
                if ab is not None and ac is not None and ab == ac:
                    canc_ce = ("left", a, b, c)
                    break
                ba, ca = op_table[b][a], op_table[c][a]
                if ba is not None and ca is not None and ba == ca:
                    canc_ce = ("right", a, b, c)
                    break
            if canc_ce is not None:
                break
        if canc_ce is not None:
            break

    fanti_ce: tuple[int, int] | None = None
    for a in range(min(n, len(f_table))):
        fa = f_table[a]
        if fa is None:
            continue
        for b in range(min(n, len(f_table))):
            fb = f_table[b]
            ab = op_table[a][b]
            if fb is None or ab is None or ab >= len(f_table):
                continue
            fab = f_table[ab]
            fbfa = op_table[fb][fa]
            if fab is not None and fbfa is not None and fab != fbfa:
                fanti_ce = (a, b)
                break
        if fanti_ce is not None:
            break

    return StructuralProofHints(
        n=n,
        identity_elem=identity_elem,
        inverse_map=inv_map,
        comm_counterexample=comm_ce,
        assoc_counterexample=assoc_ce,
        idemp_counterexample=idemp_ce,
        no_identity_witnesses=no_id_witnesses if len(possible_ids) == 0 else {},
        no_inverse_elem=no_inv_elem,
        f_involution_counterexample=finv_ce,
        f_homomorphism_counterexample=fhomo_ce,
        f_bijective_collision=fbij_col,
        f_missing_image=f_missing,
        left_alt_counterexample=lalt_ce,
        right_alt_counterexample=ralt_ce,
        flexible_counterexample=flex_ce,
        medial_counterexample=medial_ce,
        cancellative_counterexample=canc_ce,
        f_anti_homo_counterexample=fanti_ce,
        op_fixed_points=op_fixed,
        f_fixed_points=f_fixed,
        is_latin=is_latin,
        source_kind=source_kind,
    )


def extract_structural_hints_from_world(world: HiddenLawWorld) -> StructuralProofHints:
    """Extract structural proof hints from the finite tables already exposed in *world*'s Lean template."""
    syms = world.symbols
    idx = {s: i for i, s in enumerate(syms)}
    op_dict, f_dict = world.true_tables()
    op_table = [[idx[op_dict[(a, b)]] for b in syms] for a in syms]
    f_table = [idx[f_dict[a]] for a in syms]
    return extract_structural_hints_from_tables(op_table, f_table, source_kind="table")


def _fin_lit(k: int) -> str:
    return f"⟨{k}, by decide⟩"


def render_structural_hint(
    hints: StructuralProofHints,
    *,
    theorem_name: str | None = None,
    lean_compat: str = "4.9",
) -> str:
    """Render concise Lean 4 proof-plan hints tailored to *theorem_name* (or whole-file)."""
    if hints.n <= 0:
        return ""

    tags: list[str] = [f"carrier Fin {hints.n}"]
    if hints.is_latin:
        tags.append("Latin square (cancellative)")
    if hints.identity_elem is not None:
        tags.append(f"identity e = {_fin_lit(hints.identity_elem)}")
    if hints.op_fixed_points:
        tags.append(f"op fixpoints={list(hints.op_fixed_points)}")
    if hints.f_fixed_points:
        tags.append(f"f fixpoints={list(hints.f_fixed_points)}")
    lines: list[str] = [
        f"Structural proof-plan hints ({hints.source_kind}, Lean {lean_compat}): " + "; ".join(tags) + "."
    ]

    def _add_for(name: str) -> None:
        if name == "has_identity" and hints.identity_elem is not None:
            e = _fin_lit(hints.identity_elem)
            lines.append(
                f"- has_identity witness: e = {e} (e.g. `refine ⟨{e}, ?_⟩; decide` or `by decide`)."
            )
        elif name == "has_inverses" and hints.identity_elem is not None and len(hints.inverse_map) == hints.n:
            e = _fin_lit(hints.identity_elem)
            pairs = ", ".join(f"{a}↦{hints.inverse_map[a]}" for a in sorted(hints.inverse_map))
            lines.append(
                f"- has_inverses witness: e = {e}, inverse map {{{pairs}}} "
                f"(use `by decide` or `refine ⟨{e}, by decide, ?_⟩`)."
            )
        elif name in ("not_commutative", "witness_not_commutative") and hints.comm_counterexample is not None:
            a, b = hints.comm_counterexample
            lines.append(
                f"- commutativity counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)} "
                f"(op a b ≠ op b a; instantiate via `intro h; have := h {_fin_lit(a)} {_fin_lit(b)}; revert this; decide`)."
            )
        elif name in ("not_associative", "witness_not_associative") and hints.assoc_counterexample is not None:
            a, b, c = hints.assoc_counterexample
            lines.append(
                f"- associativity counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)}, c = {_fin_lit(c)} "
                f"(instantiate via `intro h; have := h {_fin_lit(a)} {_fin_lit(b)} {_fin_lit(c)}; revert this; decide`)."
            )
        elif name in ("not_idempotent", "witness_not_idempotent") and hints.idemp_counterexample is not None:
            a = hints.idemp_counterexample
            lines.append(
                f"- idempotence counterexample: a = {_fin_lit(a)} (op a a ≠ a)."
            )
        elif name in ("not_has_identity", "witness_not_has_identity") and hints.no_identity_witnesses:
            summary = ", ".join(
                f"{e} refuted by a={a} ({side})"
                for e, (a, side) in sorted(hints.no_identity_witnesses.items())
            )
            lines.append(f"- no-identity refuters per candidate e: {summary} (`by decide`).")
        elif name in ("not_has_inverses", "witness_not_has_inverses", "witness_not_has_inverses_no_id"):
            if hints.no_inverse_elem is not None and hints.identity_elem is not None:
                lines.append(
                    f"- non-invertible element for e = {_fin_lit(hints.identity_elem)}: "
                    f"a = {_fin_lit(hints.no_inverse_elem)} has no two-sided inverse (`by decide`)."
                )
            elif hints.no_identity_witnesses:
                lines.append("- no two-sided identity exists, so `has_inverses` is refuted (`by decide`).")
        elif name in ("not_f_involution", "witness_not_f_involution") and hints.f_involution_counterexample is not None:
            a = hints.f_involution_counterexample
            lines.append(f"- f_involution counterexample: a = {_fin_lit(a)} (f (f a) ≠ a).")
        elif name in ("not_f_homomorphism", "witness_not_f_homomorphism") and hints.f_homomorphism_counterexample is not None:
            a, b = hints.f_homomorphism_counterexample
            lines.append(
                f"- f_homomorphism counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)} (f (op a b) ≠ op (f a) (f b))."
            )
        elif name in ("not_f_bijective", "witness_not_f_bijective"):
            if hints.f_bijective_collision is not None:
                a, b = hints.f_bijective_collision
                lines.append(
                    f"- f_bijective collision witness: a = {_fin_lit(a)}, b = {_fin_lit(b)} (a ≠ b ∧ f a = f b)."
                )
            elif hints.f_missing_image is not None:
                lines.append(
                    f"- f_bijective non-surjective witness: b = {_fin_lit(hints.f_missing_image)} has no preimage."
                )
        elif name in ("not_left_alternative", "witness_not_left_alternative") and hints.left_alt_counterexample is not None:
            a, b = hints.left_alt_counterexample
            lines.append(
                f"- left_alternative counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)} "
                f"(op (op a a) b ≠ op a (op a b); instantiate via `intro h; have := h {_fin_lit(a)} {_fin_lit(b)}; revert this; decide`)."
            )
        elif name in ("not_right_alternative", "witness_not_right_alternative") and hints.right_alt_counterexample is not None:
            a, b = hints.right_alt_counterexample
            lines.append(
                f"- right_alternative counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)} "
                f"(op (op a b) b ≠ op a (op b b); instantiate via `intro h; have := h {_fin_lit(a)} {_fin_lit(b)}; revert this; decide`)."
            )
        elif name in ("not_flexible", "witness_not_flexible") and hints.flexible_counterexample is not None:
            a, b = hints.flexible_counterexample
            lines.append(
                f"- flexible counterexample: a = {_fin_lit(a)}, b = {_fin_lit(b)} "
                f"(op (op a b) a ≠ op a (op b a))."
            )
        elif name in ("not_medial", "witness_not_medial") and hints.medial_counterexample is not None:
            a, b, c, d = hints.medial_counterexample
            lines.append(
                f"- medial counterexample: a={_fin_lit(a)}, b={_fin_lit(b)}, c={_fin_lit(c)}, d={_fin_lit(d)} "
                f"(op (op a b) (op c d) ≠ op (op a c) (op b d))."
            )
        elif name in ("not_cancellative", "witness_not_cancellative") and hints.cancellative_counterexample is not None:
            side, a, b, c = hints.cancellative_counterexample
            lines.append(
                f"- cancellative ({side}) collision witness: a={_fin_lit(a)}, b={_fin_lit(b)}, c={_fin_lit(c)} (b ≠ c)."
            )
        elif name in ("not_f_anti_homomorphism", "witness_not_f_anti_homomorphism") and hints.f_anti_homo_counterexample is not None:
            a, b = hints.f_anti_homo_counterexample
            lines.append(
                f"- f_anti_homomorphism counterexample: a={_fin_lit(a)}, b={_fin_lit(b)} (f (op a b) ≠ op (f b) (f a))."
            )
        elif name in (
            "commutative", "associative", "idempotent",
            "f_involution", "f_homomorphism", "f_injective", "f_surjective",
            "left_alternative", "right_alternative", "flexible",
            "medial", "cancellative", "f_anti_homomorphism",
        ):
            lines.append(
                f"- {name} holds over finite Fin {hints.n}: `by decide` closes the decidable goal directly without heavy simp loops."
            )

    if theorem_name is not None:
        _add_for(theorem_name)
    else:
        for thm in (
            "has_identity", "has_inverses", "not_commutative", "not_associative",
            "not_idempotent", "not_has_identity", "not_has_inverses",
            "not_f_involution", "not_f_homomorphism", "not_f_bijective",
            "not_left_alternative", "not_right_alternative", "not_flexible",
            "not_medial", "not_cancellative", "not_f_anti_homomorphism",
        ):
            _add_for(thm)
    return "\n".join(lines)


# Algebraic dependency map for advisory within-world proved-lemma handoff.
_LEMMA_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "has_inverses": ("has_identity",),
    "not_has_inverses": ("not_has_identity", "has_identity", "idempotent"),
    "f_surjective": ("f_injective", "f_involution"),
    "not_f_bijective": ("not_f_involution",),
    "left_alternative": ("associative",),
    "right_alternative": ("associative", "commutative", "left_alternative"),
    "flexible": ("associative", "commutative"),
    "cancellative": ("associative", "has_inverses"),
    "f_anti_homomorphism": ("commutative", "f_homomorphism"),
    "not_f_anti_homomorphism": ("commutative", "not_f_homomorphism"),
}


def render_proved_lemma_context(
    theorem_name: str,
    proved_sigs: dict[str, str],
    hints: StructuralProofHints | None = None,
) -> str:
    """Render advisory context listing already-proved theorems for the same world.

    Strictly prompt-only guidance: every per-theorem Lean file stays completely
    self-contained and passes the full statement-immutability validator.
    """
    deps = _LEMMA_DEPENDENCIES.get(theorem_name, ())
    matched = [(dep, proved_sigs[dep]) for dep in deps if dep in proved_sigs]
    if not matched:
        return ""
    lines = [
        f"Already-verified algebraic facts for this exact world (useful context for `{theorem_name}` — keep this file self-contained):"
    ]
    for _dep, sig in matched:
        lines.append(f"- `{sig}` (already proved in this world)")
    if theorem_name == "has_inverses" and "has_identity" in proved_sigs and hints is not None and hints.identity_elem is not None:
        lines.append(f"- Reuse verified identity `e = {_fin_lit(hints.identity_elem)}` when instantiating `∃ e`.")
    elif theorem_name == "not_has_inverses" and "not_has_identity" in proved_sigs:
        lines.append("- Because `not_has_identity` holds, no two-sided identity exists (`by decide` closes immediately).")
    elif theorem_name in ("left_alternative", "right_alternative", "flexible") and "associative" in proved_sigs:
        lines.append("- Because `associative` holds on this world, this weaker identity follows directly (`by decide`).")
    return "\n".join(lines)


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
    used_structural_hints: bool = False
    used_lemma_handoff: bool = False
    lemmas_handed_off: int = 0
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
    structural_hint: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages tailored to *prompt_style* (``'goedel_v2'`` or ``'standard'``)."""
    resolved = resolve_prompt_style(prompt_style, client)
    hint_block = f"\n\n{structural_hint.strip()}" if (structural_hint and structural_hint.strip()) else ""
    if resolved == "goedel_v2":
        return [
            {
                "role": "user",
                "content": GOEDEL_V2_USER_TEMPLATE.format(template=template.strip()) + hint_block,
            }
        ]
    return [
        {"role": "system", "content": PROVER_SYSTEM_PROMPT},
        {"role": "user", "content": template + hint_block},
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
    structural_hint: str | None = None,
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

            messages = build_prover_messages(
                template,
                prompt_style=prompt_style,
                client=client,
                structural_hint=structural_hint,
            )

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
                                structural_hint=structural_hint,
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
    use_structural_hints: bool = False,
    structural_hints: StructuralProofHints | None = None,
    use_lemma_handoff: bool = False,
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
    hints_obj: StructuralProofHints | None = (
        structural_hints
        if structural_hints is not None
        else (extract_structural_hints_from_world(world) if use_structural_hints else None)
    )
    hints_enabled = hints_obj is not None
    t0 = time.monotonic()

    if prove_mode == "whole_file":
        template = world_lean_source(
            world, include_proofs=False, lean_compat=lean_compat, use_mathlib=use_mathlib
        )
        thm_names = [
            sig.split()[1] for sig in _theorem_signatures(template) if len(sig.split()) >= 2
        ]
        whole_hint = (
            render_structural_hint(hints_obj, theorem_name=None, lean_compat=lean_compat)
            if hints_obj is not None
            else None
        )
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
            structural_hint=whole_hint,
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
            used_structural_hints=hints_enabled,
            prove_mode=prove_mode,
            prompt_style=resolved_style,
        )

    # Per-theorem mode: prove each law theorem independently, then assemble & verify the full file.
    thm_sources = world_lean_theorem_sources(
        world, include_proofs=False, lean_compat=lean_compat, use_mathlib=use_mathlib
    )
    proved_blocks: dict[str, str] = {}
    proved_sigs: dict[str, str] = {}
    per_status: dict[str, bool] = {}
    per_repairs: dict[str, int] = {}
    per_win_turn: dict[str, int] = {}
    extra_imports: list[str] = []
    extra_opens: list[str] = []
    total_attempts = 0
    total_repairs = 0
    lemmas_handed_off = 0
    max_win_attempt = 1
    first_err: str | None = None
    first_kind: str | None = None
    n_total = len(thm_sources)

    for thm_idx, (thm_name, thm_tpl) in enumerate(thm_sources, start=1):
        hint_parts: list[str] = []
        if hints_obj is not None:
            rendered_h = render_structural_hint(hints_obj, theorem_name=thm_name, lean_compat=lean_compat)
            if rendered_h:
                hint_parts.append(rendered_h)
        if use_lemma_handoff and proved_sigs:
            lemma_ctx = render_proved_lemma_context(thm_name, proved_sigs, hints_obj)
            if lemma_ctx:
                hint_parts.append(lemma_ctx)
                lemmas_handed_off += 1
        thm_hint = "\n\n".join(hint_parts) if hint_parts else None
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
            structural_hint=thm_hint,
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
                for sig in _theorem_signatures(verified_src):
                    toks = sig.split()
                    if len(toks) >= 2 and toks[1] == thm_name:
                        proved_sigs[thm_name] = sig
                        break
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
                used_structural_hints=hints_enabled,
                used_lemma_handoff=bool(use_lemma_handoff),
                lemmas_handed_off=lemmas_handed_off,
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
                used_structural_hints=hints_enabled,
                used_lemma_handoff=bool(use_lemma_handoff),
                lemmas_handed_off=lemmas_handed_off,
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
            used_structural_hints=hints_enabled,
            used_lemma_handoff=bool(use_lemma_handoff),
            lemmas_handed_off=lemmas_handed_off,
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
        used_structural_hints=hints_enabled,
        used_lemma_handoff=bool(use_lemma_handoff),
        lemmas_handed_off=lemmas_handed_off,
        prove_mode=prove_mode,
        prompt_style=resolved_style,
    )
