"""Prometheus ARC-AGI cognitive solver & pure autoregressive baseline.

Combines:
1. Immutable Markov blanket (:class:`RestrictedArcTask`)
2. Hofstadter colour-invariant structural analogy recall (:class:`ArcAnalogyMemory`)
3. Good's MDL compositional program induction + Friston Bayesian posterior over hypotheses
4. Ashby sandboxed Python synthesis fallback (3-stage AST + smoke + 100% training exactness)
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Sequence

from ..core.ashby import _is_security_rejection
from ..core.harness_loader import MAX_ARTIFACT_BYTES, run_harness_tool
from ..governor.policy import Policy
from ..governor.rules import _scan_python
from ..harness.client import ModelClient, ModelClientError
from ..runtime.sandbox import ALLOWED_MODULES, _screen_ast
from .blanket import (
    ArcPair,
    Grid,
    RestrictedArcTask,
    grid_to_list,
    normalize_grid,
)
from .dsl import (
    UNARY_PRIMITIVES,
    ArcProgram,
    ArcProgramEvaluation,
    infer_color_remap,
    infer_outline_color,
    infer_recolor_by_size,
    score_program_mdl,
)
from .dsl_ops import INDUCTIVE_LEARNERS, PARAMETERIZED_OPS
from .memory import ArcAnalogyMemory, extract_arc_structural_signature

_INDUCTIVE_LEARNER_MAP = dict(INDUCTIVE_LEARNERS)

# Shape-changing primitive groups for Friston structural-invariant gating
_GROW_ONLY_OPS = frozenset(
    {"scale_2x", "scale_3x", "tile_2x2", "tile_2x1", "tile_1x2", "tile_mirror_h", "tile_mirror_v", "tile_mirror_2x2", "kronecker_self"}
)
_SHRINK_ONLY_OPS = frozenset(
    {
        "crop_nonzero",
        "crop_nonbg",
        "crop_interior_box",
        "largest_object_crop",
        "smallest_object_crop",
        "extract_unique_color_obj",
        "extract_unique_shape_obj",
        "extract_most_colorful_obj",
        "extract_rarest_color_crop",
        "extract_dominant_fg_crop",
    }
)
_D4_SYMMETRY_OPS: tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
)

# High-utility first & second primitives for beam-guided composition search
_COMPOSE_FIRST_OPS: tuple[str, ...] = (
    "crop_nonzero",
    "crop_nonbg",
    "crop_interior_box",
    "largest_object_crop",
    "smallest_object_crop",
    "extract_unique_color_obj",
    "extract_unique_shape_obj",
    "extract_most_colorful_obj",
    "extract_rarest_color_crop",
    "extract_dominant_fg_crop",
    "gravity_down",
    "gravity_up",
    "gravity_left",
    "gravity_right",
    "flip_h",
    "flip_v",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "anti_transpose",
    "hollow_objects",
    "fill_enclosed_same_color",
    "mirror_complete_h",
    "mirror_complete_v",
    "mirror_complete_4way",
    "denoise_isolated",
    "keep_largest_object",
    "keep_smallest_object",
    "keep_unique_shape_objects",
    "remove_border_objects",
    "connect_aligned_hv",
)

_COMPOSE_SECOND_OPS: tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
    "tile_2x2",
    "tile_mirror_h",
    "tile_mirror_v",
    "tile_mirror_2x2",
    "scale_2x",
    "scale_3x",
    "kronecker_self",
    "crop_nonzero",
    "crop_nonbg",
    "hollow_objects",
    "fill_enclosed_same_color",
    "gravity_down",
    "gravity_up",
    "gravity_left",
    "gravity_right",
    "mirror_complete_h",
    "mirror_complete_v",
    "mirror_complete_4way",
    "color_invert_fg_bg",
)


def format_grid_compact(grid: Grid) -> str:
    """Compact digit-row grid representation (~3x fewer tokens than JSON lists)."""
    return "\n".join("".join(str(v) for v in row) for row in grid)


def extract_arc_python_source(reply: Any) -> str | None:
    """Extract Python code from a dict, markdown ```python fence, JSON blob, or raw reply."""
    if isinstance(reply, dict):
        src = reply.get("python_source")
        return src if isinstance(src, str) and src.strip() else None
    if not isinstance(reply, str) or not reply.strip():
        return None
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    if not text:
        return None
    # Prefer fenced ```python ... ``` or ``` ... ``` blocks (take the last one)
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fences:
        cand = fences[-1].strip()
        if cand:
            return cand
    # Fallback: model replied with JSON {"python_source": "..."}
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict) and isinstance(obj.get("python_source"), str):
                cand = obj["python_source"].strip()
                if cand:
                    return cand
        except json.JSONDecodeError:
            pass
    # Fallback: raw Python snippet containing transform/solve/return_value
    if any(tok in text for tok in ("def transform(", "def solve(", "return_value")):
        return text
    return None


def normalize_arc_python_source(source: str) -> str:
    """Auto-bind ``return_value = transform(inputs['grid'])`` when a top-level function is defined.

    Always runs *before* 3-stage Governor/Sandbox validation so security checks cover the
    exact final script executed in the sandbox.
    """
    src = source.strip()
    if not src:
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src

    assigns_return = False
    func_names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            func_names.append(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "return_value":
                    assigns_return = True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "return_value":
                assigns_return = True

    if assigns_return:
        return src
    for preferred in ("transform", "solve"):
        if preferred in func_names:
            return f"{src}\n\nreturn_value = {preferred}(inputs['grid'])\n"
    return src


def _format_pair_diff(pairs: Sequence[ArcPair], prog: ArcProgram) -> str:
    """Produce concise exact-diff feedback on the first failing training pair."""
    for idx, pair in enumerate(pairs, start=1):
        try:
            pred = prog.apply(pair.input)
        except Exception as exc:
            return f"Pair {idx} raised runtime error: {exc}"
        if pred == pair.output:
            continue
        ph, pw = len(pred), (len(pred[0]) if pred else 0)
        eh, ew = len(pair.output), len(pair.output[0])
        if (ph, pw) != (eh, ew):
            return (
                f"Pair {idx} shape mismatch: predicted {ph}x{pw}, expected {eh}x{ew}."
            )
        diffs: list[str] = []
        total_diff = 0
        for r in range(eh):
            for c in range(ew):
                if pred[r][c] != pair.output[r][c]:
                    total_diff += 1
                    if len(diffs) < 10:
                        diffs.append(f"({r},{c}): got {pred[r][c]}, exp {pair.output[r][c]}")
        detail = f"Pair {idx} had {total_diff}/{eh * ew} wrong cells; first diffs: {', '.join(diffs)}."
        if eh <= 12 and ew <= 12:
            detail += f"\nPredicted grid:\n{format_grid_compact(pred)}"
        return detail
    return "All training pairs matched."


def validate_arc_python_program(
    source: str,
    *,
    sample_grid: Grid,
    policy: Policy | None = None,
) -> tuple[bool, list[str]]:
    """3-stage validation (Governor AST + Sandbox AST + live sandbox execution on sample grid)."""
    if not isinstance(source, str) or not source.strip():
        return (False, ["ARC python program must be non-empty"])
    eff_policy = policy or Policy(run_id="arc-validate", audit_seeds=[0], model_pins={})
    raw_bytes = source.encode("utf-8")
    max_bytes = min(MAX_ARTIFACT_BYTES, eff_policy.max_file_bytes)
    if len(raw_bytes) > max_bytes:
        return (False, [f"program exceeds {max_bytes} bytes"])

    gov_errs = _scan_python("harness/tools/arc_solver.py", source, eff_policy)
    if gov_errs:
        return (False, gov_errs)
    ast_err = _screen_ast(source, ALLOWED_MODULES)
    if ast_err:
        return (False, [f"sandbox AST rejected: {ast_err}"])

    res = run_harness_tool(source, {"grid": grid_to_list(sample_grid)})
    if res.error:
        return (False, [f"sandbox smoke test error: {res.error}"])
    try:
        normalize_grid(res.return_value)
    except Exception as exc:
        return (False, [f"sandbox output invalid grid: {exc}"])
    return (True, [])


@dataclass(frozen=True)
class ArcSolveResult:
    task_id: str
    predictions: tuple[Grid, ...]
    program_label: str
    program_ops: tuple[str, ...]
    train_exact: bool
    train_pixel_accuracy: float
    total_mdl_bits: float
    posterior_confidence: float
    entropy_bits: float
    candidates_evaluated: int
    used_analogy_hit: bool
    used_llm_synthesis: bool
    llm_attempts: int = 0
    llm_repaired: bool = False
    sandbox_errors: int = 0
    predictions_top2: tuple[tuple[Grid, ...], ...] = ()
    llm_valid_programs: int = 0
    llm_client_errors: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "program_label": self.program_label,
            "program_ops": list(self.program_ops),
            "train_exact": self.train_exact,
            "train_pixel_accuracy": round(self.train_pixel_accuracy, 4),
            "total_mdl_bits": round(self.total_mdl_bits, 3),
            "posterior_confidence": round(self.posterior_confidence, 4),
            "entropy_bits": round(self.entropy_bits, 4),
            "candidates_evaluated": self.candidates_evaluated,
            "used_analogy_hit": self.used_analogy_hit,
            "used_llm_synthesis": self.used_llm_synthesis,
            "llm_attempts": self.llm_attempts,
            "llm_valid_programs": self.llm_valid_programs,
            "llm_client_errors": self.llm_client_errors,
            "llm_repaired": self.llm_repaired,
            "sandbox_errors": self.sandbox_errors,
        }


def _posterior_from_evals(evals: Sequence[ArcProgramEvaluation]) -> tuple[float, float]:
    """Friston Bayesian posterior confidence & Shannon entropy from MDL scores: ``P(h) ∝ 2^{-MDL(h)}``."""
    if not evals:
        return (0.0, 0.0)
    min_mdl = min(e.total_mdl_bits for e in evals)
    weights = [2.0 ** max(-60.0, min_mdl - e.total_mdl_bits) for e in evals]
    z = sum(weights)
    if z <= 0.0:
        return (0.0, 0.0)
    probs = [w / z for w in weights]
    top_p = max(probs)
    ent = -sum(p * math.log2(p) for p in probs if p > 1e-12)
    return (round(top_p, 4), round(ent, 4))


class ArcCognitiveSolver:
    """5-pillar Prometheus solver for ARC-AGI operating strictly across ``RestrictedArcTask``."""

    def __init__(
        self,
        *,
        memory: ArcAnalogyMemory | None = None,
        client: ModelClient | None = None,
        max_compose_depth: int = 2,
        beam_width: int = 10,
        analogy_top_k: int = 8,
        analogy_min_similarity: float = 0.65,
        enable_llm_synthesis: bool = True,
        llm_repair_retries: int = 1,
        llm_candidates: int = 1,
        llm_temperature: float = 0.0,
        llm_max_context_tokens: int = 4096,
        llm_max_tokens: int = 1024,
        llm_enable_thinking: bool | None = None,
        policy: Policy | None = None,
    ) -> None:
        self.memory = memory if memory is not None else ArcAnalogyMemory()
        self.client = client
        self.max_compose_depth = max(1, int(max_compose_depth))
        self.beam_width = max(4, int(beam_width))
        self.analogy_top_k = max(1, int(analogy_top_k))
        self.analogy_min_similarity = float(analogy_min_similarity)
        self.enable_llm_synthesis = bool(enable_llm_synthesis)
        self.llm_repair_retries = max(0, int(llm_repair_retries))
        self.llm_candidates = max(1, int(llm_candidates))
        self.llm_temperature = max(0.0, float(llm_temperature))
        self.llm_max_context_tokens = max(1024, int(llm_max_context_tokens))
        self.llm_max_tokens = max(256, int(llm_max_tokens))
        self.llm_enable_thinking = llm_enable_thinking
        self.policy = policy

    def _instantiate_skeleton(
        self, ops: tuple[str, ...], pairs: Sequence[ArcPair]
    ) -> ArcProgram | None:
        """Instantiate a recalled program skeleton (fitting any inductive parameters on *pairs*)."""
        cur_pairs = list(pairs)
        params: dict[str, Any] = {}
        bits = 0.0
        for idx, op_name in enumerate(ops):
            if op_name in UNARY_PRIMITIVES:
                fn, b = UNARY_PRIMITIVES[op_name]
                bits += b
                if idx < len(ops) - 1:
                    try:
                        cur_pairs = [ArcPair(input=fn(p.input), output=p.output) for p in cur_pairs]
                    except Exception:
                        return None
            elif op_name == "color_remap":
                cmap = infer_color_remap(cur_pairs)
                if cmap is None:
                    return None
                params["color_map"] = cmap
                bits += 4.5 + 2.5 * sum(1 for k, v in cmap.items() if k != v)
                if idx < len(ops) - 1:
                    from .dsl import apply_color_remap

                    cur_pairs = [
                        ArcPair(input=apply_color_remap(p.input, cmap), output=p.output) for p in cur_pairs
                    ]
            elif op_name == "outline_nonzero":
                col = infer_outline_color(cur_pairs)
                if col is None:
                    return None
                params["outline_color"] = col
                bits += 6.5
            elif op_name == "recolor_by_size":
                cols = infer_recolor_by_size(cur_pairs)
                if cols is None:
                    return None
                params["large_color"], params["small_color"] = cols
                bits += 8.0
            elif op_name in _INDUCTIVE_LEARNER_MAP:
                fitted = _INDUCTIVE_LEARNER_MAP[op_name](cur_pairs)
                if not fitted:
                    return None
                sub_p, sub_b = fitted[0]
                params[op_name] = sub_p
                bits += sub_b
                if idx < len(ops) - 1:
                    fn_p = PARAMETERIZED_OPS[op_name]
                    try:
                        cur_pairs = [ArcPair(input=fn_p(p.input, sub_p), output=p.output) for p in cur_pairs]
                    except Exception:
                        return None
            else:
                return None
        return ArcProgram(ops=ops, params=params, mdl_bits=bits)

    def _build_compact_llm_prompt(
        self,
        task: RestrictedArcTask,
        best_eval: ArcProgramEvaluation | None,
        *,
        max_prompt_chars: int,
    ) -> str:
        """Build a token-efficient compact ARC prompt within *max_prompt_chars*."""
        same_shape = all(
            len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0])
            for p in task.train
        )
        in_colors = sorted({v for p in task.train for row in p.input for v in row})
        out_colors = sorted({v for p in task.train for row in p.output for v in row})
        header_lines = [
            f"Task {task.task_id}: {len(task.train)} training pairs.",
            (
                f"Structure: same_shape={same_shape}, same_palette={in_colors == out_colors}, "
                f"in_colors={in_colors}, out_colors={out_colors}."
            ),
        ]
        if best_eval is not None:
            header_lines.append(
                f"Best DSL baseline: {best_eval.program.label()} "
                f"(exact={best_eval.exact_matches}/{best_eval.total_pairs}, "
                f"pixel_acc={best_eval.pixel_accuracy:.3f})."
            )
        header = "\n".join(header_lines) + "\n\n"
        blocks: list[str] = []
        used = len(header)
        for idx, p in enumerate(task.train, start=1):
            ih, iw = len(p.input), len(p.input[0])
            oh, ow = len(p.output), len(p.output[0])
            blk = (
                f"Pair {idx} ({ih}x{iw} -> {oh}x{ow}):\n"
                f"IN:\n{format_grid_compact(p.input)}\n"
                f"OUT:\n{format_grid_compact(p.output)}\n\n"
            )
            if used + len(blk) > max_prompt_chars and blocks:
                blocks.append(f"[{len(task.train) - len(blocks)} additional pair(s) omitted for context limit]\n")
                break
            blocks.append(blk)
            used += len(blk)
        return header + "".join(blocks) + "Write `def transform(grid):` solving ALL pairs."

    def _synthesize_with_llm(
        self,
        task: RestrictedArcTask,
        best_eval: ArcProgramEvaluation | None,
    ) -> tuple[ArcProgramEvaluation | None, int, int, bool, int, int]:
        """Ashby sandboxed Python grid-program synthesis when built-in DSL has residual error.

        Returns ``(best_eval, attempts, valid_programs, repaired, client_errors, sandbox_errors)``.
        """
        if self.client is None or not self.enable_llm_synthesis:
            return (None, 0, 0, False, 0, 0)

        use_chat_text = callable(getattr(self.client, "chat", None))
        if use_chat_text:
            sys_msg = (
                "You are an ARC-AGI program synthesizer operating inside a strict Python sandbox.\n"
                "Write a pure-Python function `def transform(grid):` that takes a 2D list of ints (0..9) "
                "and returns the transformed 2D list of ints.\n"
                "Reply with a single ```python code block containing `def transform(grid):`.\n"
                "Rules: pure Python stdlib only (optional: math, collections, itertools, copy). "
                "DO NOT import numpy, os, sys, or any third-party/file/network module. "
                "No eval/exec/open/dunders. Your code must match ALL training pairs 100% exactly."
            )
        else:
            sys_msg = (
                "You are an ARC-AGI program synthesizer operating inside a strict Python sandbox.\n"
                "Given training input->output integer grids (0..9), write a pure Python script that "
                "reads `grid = inputs['grid']` (list of list of ints) and assigns the transformed "
                "2D list of ints to `return_value`.\n"
                'Reply ONLY with JSON: {"python_source": "<python code>", "rationale": "<brief>"}.\n'
                "Rules: NO imports needed (only math/collections allowed), NO os/sys/eval/exec/open/dunders. "
                "Your code will be executed on every training input and accepted ONLY if exact."
            )

        # Budget prompt chars to leave room for completion + at least one repair turn
        prompt_token_budget = max(512, self.llm_max_context_tokens - min(self.llm_max_tokens, 1024) - 256)
        user_content = self._build_compact_llm_prompt(
            task, best_eval, max_prompt_chars=prompt_token_budget * 3
        )
        base_messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ]

        attempts = 0
        valid_programs = 0
        repaired = False
        client_errors = 0
        sandbox_errs = 0
        best_llm_ev: ArcProgramEvaluation | None = None
        sample_in = task.train[0].input

        extra_body_override: dict[str, Any] = {}
        if self.llm_enable_thinking is not None:
            extra_body_override = {"chat_template_kwargs": {"enable_thinking": bool(self.llm_enable_thinking)}}

        for cand_idx in range(self.llm_candidates):
            messages = list(base_messages)
            temp = 0.0 if cand_idx == 0 else max(0.4, self.llm_temperature)

            for attempt_idx in range(1 + self.llm_repair_retries):
                # Estimate tokens conservatively (~2.5 chars/token + chat overhead) and clamp max_tokens
                est_prompt_toks = int(sum(len(m["content"]) for m in messages) / 2.5) + 160
                avail_toks = self.llm_max_context_tokens - est_prompt_toks - 64
                if avail_toks < 192:
                    client_errors += 1
                    break
                call_max_tokens = min(self.llm_max_tokens, avail_toks)

                attempts += 1
                try:
                    if use_chat_text:
                        call_kw: dict[str, Any] = {"temperature": temp, "max_tokens": call_max_tokens}
                        if extra_body_override:
                            call_kw["extra_body"] = extra_body_override
                        raw_reply = self.client.chat(messages, **call_kw)
                    else:
                        raw_reply = self.client.chat_json(messages)
                except ModelClientError:
                    client_errors += 1
                    break

                raw_src = extract_arc_python_source(raw_reply)
                if raw_src is None:
                    client_errors += 1
                    break
                src = normalize_arc_python_source(raw_src)

                ok, reasons = validate_arc_python_program(src, sample_grid=sample_in, policy=self.policy)
                if not ok:
                    sandbox_errs += 1
                    if _is_security_rejection(reasons):
                        return (best_llm_ev, attempts, valid_programs, repaired, client_errors, sandbox_errs)
                    if attempt_idx >= self.llm_repair_retries:
                        break
                    asst_msg = f"```python\n{raw_src[:1800]}\n```" if use_chat_text else json.dumps({"python_source": raw_src})[:1800]
                    hint = (
                        f"Your script failed sandbox validation ({'; '.join(reasons[:2])}). "
                        + (
                            "Fix the pure-Python `def transform(grid):` (no numpy/forbidden imports) and reply with a ```python block."
                            if use_chat_text
                            else "Fix the pure-Python logic and reply ONLY with JSON {'python_source': ...}."
                        )
                    )
                    messages = [*messages, {"role": "assistant", "content": asst_msg}, {"role": "user", "content": hint}]
                    continue

                valid_programs += 1
                mdl = round(10.0 + len(src) / 24.0, 3)
                prog = ArcProgram(ops=("sandbox_python",), mdl_bits=mdl, python_source=src)
                ev = score_program_mdl(prog, task.train)
                if best_llm_ev is None or (ev.exact and not best_llm_ev.exact) or (
                    ev.exact == best_llm_ev.exact and ev.total_mdl_bits < best_llm_ev.total_mdl_bits
                ):
                    best_llm_ev = ev
                if ev.exact:
                    if attempt_idx > 0:
                        repaired = True
                    return (ev, attempts, valid_programs, repaired, client_errors, sandbox_errs)

                if attempt_idx >= self.llm_repair_retries:
                    break
                diff_msg = _format_pair_diff(task.train, prog)
                asst_msg = f"```python\n{raw_src[:1800]}\n```" if use_chat_text else json.dumps({"python_source": raw_src})[:1800]
                feedback = (
                    f"Matched {ev.exact_matches}/{ev.total_pairs} training pairs "
                    f"(pixel_acc={ev.pixel_accuracy:.3f}). {diff_msg}\n"
                    + (
                        "Revise `def transform(grid):` to match ALL training pairs 100% and reply with a ```python block."
                        if use_chat_text
                        else "Revise it to match ALL training pairs exactly and reply ONLY with JSON {'python_source': ...}."
                    )
                )
                messages = [*messages, {"role": "assistant", "content": asst_msg}, {"role": "user", "content": feedback}]

        return (best_llm_ev, attempts, valid_programs, repaired, client_errors, sandbox_errs)

    def solve(
        self,
        task: RestrictedArcTask,
        *,
        learn: bool = False,
    ) -> ArcSolveResult:
        """Solve *task* strictly across the Markov blanket (no test_outputs access)."""
        pairs = task.train
        sig = extract_arc_structural_signature(pairs)
        evaluated: list[ArcProgramEvaluation] = []
        seen_labels: set[str] = set()
        used_analogy_hit = False

        def _try_prog(prog: ArcProgram) -> ArcProgramEvaluation | None:
            key = f"{prog.label()}:{json.dumps(prog.params, sort_keys=True)}"
            if key in seen_labels:
                return None
            seen_labels.add(key)
            ev = score_program_mdl(prog, pairs)
            evaluated.append(ev)
            return ev

        # Friston structural invariants across all training pairs (for active branch pruning)
        all_same_shape = all(
            len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
        )
        all_grown = all(
            len(p.output) >= len(p.input)
            and len(p.output[0]) >= len(p.input[0])
            and (len(p.output) > len(p.input) or len(p.output[0]) > len(p.input[0]))
            for p in pairs
        )
        all_shrunk = all(
            len(p.output) <= len(p.input)
            and len(p.output[0]) <= len(p.input[0])
            and (len(p.output) < len(p.input) or len(p.output[0]) < len(p.input[0]))
            for p in pairs
        )

        best_exact: ArcProgramEvaluation | None = None
        exact_evals: list[ArcProgramEvaluation] = []

        def _record_exact(ev: ArcProgramEvaluation | None) -> None:
            nonlocal best_exact
            if ev is not None and ev.exact:
                exact_evals.append(ev)
                if best_exact is None or ev.total_mdl_bits < best_exact.total_mdl_bits:
                    best_exact = ev

        # 1. Hofstadter structural analogy recall FIRST (zero-shot / few-shot transfer!)
        recalled = self.memory.recall(
            sig, top_k=self.analogy_top_k, min_similarity=self.analogy_min_similarity
        )
        for ops, _sim in recalled:
            prog = self._instantiate_skeleton(ops, pairs)
            if prog is None:
                continue
            ev = _try_prog(prog)
            if ev is not None and ev.exact:
                _record_exact(ev)
                used_analogy_hit = True
                self.memory.total_transfer_hits += 1
                break

        # 2. Single-step MDL search (Friston-gated unary primitives + all inductive learners)
        # Collect up to 3 distinct exact hypotheses for LOPO MDL tie-breaking & pass@2 diversity!
        if not used_analogy_hit:
            for op_name, (_fn, bits) in UNARY_PRIMITIVES.items():
                if all_same_shape and (op_name in _GROW_ONLY_OPS or op_name in _SHRINK_ONLY_OPS):
                    continue
                if all_grown and op_name in _SHRINK_ONLY_OPS:
                    continue
                if all_shrunk and op_name in _GROW_ONLY_OPS:
                    continue
                ev = _try_prog(ArcProgram(ops=(op_name,), mdl_bits=bits))
                _record_exact(ev)

            for param_op in ("color_remap", "outline_nonzero", "recolor_by_size"):
                if not all_same_shape:
                    continue
                prog = self._instantiate_skeleton((param_op,), pairs)
                if prog is not None:
                    _record_exact(_try_prog(prog))

            # General inductive relational learners (panels, scaling, holes, object properties, repair, rays, crops, CA, rigid move)
            for lname, learner_fn in INDUCTIVE_LEARNERS:
                if len(exact_evals) >= 3:
                    break
                for sub_p, sub_b in learner_fn(pairs):
                    prog = ArcProgram(ops=(lname,), params={lname: sub_p}, mdl_bits=sub_b)
                    _record_exact(_try_prog(prog))

        # 3. Depth-2 Friston-pruned compositional search (op1 -> inductive finisher / op2)
        if best_exact is None and self.max_compose_depth >= 2:
            # 3a. Try D4 symmetry BEFORE or AFTER inductive panel/scale/crop learners!
            if all_shrunk or all_grown:
                for d4_op in _D4_SYMMETRY_OPS:
                    fn_d4, b_d4 = UNARY_PRIMITIVES[d4_op]
                    try:
                        rot_pairs = [ArcPair(input=fn_d4(p.input), output=p.output) for p in pairs]
                    except Exception:
                        continue
                    for lname in ("panel_op", "scale_tile_ds", "subgrid_cell_summary", "crop_quadrant_or_color"):
                        for sub_p, sub_b in _INDUCTIVE_LEARNER_MAP[lname](rot_pairs):
                            ev = _try_prog(
                                ArcProgram(
                                    ops=(d4_op, lname),
                                    params={lname: sub_p},
                                    mdl_bits=b_d4 + sub_b,
                                )
                            )
                            _record_exact(ev)
                    if best_exact is not None:
                        break

            # 3b. Standard & extended op1 -> finisher / op2 composition
            if best_exact is None:
                depth1_beam: list[tuple[str, float, list[ArcPair], float]] = []
                for op1 in _COMPOSE_FIRST_OPS:
                    fn1, b1 = UNARY_PRIMITIVES[op1]
                    try:
                        mid_pairs = [ArcPair(input=fn1(p.input), output=p.output) for p in pairs]
                    except Exception:
                        continue
                    # Skip no-op first step
                    if all(mp.input == p.input for mp, p in zip(mid_pairs, pairs)):
                        continue
                    # Fast inductive finishers on mid_pairs
                    mid_same_shape = all(
                        len(mp.input) == len(mp.output) and len(mp.input[0]) == len(mp.output[0])
                        for mp in mid_pairs
                    )
                    if mid_same_shape:
                        cmap = infer_color_remap(mid_pairs)
                        if cmap is not None:
                            bits = b1 + 4.5 + 2.5 * sum(1 for k, v in cmap.items() if k != v)
                            ev = _try_prog(
                                ArcProgram(
                                    ops=(op1, "color_remap"),
                                    params={"color_map": cmap},
                                    mdl_bits=bits,
                                )
                            )
                            _record_exact(ev)
                            if best_exact is not None:
                                break
                        for lname in ("fill_enclosed_color", "object_property_recolor", "line_or_ray", "stripe_or_box", "local_ca"):
                            for sub_p, sub_b in _INDUCTIVE_LEARNER_MAP[lname](mid_pairs):
                                ev = _try_prog(
                                    ArcProgram(
                                        ops=(op1, lname),
                                        params={lname: sub_p},
                                        mdl_bits=b1 + sub_b,
                                    )
                                )
                                _record_exact(ev)
                        if best_exact is not None:
                            break
                    else:
                        # Shape-changing finishers (e.g. crop_nonbg -> scale_tile_ds)
                        for lname in ("scale_tile_ds", "panel_op"):
                            for sub_p, sub_b in _INDUCTIVE_LEARNER_MAP[lname](mid_pairs):
                                ev = _try_prog(
                                    ArcProgram(
                                        ops=(op1, lname),
                                        params={lname: sub_p},
                                        mdl_bits=b1 + sub_b,
                                    )
                                )
                                _record_exact(ev)
                        if best_exact is not None:
                            break

                    # Compute beam heuristic score for op1
                    mid_pa = sum(
                        1.0 if mp.input == mp.output else (0.2 if len(mp.input) == len(mp.output) and len(mp.input[0]) == len(mp.output[0]) else 0.0)
                        for mp in mid_pairs
                    ) / max(1, len(mid_pairs))
                    depth1_beam.append((op1, b1, mid_pairs, mid_pa))

                    for op2 in _COMPOSE_SECOND_OPS:
                        if op2 == op1 and op1 in ("flip_h", "flip_v", "rot180", "transpose", "anti_transpose"):
                            continue
                        if mid_same_shape and (op2 in _GROW_ONLY_OPS or op2 in _SHRINK_ONLY_OPS):
                            continue
                        _fn2, b2 = UNARY_PRIMITIVES[op2]
                        ev = _try_prog(ArcProgram(ops=(op1, op2), mdl_bits=b1 + b2))
                        _record_exact(ev)
                        if best_exact is not None:
                            break
                    if best_exact is not None:
                        break

            # 3c. Depth-3 Beam Expansion (top beam_width states -> D4/crop/remap)
            if best_exact is None and self.max_compose_depth >= 3 and depth1_beam:
                depth1_beam.sort(key=lambda t: (-t[3], t[1]))
                for op1, b1, mid_pairs, _sc in depth1_beam[: self.beam_width]:
                    for op2 in ("rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "crop_nonbg", "fill_enclosed_same_color"):
                        fn2, b2 = UNARY_PRIMITIVES[op2]
                        try:
                            mid2 = [ArcPair(input=fn2(mp.input), output=mp.output) for mp in mid_pairs]
                        except Exception:
                            continue
                        if all(len(m.input) == len(m.output) and len(m.input[0]) == len(m.output[0]) for m in mid2):
                            cmap = infer_color_remap(mid2)
                            if cmap is not None:
                                bits = b1 + b2 + 4.5 + 2.5 * sum(1 for k, v in cmap.items() if k != v)
                                ev = _try_prog(
                                    ArcProgram(
                                        ops=(op1, op2, "color_remap"),
                                        params={"color_map": cmap},
                                        mdl_bits=bits,
                                    )
                                )
                                _record_exact(ev)
                                if best_exact is not None:
                                    break
                        for op3 in ("scale_2x", "tile_2x2", "tile_mirror_h", "tile_mirror_v", "flip_h", "flip_v", "rot90"):
                            _fn3, b3 = UNARY_PRIMITIVES[op3]
                            ev = _try_prog(ArcProgram(ops=(op1, op2, op3), mdl_bits=b1 + b2 + b3))
                            _record_exact(ev)
                            if best_exact is not None:
                                break
                        if best_exact is not None:
                            break
                    if best_exact is not None:
                        break

        # 4. Ashby sandboxed Python LLM synthesis fallback when DSL has residual error
        used_llm = False
        llm_attempts = 0
        llm_valid = 0
        llm_repaired = False
        llm_client_errs = 0
        sandbox_errs = 0
        best_overall = best_exact or (
            min(evaluated, key=lambda e: e.total_mdl_bits) if evaluated else None
        )
        if best_exact is None and self.client is not None and self.enable_llm_synthesis:
            llm_ev, llm_attempts, llm_valid, llm_repaired, llm_client_errs, sandbox_errs = (
                self._synthesize_with_llm(task, best_overall)
            )
            if llm_ev is not None:
                evaluated.append(llm_ev)
                if best_overall is None or llm_ev.exact or llm_ev.total_mdl_bits < best_overall.total_mdl_bits:
                    best_overall = llm_ev
                    used_llm = True
                    if llm_ev.exact:
                        best_exact = llm_ev

        winner = best_exact or best_overall
        if winner is None:
            winner = score_program_mdl(ArcProgram(ops=("identity",), mdl_bits=1.0), pairs)
            evaluated.append(winner)

        # Absorb verified DSL skeletons into Hofstadter/MDL memory only when learn=True
        if learn and winner.exact and winner.program.python_source is None:
            self.memory.absorb(
                ops=winner.program.ops,
                signature=sig,
                mdl_bits=winner.program.mdl_bits,
            )

        preds: list[Grid] = []
        preds_top2: list[tuple[Grid, ...]] = []
        # Rank all evaluated programs by Friston posterior (lower total_mdl_bits = higher posterior)
        ranked_evals = sorted(evaluated, key=lambda e: (not e.exact, e.total_mdl_bits))
        for test_in in task.test_inputs:
            try:
                top1 = winner.program.apply(test_in)
            except Exception:
                top1 = test_in
            preds.append(top1)
            attempts_for_input: list[Grid] = [top1]
            for cand_ev in ranked_evals:
                if len(attempts_for_input) >= 2:
                    break
                try:
                    g = cand_ev.program.apply(test_in)
                except Exception:
                    continue
                if g != attempts_for_input[0]:
                    attempts_for_input.append(g)
            preds_top2.append(tuple(attempts_for_input))

        conf, ent = _posterior_from_evals(evaluated)
        return ArcSolveResult(
            task_id=task.task_id,
            predictions=tuple(preds),
            program_label=winner.program.label(),
            program_ops=winner.program.ops,
            train_exact=winner.exact,
            train_pixel_accuracy=winner.pixel_accuracy,
            total_mdl_bits=winner.total_mdl_bits,
            posterior_confidence=conf,
            entropy_bits=ent,
            candidates_evaluated=len(evaluated),
            used_analogy_hit=used_analogy_hit,
            used_llm_synthesis=used_llm,
            llm_attempts=llm_attempts,
            llm_repaired=llm_repaired,
            sandbox_errors=sandbox_errs,
            predictions_top2=tuple(preds_top2),
            llm_valid_programs=llm_valid,
            llm_client_errors=llm_client_errs,
        )


class RawAutoregressiveArcBaseline:
    """Pure autoregressive baseline for head-to-head ARC comparison against Prometheus.

    When a live ``ModelClient`` (e.g. local vLLM ``Qwen3-8B``) is attached, prompts
    it to emit the test output grid directly as JSON tokens without MDL search,
    analogical memory, or sandboxed program execution.
    When offline (``client is None``), uses a deterministic local next-pixel
    autoregressive bigram/copy predictor trained purely on the raw training pairs
    (illustrating why local token-statistics fail compositional spatial rules).
    """

    def __init__(self, *, client: ModelClient | None = None) -> None:
        self.client = client

    def _predict_offline_autoregressive(self, task: RestrictedArcTask) -> tuple[Grid, ...]:
        """Deterministic local next-token pixel predictor (left/top bigram + pixel copy prior)."""
        # Estimate target shape from most common output shape; fall back to input shape
        same_shape = all(
            len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0])
            for p in task.train
        )
        # Learn pixel-value conditional frequencies P(out_val | in_val) from same-shape pairs
        cond_counts: dict[int, dict[int, int]] = {}
        global_counts: dict[int, int] = {}
        for p in task.train:
            for row in p.output:
                for v in row:
                    global_counts[v] = global_counts.get(v, 0) + 1
            if same_shape:
                for r in range(len(p.input)):
                    for c in range(len(p.input[0])):
                        iv, ov = p.input[r][c], p.output[r][c]
                        bucket = cond_counts.setdefault(iv, {})
                        bucket[ov] = bucket.get(ov, 0) + 1

        default_col = max(global_counts, key=lambda k: global_counts[k]) if global_counts else 0
        out_h = len(task.train[-1].output)
        out_w = len(task.train[-1].output[0])

        preds: list[Grid] = []
        for test_in in task.test_inputs:
            if same_shape:
                rows: list[tuple[int, ...]] = []
                for row in test_in:
                    prow = []
                    for iv in row:
                        bucket = cond_counts.get(iv)
                        if bucket:
                            prow.append(max(bucket, key=lambda k: (bucket[k], -k)))
                        else:
                            prow.append(iv)
                    rows.append(tuple(prow))
                preds.append(tuple(rows))
            else:
                # Without structural program induction, a local token model emits modal shape/values
                rows = []
                for r in range(out_h):
                    prow = []
                    for c in range(out_w):
                        if r < len(test_in) and c < len(test_in[0]):
                            prow.append(test_in[r][c])
                        else:
                            prow.append(default_col)
                    rows.append(tuple(prow))
                preds.append(tuple(rows))
        return tuple(preds)

    def solve(self, task: RestrictedArcTask) -> tuple[Grid, ...]:
        if self.client is None:
            return self._predict_offline_autoregressive(task)

        sys_msg = (
            "You are solving an ARC-AGI grid puzzle directly. "
            'Reply ONLY with JSON: {"output": [[int, ...], ...]} containing the predicted test output grid.'
        )
        preds: list[Grid] = []
        for test_in in task.test_inputs:
            payload = {
                "train": [
                    {"input": grid_to_list(p.input), "output": grid_to_list(p.output)}
                    for p in task.train
                ],
                "test_input": grid_to_list(test_in),
            }
            try:
                raw = self.client.chat_json(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": json.dumps(payload)},
                    ]
                )
                out_raw = raw.get("output") if isinstance(raw, dict) else None
                preds.append(normalize_grid(out_raw))
            except Exception:
                preds.append(test_in)
        return tuple(preds)


__all__ = [
    "ArcCognitiveSolver",
    "ArcSolveResult",
    "RawAutoregressiveArcBaseline",
    "extract_arc_python_source",
    "format_grid_compact",
    "normalize_arc_python_source",
    "validate_arc_python_program",
]
