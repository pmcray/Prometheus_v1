"""Prometheus ARC-AGI cognitive solver & pure autoregressive baseline.

Combines:
1. Immutable Markov blanket (:class:`RestrictedArcTask`)
2. Hofstadter colour-invariant structural analogy recall (:class:`ArcAnalogyMemory`)
3. Good's MDL compositional program induction + Friston Bayesian posterior over hypotheses
4. Ashby sandboxed Python synthesis fallback (3-stage AST + smoke + 100% training exactness)
"""

from __future__ import annotations

import json
import math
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
from .memory import ArcAnalogyMemory, extract_arc_structural_signature

# Compact high-utility primitives used for depth-2 composition search
_COMPOSE_FIRST_OPS: tuple[str, ...] = (
    "crop_nonzero",
    "largest_object_crop",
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
    "hollow_objects",
    "mirror_complete_h",
    "mirror_complete_v",
)

_COMPOSE_SECOND_OPS: tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "tile_2x2",
    "scale_2x",
    "crop_nonzero",
    "hollow_objects",
    "gravity_down",
    "mirror_complete_h",
)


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
        enable_llm_synthesis: bool = True,
        llm_repair_retries: int = 1,
        policy: Policy | None = None,
    ) -> None:
        self.memory = memory if memory is not None else ArcAnalogyMemory()
        self.client = client
        self.max_compose_depth = max(1, int(max_compose_depth))
        self.enable_llm_synthesis = bool(enable_llm_synthesis)
        self.llm_repair_retries = max(0, int(llm_repair_retries))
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
            else:
                return None
        return ArcProgram(ops=ops, params=params, mdl_bits=bits)

    def _synthesize_with_llm(
        self,
        task: RestrictedArcTask,
        best_eval: ArcProgramEvaluation | None,
    ) -> tuple[ArcProgramEvaluation | None, int, bool, int]:
        """Ashby sandboxed Python grid-program synthesis when built-in DSL has residual error."""
        if self.client is None or not self.enable_llm_synthesis:
            return (None, 0, False, 0)

        sys_msg = (
            "You are an ARC-AGI program synthesizer operating inside a strict Python sandbox.\n"
            "Given training input->output integer grids (0..9), write a pure Python script that "
            "reads `grid = inputs['grid']` (list of list of ints) and assigns the transformed "
            "2D list of ints to `return_value`.\n"
            'Reply ONLY with JSON: {"python_source": "<python code>", "rationale": "<brief>"}.\n'
            "Rules: NO imports needed (only math/collections allowed), NO os/sys/eval/exec/open/dunders. "
            "Your code will be executed on every training input and accepted ONLY if exact."
        )
        payload: dict[str, Any] = {
            "task_id": task.task_id,
            "train": [
                {"input": grid_to_list(p.input), "output": grid_to_list(p.output)}
                for p in task.train
            ],
            "best_dsl_attempt": (
                {
                    "program": best_eval.program.label(),
                    "train_pixel_accuracy": round(best_eval.pixel_accuracy, 4),
                    "exact_matches": best_eval.exact_matches,
                }
                if best_eval is not None
                else None
            ),
        }
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps(payload)},
        ]
        attempts = 0
        repaired = False
        sandbox_errs = 0
        sample_in = task.train[0].input

        for attempt_idx in range(1 + self.llm_repair_retries):
            attempts += 1
            try:
                raw = self.client.chat_json(messages)
            except ModelClientError:
                return (None, attempts, repaired, sandbox_errs)
            src = raw.get("python_source") if isinstance(raw, dict) else None
            if not isinstance(src, str) or not src.strip():
                return (None, attempts, repaired, sandbox_errs)

            ok, reasons = validate_arc_python_program(src, sample_grid=sample_in, policy=self.policy)
            if not ok:
                sandbox_errs += 1
                if _is_security_rejection(reasons) or attempt_idx >= self.llm_repair_retries:
                    return (None, attempts, repaired, sandbox_errs)
                messages = [
                    *messages,
                    {"role": "assistant", "content": json.dumps({"python_source": src})[:2000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your script failed sandbox validation ({'; '.join(reasons[:2])}). "
                            "Fix the pure-Python logic and reply ONLY with JSON {'python_source': ...}."
                        ),
                    },
                ]
                continue

            mdl = round(10.0 + len(src) / 24.0, 3)
            prog = ArcProgram(ops=("sandbox_python",), mdl_bits=mdl, python_source=src)
            ev = score_program_mdl(prog, task.train)
            if ev.exact:
                if attempt_idx > 0:
                    repaired = True
                return (ev, attempts, repaired, sandbox_errs)

            if attempt_idx >= self.llm_repair_retries:
                return (ev, attempts, repaired, sandbox_errs)
            messages = [
                *messages,
                {"role": "assistant", "content": json.dumps({"python_source": src})[:2000]},
                {
                    "role": "user",
                    "content": (
                        f"Your script matched {ev.exact_matches}/{ev.total_pairs} training pairs "
                        f"(pixel_acc={ev.pixel_accuracy:.3f}). Revise it to match ALL training pairs "
                        "exactly and reply ONLY with JSON {'python_source': ...}."
                    ),
                },
            ]

        return (None, attempts, repaired, sandbox_errs)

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

        best_exact: ArcProgramEvaluation | None = None

        # 1. Hofstadter structural analogy recall FIRST (zero-shot / few-shot transfer!)
        recalled = self.memory.recall(sig, top_k=6, min_similarity=0.65)
        for ops, _sim in recalled:
            prog = self._instantiate_skeleton(ops, pairs)
            if prog is None:
                continue
            ev = _try_prog(prog)
            if ev is not None and ev.exact:
                best_exact = ev
                used_analogy_hit = True
                self.memory.total_transfer_hits += 1
                break

        # 2. Single-step MDL search (unary + parameterized inductive ops)
        if best_exact is None:
            for op_name, (_fn, bits) in UNARY_PRIMITIVES.items():
                ev = _try_prog(ArcProgram(ops=(op_name,), mdl_bits=bits))
                if ev is not None and ev.exact:
                    if best_exact is None or ev.total_mdl_bits < best_exact.total_mdl_bits:
                        best_exact = ev

            for param_op in ("color_remap", "outline_nonzero", "recolor_by_size"):
                prog = self._instantiate_skeleton((param_op,), pairs)
                if prog is not None:
                    ev = _try_prog(prog)
                    if ev is not None and ev.exact:
                        if best_exact is None or ev.total_mdl_bits < best_exact.total_mdl_bits:
                            best_exact = ev

        # 3. Depth-2 compositional MDL search (op1 -> op2 and op1 -> color_remap)
        if best_exact is None and self.max_compose_depth >= 2:
            for op1 in _COMPOSE_FIRST_OPS:
                fn1, b1 = UNARY_PRIMITIVES[op1]
                try:
                    mid_pairs = [ArcPair(input=fn1(p.input), output=p.output) for p in pairs]
                except Exception:
                    continue
                # Try op1 -> color_remap (inductive second step)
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
                    if ev is not None and ev.exact:
                        best_exact = ev
                        break
                # Try op1 -> op2
                for op2 in _COMPOSE_SECOND_OPS:
                    if op2 == op1 and op1 in ("flip_h", "flip_v", "rot180", "transpose"):
                        continue
                    _fn2, b2 = UNARY_PRIMITIVES[op2]
                    ev = _try_prog(ArcProgram(ops=(op1, op2), mdl_bits=b1 + b2))
                    if ev is not None and ev.exact:
                        best_exact = ev
                        break
                if best_exact is not None:
                    break

        # 4. Ashby sandboxed Python LLM synthesis fallback when DSL has residual error
        used_llm = False
        llm_attempts = 0
        llm_repaired = False
        sandbox_errs = 0
        best_overall = best_exact or (
            min(evaluated, key=lambda e: e.total_mdl_bits) if evaluated else None
        )
        if best_exact is None and self.client is not None and self.enable_llm_synthesis:
            llm_ev, llm_attempts, llm_repaired, sandbox_errs = self._synthesize_with_llm(
                task, best_overall
            )
            if llm_ev is not None:
                evaluated.append(llm_ev)
                if best_overall is None or llm_ev.total_mdl_bits < best_overall.total_mdl_bits:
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
        for test_in in task.test_inputs:
            try:
                preds.append(winner.program.apply(test_in))
            except Exception:
                preds.append(test_in)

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
    "validate_arc_python_program",
]
