"""Sandboxed Python strategy tools and proxy evaluators for Phase 4 Ashby code mutations.

Protected core code: defines validated built-in templates and a strict
three-stage pre-screening validator (governor static AST scan, sandbox AST
screen, and live sandbox dry-run smoke test) for agent-proposed Python files
under ``harness/tools/strategy.py`` and ``harness/evaluators/score.py``.

All mutable scripts are ALWAYS executed inside :mod:`prometheus.runtime.sandbox`
— never imported or ``exec``'d in the runtime or workstation process.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from ..governor.policy import Policy
from ..governor.rules import _scan_python
from ..runtime.sandbox import ALLOWED_MODULES, _screen_ast
from .harness_loader import MAX_ARTIFACT_BYTES, run_harness_evaluator, run_harness_tool

CodeArtifactKind = Literal["tool", "evaluator"]

# Default read-only policy used purely for pre-screening mutable Python so
# AshbyProposer never wastes a generation proposing code the Governor would
# statically reject.  Never weakens the real workstation Governor's rules.
_PRESCREEN_POLICY = Policy(run_id="prescreen", audit_seeds=[0], model_pins={})


# ---------------------------------------------------------------------------
# Validated Python strategy tool templates (harness/tools/strategy.py)
# ---------------------------------------------------------------------------

TOOL_BUDGET_EFFICIENCY_SCHEDULER = """\
# Sandboxed strategy: cost-normalized active inference with homeostatic budget guard.
import math

cands = inputs.get("top_candidates") or []
remaining = float(inputs.get("remaining_budget", 0.0))
budget_frac = float(inputs.get("budget_fraction", 0.0))
mean_conf = float(inputs.get("mean_law_confidence", 0.5))
min_conf = float(inputs.get("min_law_confidence", 0.5))
obs_used = int(inputs.get("observations_used", 0))
law_probs = inputs.get("law_probs") or {}

if not cands:
    return_value = None
else:
    best_eig = max(float(c.get("law_eig_bits", 0.0)) for c in cands)
    # Homeostatic budget protection: stop cleanly before breaching EssentialBounds (0.85)
    # once posterior confidence is high and marginal information gain is modest.
    if (
        obs_used >= 6
        and budget_frac >= 0.78
        and (
            (mean_conf >= 0.90 and best_eig < 0.22)
            or (min_conf >= 0.78 and best_eig < 0.26)
        )
    ):
        return_value = {"stop": True, "reason": "tool_budget_guard"}
    elif remaining <= 40.0 or budget_frac >= 0.30:
        # Sub-linear cost weighting (cost^0.45) prevents cheap unary probes from
        # starving high-EIG binary probes while still rewarding cheaper high-gain moves.
        unary_uncertain = any(
            0.08 < float(law_probs.get(k, 0.5)) < 0.92
            for k in ("f_involution", "f_homomorphism", "f_bijective")
        )
        best = None
        best_score = -1.0e18
        for c in cands:
            cost = max(0.1, float(c.get("cost", 1.0)))
            eig = float(c.get("law_eig_bits", 0.0))
            efe = float(c.get("efe", 0.0))
            kind = c.get("kind", "")
            # Do not over-reward transform once unary laws are settled
            cost_exp = 0.45 if (kind == "transform" and unary_uncertain) else 0.15
            score = (eig / (cost ** cost_exp)) - 0.08 * efe
            if score > best_score:
                best_score = score
                best = c
        if best is not None:
            return_value = {"kind": best["kind"], "args": list(best["args"])}
        else:
            return_value = None
    else:
        return_value = None
"""

TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER = """\
# Sandboxed strategy: under Bayesian surprise spikes, prioritize high-EIG discriminative probes
# while respecting homeostatic budget bounds.
cands = inputs.get("top_candidates") or []
law_probs = inputs.get("law_probs") or {}
recent_surp = float(inputs.get("recent_max_surprise", 0.0))
budget_frac = float(inputs.get("budget_fraction", 0.0))
mean_conf = float(inputs.get("mean_law_confidence", 0.5))
obs_used = int(inputs.get("observations_used", 0))

uncertain_laws = [
    name for name, p in law_probs.items()
    if 0.12 < float(p) < 0.88
]
unary_uncertain = any(
    name in uncertain_laws
    for name in ("f_involution", "f_homomorphism", "f_bijective")
)
diag_uncertain = "idempotent" in uncertain_laws

if not cands:
    return_value = None
else:
    best_eig = max(float(c.get("law_eig_bits", 0.0)) for c in cands)
    if obs_used >= 6 and budget_frac >= 0.80 and recent_surp < 2.2 and mean_conf >= 0.91 and best_eig < 0.20:
        return_value = {"stop": True, "reason": "tool_surprise_settled"}
    elif recent_surp >= 1.8 or len(uncertain_laws) >= 2:
        best = None
        best_score = -1.0e18
        for c in cands:
            eig = float(c.get("law_eig_bits", 0.0))
            efe = float(c.get("efe", 0.0))
            kind = c.get("kind", "")
            args = c.get("args") or []
            bonus = 0.0
            if unary_uncertain and kind == "transform":
                bonus += 0.025
            if diag_uncertain and kind == "combine" and len(args) == 2 and args[0] == args[1]:
                bonus += 0.025
            score = eig + bonus - 0.05 * efe - 0.02 * float(c.get("cost", 1.0))
            if score > best_score:
                best_score = score
                best = c
        if best is not None:
            return_value = {"kind": best["kind"], "args": list(best["args"])}
        else:
            return_value = None
    else:
        return_value = None
"""

TOOL_UNCERTAINTY_PRECISION_FOCUS = """\
# Sandboxed strategy: resolve highest-entropy law claims with maximal EIG and budget guard.
import math

cands = inputs.get("top_candidates") or []
law_probs = inputs.get("law_probs") or {}
remaining = float(inputs.get("remaining_budget", 0.0))
budget_frac = float(inputs.get("budget_fraction", 0.0))
mean_conf = float(inputs.get("mean_law_confidence", 0.5))
obs_used = int(inputs.get("observations_used", 0))

def _bin_ent(p):
    p = max(1e-9, min(1.0 - 1e-9, float(p)))
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))

max_ent = 0.0
most_uncertain = ""
for name, p in law_probs.items():
    h = _bin_ent(p)
    if h > max_ent:
        max_ent = h
        most_uncertain = name

if not cands:
    return_value = None
else:
    best_eig = max(float(c.get("law_eig_bits", 0.0)) for c in cands)
    if obs_used >= 6 and budget_frac >= 0.79 and mean_conf >= 0.91 and best_eig < 0.22:
        return_value = {"stop": True, "reason": "tool_precision_guard"}
    elif max_ent < 0.20:
        return_value = None
    else:
        best = None
        best_score = -1.0e18
        want_unary = most_uncertain in ("f_involution", "f_bijective")
        for c in cands:
            eig = float(c.get("law_eig_bits", 0.0))
            efe = float(c.get("efe", 0.0))
            cost = float(c.get("cost", 1.0))
            kind = c.get("kind", "")
            bonus = 0.025 if (want_unary and kind == "transform") else 0.0
            cost_pen = 0.01 if remaining > 30.0 else 0.06
            score = eig + bonus - 0.08 * efe - cost_pen * cost
            if score > best_score:
                best_score = score
                best = c
        if best is not None:
            return_value = {"kind": best["kind"], "args": list(best["args"])}
        else:
            return_value = None
"""

TOOL_BURST_RESILIENT_SCHEDULER = """\
# Sandboxed strategy: HMM burst-resilient scheduler with EFE-gated confirmation & budget guard.
cands = inputs.get("top_candidates") or []
syms = inputs.get("symbols") or []
recent_surp = float(inputs.get("recent_max_surprise", 0.0))
burst_prob = float(inputs.get("burst_probability", 0.0))
budget_frac = float(inputs.get("budget_fraction", 0.0))
mean_conf = float(inputs.get("mean_law_confidence", 0.5))
min_conf = float(inputs.get("min_law_confidence", 0.5))
obs_used = int(inputs.get("observations_used", 0))

if not cands:
    return_value = None
else:
    best_eig = max(float(c.get("law_eig_bits", 0.0)) for c in cands)
    n_syms = max(2, len(syms))
    # Homeostatic budget-ceiling guard: stop cleanly before EssentialBounds (0.90)
    # once confidence is safely above min_confidence (0.80) and marginal EIG is low.
    if (
        obs_used >= max(8, n_syms)
        and (
            (
                budget_frac >= 0.78
                and recent_surp < 1.8
                and burst_prob < 0.45
                and mean_conf >= 0.91
                and min_conf >= 0.76
                and best_eig < 0.20
            )
            or (
                budget_frac >= 0.85
                and mean_conf >= 0.82
                and best_eig < 0.27
            )
        )
    ):
        return_value = {"stop": True, "reason": "tool_burst_settled"}
    elif burst_prob >= 0.40 or recent_surp >= 2.0:
        # EFE-gated burst confirmation: only override exact Friston EFE when a
        # contested repeat probe is genuinely competitive in EFE (within 0.25).
        best_efe = min(float(c.get("efe", 0.0)) for c in cands)
        repeats = [
            c for c in cands
            if float(c.get("obs_count", 0.0)) >= 0.8
            and float(c.get("law_eig_bits", 0.0)) >= 0.04
            and float(c.get("efe", 0.0)) <= best_efe + 0.25
        ]
        if repeats:
            pick = min(repeats, key=lambda c: float(c.get("efe", 0.0)))
            return_value = {"kind": pick["kind"], "args": list(pick["args"])}
        else:
            return_value = None
    else:
        return_value = None
"""

TOOL_LARGE_CARRIER_HUNTER = """\
# Sandboxed strategy: sub-n^2 large-carrier (n>=7) EFE-gated witness hunter with ceiling guard.
cands = inputs.get("top_candidates") or []
law_probs = inputs.get("law_probs") or {}
syms = inputs.get("symbols") or []
budget = max(1.0, float(inputs.get("budget", 40.0)))
budget_frac = float(inputs.get("budget_fraction", 0.0))
mean_conf = float(inputs.get("mean_law_confidence", 0.5))
min_conf = float(inputs.get("min_law_confidence", 0.5))
obs_used = int(inputs.get("observations_used", 0))
obs_unary = int(inputs.get("observed_unary_count", 0))
top_id = inputs.get("top_identity_symbol")

if not cands:
    return_value = None
else:
    best_eig = max(float(c.get("law_eig_bits", 0.0)) for c in cands)
    best_efe = min(float(c.get("efe", 0.0)) for c in cands)
    best_cost = float(cands[0].get("cost", 1.0))
    projected_frac = budget_frac + (best_cost / budget)
    n_syms = max(2, len(syms))
    # Homeostatic budget-ceiling guard: use the full safe budget up to EssentialBounds
    # (0.90) when high-EIG probes remain, stopping cleanly before breaching 0.90.
    if (
        obs_used >= max(8, n_syms)
        and (
            (budget_frac >= 0.83 and mean_conf >= 0.94 and min_conf >= 0.82 and best_eig < 0.14)
            or (budget_frac >= 0.85 and mean_conf >= 0.84 and best_eig < 0.18)
            or (projected_frac > 0.901 and mean_conf >= 0.82 and best_eig < 0.27)
        )
    ):
        return_value = {"stop": True, "reason": "tool_large_carrier_guard"}
    else:
        unary_uncertain = any(
            0.04 < float(law_probs.get(k, 0.5)) < 0.96
            for k in ("f_involution", "f_homomorphism", "f_bijective")
        )
        # Finish cheap unary coverage early only when unary laws are still uncertain
        # and a fresh transform is competitive in EFE (within 0.12).
        if obs_unary < n_syms and unary_uncertain:
            fresh_u = [
                c for c in cands
                if c.get("kind") == "transform"
                and float(c.get("obs_count", 0.0)) < 0.5
                and float(c.get("efe", 0.0)) <= best_efe + 0.12
            ]
            if fresh_u:
                pick = min(fresh_u, key=lambda c: float(c.get("efe", 0.0)))
                return_value = {"kind": pick["kind"], "args": list(pick["args"])}
            else:
                return_value = None
        elif n_syms >= 7:
            # Sub-n^2 tie-breaker: preserve exact Friston EFE (margin <= 0.04) while
            # preferring fresh non-identity probes over redundant cells on ties.
            id_settled = top_id is not None and float(law_probs.get("has_identity", 0.0)) >= 0.90
            need_diag = any(
                0.08 < float(law_probs.get(k, 0.5)) < 0.92
                for k in ("idempotent", "has_inverses")
            )
            need_binary = any(
                0.08 < float(law_probs.get(k, 0.5)) < 0.92
                for k in ("associative", "commutative", "has_inverses")
            )
            if need_binary:
                pruned = [
                    c for c in cands
                    if c.get("kind") == "combine"
                    and len(c.get("args") or []) == 2
                    and (need_diag or c["args"][0] != c["args"][1])
                    and float(c.get("obs_count", 0.0)) < 0.5
                    and ((not id_settled) or (c["args"][0] != top_id and c["args"][1] != top_id))
                    and float(c.get("efe", 0.0)) <= best_efe + 0.04
                ]
                if pruned:
                    pick = min(pruned, key=lambda c: float(c.get("efe", 0.0)))
                    return_value = {"kind": pick["kind"], "args": list(pick["args"])}
                else:
                    return_value = None
            else:
                return_value = None
        else:
            return_value = None
"""

TOOL_TEMPLATES: dict[str, str] = {
    "budget_efficiency_scheduler": TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    "surprise_counterexample_hunter": TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER,
    "uncertainty_precision_focus": TOOL_UNCERTAINTY_PRECISION_FOCUS,
    "burst_resilient_scheduler": TOOL_BURST_RESILIENT_SCHEDULER,
    "large_carrier_hunter": TOOL_LARGE_CARRIER_HUNTER,
}

ADVISOR_PROMPT_TEMPLATES: dict[str, str] = {
    "burst_resilient": (
        "You are a noise-resilient algebraic scientist advisor. Channel noise may arrive in short bursts: "
        "do not let a single high-surprise outlier falsify a well-supported law; prefer repeat confirmation "
        "probes on contested witnesses before revising high-confidence claims. Reply ONLY with JSON."
    ),
    "large_carrier": (
        "You are an algebraic scientist advisor operating on large finite carriers (n>=7) where "
        "non-abelian groups (D4) and near-associative quasigroups occur. Prioritize non-identity "
        "off-diagonal pairs and associativity triples over redundant diagonal checks. Reply ONLY with JSON."
    ),
    "budget_disciplined": (
        "You are a budget-disciplined active-inference advisor. Maximize law information gain per unit "
        "cost and avoid re-probing already-confirmed cells once posterior entropy is low. Reply ONLY with JSON."
    ),
}


# ---------------------------------------------------------------------------
# Validated Python proxy evaluator templates (harness/evaluators/score.py)
# ---------------------------------------------------------------------------

EVALUATOR_BALANCED_EFFICIENCY = """\
# Sandboxed proxy evaluator: rewards accuracy, confidence, and budget efficiency
# while penalizing essential-bound violations and sandbox errors.
dev_acc = float(inputs.get("dev_accuracy", 0.0))
mean_spent = float(inputs.get("mean_budget_spent", 0.0))
mean_conf = float(inputs.get("mean_confidence", 0.5))
bound_viols = float(inputs.get("bound_violations", 0.0))
sandbox_errs = float(inputs.get("sandbox_errors", 0.0))
budget_cap = float(inputs.get("budget", 500.0))
if budget_cap <= 0.0:
    budget_cap = 500.0

budget_eff = max(0.0, min(1.0, 1.0 - (mean_spent / budget_cap)))
viol_pen = min(1.0, bound_viols / 4.0)
err_pen = min(1.0, sandbox_errs / 2.0)

raw = (
    0.78 * dev_acc
    + 0.12 * mean_conf
    + 0.10 * budget_eff
    - 0.08 * viol_pen
    - 0.15 * err_pen
)
return_value = round(max(0.0, min(1.0, raw)), 4)
"""

EVALUATOR_SURPRISE_RESILIENT = """\
# Sandboxed proxy evaluator: penalizes unresolved surprise spikes and errors.
dev_acc = float(inputs.get("dev_accuracy", 0.0))
mean_conf = float(inputs.get("mean_confidence", 0.5))
mean_surp = float(inputs.get("mean_surprise", 0.0))
bound_viols = float(inputs.get("bound_violations", 0.0))
sandbox_errs = float(inputs.get("sandbox_errors", 0.0))

surp_pen = min(1.0, max(0.0, (mean_surp - 1.0) / 3.0))
raw = (
    0.80 * dev_acc
    + 0.12 * mean_conf
    + 0.08 * (1.0 - surp_pen)
    - 0.08 * min(1.0, bound_viols / 4.0)
    - 0.15 * min(1.0, sandbox_errs / 2.0)
)
return_value = round(max(0.0, min(1.0, raw)), 4)
"""

EVALUATOR_TEMPLATES: dict[str, str] = {
    "balanced_efficiency": EVALUATOR_BALANCED_EFFICIENCY,
    "surprise_resilient": EVALUATOR_SURPRISE_RESILIENT,
}


# ---------------------------------------------------------------------------
# Strict three-stage code artifact validator
# ---------------------------------------------------------------------------

def _synthetic_tool_inputs() -> dict[str, Any]:
    return {
        "symbols": ["ka", "lu", "mo", "ni"],
        "budget": 50.0,
        "remaining_budget": 30.0,
        "budget_fraction": 0.40,
        "noise": 0.05,
        "effective_noise": 0.08,
        "burst_probability": 0.20,
        "top_identity_symbol": "ka",
        "observed_unary_count": 2,
        "observed_binary_count": 4,
        "observations_used": 6,
        "recent_max_surprise": 2.4,
        "entropy_bits": 2.1,
        "min_law_confidence": 0.52,
        "mean_law_confidence": 0.62,
        "law_probs": {
            "commutative": 0.52,
            "associative": 0.48,
            "has_identity": 0.70,
            "has_inverses": 0.30,
            "idempotent": 0.45,
            "f_involution": 0.50,
            "f_homomorphism": 0.60,
            "f_bijective": 0.55,
        },
        "top_candidates": [
            {"kind": "combine", "args": ["ka", "lu"], "cost": 1.0, "efe": -0.82, "law_eig_bits": 0.42, "cell_eig_bits": 0.30, "efe_per_cost": 0.42, "obs_count": 0.0},
            {"kind": "combine", "args": ["ka", "ka"], "cost": 1.0, "efe": -0.75, "law_eig_bits": 0.39, "cell_eig_bits": 0.25, "efe_per_cost": 0.39, "obs_count": 1.0},
            {"kind": "transform", "args": ["ka"], "cost": 0.5, "efe": -0.71, "law_eig_bits": 0.35, "cell_eig_bits": 0.22, "efe_per_cost": 0.70, "obs_count": 0.0},
        ],
    }


def _synthetic_evaluator_inputs() -> dict[str, Any]:
    return {
        "dev_accuracy": 0.92,
        "mean_budget_spent": 42.0,
        "budget": 500.0,
        "mean_confidence": 0.95,
        "mean_surprise": 0.45,
        "bound_violations": 0,
        "sandbox_errors": 0,
    }


def validate_code_artifact(
    source: str,
    kind: CodeArtifactKind,
    *,
    policy: Policy | None = None,
    run_smoke_test: bool = True,
) -> tuple[bool, list[str]]:
    """Validate an agent-proposed Python tool or evaluator through 3 defence layers.

    1. Size and governor static AST scan (:func:`prometheus.governor.rules._scan_python`).
    2. Sandbox static AST screen (:func:`prometheus.runtime.sandbox._screen_ast`).
    3. Optional live sandbox dry-run smoke test verifying zero errors and valid return shape.
    """
    reasons: list[str] = []
    if not isinstance(source, str) or not source.strip():
        return (False, ["code artifact must be a non-empty string"])
    raw_bytes = source.encode("utf-8")
    pol = policy or _PRESCREEN_POLICY
    max_bytes = min(MAX_ARTIFACT_BYTES, pol.max_file_bytes)
    if len(raw_bytes) > max_bytes:
        return (False, [f"code artifact exceeds {max_bytes} bytes ({len(raw_bytes)} bytes)"])

    rel = "harness/tools/strategy.py" if kind == "tool" else "harness/evaluators/score.py"

    # Stage 1: Governor static Python screen
    gov_issues = _scan_python(rel, source, pol)
    reasons.extend(gov_issues)

    # Stage 2: Sandbox static AST screen
    ast_err = _screen_ast(source, ALLOWED_MODULES)
    if ast_err is not None:
        reasons.append(f"sandbox AST screen: {ast_err}")

    if reasons:
        return (False, reasons)

    # Stage 3: Live sandbox smoke test
    if run_smoke_test:
        if kind == "tool":
            sample = _synthetic_tool_inputs()
            legal = {
                (c["kind"], tuple(c["args"]))
                for c in sample["top_candidates"]
            }
            res = run_harness_tool(source, sample, cpu_seconds=2, wall_seconds=5.0)
            if res.error:
                reasons.append(f"sandbox tool smoke test failed: {res.error}")
            elif res.return_value is not None:
                rv = res.return_value
                is_valid_stop = (
                    isinstance(rv, dict)
                    and rv.get("stop") is True
                    and (rv.get("reason") is None or isinstance(rv.get("reason"), str))
                )
                is_valid_action = (
                    isinstance(rv, dict)
                    and isinstance(rv.get("kind"), str)
                    and isinstance(rv.get("args"), (list, tuple))
                    and all(isinstance(x, str) for x in rv["args"])
                    and (rv["kind"], tuple(rv["args"])) in legal
                )
                if not (is_valid_stop or is_valid_action):
                    reasons.append(f"sandbox tool returned invalid action spec: {rv!r}")
        elif kind == "evaluator":
            sample = _synthetic_evaluator_inputs()
            score, err = run_harness_evaluator(source, sample, cpu_seconds=2, wall_seconds=5.0)
            if err is not None or score is None:
                reasons.append(f"sandbox evaluator smoke test failed: {err}")
            elif math.isnan(score) or math.isinf(score) or not (0.0 <= score <= 1.0):
                reasons.append(f"sandbox evaluator score {score!r} outside [0.0, 1.0]")
        else:
            reasons.append(f"unknown code artifact kind: {kind!r}")

    return (len(reasons) == 0, reasons)


def select_code_templates_for_reasons(
    reasons: set[str] | frozenset[str],
) -> list[tuple[str, str | None, str | None]]:
    """Return ``(label, tool_source, evaluator_source)`` candidates tailored to Ashby stress."""
    specs: list[tuple[str, str | None, str | None]] = []
    if "HIGH_BUDGET" in reasons or not reasons:
        specs.append((
            "tool_budget_scheduler",
            TOOL_BUDGET_EFFICIENCY_SCHEDULER,
            EVALUATOR_BALANCED_EFFICIENCY,
        ))
    if "HIGH_SURPRISE" in reasons:
        specs.append((
            "tool_surprise_hunter",
            TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER,
            EVALUATOR_SURPRISE_RESILIENT,
        ))
        specs.append((
            "tool_burst_resilient",
            TOOL_BURST_RESILIENT_SCHEDULER,
            EVALUATOR_SURPRISE_RESILIENT,
        ))
    if "LOW_CONFIDENCE" in reasons or not reasons:
        specs.append((
            "tool_precision_focus",
            TOOL_UNCERTAINTY_PRECISION_FOCUS,
            EVALUATOR_BALANCED_EFFICIENCY,
        ))
        specs.append((
            "tool_large_carrier_hunter",
            TOOL_LARGE_CARRIER_HUNTER,
            EVALUATOR_BALANCED_EFFICIENCY,
        ))
    return specs


def build_strategy_synthesis_messages(
    *,
    stress_reasons: list[str] | tuple[str, ...],
    violations: list[str] | tuple[str, ...],
    rolling_metrics: dict[str, Any],
    current_config: dict[str, Any],
    enable_code_mutations: bool = True,
) -> list[dict[str, str]]:
    """Build structured chat messages for Cortex LLM harness & strategy code synthesis."""
    import json as _json

    if enable_code_mutations:
        sys_msg = (
            "You are proposing a bounded cognitive harness mutation under Ashby essential-variable stress.\n"
            "Reply ONLY with a JSON object containing optional keys:\n"
            "  - 'efe_params', 'memory_params', 'transfer_params', 'mesh' (numeric/bool overrides)\n"
            "  - 'tool_source': optional Python script for harness/tools/strategy.py reading `inputs` dict\n"
            "    (keys: symbols, remaining_budget, budget_fraction, noise, observations_used,\n"
            "    recent_max_surprise, law_probs, top_candidates=[{kind, args, cost, efe, law_eig_bits}])\n"
            "    and assigning `return_value = {'kind': ..., 'args': [...]}` (from top_candidates) or None.\n"
            "  - 'evaluator_source': optional Python script for harness/evaluators/score.py reading `inputs`\n"
            "    (keys: dev_accuracy, mean_budget_spent, budget, mean_confidence, mean_surprise,\n"
            "    bound_violations, sandbox_errors) and assigning `return_value` as a float in [0.0, 1.0].\n"
            "Security rules: use ONLY safe pure Python and stdlib math/statistics/collections.\n"
            "NEVER import os/sys/socket/subprocess/io or use eval/exec/open/getattr/format_map/dunders."
        )
    else:
        sys_msg = (
            "You are proposing a bounded hyperparameter mutation for an active-inference "
            "cognitive harness experiencing Ashby essential-variable stress. "
            "Reply ONLY with a JSON object containing optional keys "
            "'efe_params', 'memory_params', 'transfer_params', 'mesh' with numeric/bool overrides."
        )

    user_payload = {
        "stress_reasons": list(stress_reasons),
        "violations": list(violations),
        "rolling_metrics": rolling_metrics,
        "current": current_config,
    }
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": _json.dumps(user_payload, indent=2, sort_keys=True)},
    ]
