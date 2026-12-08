"""v0.9.0 WP1 tests: rank-1 exact witnesses, closed-form compiled BP, dynamic outer-cell EIG,
and ceiling-aware TOOL_LARGE_CARRIER_HUNTER.
"""

from __future__ import annotations

import math

from prometheus.core import (
    TOOL_LARGE_CARRIER_HUNTER,
    CognitiveAgent,
    ExperimentAction,
    FactoredBayesianBackend,
    RestrictedWorld,
    validate_code_artifact,
)
from prometheus.core.factored_inference import _CompiledFactorGraph, _active_factors, run_algebraic_bp
from prometheus.core.harness_loader import run_harness_tool
from prometheus.lab import TIER3_LAW_NAMES, Tier3World
from prometheus.lab.laws import LAW_NAMES


def test_compiled_bp_matches_brute_force_on_all_14_tier3_laws():
    """Closed-form 2-var and 3-var factor messages match generic factor enumeration."""
    factors = _active_factors(TIER3_LAW_NAMES, n=5)
    logits = [0.9, -0.4, 1.3, 0.7, -1.1, 0.5, 0.8, 1.0, 0.3, -0.2, 0.6, -0.5, 1.2, 0.4]

    # Compare compiled fast path against generic fallback (kind=2 / kind=5)
    fast_graph = _CompiledFactorGraph(len(TIER3_LAW_NAMES), factors)
    fast_margs = fast_graph.run(logits, n_iters=16, damping=0.5)

    generic_graph = _CompiledFactorGraph(len(TIER3_LAW_NAMES), factors)
    generic_graph.factors = tuple(
        (2 if len(scope) == 2 else 5, scope, forb)
        for _kind, scope, forb in generic_graph.factors
    )
    ref_margs = generic_graph.run(logits, n_iters=16, damping=0.5)

    assert isinstance(fast_margs, list) and isinstance(ref_margs, list)
    for k, name in enumerate(TIER3_LAW_NAMES):
        assert math.isclose(fast_margs[k], ref_margs[k], abs_tol=1e-9), (
            f"Compiled BP mismatch on {name}: {fast_margs[k]} vs {ref_margs[k]}"
        )


def test_rank1_witness_evaluators_match_direct_sums_to_machine_precision():
    """O(n) rank-1 exact witness formulas match direct O(n^2)/O(n^3) sums to < 1e-12."""
    be = FactoredBayesianBackend(law_names=TIER3_LAW_NAMES)
    syms = ["a", "b", "c", "d", "e"]
    be.reset(syms, noise=0.05, combine_cost=1.0, transform_cost=0.5)

    # Observe a realistic mixture of cells (some 1x, some 2x, some contested)
    obs = [
        ("combine", ("a", "a"), "b"),
        ("combine", ("a", "b"), "c"),
        ("combine", ("b", "c"), "d"),
        ("combine", ("b", "a"), "c"),
        ("combine", ("c", "d"), "e"),
        ("combine", ("c", "d"), "a"),
        ("combine", ("a", "c"), "d"),
        ("combine", ("b", "d"), "e"),
        ("transform", ("a",), "b"),
        ("transform", ("b",), "c"),
        ("transform", ("c",), "a"),
    ]
    for kind, args, res in obs:
        be.observe(ExperimentAction(kind, args, 1.0 if kind == "combine" else 0.5), res)

    p_op, p_f = be._all_posteriors()
    dec_op, dec_f, row_sum, col_sum, tot_sum, f_sum = be._build_table_aggregates(p_op, p_f)

    for a, b, c in ((0, 1, 2), (1, 2, 3), (0, 0, 1), (2, 1, 4)):
        fast = be._eval_assoc_bf(p_op, a, b, c, dec_op=dec_op, row_sum=row_sum, col_sum=col_sum)
        direct = be._eval_assoc_bf(p_op, a, b, c)
        assert math.isclose(fast, direct, rel_tol=1e-12, abs_tol=1e-12)

    for a, b, c, d in ((0, 1, 2, 3), (1, 0, 2, 3), (0, 2, 1, 3)):
        fast = be._eval_medial_bf(
            p_op, a, b, c, d, be._op_obs_total,
            dec_op=dec_op, row_sum=row_sum, col_sum=col_sum, tot_sum=tot_sum,
        )
        direct = be._eval_medial_bf(p_op, a, b, c, d, be._op_obs_total)
        assert math.isclose(fast, direct, rel_tol=1e-12, abs_tol=1e-12)

    for a, b in ((0, 1), (1, 2), (2, 0), (0, 3)):
        fast_h = be._eval_fhomo_bf(
            p_op, p_f, a, b,
            dec_op=dec_op, dec_f=dec_f, row_sum=row_sum, col_sum=col_sum, tot_sum=tot_sum, f_sum=f_sum,
        )
        direct_h = be._eval_fhomo_bf(p_op, p_f, a, b)
        assert math.isclose(fast_h, direct_h, rel_tol=1e-12, abs_tol=1e-12)

        fast_a = be._eval_fanti_bf(
            p_op, p_f, a, b,
            dec_op=dec_op, dec_f=dec_f, row_sum=row_sum, col_sum=col_sum, tot_sum=tot_sum, f_sum=f_sum,
        )
        direct_a = be._eval_fanti_bf(p_op, p_f, a, b)
        assert math.isclose(fast_a, direct_a, rel_tol=1e-12, abs_tol=1e-12)


def test_dynamic_outer_cell_eig_sees_left_alternative_completion():
    """Once (a,a)->u and (a,b)->v are observed, outer cells (u,b) and (a,v) get positive EIG."""
    be = FactoredBayesianBackend(law_names=("left_alternative",))
    syms = ["s0", "s1", "s2", "s3", "s4"]
    be.reset(syms, noise=0.05, combine_cost=1.0, transform_cost=0.5)
    # Observe (s0, s0) -> s2 and (s0, s1) -> s3, plus outer (s2, s1) -> s4
    be.observe(ExperimentAction("combine", ("s0", "s0"), 1.0), "s2")
    be.observe(ExperimentAction("combine", ("s0", "s1"), 1.0), "s3")
    be.observe(ExperimentAction("combine", ("s2", "s1"), 1.0), "s4")

    scores = be.score_actions(20.0)
    by_args = {s.action.args: s for s in scores if s.action.kind == "combine"}
    # Outer cell (s0, s3) completes (s0*s0)*s1 == s0*(s0*s1) and MUST have positive law EIG
    assert by_args[("s0", "s3")].law_eig_bits > 0.05
    # Unrelated fresh cell (s4, s4) has near-zero left_alternative EIG
    assert by_args[("s0", "s3")].law_eig_bits > by_args[("s4", "s4")].law_eig_bits


def test_large_carrier_hunter_uses_safe_budget_before_090_ceiling():
    ok, reasons = validate_code_artifact(TOOL_LARGE_CARRIER_HUNTER, "tool", run_smoke_test=True)
    assert ok, reasons

    # At budget_fraction=0.85 with high remaining EIG (0.22), do NOT stop prematurely (35/40 <= 0.90)
    keep_going = {
        "symbols": ["a", "b", "c", "d", "e", "f", "g", "h"],
        "budget": 40.0,
        "remaining_budget": 6.0,
        "budget_fraction": 0.85,
        "noise": 0.05,
        "effective_noise": 0.05,
        "burst_probability": 0.05,
        "top_identity_symbol": "a",
        "observed_unary_count": 8,
        "observed_binary_count": 28,
        "observations_used": 36,
        "recent_max_surprise": 0.3,
        "entropy_bits": 1.1,
        "min_law_confidence": 0.60,
        "mean_law_confidence": 0.88,
        "law_probs": {
            "commutative": 0.95, "associative": 0.60, "has_identity": 0.99,
            "has_inverses": 0.88, "idempotent": 0.01, "f_involution": 0.01,
            "f_homomorphism": 0.01, "f_bijective": 0.01,
        },
        "top_candidates": [
            {"kind": "combine", "args": ["b", "c"], "cost": 1.0, "efe": -0.70, "law_eig_bits": 0.22, "cell_eig_bits": 0.30, "efe_per_cost": 0.22, "obs_count": 0.0},
        ],
    }
    res_go = run_harness_tool(TOOL_LARGE_CARRIER_HUNTER, keep_going)
    assert res_go.error is None
    assert not (isinstance(res_go.return_value, dict) and res_go.return_value.get("stop") is True)

    # At budget_fraction=0.90 (projected 0.925 > 0.90), stop cleanly before breaching EssentialBounds
    at_ceiling = dict(keep_going)
    at_ceiling.update({"remaining_budget": 4.0, "budget_fraction": 0.90})
    res_stop = run_harness_tool(TOOL_LARGE_CARRIER_HUNTER, at_ceiling)
    assert res_stop.error is None
    assert isinstance(res_stop.return_value, dict) and res_stop.return_value.get("stop") is True

    # When all unary laws are settled (<0.04 or >0.96), do NOT steal binary probes for unary coverage
    unary_settled = dict(keep_going)
    unary_settled.update({
        "budget_fraction": 0.30,
        "remaining_budget": 28.0,
        "observed_unary_count": 3,
        "top_candidates": [
            {"kind": "combine", "args": ["b", "c"], "cost": 1.0, "efe": -0.90, "law_eig_bits": 0.30, "cell_eig_bits": 0.30, "efe_per_cost": 0.30, "obs_count": 0.0},
            {"kind": "transform", "args": ["d"], "cost": 0.5, "efe": -0.82, "law_eig_bits": 0.05, "cell_eig_bits": 0.28, "efe_per_cost": 0.10, "obs_count": 0.0},
        ],
    })
    res_u = run_harness_tool(TOOL_LARGE_CARRIER_HUNTER, unary_settled)
    assert res_u.error is None
    assert res_u.return_value != {"kind": "transform", "args": ["d"]}
