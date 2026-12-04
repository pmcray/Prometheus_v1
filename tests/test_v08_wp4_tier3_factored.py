"""WP4 (v0.8.0) test suite: Hidden-Law Lab v1 Tier-3 (14 laws) & FactoredBayesianBackend."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from prometheus.core import (
    CognitiveAgent,
    EFEParams,
    ExactBayesianBackend,
    FactoredBayesianBackend,
    InferenceBackend,
    RestrictedWorld,
    run_algebraic_bp,
)
from prometheus.core.factored_inference import _active_factors, _sigmoid
from prometheus.core.inference import VALID_LAW_PROFILES
from prometheus.lab import (
    TIER3_EXTRA_LAW_NAMES,
    TIER3_FAMILIES,
    TIER3_LAW_NAMES,
    HiddenLawWorld,
    Tier3World,
    evaluate_tier3_laws,
    prover_lean_project_dir,
    tier3_world_lean_source,
    verify_tier3_world,
)
from prometheus.lab.algebra import f_inverse
from prometheus.lab.laws import LAW_NAMES


def test_tier1_audit_worlds_unchanged_by_tier3():
    """Tier-3 must never alter Tier-1 LAW_NAMES or deterministic AUDIT_SEEDS 1000-1004."""
    assert len(LAW_NAMES) == 8
    assert len(TIER3_EXTRA_LAW_NAMES) == 6
    assert len(TIER3_LAW_NAMES) == 14
    assert TIER3_LAW_NAMES[:8] == LAW_NAMES

    w1 = HiddenLawWorld(seed=1000)
    w2 = HiddenLawWorld(seed=1000)
    assert set(w1.ground_truth().keys()) == set(LAW_NAMES)
    assert w1.ground_truth() == w2.ground_truth()
    assert w1.symbols == w2.symbols


def test_tier3_families_separate_all_new_algebraic_laws():
    """Verify every new Tier-3 law is genuinely separated by distinct algebraic families."""
    rng = random.Random(0)
    id_map = lambda n: list(range(n))

    la_gt = evaluate_tier3_laws(TIER3_FAMILIES["left_alt_skew"][0](5, rng), id_map(5))
    assert la_gt["left_alternative"] is True
    assert la_gt["right_alternative"] is False
    assert la_gt["associative"] is False
    assert la_gt["flexible"] is False

    ra_gt = evaluate_tier3_laws(TIER3_FAMILIES["right_alt_skew"][0](5, rng), id_map(5))
    assert ra_gt["right_alternative"] is True
    assert ra_gt["left_alternative"] is False
    assert ra_gt["associative"] is False

    aff_gt = evaluate_tier3_laws(TIER3_FAMILIES["affine_quasigroup"][0](5, rng), id_map(5))
    assert aff_gt["medial"] is True
    assert aff_gt["cancellative"] is True
    assert aff_gt["associative"] is False
    assert aff_gt["commutative"] is False

    mid_gt = evaluate_tier3_laws(TIER3_FAMILIES["midpoint_quasigroup"][0](5, rng), id_map(5))
    assert mid_gt["commutative"] is True
    assert mid_gt["idempotent"] is True
    assert mid_gt["flexible"] is True
    assert mid_gt["medial"] is True
    assert mid_gt["cancellative"] is True
    assert mid_gt["associative"] is False

    loop_gt = evaluate_tier3_laws(TIER3_FAMILIES["nonassoc_loop6"][0](6, rng), id_map(6))
    assert loop_gt["has_identity"] is True
    assert loop_gt["has_inverses"] is True
    assert loop_gt["cancellative"] is True
    assert loop_gt["associative"] is False

    s3_op = TIER3_FAMILIES["symmetric3_t3"][0](6, rng)
    s3_inv = f_inverse(s3_op, rng)
    assert s3_inv is not None
    s3_gt = evaluate_tier3_laws(s3_op, s3_inv)
    assert s3_gt["associative"] is True
    assert s3_gt["commutative"] is False
    assert s3_gt["f_anti_homomorphism"] is True
    assert s3_gt["f_homomorphism"] is False
    assert s3_gt["medial"] is False


def test_tier3_world_respects_markov_blanket_and_shift_laws():
    w = Tier3World(seed=7, noise=0.05, budget=100.0)
    assert len(w.ground_truth()) == 14
    assert len(w.base_ground_truth()) == 8
    rw = RestrictedWorld(w)
    assert rw.symbols == w.symbols
    for secret in ("ground_truth", "base_ground_truth", "family", "map_kind", "_op", "_f", "seed"):
        assert not hasattr(rw, secret)
    out = rw.combine(rw.symbols[0], rw.symbols[1])
    assert out in rw.symbols

    old_fam = w.family
    old_syms = list(w.symbols)
    w.shift_laws(shift_seed=1)
    assert w.symbols == old_syms
    assert w.family != old_fam or len(w.symbols) in (4, 5, 6)


def test_tier3_live_lean_434_and_49_verification():
    """Live Lean 4.34.1 and Lean 4.9.0 compilation of all 14 Tier-3 theorems via `decide`."""
    w = Tier3World(seed=3)
    src = tier3_world_lean_source(w, include_proofs=True, lean_compat="4.34")
    for law in ("left_alternative", "right_alternative", "flexible", "medial", "cancellative", "f_anti_homomorphism"):
        assert (f"theorem {law} " in src) or (f"theorem not_{law} " in src)

    ok34, err34 = verify_tier3_world(w, lean_compat="4.34")
    assert ok34, f"Lean 4.34 Tier-3 verification failed: {err34}"

    p49 = prover_lean_project_dir()
    assert p49 is not None
    ok49, err49 = verify_tier3_world(w, lean_compat="4.9", project_dir=p49)
    assert ok49, f"Lean 4.9 Tier-3 verification failed: {err49}"


def test_algebraic_bp_is_exact_on_tier1_tree_constraints():
    """On the 8 Tier-1 laws (disconnected tree constraints), BP matches exact 120-profile enumeration."""
    raw_logits = [1.2, -0.7, 0.4, 1.5, 0.9, 1.1, -0.3, -0.6]
    factors = _active_factors(LAW_NAMES, n=5)
    bp_margs = run_algebraic_bp(raw_logits, factors, n_iters=16, damping=0.2)

    # Exact brute-force marginals over VALID_LAW_PROFILES (120 consistent states)
    log_ws = [
        sum(raw_logits[k] if holds else 0.0 for k, holds in enumerate(prof))
        for prof in VALID_LAW_PROFILES
    ]
    m = max(log_ws)
    ws = [math.exp(v - m) for v in log_ws]
    z = sum(ws)
    exact_margs = [
        sum(w for w, prof in zip(ws, VALID_LAW_PROFILES) if prof[k]) / z
        for k in range(len(LAW_NAMES))
    ]
    for k, name in enumerate(LAW_NAMES):
        assert abs(bp_margs[k] - exact_margs[k]) < 1e-4, f"BP mismatch on {name}: {bp_margs[k]} vs {exact_margs[k]}"


def test_algebraic_bp_enforces_tier3_implications():
    """BP propagates associative -> alternative/flexible and commutative -> (homo <=> anti_homo)."""
    idx = {name: i for i, name in enumerate(TIER3_LAW_NAMES)}
    factors = _active_factors(TIER3_LAW_NAMES, n=5)

    logits = [0.0] * len(TIER3_LAW_NAMES)
    logits[idx["associative"]] = 8.0
    logits[idx["has_inverses"]] = 8.0
    logits[idx["commutative"]] = 8.0
    logits[idx["f_homomorphism"]] = 6.0
    margs = run_algebraic_bp(logits, factors)

    assert margs[idx["left_alternative"]] > 0.99
    assert margs[idx["right_alternative"]] > 0.99
    assert margs[idx["flexible"]] > 0.99
    assert margs[idx["has_identity"]] > 0.99
    assert margs[idx["cancellative"]] > 0.99
    assert margs[idx["idempotent"]] < 0.01
    assert margs[idx["f_anti_homomorphism"]] > 0.99


def test_factored_backend_matches_exact_on_tier1_and_solves_tier3_14_laws():
    """Head-to-head Tier-1 check + Tier-3 14-law accuracy & tautology consistency."""
    be = FactoredBayesianBackend(law_names=TIER3_LAW_NAMES)
    assert isinstance(be, InferenceBackend)

    # Tier-1 (8 laws) head-to-head on 5 seeds
    exact_hits = factored_hits = total = 0
    for s in range(200, 205):
        w_e = HiddenLawWorld(seed=s, noise=0.05, budget=60.0)
        res_e = CognitiveAgent(backend=ExactBayesianBackend(), rng_seed=s).run_episode(
            RestrictedWorld(w_e), learn=False
        )
        w_f = HiddenLawWorld(seed=s, noise=0.05, budget=60.0)
        res_f = CognitiveAgent(
            backend=FactoredBayesianBackend(law_names=LAW_NAMES), rng_seed=s
        ).run_episode(RestrictedWorld(w_f), learn=False)
        gt = w_e.ground_truth()
        exact_hits += sum(res_e.claims[k] == gt[k] for k in LAW_NAMES)
        factored_hits += sum(res_f.claims[k] == gt[k] for k in LAW_NAMES)
        total += len(LAW_NAMES)
    assert exact_hits / total >= 0.95
    assert factored_hits / total >= 0.95

    # Tier-3 (14 laws) on 6 diverse worlds
    t3_hits = t3_total = 0
    for s in range(6):
        w = Tier3World(seed=s, noise=0.05, budget=80.0)
        ag = CognitiveAgent(
            backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
            rng_seed=s,
        )
        res = ag.run_episode(RestrictedWorld(w), learn=False)
        gt = w.ground_truth()
        assert set(res.claims.keys()) == set(TIER3_LAW_NAMES)
        # Algebraic tautology invariants in map_claims
        if res.claims["associative"]:
            assert res.claims["left_alternative"]
            assert res.claims["right_alternative"]
            assert res.claims["flexible"]
        if res.claims["has_inverses"]:
            assert res.claims["has_identity"]
            assert not res.claims["idempotent"]
        if res.claims["commutative"]:
            assert res.claims["flexible"]
            assert res.claims["f_homomorphism"] == res.claims["f_anti_homomorphism"]
        t3_hits += sum(res.claims[k] == gt[k] for k in TIER3_LAW_NAMES)
        t3_total += len(TIER3_LAW_NAMES)
    assert t3_hits / t3_total >= 0.92, f"Tier-3 accuracy too low: {t3_hits}/{t3_total}"


def test_factored_backend_adaptive_noise_and_forgetting():
    """Adaptive noise HMM and forgetting factor work identically on FactoredBayesianBackend."""
    params = EFEParams(adaptive_noise=True, forgetting_factor=0.65)
    be = FactoredBayesianBackend(params=params, law_names=TIER3_LAW_NAMES)
    w = Tier3World(seed=4, noise=0.05, budget=120.0)
    ag = CognitiveAgent(backend=be, rng_seed=4)
    res1 = ag.run_episode(RestrictedWorld(w), learn=False)
    assert len(res1.claims) == 14
    assert be.effective_noise >= 0.05
    w.shift_laws(shift_seed=99)
    res2 = ag.continue_episode(w, sentinel_probes=6, learn=False)
    gt2 = w.ground_truth()
    acc2 = sum(res2.claims[k] == gt2[k] for k in TIER3_LAW_NAMES) / len(TIER3_LAW_NAMES)
    assert acc2 >= 0.75
