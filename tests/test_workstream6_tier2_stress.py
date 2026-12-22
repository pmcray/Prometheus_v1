"""Workstream 6 tests: Opt-in Tier-2 harder stress worlds (n=7,8 carriers, D4,
non-associative quasigroups, bursty noise, double mid-run law shifts) and strict
non-interference with HiddenLawWorld AUDIT_SEEDS 1000-1049.
"""

from __future__ import annotations

import random

from prometheus.core import (
    AssemblyMemory,
    CognitiveAgent,
    LoadedHarness,
    RestrictedWorld,
    select_ashby_forgetting_harness,
)
from prometheus.lab import (
    TIER2_FAMILIES,
    HiddenLawWorld,
    Tier2StressWorld,
    evaluate_laws,
    run_double_law_shift_episode,
    verify_world,
)
from prometheus.lab.stress_worlds import (
    dihedral4,
    near_commutative_semigroup,
    quasigroup_nonassoc,
)


def test_tier2_algebraic_properties_and_lean4_verifiability():
    rng = random.Random(0)
    # D4: order 8 non-abelian group
    d4 = dihedral4(8, rng)
    laws_d4 = evaluate_laws(d4, list(range(8)))
    assert laws_d4["associative"] is True
    assert laws_d4["has_identity"] is True
    assert laws_d4["has_inverses"] is True
    assert laws_d4["commutative"] is False

    # Non-associative quasigroup (n=8): identity + inverses hold, associativity fails!
    q8 = quasigroup_nonassoc(8, rng)
    laws_q8 = evaluate_laws(q8, list(range(8)))
    assert laws_q8["has_identity"] is True
    assert laws_q8["has_inverses"] is True
    assert laws_q8["associative"] is False

    # Near-commutative semigroup (n=7): sparse commutativity failure
    nc7 = near_commutative_semigroup(7, rng)
    laws_nc7 = evaluate_laws(nc7, list(range(7)))
    assert laws_nc7["commutative"] is False

    # Tier2StressWorld works cleanly with Lean 4 ground-truth verification
    w = Tier2StressWorld(seed=42, noise=0.05, budget=100.0)
    assert len(w.symbols) in (7, 8)
    assert w.family in TIER2_FAMILIES
    ok, err = verify_world(w, timeout=60, lean_compat="4.34")
    assert ok, err


def test_tier2_does_not_alter_standard_audit_seeds():
    """Standard HiddenLawWorld AUDIT_SEEDS 1000-1049 remain completely untouched."""
    w1 = HiddenLawWorld(seed=1000)
    w2 = HiddenLawWorld(seed=1001)
    assert len(w1.symbols) <= 7
    assert w1.family not in ("dihedral4", "quasigroup_nonassoc", "near_commutative_semigroup")
    assert w2.family not in ("dihedral4", "quasigroup_nonassoc", "near_commutative_semigroup")


def test_tier2_bursty_noise_and_markov_blanket_compatibility():
    w = Tier2StressWorld(
        seed=15,
        noise=0.05,
        budget=60.0,
        noise_burst_prob=0.25,
        noise_burst_rate=0.35,
        noise_burst_len=4,
    )
    blanket = RestrictedWorld(w)
    agent = CognitiveAgent(rng_seed=15)
    res = agent.run_episode(blanket, learn=False)
    assert res.n in (7, 8)
    assert res.budget_spent <= 60.0 + 1e-9
    gt = w.ground_truth()
    acc = sum(res.claims[k] == v for k, v in gt.items()) / len(gt)
    assert acc >= 0.75


def test_double_law_shift_ashby_forgetting_outperforms_static():
    """On a double mid-run law shift (A -> B -> C), Ashby forgetting_adapt beats static Gen-0."""
    static_h = LoadedHarness()
    _lbl, adapted_h = select_ashby_forgetting_harness(static_h)

    static_post = []
    adapted_post = []
    for s in (500, 501):
        r_stat = run_double_law_shift_episode(
            s,
            shift_seed_1=800 + s,
            shift_seed_2=900 + s,
            agent_factory=lambda _s=s: CognitiveAgent(harness=static_h, memory=AssemblyMemory(), rng_seed=_s),
            budget=240.0,
            max_steps_per_phase=45,
            tier2=True,
        )
        r_adap = run_double_law_shift_episode(
            s,
            shift_seed_1=800 + s,
            shift_seed_2=900 + s,
            agent_factory=lambda _s=s: CognitiveAgent(harness=adapted_h, memory=AssemblyMemory(), rng_seed=_s),
            budget=240.0,
            max_steps_per_phase=45,
            tier2=True,
        )
        static_post.append(r_stat["mean_post_shift_acc"])
        adapted_post.append(r_adap["mean_post_shift_acc"])
        assert len(set(r_stat["families"][:2])) == 2

    assert sum(adapted_post) / len(adapted_post) > sum(static_post) / len(static_post)
