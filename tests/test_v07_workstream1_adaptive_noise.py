"""Tests for v0.7.0 Workstream 1: Online Bayesian adaptive noise estimation &
multi-cell changepoint separation in ExactBayesianBackend.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import ExperimentAction, RestrictedWorld
from prometheus.core.harness_loader import HarnessValidationError, LoadedHarness, load_harness
from prometheus.core.inference import EFEParams, ExactBayesianBackend
from prometheus.core.memory import AssemblyMemory
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.stress_worlds import Tier2StressWorld, run_double_law_shift_episode
from prometheus.lab.world import HiddenLawWorld


def test_adaptive_noise_disabled_preserves_exact_gen0_calibration():
    """Default adaptive_noise=False leaves exact stationary calibration unchanged."""
    be = ExactBayesianBackend(EFEParams(noise_floor=1e-6, adaptive_noise=False))
    syms = ["ka", "lu", "mo", "ne", "pi"]
    be.reset(syms, noise=0.05)

    act = ExperimentAction("combine", ("ka", "lu"), 1.0)
    be.observe(act, "mo")
    be.observe(act, "ne")  # repeat disagreement
    assert math.isclose(be.effective_noise, 0.05, rel_tol=1e-9)
    assert be.noise_updates == 0


def test_adaptive_noise_rises_on_repeat_disagreements_and_softens_posteriors():
    """Online noise estimator increases effective_noise on bursty repeat disagreements
    and retroactively softens single-sample cell posteriors."""
    be = ExactBayesianBackend(
        EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5, adaptive_noise_max=0.45)
    )
    syms = ["ka", "lu", "mo", "ne", "pi", "ro", "sa"]
    be.reset(syms, noise=0.05)
    assert math.isclose(be.effective_noise, 0.05, rel_tol=1e-9)

    # Observe one single-sample cell first
    single_act = ExperimentAction("combine", ("ka", "ka"), 1.0)
    be.observe(single_act, "ka")
    q_before = be._op_q[0][0][0]
    assert q_before > 0.94

    # Now observe noisy repeat disagreements on other cells
    for idx, pair in enumerate([("ka", "lu"), ("lu", "mo"), ("mo", "ne"), ("ne", "pi")]):
        act = ExperimentAction("combine", pair, 1.0)
        be.observe(act, syms[idx])
        be.observe(act, syms[(idx + 1) % len(syms)])

    assert be.noise_updates >= 1
    assert be.effective_noise > 0.18
    # Retroactive posterior softening: single-sample cell is no longer overconfident
    q_after = be._op_q[0][0][0]
    assert q_after < q_before - 0.08


def test_changepoint_ignores_intervening_unobserved_cells_and_requires_distinct_cells():
    """Multi-cell changepoint detection:
    1) A single cell disagreeing repeatedly does NOT trigger a global shift wipe when
       changepoint_min_distinct_cells=2.
    2) Two distinct previously-confirmed cells mismatching DOES trigger global shift decay
       even when unobserved cells are probed in between (critical for n=7,8 carriers).
    """
    be = ExactBayesianBackend(
        EFEParams(
            forgetting_factor=0.65,
            adaptive_noise=True,
            changepoint_min_distinct_cells=2,
        )
    )
    syms = ["a", "b", "c", "d", "e", "f", "g"]
    be.reset(syms, noise=0.05)

    # Confirm two cells (a,a) and (b,b)
    act_aa = ExperimentAction("combine", ("a", "a"), 1.0)
    act_bb = ExperimentAction("combine", ("b", "b"), 1.0)
    for _ in range(3):
        be.observe(act_aa, "a")
        be.observe(act_bb, "b")
    assert be.shift_decay_count == 0

    # Repeated mismatch on ONLY ONE cell (a,a) -> should NOT wipe table
    be.observe(act_aa, "c")
    assert be.shift_decay_count == 0

    # Probe several UNOBSERVED cells in between (must not erase shift evidence!)
    be.observe(ExperimentAction("combine", ("c", "d"), 1.0), "e")
    be.observe(ExperimentAction("combine", ("d", "e"), 1.0), "f")
    be.observe(ExperimentAction("combine", ("e", "f"), 1.0), "g")
    assert be.shift_decay_count == 0

    # Now second DISTINCT confirmed cell (b,b) mismatches -> triggers global decay!
    be.observe(act_bb, "d")
    assert be.shift_decay_count == 1
    # Adaptive noise resets back to nominal after a detected law shift
    assert math.isclose(be.effective_noise, 0.05, rel_tol=1e-6)


def test_harness_loader_validates_adaptive_noise_params(tmp_path: Path):
    hdir = tmp_path / "harness"
    mp = hdir / "memory_params"
    mp.mkdir(parents=True)
    (mp / "efe_params.json").write_text(
        json.dumps(
            {
                "adaptive_noise": True,
                "adaptive_noise_prior_strength": 4.0,
                "adaptive_noise_max": 0.40,
                "changepoint_min_distinct_cells": 3,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_harness(hdir)
    assert loaded.efe_params.adaptive_noise is True
    assert loaded.efe_params.adaptive_noise_prior_strength == 4.0
    assert loaded.efe_params.adaptive_noise_max == 0.40
    assert loaded.efe_params.changepoint_min_distinct_cells == 3

    # Reject invalid types/ranges (bool as float, out-of-range max, invalid distinct cells)
    (mp / "efe_params.json").write_text(
        json.dumps({"adaptive_noise": "yes"}), encoding="utf-8"
    )
    with pytest.raises(HarnessValidationError):
        load_harness(hdir)

    (mp / "efe_params.json").write_text(
        json.dumps({"adaptive_noise_max": 0.99}), encoding="utf-8"
    )
    with pytest.raises(HarnessValidationError):
        load_harness(hdir)

    (mp / "efe_params.json").write_text(
        json.dumps({"changepoint_min_distinct_cells": 0}), encoding="utf-8"
    )
    with pytest.raises(HarnessValidationError):
        load_harness(hdir)


def test_adaptive_noise_improves_tier2_bursty_and_double_shift():
    """End-to-end check on Tier-2 bursty noise and double law shift behind RestrictedWorld."""
    h_adapt = LoadedHarness(
        efe_params=EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5)
    )
    h_static = LoadedHarness()

    w1 = Tier2StressWorld(
        seed=603, noise=0.05, budget=60.0,
        noise_burst_prob=0.25, noise_burst_rate=0.35, noise_burst_len=4,
    )
    gt = w1.ground_truth()
    r1 = CognitiveAgent(harness=h_adapt, rng_seed=603).run_episode(RestrictedWorld(w1), learn=False)
    hits_adapt = sum(r1.claims[k] == gt[k] for k in LAW_NAMES)

    w2 = Tier2StressWorld(
        seed=603, noise=0.05, budget=60.0,
        noise_burst_prob=0.25, noise_burst_rate=0.35, noise_burst_len=4,
    )
    r2 = CognitiveAgent(harness=h_static, rng_seed=603).run_episode(RestrictedWorld(w2), learn=False)
    hits_static = sum(r2.claims[k] == gt[k] for k in LAW_NAMES)
    assert hits_adapt >= hits_static

    # Double law shift on Tier-2 with forgetting_factor=0.65 recovers cleanly
    h_forget = LoadedHarness(efe_params=EFEParams(forgetting_factor=0.65))
    res = run_double_law_shift_episode(
        600,
        shift_seed_1=1400,
        shift_seed_2=1500,
        agent_factory=lambda: CognitiveAgent(harness=h_forget, memory=AssemblyMemory(), rng_seed=600),
        budget=180.0,
        max_steps_per_phase=30,
        tier2=True,
    )
    assert res["mean_post_shift_acc"] >= 0.75


def test_adaptive_noise_no_regression_on_tier1_standard():
    h_adapt = LoadedHarness(
        efe_params=EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5)
    )
    hits = 0
    total = 0
    for s in (600, 601, 602, 603):
        w = HiddenLawWorld(seed=s, noise=0.05, budget=500.0)
        gt = w.ground_truth()
        res = CognitiveAgent(harness=h_adapt, rng_seed=s).run_episode(RestrictedWorld(w), learn=False)
        hits += sum(res.claims[k] == gt[k] for k in LAW_NAMES)
        total += len(LAW_NAMES)
    assert hits / total >= 0.96
