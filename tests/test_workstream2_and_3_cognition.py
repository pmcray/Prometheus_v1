"""Workstreams 2 & 3 tests: Friston-gated transfer probes, sandboxed tool homeostatic
early-stop with safety guards, and closed-loop Proof-Guided Active Verification.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from prometheus.common.eventlog import EventLog, read_log, verify_log
from prometheus.core import (
    AssemblyMemory,
    CognitiveAgent,
    ExperimentAction,
    Formalizer,
    LoadedHarness,
    Observation,
    RestrictedWorld,
    StructuralAnalogyTransfer,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    suggest_witness_confirmation_probes,
    validate_code_artifact,
)
from prometheus.lab import HiddenLawWorld
from prometheus.lab.laws import LAW_NAMES


# ---------------------------------------------------------------------------
# Workstream 2: Sandboxed strategy tool early-stop & safety guards
# ---------------------------------------------------------------------------

def test_validate_code_artifact_accepts_valid_stop_and_rejects_bad_stop():
    good_stop = 'return_value = {"stop": True, "reason": "budget_guard"}\n'
    ok, reasons = validate_code_artifact(good_stop, "tool", run_smoke_test=True)
    assert ok is True, reasons

    bad_stop = 'return_value = {"stop": "yes", "reason": 123}\n'
    ok2, reasons2 = validate_code_artifact(bad_stop, "tool", run_smoke_test=True)
    assert ok2 is False
    assert any("invalid action spec" in r for r in reasons2)


def test_redteam_tool_cannot_prematurely_abort_at_step_zero():
    """Protected safety guard blocks a malicious/buggy tool that always requests stop=True."""
    hostile_stop_tool = 'return_value = {"stop": True, "reason": "sabotage_step0"}\n'
    h = dataclasses.replace(
        LoadedHarness(),
        tool_source=hostile_stop_tool,
        mesh=dataclasses.replace(LoadedHarness().mesh, use_tool_hook=True),
    )
    agent = CognitiveAgent(harness=h, rng_seed=0)
    w = HiddenLawWorld(seed=10, noise=0.05, budget=500.0)
    res = agent.run_episode(w, learn=False)
    # Must NOT abort before minimum observations (>= max(4, n))
    assert res.observations_used >= max(4, w.symbols.__len__())
    assert res.metrics.sandbox_errors == 0


def test_budget_efficiency_scheduler_reduces_tight_budget_violations():
    h = dataclasses.replace(
        LoadedHarness(),
        tool_source=TOOL_BUDGET_EFFICIENCY_SCHEDULER,
        mesh=dataclasses.replace(LoadedHarness().mesh, use_tool_hook=True),
    )
    agent = CognitiveAgent(harness=h, rng_seed=600)
    viols = 0
    correct = 0
    total = 0
    for idx, s in enumerate([600, 601, 602, 603, 604, 605]):
        w = HiddenLawWorld(seed=s, noise=0.05, budget=25.0)
        res = agent.run_episode(w, learn=False, episode_idx=idx)
        assert res.metrics.sandbox_errors == 0
        if res.metrics.budget_fraction > 0.85:
            viols += 1
        gt = w.ground_truth()
        correct += sum(res.claims[k] == v for k, v in gt.items())
        total += len(gt)
    assert correct / total >= 0.90
    # Homeostatic budget guard should keep tight-budget violations well below 100%
    assert viols <= 3


# ---------------------------------------------------------------------------
# Workstream 3: Closed-loop Proof-Guided Active Verification
# ---------------------------------------------------------------------------

def test_suggest_witness_confirmation_probes_targets_unconfirmed_cells():
    syms = ["ka", "lu", "mo", "ni"]
    # Single observation of op(ka, lu)=mo and op(lu, ka)=ni -> unconfirmed witness for commutative!
    single_obs = [
        Observation(0, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.2),
        Observation(1, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.2),
    ]
    claims = {k: False for k in LAW_NAMES}
    claims["commutative"] = True

    probes = suggest_witness_confirmation_probes(
        syms, single_obs, claims, min_count=2, min_agreement=0.75, max_probes=4
    )
    assert len(probes) == 2
    assert {(p.kind, p.args) for p in probes} == {
        ("combine", ("ka", "lu")),
        ("combine", ("lu", "ka")),
    }

    # Once both cells are confirmed with >=2 agreeing observations, no further probes needed
    confirmed_obs = [
        *single_obs,
        Observation(2, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(3, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
    ]
    probes2 = suggest_witness_confirmation_probes(
        syms, confirmed_obs, claims, min_count=2, min_agreement=0.75, max_probes=4
    )
    assert probes2 == []


def test_cognitive_agent_closed_loop_active_verification_live_lean4(tmp_path: Path):
    log = EventLog(tmp_path / "agent.jsonl")
    form = Formalizer(lean_compat="4.34", event_log=log)
    agent = CognitiveAgent(
        formalizer=form,
        active_verify_max_probes=4,
        active_verify_lean=True,
        event_log=log,
        rng_seed=7,
    )
    w = HiddenLawWorld(seed=7, noise=0.05, budget=500.0)
    res = agent.run_episode(w, learn=False, episode_idx=0)
    assert res.formal_verified is True
    assert res.formal_certificate is not None
    assert res.formal_certificate["verified"] is True
    gt = w.ground_truth()
    assert res.claims == gt
    vr = verify_log(tmp_path / "agent.jsonl")
    assert vr.ok is True
    kinds = [rec["kind"] for rec in read_log(tmp_path / "agent.jsonl")]
    assert "formal_proof" in kinds
    assert "cognitive_episode" in kinds


def test_redteam_active_verification_respects_markov_blanket_and_budget():
    """Active verification works strictly through RestrictedWorld and never exceeds budget."""
    form = Formalizer(lean_compat="4.34")
    agent = CognitiveAgent(
        formalizer=form,
        active_verify_max_probes=4,
        active_verify_lean=False,
        rng_seed=11,
    )
    raw_world = HiddenLawWorld(seed=11, noise=0.10, budget=25.0)
    blanket = RestrictedWorld(raw_world)
    res = agent.run_episode(blanket, learn=False)
    assert res.budget_spent <= 25.0 + 1e-9
    assert res.formal_certificate is not None
    assert res.seed is None  # RestrictedWorld hides seed/ground_truth
