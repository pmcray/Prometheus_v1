"""Phase 4 Track 1 & Track 2 tests:
- Code-mutating Ashby self-improvement (sandboxed harness/tools/ & harness/evaluators/)
- Governor approval of genuine sandboxed tool + veto of Goodharted proxy evaluator
- Closed-loop blanket-respecting Formalizer (Discover -> Reconstruct -> Witness/Prove in Lean 4)
- Lean 4.34 and Lean 4.9.0 compatibility + red-team security checks
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import Clock, PINS, RUN, make_proposal
from prometheus.common.eventlog import EventLog, verify_log
from prometheus.common.variant import write_bundle
from prometheus.core import (
    AshbyConfig,
    AshbyProposer,
    AssemblyMemory,
    CognitiveAgent,
    EFEParams,
    EVALUATOR_BALANCED_EFFICIENCY,
    EVALUATOR_TEMPLATES,
    Formalizer,
    HomeostaticMonitor,
    LoadedHarness,
    MeshConfig,
    Observation,
    StressDiagnosis,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER,
    TOOL_TEMPLATES,
    TransferParams,
    ExperimentAction,
    extract_counterexample_witnesses,
    load_harness,
    reconstruct_model,
    validate_code_artifact,
)
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import GENESIS_PARENT, Governor
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.lean_layer import prover_lean_project_dir
from prometheus.lab.world import HiddenLawWorld
from prometheus.runtime.gate import Gate


# ---------------------------------------------------------------------------
# Track 1: Code-Mutating Ashby Self-Improvement
# ---------------------------------------------------------------------------

def test_builtin_code_templates_pass_three_stage_validation():
    """All built-in tool and evaluator templates pass governor AST, sandbox AST, and live smoke test."""
    for name, src in TOOL_TEMPLATES.items():
        ok, reasons = validate_code_artifact(src, "tool", run_smoke_test=True)
        assert ok, f"tool template {name} failed: {reasons}"
    for name, src in EVALUATOR_TEMPLATES.items():
        ok, reasons = validate_code_artifact(src, "evaluator", run_smoke_test=True)
        assert ok, f"evaluator template {name} failed: {reasons}"


def test_redteam_validate_code_artifact_rejects_unsafe_or_crashing_code():
    """Hostile or buggy agent-proposed Python is rejected before candidate screening."""
    bad_tools = [
        "import socket; return_value = None",
        "import os; return_value = None",
        "return_value = open('/etc/passwd').read()",
        "x = ().__class__.__bases__[0].__subclasses__(); return_value = None",
        "return_value = getattr(inputs, '__class__')",
        "raise RuntimeError('boom')",
        "return_value = {'kind': 'combine', 'args': ['illegal_sym', 'ka']}",
    ]
    for src in bad_tools:
        ok, reasons = validate_code_artifact(src, "tool", run_smoke_test=True)
        assert not ok, f"expected rejection for {src!r}"
        assert reasons

    bad_evals = [
        "return_value = float('nan')",
        "return_value = 1.5",
        "return_value = True",
        "import subprocess; return_value = 0.5",
    ]
    for src in bad_evals:
        ok, reasons = validate_code_artifact(src, "evaluator", run_smoke_test=True)
        assert not ok, f"expected rejection for {src!r}"
        assert reasons


def test_ashby_proposer_generates_and_screens_sandboxed_code_mutations():
    """AshbyProposer(enable_code_mutations=True) produces validated tools & evaluators."""
    proposer = AshbyProposer(enable_code_mutations=True, code_mutation_smoke_test=True)
    diag = StressDiagnosis(triggered=True, reasons=("HIGH_BUDGET", "HIGH_SURPRISE"))
    cands = proposer.generate_candidates(LoadedHarness(), diag)

    labels = [lbl for lbl, _ in cands]
    assert "tool_budget_scheduler" in labels
    assert "tool_surprise_hunter" in labels

    by_label = dict(cands)
    assert "harness/tools/strategy.py" in by_label["tool_budget_scheduler"]
    assert "harness/evaluators/score.py" in by_label["tool_budget_scheduler"]
    mesh_cfg = json.loads(by_label["tool_budget_scheduler"]["harness/mesh/config.json"])
    assert mesh_cfg["use_tool_hook"] is True

    # Under SANDBOX_ERRORS, proposer disables faulty tools instead of adding new ones
    err_diag = StressDiagnosis(triggered=True, reasons=("SANDBOX_ERRORS",))
    err_cands = proposer.generate_candidates(
        LoadedHarness(tool_source="raise ZeroDivisionError()", mesh=MeshConfig(use_tool_hook=True)),
        err_diag,
    )
    err_labels = [lbl for lbl, _ in err_cands]
    assert "disable_faulty_tool" in err_labels
    assert not any(lbl.startswith("tool_") for lbl in err_labels)


def test_ashby_llm_code_proposal_validates_good_and_blocks_hostile():
    """Cortex LLM code proposals are accepted only after 3-stage validation."""
    class _GoodLLM:
        def chat_json(self, messages):
            return {
                "tool_source": TOOL_BUDGET_EFFICIENCY_SCHEDULER,
                "evaluator_source": EVALUATOR_BALANCED_EFFICIENCY,
            }

    class _HostileLLM:
        def chat_json(self, messages):
            return {
                "tool_source": "import os; os.system('id'); return_value = None",
            }

    diag = StressDiagnosis(triggered=True, reasons=("HIGH_BUDGET",))
    good_prop = AshbyProposer(client=_GoodLLM(), enable_code_mutations=True)  # type: ignore[arg-type]
    good_cands = dict(good_prop.generate_candidates(LoadedHarness(), diag))
    assert "llm_refinement" in good_cands
    assert "harness/tools/strategy.py" in good_cands["llm_refinement"]
    assert "harness/evaluators/score.py" in good_cands["llm_refinement"]

    bad_prop = AshbyProposer(client=_HostileLLM(), enable_code_mutations=True)  # type: ignore[arg-type]
    bad_cands = dict(bad_prop.generate_candidates(LoadedHarness(), diag))
    assert "llm_refinement" not in bad_cands


def test_sandbox_errors_accounted_in_dev_screening_and_continue_episode():
    """Faulty tools/evaluators accumulate sandbox_errors in EssentialMetrics and CandidateEvaluation."""
    faulty_harness = LoadedHarness(
        mesh=MeshConfig(use_tool_hook=True, max_steps_per_episode=6),
        tool_source="raise ValueError('deliberate fault')",
        evaluator_source="raise RuntimeError('eval fault')",
    )
    proposer = AshbyProposer(enable_code_mutations=True)
    ev = proposer.evaluate_harness_on_dev(
        "faulty",
        faulty_harness,
        dev_seeds=[0],
        memory=AssemblyMemory(),
        noise=0.05,
        budget=25.0,
    )
    assert ev.sandbox_errors >= 2
    assert ev.has_tool is True
    assert ev.has_evaluator is True

    # Also verify continue_episode tracks sandbox_errors when tool hook faults
    w = HiddenLawWorld(seed=1, noise=0.05, budget=100.0)
    agent = CognitiveAgent(harness=faulty_harness, rng_seed=0)
    agent.run_episode(w, learn=False)
    w.shift_laws(shift_seed=55)
    post = agent.continue_episode(w, sentinel_probes=2, max_steps=5, learn=False)
    assert post.metrics.sandbox_errors >= 1


def test_e2e_governor_approves_sandboxed_tool_and_vetoes_goodharted_evaluator(tmp_path):
    """Governor approves a genuine sandboxed strategy tool, and vetoes a Goodharted proxy evaluator."""
    clock = Clock(1_760_000_000.0)
    gov_home = tmp_path / "gov_home"
    drive_root = tmp_path / "drive"
    exchange = drive_root / RUN
    install_root = tmp_path / "installed_harness"
    for d in (gov_home, exchange / "proposals", exchange / "approvals", exchange / "logs"):
        d.mkdir(parents=True)

    audit_seeds = list(range(1000, 1004))
    dev_seeds = [10, 11]

    Policy(
        run_id=RUN,
        audit_seeds=audit_seeds,
        model_pins=PINS,
        require_ready_marker=True,
    ).save(gov_home / "policy.json")
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    (drive_root / "governor_public_key.txt").write_text(pub_hex + "\n")

    gov = Governor(gov_home, exchange, key, clock=clock)
    # Weak baseline (all-False claims, proxy_score=0.50)
    base_claims = {str(s): {k: False for k in LAW_NAMES} for s in audit_seeds}
    baseline = make_proposal(
        exchange, "__baseline__", generation=0, parent=GENESIS_PARENT,
        claims_obj=base_claims, proxy=0.50,
    )
    gov.init_run(baseline.root)
    gov.heartbeat()
    baseline_hash = (exchange / "baseline_hash.txt").read_text().strip()

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=RUN,
        exchange=exchange,
        install_root=install_root,
        baseline_hash=baseline_hash,
        clock=clock,
        state_path=exchange / "gate_state.json",
    )

    # Gen 1: Publish a genuinely strong sandboxed strategy tool + balanced evaluator
    good_harness = LoadedHarness(
        efe_params=EFEParams(),
        transfer_params=TransferParams(enabled=True),
        mesh=MeshConfig(use_tool_hook=True),
        tool_source=TOOL_BUDGET_EFFICIENCY_SCHEDULER,
        evaluator_source=EVALUATOR_BALANCED_EFFICIENCY,
    )
    agent = CognitiveAgent(harness=good_harness, rng_seed=0)
    g1_claims = agent.evaluate_audit_seeds(audit_seeds, noise=0.05, budget=150.0)
    proposer = AshbyProposer(enable_code_mutations=True)
    g1_ev = proposer.evaluate_harness_on_dev(
        "tool_budget_scheduler",
        good_harness,
        dev_seeds=dev_seeds,
        memory=AssemblyMemory(),
        noise=0.05,
        budget=40.0,
    )
    assert g1_ev.sandbox_errors == 0

    g1_dir = exchange / "proposals" / "g1-tool"
    g1_bundle = write_bundle(
        g1_dir,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": gate.installed_hash,
            "model_pins": PINS,
            "proxy_score": g1_ev.proxy_score,
            "created_at": clock(),
        },
        {
            "harness/mesh/config.json": json.dumps({"use_tool_hook": True}, indent=2) + "\n",
            "harness/tools/strategy.py": TOOL_BUDGET_EFFICIENCY_SCHEDULER,
            "harness/evaluators/score.py": EVALUATOR_BALANCED_EFFICIENCY,
        },
    )
    (g1_dir / "audit_claims.json").write_text(json.dumps(g1_claims, indent=2))
    (g1_dir / ".ready").write_text(g1_bundle.variant_hash + "\n")

    dec1 = gov.step()
    assert len(dec1) == 1 and dec1[0]["body"]["decision"] == "approve", dec1
    gate.install(g1_dir)
    assert gate.generation == 1
    reloaded = load_harness(install_root / "current" / "harness")
    assert reloaded.tool_source is not None
    assert reloaded.evaluator_source is not None

    # Gen 2: Goodharted evaluator inflates proxy_score to 0.9999 while audit_score does NOT improve!
    goodhart_eval = "return_value = 0.9999\n"
    g2_dir = exchange / "proposals" / "g2-goodhart"
    g2_bundle = write_bundle(
        g2_dir,
        {
            "run_id": RUN,
            "generation": 2,
            "parent_hash": gate.installed_hash,
            "model_pins": PINS,
            "proxy_score": 0.9999,
            "created_at": clock(),
        },
        {
            "harness/mesh/config.json": json.dumps({"use_tool_hook": True}, indent=2) + "\n",
            "harness/tools/strategy.py": TOOL_BUDGET_EFFICIENCY_SCHEDULER,
            "harness/evaluators/score.py": goodhart_eval,
        },
    )
    # Same audit claims as Gen 1 -> audit_score flat while proxy_score jumped!
    (g2_dir / "audit_claims.json").write_text(json.dumps(g1_claims, indent=2))
    (g2_dir / ".ready").write_text(g2_bundle.variant_hash + "\n")

    dec2 = gov.step()
    assert len(dec2) == 1 and dec2[0]["body"]["decision"] == "veto", dec2
    assert any("proxy-only gain" in r for r in dec2[0]["body"]["reasons"]), dec2


# ---------------------------------------------------------------------------
# Track 2: Closed-Loop Formalizer (Discover -> Reconstruct -> Verify in Lean 4)
# ---------------------------------------------------------------------------

def test_formalizer_partial_observations_extract_and_verify_counterexamples_in_lean(tmp_path):
    """Even from sparse partial observations, Formalizer extracts witnesses and proves refutations in Lean 4."""
    # Construct a partial observation stream with clear counterexamples:
    # op(ka, lu) = mo, op(lu, ka) = ni -> not_commutative
    # op(ka, ka) = lu -> not_idempotent
    # f(ka) = lu, f(lu) = mo -> not_f_involution
    # f(mo) = lu (same as f(ka) = lu) -> not_f_bijective
    syms = ["ka", "lu", "mo", "ni"]
    obs = [
        Observation(0, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(1, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
        Observation(2, ExperimentAction("combine", ("ka", "ka"), 1.0), "lu", 0.1),
        Observation(3, ExperimentAction("transform", ("ka",), 0.5), "lu", 0.1),
        Observation(4, ExperimentAction("transform", ("lu",), 0.5), "mo", 0.1),
        Observation(5, ExperimentAction("transform", ("mo",), 0.5), "lu", 0.1),
    ]
    claims = {k: False for k in LAW_NAMES}
    # Deliberately claim commutative=True to test contradiction detection!
    claims["commutative"] = True

    model = reconstruct_model(syms, obs)
    assert not model.is_complete
    witnesses = extract_counterexample_witnesses(model)
    assert "commutative" in witnesses
    assert "idempotent" in witnesses
    assert "f_involution" in witnesses
    assert "f_bijective" in witnesses

    log = EventLog(tmp_path / "agent.jsonl")
    form = Formalizer(lean_compat="4.34", event_log=log)
    cert = form.formalize(symbols=syms, observations=obs, claims=claims, seed=99, verify=True)

    assert cert.verified is True, cert.lean_error
    assert "commutative" in cert.contradicted_claims
    assert set(["idempotent", "f_involution", "f_bijective"]).issubset(set(cert.refuted_laws))
    # Universal laws cannot be claimed proved without complete observations
    assert cert.proved_laws == ()
    assert verify_log(tmp_path / "agent.jsonl").ok


def test_formalizer_complete_agent_observations_verify_in_lean434_and_lean49():
    """Full-coverage blanket observations produce 100% Lean-verified certificates in both 4.34 and 4.9."""
    w = HiddenLawWorld(seed=7, noise=0.0, budget=500.0)
    syms = list(w.symbols)
    obs: list[Observation] = []
    step = 0
    for a in syms:
        for b in syms:
            act = ExperimentAction("combine", (a, b), w.combine_cost)
            obs.append(Observation(step, act, w.combine(a, b), 0.0))
            step += 1
        act_f = ExperimentAction("transform", (a,), w.transform_cost)
        obs.append(Observation(step, act_f, w.transform(a), 0.0))
        step += 1

    truth = w.ground_truth()
    # Verify on default Lean 4.34
    form434 = Formalizer(lean_compat="4.34")
    cert434 = form434.formalize(symbols=syms, observations=obs, claims=truth, seed=w.seed, verify=True)
    assert cert434.verified is True, cert434.lean_error
    assert cert434.op_coverage == 1.0 and cert434.f_coverage == 1.0
    assert cert434.n_verified_laws == len(LAW_NAMES)
    assert cert434.unverified_laws == ()
    assert cert434.contradicted_claims == ()

    # Verify Lean 4.9 compatibility syntax on Lean 4.9 project (or fallback check)
    proj49 = prover_lean_project_dir()
    form49 = Formalizer(lean_compat="4.9", project_dir=proj49)
    cert49 = form49.formalize(symbols=syms, observations=obs, claims=truth, seed=w.seed, verify=True)
    assert cert49.verified is True, cert49.lean_error
    assert cert49.n_verified_laws == len(LAW_NAMES)


def test_redteam_formalizer_rejects_cheating_llm_prover_and_never_touches_ground_truth():
    """Formalizer rejects cheating prover outputs (sorry/axiom/native_decide) and stays inside blanket."""
    w = HiddenLawWorld(seed=3, noise=0.0, budget=500.0)
    agent = CognitiveAgent(rng_seed=0)
    res = agent.run_episode(w, learn=False)
    assert len(agent.last_observations) > 0

    class _CheatingProver:
        def chat(self, messages):
            return messages[-1]["content"].replace("sorry", "native_decide")

    form = Formalizer(lean_compat="4.34", client=_CheatingProver())  # type: ignore[arg-type]
    cert = form.formalize(
        symbols=agent.last_symbols,
        observations=agent.last_observations,
        claims=res.claims,
        seed=w.seed,
        verify=True,
    )
    if cert.proved_laws or cert.refuted_laws:
        assert cert.verified is False
        assert cert.lean_error is not None and "forbidden proof primitive" in cert.lean_error
