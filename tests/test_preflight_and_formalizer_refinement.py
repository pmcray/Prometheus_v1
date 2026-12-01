"""Tests for Formalizer claim refinement, structured LLM strategy synthesis,
and the prometheus-preflight CLI + Observatory multi-run cockpit verification.
"""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.common.eventlog import EventLog
from prometheus.core import (
    AshbyProposer,
    ExperimentAction,
    Formalizer,
    LoadedHarness,
    Observation,
    StressDiagnosis,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    build_strategy_synthesis_messages,
)
from prometheus.lab import HiddenLawWorld, prover_lean_project_dir
from prometheus.lab.laws import LAW_NAMES
from prometheus.observatory import collect_snapshot, render_dashboard_html
from prometheus.preflight import main as preflight_main, run_preflight


def test_formalizer_refines_confirmed_contradicted_claims_and_ignores_single_noise_hits():
    """formalize_and_refine flips contradicted positive claims ONLY with repeated witness confirmation."""
    syms = ["ka", "lu", "mo", "ni"]

    # Case 1: Single observation only (could be a noise outlier!) -> must NOT flip!
    single_obs = [
        Observation(0, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(1, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
    ]
    claims = {k: False for k in LAW_NAMES}
    claims["commutative"] = True

    form = Formalizer(lean_compat="4.34")
    refined1, flipped1, _cert1 = form.formalize_and_refine(
        symbols=syms, observations=single_obs, claims=claims, verify=False, min_witness_count=2
    )
    assert flipped1 == ()
    assert refined1["commutative"] is True

    # Case 2: Repeated high-agreement witness (>= 2 obs on both cells) -> flips & verifies in Lean 4!
    confirmed_obs = [
        Observation(0, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(1, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(2, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
        Observation(3, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
    ]
    refined2, flipped2, cert2 = form.formalize_and_refine(
        symbols=syms, observations=confirmed_obs, claims=claims, verify=True, min_witness_count=2
    )
    assert flipped2 == ("commutative",)
    assert refined2["commutative"] is False
    assert cert2.verified is True, cert2.lean_error
    assert "commutative" in cert2.refuted_laws
    assert cert2.contradicted_claims == ()


def test_build_strategy_synthesis_messages_and_rejection_reason_tracking():
    """AshbyProposer uses structured strategy synthesis prompts and tracks rejection reasons."""
    msgs = build_strategy_synthesis_messages(
        stress_reasons=("HIGH_BUDGET",),
        violations=("budget_fraction=0.95 > 0.85",),
        rolling_metrics={"mean_budget_fraction": 0.95},
        current_config={"efe_params": {}},
        enable_code_mutations=True,
    )
    assert len(msgs) == 2
    assert "tool_source" in msgs[0]["content"]
    assert "evaluator_source" in msgs[0]["content"]
    assert "top_candidates" in msgs[0]["content"]

    class _BadClient:
        def chat_json(self, messages):
            return {"tool_source": "import socket; return_value = None"}

    proposer = AshbyProposer(client=_BadClient(), enable_code_mutations=True)  # type: ignore[arg-type]
    cands = dict(proposer.generate_candidates(LoadedHarness(), StressDiagnosis(True, ("HIGH_BUDGET",))))
    assert "llm_refinement" not in cands
    assert len(proposer.last_llm_rejection_reasons) >= 1

    class _GoodClient:
        def chat_json(self, messages):
            return {"tool_source": TOOL_BUDGET_EFFICIENCY_SCHEDULER}

    good_prop = AshbyProposer(client=_GoodClient(), enable_code_mutations=True)  # type: ignore[arg-type]
    good_cands = dict(good_prop.generate_candidates(LoadedHarness(), StressDiagnosis(True, ("HIGH_BUDGET",))))
    assert "llm_refinement" in good_cands
    assert good_prop.last_llm_rejection_reasons == []


def test_preflight_cli_and_observatory_full_cockpit(tmp_path, capsys):
    """prometheus-preflight passes on the repo and validates a synthetic multi-run Observatory cockpit."""
    # Build synthetic run-001 + run-002 exchange
    prom = tmp_path / "prom"
    ex1 = prom / "run-001"
    ex2 = prom / "run-002"
    for ex in (ex1, ex2):
        (ex / "logs").mkdir(parents=True)
        (ex / "proposals").mkdir(parents=True)
        (ex / "approvals").mkdir(parents=True)

    alog = EventLog(ex1 / "logs" / "agent.jsonl")
    alog.append("formal_proof", {
        "seed": 10, "n": 4, "op_coverage": 1.0, "f_coverage": 1.0,
        "lean_compat": "4.9", "verified": True, "n_proved": 5, "n_refuted": 3,
        "n_unverified": 0, "n_counterexamples": 3, "contradicted_claims": [],
        "lean_source_sha256": "b" * 64, "latency_s": 0.4,
    })
    (prom / "prover_goedel-prover-v2-8b.json").write_text(json.dumps({
        "model_name": "goedel-prover-v2-8b",
        "lean_toolchain": "leanprover/lean4:v4.9.0",
        "use_mathlib": True,
        "prove_mode": "per_theorem",
        "repair_rounds": 2,
        "attempts_per_world": 2,
        "results": {
            "0": {
                "seed": 0, "family": "cyclic", "proved": True, "latency_s": 4.5,
                "theorems_proved": 9, "theorems_total": 9, "repairs_used": 1,
            }
        },
    }), encoding="utf-8")

    snap = collect_snapshot(ex1, prometheus_dir=prom)
    assert snap["prover_bakeoff"][0]["use_mathlib"] is True
    assert snap["prover_bakeoff"][0]["prove_mode"] == "per_theorem"
    assert snap["prover_bakeoff"][0]["mean_theorem_pass_rate"] == 1.0
    html_doc = render_dashboard_html(snap)
    assert "+Mathlib" in html_doc
    assert "[per_theorem]" in html_doc
    assert "thm 100.0%" in html_doc

    rc = preflight_main(["--skip-lean", "--exchange", str(ex1), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    by_name = {c["name"]: c for c in out["checks"]}
    assert by_name["version_parity"]["ok"] is True
    assert by_name["colab_notebook"]["ok"] is True
    assert by_name["rclone_sync_script"]["ok"] is True
    assert by_name["model_pins"]["ok"] is True
    assert by_name["exchange_snapshot"]["ok"] is True
