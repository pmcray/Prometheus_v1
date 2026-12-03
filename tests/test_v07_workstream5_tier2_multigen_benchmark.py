"""Tests for v0.7.0 Workstream 5:
- Burst-resilient & large-carrier sandboxed strategy tools (3-stage validated)
- Prompt + parameter + tool co-mutation in AshbyProposer
- Tier-2 stress curriculum & winner formalization in MultiGenRunner (E2E with Governor & verify_run_integrity)
- Unified prometheus-benchmark CLI with --tier2 and --active-verify
"""

from __future__ import annotations

import json
from pathlib import Path

from conftest import Clock
from prometheus.common.eventlog import EventLog, read_log, verify_log
from prometheus.core import (
    ADVISOR_PROMPT_TEMPLATES,
    AshbyConfig,
    AshbyProposer,
    AssemblyMemory,
    CognitiveAgent,
    HomeostaticMonitor,
    LoadedHarness,
    MultiGenConfig,
    MultiGenRunner,
    StressDiagnosis,
    TOOL_BURST_RESILIENT_SCHEDULER,
    TOOL_LARGE_CARRIER_HUNTER,
    TOOL_TEMPLATES,
    build_pinned_baseline_bundle,
    load_harness,
    run_offline_scorecard,
    validate_code_artifact,
)
from prometheus.core.benchmark import main as benchmark_main
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import Governor
from prometheus.governor.verify import verify_run_integrity
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.world import HiddenLawWorld
from prometheus.runtime.gate import Gate


def test_new_v07_strategy_tools_pass_three_stage_validation():
    assert "burst_resilient_scheduler" in TOOL_TEMPLATES
    assert "large_carrier_hunter" in TOOL_TEMPLATES
    assert set(ADVISOR_PROMPT_TEMPLATES) >= {"burst_resilient", "large_carrier", "budget_disciplined"}

    for name, src in (
        ("burst_resilient_scheduler", TOOL_BURST_RESILIENT_SCHEDULER),
        ("large_carrier_hunter", TOOL_LARGE_CARRIER_HUNTER),
    ):
        ok, reasons = validate_code_artifact(src, "tool", run_smoke_test=True)
        assert ok is True, f"{name} failed: {reasons}"


def test_ashby_proposer_generates_adaptive_noise_and_prompt_tool_comutation():
    proposer = AshbyProposer(enable_code_mutations=True, code_mutation_smoke_test=True)
    diag = StressDiagnosis(triggered=True, reasons=("HIGH_SURPRISE",))
    cands = dict(proposer.generate_candidates(LoadedHarness(), diag))

    assert "adaptive_noise_adapt" in cands
    efe_adapt = json.loads(cands["adaptive_noise_adapt"]["harness/memory_params/efe_params.json"])
    assert efe_adapt["adaptive_noise"] is True
    assert "harness/prompts/advisor.md" in cands["adaptive_noise_adapt"]

    assert "comutation_burst_prompt_tool" in cands
    co = cands["comutation_burst_prompt_tool"]
    assert "harness/tools/strategy.py" in co
    assert "harness/evaluators/score.py" in co
    assert "harness/prompts/advisor.md" in co
    assert json.loads(co["harness/memory_params/efe_params.json"])["adaptive_noise"] is True


def test_multigen_tier2_curriculum_and_winner_formalization_e2e(tmp_path: Path):
    """MultiGenRunner runs a Tier-2 bursty_noise curriculum under Governor + verify_run_integrity."""
    clock = Clock()
    run_id = "run-002-tier2"
    pins = {"cortex": "qwen3-8b@" + "a" * 40}
    audit_seeds = [1000, 1001, 1002]

    gov_home = tmp_path / "gov_home"
    drive_root = tmp_path / "drive"
    exchange = drive_root / run_id
    install_root = tmp_path / "install"
    gov_home.mkdir()
    exchange.mkdir(parents=True)

    Policy(
        run_id=run_id,
        audit_seeds=audit_seeds,
        model_pins=pins,
        require_ready_marker=True,
    ).save(gov_home / "policy.json")
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    (gov_home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")

    gov = Governor(gov_home, exchange, key, clock=clock)
    base_claims = {str(s): {k: False for k in LAW_NAMES} for s in audit_seeds}
    baseline_dir = tmp_path / "baseline"
    build_pinned_baseline_bundle(
        baseline_dir,
        run_id=run_id,
        model_pins=pins,
        audit_seeds=audit_seeds,
        evaluate_audit=False,
        initial_claims=base_claims,
    )
    gov.init_run(baseline_dir)
    gov.heartbeat()
    baseline_hash = (exchange / "baseline_hash.txt").read_text(encoding="utf-8").strip()

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=run_id,
        exchange=exchange,
        install_root=install_root,
        baseline_hash=baseline_hash,
        clock=clock,
        state_path=exchange / "gate_state.json",
    )
    log = EventLog(exchange / "logs" / "agent.jsonl", clock=clock)
    mem = AssemblyMemory()
    CognitiveAgent(memory=mem, rng_seed=0).run_episode(
        HiddenLawWorld(seed=0, noise=0.05, budget=150.0), learn=True, episode_idx=0
    )

    cfg = MultiGenConfig(
        run_id=run_id,
        model_pins=pins,
        target_generations=1,
        audit_seeds=audit_seeds,
        dev_seed_start=600,
        dev_window_size=2,
        dev_budget=18.0,
        audit_budget=150.0,
        stress_modes=("bursty_noise",),
        enable_code_mutations=False,
        formalize_winners=True,
        formalize_lean=False,
        wait_timeout_s=30.0,
        poll_interval_s=0.0,
    )

    def _tick_gov() -> None:
        clock.advance(5.0)
        gov.step()
        gov.heartbeat()

    runner = MultiGenRunner(
        cfg,
        gate=gate,
        exchange=exchange,
        install_root=install_root,
        memory=mem,
        monitor=HomeostaticMonitor(
            AshbyConfig(window_size=4, min_episodes_before_trigger=2, min_breach_episodes=1, cooldown_episodes=2),
            event_log=log,
        ),
        event_log=log,
        checkpoint_path=exchange / "multigen_checkpoint.json",
        on_wait_tick=_tick_gov,
        sleep_fn=lambda _s: None,
        clock=clock,
    )
    summary = runner.run()
    assert summary.end_generation == 1
    assert summary.approvals == 1
    assert summary.records[0].stress_mode == "bursty_noise"

    # Winner formalization logged a hash-chained formal_proof event
    kinds = [rec["kind"] for rec in read_log(exchange / "logs" / "agent.jsonl")]
    assert "formal_proof" in kinds
    assert verify_log(exchange / "logs" / "agent.jsonl").ok

    # Full cryptographic audit passes end-to-end!
    rep = verify_run_integrity(exchange, governor_home=gov_home, require_public_key=True)
    assert rep.ok is True, rep.errors
    assert load_harness(install_root / "current" / "harness").loaded_files


def test_benchmark_cli_supports_active_verify_and_tier2_flags(tmp_path: Path, capsys):
    out_md = tmp_path / "scorecard.md"
    out_json = tmp_path / "scorecard.json"
    rc = benchmark_main([
        "--quick",
        "--no-lean",
        "--active-verify",
        "--tier2",
        "--workers", "4",
        "--out-md", str(out_md),
        "--out-json", str(out_json),
    ])
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "Noise-Hardened Closed-Loop Active Verification" in md
    assert len(data["active_verify_rows"]) == 4
    assert len(data["tier2_rows"]) == 7
    assert data["double_law_shift"] is not None
    assert "Tier-2 Harder Stress Worlds" in md
    assert "Tier-2 Double Mid-Run Law Shift" in md
