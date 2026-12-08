"""Stage-1 Integration Tests: Pluggable AuditBackend, HegemonRuntimeAdapter,
HegemonMultiGenRunner, Governor + Gate + verify_run_integrity + Observatory.
"""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.governor.cli import main as gov_cli_main
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import Governor
from prometheus.governor.verify import verify_run_integrity
from prometheus.hegemon_adapter import (
    HEGEMON_EVALUATOR_TEMPLATES,
    HEGEMON_TOOL_TEMPLATES,
    HegemonMultiGenConfig,
    HegemonMultiGenRunner,
    HegemonParams,
    LoadedHegemonHarness,
    build_hegemon_baseline_bundle,
    load_hegemon_harness,
    serialize_hegemon_harness,
    validate_hegemon_code_artifact,
)
from prometheus.observatory.collector import collect_snapshot
from prometheus.observatory.report import build_run_report_markdown
from prometheus.runtime.gate import Gate


def _setup_hegemon_governor(
    tmp_path: Path,
    *,
    run_id: str = "hegemon-test-001",
    audit_seeds: list[int] | None = None,
    audit_config: dict | None = None,
    require_formal_certificates: bool = True,
):
    home = tmp_path / "gov_home"
    exchange = tmp_path / "exchange"
    home.mkdir(parents=True, exist_ok=True)
    exchange.mkdir(parents=True, exist_ok=True)
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    (home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")

    seeds = audit_seeds or [1000, 1001]
    acfg = audit_config or {
        "ruleset": "micro",
        "opponent": "builder",
        "max_turns": 8,
        "fixed": True,
        "forbid_bugs": True,
        "authoritative": True,
        "score_metric": "composite",
    }
    policy = Policy(
        run_id=run_id,
        audit_seeds=seeds,
        model_pins={},
        max_generations=5,
        require_ready_marker=True,
        require_formal_certificates=require_formal_certificates,
        audit_backend="hegemon_replay",
        audit_config=acfg,
    )
    policy.save(home / "policy.json")
    gov = Governor(home, exchange, key)
    return home, exchange, key, pub_hex, gov, policy


def test_hegemon_governor_init_review_gate_and_verify_integrity(tmp_path: Path):
    home, exchange, _key, pub_hex, gov, policy = _setup_hegemon_governor(tmp_path)

    # Gen-0 baseline with modest (no-MCTS) params so Gen-1 improves cleanly
    base_har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(use_mcts=False, simulations=8, determinisations=1, rollout_turns=1)
    )
    baseline_dir = tmp_path / "baseline"
    base_bundle = build_hegemon_baseline_bundle(
        baseline_dir,
        run_id=policy.run_id,
        model_pins={},
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        harness=base_har,
    )
    st = gov.init_run(baseline_dir)
    assert st.generation == 0
    assert 0.0 <= st.audit_score <= 1.0
    gov.heartbeat()

    install_root = tmp_path / "installed"
    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=policy.run_id,
        exchange=exchange,
        install_root=install_root,
        baseline_hash=base_bundle.variant_hash,
    )

    cfg = HegemonMultiGenConfig(
        run_id=policy.run_id,
        model_pins={},
        target_generations=1,
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        dev_seed_start=200,
        dev_window_size=2,
        dev_rulesets=("micro",),
        dev_opponent="builder",
        dev_max_turns=8,
        enable_code_mutations=True,
    )
    runner = HegemonMultiGenRunner(config=cfg, exchange=exchange, gate=gate, governor=gov)
    summary = runner.run()
    assert len(summary["records"]) == 1
    assert (exchange / "hegemon_multigen_checkpoint.json").is_file()

    # Independent cryptographic integrity check (re-replays approved Hegemon games in Rust!)
    rep = verify_run_integrity(exchange, governor_home=home, require_public_key=True)
    assert rep.ok, f"verify_run_integrity failed: {rep.errors}"
    if summary["approvals"] > 0:
        check_names = {c.name for c in rep.checks}
        assert "hegemon_replays" in check_names

    # Observatory snapshot & Markdown report render Hegemon telemetry cleanly
    snap = collect_snapshot(exchange, governor_home=home)
    assert snap["policy"]["audit_backend"] == "hegemon_replay"
    assert snap["hegemon_multigen"] is not None
    md = build_run_report_markdown(snap)
    assert "Hegemon Testbed Multi-Gen Self-Improvement" in md


def test_hegemon_mixed_phase8_variant_audit_suite(tmp_path: Path):
    audit_cfg = {
        "ruleset": "micro",
        "seed_rulesets": {
            "1000": "micro",
            "1001": "earth_park",
            "1002": "climate_breakdown",
        },
        "opponent": "expander",
        "max_turns": 6,
        "fixed": True,
        "forbid_bugs": True,
        "authoritative": True,
    }
    _home, _exchange, _key, _pub, gov, policy = _setup_hegemon_governor(
        tmp_path,
        run_id="hegemon-variants-001",
        audit_seeds=[1000, 1001, 1002],
        audit_config=audit_cfg,
    )
    baseline_dir = tmp_path / "baseline_variants"
    build_hegemon_baseline_bundle(
        baseline_dir,
        run_id=policy.run_id,
        model_pins={},
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        harness=LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False)),
    )
    st = gov.init_run(baseline_dir)
    assert st.generation == 0
    assert 0.0 <= st.audit_score <= 1.0


def test_hegemon_harness_templates_pass_3stage_validation(tmp_path: Path):
    for name, src in HEGEMON_TOOL_TEMPLATES.items():
        ok, errs = validate_hegemon_code_artifact("harness/tools/strategy.py", src)
        assert ok, f"tool template {name} failed validation: {errs}"
    for name, src in HEGEMON_EVALUATOR_TEMPLATES.items():
        ok, errs = validate_hegemon_code_artifact("harness/evaluators/score.py", src)
        assert ok, f"evaluator template {name} failed validation: {errs}"

    # Serialization round-trip
    har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(simulations=24, beta_epistemic=2.1),
        tool_source=HEGEMON_TOOL_TEMPLATES["balanced_tactician"],
        evaluator_source=HEGEMON_EVALUATOR_TEMPLATES["balanced_strategic"],
    )
    files = serialize_hegemon_harness(har)
    for rel, txt in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    loaded = load_hegemon_harness(tmp_path / "harness")
    assert loaded.hegemon_params.simulations == 24
    assert loaded.tool_source == har.tool_source
    assert loaded.evaluator_source == har.evaluator_source


def test_governor_cli_policy_supports_hegemon_replay(tmp_path: Path):
    home = tmp_path / "cli_home"
    home.mkdir()
    rc = gov_cli_main(
        [
            "policy",
            "--home",
            str(home),
            "--run-id",
            "hegemon-cli-001",
            "--audit-seeds",
            "1000-1002",
            "--audit-backend",
            "hegemon_replay",
            "--audit-config-json",
            json.dumps({"ruleset": "micro", "opponent": "builder", "max_turns": 10}),
        ]
    )
    assert rc == 0
    pol = Policy.load(home / "policy.json")
    assert pol.audit_backend == "hegemon_replay"
    assert pol.audit_config["ruleset"] == "micro"
    assert pol.audit_seeds == [1000, 1001, 1002]
