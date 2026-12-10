"""Tests for Hegemon LLM strategy synthesis + 1-shot Ashby repair,
live Drive/rclone polling in HegemonMultiGenRunner, Observatory HTML card,
deploy/init-hegemon-run.sh, and Colab Cell 4l.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from prometheus.core.ashby import StressDiagnosis
from prometheus.governor.keys import generate_private_key, public_key_hex, save_private_key
from prometheus.governor.policy import Policy
from prometheus.governor.service import Governor
from prometheus.governor.verify import verify_run_integrity
from prometheus.hegemon_adapter import (
    HegemonAshbyProposer,
    HegemonMultiGenConfig,
    HegemonMultiGenRunner,
    HegemonParams,
    LoadedHegemonHarness,
    build_hegemon_baseline_bundle,
    build_hegemon_strategy_synthesis_messages,
)
from prometheus.observatory import (
    build_run_report_markdown,
    collect_snapshot,
    render_dashboard_html,
)
from prometheus.runtime.gate import Gate


class _ScriptedClient:
    """Deterministic mock ModelClient returning scripted JSON replies."""

    def __init__(self, replies: list[Any]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def chat_json(self, messages: list[dict[str, str]], **_kwargs: Any) -> Any:
        self.calls.append(list(messages))
        if not self._replies:
            raise AssertionError("unexpected extra LLM call")
        return self._replies.pop(0)


_VALID_LLM_TOOL = """\
obs = inputs["observation"]
belief = inputs["belief"]
role_scores = dict(inputs["role_scores"])
if obs.get("own_cities", 0) < 3:
    role_scores["found_city"] = role_scores.get("found_city", 1.0) + 1.7
    role_scores["expand"] = role_scores.get("expand", 1.0) + 0.9
if belief.get("regime_probs", {}).get("earth_park", 0.0) > 0.3:
    role_scores["diplomacy"] = role_scores.get("diplomacy", 1.0) + 1.1
return_value = {"role_scores": role_scores, "prefer_mcts": True}
"""

_VALID_LLM_EVALUATOR = """\
eps = inputs["episodes"]
n = max(1, len(eps))
lead = sum(1.0 for e in eps if e.get("won") or e.get("leading")) / n
avg_sc = sum(float(e.get("score", 0.0)) for e in eps) / n
return_value = round(max(0.0, min(1.0, 0.6 * lead + 0.4 * min(1.0, avg_sc / 200.0))), 4)
"""


def test_hegemon_llm_synthesis_happy_path():
    client = _ScriptedClient([
        {
            "hegemon_params": {"simulations": 24, "found_city_weight": 2.4},
            "advisor_prompt": "Prioritize early settlers and defend contested frontiers.",
            "tool_source": _VALID_LLM_TOOL,
            "evaluator_source": _VALID_LLM_EVALUATOR,
        }
    ])
    proposer = HegemonAshbyProposer(
        run_id="hegemon-llm-001",
        model_pins={},
        client=client,
        enable_code_mutations=True,
        code_repair_retries=1,
    )
    inc = LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False, use_tool_hook=False))
    diag = StressDiagnosis(triggered=True, reasons=("HIGH_SURPRISE",), violations=("surprise spike",))
    cands = proposer.generate_candidates(inc, diag)

    assert cands[0][0] == "llm_refinement"
    llm_har = cands[0][1]
    assert llm_har.hegemon_params.simulations == 24
    assert llm_har.hegemon_params.found_city_weight == 2.4
    assert llm_har.hegemon_params.use_tool_hook is True
    assert llm_har.tool_source == _VALID_LLM_TOOL
    assert llm_har.evaluator_source == _VALID_LLM_EVALUATOR
    assert "Prioritize early settlers" in llm_har.prompts["hegemon_advisor"]
    assert proposer.llm_attempts == 1
    assert proposer.llm_survived == 1
    assert proposer.last_llm_repairs_attempted == 0
    assert len(client.calls) == 1


def test_hegemon_llm_one_shot_repair_recovers_syntax_and_smoke_errors():
    # 1. Syntax error in tool_source repaired in 1 shot
    client_syntax = _ScriptedClient([
        {"tool_source": "if True\n    return_value = {'role_scores': {}}\n"},
        {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"simulations": 20}},
    ])
    proposer = HegemonAshbyProposer(
        run_id="hegemon-repair-001",
        model_pins={},
        client=client_syntax,
        enable_code_mutations=True,
        code_repair_retries=1,
    )
    cands = proposer.generate_candidates(LoadedHegemonHarness())
    assert cands[0][0] == "llm_refinement"
    assert proposer.last_llm_repairs_attempted == 1
    assert proposer.last_llm_repaired is True
    assert proposer.llm_repaired == 1
    assert proposer.llm_survived == 1
    assert len(client_syntax.calls) == 2
    assert "failed validation" in client_syntax.calls[1][-1]["content"]

    # 2. Evaluator smoke error (score > 1.0) repaired in 1 shot
    client_eval = _ScriptedClient([
        {"evaluator_source": "return_value = 42.0\n"},
        {"evaluator_source": _VALID_LLM_EVALUATOR},
    ])
    proposer_ev = HegemonAshbyProposer(
        run_id="hegemon-repair-002",
        model_pins={},
        client=client_eval,
        enable_code_mutations=True,
        code_repair_retries=1,
    )
    cands_ev = proposer_ev.generate_candidates(LoadedHegemonHarness())
    assert cands_ev[0][0] == "llm_refinement"
    assert proposer_ev.last_llm_repaired is True
    assert proposer_ev.last_llm_repairs_attempted == 1
    assert len(client_eval.calls) == 2


def test_hegemon_llm_security_and_bounds_rejections_never_retried():
    # 1. Forbidden import in tool_source -> NEVER coached or retried!
    evil_client = _ScriptedClient([
        {"tool_source": "import os\nreturn_value = {'role_scores': {}}\n"},
        {"tool_source": _VALID_LLM_TOOL},  # must NEVER be reached
    ])
    proposer = HegemonAshbyProposer(
        run_id="hegemon-sec-001",
        model_pins={},
        client=evil_client,
        enable_code_mutations=True,
        code_repair_retries=2,
    )
    cands = proposer.generate_candidates(LoadedHegemonHarness())
    assert all(lbl != "llm_refinement" for lbl, _ in cands)
    assert len(evil_client.calls) == 1
    assert proposer.last_llm_repairs_attempted == 0
    assert proposer.llm_survived == 0
    assert proposer.llm_rejection_breakdown.get("ast_security") == 1

    # 2. Attempt to weaken protected EssentialBounds -> NEVER retried!
    bounds_client = _ScriptedClient([
        {"hegemon_params": {"min_confidence": 0.0, "simulations": 24}},
        {"hegemon_params": {"simulations": 24}},  # must NEVER be reached
    ])
    proposer_b = HegemonAshbyProposer(
        run_id="hegemon-sec-002",
        model_pins={},
        client=bounds_client,
        enable_code_mutations=True,
        code_repair_retries=2,
    )
    cands_b = proposer_b.generate_candidates(LoadedHegemonHarness())
    assert all(lbl != "llm_refinement" for lbl, _ in cands_b)
    assert len(bounds_client.calls) == 1
    assert proposer_b.last_llm_repairs_attempted == 0

    # Verify synthesis prompt mentions security rules and fog-of-war inputs
    msgs = build_hegemon_strategy_synthesis_messages(
        stress_reasons=("HIGH_SURPRISE",),
        violations=("test",),
        rolling_metrics={},
        current_config={"hegemon_params": {}},
    )
    assert len(msgs) == 2
    assert "NEVER import os/sys" in msgs[0]["content"]
    assert "role_scores" in msgs[0]["content"]


def test_hegemon_live_polling_multigen_and_observatory_html_card(tmp_path: Path):
    home = tmp_path / "gov_home"
    exchange = tmp_path / "exchange"
    home.mkdir()
    exchange.mkdir()
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    (home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")

    audit_cfg = {
        "ruleset": "micro",
        "seed_rulesets": {"1000": "micro", "1001": "earth_park"},
        "opponent": "builder",
        "max_turns": 6,
        "fixed": True,
        "forbid_bugs": True,
        "authoritative": True,
        "score_metric": "composite",
    }
    policy = Policy(
        run_id="hegemon-live-001",
        audit_seeds=[1000, 1001],
        model_pins={},
        max_generations=5,
        require_ready_marker=True,
        require_formal_certificates=True,
        audit_backend="hegemon_replay",
        audit_config=audit_cfg,
    )
    policy.save(home / "policy.json")
    gov = Governor(home, exchange, key)

    base_har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(use_mcts=False, simulations=8, determinisations=1, rollout_turns=1)
    )
    base_dir = tmp_path / "baseline"
    base_bundle = build_hegemon_baseline_bundle(
        base_dir,
        run_id=policy.run_id,
        model_pins={},
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        harness=base_har,
    )
    gov.init_run(base_dir)
    gov.heartbeat()

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=policy.run_id,
        exchange=exchange,
        install_root=tmp_path / "installed",
        baseline_hash=base_bundle.variant_hash,
    )

    # Mock LLM fails syntax once then succeeds on 1-shot repair
    llm_client = _ScriptedClient([
        {"tool_source": "def broken(:\n"},
        {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"use_mcts": True, "simulations": 16}},
    ])

    cfg = HegemonMultiGenConfig(
        run_id=policy.run_id,
        model_pins={},
        target_generations=1,
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        dev_seed_start=200,
        dev_window_size=2,
        dev_rulesets=("micro", "earth_park"),
        dev_opponent="builder",
        dev_max_turns=6,
        enable_code_mutations=True,
        code_repair_retries=1,
        wait_timeout_s=30.0,
        poll_interval_s=0.01,
    )
    # governor=None tests the live Drive/rclone polling path; on_wait_tick triggers gov.step()
    runner = HegemonMultiGenRunner(
        config=cfg,
        exchange=exchange,
        gate=gate,
        governor=None,
        client=llm_client,
        on_wait_tick=lambda: gov.step(),
        sleep_fn=lambda _s: None,
    )
    rounds_seen: list[dict[str, Any]] = []
    summary = runner.run(on_round=rounds_seen.append)

    assert len(rounds_seen) == 1
    assert summary["llm_attempts"] == 1
    assert summary["llm_survived"] == 1
    assert summary["llm_repairs_attempted"] == 1
    assert summary["llm_repaired"] == 1
    assert summary["timeouts"] == 0
    assert (summary["approvals"] + summary["vetoes"]) == 1

    # Independent cryptographic integrity verification passes
    rep = verify_run_integrity(exchange, governor_home=home, require_public_key=True)
    assert rep.ok, f"verify_run_integrity failed: {rep.errors}"

    # Observatory snapshot + HTML dashboard + Markdown report
    snap = collect_snapshot(exchange, governor_home=home)
    assert snap["hegemon_replay"] is not None
    hr = snap["hegemon_replay"]
    assert hr["total_bugs_fired"] == 0
    assert hr["n_seeds"] == 2
    assert set(hr["variant_breakdown"].keys()) == {"micro", "earth_park"}

    html = render_dashboard_html(snap, refresh_s=0)
    assert "Hegemon Replay &amp; Multi-Gen" in html
    assert "0 bugs_fired" in html
    assert "Per-Seed Rust Replay Scores" in html
    assert "Variant Breakdown" in html
    assert "earth_park" in html
    assert "1-shot Ashby repairs" in html

    # XSS safety check on Hegemon card
    snap_xss = json.loads(json.dumps(snap))
    snap_xss["hegemon_multigen"]["records"][0]["candidate_label"] = "<script>alert(1)</script>"
    html_xss = render_dashboard_html(snap_xss, refresh_s=0)
    assert "<script>alert(1)</script>" not in html_xss
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_xss

    md = build_run_report_markdown(snap)
    assert "0 bugs_fired" in md
    assert "earth_park" in md
    assert "repairs=`1/1`" in md


def test_init_hegemon_run_script_dry_run_and_apply(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "deploy" / "init-hegemon-run.sh"
    assert script.is_file()

    # 1. Dry-run check
    dry = subprocess.run(
        ["bash", str(script), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "AUDIT_BACKEND: hegemon_replay" in dry.stdout
    assert "hegemon-run-001" in dry.stdout

    # 2. Full apply into temp GOV_HOME + EXCHANGE using current venv
    gov_home = tmp_path / "home-hegemon-test"
    exchange = tmp_path / "drive-hegemon-test"
    key_dir = tmp_path / "keysrc"
    key_dir.mkdir()
    key = generate_private_key()
    save_private_key(key, key_dir / "governor_key.pem", passphrase=None)
    (key_dir / "governor_public_key.txt").write_text(public_key_hex(key) + "\n", encoding="utf-8")

    venv_dir = Path(sys.prefix)
    env = os.environ.copy()
    env.update({
        "RUN_ID": "hegemon-bootstrap-test",
        "AUDIT_SEEDS": "1000-1001",
        "HEGEMON_MAX_TURNS": "6",
        "HEGEMON_SEED_RULESETS_JSON": json.dumps({"1000": "micro", "1001": "earth_park"}),
        "GOV_HOME": str(gov_home),
        "EXCHANGE": str(exchange),
        "VENV": str(venv_dir),
        "KEY_SRC": str(key_dir / "governor_key.pem"),
        "PUB_SRC": str(key_dir / "governor_public_key.txt"),
        "PROMETHEUS_GOVERNOR_PASSPHRASE": "",
    })
    res = subprocess.run(
        ["bash", str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "Result: VERIFIED" in res.stdout
    assert (gov_home / "policy.json").is_file()
    assert (exchange / "baseline_hash.txt").is_file()
    assert (exchange / "heartbeat.json").is_file()
    assert (exchange / "hegemon_run_spec.json").is_file()
    spec = json.loads((exchange / "hegemon_run_spec.json").read_text(encoding="utf-8"))
    assert spec["audit_backend"] == "hegemon_replay"
    assert spec["audit_seeds"] == [1000, 1001]


def test_colab_notebook_cell_4l_present_and_valid_python():
    repo_root = Path(__file__).resolve().parent.parent
    nb = json.loads((repo_root / "colab" / "prometheus_runtime.ipynb").read_text(encoding="utf-8"))
    cell_4l_code = [
        "".join(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code" and "Cell 4l" in "".join(c.get("source", []))
    ]
    assert len(cell_4l_code) == 1
    src = cell_4l_code[0]
    ast.parse(src)
    assert "hegemon-0.1.0-cp39-abi3-manylinux_2_34_x86_64.whl" in src
    assert "qwen3-8b" in src
    assert "HegemonMultiGenRunner" in src
    assert "code_repair_retries" in src
    assert "CONTINUOUS_MODE" in src
    assert "DEV_CURRICULUM" in src
    assert "TRANSFER_EVAL_ENABLED" in src
    assert "PREFETCH_DURING_WAIT" in src


def test_hegemon_llm_population_synthesis_and_incumbent_context():
    """Item 2: multi-sample LLM population passes incumbent tool + focus + temperature and deduplicates."""
    seen_kwargs: list[dict[str, Any]] = []

    class _PopClient:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []
            self._replies = [
                {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"simulations": 24}},
                # Duplicate of #1 -> deduplicated
                {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"simulations": 24}},
                # Distinct #2
                {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"simulations": 36, "defend_weight": 2.2}},
            ]

        def chat_json(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
            self.calls.append(list(messages))
            seen_kwargs.append(dict(kwargs))
            return self._replies.pop(0)

    client = _PopClient()
    proposer = HegemonAshbyProposer(
        run_id="hegemon-pop-001",
        model_pins={},
        client=client,
        enable_code_mutations=True,
        code_repair_retries=1,
        llm_candidates_per_round=3,
        llm_temperatures=(0.2, 0.6, 0.9),
    )
    inc = LoadedHegemonHarness(tool_source=_VALID_LLM_TOOL)
    cands = proposer.generate_candidates(
        inc,
        StressDiagnosis(triggered=False),
        pareto_summary=[{"label": "incumbent_g0", "dev_accuracy": 0.55}],
        curriculum_stage={"stage": 1, "name": "stage1_conqueror", "opponent": "conqueror", "max_turns": 60},
        round_idx=2,
    )
    llm_labels = [lbl for lbl, _ in cands if lbl.startswith("llm_refinement")]
    assert llm_labels == ["llm_refinement_1", "llm_refinement_3"]
    assert [kw.get("temperature") for kw in seen_kwargs] == [0.2, 0.6, 0.9]
    assert proposer.llm_attempts == 3
    assert proposer.llm_survived == 3
    # Verify incumbent tool_source, curriculum_stage, pareto_frontier, and focus were injected
    user_payload = json.loads(client.calls[0][1]["content"])
    assert "current_tool_source" in user_payload
    assert user_payload["curriculum_stage"]["opponent"] == "conqueror"
    assert "pareto_frontier" in user_payload
    assert "mutation_focus" in user_payload


def test_hegemon_continuous_campaign_prefetch_curriculum_memory_and_transfer(tmp_path: Path):
    """Items 1, 2, 3, 4 end-to-end: continuous budget, wait-prefetch, curriculum, MDL memory, held-out transfer."""
    home = tmp_path / "gov_home"
    exchange = tmp_path / "exchange"
    home.mkdir()
    (exchange / "proposals").mkdir(parents=True)
    (exchange / "approvals").mkdir(parents=True)
    (exchange / "logs").mkdir(parents=True)

    key = generate_private_key()
    save_private_key(key, home / "governor_key.pem", passphrase=None)
    pub_hex = public_key_hex(key)
    (home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")

    audit_cfg = {
        "ruleset": "micro",
        "seed_rulesets": {"1000": "micro", "1001": "earth_park"},
        "opponent": "builder",
        "max_turns": 6,
        "fixed": True,
        "forbid_bugs": True,
        "authoritative": True,
        "score_metric": "composite",
    }
    policy = Policy(
        run_id="hegemon-campaign-test",
        audit_seeds=[1000, 1001],
        model_pins={},
        max_generations=10,
        require_ready_marker=True,
        require_formal_certificates=True,
        audit_backend="hegemon_replay",
        audit_config=audit_cfg,
    )
    policy.save(home / "policy.json")
    gov = Governor(home, exchange, key)

    base_har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(use_mcts=False, simulations=8, determinisations=1, rollout_turns=1)
    )
    base_dir = tmp_path / "baseline"
    base_bundle = build_hegemon_baseline_bundle(
        base_dir,
        run_id=policy.run_id,
        model_pins={},
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        harness=base_har,
    )
    gov.init_run(base_dir)
    gov.heartbeat()

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=policy.run_id,
        exchange=exchange,
        install_root=tmp_path / "installed",
        baseline_hash=base_bundle.variant_hash,
    )

    # Supply enough replies for Round 0 + wait-prefetch before Round 1
    llm_client = _ScriptedClient([
        {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"use_mcts": True, "simulations": 16}},
        {"tool_source": _VALID_LLM_TOOL, "hegemon_params": {"use_mcts": True, "simulations": 24, "defend_weight": 2.0}},
    ])

    # Delay Governor approval until the 2nd wait tick so prefetch fires during tick 1!
    tick_counter = {"n": 0}
    def _delayed_gov_step() -> None:
        tick_counter["n"] += 1
        if tick_counter["n"] % 2 == 0:
            gov.step()

    curriculum = (
        {
            "name": "stage0_builder",
            "min_gen": 0,
            "opponent": "builder",
            "max_turns": 6,
            "rulesets": ("micro", "earth_park"),
        },
        {
            "name": "stage1_conqueror",
            "min_gen": 1,
            "opponent": "conqueror",
            "max_turns": 6,
            "rulesets": ("micro", "climate_breakdown"),
        },
    )
    cfg = HegemonMultiGenConfig(
        run_id=policy.run_id,
        model_pins={},
        continuous=True,
        max_rounds=2,
        max_generations=10,
        max_hours=1.0,
        audit_seeds=policy.audit_seeds,
        audit_config=policy.audit_config,
        dev_seed_start=200,
        dev_window_size=2,
        dev_rulesets=("micro", "earth_park"),
        dev_opponent="builder",
        dev_max_turns=6,
        dev_learn_memory=True,
        dev_curriculum=curriculum,
        enable_code_mutations=True,
        code_repair_retries=1,
        llm_candidates_per_round=1,
        prefetch_during_wait=True,
        transfer_eval_enabled=True,
        transfer_rulesets=("nuclear_armageddon", "singularity"),
        transfer_opponents=("builder", "conqueror"),
        transfer_seeds=(500,),
        transfer_max_turns=6,
        transfer_eval_every_n_approvals=1,
        wait_timeout_s=30.0,
        poll_interval_s=0.01,
    )
    transfers_seen: list[dict[str, Any]] = []
    runner = HegemonMultiGenRunner(
        config=cfg,
        exchange=exchange,
        gate=gate,
        governor=None,
        client=llm_client,
        on_wait_tick=_delayed_gov_step,
        sleep_fn=lambda _s: None,
    )
    summary = runner.run(on_transfer=transfers_seen.append)

    assert summary["continuous"] is True
    assert summary["stop_reason"] == "max_rounds_reached"
    assert len(summary["records"]) == 2
    assert summary["prefetch_batches_completed"] >= 1
    # Memory learned motifs from dev episodes and persisted in checkpoint
    assert summary["memory_summary"]["motifs"] >= 1
    assert summary["memory_summary"]["total_episodes_seen"] >= 2
    # Transfer eval ran at Gen-0 baseline (plus after any approved gen)
    assert len(transfers_seen) >= 1
    assert transfers_seen[0]["generation"] == 0
    assert set(transfers_seen[0]["per_variant"].keys()) == {"nuclear_armageddon", "singularity"}
    # Curriculum stage recorded per round (and advances when gen >= 1)
    assert summary["records"][0]["curriculum_stage"] == "stage0_builder"
    if summary["records"][0]["installed"]:
        assert summary["records"][1]["curriculum_stage"] == "stage1_conqueror"
        assert summary["records"][1]["dev_opponent"] == "conqueror"

    # Observatory HTML & Markdown render Held-Out Transfer Progression & MDL motif memory
    snap = collect_snapshot(exchange, governor_home=home)
    html = render_dashboard_html(snap, refresh_s=0)
    assert "Held-Out Transfer Progression" in html
    assert "MDL motif memory" in html
    assert "Curriculum stage" in html
    md = build_run_report_markdown(snap)
    assert "### Held-Out Transfer Progression" in md


def test_init_hegemon_run_campaign_dry_run():
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "deploy" / "init-hegemon-run.sh"
    dry = subprocess.run(
        ["bash", str(script), "--campaign", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "hegemon-run-002" in dry.stdout
    assert "MAX_GENS     : 60" in dry.stdout
    assert '"opponent": "conqueror"' in dry.stdout
    assert '"max_turns": 60' in dry.stdout
    assert "nuclear_armageddon" in dry.stdout
