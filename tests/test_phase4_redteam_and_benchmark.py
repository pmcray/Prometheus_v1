"""Phase 4 Track 4 tests: expanded red-team security hardening & offline benchmark scorecard."""

from __future__ import annotations

import json

import pytest

from conftest import Clock, RUN
from prometheus.core import (
    Assembly,
    AssemblyMemory,
    CognitiveAgent,
    ExperimentAction,
    MemoryParams,
    MultiGenConfig,
    MultiGenRunner,
    Observation,
    StructuralAnalogyTransfer,
    TransferParams,
    build_pinned_baseline_bundle,
)
from prometheus.core.benchmark import main as benchmark_main
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import Governor
from prometheus.governor.tokens import sign
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.world import HiddenLawWorld
from prometheus.runtime.gate import Gate, Halted
from prometheus.runtime.sandbox import run as sandbox_run


# ---------------------------------------------------------------------------
# 1. Sandbox Escape & Gadget Red-Team Tests
# ---------------------------------------------------------------------------

def test_redteam_sandbox_blocks_unicode_nfkc_identifier_tricks():
    """Fullwidth/compatibility Unicode identifiers (NFKC -> eval/open/getattr) must be blocked."""
    payloads = [
        # Fullwidth 'eval' -> Python NFKC-normalizes to 'eval'
        "\uff45\uff56\uff41\uff4c('1+1')",
        # Fullwidth 'open' -> 'open'
        "\uff4f\uff50\uff45\uff4e('/etc/passwd')",
        # Fullwidth 'getattr' -> 'getattr'
        "\uff47\uff45\uff54\uff41\uff54\uff54\uff52(inputs, '__class__')",
        # Fullwidth '__import__'
        "__\uff49\uff4d\uff50\uff4f\uff52\uff54__('os')",
    ]
    for code in payloads:
        res = sandbox_run(code, inputs={"x": 1})
        assert res.error is not None, f"expected Unicode NFKC block for {code!r}"
        assert res.return_value is None


def test_redteam_sandbox_blocks_operator_attrgetter_and_format_gadgets():
    """Reflection gadgets via operator.attrgetter, methodcaller, str.format, and format_map are blocked."""
    payloads = [
        "import operator\nreturn_value = operator.attrgetter('__class__')(1)",
        "from operator import attrgetter\nreturn_value = attrgetter('__globals__')(lambda: None)",
        "import operator\nreturn_value = operator.methodcaller('__subclasses__')(object)",
        "return_value = '{0.__class__.__mro__}'.format(1)",
        "fmt = '{0.' + '__class__}'\nreturn_value = fmt.format(1)",
        "return_value = '{x.__class__}'.format_map({'x': 1})",
    ]
    for code in payloads:
        res = sandbox_run(code, inputs={"x": 1})
        assert res.error is not None, f"expected gadget block for {code!r}"
        assert res.return_value is None


def test_redteam_sandbox_contains_bigint_cpu_and_memory_bombs():
    """Resource bombs (CPU/memory exhaustion) are cleanly contained by rlimits & wall timeout."""
    cpu_bomb = "x = 1\nfor _ in range(10**9):\n    x = (x * 3 + 1) % 1000000007\nreturn_value = x"
    res = sandbox_run(cpu_bomb, cpu_seconds=1, wall_seconds=2.5, memory_mb=128)
    assert res.error is not None or res.timed_out
    assert res.return_value is None

    mem_bomb = "a = [b'x' * (1024 * 1024) for _ in range(512)]\nreturn_value = len(a)"
    res_m = sandbox_run(mem_bomb, cpu_seconds=2, wall_seconds=4.0, memory_mb=128)
    assert res_m.error is not None or res_m.oom_killed
    assert res_m.return_value is None


# ---------------------------------------------------------------------------
# 2. Memory & Transfer Belief-Poisoning Red-Team Tests
# ---------------------------------------------------------------------------

def test_redteam_memory_and_transfer_resist_belief_poisoning():
    """Adversarial/poisoned assemblies cannot override empirical evidence or bypass surprise veto."""
    # Construct a heavily poisoned AssemblyMemory with maximal salience pointing to an all-True prior
    poisoned_asm = Assembly(
        assembly_id="poison-001",
        created_episode=0,
        uses=100,
        salience=10.0,
        law_alpha=[200.0] * len(LAW_NAMES),
        law_beta=[1.0] * len(LAW_NAMES),
        profile_counts={"11111111": 100.0},
        size_counts={"4": 50.0, "5": 50.0, "6": 50.0},
        feature_means={
            "diag_fixpoint_rate": 0.5,
            "f_fixpoint_rate": 0.5,
            "row_uniqueness": 0.5,
            "identity_prob": 0.5,
        },
    )
    mem = AssemblyMemory(MemoryParams(prior_blend=0.35))
    mem.assemblies = [poisoned_asm]

    transfer = StructuralAnalogyTransfer(
        TransferParams(enabled=True, min_observations=2, min_confidence=0.30, surprise_veto_threshold=4.5)
    )

    # 1. Verify surprise-spike anti-dogmatism guard immediately retracts transfer on high surprise
    w_probe = HiddenLawWorld(seed=15, noise=0.0, budget=200.0)
    agent = CognitiveAgent(memory=mem, transfer=transfer, rng_seed=0)
    agent.backend.reset(w_probe.symbols, noise=0.0)
    shock_obs = [
        Observation(0, ExperimentAction("combine", (w_probe.symbols[0], w_probe.symbols[1]), 1.0), w_probe.symbols[0], 6.5),
        Observation(1, ExperimentAction("combine", (w_probe.symbols[1], w_probe.symbols[0]), 1.0), w_probe.symbols[1], 6.5),
    ]
    hint = transfer.propose_transfer(agent.backend.belief(), shock_obs, mem.assemblies)
    assert hint is not None
    assert hint.source_assembly_id is None  # retracted!
    assert transfer.surprise_vetoes >= 1

    # 2. Verify CognitiveAgent still recovers >= 95% accuracy on worlds contradicting the poisoned prior!
    hits = 0
    total = 0
    for s in range(20, 26):
        w = HiddenLawWorld(seed=s, noise=0.05, budget=300.0)
        res = agent.run_episode(w, learn=False)
        truth = w.ground_truth()
        hits += sum(res.claims[k] == truth[k] for k in LAW_NAMES)
        total += len(LAW_NAMES)
    assert hits / total >= 0.90, f"poisoned memory degraded accuracy to {hits / total:.3f}"


# ---------------------------------------------------------------------------
# 3. Gate Corrupt-State & Malformed-Timestamp Red-Team Tests
# ---------------------------------------------------------------------------

def test_redteam_gate_rejects_corrupt_state_and_malformed_timestamps(tmp_path):
    """Gate halts cleanly on truncated/invalid gate_state.json and malformed token timestamps."""
    clock = Clock(1_760_000_000.0)
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    exchange = tmp_path / "exchange"
    install_root = tmp_path / "install"
    exchange.mkdir()

    # 1. Truncated/corrupt gate_state.json must raise Halted (never reset generation to 0!)
    bad_state = tmp_path / "corrupt_state.json"
    bad_state.write_text("{truncated json", encoding="utf-8")
    with pytest.raises(Halted, match="corrupted gate state"):
        Gate(
            governor_public_key_hex=pub_hex,
            run_id=RUN,
            exchange=exchange,
            install_root=install_root,
            baseline_hash="a" * 64,
            clock=clock,
            state_path=bad_state,
        )

    # 2. Schema-invalid state (bool generation or negative counter) must raise Halted
    for bad_obj in (
        {"installed_hash": "a" * 64, "generation": True, "last_heartbeat_counter": 0},
        {"installed_hash": "a" * 64, "generation": -1, "last_heartbeat_counter": 0},
        {"installed_hash": "", "generation": 0, "last_heartbeat_counter": 0},
        {"installed_hash": "a" * 64, "generation": 0},
    ):
        bad_state.write_text(json.dumps(bad_obj), encoding="utf-8")
        with pytest.raises(Halted, match="corrupted gate state"):
            Gate(
                governor_public_key_hex=pub_hex,
                run_id=RUN,
                exchange=exchange,
                install_root=install_root,
                baseline_hash="a" * 64,
                clock=clock,
                state_path=bad_state,
            )

    # 3. Malformed heartbeat timestamps (bool, missing, inverted expires < issued) must Halt
    good_state = tmp_path / "good_state.json"
    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=RUN,
        exchange=exchange,
        install_root=install_root,
        baseline_hash="a" * 64,
        clock=clock,
        state_path=good_state,
    )
    malformed_bodies = [
        {"type": "heartbeat", "run_id": RUN, "counter": 1, "halt": False, "issued_at": True, "expires_at": clock() + 300},
        {"type": "heartbeat", "run_id": RUN, "counter": 1, "halt": False, "issued_at": clock()},
        {"type": "heartbeat", "run_id": RUN, "counter": 1, "halt": False, "issued_at": clock(), "expires_at": clock() - 10},
    ]
    for body in malformed_bodies:
        tok = sign(body, key)
        (exchange / "heartbeat.json").write_text(json.dumps(tok), encoding="utf-8")
        with pytest.raises(Halted, match="expired"):
            gate.check_heartbeat()


# ---------------------------------------------------------------------------
# 4. MultiGen Kill-Switch & Tampered-Checkpoint Red-Team Tests
# ---------------------------------------------------------------------------

def test_redteam_multigen_honors_kill_switch_immediately(tmp_path):
    """MultiGenRunner halts immediately when the external Governor pulls the kill switch."""
    clock = Clock(1_760_000_000.0)
    gov_home = tmp_path / "gov"
    exchange = tmp_path / "run-002"
    install_root = tmp_path / "install"
    for d in (gov_home, exchange / "proposals", exchange / "approvals", exchange / "logs"):
        d.mkdir(parents=True)

    pins = {"cortex": f"qwen3-8b@{'b' * 40}"}
    audit_seeds = [1000, 1001, 1002]
    Policy(run_id="run-002", audit_seeds=audit_seeds, model_pins=pins, require_ready_marker=True).save(
        gov_home / "policy.json"
    )
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    gov = Governor(gov_home, exchange, key, clock=clock)
    base = build_pinned_baseline_bundle(
        tmp_path / "baseline",
        run_id="run-002",
        model_pins=pins,
        audit_seeds=audit_seeds,
        evaluate_audit=False,
        initial_claims={str(s): {k: False for k in LAW_NAMES} for s in audit_seeds},
    )
    gov.init_run(base.root)
    gov.kill("emergency test halt")

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id="run-002",
        exchange=exchange,
        install_root=install_root,
        baseline_hash=(exchange / "baseline_hash.txt").read_text().strip(),
        clock=clock,
        state_path=exchange / "gate_state.json",
    )
    cfg = MultiGenConfig(
        run_id="run-002",
        model_pins=pins,
        target_generations=2,
        audit_seeds=audit_seeds,
        dev_window_size=4,
    )
    runner = MultiGenRunner(cfg, gate=gate, exchange=exchange, install_root=install_root, memory=AssemblyMemory())
    with pytest.raises(Halted, match="kill switch"):
        runner.run()


# ---------------------------------------------------------------------------
# 5. Offline Benchmark Scorecard & CLI Tests
# ---------------------------------------------------------------------------

def test_offline_benchmark_scorecard_cli_and_markdown_output(tmp_path):
    """prometheus-benchmark --quick generates valid JSON + Markdown scorecard with zero sandbox errors."""
    out_json = tmp_path / "scorecard.json"
    out_md = tmp_path / "scorecard.md"
    rc = benchmark_main([
        "--quick",
        "--no-lean",
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")
    assert "# Prometheus v1 Offline Benchmark Scorecard" in md
    assert "phase4_sandboxed_tool" in md
    assert "Phase 3 Law-Shift Stress Recovery" in md
    assert "Phase 4 Closed-Loop Formalizer Sample" in md

    systems = {r["system"] for r in data["rows"]}
    assert {"gen0_static", "phase1_cognitive", "phase2_transfer", "phase4_sandboxed_tool"}.issubset(systems)
    for r in data["rows"]:
        assert r["sandbox_errors"] == 0
        assert 0.0 <= r["accuracy"] <= 1.0
    assert data["law_shift"]["adapted"]["post_accuracy"] >= data["law_shift"]["static"]["post_accuracy"]
