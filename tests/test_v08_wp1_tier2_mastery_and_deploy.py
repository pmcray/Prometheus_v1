"""Tests for v0.8.0 WP1 (Tier-2 Burst-Regime HMM, exact inverse witness fix,
blanket-safe tool telemetry, upgraded burst/large-carrier tools) and deployment polish.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from prometheus.core import (
    TOOL_BURST_RESILIENT_SCHEDULER,
    TOOL_LARGE_CARRIER_HUNTER,
    CognitiveAgent,
    EFEParams,
    ExactBayesianBackend,
    ExperimentAction,
    LoadedHarness,
    MeshConfig,
    validate_code_artifact,
)
from prometheus.core.harness_loader import run_harness_tool
from prometheus.lab.world import HiddenLawWorld

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_burst_hmm_rises_on_disagreement_and_decays_on_quiet_agreements():
    be = ExactBayesianBackend(
        EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5, adaptive_noise_max=0.45)
    )
    syms = ["a", "b", "c", "d", "e", "f", "g", "h"]
    be.reset(syms, noise=0.05)
    p0 = be.burst_probability
    assert p0 < 0.20

    # Two consecutive repeat disagreements signal an active burst
    for idx in range(2):
        act = ExperimentAction("combine", (syms[idx], syms[idx + 1]), 1.0)
        be.observe(act, syms[0])
        be.observe(act, syms[1])
    p_peak = be.burst_probability
    assert p_peak > 0.50

    # Subsequent quiet agreements pull burst probability cleanly back down
    for idx in range(2, 7):
        act = ExperimentAction("combine", (syms[idx], syms[idx]), 1.0)
        be.observe(act, syms[idx])
        be.observe(act, syms[idx])
    assert be.burst_probability < p_peak - 0.25
    assert be.burst_probability < 0.25


def test_adaptive_noise_grid_stays_calibrated_on_mixed_bursty_observations():
    """Mixed quiet + brief burst (10 repeat agreements, 2 disagreements) should stay
    calibrated near ~0.10-0.25 rather than blowing up to adaptive_noise_max=0.45."""
    be = ExactBayesianBackend(
        EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5, adaptive_noise_max=0.45)
    )
    syms = ["a", "b", "c", "d", "e", "f", "g", "h"]
    be.reset(syms, noise=0.05)

    # 10 clean repeat agreements
    for i in range(5):
        for j in range(2):
            act = ExperimentAction("combine", (syms[i], syms[j]), 1.0)
            be.observe(act, syms[(i + j) % 8])
            be.observe(act, syms[(i + j) % 8])
    # 2 burst repeat disagreements
    for i in (5, 6):
        act = ExperimentAction("combine", (syms[i], syms[0]), 1.0)
        be.observe(act, syms[i])
        be.observe(act, syms[(i + 1) % 8])

    assert 0.06 <= be.effective_noise <= 0.26


def test_burst_downweighting_preserves_clean_map_until_confirmed():
    """During a detected burst, a single disagreeing outlier should not tie a clean
    sample 50/50, while a second confirming observation should still win cleanly."""
    be = ExactBayesianBackend(
        EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5, adaptive_noise_max=0.45)
    )
    syms = ["a", "b", "c", "d", "e", "f", "g"]
    be.reset(syms, noise=0.05)

    # Trigger active burst state via two repeat disagreements on other cells
    for pair in (("a", "b"), ("b", "c")):
        act = ExperimentAction("combine", pair, 1.0)
        be.observe(act, "a")
        be.observe(act, "d")
    assert be.burst_probability > 0.45

    # Cell (c, d) had one clean observation "e", then one burst outlier "f"
    target = ExperimentAction("combine", ("c", "d"), 1.0)
    be._op_counts[2][3][4] = 1.0
    be._op_totals[2][3] = 1.0
    be._op_q[2][3] = be._cell_posterior_from_counts(be._op_counts[2][3], 1.0)
    be.observe(target, "f")
    # Clean observation keeps slight MAP lead over the down-weighted burst sample
    assert be._op_counts[2][3][4] > be._op_counts[2][3][5]
    # A confirming second observation for "f" still wins cleanly
    be.observe(target, "f")
    assert be._op_counts[2][3][5] > be._op_counts[2][3][4]


def test_inverse_witness_ignores_identity_row_col_without_phantom_penalty():
    """Observing op(x, e) = x and op(e, x) = x (identity check) must not penalize
    has_inverses for x != e because e can never be the inverse of x != e."""
    be = ExactBayesianBackend()
    syms = ["e", "a", "b", "c", "d", "f", "g"]
    be.reset(syms, noise=0.05)

    # Probe ONLY identity row/column for e="e"
    be.observe(ExperimentAction("combine", ("e", "e"), 1.0), "e")
    for x in syms[1:]:
        be.observe(ExperimentAction("combine", ("e", x), 1.0), x)
        be.observe(ExperimentAction("combine", (x, "e"), 1.0), x)

    for x_idx in range(1, len(syms)):
        l1, l0 = be._inv_witness_l1_l0(0, x_idx, be._op_q, be._op_totals)
        assert math.isclose(l1, 1.0, rel_tol=1e-9)
        assert math.isclose(l0, 1.0, rel_tol=1e-9)


def test_upgraded_wp1_tools_validate_and_guard_budget_and_unary_coverage():
    for name, src in (
        ("burst_resilient_scheduler", TOOL_BURST_RESILIENT_SCHEDULER),
        ("large_carrier_hunter", TOOL_LARGE_CARRIER_HUNTER),
    ):
        ok, reasons = validate_code_artifact(src, "tool", run_smoke_test=True)
        assert ok is True, f"{name} failed validation: {reasons}"

    # Budget-ceiling stop triggers cleanly at budget_fraction >= 0.85 when mean_conf >= 0.82
    stop_inputs = {
        "symbols": ["a", "b", "c", "d", "e", "f", "g", "h"],
        "budget": 40.0,
        "remaining_budget": 5.5,
        "budget_fraction": 0.8625,
        "noise": 0.05,
        "effective_noise": 0.12,
        "burst_probability": 0.20,
        "top_identity_symbol": "a",
        "observed_unary_count": 8,
        "observed_binary_count": 30,
        "observations_used": 38,
        "recent_max_surprise": 0.4,
        "entropy_bits": 0.9,
        "min_law_confidence": 0.72,
        "mean_law_confidence": 0.86,
        "law_probs": {
            "commutative": 0.92, "associative": 0.84, "has_identity": 0.99,
            "has_inverses": 0.72, "idempotent": 0.01, "f_involution": 0.95,
            "f_homomorphism": 0.91, "f_bijective": 0.96,
        },
        "top_candidates": [
            {"kind": "combine", "args": ["b", "c"], "cost": 1.0, "efe": -0.60, "law_eig_bits": 0.16, "cell_eig_bits": 0.30, "efe_per_cost": 0.16, "obs_count": 0.0},
        ],
    }
    for src in (TOOL_BURST_RESILIENT_SCHEDULER, TOOL_LARGE_CARRIER_HUNTER):
        res = run_harness_tool(src, stop_inputs)
        assert res.error is None
        assert isinstance(res.return_value, dict)
        assert res.return_value.get("stop") is True

    # On large carrier with incomplete unary coverage, cheap transform beats equal-EIG combine
    unary_inputs = dict(stop_inputs)
    unary_inputs.update({
        "budget_fraction": 0.25,
        "remaining_budget": 30.0,
        "observed_unary_count": 2,
        "observations_used": 10,
        "top_candidates": [
            {"kind": "combine", "args": ["b", "c"], "cost": 1.0, "efe": -0.90, "law_eig_bits": 0.25, "cell_eig_bits": 0.30, "efe_per_cost": 0.25, "obs_count": 0.0},
            {"kind": "transform", "args": ["d"], "cost": 0.5, "efe": -0.82, "law_eig_bits": 0.22, "cell_eig_bits": 0.28, "efe_per_cost": 0.44, "obs_count": 0.0},
        ],
    })
    res_l = run_harness_tool(TOOL_LARGE_CARRIER_HUNTER, unary_inputs)
    assert res_l.error is None
    assert res_l.return_value == {"kind": "transform", "args": ["d"]}


def test_agent_passes_blanket_safe_hmm_and_coverage_telemetry_to_tool():
    seen_keys: set[str] = set()
    world = HiddenLawWorld(seed=12, noise=0.05, budget=25.0)
    harness = LoadedHarness(
        efe_params=EFEParams(adaptive_noise=True),
        mesh=MeshConfig(use_tool_hook=True),
        tool_source=TOOL_BURST_RESILIENT_SCHEDULER,
    )
    agent = CognitiveAgent(harness=harness, rng_seed=12)
    orig = agent._consult_tool

    def _spy(*args, **kwargs):
        seen_keys.update(kwargs.keys())
        return orig(*args, **kwargs)

    agent._consult_tool = _spy  # type: ignore[method-assign]
    res = agent.run_episode(world, learn=False)
    assert res.metrics.sandbox_errors == 0
    assert {"identity_probs", "observed_unary_count", "observed_binary_count"} <= seen_keys


def test_upgrade_governor_script_syntax_dryrun_and_runbook_cli_flags(tmp_path: Path):
    script = REPO_ROOT / "deploy" / "upgrade-governor.sh"
    assert script.is_file()

    # Syntax check
    chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    # Dry-run against isolated temp GOV_ROOT makes zero filesystem changes
    mock_root = tmp_path / "mock_gov"
    fake_whl = tmp_path / "prometheus_v1-0.7.0-py3-none-any.whl"
    fake_whl.write_bytes(b"mock-wheel-bytes")
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "GOV_USER": subprocess.check_output(["id", "-un"], text=True).strip(),
        "GOV_GROUP": subprocess.check_output(["id", "-gn"], text=True).strip(),
        "GOV_ROOT": str(mock_root),
    }
    dry = subprocess.run(
        ["bash", str(script), "--dry-run", "--wheel", str(fake_whl)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "Mode            : DRY-RUN" in dry.stdout
    assert not mock_root.exists()

    # Runbook verify snippet uses --home (matching cli.py), never --governor-home
    runbook = (REPO_ROOT / "COLAB_RUNBOOK.md").read_text(encoding="utf-8")
    verify_idx = runbook.index("prometheus-governor verify")
    snippet = runbook[verify_idx : verify_idx + 220]
    assert "--home /var/lib/prometheus-governor/home" in snippet
    assert "--governor-home" not in snippet
