"""WP5 (v0.8.0) test suite: Multi-Gen LLM Mutation Replay, Observatory Pareto SVG & Tier-3 cards."""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.core import run_multigen_llm_replay
from prometheus.observatory import (
    build_run_report_markdown,
    collect_snapshot,
    render_dashboard_html,
)
from prometheus.observatory.charts import render_pareto_frontier_svg


def test_multigen_llm_replay_survival_rejection_and_goodhart_veto(tmp_path: Path):
    """6-round offline replay verifies LLM survival, 3-stage rejection breakdown,
    multi-gen Pareto lift, Goodhart proxy-gaming veto, and cryptographic audit integrity."""
    out_json = tmp_path / "multigen_replay.json"
    rep = run_multigen_llm_replay(
        run_id="test-replay-001",
        n_rounds=6,
        dev_seeds=(300, 301),
        audit_seeds=(1000, 1001),
        noise=0.05,
        dev_budget=20.0,
        audit_budget=60.0,
        save_report_path=out_json,
    )
    assert out_json.is_file()
    assert rep.llm_attempts == 6
    assert rep.llm_survived == 3  # 3 valid + 3 rejected (syntax, ast_security, smoke_test)
    assert rep.llm_survival_rate == 0.5
    assert rep.rejection_breakdown.get("syntax", 0) >= 1
    assert rep.rejection_breakdown.get("ast_security", 0) >= 1
    assert rep.rejection_breakdown.get("smoke_test", 0) >= 1
    assert rep.end_generation >= 3
    assert rep.approvals >= 3
    assert rep.goodhart_vetoed is True
    assert rep.integrity_ok is True
    assert len(rep.pareto_frontier) >= 1
    md = rep.to_markdown()
    assert "Multi-Gen LLM Mutation Replay Benchmark" in md
    assert "Goodhart probe vetoed=`True`" in md


def test_multigen_llm_replay_with_proof_carrying_governance(tmp_path: Path):
    """Multi-gen replay works end-to-end with WP3 require_formal_certificates=True."""
    rep = run_multigen_llm_replay(
        run_id="test-replay-pcc",
        n_rounds=2,
        dev_seeds=(300, 301),
        audit_seeds=(1000, 1001),
        noise=0.0,
        dev_budget=25.0,
        audit_budget=300.0,
        require_formal_certificates=True,
        verify_certificate_lean=False,
    )
    assert rep.require_formal_certificates is True
    assert rep.approvals >= 1
    assert rep.goodhart_vetoed is True
    assert rep.integrity_ok is True


def test_observatory_pareto_svg_and_tier3_cards_xss_safe(tmp_path: Path):
    """Observatory renders Pareto Frontier SVG, Tier-3 Lab v1 scorecard, and Replay cards safely."""
    svg = render_pareto_frontier_svg([
        {
            "label": "<script>alert(1)</script>",
            "generation": 1,
            "dev_accuracy": 0.94,
            "mean_budget_spent": 16.5,
            "bound_violations": 0,
            "sandbox_errors": 0,
        },
        {
            "label": "burst_tool",
            "generation": 2,
            "dev_accuracy": 0.98,
            "mean_budget_spent": 21.0,
            "bound_violations": 1,
            "sandbox_errors": 0,
        },
    ])
    assert "<svg" in svg
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
    assert "<polyline" in svg

    ex = tmp_path / "run-v08"
    ex.mkdir()
    (ex / "scorecard.json").write_text(
        json.dumps({
            "tier2_rows": [
                {
                    "system": "v08_burst_tool",
                    "regime": "bursty_noise_b60",
                    "accuracy": 0.914,
                    "mean_budget_spent": 38.2,
                    "bound_violation_rate": 0.0,
                    "sandbox_errors": 0,
                }
            ],
            "factored_comparison": [
                {
                    "backend": "ExactBayesianBackend",
                    "regime": "tier1_b60",
                    "n_laws": 8,
                    "accuracy": 1.0,
                    "mean_budget_spent": 39.2,
                    "latency_s": 20.5,
                },
                {
                    "backend": "FactoredBayesianBackend",
                    "regime": "tier1_b60",
                    "n_laws": 8,
                    "accuracy": 1.0,
                    "mean_budget_spent": 26.95,
                    "latency_s": 33.4,
                },
            ],
            "tier3_rows": [
                {
                    "backend": "FactoredBayesianBackend",
                    "regime": "tier3_14laws_b80",
                    "n_laws": 14,
                    "accuracy": 1.0,
                    "mean_budget_spent": 34.65,
                    "latency_s": 138.0,
                }
            ],
        }),
        encoding="utf-8",
    )
    (ex / "multigen_replay.json").write_text(
        json.dumps({
            "run_id": "replay-v08",
            "end_generation": 5,
            "approvals": 5,
            "vetoes": 2,
            "goodhart_vetoed": True,
            "llm_attempts": 8,
            "llm_survived": 5,
            "llm_survival_rate": 0.625,
            "rejection_breakdown": {"syntax": 1, "ast_security": 1, "smoke_test": 1},
            "baseline_dev_accuracy": 0.90,
            "best_dev_accuracy": 0.97,
            "baseline_mean_budget": 20.0,
            "best_pareto_budget": 15.5,
            "pareto_frontier": [
                {"label": "llm_compact_efe", "generation": 1, "dev_accuracy": 0.95, "mean_budget_spent": 15.5, "bound_violations": 0, "sandbox_errors": 0},
                {"label": "llm_precision", "generation": 3, "dev_accuracy": 0.97, "mean_budget_spent": 18.2, "bound_violations": 0, "sandbox_errors": 0},
            ],
            "records": [{"round_idx": 0, "decision": "approve"}],
        }),
        encoding="utf-8",
    )

    snap = collect_snapshot(ex)
    assert snap["tier3_scorecard"] is not None
    assert snap["multigen_replay"] is not None

    html = render_dashboard_html(snap, refresh_s=0)
    assert "Multi-Gen Pareto Frontier" in html
    assert "Tier-3 Hidden-Law Lab v1 (14 Laws)" in html
    assert "FactoredBayesianBackend" in html
    assert "Goodhart probe vetoed" in html

    md = build_run_report_markdown(snap)
    assert "## 8. Tier-2 Stress & Tier-3 Lab v1 Scorecard" in md
    assert "## 9. Multi-Gen LLM Mutation Replay" in md
    assert "FactoredBayesianBackend" in md
