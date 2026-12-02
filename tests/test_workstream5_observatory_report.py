"""Workstream 5 tests: Observatory per-theorem prover diagnostics, repair-turn lift,
Pareto frontier telemetry, and unified ``prometheus-report`` Markdown/HTML exporter.
"""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.common.eventlog import EventLog
from prometheus.observatory import (
    build_run_report_html,
    build_run_report_markdown,
    collect_snapshot,
    render_dashboard_html,
)
from prometheus.observatory.report import main as report_main


def _build_rich_exchange(tmp_path: Path) -> tuple[Path, Path]:
    prom = tmp_path / "prometheus"
    ex = prom / "run-002"
    for sub in ("logs", "proposals", "approvals"):
        (ex / sub).mkdir(parents=True)

    alog = EventLog(ex / "logs" / "agent.jsonl")
    alog.append("cognitive_episode", {
        "seed": 200, "episode_idx": 0, "n": 4, "observations_used": 28,
        "budget_spent": 24.5, "budget_fraction": 0.49, "mean_confidence": 0.985,
        "final_entropy_bits": 0.08, "mean_surprise": 0.32, "max_surprise": 1.1,
        "mdl_compression_bits": 4.2, "n_assemblies": 12, "stopped_early": True,
        "stop_reason": "entropy_converged", "llm_calls": 0, "sandbox_errors": 0,
        "transfer_hints": 5, "transfer_source": "asm_01", "transfer_confidence": 0.88,
        "ashby_triggered": False, "learn": True,
    })
    alog.append("formal_proof", {
        "seed": 200, "n": 4, "op_coverage": 1.0, "f_coverage": 1.0,
        "lean_compat": "4.9", "verified": True, "n_proved": 6, "n_refuted": 2,
        "n_unverified": 0, "n_counterexamples": 2, "contradicted_claims": [],
        "lean_source_sha256": "a" * 64, "latency_s": 0.6,
    })

    # Prover checkpoint with per-theorem status + winning turns
    (prom / "prover_goedel-prover-v2-8b.json").write_text(
        json.dumps({
            "model_name": "goedel-prover-v2-8b",
            "lean_toolchain": "leanprover/lean4:v4.9.0",
            "lean_compat": "4.9",
            "use_mathlib": True,
            "prove_mode": "per_theorem",
            "repair_rounds": 2,
            "attempts_per_world": 2,
            "results": {
                "0": {
                    "seed": 0, "family": "cyclic", "proved": True, "latency_s": 12.4,
                    "theorems_proved": 8, "theorems_total": 8, "repairs_used": 1,
                    "per_theorem_status": {
                        "commutative": True, "associative": True, "has_identity": True,
                        "has_inverses": True, "not_idempotent": True, "f_involution": True,
                        "f_homomorphism": True, "f_bijective": True,
                    },
                    "per_theorem_winning_turn": {
                        "commutative": 0, "associative": 1, "has_identity": 0,
                        "has_inverses": 0, "not_idempotent": 0, "f_involution": 0,
                        "f_homomorphism": 0, "f_bijective": 0,
                    },
                },
                "1": {
                    "seed": 1, "family": "symmetric3", "proved": False, "latency_s": 25.0,
                    "error_kind": "lean_compile_error",
                    "theorems_proved": 7, "theorems_total": 8, "repairs_used": 2,
                    "per_theorem_status": {
                        "not_commutative": True, "associative": False, "has_identity": True,
                        "has_inverses": True, "not_idempotent": True, "not_f_involution": True,
                        "not_f_homomorphism": True, "f_bijective": True,
                    },
                    "per_theorem_winning_turn": {
                        "not_commutative": 0, "has_identity": 0, "has_inverses": 2,
                        "not_idempotent": 0, "not_f_involution": 0, "not_f_homomorphism": 0,
                        "f_bijective": 0,
                    },
                },
            },
        }),
        encoding="utf-8",
    )

    # Multi-gen checkpoint with Pareto frontier
    (ex / "multigen_checkpoint.json").write_text(
        json.dumps({
            "run_id": "run-002",
            "model_pins": {"cortex": "qwen3-8b@" + "b" * 40},
            "start_generation": 0,
            "end_generation": 2,
            "target_generations": 3,
            "approvals": 2,
            "vetoes": 0,
            "timeouts": 0,
            "records": [{"round_idx": 0, "variant_name": "g1", "decision": "approve"}],
            "pareto_frontier": [
                {
                    "label": "comutation_budget_tool",
                    "generation": 2,
                    "dev_accuracy": 0.975,
                    "mean_budget_spent": 20.1,
                    "bound_violations": 0,
                    "sandbox_errors": 0,
                }
            ],
        }),
        encoding="utf-8",
    )
    return prom, ex


def test_observatory_collects_per_theorem_prover_diagnostics_and_pareto_frontier(tmp_path: Path):
    prom, ex = _build_rich_exchange(tmp_path)
    snap = collect_snapshot(ex, prometheus_dir=prom)

    provers = snap["prover_bakeoff"]
    assert len(provers) == 1
    p = provers[0]
    assert p["use_mathlib"] is True
    assert p["per_theorem_pass_rate"]["commutative"] == 1.0
    assert p["per_theorem_pass_rate"]["associative"] == 0.5
    assert p["repair_turn_histogram"] == {"turn_0": 13, "turn_1": 1, "turn_2": 1}
    assert p["repair_recovery_rate"] == round(2 / 15, 4)
    assert p["error_breakdown"] == {"lean_compile_error": 1}

    assert len(snap["multigen"]["pareto_frontier"]) == 1

    html = render_dashboard_html(snap)
    assert "Per-Theorem Diagnostics" in html
    assert "per-theorem breakdown" in html
    assert "repair lift" in html
    assert "Pareto frontier" in html


def test_prometheus_report_cli_writes_markdown_html_and_json(tmp_path: Path):
    prom, ex = _build_rich_exchange(tmp_path)
    out_md = tmp_path / "out" / "report.md"
    out_html = tmp_path / "out" / "report.html"
    out_json = tmp_path / "out" / "snap.json"

    rc = report_main([
        "--exchange", str(ex),
        "--prometheus-dir", str(prom),
        "--out-md", str(out_md),
        "--out-html", str(out_html),
        "--out-json", str(out_json),
    ])
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    assert "# Prometheus v1 Experiment Report" in md
    assert "Per-Theorem Breakdown" in md
    assert "Multi-Gen Pareto Frontier" in md
    assert "comutation_budget_tool" in md
    assert "repair lift" in md

    html = out_html.read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' not in html
    assert "Prometheus v1 Observatory" in html

    snap_loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert snap_loaded["prover_bakeoff"][0]["model_name"] == "goedel-prover-v2-8b"
    assert build_run_report_markdown(snap_loaded) == md
    assert build_run_report_html(snap_loaded) == html
