"""Tests for v0.7.0 Workstream 6:
- Observatory Cryptographic Audit Integrity card (verified & tampered runs)
- Formal Proof Certificate viewer (with XSS escaping)
- Safe ?refresh=<sec> auto-refresh toggle
- Multi-Run Delta Comparison & prometheus-report --compare CLI
- Tier-2 stress scorecard ingestion in Observatory
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from conftest import claims, make_proposal
from prometheus.common.eventlog import EventLog
from prometheus.governor.keys import public_key_hex
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.world import HiddenLawWorld
from prometheus.observatory import (
    build_comparison_report_markdown,
    build_run_report_markdown,
    collect_snapshot,
    render_dashboard_html,
)
from prometheus.observatory.report import main as report_main
from prometheus.observatory.server import make_handler


def test_observatory_audit_integrity_formal_certs_and_tier2_card(setup):
    s = setup
    gov = s["gov"]
    ex = s["exchange"]
    (gov.home / "governor_public_key.txt").write_text(public_key_hex(s["key"]) + "\n", encoding="utf-8")

    b1 = make_proposal(ex, "g1", generation=1, parent=s["gate"].installed_hash, claims_obj=claims(6), proxy=0.6)
    gov.step()
    s["gate"].install(b1.root)

    # Write formalizer_report.json with Lean source including special HTML chars to test escaping
    (ex / "formalizer_report.json").write_text(
        json.dumps({
            "certificates": [{
                "seed": 500,
                "n": 7,
                "verified": True,
                "lean_compat": "4.9",
                "proved_laws": ["commutative", "associative"],
                "refuted_laws": ["idempotent"],
                "lean_source_sha256": "f" * 64,
                "lean_source": "theorem commutative : <script>alert(1)</script> := by decide",
            }]
        }),
        encoding="utf-8",
    )
    (ex / "scorecard.json").write_text(
        json.dumps({
            "tier2_rows": [{
                "system": "v07_adaptive_noise",
                "regime": "bursty_noise_b60",
                "accuracy": 0.906,
                "mean_budget_spent": 52.3,
                "sandbox_errors": 0,
            }],
            "double_law_shift": {
                "static_mean_post": 0.625,
                "adapted_mean_post": 0.914,
                "recovery_gain": 0.289,
            },
        }),
        encoding="utf-8",
    )

    snap = collect_snapshot(ex, governor_home=gov.home, prometheus_dir=ex.parent, now=s["clock"]())
    assert snap["audit_integrity"]["ok"] is True
    assert len(snap["formal_proofs"]["recent_certificates"]) == 1
    assert snap["tier2_stress"]["double_law_shift"]["adapted_mean_post"] == 0.914

    html_doc = render_dashboard_html(snap)
    assert "Cryptographic Audit Integrity" in html_doc
    assert "AUDIT: VERIFIED" in html_doc
    assert "Formal Proof Certificates" in html_doc
    assert "Seed 500" in html_doc
    assert "<script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "Tier-2 Stress &amp; Active Verification Scorecard" in html_doc
    assert "v07_adaptive_noise" in html_doc

    md = build_run_report_markdown(snap)
    assert "## 7. Cryptographic Audit Integrity" in md
    assert "**VERIFIED**" in md

    # Now tamper with an exchange log -> audit_integrity flips to FAILED
    alog = EventLog(ex / "logs" / "agent.jsonl", clock=s["clock"])
    alog.append("ep", {"v": 1})
    rec = json.loads(alog.path.read_text(encoding="utf-8").strip())
    rec["payload"]["v"] = 999
    alog.path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    snap_bad = collect_snapshot(ex, governor_home=gov.home, prometheus_dir=ex.parent, now=s["clock"]())
    assert snap_bad["audit_integrity"]["ok"] is False
    html_bad = render_dashboard_html(snap_bad)
    assert "AUDIT: FAILED" in html_bad


def test_observatory_refresh_query_param_and_safe_escaping(setup):
    s = setup
    gov = s["gov"]
    ex = s["exchange"]
    (gov.home / "governor_public_key.txt").write_text(public_key_hex(s["key"]) + "\n", encoding="utf-8")

    handler = make_handler(ex, governor_home=gov.home, prometheus_dir=ex.parent)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/?refresh=0", timeout=5) as resp:
            body0 = resp.read().decode()
            assert 'http-equiv="refresh"' not in body0
            assert "Auto-refresh paused" in body0

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/?refresh=15", timeout=5) as resp:
            body15 = resp.read().decode()
            assert '<meta http-equiv="refresh" content="15">' in body15

        # Malicious non-numeric refresh param falls back cleanly to 30
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/?refresh=10%22%3E%3Cscript%3E", timeout=5) as resp:
            body_bad = resp.read().decode()
            assert "<script>" not in body_bad
            assert '<meta http-equiv="refresh" content="30">' in body_bad
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_multi_run_delta_and_prometheus_report_compare_cli(tmp_path: Path):
    prom = tmp_path / "prometheus"
    r1 = prom / "run-001"
    r2 = prom / "run-002"
    r1.mkdir(parents=True)
    r2.mkdir(parents=True)

    w0 = HiddenLawWorld(seed=0)
    gt = w0.ground_truth()
    half = {k: (gt[k] if i < 4 else (not gt[k])) for i, k in enumerate(LAW_NAMES)}

    (r1 / "checkpoint.json").write_text(
        json.dumps({"next_episode": 1, "results": {"0": {"claims": half, "truth": gt, "family": w0.family, "spent": 40.0}}}),
        encoding="utf-8",
    )
    (r2 / "checkpoint.json").write_text(
        json.dumps({"next_episode": 1, "results": {"0": {"claims": gt, "truth": gt, "family": w0.family, "spent": 25.0}}}),
        encoding="utf-8",
    )
    (r2 / "multigen_checkpoint.json").write_text(
        json.dumps({"run_id": "run-002", "end_generation": 3, "target_generations": 5, "approvals": 3, "vetoes": 0, "records": []}),
        encoding="utf-8",
    )

    snap1 = collect_snapshot(r1, prometheus_dir=prom)
    snap2 = collect_snapshot(r2, prometheus_dir=prom)

    html1 = render_dashboard_html(snap1)
    assert "Multi-Run Comparison (Deltas vs Active)" in html1
    assert "+50.0%" in html1

    cmp_md = build_comparison_report_markdown(snap1, snap2)
    assert "Comparative Run Report" in cmp_md
    assert "+50.0%" in cmp_md

    out_md = tmp_path / "compare.md"
    rc = report_main([
        "--exchange", str(r1),
        "--compare", str(r2),
        "--prometheus-dir", str(prom),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Comparative Run Report" in text
    assert "## 7. Cryptographic Audit Integrity" in text


def test_redteam_observatory_escapes_malicious_certificate_and_tier2_xss(tmp_path: Path):
    ex = tmp_path / "run-xss"
    ex.mkdir()
    (ex / "formalizer_report.json").write_text(
        json.dumps({
            "certificates": [{
                "seed": "<img src=x onerror=alert(1)>",
                "n": 7,
                "verified": True,
                "lean_compat": "4.9<svg onload=alert(2)>",
                "proved_laws": ["<script>pwn()</script>"],
                "refuted_laws": [],
                "lean_source_sha256": "e" * 64,
                "lean_source": "</pre><script>alert(3)</script>",
            }]
        }),
        encoding="utf-8",
    )
    (ex / "scorecard.json").write_text(
        json.dumps({
            "tier2_rows": [{
                "system": "<script>evil()</script>",
                "regime": "<iframe src=x>",
                "accuracy": 0.9,
                "mean_budget_spent": 40.0,
                "sandbox_errors": 0,
            }],
        }),
        encoding="utf-8",
    )
    snap = collect_snapshot(ex, prometheus_dir=tmp_path)
    out = render_dashboard_html(snap, refresh_s=0)
    assert "<script>" not in out
    assert "<img src=x" not in out
    assert "<svg onload=" not in out
    assert "<iframe " not in out
    assert "&lt;script&gt;evil()&lt;/script&gt;" in out


def test_redteam_observatory_blocks_symlink_sibling_run_traversal(tmp_path: Path):
    prom = tmp_path / "prometheus"
    r1 = prom / "run-001"
    r1.mkdir(parents=True)
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "heartbeat.json").write_text("{}", encoding="utf-8")
    sym = prom / "run-escape"
    sym.symlink_to(outside)

    snap = collect_snapshot(r1, prometheus_dir=prom)
    rids = [r["run_id"] for r in snap["multi_runs"]]
    assert "run-escape" not in rids

    handler = make_handler(r1, prometheus_dir=prom)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/?run=run-escape", timeout=5)
            raise AssertionError("symlink run selector should be rejected")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_redteam_report_compare_flags_tampered_run_integrity_failure(setup):
    s = setup
    gov = s["gov"]
    ex = s["exchange"]
    (gov.home / "governor_public_key.txt").write_text(public_key_hex(s["key"]) + "\n", encoding="utf-8")

    b1 = make_proposal(ex, "g1", generation=1, parent=s["gate"].installed_hash, claims_obj=claims(6), proxy=0.6)
    gov.step()
    s["gate"].install(b1.root)

    # Second run directory with tampered approval token
    ex_bad = ex.parent / "run-tampered"
    (ex_bad / "approvals").mkdir(parents=True)
    (ex_bad / "approvals" / "g1.json").write_text(
        json.dumps({"body": {"decision": "approve", "generation": 1, "variant_hash": "0" * 64}, "sig": "00" * 64}),
        encoding="utf-8",
    )

    snap_good = collect_snapshot(ex, governor_home=gov.home, prometheus_dir=ex.parent, now=s["clock"]())
    snap_bad = collect_snapshot(ex_bad, governor_home=gov.home, prometheus_dir=ex.parent, now=s["clock"]())
    assert snap_good["audit_integrity"]["ok"] is True
    assert snap_bad["audit_integrity"]["ok"] is False

    cmp_md = build_comparison_report_markdown(snap_good, snap_bad)
    assert "**VERIFIED**" in cmp_md
    assert "**FAILED**" in cmp_md


def test_redteam_v07_strategy_tools_pass_governor_and_sandbox_isolation():
    from prometheus.core.strategies import TOOL_BURST_RESILIENT_SCHEDULER, TOOL_LARGE_CARRIER_HUNTER
    from prometheus.governor.policy import Policy
    from prometheus.governor.rules import _scan_python
    from prometheus.runtime.sandbox import run as sandbox_run

    pol = Policy(run_id="r", audit_seeds=[1000], model_pins={})
    sample_inputs = {
        "n_symbols": 7,
        "budget_remaining": 35.0,
        "budget_fraction": 0.125,
        "observations_used": 4,
        "mean_law_confidence": 0.72,
        "min_law_confidence": 0.55,
        "recent_max_surprise": 2.4,
        "law_probs": {k: 0.5 for k in LAW_NAMES},
        "top_candidates": [
            {"kind": "op", "args": ["e0", "e1"], "cost": 1.0, "efe_score": -0.4, "law_eig_bits": 0.65, "n_seen": 1},
            {"kind": "f", "args": ["e2"], "cost": 1.0, "efe_score": -0.3, "law_eig_bits": 0.50, "n_seen": 0},
        ],
    }
    for name, src in (
        ("burst_resilient_scheduler", TOOL_BURST_RESILIENT_SCHEDULER),
        ("large_carrier_hunter", TOOL_LARGE_CARRIER_HUNTER),
    ):
        reasons = _scan_python(f"harness/tools/{name}.py", src, pol)
        assert reasons == [], f"{name} failed governor AST check: {reasons}"
        res = sandbox_run(src, inputs=sample_inputs, wall_seconds=5.0)
        assert res.error is None and not res.timed_out, f"{name} sandbox failed: {res.error}"
        assert res.return_value is None or isinstance(res.return_value, (int, dict))

