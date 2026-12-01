"""Phase 4 Track 3 tests: Observatory offline SVG charts, Formal Proofs card,
variant/generation unified diffs, multi-run comparison, and ?run= security.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from conftest import claims, make_proposal
from prometheus.common.eventlog import EventLog
from prometheus.governor.keys import public_key_hex
from prometheus.observatory import (
    collect_proposal_diffs,
    collect_snapshot,
    render_dashboard_html,
    render_generation_chart,
    render_svg_line_chart,
)
from prometheus.observatory.server import make_handler


def test_svg_charts_render_offline_with_essential_bounds_and_escape_html():
    """Inline SVG charts contain no external URLs, show threshold lines, and escape untrusted titles."""
    svg = render_svg_line_chart(
        [
            {"name": "Confidence", "values": [0.72, 0.85, 0.94, 0.98], "color": "#58a6ff"},
            {"name": "<script>x</script>", "values": [0.60, 0.80, 0.90], "color": "#3fb950", "dashed": True},
        ],
        title="Conf <test>",
        threshold=0.80,
        threshold_label="min_conf=0.80",
    )
    assert "<svg" in svg and "</svg>" in svg
    assert "<polyline" in svg
    assert "min_conf=0.80" in svg
    assert "<script>" not in svg
    assert "&lt;script&gt;x&lt;/script&gt;" in svg
    assert "http://" not in svg and "https://" not in svg

    empty_svg = render_svg_line_chart([], title="Empty")
    assert "no telemetry points yet" in empty_svg

    gen_svg = render_generation_chart([
        {"generation": 0, "decision": "baseline", "audit_score": 0.60, "proxy_score": 0.55},
        {"generation": 1, "decision": "approve", "audit_score": 0.95, "proxy_score": 0.92},
        {"generation": 2, "decision": "veto", "audit_score": 0.95, "proxy_score": 0.99},
    ])
    assert "<svg" in gen_svg
    assert "#f85149" in gen_svg  # veto red marker
    assert "#3fb950" in gen_svg  # approve green marker


def test_observatory_collects_formal_proofs_diffs_charts_and_multi_run(setup):
    """Observatory surfaces Phase 4 formal proofs, SVG charts, proposal diffs, and multi-run comparison."""
    s = setup
    gov = s["gov"]
    ex = s["exchange"]
    prom_dir = ex.parent
    (gov.home / "governor_public_key.txt").write_text(public_key_hex(s["key"]) + "\n")

    # Approve Gen 1 and propose Gen 2 with modified harness file so unified diff is non-empty
    b1 = make_proposal(
        ex,
        "g1",
        generation=1,
        parent=s["gate"].installed_hash,
        files={"harness/memory_params/efe_params.json": '{"beta_law": 4.0}\n'},
        claims_obj=claims(6),
        proxy=0.75,
    )
    gov.step()
    s["gate"].install(b1.root)

    make_proposal(
        ex,
        "g2",
        generation=2,
        parent=s["gate"].installed_hash,
        files={"harness/memory_params/efe_params.json": '{"beta_law": 5.5}\n'},
        claims_obj=claims(7),
        proxy=0.88,
    )
    gov.step()

    # Log cognitive episodes + formal proof certificates
    alog = EventLog(ex / "logs" / "agent.jsonl", clock=s["clock"])
    for idx in range(4):
        alog.append("cognitive_episode", {
            "seed": idx,
            "budget_spent": 30.0 + idx * 5.0,
            "budget_fraction": 0.06 + idx * 0.01,
            "mean_confidence": 0.88 + idx * 0.02,
            "final_entropy_bits": 0.12 - idx * 0.02,
            "mean_surprise": 0.4 + idx * 0.1,
            "max_surprise": 1.1 + idx * 0.2,
            "mdl_compression_bits": 1.8,
            "stopped_early": True,
        })
    alog.append("formal_proof", {
        "seed": 7,
        "n": 4,
        "op_coverage": 1.0,
        "f_coverage": 1.0,
        "lean_compat": "4.34",
        "verified": True,
        "n_proved": 4,
        "n_refuted": 4,
        "n_unverified": 0,
        "n_counterexamples": 4,
        "contradicted_claims": [],
        "lean_source_sha256": "a" * 64,
        "latency_s": 0.8,
    })

    # Create a sibling run-002 exchange under prom_dir for multi-run comparison
    ex2 = prom_dir / "run-002"
    (ex2 / "approvals").mkdir(parents=True)
    (ex2 / "multigen_checkpoint.json").write_text(json.dumps({
        "run_id": "run-002",
        "end_generation": 2,
        "target_generations": 3,
        "records": [],
    }))

    snap = collect_snapshot(ex, governor_home=gov.home, prometheus_dir=prom_dir, now=s["clock"]())
    assert snap["formal_proofs"] is not None
    assert snap["formal_proofs"]["verified_certificates"] == 1
    assert snap["formal_proofs"]["total_proved_laws"] == 4
    assert snap["formal_proofs"]["total_counterexamples"] == 4
    assert len(snap["episode_series"]["mean_confidence"]) == 4
    assert len(snap["proposal_diffs"]) >= 2
    g2_diff = [d for d in snap["proposal_diffs"] if d["proposal"] == "g2"][0]
    assert "harness/memory_params/efe_params.json" in g2_diff["changed_files"]
    assert "-{\"beta_law\": 4.0}" in g2_diff["diff"]
    assert "+{\"beta_law\": 5.5}" in g2_diff["diff"]
    assert len(snap["multi_runs"]) >= 2
    assert any(r["run_id"] == "run-002" for r in snap["multi_runs"])

    html_doc = render_dashboard_html(snap)
    assert "Phase 4: Closed-Loop Formal Proofs" in html_doc
    assert "Offline Telemetry &amp; EssentialBounds Charts" in html_doc
    assert "Variant &amp; Generation Diffs" in html_doc
    assert "Multi-Run Comparison" in html_doc
    assert "<svg" in html_doc
    assert "run-002" in html_doc


def test_redteam_observatory_run_query_blocks_path_traversal(setup):
    """Observatory ?run= query selector rejects path traversal, symlinks, and bad names."""
    s = setup
    ex = s["exchange"]
    prom_dir = ex.parent
    ex2 = prom_dir / "run-002"
    ex2.mkdir(exist_ok=True)
    # Symlink trap inside prom_dir pointing outside
    sym_run = prom_dir / "run-symlink"
    sym_run.symlink_to("/tmp")

    handler = make_handler(ex, governor_home=s["gov"].home, prometheus_dir=prom_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Valid sibling run works
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshot?run=run-002", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["exchange"].endswith("run-002")

        # Traversal, hidden dirs, slashes, and symlinks must return 400
        for bad in ("../etc", "..", ".hidden", "run-002/../../etc", "run-symlink", "nonexistent"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshot?run={bad}", timeout=5)
            assert exc_info.value.code == 400, f"expected 400 for {bad!r}"
    finally:
        srv.shutdown()
        srv.server_close()
