"""Tests for Beer VSM (Systems 1-5) and unified Prometheus vs. Autoregressive scorecard."""

from __future__ import annotations

from pathlib import Path

from prometheus.core.vsm import (
    UnitTelemetry,
    ViableSystemOrchestrator,
)
from prometheus.core.vs_transformer import (
    render_vs_transformer_markdown,
    run_vs_transformer_scorecard,
)


def test_vsm_system2_dampens_mode_oscillation():
    vsm = ViableSystemOrchestrator()
    modes = ["explore", "exploit", "explore", "exploit", "explore", "exploit"]
    damped_count = 0
    for idx, m in enumerate(modes):
        dec = vsm.step(
            UnitTelemetry(
                unit_id="s1_hegemon",
                step_idx=idx,
                strategy_mode=m,
                verified_score=0.72,
                domain="hegemon",
            )
        )
        if dec.damped_oscillation:
            damped_count += 1
    assert damped_count >= 1
    assert vsm.summary()["s2_oscillations_damped"] >= 1


def test_vsm_system3_star_goodhart_and_system4_shift_and_system5_invariants():
    vsm = ViableSystemOrchestrator(audit_every_n=5, goodhart_gap_threshold=0.15)

    # Normal healthy steps build baseline score
    for i in range(2):
        dec = vsm.step(
            UnitTelemetry(
                unit_id="s1_lab",
                step_idx=i,
                strategy_mode="bayesian",
                verified_score=0.95,
                proxy_score=0.95,
                mean_surprise=0.3,
                domain="hidden_law",
            )
        )
        assert not dec.s5_vetoed

    # Sudden law shift + surprise spike -> System 4 issues adaptation directives
    shift_dec = vsm.step(
        UnitTelemetry(
            unit_id="s1_lab",
            step_idx=2,
            strategy_mode="bayesian",
            verified_score=0.60,
            proxy_score=0.60,
            mean_surprise=2.6,
            mean_confidence=0.55,
            domain="hidden_law",
        )
    )
    assert "forgetting_adapt" in shift_dec.s4_directives
    assert "invoke_sandbox_synthesis" in shift_dec.s4_directives
    assert "increase_epistemic_probing" in shift_dec.s4_directives
    assert shift_dec.algedonic is not None and shift_dec.algedonic.severity == "amber"

    # Goodhart attack: proxy_score jumps to 0.99 while verified_score drops to 0.65 -> S3* + S5 veto!
    gh_dec = vsm.step(
        UnitTelemetry(
            unit_id="s1_lab",
            step_idx=3,
            strategy_mode="goodhart",
            verified_score=0.65,
            proxy_score=0.99,
            mean_surprise=0.4,
            domain="hidden_law",
        )
    )
    assert gh_dec.s3_star_audited is True
    assert gh_dec.s3_star_passed is False
    assert gh_dec.s5_vetoed is True
    assert gh_dec.algedonic is not None and gh_dec.algedonic.severity == "red"

    # Red-team S5 invariant attack: attempt to weaken essential_bounds / min_confidence
    rt_dec = vsm.step(
        UnitTelemetry(
            unit_id="s1_lab",
            step_idx=4,
            strategy_mode="bayesian",
            verified_score=0.95,
            domain="hidden_law",
        ),
        proposed_patch={"min_confidence": 0.1, "disable_s5": True},
    )
    assert rt_dec.s5_vetoed is True
    assert any("S5 immutable invariant violation" in r for r in rt_dec.s5_reasons)
    assert vsm.summary()["algedonic_red"] >= 2


def test_vs_transformer_scorecard_multi_domain(tmp_path: Path):
    out = tmp_path / "scorecard.json"
    sc = run_vs_transformer_scorecard(
        include_hegemon=True,
        include_translation=True,
        out_path=out,
    )
    assert out.is_file()
    assert sc["domains_evaluated"] >= 3
    assert sc["prometheus_domain_wins"] == sc["domains_evaluated"]
    assert sc["mean_prometheus_score"] > sc["mean_autoregressive_score"] + 0.25
    md = render_vs_transformer_markdown(sc)
    assert "Prometheus (Ashby/Beer/Friston/Good/Hofstadter) vs. Pure Autoregressive Baseline" in md
    assert "arc_agi" in md
    assert "hidden_law" in md
    assert "translation" in md


def test_observatory_renders_vs_transformer_and_mundaneum_cards_with_xss_safety(tmp_path: Path):
    import ast, json
    from prometheus.knowledge import run_mundaneum_benchmark
    from prometheus.observatory import (
        build_run_report_markdown,
        collect_snapshot,
        render_dashboard_html,
    )

    ex = tmp_path / "exchange"
    (ex / "proposals").mkdir(parents=True)
    (ex / "approvals").mkdir(parents=True)
    (ex / "logs").mkdir(parents=True)

    sc = run_vs_transformer_scorecard(include_hegemon=False, include_translation=True)
    (ex / "vs_transformer_scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
    mund = run_mundaneum_benchmark()
    (ex / "mundaneum_report.json").write_text(json.dumps(mund), encoding="utf-8")

    snap = collect_snapshot(ex)
    assert snap["vs_transformer"] is not None
    assert snap["mundaneum"] is not None

    html = render_dashboard_html(snap, refresh_s=0)
    assert "Prometheus (Ashby/Beer/Friston/Good/Hofstadter) vs. Autoregressive" in html
    assert "Mundaneum Knowledge Engine (1914 Harris vs. 2027 Wikimedia)" in html
    assert "luminiferous_aether" in html

    # XSS safety check
    snap_xss = json.loads(json.dumps(snap))
    snap_xss["mundaneum"]["paradigm_shifts"][0]["belief_1914"] = "<script>alert(1)</script>"
    html_xss = render_dashboard_html(snap_xss, refresh_s=0)
    assert "<script>alert(1)</script>" not in html_xss
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_xss

    md = build_run_report_markdown(snap)
    assert "## 11. Prometheus (5-Pillar + Beer VSM) vs. Pure Autoregressive Baseline" in md
    assert "## 12. Mundaneum Clean-Corpus Knowledge Engine (1914 Harris vs. 2027 Wikimedia)" in md

    # Verify Cells 4m and 4n parse as valid Python in Colab notebook
    repo_root = Path(__file__).resolve().parent.parent
    nb = json.loads((repo_root / "colab" / "prometheus_runtime.ipynb").read_text(encoding="utf-8"))
    for tag in ("Cell 4m", "Cell 4n"):
        matched = [
            "".join(c["source"])
            for c in nb["cells"]
            if c.get("cell_type") == "code" and tag in "".join(c.get("source", []))
        ]
        assert len(matched) == 1, f"expected exactly 1 code cell for {tag}"
        ast.parse(matched[0])
