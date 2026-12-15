"""Minimal local HTTP server and HTML renderer for the Observatory dashboard."""

from __future__ import annotations

import html
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..core.blanket import DEFAULT_ESSENTIAL_BOUNDS
from .charts import render_generation_chart, render_pareto_frontier_svg, render_svg_line_chart
from .collector import collect_snapshot

_SAFE_RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _bar(val: float | None) -> str:
    if val is None:
        return ""
    pct = max(0.0, min(100.0, float(val) * 100.0))
    return f'<div class="bar"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'


def _parse_refresh_param(raw: str | None, default: int = 30) -> int:
    """Parse ``?refresh=<sec>`` safely: ``0`` disables refresh, else clamp ``5..300``."""
    if raw is None or not str(raw).strip():
        return default
    try:
        val = int(str(raw).strip())
    except ValueError:
        return default
    if val <= 0:
        return 0
    return max(5, min(300, val))


def render_dashboard_html(snap: dict[str, Any], *, refresh_s: int | None = 30) -> str:
    """Render a self-contained HTML dashboard from a snapshot dict."""
    status = snap.get("overall_status", "UNKNOWN")
    badge_cls = {
        "HEALTHY": "ok",
        "HALTED": "danger",
        "LOG_CORRUPTED": "danger",
        "BAD_SIGNATURE": "danger",
        "STALE_HEARTBEAT": "warn",
        "NO_HEARTBEAT": "warn",
    }.get(status, "warn")

    hb = snap.get("heartbeat") or {}
    st = snap.get("state") or {}
    pol = snap.get("policy") or {}
    cog = snap.get("cognitive") or {}
    mem = snap.get("memory") or {}
    tr = snap.get("transfer") or {}
    ashby = snap.get("ashby") or {}
    law_shift = snap.get("law_shift") or {}
    multigen = snap.get("multigen") or {}
    formal = snap.get("formal_proofs") or {}
    audit_int = snap.get("audit_integrity") or {}
    tier2_stress = snap.get("tier2_stress") or {}
    tier3_sc = snap.get("tier3_scorecard") or {}
    mg_replay = snap.get("multigen_replay") or {}
    hegemon_mg = snap.get("hegemon_multigen") or {}
    hegemon_rep = snap.get("hegemon_replay") or {}
    vs_tr = snap.get("vs_transformer") or {}
    mundaneum = snap.get("mundaneum") or {}
    hg_gauntlet = snap.get("hegemon_gauntlet") or {}
    hg_lc = snap.get("hegemon_learning_curve") or {}
    arc_official = snap.get("arc_official") or {}
    arc_ws_lc = snap.get("arc_wake_sleep_curve") or {}
    arc_governed = snap.get("arc_governed") or {}
    ep_series = snap.get("episode_series") or {}
    cp_series = snap.get("checkpoint_series") or []
    prop_diffs = snap.get("proposal_diffs") or []
    multi_runs = snap.get("multi_runs") or []
    ashby_status = ashby.get("status", "—")
    ashby_cls = "ok" if ashby_status == "HOMEOSTATIC" else ("warn" if ashby_status == "STRESSED" else "muted")
    ashby_reasons = ", ".join(ashby.get("active_reasons") or []) or "none"

    # Cryptographic Audit Integrity badge & check breakdown
    ai_checks = audit_int.get("checks") or []
    ai_errors = audit_int.get("errors") or []
    ai_passed = sum(1 for c in ai_checks if c.get("ok"))
    if not audit_int:
        ai_badge, ai_cls = "UNCHECKED", "muted"
    elif audit_int.get("ok"):
        ai_badge, ai_cls = "VERIFIED", "ok"
    else:
        ai_badge, ai_cls = "FAILED", "danger"
    ai_detail_rows = "".join(
        f"<tr><td><code>{_esc(c.get('name'))}</code></td>"
        f"<td><span class=\"pill {'ok' if c.get('ok') else 'danger'}\">{'PASS' if c.get('ok') else 'FAIL'}</span></td>"
        f"<td>{_esc(c.get('detail'))}</td></tr>"
        for c in ai_checks
    )
    ai_details_html = (
        "<details class=\"diff-item\">"
        f"<summary>Integrity checks ({ai_passed}/{len(ai_checks)} passed, {len(ai_errors)} errors)</summary>"
        "<table><thead><tr><th>Check</th><th>Status</th><th>Detail</th></tr></thead>"
        f"<tbody>{ai_detail_rows}</tbody></table>"
        "</details>"
        if ai_checks
        else ""
    )

    run_id = hb.get("run_id") or pol.get("run_id") or "—"
    gen_str = (
        f"{st.get('generation', '—')} / {pol.get('max_generations', '—')}"
        if st else "—"
    )

    # Decision rows (prefer governor decisions.jsonl, fall back to exchange/approvals)
    decisions = snap.get("decisions") or snap.get("approvals") or []
    decision_rows = []
    for d in reversed(decisions[-30:]):
        dec = str(d.get("decision", "—"))
        dec_cls = "ok" if dec == "approve" else ("danger" if dec in ("veto", "KILL") else "muted")
        reasons = "; ".join(str(r) for r in (d.get("reasons") or []))
        decision_rows.append(
            "<tr>"
            f"<td>{_esc(d.get('proposal', '—'))}</td>"
            f"<td>{_esc(d.get('generation', '—'))}</td>"
            f'<td><span class="pill {dec_cls}">{_esc(dec)}</span></td>'
            f"<td>{_fmt_pct(d.get('audit_score'))}</td>"
            f"<td>{_fmt_pct(d.get('proxy_score'))}</td>"
            f"<td>{_esc(reasons)}</td>"
            "</tr>"
        )
    if not decision_rows:
        decision_rows.append('<tr><td colspan="6" class="muted">No decisions recorded yet.</td></tr>')

    # Pending proposals
    pending = snap.get("pending_proposals") or []
    pending_rows = [
        f"<tr><td>{_esc(p['name'])}</td><td>{_esc(p.get('generation', '—'))}</td>"
        f"<td>{'yes' if p.get('ready') else 'no'}</td>"
        f"<td>{'yes' if p.get('has_claims') else 'no'}</td></tr>"
        for p in pending
    ] or ['<tr><td colspan="4" class="muted">No pending proposals.</td></tr>']

    # Log integrity
    logs = snap.get("logs") or []
    log_rows = []
    for entry in logs:
        cls = "ok" if entry["ok"] else "danger"
        state_txt = "VALID" if entry["ok"] else f"CORRUPT (seq {entry.get('first_bad_seq')}): {entry.get('reason')}"
        log_rows.append(
            f"<tr><td>{_esc(entry['label'])}</td><td>{_esc(entry['records'])}</td>"
            f'<td><span class="pill {cls}">{_esc(state_txt)}</span></td></tr>'
        )
    if not log_rows:
        log_rows.append('<tr><td colspan="3" class="muted">No event logs found.</td></tr>')

    # Bake-off leaderboard
    bakeoff = snap.get("bakeoff") or []
    bakeoff_rows = []
    for i, b in enumerate(bakeoff):
        lat = f"{b['mean_latency_s']:.2f}s" if b.get("mean_latency_s") is not None else "—"
        tag = " ★" if i == 0 and len(bakeoff) > 1 else ""
        bakeoff_rows.append(
            "<tr>"
            f"<td>{_esc(b['model_name'])}{tag}</td>"
            f"<td>{_esc(b['episodes'])}</td>"
            f"<td>{_fmt_pct(b.get('accuracy'))} {_bar(b.get('accuracy'))}</td>"
            f"<td>{_esc(b.get('n_errors', 0))}</td>"
            f"<td>{_esc(lat)}</td>"
            "</tr>"
        )
    if not bakeoff_rows:
        bakeoff_rows.append('<tr><td colspan="5" class="muted">No bake-off checkpoints found.</td></tr>')

    # Lean 4 prover bake-off leaderboard + per-theorem & repair diagnostics
    prover_rows = []
    prover_detail_blocks = []
    for p_entry in (snap.get("prover_bakeoff") or []):
        plat = f"{p_entry['mean_latency_s']:.2f}s" if p_entry.get("mean_latency_s") is not None else "—"
        ml_tag = " +Mathlib" if p_entry.get("use_mathlib") else " (stdlib)"
        mode_parts = []
        if p_entry.get("prove_mode") and p_entry.get("prove_mode") != "whole_file":
            mode_parts.append(str(p_entry["prove_mode"]))
        if p_entry.get("use_structural_hints"):
            mode_parts.append("hints")
        if p_entry.get("use_lemma_handoff"):
            mode_parts.append("handoff")
        mode_tag = f" [{'+'.join(mode_parts)}]" if mode_parts else ""
        thm_pct = (
            f" · thm {_fmt_pct(p_entry.get('mean_theorem_pass_rate'))}"
            if p_entry.get("mean_theorem_pass_rate") is not None
            else ""
        )
        handoff_n = int(p_entry.get("total_lemmas_handed_off") or 0)
        handoff_tag = f" · handoffs {handoff_n}" if (handoff_n > 0 or p_entry.get("use_lemma_handoff")) else ""
        prover_rows.append(
            "<tr>"
            f"<td>{_esc(p_entry['model_name'])}{_esc(mode_tag)}</td>"
            f"<td><code>{_esc(p_entry.get('lean_toolchain', '—'))}{_esc(ml_tag)}</code></td>"
            f"<td>{_esc(p_entry.get('n_proved', 0))}/{_esc(p_entry.get('n_worlds', 0))} "
            f"(pass@{_esc(p_entry.get('attempts_per_world', 1))}){_esc(thm_pct)}{_esc(handoff_tag)}</td>"
            f"<td>{_fmt_pct(p_entry.get('pass_rate'))} {_bar(p_entry.get('pass_rate'))}</td>"
            f"<td>{_esc(plat)}</td>"
            "</tr>"
        )
        ptpr = p_entry.get("per_theorem_pass_rate") or {}
        rhist = p_entry.get("repair_turn_histogram") or {}
        if ptpr or rhist:
            thm_trs = "".join(
                f"<tr><td>{_esc(law)}</td><td>{_fmt_pct(rate)}</td><td>{_bar(rate)}</td></tr>"
                for law, rate in sorted(ptpr.items())
            )
            turn_summary = (
                ", ".join(f"{k}: {v}" for k, v in sorted(rhist.items()))
                if rhist
                else "no turn histogram recorded"
            )
            rec_pct = (
                f" · repair lift {_fmt_pct(p_entry.get('repair_recovery_rate'))}"
                if p_entry.get("repair_recovery_rate") is not None
                else ""
            )
            prover_detail_blocks.append(
                "<details class=\"diff-item\">"
                f"<summary><strong>{_esc(p_entry['model_name'])}</strong> per-theorem breakdown "
                f"<span class=\"muted\">({ _esc(turn_summary) }{_esc(rec_pct)})</span></summary>"
                + (
                    "<table><thead><tr><th>Law Theorem</th><th>Pass Rate</th><th>Bar</th></tr></thead>"
                    f"<tbody>{thm_trs}</tbody></table>"
                    if thm_trs
                    else ""
                )
                + "</details>"
            )
    if not prover_rows:
        prover_rows.append('<tr><td colspan="5" class="muted">No Lean 4 prover checkpoints found.</td></tr>')
    prover_details_html = "".join(prover_detail_blocks)

    ls_gain = law_shift.get("recovery_gain")
    ls_gain_str = f"{ls_gain * 100:+.1f}%" if isinstance(ls_gain, (int, float)) else "—"
    mg_pins_str = ", ".join(f"{k}={v[:18]}…" if len(v) > 20 else f"{k}={v}" for k, v in (multigen.get("model_pins") or {}).items()) or "—"

    # Checkpoint per-law breakdown
    cp = snap.get("checkpoint")
    law_rows = []
    if cp and cp.get("per_law"):
        for law, acc in sorted(cp["per_law"].items()):
            law_rows.append(
                f"<tr><td>{_esc(law)}</td><td>{_fmt_pct(acc)}</td><td>{_bar(acc)}</td></tr>"
            )
    else:
        law_rows.append('<tr><td colspan="3" class="muted">No episode checkpoint yet.</td></tr>')

    # Offline inline SVG charts (zero external JS/CDN)
    bounds = DEFAULT_ESSENTIAL_BOUNDS
    conf_series: list[dict[str, Any]] = []
    if ep_series.get("mean_confidence"):
        conf_series.append({"name": "Confidence", "values": ep_series["mean_confidence"], "color": "#58a6ff"})
    if cp_series:
        conf_series.append({"name": "Checkpoint Acc", "values": cp_series, "color": "#3fb950", "dashed": True})
    chart_conf = render_svg_line_chart(
        conf_series,
        title="Confidence & Rolling Accuracy vs EssentialBound",
        y_min=0.0,
        y_max=1.0,
        threshold=bounds.min_confidence,
        threshold_label=f"min_conf={bounds.min_confidence:.2f}",
        threshold_color="#f85149",
    )
    budget_series: list[dict[str, Any]] = []
    if ep_series.get("budget_fraction"):
        budget_series.append({"name": "Budget Frac", "values": ep_series["budget_fraction"], "color": "#e3b341"})
    if ep_series.get("final_entropy_bits"):
        budget_series.append({"name": "Entropy (bits)", "values": ep_series["final_entropy_bits"], "color": "#a371f7", "dashed": True})
    chart_budget = render_svg_line_chart(
        budget_series,
        title="Budget Fraction & Entropy vs EssentialBound",
        y_min=0.0,
        y_max=1.0,
        threshold=bounds.max_budget_fraction,
        threshold_label=f"max_budget={bounds.max_budget_fraction:.2f}",
        threshold_color="#f85149",
    )
    surp_series: list[dict[str, Any]] = []
    if ep_series.get("mean_surprise"):
        surp_series.append({"name": "Mean Surprise", "values": ep_series["mean_surprise"], "color": "#58a6ff"})
    if ep_series.get("max_surprise"):
        surp_series.append({"name": "Max Surprise", "values": ep_series["max_surprise"], "color": "#d29922", "dashed": True})
    chart_surprise = render_svg_line_chart(
        surp_series,
        title="Bayesian Surprise (nats) vs EssentialBound",
        y_min=0.0,
        y_max=max(3.0, bounds.max_rolling_surprise + 0.5),
        threshold=bounds.max_rolling_surprise,
        threshold_label=f"max_surp={bounds.max_rolling_surprise:.2f}",
        threshold_color="#f85149",
    )
    chart_gen = render_generation_chart(snap.get("trajectory") or [])

    # Variant / generation unified diffs
    diff_blocks = []
    for item in reversed(prop_diffs[-12:]):
        comp = f"vs {item['compared_to']}" if item.get("compared_to") else "initial bundle"
        changed = ", ".join(item.get("changed_files") or []) or "no file changes"
        diff_txt = item.get("diff") or "(no textual diff)"
        diff_blocks.append(
            "<details class=\"diff-item\">"
            f"<summary><strong>{_esc(item.get('proposal'))}</strong> "
            f"(gen {_esc(item.get('generation'))}, {_esc(comp)}) &mdash; "
            f"<span class=\"muted\">{_esc(changed)}</span></summary>"
            f"<pre class=\"diff-pre\">{_esc(diff_txt)}</pre>"
            "</details>"
        )
    if not diff_blocks:
        diff_blocks.append('<p class="muted">No proposal bundles found to diff yet.</p>')

    # Multi-run comparison rows (with delta vs active run)
    active_run = next((r for r in multi_runs if r.get("active")), None)
    active_acc = active_run.get("accuracy") if active_run else None
    active_app = int(active_run.get("approvals", 0)) if active_run else 0
    multi_run_rows = []
    for r in multi_runs:
        rid = str(r.get("run_id", ""))
        is_act = bool(r.get("active"))
        link = (
            f"<strong>{_esc(rid)}</strong> <span class=\"pill ok\">active</span>"
            if is_act
            else f'<a href="/?run={_esc(rid)}" style="color:var(--accent)">{_esc(rid)}</a>'
        )
        mg_str = (
            f"{r['multigen_end_gen']} / {r['multigen_target']}"
            if r.get("multigen_end_gen") is not None else "—"
        )
        r_acc = r.get("accuracy")
        if is_act:
            delta_acc = "baseline"
            delta_app = "0"
        else:
            if isinstance(r_acc, (int, float)) and isinstance(active_acc, (int, float)):
                delta_acc = f"{(r_acc - active_acc) * 100:+.1f}%"
            else:
                delta_acc = "—"
            delta_app = f"{int(r.get('approvals', 0)) - active_app:+d}"
        multi_run_rows.append(
            "<tr>"
            f"<td>{link}</td>"
            f"<td>{_esc(r.get('episodes', 0))}</td>"
            f"<td>{_fmt_pct(r_acc)}</td>"
            f"<td>{_esc(delta_acc)}</td>"
            f"<td>{_esc(r.get('approvals', 0))} / {_esc(r.get('vetoes', 0))} ({_esc(delta_app)})</td>"
            f"<td>{_esc(r.get('ashby_status', '—'))}</td>"
            f"<td>{_esc(mg_str)}</td>"
            "</tr>"
        )
    multi_run_section = ""
    if len(multi_run_rows) >= 2:
        multi_run_section = (
            '<div class="card">'
            "<h2>Multi-Run Comparison (Deltas vs Active)</h2>"
            "<table>"
            "<thead><tr><th>Run</th><th>Episodes</th><th>Accuracy</th><th>&Delta; Acc</th><th>Approvals / Vetoes (&Delta;)</th><th>Ashby</th><th>Multi-Gen</th></tr></thead>"
            f"<tbody>{''.join(multi_run_rows)}</tbody>"
            "</table>"
            "</div>"
        )

    # Formal Proof Certificate viewer
    cert_blocks = []
    for cert in reversed(formal.get("recent_certificates") or []):
        c_ok = bool(cert.get("verified"))
        c_cls = "ok" if c_ok else "warn"
        c_sha = str(cert.get("lean_source_sha256") or "—")[:16]
        c_proved = ", ".join(cert.get("proved_laws") or []) or f"{cert.get('n_proved', 0)} laws"
        c_refuted = ", ".join(cert.get("refuted_laws") or []) or f"{cert.get('n_refuted', 0)} laws"
        c_src = cert.get("lean_source")
        src_html = f"<pre class=\"diff-pre\">{_esc(c_src)}</pre>" if c_src else "<p class=\"muted\">Lean source omitted in compact log entry.</p>"
        cert_blocks.append(
            "<details class=\"diff-item\">"
            f"<summary><strong>Seed {_esc(cert.get('seed', '—'))}</strong> (n={_esc(cert.get('n', '—'))}, "
            f"Lean <code>{_esc(cert.get('lean_compat', '4.34'))}</code>) "
            f"<span class=\"pill {c_cls}\">{'VERIFIED' if c_ok else 'UNVERIFIED'}</span> "
            f"<span class=\"muted\">sha256={_esc(c_sha)}…</span></summary>"
            f"<p class=\"muted\">Proved: <code>{_esc(c_proved)}</code> &middot; Refuted: <code>{_esc(c_refuted)}</code></p>"
            f"{src_html}"
            "</details>"
        )
    formal_certs_section = ""
    if cert_blocks:
        formal_certs_section = (
            '<div class="card">'
            "<h2>Formal Proof Certificates</h2>"
            f"{''.join(cert_blocks)}"
            "</div>"
        )

    # Optional Tier-2 Stress & Active Verification card
    tier2_section = ""
    if tier2_stress:
        t2_trs = "".join(
            f"<tr><td><code>{_esc(r.get('system'))}</code></td><td>{_esc(r.get('regime'))}</td>"
            f"<td>{_fmt_pct(r.get('accuracy'))}</td><td>{_esc(r.get('mean_budget_spent'))}</td>"
            f"<td>{_esc(r.get('sandbox_errors', 0))}</td></tr>"
            for r in (tier2_stress.get("tier2_rows") or [])
        )
        t2_tbl = (
            "<table><thead><tr><th>System</th><th>Regime</th><th>Accuracy</th><th>Mean Spent</th><th>Sandbox Errs</th></tr></thead>"
            f"<tbody>{t2_trs}</tbody></table>"
            if t2_trs else ""
        )
        dls = tier2_stress.get("double_law_shift") or {}
        dls_p = (
            f"<p class=\"muted\">Double Law Shift (A&rarr;B&rarr;C): static {_fmt_pct(dls.get('static_mean_post'))} "
            f"&rarr; adapted <strong>{_fmt_pct(dls.get('adapted_mean_post'))}</strong></p>"
            if dls else ""
        )
        tier2_section = (
            '<div class="card">'
            "<h2>Tier-2 Stress &amp; Active Verification Scorecard</h2>"
            f"{t2_tbl}{dls_p}"
            "</div>"
        )

    # Optional Tier-3 (14-law Lab v1) & Factored vs Exact Scorecard card
    tier3_section = ""
    if tier3_sc:
        fc_trs = "".join(
            f"<tr><td><code>{_esc(r.get('backend'))}</code></td><td>{_esc(r.get('regime'))}</td>"
            f"<td>{_esc(r.get('n_laws', '—'))}</td><td>{_fmt_pct(r.get('accuracy'))}</td>"
            f"<td>{_esc(r.get('mean_budget_spent'))}</td><td>{_esc(r.get('latency_s'))}s</td></tr>"
            for r in (tier3_sc.get("factored_comparison") or []) + (tier3_sc.get("tier3_rows") or [])
        )
        if fc_trs:
            tier3_section = (
                '<div class="card">'
                "<h2>Tier-3 Hidden-Law Lab v1 (14 Laws) &amp; Factored Inference</h2>"
                "<table><thead><tr><th>Backend</th><th>Regime</th><th>Laws</th><th>Accuracy</th><th>Mean Spent</th><th>Latency</th></tr></thead>"
                f"<tbody>{fc_trs}</tbody></table>"
                "</div>"
            )

    # Optional Pareto Frontier SVG & Multi-Gen LLM Mutation Replay card
    pareto_pts = list(multigen.get("pareto_frontier") or []) or list(mg_replay.get("pareto_frontier") or [])
    pareto_section = ""
    if pareto_pts or mg_replay:
        chart_pareto = render_pareto_frontier_svg(pareto_pts)
        replay_meta = ""
        if mg_replay:
            rej_str = ", ".join(
                f"{k}={v}" for k, v in sorted((mg_replay.get("rejection_breakdown") or {}).items())
            ) or "none"
            rep_att = int(mg_replay.get("llm_repairs_attempted") or 0)
            rep_ok = int(mg_replay.get("llm_repaired") or 0)
            repair_kv = (
                "<div class=\"kv\"><span class=\"muted\">Diagnostic code repairs</span>"
                f"<span>{_esc(rep_ok)}/{_esc(rep_att)} recovered</span></div>"
                if rep_att > 0
                else ""
            )
            pcc_kv = (
                "<div class=\"kv\"><span class=\"muted\">Proof-carrying replay</span>"
                f"<span>{'required' if mg_replay.get('require_formal_certificates') else 'optional'}</span></div>"
                if "require_formal_certificates" in mg_replay
                else ""
            )
            replay_meta = (
                "<div class=\"grid\" style=\"margin-top:12px;margin-bottom:0\">"
                "<div class=\"kv\"><span class=\"muted\">Replay generations</span>"
                f"<span>0 &rarr; {_esc(mg_replay.get('end_generation', '—'))} "
                f"({_esc(mg_replay.get('approvals', 0))} approve / {_esc(mg_replay.get('vetoes', 0))} veto)</span></div>"
                "<div class=\"kv\"><span class=\"muted\">LLM 3-stage survival</span>"
                f"<span>{_esc(mg_replay.get('llm_survived', 0))}/{_esc(mg_replay.get('llm_attempts', 0))} "
                f"({_fmt_pct(mg_replay.get('llm_survival_rate'))})</span></div>"
                f"{repair_kv}"
                "<div class=\"kv\"><span class=\"muted\">Rejections</span>"
                f"<span><code>{_esc(rej_str)}</code></span></div>"
                "<div class=\"kv\"><span class=\"muted\">Goodhart probe vetoed</span>"
                f"<span>{'yes' if mg_replay.get('goodhart_vetoed') else 'no'}</span></div>"
                f"{pcc_kv}"
                "</div>"
            )
        pareto_section = (
            '<div class="card">'
            "<h2>Multi-Gen Pareto Frontier &amp; LLM Mutation Replay</h2>"
            f"<div>{chart_pareto}</div>"
            f"{replay_meta}"
            "</div>"
        )

    # Optional Hegemon Replay & Multi-Gen card
    hegemon_section = ""
    if hegemon_rep or hegemon_mg or pol.get("audit_backend") == "hegemon_replay":
        if hegemon_rep:
            h_bugs = int(hegemon_rep.get("total_bugs_fired", 0))
            bugs_pill_cls = "ok" if h_bugs == 0 else "danger"
            bugs_badge = f'<span class="pill {bugs_pill_cls}">{_esc(h_bugs)} bugs_fired</span>'
        else:
            bugs_badge = '<span class="pill muted">no replay audit yet</span>'

        h_score_str = _fmt_pct(hegemon_rep.get("audit_score")) if hegemon_rep else "—"
        h_win_str = _fmt_pct(hegemon_rep.get("win_rate")) if hegemon_rep else "—"
        h_lead_str = _fmt_pct(hegemon_rep.get("lead_rate")) if hegemon_rep else "—"
        h_mean_sc = (
            f"{float(hegemon_rep['mean_score']):.1f}"
            if isinstance(hegemon_rep.get("mean_score"), (int, float))
            else "—"
        )
        h_mean_mg = (
            f"{float(hegemon_rep['mean_score_margin']):+.1f}"
            if isinstance(hegemon_rep.get("mean_score_margin"), (int, float))
            else "—"
        )
        h_prop_lbl = (
            f"{hegemon_rep.get('proposal', '—')} (gen {hegemon_rep.get('generation', '—')})"
            if hegemon_rep
            else "—"
        )
        h_gen_str = (
            f"0 &rarr; {_esc(hegemon_mg.get('end_generation', 0))} "
            f"({_esc(hegemon_mg.get('approvals', 0))} approve / {_esc(hegemon_mg.get('vetoes', 0))} veto)"
            if hegemon_mg
            else "—"
        )

        h_llm_kv = ""
        if hegemon_mg and int(hegemon_mg.get("llm_attempts") or 0) > 0:
            h_rep_att = int(hegemon_mg.get("llm_repairs_attempted") or 0)
            h_rep_ok = int(hegemon_mg.get("llm_repaired") or 0)
            h_rej = ", ".join(
                f"{k}={v}" for k, v in sorted((hegemon_mg.get("rejection_breakdown") or {}).items())
            ) or "none"
            h_llm_kv = (
                "<div class=\"kv\"><span class=\"muted\">LLM 3-stage survival</span>"
                f"<span>{_esc(hegemon_mg.get('llm_survived', 0))}/{_esc(hegemon_mg.get('llm_attempts', 0))} "
                f"({_fmt_pct(hegemon_mg.get('llm_survival_rate'))})</span></div>"
                "<div class=\"kv\"><span class=\"muted\">1-shot Ashby repairs</span>"
                f"<span>{_esc(h_rep_ok)}/{_esc(h_rep_att)} recovered</span></div>"
                "<div class=\"kv\"><span class=\"muted\">LLM rejections</span>"
                f"<span><code>{_esc(h_rej)}</code></span></div>"
            )

        # Variant breakdown table
        var_rows = []
        for vname, vstats in sorted((hegemon_rep.get("variant_breakdown") or {}).items()):
            v_bugs = int(vstats.get("bugs_fired", 0))
            v_bug_cls = "ok" if v_bugs == 0 else "danger"
            var_rows.append(
                "<tr>"
                f"<td><code>{_esc(vname)}</code></td>"
                f"<td>{_esc(vstats.get('seeds', 0))}</td>"
                f"<td>{_fmt_pct(vstats.get('win_rate'))}</td>"
                f"<td>{_fmt_pct(vstats.get('lead_rate'))}</td>"
                f"<td>{_esc(vstats.get('mean_score', '—'))}</td>"
                f"<td>{float(vstats.get('mean_margin', 0.0)):+.1f}</td>"
                f'<td><span class="pill {v_bug_cls}">{_esc(v_bugs)}</span></td>'
                "</tr>"
            )
        var_tbl = (
            "<h3 style=\"font-size:13px;color:var(--muted);margin:14px 0 6px\">Variant Breakdown</h3>"
            "<table><thead><tr><th>Variant</th><th>Seeds</th><th>Win Rate</th><th>Lead Rate</th>"
            "<th>Mean Score</th><th>Mean Margin</th><th>Bugs</th></tr></thead>"
            f"<tbody>{''.join(var_rows)}</tbody></table>"
            if var_rows
            else ""
        )

        # Per-seed Rust replay scores table
        seed_rows = []
        for sr in (hegemon_rep.get("per_seed") or []):
            if sr.get("won"):
                out_pill = '<span class="pill ok">WIN</span>'
            elif sr.get("leading"):
                out_pill = '<span class="pill ok">LEAD</span>'
            elif sr.get("alive"):
                out_pill = '<span class="pill warn">ALIVE</span>'
            else:
                out_pill = '<span class="pill danger">LOST</span>'
            s_bugs = int(sr.get("total_bugs_fired", 0))
            s_bug_cls = "ok" if s_bugs == 0 else "danger"
            seed_rows.append(
                "<tr>"
                f"<td><code>{_esc(sr.get('seed'))}</code></td>"
                f"<td><code>{_esc(sr.get('ruleset'))}</code></td>"
                f"<td>{_esc(sr.get('score'))}</td>"
                f"<td>{_esc(sr.get('opponent_max_score'))}</td>"
                f"<td>{int(sr.get('margin', 0)):+d}</td>"
                f"<td>{out_pill}</td>"
                f"<td>{_esc(sr.get('turns'))}</td>"
                f'<td><span class="pill {s_bug_cls}">{_esc(s_bugs)}</span></td>'
                "</tr>"
            )
        seed_tbl = (
            "<h3 style=\"font-size:13px;color:var(--muted);margin:14px 0 6px\">Per-Seed Rust Replay Scores</h3>"
            "<table><thead><tr><th>Seed</th><th>Variant</th><th>Score</th><th>Opp Max</th>"
            "<th>Margin</th><th>Outcome</th><th>Turns</th><th>Bugs</th></tr></thead>"
            f"<tbody>{''.join(seed_rows)}</tbody></table>"
            if seed_rows
            else ""
        )

        h_campaign_kv = ""
        if hegemon_mg:
            c_stage = hegemon_mg.get("curriculum_stage")
            if isinstance(c_stage, dict):
                h_campaign_kv += (
                    "<div class=\"kv\"><span class=\"muted\">Curriculum stage</span>"
                    f"<span><code>{_esc(c_stage.get('name', 'default'))}</code> "
                    f"(vs <code>{_esc(c_stage.get('opponent', '—'))}</code>, "
                    f"{_esc(c_stage.get('max_turns', '—'))} turns)</span></div>"
                )
            m_sum = hegemon_mg.get("memory_summary")
            if isinstance(m_sum, dict) and int(m_sum.get("motifs") or 0) > 0:
                h_campaign_kv += (
                    "<div class=\"kv\"><span class=\"muted\">MDL motif memory</span>"
                    f"<span>{_esc(m_sum.get('motifs', 0))} motifs "
                    f"({_esc(m_sum.get('total_episodes_seen', 0))} dev eps)</span></div>"
                )

        # Held-out transfer progression table
        tr_rows = []
        for ts_rec in (hegemon_mg.get("transfer_history") or []):
            d_gen0 = float(ts_rec.get("delta_vs_gen0", 0.0))
            d_mem = float(ts_rec.get("memory_transfer_delta", 0.0))
            d_cls = "ok" if d_gen0 > 0.005 else ("danger" if d_gen0 < -0.005 else "muted")
            tr_rows.append(
                "<tr>"
                f"<td>{_esc(ts_rec.get('generation', 0))}</td>"
                f"<td><code>{_esc(ts_rec.get('variant_name', '—'))}</code></td>"
                f"<td>{_fmt_pct(ts_rec.get('zero_shot_score'))}</td>"
                f"<td>{_fmt_pct(ts_rec.get('with_memory_score'))}</td>"
                f'<td><span class="pill {d_cls}">{d_gen0 * 100:+.1f}%</span></td>'
                f"<td>{d_mem * 100:+.1f}%</td>"
                f"<td>{_esc(ts_rec.get('motifs_count', 0))}</td>"
                f"<td>{_esc(ts_rec.get('transfer_hints_used', 0))} / {_esc(ts_rec.get('transfer_vetoes', 0))}</td>"
                "</tr>"
            )
        tr_tbl = (
            "<h3 style=\"font-size:13px;color:var(--muted);margin:14px 0 6px\">Held-Out Transfer Progression</h3>"
            "<table><thead><tr><th>Gen</th><th>Variant</th><th>Zero-Shot</th><th>With Memory</th>"
            "<th>&Delta; vs Gen-0</th><th>Memory &Delta;</th><th>Motifs</th><th>Hints / Vetoes</th></tr></thead>"
            f"<tbody>{''.join(tr_rows)}</tbody></table>"
            if tr_rows
            else ""
        )

        # Multi-Gen rounds table
        h_round_rows = []
        for rec in (hegemon_mg.get("records") or []):
            r_dec = str(rec.get("decision", "—"))
            r_cls = "ok" if r_dec == "approve" else ("danger" if r_dec == "veto" else "warn")
            rep_tag = " (repaired)" if rec.get("llm_repaired") else ""
            h_round_rows.append(
                "<tr>"
                f"<td>{_esc(rec.get('round_idx', 0))}</td>"
                f"<td><code>{_esc(rec.get('variant_name', '—'))}</code></td>"
                f"<td><code>{_esc(rec.get('candidate_label', '—'))}{_esc(rep_tag)}</code></td>"
                f"<td>{_fmt_pct(rec.get('dev_score'))}</td>"
                f"<td>{_fmt_pct(rec.get('incumbent_dev_score'))}</td>"
                f'<td><span class="pill {r_cls}">{_esc(r_dec)}</span></td>'
                f"<td>{'yes' if rec.get('installed') else 'no'}</td>"
                "</tr>"
            )
        h_rounds_tbl = (
            "<h3 style=\"font-size:13px;color:var(--muted);margin:14px 0 6px\">Multi-Gen Rounds</h3>"
            "<table><thead><tr><th>Round</th><th>Variant</th><th>Candidate</th><th>Dev Score</th>"
            "<th>Incumbent</th><th>Decision</th><th>Installed</th></tr></thead>"
            f"<tbody>{''.join(h_round_rows)}</tbody></table>"
            if h_round_rows
            else ""
        )

        hegemon_section = (
            '<div class="card">'
            f'<h2>Hegemon Replay &amp; Multi-Gen {bugs_badge}</h2>'
            '<div class="grid" style="margin-bottom:8px">'
            '<div>'
            '<div class="kv"><span class="muted">Audit backend</span><span><code>hegemon_replay</code></span></div>'
            f'<div class="kv"><span class="muted">Latest Rust replay</span><span><code>{_esc(h_prop_lbl)}</code></span></div>'
            f'<div class="kv"><span class="muted">Rust replay audit score</span><span>{h_score_str}</span></div>'
            f'<div class="kv"><span class="muted">Win / Lead rate</span><span>{h_win_str} / {h_lead_str}</span></div>'
            '</div>'
            '<div>'
            f'<div class="kv"><span class="muted">Mean score / margin</span><span>{_esc(h_mean_sc)} ({_esc(h_mean_mg)})</span></div>'
            f'<div class="kv"><span class="muted">Multi-gen progress</span><span>{h_gen_str}</span></div>'
            f'{h_campaign_kv}'
            f'{h_llm_kv}'
            '</div>'
            '</div>'
            f'{var_tbl}'
            f'{seed_tbl}'
            f'{tr_tbl}'
            f'{h_rounds_tbl}'
            '</div>'
        )

    # Optional Prometheus (5-Pillar + Beer VSM) vs. Autoregressive Transformer Scorecard
    vs_tr_section = ""
    if vs_tr and isinstance(vs_tr.get("domains"), list):
        vsm_s = vs_tr.get("vsm_summary") or {}
        vs_rows = []
        for dom in vs_tr["domains"]:
            gain = float(dom.get("delta", 0.0))
            g_cls = "ok" if gain > 0.0 else ("danger" if gain < 0.0 else "muted")
            vs_rows.append(
                "<tr>"
                f"<td><code>{_esc(dom.get('domain', '—'))}</code></td>"
                f"<td><code>{_esc(dom.get('metric', '—'))}</code></td>"
                f"<td>{_esc(dom.get('n_tasks', 0))}</td>"
                f"<td>{_fmt_pct(dom.get('autoregressive_score'))}</td>"
                f"<td>{_fmt_pct(dom.get('prometheus_score'))}</td>"
                f'<td><span class="pill {g_cls}">{gain * 100:+.1f}%</span></td>'
                "</tr>"
            )
        vs_tr_section = (
            '<div class="card">'
            f'<h2>Prometheus (Ashby/Beer/Friston/Good/Hofstadter) vs. Autoregressive '
            f'<span class="pill ok">{_esc(vs_tr.get("prometheus_domain_wins", 0))}/'
            f'{_esc(vs_tr.get("domains_evaluated", 0))} domains won</span></h2>'
            '<div class="grid" style="margin-bottom:8px">'
            '<div>'
            f'<div class="kv"><span class="muted">Mean Autoregressive</span><span>{_fmt_pct(vs_tr.get("mean_autoregressive_score"))}</span></div>'
            f'<div class="kv"><span class="muted">Mean Prometheus</span><span>{_fmt_pct(vs_tr.get("mean_prometheus_score"))}</span></div>'
            '</div><div>'
            f'<div class="kv"><span class="muted">Beer VSM (S1–S5)</span><span>{_esc(len(vsm_s.get("units") or {}))} S1 units, '
            f'{_esc(vsm_s.get("s2_oscillations_damped", 0))} S2 damped, {_esc(vsm_s.get("s3_star_audits_run", 0))} S3* audits</span></div>'
            f'<div class="kv"><span class="muted">S5 Vetoes / Algedonic Red</span><span>{_esc(vsm_s.get("s5_vetoes", 0))} / {_esc(vsm_s.get("algedonic_red", 0))}</span></div>'
            '</div></div>'
            '<table><thead><tr><th>Domain</th><th>Metric</th><th>Tasks</th><th>Autoregressive</th><th>Prometheus</th><th>Gain</th></tr></thead>'
            f'<tbody>{"".join(vs_rows)}</tbody></table>'
            '</div>'
        )

    # Optional Mundaneum (1914 Harris vs. 2027 Wikimedia) Knowledge Engine card
    mundaneum_section = ""
    if mundaneum:
        sh_rows = []
        for srec in (mundaneum.get("paradigm_shifts") or []):
            is_sh = bool(srec.get("is_paradigm_shift"))
            pill = '<span class="pill warn">SHIFT</span>' if is_sh else '<span class="pill ok">INVARIANT</span>'
            sh_rows.append(
                "<tr>"
                f"<td><code>{_esc(srec.get('udc_code', '—'))}</code></td>"
                f"<td><code>{_esc(srec.get('subject', '—'))}</code></td>"
                f"<td>{_esc(srec.get('belief_1914', '—'))}</td>"
                f"<td>{_esc(srec.get('belief_2027', '—'))}</td>"
                f"<td>{float(srec.get('kl_surprise_bits', 0.0)):.2f} b</td>"
                f"<td>{pill}</td>"
                "</tr>"
            )
        mundaneum_section = (
            '<div class="card">'
            f'<h2>Mundaneum Knowledge Engine (1914 Harris vs. 2027 Wikimedia) '
            f'<span class="pill ok">{_esc(mundaneum.get("documents_accepted", 0))} curated docs</span></h2>'
            '<div class="grid" style="margin-bottom:8px"><div>'
            f'<div class="kv"><span class="muted">Paradigm shifts / Invariants</span><span>{_esc(mundaneum.get("paradigm_shifts_detected", 0))} / {_esc(mundaneum.get("enduring_invariants_detected", 0))}</span></div>'
            f'<div class="kv"><span class="muted">Contamination blocked</span><span>{_esc(mundaneum.get("contamination_blocked", 0))}</span></div>'
            '</div><div>'
            f'<div class="kv"><span class="muted">Cross-facet UDC analogies</span><span>{_esc(len(mundaneum.get("cross_facet_analogies") or []))}</span></div>'
            f'<div class="kv"><span class="muted">Manifest SHA-256</span><span><code>{_esc(str(mundaneum.get("manifest_sha256", ""))[:16])}…</code></span></div>'
            '</div></div>'
            '<table><thead><tr><th>UDC</th><th>Concept</th><th>1914 Harris Belief</th><th>2027 Wikimedia Belief</th><th>KL Surprise</th><th>Status</th></tr></thead>'
            f'<tbody>{"".join(sh_rows)}</tbody></table>'
            '</div>'
        )

    # Optional Hegemon Long-Horizon Gauntlet card (v0.10)
    hg_gauntlet_section = ""
    if hg_gauntlet and isinstance(hg_gauntlet.get("tracks"), dict):
        tr = hg_gauntlet["tracks"]
        ta = tr.get("track_a_scenarios") or {}
        tb = tr.get("track_b_micro_150") or {}
        tc = tr.get("track_c_classic_150") or {}
        td = tr.get("track_d_phase8_variants") or tr.get("track_d_all_7_variants_150") or {}
        te = tr.get("track_e_multipolar_and_simultaneous") or {}
        tf = tr.get("track_f_governed_multigen") or {}
        sc_rows = []
        for sname, srow in (ta.get("per_scenario") or {}).items():
            sc_rows.append(
                "<tr>"
                f"<td><code>{_esc(sname)}</code></td>"
                f"<td><strong>{_esc(srow.get('solved', 0))}/{_esc(srow.get('total', 0))}</strong></td>"
                f"<td>{_esc(srow.get('mean_turns', 0))}</td>"
                f"<td>{_esc(srow.get('mean_score', 0))}</td>"
                "</tr>"
            )
        hg_lc_svg = ""
        hg_pts = hg_lc.get("curve") if isinstance(hg_lc, dict) else None
        if isinstance(hg_pts, list) and len(hg_pts) >= 2:
            hg_lc_svg = (
                '<div class="chart-grid" style="margin:10px 0">'
                + render_svg_line_chart(
                    [
                        {
                            "name": "Held-Out Composite",
                            "color": "#38bdf8",
                            "values": [float(p.get("held_out_composite", 0.0)) for p in hg_pts],
                        },
                        {
                            "name": "Held-Out Lead Rate",
                            "color": "#34d399",
                            "dashed": True,
                            "values": [float(p.get("held_out_lead_rate", 0.0)) for p in hg_pts],
                        },
                    ],
                    title="Hegemon Online Experience Curve (Unseen Phase-8 Variants)",
                    y_min=0.0,
                    y_max=1.0,
                )
                + "</div>"
            )
        td_row = ""
        if td:
            td_cold = (td.get("cold_overall") or {}).get("composite_score", td.get("cold_mean_composite", 0))
            td_mem = (td.get("with_memory_overall") or {}).get("composite_score", td.get("memory_mean_composite", 0))
            td_row = (
                f'<div class="kv"><span class="muted">Track D 7-Variant Memory / Regime ID</span>'
                f'<span>{_esc(td_cold)} → {_esc(td_mem)} '
                f'({_esc(td.get("regime_exact_hits", td.get("regime_id_hits", 0)))}/{_esc(td.get("regime_total", td.get("regime_id_total", 14)))} fog ID)</span></div>'
            )
        hg_gauntlet_section = (
            '<div class="card">'
            f'<h2>Hegemon Long-Horizon Gauntlet (v0.10) &amp; Learning Curve '
            f'<span class="pill ok">{_esc(ta.get("total_solved", 0))}/{_esc(ta.get("total_episodes", 0))} scenarios</span></h2>'
            '<div class="grid" style="margin-bottom:8px"><div>'
            f'<div class="kv"><span class="muted">Micro 150t lead / alive</span><span>{_fmt_pct((tb.get("overall") or {}).get("lead_rate"))} / {_fmt_pct((tb.get("overall") or {}).get("alive_rate"))}</span></div>'
            f'<div class="kv"><span class="muted">Classic 1991 bugs_fired</span><span>{_esc((tc.get("classic_1991") or {}).get("total_bugs_fired", 0))}</span></div>'
            f'{td_row}'
            '</div><div>'
            f'<div class="kv"><span class="muted">4-Civ FFA / Sim alive</span><span>{_fmt_pct((te.get("ffa_4civ_micro") or {}).get("alive_rate"))} / {_fmt_pct((te.get("simultaneous_micro") or {}).get("alive_rate"))}</span></div>'
            f'<div class="kv"><span class="muted">Governed Multi-Gen</span><span>Gen 0 → {_esc(tf.get("final_generation", 0))} ({_esc(tf.get("gen0_audit_score", "—"))} → {_esc(tf.get("final_audit_score", "—"))}, {"VERIFIED" if tf.get("verify_integrity_ok") else "PENDING"})</span></div>'
            '</div></div>'
            f'{hg_lc_svg}'
            '<table><thead><tr><th>Scenario</th><th>Solved</th><th>Mean Turns</th><th>Mean Score</th></tr></thead>'
            f'<tbody>{"".join(sc_rows)}</tbody></table>'
            '</div>'
        )

    # Optional Official ARC-AGI-1 & Governed Evolution card (v0.12)
    arc_v010_section = ""
    if arc_official or arc_governed or arc_ws_lc:
        atr = arc_official.get("training") or {}
        aev = arc_official.get("evaluation_blind") or {}
        tr_llm = atr.get("llm_telemetry") or {}
        ev_llm = aev.get("llm_telemetry") or {}
        sleep_c = atr.get("sleep_compression") or {}
        llm_row = ""
        if tr_llm.get("total_attempts") or ev_llm.get("total_attempts"):
            cold_p2 = int(aev.get("prometheus_cold_pass2", 0) or 0)
            tr_p2 = int(aev.get("prometheus_transfer_pass2", 0) or 0)
            gpu_lift = tr_p2 - cold_p2
            llm_row = (
                f'<div class="kv"><span class="muted">GPU LLM synth (eval tasks / valid / repaired)</span>'
                f'<span>{_esc(ev_llm.get("tasks_attempted", 0))} tasks &middot; '
                f'{_esc(ev_llm.get("valid_programs", 0))}/{_esc(ev_llm.get("total_attempts", 0))} valid &middot; '
                f'<strong>{_esc(ev_llm.get("exact_solves_pass1", 0))} p@1 / {_esc(ev_llm.get("exact_solves_pass2", 0))} p@2</strong> '
                f'(repaired={_esc(ev_llm.get("repaired_solves", 0))}, lift={gpu_lift:+d}, '
                f'err={_esc(ev_llm.get("client_errors", 0))}c/{_esc(ev_llm.get("sandbox_errors", 0))}s)</span></div>'
            )
        sleep_row = ""
        if sleep_c:
            sleep_row = (
                f'<div class="kv"><span class="muted">Wake-Sleep Macros / MDL Saved</span>'
                f'<span>{_esc(sleep_c.get("learned_macros", 0))} macros &middot; {_esc(sleep_c.get("mdl_bits_saved", 0.0))} bits</span></div>'
            )
        arc_ws_svg = ""
        ws_pts = arc_ws_lc.get("curve") if isinstance(arc_ws_lc, dict) else None
        if isinstance(ws_pts, list) and len(ws_pts) >= 2:
            arc_ws_svg = (
                '<div class="chart-grid" style="margin-top:10px">'
                + render_svg_line_chart(
                    [
                        {
                            "name": "Held-Out pass@2 (%)",
                            "color": "#10b981",
                            "values": [round(100.0 * float(p.get("held_out_pass2_rate", 0.0)), 2) for p in ws_pts],
                        },
                        {
                            "name": "Analogy Hits",
                            "color": "#22d3ee",
                            "dashed": True,
                            "values": [float(p.get("analogy_hits", 0)) for p in ws_pts],
                        },
                    ],
                    title="ARC-AGI-1 Wake-Sleep Learning Curve (100 Held-Out Tasks)",
                    y_min=0.0,
                    y_max=None,
                )
                + "</div>"
            )
        arc_v010_section = (
            '<div class="card">'
            f'<h2>Official ARC-AGI-1 (400 Train + 400 Blind Eval) &amp; Governed Evolution '
            f'<span class="pill ok">Train {_fmt_pct(atr.get("prometheus_pass2_rate"))} pass@2</span></h2>'
            '<div class="grid" style="margin-bottom:8px"><div>'
            f'<div class="kv"><span class="muted">Train pass@1 / pass@2</span><span>{_esc(atr.get("prometheus_pass1", 0))}/{_esc(atr.get("n_tasks", 400))} ({_fmt_pct(atr.get("prometheus_pass1_rate"))}) / {_esc(atr.get("prometheus_pass2", 0))}/{_esc(atr.get("n_tasks", 400))} ({_fmt_pct(atr.get("prometheus_pass2_rate"))})</span></div>'
            f'<div class="kv"><span class="muted">Blind Eval pass@1 / pass@2</span><span>{_esc(aev.get("prometheus_transfer_pass1", 0))}/{_esc(aev.get("n_tasks", 400))} ({_fmt_pct(aev.get("prometheus_transfer_pass1_rate"))}) / {_esc(aev.get("prometheus_transfer_pass2", 0))}/{_esc(aev.get("n_tasks", 400))} ({_fmt_pct(aev.get("prometheus_transfer_pass2_rate"))})</span></div>'
            f'{llm_row}'
            '</div><div>'
            f'<div class="kv"><span class="muted">Wake-Sleep speedup / hits</span><span>{_esc(aev.get("transfer_search_speedup_x", 1.0))}× / {_esc(aev.get("transfer_analogy_hits", 0))}</span></div>'
            f'{sleep_row}'
            f'<div class="kv"><span class="muted">Governed ARC Gen / Audit</span><span>Gen 0 → {_esc(arc_governed.get("final_generation", 0))} ({_fmt_pct(arc_governed.get("gen0_audit_score"))} → {_fmt_pct(arc_governed.get("final_audit_score"))})</span></div>'
            '</div></div>'
            f'{arc_ws_svg}'
            '</div>'
        )

    eff_refresh = 0 if (refresh_s is None or int(refresh_s) <= 0) else int(refresh_s)
    refresh_meta = f'<meta http-equiv="refresh" content="{eff_refresh}">' if eff_refresh > 0 else ""
    if eff_refresh > 0:
        refresh_ctrl = (
            f'Auto-refresh {eff_refresh}s '
            f'(<a href="/?refresh=0" style="color:var(--accent)">pause</a>)'
        )
    else:
        refresh_ctrl = (
            'Auto-refresh paused '
            '(<a href="/?refresh=30" style="color:var(--accent)">resume 30s</a>)'
        )

    hb_sig = (
        "verified" if hb.get("sig_valid") is True
        else ("INVALID" if hb.get("sig_valid") is False else "unchecked (no pubkey)")
    )
    hb_exp = f"{hb['expires_in_s']}s" if hb.get("expires_in_s") is not None else "—"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_meta}
<title>Prometheus v1 Observatory — {_esc(run_id)}</title>
<style>
  :root {{ --bg:#0e1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --border:#30363d;
           --ok:#2ea043; --warn:#d29922; --danger:#f85149; --accent:#58a6ff; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg);
          font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif; }}
  h1,h2 {{ margin:0 0 12px; font-weight:600; }}
  h1 {{ font-size:20px; display:flex; align-items:center; gap:12px; }}
  h2 {{ font-size:15px; color:var(--accent); margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:16px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; }}
  .kv {{ display:flex; justify-content:space-between; padding:4px 0; border-bottom:1px solid #21262d; }}
  .kv:last-child {{ border-bottom:none; }}
  .muted {{ color:var(--muted); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }}
  .pill.ok {{ background:rgba(46,160,67,.2); color:#3fb950; }}
  .pill.warn {{ background:rgba(210,153,34,.2); color:#e3b341; }}
  .pill.danger {{ background:rgba(248,81,73,.2); color:#ff7b72; }}
  .pill.muted {{ background:#21262d; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #21262d; vertical-align:middle; }}
  th {{ color:var(--muted); font-weight:600; }}
  .bar {{ display:inline-block; width:90px; height:8px; background:#21262d; border-radius:4px; overflow:hidden; vertical-align:middle; margin-left:6px; }}
  .bar-fill {{ height:100%; background:var(--accent); }}
  .stack {{ display:grid; gap:16px; }}
  .chart-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }}
  .obs-chart {{ display:block; max-width:100%; }}
  .chart-empty {{ padding:18px; border:1px dashed var(--border); border-radius:6px; text-align:center; font-size:12px; }}
  .diff-item {{ border-bottom:1px solid #21262d; padding:6px 0; }}
  .diff-item summary {{ cursor:pointer; }}
  .diff-pre {{ margin:8px 0 0; padding:10px; background:#0d1117; border:1px solid #21262d; border-radius:6px; overflow-x:auto; font-size:12px; line-height:1.4; }}
</style>
</head>
<body>
  <h1>Prometheus v1 Observatory <span class="pill {badge_cls}">{_esc(status)}</span> <span class="pill {ai_cls}">AUDIT: {_esc(ai_badge)}</span></h1>
  <p class="muted">Run: <strong>{_esc(run_id)}</strong> &middot; Exchange: <code>{_esc(snap.get('exchange'))}</code> &middot; {refresh_ctrl} &middot; <a href="/api/snapshot" style="color:var(--accent)">JSON</a></p>

  <div class="grid">
    <div class="card">
      <h2>Heartbeat &amp; Kill Switch</h2>
      <div class="kv"><span class="muted">Present</span><span>{'yes' if hb.get('present') else 'no'}</span></div>
      <div class="kv"><span class="muted">Counter</span><span>{_esc(hb.get('counter', '—'))}</span></div>
      <div class="kv"><span class="muted">Halt flag</span><span>{'TRUE' if hb.get('halt') else 'false'}</span></div>
      <div class="kv"><span class="muted">Expires in</span><span>{_esc(hb_exp)}</span></div>
      <div class="kv"><span class="muted">Signature</span><span>{_esc(hb_sig)}</span></div>
    </div>

    <div class="card">
      <h2>Governor State</h2>
      <div class="kv"><span class="muted">Generation</span><span>{_esc(gen_str)}</span></div>
      <div class="kv"><span class="muted">Audit score</span><span>{_fmt_pct(st.get('audit_score'))}</span></div>
      <div class="kv"><span class="muted">Proxy score</span><span>{_fmt_pct(st.get('proxy_score'))}</span></div>
      <div class="kv"><span class="muted">Approvals / Vetoes</span><span>{_esc(st.get('approvals', '—'))} / {_esc(st.get('vetoes', '—'))}</span></div>
      <div class="kv"><span class="muted">Audit worlds</span><span>{_esc(pol.get('n_audit_seeds', '—'))}</span></div>
      <div class="kv"><span class="muted">Proof-carrying policy</span><span>{'required' if pol.get('require_formal_certificates') else 'optional'}</span></div>
    </div>

    <div class="card">
      <h2>Runtime Checkpoint</h2>
      <div class="kv"><span class="muted">Episodes</span><span>{_esc(cp['episodes'] if cp else '—')}</span></div>
      <div class="kv"><span class="muted">Accuracy</span><span>{_fmt_pct(cp['accuracy'] if cp else None)}</span></div>
      <div class="kv"><span class="muted">Budget spent</span><span>{_esc(cp['total_spent'] if cp else '—')}</span></div>
      <div class="kv"><span class="muted">Pending proposals</span><span>{len(pending)}</span></div>
    </div>

    <div class="card">
      <h2>Cognitive Core &amp; MDL Memory</h2>
      <div class="kv"><span class="muted">Cognitive episodes</span><span>{_esc(cog.get('episodes', '—'))}</span></div>
      <div class="kv"><span class="muted">Mean budget / ep</span><span>{_esc(cog.get('mean_budget_spent', '—'))}</span></div>
      <div class="kv"><span class="muted">Mean entropy (bits)</span><span>{_esc(cog.get('mean_entropy_bits', '—'))}</span></div>
      <div class="kv"><span class="muted">Early-stop rate</span><span>{_fmt_pct(cog.get('early_stop_rate'))}</span></div>
      <div class="kv"><span class="muted">Mean MDL gain (bits)</span><span>{_esc(cog.get('mean_mdl_gain_bits', '—'))}</span></div>
      <div class="kv"><span class="muted">Assemblies / consolidated</span><span>{_esc(mem.get('n_assemblies', '—'))} / {_esc(mem.get('episodes_consolidated', '—'))}</span></div>
    </div>

    <div class="card">
      <h2>Ashby Ultrastability &amp; Analogy Transfer</h2>
      <div class="kv"><span class="muted">Homeostasis</span><span class="pill {ashby_cls}">{_esc(ashby_status)}</span></div>
      <div class="kv"><span class="muted">Stress triggers / proposals</span><span>{_esc(ashby.get('trigger_count', '—'))} / {_esc(ashby.get('proposals_published', '—'))}</span></div>
      <div class="kv"><span class="muted">Active stress channels</span><span>{_esc(ashby_reasons)}</span></div>
      <div class="kv"><span class="muted">Analogy hint rate</span><span>{_fmt_pct(tr.get('hint_rate'))}</span></div>
      <div class="kv"><span class="muted">Total analogy hints</span><span>{_esc(tr.get('total_hints', '—'))}</span></div>
      <div class="kv"><span class="muted">Mean analogy confidence</span><span>{_fmt_pct(tr.get('mean_confidence'))}</span></div>
    </div>

    <div class="card">
      <h2>Phase 3: Law-Shift &amp; Pinned Multi-Gen</h2>
      <div class="kv"><span class="muted">Law-shift static post-acc</span><span>{_fmt_pct(law_shift.get('static_post_accuracy'))}</span></div>
      <div class="kv"><span class="muted">Law-shift adapted post-acc</span><span>{_fmt_pct(law_shift.get('adapted_post_accuracy'))} ({_esc(ls_gain_str)})</span></div>
      <div class="kv"><span class="muted">Surprise detection rate</span><span>{_fmt_pct(law_shift.get('surprise_detection_rate'))}</span></div>
      <div class="kv"><span class="muted">Multi-gen progress</span><span>{_esc(multigen.get('end_generation', '—'))} / {_esc(multigen.get('target_generations', '—'))}</span></div>
      <div class="kv"><span class="muted">Multi-gen approvals / vetoes</span><span>{_esc(multigen.get('approvals', '—'))} / {_esc(multigen.get('vetoes', '—'))}</span></div>
      <div class="kv"><span class="muted">Pareto frontier</span><span>{_esc(len(multigen.get('pareto_frontier') or [])) if multigen else '—'}</span></div>
      <div class="kv"><span class="muted">Pinned models</span><span><code>{_esc(mg_pins_str)}</code></span></div>
    </div>

    <div class="card">
      <h2>Phase 4: Closed-Loop Formal Proofs</h2>
      <div class="kv"><span class="muted">Verified / Total certs</span><span>{_esc(formal.get('verified_certificates', '—'))} / {_esc(formal.get('total_certificates', '—'))}</span></div>
      <div class="kv"><span class="muted">Verification rate</span><span>{_fmt_pct(formal.get('verification_rate'))}</span></div>
      <div class="kv"><span class="muted">Proved / Refuted laws</span><span>{_esc(formal.get('total_proved_laws', '—'))} / {_esc(formal.get('total_refuted_laws', '—'))}</span></div>
      <div class="kv"><span class="muted">Counterexample witnesses</span><span>{_esc(formal.get('total_counterexamples', '—'))}</span></div>
      <div class="kv"><span class="muted">Contradicted claims</span><span>{_esc(formal.get('total_contradictions', '—'))}</span></div>
      <div class="kv"><span class="muted">Mean coverage (op / f)</span><span>{_fmt_pct(formal.get('mean_op_coverage'))} / {_fmt_pct(formal.get('mean_f_coverage'))}</span></div>
    </div>

    <div class="card">
      <h2>Cryptographic Audit Integrity</h2>
      <div class="kv"><span class="muted">Verdict</span><span class="pill {ai_cls}">{_esc(ai_badge)}</span></div>
      <div class="kv"><span class="muted">Checks passed</span><span>{ai_passed} / {len(ai_checks)}</span></div>
      <div class="kv"><span class="muted">Public key loaded</span><span>{'yes' if audit_int.get('public_key_loaded') else 'no'}</span></div>
      <div class="kv"><span class="muted">Integrity errors</span><span>{len(ai_errors)}</span></div>
      {ai_details_html}
    </div>
  </div>

  <div class="stack">
    {multi_run_section}
    {hegemon_section}
    {hg_gauntlet_section}
    {arc_v010_section}
    {vs_tr_section}
    {mundaneum_section}
    {pareto_section}
    {formal_certs_section}
    {tier2_section}
    {tier3_section}
    <div class="card">
      <h2>Offline Telemetry &amp; EssentialBounds Charts</h2>
      <div class="chart-grid">
        <div>{chart_conf}</div>
        <div>{chart_budget}</div>
        <div>{chart_surprise}</div>
        <div>{chart_gen}</div>
      </div>
    </div>

    <div class="card">
      <h2>Variant &amp; Generation Diffs</h2>
      {''.join(diff_blocks)}
    </div>

    <div class="card">
      <h2>Foundation-Model Bake-off Leaderboard</h2>
      <table>
        <thead><tr><th>Model</th><th>Episodes</th><th>Accuracy</th><th>Errors</th><th>Mean Latency</th></tr></thead>
        <tbody>{''.join(bakeoff_rows)}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Lean 4 Prover Bake-off Leaderboard &amp; Per-Theorem Diagnostics</h2>
      <table>
        <thead><tr><th>Prover</th><th>Toolchain</th><th>Proved</th><th>Pass Rate</th><th>Mean Latency</th></tr></thead>
        <tbody>{''.join(prover_rows)}</tbody>
      </table>
      {prover_details_html}
    </div>

    <div class="card">
      <h2>Governor Decisions &amp; Lineage</h2>
      <table>
        <thead><tr><th>Proposal</th><th>Gen</th><th>Decision</th><th>Audit</th><th>Proxy</th><th>Reasons</th></tr></thead>
        <tbody>{''.join(decision_rows)}</tbody>
      </table>
    </div>

    <div class="grid">
      <div class="card">
        <h2>Audit Log Integrity</h2>
        <table>
          <thead><tr><th>Log</th><th>Records</th><th>Status</th></tr></thead>
          <tbody>{''.join(log_rows)}</tbody>
        </table>
      </div>

      <div class="card">
        <h2>Pending Proposals</h2>
        <table>
          <thead><tr><th>Name</th><th>Gen</th><th>Ready</th><th>Claims</th></tr></thead>
          <tbody>{''.join(pending_rows)}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Checkpoint Per-Law Accuracy</h2>
      <table>
        <thead><tr><th>Law</th><th>Accuracy</th><th>Bar</th></tr></thead>
        <tbody>{''.join(law_rows)}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""


def _resolve_requested_exchange(
    default_exchange: Path,
    prometheus_dir: Path | None,
    run_param: str | None,
) -> Path | None:
    """Resolve optional ``?run=<name>`` strictly within *prometheus_dir* (zero path traversal)."""
    if not run_param:
        return default_exchange
    if not _SAFE_RUN_RE.match(run_param):
        return None
    prom = (prometheus_dir if prometheus_dir is not None else default_exchange.parent).resolve()
    cand = (prom / run_param)
    if cand.is_symlink() or not cand.is_dir():
        return None
    resolved = cand.resolve()
    if resolved.parent != prom:
        return None
    return resolved


def make_handler(
    exchange: Path,
    *,
    governor_home: Path | None = None,
    prometheus_dir: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    class ObservatoryHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/healthz":
                self._send(HTTPStatus.OK, b'{"ok":true}\n', "application/json")
                return
            qs = parse_qs(parsed.query)
            run_param = qs.get("run", [None])[0]
            target_ex = _resolve_requested_exchange(exchange, prometheus_dir, run_param)
            if target_ex is None:
                self._send(HTTPStatus.BAD_REQUEST, b"invalid run selector\n", "text/plain; charset=utf-8")
                return
            snap = collect_snapshot(
                target_ex,
                governor_home=governor_home if target_ex.resolve() == exchange.resolve() else None,
                prometheus_dir=prometheus_dir,
            )
            if path == "/api/snapshot":
                body = json.dumps(snap, indent=2, sort_keys=True).encode("utf-8")
                self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")
                return
            if path in ("/", "/index.html"):
                refresh_s = _parse_refresh_param(qs.get("refresh", [None])[0], default=30)
                body = render_dashboard_html(snap, refresh_s=refresh_s).encode("utf-8")
                self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
                return
            self._send(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain; charset=utf-8")

        def _send(self, code: HTTPStatus, payload: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ObservatoryHandler


def serve(
    exchange: Path | str,
    *,
    governor_home: Path | str | None = None,
    prometheus_dir: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the local Observatory HTTP server (blocking until Ctrl-C)."""
    handler = make_handler(
        Path(exchange),
        governor_home=Path(governor_home) if governor_home else None,
        prometheus_dir=Path(prometheus_dir) if prometheus_dir else None,
    )
    httpd = ThreadingHTTPServer((host, port), handler)
    print(f"Prometheus Observatory listening on http://{host}:{port}/ (read-only)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
