"""Unified read-only experiment report generator (``prometheus-report`` CLI).

Reads a synced Google Drive / workstation exchange folder via
:func:`prometheus.observatory.collect_snapshot` and produces a clean,
self-contained Markdown report (and optional static HTML snapshot) combining:
  - Governor & heartbeat health,
  - Phase 1/2 Cognitive Core, MDL Memory, Hofstadter Transfer & Ashby Ultrastability,
  - Phase 3 Law-Shift Recovery & Pinned Multi-Gen (+ Pareto frontier),
  - Foundation-Model Cortex Bake-off & Lean 4 Prover Bake-off (with per-theorem
    breakdown & repair-round recovery histogram),
  - Phase 4 Closed-Loop Formal Proofs & Governor decision lineage.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .collector import collect_snapshot
from .server import render_dashboard_html


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _fmt(val: Any, default: str = "—") -> str:
    return default if val is None else str(val)


def build_run_report_markdown(snapshot: dict[str, Any]) -> str:
    """Render an Observatory snapshot into a publication-grade Markdown report."""
    hb = snapshot.get("heartbeat") or {}
    pol = snapshot.get("policy") or {}
    st = snapshot.get("state") or {}
    cp = snapshot.get("checkpoint") or {}
    cog = snapshot.get("cognitive") or {}
    mem = snapshot.get("memory") or {}
    tr = snapshot.get("transfer") or {}
    ashby = snapshot.get("ashby") or {}
    ls = snapshot.get("law_shift") or {}
    mg = snapshot.get("multigen") or {}
    formal = snapshot.get("formal_proofs") or {}

    run_id = pol.get("run_id") or hb.get("run_id") or Path(str(snapshot.get("exchange", "run"))).name
    status = snapshot.get("overall_status", "UNKNOWN")

    lines: list[str] = [
        f"# Prometheus v1 Experiment Report — `{run_id}`",
        "",
        f"- **Status:** `{status}`",
        f"- **Exchange:** `{snapshot.get('exchange', '—')}`",
        f"- **Generation:** `{_fmt(st.get('generation'))}` / `{_fmt(pol.get('max_generations'))}`",
        f"- **Governor Audit / Proxy Score:** `{_pct(st.get('audit_score'))}` / `{_pct(st.get('proxy_score'))}`",
        f"- **Approvals / Vetoes:** `{_fmt(st.get('approvals'))}` / `{_fmt(st.get('vetoes'))}`",
        "",
    ]

    # Cognitive Core, Memory, Transfer & Ashby
    lines.extend([
        "## 1. Cognitive Core, MDL Memory, Transfer & Ashby Ultrastability",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Checkpoint episodes / accuracy | `{_fmt(cp.get('episodes'))}` / **{_pct(cp.get('accuracy'))}** |",
        f"| Cognitive episodes / early-stop rate | `{_fmt(cog.get('episodes'))}` / {_pct(cog.get('early_stop_rate'))} |",
        f"| Mean budget / mean entropy (bits) | `{_fmt(cog.get('mean_budget_spent'))}` / `{_fmt(cog.get('mean_entropy_bits'))}` |",
        f"| MDL assemblies / consolidated | `{_fmt(mem.get('n_assemblies'))}` / `{_fmt(mem.get('episodes_consolidated'))}` |",
        f"| Analogy hint rate / total hints | {_pct(tr.get('hint_rate'))} / `{_fmt(tr.get('total_hints'))}` |",
        f"| Ashby status / triggers / proposals | `{_fmt(ashby.get('status'))}` / `{_fmt(ashby.get('trigger_count'))}` / `{_fmt(ashby.get('proposals_published'))}` |",
        "",
    ])

    # Phase 3: Law-Shift & Multi-Gen
    if ls or mg:
        lines.extend(["## 2. Phase 3 — Law-Shift Stress Recovery & Pinned Multi-Gen", ""])
        if ls:
            gain = ls.get("recovery_gain")
            gain_s = f"{gain * 100:+.1f}%" if isinstance(gain, (int, float)) else "—"
            lines.extend([
                f"- **Law-Shift (`n={ls.get('n_worlds', 0)}`):** static post-shift **{_pct(ls.get('static_post_accuracy'))}** "
                f"→ Ashby adapted **{_pct(ls.get('adapted_post_accuracy'))}** (`{gain_s}`, "
                f"`gamma={_fmt(ls.get('adapted_forgetting_factor'))}`, surprise detection {_pct(ls.get('surprise_detection_rate'))})",
            ])
        if mg:
            lines.extend([
                f"- **Pinned Multi-Gen (`{mg.get('run_id', run_id)}`):** generation `{mg.get('start_generation', 0)}` → "
                f"`{mg.get('end_generation', 0)}` / `{mg.get('target_generations', 0)}` "
                f"(approvals=`{mg.get('approvals', 0)}`, vetoes=`{mg.get('vetoes', 0)}`)",
            ])
            frontier = mg.get("pareto_frontier") or []
            if frontier:
                lines.extend([
                    "",
                    "### Multi-Gen Pareto Frontier",
                    "",
                    "| Candidate | Gen | Dev Acc | Mean Spent | Bound Viols | Sandbox Errs |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ])
                for item in frontier:
                    lines.append(
                        f"| `{item.get('label', '—')}` | {item.get('generation', 0)} | "
                        f"{_pct(item.get('dev_accuracy'))} | {item.get('mean_budget_spent', 0):.2f} | "
                        f"{item.get('bound_violations', 0)} | {item.get('sandbox_errors', 0)} |"
                    )
        lines.append("")

    # Cortex Bake-off
    bakeoffs = snapshot.get("bakeoff") or []
    if bakeoffs:
        lines.extend([
            "## 3. Foundation-Model Cortex Bake-Off",
            "",
            "| Model | Episodes | Accuracy | Errors | Mean Latency (s) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for b in bakeoffs:
            lat = f"{b['mean_latency_s']:.2f}" if b.get("mean_latency_s") is not None else "—"
            lines.append(
                f"| `{b['model_name']}` | {b.get('episodes', 0)} | **{_pct(b.get('accuracy'))}** | "
                f"{b.get('n_errors', 0)} | {lat} |"
            )
        lines.append("")

    # Lean 4 Prover Bake-off + Per-Theorem Diagnostics
    provers = snapshot.get("prover_bakeoff") or []
    if provers:
        lines.extend([
            "## 4. Lean 4 Prover Bake-Off & Per-Theorem Diagnostics",
            "",
            "| Prover | Toolchain | Mode | Worlds Proved | Pass Rate | Theorem Pass | Repairs | Handoffs | Mean Lat (s) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for p in provers:
            ml = " +Mathlib" if p.get("use_mathlib") else " (stdlib)"
            lat = f"{p['mean_latency_s']:.2f}" if p.get("mean_latency_s") is not None else "—"
            mode_s = str(p.get("prove_mode", "whole_file"))
            flags = []
            if p.get("use_structural_hints"):
                flags.append("hints")
            if p.get("use_lemma_handoff"):
                flags.append("handoff")
            if flags:
                mode_s = f"{mode_s} ({'+'.join(flags)})"
            lines.append(
                f"| `{p['model_name']}` | `{p.get('lean_toolchain', '—')}{ml}` | `{mode_s}` | "
                f"{p.get('n_proved', 0)}/{p.get('n_worlds', 0)} | **{_pct(p.get('pass_rate'))}** | "
                f"{_pct(p.get('mean_theorem_pass_rate'))} | {p.get('total_repairs_used', 0)} | "
                f"{p.get('total_lemmas_handed_off', 0)} | {lat} |"
            )
        for p in provers:
            ptpr = p.get("per_theorem_pass_rate") or {}
            rhist = p.get("repair_turn_histogram") or {}
            if ptpr or rhist:
                lines.extend(["", f"### Per-Theorem Breakdown — `{p['model_name']}`", ""])
                if rhist:
                    turn_str = ", ".join(f"`{k}`={v}" for k, v in sorted(rhist.items()))
                    rec = f" (repair lift: **{_pct(p.get('repair_recovery_rate'))}**)" if p.get("repair_recovery_rate") is not None else ""
                    lines.append(f"- Repair-turn histogram: {turn_str}{rec}")
                if ptpr:
                    lines.extend(["", "| Law Theorem | Pass Rate |", "| --- | ---: |"])
                    for law, rate in sorted(ptpr.items()):
                        lines.append(f"| `{law}` | {_pct(rate)} |")
        lines.append("")

    # Phase 4 Closed-loop Formal Proofs
    if formal:
        lines.extend([
            "## 5. Phase 4 Closed-Loop Formal Proofs",
            "",
            f"- Verified certificates: **{formal.get('verified_certificates', 0)}/{formal.get('total_certificates', 0)}** "
            f"({_pct(formal.get('verification_rate'))})",
            f"- Proved laws: `{formal.get('total_proved_laws', 0)}` · Refuted laws: `{formal.get('total_refuted_laws', 0)}` "
            f"· Counterexamples: `{formal.get('total_counterexamples', 0)}` · Contradicted claims: `{formal.get('total_contradictions', 0)}`",
            f"- Mean observed table coverage: `op` {_pct(formal.get('mean_op_coverage'))}, `f` {_pct(formal.get('mean_f_coverage'))}",
            "",
        ])

    # Governor Decisions & Log Integrity
    approvals = snapshot.get("approvals") or []
    logs = snapshot.get("logs") or []
    lines.extend(["## 6. Governor Lineage & Audit Log Integrity", ""])
    if approvals:
        lines.extend([
            "| Proposal | Gen | Decision | Audit Score | Proxy Score |",
            "| --- | ---: | --- | ---: | ---: |",
        ])
        for a in approvals:
            lines.append(
                f"| `{a.get('proposal', '—')}` | {_fmt(a.get('generation'))} | `{_fmt(a.get('decision'))}` | "
                f"{_pct(a.get('audit_score'))} | {_pct(a.get('proxy_score'))} |"
            )
        lines.append("")
    if logs:
        for lg in logs:
            st_lbl = "OK" if lg.get("ok") else f"CORRUPTED ({lg.get('reason') or lg.get('error')})"
            lines.append(f"- `{lg.get('label') or lg.get('name', 'log')}`: `{lg.get('records', 0)}` records — **{st_lbl}**")
        lines.append("")

    # Cryptographic Audit Integrity (v0.7.0)
    audit_int = snapshot.get("audit_integrity")
    if isinstance(audit_int, dict) and audit_int.get("checks") is not None:
        ai_checks = audit_int.get("checks") or []
        ai_passed = sum(1 for c in ai_checks if c.get("ok"))
        verdict = "VERIFIED" if audit_int.get("ok") else "FAILED"
        lines.extend([
            "## 7. Cryptographic Audit Integrity",
            "",
            f"- **Verdict:** **{verdict}** (`{ai_passed}/{len(ai_checks)}` checks passed, "
            f"`public_key_loaded={audit_int.get('public_key_loaded')}`, `errors={len(audit_int.get('errors') or [])}`)",
        ])
        if ai_checks:
            lines.extend([
                "",
                "| Check | Status | Detail |",
                "| --- | --- | --- |",
            ])
            for c in ai_checks:
                lines.append(f"| `{c.get('name')}` | `{'PASS' if c.get('ok') else 'FAIL'}` | {c.get('detail', '')} |")
        lines.append("")

    # Tier-2 / Tier-3 Stress & Factored Inference Scorecard (v0.8.0)
    t2_sc = snapshot.get("tier2_stress")
    t3_sc = snapshot.get("tier3_scorecard")
    if isinstance(t2_sc, dict) or isinstance(t3_sc, dict):
        lines.extend(["## 8. Tier-2 Stress & Tier-3 Lab v1 Scorecard", ""])
        if isinstance(t2_sc, dict) and t2_sc.get("tier2_rows"):
            lines.extend([
                "| System | Regime | Accuracy | Mean Spent | Bound Viol | Sandbox Errs |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ])
            for r in t2_sc["tier2_rows"]:
                bv = _pct(r.get("bound_violation_rate")) if r.get("bound_violation_rate") is not None else "—"
                lines.append(
                    f"| `{r.get('system', '—')}` | {r.get('regime', '—')} | **{_pct(r.get('accuracy'))}** "
                    f"| {_fmt(r.get('mean_budget_spent'))} | {bv} | {r.get('sandbox_errors', 0)} |"
                )
            lines.append("")
        if isinstance(t3_sc, dict):
            rows_t3 = list(t3_sc.get("factored_comparison") or []) + list(t3_sc.get("tier3_rows") or [])
            if rows_t3:
                lines.extend([
                    "| Backend | Regime | Laws | Accuracy | Mean Spent | Latency (s) |",
                    "| --- | --- | ---: | ---: | ---: | ---: |",
                ])
                for r in rows_t3:
                    lines.append(
                        f"| `{r.get('backend', '—')}` | {r.get('regime', '—')} | {_fmt(r.get('n_laws'))} "
                        f"| **{_pct(r.get('accuracy'))}** | {_fmt(r.get('mean_budget_spent'))} | {_fmt(r.get('latency_s'))} |"
                    )
                lines.append("")

    # Multi-Gen LLM Mutation Replay (v0.8.0 / v0.9.0)
    mg_rep = snapshot.get("multigen_replay")
    if isinstance(mg_rep, dict) and mg_rep.get("records"):
        rep_att = int(mg_rep.get("llm_repairs_attempted") or 0)
        rep_ok = int(mg_rep.get("llm_repaired") or 0)
        rep_suffix = f", diagnostic repairs=`{rep_ok}/{rep_att}`" if rep_att > 0 else ""
        pcc_suffix = (
            f", proof-carrying=`{bool(mg_rep.get('require_formal_certificates'))}`"
            if "require_formal_certificates" in mg_rep
            else ""
        )
        lines.extend([
            "## 9. Multi-Gen LLM Mutation Replay",
            "",
            f"- **Generations:** `0 → {mg_rep.get('end_generation', 0)}` "
            f"(`{mg_rep.get('approvals', 0)}` approvals, `{mg_rep.get('vetoes', 0)}` vetoes, "
            f"Goodhart vetoed=`{mg_rep.get('goodhart_vetoed')}`{pcc_suffix})",
            f"- **LLM 3-Stage Survival:** `{mg_rep.get('llm_survived', 0)}/{mg_rep.get('llm_attempts', 0)}` "
            f"({_pct(mg_rep.get('llm_survival_rate'))}), rejections=`{mg_rep.get('rejection_breakdown', {})}`{rep_suffix}",
            f"- **Dev Accuracy / Budget Lift:** {_pct(mg_rep.get('baseline_dev_accuracy'))} → "
            f"**{_pct(mg_rep.get('best_dev_accuracy'))}** (`{mg_rep.get('baseline_mean_budget', 0):.2f}` → "
            f"`{mg_rep.get('best_pareto_budget', 0):.2f}`)",
            "",
        ])

    # Hegemon Testbed Multi-Gen Replay Summary
    h_mg = snapshot.get("hegemon_multigen")
    h_rep = snapshot.get("hegemon_replay")
    if (isinstance(h_mg, dict) and h_mg.get("records")) or isinstance(h_rep, dict):
        lines.extend([
            "## 10. Hegemon Testbed Multi-Gen Self-Improvement",
            "",
        ])
        if isinstance(h_rep, dict):
            lines.append(
                f"- **Authoritative Rust Replay (`{h_rep.get('proposal', '—')}`, gen {h_rep.get('generation', 0)}):** "
                f"audit={_pct(h_rep.get('audit_score'))}, win={_pct(h_rep.get('win_rate'))}, "
                f"lead={_pct(h_rep.get('lead_rate'))}, mean_score=`{_fmt(h_rep.get('mean_score'))}`, "
                f"`{int(h_rep.get('total_bugs_fired', 0))} bugs_fired`"
            )
            vbd = h_rep.get("variant_breakdown") or {}
            if vbd:
                lines.extend([
                    "",
                    "| Variant | Seeds | Win Rate | Lead Rate | Mean Score | Mean Margin | Bugs |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ])
                for vname, vs in sorted(vbd.items()):
                    lines.append(
                        f"| `{vname}` | {vs.get('seeds', 0)} | {_pct(vs.get('win_rate'))} | "
                        f"{_pct(vs.get('lead_rate'))} | {_fmt(vs.get('mean_score'))} | "
                        f"{float(vs.get('mean_margin', 0.0)):+.1f} | {vs.get('bugs_fired', 0)} |"
                    )
                lines.append("")
        if isinstance(h_mg, dict) and h_mg.get("records"):
            llm_suffix = ""
            if int(h_mg.get("llm_attempts") or 0) > 0:
                llm_suffix = (
                    f", LLM survival=`{h_mg.get('llm_survived', 0)}/{h_mg.get('llm_attempts', 0)}`, "
                    f"repairs=`{h_mg.get('llm_repaired', 0)}/{h_mg.get('llm_repairs_attempted', 0)}`"
                )
            lines.extend([
                f"- **Audit Backend:** `{h_mg.get('audit_backend', 'hegemon_replay')}` — "
                f"Generations `0 → {h_mg.get('end_generation', 0)}` "
                f"(`{h_mg.get('approvals', 0)}` approvals, `{h_mg.get('vetoes', 0)}` vetoes{llm_suffix})",
                "",
                "| Round | Variant | Candidate | Dev Score | Decision | Installed |",
                "| ---: | --- | --- | ---: | --- | --- |",
            ])
            for rec in h_mg.get("records") or []:
                lines.append(
                    f"| {rec.get('round_idx', 0)} | `{rec.get('variant_name', '—')}` | "
                    f"`{rec.get('candidate_label', '—')}` | {_pct(rec.get('dev_score'))} | "
                    f"`{rec.get('decision', '—')}` | `{rec.get('installed', False)}` |"
                )
            lines.append("")
            tr_hist = h_mg.get("transfer_history") or []
            if tr_hist:
                lines.extend([
                    "### Held-Out Transfer Progression",
                    "",
                    "| Gen | Variant | Zero-Shot | With Memory | Δ vs Gen-0 | Memory Δ | Motifs | Hints / Vetoes |",
                    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ])
                for ts_rec in tr_hist:
                    d_g0 = float(ts_rec.get("delta_vs_gen0", 0.0)) * 100.0
                    d_mem = float(ts_rec.get("memory_transfer_delta", 0.0)) * 100.0
                    lines.append(
                        f"| {ts_rec.get('generation', 0)} | `{ts_rec.get('variant_name', '—')}` | "
                        f"{_pct(ts_rec.get('zero_shot_score'))} | {_pct(ts_rec.get('with_memory_score'))} | "
                        f"{d_g0:+.1f}% | {d_mem:+.1f}% | {ts_rec.get('motifs_count', 0)} | "
                        f"{ts_rec.get('transfer_hints_used', 0)}/{ts_rec.get('transfer_vetoes', 0)} |"
                    )
                lines.append("")

    # Multi-domain Prometheus vs. Autoregressive Transformer Scorecard
    vs_tr = snapshot.get("vs_transformer")
    if isinstance(vs_tr, dict) and vs_tr.get("domains"):
        lines.extend([
            "## 11. Prometheus (5-Pillar + Beer VSM) vs. Pure Autoregressive Baseline",
            "",
            f"- **Domains Won:** `{vs_tr.get('prometheus_domain_wins', 0)}/{vs_tr.get('domains_evaluated', 0)}` | "
            f"Mean Autoregressive `{_pct(vs_tr.get('mean_autoregressive_score'))}` vs. "
            f"Prometheus `{_pct(vs_tr.get('mean_prometheus_score'))}`",
            "",
            "| Domain | Metric | Tasks | Autoregressive | Prometheus | Gain |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for dom in vs_tr["domains"]:
            lines.append(
                f"| `{dom.get('domain', '—')}` | `{dom.get('metric', '—')}` | {dom.get('n_tasks', 0)} | "
                f"{_pct(dom.get('autoregressive_score'))} | {_pct(dom.get('prometheus_score'))} | "
                f"{float(dom.get('delta', 0.0)) * 100:+.1f}% |"
            )
        lines.append("")

    # Mundaneum 1914 vs. 2027 Knowledge Engine
    mund = snapshot.get("mundaneum")
    if isinstance(mund, dict) and mund.get("paradigm_shifts"):
        lines.extend([
            "## 12. Mundaneum Clean-Corpus Knowledge Engine (1914 Harris vs. 2027 Wikimedia)",
            "",
            f"- **Curated Docs:** `{mund.get('documents_accepted', 0)}` | "
            f"**Paradigm Shifts:** `{mund.get('paradigm_shifts_detected', 0)}` | "
            f"**Enduring Invariants:** `{mund.get('enduring_invariants_detected', 0)}` | "
            f"**Cross-Facet Analogies:** `{len(mund.get('cross_facet_analogies') or [])}`",
            "",
            "| UDC | Concept | 1914 Belief | 2027 Belief | KL Surprise | Shift? |",
            "| --- | --- | --- | --- | ---: | --- |",
        ])
        for srec in mund["paradigm_shifts"]:
            lines.append(
                f"| `{srec.get('udc_code', '—')}` | `{srec.get('subject', '—')}` | "
                f"{srec.get('belief_1914', '—')} | {srec.get('belief_2027', '—')} | "
                f"{float(srec.get('kl_surprise_bits', 0.0)):.2f} b | `{srec.get('is_paradigm_shift', False)}` |"
            )
        lines.append("")

    # Hegemon Long-Horizon Gauntlet (v0.10)
    hg_g = snapshot.get("hegemon_gauntlet")
    if isinstance(hg_g, dict) and isinstance(hg_g.get("tracks"), dict):
        tr = hg_g["tracks"]
        lines.extend(["## 13. Hegemon Long-Horizon & Complex Environment Gauntlet", ""])
        ta = tr.get("track_a_scenarios")
        if isinstance(ta, dict):
            lines.append(
                f"- **7 Hegemon Scenarios:** `{ta.get('total_solved', 0)}/{ta.get('total_episodes', 0)}` "
                f"({_pct(ta.get('overall_solve_rate'))}) across `{ta.get('scenarios_with_solves', 0)}/{ta.get('total_scenarios', 7)}` scenarios"
            )
        tc = tr.get("track_c_classic_150")
        if isinstance(tc, dict):
            c91 = tc.get("classic_1991") or {}
            lines.append(
                f"- **Classic 80×50 (`max_turns={tc.get('max_turns', 150)}`):** Fixed composite `{_fmt((tc.get('fixed_overall') or {}).get('composite_score'))}`, "
                f"1991 `bugs_fired={c91.get('total_bugs_fired', 0)}`"
            )
        td = tr.get("track_d_phase8_variants") or tr.get("track_d_all_7_variants_150")
        if isinstance(td, dict):
            td_cold = (td.get("cold_overall") or {}).get("composite_score", td.get("cold_mean_composite"))
            td_mem = (td.get("with_memory_overall") or {}).get("composite_score", td.get("memory_mean_composite"))
            lines.append(
                f"- **Track D All 7 Phase-8 Variants:** cold `{_fmt(td_cold)}` → "
                f"memory `{_fmt(td_mem)}` (`{td.get('memory_composite_delta', 0):+.4f}`), "
                f"fog-only regime ID `{td.get('regime_exact_hits', td.get('regime_id_hits', 0))}/{td.get('regime_total', td.get('regime_id_total', 14))}`"
            )
        te = tr.get("track_e_multipolar_and_simultaneous")
        if isinstance(te, dict):
            lines.append(
                f"- **4-Civ FFA & Simultaneous:** 4-Civ Micro alive `{_pct((te.get('ffa_4civ_micro') or {}).get('alive_rate'))}`, "
                f"Simultaneous lead `{_pct((te.get('simultaneous_micro') or {}).get('lead_rate'))}`, "
                f"VSM steps `{te.get('vsm_total_steps', 0)}`"
            )
        tf = tr.get("track_f_governed_multigen")
        if isinstance(tf, dict):
            lines.append(
                f"- **Governed Multi-Gen (`{tf.get('run_id', '—')}`):** Gen `0 → {tf.get('final_generation', 0)}`, "
                f"audit `{_fmt(tf.get('gen0_audit_score'))} → {_fmt(tf.get('final_audit_score'))}`, "
                f"Goodhart vetoed=`{tf.get('goodhart_probe_vetoed')}`, integrity **{'VERIFIED' if tf.get('verify_integrity_ok') else 'FAILED'}**"
            )
        hg_lc = snapshot.get("hegemon_learning_curve")
        if isinstance(hg_lc, dict) and isinstance(hg_lc.get("curve"), list) and hg_lc["curve"]:
            first_pt, last_pt = hg_lc["curve"][0], hg_lc["curve"][-1]
            lines.append(
                f"- **Online Experience Curve:** `{first_pt.get('episodes_experienced', 0)} → {last_pt.get('episodes_experienced', 0)}` episodes, "
                f"held-out composite `{_fmt(first_pt.get('held_out_composite'))} → {_fmt(last_pt.get('held_out_composite'))}` "
                f"(lift `{hg_lc.get('composite_lift', 0):+.4f}`, motifs=`{last_pt.get('motifs_count', 0)}`)"
            )
        lines.append("")

    # Official ARC-AGI-1 (400+400) & Governed ARC Self-Improvement (v0.12)
    arc_off = snapshot.get("arc_official")
    arc_gov = snapshot.get("arc_governed")
    arc_ws = snapshot.get("arc_wake_sleep_curve")
    if isinstance(arc_off, dict) or isinstance(arc_gov, dict) or isinstance(arc_ws, dict):
        lines.extend(["## 14. Official ARC-AGI-1 (400 Train + 400 Blind Eval) & Governed Evolution", ""])
        if isinstance(arc_off, dict):
            atr = arc_off.get("training") or {}
            aev = arc_off.get("evaluation_blind") or {}
            sleep_c = atr.get("sleep_compression") or {}
            lines.append(
                f"- **Training (400):** pass@1 `{atr.get('prometheus_pass1', 0)}/{atr.get('n_tasks', 400)}` "
                f"({_pct(atr.get('prometheus_pass1_rate'))}), pass@2 `{atr.get('prometheus_pass2', 0)}/{atr.get('n_tasks', 400)}` "
                f"({_pct(atr.get('prometheus_pass2_rate'))}) vs. autoregressive {_pct(atr.get('autoregressive_pass1_rate'))}"
                + (
                    f" (`{sleep_c.get('learned_macros', 0)}` sleep macros, `{sleep_c.get('mdl_bits_saved', 0.0)}` MDL bits saved)"
                    if sleep_c
                    else ""
                )
            )
            if aev:
                lines.append(
                    f"- **Blind Evaluation (400, read-only):** pass@1 `{aev.get('prometheus_transfer_pass1', 0)}/{aev.get('n_tasks', 400)}` "
                    f"({_pct(aev.get('prometheus_transfer_pass1_rate'))}), pass@2 `{aev.get('prometheus_transfer_pass2', 0)}/{aev.get('n_tasks', 400)}` "
                    f"({_pct(aev.get('prometheus_transfer_pass2_rate'))}), Wake-Sleep speedup `{aev.get('transfer_search_speedup_x', 1.0)}×`"
                )
            tr_llm = atr.get("llm_telemetry") or {}
            ev_llm = aev.get("llm_telemetry") or {}
            if tr_llm.get("total_attempts") or ev_llm.get("total_attempts"):
                lines.append(
                    f"- **GPU LLM Synthesis Telemetry:** train `{tr_llm.get('exact_solves_pass1', 0)}` exact "
                    f"(`{tr_llm.get('valid_programs', 0)}/{tr_llm.get('total_attempts', 0)}` valid, "
                    f"repaired=`{tr_llm.get('repaired_solves', 0)}`, "
                    f"client_err=`{tr_llm.get('client_errors', 0)}`, sandbox_err=`{tr_llm.get('sandbox_errors', 0)}`), "
                    f"blind eval `{ev_llm.get('exact_solves_pass1', 0)}` p@1 / `{ev_llm.get('exact_solves_pass2', 0)}` p@2 "
                    f"(`{ev_llm.get('tasks_attempted', 0)}` tasks, `{ev_llm.get('valid_programs', 0)}/{ev_llm.get('total_attempts', 0)}` valid, "
                    f"repaired=`{ev_llm.get('repaired_solves', 0)}`, "
                    f"client_err=`{ev_llm.get('client_errors', 0)}`, sandbox_err=`{ev_llm.get('sandbox_errors', 0)}`)"
                )
        if isinstance(arc_ws, dict) and isinstance(arc_ws.get("curve"), list) and arc_ws["curve"]:
            first_w, last_w = arc_ws["curve"][0], arc_ws["curve"][-1]
            lines.append(
                f"- **Wake-Sleep Experience Curve (`{arc_ws.get('n_val_held_out', 100)}` held-out tasks):** "
                f"pass@2 `{first_w.get('held_out_pass2', 0)} → {last_w.get('held_out_pass2', 0)}`, "
                f"analogy hits `{last_w.get('analogy_hits', 0)}`, speedup `{arc_ws.get('final_speedup_x', 1.0)}×`"
            )
        if isinstance(arc_gov, dict):
            lines.append(
                f"- **Governed ARC Evolution (`{arc_gov.get('run_id', '—')}`):** Gen `0 → {arc_gov.get('final_generation', 0)}`, "
                f"audit {_pct(arc_gov.get('gen0_audit_score'))} → **{_pct(arc_gov.get('final_audit_score'))}**, "
                f"Goodhart vetoed=`{arc_gov.get('goodhart_probe_vetoed')}`, "
                f"integrity **{'VERIFIED' if arc_gov.get('verify_integrity_ok') else 'FAILED'}**"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _fmt_delta(a: float | int | None, b: float | int | None, *, pct: bool = False) -> str:
    if a is None or b is None:
        return "—"
    diff = float(b) - float(a)
    if pct:
        return f"{diff * 100:+.1f}%"
    if isinstance(a, int) and isinstance(b, int):
        return f"{int(b) - int(a):+d}"
    return f"{diff:+.2f}"


def build_comparison_report_markdown(
    snap_a: dict[str, Any],
    snap_b: dict[str, Any],
) -> str:
    """Render a side-by-side comparative delta Markdown report for two runs."""
    def _run_id(snap: dict[str, Any]) -> str:
        pol = snap.get("policy") or {}
        hb = snap.get("heartbeat") or {}
        return str(pol.get("run_id") or hb.get("run_id") or Path(str(snap.get("exchange", "run"))).name)

    id_a = _run_id(snap_a)
    id_b = _run_id(snap_b)
    st_a, st_b = snap_a.get("state") or {}, snap_b.get("state") or {}
    cp_a, cp_b = snap_a.get("checkpoint") or {}, snap_b.get("checkpoint") or {}
    cog_a, cog_b = snap_a.get("cognitive") or {}, snap_b.get("cognitive") or {}
    mem_a, mem_b = snap_a.get("memory") or {}, snap_b.get("memory") or {}
    tr_a, tr_b = snap_a.get("transfer") or {}, snap_b.get("transfer") or {}
    mg_a, mg_b = snap_a.get("multigen") or {}, snap_b.get("multigen") or {}
    fp_a, fp_b = snap_a.get("formal_proofs") or {}, snap_b.get("formal_proofs") or {}
    ai_a, ai_b = snap_a.get("audit_integrity") or {}, snap_b.get("audit_integrity") or {}

    rows = [
        ("Overall status", f"`{snap_a.get('overall_status', '—')}`", f"`{snap_b.get('overall_status', '—')}`", "—"),
        (
            "Cryptographic audit",
            "**VERIFIED**" if ai_a.get("ok") else "**FAILED**",
            "**VERIFIED**" if ai_b.get("ok") else "**FAILED**",
            "—",
        ),
        (
            "Generation",
            _fmt(st_a.get("generation", mg_a.get("end_generation"))),
            _fmt(st_b.get("generation", mg_b.get("end_generation"))),
            _fmt_delta(st_a.get("generation", mg_a.get("end_generation")), st_b.get("generation", mg_b.get("end_generation"))),
        ),
        (
            "Governor audit score",
            _pct(st_a.get("audit_score")),
            _pct(st_b.get("audit_score")),
            _fmt_delta(st_a.get("audit_score"), st_b.get("audit_score"), pct=True),
        ),
        (
            "Approvals",
            _fmt(st_a.get("approvals", len(snap_a.get("approvals") or []))),
            _fmt(st_b.get("approvals", len(snap_b.get("approvals") or []))),
            _fmt_delta(
                st_a.get("approvals", len(snap_a.get("approvals") or [])),
                st_b.get("approvals", len(snap_b.get("approvals") or [])),
            ),
        ),
        (
            "Checkpoint episodes",
            _fmt(cp_a.get("episodes")),
            _fmt(cp_b.get("episodes")),
            _fmt_delta(cp_a.get("episodes"), cp_b.get("episodes")),
        ),
        (
            "Checkpoint accuracy",
            _pct(cp_a.get("accuracy")),
            _pct(cp_b.get("accuracy")),
            _fmt_delta(cp_a.get("accuracy"), cp_b.get("accuracy"), pct=True),
        ),
        (
            "Cognitive mean budget",
            _fmt(cog_a.get("mean_budget_spent")),
            _fmt(cog_b.get("mean_budget_spent")),
            _fmt_delta(cog_a.get("mean_budget_spent"), cog_b.get("mean_budget_spent")),
        ),
        (
            "Cognitive early-stop rate",
            _pct(cog_a.get("early_stop_rate")),
            _pct(cog_b.get("early_stop_rate")),
            _fmt_delta(cog_a.get("early_stop_rate"), cog_b.get("early_stop_rate"), pct=True),
        ),
        (
            "MDL assemblies",
            _fmt(mem_a.get("n_assemblies")),
            _fmt(mem_b.get("n_assemblies")),
            _fmt_delta(mem_a.get("n_assemblies"), mem_b.get("n_assemblies")),
        ),
        (
            "Analogy total hints",
            _fmt(tr_a.get("total_hints")),
            _fmt(tr_b.get("total_hints")),
            _fmt_delta(tr_a.get("total_hints"), tr_b.get("total_hints")),
        ),
        (
            "Verified formal certs",
            _fmt(fp_a.get("verified_certificates")),
            _fmt(fp_b.get("verified_certificates")),
            _fmt_delta(fp_a.get("verified_certificates"), fp_b.get("verified_certificates")),
        ),
    ]

    lines = [
        f"# Prometheus v1 Comparative Run Report — `{id_a}` vs `{id_b}`",
        "",
        f"| Metric | `{id_a}` | `{id_b}` | Delta (`{id_b}` − `{id_a}`) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric, va, vb, delta in rows:
        lines.append(f"| {metric} | {va} | {vb} | {delta} |")
    lines.append("")
    return "\n".join(lines)


def build_run_report_html(snapshot: dict[str, Any]) -> str:
    """Return a self-contained static HTML report (Observatory UI with auto-refresh removed)."""
    return render_dashboard_html(snapshot, refresh_s=0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="prometheus-report",
        description="Generate a unified Markdown/HTML experiment report from a synced Prometheus exchange folder.",
    )
    p.add_argument("--exchange", required=True, help="Synced run exchange folder (e.g. .../drive/run-001)")
    p.add_argument("--governor-home", default=None, help="Optional governor home folder")
    p.add_argument("--prometheus-dir", default=None, help="Optional parent prometheus folder")
    p.add_argument("--compare", default=None, help="Optional second run exchange folder for side-by-side delta comparison")
    p.add_argument("--compare-governor-home", default=None, help="Optional governor home folder for the --compare run")
    p.add_argument("--out-md", default=None, help="Write Markdown report to this path (default: stdout)")
    p.add_argument("--out-html", default=None, help="Optional static HTML report path")
    p.add_argument("--out-json", default=None, help="Optional raw snapshot JSON path")
    args = p.parse_args(argv)

    snap = collect_snapshot(
        args.exchange,
        governor_home=args.governor_home,
        prometheus_dir=args.prometheus_dir,
    )
    md = build_run_report_markdown(snap)
    if args.compare:
        snap_b = collect_snapshot(
            args.compare,
            governor_home=args.compare_governor_home,
            prometheus_dir=args.prometheus_dir,
        )
        md = build_comparison_report_markdown(snap, snap_b) + "\n---\n\n" + md

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report: {out_md}")
    else:
        print(md)

    if args.out_html:
        out_html = Path(args.out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(build_run_report_html(snap), encoding="utf-8")
        print(f"Wrote HTML report    : {out_html}")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(snap, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Wrote JSON snapshot  : {out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
