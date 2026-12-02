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
            "| Prover | Toolchain | Mode | Worlds Proved | Pass Rate | Theorem Pass | Repairs | Mean Lat (s) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for p in provers:
            ml = " +Mathlib" if p.get("use_mathlib") else " (stdlib)"
            lat = f"{p['mean_latency_s']:.2f}" if p.get("mean_latency_s") is not None else "—"
            lines.append(
                f"| `{p['model_name']}` | `{p.get('lean_toolchain', '—')}{ml}` | `{p.get('prove_mode', 'whole_file')}` | "
                f"{p.get('n_proved', 0)}/{p.get('n_worlds', 0)} | **{_pct(p.get('pass_rate'))}** | "
                f"{_pct(p.get('mean_theorem_pass_rate'))} | {p.get('total_repairs_used', 0)} | {lat} |"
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
            st_lbl = "OK" if lg.get("ok") else f"CORRUPTED ({lg.get('error')})"
            lines.append(f"- `{lg.get('name', 'log')}`: `{lg.get('records', 0)}` records — **{st_lbl}**")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_run_report_html(snapshot: dict[str, Any]) -> str:
    """Return a self-contained static HTML report (Observatory UI with auto-refresh removed)."""
    html = render_dashboard_html(snapshot)
    return re.sub(r'<meta\s+http-equiv="refresh"[^>]*>\s*', "", html, flags=re.IGNORECASE)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="prometheus-report",
        description="Generate a unified Markdown/HTML experiment report from a synced Prometheus exchange folder.",
    )
    p.add_argument("--exchange", required=True, help="Synced run exchange folder (e.g. .../drive/run-001)")
    p.add_argument("--governor-home", default=None, help="Optional governor home folder")
    p.add_argument("--prometheus-dir", default=None, help="Optional parent prometheus folder")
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
