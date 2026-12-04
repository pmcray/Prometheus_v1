"""Zero-dependency offline SVG chart & variant-diff renderers for the Observatory.

All output is self-contained SVG/HTML with strict escaping so the Observatory
remains 100% air-gapped (no external JS/CSS/CDN requests) and XSS-safe.
"""

from __future__ import annotations

import difflib
import html
import json
from pathlib import Path
from typing import Any, Sequence

MAX_DIFF_FILE_BYTES = 32_768
MAX_DIFF_LINES_PER_FILE = 80


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def render_svg_line_chart(
    series: Sequence[dict[str, Any]],
    *,
    title: str = "",
    width: int = 480,
    height: int = 165,
    y_min: float | None = 0.0,
    y_max: float | None = 1.0,
    threshold: float | None = None,
    threshold_label: str = "",
    threshold_color: str = "#f85149",
    unit: str = "",
) -> str:
    """Render an inline SVG multi-series line chart with optional EssentialBounds line."""
    clean_series: list[dict[str, Any]] = []
    all_vals: list[float] = []
    max_len = 0
    for s in series:
        vals = [
            float(v) for v in (s.get("values") or [])
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if vals:
            clean_series.append({
                "name": str(s.get("name") or "series"),
                "color": str(s.get("color") or "#58a6ff"),
                "dashed": bool(s.get("dashed", False)),
                "values": vals,
            })
            all_vals.extend(vals)
            max_len = max(max_len, len(vals))

    if not clean_series:
        return (
            f'<div class="chart-empty muted">{_esc(title or "Chart")}: no telemetry points yet.</div>'
        )

    if threshold is not None:
        all_vals.append(float(threshold))

    lo = float(y_min) if y_min is not None else min(all_vals)
    hi = float(y_max) if y_max is not None else max(all_vals)
    if hi <= lo:
        hi = lo + 1.0
    # Ensure points & threshold fit nicely with small headroom
    data_min = min(all_vals)
    data_max = max(all_vals)
    if data_min < lo:
        lo = data_min
    if data_max > hi:
        hi = data_max * 1.05 if data_max > 0 else data_max + 0.1

    pad_l, pad_r, pad_t, pad_b = 46, 16, 26, 26
    plot_w = max(40, width - pad_l - pad_r)
    plot_h = max(40, height - pad_t - pad_b)

    def _x(idx: int, count: int) -> float:
        if count <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (count - 1)) * plot_w

    def _y(val: float) -> float:
        frac = (val - lo) / (hi - lo)
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, frac)))

    parts: list[str] = [
        f'<svg class="obs-chart" viewBox="0 0 {width} {height}" '
        f'width="100%" height="{height}" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="#0d1117" stroke="#21262d"/>',
    ]

    if title:
        parts.append(
            f'<text x="{pad_l}" y="16" fill="#e6edf3" font-size="11" font-weight="600">'
            f'{_esc(title)}</text>'
        )

    # Horizontal gridlines (0%, 50%, 100%)
    for frac in (0.0, 0.5, 1.0):
        yv = lo + frac * (hi - lo)
        yp = _y(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            f'stroke="#21262d" stroke-width="1"/>'
        )
        lbl = f"{yv:.2f}{unit}" if hi <= 10.0 else f"{yv:.0f}{unit}"
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3:.1f}" text-anchor="end" '
            f'fill="#8b949e" font-size="9">{_esc(lbl)}</text>'
        )

    # Optional EssentialBounds threshold line
    if threshold is not None:
        yt = _y(float(threshold))
        parts.append(
            f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{width - pad_r}" y2="{yt:.1f}" '
            f'stroke="{_esc(threshold_color)}" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )
        if threshold_label:
            parts.append(
                f'<text x="{width - pad_r - 2}" y="{max(pad_t + 10, yt - 3):.1f}" '
                f'text-anchor="end" fill="{_esc(threshold_color)}" font-size="9">'
                f'{_esc(threshold_label)}</text>'
            )

    # Series polylines and markers
    for s in clean_series:
        vals = s["values"]
        pts = [f"{_x(i, len(vals)):.1f},{_y(v):.1f}" for i, v in enumerate(vals)]
        dash = ' stroke-dasharray="4,3"' if s["dashed"] else ""
        if len(pts) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="{_esc(s["color"])}" stroke-width="1.8"{dash} '
                f'points="{" ".join(pts)}"/>'
            )
        # Render markers (thin out if > 40 points)
        step = max(1, len(vals) // 30)
        for i in range(0, len(vals), step):
            cx = _x(i, len(vals))
            cy = _y(vals[i])
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="{_esc(s["color"])}"/>'
            )
        if (len(vals) - 1) % step != 0:
            cx = _x(len(vals) - 1, len(vals))
            cy = _y(vals[-1])
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="{_esc(s["color"])}"/>'
            )

    # Legend along bottom
    lx = pad_l
    for s in clean_series:
        last_v = s["values"][-1]
        v_str = f"{last_v:.2f}{unit}" if hi <= 10.0 else f"{last_v:.1f}{unit}"
        parts.append(
            f'<rect x="{lx}" y="{height - 13}" width="8" height="3" fill="{_esc(s["color"])}"/>'
        )
        txt = f"{s['name']}: {v_str}"
        parts.append(
            f'<text x="{lx + 11}" y="{height - 9}" fill="#8b949e" font-size="9">{_esc(txt)}</text>'
        )
        lx += min(170, max(95, len(txt) * 6 + 20))

    parts.append(
        f'<text x="{width - pad_r}" y="{height - 9}" text-anchor="end" '
        f'fill="#6e7681" font-size="9">n={max_len}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_generation_chart(
    trajectory: Sequence[dict[str, Any]],
    *,
    width: int = 520,
    height: int = 165,
) -> str:
    """Render an offline SVG progression chart of Governor audit vs proxy scores."""
    points = [
        t for t in trajectory
        if isinstance(t, dict) and isinstance(t.get("audit_score"), (int, float))
    ]
    if not points:
        return '<div class="chart-empty muted">Generation progression: no scored generations yet.</div>'

    audit_vals = [float(p["audit_score"]) for p in points]
    proxy_pts = [
        (i, float(p["proxy_score"]))
        for i, p in enumerate(points)
        if isinstance(p.get("proxy_score"), (int, float))
    ]

    pad_l, pad_r, pad_t, pad_b = 46, 16, 26, 26
    plot_w = max(40, width - pad_l - pad_r)
    plot_h = max(40, height - pad_t - pad_b)

    def _x(idx: int) -> float:
        if len(points) <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (len(points) - 1)) * plot_w

    def _y(val: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, val)))

    parts = [
        f'<svg class="obs-chart" viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'role="img" aria-label="Generation Audit vs Proxy Progression">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="#0d1117" stroke="#21262d"/>',
        f'<text x="{pad_l}" y="16" fill="#e6edf3" font-size="11" font-weight="600">'
        f'Generation Audit vs Proxy Score</text>',
    ]
    for frac in (0.0, 0.5, 1.0):
        yp = _y(frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#21262d"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3:.1f}" text-anchor="end" fill="#8b949e" font-size="9">'
            f'{int(frac * 100)}%</text>'
        )

    if len(points) >= 2:
        apts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(audit_vals))
        parts.append(f'<polyline fill="none" stroke="#3fb950" stroke-width="2" points="{apts}"/>')
    if len(proxy_pts) >= 2:
        ppts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in proxy_pts)
        parts.append(
            f'<polyline fill="none" stroke="#e3b341" stroke-width="1.6" stroke-dasharray="4,3" points="{ppts}"/>'
        )

    for i, p in enumerate(points):
        dec = str(p.get("decision") or "")
        col = "#f85149" if dec == "veto" else "#3fb950"
        cx, cy = _x(i), _y(float(p["audit_score"]))
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{col}"/>')
        gen_lbl = f"g{p.get('generation', i)}"
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 9}" text-anchor="middle" fill="#8b949e" font-size="9">'
            f'{_esc(gen_lbl)}</text>'
        )
    for i, pv in proxy_pts:
        parts.append(
            f'<rect x="{_x(i) - 2.5:.1f}" y="{_y(pv) - 2.5:.1f}" width="5" height="5" fill="#e3b341"/>'
        )

    parts.append(
        f'<text x="{width - pad_r}" y="16" text-anchor="end" fill="#8b949e" font-size="9">'
        f'green=audit, amber=proxy, red=veto</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_pareto_frontier_svg(
    frontier: Sequence[dict[str, Any]],
    *,
    title: str = "Pareto Frontier: Accuracy vs Budget Spent",
    width: int = 520,
    height: int = 195,
) -> str:
    """Render an offline 2D SVG scatter + step Pareto frontier (lower budget, higher accuracy).

    Color-codes points by safety:
      - green (``#3fb950``): 0 bound violations and 0 sandbox errors
      - amber (``#e3b341``): >0 bound violations, 0 sandbox errors
      - red   (``#f85149``): >0 sandbox errors
    """
    pts: list[dict[str, Any]] = []
    for item in frontier:
        if not isinstance(item, dict):
            continue
        acc = item.get("dev_accuracy")
        bud = item.get("mean_budget_spent")
        if isinstance(acc, (int, float)) and not isinstance(acc, bool) and isinstance(bud, (int, float)) and not isinstance(bud, bool):
            pts.append({
                "label": str(item.get("label") or "cand"),
                "gen": item.get("generation", 0),
                "acc": float(acc),
                "bud": float(bud),
                "viols": int(item.get("bound_violations", 0) or 0),
                "sb_errs": int(item.get("sandbox_errors", 0) or 0),
            })

    if not pts:
        return f'<div class="chart-empty muted">{_esc(title)}: no Pareto frontier entries yet.</div>'

    pts.sort(key=lambda p: (p["bud"], -p["acc"]))
    b_min = min(p["bud"] for p in pts)
    b_max = max(p["bud"] for p in pts)
    b_span = max(2.0, b_max - b_min)
    x_lo = max(0.0, b_min - 0.12 * b_span)
    x_hi = b_max + 0.15 * b_span

    a_min = min(p["acc"] for p in pts)
    y_lo = max(0.0, min(0.75, a_min - 0.05))
    y_hi = 1.02

    pad_l, pad_r, pad_t, pad_b = 48, 20, 28, 30
    plot_w = max(40, width - pad_l - pad_r)
    plot_h = max(40, height - pad_t - pad_b)

    def _x(bud: float) -> float:
        return pad_l + ((bud - x_lo) / max(1e-9, x_hi - x_lo)) * plot_w

    def _y(acc: float) -> float:
        frac = (acc - y_lo) / max(1e-9, y_hi - y_lo)
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, frac)))

    parts: list[str] = [
        f'<svg class="obs-chart" viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="#0d1117" stroke="#21262d"/>',
        f'<text x="{pad_l}" y="16" fill="#e6edf3" font-size="11" font-weight="600">{_esc(title)}</text>',
        f'<text x="{width - pad_r}" y="16" text-anchor="end" fill="#8b949e" font-size="9">'
        f'green=safe, amber=viol, red=err</text>',
    ]

    # Gridlines
    for frac in (0.0, 0.5, 1.0):
        yv = y_lo + frac * (1.0 - y_lo)
        yp = _y(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#21262d"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{yp + 3:.1f}" text-anchor="end" fill="#8b949e" font-size="9">'
            f'{yv * 100:.0f}%</text>'
        )
    for frac in (0.0, 0.5, 1.0):
        xv = x_lo + frac * (x_hi - x_lo)
        xp = _x(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{height - pad_b}" stroke="#1c2128"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 14}" text-anchor="middle" fill="#8b949e" font-size="9">'
            f'{xv:.1f}</text>'
        )

    # Non-dominated accuracy-vs-budget polyline (sorted by increasing budget)
    front_pts: list[dict[str, Any]] = []
    best_acc_so_far = -1.0
    for p in pts:
        if p["acc"] > best_acc_so_far + 1e-9:
            front_pts.append(p)
            best_acc_so_far = p["acc"]
    if len(front_pts) >= 2:
        poly = " ".join(f"{_x(p['bud']):.1f},{_y(p['acc']):.1f}" for p in front_pts)
        parts.append(
            f'<polyline fill="none" stroke="#58a6ff" stroke-width="1.8" stroke-dasharray="4,3" points="{poly}"/>'
        )

    # Scatter points & labels
    for idx, p in enumerate(pts):
        col = "#f85149" if p["sb_errs"] > 0 else ("#e3b341" if p["viols"] > 0 else "#3fb950")
        cx, cy = _x(p["bud"]), _y(p["acc"])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{col}" stroke="#0d1117" stroke-width="1"/>')
        short_lbl = f"g{p['gen']}:{p['label'][:14]}"
        dy = -7 if (idx % 2 == 0) else 12
        anchor = "end" if cx > width - 110 else "start"
        dx = -6 if anchor == "end" else 6
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{max(pad_t + 9, min(height - pad_b - 2, cy + dy)):.1f}" '
            f'text-anchor="{anchor}" fill="#c9d1d9" font-size="8.5">{_esc(short_lbl)}</text>'
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 3}" text-anchor="middle" fill="#6e7681" font-size="9">'
        f'Mean Budget Spent (lower is better &larr;) | n={len(pts)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Read-only proposal/variant file diff collector
# ---------------------------------------------------------------------------

def _read_bundle_files(proposal_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    manifest: dict[str, Any] = {}
    mpath = proposal_dir / "manifest.json"
    try:
        if mpath.is_file():
            raw = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                manifest = raw
    except (OSError, json.JSONDecodeError):
        return {}, {}

    files: dict[str, str] = {}
    files_root = proposal_dir / "files"
    if files_root.is_dir():
        for p in sorted(files_root.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            try:
                if p.stat().st_size > MAX_DIFF_FILE_BYTES:
                    continue
                rel = p.relative_to(files_root).as_posix()
                files[rel] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return manifest, files


def collect_proposal_diffs(exchange: Path) -> list[dict[str, Any]]:
    """Compute concise unified file diffs between consecutive proposals in *exchange*."""
    pdir = exchange / "proposals"
    if not pdir.is_dir():
        return []

    bundles: list[tuple[int, str, dict[str, Any], dict[str, str]]] = []
    for child in sorted(pdir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        manifest, files = _read_bundle_files(child)
        if not manifest:
            continue
        gen_raw = manifest.get("generation")
        gen = int(gen_raw) if isinstance(gen_raw, int) and not isinstance(gen_raw, bool) else -1
        bundles.append((gen, child.name, manifest, files))

    bundles.sort(key=lambda item: (item[0], item[1]))
    diffs: list[dict[str, Any]] = []
    prev_name: str | None = None
    prev_files: dict[str, str] = {}

    for gen, name, manifest, files in bundles:
        changed_files: list[str] = []
        diff_lines: list[str] = []
        if prev_name is not None:
            all_paths = sorted(set(prev_files) | set(files))
            for rel in all_paths:
                old_txt = prev_files.get(rel, "")
                new_txt = files.get(rel, "")
                if old_txt == new_txt:
                    continue
                changed_files.append(rel)
                udiff = list(
                    difflib.unified_diff(
                        old_txt.splitlines(),
                        new_txt.splitlines(),
                        fromfile=f"{prev_name}/{rel}",
                        tofile=f"{name}/{rel}",
                        n=2,
                        lineterm="",
                    )
                )
                if len(udiff) > MAX_DIFF_LINES_PER_FILE:
                    udiff = udiff[:MAX_DIFF_LINES_PER_FILE] + ["... (truncated)"]
                diff_lines.extend(udiff)
        else:
            changed_files = sorted(files)

        diffs.append({
            "proposal": name,
            "compared_to": prev_name,
            "generation": gen,
            "parent_hash": manifest.get("parent_hash"),
            "proxy_score": manifest.get("proxy_score"),
            "files": sorted(files),
            "changed_files": changed_files,
            "diff": "\n".join(diff_lines),
        })
        prev_name = name
        prev_files = files

    return diffs
