"""Observatory dashboard for Prometheus v1.

Runs locally on the Chief Scientist's workstation (read-only over the governor
home and synced Google Drive exchange folder). No network exposure by default
(binds strictly to 127.0.0.1) and zero external runtime dependencies.
"""

from .charts import collect_proposal_diffs, render_generation_chart, render_svg_line_chart
from .collector import collect_snapshot
from .report import (
    build_comparison_report_markdown,
    build_run_report_html,
    build_run_report_markdown,
)
from .server import render_dashboard_html, serve

__all__ = [
    "build_comparison_report_markdown",
    "build_run_report_html",
    "build_run_report_markdown",
    "collect_proposal_diffs",
    "collect_snapshot",
    "render_dashboard_html",
    "render_generation_chart",
    "render_svg_line_chart",
    "serve",
]
