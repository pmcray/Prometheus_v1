"""Canonical versioned Hegemon scoring metrics (single source of truth, I-11).

All Prometheus Hegemon runners, cognitive agents, and scorecards use this
single formula, matching ``hegemon.audit._normalised_game_score`` so proxy,
local evaluation, and authoritative workstation replay audits agree identically.
"""

from __future__ import annotations

COMPOSITE_METRIC_VERSION = "hegemon_composite_v1"


def hegemon_composite_score(
    *,
    won: bool,
    leading: bool,
    alive: bool,
    score: int | float,
    opponent_max_score: int | float,
    score_scale: float = 200.0,
    objective_met: bool | None = None,
) -> float:
    """Bounded per-game composite score in ``[0.0, 1.0]``.

    Matches ``hegemon.audit._normalised_game_score``:
      - ``win_part``: ``1.0`` if won (or scenario ``objective_met``), ``0.65`` if
        leading at turn cap, ``0.25`` if alive, ``0.0`` if eliminated.
      - ``margin_part``: ``0.5 + 0.5 * margin / (|margin| + score_scale)``
      - composite = ``0.5 * win_part + 0.5 * margin_part``
    """
    decisive_win = bool(won) or (objective_met is True)
    win_part = 1.0 if decisive_win else (0.65 if leading else (0.25 if alive else 0.0))
    margin = float(score) - float(opponent_max_score)
    scale = max(1.0, float(score_scale))
    margin_part = 0.5 + 0.5 * (margin / (abs(margin) + scale))
    return max(0.0, min(1.0, 0.5 * win_part + 0.5 * margin_part))


__all__ = [
    "COMPOSITE_METRIC_VERSION",
    "hegemon_composite_score",
]
