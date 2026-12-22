"""Statistical rigor utilities for G0/G1+ benchmarks and Elo evaluation.

Provides:
- Non-parametric bootstrap 95% confidence intervals (:func:`bootstrap_ci`)
- Paired bootstrap difference CIs & two-sided p-values (:func:`paired_bootstrap_diff`)
- Wald Sequential Probability Ratio Test (:func:`sprt_test`) for sequential
  "better than" / promotion decisions
- Order-independent Bradley-Terry / Elo fitting with bootstrap 95% intervals
  (:func:`fit_elo`, :func:`bootstrap_elo_ci`)
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_lo: float
    ci_hi: float
    n: int
    n_resamples: int
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedDiffCI:
    diff_mean: float
    ci_lo: float
    ci_hi: float
    p_value: float
    n: int
    significant: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SPRTResult:
    decision: str  # "accept_h1" | "accept_h0" | "continue"
    llr: float
    lower_bound: float
    upper_bound: float
    wins: float
    losses: float
    draws: float
    p0: float
    p1: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples, alpha)
    mean = sum(vals) / n
    if n == 1:
        return BootstrapCI(round(mean, 6), round(mean, 6), round(mean, 6), 1, n_resamples, alpha)

    rng = random.Random(int(seed))
    means: list[float] = []
    for _ in range(max(10, int(n_resamples))):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, min(len(means) - 1, int(math.floor((alpha / 2.0) * len(means)))))
    hi_idx = max(0, min(len(means) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(means))) - 1))
    return BootstrapCI(
        mean=round(mean, 6),
        ci_lo=round(means[lo_idx], 6),
        ci_hi=round(means[hi_idx], 6),
        n=n,
        n_resamples=len(means),
        alpha=float(alpha),
    )


def paired_bootstrap_diff(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedDiffCI:
    """Paired bootstrap CI and sign-flip two-sided p-value for ``mean(arm_a - arm_b)``."""
    a = [float(x) for x in arm_a]
    b = [float(x) for x in arm_b]
    if len(a) != len(b):
        raise ValueError(f"paired arms must have equal length ({len(a)} != {len(b)})")
    n = len(a)
    if n == 0:
        return PairedDiffCI(0.0, 0.0, 0.0, 1.0, 0, False)
    diffs = [x - y for x, y in zip(a, b, strict=False)]
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, seed=seed)

    # Exact-style paired sign-flip permutation p-value (two-sided)
    obs = abs(sum(diffs) / n)
    rng = random.Random(int(seed) + 17)
    ge = 0
    trials = max(200, int(n_resamples))
    for _ in range(trials):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    p_val = (ge + 1.0) / (trials + 1.0)
    sig = bool((ci.ci_lo > 0.0) or (ci.ci_hi < 0.0))
    return PairedDiffCI(
        diff_mean=ci.mean,
        ci_lo=ci.ci_lo,
        ci_hi=ci.ci_hi,
        p_value=round(p_val, 6),
        n=n,
        significant=sig,
    )


def sprt_test(
    wins: float,
    losses: float,
    draws: float = 0.0,
    *,
    p0: float = 0.50,
    p1: float = 0.60,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SPRTResult:
    """Wald Sequential Probability Ratio Test for Bernoulli/score outcomes (draws split 0.5/0.5)."""
    if not (0.0 < p0 < p1 < 1.0):
        raise ValueError("SPRT requires 0 < p0 < p1 < 1")
    eff_w = float(wins) + 0.5 * float(draws)
    eff_l = float(losses) + 0.5 * float(draws)
    llr = eff_w * math.log(p1 / p0) + eff_l * math.log((1.0 - p1) / (1.0 - p0))
    lo = math.log(beta / (1.0 - alpha))
    hi = math.log((1.0 - beta) / alpha)
    if llr >= hi:
        dec = "accept_h1"
    elif llr <= lo:
        dec = "accept_h0"
    else:
        dec = "continue"
    return SPRTResult(
        decision=dec,
        llr=round(llr, 4),
        lower_bound=round(lo, 4),
        upper_bound=round(hi, 4),
        wins=float(wins),
        losses=float(losses),
        draws=float(draws),
        p0=float(p0),
        p1=float(p1),
    )


def fit_elo(
    names: Sequence[str],
    games: Sequence[Mapping[str, Any]],
    *,
    iterations: int = 200,
    anchors: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Order-independent iterative Elo fitting (matching Hegemon's ``compute_elo``)."""
    ratings = {str(n): 1500.0 for n in names}
    if not games:
        return ratings
    lr = 16.0
    for _ in range(iterations):
        deltas = {n: 0.0 for n in ratings}
        counts = {n: 0 for n in ratings}
        for g in games:
            s0 = str(g["seat0"])
            s1 = str(g["seat1"])
            if s0 not in ratings or s1 not in ratings:
                continue
            r0, r1 = ratings[s0], ratings[s1]
            e0 = 1.0 / (1.0 + 10.0 ** ((r1 - r0) / 400.0))
            diff = float(g["outcome_for_0"]) - e0
            deltas[s0] += diff
            deltas[s1] -= diff
            counts[s0] += 1
            counts[s1] += 1
        for n in ratings:
            if counts[n]:
                ratings[n] += lr * deltas[n] / counts[n]
    if anchors:
        present = [n for n in anchors if n in ratings]
        if present:
            shift = sum(float(anchors[n]) - ratings[n] for n in present) / len(present)
            for n in ratings:
                ratings[n] += shift
    return {n: round(v, 1) for n, v in ratings.items()}


def rescore_game_record(game: Mapping[str, Any]) -> dict[str, Any]:
    """Re-score a Hegemon tournament GameResult dict with I-1 decisive-winner fix."""
    g = dict(game)
    winners = g.get("winners")
    if isinstance(winners, list) and len(winners) == 1:
        w = int(winners[0])
        g["outcome_for_0"] = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
    elif isinstance(winners, list) and len(winners) >= 2:
        g["outcome_for_0"] = 0.5
    return g


def bootstrap_elo_ci(
    names: Sequence[str],
    games: Sequence[Mapping[str, Any]],
    *,
    anchors: Mapping[str, float] | None = None,
    n_resamples: int = 400,
    alpha: float = 0.05,
    seed: int = 0,
    iterations: int = 200,
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile bootstrap 95% Elo interval per agent."""
    game_list = list(games)
    point = fit_elo(names, game_list, iterations=iterations, anchors=anchors)
    if not game_list:
        return {n: {"elo": point[n], "ci_lo": point[n], "ci_hi": point[n]} for n in names}

    rng = random.Random(int(seed))
    samples: dict[str, list[float]] = {str(n): [] for n in names}
    n_games = len(game_list)
    for _ in range(max(20, int(n_resamples))):
        boot_games = [game_list[rng.randrange(n_games)] for _ in range(n_games)]
        r = fit_elo(names, boot_games, iterations=iterations, anchors=anchors)
        for n in samples:
            samples[n].append(r[n])

    out: dict[str, dict[str, float]] = {}
    for n, vals in samples.items():
        vals.sort()
        lo_i = max(0, min(len(vals) - 1, int(math.floor((alpha / 2.0) * len(vals)))))
        hi_i = max(0, min(len(vals) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(vals))) - 1))
        out[n] = {
            "elo": point[n],
            "ci_lo": round(vals[lo_i], 1),
            "ci_hi": round(vals[hi_i], 1),
        }
    return out


__all__ = [
    "BootstrapCI",
    "PairedDiffCI",
    "SPRTResult",
    "bootstrap_ci",
    "bootstrap_elo_ci",
    "fit_elo",
    "paired_bootstrap_diff",
    "rescore_game_record",
    "sprt_test",
]
