"""Scalable factored Bayesian inference & algebraic factor-graph BP (WP4, v0.8.0).

Implements :class:`InferenceBackend` in ``O(L)`` space and time over an arbitrary
catalogue of hidden laws (both the 8 Tier-1/Tier-2 laws in :data:`LAW_NAMES` and
the 14 Tier-3 Hidden-Law Lab v1 laws in :data:`TIER3_LAW_NAMES`) without
enumerating ``2^L`` joint truth profiles.

Key properties:
1. **Exact observation channel & burst HMM**: shares the exact noise channel,
   exponential forgetting, multi-cell changepoint separation, and 2-state
   quiet/burst HMM adaptive noise filter of :class:`ExactBayesianBackend`.
2. **Zero-truncated hierarchical witness Bayes factors** for all 14 laws
   (base 8 + ``left_alternative``, ``right_alternative``, ``flexible``,
   ``medial``, ``cancellative``, ``f_anti_homomorphism``), with incremental
   cell-scoped witness caches for millisecond Friston EFE rollouts.
3. **Algebraic factor-graph belief propagation**: enforces pure algebraic
   implications (pairwise and 3-variable hard factors) via damped sum-product
   message passing in log-space — mathematically exact on the Tier-1 tree
   constraints and ``O(L)`` on arbitrary richer law graphs.
4. **Factored Friston Expected Free Energy (Bethe EIG)**: scores candidate
   experiments using summed marginal law information gain + cell information
   gain - cost penalty with unobserved-cell symmetry deduplication.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from ..lab.laws import LAW_NAMES
from ..lab.tier3_worlds import TIER3_LAW_NAMES
from .blanket import ActionScore, ExperimentAction, LawBelief
from .inference import (
    NUM_VALID_PROFILES,
    UNIFORM_JOINT_PRIOR,
    VALID_LAW_PROFILES,
    EFEParams,
    _acc_init,
    _acc_to_lbf,
    _bf_minus,
    _entropy_bits,
    _logsumexp,
    _normalize_probs,
)

_LN2 = math.log(2.0)
_NOISE_GRID_VALUES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.22, 0.30, 0.40)

ALL_SUPPORTED_LAWS: frozenset[str] = frozenset(TIER3_LAW_NAMES)


def _acc_llr(
    s1: float,
    s0: Sequence[float],
    temper: float,
    k_raw: int,
    grid: tuple[float, ...],
) -> float:
    k_eff = max(1.0, float(k_raw) * float(temper))
    return _acc_to_lbf(s1, s0, grid, float(temper), k_eff, math.log(len(grid)))


def _acc_delta(
    s1: float,
    s0: list[float],
    old_bf: float,
    new_bf: float,
    grid: tuple[float, ...],
    p0: float,
) -> tuple[float, list[float]]:
    """Return updated ``(s1, s0)`` after replacing a single witness BF ``old_bf -> new_bf``."""
    if abs(old_bf - new_bf) < 1e-12:
        return s1, s0
    inv_1mp0 = 1.0 / max(1.0 - p0, 1e-12)
    _log = math.log
    out_s0 = list(s0)
    if old_bf != 1.0:
        obp = old_bf if old_bf > 1e-15 else 1e-15
        obn = _bf_minus(obp, p0, inv_1mp0)
        s1 -= _log(obp)
        for g, rho in enumerate(grid):
            v = (1.0 - rho) * obp + rho * obn
            out_s0[g] -= _log(v if v > 1e-15 else 1e-15)
    if new_bf != 1.0:
        nbp = new_bf if new_bf > 1e-15 else 1e-15
        nbn = _bf_minus(nbp, p0, inv_1mp0)
        s1 += _log(nbp)
        for g, rho in enumerate(grid):
            v = (1.0 - rho) * nbp + rho * nbn
            out_s0[g] += _log(v if v > 1e-15 else 1e-15)
    return s1, out_s0


def _bin_entropy_bits(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / _LN2


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(pc / (1.0 - pc))


def _select_medial_quads(n: int, max_quads: int) -> tuple[tuple[int, int, int, int], ...]:
    """Deterministically select non-trivial medial 4-tuples ``(a, b, c, d)`` with ``b != c``."""
    all_quads = [
        (a, b, c, d)
        for a in range(n)
        for b in range(n)
        for c in range(n)
        if b != c
        for d in range(n)
    ]
    if len(all_quads) <= max_quads:
        return tuple(all_quads)
    rng = random.Random(f"medial_quads:{n}:{max_quads}")
    chosen: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for a in range(n):
        for b in range(n):
            c = (b + 1) % n
            d = (a + 1) % n
            q = (a, b, c, d)
            if q not in seen:
                seen.add(q)
                chosen.append(q)
    rem = [q for q in all_quads if q not in seen]
    rng.shuffle(rem)
    need = max(0, max_quads - len(chosen))
    chosen.extend(rem[:need])
    return tuple(chosen)


def _select_assoc_triples(n: int, max_triples: int) -> tuple[tuple[int, int, int], ...]:
    all_t = [(a, b, c) for a in range(n) for b in range(n) for c in range(n)]
    if len(all_t) <= max_triples:
        return tuple(all_t)
    rng = random.Random(f"assoc_triples:{n}:{max_triples}")
    rng.shuffle(all_t)
    return tuple(all_t[:max_triples])


# ---------------------------------------------------------------------------
# Algebraic Factor-Graph Belief Propagation (O(L) damped sum-product)
# ---------------------------------------------------------------------------

def _active_factors(
    law_names: tuple[str, ...], n: int
) -> list[tuple[tuple[int, ...], frozenset[tuple[int, ...]]]]:
    """Build exact algebraic implication factors over indices in *law_names*."""
    idx = {name: i for i, name in enumerate(law_names)}
    factors: list[tuple[tuple[int, ...], frozenset[tuple[int, ...]]]] = []

    def _add_pair(a: str, b: str, forbidden: set[tuple[int, int]]) -> None:
        if a in idx and b in idx:
            factors.append(((idx[a], idx[b]), frozenset(forbidden)))

    def _add_triple(a: str, b: str, c: str, forbidden: set[tuple[int, int, int]]) -> None:
        if a in idx and b in idx and c in idx:
            factors.append(((idx[a], idx[b], idx[c]), frozenset(forbidden)))

    # Tier-1 core algebraic tautologies
    _add_pair("has_inverses", "has_identity", {(1, 0)})
    if n >= 2:
        _add_pair("idempotent", "has_inverses", {(1, 1)})
    _add_pair("f_involution", "f_bijective", {(1, 0)})

    # Tier-3 algebraic tautologies
    _add_pair("associative", "left_alternative", {(1, 0)})
    _add_pair("associative", "right_alternative", {(1, 0)})
    _add_pair("associative", "flexible", {(1, 0)})
    _add_pair("commutative", "flexible", {(1, 0)})
    _add_triple("associative", "has_inverses", "cancellative", {(1, 1, 0)})
    _add_triple("commutative", "f_homomorphism", "f_anti_homomorphism", {(1, 1, 0), (1, 0, 1)})
    _add_triple("commutative", "left_alternative", "right_alternative", {(1, 1, 0), (1, 0, 1)})
    return factors


def run_algebraic_bp(
    raw_logits: Sequence[float],
    factors: Sequence[tuple[tuple[int, ...], frozenset[tuple[int, ...]]]],
    *,
    n_iters: int = 8,
    damping: float = 0.5,
) -> list[float]:
    """Run damped log-space sum-product belief propagation over binary law variables.

    Returns calibrated marginal probabilities ``[P(L_0=1), ..., P(L_{L-1}=1)]``.
    Exact on tree-structured factor graphs (e.g. the 8 Tier-1 laws) and fast ``O(L)``
    on richer algebraic law graphs (14+ laws).
    """
    m = len(raw_logits)
    if not factors:
        return [_sigmoid(x) for x in raw_logits]

    f2v: list[list[float]] = [[0.0] * len(scope) for scope, _ in factors]
    var_adj: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    for fi, (scope, _forb) in enumerate(factors):
        for pos, vi in enumerate(scope):
            var_adj[vi].append((fi, pos))

    clamped = [max(-30.0, min(30.0, float(x))) for x in raw_logits]

    for _it in range(n_iters):
        beliefs = [
            clamped[vi] + sum(f2v[fi][pos] for fi, pos in var_adj[vi])
            for vi in range(m)
        ]
        max_delta = 0.0
        for fi, (scope, forbidden) in enumerate(factors):
            k = len(scope)
            cav = [max(-30.0, min(30.0, beliefs[scope[p]] - f2v[fi][p])) for p in range(k)]
            if k == 2:
                c0, c1 = cav[0], cav[1]
                w = (
                    0.0 if (0, 0) not in forbidden else -math.inf,
                    c1 if (0, 1) not in forbidden else -math.inf,
                    c0 if (1, 0) not in forbidden else -math.inf,
                    (c0 + c1) if (1, 1) not in forbidden else -math.inf,
                )
                m0_0 = _logsumexp((w[0], w[1]))
                m0_1 = (
                    _logsumexp((w[2] - c0, w[3] - c0))
                    if not (math.isinf(w[2]) and math.isinf(w[3]))
                    else -math.inf
                )
                m1_0 = _logsumexp((w[0], w[2]))
                m1_1 = (
                    _logsumexp((w[1] - c1, w[3] - c1))
                    if not (math.isinf(w[1]) and math.isinf(w[3]))
                    else -math.inf
                )
                new_msgs = (
                    max(-24.0, min(24.0, m0_1 - m0_0)),
                    max(-24.0, min(24.0, m1_1 - m1_0)),
                )
            else:
                c0, c1, c2 = cav[0], cav[1], cav[2]
                m_out = [0.0, 0.0, 0.0]
                for target in range(3):
                    s0_vals: list[float] = []
                    s1_vals: list[float] = []
                    for x0 in (0, 1):
                        for x1 in (0, 1):
                            for x2 in (0, 1):
                                if (x0, x1, x2) in forbidden:
                                    continue
                                lw = (
                                    (c0 if (x0 and target != 0) else 0.0)
                                    + (c1 if (x1 and target != 1) else 0.0)
                                    + (c2 if (x2 and target != 2) else 0.0)
                                )
                                if (x0, x1, x2)[target] == 0:
                                    s0_vals.append(lw)
                                else:
                                    s1_vals.append(lw)
                    l0 = _logsumexp(s0_vals) if s0_vals else -30.0
                    l1 = _logsumexp(s1_vals) if s1_vals else -30.0
                    m_out[target] = max(-24.0, min(24.0, l1 - l0))
                new_msgs = (m_out[0], m_out[1], m_out[2])

            for p in range(k):
                old = f2v[fi][p]
                updated = damping * old + (1.0 - damping) * new_msgs[p]
                d = abs(updated - old)
                if d > max_delta:
                    max_delta = d
                f2v[fi][p] = updated
        if max_delta < 1e-4:
            break

    final_logits = [
        clamped[vi] + sum(f2v[fi][pos] for fi, pos in var_adj[vi])
        for vi in range(m)
    ]
    return [_sigmoid(x) for x in final_logits]


def _consistent_map_claims(
    law_names: tuple[str, ...],
    probs: dict[str, float],
    n: int,
) -> dict[str, bool]:
    """Produce MAP boolean claims guaranteed to satisfy every active algebraic implication."""
    claims = {name: probs[name] > 0.5 for name in law_names}

    for _ in range(3):
        changed = False
        if "has_inverses" in claims and "has_identity" in claims:
            if claims["has_inverses"] and not claims["has_identity"]:
                if probs["has_inverses"] > 1.0 - probs["has_identity"]:
                    claims["has_identity"] = True
                else:
                    claims["has_inverses"] = False
                changed = True
        if n >= 2 and "idempotent" in claims and "has_inverses" in claims:
            if claims["idempotent"] and claims["has_inverses"]:
                if probs["idempotent"] >= probs["has_inverses"]:
                    claims["has_inverses"] = False
                else:
                    claims["idempotent"] = False
                changed = True
        if "f_involution" in claims and "f_bijective" in claims:
            if claims["f_involution"] and not claims["f_bijective"]:
                if probs["f_involution"] > 1.0 - probs["f_bijective"]:
                    claims["f_bijective"] = True
                else:
                    claims["f_involution"] = False
                changed = True
        for conseq in ("left_alternative", "right_alternative", "flexible"):
            if "associative" in claims and conseq in claims:
                if claims["associative"] and not claims[conseq]:
                    if probs["associative"] > 1.0 - probs[conseq]:
                        claims[conseq] = True
                    else:
                        claims["associative"] = False
                    changed = True
        if "commutative" in claims and "flexible" in claims:
            if claims["commutative"] and not claims["flexible"]:
                if probs["commutative"] > 1.0 - probs["flexible"]:
                    claims["flexible"] = True
                else:
                    claims["commutative"] = False
                changed = True
        if (
            "associative" in claims
            and "has_inverses" in claims
            and "cancellative" in claims
            and claims["associative"]
            and claims["has_inverses"]
            and not claims["cancellative"]
        ):
            claims["cancellative"] = True
            changed = True
        if (
            "commutative" in claims
            and "f_homomorphism" in claims
            and "f_anti_homomorphism" in claims
            and claims["commutative"]
            and claims["f_homomorphism"] != claims["f_anti_homomorphism"]
        ):
            avg = 0.5 * (probs["f_homomorphism"] + probs["f_anti_homomorphism"])
            claims["f_homomorphism"] = avg > 0.5
            claims["f_anti_homomorphism"] = avg > 0.5
            changed = True
        if (
            "commutative" in claims
            and "left_alternative" in claims
            and "right_alternative" in claims
            and claims["commutative"]
            and claims["left_alternative"] != claims["right_alternative"]
        ):
            avg = 0.5 * (probs["left_alternative"] + probs["right_alternative"])
            claims["left_alternative"] = avg > 0.5
            claims["right_alternative"] = avg > 0.5
            changed = True
        if not changed:
            break
    return claims


# ---------------------------------------------------------------------------
# Scalable FactoredBayesianBackend with Incremental Cell-Scoped Witness Cache
# ---------------------------------------------------------------------------

class FactoredBayesianBackend:
    """Scalable ``O(L)`` factored active-inference backend supporting 8 to 14+ laws.

    Drop-in replacement for :class:`ExactBayesianBackend` implementing
    :class:`InferenceBackend`. Works identically on Tier-1/Tier-2 8-law worlds
    (default ``law_names=LAW_NAMES``) and Tier-3 14-law worlds
    (``law_names=TIER3_LAW_NAMES``).
    """

    def __init__(
        self,
        params: EFEParams | None = None,
        *,
        law_names: Sequence[str] = LAW_NAMES,
        max_medial_quads: int = 240,
    ) -> None:
        unknown = [k for k in law_names if k not in ALL_SUPPORTED_LAWS]
        if unknown:
            raise ValueError(f"unsupported law names for FactoredBayesianBackend: {unknown}")
        self.params = params or EFEParams()
        self.law_names: tuple[str, ...] = tuple(law_names)
        self.max_medial_quads = max(32, int(max_medial_quads))
        self._law_set: frozenset[str] = frozenset(self.law_names)
        self._symbols: list[str] = []
        self._sym_to_idx: dict[str, int] = {}
        self._n: int = 0
        self._noise: float = 0.05
        self._combine_cost: float = 1.0
        self._transform_cost: float = 0.5
        self._prior_logits: list[float] = [0.0] * len(self.law_names)
        self._factors: list[tuple[tuple[int, ...], frozenset[tuple[int, ...]]]] = []
        self._op_counts: list[list[list[float]]] = []
        self._f_counts: list[list[float]] = []
        self._op_obs_total: list[list[int]] = []
        self._f_obs_total: list[int] = []
        self._assoc_triples: tuple[tuple[int, int, int], ...] = ()
        self._medial_quads: tuple[tuple[int, int, int, int], ...] = ()
        # Inverted indices from op cell (i, j) -> witness indices for fast incremental EFE
        self._assoc_by_cell: list[list[tuple[int, ...]]] = []
        self._medial_by_cell: list[list[tuple[int, ...]]] = []
        self._lalt_by_cell: list[list[tuple[int, ...]]] = []
        self._ralt_by_cell: list[list[tuple[int, ...]]] = []
        self._flex_by_cell: list[list[tuple[int, ...]]] = []
        self._comm_idx: dict[tuple[int, int], int] = {}
        self._canc_by_cell: list[list[tuple[int, ...]]] = []
        self._canc_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        self._surprises: list[float] = []
        self._observations_count: int = 0
        self._high_surprise_cells: set[tuple[str, tuple[int, ...]]] = set()
        self._noise_grid: tuple[float, ...] = ()
        self._noise_log_post: list[float] = []
        self._burst_prob: float = 0.0
        self._effective_noise: float = 0.05
        self._cached_belief: LawBelief | None = None

    @property
    def effective_noise(self) -> float:
        return self._effective_noise

    @property
    def burst_probability(self) -> float:
        return self._burst_prob

    def cell_observation_count(self, kind: str, args: tuple[str, ...]) -> int:
        if kind == "combine" and len(args) == 2:
            i = self._sym_to_idx.get(args[0])
            j = self._sym_to_idx.get(args[1])
            if i is not None and j is not None:
                return int(self._op_obs_total[i][j])
        elif kind == "transform" and len(args) == 1:
            i = self._sym_to_idx.get(args[0])
            if i is not None:
                return int(self._f_obs_total[i])
        return 0

    def _build_witness_indices(self) -> None:
        n = self._n
        # Commutative pairs (a < b)
        self._comm_idx = {}
        ci = 0
        for a in range(n):
            for b in range(a + 1, n):
                self._comm_idx[(a, b)] = ci
                self._comm_idx[(b, a)] = ci
                ci += 1

        # Cancellative pairs: row (a,b) vs (a,c) and col (b,a) vs (c,a)
        self._canc_pairs = []
        canc_sets: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n)]
        if "cancellative" in self._law_set:
            for a in range(n):
                for b in range(n):
                    for c in range(b + 1, n):
                        idx_r = len(self._canc_pairs)
                        self._canc_pairs.append(((a, b), (a, c)))
                        canc_sets[a][b].append(idx_r)
                        canc_sets[a][c].append(idx_r)
                        idx_c = len(self._canc_pairs)
                        self._canc_pairs.append(((b, a), (c, a)))
                        canc_sets[b][a].append(idx_c)
                        canc_sets[c][a].append(idx_c)
        self._canc_by_cell = [[tuple(canc_sets[i][j]) for j in range(n)] for i in range(n)]

        # Associative triples indexed by direct inner cells (a, b), (b, c)
        assoc_sets: list[list[set[int]]] = [[set() for _ in range(n)] for _ in range(n)]
        if "associative" in self._law_set:
            for wi, (a, b, c) in enumerate(self._assoc_triples):
                assoc_sets[a][b].add(wi)
                assoc_sets[b][c].add(wi)
        self._assoc_by_cell = [[tuple(sorted(assoc_sets[i][j])) for j in range(n)] for i in range(n)]

        # Medial quads indexed by direct inner cells (a, b), (c, d), (a, c), (b, d)
        med_sets: list[list[set[int]]] = [[set() for _ in range(n)] for _ in range(n)]
        if "medial" in self._law_set:
            for wi, (a, b, c, d) in enumerate(self._medial_quads):
                med_sets[a][b].add(wi)
                med_sets[c][d].add(wi)
                med_sets[a][c].add(wi)
                med_sets[b][d].add(wi)
        self._medial_by_cell = [[tuple(sorted(med_sets[i][j])) for j in range(n)] for i in range(n)]

        # Left/right alternative & flexible pairs (idx = a*n + b)
        la_sets: list[list[set[int]]] = [[set() for _ in range(n)] for _ in range(n)]
        ra_sets: list[list[set[int]]] = [[set() for _ in range(n)] for _ in range(n)]
        fl_sets: list[list[set[int]]] = [[set() for _ in range(n)] for _ in range(n)]
        for a in range(n):
            for b in range(n):
                wi = a * n + b
                if "left_alternative" in self._law_set:
                    la_sets[a][a].add(wi)
                    la_sets[a][b].add(wi)
                if "right_alternative" in self._law_set:
                    ra_sets[a][b].add(wi)
                    ra_sets[b][b].add(wi)
                if "flexible" in self._law_set:
                    fl_sets[a][b].add(wi)
                    fl_sets[b][a].add(wi)
        self._lalt_by_cell = [[tuple(sorted(la_sets[i][j])) for j in range(n)] for i in range(n)]
        self._ralt_by_cell = [[tuple(sorted(ra_sets[i][j])) for j in range(n)] for i in range(n)]
        self._flex_by_cell = [[tuple(sorted(fl_sets[i][j])) for j in range(n)] for i in range(n)]

    def reset(
        self,
        symbols: Sequence[str],
        *,
        noise: float,
        combine_cost: float,
        transform_cost: float,
        prior_joint: tuple[float, ...] | None = None,
    ) -> None:
        self._symbols = list(symbols)
        self._sym_to_idx = {s: i for i, s in enumerate(self._symbols)}
        self._n = len(self._symbols)
        self._noise = max(float(noise), self.params.noise_floor)
        self._combine_cost = float(combine_cost)
        self._transform_cost = float(transform_cost)
        self._factors = _active_factors(self.law_names, self._n)
        self._op_counts = [
            [[0.0] * self._n for _ in range(self._n)] for _ in range(self._n)
        ]
        self._f_counts = [[0.0] * self._n for _ in range(self._n)]
        self._op_obs_total = [[0] * self._n for _ in range(self._n)]
        self._f_obs_total = [0] * self._n
        self._assoc_triples = _select_assoc_triples(self._n, self.params.max_assoc_triples)
        self._medial_quads = (
            _select_medial_quads(self._n, self.max_medial_quads)
            if "medial" in self._law_set
            else ()
        )
        self._build_witness_indices()
        self._surprises = []
        self._observations_count = 0
        self._high_surprise_cells = set()

        max_eps = max(self._noise, float(self.params.adaptive_noise_max))
        grid_pts = sorted({
            round(max(self.params.noise_floor, min(max_eps, g)), 5)
            for g in (*_NOISE_GRID_VALUES, self._noise)
        })
        self._noise_grid = tuple(grid_pts)
        strength = max(0.5, float(self.params.adaptive_noise_prior_strength))
        raw_lp = [-strength * abs(g - self._noise) * 8.0 for g in self._noise_grid]
        z = _logsumexp(raw_lp)
        self._noise_log_post = [v - z for v in raw_lp]
        self._burst_prob = 0.05
        self._effective_noise = self._noise

        self._prior_logits = [0.0] * len(self.law_names)
        if prior_joint is not None:
            self.set_prior(prior_joint)
        self._cached_belief = None

    def set_prior(self, prior_joint: tuple[float, ...]) -> None:
        if len(prior_joint) == NUM_VALID_PROFILES:
            norm = _normalize_probs(prior_joint)
            marg = [0.0] * len(LAW_NAMES)
            for p_idx, p_val in enumerate(norm):
                prof = VALID_LAW_PROFILES[p_idx]
                for k, holds in enumerate(prof):
                    if holds:
                        marg[k] += p_val
            marg_map = {LAW_NAMES[k]: marg[k] for k in range(len(LAW_NAMES))}
            self._prior_logits = [
                _logit(marg_map[name]) if name in marg_map else 0.0
                for name in self.law_names
            ]
        elif len(prior_joint) == len(self.law_names):
            self._prior_logits = [_logit(float(p)) for p in prior_joint]
        else:
            raise ValueError(
                f"prior_joint length {len(prior_joint)} must be {NUM_VALID_PROFILES} "
                f"or {len(self.law_names)}"
            )
        self._cached_belief = None

    def _channel_params(self, eps: float | None = None) -> tuple[float, float, float]:
        e = self._effective_noise if eps is None else eps
        n = self._n
        p_same = (1.0 - e) + e / n
        p_diff = max(e / n, 1e-12)
        return p_same, p_diff, math.log(p_same / p_diff)

    def _cell_posterior(self, counts: Sequence[float], log_ratio: float | None = None) -> list[float]:
        lr = self._channel_params()[2] if log_ratio is None else log_ratio
        n = self._n
        if not any(counts):
            u = 1.0 / n
            return [u] * n
        m = max(counts)
        ws = [math.exp((c - m) * lr) for c in counts]
        s = sum(ws)
        inv = 1.0 / s
        return [w * inv for w in ws]

    def _predictive_dist(self, counts: Sequence[float]) -> list[float]:
        p_same, p_diff, lr = self._channel_params()
        post = self._cell_posterior(counts, lr)
        diff = p_same - p_diff
        return [p_diff + diff * p for p in post]

    def _update_adaptive_noise(self, prev_counts: Sequence[float], y_idx: int) -> None:
        if not self.params.adaptive_noise:
            self._effective_noise = self._noise
            return
        total_prev = sum(prev_counts)
        if total_prev < 0.9:
            return
        n = self._n
        best_val = max(prev_counts)
        if best_val < 0.9:
            return
        top_idxs = [k for k, c in enumerate(prev_counts) if c >= best_val - 1e-9]
        matched_mode = y_idx in top_idxs
        p_stay_q, p_q_to_b = 0.92, 0.08
        p_b_to_q, p_stay_b = 0.28, 0.72
        bp = self._burst_prob
        pred_b = (1.0 - bp) * p_q_to_b + bp * p_stay_b
        pred_q = 1.0 - pred_b
        eps_q = self._noise
        eps_b = max(0.32, min(float(self.params.adaptive_noise_max), 0.40))
        pq_match = (1.0 - eps_q) + eps_q / n
        pb_match = (1.0 - eps_b) + eps_b / n
        like_q = pq_match if matched_mode else (1.0 - pq_match)
        like_b = pb_match if matched_mode else (1.0 - pb_match)
        num_b = pred_b * like_b
        den = num_b + pred_q * like_q
        self._burst_prob = (num_b / den) if den > 1e-15 else pred_b

        for gi, g_eps in enumerate(self._noise_grid):
            p_m = (1.0 - g_eps) + g_eps / n
            lk = p_m if matched_mode else max(1e-9, 1.0 - p_m)
            self._noise_log_post[gi] += math.log(lk)
        z = _logsumexp(self._noise_log_post)
        self._noise_log_post = [v - z for v in self._noise_log_post]
        grid_mean = sum(g * math.exp(lp) for g, lp in zip(self._noise_grid, self._noise_log_post))
        burst_eff = (1.0 - self._burst_prob) * self._noise + self._burst_prob * eps_b
        self._effective_noise = max(
            self._noise,
            min(float(self.params.adaptive_noise_max), max(grid_mean, burst_eff)),
        )

    def _reset_noise_filter(self) -> None:
        strength = max(0.5, float(self.params.adaptive_noise_prior_strength))
        raw_lp = [-strength * abs(g - self._noise) * 8.0 for g in self._noise_grid]
        z = _logsumexp(raw_lp)
        self._noise_log_post = [v - z for v in raw_lp]
        self._burst_prob = 0.05
        self._effective_noise = self._noise

    def _decay_all_counts(self, factor: float) -> None:
        if factor >= 1.0 - 1e-12:
            return
        n = self._n
        for i in range(n):
            row_f = self._f_counts[i]
            for k in range(n):
                row_f[k] *= factor
            if factor <= 0.25:
                self._f_obs_total[i] = 0
            for j in range(n):
                row_op = self._op_counts[i][j]
                for k in range(n):
                    row_op[k] *= factor
                if factor <= 0.25:
                    self._op_obs_total[i][j] = 0

    def observe(self, action: ExperimentAction, result: str) -> float:
        y_idx = self._sym_to_idx[result]
        if action.kind == "combine":
            i, j = self._sym_to_idx[action.args[0]], self._sym_to_idx[action.args[1]]
            cell_key: tuple[str, tuple[int, ...]] = ("combine", (i, j))
            counts = self._op_counts[i][j]
        else:
            i = self._sym_to_idx[action.args[0]]
            j = -1
            cell_key = ("transform", (i,))
            counts = self._f_counts[i]

        prev_counts = list(counts)
        prev_tot = sum(prev_counts)
        pred = self._predictive_dist(prev_counts)
        surprise = -math.log(max(pred[y_idx], 1e-12))
        disagreed = (
            prev_tot >= 0.8
            and prev_counts[y_idx] < max(prev_counts) - 1e-9
        )

        # Multi-cell changepoint detection (separates law shifts from single-cell noise)
        gamma = float(self.params.forgetting_factor)
        triggered_shift = False
        if gamma < 1.0 and prev_tot >= 0.8:
            surp_thresh = 2.2 if self.params.adaptive_noise else 3.0
            if disagreed and surprise > surp_thresh:
                self._high_surprise_cells.add(cell_key)
                if len(self._high_surprise_cells) >= max(1, int(self.params.changepoint_min_distinct_cells)):
                    self._decay_all_counts(min(gamma ** 4, 0.08))
                    self._high_surprise_cells.clear()
                    if self.params.adaptive_noise:
                        self._reset_noise_filter()
                    triggered_shift = True
            elif not disagreed:
                self._high_surprise_cells.discard(cell_key)

        if not triggered_shift:
            self._update_adaptive_noise(prev_counts, y_idx)
            # Local per-cell forgetting on re-queried cell (never wipes untouched cells)
            if gamma < 1.0 and prev_tot > 0.0:
                for k in range(self._n):
                    counts[k] *= gamma

        if action.kind == "combine":
            self._op_counts[i][j][y_idx] += 1.0
            self._op_obs_total[i][j] += 1
        else:
            self._f_counts[i][y_idx] += 1.0
            self._f_obs_total[i] += 1

        self._surprises.append(surprise)
        self._observations_count += 1
        self._cached_belief = None
        return surprise

    # ----- Exact single-witness evaluators (shared by belief & incremental EFE) -----

    def _eval_assoc_bf(self, p_op: list[list[list[float]]], a: int, b: int, c: int) -> float:
        n = self._n
        pab = p_op[a][b]
        pbc = p_op[b][c]
        row_a = p_op[a]
        match = 0.0
        for k in range(n):
            dl = 0.0
            dr = 0.0
            for u in range(n):
                dl += pab[u] * p_op[u][c][k]
                dr += pbc[u] * row_a[u][k]
            match += dl * dr
        return n * match

    def _eval_lalt_bf(self, p_op: list[list[list[float]]], a: int, b: int) -> float:
        n = self._n
        paa = p_op[a][a]
        pab = p_op[a][b]
        row_a = p_op[a]
        match = 0.0
        for k in range(n):
            dl = 0.0
            dr = 0.0
            for u in range(n):
                dl += paa[u] * p_op[u][b][k]
                dr += pab[u] * row_a[u][k]
            match += dl * dr
        return n * match

    def _eval_ralt_bf(self, p_op: list[list[list[float]]], a: int, b: int) -> float:
        n = self._n
        pab = p_op[a][b]
        pbb = p_op[b][b]
        row_a = p_op[a]
        match = 0.0
        for k in range(n):
            dl = 0.0
            dr = 0.0
            for u in range(n):
                dl += pab[u] * p_op[u][b][k]
                dr += pbb[u] * row_a[u][k]
            match += dl * dr
        return n * match

    def _eval_flex_bf(self, p_op: list[list[list[float]]], a: int, b: int) -> float:
        n = self._n
        pab = p_op[a][b]
        pba = p_op[b][a]
        row_a = p_op[a]
        match = 0.0
        for k in range(n):
            dl = 0.0
            dr = 0.0
            for u in range(n):
                dl += pab[u] * p_op[u][a][k]
                dr += pba[u] * row_a[u][k]
            match += dl * dr
        return n * match

    def _eval_medial_bf(
        self,
        p_op: list[list[list[float]]],
        a: int,
        b: int,
        c: int,
        d: int,
        obs_op: list[list[int]],
    ) -> float:
        # Exact skip: if none of the 4 inner cells are observed, inner posteriors are uniform
        if (
            obs_op[a][b] == 0
            and obs_op[c][d] == 0
            and obs_op[a][c] == 0
            and obs_op[b][d] == 0
        ):
            return 1.0
        n = self._n
        pab = p_op[a][b]
        pcd = p_op[c][d]
        pac = p_op[a][c]
        pbd = p_op[b][d]
        # Build dl[k] and dr[k] once over active (u, v) pairs
        dl = [0.0] * n
        dr = [0.0] * n
        for u in range(n):
            row_u = p_op[u]
            pab_u = pab[u]
            pac_u = pac[u]
            for v in range(n):
                wl = pab_u * pcd[v]
                wr = pac_u * pbd[v]
                if wl > 1e-12 or wr > 1e-12:
                    cell = row_u[v]
                    for k in range(n):
                        ck = cell[k]
                        dl[k] += wl * ck
                        dr[k] += wr * ck
        match = 0.0
        for k in range(n):
            match += dl[k] * dr[k]
        return n * match

    def _eval_fhomo_bf(
        self, p_op: list[list[list[float]]], p_f: list[list[float]], a: int, b: int
    ) -> float:
        n = self._n
        pfa = p_f[a]
        pfb = p_f[b]
        pab = p_op[a][b]
        dl = [0.0] * n
        dr = [0.0] * n
        for u in range(n):
            pab_u = pab[u]
            fu = p_f[u]
            for k in range(n):
                dl[k] += pab_u * fu[k]
            pfa_u = pfa[u]
            if pfa_u > 1e-12:
                row_u = p_op[u]
                for v in range(n):
                    w = pfa_u * pfb[v]
                    if w > 1e-12:
                        cell = row_u[v]
                        for k in range(n):
                            dr[k] += w * cell[k]
        match = 0.0
        for k in range(n):
            match += dl[k] * dr[k]
        return n * match

    def _eval_fanti_bf(
        self, p_op: list[list[list[float]]], p_f: list[list[float]], a: int, b: int
    ) -> float:
        n = self._n
        pfa = p_f[a]
        pfb = p_f[b]
        pab = p_op[a][b]
        dl = [0.0] * n
        dr = [0.0] * n
        for u in range(n):
            pab_u = pab[u]
            fu = p_f[u]
            for k in range(n):
                dl[k] += pab_u * fu[k]
            pfb_u = pfb[u]
            if pfb_u > 1e-12:
                row_u = p_op[u]
                for v in range(n):
                    w = pfb_u * pfa[v]
                    if w > 1e-12:
                        cell = row_u[v]
                        for k in range(n):
                            dr[k] += w * cell[k]
        match = 0.0
        for k in range(n):
            match += dl[k] * dr[k]
        return n * match

    def _all_posteriors(self) -> tuple[list[list[list[float]]], list[list[float]]]:
        lr = self._channel_params()[2]
        n = self._n
        p_op = [[self._cell_posterior(self._op_counts[i][j], lr) for j in range(n)] for i in range(n)]
        p_f = [self._cell_posterior(self._f_counts[i], lr) for i in range(n)]
        return p_op, p_f

    def _compute_full_state(
        self,
        p_op: list[list[list[float]]],
        p_f: list[list[float]],
    ) -> tuple[dict[str, float], list[float], dict[str, tuple[list[float], float, list[float], float, float]]]:
        """Compute exact LLRs, identity probs, and witness caches ``(bfs, s1, s0, p0, temper)``."""
        n = self._n
        grid = self.params.violation_grid
        p0 = 1.0 / n
        llrs: dict[str, float] = {}
        caches: dict[str, tuple[list[float], float, list[float], float, float]] = {}

        def _dot(u: Sequence[float], v: Sequence[float]) -> float:
            s = 0.0
            for a, b in zip(u, v):
                s += a * b
            return s

        if "commutative" in self._law_set:
            bfs = [n * _dot(p_op[a][b], p_op[b][a]) for a in range(n) for b in range(a + 1, n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            llrs["commutative"] = _acc_llr(s1, s0, 1.0, len(bfs), grid)
            caches["commutative"] = (bfs, s1, s0, p0, 1.0)

        if "idempotent" in self._law_set:
            bfs = [n * p_op[a][a][a] for a in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            llrs["idempotent"] = _acc_llr(s1, s0, 1.0, len(bfs), grid)
            caches["idempotent"] = (bfs, s1, s0, p0, 1.0)

        if "associative" in self._law_set:
            bfs = [self._eval_assoc_bf(p_op, a, b, c) for a, b, c in self._assoc_triples]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.08 * n)
            llrs["associative"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["associative"] = (bfs, s1, s0, p0, alpha)

        id_probs = [1.0 / n] * n
        if "has_identity" in self._law_set or "has_inverses" in self._law_set:
            id_llrs_e, inv_llrs_e = self._compute_id_inv_llrs(p_op)
            z_e = _logsumexp(id_llrs_e)
            id_probs = [math.exp(v - z_e) for v in id_llrs_e]
            if "has_identity" in self._law_set:
                llrs["has_identity"] = z_e - math.log(n)
            if "has_inverses" in self._law_set:
                joint_inv = [id_llrs_e[e] + inv_llrs_e[e] for e in range(n)]
                llrs["has_inverses"] = _logsumexp(joint_inv) - z_e
            caches["_id_inv"] = (id_llrs_e, 0.0, inv_llrs_e, p0, 1.0)

        if "f_involution" in self._law_set:
            bfs = [
                n * sum(p_f[a][u] * p_f[u][a] for u in range(n))
                for a in range(n)
            ]
            s1, s0 = _acc_init(bfs, grid, p0)
            llrs["f_involution"] = _acc_llr(s1, s0, 1.0, len(bfs), grid)
            caches["f_involution"] = (bfs, s1, s0, p0, 1.0)

        if "f_homomorphism" in self._law_set:
            bfs = [self._eval_fhomo_bf(p_op, p_f, a, b) for a in range(n) for b in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.10 * n)
            llrs["f_homomorphism"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["f_homomorphism"] = (bfs, s1, s0, p0, alpha)

        if "f_bijective" in self._law_set:
            p0_bij = (n - 1.0) / n
            bfs = [
                (1.0 - _dot(p_f[a], p_f[b])) / p0_bij
                for a in range(n)
                for b in range(a + 1, n)
            ]
            s1, s0 = _acc_init(bfs, grid, p0_bij)
            llrs["f_bijective"] = _acc_llr(s1, s0, 1.0, len(bfs), grid)
            caches["f_bijective"] = (bfs, s1, s0, p0_bij, 1.0)

        if "left_alternative" in self._law_set:
            bfs = [self._eval_lalt_bf(p_op, a, b) for a in range(n) for b in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.12 * n)
            llrs["left_alternative"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["left_alternative"] = (bfs, s1, s0, p0, alpha)

        if "right_alternative" in self._law_set:
            bfs = [self._eval_ralt_bf(p_op, a, b) for a in range(n) for b in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.12 * n)
            llrs["right_alternative"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["right_alternative"] = (bfs, s1, s0, p0, alpha)

        if "flexible" in self._law_set:
            bfs = [self._eval_flex_bf(p_op, a, b) for a in range(n) for b in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.12 * n)
            llrs["flexible"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["flexible"] = (bfs, s1, s0, p0, alpha)

        if "medial" in self._law_set:
            obs_op = self._op_obs_total
            bfs = [self._eval_medial_bf(p_op, a, b, c, d, obs_op) for a, b, c, d in self._medial_quads]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.20 * n)
            llrs["medial"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["medial"] = (bfs, s1, s0, p0, alpha)

        if "cancellative" in self._law_set:
            p0_c = (n - 1.0) / n
            bfs = [
                (1.0 - _dot(p_op[p1[0]][p1[1]], p_op[p2[0]][p2[1]])) / p0_c
                for p1, p2 in self._canc_pairs
            ]
            s1, s0 = _acc_init(bfs, grid, p0_c)
            alpha = 1.0 / (1.0 + 0.15 * n)
            llrs["cancellative"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["cancellative"] = (bfs, s1, s0, p0_c, alpha)

        if "f_anti_homomorphism" in self._law_set:
            bfs = [self._eval_fanti_bf(p_op, p_f, a, b) for a in range(n) for b in range(n)]
            s1, s0 = _acc_init(bfs, grid, p0)
            alpha = 1.0 / (1.0 + 0.10 * n)
            llrs["f_anti_homomorphism"] = _acc_llr(s1, s0, alpha, len(bfs), grid)
            caches["f_anti_homomorphism"] = (bfs, s1, s0, p0, alpha)

        return llrs, id_probs, caches

    def _compute_id_inv_llrs(self, p_op: list[list[list[float]]]) -> tuple[list[float], list[float]]:
        n = self._n
        grid = self.params.violation_grid
        p0 = 1.0 / n
        need_inv = "has_inverses" in self._law_set
        p0_pair = 1.0 / (n * n)
        p0_inv = 1.0 - (1.0 - p0_pair) ** n
        id_llrs_e: list[float] = []
        inv_llrs_e: list[float] = []
        for e in range(n):
            bfs_id = []
            for a in range(n):
                bfs_id.append(n * p_op[e][a][a])
                if a != e:
                    bfs_id.append(n * p_op[a][e][a])
            s1, s0 = _acc_init(bfs_id, grid, p0)
            id_llrs_e.append(_acc_llr(s1, s0, 1.0, len(bfs_id), grid))
            if need_inv:
                bfs_inv = []
                for a in range(n):
                    no_inv = 1.0
                    for b in range(n):
                        p_ab = p_op[a][b][e]
                        p_ba = p_op[b][a][e]
                        p_both = p_ab if a == b else (p_ab * p_ba)
                        no_inv *= max(0.0, 1.0 - p_both)
                    bfs_inv.append((1.0 - no_inv) / max(p0_inv, 1e-12))
                s1_i, s0_i = _acc_init(bfs_inv, grid, p0_inv)
                inv_llrs_e.append(_acc_llr(s1_i, s0_i, 1.0, len(bfs_inv), grid))
            else:
                inv_llrs_e.append(0.0)
        return id_llrs_e, inv_llrs_e

    def _incremental_op_llrs(
        self,
        i: int,
        j: int,
        p_op: list[list[list[float]]],
        p_f: list[list[float]],
        base_llrs: dict[str, float],
        caches: dict[str, tuple[list[float], float, list[float], float, float]],
    ) -> dict[str, float]:
        """Update only witnesses touched by op[i][j] in O(|touched|) for fast EFE rollouts."""
        n = self._n
        grid = self.params.violation_grid
        out = dict(base_llrs)

        def _dot(u: Sequence[float], v: Sequence[float]) -> float:
            s = 0.0
            for a, b in zip(u, v):
                s += a * b
            return s

        if "commutative" in caches and i != j:
            bfs, s1, s0, p0, alpha = caches["commutative"]
            wi = self._comm_idx[(i, j)]
            new_bf = n * _dot(p_op[i][j], p_op[j][i])
            s1_n, s0_n = _acc_delta(s1, s0, bfs[wi], new_bf, grid, p0)
            out["commutative"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "idempotent" in caches and i == j:
            bfs, s1, s0, p0, alpha = caches["idempotent"]
            new_bf = n * p_op[i][i][i]
            s1_n, s0_n = _acc_delta(s1, s0, bfs[i], new_bf, grid, p0)
            out["idempotent"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "cancellative" in caches:
            bfs, s1, s0, p0, alpha = caches["cancellative"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._canc_by_cell[i][j]:
                p1, p2 = self._canc_pairs[wi]
                new_bf = (1.0 - _dot(p_op[p1[0]][p1[1]], p_op[p2[0]][p2[1]])) / p0
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["cancellative"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "_id_inv" in caches:
            base_id_e, _, base_inv_e, _, _ = caches["_id_inv"]
            id_llrs_e = list(base_id_e)
            inv_llrs_e = list(base_inv_e)
            p0_id = 1.0 / n
            touched_e = {i, j}
            for e in touched_e:
                bfs_id = []
                for a in range(n):
                    bfs_id.append(n * p_op[e][a][a])
                    if a != e:
                        bfs_id.append(n * p_op[a][e][a])
                s1_e, s0_e = _acc_init(bfs_id, grid, p0_id)
                id_llrs_e[e] = _acc_llr(s1_e, s0_e, 1.0, len(bfs_id), grid)
            if "has_inverses" in self._law_set:
                # Recompute inverse LLR only for top-2 candidate identities (exact for peaked e)
                p0_pair = 1.0 / (n * n)
                p0_inv = 1.0 - (1.0 - p0_pair) ** n
                top_e = sorted(range(n), key=lambda x: id_llrs_e[x], reverse=True)[:2]
                for e in top_e:
                    bfs_inv = []
                    for a in range(n):
                        no_inv = 1.0
                        for b in range(n):
                            p_ab = p_op[a][b][e]
                            p_ba = p_op[b][a][e]
                            p_both = p_ab if a == b else (p_ab * p_ba)
                            no_inv *= max(0.0, 1.0 - p_both)
                        bfs_inv.append((1.0 - no_inv) / max(p0_inv, 1e-12))
                    s1_i, s0_i = _acc_init(bfs_inv, grid, p0_inv)
                    inv_llrs_e[e] = _acc_llr(s1_i, s0_i, 1.0, len(bfs_inv), grid)
            z_e = _logsumexp(id_llrs_e)
            if "has_identity" in self._law_set:
                out["has_identity"] = z_e - math.log(n)
            if "has_inverses" in self._law_set:
                out["has_inverses"] = _logsumexp([id_llrs_e[e] + inv_llrs_e[e] for e in range(n)]) - z_e

        obs_op = self._op_obs_total
        if "associative" in caches:
            bfs, s1, s0, p0, alpha = caches["associative"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._assoc_by_cell[i][j]:
                a, b, c = self._assoc_triples[wi]
                # Only update when the companion inner cell is also observed (otherwise match ~ 1/n)
                if obs_op[a][b] == 0 or obs_op[b][c] == 0:
                    continue
                new_bf = self._eval_assoc_bf(p_op, a, b, c)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["associative"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "left_alternative" in caches:
            bfs, s1, s0, p0, alpha = caches["left_alternative"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._lalt_by_cell[i][j]:
                a, b = divmod(wi, n)
                if obs_op[a][a] == 0 or obs_op[a][b] == 0:
                    continue
                new_bf = self._eval_lalt_bf(p_op, a, b)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["left_alternative"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "right_alternative" in caches:
            bfs, s1, s0, p0, alpha = caches["right_alternative"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._ralt_by_cell[i][j]:
                a, b = divmod(wi, n)
                if obs_op[a][b] == 0 or obs_op[b][b] == 0:
                    continue
                new_bf = self._eval_ralt_bf(p_op, a, b)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["right_alternative"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "flexible" in caches:
            bfs, s1, s0, p0, alpha = caches["flexible"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._flex_by_cell[i][j]:
                a, b = divmod(wi, n)
                if obs_op[a][b] == 0 or obs_op[b][a] == 0:
                    continue
                new_bf = self._eval_flex_bf(p_op, a, b)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["flexible"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "medial" in caches:
            bfs, s1, s0, p0, alpha = caches["medial"]
            s1_n, s0_n = s1, list(s0)
            for wi in self._medial_by_cell[i][j]:
                a, b, c, d = self._medial_quads[wi]
                # Require at least 2 of the 4 inner cells observed for non-trivial medial EIG
                n_inner_obs = (
                    (obs_op[a][b] > 0)
                    + (obs_op[c][d] > 0)
                    + (obs_op[a][c] > 0)
                    + (obs_op[b][d] > 0)
                )
                if n_inner_obs < 2:
                    continue
                new_bf = self._eval_medial_bf(p_op, a, b, c, d, obs_op)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["medial"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "f_homomorphism" in caches:
            bfs, s1, s0, p0, alpha = caches["f_homomorphism"]
            wi = i * n + j
            new_bf = self._eval_fhomo_bf(p_op, p_f, i, j)
            s1_n, s0_n = _acc_delta(s1, s0, bfs[wi], new_bf, grid, p0)
            out["f_homomorphism"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "f_anti_homomorphism" in caches:
            bfs, s1, s0, p0, alpha = caches["f_anti_homomorphism"]
            wi = i * n + j
            new_bf = self._eval_fanti_bf(p_op, p_f, i, j)
            s1_n, s0_n = _acc_delta(s1, s0, bfs[wi], new_bf, grid, p0)
            out["f_anti_homomorphism"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        return out

    def _incremental_f_llrs(
        self,
        i: int,
        p_op: list[list[list[float]]],
        p_f: list[list[float]],
        base_llrs: dict[str, float],
        caches: dict[str, tuple[list[float], float, list[float], float, float]],
    ) -> dict[str, float]:
        n = self._n
        grid = self.params.violation_grid
        out = dict(base_llrs)

        if "f_involution" in caches:
            bfs, _s1, _s0, p0, alpha = caches["f_involution"]
            new_bfs = [n * sum(p_f[a][u] * p_f[u][a] for u in range(n)) for a in range(n)]
            s1_n, s0_n = _acc_init(new_bfs, grid, p0)
            out["f_involution"] = _acc_llr(s1_n, s0_n, alpha, len(new_bfs), grid)

        if "f_bijective" in caches:
            bfs, s1, s0, p0, alpha = caches["f_bijective"]
            s1_n, s0_n = s1, list(s0)
            for other in range(n):
                if other == i:
                    continue
                a, b = (i, other) if i < other else (other, i)
                wi = self._comm_idx[(a, b)]
                dot_val = sum(p_f[a][k] * p_f[b][k] for k in range(n))
                new_bf = (1.0 - dot_val) / p0
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["f_bijective"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "f_homomorphism" in caches:
            bfs, s1, s0, p0, alpha = caches["f_homomorphism"]
            s1_n, s0_n = s1, list(s0)
            touched = {i * n + b for b in range(n)} | {a * n + i for a in range(n)}
            for wi in touched:
                a, b = divmod(wi, n)
                new_bf = self._eval_fhomo_bf(p_op, p_f, a, b)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["f_homomorphism"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        if "f_anti_homomorphism" in caches:
            bfs, s1, s0, p0, alpha = caches["f_anti_homomorphism"]
            s1_n, s0_n = s1, list(s0)
            touched = {i * n + b for b in range(n)} | {a * n + i for a in range(n)}
            for wi in touched:
                a, b = divmod(wi, n)
                new_bf = self._eval_fanti_bf(p_op, p_f, a, b)
                s1_n, s0_n = _acc_delta(s1_n, s0_n, bfs[wi], new_bf, grid, p0)
            out["f_anti_homomorphism"] = _acc_llr(s1_n, s0_n, alpha, len(bfs), grid)

        return out

    def _project_tier1_joint(self, law_probs: dict[str, float]) -> tuple[float, ...]:
        if not all(k in law_probs for k in LAW_NAMES):
            return UNIFORM_JOINT_PRIOR
        ps = [min(max(law_probs[k], 1e-9), 1.0 - 1e-9) for k in LAW_NAMES]
        l1 = [math.log(p) for p in ps]
        l0 = [math.log(1.0 - p) for p in ps]
        log_w = [
            sum(l1[k] if holds else l0[k] for k, holds in enumerate(prof))
            for prof in VALID_LAW_PROFILES
        ]
        z = _logsumexp(log_w)
        return tuple(math.exp(w - z) for w in log_w)

    def belief(self) -> LawBelief:
        if self._cached_belief is not None:
            return self._cached_belief
        p_op, p_f = self._all_posteriors()
        llrs, id_probs_list, _ = self._compute_full_state(p_op, p_f)
        raw_logits = [
            self._prior_logits[k] + llrs.get(name, 0.0)
            for k, name in enumerate(self.law_names)
        ]
        margs = run_algebraic_bp(raw_logits, self._factors)
        law_probs = {name: margs[k] for k, name in enumerate(self.law_names)}
        entropy_bits = sum(_bin_entropy_bits(p) for p in margs)
        map_claims = _consistent_map_claims(self.law_names, law_probs, self._n)
        id_probs = {self._symbols[e]: id_probs_list[e] for e in range(self._n)}
        joint_probs = self._project_tier1_joint(law_probs)
        self._cached_belief = LawBelief(
            law_probs=law_probs,
            joint_probs=joint_probs,
            entropy_bits=entropy_bits,
            map_claims=map_claims,
            identity_probs=id_probs,
        )
        return self._cached_belief

    def score_actions(self, remaining_budget: float) -> list[ActionScore]:
        n = self._n
        p_op, p_f = self._all_posteriors()
        base_llrs, _, caches = self._compute_full_state(p_op, p_f)
        base_logits = [
            self._prior_logits[k] + base_llrs.get(name, 0.0)
            for k, name in enumerate(self.law_names)
        ]
        base_margs = run_algebraic_bp(base_logits, self._factors)
        h_before = sum(_bin_entropy_bits(p) for p in base_margs)

        p_same, p_diff, lr = self._channel_params()
        diff = p_same - p_diff
        beta_law = float(self.params.beta_law)
        beta_cell = float(self.params.beta_cell)
        lam_cost = float(self.params.lambda_cost)

        scores: list[ActionScore] = []
        unobs_diag_cache: tuple[float, float] | None = None
        unobs_off_cache: tuple[float, float] | None = None
        unobs_f_cache: tuple[float, float] | None = None

        if remaining_budget + 1e-9 >= self._combine_cost:
            for i in range(n):
                for j in range(n):
                    act = ExperimentAction("combine", (self._symbols[i], self._symbols[j]), self._combine_cost)
                    cell_unobs = (
                        self._op_obs_total[i][j] == 0
                        and self._op_obs_total[j][i] == 0
                        and self._f_obs_total[i] == 0
                        and self._f_obs_total[j] == 0
                        and all(self._op_obs_total[i][x] == 0 and self._op_obs_total[x][j] == 0 for x in range(n))
                    )
                    if cell_unobs and i == j and unobs_diag_cache is not None:
                        law_eig, cell_eig = unobs_diag_cache
                    elif cell_unobs and i != j and unobs_off_cache is not None:
                        law_eig, cell_eig = unobs_off_cache
                    else:
                        counts = self._op_counts[i][j]
                        orig_post = p_op[i][j]
                        h_cell_before = _entropy_bits(orig_post)
                        pred = [p_diff + diff * p for p in orig_post]
                        exp_h_law = 0.0
                        exp_h_cell = 0.0
                        self._op_obs_total[i][j] += 1
                        try:
                            for y in range(n):
                                py = pred[y]
                                if py < 1e-9:
                                    continue
                                hyp_counts = list(counts)
                                hyp_counts[y] += 1.0
                                hyp_post = self._cell_posterior(hyp_counts, lr)
                                p_op[i][j] = hyp_post
                                exp_h_cell += py * _entropy_bits(hyp_post)
                                upd_llrs = self._incremental_op_llrs(i, j, p_op, p_f, base_llrs, caches)
                                hyp_logits = [
                                    self._prior_logits[k] + upd_llrs.get(name, 0.0)
                                    for k, name in enumerate(self.law_names)
                                ]
                                hyp_margs = run_algebraic_bp(hyp_logits, self._factors, n_iters=4)
                                exp_h_law += py * sum(_bin_entropy_bits(p) for p in hyp_margs)
                        finally:
                            p_op[i][j] = orig_post
                            self._op_obs_total[i][j] -= 1
                        law_eig = max(0.0, h_before - exp_h_law)
                        cell_eig = max(0.0, h_cell_before - exp_h_cell)
                        if cell_unobs:
                            if i == j:
                                unobs_diag_cache = (law_eig, cell_eig)
                            else:
                                unobs_off_cache = (law_eig, cell_eig)
                    efe = -(beta_law * law_eig + beta_cell * cell_eig) + lam_cost * self._combine_cost
                    scores.append(ActionScore(act, efe, law_eig, cell_eig, self._combine_cost))

        if remaining_budget + 1e-9 >= self._transform_cost:
            for i in range(n):
                act = ExperimentAction("transform", (self._symbols[i],), self._transform_cost)
                cell_unobs = (
                    self._f_obs_total[i] == 0
                    and all(self._op_obs_total[i][x] == 0 and self._op_obs_total[x][i] == 0 for x in range(n))
                )
                if cell_unobs and unobs_f_cache is not None:
                    law_eig, cell_eig = unobs_f_cache
                else:
                    counts = self._f_counts[i]
                    orig_post = p_f[i]
                    h_cell_before = _entropy_bits(orig_post)
                    pred = [p_diff + diff * p for p in orig_post]
                    exp_h_law = 0.0
                    exp_h_cell = 0.0
                    try:
                        for y in range(n):
                            py = pred[y]
                            if py < 1e-9:
                                continue
                            hyp_counts = list(counts)
                            hyp_counts[y] += 1.0
                            hyp_post = self._cell_posterior(hyp_counts, lr)
                            p_f[i] = hyp_post
                            exp_h_cell += py * _entropy_bits(hyp_post)
                            upd_llrs = self._incremental_f_llrs(i, p_op, p_f, base_llrs, caches)
                            hyp_logits = [
                                self._prior_logits[k] + upd_llrs.get(name, 0.0)
                                for k, name in enumerate(self.law_names)
                            ]
                            hyp_margs = run_algebraic_bp(hyp_logits, self._factors, n_iters=4)
                            exp_h_law += py * sum(_bin_entropy_bits(p) for p in hyp_margs)
                    finally:
                        p_f[i] = orig_post
                    law_eig = max(0.0, h_before - exp_h_law)
                    cell_eig = max(0.0, h_cell_before - exp_h_cell)
                    if cell_unobs:
                        unobs_f_cache = (law_eig, cell_eig)
                efe = -(beta_law * law_eig + beta_cell * cell_eig) + lam_cost * self._transform_cost
                scores.append(ActionScore(act, efe, law_eig, cell_eig, self._transform_cost))

        scores.sort(key=lambda s: (s.efe, s.action.kind, s.action.args))
        return scores

    def should_stop(self, scores: Sequence[ActionScore]) -> tuple[bool, str]:
        if not scores:
            return (True, "budget_exhausted")
        if self._observations_count < self.params.min_observations_before_stop:
            return (False, "")
        b = self.belief()
        if b.entropy_bits <= self.params.stop_entropy_bits:
            return (True, "low_entropy")
        # Only allow diminishing-EIG early stop when EVERY individual law is resolved
        # (prevents premature stops on 2-hop/4-hop laws like associative or medial).
        min_law_conf = min(max(p, 1.0 - p) for p in b.law_probs.values())
        best = scores[0]
        eig_per_cost = best.law_eig_bits / max(best.expected_cost, 1e-9)
        if eig_per_cost < self.params.stop_eig_per_cost and min_law_conf >= 0.90:
            return (True, "diminishing_eig")
        return (False, "")

    def feature_summary(self) -> dict[str, float]:
        b = self.belief()
        obs_op = sum(1 for i in range(self._n) for j in range(self._n) if self._op_obs_total[i][j] > 0)
        obs_f = sum(1 for i in range(self._n) if self._f_obs_total[i] > 0)
        out: dict[str, float] = {
            "n_symbols": float(self._n),
            "op_coverage": obs_op / max(1, self._n * self._n),
            "f_coverage": obs_f / max(1, self._n),
            "entropy_bits": b.entropy_bits,
            "mean_confidence": b.mean_confidence,
            "effective_noise": self._effective_noise,
            "burst_probability": self._burst_prob,
        }
        for name, prob in b.law_probs.items():
            out[f"p_{name}"] = prob
        return out

    def surprise_stats(self) -> tuple[float, float]:
        if not self._surprises:
            return (0.0, 0.0)
        return (sum(self._surprises) / len(self._surprises), max(self._surprises))
