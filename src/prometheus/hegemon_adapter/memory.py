"""Good's MDL Strategic Motif Memory for Hegemon (Stage 2).

Compresses experienced Hegemon campaigns into ruleset-name- and map-agnostic
:class:`StrategicMotif` assemblies using the Minimum Description Length (MDL)
criterion (matching ``core/memory.py``):

- Only spawns a new motif assembly when compressing the episode's posterior and
  strategic policy saves more bits than ``spawn_mdl_threshold_bits``.
- Merges near-duplicate motifs whose regime+opponent KL divergence is below
  ``merge_kl_threshold``.
- Applies Hebbian strength decay (``hebbian_decay``) and enforces bounded
  capacity (``max_assemblies``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..core.memory import MemoryParams
from .blanket import StrategicObservation
from .inference import OPPONENT_ARCHETYPES, STRATEGIC_ROLES, VARIANT_REGIMES, StrategicBelief


def _kl_div(p: Sequence[float], q: Sequence[float]) -> float:
    eps = 1e-9
    total = 0.0
    for pi, qi in zip(p, q, strict=False):
        pi_c = max(eps, float(pi))
        qi_c = max(eps, float(qi))
        total += pi_c * math.log2(pi_c / qi_c)
    return max(0.0, total)


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb)


def extract_structural_signature(history: Sequence[StrategicObservation]) -> tuple[float, ...]:
    """Compute a ruleset-name-agnostic 10-D structural signature from fogged history."""
    if not history:
        return (0.0,) * 10
    last = history[-1]
    turns = max(1, last.turn + 1)
    peace_rate = min(1.0, last.peace_score / max(10.0, 10.0 * turns))
    pollution_rate = min(1.0, last.polluted_seen / max(1.0, 2.0 * max(1, last.own_cities)))
    warming_rate = min(1.0, (last.warming_bouts + 0.25 * last.sun_indicator) / 3.0)
    wonder_rate = min(1.0, last.wonder_score / 80.0)
    circ_flag = 1.0 if last.circumnavigation_score > 0 else 0.0
    naval_frac = min(1.0, (last.own_sea_units + last.visible_enemy_sea_units) / max(1.0, last.own_units + 1.0))
    combat_pressure = min(
        1.0,
        (last.visible_enemy_units + 1.5 * last.at_war_rivals) / max(1.0, last.own_units + 2.0),
    )
    expansion_rate = min(1.0, last.own_cities / max(1.0, 0.25 * turns + 1.0))
    tech_rate = min(1.0, last.own_techs / max(1.0, 0.35 * turns + 1.0))
    clue_density = min(
        1.0,
        (
            len(last.seen_new_units)
            + len(last.seen_tech_tree_advances)
            + len(last.seen_singularity_clues)
            + int(last.seen_early_nuclear_clue)
        )
        / 3.0,
    )
    return (
        round(peace_rate, 4),
        round(pollution_rate, 4),
        round(warming_rate, 4),
        round(wonder_rate, 4),
        round(circ_flag, 4),
        round(naval_frac, 4),
        round(combat_pressure, 4),
        round(expansion_rate, 4),
        round(tech_rate, 4),
        round(clue_density, 4),
    )


@dataclass
class StrategicMotif:
    """One MDL-compressed strategic motif assembly."""

    motif_id: str
    signature: tuple[float, ...]
    regime_probs: dict[str, float]
    opponent_probs: dict[str, float]
    role_weights: dict[str, float]
    episodes_absorbed: int = 1
    mean_outcome: float = 0.5
    strength: float = 1.0
    mdl_gain_bits: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "signature": list(self.signature),
            "regime_probs": dict(self.regime_probs),
            "opponent_probs": dict(self.opponent_probs),
            "role_weights": dict(self.role_weights),
            "episodes_absorbed": self.episodes_absorbed,
            "mean_outcome": self.mean_outcome,
            "strength": self.strength,
            "mdl_gain_bits": self.mdl_gain_bits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategicMotif":
        return cls(
            motif_id=str(data["motif_id"]),
            signature=tuple(float(x) for x in data.get("signature", ())),
            regime_probs={str(k): float(v) for k, v in data.get("regime_probs", {}).items()},
            opponent_probs={str(k): float(v) for k, v in data.get("opponent_probs", {}).items()},
            role_weights={str(k): float(v) for k, v in data.get("role_weights", {}).items()},
            episodes_absorbed=int(data.get("episodes_absorbed", 1)),
            mean_outcome=float(data.get("mean_outcome", 0.5)),
            strength=float(data.get("strength", 1.0)),
            mdl_gain_bits=float(data.get("mdl_gain_bits", 0.0)),
        )


@dataclass(frozen=True)
class MotifRecallResult:
    """Tempered recall output from :class:`StrategicAssemblyMemory`."""

    prior_regime_probs: dict[str, float]
    prior_opponent_probs: dict[str, float]
    role_weights: dict[str, float]
    best_motif_id: str | None
    similarity: float
    confidence: float


class StrategicAssemblyMemory:
    """Good's MDL-governed cell-assembly memory for Hegemon strategic motifs."""

    def __init__(self, params: MemoryParams | None = None) -> None:
        self.params = params or MemoryParams()
        self.motifs: list[StrategicMotif] = []
        self._next_id: int = 1
        self.total_episodes_seen: int = 0
        self.total_spawns: int = 0
        self.total_merges: int = 0

    def _dist_vec(self, r_probs: dict[str, float], o_probs: dict[str, float]) -> list[float]:
        return [float(r_probs.get(r, 1e-6)) for r in VARIANT_REGIMES] + [
            float(o_probs.get(o, 1e-6)) for o in OPPONENT_ARCHETYPES
        ]

    def absorb(
        self,
        *,
        signature: Sequence[float],
        belief: StrategicBelief,
        role_usage: dict[str, float],
        outcome_quality: float,
        active_role_prior: dict[str, float] | None = None,
    ) -> tuple[str, float]:
        """Assimilate a completed episode via Good's MDL spawn/merge criterion.

        Reinforces strategic role profiles weighted by *outcome_quality* so winning
        campaigns shape recalled transfer priors without losing episodes diluting
        proven motifs.

        Returns ``(action_taken, mdl_gain_bits)`` where ``action_taken`` is one
        of ``"skipped_low_confidence"``, ``"merged"``, or ``"spawned"``.
        """
        self.total_episodes_seen += 1
        # Hebbian decay on existing motifs
        decay = float(self.params.hebbian_decay)
        for m in self.motifs:
            m.strength *= decay

        # Confidence / quality gate (normalized to Hegemon's belief scale [0.5, 1.0])
        oq = max(0.05, min(1.0, float(outcome_quality)))
        min_conf = max(0.51, float(self.params.min_confidence_to_learn) - 0.30)
        if belief.mean_confidence < min_conf and oq < 0.60:
            return ("skipped_low_confidence", 0.0)

        sig = tuple(float(x) for x in signature)
        vec = self._dist_vec(belief.regime_probs, belief.opponent_probs)

        # Normalize role usage & prioritize active strategic intent prior when supplied
        u_role = 1.0 / len(STRATEGIC_ROLES)
        r_tot = sum(max(0.0, float(v)) for v in role_usage.values())
        if r_tot > 1e-9:
            norm_usage = {r: max(0.0, float(role_usage.get(r, 0.0))) / r_tot for r in STRATEGIC_ROLES}
        else:
            norm_usage = {r: u_role for r in STRATEGIC_ROLES}

        if active_role_prior:
            p_tot = sum(max(0.0, float(v)) for v in active_role_prior.values())
            if p_tot > 1e-9:
                norm_prior = {r: max(0.0, float(active_role_prior.get(r, 0.0))) / p_tot for r in STRATEGIC_ROLES}
                norm_roles = {r: 0.15 * norm_usage[r] + 0.85 * norm_prior[r] for r in STRATEGIC_ROLES}
            else:
                norm_roles = norm_usage
        else:
            norm_roles = norm_usage

        # For low-outcome episodes, shift stored policy away from whatever failed toward
        # defensive/expansion/economy recovery instead of copying losing habits.
        if oq < 0.45:
            recovery = {
                "expand": 0.16,
                "found_city": 0.16,
                "economy": 0.14,
                "defend": 0.14,
                "military": 0.10,
                "science": 0.08,
                "explore": 0.06,
                "naval_explore": 0.04,
                "clean_pollution": 0.04,
                "wonder": 0.04,
                "diplomacy": 0.04,
            }
            norm_roles = {r: 0.35 * norm_roles[r] + 0.65 * recovery[r] for r in STRATEGIC_ROLES}

        # Compare coding cost under uniform vs best existing motif
        unif_vec = [1.0 / len(VARIANT_REGIMES)] * len(VARIANT_REGIMES) + [
            1.0 / len(OPPONENT_ARCHETYPES)
        ] * len(OPPONENT_ARCHETYPES)
        unif_kl = _kl_div(vec, unif_vec)

        best_idx = -1
        best_kl = float("inf")
        for i, m in enumerate(self.motifs):
            m_vec = self._dist_vec(m.regime_probs, m.opponent_probs)
            kl = _kl_div(vec, m_vec)
            if kl < best_kl:
                best_kl = kl
                best_idx = i

        # Merge if close enough to an existing motif
        if best_idx >= 0 and best_kl <= float(self.params.merge_kl_threshold):
            m = self.motifs[best_idx]
            n_prev = m.episodes_absorbed
            alpha = 1.0 / (n_prev + 1)
            m.signature = tuple((1.0 - alpha) * a + alpha * b for a, b in zip(m.signature, sig, strict=False))
            m.regime_probs = {
                r: (1.0 - alpha) * m.regime_probs.get(r, 0.0) + alpha * belief.regime_probs[r]
                for r in VARIANT_REGIMES
            }
            m.opponent_probs = {
                o: (1.0 - alpha) * m.opponent_probs.get(o, 0.0) + alpha * belief.opponent_probs[o]
                for o in OPPONENT_ARCHETYPES
            }
            # Outcome-weighted policy update: strong outcomes pull role_weights harder,
            # while weaker outcomes never overwrite a proven motif's winning posture.
            if oq >= m.mean_outcome - 0.05:
                role_alpha = min(0.65, alpha * (1.0 + 1.5 * oq))
                m.role_weights = {
                    r: (1.0 - role_alpha) * m.role_weights.get(r, u_role) + role_alpha * norm_roles[r]
                    for r in STRATEGIC_ROLES
                }
            m.episodes_absorbed += 1
            m.mean_outcome = (1.0 - alpha) * m.mean_outcome + alpha * oq
            m.strength = min(10.0, m.strength + 0.35 + 0.9 * (oq ** 2))
            self.total_merges += 1
            return ("merged", max(0.0, unif_kl - best_kl))

        # MDL gain of spawning a new motif vs coding under existing library / uniform
        baseline_bits = min(unif_kl, best_kl) if best_idx >= 0 else unif_kl
        # Scale by effective episode length (description savings over a campaign)
        mdl_gain = max(0.0, baseline_bits * 4.0 - 0.15 * float(self.params.model_cost_bits))
        if self.motifs and mdl_gain < float(self.params.spawn_mdl_threshold_bits) * 0.25:
            # Too little MDL gain to justify a separate assembly; merge into closest
            m = self.motifs[best_idx]
            m.episodes_absorbed += 1
            if oq > m.mean_outcome:
                role_alpha = min(0.5, 0.25 + 0.35 * (oq - m.mean_outcome))
                m.role_weights = {
                    r: (1.0 - role_alpha) * m.role_weights.get(r, u_role) + role_alpha * norm_roles[r]
                    for r in STRATEGIC_ROLES
                }
            m.mean_outcome = 0.8 * m.mean_outcome + 0.2 * oq
            m.strength = min(10.0, m.strength + 0.25 + 0.4 * oq)
            self.total_merges += 1
            return ("merged", mdl_gain)

        motif = StrategicMotif(
            motif_id=f"motif_{self._next_id:03d}",
            signature=sig,
            regime_probs=dict(belief.regime_probs),
            opponent_probs=dict(belief.opponent_probs),
            role_weights=norm_roles,
            episodes_absorbed=1,
            mean_outcome=oq,
            strength=1.0 + oq,
            mdl_gain_bits=round(mdl_gain, 4),
        )
        self._next_id += 1
        self.motifs.append(motif)
        self.total_spawns += 1

        # Enforce bounded capacity
        cap = max(1, int(self.params.max_assemblies))
        if len(self.motifs) > cap:
            self.motifs.sort(key=lambda x: (x.strength * max(0.2, x.mean_outcome), x.episodes_absorbed), reverse=True)
            self.motifs = self.motifs[:cap]
        return ("spawned", mdl_gain)

    def recall(
        self,
        signature: Sequence[float],
        *,
        temperature: float | None = None,
        belief_regime_probs: dict[str, float] | None = None,
    ) -> MotifRecallResult | None:
        """Recall a tempered strategic prior from stored MDL motifs.

        When *belief_regime_probs* is supplied (strictly from the agent's live
        fog-only posterior), motifs whose stored regime distribution aligns with
        the current regime are prioritized so incompatible regimes (e.g. conquest
        motifs during an ``earth_park`` campaign) do not induce negative transfer.
        """
        if not self.motifs:
            return None
        temp = max(0.05, float(temperature if temperature is not None else self.params.recall_temperature))
        sig = tuple(float(x) for x in signature)

        scored: list[tuple[float, float, float, StrategicMotif]] = []
        for m in self.motifs:
            sim = _cosine_sim(sig, m.signature)
            # Soft weight strongly preferring structurally similar, high-outcome motifs
            qual = max(0.15, m.mean_outcome) ** 2
            regime_compat = 1.0
            if belief_regime_probs:
                max_bel = max(float(v) for v in belief_regime_probs.values())
                if max_bel >= 0.30:
                    overlap = sum(
                        float(belief_regime_probs.get(r, 0.0)) * float(m.regime_probs.get(r, 0.0))
                        for r in VARIANT_REGIMES
                    )
                    cur_ep = float(belief_regime_probs.get("earth_park", 0.0))
                    mot_ep = float(m.regime_probs.get("earth_park", 0.0))
                    # Symmetric peace-regime isolation (only when live belief is confident):
                    # earth_park's +10/turn peace-scoring posture should neither hijack
                    # non-earth_park campaigns nor be overwritten by conquest motifs.
                    if (cur_ep >= 0.40 and mot_ep < 0.20) or (mot_ep >= 0.40 and cur_ep < 0.20):
                        regime_compat = 0.12
                    else:
                        regime_compat = max(0.55, min(2.0, 0.65 + 2.5 * overlap))
            eff_sim = sim * (0.70 + 0.30 * min(1.0, regime_compat))
            logit = (sim * regime_compat * qual * math.log1p(m.strength)) * temp * 2.5
            scored.append((logit, sim, eff_sim, m))

        max_logit = max(x[0] for x in scored)
        weights = [math.exp(max(-20.0, x[0] - max_logit)) for x in scored]
        w_sum = sum(weights) or 1.0
        norm_w = [w / w_sum for w in weights]

        r_prior = {r: 0.0 for r in VARIANT_REGIMES}
        o_prior = {o: 0.0 for o in OPPONENT_ARCHETYPES}
        role_w = {r: 0.0 for r in STRATEGIC_ROLES}
        for w, (_logit, _sim, _esim, m) in zip(norm_w, scored, strict=False):
            for r in VARIANT_REGIMES:
                r_prior[r] += w * m.regime_probs.get(r, 1.0 / len(VARIANT_REGIMES))
            for o in OPPONENT_ARCHETYPES:
                o_prior[o] += w * m.opponent_probs.get(o, 1.0 / len(OPPONENT_ARCHETYPES))
            for role in STRATEGIC_ROLES:
                role_w[role] += w * m.role_weights.get(role, 1.0 / len(STRATEGIC_ROLES))

        best_idx = max(range(len(scored)), key=lambda i: (scored[i][2] * max(0.2, scored[i][3].mean_outcome)))
        best_sim = scored[best_idx][1]
        best_motif = scored[best_idx][3]
        confidence = max(0.0, min(1.0, best_sim * max(0.3, best_motif.mean_outcome)))
        return MotifRecallResult(
            prior_regime_probs=r_prior,
            prior_opponent_probs=o_prior,
            role_weights=role_w,
            best_motif_id=best_motif.motif_id,
            similarity=best_sim,
            confidence=confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "total_episodes_seen": self.total_episodes_seen,
            "total_spawns": self.total_spawns,
            "total_merges": self.total_merges,
            "motifs": [m.to_dict() for m in self.motifs],
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any], params: MemoryParams | None = None
    ) -> "StrategicAssemblyMemory":
        mem = cls(params=params)
        mem._next_id = int(raw.get("next_id", 1))
        mem.total_episodes_seen = int(raw.get("total_episodes_seen", 0))
        mem.total_spawns = int(raw.get("total_spawns", 0))
        mem.total_merges = int(raw.get("total_merges", 0))
        mem.motifs = [StrategicMotif.from_dict(m) for m in raw.get("motifs", [])]
        return mem

    @classmethod
    def load(cls, path: Path | str, params: MemoryParams | None = None) -> "StrategicAssemblyMemory":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, params=params)


__all__ = [
    "MotifRecallResult",
    "StrategicAssemblyMemory",
    "StrategicMotif",
    "extract_structural_signature",
]
