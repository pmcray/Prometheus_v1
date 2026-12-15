"""Friston Active Inference over latent Hegemon strategic hypotheses (Stage 2).

Maintains an exact Bayesian posterior ``q(regime, opponent)`` over the
``8 × 5 = 40`` joint latent hypotheses:

- **Hidden Ruleset / Phase 8 Variant Regimes (8):**
  ``classic_standard``, ``climate_breakdown``, ``earth_park``,
  ``nuclear_armageddon``, ``singularity``, ``circumnavigation``,
  ``tech_tree``, ``new_units``
- **Opponent Archetypes (5):**
  ``passive_idle``, ``random_erratic``, ``peaceful_builder``,
  ``aggressive_conqueror``, ``seafaring_raider``

At every turn, assimilates fog-safe :class:`StrategicObservation` signals,
computes exact Bayesian surprise (nats), applies forgetting + surprise-spike
changepoint adaptation, and evaluates Friston Expected Free Energy (EFE):

    G(role) = -beta_epistemic * I(H; O | role)
              - beta_pragmatic * E_q[U(H, role)]
              + lambda_cost * cost(role)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .blanket import StrategicObservation
from .harness import HegemonParams

VARIANT_REGIMES: tuple[str, ...] = (
    "classic_standard",
    "climate_breakdown",
    "earth_park",
    "nuclear_armageddon",
    "singularity",
    "circumnavigation",
    "tech_tree",
    "new_units",
)

OPPONENT_ARCHETYPES: tuple[str, ...] = (
    "passive_idle",
    "random_erratic",
    "peaceful_builder",
    "aggressive_conqueror",
    "seafaring_raider",
)

STRATEGIC_ROLES: tuple[str, ...] = (
    "expand",
    "found_city",
    "military",
    "defend",
    "explore",
    "naval_explore",
    "science",
    "clean_pollution",
    "wonder",
    "diplomacy",
    "economy",
)

_N_REGIMES = len(VARIANT_REGIMES)
_N_OPPONENTS = len(OPPONENT_ARCHETYPES)
_N_JOINT = _N_REGIMES * _N_OPPONENTS

# Pragmatic utility U(regime, role) in [0, 1]
_REGIME_ROLE_UTILITY: dict[str, dict[str, float]] = {
    "classic_standard": {
        "expand": 0.85, "found_city": 0.92, "military": 0.72, "defend": 0.78,
        "explore": 0.72, "naval_explore": 0.55, "science": 0.80,
        "clean_pollution": 0.45, "wonder": 0.65, "diplomacy": 0.55, "economy": 0.75,
    },
    "climate_breakdown": {
        "expand": 0.68, "found_city": 0.78, "military": 0.52, "defend": 0.70,
        "explore": 0.60, "naval_explore": 0.48, "science": 0.84,
        "clean_pollution": 0.98, "wonder": 0.62, "diplomacy": 0.68, "economy": 0.78,
    },
    "earth_park": {
        "expand": 0.72, "found_city": 0.82, "military": 0.25, "defend": 0.65,
        "explore": 0.62, "naval_explore": 0.50, "science": 0.82,
        "clean_pollution": 0.98, "wonder": 0.96, "diplomacy": 0.95, "economy": 0.84,
    },
    "nuclear_armageddon": {
        "expand": 0.65, "found_city": 0.75, "military": 0.74, "defend": 0.94,
        "explore": 0.65, "naval_explore": 0.52, "science": 0.82,
        "clean_pollution": 0.85, "wonder": 0.55, "diplomacy": 0.88, "economy": 0.72,
    },
    "singularity": {
        "expand": 0.78, "found_city": 0.86, "military": 0.58, "defend": 0.76,
        "explore": 0.65, "naval_explore": 0.48, "science": 0.99,
        "clean_pollution": 0.55, "wonder": 0.95, "diplomacy": 0.65, "economy": 0.84,
    },
    "circumnavigation": {
        "expand": 0.78, "found_city": 0.85, "military": 0.62, "defend": 0.70,
        "explore": 0.86, "naval_explore": 0.99, "science": 0.76,
        "clean_pollution": 0.45, "wonder": 0.60, "diplomacy": 0.58, "economy": 0.74,
    },
    "tech_tree": {
        "expand": 0.80, "found_city": 0.88, "military": 0.66, "defend": 0.74,
        "explore": 0.70, "naval_explore": 0.62, "science": 0.94,
        "clean_pollution": 0.50, "wonder": 0.70, "diplomacy": 0.62, "economy": 0.82,
    },
    "new_units": {
        "expand": 0.80, "found_city": 0.88, "military": 0.86, "defend": 0.86,
        "explore": 0.74, "naval_explore": 0.78, "science": 0.82,
        "clean_pollution": 0.48, "wonder": 0.62, "diplomacy": 0.58, "economy": 0.74,
    },
}

# Additive pragmatic modifier U_opp(opponent, role) in [-0.25, +0.30]
_OPPONENT_ROLE_MODIFIER: dict[str, dict[str, float]] = {
    "passive_idle": {
        "expand": 0.22, "found_city": 0.25, "military": -0.15, "defend": -0.15,
        "explore": 0.12, "naval_explore": 0.10, "science": 0.15,
        "clean_pollution": 0.05, "wonder": 0.20, "diplomacy": -0.05, "economy": 0.15,
    },
    "random_erratic": {
        "expand": 0.18, "found_city": 0.20, "military": 0.05, "defend": 0.05,
        "explore": 0.10, "naval_explore": 0.08, "science": 0.12,
        "clean_pollution": 0.02, "wonder": 0.10, "diplomacy": 0.0, "economy": 0.12,
    },
    "peaceful_builder": {
        "expand": 0.16, "found_city": 0.20, "military": 0.04, "defend": 0.08,
        "explore": 0.10, "naval_explore": 0.08, "science": 0.20,
        "clean_pollution": 0.08, "wonder": 0.18, "diplomacy": 0.12, "economy": 0.18,
    },
    "aggressive_conqueror": {
        "expand": 0.05, "found_city": 0.10, "military": 0.28, "defend": 0.32,
        "explore": 0.08, "naval_explore": 0.02, "science": 0.08,
        "clean_pollution": 0.0, "wonder": -0.10, "diplomacy": 0.14, "economy": 0.05,
    },
    "seafaring_raider": {
        "expand": 0.08, "found_city": 0.12, "military": 0.20, "defend": 0.26,
        "explore": 0.10, "naval_explore": 0.28, "science": 0.10,
        "clean_pollution": 0.0, "wonder": -0.05, "diplomacy": 0.10, "economy": 0.06,
    },
}

# Role epistemic sensitivity: how strongly taking this role reveals hidden regime vs opponent
_ROLE_EPISTEMIC_SENSITIVITY: dict[str, tuple[float, float]] = {
    # (regime_info_gain_weight, opponent_info_gain_weight)
    "explore": (0.28, 0.45),
    "naval_explore": (0.42, 0.38),
    "diplomacy": (0.35, 0.42),
    "science": (0.40, 0.12),
    "clean_pollution": (0.32, 0.05),
    "wonder": (0.28, 0.08),
    "found_city": (0.18, 0.12),
    "expand": (0.14, 0.15),
    "military": (0.20, 0.28),
    "defend": (0.12, 0.22),
    "economy": (0.15, 0.08),
}

_ROLE_ACTION_COST: dict[str, float] = {
    "expand": 0.30,
    "found_city": 0.15,
    "military": 0.35,
    "defend": 0.15,
    "explore": 0.10,
    "naval_explore": 0.30,
    "science": 0.20,
    "clean_pollution": 0.25,
    "wonder": 0.55,
    "diplomacy": 0.12,
    "economy": 0.18,
}


def _entropy_bits(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return max(0.0, h)


def _normalise(weights: list[float]) -> list[float]:
    total = sum(max(0.0, w) for w in weights)
    if total <= 1e-30:
        u = 1.0 / max(1, len(weights))
        return [u for _ in weights]
    return [max(0.0, w) / total for w in weights]


@dataclass(frozen=True)
class StrategicBelief:
    """Factorised & joint belief state over Hegemon regimes and opponent archetypes."""

    regime_probs: dict[str, float]
    opponent_probs: dict[str, float]
    joint_probs: tuple[float, ...]
    entropy_bits: float
    regime_entropy_bits: float
    opponent_entropy_bits: float
    map_regime: str
    map_opponent: str
    mean_confidence: float
    rival_map_archetypes: dict[int, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rival_map_archetypes is None:
            object.__setattr__(self, "rival_map_archetypes", {})

    def to_summary_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "regime_probs": {k: round(v, 4) for k, v in self.regime_probs.items()},
            "opponent_probs": {k: round(v, 4) for k, v in self.opponent_probs.items()},
            "entropy_bits": round(self.entropy_bits, 4),
            "regime_entropy_bits": round(self.regime_entropy_bits, 4),
            "opponent_entropy_bits": round(self.opponent_entropy_bits, 4),
            "map_regime": self.map_regime,
            "map_opponent": self.map_opponent,
            "mean_confidence": round(self.mean_confidence, 4),
        }
        if self.rival_map_archetypes:
            out["rival_map_archetypes"] = {str(k): v for k, v in sorted(self.rival_map_archetypes.items())}
        return out


@dataclass(frozen=True)
class RoleEFEScore:
    """Friston Expected Free Energy breakdown for one strategic role."""

    role: str
    efe: float
    epistemic_bits: float
    pragmatic_utility: float
    expected_cost: float
    priority: float


class StrategicActiveInference:
    """Exact Bayesian Friston active-inference engine for Hegemon."""

    def __init__(self, params: HegemonParams | None = None) -> None:
        self.params = params or HegemonParams()
        self._joint: list[float] = [1.0 / _N_JOINT] * _N_JOINT
        self._surprises: list[float] = []
        self._changepoints: int = 0
        self._step_count: int = 0
        self._rival_posteriors: dict[int, list[float]] = {}

    def reset(
        self,
        *,
        prior_regime_probs: dict[str, float] | None = None,
        prior_opponent_probs: dict[str, float] | None = None,
    ) -> None:
        r_prior = [1.0 / _N_REGIMES] * _N_REGIMES
        o_prior = [1.0 / _N_OPPONENTS] * _N_OPPONENTS
        if prior_regime_probs:
            r_prior = _normalise([float(prior_regime_probs.get(r, 1e-3)) for r in VARIANT_REGIMES])
        if prior_opponent_probs:
            o_prior = _normalise([float(prior_opponent_probs.get(o, 1e-3)) for o in OPPONENT_ARCHETYPES])
        joint: list[float] = []
        for rp in r_prior:
            for op in o_prior:
                joint.append(rp * op)
        self._joint = _normalise(joint)
        self._surprises = []
        self._changepoints = 0
        self._step_count = 0
        self._rival_posteriors = {}

    def blend_prior(
        self,
        *,
        prior_regime_probs: dict[str, float] | None = None,
        prior_opponent_probs: dict[str, float] | None = None,
        weight: float = 0.25,
    ) -> None:
        w = max(0.0, min(0.85, float(weight)))
        if w <= 0.0:
            return
        cur = self.belief()
        r_mix = _normalise(
            [
                (1.0 - w) * cur.regime_probs[r]
                + w * float((prior_regime_probs or cur.regime_probs).get(r, 1.0 / _N_REGIMES))
                for r in VARIANT_REGIMES
            ]
        )
        o_mix = _normalise(
            [
                (1.0 - w) * cur.opponent_probs[o]
                + w * float((prior_opponent_probs or cur.opponent_probs).get(o, 1.0 / _N_OPPONENTS))
                for o in OPPONENT_ARCHETYPES
            ]
        )
        self._joint = _normalise([rp * op for rp in r_mix for op in o_mix])

    def _regime_log_likelihood(self, obs: StrategicObservation) -> list[float]:
        """Log-likelihood ``log P(obs_regime_signals | regime)`` for all 8 regimes."""
        ll = [0.0] * _N_REGIMES
        idx = {name: i for i, name in enumerate(VARIANT_REGIMES)}

        # 1. Early peace score accrual (earth_park: +10/turn from 4000 BC)
        if obs.peace_delta >= 8 and obs.year < 0:
            ll[idx["earth_park"]] += 2.8
            for k in VARIANT_REGIMES:
                if k != "earth_park":
                    ll[idx[k]] -= 0.45
        elif obs.turn >= 2 and obs.peace_score == 0 and obs.at_war_rivals == 0:
            # In earth_park, peace points accrue every turn without war from 4000 BC
            ll[idx["earth_park"]] -= 0.55

        # 2. Pollution penalty slope per polluted tile (-50 earth_park, -25 climate_breakdown, -10 standard)
        if obs.polluted_seen > 0:
            per_tile = abs(obs.pollution_score) / max(1, obs.polluted_seen)
            if per_tile >= 40.0:
                ll[idx["earth_park"]] += 2.6
                ll[idx["climate_breakdown"]] += 0.2
            elif per_tile >= 18.0:
                ll[idx["climate_breakdown"]] += 2.6
                ll[idx["earth_park"]] -= 0.4
            else:
                ll[idx["classic_standard"]] += 0.6
                ll[idx["climate_breakdown"]] -= 0.9
                ll[idx["earth_park"]] -= 1.1

        # 3. Early warming / sun indicator / public climate fragility threshold
        if obs.warming_threshold <= 3:
            ll[idx["climate_breakdown"]] += 2.2
            ll[idx["earth_park"]] -= 0.4
            ll[idx["classic_standard"]] -= 0.8
            ll[idx["nuclear_armageddon"]] -= 0.6
        elif obs.warming_threshold == 4:
            ll[idx["earth_park"]] += 1.5
            ll[idx["climate_breakdown"]] += 0.3
            ll[idx["classic_standard"]] -= 0.7
            ll[idx["nuclear_armageddon"]] -= 0.5
        elif obs.warming_threshold == 5:
            ll[idx["nuclear_armageddon"]] += 2.1
            ll[idx["classic_standard"]] -= 0.7
            ll[idx["climate_breakdown"]] -= 0.6
            ll[idx["earth_park"]] -= 0.8
        elif obs.warming_threshold >= 8 and obs.turn >= 2:
            # Standard warming threshold rules out the heightened-fragility regimes
            ll[idx["climate_breakdown"]] -= 0.45
            ll[idx["earth_park"]] -= 0.45
            ll[idx["nuclear_armageddon"]] -= 0.45

        if obs.warming_bouts > 0 or obs.sun_indicator >= 2 or obs.seen_climate_clue:
            ll[idx["climate_breakdown"]] += 1.4
            ll[idx["nuclear_armageddon"]] += 0.4
            ll[idx["earth_park"]] += 0.3

        # 4. Circumnavigation bonus
        if obs.circumnavigation_score > 0:
            ll[idx["circumnavigation"]] += 3.5
            for k in VARIANT_REGIMES:
                if k != "circumnavigation":
                    ll[idx[k]] -= 0.8

        # 5. Observed new units / tech-tree advances / singularity clues / early nuclear
        if obs.seen_new_units:
            ll[idx["new_units"]] += 3.2
            for k in VARIANT_REGIMES:
                if k != "new_units":
                    ll[idx[k]] -= 0.6
        if obs.seen_tech_tree_advances:
            ll[idx["tech_tree"]] += 3.2
            for k in VARIANT_REGIMES:
                if k != "tech_tree":
                    ll[idx[k]] -= 0.6
        if obs.seen_singularity_clues:
            ll[idx["singularity"]] += 3.4
            for k in VARIANT_REGIMES:
                if k != "singularity":
                    ll[idx[k]] -= 0.6
        elif obs.turn >= 2 and obs.warming_threshold >= 8:
            # Public Wonders roster lacks singularity_project -> smoothly discount singularity
            ll[idx["singularity"]] -= 0.55
        if obs.seen_early_nuclear_clue or obs.seen_no_sdi_clue:
            ll[idx["nuclear_armageddon"]] += 3.2
            ll[idx["earth_park"]] -= 2.0

        # 6. Wonder bonus ratio (earth_park awards 40 pts/wonder vs 20)
        if obs.wonder_score > 0 and obs.wonder_score % 40 == 0 and obs.wonder_score >= 40:
            ll[idx["earth_park"]] += 0.55

        # 7. Gentle Occam preference for classic_standard only after substantial mid-game
        #    evidence has accumulated without any variant-specific signal (capped so
        #    tech_tree/new_units/circumnavigation remain open for epistemic discovery).
        if (
            obs.turn >= 45
            and obs.own_techs >= 6
            and obs.warming_threshold >= 8
            and obs.peace_score == 0
            and obs.circumnavigation_score == 0
            and not obs.seen_new_units
            and not obs.seen_tech_tree_advances
            and not obs.seen_singularity_clues
            and not obs.seen_early_nuclear_clue
            and not obs.seen_no_sdi_clue
            and not obs.seen_climate_clue
            and obs.polluted_seen == 0
        ):
            ll[idx["classic_standard"]] += 0.06
            ll[idx["earth_park"]] -= 0.25

        return ll

    def _opponent_log_likelihood(self, obs: StrategicObservation) -> list[float]:
        """Log-likelihood ``log P(obs_opponent_signals | opponent_archetype)``."""
        ll = [0.0] * _N_OPPONENTS
        idx = {name: i for i, name in enumerate(OPPONENT_ARCHETYPES)}

        # Separate non-barbarian enemy units from barbarian raiders
        rival_vis_units = max(0, obs.visible_enemy_units - obs.barbarian_units_seen)

        if obs.visible_enemy_sea_units > 0:
            ll[idx["seafaring_raider"]] += 2.2
            ll[idx["aggressive_conqueror"]] += 0.4
            ll[idx["passive_idle"]] -= 1.2

        if obs.threatened_cities > 0 and rival_vis_units > 0:
            ll[idx["aggressive_conqueror"]] += 1.8
            ll[idx["seafaring_raider"]] += 0.9
            ll[idx["peaceful_builder"]] -= 0.6
            ll[idx["passive_idle"]] -= 1.6

        if obs.at_war_rivals > 0 or rival_vis_units >= 2:
            ll[idx["aggressive_conqueror"]] += 1.4
            ll[idx["seafaring_raider"]] += 0.8
            ll[idx["random_erratic"]] += 0.2
            ll[idx["peaceful_builder"]] -= 0.4
            ll[idx["passive_idle"]] -= 1.4
        elif rival_vis_units == 1:
            ll[idx["aggressive_conqueror"]] += 0.5
            ll[idx["peaceful_builder"]] += 0.5
            ll[idx["random_erratic"]] += 0.3
            ll[idx["passive_idle"]] -= 0.6

        if obs.peace_rivals > 0 and obs.at_war_rivals == 0:
            ll[idx["peaceful_builder"]] += 1.1
            ll[idx["passive_idle"]] += 0.4
            ll[idx["aggressive_conqueror"]] -= 0.6

        if obs.visible_enemy_cities > 0 and obs.at_war_rivals == 0:
            ll[idx["peaceful_builder"]] += 0.9
            ll[idx["passive_idle"]] -= 0.8

        if obs.turn >= 14 and obs.known_rivals == 0 and obs.explored_fraction >= 0.25:
            ll[idx["passive_idle"]] += 0.35
            ll[idx["peaceful_builder"]] += 0.30
            ll[idx["aggressive_conqueror"]] -= 0.20

        return ll

    def _update_rival_posteriors(self, obs: StrategicObservation) -> None:
        """Track an independent Bayesian opponent-archetype posterior per visible rival."""
        idx = {name: i for i, name in enumerate(OPPONENT_ARCHETYPES)}
        ff = max(0.2, min(1.0, float(self.params.forgetting_factor)))
        u = 1.0 / _N_OPPONENTS
        for r_idx, at_war, is_peace, vis_u, vis_c, vis_sea in obs.rivals_detail:
            post = self._rival_posteriors.get(r_idx, [u] * _N_OPPONENTS)
            ll = [0.0] * _N_OPPONENTS
            if vis_sea > 0:
                ll[idx["seafaring_raider"]] += 2.2
                ll[idx["passive_idle"]] -= 1.2
            if at_war or vis_u >= 2:
                ll[idx["aggressive_conqueror"]] += 1.5
                ll[idx["seafaring_raider"]] += 0.7
                ll[idx["peaceful_builder"]] -= 0.5
                ll[idx["passive_idle"]] -= 1.5
            elif vis_u == 1:
                ll[idx["aggressive_conqueror"]] += 0.4
                ll[idx["peaceful_builder"]] += 0.5
                ll[idx["passive_idle"]] -= 0.6
            if is_peace and not at_war:
                ll[idx["peaceful_builder"]] += 1.2
                ll[idx["aggressive_conqueror"]] -= 0.7
            if vis_c > 0 and not at_war:
                ll[idx["peaceful_builder"]] += 0.9
                ll[idx["passive_idle"]] -= 0.9
            mx = max(ll)
            lik = [math.exp(max(-12.0, x - mx)) for x in ll]
            tempered = [ff * p + (1.0 - ff) * u for p in post]
            self._rival_posteriors[r_idx] = _normalise([tempered[i] * lik[i] for i in range(_N_OPPONENTS)])

    def rival_beliefs(self) -> dict[int, dict[str, float]]:
        """Return per-rival opponent-archetype posterior distributions."""
        return {
            r_idx: {OPPONENT_ARCHETYPES[i]: post[i] for i in range(_N_OPPONENTS)}
            for r_idx, post in sorted(self._rival_posteriors.items())
        }

    def observe(self, obs: StrategicObservation) -> float:
        """Assimilate one fog-safe turn observation; return Bayesian surprise (nats)."""
        self._step_count += 1
        r_ll = self._regime_log_likelihood(obs)
        o_ll = self._opponent_log_likelihood(obs)

        # Normalize likelihoods into bounded probabilities in (0, 1] per hypothesis
        r_max = max(r_ll)
        o_max = max(o_ll)
        r_lik = [math.exp(max(-12.0, x - r_max)) for x in r_ll]
        o_lik = [math.exp(max(-12.0, x - o_max)) for x in o_ll]
        r_sum = sum(r_lik)
        o_sum = sum(o_lik)
        r_p = [x / r_sum for x in r_lik]
        o_p = [x / o_sum for x in o_lik]

        # Marginal likelihood P(o_t | q_{t-1}) for exact Bayesian surprise
        joint_lik: list[float] = []
        marginal = 0.0
        k = 0
        for rp in r_p:
            for op in o_p:
                lk = rp * op
                joint_lik.append(lk)
                marginal += self._joint[k] * lk
                k += 1

        # Surprise relative to uniform baseline so non-informative turns have low surprise (~0)
        baseline_marg = 1.0 / _N_JOINT
        ratio = max(1e-12, marginal / baseline_marg)
        surprise = max(0.0, -math.log(min(1.0, ratio)))
        self._surprises.append(surprise)

        # Gentle forgetting toward uniform every turn; stronger tempering on changepoint spikes
        ff = max(0.2, min(1.0, float(self.params.forgetting_factor)))
        if surprise >= float(self.params.changepoint_surprise_threshold):
            self._changepoints += 1
            ff = min(ff, 0.55)

        u = 1.0 / _N_JOINT
        tempered = [ff * p + (1.0 - ff) * u for p in self._joint]
        unnorm = [tempered[i] * joint_lik[i] for i in range(_N_JOINT)]
        self._joint = _normalise(unnorm)
        if obs.rivals_detail:
            self._update_rival_posteriors(obs)
        return surprise

    def belief(self) -> StrategicBelief:
        r_marg = [0.0] * _N_REGIMES
        o_marg = [0.0] * _N_OPPONENTS
        k = 0
        for ri in range(_N_REGIMES):
            for oi in range(_N_OPPONENTS):
                p = self._joint[k]
                r_marg[ri] += p
                o_marg[oi] += p
                k += 1
        r_probs = {VARIANT_REGIMES[i]: r_marg[i] for i in range(_N_REGIMES)}
        o_probs = {OPPONENT_ARCHETYPES[i]: o_marg[i] for i in range(_N_OPPONENTS)}
        map_r = max(r_probs, key=lambda name: r_probs[name])
        map_o = max(o_probs, key=lambda name: o_probs[name])
        h_joint = _entropy_bits(self._joint)
        h_r = _entropy_bits(r_marg)
        h_o = _entropy_bits(o_marg)
        max_h_r = math.log2(_N_REGIMES)
        max_h_o = math.log2(_N_OPPONENTS)
        # Normalized certainty in [0, 1] scaled cleanly for Ashby EssentialBounds
        cert_r = 1.0 - (h_r / max_h_r)
        cert_o = 1.0 - (h_o / max_h_o)
        mean_conf = 0.5 + 0.5 * (0.55 * cert_r + 0.45 * cert_o)
        rival_maps = {
            r_idx: OPPONENT_ARCHETYPES[max(range(_N_OPPONENTS), key=lambda i: post[i])]
            for r_idx, post in sorted(self._rival_posteriors.items())
        }
        return StrategicBelief(
            regime_probs=r_probs,
            opponent_probs=o_probs,
            joint_probs=tuple(self._joint),
            entropy_bits=h_joint,
            regime_entropy_bits=h_r,
            opponent_entropy_bits=h_o,
            map_regime=map_r,
            map_opponent=map_o,
            mean_confidence=min(1.0, max(0.5, mean_conf)),
            rival_map_archetypes=rival_maps,
        )

    def score_roles(
        self,
        obs: StrategicObservation,
        *,
        role_boosts: dict[str, float] | None = None,
    ) -> list[RoleEFEScore]:
        """Score every strategic role by Friston Expected Free Energy (lower EFE = better)."""
        bel = self.belief()
        harness_w = self.params.role_weights()
        boosts = role_boosts or {}
        out: list[RoleEFEScore] = []

        for role in STRATEGIC_ROLES:
            # Expected pragmatic utility under current joint posterior
            prag = 0.0
            for r_name, rp in bel.regime_probs.items():
                prag += rp * _REGIME_ROLE_UTILITY[r_name][role]
            for o_name, op in bel.opponent_probs.items():
                prag += op * _OPPONENT_ROLE_MODIFIER[o_name][role]
            prag = max(0.05, min(1.35, prag))

            # Context & game-phase modulation strictly from fog-safe StrategicObservation
            if obs.turn < 35:
                if role in ("found_city", "expand"):
                    prag += 0.20
                elif role == "explore":
                    prag += 0.12
            elif obs.turn < 110:
                if role in ("science", "economy"):
                    prag += 0.12
            else:
                if role in ("science", "wonder"):
                    prag += 0.18
                if role == "clean_pollution" and (obs.polluted_seen > 0 or obs.warming_bouts > 0):
                    prag += 0.30

            if role == "found_city" and obs.own_cities < 3:
                prag += 0.25
            if role == "clean_pollution" and (obs.polluted_seen > 0 or obs.warming_bouts > 0):
                prag += 0.35
            if role == "defend" and (obs.visible_enemy_units > 0 or obs.threatened_cities > 0):
                prag += 0.25 + (0.25 if obs.threatened_cities > 0 else 0.0)
            if role == "military" and obs.threatened_cities > 0:
                prag += 0.20
            if role == "naval_explore" and obs.own_sea_units == 0 and (
                bel.regime_probs["circumnavigation"] > 0.20 or obs.own_coastal_cities > 0
            ):
                prag += 0.25
            if role == "science" and obs.own_spaceship_parts > 0:
                prag += 0.30

            # Epistemic value: proportional to current regime & opponent entropy
            w_r, w_o = _ROLE_EPISTEMIC_SENSITIVITY[role]
            epistemic = w_r * bel.regime_entropy_bits + w_o * bel.opponent_entropy_bits
            cost = _ROLE_ACTION_COST[role]

            efe = (
                -float(self.params.beta_epistemic) * epistemic
                - float(self.params.beta_pragmatic) * prag
                + float(self.params.lambda_cost) * cost
            )
            priority = max(0.05, (-efe) * float(harness_w.get(role, 1.0)) + float(boosts.get(role, 0.0)))
            out.append(
                RoleEFEScore(
                    role=role,
                    efe=efe,
                    epistemic_bits=epistemic,
                    pragmatic_utility=prag,
                    expected_cost=cost,
                    priority=priority,
                )
            )

        out.sort(key=lambda s: s.priority, reverse=True)
        return out

    def surprise_stats(self) -> tuple[float, float]:
        if not self._surprises:
            return (0.0, 0.0)
        return (sum(self._surprises) / len(self._surprises), max(self._surprises))

    @property
    def changepoints_detected(self) -> int:
        return self._changepoints


__all__ = [
    "OPPONENT_ARCHETYPES",
    "RoleEFEScore",
    "STRATEGIC_ROLES",
    "StrategicActiveInference",
    "StrategicBelief",
    "VARIANT_REGIMES",
]
