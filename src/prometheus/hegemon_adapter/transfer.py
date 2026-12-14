"""Hofstadter Structural Analogy & Cross-Variant Transfer for Hegemon (Stage 2).

Matches partial-campaign fog-safe structural signatures against MDL-compressed
:class:`StrategicMotif` assemblies without ever inspecting ruleset names or
hidden map metadata. Includes an **anti-dogmatism Bayesian surprise veto** so
stale cross-variant analogies are automatically suspended when a mid-campaign
shift or novel variant causes surprise spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .blanket import StrategicObservation
from .harness import HegemonParams
from .inference import OPPONENT_ARCHETYPES, STRATEGIC_ROLES, VARIANT_REGIMES, StrategicBelief
from .memory import StrategicAssemblyMemory, extract_structural_signature


@dataclass(frozen=True)
class StrategicTransferHint:
    """Output of Hofstadter structural analogy for one Hegemon turn."""

    prior_regime_probs: dict[str, float] | None = None
    prior_opponent_probs: dict[str, float] | None = None
    role_prior_boosts: dict[str, float] = None  # type: ignore[assignment]
    probe_roles: tuple[str, ...] = ()
    source_motif_id: str | None = None
    confidence: float = 0.0
    vetoed_by_surprise: bool = False

    def __post_init__(self) -> None:
        if self.role_prior_boosts is None:
            object.__setattr__(self, "role_prior_boosts", {})


class StrategicAnalogyTransfer:
    """Entity- and ruleset-name-agnostic structural transfer across Hegemon variants."""

    def __init__(self, params: HegemonParams | None = None) -> None:
        self.params = params or HegemonParams()
        self.hints_emitted: int = 0
        self.surprise_vetoes: int = 0

    def propose_transfer(
        self,
        *,
        belief: StrategicBelief,
        history: Sequence[StrategicObservation],
        memory: StrategicAssemblyMemory,
        mean_surprise: float,
        max_surprise: float,
    ) -> StrategicTransferHint | None:
        """Propose a tempered prior & role boost from analogous past campaigns."""
        if not self.params.transfer_enabled or not memory.motifs or len(history) < 2:
            return None

        # Anti-dogmatism surprise veto (mirrors core/transfer.py)
        veto_thresh = float(self.params.transfer_surprise_veto)
        if max_surprise >= veto_thresh or mean_surprise >= 0.75 * veto_thresh:
            self.surprise_vetoes += 1
            return StrategicTransferHint(
                prior_regime_probs=None,
                prior_opponent_probs=None,
                role_prior_boosts={},
                probe_roles=("explore", "diplomacy", "science"),
                source_motif_id=None,
                confidence=0.0,
                vetoed_by_surprise=True,
            )

        sig = extract_structural_signature(history)
        recalled = memory.recall(sig)
        if recalled is None or recalled.confidence < 0.25:
            return None

        # Dynamic negative-transfer / epistemic mismatch veto (anti-dogmatism):
        # suspend stale analogies if the current confident fog-only belief sharply
        # contradicts the recalled motif's regime, or if the empire stalls under war pressure.
        if len(history) >= 12:
            cur_r_prob = float(belief.regime_probs.get(belief.map_regime, 0.0))
            rec_r_prob = float(recalled.prior_regime_probs.get(belief.map_regime, 0.0))
            regime_conflict = cur_r_prob >= 0.45 and rec_r_prob < 0.14
            stalled_under_threat = (
                history[-1].threatened_cities > 0
                and history[-1].own_score <= history[-10].own_score
            )
            if regime_conflict or stalled_under_threat:
                self.surprise_vetoes += 1
                return StrategicTransferHint(
                    prior_regime_probs=None,
                    prior_opponent_probs=None,
                    role_prior_boosts={},
                    probe_roles=("defend", "explore", "science"),
                    source_motif_id=recalled.best_motif_id,
                    confidence=0.0,
                    vetoed_by_surprise=True,
                )

        # Anneal transfer blend by confidence and early-turn uncertainty
        blend = min(float(self.params.prior_blend), 0.75 * recalled.confidence)
        u_r = 1.0 / len(VARIANT_REGIMES)
        u_o = 1.0 / len(OPPONENT_ARCHETYPES)
        tempered_r = {
            r: (1.0 - blend) * u_r + blend * recalled.prior_regime_probs.get(r, u_r)
            for r in VARIANT_REGIMES
        }
        tempered_o = {
            o: (1.0 - blend) * u_o + blend * recalled.prior_opponent_probs.get(o, u_o)
            for o in OPPONENT_ARCHETYPES
        }

        # Convert recalled motif role advantages into impactful bounded boosts
        # centered around uniform so winning roles transfer meaningfully into EFE
        u_role = 1.0 / len(STRATEGIC_ROLES)
        boosts = {
            role: round(
                max(
                    -0.5,
                    min(
                        5.5,
                        recalled.confidence * 22.0 * (recalled.role_weights.get(role, u_role) - 0.72 * u_role),
                    ),
                ),
                4,
            )
            for role in STRATEGIC_ROLES
        }

        # Recommend discriminative epistemic probes when regime/opponent entropy is still elevated
        probes: list[str] = []
        if belief.regime_entropy_bits > 1.8:
            probes.extend(["science", "clean_pollution", "naval_explore"])
        if belief.opponent_entropy_bits > 1.4:
            probes.extend(["explore", "diplomacy"])

        self.hints_emitted += 1
        return StrategicTransferHint(
            prior_regime_probs=tempered_r,
            prior_opponent_probs=tempered_o,
            role_prior_boosts=boosts,
            probe_roles=tuple(dict.fromkeys(probes)),
            source_motif_id=recalled.best_motif_id,
            confidence=recalled.confidence,
            vetoed_by_surprise=False,
        )


__all__ = [
    "StrategicAnalogyTransfer",
    "StrategicTransferHint",
]
