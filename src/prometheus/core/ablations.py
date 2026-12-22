"""Principle-level ablation configuration and runner (G0 Track 1.5 / Audit I-9).

Allows cleanly toggling each claimed cognitive principle — Good's MDL memory,
Hofstadter transfer, Friston epistemic active inference, Stafford Beer's VSM,
and (in Hegemon) hand-written Civ tactical rules — to measure each component's
exact empirical contribution with 95% bootstrap confidence intervals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AblationConfig:
    """Toggle switches for isolating each principle in controlled ablations."""

    use_memory: bool = True
    use_transfer: bool = True
    use_epistemic: bool = True
    use_vsm: bool = True
    use_hand_rules: bool = True
    use_mcts: bool | None = None

    def label(self) -> str:
        off = []
        if not self.use_memory:
            off.append("no_memory")
        if not self.use_transfer:
            off.append("no_transfer")
        if not self.use_epistemic:
            off.append("no_epistemic")
        if not self.use_vsm:
            off.append("no_vsm")
        if not self.use_hand_rules:
            off.append("no_hand_rules")
        if self.use_mcts is False:
            off.append("no_mcts")
        return "full" if not off else "+".join(off)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ABLATION = AblationConfig()

__all__ = ["AblationConfig", "DEFAULT_ABLATION"]
