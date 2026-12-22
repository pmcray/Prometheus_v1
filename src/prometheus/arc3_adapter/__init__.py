"""Interactive ARC-AGI-3 unknown-rule game adapter for Prometheus v1."""

from .agent import Arc3ActiveInferenceAgent, Arc3EpisodeResult, Arc3MechanicMemory
from .baselines import (
    Arc3AutoregressiveTransformer,
    Arc3TransformerStats,
    InteractiveArc3LLMArm,
)
from .blanket import ARC3_ACTIONS, Arc3EnvView, Arc3Frame, Grid, RestrictedArc3Env
from .games import ARC3_FAMILIES, Arc3Game, Arc3GameSpec

__all__ = [
    "ARC3_ACTIONS",
    "ARC3_FAMILIES",
    "Arc3ActiveInferenceAgent",
    "Arc3AutoregressiveTransformer",
    "Arc3EnvView",
    "Arc3EpisodeResult",
    "Arc3Frame",
    "Arc3Game",
    "Arc3GameSpec",
    "Arc3MechanicMemory",
    "Arc3TransformerStats",
    "Grid",
    "InteractiveArc3LLMArm",
    "RestrictedArc3Env",
]
