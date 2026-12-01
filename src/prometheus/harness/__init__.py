"""Prometheus harness: model client, prompt templates and episode runner."""

from .client import ModelClient, ModelClientError
from .episode import EpisodeResult, run_episode
from .prompt import build_messages
from .prover import (
    GOEDEL_V2_USER_TEMPLATE,
    PROVER_SYSTEM_PROMPT,
    REPAIR_USER_TEMPLATE,
    ProverResult,
    build_prover_messages,
    resolve_prompt_style,
    run_prover_episode,
    validate_prover_source,
)

__all__ = [
    "GOEDEL_V2_USER_TEMPLATE",
    "PROVER_SYSTEM_PROMPT",
    "REPAIR_USER_TEMPLATE",
    "ModelClient",
    "ModelClientError",
    "EpisodeResult",
    "ProverResult",
    "build_prover_messages",
    "resolve_prompt_style",
    "run_episode",
    "run_prover_episode",
    "validate_prover_source",
    "build_messages",
]
