"""Hegemon testbed integration for Prometheus v1 (Stage 1 + Stage 2).

Stage 1 (Governance & Self-Improvement Infrastructure):
  - ``HegemonReplayAuditBackend`` (in ``prometheus.governor.audit_backend``)
  - :class:`LoadedHegemonHarness`, :func:`load_hegemon_harness`, :func:`validate_hegemon_code_artifact`
  - :func:`build_hegemon_baseline_bundle`, :class:`HegemonAshbyProposer`, :class:`HegemonMultiGenRunner`

Stage 2 (Ultraintelligence Cognitive Core on Hegemon):
  - :class:`RestrictedHegemonWorld` (immutable fog-of-war Markov blanket)
  - :class:`StrategicActiveInference` (Friston EFE over 8 Phase-8 regimes × 5 opponent archetypes)
  - :class:`StrategicAssemblyMemory` (Good's MDL motif memory)
  - :class:`StrategicAnalogyTransfer` (Hofstadter cross-variant transfer + anti-dogmatism veto)
  - :class:`HegemonCognitiveAgent`, :func:`run_hegemon_episode`, :func:`run_hegemon_shift_benchmark`
"""

from .blanket import (
    RestrictedHegemonWorld,
    StrategicAction,
    StrategicContract,
    StrategicObservation,
    StrategicWorldView,
    classify_action_role,
    extract_strategic_observation,
)
from .cognitive_agent import (
    HegemonCognitiveAgent,
    HegemonEpisodeResult,
    HegemonTournamentPlayer,
    HegemonTurnSession,
    load_scenario_contract,
    resolve_scenario_path,
    run_hegemon_episode,
    run_hegemon_shift_benchmark,
)
from .gauntlet import (
    ALL_PHASE8_VARIANTS,
    ALL_SCENARIOS,
    HEGEMON_PUBLISHED_SCENARIO_BASELINES,
    format_hegemon_gauntlet_markdown,
    run_hegemon_experience_learning_curve,
    run_hegemon_long_horizon_gauntlet,
)
from .harness import (
    HEGEMON_EVALUATOR_TEMPLATES,
    HEGEMON_PROMPT_TEMPLATES,
    HEGEMON_TOOL_TEMPLATES,
    HegemonParams,
    LoadedHegemonHarness,
    build_hegemon_strategy_synthesis_messages,
    load_hegemon_harness,
    serialize_hegemon_harness,
    validate_hegemon_code_artifact,
)
from .inference import (
    OPPONENT_ARCHETYPES,
    STRATEGIC_ROLES,
    VARIANT_REGIMES,
    RoleEFEScore,
    StrategicActiveInference,
    StrategicBelief,
)
from .memory import (
    MotifRecallResult,
    StrategicAssemblyMemory,
    StrategicMotif,
    extract_structural_signature,
)
from .metrics import COMPOSITE_METRIC_VERSION, hegemon_composite_score
from .runner import (
    HegemonAshbyProposer,
    HegemonCandidateEvaluation,
    HegemonMultiGenConfig,
    HegemonMultiGenRunner,
    build_hegemon_baseline_bundle,
    evaluate_hegemon_audit_seeds,
    evaluate_hegemon_transfer_suite,
    write_hegemon_audit_claims,
)
from .transfer import StrategicAnalogyTransfer, StrategicTransferHint

__all__ = [
    "ALL_PHASE8_VARIANTS",
    "ALL_SCENARIOS",
    "COMPOSITE_METRIC_VERSION",
    "HEGEMON_EVALUATOR_TEMPLATES",
    "HEGEMON_PROMPT_TEMPLATES",
    "HEGEMON_PUBLISHED_SCENARIO_BASELINES",
    "HEGEMON_TOOL_TEMPLATES",
    "HegemonAshbyProposer",
    "HegemonCandidateEvaluation",
    "HegemonCognitiveAgent",
    "HegemonEpisodeResult",
    "HegemonMultiGenConfig",
    "HegemonMultiGenRunner",
    "HegemonParams",
    "HegemonTournamentPlayer",
    "HegemonTurnSession",
    "LoadedHegemonHarness",
    "MotifRecallResult",
    "OPPONENT_ARCHETYPES",
    "RestrictedHegemonWorld",
    "RoleEFEScore",
    "STRATEGIC_ROLES",
    "StrategicAction",
    "StrategicActiveInference",
    "StrategicAnalogyTransfer",
    "StrategicAssemblyMemory",
    "StrategicBelief",
    "StrategicContract",
    "StrategicMotif",
    "StrategicObservation",
    "StrategicTransferHint",
    "StrategicWorldView",
    "VARIANT_REGIMES",
    "build_hegemon_baseline_bundle",
    "build_hegemon_strategy_synthesis_messages",
    "classify_action_role",
    "evaluate_hegemon_audit_seeds",
    "evaluate_hegemon_transfer_suite",
    "extract_strategic_observation",
    "extract_structural_signature",
    "format_hegemon_gauntlet_markdown",
    "hegemon_composite_score",
    "load_hegemon_harness",
    "load_scenario_contract",
    "resolve_scenario_path",
    "run_hegemon_episode",
    "run_hegemon_experience_learning_curve",
    "run_hegemon_long_horizon_gauntlet",
    "run_hegemon_shift_benchmark",
    "serialize_hegemon_harness",
    "validate_hegemon_code_artifact",
    "write_hegemon_audit_claims",
]
