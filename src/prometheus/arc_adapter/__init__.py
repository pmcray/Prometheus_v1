"""ARC-AGI cognitive adapter for Prometheus v1 (Workstream 1)."""

from .benchmark import run_arc_benchmark, run_arc_wake_sleep_learning_curve, run_official_arc_benchmark
from .blanket import (
    ARC_PROCEDURAL_FAMILIES,
    ArcPair,
    ArcTask,
    Grid,
    RestrictedArcTask,
    generate_arc_task,
    grid_to_list,
    load_arc_directory,
    load_arc_json,
    normalize_grid,
)
from .dsl import (
    UNARY_PRIMITIVES,
    ArcProgram,
    ArcProgramEvaluation,
    connected_components,
    grid_pixel_accuracy,
    score_program_mdl,
)
from .governed_runner import (
    ArcHarnessParams,
    LoadedArcHarness,
    load_arc_harness,
    run_governed_arc_campaign,
    serialize_arc_harness,
)
from .memory import ArcAnalogyMemory, ArcMotif, extract_arc_structural_signature
from .solver import (
    ARC_SANDBOX_HELPER_DEFS,
    ArcCognitiveSolver,
    ArcSolveResult,
    RawAutoregressiveArcBaseline,
    extract_arc_python_source,
    format_grid_compact,
    normalize_arc_python_source,
    validate_arc_python_program,
)

__all__ = [
    "ARC_PROCEDURAL_FAMILIES",
    "ARC_SANDBOX_HELPER_DEFS",
    "ArcAnalogyMemory",
    "ArcCognitiveSolver",
    "ArcHarnessParams",
    "ArcMotif",
    "ArcPair",
    "ArcProgram",
    "ArcProgramEvaluation",
    "ArcSolveResult",
    "ArcTask",
    "Grid",
    "LoadedArcHarness",
    "RawAutoregressiveArcBaseline",
    "RestrictedArcTask",
    "UNARY_PRIMITIVES",
    "connected_components",
    "extract_arc_python_source",
    "extract_arc_structural_signature",
    "format_grid_compact",
    "generate_arc_task",
    "grid_pixel_accuracy",
    "grid_to_list",
    "load_arc_directory",
    "load_arc_harness",
    "load_arc_json",
    "normalize_arc_python_source",
    "normalize_grid",
    "run_arc_benchmark",
    "run_arc_wake_sleep_learning_curve",
    "run_governed_arc_campaign",
    "run_official_arc_benchmark",
    "score_program_mdl",
    "serialize_arc_harness",
    "validate_arc_python_program",
]
