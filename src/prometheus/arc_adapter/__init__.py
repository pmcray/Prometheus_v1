"""ARC-AGI cognitive adapter for Prometheus v1 (Workstream 1)."""

from .benchmark import run_arc_benchmark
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
from .memory import ArcAnalogyMemory, ArcMotif, extract_arc_structural_signature
from .solver import (
    ArcCognitiveSolver,
    ArcSolveResult,
    RawAutoregressiveArcBaseline,
    validate_arc_python_program,
)

__all__ = [
    "ARC_PROCEDURAL_FAMILIES",
    "ArcAnalogyMemory",
    "ArcCognitiveSolver",
    "ArcMotif",
    "ArcPair",
    "ArcProgram",
    "ArcProgramEvaluation",
    "ArcSolveResult",
    "ArcTask",
    "Grid",
    "RawAutoregressiveArcBaseline",
    "RestrictedArcTask",
    "UNARY_PRIMITIVES",
    "connected_components",
    "extract_arc_structural_signature",
    "generate_arc_task",
    "grid_pixel_accuracy",
    "grid_to_list",
    "load_arc_directory",
    "load_arc_json",
    "normalize_grid",
    "run_arc_benchmark",
    "score_program_mdl",
    "validate_arc_python_program",
]
