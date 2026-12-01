"""Hidden-Law Lab: procedurally generated finite worlds with secret algebraic laws."""

from .laws import LAWS, evaluate_laws
from .lean_layer import (
    BatchVerifyResult,
    PROVER_LEAN_TOOLCHAIN,
    assemble_world_proof_file,
    batch_lean_source,
    clear_lake_env_cache,
    extract_theorem_blocks,
    lake_lean_path,
    mathlib_available,
    prover_lean_project_dir,
    setup_prover_project,
    verify_lean_source,
    verify_world,
    verify_world_batch,
    world_lean_source,
    world_lean_theorem_sources,
)
from .world import HiddenLawWorld

__all__ = [
    "BatchVerifyResult",
    "HiddenLawWorld",
    "LAWS",
    "PROVER_LEAN_TOOLCHAIN",
    "assemble_world_proof_file",
    "batch_lean_source",
    "clear_lake_env_cache",
    "evaluate_laws",
    "extract_theorem_blocks",
    "lake_lean_path",
    "mathlib_available",
    "prover_lean_project_dir",
    "setup_prover_project",
    "verify_world",
    "verify_world_batch",
    "verify_lean_source",
    "world_lean_source",
    "world_lean_theorem_sources",
]
