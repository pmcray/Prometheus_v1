"""Structural Translation & Compositional Grammar Induction adapter for Prometheus v1 (Workstream 3)."""

from .benchmark import run_translation_benchmark
from .grammar import (
    CompositionalGrammar,
    ParallelExample,
    RestrictedTranslationTask,
    TranslationTask,
    generate_translation_suite,
    token_accuracy,
    tokenize,
)
from .solver import (
    RawAutoregressiveTranslationBaseline,
    TranslationAnalogyMemory,
    TranslationCognitiveSolver,
    TranslationMotif,
    TranslationSolveResult,
)

__all__ = [
    "CompositionalGrammar",
    "ParallelExample",
    "RawAutoregressiveTranslationBaseline",
    "RestrictedTranslationTask",
    "TranslationAnalogyMemory",
    "TranslationCognitiveSolver",
    "TranslationMotif",
    "TranslationSolveResult",
    "TranslationTask",
    "generate_translation_suite",
    "run_translation_benchmark",
    "token_accuracy",
    "tokenize",
]
