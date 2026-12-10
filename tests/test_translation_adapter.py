"""Tests for Structural Translation & Compositional Grammar Induction adapter (Workstream 3)."""

from __future__ import annotations

import pytest

from prometheus.translation_adapter import (
    TranslationAnalogyMemory,
    TranslationCognitiveSolver,
    generate_translation_suite,
    run_translation_benchmark,
)


def test_translation_blanket_denies_test_outputs_and_mutation():
    task = generate_translation_suite()[0]
    blanket = task.to_blanket()
    assert len(blanket.train) >= 6
    assert len(blanket.test_inputs) >= 3
    with pytest.raises(AttributeError):
        _ = blanket.test_outputs
    with pytest.raises(AttributeError):
        _ = blanket.family
    with pytest.raises(AttributeError):
        blanket.task_id = "tampered"


def test_translation_solver_beats_autoregressive_on_compositional_morph_and_1911_register():
    rep = run_translation_benchmark()
    assert rep["n_tasks"] == 5
    assert rep["prometheus_transfer_exact_rate"] == 1.0, f"per_task={rep['per_task']}"
    assert rep["autoregressive_exact_rate"] < 0.25
    assert rep["exact_gain_over_autoregressive"] > 0.75
    assert rep["analogy_transfer_tasks"] >= 1
    assert rep["motifs_learned"] >= 2


def test_translation_solver_flags_oov_uncertainty():
    task = generate_translation_suite()[0]
    solver = TranslationCognitiveSolver(memory=TranslationAnalogyMemory())
    gram, _ = solver.induce_grammar(task.train)
    out, unc, unknowns = gram.translate("kora blarg mekt")
    assert "blarg" in unknowns
    assert unc > 0.5
    assert "scholar" in out and "studies" in out
