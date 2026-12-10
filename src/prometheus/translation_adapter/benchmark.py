"""Head-to-head Structural Translation benchmark: Prometheus MDL/Analogy vs. Autoregressive baseline."""

from __future__ import annotations

from typing import Any, Sequence

from ..harness.client import ModelClient
from .grammar import TranslationTask, generate_translation_suite, token_accuracy
from .solver import (
    RawAutoregressiveTranslationBaseline,
    TranslationAnalogyMemory,
    TranslationCognitiveSolver,
)


def run_translation_benchmark(
    *,
    tasks: Sequence[TranslationTask] | None = None,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Compare Autoregressive baseline vs. Prometheus-Translation across compositional & 1911-register tasks."""
    suite = list(tasks) if tasks is not None else generate_translation_suite()
    raw_base = RawAutoregressiveTranslationBaseline(client=client)
    mem = TranslationAnalogyMemory()
    prom = TranslationCognitiveSolver(memory=mem)

    total_sents = 0
    raw_exact = 0
    raw_tok_accs: list[float] = []
    prom_exact = 0
    prom_tok_accs: list[float] = []
    analogy_tasks = 0
    per_task: list[dict[str, Any]] = []

    for task in suite:
        assert task.test_outputs is not None
        blanket = task.to_blanket()
        r_preds = raw_base.solve(blanket)
        p_res = prom.solve(blanket, learn=True)
        if p_res.used_analogy_order:
            analogy_tasks += 1

        t_raw_ex = 0
        t_prom_ex = 0
        for rp, pp, truth in zip(r_preds, p_res.predictions, task.test_outputs):
            total_sents += 1
            truth_l = truth.lower()
            if rp.lower() == truth_l:
                raw_exact += 1
                t_raw_ex += 1
            if pp.lower() == truth_l:
                prom_exact += 1
                t_prom_ex += 1
            raw_tok_accs.append(token_accuracy(rp, truth_l))
            prom_tok_accs.append(token_accuracy(pp, truth_l))

        n_t = max(1, len(task.test_outputs))
        per_task.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "n_test": len(task.test_outputs),
                "autoregressive_exact": round(t_raw_ex / n_t, 4),
                "prometheus_exact": round(t_prom_ex / n_t, 4),
                "mdl_bits": p_res.mdl_bits,
                "used_analogy_order": p_res.used_analogy_order,
                "mean_uncertainty_bits": p_res.mean_uncertainty_bits,
            }
        )

    n = max(1, total_sents)
    return {
        "benchmark": "structural_translation_vs_autoregressive",
        "mode": "live_llm" if client is not None else "offline_deterministic",
        "n_tasks": len(suite),
        "n_eval_sentences": total_sents,
        "motifs_learned": len(mem.motifs),
        "analogy_transfer_tasks": analogy_tasks,
        "autoregressive_exact_rate": round(raw_exact / n, 4),
        "autoregressive_token_acc": round(sum(raw_tok_accs) / n, 4),
        "prometheus_transfer_exact_rate": round(prom_exact / n, 4),
        "prometheus_transfer_token_acc": round(sum(prom_tok_accs) / n, 4),
        "exact_gain_over_autoregressive": round((prom_exact - raw_exact) / n, 4),
        "per_task": per_task,
    }


__all__ = ["run_translation_benchmark"]
