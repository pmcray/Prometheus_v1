"""Head-to-head ARC-AGI benchmark: Prometheus 5-pillar solver vs. Autoregressive baseline."""

from __future__ import annotations

from typing import Any, Sequence

from ..harness.client import ModelClient
from .blanket import ArcTask, generate_arc_task
from .dsl import grid_pixel_accuracy
from .memory import ArcAnalogyMemory
from .solver import ArcCognitiveSolver, RawAutoregressiveArcBaseline


def _grade_predictions(task: ArcTask, preds: Sequence[Any]) -> tuple[bool, float]:
    assert task.test_outputs is not None
    if len(preds) != len(task.test_outputs):
        return (False, 0.0)
    exacts = [p == t for p, t in zip(preds, task.test_outputs)]
    pix = [grid_pixel_accuracy(p, t) for p, t in zip(preds, task.test_outputs)]
    return (all(exacts), sum(pix) / max(1, len(pix)))


def run_arc_benchmark(
    *,
    train_seeds: Sequence[int] = tuple(range(100, 116)),
    eval_seeds: Sequence[int] = tuple(range(200, 216)),
    tasks: Sequence[ArcTask] | None = None,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Benchmark Prometheus-ARC (cold vs. Hofstadter transfer memory) vs. Autoregressive baseline.

    1. Populates ``ArcAnalogyMemory`` on ``train_seeds`` (strictly disjoint from ``eval_seeds``).
    2. Evaluates three arms read-only (``learn=False``) on held-out ``eval_seeds`` (or *tasks*):
       - ``autoregressive_baseline`` (pure token/pixel predictor or raw LLM direct grid output)
       - ``prometheus_cold`` (MDL + Friston + Ashby without prior motif memory)
       - ``prometheus_transfer`` (MDL + Friston + Hofstadter Analogy Memory + Ashby)
    """
    eval_tasks = list(tasks) if tasks is not None else [generate_arc_task(s) for s in eval_seeds]

    # Pre-train Hofstadter/MDL analogy memory on strictly disjoint training tasks
    mem = ArcAnalogyMemory()
    trainer = ArcCognitiveSolver(memory=mem, client=None)
    for s in train_seeds:
        t = generate_arc_task(s)
        trainer.solve(t.to_blanket(), learn=True)

    raw_baseline = RawAutoregressiveArcBaseline(client=client)
    prom_cold = ArcCognitiveSolver(memory=ArcAnalogyMemory(), client=client)
    prom_transfer = ArcCognitiveSolver(memory=mem, client=client)

    raw_exact = 0
    raw_pix: list[float] = []
    cold_exact = 0
    cold_pix: list[float] = []
    cold_cands: list[int] = []
    tr_exact = 0
    tr_pix: list[float] = []
    tr_cands: list[int] = []
    tr_hits = 0
    tr_mdl: list[float] = []
    per_family: dict[str, dict[str, Any]] = {}

    for t in eval_tasks:
        blanket = t.to_blanket()
        r_preds = raw_baseline.solve(blanket)
        r_ok, r_pa = _grade_predictions(t, r_preds)
        raw_exact += int(r_ok)
        raw_pix.append(r_pa)

        c_res = prom_cold.solve(blanket, learn=False)
        c_ok, c_pa = _grade_predictions(t, c_res.predictions)
        cold_exact += int(c_ok)
        cold_pix.append(c_pa)
        cold_cands.append(c_res.candidates_evaluated)

        t_res = prom_transfer.solve(blanket, learn=False)
        t_ok, t_pa = _grade_predictions(t, t_res.predictions)
        tr_exact += int(t_ok)
        tr_pix.append(t_pa)
        tr_cands.append(t_res.candidates_evaluated)
        tr_hits += int(t_res.used_analogy_hit)
        tr_mdl.append(t_res.total_mdl_bits)

        fb = per_family.setdefault(
            t.family,
            {"tasks": 0, "raw_exact": 0, "prometheus_exact": 0, "analogy_hits": 0},
        )
        fb["tasks"] += 1
        fb["raw_exact"] += int(r_ok)
        fb["prometheus_exact"] += int(t_ok)
        fb["analogy_hits"] += int(t_res.used_analogy_hit)

    n = max(1, len(eval_tasks))
    cold_mean_c = sum(cold_cands) / n
    tr_mean_c = sum(tr_cands) / n
    speedup = round(cold_mean_c / max(1e-6, tr_mean_c), 2)

    return {
        "benchmark": "arc_agi_vs_autoregressive",
        "mode": "live_llm" if client is not None else "offline_deterministic",
        "n_train_tasks": len(train_seeds),
        "n_eval_tasks": len(eval_tasks),
        "motifs_learned": len(mem.motifs),
        "autoregressive_exact_rate": round(raw_exact / n, 4),
        "autoregressive_pixel_acc": round(sum(raw_pix) / n, 4),
        "prometheus_cold_exact_rate": round(cold_exact / n, 4),
        "prometheus_cold_pixel_acc": round(sum(cold_pix) / n, 4),
        "prometheus_cold_mean_candidates": round(cold_mean_c, 2),
        "prometheus_transfer_exact_rate": round(tr_exact / n, 4),
        "prometheus_transfer_pixel_acc": round(sum(tr_pix) / n, 4),
        "prometheus_transfer_mean_candidates": round(tr_mean_c, 2),
        "prometheus_transfer_analogy_hit_rate": round(tr_hits / n, 4),
        "transfer_search_speedup_x": speedup,
        "exact_gain_over_autoregressive": round((tr_exact - raw_exact) / n, 4),
        "mean_mdl_bits": round(sum(tr_mdl) / n, 3),
        "per_family": per_family,
    }


__all__ = ["run_arc_benchmark"]
