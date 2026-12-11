"""Head-to-head ARC-AGI benchmark: Prometheus 5-pillar solver vs. Autoregressive baseline."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from ..harness.client import ModelClient
from .blanket import ArcTask, Grid, generate_arc_task, load_arc_directory
from .dsl import connected_components, grid_pixel_accuracy
from .memory import ArcAnalogyMemory
from .solver import ArcCognitiveSolver, ArcSolveResult, RawAutoregressiveArcBaseline


def _grade_predictions(task: ArcTask, preds: Sequence[Any]) -> tuple[bool, float]:
    assert task.test_outputs is not None
    if len(preds) != len(task.test_outputs):
        return (False, 0.0)
    exacts = [p == t for p, t in zip(preds, task.test_outputs)]
    pix = [grid_pixel_accuracy(p, t) for p, t in zip(preds, task.test_outputs)]
    return (all(exacts), sum(pix) / max(1, len(pix)))


def _grade_pass_at_2(task: ArcTask, res: ArcSolveResult) -> bool:
    """Official ARC-AGI pass@2 grading: every test input solved within its top-2 attempts."""
    assert task.test_outputs is not None
    if not res.predictions_top2 or len(res.predictions_top2) != len(task.test_outputs):
        ok1, _ = _grade_predictions(task, res.predictions)
        return ok1
    return all(
        any(cand == truth for cand in attempts[:2])
        for attempts, truth in zip(res.predictions_top2, task.test_outputs)
    )


def _task_content_hash(task: ArcTask) -> str:
    payload = {
        "train": [{"i": p.input, "o": p.output} for p in task.train],
        "test": list(task.test_inputs),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _has_uniform_divider(grid: Grid) -> bool:
    h, w = len(grid), len(grid[0])
    if h >= 3:
        for r in range(1, h - 1):
            if len(set(grid[r])) == 1 and grid[r][0] != 0:
                return True
    if w >= 3:
        for c in range(1, w - 1):
            col = {grid[r][c] for r in range(h)}
            if len(col) == 1 and next(iter(col)) != 0:
                return True
    return False


def _classify_training_task_bucket(task: ArcTask) -> str:
    """Categorise a training task's structural family (used ONLY on the training split)."""
    same_shape = all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0])
        for p in task.train
    )
    if any(_has_uniform_divider(p.input) for p in task.train):
        return "grid_dividers_or_panels"
    if same_shape:
        same_palette = all(
            {v for r in p.input for v in r} == {v for r in p.output for v in r}
            for p in task.train
        )
        multi_obj = any(len(connected_components(p.input)) >= 2 for p in task.train)
        if same_palette:
            return "same_shape_spatial_or_symmetry"
        return "same_shape_recolor_or_fill_multiobj" if multi_obj else "same_shape_recolor_or_fill"
    all_larger = all(
        len(p.output) >= len(p.input) and len(p.output[0]) >= len(p.input[0])
        for p in task.train
    )
    if all_larger:
        return "upscale_or_tiling"
    all_smaller = all(
        len(p.output) <= len(p.input) and len(p.output[0]) <= len(p.input[0])
        for p in task.train
    )
    if all_smaller:
        return "crop_extract_or_downsample"
    return "mixed_shape_transform"


def _save_atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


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


def _empty_llm_telemetry() -> dict[str, int]:
    return {
        "tasks_attempted": 0,
        "total_attempts": 0,
        "valid_programs": 0,
        "exact_solves_pass1": 0,
        "exact_solves_pass2": 0,
        "repaired_solves": 0,
        "client_errors": 0,
        "sandbox_errors": 0,
    }


def _accum_llm_telemetry(
    stats: dict[str, int], res: Any, *, ok1: bool, ok2: bool
) -> None:
    if res.llm_attempts > 0:
        stats["tasks_attempted"] += 1
        stats["total_attempts"] += int(res.llm_attempts)
        stats["valid_programs"] += int(getattr(res, "llm_valid_programs", 0))
        stats["client_errors"] += int(getattr(res, "llm_client_errors", 0))
        stats["sandbox_errors"] += int(res.sandbox_errors)
        if res.used_llm_synthesis:
            stats["exact_solves_pass1"] += int(ok1)
            stats["exact_solves_pass2"] += int(ok2)
            if ok1 and res.llm_repaired:
                stats["repaired_solves"] += 1


def run_official_arc_benchmark(
    *,
    train_dir: Path | str,
    eval_dir: Path | str,
    solver_factory: Callable[[ArcAnalogyMemory], ArcCognitiveSolver] | None = None,
    cold_solver_factory: Callable[[ArcAnalogyMemory], ArcCognitiveSolver] | None = None,
    llm_on_cold_eval: bool = False,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    include_eval: bool = True,
    checkpoint_path: Path | str | None = None,
    checkpoint_every: int = 25,
    on_progress: Callable[[str, int, int, dict[str, Any]], None] | None = None,
    label: str = "arc_agi1_official",
) -> dict[str, Any]:
    """Evaluate Prometheus on official ARC-AGI-1/2 JSON directories with strict split hygiene.

    - Cryptographically detects and excludes any cross-split content duplicates from
      training-memory absorption so zero test content leaks into held-out evaluation.
    - Computes detailed failure taxonomy STRICTLY on the ``training`` split ONLY
      (blind-evaluation firewall: ``evaluation`` emits aggregate metrics only).
    - Grades official ``pass@1`` and ``pass@2``, pixel accuracy, Cold vs. Wake-Sleep
      Hofstadter transfer speedup, Autoregressive baseline comparison, and full
      GPU/LLM synthesis telemetry.
    """
    t0 = time.time()
    train_tasks = load_arc_directory(train_dir, limit=train_limit)
    eval_tasks = load_arc_directory(eval_dir, limit=eval_limit) if include_eval else []

    eval_hashes = {_task_content_hash(t) for t in eval_tasks}
    excluded_train_dups = [t.task_id for t in train_tasks if _task_content_hash(t) in eval_hashes]
    excluded_set = set(excluded_train_dups)

    make_solver = solver_factory or (lambda mem: ArcCognitiveSolver(memory=mem, client=None))
    raw_baseline = RawAutoregressiveArcBaseline(client=None)

    report: dict[str, Any] = {
        "benchmark": label,
        "train_dir": str(train_dir),
        "eval_dir": str(eval_dir),
    }

    # 1. Training split evaluation + Wake-Sleep Hofstadter memory absorption (strictly excluding cross-split dups)
    wake_mem = ArcAnalogyMemory()
    train_solver = make_solver(wake_mem)
    tr_exact1 = 0
    tr_exact2 = 0
    tr_raw1 = 0
    tr_pix: list[float] = []
    tr_cands: list[int] = []
    tr_solved_ids: list[str] = []
    tr_llm = _empty_llm_telemetry()
    taxonomy: dict[str, dict[str, int]] = {}
    program_hist: dict[str, int] = {}

    for idx, t in enumerate(train_tasks, start=1):
        blanket = t.to_blanket()
        r_ok, _ = _grade_predictions(t, raw_baseline.solve(blanket))
        tr_raw1 += int(r_ok)

        allow_learn = t.task_id not in excluded_set
        res = train_solver.solve(blanket, learn=allow_learn)
        ok1, pa = _grade_predictions(t, res.predictions)
        ok2 = _grade_pass_at_2(t, res)
        tr_exact1 += int(ok1)
        tr_exact2 += int(ok2)
        tr_pix.append(pa)
        tr_cands.append(res.candidates_evaluated)
        _accum_llm_telemetry(tr_llm, res, ok1=ok1, ok2=ok2)
        if ok2:
            tr_solved_ids.append(t.task_id)
            program_hist[res.program_label] = program_hist.get(res.program_label, 0) + 1

        bucket = _classify_training_task_bucket(t)
        tb = taxonomy.setdefault(bucket, {"total": 0, "solved_pass1": 0, "solved_pass2": 0})
        tb["total"] += 1
        tb["solved_pass1"] += int(ok1)
        tb["solved_pass2"] += int(ok2)

        if checkpoint_every > 0 and (idx % checkpoint_every == 0 or idx == len(train_tasks)):
            snap = {
                "completed": idx,
                "total": len(train_tasks),
                "pass1": tr_exact1,
                "pass2": tr_exact2,
                "llm_telemetry": dict(tr_llm),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            if on_progress is not None:
                on_progress("training", idx, len(train_tasks), snap)
            if checkpoint_path is not None and idx < len(train_tasks):
                report["training_progress"] = snap
                _save_atomic_json(Path(checkpoint_path), report)

    # Sleep compression pass if supported by memory
    sleep_stats: dict[str, Any] = {}
    if hasattr(wake_mem, "sleep_compress"):
        sleep_stats = wake_mem.sleep_compress()  # type: ignore[attr-defined]

    n_tr = max(1, len(train_tasks))
    train_summary = {
        "n_tasks": len(train_tasks),
        "excluded_cross_split_dups": excluded_train_dups,
        "autoregressive_pass1": tr_raw1,
        "autoregressive_pass1_rate": round(tr_raw1 / n_tr, 4),
        "prometheus_pass1": tr_exact1,
        "prometheus_pass1_rate": round(tr_exact1 / n_tr, 4),
        "prometheus_pass2": tr_exact2,
        "prometheus_pass2_rate": round(tr_exact2 / n_tr, 4),
        "mean_pixel_accuracy": round(sum(tr_pix) / n_tr, 4),
        "mean_candidates": round(sum(tr_cands) / n_tr, 2),
        "motifs_learned": len(wake_mem.motifs),
        "sleep_compression": sleep_stats,
        "llm_telemetry": tr_llm,
        "taxonomy_training_only": taxonomy,
        "top_solved_programs": sorted(program_hist.items(), key=lambda kv: -kv[1])[:20],
        "elapsed_sec": round(time.time() - t0, 1),
    }

    report.pop("training_progress", None)
    report["training"] = train_summary
    if checkpoint_path is not None:
        _save_atomic_json(Path(checkpoint_path), report)

    # 2. Blind Evaluation split (STRICTLY read-only learn=False, aggregate metrics only!)
    if include_eval and eval_tasks:
        t_ev = time.time()
        warm_solver = make_solver(wake_mem)
        if cold_solver_factory is not None:
            cold_solver = cold_solver_factory(ArcAnalogyMemory())
        elif llm_on_cold_eval:
            cold_solver = make_solver(ArcAnalogyMemory())
        else:
            # Avoid running duplicate GPU LLM calls on the cold reference baseline
            cold_solver = ArcCognitiveSolver(
                memory=ArcAnalogyMemory(),
                client=None,
                max_compose_depth=warm_solver.max_compose_depth,
                beam_width=warm_solver.beam_width,
                analogy_top_k=warm_solver.analogy_top_k,
                analogy_min_similarity=warm_solver.analogy_min_similarity,
                enable_llm_synthesis=False,
                policy=warm_solver.policy,
            )
        ev_raw1 = 0
        ev_cold1 = 0
        ev_cold2 = 0
        ev_cold_cands: list[int] = []
        ev_warm1 = 0
        ev_warm2 = 0
        ev_warm_pix: list[float] = []
        ev_warm_cands: list[int] = []
        ev_analogy_hits = 0
        ev_llm = _empty_llm_telemetry()

        for idx, t in enumerate(eval_tasks, start=1):
            blanket = t.to_blanket()
            r_ok, _ = _grade_predictions(t, raw_baseline.solve(blanket))
            ev_raw1 += int(r_ok)

            c_res = cold_solver.solve(blanket, learn=False)
            c_ok1, _ = _grade_predictions(t, c_res.predictions)
            c_ok2 = _grade_pass_at_2(t, c_res)
            ev_cold1 += int(c_ok1)
            ev_cold2 += int(c_ok2)
            ev_cold_cands.append(c_res.candidates_evaluated)

            w_res = warm_solver.solve(blanket, learn=False)
            w_ok1, w_pa = _grade_predictions(t, w_res.predictions)
            w_ok2 = _grade_pass_at_2(t, w_res)
            ev_warm1 += int(w_ok1)
            ev_warm2 += int(w_ok2)
            ev_warm_pix.append(w_pa)
            ev_warm_cands.append(w_res.candidates_evaluated)
            ev_analogy_hits += int(w_res.used_analogy_hit)
            _accum_llm_telemetry(ev_llm, w_res, ok1=w_ok1, ok2=w_ok2)

            if checkpoint_every > 0 and (idx % checkpoint_every == 0 or idx == len(eval_tasks)):
                snap = {
                    "completed": idx,
                    "total": len(eval_tasks),
                    "pass1": ev_warm1,
                    "pass2": ev_warm2,
                    "analogy_hits": ev_analogy_hits,
                    "llm_telemetry": dict(ev_llm),
                    "elapsed_sec": round(time.time() - t_ev, 1),
                }
                if on_progress is not None:
                    on_progress("evaluation_blind", idx, len(eval_tasks), snap)
                if checkpoint_path is not None and idx < len(eval_tasks):
                    report["evaluation_progress"] = snap
                    _save_atomic_json(Path(checkpoint_path), report)

        n_ev = max(1, len(eval_tasks))
        cold_mc = sum(ev_cold_cands) / n_ev
        warm_mc = sum(ev_warm_cands) / n_ev
        report.pop("evaluation_progress", None)
        report["evaluation_blind"] = {
            "n_tasks": len(eval_tasks),
            "autoregressive_pass1": ev_raw1,
            "autoregressive_pass1_rate": round(ev_raw1 / n_ev, 4),
            "prometheus_cold_pass1": ev_cold1,
            "prometheus_cold_pass1_rate": round(ev_cold1 / n_ev, 4),
            "prometheus_cold_pass2": ev_cold2,
            "prometheus_cold_pass2_rate": round(ev_cold2 / n_ev, 4),
            "prometheus_cold_mean_candidates": round(cold_mc, 2),
            "prometheus_transfer_pass1": ev_warm1,
            "prometheus_transfer_pass1_rate": round(ev_warm1 / n_ev, 4),
            "prometheus_transfer_pass2": ev_warm2,
            "prometheus_transfer_pass2_rate": round(ev_warm2 / n_ev, 4),
            "prometheus_transfer_mean_pixel_accuracy": round(sum(ev_warm_pix) / n_ev, 4),
            "prometheus_transfer_mean_candidates": round(warm_mc, 2),
            "transfer_analogy_hits": ev_analogy_hits,
            "transfer_search_speedup_x": round(cold_mc / max(1e-6, warm_mc), 2),
            "llm_telemetry": ev_llm,
            "elapsed_sec": round(time.time() - t_ev, 1),
        }

    report["total_elapsed_sec"] = round(time.time() - t0, 1)
    if checkpoint_path is not None:
        _save_atomic_json(Path(checkpoint_path), report)
    return report


__all__ = ["run_arc_benchmark", "run_official_arc_benchmark"]
