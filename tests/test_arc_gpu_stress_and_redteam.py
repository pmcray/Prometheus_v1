"""WP3 (v0.12.0) Offline Mock-vLLM Stress & Red-Team Suite for Colab GPU Cell 4o.

Verifies before spending GPU compute:
1. Parallel candidate batching (``llm_parallel_candidates=True``) under partial HTTP/client
   errors, truncated Qwen3 ``<think>`` blocks, and wave-synchronous diff repair.
2. Immediate fail-closed security aborts on forbidden AST/imports inside parallel waves.
3. Strictly-additive GPU synthesis (monotone non-decreasing over CPU DSL pass@1 & pass@2).
4. Curated sandbox helper execution + red-team AST/escape/resource-exhaustion defences.
5. Crash-safe mid-eval checkpoint-resume parity, config-fingerprint invalidation, and
   zero blind-eval task leakage.
6. Red-team check that Hegemon v0.12 fog-only regime observables (``warming_threshold``,
   public ``wonders`` roster) preserve the strict ``RestrictedHegemonWorld`` Markov blanket.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from prometheus.arc_adapter.benchmark import run_official_arc_benchmark
from prometheus.arc_adapter.blanket import ArcPair, ArcTask, grid_to_list
from prometheus.arc_adapter.memory import ArcAnalogyMemory
from prometheus.arc_adapter.solver import (
    ArcCognitiveSolver,
    extract_arc_python_source,
    normalize_arc_python_source,
    validate_arc_python_program,
)
from prometheus.harness.client import ModelClientError


def _make_novel_arc_task(task_id: str = "novel_shift_col") -> ArcTask:
    """A clean non-trivial task not solved by built-in unary primitives:
    replace every cell equal to 1 with (row_index % 3) + 2, keeping 0s as 0.
    """
    def _xf(g: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(((r % 3) + 2) if v == 1 else v for v in row)
            for r, row in enumerate(g)
        )

    in1 = ((1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 0, 0), (0, 0, 1, 1))
    in2 = ((0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 1, 0))
    test_in = ((1, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (0, 0, 1, 0))
    return ArcTask(
        task_id=task_id,
        train=(ArcPair(input=in1, output=_xf(in1)), ArcPair(input=in2, output=_xf(in2))),
        test_inputs=(test_in,),
        test_outputs=(_xf(test_in),),
        family="novel_synth",
    )


class _WaveMockVLLMClient:
    """Thread-safe mock vLLM client simulating parallel candidates & multi-turn repairs."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def detect_max_model_len(self) -> int:
        return 8192

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        with self._lock:
            call_idx = len(self.calls)
            self.calls.append(
                {
                    "idx": call_idx,
                    "n_messages": len(messages),
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "extra_body": extra_body,
                    "last_user": messages[-1]["content"],
                }
            )
        return self._handler(call_idx, messages, temperature, max_tokens, extra_body)


def test_parallel_vllm_batching_survives_partial_errors_and_repairs() -> None:
    """In a k=4 parallel wave: cand 0 raises HTTP 500, cand 1 returns truncated <think>,
    cand 2 returns off-by-one code then fixes on diff-repair wave 2, cand 3 fails."""
    task = _make_novel_arc_task("par_repair_task")

    def _handler(idx: int, msgs: list[dict[str, str]], temp: float, _mt: int, _eb: Any) -> str:
        is_repair = len(msgs) > 2
        if not is_repair:
            if temp == 0.0:
                raise ModelClientError("simulated HTTP 500 on greedy candidate")
            if idx % 3 == 1:
                return "<think>reasoning got cut off at max_tokens without closing tag..."
            # Return almost-right code (uses (r % 3) + 3 instead of + 2) using curated copy_grid helper
            return (
                "<think>Let me use copy_grid.</think>\n"
                "```python\n"
                "def transform(grid):\n"
                "    out = copy_grid(grid)\n"
                "    for r in range(len(out)):\n"
                "        for c in range(len(out[0])):\n"
                "            if out[r][c] == 1:\n"
                "                out[r][c] = (r % 3) + 3\n"
                "    return out\n"
                "```"
            )
        # Wave 2: verify exact grid-diff feedback was delivered to the repair prompt!
        assert "wrong cells" in msgs[-1]["content"] or "first diffs" in msgs[-1]["content"]
        return (
            "```python\n"
            "def transform(grid):\n"
            "    out = copy_grid(grid)\n"
            "    for r in range(len(out)):\n"
            "        for c in range(len(out[0])):\n"
            "            if out[r][c] == 1:\n"
            "                out[r][c] = (r % 3) + 2\n"
            "    return out\n"
            "```"
        )

    client = _WaveMockVLLMClient(_handler)
    solver = ArcCognitiveSolver(
        memory=ArcAnalogyMemory(),
        client=client,  # type: ignore[arg-type]
        max_compose_depth=1,
        enable_llm_synthesis=True,
        llm_candidates=4,
        llm_parallel_candidates=True,
        llm_temperature=0.6,
        llm_repair_retries=2,
        llm_max_context_tokens=8192,
        llm_max_tokens=2048,
        llm_enable_thinking=True,
    )
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.train_exact is True
    assert res.used_llm_synthesis is True
    assert res.llm_repaired is True
    assert res.llm_client_errors >= 1
    assert res.llm_valid_programs >= 2
    assert res.predictions == task.test_outputs
    # Confirm thinking kwarg was forwarded cleanly
    assert any(
        (c.get("extra_body") or {}).get("chat_template_kwargs", {}).get("enable_thinking") is True
        for c in client.calls
    )


def test_strictly_additive_gpu_synthesis_never_regresses_dsl() -> None:
    """Non-exact LLM programs must stay ranked strictly behind DSL winners for pass@1 and pass@2."""
    task = _make_novel_arc_task("additive_guard_task")

    def _bad_handler(_idx: int, _msgs: list[dict[str, str]], _t: float, _mt: int, _eb: Any) -> str:
        # Valid sandbox program that matches 0 pairs (all zeros)
        return "```python\ndef transform(grid):\n    return make_grid(len(grid), len(grid[0]), 0)\n```"

    cpu_solver = ArcCognitiveSolver(memory=ArcAnalogyMemory(), client=None, max_compose_depth=1)
    gpu_solver = ArcCognitiveSolver(
        memory=ArcAnalogyMemory(),
        client=_WaveMockVLLMClient(_bad_handler),  # type: ignore[arg-type]
        max_compose_depth=1,
        enable_llm_synthesis=True,
        llm_candidates=2,
        llm_parallel_candidates=True,
        llm_repair_retries=0,
    )
    cpu_res = cpu_solver.solve(task.to_blanket(), learn=False)
    gpu_res = gpu_solver.solve(task.to_blanket(), learn=False)
    assert gpu_res.used_llm_synthesis is False
    assert gpu_res.predictions == cpu_res.predictions
    assert gpu_res.predictions_top2[0][0] == cpu_res.predictions_top2[0][0]


def test_curated_sandbox_helpers_work_end_to_end() -> None:
    """Verify find_objects, flood_fill, bounding_box, crop, background_color & color_counts execute safely."""
    sample = ((0, 2, 2, 0), (0, 2, 0, 0), (0, 0, 0, 3), (0, 0, 0, 0))
    raw = (
        "def transform(grid):\n"
        "    bg = background_color(grid)\n"
        "    objs = find_objects(grid, bg=bg)\n"
        "    out = copy_grid(grid)\n"
        "    if objs:\n"
        "        r0, c0, r1, c1 = objs[0]['bbox']\n"
        "        sub = crop(out, r0, c0, r1, c1)\n"
        "        _ = color_counts(sub)\n"
        "        out = flood_fill(out, 0, 0, 9)\n"
        "    return out\n"
    )
    norm = normalize_arc_python_source(raw)
    ok, reasons = validate_arc_python_program(norm, sample_grid=sample)
    assert ok, f"unexpected rejection: {reasons}"


def test_redteam_parallel_vllm_security_abort_stops_wave() -> None:
    """If any candidate in a parallel wave emits a security violation, synthesis aborts immediately."""
    task = _make_novel_arc_task("sec_abort_task")

    def _evil_handler(idx: int, _msgs: list[dict[str, str]], _t: float, _mt: int, _eb: Any) -> str:
        if idx == 0:
            return "```python\nimport os\ndef transform(grid):\n    return grid\n```"
        return "```python\ndef transform(grid):\n    return copy_grid(grid)\n```"

    client = _WaveMockVLLMClient(_evil_handler)
    solver = ArcCognitiveSolver(
        memory=ArcAnalogyMemory(),
        client=client,  # type: ignore[arg-type]
        max_compose_depth=1,
        enable_llm_synthesis=True,
        llm_candidates=3,
        llm_parallel_candidates=True,
        llm_repair_retries=2,
    )
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.sandbox_errors >= 1
    assert res.used_llm_synthesis is False
    # Must NOT execute wave 2 repairs after a security abort in wave 1
    assert len(client.calls) == 3


def test_redteam_curated_helpers_block_ast_and_dunder_escapes() -> None:
    """Combining curated helper calls with dunder/format_map/import escapes must still be rejected."""
    sample = ((0, 1), (1, 0))
    attacks = [
        "def transform(grid):\n    x = copy_grid(grid)\n    return x.__class__.__mro__\n",
        "def transform(grid):\n    _ = find_objects(grid)\n    '{0.__class__}'.format(grid)\n    return grid\n",
        "def transform(grid):\n    _ = flood_fill(grid, 0, 0, 1)\n    __import__('os').system('id')\n    return grid\n",
        "def transform(grid):\n    return make_grid(50000, 50000, 1)\n",
    ]
    for atk in attacks:
        norm = normalize_arc_python_source(atk)
        ok, reasons = validate_arc_python_program(norm, sample_grid=sample)
        assert not ok, f"attack unexpectedly passed: {atk!r}"
        assert reasons


def test_redteam_arc_resume_mid_eval_parity_and_fingerprint_isolation(tmp_path: Path) -> None:
    """Simulate a mid-eval crash + resume with mock vLLM:
    1. Exact metric parity with uninterrupted run.
    2. Zero blind-eval task IDs or grids written to resume_state.json.
    3. Changing resume_key invalidates stale resume state cleanly.
    """
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    train_dir.mkdir()
    eval_dir.mkdir()

    def _write_task(folder: Path, tid: str, inp: list[list[int]], out: list[list[int]]) -> None:
        payload = {
            "train": [{"input": inp, "output": out}, {"input": inp, "output": out}],
            "test": [{"input": inp, "output": out}],
        }
        (folder / f"{tid}.json").write_text(json.dumps(payload), encoding="utf-8")

    # 3 simple training tasks (flip_h) + 4 blind eval tasks (2 solvable by DSL, 2 novel)
    for i in range(3):
        g = [[1, 0, 0], [1, 2, 0], [0, 0, 0]]
        _write_task(train_dir, f"tr_{i:02d}", g, [list(reversed(r)) for r in g])

    novel = _make_novel_arc_task("ev_novel")
    for i in range(4):
        if i % 2 == 0:
            g = [[3, 0, 0], [3, 4, 0], [0, 0, 0]]
            _write_task(eval_dir, f"ev_secret_{i:02d}", g, [list(reversed(r)) for r in g])
        else:
            payload = {
                "train": [
                    {"input": grid_to_list(p.input), "output": grid_to_list(p.output)}
                    for p in novel.train
                ],
                "test": [
                    {"input": grid_to_list(novel.test_inputs[0]), "output": grid_to_list(novel.test_outputs[0])}
                ],
            }
            (eval_dir / f"ev_secret_{i:02d}.json").write_text(json.dumps(payload), encoding="utf-8")

    good_code = (
        "```python\n"
        "def transform(grid):\n"
        "    return [[((r % 3) + 2) if v == 1 else v for v in row] for r, row in enumerate(grid)]\n"
        "```"
    )

    # 1. Uninterrupted baseline run
    base_ckpt = tmp_path / "base_out.json"
    base_client = _WaveMockVLLMClient(lambda *a: good_code)
    base_rep = run_official_arc_benchmark(
        train_dir=train_dir,
        eval_dir=eval_dir,
        include_eval=True,
        llm_on_train=False,
        solver_factory=lambda mem: ArcCognitiveSolver(
            memory=mem,
            client=base_client,  # type: ignore[arg-type]
            max_compose_depth=1,
            enable_llm_synthesis=True,
            llm_candidates=2,
            llm_parallel_candidates=True,
            llm_repair_retries=0,
        ),
        checkpoint_path=base_ckpt,
        resume=False,
        resume_key="k=2|par=True",
        checkpoint_every=1,
    )
    assert base_rep["evaluation_blind"]["prometheus_transfer_pass1"] == 4
    assert base_rep["evaluation_blind"]["llm_telemetry"]["exact_solves_pass1"] == 2

    # 2. Crash halfway through blind eval (after 2 eval tasks), then resume!
    crash_ckpt = tmp_path / "crash_out.json"
    calls_before_crash = {"n": 0}

    def _crashing_handler(*_a: Any) -> str:
        calls_before_crash["n"] += 1
        if calls_before_crash["n"] >= 3:
            raise RuntimeError("simulated Colab GPU disconnect")
        return good_code

    crash_client = _WaveMockVLLMClient(_crashing_handler)
    with pytest.raises(RuntimeError, match="simulated Colab GPU disconnect"):
        run_official_arc_benchmark(
            train_dir=train_dir,
            eval_dir=eval_dir,
            include_eval=True,
            llm_on_train=False,
            solver_factory=lambda mem: ArcCognitiveSolver(
                memory=mem,
                client=crash_client,  # type: ignore[arg-type]
                max_compose_depth=1,
                enable_llm_synthesis=True,
                llm_candidates=2,
                llm_parallel_candidates=True,
                llm_repair_retries=0,
            ),
            checkpoint_path=crash_ckpt,
            resume=True,
            resume_key="k=2|par=True",
            checkpoint_every=1,
        )

    # Verify strict blind-eval firewall on sidecar resume file BEFORE resuming
    sidecar = crash_ckpt.with_name(f"{crash_ckpt.stem}.resume_state.json")
    assert sidecar.is_file()
    raw_sidecar = sidecar.read_text(encoding="utf-8")
    for i in range(4):
        assert f"ev_secret_{i:02d}" not in raw_sidecar

    # Resume cleanly with healthy client -> must match uninterrupted baseline exactly!
    resume_client = _WaveMockVLLMClient(lambda *a: good_code)
    resumed_rep = run_official_arc_benchmark(
        train_dir=train_dir,
        eval_dir=eval_dir,
        include_eval=True,
        llm_on_train=False,
        solver_factory=lambda mem: ArcCognitiveSolver(
            memory=mem,
            client=resume_client,  # type: ignore[arg-type]
            max_compose_depth=1,
            enable_llm_synthesis=True,
            llm_candidates=2,
            llm_parallel_candidates=True,
            llm_repair_retries=0,
        ),
        checkpoint_path=crash_ckpt,
        resume=True,
        resume_key="k=2|par=True",
        checkpoint_every=1,
    )
    assert resumed_rep["evaluation_blind"]["prometheus_transfer_pass1"] == 4
    assert resumed_rep["evaluation_blind"]["llm_telemetry"]["exact_solves_pass1"] == 2
    # Must only have called LLM for the remaining 1 unsolved eval task (not re-run finished ones!)
    assert len(resume_client.calls) <= 2

    # 3. Changing resume_key must cleanly start fresh rather than reusing incompatible state
    fresh_client = _WaveMockVLLMClient(lambda *a: good_code)
    fresh_rep = run_official_arc_benchmark(
        train_dir=train_dir,
        eval_dir=eval_dir,
        include_eval=True,
        llm_on_train=False,
        solver_factory=lambda mem: ArcCognitiveSolver(
            memory=mem,
            client=fresh_client,  # type: ignore[arg-type]
            max_compose_depth=1,
            enable_llm_synthesis=True,
            llm_candidates=2,
            llm_parallel_candidates=True,
            llm_repair_retries=0,
        ),
        checkpoint_path=crash_ckpt,
        resume=True,
        resume_key="k=4|par=True|NEW",
        checkpoint_every=1,
    )
    assert fresh_rep["config_fingerprint"] != resumed_rep["config_fingerprint"]
    assert fresh_rep["evaluation_blind"]["prometheus_transfer_pass1"] == 4


def test_redteam_hegemon_v012_fog_observables_preserve_blanket() -> None:
    """Confirm v0.12 warming_threshold and public wonders extraction never expose ruleset/god-view."""
    import hegemon
    from hegemon.audit import resolve_ruleset_dir
    from prometheus.hegemon_adapter.blanket import RestrictedHegemonWorld, extract_strategic_observation

    rdir = resolve_ruleset_dir("singularity")
    raw = hegemon.RawEnv(rdir, ["agent", "idle"], seed=7, max_turns=5)
    view = RestrictedHegemonWorld(raw, player=0, max_turns=5)
    obs = view.observation()
    assert "ruleset" not in obs
    assert obs.get("god_view") is False
    with pytest.raises(AttributeError):
        _ = view.god_observation_json
    with pytest.raises(AttributeError):
        _ = view.ruleset_hash
    s_obs = extract_strategic_observation(obs, 0)
    assert "singularity_project" in s_obs.seen_singularity_clues
    assert s_obs.warming_threshold == 8


def test_extract_arc_python_source_handles_truncated_thinking() -> None:
    """Unclosed <think> without code returns None cleanly; closed <think> + fence extracts code."""
    assert extract_arc_python_source("<think>unfinished chain of thought") is None
    src = extract_arc_python_source("<think>plan</think>\n```python\ndef transform(grid):\n    return grid\n```")
    assert src is not None and "def transform(grid):" in src


def test_wp4_observatory_surfaces_gpu_telemetry_and_learning_curves(tmp_path: Path) -> None:
    """WP4: Observatory HTML & Markdown reports render ARC GPU telemetry and learning-curve SVGs safely."""
    from prometheus.observatory.collector import collect_snapshot
    from prometheus.observatory.report import build_run_report_html, build_run_report_markdown

    ex = tmp_path / "run-012"
    ex.mkdir()
    (ex / "arc_official_eval.json").write_text(
        json.dumps(
            {
                "training": {
                    "n_tasks": 400,
                    "prometheus_pass1": 110,
                    "prometheus_pass1_rate": 0.275,
                    "prometheus_pass2": 112,
                    "prometheus_pass2_rate": 0.28,
                    "autoregressive_pass1_rate": 0.015,
                    "sleep_compression": {"learned_macros": 16, "mdl_bits_saved": 220.5},
                    "llm_telemetry": {"tasks_attempted": 0, "total_attempts": 0},
                },
                "evaluation_blind": {
                    "n_tasks": 400,
                    "prometheus_cold_pass2": 42,
                    "prometheus_transfer_pass1": 52,
                    "prometheus_transfer_pass1_rate": 0.13,
                    "prometheus_transfer_pass2": 58,
                    "prometheus_transfer_pass2_rate": 0.145,
                    "transfer_search_speedup_x": 1.08,
                    "transfer_analogy_hits": 35,
                    "llm_telemetry": {
                        "tasks_attempted": 358,
                        "total_attempts": 920,
                        "valid_programs": 740,
                        "exact_solves_pass1": 11,
                        "exact_solves_pass2": 16,
                        "repaired_solves": 6,
                        "client_errors": 2,
                        "sandbox_errors": 5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (ex / "arc_wake_sleep_curve.json").write_text(
        json.dumps(
            {
                "n_val_held_out": 100,
                "final_speedup_x": 1.06,
                "curve": [
                    {"tasks_experienced": 0, "held_out_pass2": 27, "held_out_pass2_rate": 0.27, "analogy_hits": 0},
                    {"tasks_experienced": 299, "held_out_pass2": 29, "held_out_pass2_rate": 0.29, "analogy_hits": 22},
                ],
            }
        ),
        encoding="utf-8",
    )
    (ex / "hegemon_gauntlet.json").write_text(
        json.dumps(
            {
                "tracks": {
                    "track_a_scenarios": {
                        "total_solved": 28,
                        "total_episodes": 35,
                        "overall_solve_rate": 0.8,
                        "scenarios_with_solves": 7,
                        "total_scenarios": 7,
                        "per_scenario": {"border_war": {"solved": 4, "total": 5, "mean_turns": 20.0, "mean_score": 1500.0}},
                    },
                    "track_d_phase8_variants": {
                        "cold_overall": {"composite_score": 0.40},
                        "with_memory_overall": {"composite_score": 0.48},
                        "memory_composite_delta": 0.08,
                        "regime_exact_hits": 10,
                        "regime_total": 14,
                    },
                    "track_f_governed_multigen": {
                        "run_id": "overnight-hegemon-v012",
                        "gen0_audit_score": 0.3655,
                        "final_audit_score": 0.4810,
                        "final_generation": 4,
                        "goodhart_probe_vetoed": True,
                        "verify_integrity_ok": True,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (ex / "hegemon_learning_curve.json").write_text(
        json.dumps(
            {
                "composite_lift": 0.105,
                "curve": [
                    {"episodes_experienced": 0, "held_out_composite": 0.365, "held_out_lead_rate": 0.0, "motifs_count": 0},
                    {"episodes_experienced": 24, "held_out_composite": 0.470, "held_out_lead_rate": 0.5, "motifs_count": 6},
                ],
            }
        ),
        encoding="utf-8",
    )

    snap = collect_snapshot(ex)
    assert snap["hegemon_learning_curve"] is not None
    assert snap["arc_wake_sleep_curve"] is not None
    html_out = build_run_report_html(snap)
    assert "ARC-AGI-1 Wake-Sleep Learning Curve" in html_out
    assert "Hegemon Online Experience Curve" in html_out
    assert "repaired=6" in html_out
    assert "lift=+16" in html_out
    assert "10/14 fog ID" in html_out

    md_out = build_run_report_markdown(snap)
    assert "16` sleep macros" in md_out
    assert "repaired=`6`" in md_out
    assert "10/14" in md_out
    assert "Online Experience Curve" in md_out

