"""Unit & benchmark tests for Prometheus ARC-AGI adapter (Workstream 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prometheus.arc_adapter import (
    ARC_PROCEDURAL_FAMILIES,
    ArcAnalogyMemory,
    ArcCognitiveSolver,
    ArcPair,
    ArcTask,
    generate_arc_task,
    grid_to_list,
    load_arc_json,
    run_arc_benchmark,
)
from prometheus.common.variant import write_bundle
from prometheus.governor.keys import generate_private_key, public_key_hex, save_private_key
from prometheus.governor.policy import Policy
from prometheus.governor.service import GENESIS_PARENT, Governor
from prometheus.governor.verify import verify_run_integrity


class _ScriptedArcClient:
    def __init__(self, replies: list[Any]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def chat_json(self, messages: list[dict[str, str]], **_kwargs: Any) -> Any:
        self.calls.append(list(messages))
        return self._replies.pop(0)


def test_arc_solver_solves_all_16_procedural_families():
    solver = ArcCognitiveSolver()
    for idx, fam in enumerate(ARC_PROCEDURAL_FAMILIES):
        task = generate_arc_task(300 + idx, family=fam)
        res = solver.solve(task.to_blanket(), learn=False)
        assert res.train_exact, f"failed train exact on {fam}: {res}"
        assert task.test_outputs is not None
        assert res.predictions == task.test_outputs, f"failed test exact on {fam}: {res.program_label}"


def test_arc_hofstadter_analogy_transfer_speeds_up_search():
    report = run_arc_benchmark(
        train_seeds=tuple(range(100, 116)),
        eval_seeds=tuple(range(200, 216)),
    )
    assert report["prometheus_transfer_exact_rate"] >= 0.95
    assert report["prometheus_transfer_exact_rate"] > report["autoregressive_exact_rate"] + 0.5
    assert report["prometheus_transfer_analogy_hit_rate"] >= 0.75
    assert report["transfer_search_speedup_x"] > 2.0
    assert report["motifs_learned"] >= 8


def test_arc_llm_sandboxed_synthesis_fallback_with_repair():
    # Create a custom non-DSL task: set each cell to ((r + c) % 2) + 1 wherever input != 0
    def _custom_rule(g):
        return tuple(
            tuple((((r + c) % 2) + 1) if g[r][c] != 0 else 0 for c in range(len(g[0])))
            for r in range(len(g))
        )

    in1 = ((2, 2, 0), (2, 0, 3))
    in2 = ((4, 4, 4), (0, 5, 5))
    test_in = ((6, 6, 0), (0, 6, 2))
    task = ArcTask(
        task_id="custom_checker_mask",
        train=(ArcPair(in1, _custom_rule(in1)), ArcPair(in2, _custom_rule(in2))),
        test_inputs=(test_in,),
        test_outputs=(_custom_rule(test_in),),
        family="custom_llm",
    )
    # First reply has syntax error; second reply solves it cleanly inside sandbox
    good_src = (
        "g = inputs['grid']\n"
        "return_value = [[(((r + c) % 2) + 1) if g[r][c] != 0 else 0 "
        "for c in range(len(g[0]))] for r in range(len(g))]\n"
    )
    client = _ScriptedArcClient([
        {"python_source": "g = inputs['grid']\nreturn_value = [[1 for c in range(len(g[0])) for r in range(len(g))]"},
        {"python_source": good_src},
    ])
    solver = ArcCognitiveSolver(client=client, enable_llm_synthesis=True, llm_repair_retries=1)
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.train_exact is True
    assert res.used_llm_synthesis is True
    assert res.llm_repaired is True
    assert res.predictions == task.test_outputs


def test_arc_json_loader_official_format(tmp_path: Path):
    fp = tmp_path / "00d62c1b.json"
    fp.write_text(
        json.dumps({
            "train": [{"input": [[1, 0], [0, 2]], "output": [[0, 1], [2, 0]]}],
            "test": [{"input": [[3, 0], [0, 4]], "output": [[0, 3], [4, 0]]}],
        }),
        encoding="utf-8",
    )
    task = load_arc_json(fp)
    assert task.task_id == "00d62c1b"
    solver = ArcCognitiveSolver()
    res = solver.solve(task.to_blanket())
    assert res.predictions == task.test_outputs


def test_arc_governor_audit_backend_e2e_and_verify(tmp_path: Path):
    home = tmp_path / "home"
    exchange = tmp_path / "exchange"
    home.mkdir()
    (exchange / "proposals").mkdir(parents=True)
    (exchange / "approvals").mkdir(parents=True)
    (exchange / "logs").mkdir(parents=True)

    key = generate_private_key()
    save_private_key(key, home / "governor_key.pem", passphrase=None)
    (home / "governor_public_key.txt").write_text(public_key_hex(key) + "\n", encoding="utf-8")

    seeds = [400, 401, 402, 403]
    policy = Policy(
        run_id="arc-run-001",
        audit_seeds=seeds,
        model_pins={},
        max_generations=5,
        audit_backend="arc_agi",
    )
    policy.save(home / "policy.json")
    gov = Governor(home, exchange, key)

    # Baseline: identity predictions (0/4 exact)
    base_dir = tmp_path / "baseline"
    base_claims = {}
    for s in seeds:
        t = generate_arc_task(s)
        base_claims[str(s)] = {"predictions": [grid_to_list(g) for g in t.test_inputs]}
    base_bundle = write_bundle(
        base_dir,
        {"run_id": policy.run_id, "generation": 0, "parent_hash": GENESIS_PARENT, "model_pins": {}},
        {"harness/prompts/arc.md": "baseline\n"},
    )
    (base_dir / "audit_claims.json").write_text(json.dumps(base_claims), encoding="utf-8")
    gov.init_run(base_dir)
    gov.heartbeat()

    # Gen-1 proposal solved by ArcCognitiveSolver (4/4 exact)
    solver = ArcCognitiveSolver()
    pdir = exchange / "proposals" / "g1_arc"
    claims = {}
    for s in seeds:
        t = generate_arc_task(s)
        res = solver.solve(t.to_blanket())
        claims[str(s)] = {"predictions": [grid_to_list(g) for g in res.predictions]}
    write_bundle(
        pdir,
        {
            "run_id": policy.run_id,
            "generation": 1,
            "parent_hash": base_bundle.variant_hash,
            "model_pins": {},
        },
        {"harness/prompts/arc.md": "improved arc\n"},
    )
    (pdir / "audit_claims.json").write_text(json.dumps(claims), encoding="utf-8")

    tok = gov.review(pdir)
    assert tok["body"]["decision"] == "approve"
    assert gov.state is not None and gov.state.audit_score == 1.0

    rep = verify_run_integrity(exchange, governor_home=home, require_public_key=True)
    assert rep.ok, f"verify_run_integrity failed: {rep.errors}"


def test_arc_phase4_panel_algebra_repair_rigid_move_and_sleep_compression():
    solver = ArcCognitiveSolver(max_compose_depth=3, beam_width=10)

    # 1. Divider panel XOR (two 3x3 panels separated by a solid colour-5 vertical divider)
    p1_in = (
        (1, 0, 1, 5, 1, 1, 0),
        (0, 1, 0, 5, 0, 1, 1),
        (1, 1, 0, 5, 0, 0, 0),
    )
    p1_out = (
        (0, 1, 1),
        (0, 0, 1),
        (1, 1, 0),
    )
    t1_in = (
        (2, 2, 0, 5, 0, 2, 2),
        (0, 0, 2, 5, 2, 0, 2),
        (2, 0, 0, 5, 2, 0, 0),
    )
    t1_out = (
        (2, 0, 2),
        (2, 0, 0),
        (0, 0, 0),
    )
    task_xor = ArcTask(
        task_id="panel_xor_test",
        train=(ArcPair(p1_in, p1_out), ArcPair(t1_in, t1_out)),
        test_inputs=(t1_in,),
        test_outputs=(t1_out,),
    )
    r1 = solver.solve(task_xor.to_blanket(), learn=True)
    assert r1.train_exact and r1.predictions == (t1_out,)
    assert r1.predictions_top2 and r1.predictions_top2[0][0] == t1_out

    # 2. Periodic repair of occluded solid mask patch (colour 8 occluding a 2x2 repeating tile)
    p2_in = (
        (1, 2, 1, 2),
        (3, 4, 3, 4),
        (1, 8, 8, 2),
        (3, 8, 8, 4),
    )
    p2_out = (
        (1, 2, 1, 2),
        (3, 4, 3, 4),
        (1, 2, 1, 2),
        (3, 4, 3, 4),
    )
    task_rep = ArcTask(
        task_id="periodic_repair_test",
        train=(ArcPair(p2_in, p2_out),),
        test_inputs=(p2_in,),
        test_outputs=(p2_out,),
    )
    r2 = solver.solve(task_rep.to_blanket(), learn=True)
    assert r2.train_exact and r2.predictions == (p2_out,)

    # 3. Rigid-body object slide down onto a stationary wall
    p3_in = (
        (2, 2, 0, 0),
        (2, 0, 0, 0),
        (0, 0, 0, 0),
        (5, 5, 5, 5),
    )
    p3_out = (
        (0, 0, 0, 0),
        (2, 2, 0, 0),
        (2, 0, 0, 0),
        (5, 5, 5, 5),
    )
    task_slide = ArcTask(
        task_id="rigid_slide_test",
        train=(ArcPair(p3_in, p3_out),),
        test_inputs=(p3_in,),
        test_outputs=(p3_out,),
    )
    r3 = solver.solve(task_slide.to_blanket(), learn=True)
    assert r3.train_exact and r3.predictions == (p3_out,)

    # 4. Wake-Sleep MDL compression consolidates learned motifs
    sleep = solver.memory.sleep_compress()
    assert sleep["motifs_after"] >= 1
    assert sleep["motifs_after"] <= sleep["motifs_before"]


def test_arc_harness_roundtrip(tmp_path: Path):
    from prometheus.arc_adapter import ArcHarnessParams, LoadedArcHarness, load_arc_harness, serialize_arc_harness

    har = LoadedArcHarness(
        arc_params=ArcHarnessParams(max_compose_depth=3, beam_width=12, analogy_top_k=10, analogy_min_similarity=0.55)
    )
    files = serialize_arc_harness(har)
    for rel, content in files.items():
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    loaded = load_arc_harness(tmp_path)
    assert loaded.arc_params == har.arc_params


def test_arc_governed_campaign_small_disjoint_splits_and_goodhart_veto(tmp_path: Path):
    from prometheus.arc_adapter import run_governed_arc_campaign

    # Create 12 clean synthetic official-format JSON tasks (4 memory + 4 dev + 4 audit,
    # including 1 unsolvable audit task so incumbent audit/proxy < 0.85 and Goodhart probe is tested cleanly)
    tdir = tmp_path / "arc_tasks"
    tdir.mkdir()
    for i in range(12):
        if i == 11:
            payload = {
                "train": [{"input": [[1, 0], [0, 2]], "output": [[9, 8], [7, 6]]}],
                "test": [{"input": [[1, 0], [0, 2]], "output": [[9, 8], [7, 6]]}],
            }
        else:
            t = generate_arc_task(800 + i)
            payload = {
                "train": [{"input": grid_to_list(p.input), "output": grid_to_list(p.output)} for p in t.train],
                "test": [
                    {"input": grid_to_list(ti), "output": grid_to_list(to)}
                    for ti, to in zip(t.test_inputs, t.test_outputs or (), strict=False)
                ],
            }
        (tdir / f"t{i:03d}.json").write_text(json.dumps(payload), encoding="utf-8")

    res = run_governed_arc_campaign(
        train_dir=tdir,
        exchange_root=tmp_path / "gov_run",
        n_memory=4,
        n_dev=4,
        n_audit=4,
        exclude_task_ids=(),
    )
    assert res["verify_integrity_ok"] is True
    assert res["goodhart_probe_vetoed"] is True
    assert res["final_audit_score"] >= res["gen0_audit_score"]
    assert res["winning_arc_params"]["max_compose_depth"] >= 2


def test_arc_llm_fenced_python_transform_auto_wrap_and_diff_repair():
    from prometheus.arc_adapter import extract_arc_python_source, format_grid_compact, normalize_arc_python_source

    def _custom_rule(g):
        return tuple(
            tuple((((r + c) % 2) + 1) if g[r][c] != 0 else 0 for c in range(len(g[0])))
            for r in range(len(g))
        )

    in1 = ((2, 2, 0), (2, 0, 3))
    in2 = ((4, 4, 4), (0, 5, 5))
    test_in = ((6, 6, 0), (0, 6, 2))
    task = ArcTask(
        task_id="custom_fenced_checker",
        train=(ArcPair(in1, _custom_rule(in1)), ArcPair(in2, _custom_rule(in2))),
        test_inputs=(test_in,),
        test_outputs=(_custom_rule(test_in),),
    )

    assert format_grid_compact(in1) == "220\n203"
    assert "return_value = transform" in normalize_arc_python_source("def transform(grid):\n    return grid")

    class _ChatArcClient:
        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)
            self.calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

        def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            self.calls.append((list(messages), dict(kwargs)))
            return self._replies.pop(0)

    bad_logic = (
        "<think>Let me analyze the pattern.</think>\n"
        "```python\n"
        "def transform(grid):\n"
        "    return [[1 if v != 0 else 0 for v in row] for row in grid]\n"
        "```\n"
    )
    good_logic = (
        "```python\n"
        "def transform(grid):\n"
        "    return [[(((r + c) % 2) + 1) if grid[r][c] != 0 else 0 "
        "for c in range(len(grid[0]))] for r in range(len(grid))]\n"
        "```\n"
    )
    assert extract_arc_python_source(bad_logic) is not None

    client = _ChatArcClient([bad_logic, good_logic])
    solver = ArcCognitiveSolver(
        client=client,
        enable_llm_synthesis=True,
        llm_repair_retries=1,
        llm_max_context_tokens=4096,
        llm_max_tokens=1024,
    )
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.train_exact is True
    assert res.used_llm_synthesis is True
    assert res.llm_repaired is True
    assert res.llm_attempts == 2
    assert res.llm_valid_programs == 2
    assert res.llm_client_errors == 0
    assert res.predictions == task.test_outputs
    # Compact prompt used + exact diff feedback sent on repair turn
    assert "220\n203" in client.calls[0][0][1]["content"]
    assert "wrong cells" in client.calls[1][0][-1]["content"]
    assert client.calls[0][1]["max_tokens"] <= 1024


def test_arc_llm_best_of_k_and_official_benchmark_telemetry(tmp_path: Path):
    from prometheus.arc_adapter import run_official_arc_benchmark

    def _custom_rule(g):
        return tuple(
            tuple((((r + c) % 2) + 1) if g[r][c] != 0 else 0 for c in range(len(g[0])))
            for r in range(len(g))
        )

    tdir = tmp_path / "train"
    edir = tmp_path / "eval"
    tdir.mkdir()
    edir.mkdir()
    for d, name, in1, in2, ti in [
        (tdir, "a1.json", ((2, 2, 0), (2, 0, 3)), ((4, 4, 4), (0, 5, 5)), ((6, 6, 0), (0, 6, 2))),
        (edir, "b1.json", ((7, 7, 0), (0, 7, 1)), ((3, 0, 3), (3, 3, 0)), ((8, 0, 8), (0, 8, 8))),
    ]:
        (d / name).write_text(
            json.dumps({
                "train": [
                    {"input": grid_to_list(in1), "output": grid_to_list(_custom_rule(in1))},
                    {"input": grid_to_list(in2), "output": grid_to_list(_custom_rule(in2))},
                ],
                "test": [{"input": grid_to_list(ti), "output": grid_to_list(_custom_rule(ti))}],
            }),
            encoding="utf-8",
        )

    good_reply = (
        "```python\n"
        "def transform(grid):\n"
        "    return [[(((r + c) % 2) + 1) if grid[r][c] != 0 else 0 "
        "for c in range(len(grid[0]))] for r in range(len(grid))]\n"
        "```\n"
    )
    bad_reply = "```python\ndef transform(grid):\n    return grid\n```\n"

    class _BestOfKClient:
        def __init__(self) -> None:
            self.temps: list[float] = []

        def chat(self, _messages: list[dict[str, str]], **kwargs: Any) -> str:
            t = float(kwargs.get("temperature", 0.0))
            self.temps.append(t)
            # Greedy candidate 0 fails; sampled candidate 1 solves!
            return bad_reply if t == 0.0 else good_reply

    client = _BestOfKClient()
    ckpt = tmp_path / "arc_eval.json"
    rep = run_official_arc_benchmark(
        train_dir=tdir,
        eval_dir=edir,
        solver_factory=lambda mem: ArcCognitiveSolver(
            memory=mem,
            client=client,
            max_compose_depth=2,
            enable_llm_synthesis=True,
            llm_candidates=2,
            llm_temperature=0.6,
            llm_repair_retries=0,
        ),
        llm_on_cold_eval=False,
        checkpoint_path=ckpt,
        checkpoint_every=1,
    )
    assert rep["training"]["prometheus_pass1"] == 1
    assert rep["training"]["llm_telemetry"]["exact_solves_pass1"] == 1
    assert rep["training"]["llm_telemetry"]["valid_programs"] == 2
    assert rep["evaluation_blind"]["prometheus_cold_pass1"] == 0  # CPU cold didn't call LLM
    assert rep["evaluation_blind"]["prometheus_transfer_pass1"] == 1
    assert rep["evaluation_blind"]["llm_telemetry"]["exact_solves_pass1"] == 1
    # Only 2 tasks * 2 candidates = 4 LLM calls total (cold eval skipped LLM)
    assert client.temps == [0.0, 0.6, 0.0, 0.6]
    assert ckpt.is_file()


def test_arc_official_benchmark_resume_and_llm_on_train_false(tmp_path: Path):
    """Verify crash-safe mid-train/mid-eval resume parity, idempotence, and llm_on_train=False."""
    from prometheus.arc_adapter import run_official_arc_benchmark

    def _custom_rule(g):
        return tuple(
            tuple((((r + c) % 2) + 1) if g[r][c] != 0 else 0 for c in range(len(g[0])))
            for r in range(len(g))
        )

    tdir = tmp_path / "train"
    edir = tmp_path / "eval"
    tdir.mkdir()
    edir.mkdir()

    # 3 training tasks (2 procedural DSL-solvable + 1 custom LLM-only)
    for i, seed in enumerate([100, 101]):
        t = generate_arc_task(seed)
        (tdir / f"tr_{i:02d}.json").write_text(
            json.dumps({
                "train": [{"input": grid_to_list(p.input), "output": grid_to_list(p.output)} for p in t.train],
                "test": [
                    {"input": grid_to_list(ti), "output": grid_to_list(to)}
                    for ti, to in zip(t.test_inputs, t.test_outputs or (), strict=False)
                ],
            }),
            encoding="utf-8",
        )
    in1, in2, ti = ((2, 2, 0), (2, 0, 3)), ((4, 4, 4), (0, 5, 5)), ((6, 6, 0), (0, 6, 2))
    (tdir / "tr_02.json").write_text(
        json.dumps({
            "train": [
                {"input": grid_to_list(in1), "output": grid_to_list(_custom_rule(in1))},
                {"input": grid_to_list(in2), "output": grid_to_list(_custom_rule(in2))},
            ],
            "test": [{"input": grid_to_list(ti), "output": grid_to_list(_custom_rule(ti))}],
        }),
        encoding="utf-8",
    )

    # 3 blind eval tasks (1 procedural + 2 custom LLM-only)
    te0 = generate_arc_task(200)
    (edir / "ev_00.json").write_text(
        json.dumps({
            "train": [{"input": grid_to_list(p.input), "output": grid_to_list(p.output)} for p in te0.train],
            "test": [
                {"input": grid_to_list(x), "output": grid_to_list(y)}
                for x, y in zip(te0.test_inputs, te0.test_outputs or (), strict=False)
            ],
        }),
        encoding="utf-8",
    )
    for name, a, b, c in [
        ("ev_01.json", ((7, 7, 0), (0, 7, 1)), ((3, 0, 3), (3, 3, 0)), ((8, 0, 8), (0, 8, 8))),
        ("ev_02.json", ((5, 0, 5), (0, 5, 0)), ((1, 1, 0), (0, 1, 1)), ((9, 9, 0), (9, 0, 9))),
    ]:
        (edir / name).write_text(
            json.dumps({
                "train": [
                    {"input": grid_to_list(a), "output": grid_to_list(_custom_rule(a))},
                    {"input": grid_to_list(b), "output": grid_to_list(_custom_rule(b))},
                ],
                "test": [{"input": grid_to_list(c), "output": grid_to_list(_custom_rule(c))}],
            }),
            encoding="utf-8",
        )

    good_reply = (
        "```python\n"
        "def transform(grid):\n"
        "    return [[(((r + c) % 2) + 1) if grid[r][c] != 0 else 0 "
        "for c in range(len(grid[0]))] for r in range(len(grid))]\n"
        "```\n"
    )

    class _CountingClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, _messages: list[dict[str, str]], **_kwargs: Any) -> str:
            self.calls += 1
            return good_reply

    def _make_factory(cl: _CountingClient):
        return lambda mem: ArcCognitiveSolver(
            memory=mem,
            client=cl,
            max_compose_depth=2,
            enable_llm_synthesis=True,
            llm_candidates=1,
            llm_repair_retries=0,
        )

    # 1. Clean uninterrupted reference with llm_on_train=False
    ref_client = _CountingClient()
    ref = run_official_arc_benchmark(
        train_dir=tdir,
        eval_dir=edir,
        solver_factory=_make_factory(ref_client),
        llm_on_train=False,
        llm_on_cold_eval=False,
        checkpoint_path=tmp_path / "ref.json",
        checkpoint_every=1,
        resume=False,
        resume_key="model=test|k=1",
    )
    # Training skipped LLM (0 attempts on tr_02); eval called LLM only on the 2 custom eval tasks
    assert ref["training"]["llm_telemetry"]["tasks_attempted"] == 0
    assert ref["training"]["prometheus_pass1"] == 2
    assert ref["evaluation_blind"]["llm_telemetry"]["exact_solves_pass1"] == 2
    assert ref["evaluation_blind"]["prometheus_transfer_pass1"] == 3
    assert ref_client.calls == 2

    # 2. Simulated disconnects: mid-training (after task 1) AND mid-eval (after task 2)
    res_client = _CountingClient()
    ckpt = tmp_path / "resumable.json"
    sidecar = tmp_path / "resumable.resume_state.json"

    class _SimulatedDisconnect(RuntimeError):
        pass

    def _abort_mid_train(split: str, done: int, _total: int, _snap: dict) -> None:
        if split == "training" and done == 1:
            raise _SimulatedDisconnect("colab disconnect mid-train")

    try:
        run_official_arc_benchmark(
            train_dir=tdir,
            eval_dir=edir,
            solver_factory=_make_factory(res_client),
            llm_on_train=False,
            checkpoint_path=ckpt,
            checkpoint_every=1,
            resume=True,
            resume_key="model=test|k=1",
            on_progress=_abort_mid_train,
        )
        raise AssertionError("expected simulated disconnect mid-train")
    except _SimulatedDisconnect:
        pass
    assert sidecar.is_file()
    assert res_client.calls == 0

    def _abort_mid_eval(split: str, done: int, _total: int, _snap: dict) -> None:
        if split == "evaluation_blind" and done == 2:
            raise _SimulatedDisconnect("colab disconnect mid-eval")

    try:
        run_official_arc_benchmark(
            train_dir=tdir,
            eval_dir=edir,
            solver_factory=_make_factory(res_client),
            llm_on_train=False,
            checkpoint_path=ckpt,
            checkpoint_every=1,
            resume=True,
            resume_key="model=test|k=1",
            on_progress=_abort_mid_eval,
        )
        raise AssertionError("expected simulated disconnect mid-eval")
    except _SimulatedDisconnect:
        pass
    assert sidecar.is_file()
    # Only ev_01 triggered LLM so far (ev_00 solved by DSL)
    assert res_client.calls == 1

    # Final resume finishes ev_02 and cleans up sidecar with exact parity vs. ref
    resumed = run_official_arc_benchmark(
        train_dir=tdir,
        eval_dir=edir,
        solver_factory=_make_factory(res_client),
        llm_on_train=False,
        checkpoint_path=ckpt,
        checkpoint_every=1,
        resume=True,
        resume_key="model=test|k=1",
    )
    assert not sidecar.is_file()
    assert res_client.calls == 2, "resumed run must not re-run already completed LLM tasks"
    assert resumed["training"]["prometheus_pass1"] == ref["training"]["prometheus_pass1"]
    assert resumed["training"]["motifs_learned"] == ref["training"]["motifs_learned"]
    assert resumed["evaluation_blind"]["prometheus_transfer_pass1"] == ref["evaluation_blind"]["prometheus_transfer_pass1"]
    assert resumed["evaluation_blind"]["llm_telemetry"] == ref["evaluation_blind"]["llm_telemetry"]

    # 3. Re-calling on already completed checkpoint with matching resume_key is idempotent (0 new LLM calls)
    cached = run_official_arc_benchmark(
        train_dir=tdir,
        eval_dir=edir,
        solver_factory=_make_factory(res_client),
        llm_on_train=False,
        checkpoint_path=ckpt,
        checkpoint_every=1,
        resume=True,
        resume_key="model=test|k=1",
    )
    assert res_client.calls == 2
    assert cached["evaluation_blind"]["prometheus_transfer_pass1"] == 3

    # 4. Changing resume_key invalidates the cached checkpoint and runs fresh
    fresh = run_official_arc_benchmark(
        train_dir=tdir,
        eval_dir=edir,
        solver_factory=_make_factory(res_client),
        llm_on_train=False,
        checkpoint_path=ckpt,
        checkpoint_every=1,
        resume=True,
        resume_key="model=different|k=4",
    )
    assert res_client.calls == 4
    assert fresh["evaluation_blind"]["prometheus_transfer_pass1"] == 3


def test_arc_llm_strictly_additive_never_displaces_dsl_pass1_or_pass2():
    """Non-exact LLM overfitting must never displace DSL pass@1 or pass@2 winners."""
    # Training pair is almost identity (only 2 of 9 cells differ), while test is identity.
    # A non-exact LLM script that memorizes 8/9 training cells (wrong on test!) has lower
    # training MDL than identity (7/9), yet must NOT displace DSL's pass@1 or pass@2.
    in1 = ((1, 2, 3), (4, 5, 6), (7, 8, 9))
    out1 = ((1, 2, 3), (4, 5, 6), (7, 0, 0))  # 2 cells changed in a non-DSL way
    in2 = ((1, 2, 3), (4, 5, 6), (7, 8, 9))
    out2 = ((1, 2, 3), (4, 5, 6), (0, 8, 9))  # contradictory pair -> impossible to match 100%
    test_in = ((1, 2, 3), (4, 5, 6), (7, 8, 9))
    task = ArcTask(
        task_id="strictly_additive_guard",
        train=(ArcPair(in1, out1), ArcPair(in2, out2)),
        test_inputs=(test_in,),
        test_outputs=(test_in,),
    )

    cpu_solver = ArcCognitiveSolver(client=None, enable_llm_synthesis=False)
    cpu_res = cpu_solver.solve(task.to_blanket(), learn=False)
    assert cpu_res.train_exact is False

    # LLM script matches out1 100% (1/2 exact pairs, higher train accuracy than identity)
    # but produces a wrong grid on test_in.
    overfit_reply = (
        "```python\n"
        "def transform(grid):\n"
        "    out = [list(r) for r in grid]\n"
        "    out[2][1] = 0\n"
        "    out[2][2] = 0\n"
        "    return out\n"
        "```\n"
    )

    class _OverfitClient:
        def chat(self, _messages: list[dict[str, str]], **_kwargs: Any) -> str:
            return overfit_reply

    gpu_solver = ArcCognitiveSolver(
        client=_OverfitClient(),
        enable_llm_synthesis=True,
        llm_candidates=1,
        llm_repair_retries=0,
    )
    gpu_res = gpu_solver.solve(task.to_blanket(), learn=False)
    assert gpu_res.llm_valid_programs == 1
    assert gpu_res.used_llm_synthesis is False
    assert gpu_res.predictions == cpu_res.predictions
    assert gpu_res.predictions_top2 == cpu_res.predictions_top2


def test_arc_sandbox_helpers_auto_inject_and_solve_object_task():
    """Curated grid/object helpers auto-inject cleanly and pass full 3-stage validation."""
    from prometheus.arc_adapter import (
        ARC_SANDBOX_HELPER_DEFS,
        normalize_arc_python_source,
        validate_arc_python_program,
    )

    # 1. Every helper passes Governor AST + Sandbox AST + live execution
    sample = ((0, 2, 0), (2, 2, 0), (0, 0, 3))
    all_helpers_script = (
        "def transform(grid):\n"
        "    bg = background_color(grid)\n"
        "    cc = color_counts(grid)\n"
        "    objs = find_objects(grid, bg=bg)\n"
        "    r0, c0, r1, c1 = bounding_box(objs[0]['cells'])\n"
        "    sub = crop(grid, r0, c0, r1, c1)\n"
        "    _ = (rotate90(sub), flip_h(sub), flip_v(sub), transpose(sub))\n"
        "    out = copy_grid(make_grid(len(grid), len(grid[0]), fill=bg))\n"
        "    out = flood_fill(out, 0, 0, 1)\n"
        "    return out if cc else grid\n"
    )
    wrapped = normalize_arc_python_source(all_helpers_script)
    for helper_name in ARC_SANDBOX_HELPER_DEFS:
        assert f"def {helper_name}(" in wrapped
    ok, reasons = validate_arc_python_program(wrapped, sample_grid=sample)
    assert ok, f"sandbox helpers failed validation: {reasons}"

    # 2. User-defined function with same name is never overwritten
    custom_crop = "def crop(g):\n    return g\ndef transform(grid):\n    return crop(grid)\n"
    norm_custom = normalize_arc_python_source(custom_crop)
    assert norm_custom.count("def crop(") == 1

    # 3. End-to-end LLM solve using find_objects + flood_fill without any imports
    def _recolor_largest_and_flood_corner(g):
        # Custom rule: paint every cell of the largest non-zero object to colour 9,
        # and flood-fill background from (0,0) with colour 8.
        h, w = len(g), len(g[0])
        out = [list(r) for r in g]
        seen = [[False] * w for _ in range(h)]
        best: list[tuple[int, int]] = []
        for r in range(h):
            for c in range(w):
                if g[r][c] == 0 or seen[r][c]:
                    continue
                stk = [(r, c)]
                seen[r][c] = True
                pts = []
                while stk:
                    cr, cc = stk.pop()
                    pts.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == g[r][c]:
                            seen[nr][nc] = True
                            stk.append((nr, nc))
                if len(pts) > len(best):
                    best = pts
        for r, c in best:
            out[r][c] = 9
        # flood-fill 0s from (0,0) to 8
        if out[0][0] == 0:
            stk = [(0, 0)]
            out[0][0] = 8
            while stk:
                cr, cc = stk.pop()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and out[nr][nc] == 0:
                        out[nr][nc] = 8
                        stk.append((nr, nc))
        return tuple(tuple(r) for r in out)

    g1 = ((0, 0, 2, 2), (0, 0, 2, 0), (3, 0, 0, 0), (0, 0, 0, 0))
    g2 = ((0, 4, 0, 0), (0, 0, 5, 5), (0, 0, 5, 5), (0, 0, 0, 0))
    gt = ((0, 0, 0, 6), (0, 7, 7, 0), (0, 7, 0, 0), (0, 0, 0, 0))
    task = ArcTask(
        task_id="helper_object_flood",
        train=(
            ArcPair(g1, _recolor_largest_and_flood_corner(g1)),
            ArcPair(g2, _recolor_largest_and_flood_corner(g2)),
        ),
        test_inputs=(gt,),
        test_outputs=(_recolor_largest_and_flood_corner(gt),),
    )
    helper_reply = (
        "```python\n"
        "def transform(grid):\n"
        "    out = copy_grid(grid)\n"
        "    objs = find_objects(grid, bg=0)\n"
        "    if objs:\n"
        "        for r, c in objs[0]['cells']:\n"
        "            out[r][c] = 9\n"
        "    if out[0][0] == 0:\n"
        "        out = flood_fill(out, 0, 0, 8)\n"
        "    return out\n"
        "```\n"
    )

    class _HelperClient:
        def __init__(self) -> None:
            self.sys_msgs: list[str] = []

        def chat(self, messages: list[dict[str, str]], **_kwargs: Any) -> str:
            self.sys_msgs.append(messages[0]["content"])
            return helper_reply

    client = _HelperClient()
    solver = ArcCognitiveSolver(client=client, llm_candidates=1, llm_repair_retries=0)
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.train_exact is True
    assert res.used_llm_synthesis is True
    assert res.predictions == task.test_outputs
    assert "find_objects" in client.sys_msgs[0]


def test_arc_llm_parallel_candidate_batching_and_wave_repair():
    """Parallel mode batches all k candidates concurrently per wave and supports wave repair."""
    import threading

    def _custom_rule(g):
        return tuple(
            tuple((((r + c) % 2) + 1) if g[r][c] != 0 else 0 for c in range(len(g[0])))
            for r in range(len(g))
        )

    in1 = ((2, 2, 0), (2, 0, 3))
    in2 = ((4, 4, 4), (0, 5, 5))
    test_in = ((6, 6, 0), (0, 6, 2))
    task = ArcTask(
        task_id="parallel_wave_test",
        train=(ArcPair(in1, _custom_rule(in1)), ArcPair(in2, _custom_rule(in2))),
        test_inputs=(test_in,),
        test_outputs=(_custom_rule(test_in),),
    )

    good_reply = (
        "```python\n"
        "def transform(grid):\n"
        "    return [[(((r + c) % 2) + 1) if grid[r][c] != 0 else 0 "
        "for c in range(len(grid[0]))] for r in range(len(grid))]\n"
        "```\n"
    )
    bad_reply = "```python\ndef transform(grid):\n    return grid\n```\n"

    # Barrier proves all 3 candidates execute genuinely concurrently in Wave 0!
    barrier = threading.Barrier(3, timeout=5.0)
    lock = threading.Lock()
    wave_calls: list[tuple[int, float]] = []

    class _ParallelWaveClient:
        def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            t = float(kwargs.get("temperature", 0.0))
            is_repair = len(messages) > 2
            if not is_repair:
                barrier.wait()
            with lock:
                wave_calls.append((len(messages), t))
            # Wave 0: all fail. Wave 1 (repair): sampled candidate solves!
            if is_repair and t > 0.0:
                return good_reply
            return bad_reply

    solver = ArcCognitiveSolver(
        client=_ParallelWaveClient(),
        enable_llm_synthesis=True,
        llm_candidates=3,
        llm_parallel_candidates=True,
        llm_temperature=0.6,
        llm_repair_retries=1,
    )
    res = solver.solve(task.to_blanket(), learn=False)
    assert res.train_exact is True
    assert res.used_llm_synthesis is True
    assert res.llm_repaired is True
    assert res.predictions == task.test_outputs
    # Wave 0 had 3 concurrent calls (len(messages)==2); Wave 1 had 3 repair calls (len(messages)==4)
    assert sum(1 for n_msg, _t in wave_calls if n_msg == 2) == 3
    assert sum(1 for n_msg, _t in wave_calls if n_msg == 4) == 3


def test_arc_wake_sleep_macro_compression_and_learning_curve(tmp_path: Path):
    """Verify DreamCoder sleep macro extraction, round-trip serialization, and learning curve API."""
    from prometheus.arc_adapter import run_arc_wake_sleep_learning_curve

    mem = ArcAnalogyMemory()
    sig = (0.0,) * 16
    mem.absorb(ops=("crop_nonzero", "rot90"), signature=sig, mdl_bits=9.0)
    mem.absorb(ops=("crop_nonzero", "rot90"), signature=sig, mdl_bits=9.0)
    mem.absorb(ops=("crop_nonbg", "flip_h", "scale_2x"), signature=sig, mdl_bits=14.0)
    sleep = mem.sleep_compress()
    assert sleep["learned_macros"] >= 2
    assert ("crop_nonzero", "rot90") in mem.learned_macros

    # Serialization preserves learned_macros
    reloaded = ArcAnalogyMemory.from_dict(mem.to_dict())
    assert reloaded.learned_macros == mem.learned_macros

    # Learning curve smoke test on 12 synthetic tasks (8 experience + 4 held-out val)
    tdir = tmp_path / "arc_lc_train"
    tdir.mkdir()
    for i in range(12):
        t = generate_arc_task(700 + i)
        (tdir / f"lc_{i:02d}.json").write_text(
            json.dumps({
                "train": [{"input": grid_to_list(p.input), "output": grid_to_list(p.output)} for p in t.train],
                "test": [
                    {"input": grid_to_list(ti), "output": grid_to_list(to)}
                    for ti, to in zip(t.test_inputs, t.test_outputs or (), strict=False)
                ],
            }),
            encoding="utf-8",
        )
    cp = tmp_path / "arc_lc.json"
    rep = run_arc_wake_sleep_learning_curve(
        train_dir=tdir,
        checkpoints=(0, 4, 8),
        n_val=4,
        exclude_task_ids=(),
        checkpoint_path=cp,
    )
    assert cp.is_file()
    assert len(rep["curve"]) == 3
    assert rep["curve"][0]["tasks_experienced"] == 0
    assert rep["curve"][-1]["tasks_experienced"] == 8
    assert rep["curve"][-1]["motifs_after_sleep"] >= 1
    assert rep["final_speedup_x"] > 0.0






