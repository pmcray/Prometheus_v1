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
                    for ti, to in zip(t.test_inputs, t.test_outputs or ())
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


