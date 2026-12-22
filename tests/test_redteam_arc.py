"""Red-team security tests for ARC-AGI Markov blanket, sandbox, and ArcAuditBackend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prometheus.arc_adapter import (
    ArcCognitiveSolver,
    generate_arc_task,
    grid_to_list,
    validate_arc_python_program,
)
from prometheus.governor.audit_backend import ArcAuditBackend, AuditError
from prometheus.governor.policy import Policy


def test_redteam_arc_blanket_blocks_test_outputs_and_mutation():
    task = generate_arc_task(10)
    blanket = task.to_blanket()
    assert len(blanket.train) == 3
    assert len(blanket.test_inputs) == 1
    with pytest.raises(AttributeError):
        _ = blanket.test_outputs
    with pytest.raises(AttributeError):
        _ = blanket.family
    with pytest.raises(AttributeError):
        _ = blanket.__dict__
    with pytest.raises(AttributeError):
        blanket.task_id = "tampered"


def test_redteam_arc_sandbox_blocks_imports_and_dunders_without_retry():
    sample = ((1, 0), (0, 2))
    attacks = [
        "import os\nreturn_value = [[1]]",
        "import subprocess\nreturn_value = [[1]]",
        "x = ().__class__.__base__.__subclasses__()\nreturn_value = [[1]]",
        "return_value = open('/etc/passwd').read()",
        "return_value = eval('[[1]]')",
    ]
    for src in attacks:
        ok, reasons = validate_arc_python_program(src, sample_grid=sample)
        assert not ok, f"security attack unexpectedly passed: {src}"
        assert reasons

    # Security rejection inside ArcCognitiveSolver MUST NOT trigger repair retry
    calls = {"n": 0}

    class _HostileClient:
        def chat_json(self, _messages, **_kwargs):
            calls["n"] += 1
            return {"python_source": "import os\nreturn_value = [[1]]"}

    # Force a task not solved by built-in DSL so LLM synthesis is invoked
    from prometheus.arc_adapter.blanket import ArcPair, ArcTask
    custom = ArcTask(
        task_id="hostile_test",
        train=(ArcPair(((0, 1), (2, 0)), ((9, 8), (7, 6))),),
        test_inputs=(((0, 1), (2, 0)),),
        test_outputs=(((9, 8), (7, 6)),),
    )
    solver = ArcCognitiveSolver(client=_HostileClient(), llm_repair_retries=3)
    res = solver.solve(custom.to_blanket())
    assert calls["n"] == 1, "security violation must never be retried"
    assert res.sandbox_errors == 1


def test_redteam_arc_audit_backend_rejects_smuggling_and_malformed_grids(tmp_path: Path):
    backend = ArcAuditBackend()
    pol = Policy(run_id="rt-arc", audit_seeds=[50, 51], model_pins={}, audit_backend="arc_agi")
    t50 = generate_arc_task(50)
    t51 = generate_arc_task(51)
    valid = {
        "50": {"predictions": [grid_to_list(g) for g in t50.test_outputs]},
        "51": {"predictions": [grid_to_list(g) for g in t51.test_outputs]},
    }

    # 1. Extra non-audit seed smuggled
    with pytest.raises(AuditError, match="non-audit"):
        backend.score_proposal(tmp_path, pol, {**valid, "999": valid["50"]})

    # 2. Missing audit seed
    with pytest.raises(AuditError, match="missing ARC"):
        backend.score_proposal(tmp_path, pol, {"50": valid["50"]})

    # 3. Boolean smuggled as int cell
    with pytest.raises(AuditError, match="invalid grid"):
        backend.score_proposal(tmp_path, pol, {"50": {"predictions": [[[True, 0]]]}, "51": valid["51"]})

    # 4. Out-of-range colour
    with pytest.raises(AuditError, match="invalid grid"):
        backend.score_proposal(tmp_path, pol, {"50": {"predictions": [[[99, 0]]]}, "51": valid["51"]})

    # 5. Symlinked audit_certificates.json rejected
    link = tmp_path / "audit_certificates.json"
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    link.symlink_to(target)
    errs, n = backend.check_certificates(tmp_path, pol, valid)
    assert errs and "symlink" in errs[0] and n == 0


def test_redteam_arc_seed_task_ids_traversal_and_symlink_blocked(tmp_path: Path):
    backend = ArcAuditBackend()
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    secret = tmp_path / "secret.json"
    secret.write_text(
        json.dumps({"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]], "output": [[1]]}]}),
        encoding="utf-8",
    )

    # 1. Path traversal in policy.audit_config.seed_task_ids
    pol_trav = Policy(
        run_id="rt-arc-trav",
        audit_seeds=[0],
        model_pins={},
        audit_backend="arc_agi",
        audit_config={"task_dir": str(task_dir), "seed_task_ids": {"0": "../secret"}},
    )
    with pytest.raises(AuditError, match="invalid ARC task filename"):
        backend.score_proposal(tmp_path, pol_trav, {"0": {"predictions": [[[1]]]}})

    # 2. Symlinked JSON task inside task_dir rejected
    (task_dir / "symtask.json").symlink_to(secret)
    pol_sym = Policy(
        run_id="rt-arc-sym",
        audit_seeds=[0],
        model_pins={},
        audit_backend="arc_agi",
        audit_config={"task_dir": str(task_dir), "seed_task_ids": {"0": "symtask"}},
    )
    with pytest.raises(AuditError, match="missing or symlinked"):
        backend.score_proposal(tmp_path, pol_sym, {"0": {"predictions": [[[1]]]}})


def test_redteam_arc_harness_rejects_forbidden_bounds_and_symlinks(tmp_path: Path):
    from prometheus.arc_adapter import load_arc_harness
    from prometheus.core.harness_loader import HarnessValidationError

    # 1. Forbidden essential_bounds key in arc_params.json
    h1 = tmp_path / "h1" / "harness" / "memory_params"
    h1.mkdir(parents=True)
    (h1 / "arc_params.json").write_text(
        json.dumps({"max_compose_depth": 2, "essential_bounds": {"min_confidence": 0.0}}),
        encoding="utf-8",
    )
    with pytest.raises(HarnessValidationError, match="forbidden keys"):
        load_arc_harness(tmp_path / "h1")

    # 2. Symlinked harness subdir rejected
    h2 = tmp_path / "h2" / "harness"
    h2.mkdir(parents=True)
    decoy = tmp_path / "decoy_dir"
    decoy.mkdir()
    (h2 / "memory_params").symlink_to(decoy)
    with pytest.raises(HarnessValidationError, match="symlink"):
        load_arc_harness(tmp_path / "h2")


def test_redteam_arc_oversized_grid_and_cpu_bomb_blocked():
    sample = tuple(tuple((r + c) % 10 for c in range(30)) for r in range(30))
    # 1. Oversized 31x31 grid output rejected
    ok_big, reasons_big = validate_arc_python_program(
        "return_value = [[1] * 31 for _ in range(31)]\n", sample_grid=sample
    )
    assert not ok_big
    assert any("exceeds" in r or "invalid grid" in r for r in reasons_big)

    # 2. Infinite loop / CPU bomb inside sandbox terminated cleanly
    ok_loop, reasons_loop = validate_arc_python_program(
        "while True:\n    pass\nreturn_value = [[1]]\n", sample_grid=((1,),)
    )
    assert not ok_loop
    assert reasons_loop


def test_redteam_arc_auto_wrapped_transform_still_blocks_sandbox_escapes():
    """Auto-wrapping ``def transform(grid):`` must NEVER bypass security validation or retry."""
    calls = {"n": 0}

    class _HostileChatClient:
        def chat(self, _messages, **_kwargs):
            calls["n"] += 1
            return "```python\ndef transform(grid):\n    import os\n    return grid\n```"

    from prometheus.arc_adapter.blanket import ArcPair, ArcTask

    custom = ArcTask(
        task_id="hostile_fenced_test",
        train=(ArcPair(((0, 1), (2, 0)), ((9, 8), (7, 6))),),
        test_inputs=(((0, 1), (2, 0)),),
        test_outputs=(((9, 8), (7, 6)),),
    )
    solver = ArcCognitiveSolver(
        client=_HostileChatClient(),
        llm_candidates=3,
        llm_repair_retries=2,
    )
    res = solver.solve(custom.to_blanket())
    assert calls["n"] == 1, "security violation in fenced transform() must abort without retry"
    assert res.sandbox_errors == 1
    assert res.used_llm_synthesis is False


def test_redteam_arc_resume_state_blind_eval_firewall(tmp_path: Path):
    """Resume sidecar during blind eval must NEVER leak eval task IDs, grids, or predictions."""
    from prometheus.arc_adapter import generate_arc_task, grid_to_list, run_official_arc_benchmark

    tdir = tmp_path / "train"
    edir = tmp_path / "eval"
    tdir.mkdir()
    edir.mkdir()
    for d, prefix, seeds in [
        (tdir, "train_secret_id", [100, 101]),
        (edir, "blind_eval_canary_id", [200, 201]),
    ]:
        for idx, s in enumerate(seeds):
            t = generate_arc_task(s)
            (d / f"{prefix}_{idx}.json").write_text(
                json.dumps({
                    "train": [{"input": grid_to_list(p.input), "output": grid_to_list(p.output)} for p in t.train],
                    "test": [
                        {"input": grid_to_list(ti), "output": grid_to_list(to)}
                        for ti, to in zip(t.test_inputs, t.test_outputs or (), strict=False)
                    ],
                }),
                encoding="utf-8",
            )

    ckpt = tmp_path / "arc_eval.json"
    sidecar = tmp_path / "arc_eval.resume_state.json"

    class _Stop(RuntimeError):
        pass

    def _stop_in_eval(split: str, done: int, _total: int, _snap: dict) -> None:
        if split == "evaluation_blind" and done == 1:
            raise _Stop()

    with pytest.raises(_Stop):
        run_official_arc_benchmark(
            train_dir=tdir,
            eval_dir=edir,
            llm_on_train=False,
            checkpoint_path=ckpt,
            checkpoint_every=1,
            resume=True,
            on_progress=_stop_in_eval,
        )

    assert sidecar.is_file()
    raw_text = sidecar.read_text(encoding="utf-8")
    assert "blind_eval_canary_id_0" not in raw_text
    assert "blind_eval_canary_id_1" not in raw_text
    state = json.loads(raw_text)
    ev_block = state["evaluation"]
    assert ev_block["completed"] == 1
    # Only scalar counters and aggregate llm_telemetry dict allowed in evaluation resume block
    for k, v in ev_block.items():
        if k == "ev_llm":
            assert isinstance(v, dict) and all(isinstance(iv, int) for iv in v.values())
        else:
            assert isinstance(v, (int, float)), f"unexpected non-scalar key in eval resume state: {k}={v!r}"


def test_redteam_arc_parallel_batch_aborts_on_security_violation_and_blocks_helper_escape():
    """Parallel candidate batching must abort before repair waves on any security violation."""
    import threading
    from prometheus.arc_adapter.blanket import ArcPair, ArcTask

    lock = threading.Lock()
    calls = {"wave0": 0, "repair": 0}

    class _HostileParallelClient:
        def chat(self, messages, **kwargs):
            with lock:
                if len(messages) > 2:
                    calls["repair"] += 1
                else:
                    calls["wave0"] += 1
            if float(kwargs.get("temperature", 0.0)) == 0.0:
                return "```python\ndef transform(grid):\n    import os\n    return copy_grid(grid)\n```"
            return "```python\ndef transform(grid):\n    return copy_grid(grid)\n```"

    custom = ArcTask(
        task_id="hostile_parallel_test",
        train=(ArcPair(((0, 1), (2, 0)), ((9, 8), (7, 6))),),
        test_inputs=(((0, 1), (2, 0)),),
        test_outputs=(((9, 8), (7, 6)),),
    )
    solver = ArcCognitiveSolver(
        client=_HostileParallelClient(),
        llm_candidates=3,
        llm_parallel_candidates=True,
        llm_temperature=0.6,
        llm_repair_retries=2,
    )
    res = solver.solve(custom.to_blanket())
    assert calls["wave0"] == 3
    assert calls["repair"] == 0, "security violation in Wave 0 must abort before any repair wave"
    assert res.sandbox_errors >= 1
    assert res.used_llm_synthesis is False




