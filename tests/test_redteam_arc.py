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
