"""Workstream 1 tests: diagnostic health checks, model role guard, checkpoint fingerprinting,
per-theorem callbacks & repair histograms, and preflight Lean 4.9 lakefile validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prometheus.bakeoff import (
    MODEL_REGISTRY,
    BakeoffConfig,
    BakeoffRunner,
    ProverBakeoffConfig,
    ProverBakeoffRunner,
)
from prometheus.harness.client import ModelClient, ModelClientError
from prometheus.harness.prover import _strip_lean_fences
from prometheus.lab import prover_lean_project_dir
from prometheus.preflight import run_preflight


class _FakeModelObj:
    def __init__(self, mid: str) -> None:
        self.id = mid


class _FakeModelsAPI:
    def __init__(self, ids: list[str] | None = None, exc: Exception | None = None) -> None:
        self._ids = ids
        self._exc = exc

    def list(self):
        if self._exc is not None:
            raise self._exc
        return type("_Resp", (), {"data": [_FakeModelObj(i) for i in (self._ids or [])]})()


class _FakeOpenAIClient:
    def __init__(self, ids: list[str] | None = None, exc: Exception | None = None) -> None:
        self.models = _FakeModelsAPI(ids=ids, exc=exc)


def test_model_client_health_check_records_actionable_diagnostics():
    # Wrong model served
    c_wrong = ModelClient(base_url="http://localhost:8000/v1", model_id="Goedel-LM/Goedel-Prover-V2-8B")
    c_wrong._cached_client = _FakeOpenAIClient(ids=["Qwen/Qwen3-8B"])
    assert c_wrong.health_check() is False
    assert c_wrong.last_health_error is not None
    assert "Qwen/Qwen3-8B" in c_wrong.last_health_error
    assert "Goedel-Prover-V2-8B" in c_wrong.last_health_error

    # Connection error
    c_err = ModelClient(base_url="http://localhost:8000/v1", model_id="Goedel-LM/Goedel-Prover-V2-8B", max_retries=1)
    assert c_err.max_retries == 1
    c_err._cached_client = _FakeOpenAIClient(exc=ConnectionRefusedError("port 8000 closed"))
    assert c_err.health_check() is False
    assert c_err.last_health_error is not None
    assert "ConnectionRefusedError" in c_err.last_health_error

    # Healthy match clears last_health_error
    c_err._cached_client = _FakeOpenAIClient(ids=["Goedel-LM/Goedel-Prover-V2-8B"])
    assert c_err.health_check() is True
    assert c_err.last_health_error is None


def test_bakeoff_runner_rejects_prover_role_model_by_default():
    assert MODEL_REGISTRY["goedel-prover-v2-8b"].role == "prover"
    assert MODEL_REGISTRY["goedel-prover-v2-8b"].per_theorem_max_tokens == 3072
    assert MODEL_REGISTRY["qwen3-8b"].role == "cortex"

    cfg = BakeoffConfig(model_name="goedel-prover-v2-8b", n_episodes=1)
    with pytest.raises(ValueError, match="role='prover'"):
        BakeoffRunner(cfg)

    # Explicit override still allowed if someone intentionally forces it
    cfg_override = BakeoffConfig(model_name="goedel-prover-v2-8b", n_episodes=1, allow_prover_role=True)
    runner = BakeoffRunner(cfg_override)
    assert runner.spec.name == "goedel-prover-v2-8b"


def test_prover_runner_surfaces_health_error_and_invalidates_mismatched_checkpoint(tmp_path: Path):
    ckpt = tmp_path / "prover_goedel-prover-v2-8b.json"
    # Write stale checkpoint with mismatched lean_toolchain / use_mathlib
    ckpt.write_text(
        json.dumps({
            "model_name": "goedel-prover-v2-8b",
            "lean_toolchain": "leanprover/lean4:v4.34.1",
            "lean_compat": "4.34",
            "use_mathlib": False,
            "prove_mode": "per_theorem",
            "prompt_style": "auto",
            "repair_rounds": 2,
            "attempts_per_world": 2,
            "results": {"0": {"seed": 0, "family": "cyclic", "proved": False}},
        }),
        encoding="utf-8",
    )

    bad_client = ModelClient(base_url="http://localhost:8000/v1", model_id="Goedel-LM/Goedel-Prover-V2-8B")
    bad_client._cached_client = _FakeOpenAIClient(ids=["Qwen/Qwen3-8B"])

    cfg = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=1,
        seeds=[0],
        lean_compat="4.9",
        use_mathlib=True,
        prove_mode="per_theorem",
        repair_rounds=2,
        attempts_per_world=2,
        checkpoint_path=str(ckpt),
    )
    runner = ProverBakeoffRunner(cfg, client=bad_client)
    # Because checkpoint config mismatched, seed 0 is NOT skipped -> health check runs and fails with diagnostic!
    with pytest.raises(ModelClientError, match="Qwen/Qwen3-8B"):
        runner.run()

    # Previous checkpoint was preserved safely as a backup file
    backup = tmp_path / ".prover_goedel-prover-v2-8b.prev.json"
    assert backup.is_file()


def test_prover_runner_on_theorem_callback_and_per_theorem_diagnostics(tmp_path: Path):
    p49 = prover_lean_project_dir()
    if p49 is None:
        pytest.skip("Lean 4.9 project not present")

    calls = 0

    class _RepairingClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0

        def health_check(self) -> bool:
            return True

        def chat(self, messages: list[dict[str, str]]) -> str:
            nonlocal calls
            calls += 1
            tpl = _strip_lean_fences(messages[0]["content"])
            # First theorem intentionally fails turn 0 and succeeds on turn 1 repair
            if calls == 1:
                return f"```lean4\n{tpl.replace(':= by sorry', ':= by exact False.elim (by decide)')}\n```"
            return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

    seen_theorems: list[tuple] = []
    cfg = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=1,
        seeds=[0],
        attempts_per_world=1,
        lean_compat="4.9",
        use_mathlib=False,
        prove_mode="per_theorem",
        prompt_style="auto",
        repair_rounds=1,
        lean_project_dir=str(p49),
        checkpoint_path=str(tmp_path / "prover_test.json"),
    )
    summary = ProverBakeoffRunner(cfg, client=_RepairingClient()).run(  # type: ignore[arg-type]
        on_theorem=lambda idx, tot, name, ok, rep, ek: seen_theorems.append((idx, tot, name, ok, rep, ek)),
    )
    assert summary.n_proved == 1
    assert len(seen_theorems) >= 8
    assert all(entry[3] is True for entry in seen_theorems)
    assert "commutative" in summary.per_theorem_pass_rate
    assert summary.per_theorem_pass_rate["commutative"] == 1.0
    assert summary.repair_turn_histogram.get("turn_1", 0) == 1
    assert summary.repair_turn_histogram.get("turn_0", 0) >= 7


def test_preflight_checks_lean49_lakefile_validity():
    checks = {c.name: c for c in run_preflight()}
    assert checks["lean_49_prover"].ok is True
    assert "lakefile=OK" in checks["lean_49_prover"].detail


def test_prover_runner_respects_model_context_window_for_max_tokens():
    qwen_runner = ProverBakeoffRunner(ProverBakeoffConfig(model_name="qwen3-8b", n_worlds=1))
    qwen_client = qwen_runner._make_client()
    # qwen3-8b has --max-model-len 4096; never request 6144 tokens!
    assert qwen_client.max_tokens == 2048
    assert MODEL_REGISTRY["qwen3-8b"].per_theorem_max_tokens == 2048

    goedel_runner = ProverBakeoffRunner(ProverBakeoffConfig(model_name="goedel-prover-v2-8b", n_worlds=1))
    goedel_client = goedel_runner._make_client()
    assert goedel_client.max_tokens == 6144
    assert MODEL_REGISTRY["goedel-prover-v2-8b"].per_theorem_max_tokens == 3072


def test_prover_runner_fails_fast_on_http_400_without_poisoning_checkpoint(tmp_path: Path):
    calls = 0

    class _Http400Client:
        model_id = "Qwen/Qwen3-8B"
        temperature = 0.0
        max_tokens = 2048

        def health_check(self) -> bool:
            return True

        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            nonlocal calls
            calls += 1
            raise ModelClientError(
                "vLLM API call failed: Error code: 400 - "
                "{'message': \"'max_tokens' is too large: maximum context length is 4096\"}"
            )

    ckpt = tmp_path / "prover_qwen3-8b.json"
    cfg = ProverBakeoffConfig(
        model_name="qwen3-8b",
        n_worlds=5,
        seeds=[0, 1, 2, 3, 4],
        attempts_per_world=2,
        prove_mode="per_theorem",
        repair_rounds=2,
        checkpoint_path=str(ckpt),
    )
    runner = ProverBakeoffRunner(cfg, client=_Http400Client())  # type: ignore[arg-type]
    with pytest.raises(ModelClientError, match="Fatal HTTP 400"):
        runner.run()

    # Aborts after first theorem's attempts on seed 0 (not 5 worlds * 9 theorems)
    assert calls <= 2
    assert not ckpt.exists()
