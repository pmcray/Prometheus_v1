"""Tests for Goedel-Prover-V2-8B, Lean 4.9.0 Lake/Mathlib LEAN_PATH resolution,
per-theorem proving + world assembly, and compiler-error self-correction.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from prometheus.bakeoff import (
    MODEL_REGISTRY,
    ProverBakeoffConfig,
    ProverBakeoffRunner,
    vllm_flags_for_gpu,
)
from prometheus.core import CognitiveAgent, Formalizer
from prometheus.harness.prover import (
    _strip_lean_fences,
    build_prover_messages,
    resolve_prompt_style,
    run_prover_episode,
    validate_prover_source,
)
from prometheus.lab import (
    PROVER_LEAN_TOOLCHAIN,
    HiddenLawWorld,
    assemble_world_proof_file,
    clear_lake_env_cache,
    extract_theorem_blocks,
    lake_lean_path,
    mathlib_available,
    prover_lean_project_dir,
    setup_prover_project,
    verify_lean_source,
    world_lean_source,
    world_lean_theorem_sources,
)
from prometheus.lab.lean_layer import _lake_bin, _lean_bin


def _lean49_available() -> bool:
    try:
        _lean_bin()
        return prover_lean_project_dir() is not None
    except FileNotFoundError:
        return False


lean49 = pytest.mark.skipif(not _lean49_available(), reason="Lean 4.9 toolchain not available")


class _ScriptedGoedelClient:
    """Fake ModelClient mimicking Goedel-Prover-V2-8B chat behavior."""

    def __init__(self, handler, *, model_id: str = "Goedel-LM/Goedel-Prover-V2-8B") -> None:
        self._handler = handler
        self.model_id = model_id
        self.temperature = 0.0
        self.calls: list[list[dict[str, str]]] = []
        self.temperatures: list[float] = []

    def health_check(self) -> bool:
        return True

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(list(messages))
        self.temperatures.append(self.temperature)
        return self._handler(len(self.calls) - 1, messages)


# ---------------------------------------------------------------------------
# 1. Model registry & prompt style
# ---------------------------------------------------------------------------

def test_goedel_prover_model_spec_flags_and_prompt_style():
    spec = MODEL_REGISTRY["goedel-prover-v2-8b"]
    assert spec.default_max_tokens >= 6144
    bf16 = vllm_flags_for_gpu(spec, compute_cap=(8, 9), vram_gb=24.0)
    t4 = vllm_flags_for_gpu(spec, compute_cap=(7, 5), vram_gb=15.0)
    assert "12288" in bf16
    assert "8192" in t4

    client = _ScriptedGoedelClient(lambda i, m: "")
    assert resolve_prompt_style("auto", client) == "goedel_v2"
    assert resolve_prompt_style("auto", None) == "standard"

    msgs = build_prover_messages("theorem t : True := by sorry", prompt_style="auto", client=client)
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert "Complete the following Lean 4 code:" in msgs[0]["content"]
    assert "```lean4" in msgs[0]["content"]
    assert "detailed proof plan" in msgs[0]["content"]


def test_mathlib_source_generation_omits_duplicate_exists_instance():
    w = HiddenLawWorld(seed=0)
    src_stdlib = world_lean_source(w, include_proofs=True, lean_compat="4.9", use_mathlib=False)
    src_mathlib = world_lean_source(w, include_proofs=True, lean_compat="4.9", use_mathlib=True)

    assert "import Mathlib" not in src_stdlib
    assert "decideExistsFin" in src_stdlib

    assert "import Mathlib" in src_mathlib
    assert "decideExistsFin" not in src_mathlib
    assert "(opTable[a.val]!)[b.val]!" in src_mathlib


def test_strip_lean_fences_handles_proof_plan_and_multiline_theorems():
    w = HiddenLawWorld(seed=0)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    # Simulate Goedel-Prover-V2 output: thinking + proof plan with snippet + final multiline lean4 block
    proved_multiline = (
        world_lean_source(w, include_proofs=True, lean_compat="4.9")
        .replace(
            "theorem has_inverses : ",
            "theorem has_inverses :\n  ",
        )
        .replace(
            "theorem not_has_inverses : ",
            "theorem not_has_inverses :\n  ",
        )
    )
    raw = (
        "<think>Let's analyze the finite algebra over Fin N.</think>\n"
        "### Proof Plan\n"
        "We can evaluate every decidable proposition directly:\n"
        "```lean4\n-- scratch idea\n#check Fin\n```\n"
        "### Complete Proof\n"
        f"```lean4\n{proved_multiline}\n```\n"
    )
    extracted = _strip_lean_fences(raw)
    assert validate_prover_source(tpl, extracted) is None


# ---------------------------------------------------------------------------
# 2. Live Lean 4.9.0 Lake LEAN_PATH resolution (micro-package, zero disk bloat)
# ---------------------------------------------------------------------------

@lean49
def test_lean49_lake_lean_path_resolves_imported_package(tmp_path):
    """Builds a tiny Lean 4.9 Lake package and verifies LEAN_PATH-cached import compilation."""
    lake = _lake_bin()
    if lake is None:
        pytest.skip("lake binary not found")

    proj = tmp_path / "MicroPkg49"
    proj.mkdir()
    (proj / "lean-toolchain").write_text(PROVER_LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    (proj / "lakefile.lean").write_text(
        'import Lake\nopen Lake DSL\n\npackage MicroPkg49 where\n\n@[default_target]\nlean_lib MicroLib where\n  srcDir := "."\n',
        encoding="utf-8",
    )
    (proj / "MicroLib.lean").write_text(
        "def microMagic : Nat := 42\ntheorem microMagic_eq : microMagic = 42 := rfl\n",
        encoding="utf-8",
    )

    build = subprocess.run([lake, "build"], cwd=proj, capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr or build.stdout

    clear_lake_env_cache()
    lp = lake_lean_path(proj)
    assert lp is not None and len(lp) > 0
    # Cached second call returns the identical LEAN_PATH without error
    assert lake_lean_path(proj) == lp
    assert mathlib_available(proj) is False

    # Importing MicroLib succeeds automatically via verify_lean_source's LEAN_PATH wiring!
    src = "import MicroLib\n\ntheorem use_micro : microMagic + 1 = 43 := by decide\n"
    ok, err = verify_lean_source(src, timeout=60, project_dir=proj)
    assert ok, err


@lean49
def test_setup_prover_project_without_mathlib_verifies_lean49(tmp_path):
    dest = tmp_path / "Prover49Test"
    status = setup_prover_project(dest, install_mathlib=False)
    assert status["stdlib_ok"] is True, status
    assert "4.9.0" in status["lean_version"]
    assert (dest / "lean-toolchain").read_text(encoding="utf-8").strip() == PROVER_LEAN_TOOLCHAIN
    assert (dest / "lakefile.lean").is_file()
    # Regression check: lakefile.lean must typecheck cleanly in Lean 4.9.0 (no duplicate `name` field)
    lean_bin = _lean_bin()
    libdir = subprocess.check_output([lean_bin, "--print-libdir"], cwd=dest, text=True).strip()
    lf_check = subprocess.run(
        [lean_bin, "lakefile.lean"],
        cwd=dest,
        env={**dict(__import__("os").environ), "LEAN_PATH": libdir},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert lf_check.returncode == 0, lf_check.stderr or lf_check.stdout


# ---------------------------------------------------------------------------
# 3. Live Lean 4.9.0 per-theorem proving, assembly & compiler-error self-correction
# ---------------------------------------------------------------------------

@lean49
def test_per_theorem_proving_and_world_assembly_live_lean49():
    """Each law theorem can be proved individually in Goedel-V2 style and assembled into a valid world file."""
    p49 = prover_lean_project_dir()
    w = HiddenLawWorld(seed=1)
    thm_items = world_lean_theorem_sources(w, include_proofs=False, lean_compat="4.9", use_mathlib=False)
    assert len(thm_items) in (8, 9)

    def _reply(call_idx: int, messages: list[dict[str, str]]) -> str:
        # Verify Goedel-V2 user-only prompt format
        assert len(messages) == 1 and messages[0]["role"] == "user"
        assert "Complete the following Lean 4 code:" in messages[0]["content"]
        # Extract the fenced lean4 code from the prompt and replace sorry with decide
        tpl = _strip_lean_fences(messages[0]["content"])
        proved = tpl.replace(":= by sorry", ":= by\n  decide")
        return f"### Proof Plan\nDirect finite evaluation.\n\n```lean4\n{proved}\n```"

    client = _ScriptedGoedelClient(_reply)
    res = run_prover_episode(
        w,
        client,  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        attempts=2,
        prove_mode="per_theorem",
        prompt_style="auto",
        repair_rounds=0,
    )
    assert res.proved is True, res.error
    assert res.prove_mode == "per_theorem"
    assert res.prompt_style == "goedel_v2"
    assert res.theorems_total == len(thm_items)
    assert res.theorems_proved == len(thm_items)
    assert all(res.per_theorem_status.values())


@lean49
def test_prover_self_correction_repair_round_recovers_from_lean_compile_error():
    """On a Lean compile error, repair_rounds feeds back the compiler diagnostic and succeeds on turn 2."""
    p49 = prover_lean_project_dir()
    w = HiddenLawWorld(seed=0)

    def _reply(call_idx: int, messages: list[dict[str, str]]) -> str:
        if call_idx == 0:
            # Turn 1: syntactically valid Lean, passes anti-cheat, fails Lean typechecking
            tpl = _strip_lean_fences(messages[0]["content"])
            broken = tpl.replace(":= by sorry", ":= by rfl")
            return f"```lean4\n{broken}\n```"
        # Turn 2: compiler error feedback must be included in the follow-up user turn!
        assert len(messages) == 3
        assert messages[-1]["role"] == "user"
        assert "Lean 4 compiler error" in messages[-1]["content"]
        tpl = _strip_lean_fences(messages[0]["content"])
        fixed = tpl.replace(":= by sorry", ":= by decide")
        return f"Fixed after compiler feedback:\n```lean4\n{fixed}\n```"

    client = _ScriptedGoedelClient(_reply)
    res = run_prover_episode(
        w,
        client,  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        attempts=1,
        prove_mode="whole_file",
        prompt_style="goedel_v2",
        repair_rounds=2,
    )
    assert res.proved is True, res.error
    assert res.repairs_used == 1
    assert res.attempts == 1
    assert len(client.calls) == 2


@lean49
def test_prover_bakeoff_runner_per_theorem_checkpoint_and_resume(tmp_path):
    """ProverBakeoffRunner persists per-theorem metrics, repairs, and resumes cleanly."""
    p49 = prover_lean_project_dir()

    def _reply(call_idx: int, messages: list[dict[str, str]]) -> str:
        tpl = _strip_lean_fences(messages[0]["content"])
        return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

    client = _ScriptedGoedelClient(_reply)
    ckpt = tmp_path / "prover_goedel-prover-v2-8b.json"
    cfg = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=2,
        seeds=[0, 2],
        attempts_per_world=2,
        lean_compat="4.9",
        use_mathlib=False,
        prove_mode="per_theorem",
        prompt_style="goedel_v2",
        repair_rounds=1,
        lean_project_dir=str(p49),
        checkpoint_path=str(ckpt),
    )
    runner = ProverBakeoffRunner(cfg, client=client)  # type: ignore[arg-type]
    summary = runner.run()
    assert summary.n_worlds == 2
    assert summary.n_proved == 2
    assert summary.pass_rate == 1.0
    assert summary.mean_theorem_pass_rate == 1.0
    assert summary.prove_mode == "per_theorem"
    assert summary.repair_rounds == 1

    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert saved["prove_mode"] == "per_theorem"
    assert saved["summary"]["mean_theorem_pass_rate"] == 1.0

    # Resume with zero extra calls
    client2 = _ScriptedGoedelClient(lambda i, m: (_ for _ in ()).throw(AssertionError("should not call")))
    summary2 = ProverBakeoffRunner(cfg, client=client2).run()  # type: ignore[arg-type]
    assert summary2.n_proved == 2
    assert len(client2.calls) == 0


@lean49
def test_formalizer_with_goedel_prover_and_repair_loop_on_lean49():
    """Closed-loop Formalizer works with Goedel-Prover-V2 prompt + self-correction on Lean 4.9."""
    p49 = prover_lean_project_dir()
    w = HiddenLawWorld(seed=7, noise=0.0, budget=500.0)
    agent = CognitiveAgent(rng_seed=0)
    ep = agent.run_episode(w, learn=False)

    def _reply(call_idx: int, messages: list[dict[str, str]]) -> str:
        tpl = _strip_lean_fences(messages[0]["content"])
        if call_idx == 0:
            # First try fails compilation cleanly
            return f"```lean4\n{tpl.replace(':= by sorry', ':= by exact False.elim (by decide)')}\n```"
        assert "Lean 4 compiler error" in messages[-1]["content"]
        return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

    client = _ScriptedGoedelClient(_reply)
    form = Formalizer(
        lean_compat="4.9",
        project_dir=p49,
        client=client,  # type: ignore[arg-type]
        prompt_style="auto",
        repair_rounds=1,
    )
    cert = form.formalize(
        symbols=agent.last_symbols,
        observations=agent.last_observations,
        claims=ep.claims,
        seed=w.seed,
        verify=True,
    )
    if cert.proved_laws or cert.refuted_laws:
        assert cert.verified is True, cert.lean_error
        assert len(client.calls) == 2
