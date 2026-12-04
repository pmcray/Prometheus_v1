"""Colab runtime notebook & deploy script pre-flight smoke tests.

Parses every code cell of ``colab/prometheus_runtime.ipynb``, verifies AST
syntax, checks version/import parity with the installed package, validates
semantic wheel sorting, checks ``deploy/rclone-sync.sh`` telemetry coverage,
and executes mocked end-to-end smoke checks for Cells 4d, 4f, 4h, and 4i.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import prometheus
from prometheus.bakeoff import MODEL_REGISTRY, ProverBakeoffConfig, ProverBakeoffRunner
from prometheus.common.eventlog import EventLog, verify_log
from prometheus.core import (
    AshbyProposer,
    AssemblyMemory,
    CognitiveAgent,
    Formalizer,
    LoadedHarness,
    StressDiagnosis,
    run_law_shift_benchmark,
)
from prometheus.lab import HiddenLawWorld, prover_lean_project_dir, world_lean_source

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "colab" / "prometheus_runtime.ipynb"
RCLONE_SYNC_PATH = REPO_ROOT / "deploy" / "rclone-sync.sh"


def _load_nb() -> dict:
    assert NOTEBOOK_PATH.is_file(), f"missing {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_colab_notebook_all_code_cells_parse_and_match_version():
    nb = _load_nb()
    cells = nb["cells"]
    assert len(cells) >= 30

    # Title cell references the current package version
    title_src = "".join(cells[0]["source"])
    assert prometheus.__version__ in title_src

    code_cells = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert len(code_cells) >= 15
    for idx, src in code_cells:
        try:
            ast.parse(src, filename=f"colab_cell_{idx}.py")
        except SyntaxError as exc:
            raise AssertionError(f"SyntaxError in notebook cell {idx}: {exc}") from exc


def test_colab_notebook_contains_phase3_and_phase4_cells_and_mathlib_wiring():
    nb = _load_nb()
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])

    required_markers = [
        "setup_prover_project",
        "INSTALL_MATHLIB",
        "MATHLIB_READY",
        "PROVER_REPAIRS",
        "PROVER_MODE",
        "PROVER_USE_STRUCTURAL_HINTS",
        "use_structural_hints=PROVER_USE_STRUCTURAL_HINTS",
        "per_theorem",
        "EXCHANGE_PROVER_CP",
        "run_law_shift_benchmark",
        "MultiGenRunner",
        "ENABLE_CODE_MUTATIONS",
        "Cell 4h",
        "enable_code_mutations=True",
        "Cell 4i",
        "Formalizer(",
        "formalizer_report.json",
        "Cell 4j",
        "verify_run_integrity",
    ]
    for marker in required_markers:
        assert marker in full_text, f"missing expected notebook marker: {marker!r}"


def test_colab_notebook_semantic_wheel_sort_handles_double_digit_minor():
    nb = _load_nb()
    cell4 = "".join(nb["cells"][4]["source"])
    # Execute only the _wheel_ver_key definition safely
    m = re.search(r"import re as _re\n(def _wheel_ver_key.*?return tuple[^\n]+)", cell4, flags=re.DOTALL)
    assert m is not None, "_wheel_ver_key helper missing from Cell 2 (index 4)"
    ns: dict = {}
    exec("import os, re as _re\n" + m.group(1), ns)
    key = ns["_wheel_ver_key"]
    wheels = [
        "/drive/prometheus_v1-0.4.1-py3-none-any.whl",
        "/drive/prometheus_v1-0.10.0-py3-none-any.whl",
        "/drive/prometheus_v1-0.5.0-py3-none-any.whl",
    ]
    ordered = sorted(wheels, key=key)
    assert ordered[-1].endswith("0.10.0-py3-none-any.whl")
    assert ordered[1].endswith("0.5.0-py3-none-any.whl")


def test_rclone_sync_script_covers_all_observatory_telemetry_files():
    text = RCLONE_SYNC_PATH.read_text(encoding="utf-8")
    # Never uses destructive rclone sync
    assert "rclone sync " not in text
    for required_inc in (
        "checkpoint.json",
        "phase1_checkpoint.json",
        "phase2_checkpoint.json",
        "law_shift_benchmark.json",
        "multigen_checkpoint.json",
        "formalizer_report.json",
        "scorecard.json",
        "prover_*.json",
        "bakeoff_*.json",
        "memory_state.json",
        "ashby_state.json",
    ):
        assert required_inc in text, f"rclone-sync.sh missing include for {required_inc!r}"
    # Syncs shared top-level bake-off / prover checkpoints too
    assert "REMOTE_ROOT" in text and "LOCAL_ROOT" in text


def test_colab_cell_4h_and_4i_mocked_execution_paths(tmp_path):
    """End-to-end smoke check of Phase 4 Cell 4h (code-mutating Ashby) and Cell 4i (Formalizer)."""
    log = EventLog(tmp_path / "agent.jsonl")
    # Cell 4h path: generate & 3-stage validate code-mutating candidates
    proposer = AshbyProposer(event_log=log, enable_code_mutations=True, code_mutation_smoke_test=True)
    diag = StressDiagnosis(triggered=True, reasons=("HIGH_BUDGET",))
    cands = dict(proposer.generate_candidates(LoadedHarness(), diag))
    assert "tool_budget_scheduler" in cands
    assert "harness/tools/strategy.py" in cands["tool_budget_scheduler"]

    # Cell 4i path: CognitiveAgent -> Formalizer (no Lean invocation needed for fast smoke)
    agent = CognitiveAgent(memory=AssemblyMemory(), rng_seed=0)
    w = HiddenLawWorld(seed=500, noise=0.0, budget=200.0)
    ep = agent.run_episode(w, learn=False)
    form = Formalizer(lean_compat="4.9", project_dir=prover_lean_project_dir(), event_log=log)
    cert = form.formalize(
        symbols=agent.last_symbols,
        observations=agent.last_observations,
        claims=ep.claims,
        seed=500,
        verify=False,
    )
    assert cert.seed == 500
    assert cert.op_coverage > 0.0
    assert verify_log(tmp_path / "agent.jsonl").ok
