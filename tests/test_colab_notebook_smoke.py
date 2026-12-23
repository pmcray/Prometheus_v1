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
from prometheus.common.eventlog import EventLog, verify_log
from prometheus.core import (
    AshbyProposer,
    AssemblyMemory,
    CognitiveAgent,
    Formalizer,
    LoadedHarness,
    StressDiagnosis,
)
from prometheus.lab import HiddenLawWorld, prover_lean_project_dir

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


def test_all_colab_notebooks_have_date_timestamp_and_valid_syntax():
    import warnings

    nb_paths = sorted((REPO_ROOT / "colab").glob("*.ipynb"))
    assert len(nb_paths) >= 2, "expected both full and streamlined notebooks in colab/"
    ts_re = re.compile(r"\b20\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+UTC\b")

    for nb_path in nb_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        assert cells and cells[0]["cell_type"] == "markdown", f"{nb_path.name} cell 0 must be markdown"
        title_src = "".join(cells[0]["source"])
        assert prometheus.__version__ in title_src, f"{nb_path.name} missing version in Cell 0"
        assert ts_re.search(title_src), f"{nb_path.name} missing YYYY-MM-DD HH:MM UTC timestamp in Cell 0"

        code_cells = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        for idx, src in code_cells:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", SyntaxWarning)
                ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
                assert not caught, f"SyntaxWarning in {nb_path.name} cell {idx}: {[str(w.message) for w in caught]}"


def test_streamlined_notebook_zero_edit_forms_and_pin_resolution():
    streamlined_path = REPO_ROOT / "colab" / "prometheus_streamlined.ipynb"
    assert streamlined_path.is_file(), f"missing {streamlined_path}"
    nb = json.loads(streamlined_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert 6 <= len(cells) <= 10, f"expected streamlined notebook (6–10 cells), got {len(cells)}"

    # Every code cell uses Colab form mode so users never have to edit code
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert all(c.get("metadata", {}).get("cellView") == "form" for c in code_cells)

    full_text = "\n".join("".join(c["source"]) for c in cells)
    for marker in (
        'RUN_ID = "auto"  #@param',
        "{allow-input: true}",
        'MODEL_NAME = "qwen3-8b"  #@param',
        'MODEL_PIN_MODE = "auto"  #@param',
        'CORTEX_PIN = ""  #@param',
        'PROVER_PIN = ""  #@param',
        'EXTRA_PINS_JSON = ""  #@param',
        'MODEL_OVERRIDE = "use_session_model"  #@param',
        'ARC_SPLIT_MODE = "full_400_eval"  #@param',
        "include_synthetic_arc=False",
        'INCLUDE_ARC3 = True  #@param',
        "include_arc3=INCLUDE_ARC3",
        "run_official_arc_benchmark",
        "run_hegemon_long_horizon_gauntlet",
        "verify_run_integrity",
        "gate.check_heartbeat()",
    ):
        assert marker in full_text, f"streamlined notebook missing marker: {marker!r}"

    # Extract and unit-test pure helpers from Cell 1 (_wheel_ver_key, _normalize_pin, _resolve_model_pins)
    cell1_src = "".join(cells[1]["source"])
    m = re.search(
        r"(def _wheel_ver_key.*?return pins\n)",
        cell1_src,
        flags=re.DOTALL,
    )
    assert m is not None, "helper definitions missing from streamlined Cell 1"
    ns: dict = {}
    exec("import json, os, re as _re\n" + m.group(1), ns)
    wheel_key = ns["_wheel_ver_key"]
    norm_pin = ns["_normalize_pin"]
    resolve_pins = ns["_resolve_model_pins"]

    # Semantic wheel sorting
    wheels = [
        "/drive/prometheus_v1-0.4.1-py3-none-any.whl",
        "/drive/prometheus_v1-0.12.0-py3-none-any.whl",
        "/drive/prometheus_v1-0.9.0-py3-none-any.whl",
    ]
    assert sorted(wheels, key=wheel_key)[-1].endswith("0.12.0-py3-none-any.whl")

    # Bare 40-hex SHA auto-prefixes the model name
    sha = "a" * 40
    assert norm_pin(sha, "qwen3-8b") == f"qwen3-8b@{sha}"
    assert norm_pin(f"gemma4-31b@{sha}", "qwen3-8b") == f"gemma4-31b@{sha}"

    from types import SimpleNamespace

    fake_reg = {"qwen3-8b": SimpleNamespace(revision="b" * 40, role="cortex")}
    # Auto mode: run-001 stays unpinned; run-002 auto-pins from registry; spec_pins takes priority
    assert resolve_pins(run_id="run-001", model_name="qwen3-8b", pin_mode="auto", registry=fake_reg) == {}
    assert resolve_pins(run_id="run-002", model_name="qwen3-8b", pin_mode="auto", registry=fake_reg) == {
        "cortex": f"qwen3-8b@{'b' * 40}"
    }
    assert resolve_pins(
        run_id="hegemon-run-001",
        model_name="qwen3-8b",
        pin_mode="auto",
        spec_pins={"cortex": f"qwen3-8b@{'c' * 40}"},
        registry=fake_reg,
    ) == {"cortex": f"qwen3-8b@{'c' * 40}"}
    # Explicit form fields merge cleanly without editing code
    merged = resolve_pins(
        run_id="run-001",
        model_name="qwen3-8b",
        pin_mode="auto",
        cortex_pin=sha,
        prover_pin="d" * 40,
        extra_pins_json=json.dumps({"planner": "e" * 40}),
        registry=fake_reg,
    )
    assert merged == {
        "cortex": f"qwen3-8b@{sha}",
        "prover": f"goedel-prover-v2-8b@{'d' * 40}",
        "planner": f"qwen3-8b@{'e' * 40}",
    }
