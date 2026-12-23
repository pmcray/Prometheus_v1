"""Colab & workstation pre-flight readiness checker for Prometheus v1.

Verifies (strictly read-only, no sudo, no network) that:
  1. Package version, ``pyproject.toml``, ``colab/prometheus_runtime.ipynb``,
     and built ``dist/prometheus_v1-*.whl`` are in sync and notebook code cells
     parse cleanly.
  2. Both Lean 4 toolchains (``lean/PrometheusLaws`` v4.34.1 and
     ``lean/PrometheusProver49`` v4.9.0) compile a live seed-0 sanity proof.
  3. Pinned model hashes (``DEFAULT_RUN002_MODEL_PINS`` / ``MODEL_REGISTRY``)
     are valid 40-hex commit SHAs.
  4. ``deploy/rclone-sync.sh`` uses safe two-way ``rclone copy`` (never
     destructive ``rclone sync``) and covers all Observatory Phase 0-4 files.
  5. Optional ``--exchange`` directory passes read-only Observatory snapshot &
     hash-chained log integrity checks.

Usage::

    prometheus-preflight
    prometheus-preflight --skip-lean --json
    prometheus-preflight --exchange /path/to/run-001
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import prometheus
from .bakeoff import MODEL_REGISTRY
from .core import DEFAULT_RUN002_MODEL_PINS, validate_model_pins
from .lab import (
    PROVER_LEAN_TOOLCHAIN,
    HiddenLawWorld,
    mathlib_available,
    prover_lean_project_dir,
    verify_world,
)
from .lab.lean_layer import _lean_bin, _lean_project_dir, lean_version
from .observatory import collect_snapshot


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    ok: bool
    detail: str
    advisory: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_repo_root(start: Path | None = None) -> Path | None:
    candidates = [start] if start is not None else [Path.cwd(), Path(__file__).resolve()]
    for base in candidates:
        for p in (base, *base.parents):
            if (p / "pyproject.toml").is_file() and (p / "colab" / "prometheus_runtime.ipynb").is_file():
                return p
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_preflight(
    *,
    repo_root: Path | str | None = None,
    skip_lean: bool = False,
    exchange: Path | str | None = None,
    governor_home: Path | str | None = None,
) -> list[PreflightCheck]:
    checks: list[PreflightCheck] = []
    root = Path(repo_root) if repo_root is not None else _find_repo_root()
    ver = prometheus.__version__

    # 1. Version parity & notebook syntax
    if root is None:
        checks.append(PreflightCheck("repo_layout", False, "could not locate repo root with pyproject.toml + colab/"))
    else:
        pyproj = (root / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, flags=re.MULTILINE)
        pyproj_ver = m.group(1) if m else None
        checks.append(PreflightCheck(
            "version_parity",
            pyproj_ver == ver,
            f"package={ver}, pyproject={pyproj_ver}",
        ))

        nb_paths = sorted((root / "colab").glob("*.ipynb"))
        ts_re = re.compile(r"\b20\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+UTC\b")
        nb_issues: list[str] = []
        nb_summaries: list[str] = []
        for nb_path in nb_paths:
            try:
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                cells = nb.get("cells", [])
                title_src = "".join(cells[0].get("source", [])) if cells else ""
                title_ok = bool(cells and cells[0].get("cell_type") == "markdown" and ver in title_src)
                ts_ok = bool(ts_re.search(title_src))
                bad_cells: list[str] = []
                n_code = 0
                for idx, c in enumerate(cells):
                    if c.get("cell_type") == "code":
                        n_code += 1
                        try:
                            ast.parse("".join(c.get("source", "")), filename=f"{nb_path.name}:cell_{idx}")
                        except SyntaxError as exc:
                            bad_cells.append(f"cell {idx}: {exc.msg}")
                min_code = 15 if nb_path.name == "prometheus_runtime.ipynb" else 4
                if not (title_ok and ts_ok and not bad_cells and n_code >= min_code):
                    nb_issues.append(
                        f"{nb_path.name}(ver={title_ok},ts={ts_ok},errs={len(bad_cells)},code={n_code})"
                    )
                nb_summaries.append(f"{nb_path.name}:{len(cells)}c")
            except (OSError, json.JSONDecodeError) as exc:
                nb_issues.append(f"{nb_path.name}:read_error({exc})")
        checks.append(PreflightCheck(
            "colab_notebook",
            bool(nb_paths) and not nb_issues,
            f"{len(nb_paths)} notebooks ({', '.join(nb_summaries)})"
            + (f", issues={nb_issues}" if nb_issues else ", version+timestamp+syntax OK"),
        ))

        # 2. Wheel artifact check (advisory if not yet built)
        expected_whl = root / "dist" / f"prometheus_v1-{ver}-py3-none-any.whl"
        if expected_whl.is_file():
            digest = _sha256_file(expected_whl)
            checks.append(PreflightCheck(
                "wheel_artifact",
                True,
                f"{expected_whl.name} sha256={digest[:16]}… ({expected_whl.stat().st_size} bytes)",
            ))
        else:
            checks.append(PreflightCheck(
                "wheel_artifact",
                False,
                f"missing {expected_whl.name} (run `pip wheel --no-deps -w dist .`)",
                advisory=True,
            ))

        # 3. rclone-sync.sh coverage & safety
        sync_path = root / "deploy" / "rclone-sync.sh"
        if sync_path.is_file():
            txt = sync_path.read_text(encoding="utf-8")
            no_destructive = "rclone sync " not in txt
            needed = (
                "law_shift_benchmark.json",
                "multigen_checkpoint.json",
                "formalizer_report.json",
                "prover_*.json",
                "bakeoff_*.json",
                "memory_state.json",
                "ashby_state.json",
            )
            missing = [k for k in needed if k not in txt]
            checks.append(PreflightCheck(
                "rclone_sync_script",
                no_destructive and not missing,
                f"safe_copy_only={no_destructive}, missing_includes={missing}",
            ))
        else:
            checks.append(PreflightCheck("rclone_sync_script", False, "deploy/rclone-sync.sh not found"))

    # 4. Pinned model hashes
    try:
        pins = validate_model_pins(DEFAULT_RUN002_MODEL_PINS)
        qwen_rev = MODEL_REGISTRY["qwen3-8b"].revision
        pins_ok = bool(qwen_rev and len(qwen_rev) == 40)
        checks.append(PreflightCheck(
            "model_pins",
            pins_ok,
            f"run-002 pins={pins}",
        ))
    except ValueError as exc:
        checks.append(PreflightCheck("model_pins", False, str(exc)))

    # 5. Lean 4.34.1 & Lean 4.9.0 toolchains
    if not skip_lean:
        w0 = HiddenLawWorld(seed=0)
        p34 = _lean_project_dir()
        if p34 is not None:
            try:
                v34 = lean_version(project_dir=p34)
                ok34, err34 = verify_world(w0, timeout=60, lean_compat="4.34", project_dir=p34)
                checks.append(PreflightCheck(
                    "lean_434_ground_truth",
                    ok34,
                    f"{v34}" if ok34 else f"FAILED: {err34[:160]}",
                ))
            except (OSError, FileNotFoundError) as exc:
                checks.append(PreflightCheck("lean_434_ground_truth", False, str(exc)))
        else:
            checks.append(PreflightCheck("lean_434_ground_truth", False, "lean/PrometheusLaws not found"))

        p49 = prover_lean_project_dir()
        if p49 is not None:
            try:
                v49 = lean_version(project_dir=p49)
                ok49, err49 = verify_world(w0, timeout=60, lean_compat="4.9", project_dir=p49)
                has_ml = mathlib_available(p49)
                # Also typecheck lakefile.lean against Lean 4.9 Lake DSL so Colab Mathlib setup never fails on syntax
                lf_ok = True
                lf_err = ""
                if (p49 / "lakefile.lean").is_file():
                    lbin = _lean_bin()
                    libdir = subprocess.check_output([lbin, "--print-libdir"], cwd=p49, text=True).strip()
                    lf_res = subprocess.run(
                        [lbin, "lakefile.lean"],
                        cwd=p49,
                        env={**os.environ, "LEAN_PATH": libdir},
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    lf_ok = lf_res.returncode == 0
                    lf_err = (lf_res.stderr or lf_res.stdout).strip()[:160]
                all_ok49 = ok49 and lf_ok
                detail49 = (
                    f"{v49} (lakefile=OK, local_mathlib_cache={has_ml}; Colab Cell 4d-setup caches Mathlib v4.9.0 on /content)"
                    if all_ok49
                    else (f"FAILED: {err49[:160]}" if not ok49 else f"lakefile.lean FAILED: {lf_err}")
                )
                checks.append(PreflightCheck("lean_49_prover", all_ok49, detail49))
            except (OSError, FileNotFoundError, subprocess.SubprocessError) as exc:
                checks.append(PreflightCheck("lean_49_prover", False, str(exc)))
        else:
            checks.append(PreflightCheck("lean_49_prover", False, f"lean/PrometheusProver49 ({PROVER_LEAN_TOOLCHAIN}) not found"))

    # 6. Optional live exchange / Observatory check
    if exchange is not None:
        ex_path = Path(exchange)
        gov_path = Path(governor_home) if governor_home else None
        snap = collect_snapshot(ex_path, governor_home=gov_path)
        logs_ok = all(entry["ok"] for entry in (snap.get("logs") or []))
        hb = snap.get("heartbeat") or {}
        checks.append(PreflightCheck(
            "exchange_snapshot",
            logs_ok and snap["overall_status"] not in ("LOG_CORRUPTED", "BAD_SIGNATURE"),
            f"status={snap['overall_status']}, hb_present={hb.get('present')}, logs_ok={logs_ok}",
        ))

    return checks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prometheus-preflight")
    p.add_argument("--repo-root", default=None, help="Optional repository root path")
    p.add_argument("--skip-lean", action="store_true", help="Skip live Lean 4 compilation checks")
    p.add_argument("--exchange", default=None, help="Optional synced exchange folder to verify read-only")
    p.add_argument("--governor-home", default=None, help="Optional governor home folder")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = p.parse_args(argv)

    checks = run_preflight(
        repo_root=args.repo_root,
        skip_lean=args.skip_lean,
        exchange=args.exchange,
        governor_home=args.governor_home,
    )
    all_required_ok = all(c.ok or c.advisory for c in checks)

    if args.as_json:
        print(json.dumps({
            "ok": all_required_ok,
            "version": prometheus.__version__,
            "checks": [c.to_dict() for c in checks],
        }, indent=2, sort_keys=True))
    else:
        print(f"Prometheus v1 Pre-Flight Check (v{prometheus.__version__})")
        print("-" * 64)
        for c in checks:
            tag = "PASS" if c.ok else ("WARN" if c.advisory else "FAIL")
            print(f"[{tag}] {c.name:<24} {c.detail}")
        print("-" * 64)
        print("Result:", "READY" if all_required_ok else "NOT READY")

    return 0 if all_required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
