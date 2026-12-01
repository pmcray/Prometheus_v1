"""Lean 4 statement and proof generator for Hidden-Law Lab worlds.

Each Hidden-Law Lab world has a finite carrier {0..n-1}, a binary operation (op
table) and a unary map (f).  All eight laws are first-order over this finite
type, so every closed proposition is decidable and can be proved (or refuted)
by ``decide``.

Usage
-----
Single world::

    from prometheus.lab.lean_layer import world_lean_source, verify_lean_source
    src = world_lean_source(HiddenLawWorld(seed=42))
    ok, err = verify_lean_source(src)
    assert ok, err

Batch verification (e.g. 1,000 worlds for Phase 0 exit criterion)::

    prometheus-verify-worlds --seeds 0-999 --workers 8 --out lean/verified_1000_worlds.json

No import is needed: ``Fin``, ``Array``, and ``decide`` are all in Lean core.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .world import HiddenLawWorld

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_LEAN_BINARY: str | None = None
_LAKE_BINARY: str | None = None
_LAKE_LEAN_PATH_CACHE: dict[tuple[str, int], str | None] = {}

_IMPORT_LINE_RE = re.compile(r"^\s*import\s+\S+", re.MULTILINE)
_THEOREM_NAME_RE = re.compile(r"^\s*theorem\s+([A-Za-z0-9_']+)")


PROVER_LEAN_TOOLCHAIN = "leanprover/lean4:v4.9.0"


def _lean_project_dir() -> Path | None:
    """Locate ``lean/PrometheusLaws`` so elan honours its ``lean-toolchain`` pin."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "lean" / "PrometheusLaws"
        if (candidate / "lean-toolchain").is_file():
            return candidate
    return None


def prover_lean_project_dir() -> Path | None:
    """Locate the separate Lean 4.9 prover project (``lean/PrometheusProver49``)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "lean" / "PrometheusProver49"
        if (candidate / "lean-toolchain").is_file():
            return candidate
    return None


def _lean_bin() -> str:
    """Return the path to the ``lean`` executable, searching PATH and ``~/.elan``."""
    global _LEAN_BINARY
    if _LEAN_BINARY is not None:
        return _LEAN_BINARY
    found = shutil.which("lean")
    if found:
        _LEAN_BINARY = found
        return _LEAN_BINARY
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists():
        _LEAN_BINARY = str(elan_lean)
        return _LEAN_BINARY
    raise FileNotFoundError(
        "lean binary not found on PATH or in ~/.elan/bin. "
        "Install Lean 4 via elan: https://github.com/leanprover/elan"
    )


def _lake_bin() -> str | None:
    """Return the path to the ``lake`` executable, searching PATH and ``~/.elan``."""
    global _LAKE_BINARY
    if _LAKE_BINARY is not None:
        return _LAKE_BINARY
    found = shutil.which("lake")
    if found:
        _LAKE_BINARY = found
        return _LAKE_BINARY
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.exists():
        _LAKE_BINARY = str(elan_lake)
        return _LAKE_BINARY
    return None


def _has_imports(source: str) -> bool:
    return bool(_IMPORT_LINE_RE.search(source))


def lake_lean_path(
    project_dir: Path | str | None = None,
    *,
    timeout: int = 30,
) -> str | None:
    """Resolve and cache ``LEAN_PATH`` via ``lake env printenv LEAN_PATH`` for *project_dir*.

    Only invokes ``lake`` when ``<project_dir>/.lake`` exists so lightweight
    stdlib-only verification never pays Lake startup overhead.
    """
    cwd = Path(project_dir) if project_dir is not None else _lean_project_dir()
    if cwd is None or not (cwd / ".lake").is_dir():
        return None
    resolved = str(cwd.resolve())
    manifest = cwd / "lake-manifest.json"
    lake_dir = cwd / ".lake"
    try:
        mtime_ns = max(
            lake_dir.stat().st_mtime_ns,
            manifest.stat().st_mtime_ns if manifest.is_file() else 0,
        )
    except OSError:
        mtime_ns = 0
    cache_key = (resolved, mtime_ns)
    if cache_key in _LAKE_LEAN_PATH_CACHE:
        return _LAKE_LEAN_PATH_CACHE[cache_key]

    lake = _lake_bin()
    if lake is None:
        _LAKE_LEAN_PATH_CACHE[cache_key] = None
        return None
    try:
        res = subprocess.run(
            [lake, "env", "printenv", "LEAN_PATH"],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        lp = res.stdout.strip() if res.returncode == 0 else ""
        val = lp or None
    except (OSError, subprocess.TimeoutExpired):
        val = None
    _LAKE_LEAN_PATH_CACHE[cache_key] = val
    return val


def mathlib_available(project_dir: Path | str | None = None) -> bool:
    """Return True if prebuilt Mathlib ``.olean`` files are available in *project_dir*."""
    cwd = Path(project_dir) if project_dir is not None else prover_lean_project_dir()
    if cwd is None:
        return False
    direct = cwd / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib"
    if (direct / "Mathlib.olean").is_file() or (direct / "Mathlib").is_dir():
        return True
    lp = lake_lean_path(cwd)
    if not lp:
        return False
    for entry in lp.split(os.pathsep):
        if not entry:
            continue
        p = Path(entry)
        if (p / "Mathlib.olean").is_file() or (p / "Mathlib").is_dir():
            return True
    return False


def clear_lake_env_cache() -> None:
    """Clear the cached ``LEAN_PATH`` lookup table (useful after ``lake build``)."""
    _LAKE_LEAN_PATH_CACHE.clear()


def setup_prover_project(
    dest_dir: Path | str,
    *,
    install_mathlib: bool = True,
    timeout: int = 600,
) -> dict[str, Any]:
    """Create/sync a Lean 4.9.0 Lake project at *dest_dir* (e.g. ``/content/PrometheusProver49``).

    Copies ``lean-toolchain`` and ``lakefile.lean`` from ``lean/PrometheusProver49``
    (or writes canonical Lean 4.9.0 / Mathlib v4.9.0 files when installed from a
    wheel where ``lean/`` is not adjacent), optionally runs ``lake update`` +
    ``lake exe cache get``, and sanity-checks both stdlib and Mathlib compilation.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    src_proj = prover_lean_project_dir()

    tc_file = dest / "lean-toolchain"
    if src_proj is not None and (src_proj / "lean-toolchain").is_file():
        tc_text = (src_proj / "lean-toolchain").read_text(encoding="utf-8")
    else:
        tc_text = PROVER_LEAN_TOOLCHAIN + "\n"
    if not tc_file.is_file() or tc_file.read_text(encoding="utf-8") != tc_text:
        tc_file.write_text(tc_text, encoding="utf-8")

    lf_file = dest / "lakefile.lean"
    if src_proj is not None and (src_proj / "lakefile.lean").is_file():
        lf_text = (src_proj / "lakefile.lean").read_text(encoding="utf-8")
    else:
        lf_text = textwrap.dedent("""\
            import Lake
            open Lake DSL

            package PrometheusProver49 where
              name := "PrometheusProver49"

            require mathlib from git
              "https://github.com/leanprover-community/mathlib4.git" @ "v4.9.0"

            lean_lib PrometheusProver49 where
              srcDir := "."
        """)
    if not lf_file.is_file() or lf_file.read_text(encoding="utf-8") != lf_text:
        lf_file.write_text(lf_text, encoding="utf-8")

    err_msg: str | None = None
    if install_mathlib and not mathlib_available(dest):
        lake = _lake_bin()
        if lake is None:
            err_msg = "lake binary not found on PATH or in ~/.elan/bin"
        else:
            try:
                if not (dest / ".lake" / "packages" / "mathlib").is_dir():
                    res_upd = subprocess.run(
                        [lake, "update", "mathlib"],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        cwd=dest,
                    )
                    if res_upd.returncode != 0:
                        err_msg = (res_upd.stderr or res_upd.stdout).strip()[:500]
                if err_msg is None:
                    res_cache = subprocess.run(
                        [lake, "exe", "cache", "get"],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        cwd=dest,
                    )
                    if res_cache.returncode != 0:
                        err_msg = (res_cache.stderr or res_cache.stdout).strip()[:500]
                clear_lake_env_cache()
            except subprocess.TimeoutExpired:
                err_msg = f"Mathlib cache setup timed out after {timeout}s"

    ver = lean_version(project_dir=dest)
    w0 = HiddenLawWorld(seed=0)
    stdlib_ok, stdlib_err = verify_world(w0, timeout=60, lean_compat="4.9", project_dir=dest)
    has_mathlib = mathlib_available(dest)
    mathlib_ok = False
    mathlib_err = ""
    if has_mathlib:
        mathlib_src = world_lean_source(w0, include_proofs=True, lean_compat="4.9", use_mathlib=True)
        mathlib_ok, mathlib_err = verify_lean_source(
            mathlib_src, timeout=120, project_dir=dest, use_lake_env=True
        )
        if not mathlib_ok and err_msg is None:
            err_msg = mathlib_err.strip()[:500]

    return {
        "project_dir": str(dest),
        "lean_version": ver,
        "stdlib_ok": stdlib_ok,
        "stdlib_error": stdlib_err.strip()[:300] if not stdlib_ok else None,
        "mathlib_available": has_mathlib,
        "mathlib_ok": mathlib_ok,
        "mathlib_ready": bool(has_mathlib and mathlib_ok),
        "error": err_msg,
    }


def lean_version(
    timeout: int = 15,
    *,
    project_dir: Path | str | None = None,
) -> str:
    """Return the active Lean version string inside *project_dir* (default: ``lean/PrometheusLaws``)."""
    cwd = Path(project_dir) if project_dir is not None else _lean_project_dir()
    res = subprocess.run(
        [_lean_bin(), "--version"],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
    )
    return res.stdout.strip()


def _op_array(op: list[list[int]], n: int) -> str:
    """Render the op table as a nested Lean Array literal."""
    rows = ", ".join(
        "#[" + ", ".join(str(op[a][b]) for b in range(n)) + "]"
        for a in range(n)
    )
    return f"#[{rows}]"


def _f_array(f: list[int], n: int) -> str:
    """Render the f map as a Lean Array literal."""
    return "#[" + ", ".join(str(f[a]) for a in range(n)) + "]"


def _world_theorems(truth: dict[str, bool], *, include_proofs: bool = True) -> list[str]:
    """Build the 8 (or 9 when f_bijective holds) Lean theorems for *truth*."""
    proof = " := by decide" if include_proofs else " := by sorry"
    theorems: list[str] = []

    if truth["commutative"]:
        theorems.append(f"theorem commutative : ∀ a b : Fin N, op a b = op b a{proof}")
    else:
        theorems.append(f"theorem not_commutative : ¬∀ a b : Fin N, op a b = op b a{proof}")

    if truth["associative"]:
        theorems.append(f"theorem associative : ∀ a b c : Fin N, op (op a b) c = op a (op b c){proof}")
    else:
        theorems.append(f"theorem not_associative : ¬∀ a b c : Fin N, op (op a b) c = op a (op b c){proof}")

    if truth["has_identity"]:
        theorems.append(f"theorem has_identity : ∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a{proof}")
    else:
        theorems.append(f"theorem not_has_identity : ¬∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a{proof}")

    if truth["has_inverses"]:
        theorems.append(
            "theorem has_inverses : "
            "(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ "
            f"∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e){proof}"
        )
    else:
        theorems.append(
            "theorem not_has_inverses : "
            "¬(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ "
            f"∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e){proof}"
        )

    if truth["idempotent"]:
        theorems.append(f"theorem idempotent : ∀ a : Fin N, op a a = a{proof}")
    else:
        theorems.append(f"theorem not_idempotent : ¬∀ a : Fin N, op a a = a{proof}")

    if truth["f_involution"]:
        theorems.append(f"theorem f_involution : ∀ a : Fin N, f (f a) = a{proof}")
    else:
        theorems.append(f"theorem not_f_involution : ¬∀ a : Fin N, f (f a) = a{proof}")

    if truth["f_homomorphism"]:
        theorems.append(f"theorem f_homomorphism : ∀ a b : Fin N, f (op a b) = op (f a) (f b){proof}")
    else:
        theorems.append(f"theorem not_f_homomorphism : ¬∀ a b : Fin N, f (op a b) = op (f a) (f b){proof}")

    if truth["f_bijective"]:
        theorems.append(
            f"theorem f_injective : ∀ a b : Fin N, f a = f b → a = b{proof}\n"
            f"theorem f_surjective : ∀ b : Fin N, ∃ a : Fin N, f a = b{proof}"
        )
    else:
        theorems.append(
            "theorem not_f_bijective : "
            f"¬((∀ a b : Fin N, f a = f b → a = b) ∧ ∀ b : Fin N, ∃ a : Fin N, f a = b){proof}"
        )
    return theorems


_LEAN49_EXISTS_FIN = """\
private def decideExistsFin {n : Nat} (p : Fin n → Prop) [DecidablePred p] : (k : Nat) → k ≤ n → Decidable (∃ i : Fin n, i.val < k ∧ p i)
  | 0, _ => isFalse (fun ⟨i, hi, _⟩ => Nat.not_lt_zero i.val hi)
  | k + 1, hk =>
    match decideExistsFin p k (Nat.le_of_lt hk) with
    | isTrue h => isTrue (let ⟨i, hi, hp⟩ := h; ⟨i, Nat.lt_succ_of_lt hi, hp⟩)
    | isFalse hlt =>
      if hp : p ⟨k, hk⟩ then isTrue ⟨⟨k, hk⟩, Nat.lt_succ_self k, hp⟩
      else isFalse (fun ⟨i, hi, hpi⟩ =>
        match Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
        | Or.inl h => hlt ⟨i, h, hpi⟩
        | Or.inr heq => hp (by cases i; subst heq; exact hpi))

private instance {n : Nat} {p : Fin n → Prop} [DecidablePred p] : Decidable (∃ i : Fin n, p i) :=
  match decideExistsFin p n (Nat.le_refl n) with
  | isTrue h => isTrue (let ⟨i, _, hp⟩ := h; ⟨i, hp⟩)
  | isFalse h => isFalse (fun ⟨i, hp⟩ => h ⟨i, i.isLt, hp⟩)
"""


def _world_defs(
    world: HiddenLawWorld,
    *,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
) -> str:
    n = len(world.symbols)
    op = world._op   # noqa: SLF001  (governor/ground-truth use only)
    f = world._f     # noqa: SLF001
    if lean_compat == "4.9":
        op_expr = "(opTable[a.val]!)[b.val]!"
        f_expr = "fTable[a.val]!"
        # Mathlib already provides Fintype/Decidable (Exists Fin); omit the
        # stdlib helper when use_mathlib=True to avoid duplicate-instance diamonds.
        extra = "" if use_mathlib else ("\n" + _LEAN49_EXISTS_FIN)
    elif lean_compat == "4.34":
        op_expr = "(opTable[a]!)[b]!"
        f_expr = "fTable[a]!"
        extra = ""
    else:
        raise ValueError(f"unsupported lean_compat {lean_compat!r}; expected '4.34' or '4.9'")
    return textwrap.dedent(f"""\
        abbrev N := {n}

        private def opTable : Array (Array (Fin N)) := {_op_array(op, n)}
        def op (a b : Fin N) : Fin N := {op_expr}

        private def fTable : Array (Fin N) := {_f_array(f, n)}
        def f (a : Fin N) : Fin N := {f_expr}
    """) + extra


def _world_header(world: HiddenLawWorld, *, use_mathlib: bool = False) -> str:
    n = len(world.symbols)
    truth = world.ground_truth()
    if use_mathlib:
        import_block = "import Mathlib\n\n"
    else:
        import_block = "-- No imports needed: Fin, Array, and `decide` are in Lean 4 core.\n\n"
    return textwrap.dedent(f"""\
        -- Auto-generated by prometheus.lab.lean_layer
        -- World seed : {world.seed}
        -- Family     : {world.family}
        -- Map kind   : {world.map_kind}
        -- Carrier    : Fin {n}
        -- Laws       : {', '.join(f'{k}={v}' for k, v in truth.items())}

    """) + import_block


def _split_individual_theorems(theorems: Sequence[str]) -> list[tuple[str, str]]:
    """Expand multi-line theorem entries (e.g. f_injective + f_surjective) into ``(name, stmt)`` pairs."""
    out: list[tuple[str, str]] = []
    for entry in theorems:
        for line in entry.splitlines():
            s = line.strip()
            if not s:
                continue
            m = _THEOREM_NAME_RE.match(s)
            if m:
                out.append((m.group(1), s))
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def world_lean_source(
    world: HiddenLawWorld,
    *,
    include_proofs: bool = True,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
) -> str:
    """Return a self-contained Lean 4 source string for *world*.

    The source contains one ``theorem`` per law (two when ``f_bijective``
    holds), each proved by ``decide`` when *include_proofs* is True.
    Pass ``lean_compat="4.9"`` for Lean 4.9.0 / Goedel-Prover-V2 compatibility
    (uses explicit ``.val`` indexing into ``Array``, valid on both 4.9 and 4.34).
    Pass ``use_mathlib=True`` to emit ``import Mathlib`` (for Lean 4.9 + Mathlib
    provers such as Goedel-Prover-V2-8B).
    """
    truth = world.ground_truth()
    header = _world_header(world, use_mathlib=use_mathlib)
    defs = _world_defs(world, lean_compat=lean_compat, use_mathlib=use_mathlib)
    theorems = _world_theorems(truth, include_proofs=include_proofs)
    return header + defs + "\n" + "\n".join(theorems) + "\n"


def world_lean_theorem_sources(
    world: HiddenLawWorld,
    *,
    include_proofs: bool = False,
    lean_compat: str = "4.9",
    use_mathlib: bool = False,
) -> list[tuple[str, str]]:
    """Return one standalone Lean 4 file per theorem for *world*.

    Matches single-theorem provers such as Goedel-Prover-V2-8B, which perform
    best when asked to complete one theorem at a time before assembling the
    world's complete proof certificate.
    """
    truth = world.ground_truth()
    header = _world_header(world, use_mathlib=use_mathlib)
    defs = _world_defs(world, lean_compat=lean_compat, use_mathlib=use_mathlib)
    items = _split_individual_theorems(_world_theorems(truth, include_proofs=include_proofs))
    return [
        (name, header + defs + "\n" + stmt + "\n")
        for name, stmt in items
    ]


def extract_theorem_blocks(source: str) -> dict[str, str]:
    """Extract top-level ``theorem <name> ...`` blocks (including multi-line tactic bodies)."""
    lines = source.splitlines()
    blocks: dict[str, str] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_name, cur_lines
        if cur_name is not None:
            blocks[cur_name] = "\n".join(cur_lines).rstrip()
            cur_name = None
            cur_lines = []

    top_level_starters = (
        "theorem ", "lemma ", "private lemma ", "def ", "private def ",
        "abbrev ", "private instance ", "instance ", "namespace ", "end ",
        "section ", "import ", "open ", "set_option ", "axiom ", "opaque ",
    )
    for line in lines:
        stripped = line.strip()
        is_indented = len(line) > 0 and line[0] in (" ", "\t")
        m = _THEOREM_NAME_RE.match(line) if not is_indented else None
        if m:
            _flush()
            cur_name = m.group(1)
            cur_lines = [line]
        elif cur_name is not None:
            if not is_indented and stripped and stripped.startswith(top_level_starters):
                _flush()
            else:
                cur_lines.append(line)
    _flush()
    return blocks


def assemble_world_proof_file(
    world: HiddenLawWorld,
    theorem_blocks: dict[str, str],
    *,
    lean_compat: str = "4.9",
    use_mathlib: bool = False,
    extra_imports: Sequence[str] = (),
    extra_opens: Sequence[str] = (),
) -> str:
    """Assemble individually proved theorems into one complete world Lean 4 file."""
    truth = world.ground_truth()
    expected_names = [
        name for name, _ in _split_individual_theorems(_world_theorems(truth, include_proofs=False))
    ]
    missing = [name for name in expected_names if name not in theorem_blocks]
    if missing:
        raise ValueError(f"missing theorem proofs for world {world.seed}: {missing}")

    header = _world_header(world, use_mathlib=use_mathlib)
    extra_imp_lines = [
        imp.strip() for imp in dict.fromkeys(extra_imports)
        if imp.strip() and not (use_mathlib and imp.strip() == "import Mathlib")
    ]
    extra_open_lines = [op.strip() for op in dict.fromkeys(extra_opens) if op.strip()]
    prefix_extra = ""
    if extra_imp_lines:
        prefix_extra += "\n".join(extra_imp_lines) + "\n\n"
    if extra_open_lines:
        prefix_extra += "\n".join(extra_open_lines) + "\n\n"

    defs = _world_defs(world, lean_compat=lean_compat, use_mathlib=use_mathlib)
    ordered_blocks = [theorem_blocks[name].strip() for name in expected_names]
    return header + prefix_extra + defs + "\n" + "\n\n".join(ordered_blocks) + "\n"


def batch_lean_source(worlds: Sequence[HiddenLawWorld]) -> str:
    """Combine multiple worlds into one Lean file using isolated namespaces."""
    blocks: list[str] = ["-- Auto-generated batch by prometheus.lab.lean_layer\n"]
    for w in worlds:
        truth = w.ground_truth()
        body = _world_defs(w) + "\n" + "\n".join(_world_theorems(truth, include_proofs=True))
        indented = textwrap.indent(body, "  ")
        blocks.append(f"namespace World_{w.seed}\n{indented}\nend World_{w.seed}\n")
    return "\n".join(blocks)


def verify_lean_source(
    source: str,
    timeout: int = 60,
    *,
    project_dir: Path | str | None = None,
    use_lake_env: bool | None = None,
) -> tuple[bool, str]:
    """Check *source* by piping it to ``lean --stdin`` inside *project_dir* (default: ``lean/PrometheusLaws``).

    When *use_lake_env* is True (or None and *source* contains ``import ...``),
    resolves and caches ``LEAN_PATH`` via ``lake env printenv LEAN_PATH`` so
    Mathlib and Lake packages load cleanly without paying ``lake`` startup cost
    on every verification call.
    """
    lean = _lean_bin()
    cwd = Path(project_dir) if project_dir is not None else _lean_project_dir()
    need_lake = use_lake_env if use_lake_env is not None else _has_imports(source)

    cmd = [lean, "--stdin"]
    env: dict[str, str] | None = None
    if need_lake and cwd is not None:
        lp = lake_lean_path(cwd)
        if lp:
            env = dict(os.environ)
            env["LEAN_PATH"] = lp
        elif use_lake_env is True and (cwd / "lakefile.lean").is_file():
            lake = _lake_bin()
            if lake is not None:
                cmd = [lake, "env", lean, "--stdin"]

    try:
        result = subprocess.run(
            cmd,
            input=source,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"lean --stdin timed out after {timeout}s"
    if result.returncode != 0:
        return False, result.stderr or result.stdout
    return True, ""


def verify_world(
    world: HiddenLawWorld,
    timeout: int = 60,
    *,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
    project_dir: Path | str | None = None,
) -> tuple[bool, str]:
    """Generate and verify the Lean source for *world* in one call."""
    return verify_lean_source(
        world_lean_source(world, lean_compat=lean_compat, use_mathlib=use_mathlib),
        timeout=timeout,
        project_dir=project_dir,
        use_lake_env=True if use_mathlib else None,
    )


@dataclass(frozen=True)
class BatchVerifyResult:
    total_worlds: int
    verified_worlds: int
    failed_seeds: dict[int, str]
    total_theorems: int
    family_counts: dict[str, int]
    lean_version: str
    elapsed_s: float
    digest_sha256: str

    @property
    def ok(self) -> bool:
        return self.verified_worlds == self.total_worlds and not self.failed_seeds

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}


def verify_world_batch(
    seeds: Iterable[int],
    *,
    chunk_size: int = 25,
    workers: int = 4,
    timeout: int = 120,
) -> BatchVerifyResult:
    """Verify ground-truth Lean proofs for all *seeds* in parallel chunks."""
    seed_list = list(seeds)
    t0 = time.monotonic()
    worlds = [HiddenLawWorld(seed=s) for s in seed_list]
    family_counts = dict(sorted(Counter(w.family for w in worlds).items()))
    total_theorems = sum(9 if w.ground_truth()["f_bijective"] else 8 for w in worlds)

    hasher = hashlib.sha256()
    for w in worlds:
        hasher.update(world_lean_source(w).encode("utf-8"))

    chunks = [worlds[i:i + chunk_size] for i in range(0, len(worlds), chunk_size)]
    failed: dict[int, str] = {}

    def _verify_chunk(chunk: list[HiddenLawWorld]) -> dict[int, str]:
        ok, err = verify_lean_source(batch_lean_source(chunk), timeout=timeout)
        if ok:
            return {}
        # Pinpoint exact failing seeds if a chunk fails
        chunk_failures: dict[int, str] = {}
        for w in chunk:
            w_ok, w_err = verify_world(w, timeout=timeout)
            if not w_ok:
                chunk_failures[w.seed] = w_err
        return chunk_failures or {chunk[0].seed: err}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_verify_chunk, c) for c in chunks]
        for fut in as_completed(futs):
            failed.update(fut.result())

    return BatchVerifyResult(
        total_worlds=len(worlds),
        verified_worlds=len(worlds) - len(failed),
        failed_seeds=dict(sorted(failed.items())),
        total_theorems=total_theorems,
        family_counts=family_counts,
        lean_version=lean_version(),
        elapsed_s=round(time.monotonic() - t0, 2),
        digest_sha256=hasher.hexdigest(),
    )


def _parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prometheus-verify-worlds")
    p.add_argument("--seeds", default="0-999", help="Seed range, e.g. 0-999")
    p.add_argument("--chunk-size", type=int, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--out", default=None, help="Optional JSON certificate output path")
    args = p.parse_args(argv)

    seeds = _parse_seeds(args.seeds)
    res = verify_world_batch(
        seeds, chunk_size=args.chunk_size, workers=args.workers, timeout=args.timeout
    )
    payload = {"seeds": args.seeds, **res.to_dict()}
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Verified {res.verified_worlds}/{res.total_worlds} worlds "
        f"({res.total_theorems} theorems) in {res.elapsed_s:.2f}s — "
        f"{'PASS' if res.ok else 'FAIL'}"
    )
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
