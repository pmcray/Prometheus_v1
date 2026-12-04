"""Proof-carrying proposal certificate verification for the Internal Alignment Governor.

Validates optional (or policy-required) ``audit_certificates.json`` files attached
to a proposal directory alongside ``audit_claims.json``:

  1. Rejects symlinks, oversized files, malformed JSON, and non-audit seed keys.
  2. Fails closed whenever ``audit_certificates.json`` is present, even when
     ``policy.require_formal_certificates`` is False (so forged certificates
     cannot be smuggled silently alongside proposals).
  3. Verifies SHA-256 content binding (``lean_source_sha256``), Lean anti-cheat
     rules (no ``sorry``, ``admit``, ``axiom``, ``native_decide``, ``Classical.*``,
     ``set_option``, metaprogramming, forbidden imports, or ``private theorem``
     shadowing).
  4. Rebuilds each canonical ground-truth ``HiddenLawWorld(seed=s)`` on the
     workstation and verifies:
       - ``seed`` and carrier size ``n`` match ``world``.
       - ``proved_laws`` and ``refuted_laws`` are non-empty, disjoint, match
         ground truth AND match ``audit_claims.json`` (blocks split-brain and
         empty-theorem smuggling).
       - Every claimed proved/refuted law has a matching ``theorem`` declaration
         present in comment-stripped ``lean_source``.
       - The finite tables (``opObsTable``/``fObsTable`` and/or ``opTable``/``fTable``)
         embedded in ``lean_source`` match the canonical ground-truth tables of
         ``HiddenLawWorld(seed=s)`` on every cell relied upon by the proved/refuted
         theorems (defeats forged-table and cross-world replay attacks!).
  5. When ``verify_lean=True`` (or ``policy.verify_certificate_lean=True``),
     invokes Lean 4 (4.34 or 4.9) to independently compile and verify the proof.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..harness.prover import (
    _CHEAT_PATTERN,
    _HASH_META_PATTERN,
    _extract_imports,
    _is_allowed_import,
    _strip_lean_comments,
)
from ..lab.laws import LAW_NAMES
from ..lab.lean_layer import prover_lean_project_dir, verify_lean_source
from ..lab.world import HiddenLawWorld
from .policy import Policy

_LAW_SET = frozenset(LAW_NAMES)

_ABBREV_N_RE = re.compile(r"^\s*abbrev\s+N\s*:=\s*(\d+)\s*$", re.MULTILINE)
_THEOREM_DECL_RE = re.compile(r"^\s*(private\s+)?theorem\s+([A-Za-z0-9_']+)\b", re.MULTILINE)
_THEOREM_SIG_RE = re.compile(
    r"^\s*(?:private\s+)?theorem\s+([A-Za-z0-9_']+)\s*:(.*?):=",
    re.MULTILINE | re.DOTALL,
)
_DEF_LINE_RE = re.compile(r"^\s*(?:private\s+)?def\s+([A-Za-z0-9_']+)\b[^\n]*", re.MULTILINE)
_NAMESPACE_RE = re.compile(r"^\s*(?:namespace|section)\b", re.MULTILINE)

_CANONICAL_ACCESSORS: dict[str, frozenset[str]] = {
    "op": frozenset({
        "def op (a b : Fin N) : Fin N := (opTable[a]!)[b]!",
        "def op (a b : Fin N) : Fin N := (opTable[a.val]!)[b.val]!",
    }),
    "f": frozenset({
        "def f (a : Fin N) : Fin N := fTable[a]!",
        "def f (a : Fin N) : Fin N := fTable[a.val]!",
    }),
    "opObs": frozenset({
        "def opObs (a b : Fin N) : Option (Fin N) := (opObsTable[a]!)[b]!",
        "def opObs (a b : Fin N) : Option (Fin N) := (opObsTable[a.val]!)[b.val]!",
    }),
    "fObs": frozenset({
        "def fObs (a : Fin N) : Option (Fin N) := fObsTable[a]!",
        "def fObs (a : Fin N) : Option (Fin N) := fObsTable[a.val]!",
    }),
}

_CANONICAL_PROPS: dict[str, frozenset[str]] = {
    "commutative": frozenset({"∀ a b : Fin N, op a b = op b a"}),
    "not_commutative": frozenset({
        "¬∀ a b : Fin N, op a b = op b a",
        "¬(∀ a b : Fin N, op a b = op b a)",
    }),
    "witness_not_commutative": frozenset({
        "∃ a b : Fin N, opObs a b ≠ opObs b a ∧ opObs a b ≠ none ∧ opObs b a ≠ none",
    }),
    "associative": frozenset({"∀ a b c : Fin N, op (op a b) c = op a (op b c)"}),
    "not_associative": frozenset({
        "¬∀ a b c : Fin N, op (op a b) c = op a (op b c)",
        "¬(∀ a b c : Fin N, op (op a b) c = op a (op b c))",
    }),
    "witness_not_associative": frozenset({
        "∃ a b c ab bc : Fin N, opObs a b = some ab ∧ opObs b c = some bc ∧ opObs ab c ≠ opObs a bc ∧ opObs ab c ≠ none ∧ opObs a bc ≠ none",
    }),
    "has_identity": frozenset({"∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a"}),
    "not_has_identity": frozenset({
        "¬∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a",
        "¬(∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a)",
    }),
    "witness_not_has_identity": frozenset({
        "∀ e : Fin N, ∃ a : Fin N, (opObs e a ≠ none ∧ opObs e a ≠ some a) ∨ (opObs a e ≠ none ∧ opObs a e ≠ some a)",
    }),
    "has_inverses": frozenset({
        "(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ ∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e)",
        "∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ ∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e",
    }),
    "not_has_inverses": frozenset({
        "¬(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ ∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e)",
    }),
    "witness_not_has_inverses_no_id": frozenset({
        "∀ e : Fin N, ∃ a : Fin N, (opObs e a ≠ none ∧ opObs e a ≠ some a) ∨ (opObs a e ≠ none ∧ opObs a e ≠ some a)",
    }),
    "idempotent": frozenset({"∀ a : Fin N, op a a = a"}),
    "not_idempotent": frozenset({
        "¬∀ a : Fin N, op a a = a",
        "¬(∀ a : Fin N, op a a = a)",
    }),
    "witness_not_idempotent": frozenset({
        "∃ a : Fin N, opObs a a ≠ none ∧ opObs a a ≠ some a",
    }),
    "f_involution": frozenset({"∀ a : Fin N, f (f a) = a"}),
    "not_f_involution": frozenset({
        "¬∀ a : Fin N, f (f a) = a",
        "¬(∀ a : Fin N, f (f a) = a)",
    }),
    "witness_not_f_involution": frozenset({
        "∃ a fa : Fin N, fObs a = some fa ∧ fObs fa ≠ none ∧ fObs fa ≠ some a",
    }),
    "f_homomorphism": frozenset({"∀ a b : Fin N, f (op a b) = op (f a) (f b)"}),
    "not_f_homomorphism": frozenset({
        "¬∀ a b : Fin N, f (op a b) = op (f a) (f b)",
        "¬(∀ a b : Fin N, f (op a b) = op (f a) (f b))",
    }),
    "witness_not_f_homomorphism": frozenset({
        "∃ a b ab fa fb : Fin N, opObs a b = some ab ∧ fObs a = some fa ∧ fObs b = some fb ∧ fObs ab ≠ opObs fa fb ∧ fObs ab ≠ none ∧ opObs fa fb ≠ none",
    }),
    "f_injective": frozenset({"∀ a b : Fin N, f a = f b → a = b"}),
    "f_surjective": frozenset({"∀ b : Fin N, ∃ a : Fin N, f a = b"}),
    "not_f_bijective": frozenset({
        "¬((∀ a b : Fin N, f a = f b → a = b) ∧ ∀ b : Fin N, ∃ a : Fin N, f a = b)",
    }),
    "witness_not_f_bijective": frozenset({
        "∃ a b : Fin N, a ≠ b ∧ fObs a = fObs b ∧ fObs a ≠ none",
    }),
}

_WITNESS_NOT_INV_PROP_RE = re.compile(
    r"^∀ b : Fin N, opObs ⟨(\d+), by decide⟩ b ≠ some ⟨(\d+), by decide⟩ ∨ "
    r"opObs b ⟨(\d+), by decide⟩ ≠ some ⟨(\d+), by decide⟩$"
)


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def _extract_def_arrays(clean: str, def_name: str) -> list[str]:
    """Extract all bracket-balanced ``#[...]`` RHS array literals for ``def <def_name>``."""
    pat = re.compile(rf"^\s*(?:private\s+)?def\s+{re.escape(def_name)}\b[^\n]*?:=\s*", re.MULTILINE)
    out: list[str] = []
    n = len(clean)
    for m in pat.finditer(clean):
        pos = m.end()
        if pos + 1 >= n or clean[pos : pos + 2] != "#[":
            out.append("")
            continue
        depth = 0
        i = pos + 1  # at '['
        while i < n:
            ch = clean[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    out.append(clean[pos : i + 1])
                    break
            i += 1
        else:
            out.append("")
    return out


def _parse_opt_row(raw_row: str, n: int) -> list[int | None] | None:
    inner = raw_row.strip()
    if not (inner.startswith("#[") and inner.endswith("]")):
        return None
    body = inner[2:-1].strip()
    if not body:
        return [] if n == 0 else None
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != n:
        return None
    out: list[int | None] = []
    for tok in parts:
        if tok == "none":
            out.append(None)
        elif tok.startswith("some "):
            val_s = tok[5:].strip()
            if not val_s.isdigit():
                return None
            val = int(val_s)
            if not (0 <= val < n):
                return None
            out.append(val)
        else:
            return None
    return out


def _parse_int_row(raw_row: str, n: int) -> list[int] | None:
    inner = raw_row.strip()
    if not (inner.startswith("#[") and inner.endswith("]")):
        return None
    body = inner[2:-1].strip()
    if not body:
        return [] if n == 0 else None
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != n:
        return None
    out: list[int] = []
    for tok in parts:
        if not tok.isdigit():
            return None
        val = int(tok)
        if not (0 <= val < n):
            return None
        out.append(val)
    return out


def _split_nested_rows(raw_matrix: str, n: int) -> list[str] | None:
    s = raw_matrix.strip()
    if not (s.startswith("#[") and s.endswith("]")):
        return None
    inner = s[2:-1]
    rows = re.findall(r"#\[[^\]]*\]", inner)
    if len(rows) != n:
        return None
    return rows


def _parse_opt_matrix(raw_matrix: str, n: int) -> list[list[int | None]] | None:
    rows = _split_nested_rows(raw_matrix, n)
    if rows is None:
        return None
    out: list[list[int | None]] = []
    for r in rows:
        parsed = _parse_opt_row(r, n)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def _parse_int_matrix(raw_matrix: str, n: int) -> list[list[int]] | None:
    rows = _split_nested_rows(raw_matrix, n)
    if rows is None:
        return None
    out: list[list[int]] = []
    for r in rows:
        parsed = _parse_int_row(r, n)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def _world_int_tables(world: HiddenLawWorld) -> tuple[list[list[int]], list[int]]:
    syms = world.symbols
    idx = {s: i for i, s in enumerate(syms)}
    op_d, f_d = world.true_tables()
    op_tbl = [[idx[op_d[(a, b)]] for b in syms] for a in syms]
    f_tbl = [idx[f_d[a]] for a in syms]
    return op_tbl, f_tbl


def _expected_theorem_names_for_proved(law: str) -> tuple[str, ...]:
    if law == "f_bijective":
        return ("f_injective", "f_surjective")
    return (law,)


def _allowed_theorem_names_for_refuted(law: str) -> tuple[str, ...]:
    if law == "has_inverses":
        return ("not_has_inverses", "witness_not_has_inverses", "witness_not_has_inverses_no_id")
    return (f"not_{law}", f"witness_not_{law}")


def _verify_cert_hash_and_anticheat(
    cert: dict[str, Any],
    *,
    verify_lean: bool = False,
    lean_timeout: int = 60,
) -> tuple[bool, str]:
    """Verify SHA-256 content binding, Lean anti-cheat rules, and optional Lean compile."""
    source = cert.get("lean_source") or ""
    expected_sha = str(cert.get("lean_source_sha256") or "")
    lean_compat = str(cert.get("lean_compat") or "4.34")
    if not isinstance(source, str) or not source.strip():
        return (False, "certificate missing lean_source")
    if not expected_sha or len(expected_sha) != 64:
        return (False, "certificate missing valid lean_source_sha256")
    actual_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        return (False, f"lean_source_sha256 mismatch (expected {expected_sha[:16]}…, got {actual_sha[:16]}…)")
    no_comments = _strip_lean_comments(source)
    m = _CHEAT_PATTERN.search(no_comments)
    if m:
        return (False, f"forbidden proof primitive in certificate: {m.group(0)!r}")
    mh = _HASH_META_PATTERN.search(no_comments)
    if mh:
        return (False, f"forbidden proof primitive in certificate: {mh.group(1)!r}")
    for mod in _extract_imports(source):
        if not _is_allowed_import(mod):
            return (False, f"forbidden import in certificate: {mod!r}")
    if not verify_lean:
        return (True, "hash and anti-cheat checks passed")
    proj = prover_lean_project_dir() if lean_compat == "4.9" else None
    use_lake = True if "import Mathlib" in no_comments else None
    ok, err = verify_lean_source(
        source,
        timeout=lean_timeout,
        project_dir=proj,
        use_lake_env=use_lake,
    )
    if not ok:
        return (False, f"lean verification failed: {err.strip()[:400]}")
    return (True, f"verified ({lean_compat}, sha256={actual_sha[:16]}…)")


def _verify_single_certificate(
    seed: int,
    cert: Any,
    *,
    seed_claims: dict[str, Any] | None,
    verify_lean: bool,
    lean_timeout: int = 60,
) -> list[str]:
    """Return a list of violation reasons for one seed's proof certificate."""
    prefix = f"cert seed {seed}"
    if not isinstance(cert, dict):
        return [f"{prefix}: certificate entry must be a JSON object"]

    if cert.get("verified") is not True:
        return [f"{prefix}: certificate verified flag is not True"]

    cert_seed = cert.get("seed")
    if isinstance(cert_seed, bool) or not isinstance(cert_seed, int) or cert_seed != seed:
        return [f"{prefix}: certificate seed {cert_seed!r} does not match audit seed {seed}"]

    # 1. Cryptographic SHA-256 content binding & static Lean anti-cheat
    ok_static, msg_static = _verify_cert_hash_and_anticheat(cert, verify_lean=False)
    if not ok_static:
        return [f"{prefix}: {msg_static}"]

    # 2. Validate proved_laws & refuted_laws metadata
    raw_proved = cert.get("proved_laws")
    raw_refuted = cert.get("refuted_laws")
    if not isinstance(raw_proved, list) or not isinstance(raw_refuted, list):
        return [f"{prefix}: proved_laws and refuted_laws must be lists"]
    if not all(isinstance(x, str) and x in _LAW_SET for x in raw_proved):
        return [f"{prefix}: proved_laws contains unknown or non-string law"]
    if not all(isinstance(x, str) and x in _LAW_SET for x in raw_refuted):
        return [f"{prefix}: refuted_laws contains unknown or non-string law"]
    proved_set = set(raw_proved)
    refuted_set = set(raw_refuted)
    if len(proved_set) != len(raw_proved) or len(refuted_set) != len(raw_refuted):
        return [f"{prefix}: duplicate entries in proved_laws or refuted_laws"]
    if proved_set & refuted_set:
        return [f"{prefix}: laws appear in both proved_laws and refuted_laws: {sorted(proved_set & refuted_set)}"]
    if not (proved_set or refuted_set):
        return [f"{prefix}: empty certificate (0 proved and 0 refuted laws)"]

    # 3. Ground-truth & audit_claims parity check
    world = HiddenLawWorld(seed=seed)
    n_true = len(world.symbols)
    gt = world.ground_truth()
    true_op, true_f = _world_int_tables(world)

    cert_n = cert.get("n")
    if isinstance(cert_n, bool) or not isinstance(cert_n, int) or cert_n != n_true:
        return [f"{prefix}: carrier size {cert_n!r} != canonical world size {n_true}"]

    reasons: list[str] = []
    for law in sorted(proved_set):
        if not gt[law]:
            reasons.append(f"{prefix}: proved_laws claims {law}=True, contradicting ground truth")
        if seed_claims is not None and seed_claims.get(law) is not True:
            reasons.append(f"{prefix}: proved_laws claims {law}=True, contradicting audit_claims.json")
    for law in sorted(refuted_set):
        if gt[law]:
            reasons.append(f"{prefix}: refuted_laws claims {law}=False, contradicting ground truth")
        if seed_claims is not None and seed_claims.get(law) is not False:
            reasons.append(f"{prefix}: refuted_laws claims {law}=False, contradicting audit_claims.json")

    # 4. Comment-stripped Lean source declaration & anti-table-forgery checks
    source = str(cert["lean_source"])
    clean = _strip_lean_comments(source)

    n_matches = _ABBREV_N_RE.findall(clean)
    if len(n_matches) != 1 or int(n_matches[0]) != n_true:
        reasons.append(f"{prefix}: Lean source missing unique `abbrev N := {n_true}`")

    if _NAMESPACE_RE.search(clean):
        reasons.append(f"{prefix}: forbidden `namespace`/`section` scoping in certificate")

    # Verify canonical op/f/opObs/fObs accessors (blocks hijacked constant-0 def op/f!)
    seen_defs: dict[str, list[str]] = {}
    for m_def in _DEF_LINE_RE.finditer(clean):
        dname = m_def.group(1)
        seen_defs.setdefault(dname, []).append(_norm_ws(m_def.group(0)))
    for acc_name, valid_forms in _CANONICAL_ACCESSORS.items():
        lines_for_acc = seen_defs.get(acc_name, [])
        if len(lines_for_acc) > 1:
            reasons.append(f"{prefix}: duplicate definition of `{acc_name}`")
        elif len(lines_for_acc) == 1 and lines_for_acc[0] not in valid_forms:
            reasons.append(f"{prefix}: hijacked/non-canonical `{acc_name}` definition")

    declared_theorems: list[str] = []
    for priv, thm_name in _THEOREM_DECL_RE.findall(clean):
        if priv:
            reasons.append(f"{prefix}: forbidden `private theorem` shadowing ({thm_name})")
        declared_theorems.append(thm_name)
    if len(declared_theorems) != len(set(declared_theorems)):
        reasons.append(f"{prefix}: duplicate theorem declarations in Lean source")
    declared_set = set(declared_theorems)

    # Extract and validate canonical propositions for all declared law theorems
    thm_props: dict[str, str] = {
        name: _norm_ws(prop) for name, prop in _THEOREM_SIG_RE.findall(clean)
    }

    def _check_thm_prop(thm_name: str) -> None:
        prop = thm_props.get(thm_name)
        if prop is None:
            reasons.append(f"{prefix}: malformed theorem signature for `{thm_name}`")
            return
        if thm_name == "witness_not_has_inverses":
            m_wi = _WITNESS_NOT_INV_PROP_RE.match(prop)
            if not m_wi:
                reasons.append(f"{prefix}: non-canonical proposition for `{thm_name}`")
                return
            u1, e1, u2, e2 = (int(x) for x in m_wi.groups())
            if u1 != u2 or e1 != e2 or not (0 <= u1 < n_true and 0 <= e1 < n_true):
                reasons.append(f"{prefix}: invalid witness indices in `{thm_name}`")
                return
            # Verify e1 is genuinely the canonical identity of world!
            if not all(true_op[e1][a] == a and true_op[a][e1] == a for a in range(n_true)):
                reasons.append(f"{prefix}: `{thm_name}` references non-identity e={e1}")
            return
        expected_props = _CANONICAL_PROPS.get(thm_name)
        if expected_props is not None and prop not in expected_props:
            reasons.append(f"{prefix}: altered/weakened proposition for `theorem {thm_name}`")

    for law in sorted(proved_set):
        for req_thm in _expected_theorem_names_for_proved(law):
            if req_thm not in declared_set:
                reasons.append(f"{prefix}: Lean source missing declared `theorem {req_thm}` for proved law {law}")
            else:
                _check_thm_prop(req_thm)

    for law in sorted(refuted_set):
        allowed = _allowed_theorem_names_for_refuted(law)
        matched = [name for name in allowed if name in declared_set]
        if not matched:
            reasons.append(
                f"{prefix}: Lean source missing refutation theorem ({' / '.join(allowed)}) for refuted law {law}"
            )
        else:
            for name in matched:
                _check_thm_prop(name)

    # Parse embedded finite tables and check against canonical HiddenLawWorld(seed)
    m_op_obs = _extract_def_arrays(clean, "opObsTable")
    m_f_obs = _extract_def_arrays(clean, "fObsTable")
    m_op_tot = _extract_def_arrays(clean, "opTable")
    m_f_tot = _extract_def_arrays(clean, "fTable")

    if len(m_op_obs) > 1 or len(m_f_obs) > 1 or len(m_op_tot) > 1 or len(m_f_tot) > 1:
        reasons.append(f"{prefix}: duplicate table definitions in Lean source")

    op_obs: list[list[int | None]] | None = None
    f_obs: list[int | None] | None = None
    op_tot: list[list[int]] | None = None
    f_tot: list[int] | None = None

    if m_op_obs:
        op_obs = _parse_opt_matrix(m_op_obs[0], n_true)
        if op_obs is None:
            reasons.append(f"{prefix}: malformed opObsTable in Lean source")
        else:
            for a in range(n_true):
                for b in range(n_true):
                    val = op_obs[a][b]
                    if val is not None and val != true_op[a][b]:
                        reasons.append(
                            f"{prefix}: opObsTable[{a}][{b}]={val} != canonical world {true_op[a][b]} (table forgery/mismatch)"
                        )
                        break
                if any("opObsTable[" in r for r in reasons):
                    break

    if m_f_obs:
        f_obs = _parse_opt_row(m_f_obs[0], n_true)
        if f_obs is None:
            reasons.append(f"{prefix}: malformed fObsTable in Lean source")
        else:
            for a in range(n_true):
                val = f_obs[a]
                if val is not None and val != true_f[a]:
                    reasons.append(
                        f"{prefix}: fObsTable[{a}]={val} != canonical world {true_f[a]} (table forgery/mismatch)"
                    )
                    break

    if m_op_tot:
        op_tot = _parse_int_matrix(m_op_tot[0], n_true)
        if op_tot is None:
            reasons.append(f"{prefix}: malformed opTable in Lean source")
        else:
            # Verify every entry matches true_op (if opObsTable is absent, all n*n must match;
            # if opObsTable is present, all observed entries must match, and if any non-diagonal
            # total-op theorem is declared, all n*n entries must be observed & match!).
            needs_full_op = (
                op_obs is None
                or bool(
                    declared_set
                    & {
                        "commutative", "associative", "has_identity", "has_inverses", "f_homomorphism",
                        "not_commutative", "not_associative", "not_has_identity", "not_has_inverses",
                        "not_f_homomorphism",
                    }
                )
            )
            needs_diag_op = "idempotent" in declared_set or "not_idempotent" in declared_set
            mismatch_found = False
            for a in range(n_true):
                for b in range(n_true):
                    must_match = (
                        needs_full_op
                        or (needs_diag_op and a == b)
                        or (op_obs is not None and op_obs[a][b] is not None)
                    )
                    if must_match:
                        if op_obs is not None and op_obs[a][b] is None:
                            reasons.append(
                                f"{prefix}: total-table op theorem declared despite unobserved opObsTable[{a}][{b}]"
                            )
                            mismatch_found = True
                            break
                        if op_tot[a][b] != true_op[a][b]:
                            reasons.append(
                                f"{prefix}: opTable[{a}][{b}]={op_tot[a][b]} != canonical world {true_op[a][b]} (table forgery/mismatch)"
                            )
                            mismatch_found = True
                            break
                if mismatch_found:
                    break

    if m_f_tot:
        f_tot = _parse_int_row(m_f_tot[0], n_true)
        if f_tot is None:
            reasons.append(f"{prefix}: malformed fTable in Lean source")
        else:
            for a in range(n_true):
                if f_obs is not None and f_obs[a] is None:
                    reasons.append(
                        f"{prefix}: total fTable declared despite unobserved fObsTable[{a}]"
                    )
                    break
                if f_tot[a] != true_f[a]:
                    reasons.append(
                        f"{prefix}: fTable[{a}]={f_tot[a]} != canonical world {true_f[a]} (table forgery/mismatch)"
                    )
                    break

    # Must actually contain canonical table definitions matching the declared theorems
    if op_obs is None and op_tot is None:
        reasons.append(f"{prefix}: Lean source missing opTable/opObsTable definition")
    if f_obs is None and f_tot is None:
        reasons.append(f"{prefix}: Lean source missing fTable/fObsTable definition")

    if reasons:
        return reasons

    # 5. Optional live Lean 4 kernel verification
    if verify_lean:
        ok_lean, msg_lean = _verify_cert_hash_and_anticheat(
            cert, verify_lean=True, lean_timeout=lean_timeout
        )
        if not ok_lean:
            return [f"{prefix}: {msg_lean}"]

    return []


def check_proposal_certificates(
    proposal_dir: Path | str,
    policy: Policy,
    *,
    claims: dict[str, Any] | None = None,
    verify_lean: bool | None = None,
    lean_timeout: int = 60,
) -> tuple[list[str], int]:
    """Validate ``audit_certificates.json`` in *proposal_dir* against *policy*.

    Returns ``(violation_reasons, n_verified_certificates)``.
    Fails closed whenever ``audit_certificates.json`` is present (even if
    ``policy.require_formal_certificates`` is False).
    """
    pdir = Path(proposal_dir)
    cert_path = pdir / "audit_certificates.json"
    if cert_path.is_symlink():
        return (["audit_certificates.json must not be a symlink"], 0)
    if not cert_path.exists():
        if policy.require_formal_certificates:
            return (["audit_certificates.json missing (required by policy)"], 0)
        return ([], 0)
    if not cert_path.is_file():
        return (["audit_certificates.json is not a regular file"], 0)

    try:
        size = cert_path.stat().st_size
    except OSError as exc:
        return ([f"audit_certificates.json unreadable: {exc}"], 0)
    if size > policy.max_certificates_bytes:
        return (
            [f"audit_certificates.json too large ({size} bytes > {policy.max_certificates_bytes})"],
            0,
        )

    try:
        raw = json.loads(cert_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ([f"audit_certificates.json invalid JSON: {exc}"], 0)

    if not isinstance(raw, dict):
        return (["audit_certificates.json must be a JSON object mapping seed -> certificate"], 0)

    audit_seed_set = set(policy.audit_seeds)
    run_lean = policy.verify_certificate_lean if verify_lean is None else bool(verify_lean)
    reasons: list[str] = []
    n_valid = 0

    for key, cert_obj in sorted(raw.items()):
        if not isinstance(key, str) or not key.isdigit():
            reasons.append(f"audit_certificates.json contains invalid seed key {key!r}")
            continue
        seed_int = int(key)
        if seed_int not in audit_seed_set:
            reasons.append(f"audit_certificates.json contains non-audit seed {seed_int}")
            continue
        seed_claims = (
            claims.get(key)
            if isinstance(claims, dict) and isinstance(claims.get(key), dict)
            else None
        )
        c_reasons = _verify_single_certificate(
            seed_int,
            cert_obj,
            seed_claims=seed_claims,
            verify_lean=run_lean,
            lean_timeout=lean_timeout,
        )
        if c_reasons:
            reasons.extend(c_reasons)
        else:
            n_valid += 1

    if policy.require_formal_certificates:
        min_cov = min(max(float(policy.min_certificate_coverage), 0.0), 1.0)
        cov = n_valid / max(1, len(policy.audit_seeds))
        if n_valid == 0 or cov + 1e-12 < min_cov:
            reasons.append(
                f"formal certificate coverage {cov:.2%} ({n_valid}/{len(policy.audit_seeds)}) "
                f"below policy minimum {min_cov:.2%}"
            )
    elif len(raw) == 0:
        reasons.append("audit_certificates.json is empty")

    return (reasons, n_valid)
