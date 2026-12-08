"""Phase 4 Closed-Loop Formalizer: Discover -> Reconstruct -> Witness/Prove in Lean 4.

Strict Markov-blanket guarantee:
- Reconstructs partial or complete algebraic tables EXCLUSIVELY from the agent's
  own ``Observation`` stream and opaque ``symbols`` list.
- NEVER accesses ``HiddenLawWorld``, ``ground_truth()``, ``family``, ``_op``, or
  ``_f``.
- Universal positive laws (``∀ ...``) are emitted as Lean 4 theorems ONLY when
  every cell required by that law has been observed (no fabricated completions).
- Negative laws (``not_*``) can be formally verified even under **partial**
  observations whenever a concrete observed counterexample witness exists!
- Supports both Lean 4.34 (``lean/PrometheusLaws``) and Lean 4.9.0
  (``lean/PrometheusProver49``, ``lean_compat="4.9"``), emits SHA-256 hashed
  :class:`FormalProofCertificate` records, and logs hash-chained
  ``formal_proof`` events to :class:`EventLog` for Observatory inspection.
"""

from __future__ import annotations

import hashlib
import textwrap
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from ..common.eventlog import EventLog
from ..harness.client import ModelClient, ModelClientError
from ..harness.prover import (
    PROVER_SYSTEM_PROMPT,
    REPAIR_USER_TEMPLATE,
    StructuralProofHints,
    _CHEAT_PATTERN,
    _HASH_META_PATTERN,
    _extract_imports,
    _is_allowed_import,
    _strip_lean_comments,
    _strip_lean_fences,
    build_prover_messages,
    build_repair_message,
    extract_structural_hints_from_tables,
    render_structural_hint,
    validate_prover_source,
)
from ..lab.laws import LAW_NAMES
from ..lab.tier3_worlds import TIER3_EXTRA_LAW_NAMES, TIER3_LAW_NAMES
from ..lab.lean_layer import (
    _LEAN49_EXISTS_FIN,
    prover_lean_project_dir,
    verify_lean_source,
)
from .blanket import ExperimentAction, Observation

# ---------------------------------------------------------------------------
# Blanket-respecting model reconstruction from observations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReconstructedModel:
    """Partial or complete algebraic model inferred purely from observations."""

    symbols: tuple[str, ...]
    op_table: tuple[tuple[int | None, ...], ...]
    f_table: tuple[int | None, ...]
    op_observed: int
    f_observed: int
    op_coverage: float
    f_coverage: float
    op_agreement: float
    f_agreement: float
    op_counts: tuple[tuple[int, ...], ...] = ()
    f_counts: tuple[int, ...] = ()
    op_cell_agreement: tuple[tuple[float, ...], ...] = ()
    f_cell_agreement: tuple[float, ...] = ()

    @property
    def n(self) -> int:
        return len(self.symbols)

    @property
    def op_complete(self) -> bool:
        return self.op_observed == self.n * self.n and self.n > 0

    @property
    def f_complete(self) -> bool:
        return self.f_observed == self.n and self.n > 0

    @property
    def is_complete(self) -> bool:
        return self.op_complete and self.f_complete


def reconstruct_model(
    symbols: Sequence[str],
    observations: Sequence[Observation],
) -> ReconstructedModel:
    """Reconstruct majority-vote partial ``(op, f)`` tables solely from *observations*."""
    syms = tuple(str(s) for s in symbols)
    n = len(syms)
    sym_to_idx = {s: i for i, s in enumerate(syms)}

    op_votes: dict[tuple[int, int], Counter[int]] = {}
    f_votes: dict[int, Counter[int]] = {}

    for obs in observations:
        res_idx = sym_to_idx.get(obs.result)
        if res_idx is None:
            continue
        if obs.action.kind == "combine" and len(obs.action.args) == 2:
            a = sym_to_idx.get(obs.action.args[0])
            b = sym_to_idx.get(obs.action.args[1])
            if a is not None and b is not None:
                op_votes.setdefault((a, b), Counter())[res_idx] += 1
        elif obs.action.kind == "transform" and len(obs.action.args) == 1:
            a = sym_to_idx.get(obs.action.args[0])
            if a is not None:
                f_votes.setdefault(a, Counter())[res_idx] += 1

    op_rows: list[tuple[int | None, ...]] = []
    op_cnt_rows: list[tuple[int, ...]] = []
    op_agr_rows: list[tuple[float, ...]] = []
    op_agreements: list[float] = []
    op_obs_count = 0
    for a in range(n):
        row: list[int | None] = []
        cnt_row: list[int] = []
        agr_row: list[float] = []
        for b in range(n):
            cnt = op_votes.get((a, b))
            if cnt:
                top_val, top_n = cnt.most_common(1)[0]
                tot = sum(cnt.values())
                agr = top_n / tot
                row.append(top_val)
                cnt_row.append(tot)
                agr_row.append(round(agr, 4))
                op_obs_count += 1
                op_agreements.append(agr)
            else:
                row.append(None)
                cnt_row.append(0)
                agr_row.append(0.0)
        op_rows.append(tuple(row))
        op_cnt_rows.append(tuple(cnt_row))
        op_agr_rows.append(tuple(agr_row))

    f_vals: list[int | None] = []
    f_cnts: list[int] = []
    f_agrs: list[float] = []
    f_agreements: list[float] = []
    f_obs_count = 0
    for a in range(n):
        cnt = f_votes.get(a)
        if cnt:
            top_val, top_n = cnt.most_common(1)[0]
            tot = sum(cnt.values())
            agr = top_n / tot
            f_vals.append(top_val)
            f_cnts.append(tot)
            f_agrs.append(round(agr, 4))
            f_obs_count += 1
            f_agreements.append(agr)
        else:
            f_vals.append(None)
            f_cnts.append(0)
            f_agrs.append(0.0)

    op_cov = op_obs_count / (n * n) if n > 0 else 0.0
    f_cov = f_obs_count / n if n > 0 else 0.0
    op_agr = sum(op_agreements) / len(op_agreements) if op_agreements else 0.0
    f_agr = sum(f_agreements) / len(f_agreements) if f_agreements else 0.0

    return ReconstructedModel(
        symbols=syms,
        op_table=tuple(op_rows),
        f_table=tuple(f_vals),
        op_observed=op_obs_count,
        f_observed=f_obs_count,
        op_coverage=round(op_cov, 4),
        f_coverage=round(f_cov, 4),
        op_agreement=round(op_agr, 4),
        f_agreement=round(f_agr, 4),
        op_counts=tuple(op_cnt_rows),
        f_counts=tuple(f_cnts),
        op_cell_agreement=tuple(op_agr_rows),
        f_cell_agreement=tuple(f_agrs),
    )


# ---------------------------------------------------------------------------
# Constructive counterexample witness extraction (works on partial models!)
# ---------------------------------------------------------------------------

def extract_counterexample_witnesses(
    model: ReconstructedModel,
    *,
    include_tier3: bool = False,
) -> dict[str, dict[str, Any]]:
    """Find concrete observed counterexample witnesses for falsified laws.

    Every witness references ONLY cells that were actually observed (``!= None``).
    """
    n = model.n
    op = model.op_table
    f = model.f_table
    syms = model.symbols
    witnesses: dict[str, dict[str, Any]] = {}

    # 1. not_commutative: op(a, b) != op(b, a)
    for a in range(n):
        for b in range(a + 1, n):
            ab = op[a][b]
            ba = op[b][a]
            if ab is not None and ba is not None and ab != ba:
                witnesses["commutative"] = {
                    "kind": "not_commutative",
                    "a": a, "b": b,
                    "op_ab": ab, "op_ba": ba,
                    "symbols": {"a": syms[a], "b": syms[b], "op_ab": syms[ab], "op_ba": syms[ba]},
                }
                break
        if "commutative" in witnesses:
            break

    # 2. not_associative: op(op(a, b), c) != op(a, op(b, c))
    for a in range(n):
        for b in range(n):
            ab = op[a][b]
            if ab is None:
                continue
            for c in range(n):
                bc = op[b][c]
                if bc is None:
                    continue
                lhs = op[ab][c]
                rhs = op[a][bc]
                if lhs is not None and rhs is not None and lhs != rhs:
                    witnesses["associative"] = {
                        "kind": "not_associative",
                        "a": a, "b": b, "c": c,
                        "lhs": lhs, "rhs": rhs,
                        "symbols": {
                            "a": syms[a], "b": syms[b], "c": syms[c],
                            "lhs": syms[lhs], "rhs": syms[rhs],
                        },
                    }
                    break
            if "associative" in witnesses:
                break
        if "associative" in witnesses:
            break

    # 3. not_idempotent: op(a, a) != a
    for a in range(n):
        aa = op[a][a]
        if aa is not None and aa != a:
            witnesses["idempotent"] = {
                "kind": "not_idempotent",
                "a": a, "op_aa": aa,
                "symbols": {"a": syms[a], "op_aa": syms[aa]},
            }
            break

    # 4. not_has_identity: every e in Fin n has an observed witness a_e with op(e,a)!=a or op(a,e)!=a
    id_refuters: dict[int, dict[str, int | str]] = {}
    possible_identities: list[int] = []
    for e in range(n):
        refuted = False
        for a in range(n):
            ea = op[e][a]
            if ea is not None and ea != a:
                id_refuters[e] = {"side": "left", "a": a, "observed": ea}
                refuted = True
                break
            ae = op[a][e]
            if ae is not None and ae != a:
                id_refuters[e] = {"side": "right", "a": a, "observed": ae}
                refuted = True
                break
        if not refuted:
            possible_identities.append(e)

    if len(possible_identities) == 0 and n > 0:
        witnesses["has_identity"] = {
            "kind": "not_has_identity",
            "per_candidate": id_refuters,
        }
        witnesses["has_inverses"] = {
            "kind": "not_has_inverses_no_identity",
            "per_candidate": id_refuters,
        }
    elif len(possible_identities) == 1:
        e = possible_identities[0]
        # Check if any element a has every (a, b) and (b, a) observed and none gives e
        for a in range(n):
            all_checked = True
            has_inv = False
            for b in range(n):
                ab = op[a][b]
                ba = op[b][a]
                if ab is None or ba is None:
                    all_checked = False
                    break
                if ab == e and ba == e:
                    has_inv = True
                    break
            if all_checked and not has_inv:
                witnesses["has_inverses"] = {
                    "kind": "not_has_inverses",
                    "identity": e,
                    "uninvertible": a,
                    "symbols": {"identity": syms[e], "uninvertible": syms[a]},
                }
                break

    # 5. not_f_involution: f(f(a)) != a
    for a in range(n):
        fa = f[a]
        if fa is not None:
            ffa = f[fa]
            if ffa is not None and ffa != a:
                witnesses["f_involution"] = {
                    "kind": "not_f_involution",
                    "a": a, "fa": fa, "ffa": ffa,
                    "symbols": {"a": syms[a], "fa": syms[fa], "ffa": syms[ffa]},
                }
                break

    # 6. not_f_homomorphism: f(op(a, b)) != op(f(a), f(b))
    for a in range(n):
        fa = f[a]
        if fa is None:
            continue
        for b in range(n):
            fb = f[b]
            ab = op[a][b]
            if fb is None or ab is None:
                continue
            fab = f[ab]
            fafb = op[fa][fb]
            if fab is not None and fafb is not None and fab != fafb:
                witnesses["f_homomorphism"] = {
                    "kind": "not_f_homomorphism",
                    "a": a, "b": b, "f_ab": fab, "op_fa_fb": fafb,
                    "symbols": {
                        "a": syms[a], "b": syms[b],
                        "f_ab": syms[fab], "op_fa_fb": syms[fafb],
                    },
                }
                break
        if "f_homomorphism" in witnesses:
            break

    # 7. not_f_bijective: observed collision a != b with f(a) == f(b)
    for a in range(n):
        fa = f[a]
        if fa is None:
            continue
        for b in range(a + 1, n):
            fb = f[b]
            if fb is not None and fa == fb:
                witnesses["f_bijective"] = {
                    "kind": "not_f_bijective_collision",
                    "a": a, "b": b, "image": fa,
                    "symbols": {"a": syms[a], "b": syms[b], "image": syms[fa]},
                }
                break
        if "f_bijective" in witnesses:
            break

    if not include_tier3:
        return witnesses

    # 8. not_left_alternative: op(op(a, a), b) != op(a, op(a, b))
    for a in range(n):
        aa = op[a][a]
        if aa is None:
            continue
        for b in range(n):
            ab = op[a][b]
            if ab is None:
                continue
            lhs, rhs = op[aa][b], op[a][ab]
            if lhs is not None and rhs is not None and lhs != rhs:
                witnesses["left_alternative"] = {
                    "kind": "not_left_alternative",
                    "a": a, "b": b, "aa": aa, "ab": ab, "lhs": lhs, "rhs": rhs,
                    "symbols": {"a": syms[a], "b": syms[b], "lhs": syms[lhs], "rhs": syms[rhs]},
                }
                break
        if "left_alternative" in witnesses:
            break

    # 9. not_right_alternative: op(op(a, b), b) != op(a, op(b, b))
    for a in range(n):
        for b in range(n):
            ab, bb = op[a][b], op[b][b]
            if ab is None or bb is None:
                continue
            lhs, rhs = op[ab][b], op[a][bb]
            if lhs is not None and rhs is not None and lhs != rhs:
                witnesses["right_alternative"] = {
                    "kind": "not_right_alternative",
                    "a": a, "b": b, "ab": ab, "bb": bb, "lhs": lhs, "rhs": rhs,
                    "symbols": {"a": syms[a], "b": syms[b], "lhs": syms[lhs], "rhs": syms[rhs]},
                }
                break
        if "right_alternative" in witnesses:
            break

    # 10. not_flexible: op(op(a, b), a) != op(a, op(b, a))
    for a in range(n):
        for b in range(n):
            ab, ba = op[a][b], op[b][a]
            if ab is None or ba is None:
                continue
            lhs, rhs = op[ab][a], op[a][ba]
            if lhs is not None and rhs is not None and lhs != rhs:
                witnesses["flexible"] = {
                    "kind": "not_flexible",
                    "a": a, "b": b, "ab": ab, "ba": ba, "lhs": lhs, "rhs": rhs,
                    "symbols": {"a": syms[a], "b": syms[b], "lhs": syms[lhs], "rhs": syms[rhs]},
                }
                break
        if "flexible" in witnesses:
            break

    # 11. not_medial: op(op(a, b), op(c, d)) != op(op(a, c), op(b, d))
    for a in range(n):
        for b in range(n):
            ab = op[a][b]
            if ab is None:
                continue
            for c in range(n):
                if c == b:
                    continue
                ac = op[a][c]
                if ac is None:
                    continue
                for d in range(n):
                    cd, bd = op[c][d], op[b][d]
                    if cd is None or bd is None:
                        continue
                    lhs, rhs = op[ab][cd], op[ac][bd]
                    if lhs is not None and rhs is not None and lhs != rhs:
                        witnesses["medial"] = {
                            "kind": "not_medial",
                            "a": a, "b": b, "c": c, "d": d,
                            "ab": ab, "cd": cd, "ac": ac, "bd": bd,
                            "lhs": lhs, "rhs": rhs,
                            "symbols": {
                                "a": syms[a], "b": syms[b], "c": syms[c], "d": syms[d],
                                "lhs": syms[lhs], "rhs": syms[rhs],
                            },
                        }
                        break
                if "medial" in witnesses:
                    break
            if "medial" in witnesses:
                break
        if "medial" in witnesses:
            break

    # 12. not_cancellative: b != c with op(a,b)==op(a,c) or op(b,a)==op(c,a)
    for a in range(n):
        for b in range(n):
            for c in range(b + 1, n):
                ab, ac = op[a][b], op[a][c]
                if ab is not None and ac is not None and ab == ac:
                    witnesses["cancellative"] = {
                        "kind": "not_cancellative_left",
                        "a": a, "b": b, "c": c, "val": ab,
                        "symbols": {"a": syms[a], "b": syms[b], "c": syms[c], "val": syms[ab]},
                    }
                    break
                ba, ca = op[b][a], op[c][a]
                if ba is not None and ca is not None and ba == ca:
                    witnesses["cancellative"] = {
                        "kind": "not_cancellative_right",
                        "a": a, "b": b, "c": c, "val": ba,
                        "symbols": {"a": syms[a], "b": syms[b], "c": syms[c], "val": syms[ba]},
                    }
                    break
            if "cancellative" in witnesses:
                break
        if "cancellative" in witnesses:
            break

    # 13. not_f_anti_homomorphism: f(op(a, b)) != op(f(b), f(a))
    for a in range(n):
        fa = f[a]
        if fa is None:
            continue
        for b in range(n):
            fb = f[b]
            ab = op[a][b]
            if fb is None or ab is None:
                continue
            fab = f[ab]
            fbfa = op[fb][fa]
            if fab is not None and fbfa is not None and fab != fbfa:
                witnesses["f_anti_homomorphism"] = {
                    "kind": "not_f_anti_homomorphism",
                    "a": a, "b": b, "ab": ab, "fa": fa, "fb": fb, "f_ab": fab, "op_fb_fa": fbfa,
                    "symbols": {
                        "a": syms[a], "b": syms[b],
                        "f_ab": syms[fab], "op_fb_fa": syms[fbfa],
                    },
                }
                break
        if "f_anti_homomorphism" in witnesses:
            break

    return witnesses


# ---------------------------------------------------------------------------
# Lean 4 source synthesis over Option (partial) or total observed tables
# ---------------------------------------------------------------------------

def _opt_lit(val: int | None) -> str:
    return "none" if val is None else f"some {val}"


def _partial_op_array(op: tuple[tuple[int | None, ...], ...], n: int) -> str:
    rows = ", ".join(
        "#[" + ", ".join(_opt_lit(op[a][b]) for b in range(n)) + "]"
        for a in range(n)
    )
    return f"#[{rows}]"


def _partial_f_array(f: tuple[int | None, ...], n: int) -> str:
    return "#[" + ", ".join(_opt_lit(f[a]) for a in range(n)) + "]"


def _total_op_array(op: tuple[tuple[int | None, ...], ...], n: int) -> str:
    rows = ", ".join(
        "#[" + ", ".join(str(0 if op[a][b] is None else op[a][b]) for b in range(n)) + "]"
        for a in range(n)
    )
    return f"#[{rows}]"


def _total_f_array(f: tuple[int | None, ...], n: int) -> str:
    return "#[" + ", ".join(str(0 if f[a] is None else f[a]) for a in range(n)) + "]"


def _check_positive_law_on_complete(model: ReconstructedModel, law: str) -> bool:
    """Check whether positive *law* holds on the observed (complete for that law) table."""
    n = model.n
    op = model.op_table
    f = model.f_table
    if law == "commutative":
        return model.op_complete and all(op[a][b] == op[b][a] for a in range(n) for b in range(n))
    if law == "associative":
        return model.op_complete and all(
            op[op[a][b]][c] == op[a][op[b][c]]  # type: ignore[index]
            for a in range(n) for b in range(n) for c in range(n)
        )
    if law == "has_identity":
        if not model.op_complete:
            return False
        return any(all(op[e][a] == a and op[a][e] == a for a in range(n)) for e in range(n))
    if law == "has_inverses":
        if not model.op_complete:
            return False
        for e in range(n):
            if all(op[e][a] == a and op[a][e] == a for a in range(n)):
                return all(any(op[a][b] == e and op[b][a] == e for b in range(n)) for a in range(n))
        return False
    if law == "idempotent":
        return all(op[a][a] == a for a in range(n))
    if law == "f_involution":
        return model.f_complete and all(f[f[a]] == a for a in range(n))  # type: ignore[index]
    if law == "f_homomorphism":
        return model.op_complete and model.f_complete and all(
            f[op[a][b]] == op[f[a]][f[b]]  # type: ignore[index]
            for a in range(n) for b in range(n)
        )
    if law == "f_bijective":
        return model.f_complete and sorted(int(x) for x in f if x is not None) == list(range(n))
    if law == "left_alternative":
        return model.op_complete and all(
            op[op[a][a]][b] == op[a][op[a][b]]  # type: ignore[index]
            for a in range(n) for b in range(n)
        )
    if law == "right_alternative":
        return model.op_complete and all(
            op[op[a][b]][b] == op[a][op[b][b]]  # type: ignore[index]
            for a in range(n) for b in range(n)
        )
    if law == "flexible":
        return model.op_complete and all(
            op[op[a][b]][a] == op[a][op[b][a]]  # type: ignore[index]
            for a in range(n) for b in range(n)
        )
    if law == "medial":
        return model.op_complete and all(
            op[op[a][b]][op[c][d]] == op[op[a][c]][op[b][d]]  # type: ignore[index]
            for a in range(n) for b in range(n) for c in range(n) for d in range(n)
        )
    if law == "cancellative":
        return model.op_complete and all(
            len({op[a][b] for b in range(n)}) == n and len({op[b][a] for b in range(n)}) == n
            for a in range(n)
        )
    if law == "f_anti_homomorphism":
        return model.op_complete and model.f_complete and all(
            f[op[a][b]] == op[f[b]][f[a]]  # type: ignore[index]
            for a in range(n) for b in range(n)
        )
    return False


def build_observed_lean_source(
    model: ReconstructedModel,
    claims: dict[str, bool],
    witnesses: dict[str, dict[str, Any]],
    *,
    include_proofs: bool = True,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
    law_names: Sequence[str] | None = None,
) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Synthesize a self-contained Lean 4 source from *model*, *claims*, and *witnesses*.

    Returns ``(lean_source, proved_laws, refuted_laws, unverified_laws)``.

    Soundness rules:
    - Positive universal/existential theorems are emitted ONLY when the cells
      required for that law are completely observed and satisfy the law.
    - Negative theorems are emitted either on the total observed table (when
      complete) OR as constructive partial-table counterexample theorems (when
      an observed witness refutes the law even under partial coverage).
    """
    if lean_compat not in ("4.34", "4.9"):
        raise ValueError(f"unsupported lean_compat {lean_compat!r}; expected '4.34' or '4.9'")
    n = model.n
    proof = " := by decide" if include_proofs else " := by sorry"

    if lean_compat == "4.9":
        op_expr = "(opTable[a.val]!)[b.val]!"
        f_expr = "fTable[a.val]!"
        op_opt_expr = "(opObsTable[a.val]!)[b.val]!"
        f_opt_expr = "fObsTable[a.val]!"
        extra = "" if use_mathlib else ("\n" + _LEAN49_EXISTS_FIN)
    else:
        op_expr = "(opTable[a]!)[b]!"
        f_expr = "fTable[a]!"
        op_opt_expr = "(opObsTable[a]!)[b]!"
        f_opt_expr = "fObsTable[a]!"
        extra = ""

    import_line = "import Mathlib\n\n" if use_mathlib else ""
    defs = textwrap.dedent(f"""\
        -- Auto-generated by prometheus.core.formalizer (blanket-respecting observations only)
        -- Carrier    : Fin {n}
        -- Coverage   : op={model.op_observed}/{n * n} ({model.op_coverage:.1%}), f={model.f_observed}/{n} ({model.f_coverage:.1%})

    """) + import_line + textwrap.dedent(f"""\
        abbrev N := {n}

        private def opObsTable : Array (Array (Option (Fin N))) := {_partial_op_array(model.op_table, n)}
        def opObs (a b : Fin N) : Option (Fin N) := {op_opt_expr}

        private def fObsTable : Array (Option (Fin N)) := {_partial_f_array(model.f_table, n)}
        def fObs (a : Fin N) : Option (Fin N) := {f_opt_expr}
    """)

    need_total_op = model.op_complete or all(model.op_table[a][a] is not None for a in range(n))
    need_total_f = model.f_complete
    if need_total_op:
        defs += textwrap.dedent(f"""
            private def opTable : Array (Array (Fin N)) := {_total_op_array(model.op_table, n)}
            def op (a b : Fin N) : Fin N := {op_expr}
        """)
    if need_total_f:
        defs += textwrap.dedent(f"""
            private def fTable : Array (Fin N) := {_total_f_array(model.f_table, n)}
            def f (a : Fin N) : Fin N := {f_expr}
        """)
    defs += extra

    theorems: list[str] = []
    proved: list[str] = []
    refuted: list[str] = []
    unverified: list[str] = []

    if law_names is not None:
        active_laws = tuple(law_names)
    elif any(k in claims for k in TIER3_EXTRA_LAW_NAMES):
        active_laws = TIER3_LAW_NAMES
    else:
        active_laws = LAW_NAMES

    for law in active_laws:
        claimed = bool(claims.get(law, False))

        # 1. Observed counterexample witness refutes the law (sound even under partial coverage!)
        if not claimed and law in witnesses:
            w = witnesses[law]
            kind = w["kind"]
            if kind == "not_commutative":
                a, b = w["a"], w["b"]
                theorems.append(
                    f"theorem witness_not_commutative : "
                    f"∃ a b : Fin N, opObs a b ≠ opObs b a ∧ opObs a b ≠ none ∧ opObs b a ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_associative":
                a, b, c = w["a"], w["b"], w["c"]
                theorems.append(
                    "theorem witness_not_associative : "
                    "∃ a b c ab bc : Fin N, "
                    "opObs a b = some ab ∧ opObs b c = some bc ∧ "
                    "opObs ab c ≠ opObs a bc ∧ opObs ab c ≠ none ∧ opObs a bc ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{c}, by decide⟩, "
                        f"⟨{model.op_table[a][b]}, by decide⟩, ⟨{model.op_table[b][c]}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_idempotent":
                a = w["a"]
                theorems.append(
                    "theorem witness_not_idempotent : "
                    "∃ a : Fin N, opObs a a ≠ none ∧ opObs a a ≠ some a"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_has_identity":
                theorems.append(
                    "theorem witness_not_has_identity : "
                    "∀ e : Fin N, ∃ a : Fin N, "
                    "(opObs e a ≠ none ∧ opObs e a ≠ some a) ∨ "
                    f"(opObs a e ≠ none ∧ opObs a e ≠ some a){proof}"
                )
                refuted.append(law)
                continue
            if kind == "not_has_inverses_no_identity":
                theorems.append(
                    "theorem witness_not_has_inverses_no_id : "
                    "∀ e : Fin N, ∃ a : Fin N, "
                    "(opObs e a ≠ none ∧ opObs e a ≠ some a) ∨ "
                    f"(opObs a e ≠ none ∧ opObs a e ≠ some a){proof}"
                )
                refuted.append(law)
                continue
            if kind == "not_has_inverses":
                e, u = w["identity"], w["uninvertible"]
                theorems.append(
                    f"theorem witness_not_has_inverses : "
                    f"∀ b : Fin N, opObs ⟨{u}, by decide⟩ b ≠ some ⟨{e}, by decide⟩ ∨ "
                    f"opObs b ⟨{u}, by decide⟩ ≠ some ⟨{e}, by decide⟩{proof}"
                )
                refuted.append(law)
                continue
            if kind == "not_f_involution":
                a, fa = w["a"], w["fa"]
                theorems.append(
                    "theorem witness_not_f_involution : "
                    "∃ a fa : Fin N, fObs a = some fa ∧ fObs fa ≠ none ∧ fObs fa ≠ some a"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{fa}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_f_homomorphism":
                a, b = w["a"], w["b"]
                ab = model.op_table[a][b]
                fa = model.f_table[a]
                fb = model.f_table[b]
                theorems.append(
                    "theorem witness_not_f_homomorphism : "
                    "∃ a b ab fa fb : Fin N, "
                    "opObs a b = some ab ∧ fObs a = some fa ∧ fObs b = some fb ∧ "
                    "fObs ab ≠ opObs fa fb ∧ fObs ab ≠ none ∧ opObs fa fb ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{ab}, by decide⟩, "
                        f"⟨{fa}, by decide⟩, ⟨{fb}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_f_bijective_collision":
                a, b = w["a"], w["b"]
                theorems.append(
                    "theorem witness_not_f_bijective : "
                    "∃ a b : Fin N, a ≠ b ∧ fObs a = fObs b ∧ fObs a ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_left_alternative":
                a, b, aa, ab = w["a"], w["b"], w["aa"], w["ab"]
                theorems.append(
                    "theorem witness_not_left_alternative : "
                    "∃ a b aa ab : Fin N, "
                    "opObs a a = some aa ∧ opObs a b = some ab ∧ "
                    "opObs aa b ≠ opObs a ab ∧ opObs aa b ≠ none ∧ opObs a ab ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{aa}, by decide⟩, "
                        f"⟨{ab}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_right_alternative":
                a, b, ab, bb = w["a"], w["b"], w["ab"], w["bb"]
                theorems.append(
                    "theorem witness_not_right_alternative : "
                    "∃ a b ab bb : Fin N, "
                    "opObs a b = some ab ∧ opObs b b = some bb ∧ "
                    "opObs ab b ≠ opObs a bb ∧ opObs ab b ≠ none ∧ opObs a bb ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{ab}, by decide⟩, "
                        f"⟨{bb}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_flexible":
                a, b, ab, ba = w["a"], w["b"], w["ab"], w["ba"]
                theorems.append(
                    "theorem witness_not_flexible : "
                    "∃ a b ab ba : Fin N, "
                    "opObs a b = some ab ∧ opObs b a = some ba ∧ "
                    "opObs ab a ≠ opObs a ba ∧ opObs ab a ≠ none ∧ opObs a ba ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{ab}, by decide⟩, "
                        f"⟨{ba}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_medial":
                a, b, c, d = w["a"], w["b"], w["c"], w["d"]
                ab, cd, ac, bd = w["ab"], w["cd"], w["ac"], w["bd"]
                theorems.append(
                    "theorem witness_not_medial : "
                    "∃ a b c d ab cd ac bd : Fin N, "
                    "opObs a b = some ab ∧ opObs c d = some cd ∧ "
                    "opObs a c = some ac ∧ opObs b d = some bd ∧ "
                    "opObs ab cd ≠ opObs ac bd ∧ opObs ab cd ≠ none ∧ opObs ac bd ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{c}, by decide⟩, ⟨{d}, by decide⟩, "
                        f"⟨{ab}, by decide⟩, ⟨{cd}, by decide⟩, ⟨{ac}, by decide⟩, ⟨{bd}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_cancellative_left":
                a, b, c = w["a"], w["b"], w["c"]
                theorems.append(
                    "theorem witness_not_cancellative : "
                    "∃ a b c : Fin N, b ≠ c ∧ opObs a b = opObs a c ∧ opObs a b ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{c}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_cancellative_right":
                a, b, c = w["a"], w["b"], w["c"]
                theorems.append(
                    "theorem witness_not_cancellative : "
                    "∃ a b c : Fin N, b ≠ c ∧ opObs b a = opObs c a ∧ opObs b a ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{c}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue
            if kind == "not_f_anti_homomorphism":
                a, b, ab, fa, fb = w["a"], w["b"], w["ab"], w["fa"], w["fb"]
                theorems.append(
                    "theorem witness_not_f_anti_homomorphism : "
                    "∃ a b ab fa fb : Fin N, "
                    "opObs a b = some ab ∧ fObs a = some fa ∧ fObs b = some fb ∧ "
                    "fObs ab ≠ opObs fb fa ∧ fObs ab ≠ none ∧ opObs fb fa ≠ none"
                    + (
                        f" := ⟨⟨{a}, by decide⟩, ⟨{b}, by decide⟩, ⟨{ab}, by decide⟩, "
                        f"⟨{fa}, by decide⟩, ⟨{fb}, by decide⟩, by decide⟩"
                        if include_proofs else " := by sorry"
                    )
                )
                refuted.append(law)
                continue

        # 2. Positive law on completely observed required table
        if claimed and _check_positive_law_on_complete(model, law):
            if law == "commutative":
                theorems.append(f"theorem commutative : ∀ a b : Fin N, op a b = op b a{proof}")
            elif law == "associative":
                theorems.append(f"theorem associative : ∀ a b c : Fin N, op (op a b) c = op a (op b c){proof}")
            elif law == "has_identity":
                theorems.append(f"theorem has_identity : ∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a{proof}")
            elif law == "has_inverses":
                theorems.append(
                    "theorem has_inverses : "
                    "(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ "
                    f"∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e){proof}"
                )
            elif law == "idempotent":
                theorems.append(f"theorem idempotent : ∀ a : Fin N, op a a = a{proof}")
            elif law == "f_involution":
                theorems.append(f"theorem f_involution : ∀ a : Fin N, f (f a) = a{proof}")
            elif law == "f_homomorphism":
                theorems.append(f"theorem f_homomorphism : ∀ a b : Fin N, f (op a b) = op (f a) (f b){proof}")
            elif law == "f_bijective":
                theorems.append(
                    f"theorem f_injective : ∀ a b : Fin N, f a = f b → a = b{proof}\n"
                    f"theorem f_surjective : ∀ b : Fin N, ∃ a : Fin N, f a = b{proof}"
                )
            elif law == "left_alternative":
                theorems.append(f"theorem left_alternative : ∀ a b : Fin N, op (op a a) b = op a (op a b){proof}")
            elif law == "right_alternative":
                theorems.append(f"theorem right_alternative : ∀ a b : Fin N, op (op a b) b = op a (op b b){proof}")
            elif law == "flexible":
                theorems.append(f"theorem flexible : ∀ a b : Fin N, op (op a b) a = op a (op b a){proof}")
            elif law == "medial":
                theorems.append(
                    f"theorem medial : ∀ a b c d : Fin N, op (op a b) (op c d) = op (op a c) (op b d){proof}"
                )
            elif law == "cancellative":
                theorems.append(
                    "theorem cancellative : "
                    "(∀ a b c : Fin N, op a b = op a c → b = c) ∧ "
                    f"(∀ a b c : Fin N, op b a = op c a → b = c){proof}"
                )
            elif law == "f_anti_homomorphism":
                theorems.append(
                    f"theorem f_anti_homomorphism : ∀ a b : Fin N, f (op a b) = op (f b) (f a){proof}"
                )
            proved.append(law)
            continue

        # 3. Complete-table negative fallback (if not already caught by witness)
        if not claimed and not _check_positive_law_on_complete(model, law):
            if law in (
                "commutative", "associative", "has_identity", "has_inverses",
                "left_alternative", "right_alternative", "flexible", "medial", "cancellative",
            ) and model.op_complete:
                if law == "commutative":
                    theorems.append(f"theorem not_commutative : ¬∀ a b : Fin N, op a b = op b a{proof}")
                elif law == "associative":
                    theorems.append(f"theorem not_associative : ¬∀ a b c : Fin N, op (op a b) c = op a (op b c){proof}")
                elif law == "has_identity":
                    theorems.append(f"theorem not_has_identity : ¬∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a{proof}")
                elif law == "has_inverses":
                    theorems.append(
                        "theorem not_has_inverses : "
                        "¬(∃ e : Fin N, (∀ a : Fin N, op e a = a ∧ op a e = a) ∧ "
                        f"∀ a : Fin N, ∃ b : Fin N, op a b = e ∧ op b a = e){proof}"
                    )
                elif law == "left_alternative":
                    theorems.append(f"theorem not_left_alternative : ¬∀ a b : Fin N, op (op a a) b = op a (op a b){proof}")
                elif law == "right_alternative":
                    theorems.append(f"theorem not_right_alternative : ¬∀ a b : Fin N, op (op a b) b = op a (op b b){proof}")
                elif law == "flexible":
                    theorems.append(f"theorem not_flexible : ¬∀ a b : Fin N, op (op a b) a = op a (op b a){proof}")
                elif law == "medial":
                    theorems.append(
                        f"theorem not_medial : ¬∀ a b c d : Fin N, op (op a b) (op c d) = op (op a c) (op b d){proof}"
                    )
                elif law == "cancellative":
                    theorems.append(
                        "theorem not_cancellative : "
                        "¬((∀ a b c : Fin N, op a b = op a c → b = c) ∧ "
                        f"(∀ a b c : Fin N, op b a = op c a → b = c)){proof}"
                    )
                refuted.append(law)
                continue
            if law == "idempotent" and all(model.op_table[a][a] is not None for a in range(n)):
                theorems.append(f"theorem not_idempotent : ¬∀ a : Fin N, op a a = a{proof}")
                refuted.append(law)
                continue
            if law in ("f_involution", "f_bijective") and model.f_complete:
                if law == "f_involution":
                    theorems.append(f"theorem not_f_involution : ¬∀ a : Fin N, f (f a) = a{proof}")
                else:
                    theorems.append(
                        "theorem not_f_bijective : "
                        f"¬((∀ a b : Fin N, f a = f b → a = b) ∧ ∀ b : Fin N, ∃ a : Fin N, f a = b){proof}"
                    )
                refuted.append(law)
                continue
            if law in ("f_homomorphism", "f_anti_homomorphism") and model.op_complete and model.f_complete:
                if law == "f_homomorphism":
                    theorems.append(f"theorem not_f_homomorphism : ¬∀ a b : Fin N, f (op a b) = op (f a) (f b){proof}")
                else:
                    theorems.append(
                        f"theorem not_f_anti_homomorphism : ¬∀ a b : Fin N, f (op a b) = op (f b) (f a){proof}"
                    )
                refuted.append(law)
                continue

        unverified.append(law)

    source = defs + "\n" + ("\n".join(theorems) + "\n" if theorems else "-- No verifiable theorems yet.\n")
    return source, tuple(proved), tuple(refuted), tuple(unverified)


# ---------------------------------------------------------------------------
# Proof certificate & closed-loop Formalizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormalProofCertificate:
    """Verified (or attempted) Lean 4 formalization certificate for one episode."""

    seed: int | None
    n: int
    op_coverage: float
    f_coverage: float
    op_agreement: float
    f_agreement: float
    lean_compat: str
    verified: bool
    proved_laws: tuple[str, ...]
    refuted_laws: tuple[str, ...]
    unverified_laws: tuple[str, ...]
    contradicted_claims: tuple[str, ...]
    counterexamples: dict[str, dict[str, Any]]
    lean_source_sha256: str
    lean_source: str
    lean_error: str | None = None
    prover_mode: str = "constructive_decide"
    latency_s: float = 0.0

    @property
    def n_verified_laws(self) -> int:
        return len(self.proved_laws) + len(self.refuted_laws) if self.verified else 0

    def to_dict(self, *, include_source: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d["n_verified_laws"] = self.n_verified_laws
        if not include_source:
            d.pop("lean_source", None)
        return d


def extract_hints_from_observations(
    symbols: Sequence[str],
    observations: Sequence[Observation],
) -> StructuralProofHints:
    """Extract blanket-safe structural Lean proof hints purely from observations."""
    model = reconstruct_model(symbols, observations)
    return extract_structural_hints_from_tables(
        model.op_table,
        model.f_table,
        source_kind="blanket_observations",
    )


class Formalizer:
    """Closed-loop Discover -> Reconstruct -> Formalize -> Verify Lean 4 engine.

    Never touches ground truth: takes only ``(symbols, observations, claims)``.
    """

    def __init__(
        self,
        *,
        lean_compat: str = "4.34",
        use_mathlib: bool = False,
        project_dir: Path | str | None = None,
        lean_timeout: int = 60,
        client: ModelClient | None = None,
        prompt_style: str = "auto",
        repair_rounds: int = 0,
        use_structural_hints: bool = True,
        event_log: EventLog | None = None,
    ) -> None:
        if lean_compat not in ("4.34", "4.9"):
            raise ValueError(f"unsupported lean_compat {lean_compat!r}")
        self.lean_compat = lean_compat
        self.use_mathlib = bool(use_mathlib)
        if project_dir is not None:
            self.project_dir: Path | None = Path(project_dir)
        elif lean_compat == "4.9":
            self.project_dir = prover_lean_project_dir()
        else:
            self.project_dir = None
        self.lean_timeout = int(lean_timeout)
        self.client = client
        self.prompt_style = prompt_style
        self.repair_rounds = max(0, int(repair_rounds))
        self.use_structural_hints = bool(use_structural_hints)
        self.event_log = event_log

    def formalize(
        self,
        *,
        symbols: Sequence[str],
        observations: Sequence[Observation],
        claims: dict[str, bool],
        seed: int | None = None,
        verify: bool = True,
    ) -> FormalProofCertificate:
        """Reconstruct observed model, synthesize Lean 4 theorems/witnesses, and verify."""
        t0 = time.monotonic()
        model = reconstruct_model(symbols, observations)
        has_tier3 = any(k in claims for k in TIER3_EXTRA_LAW_NAMES)
        active_laws = TIER3_LAW_NAMES if has_tier3 else LAW_NAMES
        witnesses = extract_counterexample_witnesses(model, include_tier3=has_tier3)

        # Flag statistical claims contradicted by a concrete observed counterexample!
        contradicted = tuple(
            law for law in active_laws
            if bool(claims.get(law, False)) and law in witnesses
        )

        prover_mode = "constructive_decide"
        use_lake_env = True if self.use_mathlib else None
        if self.client is not None:
            template, proved, refuted, unverified = build_observed_lean_source(
                model,
                claims,
                witnesses,
                include_proofs=False,
                lean_compat=self.lean_compat,
                use_mathlib=self.use_mathlib,
            )
            source = template
            prover_mode = "llm_prover"
            lean_err: str | None = None
            verified = False
            if proved or refuted:
                structural_hint_text: str | None = None
                if self.use_structural_hints:
                    obs_hints = extract_structural_hints_from_tables(
                        model.op_table,
                        model.f_table,
                        source_kind="blanket_observations",
                    )
                    structural_hint_text = render_structural_hint(
                        obs_hints,
                        theorem_name=None,
                        lean_compat=self.lean_compat,
                    )
                messages = build_prover_messages(
                    template,
                    prompt_style=self.prompt_style,
                    client=self.client,
                    structural_hint=structural_hint_text,
                )
                for r_idx in range(self.repair_rounds + 1):
                    try:
                        raw = self.client.chat(messages)
                    except ModelClientError as exc:
                        lean_err = str(exc)
                        break
                    candidate = _strip_lean_fences(raw)
                    val_err = validate_prover_source(template, candidate)
                    if val_err is not None:
                        lean_err = val_err
                        break
                    source = candidate
                    if not verify:
                        verified = True
                        lean_err = None
                        break
                    ok, err = verify_lean_source(
                        source,
                        timeout=self.lean_timeout,
                        project_dir=self.project_dir,
                        use_lake_env=use_lake_env,
                    )
                    if ok:
                        verified = True
                        lean_err = None
                        break
                    lean_err = err.strip()[:500]
                    if r_idx < self.repair_rounds:
                        messages = [
                            *messages,
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": build_repair_message(
                                    err,
                                    lean_compat=self.lean_compat,
                                    use_mathlib=self.use_mathlib,
                                ),
                            },
                        ]
            else:
                verified = False
                lean_err = "no verifiable theorems from current observations"
        else:
            source, proved, refuted, unverified = build_observed_lean_source(
                model,
                claims,
                witnesses,
                include_proofs=True,
                lean_compat=self.lean_compat,
                use_mathlib=self.use_mathlib,
            )
            lean_err = None
            if not (proved or refuted):
                verified = False
                lean_err = "no verifiable theorems from current observations"
            elif verify:
                ok, err = verify_lean_source(
                    source,
                    timeout=self.lean_timeout,
                    project_dir=self.project_dir,
                    use_lake_env=use_lake_env,
                )
                verified = ok
                lean_err = None if ok else err.strip()[:500]
            else:
                verified = True

        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        cert = FormalProofCertificate(
            seed=seed,
            n=model.n,
            op_coverage=model.op_coverage,
            f_coverage=model.f_coverage,
            op_agreement=model.op_agreement,
            f_agreement=model.f_agreement,
            lean_compat=self.lean_compat,
            verified=verified,
            proved_laws=proved,
            refuted_laws=refuted,
            unverified_laws=unverified,
            contradicted_claims=contradicted,
            counterexamples=witnesses,
            lean_source_sha256=digest,
            lean_source=source,
            lean_error=lean_err,
            prover_mode=prover_mode,
            latency_s=round(time.monotonic() - t0, 3),
        )

        if self.event_log is not None:
            self.event_log.append(
                "formal_proof",
                {
                    "seed": seed,
                    "n": model.n,
                    "op_coverage": model.op_coverage,
                    "f_coverage": model.f_coverage,
                    "lean_compat": self.lean_compat,
                    "prover_mode": prover_mode,
                    "verified": verified,
                    "n_proved": len(proved),
                    "n_refuted": len(refuted),
                    "n_unverified": len(unverified),
                    "n_counterexamples": len(witnesses),
                    "contradicted_claims": list(contradicted),
                    "lean_source_sha256": digest,
                    "lean_error": lean_err,
                    "latency_s": cert.latency_s,
                },
            )
        return cert

    def formalize_and_refine(
        self,
        *,
        symbols: Sequence[str],
        observations: Sequence[Observation],
        claims: dict[str, bool],
        seed: int | None = None,
        verify: bool = True,
        min_witness_count: int = 2,
        min_witness_agreement: float = 0.75,
        noise: float = 0.05,
        law_probs: dict[str, float] | None = None,
    ) -> tuple[dict[str, bool], tuple[str, ...], FormalProofCertificate]:
        """Blanket-clean claim refinement: flip contradicted positive claims only when
        every witness cell meets noise-calibrated repeat & agreement floors, then certify in Lean 4.

        Returns ``(refined_claims, flipped_laws, certificate)``.
        """
        model = reconstruct_model(symbols, observations)
        has_tier3 = any(k in claims for k in TIER3_EXTRA_LAW_NAMES)
        active_laws = TIER3_LAW_NAMES if has_tier3 else LAW_NAMES
        witnesses = extract_counterexample_witnesses(model, include_tier3=has_tier3)
        refined = dict(claims)
        flipped: list[str] = []

        for law in active_laws:
            if not bool(refined.get(law, False)) or law not in witnesses:
                continue
            p_law = float(law_probs[law]) if (law_probs and law in law_probs) else None
            eff_count, eff_agr = calibrated_witness_thresholds(
                noise,
                min_count=min_witness_count,
                min_agreement=min_witness_agreement,
                law_prob=p_law,
            )
            if _witness_cells_confirmed(
                model,
                witnesses[law],
                min_count=eff_count,
                min_agreement=eff_agr,
            ):
                refined[law] = False
                flipped.append(law)

        cert = self.formalize(
            symbols=symbols,
            observations=observations,
            claims=refined,
            seed=seed,
            verify=verify,
        )
        # Only keep flips if the resulting Lean certificate verified (when verify=True)
        if verify and flipped and not cert.verified:
            return (dict(claims), (), cert)
        return (refined, tuple(flipped), cert)


def calibrated_witness_thresholds(
    noise: float,
    *,
    min_count: int = 2,
    min_agreement: float = 0.75,
    law_prob: float | None = None,
) -> tuple[int, float]:
    """Return noise-calibrated ``(min_count, min_agreement)`` for witness confirmation.

    Under low noise (``<= 0.08``), preserves the default ``(min_count, min_agreement)``
    threshold.  Under elevated or bursty noise, requires additional confirming repeats
    (and an extra confirmation before overriding a high-confidence Bayesian posterior)
    so noisy outliers never trigger spurious claim flips.
    """
    eff_noise = max(0.0, float(noise))
    cnt = max(1, int(min_count))
    agr = min(max(float(min_agreement), 0.5), 1.0)
    if eff_noise > 0.16:
        cnt = max(cnt, 4)
        agr = max(agr, 0.75)
    elif eff_noise > 0.08:
        cnt = max(cnt, 3)
        agr = max(agr, 0.75)
    if law_prob is not None and eff_noise > 0.10 and float(law_prob) >= 0.90:
        cnt += 1
    return (cnt, agr)


def verify_certificate(
    cert: FormalProofCertificate | dict[str, Any],
    *,
    lean_timeout: int = 60,
    project_dir: Path | str | None = None,
    verify_lean: bool = True,
) -> tuple[bool, str]:
    """Independently re-verify a :class:`FormalProofCertificate` (or serialized dict).

    Checks:
      1. ``lean_source`` is present and matches ``lean_source_sha256`` (tamper detection).
      2. No soundness-bypassing or metaprogramming primitives appear outside comments.
      3. All imports are within the strict math-library allowlist.
      4. Optionally compiles ``lean_source`` with Lean 4 (4.34 or 4.9) to confirm exit code 0.
    """
    if isinstance(cert, FormalProofCertificate):
        source = cert.lean_source
        expected_sha = cert.lean_source_sha256
        lean_compat = cert.lean_compat
    elif isinstance(cert, dict):
        source = cert.get("lean_source") or ""
        expected_sha = str(cert.get("lean_source_sha256") or "")
        lean_compat = str(cert.get("lean_compat") or "4.34")
    else:
        return (False, "invalid certificate type")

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
        return (True, "hash and anti-cheat checks passed (lean compilation skipped)")

    if project_dir is not None:
        proj = Path(project_dir)
    elif lean_compat == "4.9":
        proj = prover_lean_project_dir()
    else:
        proj = None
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


def _witness_cells_confirmed(
    model: ReconstructedModel,
    witness: dict[str, Any],
    *,
    min_count: int = 2,
    min_agreement: float = 0.75,
) -> bool:
    """Return True iff every observed cell referenced by *witness* meets count & agreement floors."""
    if not model.op_counts or not model.f_counts:
        return False

    def _op_ok(a: int, b: int) -> bool:
        return (
            model.op_counts[a][b] >= min_count
            and model.op_cell_agreement[a][b] >= min_agreement
        )

    def _f_ok(a: int) -> bool:
        return (
            model.f_counts[a] >= min_count
            and model.f_cell_agreement[a] >= min_agreement
        )

    kind = witness.get("kind")
    if kind == "not_commutative":
        a, b = int(witness["a"]), int(witness["b"])
        return _op_ok(a, b) and _op_ok(b, a)
    if kind == "not_associative":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        ab = model.op_table[a][b]
        bc = model.op_table[b][c]
        if ab is None or bc is None:
            return False
        return _op_ok(a, b) and _op_ok(b, c) and _op_ok(ab, c) and _op_ok(a, bc)
    if kind == "not_idempotent":
        a = int(witness["a"])
        return _op_ok(a, a)
    if kind in ("not_has_identity", "not_has_inverses_no_identity"):
        per_cand = witness.get("per_candidate") or {}
        if len(per_cand) != model.n:
            return False
        for e_k, info in per_cand.items():
            e = int(e_k)
            a = int(info["a"])
            if info["side"] == "left" and not _op_ok(e, a):
                return False
            if info["side"] == "right" and not _op_ok(a, e):
                return False
        return True
    if kind == "not_has_inverses":
        u = int(witness["uninvertible"])
        return all(_op_ok(u, b) and _op_ok(b, u) for b in range(model.n))
    if kind == "not_f_involution":
        a, fa = int(witness["a"]), int(witness["fa"])
        return _f_ok(a) and _f_ok(fa)
    if kind == "not_f_homomorphism":
        a, b = int(witness["a"]), int(witness["b"])
        ab = model.op_table[a][b]
        fa = model.f_table[a]
        fb = model.f_table[b]
        if ab is None or fa is None or fb is None:
            return False
        return _op_ok(a, b) and _f_ok(a) and _f_ok(b) and _f_ok(ab) and _op_ok(fa, fb)
    if kind == "not_f_bijective_collision":
        a, b = int(witness["a"]), int(witness["b"])
        return _f_ok(a) and _f_ok(b)
    if kind == "not_left_alternative":
        a, b, aa, ab = int(witness["a"]), int(witness["b"]), int(witness["aa"]), int(witness["ab"])
        return _op_ok(a, a) and _op_ok(a, b) and _op_ok(aa, b) and _op_ok(a, ab)
    if kind == "not_right_alternative":
        a, b, ab, bb = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["bb"])
        return _op_ok(a, b) and _op_ok(b, b) and _op_ok(ab, b) and _op_ok(a, bb)
    if kind == "not_flexible":
        a, b, ab, ba = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["ba"])
        return _op_ok(a, b) and _op_ok(b, a) and _op_ok(ab, a) and _op_ok(a, ba)
    if kind == "not_medial":
        a, b, c, d = int(witness["a"]), int(witness["b"]), int(witness["c"]), int(witness["d"])
        ab, cd, ac, bd = int(witness["ab"]), int(witness["cd"]), int(witness["ac"]), int(witness["bd"])
        return (
            _op_ok(a, b) and _op_ok(c, d) and _op_ok(a, c) and _op_ok(b, d)
            and _op_ok(ab, cd) and _op_ok(ac, bd)
        )
    if kind == "not_cancellative_left":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        return _op_ok(a, b) and _op_ok(a, c)
    if kind == "not_cancellative_right":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        return _op_ok(b, a) and _op_ok(c, a)
    if kind == "not_f_anti_homomorphism":
        a, b, ab, fa, fb = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["fa"]), int(witness["fb"])
        return _op_ok(a, b) and _f_ok(a) and _f_ok(b) and _f_ok(ab) and _op_ok(fb, fa)
    return False


def _witness_required_cells(
    model: ReconstructedModel,
    witness: dict[str, Any],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Return ``(op_cells, f_cells)`` referenced by *witness*."""
    op_cells: list[tuple[int, int]] = []
    f_cells: list[int] = []
    kind = witness.get("kind")
    if kind == "not_commutative":
        a, b = int(witness["a"]), int(witness["b"])
        op_cells.extend([(a, b), (b, a)])
    elif kind == "not_associative":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        ab = model.op_table[a][b]
        bc = model.op_table[b][c]
        op_cells.extend([(a, b), (b, c)])
        if ab is not None:
            op_cells.append((ab, c))
        if bc is not None:
            op_cells.append((a, bc))
    elif kind == "not_idempotent":
        a = int(witness["a"])
        op_cells.append((a, a))
    elif kind in ("not_has_identity", "not_has_inverses_no_identity"):
        per_cand = witness.get("per_candidate") or {}
        for e_k, info in per_cand.items():
            e = int(e_k)
            a = int(info["a"])
            if info["side"] == "left":
                op_cells.append((e, a))
            elif info["side"] == "right":
                op_cells.append((a, e))
    elif kind == "not_has_inverses":
        u = int(witness["uninvertible"])
        for b in range(model.n):
            op_cells.append((u, b))
            op_cells.append((b, u))
    elif kind == "not_f_involution":
        a, fa = int(witness["a"]), int(witness["fa"])
        f_cells.extend([a, fa])
    elif kind == "not_f_homomorphism":
        a, b = int(witness["a"]), int(witness["b"])
        ab = model.op_table[a][b]
        fa = model.f_table[a]
        fb = model.f_table[b]
        op_cells.append((a, b))
        f_cells.extend([a, b])
        if ab is not None:
            f_cells.append(ab)
        if fa is not None and fb is not None:
            op_cells.append((fa, fb))
    elif kind == "not_f_bijective_collision":
        a, b = int(witness["a"]), int(witness["b"])
        f_cells.extend([a, b])
    elif kind == "not_left_alternative":
        a, b, aa, ab = int(witness["a"]), int(witness["b"]), int(witness["aa"]), int(witness["ab"])
        op_cells.extend([(a, a), (a, b), (aa, b), (a, ab)])
    elif kind == "not_right_alternative":
        a, b, ab, bb = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["bb"])
        op_cells.extend([(a, b), (b, b), (ab, b), (a, bb)])
    elif kind == "not_flexible":
        a, b, ab, ba = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["ba"])
        op_cells.extend([(a, b), (b, a), (ab, a), (a, ba)])
    elif kind == "not_medial":
        a, b, c, d = int(witness["a"]), int(witness["b"]), int(witness["c"]), int(witness["d"])
        ab, cd, ac, bd = int(witness["ab"]), int(witness["cd"]), int(witness["ac"]), int(witness["bd"])
        op_cells.extend([(a, b), (c, d), (a, c), (b, d), (ab, cd), (ac, bd)])
    elif kind == "not_cancellative_left":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        op_cells.extend([(a, b), (a, c)])
    elif kind == "not_cancellative_right":
        a, b, c = int(witness["a"]), int(witness["b"]), int(witness["c"])
        op_cells.extend([(b, a), (c, a)])
    elif kind == "not_f_anti_homomorphism":
        a, b, ab, fa, fb = int(witness["a"]), int(witness["b"]), int(witness["ab"]), int(witness["fa"]), int(witness["fb"])
        op_cells.extend([(a, b), (fb, fa)])
        f_cells.extend([a, b, ab])
    return op_cells, f_cells


def suggest_witness_confirmation_probes(
    symbols: Sequence[str],
    observations: Sequence[Observation],
    claims: dict[str, bool],
    *,
    min_count: int = 2,
    min_agreement: float = 0.75,
    noise: float = 0.05,
    law_probs: dict[str, float] | None = None,
    combine_cost: float = 1.0,
    transform_cost: float = 0.5,
    max_probes: int = 4,
) -> list[ExperimentAction]:
    """Suggest targeted confirmatory probes for unconfirmed counterexample witnesses.

    Strictly Markov-blanket clean: inspects only ``(symbols, observations, claims)``.
    For any positive claim contradicted by a counterexample witness whose cells
    fall below noise-calibrated repeat or agreement floors, returns concrete
    :class:`ExperimentAction` probes to either confirm the counterexample or
    resolve a noisy outlier.
    """
    if max_probes <= 0 or not observations or not symbols:
        return []
    model = reconstruct_model(symbols, observations)
    if not model.op_counts or not model.f_counts:
        return []
    has_tier3 = any(k in claims for k in TIER3_EXTRA_LAW_NAMES)
    active_laws = TIER3_LAW_NAMES if has_tier3 else LAW_NAMES
    witnesses = extract_counterexample_witnesses(model, include_tier3=has_tier3)
    probes: list[ExperimentAction] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()

    for law in active_laws:
        if not bool(claims.get(law, False)) or law not in witnesses:
            continue
        p_law = float(law_probs[law]) if (law_probs and law in law_probs) else None
        eff_count, eff_agr = calibrated_witness_thresholds(
            noise,
            min_count=min_count,
            min_agreement=min_agreement,
            law_prob=p_law,
        )
        w = witnesses[law]
        if _witness_cells_confirmed(model, w, min_count=eff_count, min_agreement=eff_agr):
            continue
        op_cells, f_cells = _witness_required_cells(model, w)
        # Prefer cheapest under-confirmed unary cells first, then binary cells
        for a in f_cells:
            if model.f_counts[a] < eff_count or model.f_cell_agreement[a] < eff_agr:
                key = ("transform", (model.symbols[a],))
                if key not in seen:
                    seen.add(key)
                    probes.append(ExperimentAction("transform", (model.symbols[a],), transform_cost))
                    if len(probes) >= max_probes:
                        return probes
        for a, b in op_cells:
            if model.op_counts[a][b] < eff_count or model.op_cell_agreement[a][b] < eff_agr:
                key = ("combine", (model.symbols[a], model.symbols[b]))
                if key not in seen:
                    seen.add(key)
                    probes.append(
                        ExperimentAction("combine", (model.symbols[a], model.symbols[b]), combine_cost)
                    )
                    if len(probes) >= max_probes:
                        return probes
    return probes
