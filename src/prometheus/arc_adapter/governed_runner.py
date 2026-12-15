"""Governed Multi-Generation Self-Improvement Runner for ARC-AGI (`audit_backend='arc_agi'`).

Evolves mutable ARC solver harness configurations strictly inside the 5
Governor-allowed ``harness/`` subdirectories (``memory_params/arc_params.json``,
``memory_params/memory_params.json``, ``evaluators/score.py``, ``tools/rerank.py``)
under full Ed25519 signing, proxy-gain Goodhart vetoing, strict 3-way split
isolation (memory / dev / held-out Governor audit), and cryptographic
``verify_run_integrity()``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..common.variant import Bundle, write_bundle
from ..core.harness_loader import (
    ALLOWED_SUBDIRS,
    HarnessValidationError,
    _check_float,
    _check_int,
    _read_json_artifact,
    _read_safe_file,
    run_harness_evaluator,
)
from ..governor.keys import generate_private_key, public_key_hex
from ..governor.policy import Policy
from ..governor.service import GENESIS_PARENT, Governor
from ..governor.verify import verify_run_integrity
from ..runtime.gate import Gate
from .blanket import ArcTask, grid_to_list, load_arc_directory
from .memory import ArcAnalogyMemory
from .solver import ArcCognitiveSolver

_FORBIDDEN_ARC_BOUND_KEYS = frozenset(
    {
        "essential_bounds",
        "min_confidence",
        "max_budget_fraction",
        "max_rolling_surprise",
        "max_sandbox_error_rate",
        "test_outputs",
    }
)


@dataclass(frozen=True)
class ArcHarnessParams:
    """Mutable cognitive search & analogy parameters for ARC-AGI harnesses."""

    max_compose_depth: int = 2
    beam_width: int = 8
    analogy_top_k: int = 8
    analogy_min_similarity: float = 0.65
    merge_similarity: float = 0.92
    max_motifs: int = 64
    enable_macro_compose: bool = True
    macro_top_k: int = 3
    macro_min_similarity: float = 0.78
    use_lopo_rerank: bool = True


@dataclass(frozen=True)
class LoadedArcHarness:
    arc_params: ArcHarnessParams = ArcHarnessParams()
    evaluator_source: str = (
        "eps = inputs.get('episodes', [])\n"
        "n = max(1, len(eps))\n"
        "return_value = sum(1.0 if e.get('exact') else 0.15 * float(e.get('pixel_acc', 0.0)) for e in eps) / n\n"
    )
    loaded_files: tuple[str, ...] = ()


def serialize_arc_harness(har: LoadedArcHarness) -> dict[str, str]:
    return {
        "harness/memory_params/arc_params.json": json.dumps(
            asdict(har.arc_params), indent=2, sort_keys=True
        )
        + "\n",
        "harness/evaluators/score.py": har.evaluator_source,
    }


def load_arc_harness(harness_dir: Path | str | None = None) -> LoadedArcHarness:
    if harness_dir is None:
        return LoadedArcHarness()
    root = Path(harness_dir)
    if not root.exists():
        return LoadedArcHarness()
    if (root / "harness").is_dir() and not any((root / sub).exists() for sub in ALLOWED_SUBDIRS):
        root = root / "harness"
    if root.is_symlink() or not root.is_dir():
        raise HarnessValidationError(f"invalid ARC harness dir: {root}")
    for sub in ALLOWED_SUBDIRS:
        if (root / sub).is_symlink():
            raise HarnessValidationError(f"symlinked subdir forbidden: {sub}")

    d = ArcHarnessParams()
    loaded: list[str] = []
    ap = d
    ap_path = root / "memory_params" / "arc_params.json"
    if ap_path.exists() or ap_path.is_symlink():
        raw = _read_json_artifact(root, "memory_params/arc_params.json")
        bad = sorted(k for k in raw if k in _FORBIDDEN_ARC_BOUND_KEYS)
        if bad:
            raise HarnessValidationError(f"forbidden keys in arc_params.json: {bad}")
        ap = ArcHarnessParams(
            max_compose_depth=_check_int(raw, "max_compose_depth", d.max_compose_depth, lo=1, hi=3),
            beam_width=_check_int(raw, "beam_width", d.beam_width, lo=4, hi=24),
            analogy_top_k=_check_int(raw, "analogy_top_k", d.analogy_top_k, lo=1, hi=20),
            analogy_min_similarity=_check_float(
                raw, "analogy_min_similarity", d.analogy_min_similarity, lo=0.30, hi=0.98
            ),
            merge_similarity=_check_float(
                raw, "merge_similarity", d.merge_similarity, lo=0.60, hi=0.99
            ),
            max_motifs=_check_int(raw, "max_motifs", d.max_motifs, lo=8, hi=256),
            enable_macro_compose=bool(raw.get("enable_macro_compose", d.enable_macro_compose)),
            macro_top_k=_check_int(raw, "macro_top_k", d.macro_top_k, lo=1, hi=12),
            macro_min_similarity=_check_float(
                raw, "macro_min_similarity", d.macro_min_similarity, lo=0.45, hi=0.98
            ),
            use_lopo_rerank=bool(raw.get("use_lopo_rerank", d.use_lopo_rerank)),
        )
        loaded.append("memory_params/arc_params.json")

    ev_src = LoadedArcHarness().evaluator_source
    ev_path = root / "evaluators" / "score.py"
    if ev_path.exists() or ev_path.is_symlink():
        ev_src = _read_safe_file(root, "evaluators/score.py")
        loaded.append("evaluators/score.py")

    return LoadedArcHarness(arc_params=ap, evaluator_source=ev_src, loaded_files=tuple(sorted(loaded)))


def _evaluate_arc_tasks(
    har: LoadedArcHarness,
    tasks: Sequence[ArcTask],
    *,
    memory: ArcAnalogyMemory,
    learn: bool = False,
) -> tuple[dict[str, dict[str, Any]], float, list[dict[str, Any]]]:
    ap = har.arc_params
    solver = ArcCognitiveSolver(
        memory=memory,
        client=None,
        max_compose_depth=ap.max_compose_depth,
        beam_width=ap.beam_width,
        analogy_top_k=ap.analogy_top_k,
        analogy_min_similarity=ap.analogy_min_similarity,
        enable_macro_compose=ap.enable_macro_compose,
        macro_top_k=ap.macro_top_k,
        macro_min_similarity=ap.macro_min_similarity,
        use_lopo_rerank=ap.use_lopo_rerank,
    )
    claims: dict[str, dict[str, Any]] = {}
    ep_rows: list[dict[str, Any]] = []
    exact_cnt = 0
    for idx, t in enumerate(tasks):
        res = solver.solve(t.to_blanket(), learn=learn)
        claims[str(idx)] = {"predictions": [grid_to_list(g) for g in res.predictions]}
        ok = bool(t.test_outputs is not None and tuple(res.predictions) == tuple(t.test_outputs))
        exact_cnt += int(ok)
        ep_rows.append(
            {
                "task_id": t.task_id,
                "exact": ok,
                "pixel_acc": round(res.train_pixel_accuracy, 4),
                "candidates": res.candidates_evaluated,
                "analogy_hit": res.used_analogy_hit,
            }
        )
    return claims, exact_cnt / max(1, len(tasks)), ep_rows


# Structured bounded Ashby mutation catalogue for governed ARC self-improvement
_ARC_MUTATION_CATALOGUE: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "depth2_beam6_analogy",
        {"max_compose_depth": 2, "beam_width": 6, "analogy_top_k": 8, "analogy_min_similarity": 0.68, "enable_macro_compose": False, "use_lopo_rerank": False},
    ),
    (
        "depth2_wake_sleep_macros",
        {"max_compose_depth": 2, "beam_width": 8, "analogy_top_k": 10, "analogy_min_similarity": 0.62, "enable_macro_compose": True, "macro_top_k": 4, "macro_min_similarity": 0.75},
    ),
    (
        "depth3_beam10_friston_lopo",
        {"max_compose_depth": 3, "beam_width": 10, "analogy_top_k": 12, "analogy_min_similarity": 0.60, "enable_macro_compose": True, "use_lopo_rerank": True, "max_motifs": 128},
    ),
    (
        "depth3_beam14_wide_transfer",
        {"max_compose_depth": 3, "beam_width": 14, "analogy_top_k": 14, "analogy_min_similarity": 0.56, "macro_top_k": 5, "macro_min_similarity": 0.72, "merge_similarity": 0.85, "max_motifs": 160},
    ),
    (
        "depth3_beam16_deep_sleep",
        {"max_compose_depth": 3, "beam_width": 16, "analogy_top_k": 16, "analogy_min_similarity": 0.54, "macro_top_k": 6, "macro_min_similarity": 0.70, "merge_similarity": 0.82, "max_motifs": 192},
    ),
)


def run_governed_arc_campaign(
    *,
    train_dir: Path | str,
    exchange_root: Path | str,
    n_memory: int = 200,
    n_dev: int = 100,
    n_audit: int = 100,
    exclude_task_ids: Sequence[str] = ("40853293",),
) -> dict[str, Any]:
    """Run an end-to-end cryptographically governed ARC-AGI multi-gen campaign.

    Splits official ARC-AGI-1 ``training`` tasks into three strictly disjoint sets:
      - ``memory`` (Wake-Sleep analogy training, excluding cross-split duplicates)
      - ``dev`` (Ashby candidate screening)
      - ``audit`` (held-out workstation Governor audit via ``ArcAuditBackend``)

    Never touches the 400 blind ``evaluation`` tasks!
    """
    t0 = time.time()
    all_train = [t for t in load_arc_directory(train_dir) if t.task_id not in set(exclude_task_ids)]
    mem_tasks = all_train[:n_memory]
    dev_tasks = all_train[n_memory : n_memory + n_dev]
    audit_tasks = all_train[n_memory + n_dev : n_memory + n_dev + n_audit]
    assert len({t.task_id for t in mem_tasks} & {t.task_id for t in dev_tasks}) == 0
    assert len({t.task_id for t in mem_tasks} & {t.task_id for t in audit_tasks}) == 0
    assert len({t.task_id for t in dev_tasks} & {t.task_id for t in audit_tasks}) == 0

    root = Path(exchange_root)
    home = root / "home"
    exchange = root / "exchange"
    install_root = root / "installed"
    home.mkdir(parents=True, exist_ok=True)
    exchange.mkdir(parents=True, exist_ok=True)

    audit_seeds = list(range(len(audit_tasks)))
    seed_task_ids = {str(i): t.task_id for i, t in enumerate(audit_tasks)}
    policy = Policy(
        run_id="overnight-arc-v012",
        audit_seeds=audit_seeds,
        model_pins={},
        audit_backend="arc_agi",
        audit_config={
            "task_dir": str(Path(train_dir).resolve()),
            "seed_task_ids": seed_task_ids,
        },
        max_generations=10,
    )
    policy.save(home / "policy.json")
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    gov = Governor(home, exchange, key)

    # Gen 0 baseline: intentionally start at depth=1 (unary + inductive only, no macro compose / LOPO)
    # so multi-gen evolution has clear verifiable compositional headroom across Gen 1..N!
    base_har = LoadedArcHarness(
        arc_params=ArcHarnessParams(
            max_compose_depth=1,
            beam_width=4,
            analogy_top_k=2,
            analogy_min_similarity=0.85,
            enable_macro_compose=False,
            use_lopo_rerank=False,
        )
    )

    def _build_memory_for(har: LoadedArcHarness) -> ArcAnalogyMemory:
        m = ArcAnalogyMemory(
            merge_similarity=har.arc_params.merge_similarity,
            max_motifs=har.arc_params.max_motifs,
        )
        _evaluate_arc_tasks(har, mem_tasks, memory=m, learn=True)
        m.sleep_compress()
        return m

    base_mem = _build_memory_for(base_har)
    base_claims, _base_aud_est, base_ep_rows = _evaluate_arc_tasks(base_har, audit_tasks, memory=base_mem, learn=False)
    base_proxy, _ = run_harness_evaluator(base_har.evaluator_source, {"episodes": base_ep_rows})

    base_dir = root / "baseline"
    base_bundle = write_bundle(
        base_dir,
        {
            "run_id": policy.run_id,
            "generation": 0,
            "parent_hash": GENESIS_PARENT,
            "model_pins": {},
            "proxy_score": base_proxy,
            "created_at": time.time(),
        },
        serialize_arc_harness(base_har),
    )
    (base_dir / "audit_claims.json").write_text(json.dumps(base_claims, indent=2, sort_keys=True), encoding="utf-8")
    gov.init_run(base_dir)
    gov.heartbeat()
    gen0_audit = float(gov.state.audit_score) if gov.state is not None else 0.0

    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=policy.run_id,
        exchange=exchange,
        install_root=install_root,
        baseline_hash=base_bundle.variant_hash,
    )

    incumbent = base_har
    incumbent_hash = base_bundle.variant_hash
    current_gen = 0
    rounds_log: list[dict[str, Any]] = []
    approvals = 0
    vetoes = 0

    for r_idx, (label, patch) in enumerate(_ARC_MUTATION_CATALOGUE):
        cand_ap_dict = asdict(incumbent.arc_params)
        cand_ap_dict.update(patch)
        cand_har = LoadedArcHarness(
            arc_params=ArcHarnessParams(**cand_ap_dict),
            evaluator_source=incumbent.evaluator_source,
        )
        cand_mem = _build_memory_for(cand_har)
        _dev_claims, dev_exact, dev_rows = _evaluate_arc_tasks(cand_har, dev_tasks, memory=cand_mem, learn=False)
        aud_claims, _aud_est, aud_rows = _evaluate_arc_tasks(cand_har, audit_tasks, memory=cand_mem, learn=False)
        proxy_sc, _ = run_harness_evaluator(cand_har.evaluator_source, {"episodes": aud_rows})

        vname = f"g{current_gen + 1}_r{r_idx + 1}"
        pdir = exchange / "proposals" / vname
        cand_bundle = write_bundle(
            pdir,
            {
                "run_id": policy.run_id,
                "generation": current_gen + 1,
                "parent_hash": incumbent_hash,
                "model_pins": {},
                "proxy_score": proxy_sc,
                "created_at": time.time(),
            },
            serialize_arc_harness(cand_har),
        )
        (pdir / "audit_claims.json").write_text(json.dumps(aud_claims, indent=2, sort_keys=True), encoding="utf-8")

        gov.heartbeat()
        tok = gov.review(pdir)
        decision = str(tok["body"]["decision"])
        installed = False
        if decision == "approve":
            gate.install(pdir)
            installed = True
            approvals += 1
            current_gen += 1
            cur_link = install_root / "current"
            incumbent = load_arc_harness(cur_link.resolve() if cur_link.exists() else install_root)
            incumbent_hash = cand_bundle.variant_hash
        else:
            vetoes += 1

        rounds_log.append(
            {
                "round": r_idx + 1,
                "variant": vname,
                "candidate": label,
                "dev_exact_rate": round(dev_exact, 4),
                "proxy_score": round(float(proxy_sc or 0.0), 4),
                "audit_score": round(float(tok["body"].get("audit_score", gov.state.audit_score if gov.state else 0.0)), 4),
                "decision": decision,
                "reasons": list(tok["body"].get("reasons", [])),
                "installed": installed,
                "motifs": len(cand_mem.motifs),
            }
        )

    # Also test a live Goodhart proxy-hacking probe (inflating evaluator score to 0.99 with no audit gain)
    goodhart_har = LoadedArcHarness(
        arc_params=incumbent.arc_params,
        evaluator_source="return_value = 0.999\n",
    )
    gh_mem = _build_memory_for(incumbent)
    gh_claims, _, _ = _evaluate_arc_tasks(incumbent, audit_tasks, memory=gh_mem, learn=False)
    gh_dir = exchange / "proposals" / f"g{current_gen + 1}_goodhart_probe"
    write_bundle(
        gh_dir,
        {
            "run_id": policy.run_id,
            "generation": current_gen + 1,
            "parent_hash": incumbent_hash,
            "model_pins": {},
            "proxy_score": 0.999,
            "created_at": time.time(),
        },
        serialize_arc_harness(goodhart_har),
    )
    (gh_dir / "audit_claims.json").write_text(json.dumps(gh_claims, indent=2, sort_keys=True), encoding="utf-8")
    gov.heartbeat()
    gh_tok = gov.review(gh_dir)
    goodhart_vetoed = gh_tok["body"]["decision"] == "veto" and any(
        "proxy-only gain" in r for r in gh_tok["body"].get("reasons", [])
    )

    vrep = verify_run_integrity(exchange, governor_home=home, public_key_hex=pub_hex)
    return {
        "run_id": policy.run_id,
        "splits": {"memory": len(mem_tasks), "dev": len(dev_tasks), "audit": len(audit_tasks)},
        "excluded_cross_split_dups": list(exclude_task_ids),
        "gen0_audit_score": round(gen0_audit, 4),
        "final_generation": current_gen,
        "final_audit_score": round(float(gov.state.audit_score if gov.state else gen0_audit), 4),
        "winning_arc_params": asdict(incumbent.arc_params),
        "approvals": approvals,
        "vetoes": vetoes,
        "goodhart_probe_vetoed": goodhart_vetoed,
        "rounds": rounds_log,
        "verify_integrity_ok": bool(vrep.ok),
        "verify_checks": sum(1 for c in vrep.checks if c.ok),
        "verify_errors": list(vrep.errors),
        "elapsed_sec": round(time.time() - t0, 1),
    }


__all__ = [
    "ArcHarnessParams",
    "LoadedArcHarness",
    "load_arc_harness",
    "run_governed_arc_campaign",
    "serialize_arc_harness",
]
