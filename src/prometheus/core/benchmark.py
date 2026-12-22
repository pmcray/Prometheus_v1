"""Reproducible offline benchmark scorecard for Prometheus v1 (Gen 0 -> Phase 4).

Compares cognitive configurations strictly offline on CPU (no LLM server needed)
across standard noise, elevated noise, tight budgets, and mid-run law shifts:

1. ``gen0_static``      — Pure Friston EFE without memory learning or transfer
2. ``phase1_cognitive`` — EFE + Good's MDL AssemblyMemory
3. ``phase2_transfer``  — EFE + MDL Memory + Hofstadter StructuralAnalogyTransfer
4. ``phase3_law_shift`` — Ashby ``forgetting_adapt`` recovery under ``shift_laws()``
5. ``phase4_tool``      — Sandboxed Python ``harness/tools/strategy.py`` + transfer

CLI entry point::

    prometheus-benchmark --quick --out-md scorecard.md --out-json scorecard.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from ..lab.laws import LAW_NAMES
from ..lab.stress_worlds import Tier2StressWorld, run_double_law_shift_episode
from ..lab.tier3_worlds import TIER3_LAW_NAMES, Tier3World
from ..lab.world import HiddenLawWorld
from .agent import CognitiveAgent
from .blanket import DEFAULT_ESSENTIAL_BOUNDS, RestrictedWorld
from .factored_inference import FactoredBayesianBackend
from .formalizer import Formalizer
from .harness_loader import LoadedHarness, MeshConfig
from .inference import EFEParams, ExactBayesianBackend
from .law_shift import run_law_shift_benchmark, select_ashby_forgetting_harness
from .memory import AssemblyMemory
from .replay_benchmark import run_multigen_llm_replay, run_proof_carrying_replay_v2
from .strategies import (
    EVALUATOR_BALANCED_EFFICIENCY,
    EVALUATOR_SURPRISE_RESILIENT,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    TOOL_BURST_RESILIENT_SCHEDULER,
    TOOL_LARGE_CARRIER_HUNTER,
)
from .transfer import StructuralAnalogyTransfer, TransferParams


@dataclass(frozen=True)
class RegimeRow:
    """One system x regime measurement row in the offline scorecard."""

    system: str
    regime: str
    n_worlds: int
    noise: float
    budget: float
    accuracy: float
    mean_budget_spent: float
    mean_observations: float
    mean_confidence: float
    early_stop_rate: float
    bound_violation_rate: float
    sandbox_errors: int
    latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkScorecard:
    """Complete reproducible offline benchmark scorecard."""

    generated_at: float
    train_seeds: tuple[int, ...]
    eval_seeds: tuple[int, ...]
    rows: tuple[RegimeRow, ...]
    law_shift: dict[str, Any]
    formalizer_sample: dict[str, Any] | None = None
    tier2_rows: tuple[RegimeRow, ...] = ()
    double_law_shift: dict[str, Any] | None = None
    active_verify_rows: tuple[dict[str, Any], ...] = ()
    factored_comparison: tuple[dict[str, Any], ...] = ()
    tier3_rows: tuple[dict[str, Any], ...] = ()
    multigen_replay: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "generated_at": self.generated_at,
            "train_seeds": list(self.train_seeds),
            "eval_seeds": list(self.eval_seeds),
            "rows": [r.to_dict() for r in self.rows],
            "law_shift": self.law_shift,
            "formalizer_sample": self.formalizer_sample,
        }
        if self.tier2_rows:
            d["tier2_rows"] = [r.to_dict() for r in self.tier2_rows]
        if self.double_law_shift is not None:
            d["double_law_shift"] = self.double_law_shift
        if self.active_verify_rows:
            d["active_verify_rows"] = list(self.active_verify_rows)
        if self.factored_comparison:
            d["factored_comparison"] = list(self.factored_comparison)
        if self.tier3_rows:
            d["tier3_rows"] = list(self.tier3_rows)
        if self.multigen_replay is not None:
            d["multigen_replay"] = self.multigen_replay
        return d

    def to_markdown(self) -> str:
        lines = [
            "# Prometheus v1 Offline Benchmark Scorecard",
            "",
            f"- Train seeds: `{len(self.train_seeds)}` | Eval seeds: `{len(self.eval_seeds)}`",
            "",
            "| System | Regime | Worlds | Noise | Budget | Accuracy | Mean Spent | Mean Obs | Early-Stop | Bound Viol | Sandbox Errs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.rows:
            lines.append(
                f"| `{r.system}` | {r.regime} | {r.n_worlds} | {r.noise:.2f} | {r.budget:.0f} "
                f"| **{r.accuracy * 100:.1f}%** | {r.mean_budget_spent:.2f} | {r.mean_observations:.1f} "
                f"| {r.early_stop_rate * 100:.1f}% | {r.bound_violation_rate * 100:.1f}% | {r.sandbox_errors} |"
            )

        ls = self.law_shift
        if ls:
            st = ls.get("static") or {}
            ad = ls.get("adapted") or {}
            lines.extend([
                "",
                "## Phase 3 Law-Shift Stress Recovery",
                "",
                f"- Static Gen-0 post-shift accuracy: **{(st.get('post_accuracy') or 0.0) * 100:.1f}%**",
                f"- Ashby `forgetting_adapt` post-shift accuracy: **{(ad.get('post_accuracy') or 0.0) * 100:.1f}%** "
                f"(recovery gain: `{(ad.get('recovery_gain') or 0.0) * 100:+.1f}%`)",
                f"- Surprise detection rate: **{(ad.get('surprise_detection_rate') or 0.0) * 100:.1f}%**",
            ])

        if self.formalizer_sample:
            fs = self.formalizer_sample
            lines.extend([
                "",
                "## Phase 4 Closed-Loop Formalizer Sample",
                "",
                f"- Verified in Lean 4: **{fs.get('verified')}** (`lean_compat={fs.get('lean_compat')}`)",
                f"- Coverage: op={fs.get('op_coverage', 0.0) * 100:.1f}%, f={fs.get('f_coverage', 0.0) * 100:.1f}%",
                f"- Proved laws: `{len(fs.get('proved_laws') or [])}` | Refuted (witnessed): `{len(fs.get('refuted_laws') or [])}` "
                f"| Counterexamples: `{len(fs.get('counterexamples') or {})}`",
            ])

        if self.active_verify_rows:
            lines.extend([
                "",
                "## Noise-Hardened Closed-Loop Active Verification",
                "",
                "| Noise | Mode | Worlds | Accuracy | Mean Spent | Verify Probes | Flipped Claims |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for av in self.active_verify_rows:
                lines.append(
                    f"| {av['noise']:.2f} | `{av['mode']}` | {av['n_worlds']} | **{av['accuracy'] * 100:.1f}%** "
                    f"| {av['mean_budget_spent']:.1f} | {av['verify_probes']} | {av['flipped_claims']} |"
                )

        if self.tier2_rows:
            lines.extend([
                "",
                "## Tier-2 Harder Stress Worlds (`n ∈ {7, 8}`, Bursty Noise)",
                "",
                "| System | Regime | Worlds | Budget | Accuracy | Mean Spent | Bound Viol | Sandbox Errs |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in self.tier2_rows:
                lines.append(
                    f"| `{r.system}` | {r.regime} | {r.n_worlds} | {r.budget:.0f} "
                    f"| **{r.accuracy * 100:.1f}%** | {r.mean_budget_spent:.2f} "
                    f"| {r.bound_violation_rate * 100:.1f}% | {r.sandbox_errors} |"
                )

        if self.double_law_shift:
            dls = self.double_law_shift
            lines.extend([
                "",
                "## Tier-2 Double Mid-Run Law Shift (`A → B → C`)",
                "",
                f"- Static Gen-0 mean post-shift accuracy: **{(dls.get('static_mean_post') or 0.0) * 100:.1f}%**",
                f"- Ashby `forgetting_adapt` mean post-shift accuracy: **{(dls.get('adapted_mean_post') or 0.0) * 100:.1f}%** "
                f"(gain `{(dls.get('recovery_gain') or 0.0) * 100:+.1f}%`)",
            ])

        if self.factored_comparison or self.tier3_rows:
            lines.extend([
                "",
                "## Tier-3 Hidden-Law Lab v1 (14 Laws) & Factored vs Exact Inference",
                "",
                "| Backend | Regime | Worlds | Laws | Accuracy | Mean Spent | Latency (s) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in (*self.factored_comparison, *self.tier3_rows):
                lines.append(
                    f"| `{r['backend']}` | {r['regime']} | {r['n_worlds']} | {r['n_laws']} "
                    f"| **{r['accuracy'] * 100:.1f}%** | {r['mean_budget_spent']:.2f} | {r['latency_s']:.2f} |"
                )

        if self.multigen_replay:
            mr = self.multigen_replay
            rep_att = int(mr.get("llm_repairs_attempted") or 0)
            rep_ok = int(mr.get("llm_repaired") or 0)
            rep_note = f", diagnostic repairs=`{rep_ok}/{rep_att}`" if rep_att > 0 else ""
            lines.extend([
                "",
                "## Multi-Gen LLM Mutation Replay Harness",
                "",
                f"- Generations: `0 → {mr.get('end_generation', 0)}` (`{mr.get('approvals', 0)}` approvals, `{mr.get('vetoes', 0)}` vetoes, Goodhart vetoed=`{mr.get('goodhart_vetoed')}`, proof-carrying=`{mr.get('require_formal_certificates', False)}`, integrity=`{mr.get('integrity_ok')}`)",
                f"- LLM 3-stage survival: `{mr.get('llm_survived', 0)}/{mr.get('llm_attempts', 0)}` (**{mr.get('llm_survival_rate', 0.0) * 100:.1f}%**), rejections=`{mr.get('rejection_breakdown', {})}`{rep_note}",
                f"- Pareto frontier: `{len(mr.get('pareto_frontier') or [])}` non-dominated entries (dev acc `{(mr.get('baseline_dev_accuracy') or 0.0) * 100:.1f}% → {(mr.get('best_dev_accuracy') or 0.0) * 100:.1f}%`, budget `{mr.get('baseline_mean_budget', 0.0):.2f} → {mr.get('best_pareto_budget', 0.0):.2f}`)",
            ])

        lines.append("")
        return "\n".join(lines)


def _eval_regime(
    *,
    system: str,
    regime: str,
    harness: LoadedHarness,
    memory: AssemblyMemory,
    use_transfer: bool,
    seeds: Sequence[int],
    noise: float,
    budget: float,
    world_factory: Any = None,
    rng_seed: int = 0,
) -> RegimeRow:
    t0 = time.monotonic()
    mem_ro = copy.deepcopy(memory)
    transfer = StructuralAnalogyTransfer(harness.transfer_params) if use_transfer else None
    agent = CognitiveAgent(harness=harness, memory=mem_ro, transfer=transfer, rng_seed=rng_seed)

    hits = 0
    total = 0
    spent_sum = 0.0
    obs_sum = 0
    conf_sum = 0.0
    early = 0
    viols = 0
    sb_errs = 0

    for idx, s in enumerate(seeds):
        w = (
            world_factory(s, noise, budget)
            if world_factory is not None
            else HiddenLawWorld(seed=s, noise=noise, budget=budget)
        )
        res = agent.run_episode(w, learn=False, episode_idx=idx)
        truth = w.ground_truth()
        hits += sum(res.claims[k] == truth[k] for k in LAW_NAMES)
        total += len(LAW_NAMES)
        spent_sum += res.budget_spent
        obs_sum += res.observations_used
        conf_sum += res.metrics.mean_confidence
        if res.stopped_early:
            early += 1
        ok, _ = res.metrics.check_bounds(DEFAULT_ESSENTIAL_BOUNDS)
        if not ok:
            viols += 1
        sb_errs += res.metrics.sandbox_errors

    n = max(1, len(seeds))
    return RegimeRow(
        system=system,
        regime=regime,
        n_worlds=len(seeds),
        noise=noise,
        budget=budget,
        accuracy=round(hits / max(1, total), 4),
        mean_budget_spent=round(spent_sum / n, 2),
        mean_observations=round(obs_sum / n, 2),
        mean_confidence=round(conf_sum / n, 4),
        early_stop_rate=round(early / n, 4),
        bound_violation_rate=round(viols / n, 4),
        sandbox_errors=sb_errs,
        latency_s=round(time.monotonic() - t0, 3),
    )


def _make_bursty_world(seed: int, noise: float, budget: float) -> Tier2StressWorld:
    return Tier2StressWorld(
        seed=seed,
        noise=noise,
        budget=budget,
        noise_burst_prob=0.25,
        noise_burst_rate=0.35,
        noise_burst_len=4,
    )


def _make_large_world(seed: int, noise: float, budget: float) -> Tier2StressWorld:
    return Tier2StressWorld(seed=seed, noise=noise, budget=budget)


def _eval_regime_job(kwargs: dict[str, Any]) -> RegimeRow:
    return _eval_regime(**kwargs)


def _run_regime_jobs(jobs: list[dict[str, Any]], workers: int) -> list[RegimeRow]:
    if workers <= 1 or len(jobs) <= 1:
        return [_eval_regime(**j) for j in jobs]
    max_w = min(workers, len(jobs))
    with ProcessPoolExecutor(max_workers=max_w) as pool:
        return list(pool.map(_eval_regime_job, jobs))


def run_offline_scorecard(
    *,
    train_seeds: Sequence[int] = tuple(range(0, 12)),
    eval_seeds: Sequence[int] = tuple(range(100, 112)),
    law_shift_seeds: Sequence[int] = (0, 1, 2, 3),
    standard_budget: float = 500.0,
    tight_budget: float = 25.0,
    include_formalizer: bool = True,
    verify_lean: bool = True,
    include_tier2: bool = False,
    include_active_verify: bool = False,
    include_tier3: bool = False,
    include_replay: bool = False,
    include_proof_carrying_replay: bool = False,
    tier2_seeds: Sequence[int] | None = None,
    tier3_seeds: Sequence[int] | None = None,
    workers: int = 1,
) -> BenchmarkScorecard:
    """Execute the offline multi-phase benchmark scorecard and return structured results."""
    t_gen = time.time()
    n_workers = max(1, int(workers))

    # Train a shared MDL AssemblyMemory strictly on train_seeds
    base_harness = LoadedHarness()
    trained_memory = AssemblyMemory(base_harness.memory_params)
    trainer = CognitiveAgent(harness=base_harness, memory=trained_memory, rng_seed=0)
    for idx, s in enumerate(train_seeds):
        trainer.run_episode(
            HiddenLawWorld(seed=s, noise=0.05, budget=min(300.0, standard_budget)),
            learn=True,
            episode_idx=idx,
        )

    empty_memory = AssemblyMemory(base_harness.memory_params)

    phase2_harness = LoadedHarness(
        transfer_params=TransferParams(enabled=True, enable_probe_suggestions=True)
    )
    phase4_tool_harness = LoadedHarness(
        efe_params=EFEParams(),
        transfer_params=TransferParams(enabled=True, enable_probe_suggestions=True),
        mesh=MeshConfig(use_tool_hook=True),
        tool_source=TOOL_BUDGET_EFFICIENCY_SCHEDULER,
        evaluator_source=EVALUATOR_BALANCED_EFFICIENCY,
    )

    regimes = [
        ("standard_noise_0.05", 0.05, standard_budget),
        ("high_noise_0.15", 0.15, standard_budget),
        (f"tight_budget_{int(tight_budget)}", 0.05, tight_budget),
    ]

    base_jobs: list[dict[str, Any]] = []
    for regime_name, noise, budget in regimes:
        base_jobs.append(dict(
            system="gen0_static",
            regime=regime_name,
            harness=base_harness,
            memory=empty_memory,
            use_transfer=False,
            seeds=list(eval_seeds),
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))
        base_jobs.append(dict(
            system="phase1_cognitive",
            regime=regime_name,
            harness=base_harness,
            memory=trained_memory,
            use_transfer=False,
            seeds=list(eval_seeds),
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))
        base_jobs.append(dict(
            system="phase2_transfer",
            regime=regime_name,
            harness=phase2_harness,
            memory=trained_memory,
            use_transfer=True,
            seeds=list(eval_seeds),
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))

    # Phase 4 sandboxed Python strategy tool evaluated on tight budget (where cost-efficiency shines)
    tool_eval_seeds = list(eval_seeds)[: min(4, len(eval_seeds))]
    base_jobs.append(dict(
        system="phase4_sandboxed_tool",
        regime=f"tight_budget_{int(tight_budget)}",
        harness=phase4_tool_harness,
        memory=trained_memory,
        use_transfer=True,
        seeds=tool_eval_seeds,
        noise=0.05,
        budget=tight_budget,
        rng_seed=10,
    ))

    rows = _run_regime_jobs(base_jobs, n_workers)

    # Phase 3 law-shift stress recovery (needs headroom for pre-shift + post-shift phases)
    ls_summary = run_law_shift_benchmark(
        seeds=law_shift_seeds,
        shift_seed=777,
        noise=0.05,
        budget=max(250.0, standard_budget),
    )

    formalizer_sample: dict[str, Any] | None = None
    if include_formalizer and eval_seeds:
        sample_world = HiddenLawWorld(seed=eval_seeds[0], noise=0.0, budget=standard_budget)
        sample_agent = CognitiveAgent(harness=base_harness, memory=copy.deepcopy(trained_memory), rng_seed=0)
        ep_res = sample_agent.run_episode(sample_world, learn=False)
        form = Formalizer(lean_compat="4.34")
        cert = form.formalize(
            symbols=sample_agent.last_symbols,
            observations=sample_agent.last_observations,
            claims=ep_res.claims,
            seed=sample_world.seed,
            verify=verify_lean,
        )
        formalizer_sample = cert.to_dict(include_source=False)

    tier2_rows: list[RegimeRow] = []
    double_law_shift: dict[str, Any] | None = None
    if include_tier2:
        t2_seeds = list(tier2_seeds) if tier2_seeds is not None else list(eval_seeds)[: min(8, len(eval_seeds))]
        v07_adapt_h = LoadedHarness(
            efe_params=EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5),
            transfer_params=TransferParams(enabled=True, ood_size_temper=0.30),
        )
        v07_burst_tool_h = LoadedHarness(
            efe_params=EFEParams(adaptive_noise=True, adaptive_noise_prior_strength=3.5),
            transfer_params=TransferParams(enabled=True, ood_size_temper=0.30),
            mesh=MeshConfig(use_tool_hook=True),
            tool_source=TOOL_BURST_RESILIENT_SCHEDULER,
            evaluator_source=EVALUATOR_SURPRISE_RESILIENT,
        )
        v07_large_tool_h = LoadedHarness(
            efe_params=EFEParams(),
            transfer_params=TransferParams(enabled=True, ood_size_temper=0.30),
            mesh=MeshConfig(use_tool_hook=True),
            tool_source=TOOL_LARGE_CARRIER_HUNTER,
            evaluator_source=EVALUATOR_BALANCED_EFFICIENCY,
        )

        t2_burst_budget = min(60.0, standard_budget)
        t2_large_budget = min(40.0, standard_budget)
        t2_jobs: list[dict[str, Any]] = []
        for sys_name, har, mem_use, use_tr in (
            ("gen0_static", base_harness, empty_memory, False),
            ("phase2_transfer", phase2_harness, trained_memory, True),
            ("v07_adaptive_noise", v07_adapt_h, trained_memory, True),
            ("v07_burst_tool", v07_burst_tool_h, trained_memory, True),
        ):
            t2_jobs.append(dict(
                system=sys_name,
                regime="bursty_noise_b60",
                harness=har,
                memory=mem_use,
                use_transfer=use_tr,
                seeds=t2_seeds,
                noise=0.05,
                budget=t2_burst_budget,
                world_factory=_make_bursty_world,
                rng_seed=10,
            ))

        for sys_name, har, mem_use, use_tr in (
            ("gen0_static", base_harness, empty_memory, False),
            ("phase2_transfer", phase2_harness, trained_memory, True),
            ("v07_large_tool", v07_large_tool_h, trained_memory, True),
        ):
            t2_jobs.append(dict(
                system=sys_name,
                regime="large_carrier_b40",
                harness=har,
                memory=mem_use,
                use_transfer=use_tr,
                seeds=t2_seeds,
                noise=0.05,
                budget=t2_large_budget,
                world_factory=_make_large_world,
                rng_seed=10,
            ))

        tier2_rows = _run_regime_jobs(t2_jobs, n_workers)

        dls_seeds = t2_seeds[: min(4, len(t2_seeds))]
        _lbl, adap_h = select_ashby_forgetting_harness(base_harness)
        dls_budget = min(240.0, standard_budget * 3.0)
        dls_steps = 20 if standard_budget <= 60.0 else 45
        st_posts: list[float] = []
        ad_posts: list[float] = []
        for s in dls_seeds:
            rs = run_double_law_shift_episode(
                s, shift_seed_1=800 + s, shift_seed_2=900 + s,
                agent_factory=lambda _s=s: CognitiveAgent(harness=base_harness, memory=AssemblyMemory(), rng_seed=_s),
                budget=dls_budget, max_steps_per_phase=dls_steps, tier2=True,
            )
            ra = run_double_law_shift_episode(
                s, shift_seed_1=800 + s, shift_seed_2=900 + s,
                agent_factory=lambda _s=s: CognitiveAgent(harness=adap_h, memory=AssemblyMemory(), rng_seed=_s),
                budget=dls_budget, max_steps_per_phase=dls_steps, tier2=True,
            )
            st_posts.append(rs["mean_post_shift_acc"])
            ad_posts.append(ra["mean_post_shift_acc"])
        st_mean = sum(st_posts) / max(1, len(st_posts))
        ad_mean = sum(ad_posts) / max(1, len(ad_posts))
        double_law_shift = {
            "n_worlds": len(dls_seeds),
            "static_mean_post": round(st_mean, 4),
            "adapted_mean_post": round(ad_mean, 4),
            "recovery_gain": round(ad_mean - st_mean, 4),
        }

    active_verify_rows: list[dict[str, Any]] = []
    if include_active_verify:
        av_seeds = list(eval_seeds)[: min(8, len(eval_seeds))]
        for av_noise in (0.15, 0.20):
            for av_mode, use_av in (("bayesian_only", False), ("active_verify", True)):
                hits_av = 0
                tot_av = 0
                spent_av = 0.0
                probes_av = 0
                flips_av = 0
                form = Formalizer(lean_compat="4.34") if use_av else None
                for idx, s in enumerate(av_seeds):
                    w = HiddenLawWorld(seed=s, noise=av_noise, budget=standard_budget)
                    gt = w.ground_truth()
                    ag = CognitiveAgent(
                        harness=base_harness,
                        memory=copy.deepcopy(trained_memory),
                        formalizer=form,
                        active_verify_max_probes=4,
                        active_verify_lean=False,
                        rng_seed=10 + idx,
                    )
                    res = ag.run_episode(w, learn=False, episode_idx=idx)
                    hits_av += sum(res.claims[k] == gt[k] for k in LAW_NAMES)
                    tot_av += len(LAW_NAMES)
                    spent_av += res.budget_spent
                    probes_av += res.active_verify_probes_used
                    flips_av += len(res.formal_flipped_laws)
                active_verify_rows.append({
                    "noise": av_noise,
                    "mode": av_mode,
                    "n_worlds": len(av_seeds),
                    "accuracy": round(hits_av / max(1, tot_av), 4),
                    "mean_budget_spent": round(spent_av / max(1, len(av_seeds)), 2),
                    "verify_probes": probes_av,
                    "flipped_claims": flips_av,
                })

    factored_comparison: list[dict[str, Any]] = []
    tier3_rows: list[dict[str, Any]] = []
    if include_tier3:
        fc_seeds = list(eval_seeds)[: min(8, len(eval_seeds))]
        t3_eval = list(tier3_seeds) if tier3_seeds is not None else list(range(min(8, max(2, len(eval_seeds)))))
        for be_name, be_factory in (
            ("ExactBayesianBackend", lambda: ExactBayesianBackend()),
            ("FactoredBayesianBackend", lambda: FactoredBayesianBackend(law_names=LAW_NAMES)),
        ):
            t0_fc = time.monotonic()
            hits_fc = tot_fc = 0
            spent_fc = 0.0
            for idx, s in enumerate(fc_seeds):
                w = HiddenLawWorld(seed=s, noise=0.05, budget=min(60.0, standard_budget))
                res = CognitiveAgent(backend=be_factory(), rng_seed=idx).run_episode(RestrictedWorld(w), learn=False)
                gt = w.ground_truth()
                hits_fc += sum(res.claims[k] == gt[k] for k in LAW_NAMES)
                tot_fc += len(LAW_NAMES)
                spent_fc += res.budget_spent
            factored_comparison.append({
                "backend": be_name,
                "regime": "tier1_head_to_head_b60",
                "n_worlds": len(fc_seeds),
                "n_laws": len(LAW_NAMES),
                "accuracy": round(hits_fc / max(1, tot_fc), 4),
                "mean_budget_spent": round(spent_fc / max(1, len(fc_seeds)), 2),
                "latency_s": round(time.monotonic() - t0_fc, 2),
            })

        t0_t3 = time.monotonic()
        hits_t3 = tot_t3 = 0
        spent_t3 = 0.0
        for idx, s in enumerate(t3_eval):
            w = Tier3World(seed=s, noise=0.05, budget=80.0)
            res = CognitiveAgent(
                backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES), rng_seed=idx
            ).run_episode(RestrictedWorld(w), learn=False)
            gt = w.ground_truth()
            hits_t3 += sum(res.claims[k] == gt[k] for k in TIER3_LAW_NAMES)
            tot_t3 += len(TIER3_LAW_NAMES)
            spent_t3 += res.budget_spent
        tier3_rows.append({
            "backend": "FactoredBayesianBackend",
            "regime": "tier3_14laws_b80",
            "n_worlds": len(t3_eval),
            "n_laws": len(TIER3_LAW_NAMES),
            "accuracy": round(hits_t3 / max(1, tot_t3), 4),
            "mean_budget_spent": round(spent_t3 / max(1, len(t3_eval)), 2),
            "latency_s": round(time.monotonic() - t0_t3, 2),
        })

    multigen_replay_dict: dict[str, Any] | None = None
    if include_proof_carrying_replay:
        rep_rounds = 4 if len(eval_seeds) <= 2 else 6
        rep = run_proof_carrying_replay_v2(
            n_rounds=rep_rounds,
            dev_seeds=tuple(eval_seeds[: min(4, len(eval_seeds))]),
            audit_seeds=(1000, 1001),
            noise=0.05,
            dev_budget=tight_budget,
            audit_budget=min(200.0, standard_budget),
            verify_certificate_lean=verify_lean,
        )
        multigen_replay_dict = rep.to_dict()
    elif include_replay:
        rep_rounds = 4 if len(eval_seeds) <= 2 else 8
        rep = run_multigen_llm_replay(
            n_rounds=rep_rounds,
            dev_seeds=tuple(eval_seeds[: min(4, len(eval_seeds))]),
            audit_seeds=(1000, 1001, 1002),
            noise=0.05,
            dev_budget=tight_budget,
            audit_budget=min(200.0, standard_budget),
        )
        multigen_replay_dict = rep.to_dict()

    return BenchmarkScorecard(
        generated_at=round(t_gen, 3),
        train_seeds=tuple(train_seeds),
        eval_seeds=tuple(eval_seeds),
        rows=tuple(rows),
        law_shift=ls_summary.to_dict(),
        formalizer_sample=formalizer_sample,
        tier2_rows=tuple(tier2_rows),
        double_law_shift=double_law_shift,
        active_verify_rows=tuple(active_verify_rows),
        factored_comparison=tuple(factored_comparison),
        tier3_rows=tuple(tier3_rows),
        multigen_replay=multigen_replay_dict,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prometheus-benchmark")
    p.add_argument("--quick", action="store_true", help="Run a compact fast scorecard (2 eval worlds)")
    p.add_argument("--n-eval", type=int, default=12, help="Number of evaluation worlds per regime")
    p.add_argument("--no-lean", action="store_true", help="Skip live Lean 4 verification on formalizer sample")
    p.add_argument("--tier2", action="store_true", help="Include Tier-2 large-carrier, bursty-noise & double-shift stress suite")
    p.add_argument("--tier3", action="store_true", help="Include Tier-3 14-law Lab v1 & Exact vs Factored inference benchmark")
    p.add_argument("--replay", action="store_true", help="Include deterministic multi-gen LLM mutation replay benchmark")
    p.add_argument("--replay-v2", action="store_true", help="Include v0.9.0 Proof-Carrying Replay v2 (certificates + 1-shot Ashby code repair)")
    p.add_argument("--hegemon", action="store_true", help="Run standalone Hegemon Stage-1 + Stage-2 governed self-improvement & 7-variant transfer benchmark")
    p.add_argument("--arc", action="store_true", help="Run standalone ARC-AGI MDL + Hofstadter transfer vs. autoregressive benchmark")
    p.add_argument("--hegemon-gauntlet", action="store_true", help="Run full 6-track Hegemon long-horizon, scenario, 4-civ & governed gauntlet")
    p.add_argument("--arc-official", action="store_true", help="Run official ARC-AGI JSON directory evaluation (pass@1, pass@2, Wake-Sleep transfer)")
    p.add_argument(
        "--arc-train-dir",
        default=os.environ.get("PROMETHEUS_ARC_TRAIN_DIR", "data/arc/training"),
        help="Official ARC training JSON directory (or set PROMETHEUS_ARC_TRAIN_DIR)",
    )
    p.add_argument(
        "--arc-eval-dir",
        default=os.environ.get("PROMETHEUS_ARC_EVAL_DIR", "data/arc/evaluation"),
        help="Official ARC evaluation JSON directory (or set PROMETHEUS_ARC_EVAL_DIR)",
    )
    p.add_argument("--translation", action="store_true", help="Run standalone Structural Translation & 1911-register benchmark")
    p.add_argument("--knowledge", action="store_true", help="Run standalone Mundaneum 1914 vs. 2027 clean-corpus & paradigm-shift benchmark")
    p.add_argument("--vs-transformer", action="store_true", help="Run unified Prometheus (5 pillars + Beer VSM) vs. Autoregressive multi-domain scorecard")
    p.add_argument("--active-verify", action="store_true", help="Include noise-hardened Active Verification ablation")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes for regime evaluations (default: 1)")
    p.add_argument("--out-json", default=None, help="Optional JSON scorecard output path")
    p.add_argument("--out-md", default=None, help="Optional Markdown scorecard output path")
    args = p.parse_args(argv)

    if args.hegemon:
        return _run_hegemon_benchmark_cli(args)
    if args.hegemon_gauntlet:
        from ..hegemon_adapter import format_hegemon_gauntlet_markdown, run_hegemon_long_horizon_gauntlet

        rep = run_hegemon_long_horizon_gauntlet(
            checkpoint_path=args.out_json,
            report_md_path=args.out_md,
            fast_mode=bool(args.quick),
        )
        print(format_hegemon_gauntlet_markdown(rep))
        return 0
    if args.arc_official:
        from ..arc_adapter import ArcCognitiveSolver, run_official_arc_benchmark

        rep = run_official_arc_benchmark(
            train_dir=args.arc_train_dir,
            eval_dir=args.arc_eval_dir,
            solver_factory=lambda mem: ArcCognitiveSolver(memory=mem, max_compose_depth=3, beam_width=10),
            train_limit=20 if args.quick else None,
            eval_limit=20 if args.quick else None,
            include_eval=True,
            checkpoint_path=args.out_json,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    if args.vs_transformer:
        from .vs_transformer import render_vs_transformer_markdown, run_vs_transformer_scorecard

        sc = run_vs_transformer_scorecard(
            include_hegemon=True,
            include_translation=True,
            out_path=args.out_json,
        )
        md = render_vs_transformer_markdown(sc)
        if args.out_md:
            out_m = Path(args.out_md)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            out_m.write_text(md, encoding="utf-8")
        print(md)
        return 0
    if args.arc:
        from ..arc_adapter import run_arc_benchmark

        rep = run_arc_benchmark()
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    if args.translation:
        from ..translation_adapter import run_translation_benchmark

        rep = run_translation_benchmark()
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    if args.knowledge:
        from ..knowledge import run_mundaneum_benchmark

        rep = run_mundaneum_benchmark()
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0

    n_eval = 2 if args.quick else max(2, args.n_eval)
    n_train = 3 if args.quick else 12
    ls_seeds = (0, 1) if args.quick else (0, 1, 2, 3)
    std_budget = 60.0 if args.quick else 500.0
    tight_b = 20.0 if args.quick else 25.0
    t2_seeds = (600,) if args.quick else None
    t3_seeds = (0, 1) if args.quick else None

    card = run_offline_scorecard(
        train_seeds=tuple(range(n_train)),
        eval_seeds=tuple(range(100, 100 + n_eval)),
        law_shift_seeds=ls_seeds,
        standard_budget=std_budget,
        tight_budget=tight_b,
        include_formalizer=True,
        verify_lean=not args.no_lean,
        include_tier2=args.tier2,
        include_active_verify=args.active_verify,
        include_tier3=args.tier3,
        include_replay=args.replay,
        include_proof_carrying_replay=args.replay_v2,
        tier2_seeds=t2_seeds,
        tier3_seeds=t3_seeds,
        workers=args.workers,
    )
    md = card.to_markdown()
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(card.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 0


def _run_hegemon_benchmark_cli(args: argparse.Namespace) -> int:
    """Run Stage-1 governed self-improvement + Stage-2 7-variant transfer benchmark on Hegemon."""
    import tempfile

    from ..governor.keys import generate_private_key, public_key_hex
    from ..governor.policy import Policy
    from ..governor.service import Governor
    from ..governor.verify import verify_run_integrity
    from ..hegemon_adapter import (
        HegemonMultiGenConfig,
        HegemonMultiGenRunner,
        HegemonParams,
        LoadedHegemonHarness,
        build_hegemon_baseline_bundle,
        load_hegemon_harness,
        run_hegemon_shift_benchmark,
    )
    from ..runtime.gate import Gate

    max_turns = 8 if args.quick else 15
    n_gens = 1 if args.quick else 2
    audit_seeds = [1000, 1001] if args.quick else [1000, 1001, 1002]
    all_variants = (
        ("earth_park", "climate_breakdown", "circumnavigation")
        if args.quick
        else (
            "circumnavigation",
            "climate_breakdown",
            "earth_park",
            "new_units",
            "nuclear_armageddon",
            "singularity",
            "tech_tree",
        )
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        home, ex, inst = root / "home", root / "exchange", root / "installed"
        home.mkdir(); ex.mkdir()
        key = generate_private_key()
        pub_hex = public_key_hex(key)
        (home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")

        audit_cfg = {
            "ruleset": "micro",
            "opponent": "builder",
            "max_turns": max_turns,
            "fixed": True,
            "forbid_bugs": True,
            "authoritative": True,
            "score_metric": "composite",
        }
        pol = Policy(
            run_id="hegemon-bench",
            audit_seeds=audit_seeds,
            model_pins={},
            max_generations=5,
            require_ready_marker=True,
            require_formal_certificates=True,
            audit_backend="hegemon_replay",
            audit_config=audit_cfg,
        )
        pol.save(home / "policy.json")
        gov = Governor(home, ex, key)

        base_har = LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False))
        base_bundle = build_hegemon_baseline_bundle(
            root / "baseline",
            run_id=pol.run_id,
            model_pins={},
            audit_seeds=audit_seeds,
            audit_config=audit_cfg,
            harness=base_har,
        )
        init_st = gov.init_run(root / "baseline")
        gov.heartbeat()
        gate = Gate(
            governor_public_key_hex=pub_hex,
            run_id=pol.run_id,
            exchange=ex,
            install_root=inst,
            baseline_hash=base_bundle.variant_hash,
        )
        mg_cfg = HegemonMultiGenConfig(
            run_id=pol.run_id,
            model_pins={},
            target_generations=n_gens,
            audit_seeds=audit_seeds,
            audit_config=audit_cfg,
            dev_seed_start=200,
            dev_window_size=2,
            dev_rulesets=("micro",),
            dev_opponent="builder",
            dev_max_turns=max_turns,
            enable_code_mutations=True,
        )
        mg_summary = HegemonMultiGenRunner(config=mg_cfg, exchange=ex, gate=gate, governor=gov).run()
        integrity = verify_run_integrity(ex, governor_home=home, require_public_key=True)

        # Stage-2 cross-variant shift benchmark using the best installed harness
        cur_link = inst / "current"
        final_har = load_hegemon_harness(cur_link.resolve()) if cur_link.exists() else base_har
        shift = run_hegemon_shift_benchmark(
            seeds=(10, 11) if args.quick else (10, 11, 12),
            source_ruleset="micro",
            target_variants=all_variants,
            source_opponent="builder",
            shifted_opponent="conqueror",
            max_turns=max_turns,
            harness=final_har,
        )

    payload = {
        "baseline_audit_score": round(init_st.audit_score, 4),
        "final_audit_score": round(gov.state.audit_score if gov.state else init_st.audit_score, 4),
        "multigen": mg_summary,
        "integrity_verified": integrity.ok,
        "integrity_checks": [c.to_dict() for c in integrity.checks],
        "shift_benchmark": shift,
    }

    lines = [
        "# Prometheus v1 × Hegemon Integration Benchmark",
        "",
        "## 1. Stage-1 Governed Self-Improvement (`hegemon_replay` Backend)",
        f"- **Baseline Audit Score (Gen 0):** `{payload['baseline_audit_score']:.4f}`",
        f"- **Final Audit Score (Gen {mg_summary['end_generation']}):** `{payload['final_audit_score']:.4f}`",
        f"- **Approvals / Vetoes:** `{mg_summary['approvals']} / {mg_summary['vetoes']}`",
        f"- **Cryptographic Replay Integrity (`verify_run_integrity`):** **{'VERIFIED' if integrity.ok else 'FAILED'}**",
        "",
        "| Round | Variant | Candidate | Dev Score | Decision | Installed |",
        "| ---: | --- | --- | ---: | --- | --- |",
    ]
    for r in mg_summary["records"]:
        lines.append(
            f"| {r['round_idx']} | `{r['variant_name']}` | `{r['candidate_label']}` | "
            f"{r['dev_score']:.4f} | `{r['decision']}` | `{r['installed']}` |"
        )
    lines.extend([
        "",
        "## 2. Stage-2 Cross-Variant & Opponent-Shift Benchmark (Cognitive Core)",
        f"- **Source (`{shift['source_ruleset']}` vs `{shift['source_opponent']}`):** mean score `{shift['mean_source_score']}`",
        f"- **Shifted Variants (vs `{shift['shifted_opponent']}`):** mean score `{shift['mean_target_score']}`, "
        f"MDL motifs learned `{shift['motifs_learned']}` (spawns={shift['total_spawns']}, merges={shift['total_merges']})",
        "",
        "| Variant | Seed | Score | Opponent Score | Inferred Regime | Inferred Opponent | Confidence | Sandbox Errs |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ])
    for ep in shift["target_episodes"]:
        lines.append(
            f"| `{ep['ruleset']}` | {ep['seed']} | {ep['score']} | {ep['opponent_max_score']} | "
            f"`{ep['map_regime']}` | `{ep['map_opponent']}` | {ep['mean_confidence']:.3f} | {ep['sandbox_errors']} |"
        )
    md = "\n".join(lines) + "\n"

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
