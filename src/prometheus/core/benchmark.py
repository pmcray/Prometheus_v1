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
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from ..lab.laws import LAW_NAMES
from ..lab.world import HiddenLawWorld
from .agent import CognitiveAgent
from .blanket import DEFAULT_ESSENTIAL_BOUNDS
from .formalizer import Formalizer
from .harness_loader import LoadedHarness, MeshConfig
from .inference import EFEParams
from .law_shift import run_law_shift_benchmark
from .memory import AssemblyMemory
from .strategies import (
    EVALUATOR_BALANCED_EFFICIENCY,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "train_seeds": list(self.train_seeds),
            "eval_seeds": list(self.eval_seeds),
            "rows": [r.to_dict() for r in self.rows],
            "law_shift": self.law_shift,
            "formalizer_sample": self.formalizer_sample,
        }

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
        w = HiddenLawWorld(seed=s, noise=noise, budget=budget)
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


def run_offline_scorecard(
    *,
    train_seeds: Sequence[int] = tuple(range(0, 12)),
    eval_seeds: Sequence[int] = tuple(range(100, 112)),
    law_shift_seeds: Sequence[int] = (0, 1, 2, 3),
    standard_budget: float = 500.0,
    tight_budget: float = 25.0,
    include_formalizer: bool = True,
    verify_lean: bool = True,
) -> BenchmarkScorecard:
    """Execute the offline multi-phase benchmark scorecard and return structured results."""
    t_gen = time.time()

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

    rows: list[RegimeRow] = []

    regimes = [
        ("standard_noise_0.05", 0.05, standard_budget),
        ("high_noise_0.15", 0.15, standard_budget),
        (f"tight_budget_{int(tight_budget)}", 0.05, tight_budget),
    ]

    for regime_name, noise, budget in regimes:
        rows.append(_eval_regime(
            system="gen0_static",
            regime=regime_name,
            harness=base_harness,
            memory=empty_memory,
            use_transfer=False,
            seeds=eval_seeds,
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))
        rows.append(_eval_regime(
            system="phase1_cognitive",
            regime=regime_name,
            harness=base_harness,
            memory=trained_memory,
            use_transfer=False,
            seeds=eval_seeds,
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))
        rows.append(_eval_regime(
            system="phase2_transfer",
            regime=regime_name,
            harness=phase2_harness,
            memory=trained_memory,
            use_transfer=True,
            seeds=eval_seeds,
            noise=noise,
            budget=budget,
            rng_seed=10,
        ))

    # Phase 4 sandboxed Python strategy tool evaluated on tight budget (where cost-efficiency shines)
    tool_eval_seeds = list(eval_seeds)[: min(4, len(eval_seeds))]
    rows.append(_eval_regime(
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

    return BenchmarkScorecard(
        generated_at=round(t_gen, 3),
        train_seeds=tuple(train_seeds),
        eval_seeds=tuple(eval_seeds),
        rows=tuple(rows),
        law_shift=ls_summary.to_dict(),
        formalizer_sample=formalizer_sample,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prometheus-benchmark")
    p.add_argument("--quick", action="store_true", help="Run a compact fast scorecard (3 eval worlds)")
    p.add_argument("--n-eval", type=int, default=12, help="Number of evaluation worlds per regime")
    p.add_argument("--no-lean", action="store_true", help="Skip live Lean 4 verification on formalizer sample")
    p.add_argument("--out-json", default=None, help="Optional JSON scorecard output path")
    p.add_argument("--out-md", default=None, help="Optional Markdown scorecard output path")
    args = p.parse_args(argv)

    n_eval = 2 if args.quick else max(2, args.n_eval)
    n_train = 3 if args.quick else 12
    ls_seeds = (0, 1) if args.quick else (0, 1, 2, 3)
    std_budget = 60.0 if args.quick else 500.0
    tight_b = 20.0 if args.quick else 25.0

    card = run_offline_scorecard(
        train_seeds=tuple(range(n_train)),
        eval_seeds=tuple(range(100, 100 + n_eval)),
        law_shift_seeds=ls_seeds,
        standard_budget=std_budget,
        tight_budget=tight_b,
        include_formalizer=True,
        verify_lean=not args.no_lean,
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


if __name__ == "__main__":
    raise SystemExit(main())
