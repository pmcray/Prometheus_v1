#!/usr/bin/env python3
"""G0 Honest Baseline & Principle Ablation Runner.

Produces:
  1. ``benchmarks/g0_hegemon_elo_corrected.{json,md}`` — I-1-corrected Micro &
     Classic Elo standings with 95% bootstrap intervals (400 resamples) plus
     live post-fix verification of ``RawEnv.winners()``.
  2. ``benchmarks/g0_ablation_report.{json,md}`` — controlled principle
     ablations (Friston epistemic EIG, Good MDL memory, Hofstadter transfer,
     Beer VSM, and Hegemon hand-written Civ rules) with 95% bootstrap CIs and
     paired difference p-values.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from prometheus.arc_adapter.benchmark import _grade_pass_at_2, _grade_predictions
from prometheus.arc_adapter.blanket import load_arc_directory
from prometheus.arc_adapter.memory import ArcAnalogyMemory
from prometheus.arc_adapter.solver import ArcCognitiveSolver
from prometheus.core.ablations import AblationConfig
from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import RestrictedWorld
from prometheus.core.factored_inference import FactoredBayesianBackend
from prometheus.core.inference import ExactBayesianBackend
from prometheus.core.law_shift import run_law_shift_benchmark
from prometheus.core.memory import AssemblyMemory
from prometheus.core.stats import (
    bootstrap_ci,
    bootstrap_elo_ci,
    paired_bootstrap_diff,
    rescore_game_record,
)
from prometheus.core.transfer import StructuralAnalogyTransfer
from prometheus.hegemon_adapter import (
    HEGEMON_TOOL_TEMPLATES,
    HegemonCognitiveAgent,
    HegemonParams,
    LoadedHegemonHarness,
    StrategicAssemblyMemory,
    hegemon_composite_score,
    run_hegemon_episode,
)
from prometheus.lab.tier3_worlds import TIER3_LAW_NAMES, Tier3World
from prometheus.lab.world import HiddenLawWorld


def _git_sha(path: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def run_corrected_elo_analysis() -> dict[str, Any]:
    """Re-score v0.12 Micro & Classic tournaments with I-1 fix and 400-resample 95% CIs."""
    import hegemon

    # Live verification of I-1 fix on the exact conquest seed from the audit
    raw = hegemon.RawEnv(hegemon.rules_path("micro"), ["builder", "expander"], seed=100000, max_turns=150)
    while not raw.done() and raw.agent() is not None:
        pass
    live_winners = raw.winners()
    i1_live_ok = isinstance(live_winners, list) and live_winners == [0]

    out: dict[str, Any] = {
        "protocol_version": "g0-elo-protocol-v1",
        "prometheus_commit": _git_sha(REPO),
        "hegemon_commit": _git_sha(REPO.parent / "hegemon"),
        "i1_live_verification": {
            "seed": 100000,
            "match": "builder vs expander (micro)",
            "turn": int(raw.turn),
            "winners_type": type(live_winners).__name__,
            "winners_value": live_winners,
            "equals_list_0": bool(live_winners == [0]),
            "passed": bool(i1_live_ok),
        },
        "ladders": {},
    }

    for label, fname in (
        ("micro_150t", "v0.12_hegemon_elo_micro.json"),
        ("classic_fixed_120t_opening", "v0.12_hegemon_elo_classic_fixed.json"),
    ):
        src = REPO / "benchmarks" / fname
        data = json.loads(src.read_text(encoding="utf-8"))
        names = [row["agent"] for row in data["standings"]]
        anchors = data.get("anchors") or {}
        raw_games = data["games"]
        corrected_games = [rescore_game_record(g) for g in raw_games]
        n_misscored = sum(
            1
            for old, new in zip(raw_games, corrected_games, strict=False)
            if abs(float(old["outcome_for_0"]) - float(new["outcome_for_0"])) > 1e-9
        )

        # Compute per-agent wins/games after correction
        wins_map = {n: 0.0 for n in names}
        games_map = {n: 0 for n in names}
        for g in corrected_games:
            s0, s1 = g["seat0"], g["seat1"]
            o0 = float(g["outcome_for_0"])
            wins_map[s0] += o0
            wins_map[s1] += 1.0 - o0
            games_map[s0] += 1
            games_map[s1] += 1

        elo_cis = bootstrap_elo_ci(names, corrected_games, anchors=anchors, n_resamples=400, seed=42)
        pub_elos = {row["agent"]: float(row["elo"]) for row in data["standings"]}

        standings = []
        for n in sorted(names, key=lambda k: -elo_cis[k]["elo"]):
            g_cnt = max(1, games_map[n])
            standings.append(
                {
                    "agent": n,
                    "published_elo_pre_i1": pub_elos[n],
                    "corrected_elo": elo_cis[n]["elo"],
                    "ci_95_lo": elo_cis[n]["ci_lo"],
                    "ci_95_hi": elo_cis[n]["ci_hi"],
                    "elo_delta_from_i1": round(elo_cis[n]["elo"] - pub_elos[n], 1),
                    "wins": round(wins_map[n], 1),
                    "games": games_map[n],
                    "win_rate": round(wins_map[n] / g_cnt, 4),
                }
            )

        rs_name = str(data.get("ruleset", "micro")).split("/")[-1]
        try:
            rs_env = hegemon.RawEnv(hegemon.rules_path(rs_name), ["builder", "expander"], seed=0, max_turns=1)
            rs_hash = str(rs_env.ruleset_hash())
        except Exception:
            rs_hash = "unknown"

        out["ladders"][label] = {
            "source_file": f"benchmarks/{fname}",
            "ruleset": data["ruleset"],
            "ruleset_hash": rs_hash,
            "max_turns": data["max_turns"],
            "n_seeds": len(data["seeds"]),
            "seeds": data["seeds"],
            "games_per_pairing": 2 * len(data["seeds"]),
            "total_games": len(corrected_games),
            "games_misscored_pre_i1": n_misscored,
            "diagnostic_only": len(data["seeds"]) < 100,
            "anchors": anchors,
            "standings": standings,
        }
    return out


def run_hidden_law_ablations() -> dict[str, Any]:
    """Ablate Friston epistemic probing, Good MDL memory, and Hofstadter transfer on Hidden-Law."""
    warm_seeds = list(range(200, 212))
    eval_seeds_t1 = list(range(300, 320))  # 20 held-out worlds, tight budget B=20
    eval_seeds_t3 = list(range(500, 512))  # 12 held-out Tier-3 14-law worlds, B=60

    arms = [
        ("full", AblationConfig()),
        ("no_epistemic", AblationConfig(use_epistemic=False)),
        ("no_memory", AblationConfig(use_memory=False)),
        ("no_transfer", AblationConfig(use_transfer=False)),
    ]

    t1_results: dict[str, list[float]] = {}
    t1_budgets: dict[str, list[float]] = {}
    for name, abl in arms:
        mem = AssemblyMemory()
        if abl.use_memory:
            warm = CognitiveAgent(
                backend=ExactBayesianBackend(),
                memory=mem,
                transfer=StructuralAnalogyTransfer() if abl.use_transfer else None,
                ablation=abl,
                rng_seed=0,
            )
            for s in warm_seeds:
                warm.run_episode(RestrictedWorld(HiddenLawWorld(s, budget=35)), learn=True)
        agent = CognitiveAgent(
            backend=ExactBayesianBackend(),
            memory=mem,
            transfer=StructuralAnalogyTransfer(),
            ablation=abl,
            rng_seed=7,
        )
        accs, buds = [], []
        for s in eval_seeds_t1:
            w = HiddenLawWorld(s, budget=20)
            truth = w.ground_truth()
            ep = agent.run_episode(RestrictedWorld(w), learn=False)
            acc = sum(1 for k, v in truth.items() if ep.claims.get(k) == v) / len(truth)
            accs.append(acc)
            buds.append(ep.budget_spent)
        t1_results[name] = accs
        t1_budgets[name] = buds

    # Tier-3 14-law FactoredBayesianBackend ablation (no closed 120-profile enumeration!)
    t3_results: dict[str, list[float]] = {}
    for name, abl in [
        ("full", AblationConfig()),
        ("no_epistemic", AblationConfig(use_epistemic=False)),
        ("no_memory", AblationConfig(use_memory=False)),
    ]:
        mem3 = AssemblyMemory(law_names=TIER3_LAW_NAMES)
        if abl.use_memory:
            warm3 = CognitiveAgent(
                backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
                memory=mem3,
                ablation=abl,
                rng_seed=0,
            )
            for s in range(450, 458):
                warm3.run_episode(RestrictedWorld(Tier3World(s, budget=60)), learn=True)
        agent3 = CognitiveAgent(
            backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
            memory=mem3,
            ablation=abl,
            rng_seed=7,
        )
        accs3 = []
        for s in eval_seeds_t3:
            w = Tier3World(s, budget=60)
            truth = w.ground_truth()
            ep = agent3.run_episode(RestrictedWorld(w), learn=False)
            acc = sum(1 for k, v in truth.items() if ep.claims.get(k) == v) / len(truth)
            accs3.append(acc)
        t3_results[name] = accs3

    def _summarize(res_map: dict[str, list[float]], budget_map: dict[str, list[float]] | None = None) -> list[dict[str, Any]]:
        full_scores = res_map["full"]
        rows = []
        for arm_name, vals in res_map.items():
            ci = bootstrap_ci(vals, n_resamples=1000, seed=101)
            row: dict[str, Any] = {
                "arm": arm_name,
                "n_worlds": len(vals),
                "mean_accuracy": round(ci.mean, 4),
                "ci_95": [round(ci.ci_lo, 4), round(ci.ci_hi, 4)],
            }
            if budget_map is not None:
                row["mean_budget_spent"] = round(sum(budget_map[arm_name]) / len(vals), 2)
            if arm_name != "full":
                diff = paired_bootstrap_diff(vals, full_scores, n_resamples=1000, seed=102)
                row["delta_vs_full"] = round(diff.diff_mean, 4)
                row["delta_ci_95"] = [round(diff.ci_lo, 4), round(diff.ci_hi, 4)]
                row["p_value"] = diff.p_value
                row["significant"] = diff.significant
            rows.append(row)
        return rows

    return {
        "tier1_budget20_20worlds": _summarize(t1_results, t1_budgets),
        "tier3_14laws_budget60_12worlds": _summarize(t3_results),
    }


def run_hegemon_ablations() -> dict[str, Any]:
    """Ablate each principle AND hand-written Civ rules (I-9) on Hegemon Micro + unseen variants."""
    harness = LoadedHegemonHarness(
        hegemon_params=HegemonParams(
            use_mcts=True,
            simulations=16,
            determinisations=2,
            rollout_turns=3,
            use_tool_hook=True,
            transfer_enabled=True,
        ),
        tool_source=HEGEMON_TOOL_TEMPLATES["balanced_tactician"],
    )
    # Warm up memory on strictly disjoint Micro seeds (10..13)
    warm_mem = StrategicAssemblyMemory(harness.memory_params)
    warm_agent = HegemonCognitiveAgent(harness=harness, memory=warm_mem, rng_seed=0)
    for s in (10, 11, 12, 13):
        run_hegemon_episode(warm_agent, seed=s, ruleset="micro", opponent="builder", max_turns=40, learn=True)

    arms = [
        ("full", AblationConfig()),
        ("no_hand_rules", AblationConfig(use_hand_rules=False)),
        ("no_epistemic", AblationConfig(use_epistemic=False)),
        ("no_vsm", AblationConfig(use_vsm=False)),
        ("no_memory", AblationConfig(use_memory=False)),
        ("no_transfer", AblationConfig(use_transfer=False)),
        ("no_mcts", AblationConfig(use_mcts=False)),
    ]

    # Paired evaluation suite across Micro + 4 unseen Phase-8 variants (8 episodes per arm, learn=False)
    eval_suite = [
        ("micro", "builder", 500),
        ("micro", "conqueror", 501),
        ("earth_park", "builder", 502),
        ("climate_breakdown", "builder", 503),
        ("singularity", "builder", 504),
        ("nuclear_armageddon", "conqueror", 505),
        ("tech_tree", "builder", 506),
        ("new_units", "conqueror", 507),
    ]

    arm_scores: dict[str, list[float]] = {}
    arm_wall: dict[str, float] = {}
    for arm_name, abl in arms:
        agent = HegemonCognitiveAgent(
            harness=harness,
            memory=warm_mem if abl.use_memory else StrategicAssemblyMemory(harness.memory_params),
            rng_seed=0,
            ablation=abl,
        )
        t0 = time.perf_counter()
        scores = []
        for rs, opp, seed in eval_suite:
            ep = run_hegemon_episode(
                agent,
                seed=seed,
                ruleset=rs,
                opponent=opp,
                max_turns=45,
                record_actions=False,
                learn=False,
            )
            scores.append(
                hegemon_composite_score(
                    won=ep.won,
                    leading=ep.leading,
                    alive=ep.alive,
                    score=ep.score,
                    opponent_max_score=ep.opponent_max_score,
                )
            )
        arm_wall[arm_name] = round(time.perf_counter() - t0, 2)
        arm_scores[arm_name] = scores

    full_sc = arm_scores["full"]
    rows = []
    for arm_name, vals in arm_scores.items():
        ci = bootstrap_ci(vals, n_resamples=1000, seed=201)
        row: dict[str, Any] = {
            "arm": arm_name,
            "n_episodes": len(vals),
            "mean_composite": round(ci.mean, 4),
            "ci_95": [round(ci.ci_lo, 4), round(ci.ci_hi, 4)],
            "wall_s": arm_wall[arm_name],
        }
        if arm_name != "full":
            diff = paired_bootstrap_diff(vals, full_sc, n_resamples=1000, seed=202)
            row["delta_vs_full"] = round(diff.diff_mean, 4)
            row["delta_ci_95"] = [round(diff.ci_lo, 4), round(diff.ci_hi, 4)]
            row["p_value"] = diff.p_value
            row["significant"] = diff.significant
        rows.append(row)
    return {
        "eval_suite": [{"ruleset": r, "opponent": o, "seed": s} for r, o, s in eval_suite],
        "max_turns": 45,
        "eval_learn_frozen": True,
        "rows": rows,
    }


def run_ashby_law_shift_ablations() -> dict[str, Any]:
    """Ablate Ashby ultrastability (forgetting_adapt vs static Gen-0) on 12 held-out law-shift worlds."""
    seeds = list(range(600, 612))
    t0 = time.perf_counter()
    summary = run_law_shift_benchmark(seeds, shift_seed=777, noise=0.05, budget=120.0, rng_seed=0)
    wall = round(time.perf_counter() - t0, 2)
    static_post = [float(r.post_accuracy) for r in summary.static_results]
    adapted_post = [float(r.post_accuracy) for r in summary.adapted_results]
    ci_full = bootstrap_ci(adapted_post, n_resamples=1000, seed=301)
    ci_stat = bootstrap_ci(static_post, n_resamples=1000, seed=302)
    diff = paired_bootstrap_diff(static_post, adapted_post, n_resamples=1000, seed=303)
    return {
        "n_worlds": len(seeds),
        "seeds": seeds,
        "shift_seed": 777,
        "noise": 0.05,
        "budget": 120.0,
        "wall_s": wall,
        "rows": [
            {
                "arm": "full_ashby_forgetting_adapt",
                "mean_post_accuracy": round(ci_full.mean, 4),
                "ci_95": [round(ci_full.ci_lo, 4), round(ci_full.ci_hi, 4)],
            },
            {
                "arm": "no_ashby_static_gen0",
                "mean_post_accuracy": round(ci_stat.mean, 4),
                "ci_95": [round(ci_stat.ci_lo, 4), round(ci_stat.ci_hi, 4)],
                "delta_vs_full": round(diff.diff_mean, 4),
                "delta_ci_95": [round(diff.ci_lo, 4), round(diff.ci_hi, 4)],
                "p_value": diff.p_value,
                "significant": diff.significant,
            },
        ],
    }


def _resolve_arc_data_dir() -> Path | None:
    env = os.environ.get("PROMETHEUS_ARC_DATA_DIR")
    candidates = [Path(env)] if env else []
    candidates.extend([REPO.parent / "Prometheus_v0_PoC" / "data" / "arc", REPO / "data" / "arc"])
    for cand in candidates:
        if (cand / "training").is_dir():
            return cand
    return None


def run_arc_sealed_dev_ablations(*, max_train: int | None = None, max_val: int | None = None) -> dict[str, Any]:
    """Ablate Good/Hofstadter Wake-Sleep memory & macros on the sealed ARC-AGI-1 dev_val split (learn=False)."""
    manifest_path = REPO / "benchmarks" / "arc_agi1_sealed_dev_manifest.json"
    arc_dir = _resolve_arc_data_dir()
    if arc_dir is None or not manifest_path.is_file():
        return {
            "skipped": True,
            "reason": "ARC-AGI-1 training directory or sealed manifest not available (set PROMETHEUS_ARC_DATA_DIR)",
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_train_ids = set(manifest["splits"]["dev_train"]["task_ids"])
    dev_val_ids = set(manifest["splits"]["dev_val"]["task_ids"])

    all_train = {t.task_id: t for t in load_arc_directory(arc_dir / "training")}
    dev_train_tasks = [all_train[tid] for tid in sorted(dev_train_ids) if tid in all_train]
    dev_val_tasks = [all_train[tid] for tid in sorted(dev_val_ids) if tid in all_train]
    if max_train is not None:
        dev_train_tasks = dev_train_tasks[:max_train]
    if max_val is not None:
        dev_val_tasks = dev_val_tasks[:max_val]

    t0 = time.perf_counter()
    mem = ArcAnalogyMemory()
    trainer = ArcCognitiveSolver(memory=mem, client=None)
    for t in dev_train_tasks:
        trainer.solve(t.to_blanket(), learn=True)
    sleep_stats = mem.sleep_compress()
    train_wall = round(time.perf_counter() - t0, 2)

    cold_solver = ArcCognitiveSolver(memory=ArcAnalogyMemory(), client=None)
    warm_solver = ArcCognitiveSolver(memory=mem, client=None)

    cold_p1, warm_p1 = [], []
    cold_p2, warm_p2 = [], []
    cold_cands, warm_cands = [], []
    t1 = time.perf_counter()
    for t in dev_val_tasks:
        b = t.to_blanket()
        c_res = cold_solver.solve(b, learn=False)
        w_res = warm_solver.solve(b, learn=False)
        c_ok1, _ = _grade_predictions(t, c_res.predictions)
        w_ok1, _ = _grade_predictions(t, w_res.predictions)
        cold_p1.append(1.0 if c_ok1 else 0.0)
        warm_p1.append(1.0 if w_ok1 else 0.0)
        cold_p2.append(1.0 if _grade_pass_at_2(t, c_res) else 0.0)
        warm_p2.append(1.0 if _grade_pass_at_2(t, w_res) else 0.0)
        cold_cands.append(float(c_res.candidates_evaluated))
        warm_cands.append(float(w_res.candidates_evaluated))
    eval_wall = round(time.perf_counter() - t1, 2)

    ci_w1 = bootstrap_ci(warm_p1, n_resamples=1000, seed=401)
    ci_c1 = bootstrap_ci(cold_p1, n_resamples=1000, seed=402)
    diff1 = paired_bootstrap_diff(cold_p1, warm_p1, n_resamples=1000, seed=403)
    ci_w2 = bootstrap_ci(warm_p2, n_resamples=1000, seed=404)
    ci_c2 = bootstrap_ci(cold_p2, n_resamples=1000, seed=405)
    diff2 = paired_bootstrap_diff(cold_p2, warm_p2, n_resamples=1000, seed=406)

    return {
        "skipped": False,
        "manifest": "benchmarks/arc_agi1_sealed_dev_manifest.json",
        "n_dev_train": len(dev_train_tasks),
        "n_dev_val": len(dev_val_tasks),
        "eval_learn_frozen": True,
        "sleep_compression": sleep_stats,
        "train_wall_s": train_wall,
        "eval_wall_s": eval_wall,
        "rows": [
            {
                "arm": "full_wake_sleep_macros",
                "pass1_rate": round(ci_w1.mean, 4),
                "pass1_ci_95": [round(ci_w1.ci_lo, 4), round(ci_w1.ci_hi, 4)],
                "pass2_rate": round(ci_w2.mean, 4),
                "pass2_ci_95": [round(ci_w2.ci_lo, 4), round(ci_w2.ci_hi, 4)],
                "mean_candidates": round(sum(warm_cands) / max(1, len(warm_cands)), 1),
            },
            {
                "arm": "no_memory_cold",
                "pass1_rate": round(ci_c1.mean, 4),
                "pass1_ci_95": [round(ci_c1.ci_lo, 4), round(ci_c1.ci_hi, 4)],
                "pass2_rate": round(ci_c2.mean, 4),
                "pass2_ci_95": [round(ci_c2.ci_lo, 4), round(ci_c2.ci_hi, 4)],
                "mean_candidates": round(sum(cold_cands) / max(1, len(cold_cands)), 1),
                "delta_pass1_vs_full": round(diff1.diff_mean, 4),
                "delta_pass1_ci_95": [round(diff1.ci_lo, 4), round(diff1.ci_hi, 4)],
                "p_value_pass1": diff1.p_value,
                "significant_pass1": diff1.significant,
                "delta_pass2_vs_full": round(diff2.diff_mean, 4),
                "delta_pass2_ci_95": [round(diff2.ci_lo, 4), round(diff2.ci_hi, 4)],
                "p_value_pass2": diff2.p_value,
                "significant_pass2": diff2.significant,
            },
        ],
    }


def format_elo_md(rep: dict[str, Any]) -> str:
    v = rep["i1_live_verification"]
    lines = [
        "# G0 Corrected Hegemon Elo Report (Post I-1 Fix + 95% Bootstrap CIs)",
        "",
        f"- **Protocol:** `{rep['protocol_version']}` (`docs/elo_protocol.md`)",
        f"- **Commits:** Prometheus `{rep['prometheus_commit']}`, Hegemon `{rep['hegemon_commit']}`",
        f"- **Live I-1 Verification:** `{v['match']}` seed `{v['seed']}` ended turn `{v['turn']}` with "
        f"`winners() = {v['winners_value']}` (`type={v['winners_type']}`, `winners == [0]` is `{v['equals_list_0']}`)",
        "",
    ]
    for label, lad in rep["ladders"].items():
        lines.extend(
            [
                f"## {label} (`{lad['ruleset']}`, hash `{str(lad.get('ruleset_hash', 'unknown'))[:12]}`, `max_turns={lad['max_turns']}`, `{lad['n_seeds']}` seeds × 2 = `{lad['games_per_pairing']}` games/pairing)",
                "",
                f"- **Games misscored pre-I-1:** `{lad['games_misscored_pre_i1']}/{lad['total_games']}`",
                f"- **Diagnostic only (`<200` games/pairing):** `{lad['diagnostic_only']}`",
                "",
                "| Rank | Agent | Corrected Elo | 95% Bootstrap CI | Pre-I-1 Elo | Delta | Wins | Games | Win Rate |",
                "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, row in enumerate(lad["standings"], 1):
            lines.append(
                f"| {rank} | `{row['agent']}` | **{row['corrected_elo']:.1f}** | "
                f"[{row['ci_95_lo']:.1f}, {row['ci_95_hi']:.1f}] | {row['published_elo_pre_i1']:.1f} | "
                f"{row['elo_delta_from_i1']:+.1f} | {row['wins']:.1f} | {row['games']} | {row['win_rate']*100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def format_ablation_md(rep: dict[str, Any]) -> str:
    lines = [
        "# G0 Principle Ablation Report (95% Bootstrap CIs & Paired Tests)",
        "",
        f"- **Commits:** Prometheus `{rep['prometheus_commit']}`, Hegemon `{rep['hegemon_commit']}`",
        "- **Evaluation Protocol:** Frozen memory (`learn=False`) on held-out seeds; paired 1,000-resample bootstrap CIs.",
        "",
        "## 1. Hidden-Law Lab (Tier-1, 20 Held-Out Worlds, Budget=20)",
        "",
        "| Arm | Mean Acc | 95% CI | Mean Budget | Delta vs Full | Delta 95% CI | p-value | Sig? |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | --- |",
    ]
    for r in rep["hidden_law"]["tier1_budget20_20worlds"]:
        d = f"{r['delta_vs_full']:+.4f}" if "delta_vs_full" in r else "baseline"
        dci = f"[{r['delta_ci_95'][0]:+.4f}, {r['delta_ci_95'][1]:+.4f}]" if "delta_ci_95" in r else "-"
        pv = f"{r['p_value']:.4f}" if "p_value" in r else "-"
        sig = str(r.get("significant", "-"))
        lines.append(
            f"| `{r['arm']}` | {r['mean_accuracy']*100:.1f}% | [{r['ci_95'][0]*100:.1f}%, {r['ci_95'][1]*100:.1f}%] | "
            f"{r.get('mean_budget_spent', 0):.1f} | {d} | {dci} | {pv} | {sig} |"
        )

    lines.extend(
        [
            "",
            "## 2. Scaled Hidden-Law (Tier-3, 14 Laws, FactoredBayesianBackend, 12 Held-Out Worlds, Budget=60)",
            "",
            "| Arm | Mean Acc | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? |",
            "| --- | ---: | --- | ---: | --- | ---: | --- |",
        ]
    )
    for r in rep["hidden_law"]["tier3_14laws_budget60_12worlds"]:
        d = f"{r['delta_vs_full']:+.4f}" if "delta_vs_full" in r else "baseline"
        dci = f"[{r['delta_ci_95'][0]:+.4f}, {r['delta_ci_95'][1]:+.4f}]" if "delta_ci_95" in r else "-"
        pv = f"{r['p_value']:.4f}" if "p_value" in r else "-"
        sig = str(r.get("significant", "-"))
        lines.append(
            f"| `{r['arm']}` | {r['mean_accuracy']*100:.1f}% | [{r['ci_95'][0]*100:.1f}%, {r['ci_95'][1]*100:.1f}%] | "
            f"{d} | {dci} | {pv} | {sig} |"
        )

    lines.extend(
        [
            "",
            "## 3. Hegemon Multi-Variant Suite (8 Episodes, Micro + 6 Phase-8 Variants, 45t, `learn=False`)",
            "",
            "| Arm | Mean Composite | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? | Wall (s) |",
            "| --- | ---: | --- | ---: | --- | ---: | --- | ---: |",
        ]
    )
    for r in rep["hegemon"]["rows"]:
        d = f"{r['delta_vs_full']:+.4f}" if "delta_vs_full" in r else "baseline"
        dci = f"[{r['delta_ci_95'][0]:+.4f}, {r['delta_ci_95'][1]:+.4f}]" if "delta_ci_95" in r else "-"
        pv = f"{r['p_value']:.4f}" if "p_value" in r else "-"
        sig = str(r.get("significant", "-"))
        lines.append(
            f"| `{r['arm']}` | {r['mean_composite']:.4f} | [{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}] | "
            f"{d} | {dci} | {pv} | {sig} | {r['wall_s']:.1f} |"
        )

    ashby = rep.get("ashby_law_shift") or {}
    if ashby.get("rows"):
        lines.extend(
            [
                "",
                f"## 4. Ashby Ultrastability — Mid-Run Law-Shift Recovery ({ashby['n_worlds']} Held-Out Worlds, Budget={ashby['budget']:.0f})",
                "",
                "| Arm | Post-Shift Acc | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? |",
                "| --- | ---: | --- | ---: | --- | ---: | --- |",
            ]
        )
        for r in ashby["rows"]:
            d = f"{r['delta_vs_full']:+.4f}" if "delta_vs_full" in r else "baseline"
            dci = f"[{r['delta_ci_95'][0]:+.4f}, {r['delta_ci_95'][1]:+.4f}]" if "delta_ci_95" in r else "-"
            pv = f"{r['p_value']:.4f}" if "p_value" in r else "-"
            sig = str(r.get("significant", "-"))
            lines.append(
                f"| `{r['arm']}` | {r['mean_post_accuracy']*100:.1f}% | [{r['ci_95'][0]*100:.1f}%, {r['ci_95'][1]*100:.1f}%] | "
                f"{d} | {dci} | {pv} | {sig} |"
            )

    arc = rep.get("arc_sealed_dev") or {}
    if arc and not arc.get("skipped") and arc.get("rows"):
        sc = arc.get("sleep_compression") or {}
        lines.extend(
            [
                "",
                f"## 5. ARC-AGI-1 Sealed `dev_val` Memory & Wake-Sleep Macros ({arc['n_dev_train']} `dev_train` → {arc['n_dev_val']} `dev_val`, `learn=False`)",
                "",
                f"- **Sleep Compression:** `{sc.get('learned_macros', 0)}` macros learned, `{sc.get('mdl_bits_saved', 0):.2f}` MDL bits saved (`eval_wall={arc['eval_wall_s']:.1f}s`).",
                "",
                "| Arm | pass@1 | pass@1 95% CI | pass@2 | pass@2 95% CI | Mean Cands | Delta pass@2 vs Full | p-value | Sig? |",
                "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for r in arc["rows"]:
            d = f"{r['delta_pass2_vs_full']:+.4f}" if "delta_pass2_vs_full" in r else "baseline"
            pv = f"{r['p_value_pass2']:.4f}" if "p_value_pass2" in r else "-"
            sig = str(r.get("significant_pass2", "-"))
            lines.append(
                f"| `{r['arm']}` | {r['pass1_rate']*100:.1f}% | [{r['pass1_ci_95'][0]*100:.1f}%, {r['pass1_ci_95'][1]*100:.1f}%] | "
                f"{r['pass2_rate']*100:.1f}% | [{r['pass2_ci_95'][0]*100:.1f}%, {r['pass2_ci_95'][1]*100:.1f}%] | "
                f"{r['mean_candidates']:.1f} | {d} | {pv} | {sig} |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run G0 Honest Baseline & Principle Ablations")
    parser.add_argument("--skip-arc", action="store_true", help="Skip sealed ARC-AGI-1 dev_val ablation")
    parser.add_argument("--arc-max-train", type=int, default=None, help="Optional cap on ARC dev_train tasks")
    parser.add_argument("--arc-max-val", type=int, default=None, help="Optional cap on ARC dev_val tasks")
    args = parser.parse_args(argv)

    elo_rep = run_corrected_elo_analysis()
    (REPO / "benchmarks" / "g0_hegemon_elo_corrected.json").write_text(
        json.dumps(elo_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPO / "benchmarks" / "g0_hegemon_elo_corrected.md").write_text(
        format_elo_md(elo_rep), encoding="utf-8"
    )
    print("Wrote benchmarks/g0_hegemon_elo_corrected.{json,md}")

    hl = run_hidden_law_ablations()
    heg = run_hegemon_ablations()
    ashby = run_ashby_law_shift_ablations()
    arc = (
        {"skipped": True, "reason": "--skip-arc requested"}
        if args.skip_arc
        else run_arc_sealed_dev_ablations(max_train=args.arc_max_train, max_val=args.arc_max_val)
    )
    abl_rep = {
        "protocol_version": "g0-elo-protocol-v1",
        "prometheus_commit": _git_sha(REPO),
        "hegemon_commit": _git_sha(REPO.parent / "hegemon"),
        "hidden_law": hl,
        "hegemon": heg,
        "ashby_law_shift": ashby,
        "arc_sealed_dev": arc,
    }
    (REPO / "benchmarks" / "g0_ablation_report.json").write_text(
        json.dumps(abl_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPO / "benchmarks" / "g0_ablation_report.md").write_text(
        format_ablation_md(abl_rep), encoding="utf-8"
    )
    print("Wrote benchmarks/g0_ablation_report.{json,md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
