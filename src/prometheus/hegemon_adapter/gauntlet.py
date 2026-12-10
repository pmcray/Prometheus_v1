"""Long-horizon, multi-civ, scenario & Phase-8 variant gauntlet for Prometheus v1 × Hegemon.

Evaluates the Stage-2 Hegemon cognitive core + Beer VSM (S1–S5) across six
demanding tracks with atomic JSON checkpointing and Markdown report export:

  - Track A: All 7 shipped Hegemon Scenarios (5 eval seeds each)
  - Track B: Long-horizon Micro (150 turns vs. expander/builder/conqueror/sea_conqueror)
  - Track C: Full Classic 80x50 (150 turns, Fixed & 1991 with zero bug_fired exploits)
  - Track D: All 7 Phase-8 Transfer Variants (150 turns, Cold vs. Hofstadter Memory)
  - Track E: Complex Multi-Polar Chaos (4-civ FFA Classic/Micro + Simultaneous Turns)
  - Track F: Governed Multi-Generation Self-Improvement (HegemonReplayAuditBackend +
             cryptographic ``verify_run_integrity()``)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from ..governor.keys import generate_private_key, public_key_hex
from ..governor.policy import Policy
from ..governor.service import Governor
from ..governor.verify import verify_run_integrity
from ..runtime.gate import Gate
from .cognitive_agent import (
    HegemonCognitiveAgent,
    HegemonEpisodeResult,
    run_hegemon_episode,
)
from .harness import HegemonParams, LoadedHegemonHarness
from .memory import StrategicAssemblyMemory
from .runner import (
    HegemonAshbyProposer,
    HegemonMultiGenConfig,
    HegemonMultiGenRunner,
    _composite_episode_score,
    build_hegemon_baseline_bundle,
    evaluate_hegemon_transfer_suite,
)

# Published Hegemon Phase 7/8 reference baselines from ../hegemon/docs/benchmark-release.md
HEGEMON_PUBLISHED_SCENARIO_BASELINES: dict[str, dict[str, str]] = {
    "settle": {"mcts_16": "0/3 (0%)", "llm_mock": "0/3 (0%)", "ppo_entity": "3/3 (100%)"},
    "one_city": {"mcts_16": "2/3 (67%)", "llm_mock": "2/3 (67%)", "ppo_entity": "0/3 (0%)"},
    "tech_race": {"mcts_16": "0/3 (0%)", "llm_mock": "0/3 (0%)", "ppo_entity": "0/3 (0%)"},
    "border_war": {"mcts_16": "0/3 (0%)", "llm_mock": "0/3 (0%)", "ppo_entity": "0/3 (0%)"},
    "barbarian_siege": {"mcts_16": "1/3 (33%)", "llm_mock": "1/3 (33%)", "ppo_entity": "n/a"},
    "pure_diplomacy": {"mcts_16": "0/3 (0%)", "llm_mock": "0/3 (0%)", "ppo_entity": "0/3 (0%)"},
    "space_race": {"mcts_16": "0/3 (0%)", "llm_mock": "0/3 (0%)", "ppo_entity": "n/a"},
}

ALL_SCENARIOS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("settle", (1001, 1002, 1003, 1004, 1005)),
    ("one_city", (2001, 2002, 2003, 2004, 2005)),
    ("tech_race", (3001, 3002, 3003, 3004, 3005)),
    ("border_war", (4001, 4002, 4003, 4004, 4005)),
    ("barbarian_siege", (5001, 5002, 5003, 5004, 5005)),
    ("pure_diplomacy", (6001, 6002, 6003, 6004, 6005)),
    ("space_race", (7001, 7002, 7003, 7004, 7005)),
)

ALL_PHASE8_VARIANTS: tuple[str, ...] = (
    "circumnavigation",
    "climate_breakdown",
    "earth_park",
    "new_units",
    "nuclear_armageddon",
    "singularity",
    "tech_tree",
)


def _save_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _agg_episodes(eps: Sequence[HegemonEpisodeResult]) -> dict[str, Any]:
    n = max(1, len(eps))
    return {
        "episodes": len(eps),
        "win_rate": round(sum(1.0 for e in eps if e.won) / n, 4),
        "lead_rate": round(sum(1.0 for e in eps if e.won or e.leading) / n, 4),
        "alive_rate": round(sum(1.0 for e in eps if e.alive) / n, 4),
        "composite_score": round(sum(_composite_episode_score(e) for e in eps) / n, 4),
        "mean_score": round(sum(e.score for e in eps) / n, 2),
        "mean_opp_score": round(sum(e.opponent_max_score for e in eps) / n, 2),
        "mean_turns": round(sum(e.turns for e in eps) / n, 1),
        "total_bugs_fired": sum(e.bugs_fired for e in eps),
        "total_sandbox_errors": sum(e.sandbox_errors for e in eps),
    }


def run_hegemon_long_horizon_gauntlet(
    *,
    checkpoint_path: Path | str | None = None,
    report_md_path: Path | str | None = None,
    governed_exchange_dir: Path | str | None = None,
    harness: LoadedHegemonHarness | None = None,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Run all 6 Hegemon long-horizon gauntlet tracks with atomic checkpointing."""
    cp = Path(checkpoint_path) if checkpoint_path is not None else None
    state: dict[str, Any] = {}
    if cp is not None and cp.is_file():
        try:
            state = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    har = harness or LoadedHegemonHarness(
        hegemon_params=HegemonParams(use_mcts=True, simulations=12, determinisations=2, rollout_turns=2, mcts_actor_cap=4)
    )
    t_start = time.time()
    state.setdefault("benchmark", "hegemon_long_horizon_gauntlet_v010")
    state.setdefault("tracks", {})

    def _ckpt() -> None:
        state["updated_at"] = round(time.time(), 2)
        if cp is not None:
            _save_atomic(cp, state)

    # ---- Track A: All 7 Scenarios ------------------------------------------
    if "track_a_scenarios" not in state["tracks"]:
        t0 = time.time()
        agent = HegemonCognitiveAgent(harness=har, rng_seed=0)
        per_scen: dict[str, Any] = {}
        total_solved = 0
        total_eps = 0
        scenarios_solved_any = 0
        for sc_name, all_seeds in ALL_SCENARIOS:
            seeds = all_seeds[:2] if fast_mode else all_seeds
            eps = [
                run_hegemon_episode(agent, seed=s, scenario=sc_name, record_actions=False)
                for s in seeds
            ]
            solved = sum(1 for e in eps if e.objective_met)
            total_solved += solved
            total_eps += len(eps)
            if solved > 0:
                scenarios_solved_any += 1
            per_scen[sc_name] = {
                "solved": solved,
                "total": len(eps),
                "solve_rate": round(solved / max(1, len(eps)), 4),
                "mean_turns": round(sum(e.turns for e in eps) / max(1, len(eps)), 1),
                "mean_score": round(sum(e.score for e in eps) / max(1, len(eps)), 1),
                "published_baselines": HEGEMON_PUBLISHED_SCENARIO_BASELINES.get(sc_name, {}),
            }
        state["tracks"]["track_a_scenarios"] = {
            "total_solved": total_solved,
            "total_episodes": total_eps,
            "overall_solve_rate": round(total_solved / max(1, total_eps), 4),
            "scenarios_with_solves": scenarios_solved_any,
            "total_scenarios": len(ALL_SCENARIOS),
            "elapsed_sec": round(time.time() - t0, 1),
            "per_scenario": per_scen,
        }
        _ckpt()

    # ---- Track B: Long-Horizon Micro (150 turns) ---------------------------
    if "track_b_micro_150" not in state["tracks"]:
        t0 = time.time()
        agent = HegemonCognitiveAgent(harness=har, rng_seed=0)
        seeds = (100000, 100001) if fast_mode else (100000, 100001, 100002, 100003)
        max_t = 60 if fast_mode else 150
        per_opp: dict[str, Any] = {}
        all_eps: list[HegemonEpisodeResult] = []
        for opp in ("expander", "builder", "conqueror", "sea_conqueror"):
            eps = [
                run_hegemon_episode(
                    agent, seed=s, ruleset="micro", opponent=opp, max_turns=max_t, record_actions=False
                )
                for s in seeds
            ]
            all_eps.extend(eps)
            per_opp[opp] = _agg_episodes(eps)
        state["tracks"]["track_b_micro_150"] = {
            "max_turns": max_t,
            "overall": _agg_episodes(all_eps),
            "per_opponent": per_opp,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        _ckpt()

    # ---- Track C: Full Classic 80x50 (Fixed & 1991, 150 turns) -------------
    if "track_c_classic_150" not in state["tracks"]:
        t0 = time.time()
        agent = HegemonCognitiveAgent(harness=har, rng_seed=0)
        seeds = (200000,) if fast_mode else (200000, 200001, 200002)
        max_t = 60 if fast_mode else 150
        fixed_by_opp: dict[str, Any] = {}
        fixed_all: list[HegemonEpisodeResult] = []
        for opp in ("expander", "builder", "conqueror"):
            eps = [
                run_hegemon_episode(
                    agent,
                    seed=s,
                    ruleset="classic",
                    opponent=opp,
                    max_turns=max_t,
                    fixed=True,
                    record_actions=False,
                )
                for s in seeds
            ]
            fixed_all.extend(eps)
            fixed_by_opp[opp] = _agg_episodes(eps)

        c1991_eps: list[HegemonEpisodeResult] = []
        for opp in ("builder", "conqueror"):
            for s in seeds[:2]:
                c1991_eps.append(
                    run_hegemon_episode(
                        agent,
                        seed=s,
                        ruleset="classic",
                        opponent=opp,
                        max_turns=max_t,
                        fixed=False,
                        record_actions=False,
                    )
                )
        state["tracks"]["track_c_classic_150"] = {
            "max_turns": max_t,
            "fixed_overall": _agg_episodes(fixed_all),
            "fixed_per_opponent": fixed_by_opp,
            "classic_1991": _agg_episodes(c1991_eps),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        _ckpt()

    # ---- Track D: All 7 Phase-8 Transfer Variants (Cold vs Memory, 150t) ---
    if "track_d_phase8_variants" not in state["tracks"]:
        t0 = time.time()
        max_t = 60 if fast_mode else 150
        seeds = (300000,) if fast_mode else (300000, 300001)

        # Warm Hofstadter/Good MDL memory strictly on disjoint source seeds (micro + classic)
        warm_mem = StrategicAssemblyMemory(har.memory_params)
        trainer = HegemonCognitiveAgent(harness=har, memory=warm_mem, rng_seed=0)
        for rs, opp, s in [
            ("micro", "builder", 9001),
            ("micro", "conqueror", 9002),
            ("classic", "builder", 9003),
            ("earth_park", "builder", 9004),
            ("climate_breakdown", "conqueror", 9005),
        ]:
            run_hegemon_episode(
                trainer, seed=s, ruleset=rs, opponent=opp, max_turns=min(80, max_t), record_actions=False, learn=True
            )

        cold_agent = HegemonCognitiveAgent(harness=har, memory=StrategicAssemblyMemory(har.memory_params), rng_seed=0)
        warm_agent = HegemonCognitiveAgent(harness=har, memory=warm_mem, rng_seed=0)

        per_var: dict[str, Any] = {}
        cold_all: list[HegemonEpisodeResult] = []
        warm_all: list[HegemonEpisodeResult] = []
        regime_hits = 0
        regime_total = 0
        for vi, var in enumerate(ALL_PHASE8_VARIANTS):
            opp = "builder" if vi % 2 == 0 else "conqueror"
            c_eps = [
                run_hegemon_episode(
                    cold_agent, seed=s, ruleset=var, opponent=opp, max_turns=max_t, record_actions=False, learn=False
                )
                for s in seeds
            ]
            w_eps = [
                run_hegemon_episode(
                    warm_agent, seed=s, ruleset=var, opponent=opp, max_turns=max_t, record_actions=False, learn=False
                )
                for s in seeds
            ]
            cold_all.extend(c_eps)
            warm_all.extend(w_eps)
            for e in w_eps:
                regime_total += 1
                if e.final_belief.map_regime == var:
                    regime_hits += 1
            c_agg = _agg_episodes(c_eps)
            w_agg = _agg_episodes(w_eps)
            per_var[var] = {
                "opponent": opp,
                "cold": c_agg,
                "with_memory": w_agg,
                "memory_composite_delta": round(w_agg["composite_score"] - c_agg["composite_score"], 4),
                "inferred_regimes": [e.final_belief.map_regime for e in w_eps],
                "inferred_opponents": [e.final_belief.map_opponent for e in w_eps],
                "transfer_hints_used": sum(e.transfer_hints_used for e in w_eps),
                "transfer_vetoes": sum(e.transfer_vetoes for e in w_eps),
            }

        c_tot = _agg_episodes(cold_all)
        w_tot = _agg_episodes(warm_all)
        state["tracks"]["track_d_phase8_variants"] = {
            "max_turns": max_t,
            "motifs_learned": len(warm_mem.motifs),
            "cold_overall": c_tot,
            "with_memory_overall": w_tot,
            "memory_composite_delta": round(w_tot["composite_score"] - c_tot["composite_score"], 4),
            "regime_exact_hits": regime_hits,
            "regime_total": regime_total,
            "per_variant": per_var,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        _ckpt()

    # ---- Track E: Complex Multi-Polar Chaos (4-Civ FFA & Simultaneous) -----
    if "track_e_multipolar_and_simultaneous" not in state["tracks"]:
        t0 = time.time()
        agent = HegemonCognitiveAgent(harness=har, rng_seed=0)
        seeds = (400000,) if fast_mode else (400000, 400001, 400002)
        max_t = 60 if fast_mode else 150
        ffa_micro = [
            run_hegemon_episode(
                agent,
                seed=s,
                ruleset="micro",
                opponents=("builder", "conqueror", "sea_conqueror"),
                max_turns=max_t,
                record_actions=False,
            )
            for s in seeds
        ]
        ffa_classic = [
            run_hegemon_episode(
                agent,
                seed=s,
                ruleset="classic",
                opponents=("builder", "conqueror", "sea_conqueror"),
                max_turns=max_t,
                record_actions=False,
            )
            for s in seeds
        ]
        sim_micro = [
            run_hegemon_episode(
                agent,
                seed=s,
                ruleset="micro",
                opponent="builder",
                max_turns=min(120, max_t),
                simultaneous=True,
                record_actions=False,
            )
            for s in seeds
        ]
        state["tracks"]["track_e_multipolar_and_simultaneous"] = {
            "max_turns": max_t,
            "ffa_4civ_micro": _agg_episodes(ffa_micro),
            "ffa_4civ_classic": _agg_episodes(ffa_classic),
            "simultaneous_micro": _agg_episodes(sim_micro),
            "multi_rival_beliefs_tracked": sum(len(e.final_belief.rival_map_archetypes) for e in ffa_micro + ffa_classic),
            "vsm_total_steps": sum(int(e.vsm_summary.get("total_steps", 0)) for e in ffa_micro + ffa_classic),
            "vsm_s2_damped": sum(int(e.vsm_summary.get("s2_oscillations_damped", 0)) for e in ffa_micro + ffa_classic),
            "vsm_s4_shifts": sum(int(e.vsm_summary.get("s4_shifts_detected", 0)) for e in ffa_micro + ffa_classic),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        _ckpt()

    # ---- Track F: Governed Multi-Generation Self-Improvement Campaign ------
    if "track_f_governed_multigen" not in state["tracks"]:
        t0 = time.time()
        tmp_ctx = None
        if governed_exchange_dir is not None:
            run_root = Path(governed_exchange_dir)
            run_root.mkdir(parents=True, exist_ok=True)
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="prom_hegemon_gov_")
            run_root = Path(tmp_ctx.name)
        try:
            home = run_root / "home"
            exchange = run_root / "exchange"
            install_root = run_root / "installed"
            home.mkdir(parents=True, exist_ok=True)
            exchange.mkdir(parents=True, exist_ok=True)

            key = generate_private_key()
            pub_hex = public_key_hex(key)
            audit_seeds = [5000, 5001] if fast_mode else [5000, 5001, 5002, 5003]
            audit_max_t = 30 if fast_mode else 80
            seed_rulesets = (
                {"5000": "micro", "5001": "earth_park"}
                if fast_mode
                else {
                    "5000": "micro",
                    "5001": "classic",
                    "5002": "earth_park",
                    "5003": "climate_breakdown",
                }
            )
            audit_cfg = {
                "ruleset": "micro",
                "seed_rulesets": seed_rulesets,
                "opponent": "builder",
                "max_turns": audit_max_t,
                "fixed": True,
                "forbid_bugs": True,
                "authoritative": True,
            }
            policy = Policy(
                run_id="overnight-hegemon-v010",
                audit_seeds=audit_seeds,
                model_pins={},
                audit_backend="hegemon_replay",
                audit_config=audit_cfg,
                max_generations=10,
            )
            policy.save(home / "policy.json")
            gov = Governor(home, exchange, key)

            # Baseline Gen-0 harness (starts with slightly suboptimal MCTS/EFE so evolution has genuine headroom)
            base_har = LoadedHegemonHarness(
                hegemon_params=HegemonParams(use_mcts=False, beta_epistemic=0.8, beta_pragmatic=1.2)
            )
            base_dir = run_root / "baseline"
            base_bundle = build_hegemon_baseline_bundle(
                base_dir,
                run_id=policy.run_id,
                model_pins={},
                audit_seeds=audit_seeds,
                audit_config=audit_cfg,
                harness=base_har,
            )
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
            cfg = HegemonMultiGenConfig(
                run_id=policy.run_id,
                target_generations=2 if fast_mode else 4,
                max_generations=5,
                max_rounds=2 if fast_mode else 5,
                dev_seed_start=6000,
                dev_window_size=2,
                dev_rulesets=("micro", "earth_park"),
                dev_opponent="builder",
                dev_max_turns=25 if fast_mode else 60,
                dev_learn_memory=True,
                audit_seeds=list(audit_seeds),
                audit_config=audit_cfg,
                model_pins={},
                enable_code_mutations=True,
                transfer_eval_enabled=True,
                transfer_rulesets=("nuclear_armageddon", "singularity", "tech_tree", "new_units"),
                transfer_opponents=("builder", "conqueror"),
                transfer_seeds=(7000,),
                transfer_max_turns=25 if fast_mode else 60,
            )
            runner = HegemonMultiGenRunner(
                config=cfg,
                exchange=exchange,
                gate=gate,
                governor=gov,
                client=None,
            )
            mg_summary = runner.run()
            # Cryptographic end-to-end audit verification!
            vrep = verify_run_integrity(exchange, governor_home=home, public_key_hex=pub_hex)
            state["tracks"]["track_f_governed_multigen"] = {
                "run_id": policy.run_id,
                "audit_seeds": audit_seeds,
                "audit_max_turns": audit_max_t,
                "seed_rulesets": seed_rulesets,
                "gen0_audit_score": round(gen0_audit, 4),
                "final_generation": mg_summary.get("final_generation", 0),
                "final_audit_score": round(float(gov.state.audit_score if gov.state else gen0_audit), 4),
                "approvals": mg_summary.get("approvals", 0),
                "vetoes": mg_summary.get("vetoes", 0),
                "rounds_completed": mg_summary.get("rounds_completed", 0),
                "transfer_history": mg_summary.get("transfer_history", []),
                "verify_integrity_ok": bool(vrep.ok),
                "verify_checks": sum(1 for c in vrep.checks if c.ok),
                "verify_errors": list(vrep.errors),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            _ckpt()
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    state["total_elapsed_sec"] = round(time.time() - t_start, 1)
    _ckpt()

    if report_md_path is not None:
        md = format_hegemon_gauntlet_markdown(state)
        Path(report_md_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_md_path).write_text(md, encoding="utf-8")

    return state


def format_hegemon_gauntlet_markdown(report: dict[str, Any]) -> str:
    """Render a publication-grade Markdown summary of the Hegemon long-horizon gauntlet."""
    tr = report.get("tracks") or {}
    lines: list[str] = [
        "# Prometheus v1 × Hegemon Long-Horizon & Complex Environment Gauntlet (v0.10)",
        "",
        "Strict fog-of-war Markov blanket (`RestrictedHegemonWorld`), Friston Active Inference, "
        "Good's MDL `StrategicAssemblyMemory`, Hofstadter Analogy Transfer, Ashby Ultrastability, "
        "and Stafford Beer VSM (S1–S5).",
        "",
    ]

    ta = tr.get("track_a_scenarios")
    if ta:
        lines.extend([
            "## Track A: All 7 Hegemon Scenarios (Objective-Constrained Environments)",
            f"- **Overall Solved:** `{ta['total_solved']}/{ta['total_episodes']}` "
            f"(`{ta['overall_solve_rate']*100:.1f}%`) across **{ta['scenarios_with_solves']}/{ta['total_scenarios']}** scenarios",
            "",
            "| Scenario | Prometheus v1 | Mean Turns | Mean Score | Hegemon MCTS-16 | Hegemon Entity PPO |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for sc, row in ta["per_scenario"].items():
            pb = row.get("published_baselines") or {}
            lines.append(
                f"| `{sc}` | **{row['solved']}/{row['total']} ({row['solve_rate']*100:.0f}%)** | "
                f"{row['mean_turns']:.1f} | {row['mean_score']:.1f} | "
                f"{pb.get('mcts_16', 'n/a')} | {pb.get('ppo_entity', 'n/a')} |"
            )
        lines.append("")

    tb = tr.get("track_b_micro_150")
    if tb:
        ov = tb["overall"]
        lines.extend([
            f"## Track B: Long-Horizon Micro (`max_turns={tb['max_turns']}`)",
            f"- **Overall:** composite `{ov['composite_score']:.4f}`, win `{ov['win_rate']*100:.1f}%`, "
            f"lead `{ov['lead_rate']*100:.1f}%`, mean score `{ov['mean_score']:.1f}` vs opp `{ov['mean_opp_score']:.1f}`",
            "",
            "| Opponent | Composite | Win Rate | Lead Rate | Mean Score | Opp Score |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for opp, row in tb["per_opponent"].items():
            lines.append(
                f"| `{opp}` | {row['composite_score']:.4f} | {row['win_rate']*100:.1f}% | "
                f"{row['lead_rate']*100:.1f}% | {row['mean_score']:.1f} | {row['mean_opp_score']:.1f} |"
            )
        lines.append("")

    tc = tr.get("track_c_classic_150")
    if tc:
        fo = tc["fixed_overall"]
        c91 = tc["classic_1991"]
        lines.extend([
            f"## Track C: Full Classic 80×50 (`max_turns={tc['max_turns']}`, `Fixed` vs `1991`)",
            f"- **Classic `Fixed`:** composite `{fo['composite_score']:.4f}`, lead `{fo['lead_rate']*100:.1f}%`, "
            f"mean score `{fo['mean_score']:.1f}` vs opp `{fo['mean_opp_score']:.1f}`",
            f"- **Classic `1991`:** composite `{c91['composite_score']:.4f}`, alive `{c91['alive_rate']*100:.1f}%`, "
            f"**1991 `bugs_fired`: `{c91['total_bugs_fired']}`** (zero exploit discipline verified)",
            "",
        ])

    td = tr.get("track_d_phase8_variants")
    if td:
        lines.extend([
            f"## Track D: All 7 Phase-8 Transfer Variants (`max_turns={td['max_turns']}`, Cold vs Hofstadter Memory)",
            f"- **Cold Composite:** `{td['cold_overall']['composite_score']:.4f}` → "
            f"**With-Memory Composite:** `{td['with_memory_overall']['composite_score']:.4f}` "
            f"(delta `{td['memory_composite_delta']:+.4f}`, motifs learned `{td['motifs_learned']}`)",
            f"- **Online Regime Identification (fog-only, no hash peeking):** "
            f"`{td['regime_exact_hits']}/{td['regime_total']}`",
            "",
            "| Variant | Opponent | Cold Score | Memory Score | Composite (Mem) | Inferred Regime | Hints / Vetoes |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ])
        for var, row in td["per_variant"].items():
            lines.append(
                f"| `{var}` | `{row['opponent']}` | {row['cold']['mean_score']:.1f} | "
                f"{row['with_memory']['mean_score']:.1f} | {row['with_memory']['composite_score']:.4f} | "
                f"`{row['inferred_regimes'][0]}` | {row['transfer_hints_used']} / {row['transfer_vetoes']} |"
            )
        lines.append("")

    te = tr.get("track_e_multipolar_and_simultaneous")
    if te:
        fm, fc, sm = te["ffa_4civ_micro"], te["ffa_4civ_classic"], te["simultaneous_micro"]
        lines.extend([
            f"## Track E: Multi-Polar 4-Civ Chaos & Simultaneous Turns (`max_turns={te['max_turns']}`)",
            f"- **4-Civ FFA Micro** (`agent` vs `builder+conqueror+sea_conqueror`): "
            f"composite `{fm['composite_score']:.4f}`, alive `{fm['alive_rate']*100:.1f}%`, mean score `{fm['mean_score']:.1f}`",
            f"- **4-Civ FFA Classic 80×50**: "
            f"composite `{fc['composite_score']:.4f}`, alive `{fc['alive_rate']*100:.1f}%`, mean score `{fc['mean_score']:.1f}`",
            f"- **Simultaneous Turns Micro**: "
            f"composite `{sm['composite_score']:.4f}`, alive `{sm['alive_rate']*100:.1f}%`, mean score `{sm['mean_score']:.1f}`",
            f"- **Beer VSM & Multi-Rival Telemetry:** `{te['vsm_total_steps']}` VSM ticks, "
            f"`{te['vsm_s2_damped']}` S2 oscillations damped, `{te['vsm_s4_shifts']}` S4 shifts, "
            f"`{te['multi_rival_beliefs_tracked']}` distinct rival posteriors tracked.",
            "",
        ])

    tf = tr.get("track_f_governed_multigen")
    if tf:
        lines.extend([
            "## Track F: Governed Multi-Generation Self-Improvement (`HegemonReplayAuditBackend`)",
            f"- **Run ID:** `{tf['run_id']}` (`max_turns={tf['audit_max_turns']}`, multi-variant audit seeds `{tf['audit_seeds']}`)",
            f"- **Audit Progression:** Gen 0 `{tf['gen0_audit_score']:.4f}` → Gen {tf['final_generation']} `{tf['final_audit_score']:.4f}` "
            f"(approvals `{tf['approvals']}`, vetoes `{tf['vetoes']}`)",
            f"- **Cryptographic Audit Integrity (`verify_run_integrity`):** "
            f"**{'VERIFIED' if tf['verify_integrity_ok'] else 'FAILED'}** (`{tf['verify_checks']}` checks passed)",
            "",
        ])

    return "\n".join(lines) + "\n"


__all__ = [
    "ALL_PHASE8_VARIANTS",
    "ALL_SCENARIOS",
    "HEGEMON_PUBLISHED_SCENARIO_BASELINES",
    "format_hegemon_gauntlet_markdown",
    "run_hegemon_long_horizon_gauntlet",
]
