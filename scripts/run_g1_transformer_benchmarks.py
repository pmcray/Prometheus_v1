#!/usr/bin/env python3
"""G1 Focused Real Transformer Baselines on Interactive Unknown-Rule Domains.

Runs THREE real neural Transformer comparisons (ZERO heuristic shortcuts) with
95% bootstrap CIs, paired difference tests, Wald SPRT, and compute accounting:

  1. **Interactive ARC-AGI-3**: Real PyTorch multi-head causal Transformer
     (trained via BC on 120 optimal games) vs. Prometheus Active-Inference
     World-Model Agent (+ principle ablations) across BOTH In-Distribution and
     Unknown-Rule OOD (permuted colors/controls + mid-episode rule shifts).
  2. **Scaled-Up Hidden-Law (14 Tier-3 Laws)**: Real PyTorch multi-head causal
     Transformer (trained on 240 14-law worlds) vs. Prometheus O(L)
     ``FactoredBayesianBackend`` across In-Distribution and OOD noisy/scaled
     worlds.
  3. **Hegemon Unknown-Variant Adaptation**: Real pre-trained Entity-Attention
     Transformer PPO (``checkpoints/micro_entity_final.zip``) vs. Prometheus
     ``HegemonCognitiveAgent`` (``learn=False``) head-to-head (paired seeds,
     swapped seats) on In-Distribution Micro vs. unseen Phase-8 rule-mutated
     variants.

Outputs:
  - ``benchmarks/g1_real_transformer_scorecard.json``
  - ``benchmarks/g1_real_transformer_scorecard.md``
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
HEGEMON_REPO = REPO.parent / "hegemon"
sys.path.insert(0, str(REPO / "src"))

from prometheus.arc3_adapter import (
    ARC3_FAMILIES,
    Arc3ActiveInferenceAgent,
    Arc3AutoregressiveTransformer,
    Arc3Game,
    Arc3MechanicMemory,
    RestrictedArc3Env,
)
from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import RestrictedWorld
from prometheus.core.factored_inference import FactoredBayesianBackend
from prometheus.core.neural_transformer import HiddenLawAutoregressiveTransformer
from prometheus.core.stats import bootstrap_ci, paired_bootstrap_diff, sprt_test
from prometheus.hegemon_adapter import (
    HEGEMON_TOOL_TEMPLATES,
    HegemonParams,
    HegemonTournamentPlayer,
    LoadedHegemonHarness,
    hegemon_composite_score,
)
from prometheus.lab.tier3_worlds import TIER3_LAW_NAMES, Tier3World


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. Interactive ARC-AGI-3: Real PyTorch Causal Transformer vs Prometheus
# ---------------------------------------------------------------------------

def run_g1_arc3() -> dict[str, Any]:
    print("[G1-1/3] Training real PyTorch causal Transformer on ARC-AGI-3 (120 games)...", flush=True)
    # Train on 120 games (20 per family) with standard fixed palette & controls
    train_games = [
        Arc3Game(seed, family=ARC3_FAMILIES[seed % len(ARC3_FAMILIES)], permute_colors=False, permute_controls=False)
        for seed in range(1000, 1120)
    ]
    tf_agent = Arc3AutoregressiveTransformer(d_model=64, n_heads=4, n_layers=2, context_len=16, seed=42)
    tf_stats = tf_agent.fit_on_games(train_games, epochs=30, lr=3e-3, batch_size=32)
    print(f"   Trained ARC-3 Transformer: {tf_stats.n_params:,} params, loss={tf_stats.train_final_loss:.4f} in {tf_stats.train_wall_s:.1f}s", flush=True)

    # Warm up Prometheus MDL schema memory on 6 disjoint seeds (learn=True), then freeze (learn=False)
    prom_mem = Arc3MechanicMemory()
    warm_prom = Arc3ActiveInferenceAgent(memory=prom_mem, rng_seed=0)
    for s in range(900, 906):
        warm_prom.play(RestrictedArc3Env(Arc3Game(s, permute_colors=True, permute_controls=True)), learn=True)

    eval_seeds = list(range(2000, 2030))  # 30 unseen seeds (5 per family)

    def _eval_regime(label: str, *, permute_colors: bool, permute_controls: bool) -> dict[str, Any]:
        tf_wins, prom_wins = [], []
        tf_effs, prom_effs = [], []
        abl_no_ep, abl_no_shift = [], []
        tf_wall, prom_wall = 0.0, 0.0
        tf_passes = 0
        per_family: dict[str, dict[str, int]] = {f: {"n": 0, "tf_wins": 0, "prom_wins": 0} for f in ARC3_FAMILIES}

        for s in eval_seeds:
            fam = ARC3_FAMILIES[s % len(ARC3_FAMILIES)]
            per_family[fam]["n"] += 1

            # Real PyTorch Causal Transformer
            g_tf = Arc3Game(s, family=fam, permute_colors=permute_colors, permute_controls=permute_controls)
            opt = g_tf.optimal_steps_oracle()
            r_tf = tf_agent.play(RestrictedArc3Env(g_tf), deterministic=True, rng_seed=s)
            tf_wall += r_tf["wall_clock_s"]
            tf_passes += r_tf["forward_passes"]
            tf_wins.append(1.0 if r_tf["won"] else 0.0)
            tf_effs.append(min(1.0, opt / max(1, r_tf["steps"])) if r_tf["won"] else 0.0)
            per_family[fam]["tf_wins"] += int(r_tf["won"])

            # Prometheus Active-Inference World Model (frozen memory learn=False)
            g_pr = Arc3Game(s, family=fam, permute_colors=permute_colors, permute_controls=permute_controls)
            t0 = time.perf_counter()
            r_pr = Arc3ActiveInferenceAgent(memory=prom_mem, rng_seed=s).play(RestrictedArc3Env(g_pr), learn=False)
            prom_wall += time.perf_counter() - t0
            prom_wins.append(1.0 if r_pr["won"] else 0.0)
            prom_effs.append(min(1.0, opt / max(1, r_pr["steps"])) if r_pr["won"] else 0.0)
            per_family[fam]["prom_wins"] += int(r_pr["won"])

            # Ablations on OOD regime
            if permute_colors or permute_controls:
                g_ne = Arc3Game(s, family=fam, permute_colors=permute_colors, permute_controls=permute_controls)
                r_ne = Arc3ActiveInferenceAgent(use_epistemic=False, use_world_model=False, rng_seed=s).play(
                    RestrictedArc3Env(g_ne), learn=False
                )
                abl_no_ep.append(1.0 if r_ne["won"] else 0.0)

                g_ns = Arc3Game(s, family=fam, permute_colors=permute_colors, permute_controls=permute_controls)
                r_ns = Arc3ActiveInferenceAgent(use_shift_forgetting=False, rng_seed=s).play(
                    RestrictedArc3Env(g_ns), learn=False
                )
                abl_no_shift.append(1.0 if r_ns["won"] else 0.0)

        tf_ci = bootstrap_ci(tf_wins, seed=1)
        pr_ci = bootstrap_ci(prom_wins, seed=2)
        diff = paired_bootstrap_diff(prom_wins, tf_wins, seed=3)
        res: dict[str, Any] = {
            "regime": label,
            "n_games": len(eval_seeds),
            "transformer_win_rate": round(tf_ci.mean, 4),
            "transformer_ci_95": [round(tf_ci.ci_lo, 4), round(tf_ci.ci_hi, 4)],
            "transformer_mean_efficiency": round(sum(tf_effs) / len(tf_effs), 4),
            "prometheus_win_rate": round(pr_ci.mean, 4),
            "prometheus_ci_95": [round(pr_ci.ci_lo, 4), round(pr_ci.ci_hi, 4)],
            "prometheus_mean_efficiency": round(sum(prom_effs) / len(prom_effs), 4),
            "paired_diff": round(diff.diff_mean, 4),
            "paired_diff_ci_95": [round(diff.ci_lo, 4), round(diff.ci_hi, 4)],
            "paired_p_value": diff.p_value,
            "significant": diff.significant,
            "per_family": per_family,
            "compute": {
                "transformer_eval_wall_s": round(tf_wall, 3),
                "transformer_forward_passes": tf_passes,
                "prometheus_eval_wall_s": round(prom_wall, 3),
            },
        }
        if abl_no_ep:
            ne_ci = bootstrap_ci(abl_no_ep, seed=4)
            ns_ci = bootstrap_ci(abl_no_shift, seed=5)
            res["ablations"] = {
                "no_epistemic_no_world_model_win_rate": round(ne_ci.mean, 4),
                "no_shift_forgetting_win_rate": round(ns_ci.mean, 4),
            }
        return res

    in_dist = _eval_regime("in_distribution_fixed_palette_controls", permute_colors=False, permute_controls=False)
    ood = _eval_regime("ood_unknown_rules_permuted_colors_controls", permute_colors=True, permute_controls=True)
    return {
        "domain": "arc_agi_3_interactive",
        "is_real_transformer": True,
        "transformer_architecture": {
            "type": "PyTorch Causal nn.TransformerEncoder (Behavioral Cloning on optimal BFS trajectories)",
            **tf_stats.__dict__,
        },
        "in_distribution": in_dist,
        "ood_unknown_rules": ood,
    }


# ---------------------------------------------------------------------------
# 2. Scaled-Up Hidden-Law (14 Tier-3 Laws): Real PyTorch Causal Transformer vs Prometheus
# ---------------------------------------------------------------------------

def run_g1_scaled_hidden_law() -> dict[str, Any]:
    print("[G1-2/3] Training real PyTorch causal Transformer on Scaled Hidden-Law (240 14-law worlds)...", flush=True)
    train_worlds = [Tier3World(seed=s, budget=60, noise=0.10) for s in range(100, 340)]
    tf = HiddenLawAutoregressiveTransformer(max_symbols=10, seq_len=36, d_model=64, n_heads=4, n_layers=2, seed=42)
    tf_stats = tf.fit_on_worlds(train_worlds, epochs=35, lr=3e-3, batch_size=32)
    print(f"   Trained Hidden-Law Transformer: {tf_stats.n_params:,} params, loss={tf_stats.train_final_loss:.4f} in {tf_stats.train_wall_s:.1f}s", flush=True)

    prom_agent = CognitiveAgent(backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES), rng_seed=0)

    def _eval_split(label: str, seeds: list[int], *, noise: float, budget: int) -> dict[str, Any]:
        tf_accs, pr_accs = [], []
        tf_wall, pr_wall = 0.0, 0.0
        for s in seeds:
            w_tf = Tier3World(seed=s, budget=budget, noise=noise)
            r_tf = tf.evaluate_world(w_tf, rng_seed=s)
            tf_accs.append(r_tf["accuracy"])
            tf_wall += r_tf["wall_clock_s"]

            w_pr = Tier3World(seed=s, budget=budget, noise=noise)
            truth = w_pr.ground_truth()
            t0 = time.perf_counter()
            ep = prom_agent.run_episode(RestrictedWorld(w_pr), learn=False)
            pr_wall += time.perf_counter() - t0
            acc = sum(1 for k, v in truth.items() if ep.claims.get(k) == v) / len(truth)
            pr_accs.append(acc)

        tf_ci = bootstrap_ci(tf_accs, seed=11)
        pr_ci = bootstrap_ci(pr_accs, seed=12)
        diff = paired_bootstrap_diff(pr_accs, tf_accs, seed=13)
        return {
            "regime": label,
            "n_worlds": len(seeds),
            "n_laws": len(TIER3_LAW_NAMES),
            "noise": noise,
            "budget": budget,
            "transformer_accuracy": round(tf_ci.mean, 4),
            "transformer_ci_95": [round(tf_ci.ci_lo, 4), round(tf_ci.ci_hi, 4)],
            "prometheus_accuracy": round(pr_ci.mean, 4),
            "prometheus_ci_95": [round(pr_ci.ci_lo, 4), round(pr_ci.ci_hi, 4)],
            "paired_diff": round(diff.diff_mean, 4),
            "paired_diff_ci_95": [round(diff.ci_lo, 4), round(diff.ci_hi, 4)],
            "paired_p_value": diff.p_value,
            "significant": diff.significant,
            "compute": {
                "transformer_eval_wall_s": round(tf_wall, 3),
                "prometheus_eval_wall_s": round(pr_wall, 3),
            },
        }

    in_dist = _eval_split("in_distribution_14laws_noise10", list(range(600, 616)), noise=0.10, budget=60)
    ood_noisy = _eval_split("ood_high_noise22_14laws", list(range(700, 716)), noise=0.22, budget=60)
    return {
        "domain": "scaled_hidden_law_14laws",
        "is_real_transformer": True,
        "transformer_architecture": {
            "type": "PyTorch Causal nn.TransformerEncoder over interactive (probe, obs) sequences",
            **tf_stats.to_dict(),
        },
        "in_distribution": in_dist,
        "ood_high_noise": ood_noisy,
    }


# ---------------------------------------------------------------------------
# 3. Hegemon Unknown-Variant Adaptation: Real Entity-Attention PPO vs Prometheus
# ---------------------------------------------------------------------------

def run_g1_hegemon_unknown_variant() -> dict[str, Any]:
    print("[G1-3/3] Running Head-to-Head Hegemon: Real Entity-Attention Transformer PPO vs Prometheus...", flush=True)
    import hegemon
    import numpy as np
    from hegemon.audit import resolve_ruleset_dir
    from sb3_contrib import MaskablePPO

    # Import JointView helper from Hegemon's tournament tool
    sys.path.insert(0, str(HEGEMON_REPO / "tools"))
    from tournament import JointView

    ckpt_micro = HEGEMON_REPO / "checkpoints" / "micro_entity_final.zip"
    ckpt_classic = HEGEMON_REPO / "checkpoints" / "classic_entity_transfer.zip"
    ppo_micro = MaskablePPO.load(str(ckpt_micro), device="cpu")
    ppo_classic = MaskablePPO.load(str(ckpt_classic), device="cpu")
    ppo_params = sum(p.numel() for p in ppo_classic.policy.parameters())

    prom_harness = LoadedHegemonHarness(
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

    def _play_h2h_pair(ruleset: str, seed: int, max_turns: int, ppo_model: Any) -> list[dict[str, Any]]:
        """Play BOTH seatings (Prom=0 vs PPO=1, and PPO=0 vs Prom=1) on paired seed."""
        rdir = resolve_ruleset_dir(ruleset)
        probe = hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1)
        probe.set_joint(16, 8)
        fixes = list(probe.all_fix_flags())
        rs_hash = str(probe.ruleset_hash()) if hasattr(probe, "ruleset_hash") else "unknown"
        expected_glob = int(ppo_model.observation_space.spaces["global"].shape[0])
        model_heads = [int(x) for x in ppo_model.action_space.nvec]
        env_heads = [int(x) for x in probe.joint_heads()]
        results = []

        def _align_mask(raw_mask_bool: Any) -> Any:
            if len(raw_mask_bool) == sum(model_heads) and env_heads == model_heads:
                return raw_mask_bool
            out_m = np.zeros((sum(model_heads),), dtype=bool)
            e_off = 0
            m_off = 0
            for eh, mh in zip(env_heads, model_heads, strict=False):
                n_copy = min(eh, mh)
                out_m[m_off : m_off + n_copy] = raw_mask_bool[e_off : e_off + n_copy]
                # Guarantee at least one legal action per head (index 0 = no-op)
                if not out_m[m_off : m_off + mh].any():
                    out_m[m_off] = True
                e_off += eh
                m_off += mh
            return out_m

        def _clamp_action(act_vec: list[int], raw_mask_bool: Any) -> list[int]:
            if env_heads == model_heads:
                return act_vec
            clamped: list[int] = []
            e_off = 0
            for a, eh in zip(act_vec, env_heads, strict=False):
                if 0 <= a < eh and raw_mask_bool[e_off + a]:
                    clamped.append(int(a))
                else:
                    legal = np.flatnonzero(raw_mask_bool[e_off : e_off + eh])
                    clamped.append(int(legal[0]) if len(legal) else 0)
                e_off += eh
            return clamped

        for prom_seat in (0, 1):
            ppo_seat = 1 - prom_seat
            raw = hegemon.RawEnv(
                rdir,
                ["agent", "agent"],
                seed=int(seed),
                max_turns=int(max_turns),
                fixes=fixes,
                record_actions=False,
            )
            raw.set_joint(16, 8)
            env_heads = [int(x) for x in raw.joint_heads()]
            jview = JointView(raw, "entities", max_units=64, max_cities=32)
            prom_player = HegemonTournamentPlayer(
                harness=prom_harness,
                seed=seed,
                max_turns=max_turns,
            )
            prom_t = 0.0
            ppo_t = 0.0
            ppo_steps = 0
            guard = 0
            while not raw.done() and guard < max_turns * 6 + 10:
                active = raw.agent()
                if active is None:
                    break
                if active == prom_seat:
                    t0 = time.perf_counter()
                    prom_player.play_turn(raw, player=prom_seat)
                    prom_t += time.perf_counter() - t0
                else:
                    t0 = time.perf_counter()
                    obs = jview.obs(ppo_seat)
                    if obs["global"].shape[0] != expected_glob:
                        gvec = np.zeros((expected_glob,), dtype=obs["global"].dtype)
                        n_copy = min(expected_glob, obs["global"].shape[0])
                        gvec[:n_copy] = obs["global"][:n_copy]
                        obs["global"] = gvec
                    raw_mask = np.frombuffer(raw.joint_mask(), dtype=np.uint8).astype(bool)
                    aligned_mask = _align_mask(raw_mask)
                    action, _ = ppo_model.predict(obs, action_masks=aligned_mask, deterministic=True)
                    act_list = _clamp_action([int(x) for x in np.asarray(action).reshape(-1)], raw_mask)
                    raw.joint_step(act_list)
                    ppo_t += time.perf_counter() - t0
                    ppo_steps += 1
                guard += 1

            sc_prom = int(raw.score(prom_seat))
            sc_ppo = int(raw.score(ppo_seat))
            w_raw = raw.winners()
            winners = [int(w) for w in w_raw] if w_raw is not None else []
            if len(winners) == 1:
                prom_win = 1.0 if winners[0] == prom_seat else 0.0
            elif sc_prom > sc_ppo:
                prom_win = 1.0
            elif sc_ppo > sc_prom:
                prom_win = 0.0
            else:
                prom_win = 0.5

            prom_comp = hegemon_composite_score(
                won=(len(winners) == 1 and winners[0] == prom_seat),
                leading=(sc_prom > sc_ppo),
                alive=bool(raw.alive(prom_seat)),
                score=sc_prom,
                opponent_max_score=sc_ppo,
            )
            ppo_comp = hegemon_composite_score(
                won=(len(winners) == 1 and winners[0] == ppo_seat),
                leading=(sc_ppo > sc_prom),
                alive=bool(raw.alive(ppo_seat)),
                score=sc_ppo,
                opponent_max_score=sc_prom,
            )
            results.append(
                {
                    "ruleset": ruleset,
                    "ruleset_hash": rs_hash,
                    "seed": int(seed),
                    "prom_seat": prom_seat,
                    "turns": int(raw.turn),
                    "prom_score": sc_prom,
                    "ppo_score": sc_ppo,
                    "prom_outcome": prom_win,
                    "prom_composite": round(prom_comp, 4),
                    "ppo_composite": round(ppo_comp, 4),
                    "prom_wall_s": round(prom_t, 3),
                    "ppo_wall_s": round(ppo_t, 3),
                    "ppo_forward_passes": ppo_steps,
                }
            )
        return results

    def _summarize_games(label: str, games: list[dict[str, Any]]) -> dict[str, Any]:
        outcomes = [g["prom_outcome"] for g in games]
        p_comps = [g["prom_composite"] for g in games]
        t_comps = [g["ppo_composite"] for g in games]
        ci_win = bootstrap_ci(outcomes, seed=31)
        diff_comp = paired_bootstrap_diff(p_comps, t_comps, seed=32)
        wins = sum(1 for x in outcomes if x == 1.0)
        losses = sum(1 for x in outcomes if x == 0.0)
        draws = sum(1 for x in outcomes if x == 0.5)
        sprt = sprt_test(wins, losses, draws, p0=0.50, p1=0.65)
        return {
            "regime": label,
            "n_games": len(games),
            "prometheus_wins": wins,
            "ppo_wins": losses,
            "draws": draws,
            "prometheus_win_rate": round(ci_win.mean, 4),
            "prometheus_win_ci_95": [round(ci_win.ci_lo, 4), round(ci_win.ci_hi, 4)],
            "prometheus_mean_composite": round(sum(p_comps) / len(p_comps), 4),
            "ppo_mean_composite": round(sum(t_comps) / len(t_comps), 4),
            "composite_diff_ci_95": [round(diff_comp.ci_lo, 4), round(diff_comp.ci_hi, 4)],
            "composite_p_value": diff_comp.p_value,
            "sprt": sprt.to_dict(),
            "compute": {
                "prometheus_total_wall_s": round(sum(g["prom_wall_s"] for g in games), 2),
                "ppo_total_wall_s": round(sum(g["ppo_wall_s"] for g in games), 2),
                "ppo_total_forward_passes": sum(g["ppo_forward_passes"] for g in games),
            },
            "games": games,
        }

    # In-distribution Micro: 4 paired seeds × 2 seatings = 8 games (100 turns) vs micro_entity_final.zip
    micro_games: list[dict[str, Any]] = []
    for s in (100000, 100001, 100002, 100003):
        micro_games.extend(_play_h2h_pair("micro", s, max_turns=100, ppo_model=ppo_micro))

    # Zero-shot Unknown-Variant Adaptation: all 7 Phase-8 rule-mutated variants × 2 paired seeds × 2 seatings = 28 games (80 turns)
    # against classic_entity_transfer.zip (same 178-dim Classic backbone; zero-padded/sliced if a variant adds extra techs)
    variants = (
        "earth_park",
        "climate_breakdown",
        "circumnavigation",
        "new_units",
        "tech_tree",
        "singularity",
        "nuclear_armageddon",
    )
    ood_games: list[dict[str, Any]] = []
    per_variant: dict[str, dict[str, Any]] = {}
    for vi, rs in enumerate(variants):
        v_games: list[dict[str, Any]] = []
        for s in (4000 + vi * 10, 4001 + vi * 10):
            v_games.extend(_play_h2h_pair(rs, s, max_turns=80, ppo_model=ppo_classic))
        ood_games.extend(v_games)
        per_variant[rs] = {
            "games": len(v_games),
            "prometheus_win_rate": round(sum(g["prom_outcome"] for g in v_games) / len(v_games), 4),
            "prom_mean_score": round(sum(g["prom_score"] for g in v_games) / len(v_games), 1),
            "ppo_mean_score": round(sum(g["ppo_score"] for g in v_games) / len(v_games), 1),
        }

    return {
        "domain": "hegemon_unknown_variant_adaptation",
        "is_real_transformer": True,
        "transformer_architecture": {
            "type": "Hegemon Entity-Attention Transformer MaskablePPO",
            "in_dist_checkpoint": "checkpoints/micro_entity_final.zip",
            "ood_checkpoint": "checkpoints/classic_entity_transfer.zip",
            "n_params": ppo_params,
            "trained_on": "rules/micro & rules/classic",
        },
        "in_distribution_micro": _summarize_games("in_distribution_micro_100t", micro_games),
        "ood_unknown_variants": {
            **_summarize_games("ood_7_phase8_variants_80t", ood_games),
            "per_variant": per_variant,
        },
    }


def format_g1_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# G1 Focused Real Transformer Scorecard — Interactive Unknown-Rule Domains",
        "",
        f"- **Commits:** Prometheus `{rep['prometheus_commit']}`, Hegemon `{rep['hegemon_commit']}`",
        "- **Real Transformers Evaluated (ZERO mock heuristics):**",
        "  1. **ARC-AGI-3:** PyTorch Multi-Head Causal Transformer (`nn.TransformerEncoder`) trained via BC on 120 optimal games",
        "  2. **Scaled Hidden-Law (14 Laws):** PyTorch Multi-Head Causal Transformer trained on 240 14-law probe sequences",
        "  3. **Hegemon Unknown-Variant Adaptation:** Pre-trained Entity-Attention Transformer MaskablePPO (`checkpoints/micro_entity_final.zip` on Micro; `checkpoints/classic_entity_transfer.zip` zero-shot on Phase-8 variants)",
        "- **Evaluation Discipline:** All Prometheus arms evaluated with `learn=False` (frozen memory) on unseen seeds; 95% bootstrap CIs & paired sign-flip p-values.",
        "",
        "## Headline Summary (In-Distribution vs. Unknown-Rule OOD)",
        "",
        "| Domain | Regime | Metric | N | Real Transformer | Prometheus | Paired Diff (95% CI) | p-value |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]

    a3 = rep["arc_agi_3"]
    for sub in (a3["in_distribution"], a3["ood_unknown_rules"]):
        lines.append(
            f"| `ARC-AGI-3` | `{sub['regime']}` | win_rate | {sub['n_games']} | "
            f"{sub['transformer_win_rate']*100:.1f}% | **{sub['prometheus_win_rate']*100:.1f}%** | "
            f"{sub['paired_diff']*100:+.1f}% [{sub['paired_diff_ci_95'][0]*100:+.1f}%, {sub['paired_diff_ci_95'][1]*100:+.1f}%] | "
            f"{sub['paired_p_value']:.4f} |"
        )

    hl = rep["scaled_hidden_law"]
    for sub in (hl["in_distribution"], hl["ood_high_noise"]):
        lines.append(
            f"| `Scaled Hidden-Law (14 laws)` | `{sub['regime']}` | law_acc | {sub['n_worlds']} | "
            f"{sub['transformer_accuracy']*100:.1f}% | **{sub['prometheus_accuracy']*100:.1f}%** | "
            f"{sub['paired_diff']*100:+.1f}% [{sub['paired_diff_ci_95'][0]*100:+.1f}%, {sub['paired_diff_ci_95'][1]*100:+.1f}%] | "
            f"{sub['paired_p_value']:.4f} |"
        )

    hg = rep["hegemon"]
    for sub in (hg["in_distribution_micro"], hg["ood_unknown_variants"]):
        lines.append(
            f"| `Hegemon` | `{sub['regime']}` | h2h_win_rate (comp) | {sub['n_games']} | "
            f"{(1.0 - sub['prometheus_win_rate'])*100:.1f}% ({sub['ppo_mean_composite']:.3f}) | "
            f"**{sub['prometheus_win_rate']*100:.1f}%** ({sub['prometheus_mean_composite']:.3f}) | "
            f"comp [{sub['composite_diff_ci_95'][0]:+.3f}, {sub['composite_diff_ci_95'][1]:+.3f}] | "
            f"{sub['composite_p_value']:.4f} |"
        )

    lines.extend(["", "## ARC-AGI-3 Per-Family OOD Breakdown (Permuted Colors + Controls)", ""])
    lines.extend(["| Family | Games | Real PyTorch Transformer | Prometheus Active Inference |", "| --- | ---: | ---: | ---: |"])
    for fam, d in a3["ood_unknown_rules"]["per_family"].items():
        lines.append(f"| `{fam}` | {d['n']} | {d['tf_wins']}/{d['n']} | **{d['prom_wins']}/{d['n']}** |")
    ab = a3["ood_unknown_rules"].get("ablations") or {}
    if ab:
        lines.append(
            f"\n- **ARC-AGI-3 OOD Ablations:** `no_epistemic+no_world_model` = `{ab['no_epistemic_no_world_model_win_rate']*100:.1f}%`, "
            f"`no_shift_forgetting` = `{ab['no_shift_forgetting_win_rate']*100:.1f}%` vs Full Prometheus = "
            f"`{a3['ood_unknown_rules']['prometheus_win_rate']*100:.1f}%`."
        )

    lines.extend(["", "## Hegemon Zero-Shot Per-Variant Head-to-Head vs. Entity-Attention PPO (`classic_entity_transfer.zip`)", ""])
    lines.extend(["| Unseen Variant | Games | Prometheus Win Rate | Prom Mean Score | PPO Mean Score |", "| --- | ---: | ---: | ---: | ---: |"])
    for rs, d in hg["ood_unknown_variants"]["per_variant"].items():
        lines.append(
            f"| `{rs}` | {d['games']} | **{d['prometheus_win_rate']*100:.1f}%** | {d['prom_mean_score']:.1f} | {d['ppo_mean_score']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t_start = time.perf_counter()
    cache_dir = REPO / "benchmarks" / ".g1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cached(name: str, fn: Any) -> dict[str, Any]:
        p = cache_dir / f"{name}.json"
        if p.is_file():
            print(f"   [cache hit] {name}", flush=True)
            return json.loads(p.read_text(encoding="utf-8"))
        val = fn()
        p.write_text(json.dumps(val, indent=2, sort_keys=True), encoding="utf-8")
        return val

    # Run Hegemon first (fast, ~90s) then ARC-3 (~10s) then Scaled Hidden-Law (~2.5m)
    hg = _cached("hegemon", run_g1_hegemon_unknown_variant)
    a3 = _cached("arc3", run_g1_arc3)
    hl = _cached("hidden_law", run_g1_scaled_hidden_law)
    rep = {
        "protocol_version": "g1-real-transformer-v1",
        "is_real_transformer_comparison": True,
        "prometheus_commit": _git_sha(REPO),
        "hegemon_commit": _git_sha(HEGEMON_REPO),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "arc_agi_3": a3,
        "scaled_hidden_law": hl,
        "hegemon": hg,
    }
    (REPO / "benchmarks" / "g1_real_transformer_scorecard.json").write_text(
        json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPO / "benchmarks" / "g1_real_transformer_scorecard.md").write_text(
        format_g1_markdown(rep), encoding="utf-8"
    )
    for cf in cache_dir.glob("*.json"):
        cf.unlink(missing_ok=True)
    cache_dir.rmdir()
    print("Wrote benchmarks/g1_real_transformer_scorecard.{json,md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
