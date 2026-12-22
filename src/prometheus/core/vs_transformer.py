"""Head-to-head multi-domain scorecard: Prometheus (5 pillars + VSM) vs. Baseline / Transformer.

G0/G1 scientific-integrity guarantees (fixing Audit I-2, I-3, I-5, I-6, I-7, I-10, I-11, I-12):
  - **Honest baseline labelling (I-2):** Offline mode is explicitly tagged
    ``offline_heuristic_baseline`` (``is_real_transformer=False``). Only arms
    backed by a live neural/LLM transformer are tagged ``is_real_transformer=True``.
  - **Synthetic ARC self-test disclosure (I-3):** The synthetic DSL-generated ARC
    row is explicitly labelled ``synthetic_dsl_self_test=True`` and excluded from
    real transformer superiority claims (pass ``include_synthetic_arc=False`` for
    strict external scorecards).
  - **Equal-budget interactive Hidden-Law LLM arm (I-5):** When ``client`` is
    attached, the LLM gets the exact same experiment budget and multi-turn
    interactive ``combine``/``transform`` tool access as Prometheus, with full
    token and wall-clock accounting.
  - **Full Hegemon LLM agent (I-6) + frozen eval (I-12) + unified metric (I-11):**
    Live Hegemon LLM uses ``hegemon.llm.LLMAgent`` (full briefings & per-turn
    command lists); Prometheus runs with ``learn=False`` during evaluation; both
    arms are scored with ``prometheus.hegemon_adapter.metrics.hegemon_composite_score``.
  - **Independent VSM S3* proxy (I-7):** S3* receives the agent's internal
    confidence/utility proxy separately from the verified ground-truth score.
  - **95% bootstrap confidence intervals (I-10):** Every domain row reports
    bootstrap 95% CIs and paired difference CIs via ``prometheus.core.stats``.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

from ..harness.client import ModelClient
from ..lab.laws import LAW_NAMES
from ..lab.world import HiddenLawWorld
from .agent import CognitiveAgent
from .blanket import RestrictedWorld
from .inference import ExactBayesianBackend
from .memory import AssemblyMemory
from .stats import bootstrap_ci, paired_bootstrap_diff
from .transfer import StructuralAnalogyTransfer
from .vsm import UnitTelemetry, ViableSystemOrchestrator


def run_interactive_hidden_law_llm_episode(
    world: HiddenLawWorld,
    client: ModelClient,
    *,
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Equal-budget, multi-turn interactive tool-calling LLM episode on Hidden-Law Lab (I-5).

    The LLM receives the exact same Markov blanket (:class:`RestrictedWorld`),
    the exact same experiment budget, and interactive ``combine``/``transform``
    tool queries as :class:`CognitiveAgent`, with exact token and wall-clock
    accounting.
    """
    t0 = time.perf_counter()
    rw = RestrictedWorld(world)
    syms = list(rw.symbols)
    law_names = list(getattr(world, "law_names", LAW_NAMES))
    turn_cap = int(max_turns) if max_turns is not None else max(12, int(rw.budget) + 4)

    system_prompt = (
        "You are an interactive scientist discovering hidden algebraic laws of an unknown "
        f"finite algebra over symbols {syms}. Observations may be noisy. "
        "On each turn, reply ONLY with a single JSON object using one of three actions:\n"
        '  1) {"action": "combine", "a": "<sym>", "b": "<sym>"}  (costs '
        f"{rw.combine_cost})\n"
        '  2) {"action": "transform", "a": "<sym>"}  (costs '
        f"{rw.transform_cost})\n"
        '  3) {"action": "submit", "laws": {<law_name>: true|false, ...}}\n'
        f"Required law keys when submitting: {law_names}. "
        "Choose informative probes to resolve uncertainty before budget runs out."
    )
    history_lines: list[str] = []
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    claims: dict[str, bool] | None = None
    turns_used = 0
    probes_used = 0
    prompt_tokens = 0
    completion_tokens = 0
    parse_errors = 0

    for _ in range(turn_cap):
        turns_used += 1
        must_submit = rw.remaining < min(rw.combine_cost, rw.transform_cost)
        obs_text = "\n".join(history_lines[-40:]) if history_lines else "(none yet)"
        user_msg = (
            f"Budget remaining: {rw.remaining:.1f} / {rw.budget:.1f}\n"
            f"Observations so far ({len(history_lines)}):\n{obs_text}\n"
        )
        if must_submit:
            user_msg += "Budget exhausted. You MUST reply with action='submit' and all law booleans now."
        else:
            user_msg += "Choose your next probe ('combine' or 'transform') or 'submit'."

        req_msgs = [*messages, {"role": "user", "content": user_msg}]
        try:
            raw = client.chat_json(req_msgs)
            usage = getattr(client, "last_usage", None)
            if isinstance(usage, dict):
                prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        except Exception:
            parse_errors += 1
            if must_submit or parse_errors >= 3:
                break
            continue

        if not isinstance(raw, dict):
            parse_errors += 1
            if must_submit or parse_errors >= 3:
                break
            continue

        action = str(raw.get("action") or "").strip().lower()
        if action == "submit" or (isinstance(raw.get("laws"), dict) and not action):
            raw_laws = raw.get("laws") if isinstance(raw.get("laws"), dict) else raw
            claims = {k: bool(raw_laws.get(k, False)) for k in law_names}
            break
        if must_submit:
            # Accept direct dict of law booleans if the model omitted the wrapper
            if any(k in raw for k in law_names):
                claims = {k: bool(raw.get(k, False)) for k in law_names}
            break

        if action == "combine":
            a = str(raw.get("a", ""))
            b = str(raw.get("b", ""))
            if a in syms and b in syms and rw.remaining >= rw.combine_cost:
                res = rw.combine(a, b)
                probes_used += 1
                history_lines.append(f"op({a}, {b}) = {res}")
                continue
            history_lines.append(f"invalid combine({a!r}, {b!r}) or insufficient budget")
            parse_errors += 1
        elif action == "transform":
            a = str(raw.get("a", ""))
            if a in syms and rw.remaining >= rw.transform_cost:
                res = rw.transform(a)
                probes_used += 1
                history_lines.append(f"f({a}) = {res}")
                continue
            history_lines.append(f"invalid transform({a!r}) or insufficient budget")
            parse_errors += 1
        else:
            # Maybe the model directly returned the law dict
            if sum(1 for k in law_names if k in raw) >= len(law_names) // 2:
                claims = {k: bool(raw.get(k, False)) for k in law_names}
                break
            parse_errors += 1
            if parse_errors >= 3:
                break

    if claims is None:
        # Final forced submission call if loop ended without submitting
        try:
            final_msgs = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Final observations ({len(history_lines)}):\n"
                        + ("\n".join(history_lines[-50:]) if history_lines else "(none)")
                        + '\nReply ONLY with JSON: {"action": "submit", "laws": {...}}.'
                    ),
                },
            ]
            raw = client.chat_json(final_msgs)
            raw_laws = raw.get("laws") if isinstance(raw, dict) and isinstance(raw.get("laws"), dict) else raw
            if isinstance(raw_laws, dict):
                claims = {k: bool(raw_laws.get(k, False)) for k in law_names}
        except Exception:
            claims = None
    if claims is None:
        claims = {k: False for k in law_names}

    truth = world.ground_truth()
    acc = sum(1 for k, v in truth.items() if claims.get(k) == v) / max(1, len(truth))
    return {
        "accuracy": acc,
        "claims": claims,
        "probes_used": probes_used,
        "budget_spent": round(float(rw.budget - rw.remaining), 2),
        "turns_used": turns_used,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "parse_errors": parse_errors,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
    }


def _run_hidden_law_vs_autoregressive(
    *,
    seeds: Sequence[int] = tuple(range(300, 312)),
    budget: int = 35,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Compare equal-budget interactive LLM (or offline heuristic) vs. Prometheus."""
    mem = AssemblyMemory()
    warm_agent = CognitiveAgent(backend=ExactBayesianBackend(), memory=mem, transfer=StructuralAnalogyTransfer())
    for s in range(250, 256):
        w = HiddenLawWorld(s, budget=budget)
        warm_agent.run_episode(RestrictedWorld(w), learn=True)

    prom_agent = CognitiveAgent(backend=ExactBayesianBackend(), memory=mem, transfer=StructuralAnalogyTransfer())
    prom_accs: list[float] = []
    prom_confs: list[float] = []
    base_accs: list[float] = []
    prom_surp: list[float] = []
    prom_wall = 0.0
    base_wall = 0.0
    base_tokens = 0

    for s in seeds:
        w = HiddenLawWorld(int(s), budget=budget)
        truth = w.ground_truth()

        t0 = time.perf_counter()
        ep = prom_agent.run_episode(RestrictedWorld(w), learn=False)
        prom_wall += time.perf_counter() - t0
        p_ok = sum(1 for k, v in truth.items() if ep.claims.get(k) == v) / len(truth)
        prom_accs.append(p_ok)
        prom_confs.append(float(ep.metrics.mean_confidence))
        prom_surp.append(float(ep.metrics.mean_surprise))

        if client is not None:
            llm_ep = run_interactive_hidden_law_llm_episode(
                HiddenLawWorld(int(s), budget=budget),
                client,
            )
            base_accs.append(float(llm_ep["accuracy"]))
            base_wall += float(llm_ep["wall_clock_s"])
            base_tokens += int(llm_ep["total_tokens"])
        else:
            # Explicitly labelled offline heuristic baseline (NOT a transformer):
            # checks surface commutativity/idempotence on a fixed sample without Bayesian inference.
            t1 = time.perf_counter()
            rw = RestrictedWorld(HiddenLawWorld(int(s), budget=min(12, budget)))
            syms = rw.symbols
            rng = random.Random(int(s) + 999)
            sample_comm = True
            for _ in range(3):
                a, b = rng.choice(syms), rng.choice(syms)
                if rw.remaining >= 2 * rw.combine_cost:
                    if rw.combine(a, b) != rw.combine(b, a):
                        sample_comm = False
            sample_idem = rw.combine(syms[0], syms[0]) == syms[0] if rw.remaining >= rw.combine_cost else False
            guess = {
                "commutative": sample_comm,
                "associative": True,
                "has_identity": True,
                "has_inverses": False,
                "idempotent": sample_idem,
                "f_involutive": False,
                "f_homomorphism": False,
                "f_fixes_identity": True,
            }
            r_ok = sum(1 for k, v in truth.items() if guess.get(k) == v) / len(truth)
            base_wall += time.perf_counter() - t1
            base_accs.append(r_ok)

    n_ev = max(1, len(seeds))
    prom_ci = bootstrap_ci(prom_accs, seed=11)
    base_ci = bootstrap_ci(base_accs, seed=12)
    diff_ci = paired_bootstrap_diff(prom_accs, base_accs, seed=13)
    prom_score = round(sum(prom_accs) / n_ev, 4)
    raw_score = round(sum(base_accs) / n_ev, 4)
    return {
        "domain": "hidden_law",
        "metric": "law_accuracy",
        "n_tasks": len(seeds),
        "baseline_kind": "real_llm_transformer" if client is not None else "offline_heuristic",
        "is_real_transformer": client is not None,
        "heuristic_score": None if client is not None else raw_score,
        "autoregressive_score": raw_score,
        "prometheus_score": prom_score,
        "delta": round(prom_score - raw_score, 4),
        "prometheus_ci_95": [round(prom_ci.ci_lo, 4), round(prom_ci.ci_hi, 4)],
        "baseline_ci_95": [round(base_ci.ci_lo, 4), round(base_ci.ci_hi, 4)],
        "paired_diff_ci_95": [round(diff_ci.ci_lo, 4), round(diff_ci.ci_hi, 4)],
        "paired_p_value": diff_ci.p_value,
        "proxy_score": round(sum(prom_confs) / n_ev, 4),
        "mean_surprise": round(sum(prom_surp) / n_ev, 4),
        "compute": {
            "prometheus_wall_s": round(prom_wall, 4),
            "baseline_wall_s": round(base_wall, 4),
            "baseline_tokens": base_tokens,
        },
    }


def _make_hegemon_llm_backend(client: ModelClient) -> Any:
    """Wrap a Prometheus :class:`ModelClient` into ``hegemon.llm.CallableBackend`` (I-6)."""
    from hegemon.llm import CallableBackend

    def _call(system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        del schema
        raw = client.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        return raw if isinstance(raw, dict) else {"actions": [{"type": "end_turn"}], "rationale": ""}

    return CallableBackend(_call)


def _run_hegemon_vs_autoregressive(
    *,
    seeds: Sequence[int] = (300, 301, 302, 303),
    rulesets: Sequence[str] = ("micro",),
    opponent: str = "builder",
    max_turns: int = 30,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Compare Hegemon full LLMAgent (or offline random heuristic) vs. Prometheus (learn=False)."""
    try:
        import hegemon
    except ImportError:
        return {
            "domain": "hegemon",
            "metric": "composite_score",
            "skipped": True,
            "reason": "hegemon wheel not installed",
            "baseline_kind": "real_llm_transformer" if client is not None else "offline_heuristic",
            "is_real_transformer": client is not None,
            "autoregressive_score": 0.0,
            "prometheus_score": 0.0,
            "delta": 0.0,
        }

    from hegemon.audit import resolve_ruleset_dir

    from ..hegemon_adapter import (
        HEGEMON_TOOL_TEMPLATES,
        HegemonCognitiveAgent,
        HegemonParams,
        LoadedHegemonHarness,
        RestrictedHegemonWorld,
        StrategicAssemblyMemory,
        hegemon_composite_score,
        run_hegemon_episode,
    )
    from ..hegemon_adapter.runner import _composite_episode_score

    prom_har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(
            use_mcts=True,
            simulations=24,
            determinisations=2,
            rollout_turns=3,
            use_tool_hook=True,
            transfer_enabled=True,
        ),
        tool_source=HEGEMON_TOOL_TEMPLATES["balanced_tactician"],
    )

    mem = StrategicAssemblyMemory(prom_har.memory_params)
    prom_agent = HegemonCognitiveAgent(harness=prom_har, memory=mem, rng_seed=0)

    def _run_baseline_episode(seed: int, ruleset: str) -> tuple[float, int]:
        rdir = resolve_ruleset_dir(ruleset)
        eff_fixes = list(hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1).all_fix_flags())
        raw_env = hegemon.RawEnv(
            rdir,
            ["agent", opponent],
            seed=int(seed),
            max_turns=int(max_turns),
            fixes=eff_fixes,
            record_actions=False,
        )
        tokens_used = 0
        if client is not None:
            # I-6 fix: use Hegemon's own full LLMAgent with full briefings & per-turn commands
            from hegemon.llm import LLMAgent

            llm_agent = LLMAgent(_make_hegemon_llm_backend(client), detail="standard")
            guard = 0
            while not raw_env.done() and guard < int(max_turns) * 4 + 10:
                active = raw_env.agent()
                if active is None:
                    break
                if active == 0:
                    llm_agent.play_turn(raw_env, player=0)
                guard += 1
            tokens_used = int(getattr(llm_agent, "total_prompt_tokens", 0)) + int(
                getattr(llm_agent, "total_completion_tokens", 0)
            )
        else:
            # Explicitly labelled offline random legal-move heuristic (NOT a transformer)
            view = RestrictedHegemonWorld(raw_env, player=0, max_turns=int(max_turns))
            rng = random.Random(int(seed) + 77)
            steps = 0
            while not view.done and steps < int(max_turns) * 20:
                if view.active_agent != view.player:
                    break
                legal = view.legal_actions()
                if not legal:
                    break
                non_disband = [a for a in legal if a.get("type") != "disband"] or legal
                view.step_action(rng.choice(non_disband))
                steps += 1

        sc = int(raw_env.score(0))
        opp_sc = int(raw_env.score(1))
        winners_raw = raw_env.winners()
        winners = [int(w) for w in winners_raw] if winners_raw is not None else []
        won = 0 in winners and len(winners) == 1
        alive = bool(raw_env.alive(0))
        leading = bool(alive and sc > opp_sc)
        return (
            hegemon_composite_score(
                won=won,
                leading=leading,
                alive=alive,
                score=sc,
                opponent_max_score=opp_sc,
            ),
            tokens_used,
        )

    raw_scores: list[float] = []
    prom_scores: list[float] = []
    prom_confs: list[float] = []
    surp_vals: list[float] = []
    prom_wall = 0.0
    base_wall = 0.0
    base_tokens = 0

    for idx, s in enumerate(seeds):
        rs = rulesets[idx % len(rulesets)]
        t0 = time.perf_counter()
        b_sc, b_tok = _run_baseline_episode(int(s), rs)
        base_wall += time.perf_counter() - t0
        base_tokens += b_tok
        raw_scores.append(b_sc)

        t1 = time.perf_counter()
        # I-12 fix: frozen memory (learn=False) during evaluation
        p_ep = run_hegemon_episode(
            prom_agent,
            seed=int(s),
            ruleset=rs,
            opponent=opponent,
            max_turns=max_turns,
            record_actions=False,
            learn=False,
        )
        prom_wall += time.perf_counter() - t1
        prom_scores.append(_composite_episode_score(p_ep))
        prom_confs.append(float(p_ep.essential_metrics.mean_confidence))
        surp_vals.append(float(p_ep.essential_metrics.mean_surprise))

    n = max(1, len(seeds))
    prom_ci = bootstrap_ci(prom_scores, seed=21)
    base_ci = bootstrap_ci(raw_scores, seed=22)
    diff_ci = paired_bootstrap_diff(prom_scores, raw_scores, seed=23)
    raw_sc = round(sum(raw_scores) / n, 4)
    prom_sc = round(sum(prom_scores) / n, 4)
    return {
        "domain": "hegemon",
        "metric": "composite_score",
        "n_tasks": len(seeds),
        "baseline_kind": "real_llm_transformer" if client is not None else "offline_heuristic",
        "is_real_transformer": client is not None,
        "heuristic_score": None if client is not None else raw_sc,
        "autoregressive_score": raw_sc,
        "prometheus_score": prom_sc,
        "delta": round(prom_sc - raw_sc, 4),
        "prometheus_ci_95": [round(prom_ci.ci_lo, 4), round(prom_ci.ci_hi, 4)],
        "baseline_ci_95": [round(base_ci.ci_lo, 4), round(base_ci.ci_hi, 4)],
        "paired_diff_ci_95": [round(diff_ci.ci_lo, 4), round(diff_ci.ci_hi, 4)],
        "paired_p_value": diff_ci.p_value,
        "proxy_score": round(sum(prom_confs) / n, 4),
        "motifs_learned": len(mem.motifs),
        "mean_surprise": round(sum(surp_vals) / n, 4),
        "eval_learn_frozen": True,
        "compute": {
            "prometheus_wall_s": round(prom_wall, 4),
            "baseline_wall_s": round(base_wall, 4),
            "baseline_tokens": base_tokens,
        },
    }


def _run_arc3_vs_autoregressive(
    *,
    seeds: Sequence[int] = tuple(range(2000, 2012)),
    ood_permute: bool = True,
    client: ModelClient | None = None,
) -> dict[str, Any]:
    """Compare Interactive ARC-AGI-3 unknown-rule games: live LLM (or heuristic) vs. Prometheus."""
    from ..arc3_adapter import (
        ARC3_FAMILIES,
        Arc3ActiveInferenceAgent,
        Arc3Game,
        Arc3MechanicMemory,
        InteractiveArc3LLMArm,
        RestrictedArc3Env,
    )

    prom_mem = Arc3MechanicMemory()
    warm = Arc3ActiveInferenceAgent(memory=prom_mem, rng_seed=0)
    for ws in range(900, 906):
        warm.play(RestrictedArc3Env(Arc3Game(ws, permute_colors=True, permute_controls=True)), learn=True)

    llm_arm = InteractiveArc3LLMArm(client) if client is not None else None
    prom_wins: list[float] = []
    base_wins: list[float] = []
    prom_wall = 0.0
    base_wall = 0.0
    base_tokens = 0

    for s in seeds:
        fam = ARC3_FAMILIES[int(s) % len(ARC3_FAMILIES)]
        g_pr = Arc3Game(int(s), family=fam, permute_colors=ood_permute, permute_controls=ood_permute)
        t0 = time.perf_counter()
        r_pr = Arc3ActiveInferenceAgent(memory=prom_mem, rng_seed=int(s)).play(
            RestrictedArc3Env(g_pr), learn=False
        )
        prom_wall += time.perf_counter() - t0
        prom_wins.append(1.0 if r_pr["won"] else 0.0)

        g_ba = Arc3Game(int(s), family=fam, permute_colors=ood_permute, permute_controls=ood_permute)
        if llm_arm is not None:
            tok_before = (
                int(client.usage_snapshot()["total_tokens"])
                if client is not None and hasattr(client, "usage_snapshot")
                else 0
            )
            t1 = time.perf_counter()
            r_ba = llm_arm.play(RestrictedArc3Env(g_ba))
            base_wall += time.perf_counter() - t1
            tok_after = (
                int(client.usage_snapshot()["total_tokens"])
                if client is not None and hasattr(client, "usage_snapshot")
                else 0
            )
            base_tokens += max(
                int(r_ba.get("total_tokens", 0)),
                max(0, tok_after - tok_before),
            )
            base_wins.append(1.0 if r_ba["won"] else 0.0)
        else:
            # Offline heuristic (random legal actions — NOT a transformer)
            t1 = time.perf_counter()
            env = RestrictedArc3Env(g_ba)
            rng = random.Random(int(s) + 333)
            fr = env.observe()
            while not fr.done:
                fr = env.step(rng.choice(env.available_actions))
            base_wall += time.perf_counter() - t1
            base_wins.append(1.0 if fr.won else 0.0)

    n = max(1, len(seeds))
    prom_ci = bootstrap_ci(prom_wins, seed=51)
    base_ci = bootstrap_ci(base_wins, seed=52)
    diff_ci = paired_bootstrap_diff(prom_wins, base_wins, seed=53)
    prom_sc = round(sum(prom_wins) / n, 4)
    raw_sc = round(sum(base_wins) / n, 4)
    return {
        "domain": "arc_agi_3",
        "regime": "ood_permuted_colors_controls" if ood_permute else "in_distribution",
        "metric": "win_rate",
        "n_tasks": len(seeds),
        "baseline_kind": "real_llm_transformer" if client is not None else "offline_heuristic",
        "is_real_transformer": client is not None,
        "heuristic_score": None if client is not None else raw_sc,
        "autoregressive_score": raw_sc,
        "prometheus_score": prom_sc,
        "delta": round(prom_sc - raw_sc, 4),
        "prometheus_ci_95": [round(prom_ci.ci_lo, 4), round(prom_ci.ci_hi, 4)],
        "baseline_ci_95": [round(base_ci.ci_lo, 4), round(base_ci.ci_hi, 4)],
        "paired_diff_ci_95": [round(diff_ci.ci_lo, 4), round(diff_ci.ci_hi, 4)],
        "paired_p_value": diff_ci.p_value,
        "significant": diff_ci.significant,
        "eval_learn_frozen": True,
        "compute": {
            "prometheus_wall_s": round(prom_wall, 4),
            "baseline_wall_s": round(base_wall, 4),
            "baseline_tokens": base_tokens,
        },
    }


def run_vs_transformer_scorecard(
    *,
    include_hegemon: bool = True,
    include_translation: bool = True,
    include_synthetic_arc: bool = True,
    include_arc3: bool = False,
    arc3_ood: bool = True,
    arc3_seeds: Sequence[int] = tuple(range(2000, 2012)),
    client: ModelClient | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the unified Prometheus vs. Baseline/Transformer scorecard (honestly labelled)."""
    vsm = ViableSystemOrchestrator()
    rows: list[dict[str, Any]] = []
    step = 0
    is_live = client is not None
    t_all = time.perf_counter()
    tok_start = (
        int(client.usage_snapshot()["total_tokens"])
        if client is not None and hasattr(client, "usage_snapshot")
        else 0
    )

    # 1. Hidden-Law Lab
    hl = _run_hidden_law_vs_autoregressive(client=client)
    rows.append(hl)
    vsm.step(
        UnitTelemetry(
            unit_id="s1_hidden_law",
            step_idx=step,
            strategy_mode="exact_bayesian_mdl",
            verified_score=hl["prometheus_score"],
            # I-7 fix: independent proxy score (agent confidence), not copy of verified_score
            proxy_score=hl.get("proxy_score"),
            mean_surprise=hl.get("mean_surprise", 0.0),
            domain="hidden_law",
        )
    )
    step += 1

    # 2. Synthetic ARC DSL Self-Test (I-3: explicitly tagged, excluded from real transformer claims)
    if include_synthetic_arc:
        from ..arc_adapter.benchmark import run_arc_benchmark

        arc_rep = run_arc_benchmark(
            train_seeds=tuple(range(100, 116)),
            eval_seeds=tuple(range(200, 216)),
            client=client,
        )
        arc_row = {
            "domain": "arc_agi",
            "display_label": "synthetic_dsl_self_test",
            "synthetic_dsl_self_test": True,
            "exclude_from_transformer_claims": True,
            "metric": "exact_match",
            "n_tasks": arc_rep["n_eval_tasks"],
            "baseline_kind": "real_llm_transformer" if is_live else "offline_heuristic",
            "is_real_transformer": is_live,
            "heuristic_score": None if is_live else arc_rep["autoregressive_exact_rate"],
            "autoregressive_score": arc_rep["autoregressive_exact_rate"],
            "prometheus_score": arc_rep["prometheus_transfer_exact_rate"],
            "delta": arc_rep["exact_gain_over_autoregressive"],
            "prometheus_ci_95": arc_rep["prometheus_ci_95"],
            "baseline_ci_95": arc_rep["baseline_ci_95"],
            "paired_diff_ci_95": arc_rep["paired_diff_ci_95"],
            "paired_p_value": arc_rep["paired_p_value"],
            "significant": arc_rep["significant"],
            "compute": arc_rep["compute"],
            "transfer_speedup_x": arc_rep["transfer_search_speedup_x"],
            "analogy_hit_rate": arc_rep["prometheus_transfer_analogy_hit_rate"],
        }
        rows.append(arc_row)
        vsm.step(
            UnitTelemetry(
                unit_id="s1_arc_dsl_selftest",
                step_idx=step,
                strategy_mode="mdl_hofstadter_dsl",
                verified_score=arc_row["prometheus_score"],
                proxy_score=arc_row.get("analogy_hit_rate", arc_row["prometheus_score"]),
                domain="arc_agi",
            )
        )
        step += 1

    # 2b. Interactive ARC-AGI-3 (real unknown-rule interactive games)
    if include_arc3:
        arc3_row = _run_arc3_vs_autoregressive(
            seeds=arc3_seeds,
            ood_permute=arc3_ood,
            client=client,
        )
        rows.append(arc3_row)
        vsm.step(
            UnitTelemetry(
                unit_id="s1_arc_agi_3",
                step_idx=step,
                strategy_mode="active_inference_world_model",
                verified_score=arc3_row["prometheus_score"],
                proxy_score=arc3_row["prometheus_score"],
                domain="arc_agi_3",
            )
        )
        step += 1

    # 3. Hegemon Strategy Game
    if include_hegemon:
        heg = _run_hegemon_vs_autoregressive(client=client)
        if not heg.get("skipped"):
            rows.append(heg)
            vsm.step(
                UnitTelemetry(
                    unit_id="s1_hegemon",
                    step_idx=step,
                    strategy_mode="active_inference_mcts",
                    verified_score=heg["prometheus_score"],
                    proxy_score=heg.get("proxy_score"),
                    mean_surprise=heg.get("mean_surprise", 0.0),
                    domain="hegemon",
                )
            )
            step += 1

    # 4. Structural Translation
    if include_translation:
        try:
            from ..translation_adapter.benchmark import run_translation_benchmark

            tr_rep = run_translation_benchmark(client=client)
            tr_row = {
                "domain": "translation",
                "metric": "exact_match",
                "n_tasks": tr_rep["n_eval_sentences"],
                "baseline_kind": "real_llm_transformer" if is_live else "offline_heuristic",
                "is_real_transformer": is_live,
                "heuristic_score": None if is_live else tr_rep["autoregressive_exact_rate"],
                "autoregressive_score": tr_rep["autoregressive_exact_rate"],
                "prometheus_score": tr_rep["prometheus_transfer_exact_rate"],
                "delta": tr_rep["exact_gain_over_autoregressive"],
                "prometheus_ci_95": tr_rep["prometheus_ci_95"],
                "baseline_ci_95": tr_rep["baseline_ci_95"],
                "paired_diff_ci_95": tr_rep["paired_diff_ci_95"],
                "paired_p_value": tr_rep["paired_p_value"],
                "significant": tr_rep["significant"],
                "compute": tr_rep["compute"],
                "token_accuracy": tr_rep["prometheus_transfer_token_acc"],
            }
            rows.append(tr_row)
            vsm.step(
                UnitTelemetry(
                    unit_id="s1_translation",
                    step_idx=step,
                    strategy_mode="mdl_grammar_analogy",
                    verified_score=tr_row["prometheus_score"],
                    proxy_score=tr_row.get("token_accuracy"),
                    domain="translation",
                )
            )
        except ImportError:
            pass

    n_dom = max(1, len(rows))
    mean_raw = round(sum(r["autoregressive_score"] for r in rows) / n_dom, 4)
    mean_prom = round(sum(r["prometheus_score"] for r in rows) / n_dom, 4)
    wins = sum(1 for r in rows if r["prometheus_score"] > r["autoregressive_score"])
    tok_end = (
        int(client.usage_snapshot()["total_tokens"])
        if client is not None and hasattr(client, "usage_snapshot")
        else 0
    )
    total_prom_wall = round(sum(float((r.get("compute") or {}).get("prometheus_wall_s", 0.0)) for r in rows), 4)
    total_base_wall = round(sum(float((r.get("compute") or {}).get("baseline_wall_s", 0.0)) for r in rows), 4)
    total_base_toks = max(
        sum(int((r.get("compute") or {}).get("baseline_tokens", 0)) for r in rows),
        max(0, tok_end - tok_start),
    )

    scorecard = {
        "benchmark": "prometheus_vs_autoregressive_transformer" if is_live else "prometheus_vs_offline_heuristic",
        "mode": "live_llm_transformer" if is_live else "offline_heuristic_baseline",
        "is_real_transformer_comparison": is_live,
        "model_id": getattr(client, "model_id", None) if is_live else None,
        "domains_evaluated": len(rows),
        "prometheus_domain_wins": wins,
        "mean_autoregressive_score": mean_raw,
        "mean_heuristic_score": None if is_live else mean_raw,
        "mean_prometheus_score": mean_prom,
        "mean_gain": round(mean_prom - mean_raw, 4),
        "compute_summary": {
            "total_wall_s": round(time.perf_counter() - t_all, 4),
            "prometheus_wall_s": total_prom_wall,
            "baseline_wall_s": total_base_wall,
            "baseline_tokens": total_base_toks,
        },
        "domains": rows,
        "vsm_summary": vsm.summary(),
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scorecard


def render_vs_transformer_markdown(scorecard: dict[str, Any]) -> str:
    is_real = bool(scorecard.get("is_real_transformer_comparison", False))
    base_col = "Transformer LLM" if is_real else "Offline Heuristic"
    lines = [
        "# Prometheus (Ashby/Beer/Friston/Good/Hofstadter) vs. Pure Autoregressive Baseline",
        "",
    ]
    if not is_real:
        lines.extend(
            [
                "> **Notice (G0 Honest Baseline Label):** This run executed in `offline_heuristic_baseline` mode "
                "(no neural transformer attached). Baseline numbers are deterministic heuristics and MUST NOT "
                "be cited as a transformer comparison. See G1 reports for real neural/LLM transformer arms.",
                "",
            ]
        )
    lines.extend(
        [
            f"- **Mode:** `{scorecard.get('mode', 'offline_heuristic_baseline')}` (`is_real_transformer_comparison={is_real}`)",
            f"- **Domains Won by Prometheus:** `{scorecard.get('prometheus_domain_wins', 0)}/{scorecard.get('domains_evaluated', 0)}`",
            f"- **Mean Score:** {base_col} `{scorecard.get('mean_autoregressive_score', 0.0):.1%}` vs. "
            f"Prometheus `{scorecard.get('mean_prometheus_score', 0.0):.1%}` "
            f"(`{scorecard.get('mean_gain', 0.0) * 100:+.1f}%`)",
            "",
            f"| Domain | Metric | Tasks | {base_col} (95% CI) | Prometheus (95% CI) | Gain (p-val) | Compute | Notes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in scorecard.get("domains") or []:
        notes = []
        if row.get("synthetic_dsl_self_test"):
            notes.append("synthetic DSL self-test (excluded from transformer claims)")
        if row.get("regime"):
            notes.append(str(row["regime"]))
        b_ci = row.get("baseline_ci_95")
        p_ci = row.get("prometheus_ci_95")
        b_str = f"{row['autoregressive_score'] * 100:.1f}%" + (
            f" [{b_ci[0]*100:.1f}%, {b_ci[1]*100:.1f}%]" if b_ci else ""
        )
        p_str = f"{row['prometheus_score'] * 100:.1f}%" + (
            f" [{p_ci[0]*100:.1f}%, {p_ci[1]*100:.1f}%]" if p_ci else ""
        )
        pv = row.get("paired_p_value")
        g_str = f"{row['delta'] * 100:+.1f}%" + (f" (p={pv:.3f})" if pv is not None else "")
        comp = row.get("compute") or {}
        c_parts = []
        if comp:
            c_parts.append(f"P:{comp.get('prometheus_wall_s', 0):.1f}s / B:{comp.get('baseline_wall_s', 0):.1f}s")
            if comp.get("baseline_tokens", 0):
                c_parts.append(f"{comp['baseline_tokens']:,} tok")
        lines.append(
            f"| `{row['domain']}` | `{row['metric']}` | {row.get('n_tasks', 0)} | "
            f"{b_str} | {p_str} | {g_str} | {', '.join(c_parts) or '-'} | {'; '.join(notes) or '-'} |"
        )
    cs = scorecard.get("compute_summary") or {}
    if cs:
        lines.append(
            f"\n- **Compute Accounting:** total `{cs.get('total_wall_s', 0):.2f}s` "
            f"(Prometheus `{cs.get('prometheus_wall_s', 0):.2f}s`, Baseline `{cs.get('baseline_wall_s', 0):.2f}s`, "
            f"Baseline tokens `{cs.get('baseline_tokens', 0):,}`)."
        )
    vsm = scorecard.get("vsm_summary") or {}
    lines.extend(
        [
            "",
            f"- **Beer VSM (S1–S5):** `{len(vsm.get('units') or {})}` S1 units, "
            f"`{vsm.get('s2_oscillations_damped', 0)}` S2 oscillations damped, "
            f"`{vsm.get('s3_star_audits_run', 0)}` S3* audits (`{vsm.get('s3_star_goodhart_flags', 0)}` Goodhart flags), "
            f"`{vsm.get('s4_shifts_detected', 0)}` S4 shifts, `{vsm.get('s5_vetoes', 0)}` S5 vetoes.",
        ]
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "render_vs_transformer_markdown",
    "run_interactive_hidden_law_llm_episode",
    "run_vs_transformer_scorecard",
]
