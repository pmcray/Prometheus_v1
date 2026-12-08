"""Closed-loop Stage-2 Ultraintelligence Cognitive Agent for Hegemon.

Integrates all five Prometheus v1 pillars strictly behind Hegemon's fog-of-war
Markov blanket (:class:`RestrictedHegemonWorld`):

1. **Immutable Markov Blanket** (:class:`RestrictedHegemonWorld`): fogged
   observations & legal actions only (no god-view, no ruleset-hash peeking).
2. **Friston Active Inference** (:class:`StrategicActiveInference`): exact
   Bayesian posterior over ``8 × 5 = 40`` hidden ``(variant_regime, opponent)``
   hypotheses, Bayesian surprise tracking, changepoint forgetting, and EFE
   role prioritisation.
3. **Good's MDL Memory** (:class:`StrategicAssemblyMemory`): compresses
   experienced campaigns into structural motifs; strictly read-only
   (``learn=False``) during held-out audit evaluation.
4. **Hofstadter Analogy Transfer** (:class:`StrategicAnalogyTransfer`):
   cross-variant prior & role-boost transfer with anti-dogmatism surprise veto.
5. **Ashby Ultrastability & Sandboxed Tools**: emits :class:`EssentialMetrics`
   for :class:`HomeostaticMonitor`, optionally invokes sandboxed
   ``harness/tools/strategy.py`` via ``sandbox.run()``, and optionally consults
   a local vLLM :class:`ModelClient`.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from ..core.blanket import EssentialMetrics
from ..core.harness_loader import run_harness_tool
from ..harness.client import ModelClient, ModelClientError
from .blanket import (
    RestrictedHegemonWorld,
    StrategicObservation,
    StrategicWorldView,
    classify_action_role,
    extract_strategic_observation,
)
from .harness import HEGEMON_PROMPT_TEMPLATES, LoadedHegemonHarness
from .inference import (
    STRATEGIC_ROLES,
    StrategicActiveInference,
    StrategicBelief,
)
from .memory import StrategicAssemblyMemory, extract_structural_signature
from .transfer import StrategicAnalogyTransfer


@dataclass(frozen=True)
class HegemonEpisodeResult:
    """Outcome and essential-variable telemetry for one Hegemon episode."""

    seed: int
    ruleset: str
    opponent: str
    score: int
    opponent_max_score: int
    won: bool
    leading: bool
    alive: bool
    turns: int
    actions_taken: int
    final_belief: StrategicBelief
    essential_metrics: EssentialMetrics
    transfer_hints_used: int = 0
    transfer_vetoes: int = 0
    changepoints_detected: int = 0
    mdl_action: str = "read_only"
    mdl_gain_bits: float = 0.0
    sandbox_errors: int = 0
    llm_calls: int = 0
    save_json: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "ruleset": self.ruleset,
            "opponent": self.opponent,
            "score": self.score,
            "opponent_max_score": self.opponent_max_score,
            "won": self.won,
            "leading": self.leading,
            "alive": self.alive,
            "turns": self.turns,
            "actions_taken": self.actions_taken,
            "map_regime": self.final_belief.map_regime,
            "map_opponent": self.final_belief.map_opponent,
            "mean_confidence": round(self.final_belief.mean_confidence, 4),
            "final_entropy_bits": round(self.final_belief.entropy_bits, 4),
            "mean_surprise": round(self.essential_metrics.mean_surprise, 4),
            "max_surprise": round(self.essential_metrics.max_surprise, 4),
            "budget_fraction": round(self.essential_metrics.budget_fraction, 4),
            "transfer_hints_used": self.transfer_hints_used,
            "transfer_vetoes": self.transfer_vetoes,
            "changepoints_detected": self.changepoints_detected,
            "mdl_action": self.mdl_action,
            "sandbox_errors": self.sandbox_errors,
            "llm_calls": self.llm_calls,
        }


class HegemonCognitiveAgent:
    """Stage-2 Prometheus cognitive agent operating strictly across ``StrategicWorldView``."""

    def __init__(
        self,
        *,
        harness: LoadedHegemonHarness | None = None,
        memory: StrategicAssemblyMemory | None = None,
        client: ModelClient | None = None,
        rng_seed: int = 0,
    ) -> None:
        self.harness = harness or LoadedHegemonHarness()
        self.memory = memory if memory is not None else StrategicAssemblyMemory(self.harness.memory_params)
        self.client = client
        self.rng_seed = int(rng_seed)
        self.inference = StrategicActiveInference(self.harness.hegemon_params)
        self.transfer = StrategicAnalogyTransfer(self.harness.hegemon_params)

    def _consult_llm_advisor(
        self,
        view: StrategicWorldView,
        belief: StrategicBelief,
    ) -> str | None:
        if self.client is None:
            return None
        sys_prompt = self.harness.prompts.get(
            "hegemon_advisor", HEGEMON_PROMPT_TEMPLATES["hegemon_advisor"]
        )
        brief = view.briefing("short")
        user_msg = (
            f"Current posterior belief: {json.dumps(belief.to_summary_dict())}\n\n"
            f"Briefing:\n{brief}\n"
        )
        try:
            resp = self.client.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=160,
                temperature=0.0,
            )
            txt = str(resp).strip()
            start, end = txt.find("{"), txt.rfind("}")
            if start != -1 and end > start:
                obj = json.loads(txt[start : end + 1])
                role = str(obj.get("priority_role", ""))
                if role in STRATEGIC_ROLES:
                    return role
        except (ModelClientError, json.JSONDecodeError, ValueError, KeyError):
            return None
        return None

    def _pick_legal_action_by_role(
        self,
        legal: Sequence[dict[str, Any]],
        role_scores: dict[str, float],
        rng: random.Random,
    ) -> dict[str, Any]:
        """Select the highest-priority non-disband legal JSON action."""
        candidates = [a for a in legal if a.get("type") != "disband"] or list(legal)
        non_end = [a for a in candidates if a.get("type") != "end_turn"]
        pool = non_end if non_end else candidates

        best_score = -1e18
        best_act = pool[0]
        for act in pool:
            atype = str(act.get("type", ""))
            role = classify_action_role(act)
            sc = float(role_scores.get(role, 0.5))
            # Mild deterministic tie-break jitter for exploration diversity
            if atype == "found_city":
                sc += 0.35
            elif atype == "skip":
                sc -= 0.45
            sc += rng.uniform(0.0, 0.03)
            if sc > best_score:
                best_score = sc
                best_act = act
        return best_act

    def play_view(
        self,
        view: StrategicWorldView,
        *,
        episode_seed: int = 0,
        max_actions_per_turn: int = 40,
    ) -> dict[str, Any]:
        """Play one complete Hegemon episode strictly across the Markov blanket.

        Returns internal cognitive telemetry (belief, essential_metrics,
        role_usage, history) without touching any host-only ground truth.
        """
        hp = self.harness.hegemon_params
        rng = random.Random(self.rng_seed * 1000003 + int(episode_seed))
        self.inference.reset()
        history: list[StrategicObservation] = []
        role_usage: dict[str, float] = {r: 0.0 for r in STRATEGIC_ROLES}

        last_obs_turn = -1
        prev_obs: StrategicObservation | None = None
        actions_taken = 0
        turns_observed = 0
        transfer_hints_used = 0
        transfer_vetoes = 0
        sandbox_errors = 0
        llm_calls = 0

        role_scores: dict[str, float] = {r: 1.0 for r in STRATEGIC_ROLES}
        prefer_mcts = bool(hp.use_mcts)
        turn_action_count = 0
        turn_mcts_count = 0

        while not view.done:
            if view.active_agent != view.player:
                break
            cur_turn = view.turn
            if cur_turn != last_obs_turn:
                last_obs_turn = cur_turn
                turn_action_count = 0
                turn_mcts_count = 0
                raw_obs = view.observation()
                s_obs = extract_strategic_observation(raw_obs, view.player, prev=prev_obs)
                prev_obs = s_obs
                history.append(s_obs)
                turns_observed += 1

                # 1. Friston Bayesian belief update + surprise
                self.inference.observe(s_obs)
                bel = self.inference.belief()
                mean_s, max_s = self.inference.surprise_stats()

                # 2. Hofstadter structural transfer (with anti-dogmatism surprise veto)
                boosts: dict[str, float] = {}
                hint = self.transfer.propose_transfer(
                    belief=bel,
                    history=history,
                    memory=self.memory,
                    mean_surprise=mean_s,
                    max_surprise=max_s,
                )
                if hint is not None:
                    if hint.vetoed_by_surprise:
                        transfer_vetoes += 1
                    else:
                        transfer_hints_used += 1
                        self.inference.blend_prior(
                            prior_regime_probs=hint.prior_regime_probs,
                            prior_opponent_probs=hint.prior_opponent_probs,
                            weight=min(hp.prior_blend, 0.25 * hint.confidence),
                        )
                        boosts = dict(hint.role_prior_boosts)
                        for pr in hint.probe_roles:
                            boosts[pr] = boosts.get(pr, 0.0) + 0.35

                # 3. Friston EFE role scoring
                efe_scores = self.inference.score_roles(s_obs, role_boosts=boosts)
                role_scores = {s.role: s.priority for s in efe_scores}
                prefer_mcts = bool(hp.use_mcts)

                # 4. Optional local vLLM strategic advisor on high entropy
                if (
                    hp.use_llm_advisor
                    and self.client is not None
                    and llm_calls < hp.max_llm_calls_per_episode
                    and bel.entropy_bits >= hp.llm_entropy_trigger_bits
                ):
                    llm_calls += 1
                    adv_role = self._consult_llm_advisor(view, bel)
                    if adv_role is not None:
                        role_scores[adv_role] = role_scores.get(adv_role, 1.0) + 1.5

                # 5. Optional sandboxed Python strategy hook (harness/tools/strategy.py)
                if hp.use_tool_hook and self.harness.tool_source:
                    t_in = {
                        "observation": s_obs.to_summary_dict(),
                        "belief": bel.to_summary_dict(),
                        "role_scores": dict(role_scores),
                    }
                    tres = run_harness_tool(self.harness.tool_source, t_in)
                    if tres.error:
                        sandbox_errors += 1
                    elif isinstance(tres.return_value, dict):
                        new_rs = tres.return_value.get("role_scores")
                        if isinstance(new_rs, dict):
                            for k, v in new_rs.items():
                                if k in STRATEGIC_ROLES and isinstance(v, (int, float)) and not isinstance(v, bool):
                                    role_scores[k] = max(0.05, min(25.0, float(v)))
                        if isinstance(tres.return_value.get("prefer_mcts"), bool):
                            prefer_mcts = bool(tres.return_value["prefer_mcts"]) and bool(hp.use_mcts)

            # Decide one legal action for the current actor
            turn_action_count += 1
            if turn_action_count > max_actions_per_turn:
                view.step_action({"type": "end_turn"})
                actions_taken += 1
                continue

            actor = view.actor()
            # Fast tactical Rust MCTS on unit/city actors when enabled & within cap
            if (
                prefer_mcts
                and actor is not None
                and actor[0] in ("unit", "city")
                and turn_mcts_count < hp.mcts_actor_cap
            ):
                # Check if founding a city is immediately legal & top-priority for settlers
                legal = view.legal_actions()
                found_acts = [a for a in legal if a.get("type") == "found_city"]
                if found_acts and role_scores.get("found_city", 0.0) >= 1.8 and (prev_obs is None or prev_obs.own_cities < 4):
                    view.step_action(found_acts[0])
                    role_usage["found_city"] += 1.0
                    actions_taken += 1
                    continue
                turn_mcts_count += 1
                mcts_seed = rng.randrange(0, 2**31)
                verb, _ = view.mcts_choose_verb(
                    simulations=hp.simulations,
                    determinisations=hp.determinisations,
                    rollout_turns=hp.rollout_turns,
                    c_puct=hp.c_puct,
                    max_depth=hp.max_depth,
                    forbid_disband=hp.forbid_disband,
                    seed=mcts_seed,
                )
                view.step_verb(verb)
                top_role = max(role_scores, key=lambda r: role_scores[r])
                role_usage[top_role] += 1.0
                actions_taken += 1
                continue

            legal = view.legal_actions()
            if not legal:
                view.step_action({"type": "end_turn"})
                actions_taken += 1
                continue
            chosen = self._pick_legal_action_by_role(legal, role_scores, rng)
            role = classify_action_role(chosen)
            if role in role_usage:
                role_usage[role] += 1.0
            view.step_action(chosen)
            actions_taken += 1

        final_belief = self.inference.belief()
        mean_surp, max_surp = self.inference.surprise_stats()
        max_t = max(1, view.max_turns)
        # Budget fraction: compute/turn efficiency proxy in [0, 1]
        budget_frac = min(1.0, turns_observed / max_t)
        metrics = EssentialMetrics(
            mean_confidence=final_belief.mean_confidence,
            final_entropy_bits=final_belief.entropy_bits,
            budget_spent=float(turns_observed),
            budget_fraction=budget_frac,
            observations_used=max(1, turns_observed),
            mean_surprise=mean_surp,
            max_surprise=max_surp,
            mdl_compression_bits=0.0,
            llm_calls=llm_calls,
            sandbox_errors=sandbox_errors,
        )
        return {
            "final_belief": final_belief,
            "essential_metrics": metrics,
            "history": history,
            "role_usage": role_usage,
            "actions_taken": actions_taken,
            "turns_observed": turns_observed,
            "transfer_hints_used": transfer_hints_used,
            "transfer_vetoes": transfer_vetoes,
            "changepoints_detected": self.inference.changepoints_detected,
            "sandbox_errors": sandbox_errors,
            "llm_calls": llm_calls,
        }


def run_hegemon_episode(
    agent: HegemonCognitiveAgent,
    *,
    seed: int,
    ruleset: str = "micro",
    opponent: str = "builder",
    max_turns: int = 20,
    fixed: bool = True,
    fixes: Sequence[str] | None = None,
    level: int = 0,
    rules_root: str | None = None,
    record_actions: bool = True,
    learn: bool = False,
) -> HegemonEpisodeResult:
    """Host wrapper that creates ``RawEnv``, enforces :class:`RestrictedHegemonWorld`,
    runs *agent*, and optionally exports a ``hegemon-save-1`` replay."""
    import hegemon
    from hegemon.audit import resolve_ruleset_dir

    rdir = resolve_ruleset_dir(ruleset, rules_root=rules_root)
    if fixes is not None:
        eff_fixes = list(fixes)
    elif fixed:
        eff_fixes = list(hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1).all_fix_flags())
    else:
        eff_fixes = []

    raw = hegemon.RawEnv(
        rdir,
        ["agent", opponent],
        seed=seed,
        level=level,
        max_turns=max_turns,
        fixes=eff_fixes,
        record_actions=record_actions,
    )
    view = RestrictedHegemonWorld(raw, player=0, max_turns=max_turns)
    out = agent.play_view(view, episode_seed=seed)

    score = int(raw.score(0))
    opp_score = int(raw.score(1))
    winners = raw.winners()
    won = bool(winners is not None and 0 in winners)
    alive = bool(raw.alive(0))
    leading = bool(alive and score > opp_score)
    turns = int(raw.turn)
    save_obj = json.loads(raw.export_save_json()) if record_actions else None

    mdl_action = "read_only"
    mdl_gain = 0.0
    if learn:
        outcome_q = 1.0 if won else (0.75 if leading else (0.40 if alive else 0.10))
        sig = extract_structural_signature(out["history"])
        mdl_action, mdl_gain = agent.memory.absorb(
            signature=sig,
            belief=out["final_belief"],
            role_usage=out["role_usage"],
            outcome_quality=outcome_q,
        )

    em: EssentialMetrics = out["essential_metrics"]
    if mdl_gain > 0.0:
        em = EssentialMetrics(
            mean_confidence=em.mean_confidence,
            final_entropy_bits=em.final_entropy_bits,
            budget_spent=em.budget_spent,
            budget_fraction=em.budget_fraction,
            observations_used=em.observations_used,
            mean_surprise=em.mean_surprise,
            max_surprise=em.max_surprise,
            mdl_compression_bits=mdl_gain,
            llm_calls=em.llm_calls,
            sandbox_errors=em.sandbox_errors,
        )

    return HegemonEpisodeResult(
        seed=seed,
        ruleset=ruleset,
        opponent=opponent,
        score=score,
        opponent_max_score=opp_score,
        won=won,
        leading=leading,
        alive=alive,
        turns=turns,
        actions_taken=out["actions_taken"],
        final_belief=out["final_belief"],
        essential_metrics=em,
        transfer_hints_used=out["transfer_hints_used"],
        transfer_vetoes=out["transfer_vetoes"],
        changepoints_detected=out["changepoints_detected"],
        mdl_action=mdl_action,
        mdl_gain_bits=mdl_gain,
        sandbox_errors=out["sandbox_errors"],
        llm_calls=out["llm_calls"],
        save_json=save_obj,
    )


def run_hegemon_shift_benchmark(
    *,
    seeds: Sequence[int] = (10, 11, 12),
    source_ruleset: str = "micro",
    target_variants: Sequence[str] = ("earth_park", "climate_breakdown", "circumnavigation"),
    source_opponent: str = "builder",
    shifted_opponent: str = "conqueror",
    max_turns: int = 12,
    harness: LoadedHegemonHarness | None = None,
) -> dict[str, Any]:
    """Cross-variant & opponent-shift transfer benchmark for Stage-2 Hegemon cognitive core.

    Trains :class:`StrategicAssemblyMemory` on ``source_ruleset`` vs ``source_opponent``,
    then evaluates adaptation across shifted Phase 8 variants and ``shifted_opponent``.
    """
    har = harness or LoadedHegemonHarness()
    mem = StrategicAssemblyMemory(har.memory_params)
    agent = HegemonCognitiveAgent(harness=har, memory=mem, rng_seed=0)

    source_results: list[dict[str, Any]] = []
    for s in seeds:
        ep = run_hegemon_episode(
            agent,
            seed=int(s),
            ruleset=source_ruleset,
            opponent=source_opponent,
            max_turns=max_turns,
            record_actions=False,
            learn=True,
        )
        source_results.append(ep.to_summary_dict())

    target_results: list[dict[str, Any]] = []
    for vi, variant in enumerate(target_variants):
        ep = run_hegemon_episode(
            agent,
            seed=int(seeds[vi % len(seeds)]) + 100,
            ruleset=variant,
            opponent=shifted_opponent,
            max_turns=max_turns,
            record_actions=False,
            learn=True,
        )
        target_results.append(ep.to_summary_dict())

    return {
        "source_ruleset": source_ruleset,
        "source_opponent": source_opponent,
        "shifted_opponent": shifted_opponent,
        "target_variants": list(target_variants),
        "motifs_learned": len(mem.motifs),
        "total_spawns": mem.total_spawns,
        "total_merges": mem.total_merges,
        "source_episodes": source_results,
        "target_episodes": target_results,
        "mean_source_score": round(
            sum(r["score"] for r in source_results) / max(1, len(source_results)), 2
        ),
        "mean_target_score": round(
            sum(r["score"] for r in target_results) / max(1, len(target_results)), 2
        ),
    }


__all__ = [
    "HegemonCognitiveAgent",
    "HegemonEpisodeResult",
    "run_hegemon_episode",
    "run_hegemon_shift_benchmark",
]
