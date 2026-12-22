"""Hybrid multi-turn cognitive episode runner for Prometheus v1.

Orchestrates the Phase 1 perception-inference-memory-action loop:

1. Enforces the immutable Markov blanket via :class:`RestrictedWorld` (ground
   truth, family name, and raw tables are never accessible inside the agent).
2. Runs Friston active inference / EFE through an :class:`InferenceBackend`
   (default: pure-Python :class:`ExactBayesianBackend`).
3. Integrates Good's MDL :class:`AssemblyMemory` for probabilistic prior
   regeneration and post-episode consolidation (read-only during audits).
4. Optionally consults:
   - a sandboxed mutable tool hook from ``harness/tools/strategy.py``,
   - a Cortex LLM advisor via :class:`ModelClient` (when ``client`` is supplied
     and ``mesh.use_llm_advisor`` is enabled),
   - a Phase 2 :class:`AnalogyTransferAdapter`, and
   - a Phase 2/3 :class:`UltrastabilityMonitor`.
5. Optionally logs structured hash-chained ``cognitive_episode`` events to an
   :class:`EventLog` for Observatory inspection.
"""

from __future__ import annotations

import dataclasses
import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..common.eventlog import EventLog
from ..harness.client import ModelClient, ModelClientError
from ..harness.prompt import build_advisor_messages, parse_advisor_reply
from ..lab.laws import LAW_NAMES
from ..lab.world import BudgetExhausted, HiddenLawWorld
from .ablations import DEFAULT_ABLATION, AblationConfig
from .blanket import (
    ActionScore,
    EssentialMetrics,
    ExperimentAction,
    Observation,
    RestrictedWorld,
    WorldView,
)
from .formalizer import Formalizer, suggest_witness_confirmation_probes
from .harness_loader import LoadedHarness, run_harness_tool
from .inference import NUM_VALID_PROFILES, ExactBayesianBackend
from .interfaces import AnalogyTransferAdapter, InferenceBackend, UltrastabilityMonitor
from .memory import AssemblyMemory


@dataclass
class CognitiveEpisodeResult:
    """Blind episode outcome (intentionally excludes ground truth / family)."""

    seed: int | None
    n: int
    claims: dict[str, bool]
    law_probs: dict[str, float]
    observations_used: int
    budget_spent: float
    final_entropy_bits: float
    metrics: EssentialMetrics
    activated_assemblies: dict[str, float] = field(default_factory=dict)
    stopped_early: bool = False
    stop_reason: str = ""
    latency_s: float = 0.0
    llm_notes: str | None = None
    error: str | None = None
    transfer_hints: int = 0
    transfer_source: str | None = None
    transfer_confidence: float = 0.0
    ashby_triggered: bool = False
    ashby_violations: list[str] = field(default_factory=list)
    active_verify_probes_used: int = 0
    formal_flipped_laws: list[str] = field(default_factory=list)
    formal_verified: bool | None = None
    formal_certificate: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _action_key(action: ExperimentAction) -> tuple[str, tuple[str, ...]]:
    return (action.kind, action.args)


def _pick_from_tool_return(
    raw: Any,
    legal_by_key: dict[tuple[str, tuple[str, ...]], ExperimentAction],
) -> ExperimentAction | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind")
    args = raw.get("args")
    if isinstance(kind, str) and isinstance(args, (list, tuple)) and all(isinstance(x, str) for x in args):
        return legal_by_key.get((kind, tuple(args)))
    return None


def _tool_requested_stop(raw: Any) -> str | None:
    """Return a stop reason string if a sandboxed tool requested early stopping."""
    if not isinstance(raw, dict):
        return None
    if raw.get("stop") is True:
        reason = raw.get("reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()[:64]
        return "tool_early_stop"
    return None


class CognitiveAgent:
    """Phase 1 cognitive agent running offline on CPU or LLM-assisted on Colab."""

    def __init__(
        self,
        *,
        harness: LoadedHarness | None = None,
        backend: InferenceBackend | None = None,
        memory: AssemblyMemory | None = None,
        client: ModelClient | None = None,
        transfer: AnalogyTransferAdapter | None = None,
        monitor: UltrastabilityMonitor | None = None,
        formalizer: Formalizer | None = None,
        active_verify_max_probes: int = 4,
        active_verify_lean: bool = True,
        event_log: EventLog | None = None,
        rng_seed: int = 0,
        ablation: AblationConfig | None = None,
    ) -> None:
        self.harness = harness or LoadedHarness()
        self.ablation = ablation or DEFAULT_ABLATION
        self.backend: InferenceBackend = backend or ExactBayesianBackend(self.harness.efe_params)
        backend_laws = getattr(self.backend, "law_names", None)
        self.memory = (
            memory
            if memory is not None
            else (
                AssemblyMemory(self.harness.memory_params, law_names=backend_laws)
                if backend_laws is not None
                else AssemblyMemory(self.harness.memory_params)
            )
        )
        self.client = client
        self.transfer = transfer
        self.monitor = monitor
        self.formalizer = formalizer
        self.active_verify_max_probes = max(0, int(active_verify_max_probes))
        self.active_verify_lean = bool(active_verify_lean)
        self.event_log = event_log
        self._rng = random.Random(rng_seed)
        self.last_symbols: list[str] = []
        self.last_observations: list[Observation] = []

    def _consult_tool(
        self,
        view: WorldView,
        law_probs: dict[str, float],
        scores: list[ActionScore],
        *,
        observations_used: int = 0,
        recent_max_surprise: float = 0.0,
        entropy_bits: float = 0.0,
        identity_probs: dict[str, float] | None = None,
        observed_unary_count: int = 0,
        observed_binary_count: int = 0,
    ) -> tuple[ExperimentAction | None, bool, str | None]:
        """Run optional sandboxed ``harness/tools/strategy.py``; return ``(action, had_error, stop_reason)``."""
        if not self.harness.tool_source or not self.harness.mesh.use_tool_hook:
            return (None, False, None)
        top = scores[:12]
        legal = {_action_key(s.action): s.action for s in scores}
        budget_frac = (view.spent / view.budget) if view.budget > 0 else 0.0
        confs = [max(float(p), 1.0 - float(p)) for p in law_probs.values()]
        min_conf = min(confs) if confs else 0.5
        mean_conf = (sum(confs) / len(confs)) if confs else 0.5
        top_id_sym: str | None = None
        if identity_probs and float(law_probs.get("has_identity", 0.0)) >= 0.65:
            best_sym, best_p = max(identity_probs.items(), key=lambda kv: kv[1])
            if best_p >= 0.50:
                top_id_sym = best_sym
        cell_cnt_fn = getattr(self.backend, "cell_observation_count", None)
        tool_inputs = {
            "symbols": view.symbols,
            "budget": view.budget,
            "remaining_budget": view.remaining,
            "budget_fraction": round(budget_frac, 4),
            "noise": view.noise,
            "effective_noise": round(float(getattr(self.backend, "effective_noise", view.noise)), 4),
            "burst_probability": round(float(getattr(self.backend, "burst_probability", 0.0)), 4),
            "top_identity_symbol": top_id_sym,
            "observed_unary_count": int(observed_unary_count),
            "observed_binary_count": int(observed_binary_count),
            "observations_used": int(observations_used),
            "recent_max_surprise": round(float(recent_max_surprise), 4),
            "entropy_bits": round(float(entropy_bits), 4),
            "min_law_confidence": round(float(min_conf), 4),
            "mean_law_confidence": round(float(mean_conf), 4),
            "law_probs": dict(law_probs),
            "top_candidates": [
                {
                    "kind": s.action.kind,
                    "args": list(s.action.args),
                    "cost": s.expected_cost,
                    "efe": round(s.efe, 6),
                    "law_eig_bits": round(s.law_eig_bits, 6),
                    "cell_eig_bits": round(s.cell_eig_bits, 6),
                    "efe_per_cost": round(s.law_eig_bits / max(s.expected_cost, 1e-6), 6),
                    "obs_count": round(float(cell_cnt_fn(s.action)), 3) if callable(cell_cnt_fn) else 0.0,
                }
                for s in top
            ],
        }
        res = run_harness_tool(self.harness.tool_source, tool_inputs)
        if res.error:
            return (None, True, None)
        req_stop = _tool_requested_stop(res.return_value)
        if req_stop is not None:
            # Protected safety guard: a mutable tool can only trigger early-stop
            # once minimum observations exist and marginal gain is low or budget
            # is nearing EssentialBounds.max_budget_fraction (0.85).
            n_syms = max(2, len(view.symbols))
            best_eig = scores[0].law_eig_bits if scores else 0.0
            if (
                observations_used >= max(4, n_syms)
                and best_eig < 0.28
                and (min_conf >= 0.72 or mean_conf >= 0.88 or budget_frac >= 0.74)
            ):
                return (None, False, req_stop)
            return (None, False, None)
        picked = _pick_from_tool_return(res.return_value, legal)
        return (picked, False, None)

    def _consult_llm_advisor(
        self,
        view: WorldView,
        observations: list[Observation],
        law_probs: dict[str, float],
        scores: list[ActionScore],
        activated_assemblies: dict[str, float],
    ) -> tuple[ExperimentAction | None, dict[str, bool] | None, str | None]:
        """Query optional Cortex LLM advisor; never raises."""
        if self.client is None or not self.harness.mesh.use_llm_advisor:
            return (None, None, None)
        obs_dicts = [
            {
                "kind": o.action.kind,
                "args": o.action.args,
                "result": o.result,
                "cost": o.action.cost,
            }
            for o in observations[-40:]
        ]
        top_cands = [
            {
                "kind": s.action.kind,
                "args": list(s.action.args),
                "cost": s.expected_cost,
                "efe": round(s.efe, 4),
                "law_eig_bits": round(s.law_eig_bits, 4),
            }
            for s in scores[:6]
        ]
        sys_override = self.harness.prompts.get("advisor")
        messages = build_advisor_messages(
            symbols=view.symbols,
            law_probs=law_probs,
            observations=obs_dicts,
            top_candidates=top_cands,
            memory_activations=activated_assemblies,
            budget_remaining=view.remaining,
            noise=view.noise,
            system_prompt=sys_override,
        )
        try:
            raw = self.client.chat_json(messages)
            suggested_spec, suggested_claims, note = parse_advisor_reply(raw)
        except (ModelClientError, ValueError):
            return (None, None, None)

        legal = {_action_key(s.action): s.action for s in scores}
        picked = _pick_from_tool_return(suggested_spec, legal) if suggested_spec else None
        return (picked, suggested_claims, note)

    def run_episode(
        self,
        world: HiddenLawWorld | WorldView,
        *,
        learn: bool = True,
        episode_idx: int = 0,
    ) -> CognitiveEpisodeResult:
        """Run one active-inference episode across the restricted Markov blanket."""
        t0 = time.monotonic()
        seed: int | None = world.seed if isinstance(world, HiddenLawWorld) else None
        view: WorldView = RestrictedWorld(world) if isinstance(world, HiddenLawWorld) else world

        symbols = view.symbols
        n = len(symbols)
        initial_budget = view.budget
        self.backend.reset(
            symbols,
            noise=view.noise,
            combine_cost=view.combine_cost,
            transform_cost=view.transform_cost,
        )

        # Initial memory recall (soft prior over valid profiles; gated by ablation.use_memory)
        if self.ablation.use_memory:
            recall_res = self.memory.recall(
                self.backend.belief(), self.backend.feature_summary(), n
            )
            if recall_res.activations:
                self.backend.set_prior(recall_res.prior_joint)
        else:
            from .memory import RecallResult
            recall_res = RecallResult(prior_joint=(), activations={}, compression_gain_bits=0.0)

        observations: list[Observation] = []
        llm_calls = 0
        sandbox_errors = 0
        transfer_hints = 0
        transfer_source: str | None = None
        transfer_confidence = 0.0
        llm_claims_hint: dict[str, bool] | None = None
        llm_notes: str | None = None
        stopped_early = False
        stop_reason = "max_steps"

        mesh = self.harness.mesh
        for step in range(mesh.max_steps_per_episode):
            scores = self.backend.score_actions(view.remaining)
            should_stop, reason = self.backend.should_stop(scores)
            if should_stop:
                stopped_early = reason != "budget_exhausted"
                stop_reason = reason
                break

            cur_belief = self.backend.belief()
            chosen: ExperimentAction | None = None

            # Optional Phase 2 Hofstadter transfer seam (gated by ablation.use_transfer)
            if self.transfer is not None and self.ablation.use_transfer:
                hint = self.transfer.propose_transfer(
                    cur_belief, observations, self.memory.assemblies
                )
                if hint is not None:
                    if hint.prior_joint is not None:
                        if (
                            hint.source_assembly_id is not None
                            and hint.confidence > 0.0
                            and recall_res.activations
                            and len(recall_res.prior_joint) == len(hint.prior_joint)
                        ):
                            # Refine Good's MDL memory prior with Hofstadter's structural analogy
                            # rather than discarding the global memory base-rate prior.
                            base_p = recall_res.prior_joint
                            w_x = min(0.50, 0.25 + 0.35 * float(hint.confidence))
                            merged_p = tuple(
                                (1.0 - w_x) * bp + w_x * hp
                                for bp, hp in zip(base_p, hint.prior_joint, strict=False)
                            )
                            if len(merged_p) == NUM_VALID_PROFILES:
                                ms = sum(merged_p)
                                self.backend.set_prior(tuple(p / ms for p in merged_p) if ms > 0 else hint.prior_joint)
                            else:
                                self.backend.set_prior(merged_p)
                        elif hint.source_assembly_id is None and recall_res.activations:
                            # On surprise veto, reset to uniform (anti-dogmatism); on normal
                            # post-horizon release, restore MDL memory recall prior.
                            recent_surp_h = max((o.surprise for o in observations[-4:]), default=0.0)
                            if recent_surp_h > 4.0:
                                self.backend.set_prior(hint.prior_joint)
                            else:
                                self.backend.set_prior(recall_res.prior_joint)
                        else:
                            self.backend.set_prior(hint.prior_joint)
                    if hint.source_assembly_id is not None and hint.confidence > 0.0:
                        transfer_hints += 1
                        if hint.confidence >= transfer_confidence:
                            transfer_source = hint.source_assembly_id
                            transfer_confidence = float(hint.confidence)
                    # Friston-gated analogy probe adoption: only override EFE when
                    # the suggested probe is genuinely competitive in EIG per unit
                    # cost (prevents starving ultra-tight budgets like budget=15).
                    score_by_key = {_action_key(s.action): s for s in scores}
                    best_sc = scores[0]
                    best_epc = best_sc.law_eig_bits / max(best_sc.expected_cost, 1e-6)
                    min_epc_ratio = 0.85 if view.remaining <= 20.0 else (0.70 if view.remaining <= 35.0 else 0.50)
                    min_eig_ratio = 0.70 if view.remaining <= 20.0 else 0.45
                    for cand in hint.suggested_actions:
                        cand_sc = score_by_key.get(_action_key(cand))
                        if cand_sc is None:
                            continue
                        cand_epc = cand_sc.law_eig_bits / max(cand_sc.expected_cost, 1e-6)
                        if (
                            cand_epc >= min_epc_ratio * best_epc
                            and cand_sc.law_eig_bits >= min_eig_ratio * best_sc.law_eig_bits
                        ):
                            chosen = cand_sc.action
                            break

            # Optional sandboxed harness/tools/strategy.py hook
            if chosen is None and self.harness.tool_source and mesh.use_tool_hook:
                recent_surp = max((o.surprise for o in observations[-4:]), default=0.0)
                obs_unary = len({o.action.args for o in observations if o.action.kind == "transform"})
                obs_binary = len({o.action.args for o in observations if o.action.kind == "combine"})
                tool_pick, had_err, tool_stop = self._consult_tool(
                    view,
                    cur_belief.law_probs,
                    scores,
                    observations_used=len(observations),
                    recent_max_surprise=recent_surp,
                    entropy_bits=cur_belief.entropy_bits,
                    identity_probs=cur_belief.identity_probs,
                    observed_unary_count=obs_unary,
                    observed_binary_count=obs_binary,
                )
                if had_err:
                    sandbox_errors += 1
                elif tool_stop is not None:
                    stopped_early = True
                    stop_reason = tool_stop
                    break
                elif tool_pick is not None:
                    chosen = tool_pick

            # Optional Cortex LLM advisor (only when uncertainty exceeds mesh threshold)
            if (
                chosen is None
                and self.client is not None
                and mesh.use_llm_advisor
                and llm_calls < mesh.max_llm_calls_per_episode
                and cur_belief.entropy_bits >= mesh.llm_entropy_trigger_bits
            ):
                llm_calls += 1
                llm_pick, hint_claims, note = self._consult_llm_advisor(
                    view, observations, cur_belief.law_probs, scores, recall_res.activations
                )
                if hint_claims is not None:
                    llm_claims_hint = hint_claims
                if note:
                    llm_notes = note
                if llm_pick is not None:
                    chosen = llm_pick

            # Default: Friston EFE action selection (or uniform random when epistemic ablated)
            if chosen is None:
                if not self.ablation.use_epistemic:
                    chosen = self._rng.choice(scores).action
                elif isinstance(self.backend, ExactBayesianBackend):
                    chosen = self.backend.select_action(scores, self._rng)
                else:
                    chosen = scores[0].action

            try:
                result_sym = chosen.execute(view)
            except BudgetExhausted:
                stop_reason = "budget_exhausted"
                break

            surprise = self.backend.observe(chosen, result_sym)
            observations.append(Observation(step=step, action=chosen, result=result_sym, surprise=surprise))

            # Periodically refresh probabilistic memory recall as evidence accumulates
            if (
                self.ablation.use_memory
                and self.memory.assemblies
                and (step + 1) % mesh.memory_refresh_interval == 0
            ):
                recall_res = self.memory.recall(
                    self.backend.belief(), self.backend.feature_summary(), n
                )
                self.backend.set_prior(recall_res.prior_joint)

        final_belief = self.backend.belief()
        final_features = self.backend.feature_summary()
        self.last_symbols = list(symbols)
        self.last_observations = list(observations)
        if self.ablation.use_memory:
            recall_final = self.memory.recall(final_belief, final_features, n)
        else:
            from .memory import RecallResult
            recall_final = RecallResult(prior_joint=(), activations={}, compression_gain_bits=0.0)

        # Final claims from Bayesian posterior, optionally blended with LLM hint
        claims = dict(final_belief.map_claims)
        if llm_claims_hint is not None and mesh.llm_blend_weight > 0.0:
            w = mesh.llm_blend_weight
            for name in LAW_NAMES:
                p_core = final_belief.law_probs[name]
                p_llm = 1.0 if llm_claims_hint[name] else 0.0
                p_blend = (1.0 - w) * p_core + w * p_llm
                claims[name] = p_blend > 0.5
            # Preserve algebraic tautologies even after LLM blend
            if claims["has_inverses"] and not claims["has_identity"]:
                claims["has_inverses"] = False
            if claims["f_involution"] and not claims["f_bijective"]:
                claims["f_involution"] = False
            if claims["idempotent"] and claims["has_inverses"]:
                if final_belief.law_probs["idempotent"] >= final_belief.law_probs["has_inverses"]:
                    claims["has_inverses"] = False
                else:
                    claims["idempotent"] = False

        # Optional Workstream 3: Closed-loop Proof-Guided Active Verification
        active_verify_probes_used = 0
        formal_flipped_laws: list[str] = []
        formal_verified: bool | None = None
        formal_certificate: dict[str, Any] | None = None
        if self.formalizer is not None:
            eff_noise = float(getattr(self.backend, "effective_noise", view.noise))
            for _v_step in range(self.active_verify_max_probes):
                v_probes = suggest_witness_confirmation_probes(
                    symbols,
                    observations,
                    claims,
                    noise=eff_noise,
                    law_probs=final_belief.law_probs,
                    combine_cost=view.combine_cost,
                    transform_cost=view.transform_cost,
                    max_probes=1,
                )
                if not v_probes:
                    break
                probe = v_probes[0]
                if view.remaining + 1e-9 < probe.cost:
                    break
                try:
                    v_res = probe.execute(view)
                except BudgetExhausted:
                    break
                v_surp = self.backend.observe(probe, v_res)
                eff_noise = float(getattr(self.backend, "effective_noise", view.noise))
                observations.append(
                    Observation(
                        step=len(observations),
                        action=probe,
                        result=v_res,
                        surprise=v_surp,
                    )
                )
                active_verify_probes_used += 1
                final_belief = self.backend.belief()
                claims = dict(final_belief.map_claims)

            final_features = self.backend.feature_summary()
            self.last_observations = list(observations)
            refined_claims, flipped, cert = self.formalizer.formalize_and_refine(
                symbols=symbols,
                observations=observations,
                claims=claims,
                seed=seed,
                verify=self.active_verify_lean,
                noise=eff_noise,
                law_probs=final_belief.law_probs,
            )
            claims = dict(refined_claims)
            # Preserve algebraic tautologies after any formal refinement flip
            if claims.get("has_inverses") and not claims.get("has_identity"):
                claims["has_inverses"] = False
            if claims.get("f_involution") and not claims.get("f_bijective"):
                claims["f_involution"] = False
            formal_flipped_laws = list(flipped)
            formal_verified = cert.verified
            formal_certificate = cert.to_dict(include_source=False)

        mdl_gain = recall_final.compression_gain_bits
        if learn and self.ablation.use_memory:
            report = self.memory.consolidate(
                final_belief, final_features, n, episode_idx=episode_idx
            )
            mdl_gain = max(mdl_gain, report.compression_gain_bits)

        mean_surp, max_surp = self.backend.surprise_stats()
        budget_spent = view.spent
        budget_frac = budget_spent / initial_budget if initial_budget > 0 else 0.0
        metrics = EssentialMetrics(
            mean_confidence=final_belief.mean_confidence,
            final_entropy_bits=final_belief.entropy_bits,
            budget_spent=budget_spent,
            budget_fraction=budget_frac,
            observations_used=len(observations),
            mean_surprise=mean_surp,
            max_surprise=max_surp,
            mdl_compression_bits=mdl_gain,
            llm_calls=llm_calls,
            sandbox_errors=sandbox_errors,
        )

        ashby_triggered = False
        ashby_violations: list[str] = []
        if self.monitor is not None:
            ashby_triggered = bool(self.monitor.record(metrics))
            ashby_violations = list(self.monitor.violations())

        latency_s = time.monotonic() - t0
        if self.event_log is not None:
            self.event_log.append(
                "cognitive_episode",
                {
                    "seed": seed,
                    "episode_idx": episode_idx,
                    "n": n,
                    "observations_used": len(observations),
                    "budget_spent": round(budget_spent, 3),
                    "budget_fraction": round(budget_frac, 4),
                    "mean_confidence": round(metrics.mean_confidence, 4),
                    "final_entropy_bits": round(metrics.final_entropy_bits, 4),
                    "mean_surprise": round(mean_surp, 4),
                    "max_surprise": round(max_surp, 4),
                    "mdl_compression_bits": round(mdl_gain, 4),
                    "n_assemblies": len(self.memory.assemblies),
                    "stopped_early": stopped_early,
                    "stop_reason": stop_reason,
                    "llm_calls": llm_calls,
                    "sandbox_errors": sandbox_errors,
                    "transfer_hints": transfer_hints,
                    "transfer_source": transfer_source,
                    "transfer_confidence": round(transfer_confidence, 4),
                    "ashby_triggered": ashby_triggered,
                    "learn": learn,
                },
            )

        return CognitiveEpisodeResult(
            seed=seed,
            n=n,
            claims=claims,
            law_probs=dict(final_belief.law_probs),
            observations_used=len(observations),
            budget_spent=budget_spent,
            final_entropy_bits=final_belief.entropy_bits,
            metrics=metrics,
            activated_assemblies=dict(recall_final.activations),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            latency_s=latency_s,
            llm_notes=llm_notes,
            transfer_hints=transfer_hints,
            transfer_source=transfer_source,
            transfer_confidence=round(transfer_confidence, 4),
            ashby_triggered=ashby_triggered,
            ashby_violations=ashby_violations,
            active_verify_probes_used=active_verify_probes_used,
            formal_flipped_laws=formal_flipped_laws,
            formal_verified=formal_verified,
            formal_certificate=formal_certificate,
        )

    def continue_episode(
        self,
        world: HiddenLawWorld | WorldView,
        *,
        sentinel_probes: int = 6,
        max_steps: int | None = None,
        learn: bool = False,
        episode_idx: int = 0,
    ) -> CognitiveEpisodeResult:
        """Continue interacting with *world* WITHOUT resetting backend beliefs (Phase 3 law-shift).

        Enforces the exact same Markov blanket (:class:`RestrictedWorld`): the
        agent is never told whether a law shift occurred. It first executes up to
        ``sentinel_probes`` monitoring queries across distinct cells (diagonal /
        off-diagonal ``combine`` and ``transform`` probes) so any non-stationary
        shift generates a live Bayesian surprise signal, then continues standard
        Friston EFE active inference until convergence or budget exhaustion.
        """
        t0 = time.monotonic()
        seed: int | None = world.seed if isinstance(world, HiddenLawWorld) else None
        view: WorldView = RestrictedWorld(world) if isinstance(world, HiddenLawWorld) else world

        symbols = view.symbols
        n = len(symbols)
        initial_budget = view.budget
        spent_before = view.spent

        # Deterministic sentinel probe schedule across the blanket (no ground truth)
        sentinel_plan: list[ExperimentAction] = []
        for i in range(n):
            sentinel_plan.append(ExperimentAction("combine", (symbols[i], symbols[i]), view.combine_cost))
        for i in range(n):
            sentinel_plan.append(
                ExperimentAction("combine", (symbols[i], symbols[(i + 1) % n]), view.combine_cost)
            )
        for i in range(n):
            sentinel_plan.append(ExperimentAction("transform", (symbols[i],), view.transform_cost))

        observations: list[Observation] = []
        surprises: list[float] = []
        sandbox_errors = 0
        transfer_hints = 0
        transfer_source: str | None = None
        transfer_confidence = 0.0
        stopped_early = False
        stop_reason = "max_steps"

        mesh = self.harness.mesh
        step_limit = max_steps if max_steps is not None else mesh.max_steps_per_episode
        min_post_steps = min(max(0, sentinel_probes), len(sentinel_plan))

        for step in range(step_limit):
            scores = self.backend.score_actions(view.remaining)
            if not scores:
                stop_reason = "budget_exhausted"
                break

            if step >= min_post_steps:
                should_stop, reason = self.backend.should_stop(scores)
                if should_stop:
                    stopped_early = reason != "budget_exhausted"
                    stop_reason = reason
                    break

            cur_belief = self.backend.belief()
            chosen: ExperimentAction | None = None

            if step < min_post_steps:
                cand = sentinel_plan[step]
                if cand.cost <= view.remaining + 1e-9:
                    chosen = cand

            if chosen is None and self.transfer is not None:
                hint = self.transfer.propose_transfer(
                    cur_belief, observations, self.memory.assemblies
                )
                if hint is not None:
                    if hint.prior_joint is not None:
                        self.backend.set_prior(hint.prior_joint)
                    if hint.source_assembly_id is not None and hint.confidence > 0.0:
                        transfer_hints += 1
                        if hint.confidence >= transfer_confidence:
                            transfer_source = hint.source_assembly_id
                            transfer_confidence = float(hint.confidence)
                    score_by_key = {_action_key(s.action): s for s in scores}
                    best_sc = scores[0]
                    best_epc = best_sc.law_eig_bits / max(best_sc.expected_cost, 1e-6)
                    min_epc_ratio = 0.85 if view.remaining <= 20.0 else (0.70 if view.remaining <= 35.0 else 0.50)
                    min_eig_ratio = 0.70 if view.remaining <= 20.0 else 0.45
                    for cand in hint.suggested_actions:
                        cand_sc = score_by_key.get(_action_key(cand))
                        if cand_sc is None:
                            continue
                        cand_epc = cand_sc.law_eig_bits / max(cand_sc.expected_cost, 1e-6)
                        if (
                            cand_epc >= min_epc_ratio * best_epc
                            and cand_sc.law_eig_bits >= min_eig_ratio * best_sc.law_eig_bits
                        ):
                            chosen = cand_sc.action
                            break

            if chosen is None and self.harness.tool_source and mesh.use_tool_hook:
                recent_surp = max(surprises[-4:], default=0.0)
                tool_pick, had_err, tool_stop = self._consult_tool(
                    view,
                    cur_belief.law_probs,
                    scores,
                    observations_used=len(observations),
                    recent_max_surprise=recent_surp,
                    entropy_bits=cur_belief.entropy_bits,
                )
                if had_err:
                    sandbox_errors += 1
                elif tool_stop is not None and step >= min_post_steps:
                    stopped_early = True
                    stop_reason = tool_stop
                    break
                elif tool_pick is not None:
                    chosen = tool_pick

            if chosen is None:
                if isinstance(self.backend, ExactBayesianBackend):
                    chosen = self.backend.select_action(scores, self._rng)
                else:
                    chosen = scores[0].action

            try:
                result_sym = chosen.execute(view)
            except BudgetExhausted:
                stop_reason = "budget_exhausted"
                break

            surp = self.backend.observe(chosen, result_sym)
            surprises.append(surp)
            observations.append(Observation(step=step, action=chosen, result=result_sym, surprise=surp))

        final_belief = self.backend.belief()
        final_features = self.backend.feature_summary()
        self.last_symbols = list(symbols)
        self.last_observations = list(observations)
        recall_final = self.memory.recall(final_belief, final_features, n)
        claims = dict(final_belief.map_claims)

        # Optional Workstream 3: Closed-loop Proof-Guided Active Verification
        active_verify_probes_used = 0
        formal_flipped_laws: list[str] = []
        formal_verified: bool | None = None
        formal_certificate: dict[str, Any] | None = None
        if self.formalizer is not None:
            eff_noise = float(getattr(self.backend, "effective_noise", view.noise))
            for _v_step in range(self.active_verify_max_probes):
                v_probes = suggest_witness_confirmation_probes(
                    symbols,
                    observations,
                    claims,
                    noise=eff_noise,
                    law_probs=final_belief.law_probs,
                    combine_cost=view.combine_cost,
                    transform_cost=view.transform_cost,
                    max_probes=1,
                )
                if not v_probes:
                    break
                probe = v_probes[0]
                if view.remaining + 1e-9 < probe.cost:
                    break
                try:
                    v_res = probe.execute(view)
                except BudgetExhausted:
                    break
                v_surp = self.backend.observe(probe, v_res)
                eff_noise = float(getattr(self.backend, "effective_noise", view.noise))
                observations.append(
                    Observation(
                        step=len(observations),
                        action=probe,
                        result=v_res,
                        surprise=v_surp,
                    )
                )
                active_verify_probes_used += 1
                final_belief = self.backend.belief()
                claims = dict(final_belief.map_claims)

            final_features = self.backend.feature_summary()
            self.last_observations = list(observations)
            refined_claims, flipped, cert = self.formalizer.formalize_and_refine(
                symbols=symbols,
                observations=observations,
                claims=claims,
                seed=seed,
                verify=self.active_verify_lean,
                noise=eff_noise,
                law_probs=final_belief.law_probs,
            )
            claims = dict(refined_claims)
            # Preserve algebraic tautologies after any formal refinement flip
            if claims.get("has_inverses") and not claims.get("has_identity"):
                claims["has_inverses"] = False
            if claims.get("f_involution") and not claims.get("f_bijective"):
                claims["f_involution"] = False
            formal_flipped_laws = list(flipped)
            formal_verified = cert.verified
            formal_certificate = cert.to_dict(include_source=False)

        mdl_gain = recall_final.compression_gain_bits
        if learn and self.ablation.use_memory:
            report = self.memory.consolidate(
                final_belief, final_features, n, episode_idx=episode_idx
            )
            mdl_gain = max(mdl_gain, report.compression_gain_bits)

        mean_surp = (sum(surprises) / len(surprises)) if surprises else 0.0
        max_surp = max(surprises) if surprises else 0.0
        phase_spent = view.spent - spent_before
        budget_frac = view.spent / initial_budget if initial_budget > 0 else 0.0
        metrics = EssentialMetrics(
            mean_confidence=final_belief.mean_confidence,
            final_entropy_bits=final_belief.entropy_bits,
            budget_spent=phase_spent,
            budget_fraction=budget_frac,
            observations_used=len(observations),
            mean_surprise=mean_surp,
            max_surprise=max_surp,
            mdl_compression_bits=mdl_gain,
            sandbox_errors=sandbox_errors,
        )

        ashby_triggered = False
        ashby_violations: list[str] = []
        if self.monitor is not None:
            ashby_triggered = bool(self.monitor.record(metrics))
            ashby_violations = list(self.monitor.violations())

        return CognitiveEpisodeResult(
            seed=seed,
            n=n,
            claims=claims,
            law_probs=dict(final_belief.law_probs),
            observations_used=len(observations),
            budget_spent=phase_spent,
            final_entropy_bits=final_belief.entropy_bits,
            metrics=metrics,
            activated_assemblies=dict(recall_final.activations),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            latency_s=time.monotonic() - t0,
            transfer_hints=transfer_hints,
            transfer_source=transfer_source,
            transfer_confidence=round(transfer_confidence, 4),
            ashby_triggered=ashby_triggered,
            ashby_violations=ashby_violations,
            active_verify_probes_used=active_verify_probes_used,
            formal_flipped_laws=formal_flipped_laws,
            formal_verified=formal_verified,
            formal_certificate=formal_certificate,
        )

    def evaluate_audit_seeds(
        self,
        seeds: Iterable[int],
        *,
        noise: float = 0.05,
        budget: float = 500.0,
    ) -> dict[str, dict[str, bool]]:
        """Evaluate frozen audit seeds in read-only memory mode (``learn=False``).

        Returns the exact ``{str(seed): {law_name: bool}}`` dict expected by
        ``audit_claims.json`` and the workstation Governor.
        """
        claims_out: dict[str, dict[str, bool]] = {}
        for idx, seed in enumerate(seeds):
            world = HiddenLawWorld(seed=seed, noise=noise, budget=budget)
            res = self.run_episode(world, learn=False, episode_idx=idx)
            claims_out[str(seed)] = {k: bool(res.claims[k]) for k in LAW_NAMES}
        return claims_out
