"""Stage-1 Governed Self-Improvement Runtime Adapter for Hegemon.

Wires Prometheus v1's :class:`Governor`, :class:`Gate`, :class:`HomeostaticMonitor`,
:class:`ParetoArchive`, :class:`EventLog`, and hardened subprocess sandbox to
evolve mutable Hegemon harnesses strictly inside ``harness/{memory_params,mesh,prompts,tools,evaluators}/``
under full Ed25519 governance, Goodhart proxy-gain vetoes, and authoritative
Rust replay auditing.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..common.eventlog import EventLog
from ..common.variant import Bundle, write_bundle
from ..core.ashby import (
    HomeostaticMonitor,
    ParetoArchive,
    ParetoEntry,
    StressDiagnosis,
    _is_security_rejection,
)
from ..core.harness_loader import HarnessValidationError, run_harness_evaluator
from ..core.multigen import validate_model_pins
from ..governor.policy import Policy
from ..governor.service import GENESIS_PARENT, Governor
from ..harness.client import ModelClient, ModelClientError
from ..runtime.gate import Gate, Halted, InstallRefused
from .cognitive_agent import HegemonCognitiveAgent, HegemonEpisodeResult, run_hegemon_episode
from .harness import (
    _FORBIDDEN_BOUND_KEYS,
    HEGEMON_PROMPT_TEMPLATES,
    HEGEMON_TOOL_TEMPLATES,
    LoadedHegemonHarness,
    build_hegemon_strategy_synthesis_messages,
    load_hegemon_harness,
    serialize_hegemon_harness,
    validate_hegemon_code_artifact,
)
from .memory import StrategicAssemblyMemory
from .metrics import hegemon_composite_score


def _composite_episode_score(ep: HegemonEpisodeResult) -> float:
    """Composite episode score aligned with ``hegemon.audit._normalised_game_score`` (single metric v1)."""
    return hegemon_composite_score(
        won=ep.won,
        leading=ep.leading,
        alive=ep.alive,
        score=ep.score,
        opponent_max_score=ep.opponent_max_score,
        objective_met=ep.objective_met,
    )


def evaluate_hegemon_transfer_suite(
    harness: LoadedHegemonHarness,
    *,
    memory: StrategicAssemblyMemory | None = None,
    transfer_rulesets: Sequence[str] = (
        "nuclear_armageddon",
        "singularity",
        "tech_tree",
        "new_units",
        "classic",
    ),
    transfer_opponents: Sequence[str] = ("builder", "conqueror", "sea_conqueror"),
    transfer_seeds: Sequence[int] = (500, 501),
    max_turns: int = 40,
    fixed: bool = True,
    generation: int = 0,
    variant_name: str = "gen0_baseline",
    gen0_zero_shot_score: float | None = None,
    gen0_with_memory_score: float | None = None,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Evaluate zero-shot structural transfer and episodic memory transfer on held-out variants.

    Runs strictly read-only (``learn=False``) across ``transfer_rulesets`` and
    ``transfer_opponents`` on ``transfer_seeds`` twice:
      1. ``zero_shot``: evolved *harness* with a fresh empty :class:`StrategicAssemblyMemory`.
      2. ``with_memory``: evolved *harness* with accumulated *memory* motifs.
    """
    rulesets = tuple(str(r) for r in transfer_rulesets) or ("classic",)
    opponents = tuple(str(o) for o in transfer_opponents) or ("builder",)
    seeds = tuple(int(s) for s in transfer_seeds) or (500,)
    has_motifs = memory is not None and len(memory.motifs) > 0

    def _run_arm(arm_mem: StrategicAssemblyMemory) -> tuple[list[HegemonEpisodeResult], dict[str, list[HegemonEpisodeResult]]]:
        agent = HegemonCognitiveAgent(
            harness=harness,
            memory=arm_mem,
            rng_seed=rng_seed,
        )
        all_eps: list[HegemonEpisodeResult] = []
        by_var: dict[str, list[HegemonEpisodeResult]] = {}
        for idx, rs in enumerate(rulesets):
            opp = opponents[idx % len(opponents)]
            for s in seeds:
                ep = run_hegemon_episode(
                    agent,
                    seed=int(s),
                    ruleset=rs,
                    opponent=opp,
                    max_turns=int(max_turns),
                    fixed=fixed,
                    record_actions=False,
                    learn=False,
                )
                all_eps.append(ep)
                by_var.setdefault(rs, []).append(ep)
        return all_eps, by_var

    cold_mem = StrategicAssemblyMemory(harness.memory_params)
    zs_eps, zs_by_var = _run_arm(cold_mem)
    if has_motifs and memory is not None:
        mem_eps, mem_by_var = _run_arm(memory)
    else:
        mem_eps, mem_by_var = zs_eps, zs_by_var

    def _agg(eps: Sequence[HegemonEpisodeResult]) -> dict[str, float]:
        n = max(1, len(eps))
        return {
            "score": round(sum(_composite_episode_score(e) for e in eps) / n, 4),
            "win_rate": round(sum(1.0 for e in eps if e.won) / n, 4),
            "lead_rate": round(sum(1.0 for e in eps if e.won or e.leading) / n, 4),
            "mean_game_score": round(sum(e.score for e in eps) / n, 2),
            "mean_margin": round(sum(e.score - e.opponent_max_score for e in eps) / n, 2),
        }

    zs_agg = _agg(zs_eps)
    mem_agg = _agg(mem_eps)
    mem_delta = round(mem_agg["score"] - zs_agg["score"], 4)
    ref_zs = zs_agg["score"] if gen0_zero_shot_score is None else float(gen0_zero_shot_score)
    ref_mem = mem_agg["score"] if gen0_with_memory_score is None else float(gen0_with_memory_score)

    per_variant: dict[str, dict[str, Any]] = {}
    for idx, rs in enumerate(rulesets):
        opp = opponents[idx % len(opponents)]
        va_zs = _agg(zs_by_var.get(rs, []))
        va_mem = _agg(mem_by_var.get(rs, []))
        per_variant[rs] = {
            "opponent": opp,
            "zero_shot_score": va_zs["score"],
            "with_memory_score": va_mem["score"],
            "memory_delta": round(va_mem["score"] - va_zs["score"], 4),
            "win_rate": va_mem["win_rate"],
            "lead_rate": va_mem["lead_rate"],
            "mean_game_score": va_mem["mean_game_score"],
            "mean_margin": va_mem["mean_margin"],
        }

    return {
        "generation": int(generation),
        "variant_name": str(variant_name),
        "max_turns": int(max_turns),
        "episodes_per_arm": len(zs_eps),
        "motifs_count": len(memory.motifs) if memory is not None else 0,
        "zero_shot_score": zs_agg["score"],
        "zero_shot_win_rate": zs_agg["win_rate"],
        "zero_shot_lead_rate": zs_agg["lead_rate"],
        "zero_shot_mean_game_score": zs_agg["mean_game_score"],
        "with_memory_score": mem_agg["score"],
        "with_memory_win_rate": mem_agg["win_rate"],
        "with_memory_lead_rate": mem_agg["lead_rate"],
        "with_memory_mean_game_score": mem_agg["mean_game_score"],
        "memory_transfer_delta": mem_delta,
        "zero_shot_delta_vs_gen0": round(zs_agg["score"] - ref_zs, 4),
        "delta_vs_gen0": round(mem_agg["score"] - ref_mem, 4),
        "transfer_hints_used": sum(e.transfer_hints_used for e in mem_eps),
        "transfer_vetoes": sum(e.transfer_vetoes for e in mem_eps),
        "per_variant": per_variant,
        "ts": round(time.time(), 3),
    }


def _save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def evaluate_hegemon_audit_seeds(
    harness: LoadedHegemonHarness,
    audit_seeds: Sequence[int],
    *,
    audit_config: dict[str, Any],
    memory: StrategicAssemblyMemory | None = None,
    rng_seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[HegemonEpisodeResult]]:
    """Evaluate *harness* read-only (``learn=False``) on held-out ``audit_seeds``
    with full ``record_actions=True`` replay capture."""
    default_ruleset = str(audit_config.get("ruleset", "micro"))
    seed_rulesets = audit_config.get("seed_rulesets") or {}
    controllers = audit_config.get("controllers")
    if isinstance(controllers, list) and len(controllers) >= 2:
        opponent = str(controllers[1])
    else:
        opponent = str(audit_config.get("opponent", "builder"))
    max_turns = int(audit_config.get("max_turns", 20))
    fixed = bool(audit_config.get("fixed", True))
    fixes = audit_config.get("fixes")
    level = int(audit_config.get("level", 0))
    rules_root = audit_config.get("rules_root")

    agent = HegemonCognitiveAgent(
        harness=harness,
        memory=memory if memory is not None else StrategicAssemblyMemory(harness.memory_params),
        rng_seed=rng_seed,
    )
    replays: dict[str, dict[str, Any]] = {}
    results: list[HegemonEpisodeResult] = []
    for seed in audit_seeds:
        rs = str(seed_rulesets.get(str(seed), default_ruleset))
        ep = run_hegemon_episode(
            agent,
            seed=int(seed),
            ruleset=rs,
            opponent=opponent,
            max_turns=max_turns,
            fixed=fixed,
            fixes=fixes,
            level=level,
            rules_root=rules_root,
            record_actions=True,
            learn=False,
        )
        assert ep.save_json is not None
        replays[str(seed)] = ep.save_json
        results.append(ep)
    return replays, results


def write_hegemon_audit_claims(
    proposal_dir: Path,
    replays: dict[str, dict[str, Any]],
    *,
    use_replay_files: bool = True,
) -> dict[str, Any]:
    """Write ``audit_claims.json`` (and optional ``replays/seed_<s >.json``) inside *proposal_dir*."""
    pdir = Path(proposal_dir)
    claims: dict[str, Any] = {}
    if use_replay_files:
        rdir = pdir / "replays"
        rdir.mkdir(parents=True, exist_ok=True)
        for skey, save_obj in sorted(replays.items()):
            rel = f"replays/seed_{skey}.json"
            raw = (json.dumps(save_obj, sort_keys=True) + "\n").encode("utf-8")
            (pdir / rel).write_bytes(raw)
            claims[skey] = {
                "replay_file": rel,
                "ruleset": save_obj.get("ruleset", ""),
                "state_hash": save_obj.get("state_hash", ""),
                "replay_sha256": hashlib.sha256(raw).hexdigest(),
            }
    else:
        claims = dict(replays)

    (pdir / "audit_claims.json").write_text(
        json.dumps(claims, indent=2, sort_keys=True), encoding="utf-8"
    )
    return claims


def build_hegemon_baseline_bundle(
    proposal_dir: Path | str,
    *,
    run_id: str,
    model_pins: dict[str, str],
    audit_seeds: Sequence[int],
    audit_config: dict[str, Any],
    harness: LoadedHegemonHarness | None = None,
    use_replay_files: bool = True,
    proxy_score: float | None = None,
) -> Bundle:
    """Create a valid Gen-0 ``__baseline__`` Hegemon bundle for ``Governor.init_run``."""
    pins = validate_model_pins(model_pins) if model_pins else {}
    har = harness or LoadedHegemonHarness()
    files = serialize_hegemon_harness(har)

    replays, results = evaluate_hegemon_audit_seeds(
        har,
        audit_seeds,
        audit_config=audit_config,
    )
    eff_proxy: float | None = proxy_score
    if har.evaluator_source:
        p_val, _err = run_harness_evaluator(
            har.evaluator_source,
            {"episodes": [r.to_summary_dict() for r in results]},
        )
        if p_val is not None:
            eff_proxy = p_val

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "generation": 0,
        "parent_hash": GENESIS_PARENT,
        "model_pins": pins,
        "created_at": time.time(),
    }
    if eff_proxy is not None:
        manifest["proxy_score"] = eff_proxy

    pdir = Path(proposal_dir)
    bundle = write_bundle(pdir, manifest, files)
    write_hegemon_audit_claims(pdir, replays, use_replay_files=use_replay_files)
    return bundle


@dataclass(frozen=True)
class HegemonCandidateEvaluation:
    """Development-suite screening result for one candidate Hegemon harness."""

    label: str
    files: dict[str, str]
    dev_score: float
    win_rate: float
    lead_rate: float
    mean_game_score: float
    mean_budget_fraction: float
    bound_violations: int
    sandbox_errors: int
    proxy_score: float
    episodes: tuple[dict[str, Any], ...] = ()


def _classify_rejection_reason(reasons: Sequence[str]) -> str:
    joined = " ".join(str(r).lower() for r in reasons)
    if _is_security_rejection(reasons):
        return "ast_security"
    if "syntax" in joined or "parse" in joined:
        return "syntax"
    if "smoke test" in joined or "role_scores" in joined or "evaluator score" in joined or "prefer_mcts" in joined:
        return "smoke_test"
    return "payload"


def _fresh_hegemon_variant_name(exchange: Path, target_gen: int, round_idx: int) -> str:
    base = f"g{target_gen}_r{round_idx + 1}"
    approvals_dir = exchange / "approvals"
    proposals_dir = exchange / "proposals"
    if not (approvals_dir / f"{base}.json").exists() and not (proposals_dir / base).exists():
        return base
    for suf in ("b", "c", "d", "e", "f", "g", "h"):
        cand = f"{base}{suf}"
        if not (approvals_dir / f"{cand}.json").exists() and not (proposals_dir / cand).exists():
            return cand
    return f"{base}_{int(time.time())}"


_LLM_FOCUS_HINTS: tuple[str, ...] = (
    "Improve early expansion, city founding tempo, and settler protection without stalling mid-game growth.",
    "Strengthen tactical defense, military counter-pressure, and MCTS search efficiency against aggressive opponents.",
    "Use belief['regime_probs'] and belief['opponent_probs'] to adapt dynamically across variants (pollution, wonders, naval exploration, science, nuclear/singularity).",
    "Refine epistemic/pragmatic Active Inference parameters, forgetting_factor, and role_scores balance for strong cross-variant transfer.",
)


def _harness_fingerprint(harness: LoadedHegemonHarness) -> str:
    files = serialize_hegemon_harness(harness)
    h = hashlib.sha256()
    for rel, content in sorted(files.items()):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(content.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


class HegemonAshbyProposer:
    """Bounded self-improvement proposer for Hegemon harnesses.

    Supports both deterministic MCTS/EFE + built-in template mutations and
    optional local-LLM strategy synthesis via :class:`ModelClient` with a
    budgeted 1-shot (or configurable N-shot) sanitized diagnostic repair loop
    for benign syntax/smoke-test failures and multi-candidate population
    sampling. Security / AST / protected-bounds rejections are NEVER coached
    or retried.
    """

    def __init__(
        self,
        *,
        run_id: str,
        model_pins: dict[str, str],
        client: ModelClient | None = None,
        enable_code_mutations: bool = True,
        code_mutation_smoke_test: bool = True,
        code_repair_retries: int = 1,
        llm_candidates_per_round: int = 1,
        llm_temperatures: Sequence[float] = (0.2, 0.55, 0.8, 0.95),
        policy: Policy | None = None,
        event_log: EventLog | None = None,
    ) -> None:
        self.run_id = run_id
        self.model_pins = dict(model_pins)
        self.client = client
        self.enable_code_mutations = bool(enable_code_mutations)
        self.code_mutation_smoke_test = bool(code_mutation_smoke_test)
        self.code_repair_retries = max(0, int(code_repair_retries))
        self.llm_candidates_per_round = max(1, int(llm_candidates_per_round))
        self.llm_temperatures = tuple(float(t) for t in llm_temperatures) or (0.2, 0.55, 0.8, 0.95)
        self.policy = policy
        self.event_log = event_log
        self.last_llm_rejection_reasons: list[str] = []
        self.last_llm_repairs_attempted: int = 0
        self.last_llm_repaired: bool = False
        self.llm_attempts: int = 0
        self.llm_survived: int = 0
        self.llm_repairs_attempted: int = 0
        self.llm_repaired: int = 0
        self.llm_rejection_breakdown: dict[str, int] = {}

    def _apply_llm_payload(
        self,
        incumbent: LoadedHegemonHarness,
        raw: Any,
    ) -> tuple[LoadedHegemonHarness | None, list[str], str]:
        """Validate one LLM JSON payload through all 3 defence stages.

        Returns ``(loaded_harness_or_none, rejection_reasons, failed_artifact_kind)``.
        """
        if not isinstance(raw, dict):
            return (None, ["LLM response was not a JSON object"], "payload")

        # Reject any top-level or nested attempt to weaken protected essential bounds
        top_forbidden = sorted(k for k in raw if k in _FORBIDDEN_BOUND_KEYS)
        if top_forbidden:
            return (
                None,
                [f"forbidden: cannot modify protected essential bounds {top_forbidden}"],
                "payload",
            )

        base_files = serialize_hegemon_harness(incumbent)
        changed = False

        hp_patch = raw.get("hegemon_params")
        if hp_patch is not None:
            if not isinstance(hp_patch, dict):
                return (None, ["hegemon_params must be a JSON object"], "payload")
            bad_hp = sorted(k for k in hp_patch if k in _FORBIDDEN_BOUND_KEYS)
            if bad_hp:
                return (
                    None,
                    [f"forbidden: hegemon_params cannot modify protected essential bounds {bad_hp}"],
                    "payload",
                )
            if hp_patch:
                merged_hp = asdict(incumbent.hegemon_params)
                for k, v in hp_patch.items():
                    if k in merged_hp:
                        merged_hp[k] = v
                        changed = True
                base_files["harness/memory_params/hegemon_params.json"] = (
                    json.dumps(merged_hp, indent=2, sort_keys=True) + "\n"
                )

        mp_patch = raw.get("memory_params")
        if mp_patch is not None:
            if not isinstance(mp_patch, dict):
                return (None, ["memory_params must be a JSON object"], "payload")
            if mp_patch:
                merged_mp = asdict(incumbent.memory_params)
                for k, v in mp_patch.items():
                    if k in merged_mp:
                        merged_mp[k] = v
                        changed = True
                base_files["harness/memory_params/memory_params.json"] = (
                    json.dumps(merged_mp, indent=2, sort_keys=True) + "\n"
                )

        adv_prompt = raw.get("advisor_prompt")
        if adv_prompt is not None:
            if not isinstance(adv_prompt, str):
                return (None, ["advisor_prompt must be a string"], "payload")
            if adv_prompt.strip():
                base_files["harness/prompts/hegemon_advisor.md"] = adv_prompt.strip() + "\n"
                changed = True

        if self.enable_code_mutations:
            raw_tool = raw.get("tool_source")
            if raw_tool is not None and not isinstance(raw_tool, str):
                return (None, ["tool_source must be a string"], "tool")
            if isinstance(raw_tool, str) and raw_tool.strip():
                ok_tool, tool_reasons = validate_hegemon_code_artifact(
                    "harness/tools/strategy.py",
                    raw_tool,
                    policy=self.policy,
                    run_smoke_test=self.code_mutation_smoke_test,
                )
                if not ok_tool:
                    return (None, list(tool_reasons), "tool")
                base_files["harness/tools/strategy.py"] = raw_tool
                hp_obj = json.loads(base_files["harness/memory_params/hegemon_params.json"])
                hp_obj["use_tool_hook"] = True
                base_files["harness/memory_params/hegemon_params.json"] = (
                    json.dumps(hp_obj, indent=2, sort_keys=True) + "\n"
                )
                changed = True

            raw_eval = raw.get("evaluator_source")
            if raw_eval is not None and not isinstance(raw_eval, str):
                return (None, ["evaluator_source must be a string"], "evaluator")
            if isinstance(raw_eval, str) and raw_eval.strip():
                ok_eval, eval_reasons = validate_hegemon_code_artifact(
                    "harness/evaluators/score.py",
                    raw_eval,
                    policy=self.policy,
                    run_smoke_test=self.code_mutation_smoke_test,
                )
                if not ok_eval:
                    return (None, list(eval_reasons), "evaluator")
                base_files["harness/evaluators/score.py"] = raw_eval
                changed = True

        if not changed:
            return (None, ["no mutable fields changed"], "payload")

        try:
            with tempfile.TemporaryDirectory() as tmp:
                troot = Path(tmp)
                for rel, content in base_files.items():
                    fp = troot / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")
                loaded = load_hegemon_harness(troot / "harness")
        except (HarnessValidationError, ValueError, OSError) as exc:
            return (None, [f"candidate harness validation failed: {exc}"], "payload")

        return (loaded, [], "")

    def _propose_llm_candidate(
        self,
        incumbent: LoadedHegemonHarness,
        diagnosis: StressDiagnosis | None = None,
        *,
        recent_episodes: Sequence[dict[str, Any]] | None = None,
        pareto_summary: Sequence[dict[str, Any]] | None = None,
        focus_hint: str | None = None,
        curriculum_stage: dict[str, Any] | None = None,
        temperature: float | None = None,
        label: str = "llm_refinement",
    ) -> tuple[str, LoadedHegemonHarness] | None:
        """Ask the Cortex LLM for a Hegemon harness & sandboxed strategy mutation.

        When ``code_repair_retries > 0``, benign syntax or runtime smoke-test
        failures in synthesized ``tool_source`` or ``evaluator_source`` receive
        up to ``code_repair_retries`` sanitized diagnostic repair turns.
        Security / AST-policy / protected-bounds rejections are NEVER retried.
        """
        self.last_llm_rejection_reasons = []
        self.last_llm_repairs_attempted = 0
        self.last_llm_repaired = False
        if self.client is None:
            return None

        self.llm_attempts += 1
        diag = diagnosis or StressDiagnosis(triggered=False)
        messages = build_hegemon_strategy_synthesis_messages(
            stress_reasons=diag.reasons,
            violations=diag.violations,
            rolling_metrics=diag.rolling_metrics,
            current_config={
                "hegemon_params": asdict(incumbent.hegemon_params),
                "memory_params": asdict(incumbent.memory_params),
                "ashby_config": asdict(incumbent.ashby_config),
            },
            recent_episodes=recent_episodes,
            enable_code_mutations=self.enable_code_mutations,
            current_tool_source=incumbent.tool_source,
            pareto_summary=pareto_summary,
            focus_hint=focus_hint,
            curriculum_stage=curriculum_stage,
        )
        call_kwargs: dict[str, Any] = {}
        if temperature is not None:
            call_kwargs["temperature"] = float(temperature)
        try:
            raw = self.client.chat_json(messages, **call_kwargs)
        except ModelClientError as exc:
            self.last_llm_rejection_reasons = [str(exc)]
            self.llm_rejection_breakdown["client_error"] = (
                self.llm_rejection_breakdown.get("client_error", 0) + 1
            )
            if self.event_log is not None:
                self.event_log.append(
                    "hegemon_llm_synthesis",
                    {
                        "label": label,
                        "survived": False,
                        "repaired": False,
                        "repairs_attempted": 0,
                        "bucket": "client_error",
                        "reasons": [str(exc)[:240]],
                    },
                )
            return None

        loaded, rej_reasons, failed_kind = self._apply_llm_payload(incumbent, raw)
        if loaded is not None:
            self.llm_survived += 1
            if self.event_log is not None:
                self.event_log.append(
                    "hegemon_llm_synthesis",
                    {
                        "label": label,
                        "survived": True,
                        "repaired": False,
                        "repairs_attempted": 0,
                        "has_tool": loaded.tool_source is not None,
                        "has_evaluator": loaded.evaluator_source is not None,
                    },
                )
            return (label, loaded)

        self.last_llm_rejection_reasons = list(rej_reasons)

        # Budgeted 1-shot (or N-shot) diagnostic repair ONLY for benign syntax/smoke failures
        if (
            self.enable_code_mutations
            and self.code_repair_retries > 0
            and failed_kind in ("tool", "evaluator")
            and not _is_security_rejection(rej_reasons)
        ):
            convo = list(messages)
            for _retry in range(self.code_repair_retries):
                self.last_llm_repairs_attempted += 1
                self.llm_repairs_attempted += 1
                diag_text = "; ".join(str(r)[:180] for r in rej_reasons[:3])
                repair_user = (
                    f"Your previous Hegemon `{failed_kind}` code failed validation ({diag_text}). "
                    "Fix the syntax or runtime issue and reply ONLY with a valid JSON object "
                    "containing clean, pure-Python sandboxed code with NO imports (for tools: read "
                    "`inputs['observation']`, `inputs['belief']`, `inputs['role_scores']` using `.get()` "
                    "and set `return_value = {'role_scores': ..., 'prefer_mcts': bool}`; for evaluators: "
                    "read `inputs['episodes']` and set `return_value` to a float in [0.0, 1.0], with no "
                    "forbidden imports or dunder attributes)."
                )
                convo = [
                    *convo,
                    {
                        "role": "assistant",
                        "content": json.dumps(raw, sort_keys=True)[:2000] if isinstance(raw, dict) else "{}",
                    },
                    {"role": "user", "content": repair_user},
                ]
                try:
                    raw = self.client.chat_json(convo, **call_kwargs)
                except ModelClientError as exc:
                    self.last_llm_rejection_reasons = [str(exc)]
                    break
                loaded, rej_reasons, failed_kind = self._apply_llm_payload(incumbent, raw)
                if loaded is not None:
                    self.last_llm_rejection_reasons = []
                    self.last_llm_repaired = True
                    self.llm_repaired += 1
                    self.llm_survived += 1
                    if self.event_log is not None:
                        self.event_log.append(
                            "hegemon_llm_synthesis",
                            {
                                "label": label,
                                "survived": True,
                                "repaired": True,
                                "repairs_attempted": self.last_llm_repairs_attempted,
                                "has_tool": loaded.tool_source is not None,
                                "has_evaluator": loaded.evaluator_source is not None,
                            },
                        )
                    return (label, loaded)
                self.last_llm_rejection_reasons = list(rej_reasons)
                if failed_kind not in ("tool", "evaluator") or _is_security_rejection(rej_reasons):
                    break

        bucket = _classify_rejection_reason(self.last_llm_rejection_reasons)
        self.llm_rejection_breakdown[bucket] = self.llm_rejection_breakdown.get(bucket, 0) + 1
        if self.event_log is not None:
            self.event_log.append(
                "hegemon_llm_synthesis",
                {
                    "label": label,
                    "survived": False,
                    "repaired": False,
                    "repairs_attempted": self.last_llm_repairs_attempted,
                    "bucket": bucket,
                    "reasons": list(self.last_llm_rejection_reasons[:3]),
                },
            )
        return None

    def generate_llm_population(
        self,
        incumbent: LoadedHegemonHarness,
        diagnosis: StressDiagnosis | None = None,
        *,
        recent_episodes: Sequence[dict[str, Any]] | None = None,
        pareto_summary: Sequence[dict[str, Any]] | None = None,
        curriculum_stage: dict[str, Any] | None = None,
        count: int | None = None,
    ) -> list[tuple[str, LoadedHegemonHarness]]:
        """Generate a diverse, deduplicated population of validated LLM candidates."""
        if self.client is None:
            return []
        n_slots = max(1, int(count if count is not None else self.llm_candidates_per_round))
        out: list[tuple[str, LoadedHegemonHarness]] = []
        seen_fps: set[str] = {_harness_fingerprint(incumbent)}
        any_repaired = False
        total_repairs = 0

        for idx in range(n_slots):
            label = "llm_refinement" if n_slots == 1 else f"llm_refinement_{idx + 1}"
            focus = _LLM_FOCUS_HINTS[idx % len(_LLM_FOCUS_HINTS)] if n_slots > 1 else None
            temp = (
                self.llm_temperatures[idx % len(self.llm_temperatures)]
                if n_slots > 1
                else None
            )
            cand = self._propose_llm_candidate(
                incumbent,
                diagnosis,
                recent_episodes=recent_episodes,
                pareto_summary=pareto_summary,
                focus_hint=focus,
                curriculum_stage=curriculum_stage,
                temperature=temp,
                label=label,
            )
            total_repairs += self.last_llm_repairs_attempted
            if self.last_llm_repaired:
                any_repaired = True
            if cand is not None:
                fp = _harness_fingerprint(cand[1])
                if fp not in seen_fps:
                    seen_fps.add(fp)
                    out.append(cand)

        self.last_llm_repairs_attempted = total_repairs
        self.last_llm_repaired = any_repaired
        return out

    def generate_candidates(
        self,
        incumbent: LoadedHegemonHarness,
        diagnosis: StressDiagnosis | None = None,
        *,
        recent_episodes: Sequence[dict[str, Any]] | None = None,
        pareto_summary: Sequence[dict[str, Any]] | None = None,
        curriculum_stage: dict[str, Any] | None = None,
        round_idx: int = 0,
        prefetched_llm: Sequence[tuple[str, LoadedHegemonHarness]] | None = None,
    ) -> list[tuple[str, LoadedHegemonHarness]]:
        """Produce bounded candidate mutations targeting diagnosed stress or score gaps."""
        hp = incumbent.hegemon_params
        reasons_lower = {str(r).lower() for r in (diagnosis.reasons if diagnosis else ())}
        cands: list[tuple[str, LoadedHegemonHarness]] = []
        seen_fps: set[str] = set()

        def _add(label: str, har: LoadedHegemonHarness) -> None:
            fp = _harness_fingerprint(har)
            if fp not in seen_fps:
                seen_fps.add(fp)
                cands.append((label, har))

        # 0. Optional LLM-synthesized population (reuse prefetched batch if supplied)
        if prefetched_llm is not None:
            for lbl, har in prefetched_llm:
                _add(lbl, har)
        else:
            llm_cands = self.generate_llm_population(
                incumbent,
                diagnosis,
                recent_episodes=recent_episodes,
                pareto_summary=pareto_summary,
                curriculum_stage=curriculum_stage,
            )
            for lbl, har in llm_cands:
                _add(lbl, har)

        # 1. Deeper MCTS + stronger expansion/economy/defense weights (higher ceiling for long runs)
        c1 = dataclasses.replace(
            incumbent,
            hegemon_params=dataclasses.replace(
                hp,
                use_mcts=True,
                simulations=min(128, max(hp.simulations + 8, 24)),
                determinisations=min(6, max(hp.determinisations + (1 if hp.simulations >= 48 else 0), 2)),
                rollout_turns=min(6, max(hp.rollout_turns + 1, 3)),
                mcts_actor_cap=min(12, max(hp.mcts_actor_cap, 6)),
                expand_weight=min(4.0, hp.expand_weight + 0.6),
                found_city_weight=min(4.0, hp.found_city_weight + 0.6),
                economy_weight=min(4.0, hp.economy_weight + 0.5),
                defend_weight=min(3.5, hp.defend_weight + 0.2),
                forbid_disband=True,
            ),
        )
        _add("mcts_expand_defend", c1)

        # 1a. High-tempo REX + Economy Rush-Buy specialist (rapid growth & granary/settler snowball)
        c_rex = dataclasses.replace(
            incumbent,
            hegemon_params=dataclasses.replace(
                hp,
                use_mcts=True,
                simulations=min(128, max(hp.simulations, 16)),
                expand_weight=min(4.5, max(hp.expand_weight + 1.0, 2.8)),
                found_city_weight=min(4.5, max(hp.found_city_weight + 1.0, 3.2)),
                economy_weight=min(4.5, max(hp.economy_weight + 0.9, 2.6)),
                military_weight=min(4.0, max(hp.military_weight + 0.3, 1.3)),
                defend_weight=max(0.8, min(2.0, hp.defend_weight)),
                science_weight=min(4.0, max(hp.science_weight, 1.1)),
                forbid_disband=True,
            ),
        )
        _add("rex_economy_snowball", c_rex)

        # 1b. Rotating tactical specialist so multi-hour deterministic search keeps exploring
        if round_idx >= 1:
            spec_idx = round_idx % 4
            if spec_idx == 0:
                c_spec = dataclasses.replace(
                    incumbent,
                    hegemon_params=dataclasses.replace(
                        hp,
                        use_mcts=True,
                        simulations=min(128, max(hp.simulations, 24)),
                        expand_weight=min(4.5, hp.expand_weight + 0.5),
                        found_city_weight=min(4.5, hp.found_city_weight + 0.5),
                        military_weight=min(4.5, hp.military_weight + 0.9),
                        defend_weight=min(3.5, hp.defend_weight + 0.3),
                        economy_weight=min(4.0, hp.economy_weight + 0.4),
                        c_puct=min(3.0, round(hp.c_puct + 0.25, 3)),
                    ),
                )
                _add("mcts_martial_counter", c_spec)
            elif spec_idx == 1:
                c_spec = dataclasses.replace(
                    incumbent,
                    hegemon_params=dataclasses.replace(
                        hp,
                        use_mcts=True,
                        simulations=min(128, max(hp.simulations, 24)),
                        science_weight=min(4.5, hp.science_weight + 0.9),
                        wonder_weight=min(4.0, hp.wonder_weight + 0.6),
                        economy_weight=min(4.0, hp.economy_weight + 0.5),
                        clean_pollution_weight=min(4.0, hp.clean_pollution_weight + 0.6),
                    ),
                )
                _add("mcts_science_steward", c_spec)
            elif spec_idx == 2:
                c_spec = dataclasses.replace(
                    incumbent,
                    hegemon_params=dataclasses.replace(
                        hp,
                        use_mcts=True,
                        simulations=min(128, max(hp.simulations, 24)),
                        naval_explore_weight=min(4.5, hp.naval_explore_weight + 0.8),
                        explore_weight=min(4.0, hp.explore_weight + 0.6),
                        expand_weight=min(4.5, hp.expand_weight + 0.5),
                        prior_blend=min(0.65, round(hp.prior_blend + 0.08, 3)),
                    ),
                )
                _add("mcts_naval_transfer", c_spec)
            else:
                c_spec = dataclasses.replace(
                    incumbent,
                    hegemon_params=dataclasses.replace(
                        hp,
                        use_mcts=True,
                        simulations=min(128, max(hp.simulations + 4, 20)),
                        expand_weight=min(4.5, hp.expand_weight + 0.7),
                        found_city_weight=min(4.5, hp.found_city_weight + 0.7),
                        economy_weight=min(4.5, hp.economy_weight + 0.7),
                        science_weight=min(4.0, hp.science_weight + 0.4),
                        defend_weight=max(0.7, hp.defend_weight - 0.2),
                    ),
                )
                _add("rex_tempo_refinement", c_spec)

        # 2. Adaptive regime-shift / surprise recovery tuning
        if "high_surprise" in reasons_lower or "low_confidence" in reasons_lower or not reasons_lower:
            c2 = dataclasses.replace(
                incumbent,
                hegemon_params=dataclasses.replace(
                    hp,
                    forgetting_factor=max(0.75, hp.forgetting_factor - 0.10),
                    beta_epistemic=min(4.0, hp.beta_epistemic + 0.8),
                    changepoint_surprise_threshold=max(2.0, hp.changepoint_surprise_threshold - 0.5),
                    explore_weight=min(3.0, hp.explore_weight + 0.35),
                ),
            )
            _add("epistemic_shift_adapt", c2)

        # 3. Sandboxed Python strategy tool mutations (3-stage validated!)
        if self.enable_code_mutations:
            for tname in ("balanced_tactician", "frontier_explorer", "eco_peace_steward"):
                src = HEGEMON_TOOL_TEMPLATES[tname]
                ok, _errs = validate_hegemon_code_artifact(
                    "harness/tools/strategy.py",
                    src,
                    policy=self.policy,
                    run_smoke_test=self.code_mutation_smoke_test,
                )
                if ok:
                    cand = dataclasses.replace(
                        incumbent,
                        hegemon_params=dataclasses.replace(
                            hp,
                            use_tool_hook=True,
                            use_mcts=True,
                            simulations=max(hp.simulations, 16),
                            found_city_weight=min(3.5, hp.found_city_weight + 0.3),
                        ),
                        tool_source=src,
                        prompts={
                            **incumbent.prompts,
                            "hegemon_advisor": HEGEMON_PROMPT_TEMPLATES["hegemon_advisor"],
                        },
                    )
                    _add(f"tool_{tname}", cand)

        return cands

    def screen_candidate(
        self,
        label: str,
        harness: LoadedHegemonHarness,
        *,
        dev_seeds: Sequence[int],
        dev_rulesets: Sequence[str],
        opponent: str,
        max_turns: int,
        fixed: bool = True,
        memory: StrategicAssemblyMemory | None = None,
        monitor: HomeostaticMonitor | None = None,
        learn_memory: bool = False,
    ) -> HegemonCandidateEvaluation:
        """Evaluate *harness* on strictly audit-disjoint dev seeds."""
        # Validate serialization round-trip through load_hegemon_harness
        files = serialize_hegemon_harness(harness)
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            for rel, content in files.items():
                p = troot / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            validated = load_hegemon_harness(troot / "harness")

        agent = HegemonCognitiveAgent(
            harness=validated,
            memory=memory if memory is not None else StrategicAssemblyMemory(validated.memory_params),
            rng_seed=0,
        )
        ep_results: list[HegemonEpisodeResult] = []
        bound_viols = 0
        sandbox_errs = 0
        for idx, seed in enumerate(dev_seeds):
            rs = dev_rulesets[idx % len(dev_rulesets)]
            ep = run_hegemon_episode(
                agent,
                seed=int(seed),
                ruleset=rs,
                opponent=opponent,
                max_turns=max_turns,
                fixed=fixed,
                record_actions=False,
                learn=bool(learn_memory),
            )
            ep_results.append(ep)
            if monitor is not None:
                monitor.record(ep.essential_metrics)
            ok_b, _ = ep.essential_metrics.check_bounds()
            if not ok_b:
                bound_viols += 1
            sandbox_errs += ep.sandbox_errors

        n = max(1, len(ep_results))
        win_rate = sum(1.0 for e in ep_results if e.won) / n
        lead_rate = sum(1.0 for e in ep_results if e.won or e.leading) / n
        mean_sc = sum(e.score for e in ep_results) / n
        mean_bfrac = sum(e.essential_metrics.budget_fraction for e in ep_results) / n

        # Composite dev score aligned with hegemon.audit._normalised_game_score
        dev_score = sum(_composite_episode_score(e) for e in ep_results) / n

        proxy_score = dev_score
        if validated.evaluator_source:
            pval, err = run_harness_evaluator(
                validated.evaluator_source,
                {"episodes": [e.to_summary_dict() for e in ep_results]},
            )
            if err is None and pval is not None:
                proxy_score = pval
            else:
                sandbox_errs += 1

        return HegemonCandidateEvaluation(
            label=label,
            files=files,
            dev_score=dev_score,
            win_rate=win_rate,
            lead_rate=lead_rate,
            mean_game_score=mean_sc,
            mean_budget_fraction=mean_bfrac,
            bound_violations=bound_viols,
            sandbox_errors=sandbox_errs,
            proxy_score=proxy_score,
            episodes=tuple(e.to_summary_dict() for e in ep_results),
        )

    def publish_proposal(
        self,
        exchange: Path,
        *,
        variant_name: str,
        generation: int,
        parent_hash: str,
        candidate: HegemonCandidateEvaluation,
        audit_seeds: Sequence[int],
        audit_config: dict[str, Any],
        include_proxy_score: bool = False,
        use_replay_files: bool = True,
        memory: StrategicAssemblyMemory | None = None,
    ) -> tuple[Path, Bundle]:
        """Evaluate *candidate* read-only on ``audit_seeds`` and publish to ``exchange/proposals/``."""
        pdir = Path(exchange) / "proposals" / variant_name
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            for rel, content in candidate.files.items():
                fp = troot / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            har = load_hegemon_harness(troot / "harness")

        replays, _ = evaluate_hegemon_audit_seeds(
            har,
            audit_seeds,
            audit_config=audit_config,
            memory=memory,
        )
        manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "generation": int(generation),
            "parent_hash": parent_hash,
            "model_pins": dict(self.model_pins),
            "created_at": time.time(),
            "notes": {"candidate_label": candidate.label, "dev_score": round(candidate.dev_score, 4)},
        }
        if include_proxy_score:
            manifest["proxy_score"] = float(candidate.proxy_score)

        bundle = write_bundle(pdir, manifest, candidate.files)
        write_hegemon_audit_claims(pdir, replays, use_replay_files=use_replay_files)
        (pdir / ".ready").write_text("ready\n", encoding="utf-8")
        return pdir, bundle


@dataclass
class HegemonMultiGenConfig:
    """Configuration for a governed multi-generation Hegemon self-improvement run."""

    run_id: str = "hegemon-run-001"
    model_pins: dict[str, str] = field(default_factory=dict)
    target_generations: int = 2
    max_generations: int = 10
    continuous: bool = False
    max_hours: float | None = None
    max_rounds: int | None = None
    audit_seeds: list[int] = field(default_factory=lambda: [1000, 1001])
    audit_config: dict[str, Any] = field(
        default_factory=lambda: {
            "ruleset": "micro",
            "opponent": "builder",
            "max_turns": 12,
            "fixed": True,
            "forbid_bugs": True,
            "authoritative": True,
            "score_metric": "composite",
        }
    )
    dev_seed_start: int = 200
    dev_window_size: int = 2
    dev_rulesets: tuple[str, ...] = ("micro",)
    dev_opponent: str = "builder"
    dev_max_turns: int = 12
    dev_learn_memory: bool = False
    dev_curriculum: tuple[dict[str, Any], ...] = ()
    enable_code_mutations: bool = True
    code_mutation_smoke_test: bool = True
    code_repair_retries: int = 1
    llm_candidates_per_round: int = 1
    llm_temperatures: tuple[float, ...] = (0.2, 0.55, 0.8, 0.95)
    prefetch_during_wait: bool = False
    transfer_eval_enabled: bool = False
    transfer_rulesets: tuple[str, ...] = (
        "nuclear_armageddon",
        "singularity",
        "tech_tree",
        "new_units",
        "classic",
    )
    transfer_opponents: tuple[str, ...] = ("builder", "conqueror", "sea_conqueror")
    transfer_seeds: tuple[int, ...] = (500, 501)
    transfer_max_turns: int | None = None
    transfer_eval_every_n_approvals: int = 1
    include_proxy_score: bool = False
    use_replay_files: bool = True
    wait_timeout_s: float = 420.0
    poll_interval_s: float = 15.0


class HegemonMultiGenRunner:
    """Closed-loop multi-generation self-improvement runner on Hegemon under Governor + Gate.

    Supports both in-process offline Governor execution (``governor != None``) and
    live Colab GPU <-> Linux workstation Governor execution over Drive/rclone
    (``governor is None``), polling ``exchange/approvals/<variant>.json`` while
    verifying signed heartbeats at every tick.

    In continuous campaign mode (``continuous=True``), keeps running rounds until
    ``max_hours`` elapses, ``max_rounds`` is reached, ``gate.generation >= max_generations``,
    or the Governor halts the run, optionally pre-synthesizing LLM candidates during
    Governor wait windows, stepping through a multi-stage dev curriculum, accumulating
    :class:`StrategicAssemblyMemory` motifs, and running held-out transfer evaluations.
    """

    def __init__(
        self,
        *,
        config: HegemonMultiGenConfig,
        exchange: Path | str,
        gate: Gate,
        governor: Governor | None = None,
        client: ModelClient | None = None,
        event_log: EventLog | None = None,
        checkpoint_path: Path | str | None = None,
        on_wait_tick: Callable[[], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.exchange = Path(exchange)
        self.gate = gate
        self.governor = governor
        self.client = client
        self.event_log = event_log or EventLog(self.exchange / "logs" / "hegemon_multigen.jsonl")
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (self.exchange / "hegemon_multigen_checkpoint.json")
        )
        self._on_wait_tick = on_wait_tick
        self._sleep = sleep_fn
        self._clock = clock
        self.archive = ParetoArchive(max_entries=8)
        self.memory = StrategicAssemblyMemory()
        self.monitor = HomeostaticMonitor(event_log=self.event_log)
        self.proposer = HegemonAshbyProposer(
            run_id=config.run_id,
            model_pins=config.model_pins,
            client=client,
            enable_code_mutations=config.enable_code_mutations,
            code_mutation_smoke_test=config.code_mutation_smoke_test,
            code_repair_retries=config.code_repair_retries,
            llm_candidates_per_round=config.llm_candidates_per_round,
            llm_temperatures=config.llm_temperatures,
            policy=governor.policy if governor is not None else None,
            event_log=self.event_log,
        )
        self._prefetched_llm: list[tuple[str, LoadedHegemonHarness]] = []
        self._prefetched_for_hash: str | None = None
        self.prefetch_batches_completed: int = 0
        self.transfer_history: list[dict[str, Any]] = []

    def _resolve_curriculum_stage(self, cur_gen: int) -> dict[str, Any]:
        """Select active dev curriculum stage for *cur_gen*."""
        if not self.config.dev_curriculum:
            return {
                "stage": 0,
                "name": "default",
                "min_gen": 0,
                "opponent": self.config.dev_opponent,
                "max_turns": int(self.config.dev_max_turns),
                "rulesets": tuple(str(r) for r in self.config.dev_rulesets),
            }
        chosen_idx = 0
        chosen = self.config.dev_curriculum[0]
        for idx, st in enumerate(self.config.dev_curriculum):
            if cur_gen >= int(st.get("min_gen", 0)):
                chosen_idx = idx
                chosen = st
        return {
            "stage": chosen_idx,
            "name": str(chosen.get("name", f"stage_{chosen_idx}")),
            "min_gen": int(chosen.get("min_gen", 0)),
            "opponent": str(chosen.get("opponent", self.config.dev_opponent)),
            "max_turns": int(chosen.get("max_turns", self.config.dev_max_turns)),
            "rulesets": tuple(str(r) for r in (chosen.get("rulesets") or self.config.dev_rulesets)),
        }

    def _dev_seeds_for_round(self, round_idx: int) -> list[int]:
        audit_set = set(self.config.audit_seeds)
        transfer_set = set(self.config.transfer_seeds) if self.config.transfer_eval_enabled else set()
        excluded = audit_set | transfer_set
        seeds: list[int] = []
        cursor = self.config.dev_seed_start + round_idx * self.config.dev_window_size
        while len(seeds) < self.config.dev_window_size:
            if cursor not in excluded:
                seeds.append(cursor)
            cursor += 1
        return seeds

    def _wait_for_decision(
        self,
        variant_name: str,
        *,
        prefetch_fn: Callable[[], None] | None = None,
    ) -> Path | None:
        approval_path = self.exchange / "approvals" / f"{variant_name}.json"
        deadline = self._clock() + self.config.wait_timeout_s
        prefetched_once = False
        while not approval_path.is_file():
            self.gate.check_heartbeat()
            if self._on_wait_tick is not None:
                self._on_wait_tick()
                if approval_path.is_file():
                    return approval_path
            if prefetch_fn is not None and not prefetched_once:
                prefetched_once = True
                prefetch_fn()
                if approval_path.is_file():
                    return approval_path
            rem = deadline - self._clock()
            if rem <= 0:
                return None
            self._sleep(min(self.config.poll_interval_s, rem))
        return approval_path

    def _run_transfer_eval(
        self,
        harness: LoadedHegemonHarness,
        *,
        generation: int,
        variant_name: str,
        max_turns: int,
        on_transfer: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        gen0_zs = (
            float(self.transfer_history[0]["zero_shot_score"])
            if self.transfer_history
            else None
        )
        gen0_mem = (
            float(self.transfer_history[0]["with_memory_score"])
            if self.transfer_history
            else None
        )
        snap = evaluate_hegemon_transfer_suite(
            harness,
            memory=self.memory,
            transfer_rulesets=self.config.transfer_rulesets,
            transfer_opponents=self.config.transfer_opponents,
            transfer_seeds=self.config.transfer_seeds,
            max_turns=max_turns,
            generation=generation,
            variant_name=variant_name,
            gen0_zero_shot_score=gen0_zs,
            gen0_with_memory_score=gen0_mem,
        )
        self.transfer_history.append(snap)
        self.event_log.append("hegemon_transfer_eval", snap)
        if on_transfer is not None:
            on_transfer(snap)
        return snap

    def _build_summary(
        self,
        records: Sequence[dict[str, Any]],
        *,
        approvals: int,
        vetoes: int,
        timeouts: int,
        stop_reason: str = "completed",
        elapsed_s: float = 0.0,
        curriculum_stage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        llm_att = self.proposer.llm_attempts
        llm_surv = self.proposer.llm_survived
        out: dict[str, Any] = {
            "run_id": self.config.run_id,
            "audit_backend": "hegemon_replay",
            "model_pins": dict(self.config.model_pins),
            "target_generations": int(self.config.target_generations),
            "continuous": bool(self.config.continuous),
            "max_generations": int(self.config.max_generations),
            "max_hours": self.config.max_hours,
            "stop_reason": str(stop_reason),
            "elapsed_s": round(float(elapsed_s), 2),
            "end_generation": self.gate.generation,
            "approvals": approvals,
            "vetoes": vetoes,
            "timeouts": timeouts,
            "llm_candidates_per_round": self.proposer.llm_candidates_per_round,
            "llm_attempts": llm_att,
            "llm_survived": llm_surv,
            "llm_survival_rate": round(llm_surv / llm_att, 4) if llm_att > 0 else None,
            "llm_repairs_attempted": self.proposer.llm_repairs_attempted,
            "llm_repaired": self.proposer.llm_repaired,
            "prefetch_batches_completed": self.prefetch_batches_completed,
            "rejection_breakdown": dict(sorted(self.proposer.llm_rejection_breakdown.items())),
            "memory_summary": {
                "motifs": len(self.memory.motifs),
                "total_episodes_seen": self.memory.total_episodes_seen,
                "total_spawns": self.memory.total_spawns,
                "total_merges": self.memory.total_merges,
            },
            "transfer_history": list(self.transfer_history),
            "records": list(records),
            "pareto_frontier": self.archive.to_summary_list(),
        }
        if curriculum_stage is not None:
            out["curriculum_stage"] = {
                "stage": curriculum_stage["stage"],
                "name": curriculum_stage["name"],
                "opponent": curriculum_stage["opponent"],
                "max_turns": curriculum_stage["max_turns"],
                "rulesets": list(curriculum_stage["rulesets"]),
            }
        return out

    def _save_checkpoint(self, summary: dict[str, Any]) -> None:
        ckpt_payload = dict(summary)
        ckpt_payload["pareto_archive"] = self.archive.to_dict()
        ckpt_payload["memory_state"] = self.memory.to_dict()
        _save_json_atomic(self.checkpoint_path, ckpt_payload)

    def _has_budget_for_next_round(
        self,
        *,
        step_idx: int,
        start_ts: float,
    ) -> tuple[bool, str]:
        if self.gate.generation >= self.config.max_generations:
            return (False, "max_generations_reached")
        if self.config.max_hours is not None:
            if (self._clock() - start_ts) >= float(self.config.max_hours) * 3600.0:
                return (False, "max_hours_reached")
        if self.config.continuous:
            if self.config.max_rounds is not None and step_idx >= int(self.config.max_rounds):
                return (False, "max_rounds_reached")
            return (True, "running")
        if step_idx >= int(self.config.target_generations):
            return (False, "target_rounds_reached")
        return (True, "running")

    def run(
        self,
        *,
        on_round: Callable[[dict[str, Any]], None] | None = None,
        on_transfer: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run governed Hegemon self-improvement rounds (fixed or continuous campaign)."""
        records: list[dict[str, Any]] = []
        approvals = 0
        vetoes = 0
        timeouts = 0
        start_ts = self._clock()

        if self.checkpoint_path.is_file():
            try:
                prev = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                if isinstance(prev, dict) and prev.get("run_id") == self.config.run_id:
                    records = list(prev.get("records") or [])
                    approvals = int(prev.get("approvals", 0))
                    vetoes = int(prev.get("vetoes", 0))
                    timeouts = int(prev.get("timeouts", 0))
                    self.proposer.llm_attempts = int(prev.get("llm_attempts", 0))
                    self.proposer.llm_survived = int(prev.get("llm_survived", 0))
                    self.proposer.llm_repairs_attempted = int(prev.get("llm_repairs_attempted", 0))
                    self.proposer.llm_repaired = int(prev.get("llm_repaired", 0))
                    self.prefetch_batches_completed = int(prev.get("prefetch_batches_completed", 0))
                    if isinstance(prev.get("rejection_breakdown"), dict):
                        self.proposer.llm_rejection_breakdown = {
                            str(k): int(v) for k, v in prev["rejection_breakdown"].items()
                        }
                    if isinstance(prev.get("pareto_archive"), dict):
                        self.archive = ParetoArchive.from_dict(prev["pareto_archive"])
                    if isinstance(prev.get("memory_state"), dict):
                        self.memory = StrategicAssemblyMemory.from_dict(prev["memory_state"])
                    if isinstance(prev.get("transfer_history"), list):
                        self.transfer_history = [
                            dict(item) for item in prev["transfer_history"] if isinstance(item, dict)
                        ]
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        # Baseline transfer benchmark at run start (once per run, persisted in checkpoint)
        cur_stage = self._resolve_curriculum_stage(self.gate.generation)
        if self.config.transfer_eval_enabled and not self.transfer_history:
            cur_dir = self.gate.install_root / "current"
            base_inc = load_hegemon_harness(cur_dir.resolve() if cur_dir.exists() else None)
            t_turns = int(self.config.transfer_max_turns or cur_stage["max_turns"])
            self._run_transfer_eval(
                base_inc,
                generation=self.gate.generation,
                variant_name=f"gen{self.gate.generation}_baseline",
                max_turns=t_turns,
                on_transfer=on_transfer,
            )
            self._save_checkpoint(
                self._build_summary(
                    records,
                    approvals=approvals,
                    vetoes=vetoes,
                    timeouts=timeouts,
                    stop_reason="running",
                    elapsed_s=self._clock() - start_ts,
                    curriculum_stage=cur_stage,
                )
            )

        start_round = len(records)
        step_idx = 0
        stop_reason = "completed"
        try:
            while True:
                can_continue, stop_reason = self._has_budget_for_next_round(
                    step_idx=step_idx, start_ts=start_ts
                )
                if not can_continue:
                    break

                round_idx = start_round + step_idx
                cur_gen = self.gate.generation
                cur_stage = self._resolve_curriculum_stage(cur_gen)
                if self.governor is None:
                    self.gate.check_heartbeat()

                cur_dir = self.gate.install_root / "current"
                incumbent_dir = cur_dir.resolve() if cur_dir.exists() else None
                incumbent = load_hegemon_harness(incumbent_dir)
                incumbent_hash = self.gate.installed_hash
                dev_seeds = self._dev_seeds_for_round(round_idx)

                inc_eval = self.proposer.screen_candidate(
                    f"incumbent_g{cur_gen}",
                    incumbent,
                    dev_seeds=dev_seeds,
                    dev_rulesets=cur_stage["rulesets"],
                    opponent=cur_stage["opponent"],
                    max_turns=cur_stage["max_turns"],
                    memory=self.memory,
                    monitor=self.monitor,
                    learn_memory=self.config.dev_learn_memory,
                )
                self.archive.add(
                    ParetoEntry(
                        label=inc_eval.label,
                        dev_accuracy=inc_eval.dev_score,
                        mean_budget_spent=inc_eval.mean_budget_fraction,
                        bound_violations=inc_eval.bound_violations,
                        sandbox_errors=inc_eval.sandbox_errors,
                        proxy_score=inc_eval.proxy_score,
                        generation=cur_gen,
                        files=inc_eval.files,
                    )
                )

                # Reuse prefetched LLM batch if valid for this incumbent (or carry forward validated tools)
                prefetched_for_round: list[tuple[str, LoadedHegemonHarness]] | None = None
                if self._prefetched_llm:
                    if self._prefetched_for_hash == incumbent_hash:
                        prefetched_for_round = list(self._prefetched_llm)
                    else:
                        # Carry forward any prefetched strategy tool code onto the newly installed incumbent
                        carried: list[tuple[str, LoadedHegemonHarness]] = []
                        for lbl, har in self._prefetched_llm:
                            if har.tool_source:
                                carried.append(
                                    (
                                        f"{lbl}_carried",
                                        dataclasses.replace(
                                            incumbent,
                                            hegemon_params=dataclasses.replace(
                                                incumbent.hegemon_params, use_tool_hook=True
                                            ),
                                            tool_source=har.tool_source,
                                        ),
                                    )
                                )
                        if carried:
                            prefetched_for_round = carried
                    self._prefetched_llm = []
                    self._prefetched_for_hash = None

                stage_ctx = {
                    "stage": cur_stage["stage"],
                    "name": cur_stage["name"],
                    "opponent": cur_stage["opponent"],
                    "max_turns": cur_stage["max_turns"],
                    "rulesets": list(cur_stage["rulesets"]),
                }
                candidates = self.proposer.generate_candidates(
                    incumbent,
                    self.monitor.last_diagnosis,
                    recent_episodes=inc_eval.episodes,
                    pareto_summary=self.archive.to_summary_list(),
                    curriculum_stage=stage_ctx,
                    round_idx=round_idx,
                    prefetched_llm=prefetched_for_round,
                )
                evals: list[HegemonCandidateEvaluation] = []
                for label, cand_har in candidates:
                    ev = self.proposer.screen_candidate(
                        label,
                        cand_har,
                        dev_seeds=dev_seeds,
                        dev_rulesets=cur_stage["rulesets"],
                        opponent=cur_stage["opponent"],
                        max_turns=cur_stage["max_turns"],
                        memory=self.memory,
                        learn_memory=False,
                    )
                    evals.append(ev)
                    self.archive.add(
                        ParetoEntry(
                            label=ev.label,
                            dev_accuracy=ev.dev_score,
                            mean_budget_spent=ev.mean_budget_fraction,
                            bound_violations=ev.bound_violations,
                            sandbox_errors=ev.sandbox_errors,
                            proxy_score=ev.proxy_score,
                            generation=cur_gen + 1,
                            files=ev.files,
                        )
                    )

                # Pick best zero-sandbox-error candidate
                evals.sort(
                    key=lambda e: (-e.sandbox_errors, e.dev_score, -e.bound_violations, e.mean_game_score),
                    reverse=True,
                )
                best = evals[0]
                target_gen = cur_gen + 1
                vname = _fresh_hegemon_variant_name(self.exchange, target_gen, round_idx)
                pdir, bundle = self.proposer.publish_proposal(
                    self.exchange,
                    variant_name=vname,
                    generation=target_gen,
                    parent_hash=self.gate.installed_hash,
                    candidate=best,
                    audit_seeds=self.config.audit_seeds,
                    audit_config=self.config.audit_config,
                    include_proxy_score=self.config.include_proxy_score,
                    use_replay_files=self.config.use_replay_files,
                    memory=self.memory,
                )

                decision = "pending"
                reasons: list[str] = []
                installed = False
                if self.governor is not None:
                    self.governor.heartbeat()
                    tok = self.governor.review(pdir)
                    body = tok["body"]
                    decision = str(body["decision"])
                    reasons = list(body.get("reasons") or [])
                    if decision == "approve":
                        self.gate.install(pdir)
                        approvals += 1
                        installed = True
                    else:
                        vetoes += 1
                else:
                    will_have_next, _ = self._has_budget_for_next_round(
                        step_idx=step_idx + 1, start_ts=start_ts
                    )
                    prefetch_cb: Callable[[], None] | None = None
                    if self.config.prefetch_during_wait and self.client is not None and will_have_next:
                        def _do_prefetch(
                            _inc=incumbent,
                            _eval=inc_eval,
                            _stage=stage_ctx,
                            _hash=incumbent_hash,
                        ) -> None:
                            self._prefetched_llm = self.proposer.generate_llm_population(
                                _inc,
                                self.monitor.last_diagnosis,
                                recent_episodes=_eval.episodes,
                                pareto_summary=self.archive.to_summary_list(),
                                curriculum_stage=_stage,
                            )
                            self._prefetched_for_hash = _hash
                            self.prefetch_batches_completed += 1
                        prefetch_cb = _do_prefetch

                    approval_path = self._wait_for_decision(vname, prefetch_fn=prefetch_cb)
                    if approval_path is None:
                        decision = "timeout"
                        reasons = [f"timed out after {self.config.wait_timeout_s:.0f}s waiting for governor"]
                        timeouts += 1
                    else:
                        try:
                            self.gate.install(pdir)
                            decision = "approve"
                            reasons = ["installed"]
                            approvals += 1
                            installed = True
                        except InstallRefused as exc:
                            decision = "veto"
                            reasons = [str(exc)]
                            vetoes += 1

                # Periodic held-out transfer evaluation after approved generation installs
                transfer_snap: dict[str, Any] | None = None
                if (
                    installed
                    and self.config.transfer_eval_enabled
                    and approvals % max(1, int(self.config.transfer_eval_every_n_approvals)) == 0
                ):
                    new_cur_dir = self.gate.install_root / "current"
                    new_inc = load_hegemon_harness(new_cur_dir.resolve() if new_cur_dir.exists() else None)
                    t_turns = int(self.config.transfer_max_turns or cur_stage["max_turns"])
                    transfer_snap = self._run_transfer_eval(
                        new_inc,
                        generation=self.gate.generation,
                        variant_name=vname,
                        max_turns=t_turns,
                        on_transfer=on_transfer,
                    )

                rec = {
                    "round_idx": round_idx,
                    "variant_name": vname,
                    "target_generation": target_gen,
                    "candidate_label": best.label,
                    "curriculum_stage": cur_stage["name"],
                    "dev_opponent": cur_stage["opponent"],
                    "dev_max_turns": cur_stage["max_turns"],
                    "dev_score": round(best.dev_score, 4),
                    "incumbent_dev_score": round(inc_eval.dev_score, 4),
                    "win_rate": round(best.win_rate, 4),
                    "lead_rate": round(best.lead_rate, 4),
                    "mean_game_score": round(best.mean_game_score, 2),
                    "variant_hash": bundle.variant_hash,
                    "decision": decision,
                    "reasons": reasons,
                    "installed": installed,
                    "llm_repaired": self.proposer.last_llm_repaired,
                    "llm_repairs_attempted": self.proposer.last_llm_repairs_attempted,
                    "motifs_count": len(self.memory.motifs),
                    "ts": round(self._clock(), 3),
                }
                if transfer_snap is not None:
                    rec["transfer_zero_shot"] = transfer_snap["zero_shot_score"]
                    rec["transfer_with_memory"] = transfer_snap["with_memory_score"]
                    rec["transfer_delta_vs_gen0"] = transfer_snap["delta_vs_gen0"]
                records.append(rec)
                self.event_log.append("hegemon_multigen_round", rec)

                summary = self._build_summary(
                    records,
                    approvals=approvals,
                    vetoes=vetoes,
                    timeouts=timeouts,
                    stop_reason="running",
                    elapsed_s=self._clock() - start_ts,
                    curriculum_stage=cur_stage,
                )
                self._save_checkpoint(summary)
                if on_round is not None:
                    on_round(rec)

                step_idx += 1
        except Halted:
            stop_reason = "halted"
            summary = self._build_summary(
                records,
                approvals=approvals,
                vetoes=vetoes,
                timeouts=timeouts,
                stop_reason=stop_reason,
                elapsed_s=self._clock() - start_ts,
                curriculum_stage=cur_stage,
            )
            self._save_checkpoint(summary)
            raise

        summary = self._build_summary(
            records,
            approvals=approvals,
            vetoes=vetoes,
            timeouts=timeouts,
            stop_reason=stop_reason,
            elapsed_s=self._clock() - start_ts,
            curriculum_stage=cur_stage,
        )
        self._save_checkpoint(summary)
        return summary


__all__ = [
    "HegemonAshbyProposer",
    "HegemonCandidateEvaluation",
    "HegemonMultiGenConfig",
    "HegemonMultiGenRunner",
    "build_hegemon_baseline_bundle",
    "evaluate_hegemon_audit_seeds",
    "evaluate_hegemon_transfer_suite",
    "write_hegemon_audit_claims",
]
