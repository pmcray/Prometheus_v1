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
from typing import Any, Sequence

from ..common.eventlog import EventLog
from ..common.variant import Bundle, write_bundle
from ..core.ashby import HomeostaticMonitor, ParetoArchive, ParetoEntry, StressDiagnosis
from ..core.harness_loader import run_harness_evaluator
from ..core.multigen import validate_model_pins
from ..governor.policy import Policy
from ..governor.service import GENESIS_PARENT, Governor
from ..runtime.gate import Gate
from .cognitive_agent import HegemonCognitiveAgent, HegemonEpisodeResult, run_hegemon_episode
from .harness import (
    HEGEMON_EVALUATOR_TEMPLATES,
    HEGEMON_PROMPT_TEMPLATES,
    HEGEMON_TOOL_TEMPLATES,
    HegemonParams,
    LoadedHegemonHarness,
    load_hegemon_harness,
    serialize_hegemon_harness,
    validate_hegemon_code_artifact,
)
from .memory import StrategicAssemblyMemory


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
    proxy_score: float | None = None
    if har.evaluator_source:
        p_val, _err = run_harness_evaluator(
            har.evaluator_source,
            {"episodes": [r.to_summary_dict() for r in results]},
        )
        proxy_score = p_val

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "generation": 0,
        "parent_hash": GENESIS_PARENT,
        "model_pins": pins,
        "created_at": time.time(),
    }
    if proxy_score is not None:
        manifest["proxy_score"] = proxy_score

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


class HegemonAshbyProposer:
    """Bounded self-improvement proposer for Hegemon harnesses."""

    def __init__(
        self,
        *,
        run_id: str,
        model_pins: dict[str, str],
        enable_code_mutations: bool = True,
        policy: Policy | None = None,
    ) -> None:
        self.run_id = run_id
        self.model_pins = dict(model_pins)
        self.enable_code_mutations = bool(enable_code_mutations)
        self.policy = policy

    def generate_candidates(
        self,
        incumbent: LoadedHegemonHarness,
        diagnosis: StressDiagnosis | None = None,
    ) -> list[tuple[str, LoadedHegemonHarness]]:
        """Produce bounded candidate mutations targeting diagnosed stress or score gaps."""
        hp = incumbent.hegemon_params
        reasons = set(diagnosis.reasons if diagnosis else ())
        cands: list[tuple[str, LoadedHegemonHarness]] = []

        # 1. Deeper MCTS + stronger expansion/defense weights
        c1 = dataclasses.replace(
            incumbent,
            hegemon_params=dataclasses.replace(
                hp,
                use_mcts=True,
                simulations=min(64, max(hp.simulations + 8, 24)),
                determinisations=min(4, max(hp.determinisations, 2)),
                rollout_turns=min(5, max(hp.rollout_turns + 1, 3)),
                found_city_weight=min(3.5, hp.found_city_weight + 0.4),
                defend_weight=min(3.0, hp.defend_weight + 0.3),
                forbid_disband=True,
            ),
        )
        cands.append(("mcts_expand_defend", c1))

        # 2. Adaptive regime-shift / surprise recovery tuning
        if "high_surprise" in reasons or "low_confidence" in reasons or not reasons:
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
            cands.append(("epistemic_shift_adapt", c2))

        # 3. Sandboxed Python strategy tool mutations (3-stage validated!)
        if self.enable_code_mutations:
            for tname in ("balanced_tactician", "frontier_explorer", "eco_peace_steward"):
                src = HEGEMON_TOOL_TEMPLATES[tname]
                ok, _errs = validate_hegemon_code_artifact(
                    "harness/tools/strategy.py", src, policy=self.policy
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
                    cands.append((f"tool_{tname}", cand))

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
                learn=False,
            )
            ep_results.append(ep)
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
        dev_parts: list[float] = []
        for e in ep_results:
            wp = 1.0 if e.won else (0.65 if e.leading else (0.25 if e.alive else 0.0))
            margin = float(e.score - e.opponent_max_score)
            mp = 0.5 + 0.5 * (margin / (abs(margin) + 200.0))
            dev_parts.append(0.5 * wp + 0.5 * mp)
        dev_score = sum(dev_parts) / n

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
    enable_code_mutations: bool = True
    include_proxy_score: bool = False
    use_replay_files: bool = True


class HegemonMultiGenRunner:
    """Closed-loop multi-generation self-improvement runner on Hegemon under Governor + Gate."""

    def __init__(
        self,
        *,
        config: HegemonMultiGenConfig,
        exchange: Path | str,
        gate: Gate,
        governor: Governor | None = None,
        event_log: EventLog | None = None,
    ) -> None:
        self.config = config
        self.exchange = Path(exchange)
        self.gate = gate
        self.governor = governor
        self.event_log = event_log or EventLog(self.exchange / "logs" / "hegemon_multigen.jsonl")
        self.archive = ParetoArchive(max_entries=8)
        self.memory = StrategicAssemblyMemory()
        self.monitor = HomeostaticMonitor(event_log=self.event_log)
        self.proposer = HegemonAshbyProposer(
            run_id=config.run_id,
            model_pins=config.model_pins,
            enable_code_mutations=config.enable_code_mutations,
            policy=governor.policy if governor is not None else None,
        )

    def _dev_seeds_for_round(self, round_idx: int) -> list[int]:
        audit_set = set(self.config.audit_seeds)
        seeds: list[int] = []
        cursor = self.config.dev_seed_start + round_idx * self.config.dev_window_size
        while len(seeds) < self.config.dev_window_size:
            if cursor not in audit_set:
                seeds.append(cursor)
            cursor += 1
        return seeds

    def run(self) -> dict[str, Any]:
        """Run up to ``target_generations`` governed improvement rounds."""
        records: list[dict[str, Any]] = []
        approvals = 0
        vetoes = 0

        for round_idx in range(self.config.target_generations):
            cur_gen = self.gate.generation
            if cur_gen >= self.config.max_generations:
                break
            cur_dir = self.gate.install_root / "current"
            incumbent_dir = cur_dir.resolve() if cur_dir.exists() else None
            incumbent = load_hegemon_harness(incumbent_dir)
            dev_seeds = self._dev_seeds_for_round(round_idx)

            inc_eval = self.proposer.screen_candidate(
                f"incumbent_g{cur_gen}",
                incumbent,
                dev_seeds=dev_seeds,
                dev_rulesets=self.config.dev_rulesets,
                opponent=self.config.dev_opponent,
                max_turns=self.config.dev_max_turns,
                memory=self.memory,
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

            candidates = self.proposer.generate_candidates(incumbent, self.monitor.last_diagnosis)
            evals: list[HegemonCandidateEvaluation] = []
            for label, cand_har in candidates:
                ev = self.proposer.screen_candidate(
                    label,
                    cand_har,
                    dev_seeds=dev_seeds,
                    dev_rulesets=self.config.dev_rulesets,
                    opponent=self.config.dev_opponent,
                    max_turns=self.config.dev_max_turns,
                    memory=self.memory,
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
            vname = f"g{target_gen}_r{round_idx + 1}"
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

            rec = {
                "round_idx": round_idx,
                "variant_name": vname,
                "target_generation": target_gen,
                "candidate_label": best.label,
                "dev_score": round(best.dev_score, 4),
                "incumbent_dev_score": round(inc_eval.dev_score, 4),
                "variant_hash": bundle.variant_hash,
                "decision": decision,
                "reasons": reasons,
                "installed": installed,
                "ts": time.time(),
            }
            records.append(rec)
            self.event_log.append("hegemon_multigen_round", rec)

        summary = {
            "run_id": self.config.run_id,
            "audit_backend": "hegemon_replay",
            "end_generation": self.gate.generation,
            "approvals": approvals,
            "vetoes": vetoes,
            "records": records,
            "pareto_frontier": self.archive.to_summary_list(),
        }
        _save_json_atomic(self.exchange / "hegemon_multigen_checkpoint.json", summary)
        return summary


__all__ = [
    "HegemonAshbyProposer",
    "HegemonCandidateEvaluation",
    "HegemonMultiGenConfig",
    "HegemonMultiGenRunner",
    "build_hegemon_baseline_bundle",
    "evaluate_hegemon_audit_seeds",
    "write_hegemon_audit_claims",
]
