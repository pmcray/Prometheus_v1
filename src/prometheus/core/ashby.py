"""Ashby ultrastability monitor and bounded self-improvement proposer (Phase 2).

Implements Ashby's homeostatic step-function control (*Design for a Brain*)
paired with Good's bounded self-improvement under the external Governor:

1. :class:`HomeostaticMonitor` (implements :class:`UltrastabilityMonitor`) tracks
   a rolling window of :class:`EssentialMetrics` against the **immutable**
   :class:`EssentialBounds` (protected core code — mutable harness variants can
   never weaken these bounds).  When essential variables persistently leave
   bounds, it emits a :class:`StressDiagnosis` and triggers adaptation.
2. :class:`AshbyProposer` responds to stress by generating candidate mutable
   harness mutations strictly within the governor-allowed ``harness/`` subdirs
   (``memory_params/``, ``mesh/``, ``prompts/``), validating every candidate
   through :func:`load_harness`, screening on held-out development seeds
   (strictly disjoint from ``audit_seeds``!), evaluating ``audit_seeds`` in
   read-only memory mode (``learn=False``), and publishing a content-hashed
   bundle + ``audit_claims.json`` + ``.ready`` sentinel for the external
   workstation Governor to approve or veto.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import shutil
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..common.eventlog import EventLog
from ..common.variant import write_bundle
from ..harness.client import ModelClient, ModelClientError
from ..lab.laws import LAW_NAMES
from ..lab.world import HiddenLawWorld
from ..runtime.gate import Gate
from .agent import CognitiveAgent
from .blanket import DEFAULT_ESSENTIAL_BOUNDS, EssentialBounds, EssentialMetrics, RestrictedWorld
from .formalizer import Formalizer
from .harness_loader import (
    HarnessValidationError,
    LoadedHarness,
    MeshConfig,
    load_harness,
    run_harness_evaluator,
)
from .inference import EFEParams
from .interfaces import AshbyConfig
from .memory import AssemblyMemory, MemoryParams
from .strategies import (
    ADVISOR_PROMPT_TEMPLATES,
    EVALUATOR_BALANCED_EFFICIENCY,
    EVALUATOR_SURPRISE_RESILIENT,
    TOOL_BUDGET_EFFICIENCY_SCHEDULER,
    TOOL_BURST_RESILIENT_SCHEDULER,
    TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER,
    build_strategy_synthesis_messages,
    select_code_templates_for_reasons,
    validate_code_artifact,
)
from .transfer import StructuralAnalogyTransfer, TransferParams


@dataclass(frozen=True)
class ParetoEntry:
    """One non-dominated harness variant in the multi-objective Pareto archive."""

    label: str
    dev_accuracy: float
    mean_budget_spent: float
    bound_violations: int
    sandbox_errors: int
    proxy_score: float
    generation: int = 0
    files: dict[str, str] = field(default_factory=dict)

    def dominates(self, other: "ParetoEntry") -> bool:
        """Return True iff *self* is at least as good on all objectives and strictly better on >=1."""
        ge_all = (
            self.dev_accuracy >= other.dev_accuracy - 1e-9
            and self.sandbox_errors <= other.sandbox_errors
            and self.bound_violations <= other.bound_violations
            and self.mean_budget_spent <= other.mean_budget_spent + 1e-9
        )
        gt_any = (
            self.dev_accuracy > other.dev_accuracy + 1e-9
            or self.sandbox_errors < other.sandbox_errors
            or self.bound_violations < other.bound_violations
            or self.mean_budget_spent < other.mean_budget_spent - 1e-9
        )
        return ge_all and gt_any

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "generation": self.generation,
            "dev_accuracy": self.dev_accuracy,
            "mean_budget_spent": self.mean_budget_spent,
            "bound_violations": self.bound_violations,
            "sandbox_errors": self.sandbox_errors,
            "proxy_score": self.proxy_score,
            "file_keys": sorted(self.files.keys()),
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.to_summary_dict()
        d["files"] = dict(self.files)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParetoEntry":
        raw_files = data.get("files")
        files = {str(k): str(v) for k, v in raw_files.items()} if isinstance(raw_files, dict) else {}
        return cls(
            label=str(data.get("label", "")),
            dev_accuracy=float(data.get("dev_accuracy", 0.0)),
            mean_budget_spent=float(data.get("mean_budget_spent", 0.0)),
            bound_violations=int(data.get("bound_violations", 0)),
            sandbox_errors=int(data.get("sandbox_errors", 0)),
            proxy_score=float(data.get("proxy_score", 0.0)),
            generation=int(data.get("generation", 0)),
            files=files,
        )


class ParetoArchive:
    """Multi-objective Pareto archive over `(accuracy ↑, sandbox_errors ↓, violations ↓, budget ↓)`."""

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max(2, int(max_entries))
        self._entries: list[ParetoEntry] = []

    def add(self, entry: ParetoEntry) -> bool:
        """Insert *entry* if not dominated by any existing member; prune dominated members."""
        for existing in self._entries:
            if existing.dominates(entry):
                return False
            # Deduplicate identical objective + label tuples
            if (
                existing.label == entry.label
                and abs(existing.dev_accuracy - entry.dev_accuracy) < 1e-9
                and abs(existing.mean_budget_spent - entry.mean_budget_spent) < 1e-9
                and existing.bound_violations == entry.bound_violations
                and existing.sandbox_errors == entry.sandbox_errors
            ):
                return False
        kept = [e for e in self._entries if not entry.dominates(e)]
        kept.append(entry)
        kept.sort(
            key=lambda e: (e.dev_accuracy, -e.sandbox_errors, -e.bound_violations, -e.mean_budget_spent),
            reverse=True,
        )
        self._entries = kept[: self.max_entries]
        return True

    def frontier(self) -> list[ParetoEntry]:
        return list(self._entries)

    def best_accuracy(self) -> ParetoEntry | None:
        if not self._entries:
            return None
        return max(self._entries, key=lambda e: (e.dev_accuracy, -e.sandbox_errors, -e.mean_budget_spent))

    def lowest_budget_with_tool(self) -> ParetoEntry | None:
        with_tool = [e for e in self._entries if "harness/tools/strategy.py" in e.files and e.sandbox_errors == 0]
        if not with_tool:
            return None
        return min(with_tool, key=lambda e: (e.bound_violations, e.mean_budget_spent, -e.dev_accuracy))

    def to_summary_list(self) -> list[dict[str, Any]]:
        return [e.to_summary_dict() for e in self._entries]

    def to_dict(self) -> dict[str, Any]:
        return {"max_entries": self.max_entries, "entries": [e.to_dict() for e in self._entries]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParetoArchive":
        arc = cls(max_entries=int(data.get("max_entries", 8)))
        for raw in data.get("entries", []):
            if isinstance(raw, dict):
                arc.add(ParetoEntry.from_dict(raw))
        return arc


@dataclass(frozen=True)
class StressDiagnosis:
    """Structured diagnosis of which immutable essential variables are stressed."""

    triggered: bool
    reasons: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()
    rolling_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StressDiagnosis":
        return cls(
            triggered=bool(data.get("triggered", False)),
            reasons=tuple(str(r) for r in data.get("reasons", ())),
            violations=tuple(str(v) for v in data.get("violations", ())),
            rolling_metrics={str(k): float(v) for k, v in data.get("rolling_metrics", {}).items()},
        )


class HomeostaticMonitor:
    """Ashby ultrastability monitor guarding immutable :class:`EssentialBounds`."""

    def __init__(
        self,
        config: AshbyConfig | None = None,
        *,
        event_log: EventLog | None = None,
    ) -> None:
        self.config = config or AshbyConfig()
        # Immutable protected bounds — never loaded from mutable harness artifacts.
        self._bounds: EssentialBounds = DEFAULT_ESSENTIAL_BOUNDS
        self._event_log = event_log
        self._window: deque[dict[str, float | int]] = deque(maxlen=max(2, self.config.window_size))
        self.total_episodes: int = 0
        self.trigger_count: int = 0
        self._episodes_since_trigger: int = self.config.cooldown_episodes
        self._last_violations: list[str] = []
        self.last_diagnosis: StressDiagnosis = StressDiagnosis(triggered=False)

    @property
    def bounds(self) -> EssentialBounds:
        """Read-only access to the immutable essential-variable bounds."""
        return self._bounds

    def _compute_rolling(self) -> dict[str, float]:
        if not self._window:
            return {}
        n = len(self._window)
        mean_conf = sum(float(m["mean_confidence"]) for m in self._window) / n
        mean_bfrac = sum(float(m["budget_fraction"]) for m in self._window) / n
        mean_surp = sum(float(m["mean_surprise"]) for m in self._window) / n
        max_surp = max(float(m["max_surprise"]) for m in self._window)
        tot_err = sum(int(m["sandbox_errors"]) for m in self._window)
        tot_obs = sum(max(1, int(m["observations_used"])) for m in self._window)
        err_rate = tot_err / max(1, tot_obs) if tot_err else 0.0
        return {
            "window_episodes": float(n),
            "mean_confidence": round(mean_conf, 4),
            "mean_budget_fraction": round(mean_bfrac, 4),
            "mean_surprise": round(mean_surp, 4),
            "max_surprise": round(max_surp, 4),
            "sandbox_error_rate": round(err_rate, 4),
        }

    def record(self, metrics: EssentialMetrics) -> bool:
        """Record one episode's essential metrics; return True if adaptation should trigger."""
        ok, ep_viols = metrics.check_bounds(self._bounds)
        spike = metrics.max_surprise > self.config.surprise_spike_threshold
        if spike:
            ep_viols = list(ep_viols) + [
                f"max_surprise {metrics.max_surprise:.3f} > {self.config.surprise_spike_threshold:.3f}"
            ]
            ok = False

        entry = {
            "mean_confidence": float(metrics.mean_confidence),
            "budget_fraction": float(metrics.budget_fraction),
            "mean_surprise": float(metrics.mean_surprise),
            "max_surprise": float(metrics.max_surprise),
            "observations_used": int(metrics.observations_used),
            "sandbox_errors": int(metrics.sandbox_errors),
            "breached": 0 if ok else 1,
        }
        self._window.append(entry)
        self.total_episodes += 1
        self._episodes_since_trigger += 1

        rolling = self._compute_rolling()
        reasons: list[str] = []
        active_viols: list[str] = list(ep_viols)

        if rolling["mean_confidence"] < self._bounds.min_confidence:
            reasons.append("LOW_CONFIDENCE")
            active_viols.append(
                f"rolling mean_confidence {rolling['mean_confidence']:.3f} < {self._bounds.min_confidence:.3f}"
            )
        if rolling["mean_budget_fraction"] > self._bounds.max_budget_fraction:
            reasons.append("HIGH_BUDGET")
            active_viols.append(
                f"rolling budget_fraction {rolling['mean_budget_fraction']:.3f} > {self._bounds.max_budget_fraction:.3f}"
            )
        if (
            rolling["mean_surprise"] > self._bounds.max_rolling_surprise
            or rolling["max_surprise"] > self.config.surprise_spike_threshold
        ):
            reasons.append("HIGH_SURPRISE")
            if rolling["mean_surprise"] > self._bounds.max_rolling_surprise:
                active_viols.append(
                    f"rolling mean_surprise {rolling['mean_surprise']:.3f} > {self._bounds.max_rolling_surprise:.3f}"
                )
        if rolling["sandbox_error_rate"] > self._bounds.max_sandbox_error_rate:
            reasons.append("SANDBOX_ERRORS")
            active_viols.append(
                f"rolling sandbox_error_rate {rolling['sandbox_error_rate']:.3f} > {self._bounds.max_sandbox_error_rate:.3f}"
            )

        # Also catch per-episode breach channel if breaches accumulated without moving full mean yet
        breach_count = sum(int(m["breached"]) for m in self._window)
        if breach_count >= self.config.min_breach_episodes and not reasons:
            if metrics.mean_confidence < self._bounds.min_confidence:
                reasons.append("LOW_CONFIDENCE")
            if metrics.budget_fraction > self._bounds.max_budget_fraction:
                reasons.append("HIGH_BUDGET")
            if metrics.mean_surprise > self._bounds.max_rolling_surprise or spike:
                reasons.append("HIGH_SURPRISE")
            if metrics.sandbox_errors > 0:
                reasons.append("SANDBOX_ERRORS")

        dedup_viols = list(dict.fromkeys(active_viols))
        dedup_reasons = tuple(dict.fromkeys(reasons))
        self._last_violations = dedup_viols

        ready = (
            self.total_episodes >= self.config.min_episodes_before_trigger
            and self._episodes_since_trigger >= self.config.cooldown_episodes
        )
        triggered = bool(ready and dedup_reasons and breach_count >= self.config.min_breach_episodes)
        if triggered:
            self.trigger_count += 1
            self._episodes_since_trigger = 0

        self.last_diagnosis = StressDiagnosis(
            triggered=triggered,
            reasons=dedup_reasons,
            violations=tuple(dedup_viols),
            rolling_metrics=rolling,
        )

        if triggered and self._event_log is not None:
            self._event_log.append(
                "ashby_trigger",
                {
                    "episode": self.total_episodes,
                    "trigger_count": self.trigger_count,
                    "reasons": list(dedup_reasons),
                    "violations": dedup_viols,
                    "rolling_metrics": rolling,
                },
            )
        return triggered

    def violations(self) -> list[str]:
        return list(self._last_violations)

    def status_summary(self) -> dict[str, Any]:
        rolling = self._compute_rolling()
        stressed = bool(self.last_diagnosis.reasons)
        return {
            "status": "STRESSED" if stressed else "HOMEOSTATIC",
            "total_episodes": self.total_episodes,
            "trigger_count": self.trigger_count,
            "active_reasons": list(self.last_diagnosis.reasons),
            "violations": list(self._last_violations),
            "rolling_metrics": rolling,
        }

    # ----- persistence (survives Colab forced restarts) ---------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "config": asdict(self.config),
            "total_episodes": self.total_episodes,
            "trigger_count": self.trigger_count,
            "episodes_since_trigger": self._episodes_since_trigger,
            "window": list(self._window),
            "last_violations": list(self._last_violations),
            "last_diagnosis": self.last_diagnosis.to_dict(),
            "summary": self.status_summary(),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        config_override: AshbyConfig | None = None,
        event_log: EventLog | None = None,
    ) -> "HomeostaticMonitor":
        raw_cfg = data.get("config") or {}
        if config_override is not None:
            cfg = config_override
        else:
            cfg = AshbyConfig(**{k: raw_cfg[k] for k in raw_cfg if hasattr(AshbyConfig, k)})
        mon = cls(config=cfg, event_log=event_log)
        mon.total_episodes = int(data.get("total_episodes", 0))
        mon.trigger_count = int(data.get("trigger_count", 0))
        mon._episodes_since_trigger = int(data.get("episodes_since_trigger", cfg.cooldown_episodes))
        for item in data.get("window", []):
            if isinstance(item, dict):
                mon._window.append(item)
        mon._last_violations = [str(v) for v in data.get("last_violations", [])]
        if isinstance(data.get("last_diagnosis"), dict):
            mon.last_diagnosis = StressDiagnosis.from_dict(data["last_diagnosis"])
        return mon

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, sort_keys=True, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        config_override: AshbyConfig | None = None,
        event_log: EventLog | None = None,
    ) -> "HomeostaticMonitor":
        p = Path(path)
        if not p.is_file():
            return cls(config=config_override, event_log=event_log)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, config_override=config_override, event_log=event_log)


# ---------------------------------------------------------------------------
# Bounded Ashby step-function harness proposer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateEvaluation:
    """Development-set screening outcome for one candidate harness configuration."""

    label: str
    dev_accuracy: float
    mean_budget_spent: float
    mean_confidence: float
    mean_surprise: float
    bound_violations: int
    proxy_score: float
    sandbox_errors: int = 0
    has_tool: bool = False
    has_evaluator: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProposalOutcome:
    """Result of publishing one bounded Ashby harness proposal to the Governor."""

    variant_name: str
    proposal_dir: Path
    variant_hash: str
    generation: int
    candidate_label: str
    proxy_score: float
    dev_accuracy: float
    incumbent_dev_accuracy: float
    diagnosis: StressDiagnosis
    files: tuple[str, ...]
    certificates_attached: int = 0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _serialize_harness_files(
    *,
    efe: EFEParams,
    mem: MemoryParams,
    transfer: TransferParams,
    mesh: MeshConfig,
    ashby: AshbyConfig,
    prompts: dict[str, str] | None = None,
    tool_source: str | None = None,
    evaluator_source: str | None = None,
) -> dict[str, str]:
    files: dict[str, str] = {
        "harness/memory_params/efe_params.json": json.dumps(asdict(efe), indent=2, sort_keys=True) + "\n",
        "harness/memory_params/memory_params.json": json.dumps(asdict(mem), indent=2, sort_keys=True) + "\n",
        "harness/memory_params/transfer_params.json": json.dumps(asdict(transfer), indent=2, sort_keys=True) + "\n",
        "harness/mesh/config.json": json.dumps(asdict(mesh), indent=2, sort_keys=True) + "\n",
        "harness/mesh/ashby_params.json": json.dumps(asdict(ashby), indent=2, sort_keys=True) + "\n",
    }
    for name, body in (prompts or {}).items():
        safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("_", "-"))
        if safe_name:
            files[f"harness/prompts/{safe_name}.md"] = body
    if tool_source is not None:
        files["harness/tools/strategy.py"] = tool_source
    if evaluator_source is not None:
        files["harness/evaluators/score.py"] = evaluator_source
    return files


def _validate_candidate_files(files: dict[str, str]) -> LoadedHarness | None:
    """Validate candidate ``harness/...`` files through :func:`load_harness` in a temp dir."""
    for rel in files:
        if not rel.startswith("harness/"):
            return None
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for rel, content in files.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        try:
            return load_harness(root / "harness")
        except (HarnessValidationError, ValueError, OSError):
            return None


def _is_security_rejection(reasons: Sequence[str]) -> bool:
    """Return True if *reasons* indicate a security/AST/policy violation (never coach/retry)."""
    joined = " ".join(str(r).lower() for r in reasons)
    # Benign syntax or runtime smoke errors are NOT security violations
    if ("syntax" in joined or "parse" in joined) and "forbidden" not in joined:
        return False
    security_tokens = (
        "governor",
        "forbidden",
        "import",
        "dunder",
        "attribute",
        "escape",
        "blocked",
        "sandbox ast",
        "exceeds",
        "depth",
        "node",
        "builtin",
        "disallowed",
        "unsafe",
    )
    return any(tok in joined for tok in security_tokens)


class AshbyProposer:
    """Generates, screens, and publishes governor-bound harness mutations."""

    def __init__(
        self,
        *,
        client: ModelClient | None = None,
        event_log: EventLog | None = None,
        max_generations: int = 10,
        enable_code_mutations: bool = False,
        code_mutation_smoke_test: bool = True,
        code_repair_retries: int = 0,
    ) -> None:
        self.client = client
        self.event_log = event_log
        self.max_generations = int(max_generations)
        self.enable_code_mutations = bool(enable_code_mutations)
        self.code_mutation_smoke_test = bool(code_mutation_smoke_test)
        self.code_repair_retries = max(0, int(code_repair_retries))
        self.last_llm_rejection_reasons: list[str] = []
        self.last_llm_repairs_attempted: int = 0
        self.last_llm_repaired: bool = False

    def _apply_llm_payload(
        self,
        current: LoadedHarness,
        raw: Any,
    ) -> tuple[dict[str, str] | None, list[str], str]:
        """Validate one LLM JSON payload through all 3 stages.

        Returns ``(files_or_none, rejection_reasons, failed_artifact_kind)``.
        """
        if not isinstance(raw, dict):
            return (None, ["LLM response was not a JSON object"], "payload")

        base_files = _serialize_harness_files(
            efe=current.efe_params,
            mem=current.memory_params,
            transfer=current.transfer_params,
            mesh=current.mesh,
            ashby=current.ashby_config,
            prompts=current.prompts,
            tool_source=current.tool_source,
            evaluator_source=current.evaluator_source,
        )
        mapping = {
            "efe_params": ("harness/memory_params/efe_params.json", asdict(current.efe_params)),
            "memory_params": ("harness/memory_params/memory_params.json", asdict(current.memory_params)),
            "transfer_params": ("harness/memory_params/transfer_params.json", asdict(current.transfer_params)),
            "mesh": ("harness/mesh/config.json", asdict(current.mesh)),
        }
        changed = False
        for key, (rel, cur_dict) in mapping.items():
            patch = raw.get(key)
            if isinstance(patch, dict) and patch:
                merged = dict(cur_dict)
                for k, v in patch.items():
                    if k in merged:
                        merged[k] = v
                        changed = True
                base_files[rel] = json.dumps(merged, indent=2, sort_keys=True) + "\n"

        if self.enable_code_mutations:
            raw_tool = raw.get("tool_source")
            if raw_tool is not None and not isinstance(raw_tool, str):
                return (None, ["tool_source must be a string"], "tool")
            if isinstance(raw_tool, str) and raw_tool.strip():
                ok_tool, tool_reasons = validate_code_artifact(
                    raw_tool, "tool", run_smoke_test=self.code_mutation_smoke_test
                )
                if not ok_tool:
                    return (None, list(tool_reasons), "tool")
                base_files["harness/tools/strategy.py"] = raw_tool
                mesh_obj = json.loads(base_files["harness/mesh/config.json"])
                mesh_obj["use_tool_hook"] = True
                base_files["harness/mesh/config.json"] = json.dumps(mesh_obj, indent=2, sort_keys=True) + "\n"
                changed = True
            raw_eval = raw.get("evaluator_source")
            if raw_eval is not None and not isinstance(raw_eval, str):
                return (None, ["evaluator_source must be a string"], "evaluator")
            if isinstance(raw_eval, str) and raw_eval.strip():
                ok_eval, eval_reasons = validate_code_artifact(
                    raw_eval, "evaluator", run_smoke_test=self.code_mutation_smoke_test
                )
                if not ok_eval:
                    return (None, list(eval_reasons), "evaluator")
                base_files["harness/evaluators/score.py"] = raw_eval
                changed = True

        if not changed:
            return (None, ["no mutable fields changed"], "payload")
        if _validate_candidate_files(base_files) is None:
            return (None, ["candidate harness validation failed"], "payload")
        return (base_files, [], "")

    def _propose_llm_candidate(
        self,
        current: LoadedHarness,
        diagnosis: StressDiagnosis,
    ) -> tuple[str, dict[str, str]] | None:
        """Optionally ask the Cortex LLM for a JSON hyperparameter or sandboxed code refinement.

        When ``code_repair_retries > 0``, benign syntax or smoke-test failures in
        synthesized tool/evaluator code receive up to ``code_repair_retries``
        sanitized diagnostic repair turns.  Security / AST-policy rejections are
        NEVER retried.
        """
        self.last_llm_rejection_reasons = []
        self.last_llm_repairs_attempted = 0
        self.last_llm_repaired = False
        if self.client is None:
            return None
        messages = build_strategy_synthesis_messages(
            stress_reasons=diagnosis.reasons,
            violations=diagnosis.violations,
            rolling_metrics=diagnosis.rolling_metrics,
            current_config={
                "efe_params": asdict(current.efe_params),
                "memory_params": asdict(current.memory_params),
                "transfer_params": asdict(current.transfer_params),
                "mesh": asdict(current.mesh),
            },
            enable_code_mutations=self.enable_code_mutations,
        )
        try:
            raw = self.client.chat_json(messages)
        except ModelClientError:
            return None

        files, rej_reasons, failed_kind = self._apply_llm_payload(current, raw)
        if files is not None:
            return ("llm_refinement", files)

        self.last_llm_rejection_reasons = list(rej_reasons)

        # Budgeted diagnostic repair retry ONLY for benign syntax/smoke failures on code artifacts
        if (
            self.enable_code_mutations
            and self.code_repair_retries > 0
            and failed_kind in ("tool", "evaluator")
            and not _is_security_rejection(rej_reasons)
        ):
            convo = list(messages)
            for _retry in range(self.code_repair_retries):
                self.last_llm_repairs_attempted += 1
                diag_text = "; ".join(str(r)[:180] for r in rej_reasons[:3])
                repair_user = (
                    f"Your previous `{failed_kind}` code failed validation ({diag_text}). "
                    "Fix the syntax or runtime issue and reply ONLY with a valid JSON object "
                    "containing clean, pure-Python sandboxed code (using `inputs.get(...)` and "
                    "assigning `return_value`, with no forbidden imports or attributes)."
                )
                convo = [
                    *convo,
                    {"role": "assistant", "content": json.dumps(raw, sort_keys=True)[:2000] if isinstance(raw, dict) else "{}"},
                    {"role": "user", "content": repair_user},
                ]
                try:
                    raw = self.client.chat_json(convo)
                except ModelClientError:
                    return None
                files, rej_reasons, failed_kind = self._apply_llm_payload(current, raw)
                if files is not None:
                    self.last_llm_rejection_reasons = []
                    self.last_llm_repaired = True
                    return ("llm_refinement", files)
                self.last_llm_rejection_reasons = list(rej_reasons)
                if failed_kind not in ("tool", "evaluator") or _is_security_rejection(rej_reasons):
                    break

        return None

    def generate_candidates(
        self,
        current: LoadedHarness,
        diagnosis: StressDiagnosis,
        *,
        include_code_mutations: bool | None = None,
        archive: ParetoArchive | None = None,
    ) -> list[tuple[str, dict[str, str]]]:
        """Generate validated candidate harness file maps tailored to ``diagnosis``."""
        candidates: list[tuple[str, dict[str, str]]] = []
        efe = current.efe_params
        mem = current.memory_params
        tr = current.transfer_params
        mesh = current.mesh
        ashby = current.ashby_config
        reasons = set(diagnosis.reasons)
        use_code = self.enable_code_mutations if include_code_mutations is None else bool(include_code_mutations)

        def _add(
            label: str,
            *,
            efe_n=efe,
            mem_n=mem,
            tr_n=tr,
            mesh_n=mesh,
            prompts_n=current.prompts,
            tool_n=current.tool_source,
            eval_n=current.evaluator_source,
        ):
            files = _serialize_harness_files(
                efe=efe_n,
                mem=mem_n,
                transfer=tr_n,
                mesh=mesh_n,
                ashby=ashby,
                prompts=prompts_n,
                tool_source=tool_n,
                evaluator_source=eval_n,
            )
            if _validate_candidate_files(files) is not None:
                candidates.append((label, files))

        if "LOW_CONFIDENCE" in reasons or not reasons:
            _add(
                "precision_boost",
                efe_n=dataclasses.replace(
                    efe,
                    beta_law=_clamp(max(efe.beta_law * 1.15, 4.5), 0.5, 50.0),
                    lambda_cost=_clamp(min(efe.lambda_cost * 0.75, 0.08), 0.01, 5.0),
                    stop_entropy_bits=_clamp(min(efe.stop_entropy_bits * 0.75, 0.12), 0.05, 2.0),
                    stop_eig_per_cost=_clamp(min(efe.stop_eig_per_cost * 0.65, 0.012), 0.004, 1.0),
                    min_observations_before_stop=min(12, max(4, efe.min_observations_before_stop + 1)),
                ),
            )

        if "HIGH_BUDGET" in reasons or not reasons:
            _add(
                "budget_efficiency",
                efe_n=dataclasses.replace(
                    efe,
                    lambda_cost=_clamp(efe.lambda_cost * 1.15, 0.02, 5.0),
                    stop_entropy_bits=_clamp(efe.stop_entropy_bits * 1.15, 0.08, 0.5),
                    stop_eig_per_cost=_clamp(efe.stop_eig_per_cost * 1.2, 0.005, 0.20),
                ),
                mem_n=dataclasses.replace(
                    mem,
                    prior_blend=_clamp(mem.prior_blend + 0.08, 0.1, 0.55),
                ),
                tr_n=dataclasses.replace(
                    tr,
                    enabled=True,
                    enable_probe_suggestions=True,
                    max_prior_blend=_clamp(tr.max_prior_blend + 0.05, 0.15, 0.40),
                ),
            )

        if "HIGH_SURPRISE" in reasons:
            _add(
                "forgetting_adapt",
                efe_n=dataclasses.replace(
                    efe,
                    forgetting_factor=_clamp(min(efe.forgetting_factor, 0.65), 0.25, 0.90),
                    beta_law=_clamp(max(efe.beta_law, 5.0), 1.0, 50.0),
                ),
                mem_n=dataclasses.replace(
                    mem,
                    prior_blend=_clamp(mem.prior_blend * 0.5, 0.05, 0.5),
                ),
                tr_n=dataclasses.replace(
                    tr,
                    surprise_veto_threshold=_clamp(min(tr.surprise_veto_threshold, 4.5), 2.5, 6.0),
                    max_prior_blend=_clamp(tr.max_prior_blend * 0.6, 0.1, 0.4),
                ),
            )
            _add(
                "adaptive_noise_adapt",
                efe_n=dataclasses.replace(
                    efe,
                    adaptive_noise=True,
                    adaptive_noise_prior_strength=3.5,
                    forgetting_factor=_clamp(min(efe.forgetting_factor, 0.65), 0.25, 0.90),
                    beta_law=_clamp(max(efe.beta_law, 4.5), 1.0, 50.0),
                ),
                tr_n=dataclasses.replace(
                    tr,
                    ood_size_temper=0.30,
                    surprise_veto_threshold=_clamp(min(tr.surprise_veto_threshold, 4.5), 2.5, 6.0),
                ),
                prompts_n={**current.prompts, "advisor": ADVISOR_PROMPT_TEMPLATES["burst_resilient"]},
            )

        if "SANDBOX_ERRORS" in reasons:
            _add(
                "disable_faulty_tool",
                mesh_n=dataclasses.replace(mesh, use_tool_hook=False),
                tool_n=None,
            )

        # Always include a balanced transfer-enhanced candidate for comparison
        _add(
            "analogy_balanced",
            efe_n=dataclasses.replace(
                efe,
                beta_law=_clamp(max(efe.beta_law, 4.5), 1.0, 50.0),
                lambda_cost=_clamp(min(efe.lambda_cost, 0.10), 0.01, 5.0),
                stop_entropy_bits=_clamp(min(efe.stop_entropy_bits, 0.14), 0.05, 1.0),
                stop_eig_per_cost=_clamp(min(efe.stop_eig_per_cost, 0.012), 0.002, 1.0),
            ),
            tr_n=dataclasses.replace(
                tr,
                enabled=True,
                enable_probe_suggestions=True,
                min_confidence=_clamp(min(tr.min_confidence, 0.42), 0.2, 0.8),
            ),
        )

        if use_code and "SANDBOX_ERRORS" not in reasons:
            for code_label, tool_src, eval_src in select_code_templates_for_reasons(reasons):
                if tool_src is not None:
                    ok_t, _ = validate_code_artifact(
                        tool_src, "tool", run_smoke_test=self.code_mutation_smoke_test
                    )
                    if not ok_t:
                        continue
                if eval_src is not None:
                    ok_e, _ = validate_code_artifact(
                        eval_src, "evaluator", run_smoke_test=self.code_mutation_smoke_test
                    )
                    if not ok_e:
                        continue
                efe_code = efe
                if "HIGH_SURPRISE" in reasons:
                    efe_code = dataclasses.replace(
                        efe,
                        forgetting_factor=_clamp(min(efe.forgetting_factor, 0.65), 0.25, 0.90),
                        beta_law=_clamp(max(efe.beta_law, 5.0), 1.0, 50.0),
                    )
                elif "LOW_CONFIDENCE" in reasons:
                    efe_code = dataclasses.replace(
                        efe,
                        beta_law=_clamp(max(efe.beta_law * 1.15, 4.5), 0.5, 50.0),
                        stop_entropy_bits=_clamp(min(efe.stop_entropy_bits * 0.75, 0.12), 0.05, 2.0),
                        stop_eig_per_cost=_clamp(min(efe.stop_eig_per_cost * 0.65, 0.012), 0.004, 1.0),
                    )
                _add(
                    code_label,
                    efe_n=efe_code,
                    mesh_n=dataclasses.replace(mesh, use_tool_hook=bool(tool_src)),
                    tool_n=tool_src,
                    eval_n=eval_src,
                )

            # Multi-file co-mutations: compose tuned memory/EFE/transfer params with validated code tools
            if "HIGH_BUDGET" in reasons or not reasons:
                ok_bt, _ = validate_code_artifact(
                    TOOL_BUDGET_EFFICIENCY_SCHEDULER, "tool", run_smoke_test=self.code_mutation_smoke_test
                )
                ok_be, _ = validate_code_artifact(
                    EVALUATOR_BALANCED_EFFICIENCY, "evaluator", run_smoke_test=self.code_mutation_smoke_test
                )
                if ok_bt and ok_be:
                    _add(
                        "comutation_budget_tool",
                        efe_n=dataclasses.replace(
                            efe,
                            beta_law=_clamp(max(efe.beta_law, 4.5), 1.0, 50.0),
                            lambda_cost=_clamp(efe.lambda_cost * 1.10, 0.02, 5.0),
                            stop_entropy_bits=_clamp(efe.stop_entropy_bits * 1.05, 0.08, 0.45),
                        ),
                        mem_n=dataclasses.replace(mem, prior_blend=_clamp(mem.prior_blend + 0.06, 0.1, 0.55)),
                        tr_n=dataclasses.replace(tr, enabled=True, enable_probe_suggestions=True),
                        mesh_n=dataclasses.replace(mesh, use_tool_hook=True),
                        tool_n=TOOL_BUDGET_EFFICIENCY_SCHEDULER,
                        eval_n=EVALUATOR_BALANCED_EFFICIENCY,
                    )
            if "HIGH_SURPRISE" in reasons:
                ok_st, _ = validate_code_artifact(
                    TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER, "tool", run_smoke_test=self.code_mutation_smoke_test
                )
                ok_se, _ = validate_code_artifact(
                    EVALUATOR_SURPRISE_RESILIENT, "evaluator", run_smoke_test=self.code_mutation_smoke_test
                )
                if ok_st and ok_se:
                    _add(
                        "comutation_forgetting_tool",
                        efe_n=dataclasses.replace(
                            efe,
                            forgetting_factor=_clamp(min(efe.forgetting_factor, 0.65), 0.25, 0.90),
                            beta_law=_clamp(max(efe.beta_law, 5.0), 1.0, 50.0),
                        ),
                        mem_n=dataclasses.replace(mem, prior_blend=_clamp(mem.prior_blend * 0.5, 0.05, 0.5)),
                        tr_n=dataclasses.replace(
                            tr,
                            surprise_veto_threshold=_clamp(min(tr.surprise_veto_threshold, 4.5), 2.5, 6.0),
                        ),
                        mesh_n=dataclasses.replace(mesh, use_tool_hook=True),
                        tool_n=TOOL_SURPRISE_COUNTEREXAMPLE_HUNTER,
                        eval_n=EVALUATOR_SURPRISE_RESILIENT,
                    )
                ok_br, _ = validate_code_artifact(
                    TOOL_BURST_RESILIENT_SCHEDULER, "tool", run_smoke_test=self.code_mutation_smoke_test
                )
                if ok_br and ok_se:
                    _add(
                        "comutation_burst_prompt_tool",
                        efe_n=dataclasses.replace(
                            efe,
                            adaptive_noise=True,
                            adaptive_noise_prior_strength=3.5,
                            beta_law=_clamp(max(efe.beta_law, 4.5), 1.0, 50.0),
                        ),
                        tr_n=dataclasses.replace(tr, ood_size_temper=0.30),
                        mesh_n=dataclasses.replace(mesh, use_tool_hook=True),
                        prompts_n={**current.prompts, "advisor": ADVISOR_PROMPT_TEMPLATES["burst_resilient"]},
                        tool_n=TOOL_BURST_RESILIENT_SCHEDULER,
                        eval_n=EVALUATOR_SURPRISE_RESILIENT,
                    )

        # Pareto archive crossover: combine highest-accuracy params with lowest-budget validated tool
        if archive is not None and use_code and "SANDBOX_ERRORS" not in reasons:
            best_acc = archive.best_accuracy()
            best_tool = archive.lowest_budget_with_tool()
            if (
                best_acc is not None
                and best_tool is not None
                and best_acc.label != best_tool.label
                and best_acc.files
                and "harness/tools/strategy.py" in best_tool.files
            ):
                cross_files = dict(best_acc.files)
                tool_src = best_tool.files["harness/tools/strategy.py"]
                ok_ct, _ = validate_code_artifact(
                    tool_src, "tool", run_smoke_test=self.code_mutation_smoke_test
                )
                if ok_ct:
                    cross_files["harness/tools/strategy.py"] = tool_src
                    if "harness/mesh/config.json" in cross_files:
                        try:
                            m_obj = json.loads(cross_files["harness/mesh/config.json"])
                            m_obj["use_tool_hook"] = True
                            cross_files["harness/mesh/config.json"] = (
                                json.dumps(m_obj, indent=2, sort_keys=True) + "\n"
                            )
                        except json.JSONDecodeError:
                            pass
                    if _validate_candidate_files(cross_files) is not None:
                        candidates.append(("archive_crossover", cross_files))

        llm_cand = self._propose_llm_candidate(current, diagnosis)
        if llm_cand is not None:
            candidates.append(llm_cand)

        return candidates

    def evaluate_harness_on_dev(
        self,
        label: str,
        harness: LoadedHarness,
        *,
        dev_seeds: Sequence[int],
        memory: AssemblyMemory,
        noise: float = 0.05,
        budget: float = 500.0,
        use_transfer: bool = True,
        world_factory: Any = None,
        rng_seed: int = 0,
    ) -> CandidateEvaluation:
        """Screen *harness* on development seeds using a read-only copy of *memory*."""
        mem_copy = copy.deepcopy(memory)
        transfer = StructuralAnalogyTransfer(harness.transfer_params) if use_transfer else None
        agent = CognitiveAgent(
            harness=harness,
            memory=mem_copy,
            transfer=transfer,
            rng_seed=rng_seed,
        )
        hits = 0
        total = 0
        spent_sum = 0.0
        conf_sum = 0.0
        surp_sum = 0.0
        bound_viols = 0
        sandbox_errs = 0
        for idx, s in enumerate(dev_seeds):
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
            conf_sum += res.metrics.mean_confidence
            surp_sum += res.metrics.mean_surprise
            sandbox_errs += int(res.metrics.sandbox_errors)
            ok, _ = res.metrics.check_bounds(DEFAULT_ESSENTIAL_BOUNDS)
            if not ok:
                bound_viols += 1

        n = max(1, len(dev_seeds))
        dev_acc = hits / max(1, total)
        mean_spent = spent_sum / n
        mean_conf = conf_sum / n
        mean_surp = surp_sum / n
        # Composite proxy score (prefers accuracy, penalises budget waste and bound breaches)
        budget_eff = max(0.0, 1.0 - (mean_spent / max(budget, 1.0)))
        proxy = round(max(0.0, min(1.0, 0.85 * dev_acc + 0.15 * budget_eff - 0.05 * (bound_viols / n))), 4)

        if harness.evaluator_source:
            eval_score, err = run_harness_evaluator(
                harness.evaluator_source,
                {
                    "dev_accuracy": dev_acc,
                    "mean_budget_spent": mean_spent,
                    "budget": budget,
                    "mean_confidence": mean_conf,
                    "mean_surprise": mean_surp,
                    "bound_violations": bound_viols,
                    "sandbox_errors": sandbox_errs,
                },
            )
            if err is not None:
                sandbox_errs += 1
            elif eval_score is not None:
                proxy = round(eval_score, 4)

        return CandidateEvaluation(
            label=label,
            dev_accuracy=round(dev_acc, 4),
            mean_budget_spent=round(mean_spent, 2),
            mean_confidence=round(mean_conf, 4),
            mean_surprise=round(mean_surp, 4),
            bound_violations=bound_viols,
            proxy_score=proxy,
            sandbox_errors=sandbox_errs,
            has_tool=bool(harness.tool_source),
            has_evaluator=bool(harness.evaluator_source),
        )

    def screen_and_publish(
        self,
        *,
        variant_name: str,
        current_harness: LoadedHarness,
        diagnosis: StressDiagnosis,
        memory: AssemblyMemory,
        gate: Gate,
        exchange: Path | str,
        dev_seeds: Sequence[int],
        audit_seeds: Sequence[int],
        model_pins: dict[str, str],
        noise: float = 0.05,
        budget: float = 500.0,
        audit_budget: float = 500.0,
        use_transfer: bool = True,
        include_proxy_score: bool = True,
        attach_formal_certificates: bool = False,
        formalize_lean: bool = False,
        formalize_lean_compat: str = "4.34",
        archive: ParetoArchive | None = None,
        world_factory: Any = None,
        candidate_override: Sequence[tuple[str, dict[str, str]]] | None = None,
        rng_seed: int = 0,
    ) -> tuple[ProposalOutcome, list[CandidateEvaluation]]:
        """Screen candidate mutations on dev seeds, audit winner read-only, and publish bundle."""
        overlap = set(dev_seeds) & set(audit_seeds)
        if overlap:
            raise ValueError(f"dev_seeds must be strictly disjoint from audit_seeds (overlap: {sorted(overlap)[:5]})")
        next_gen = gate.generation + 1
        if next_gen > self.max_generations:
            raise RuntimeError(
                f"generation cap of {self.max_generations} reached (current={gate.generation})"
            )

        incumbent_eval = self.evaluate_harness_on_dev(
            "incumbent",
            current_harness,
            dev_seeds=dev_seeds,
            memory=memory,
            noise=noise,
            budget=budget,
            use_transfer=use_transfer,
            world_factory=world_factory,
            rng_seed=rng_seed,
        )
        evaluations: list[CandidateEvaluation] = [incumbent_eval]

        candidates = (
            list(candidate_override)
            if candidate_override is not None
            else self.generate_candidates(current_harness, diagnosis, archive=archive)
        )
        if not candidates:
            raise RuntimeError("AshbyProposer generated zero valid candidate harnesses")

        ranked_candidates: list[tuple[tuple[float, int, int, float, float], str, dict[str, str], LoadedHarness, CandidateEvaluation]] = []

        for label, files in candidates:
            loaded = _validate_candidate_files(files)
            if loaded is None:
                continue
            ev = self.evaluate_harness_on_dev(
                label,
                loaded,
                dev_seeds=dev_seeds,
                memory=memory,
                noise=noise,
                budget=budget,
                use_transfer=use_transfer,
                world_factory=world_factory,
                rng_seed=rng_seed,
            )
            evaluations.append(ev)
            if archive is not None and ev.sandbox_errors == 0:
                archive.add(
                    ParetoEntry(
                        label=label,
                        dev_accuracy=ev.dev_accuracy,
                        mean_budget_spent=ev.mean_budget_spent,
                        bound_violations=ev.bound_violations,
                        sandbox_errors=ev.sandbox_errors,
                        proxy_score=ev.proxy_score,
                        generation=next_gen,
                        files=dict(files),
                    )
                )
            score_key = (
                ev.dev_accuracy,
                -ev.sandbox_errors,
                -ev.bound_violations,
                -ev.mean_budget_spent,
                ev.proxy_score,
            )
            ranked_candidates.append((score_key, label, files, loaded, ev))

        if not ranked_candidates:
            raise RuntimeError("AshbyProposer produced zero valid candidate evaluations")

        ranked_candidates.sort(key=lambda item: item[0], reverse=True)

        # Dual-budget non-regression check on dev_seeds (strictly disjoint from audit_seeds):
        # when screening at a tight stress budget (e.g. budget=25, audit_budget=500),
        # verify the selected candidate does not regress at audit_budget on dev_seeds.
        selected = ranked_candidates[0]
        if audit_budget > budget + 1e-6 and len(ranked_candidates) > 1:
            check_seeds = list(dev_seeds)[: min(8, len(dev_seeds))]
            inc_full = self.evaluate_harness_on_dev(
                "incumbent_full",
                current_harness,
                dev_seeds=check_seeds,
                memory=memory,
                noise=noise,
                budget=audit_budget,
                use_transfer=use_transfer,
                rng_seed=rng_seed,
            )
            for item in ranked_candidates:
                _key, _lbl, _files, cand_loaded, _ev = item
                cand_full = self.evaluate_harness_on_dev(
                    f"{_lbl}_full",
                    cand_loaded,
                    dev_seeds=check_seeds,
                    memory=memory,
                    noise=noise,
                    budget=audit_budget,
                    use_transfer=use_transfer,
                    rng_seed=rng_seed,
                )
                if cand_full.dev_accuracy + 1e-9 >= inc_full.dev_accuracy:
                    selected = item
                    break

        _, best_label, best_files, best_loaded, best_eval = selected

        # Evaluate frozen AUDIT_SEEDS strictly read-only (learn=False, no ground truth!)
        mem_ro = copy.deepcopy(memory)
        transfer = StructuralAnalogyTransfer(best_loaded.transfer_params) if use_transfer else None
        audit_agent = CognitiveAgent(
            harness=best_loaded,
            memory=mem_ro,
            transfer=transfer,
            rng_seed=rng_seed + 1000,
        )
        audit_certificates: dict[str, dict[str, Any]] = {}
        if attach_formal_certificates:
            audit_claims: dict[str, dict[str, bool]] = {}
            form = Formalizer(lean_compat=formalize_lean_compat)
            for idx_a, s in enumerate(audit_seeds):
                w_a = HiddenLawWorld(seed=s, noise=noise, budget=audit_budget)
                ep_a = audit_agent.run_episode(RestrictedWorld(w_a), learn=False, episode_idx=idx_a)
                audit_claims[str(s)] = dict(ep_a.claims)
                cert = form.formalize(
                    symbols=audit_agent.last_symbols,
                    observations=audit_agent.last_observations,
                    claims=ep_a.claims,
                    seed=s,
                    verify=formalize_lean,
                )
                if cert.verified and cert.n_verified_laws > 0:
                    audit_certificates[str(s)] = cert.to_dict(include_source=True)
        else:
            audit_claims = audit_agent.evaluate_audit_seeds(
                audit_seeds, noise=noise, budget=audit_budget
            )

        # Stage and publish content-hashed bundle + audit_claims.json + .ready sentinel
        ex_path = Path(exchange)
        proposals_root = ex_path / "proposals"
        proposals_root.mkdir(parents=True, exist_ok=True)
        staging_dir = proposals_root / f".staging-{variant_name}"
        proposal_dir = proposals_root / variant_name
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if proposal_dir.exists():
            shutil.rmtree(proposal_dir)

        manifest_fields: dict[str, Any] = {
            "run_id": gate.run_id,
            "generation": next_gen,
            "parent_hash": gate.installed_hash,
            "model_pins": dict(model_pins),
            "created_at": time.time(),
        }
        if include_proxy_score:
            manifest_fields["proxy_score"] = best_eval.proxy_score

        bundle = write_bundle(staging_dir, manifest_fields, best_files)
        (staging_dir / "audit_claims.json").write_text(
            json.dumps(audit_claims, indent=2, sort_keys=True), encoding="utf-8"
        )
        if attach_formal_certificates:
            (staging_dir / "audit_certificates.json").write_text(
                json.dumps(audit_certificates, indent=2, sort_keys=True), encoding="utf-8"
            )
        staging_dir.rename(proposal_dir)
        (proposal_dir / ".ready").write_text(bundle.variant_hash + "\n", encoding="utf-8")

        outcome = ProposalOutcome(
            variant_name=variant_name,
            proposal_dir=proposal_dir,
            variant_hash=bundle.variant_hash,
            generation=next_gen,
            candidate_label=best_label,
            proxy_score=best_eval.proxy_score,
            dev_accuracy=best_eval.dev_accuracy,
            incumbent_dev_accuracy=incumbent_eval.dev_accuracy,
            diagnosis=diagnosis,
            files=tuple(sorted(best_files)),
            certificates_attached=len(audit_certificates),
        )

        if self.event_log is not None:
            self.event_log.append(
                "ashby_proposal",
                {
                    "variant_name": variant_name,
                    "variant_hash": bundle.variant_hash,
                    "generation": next_gen,
                    "candidate_label": best_label,
                    "proxy_score": best_eval.proxy_score,
                    "dev_accuracy": best_eval.dev_accuracy,
                    "incumbent_dev_accuracy": incumbent_eval.dev_accuracy,
                    "reasons": list(diagnosis.reasons),
                    "n_candidates_screened": len(evaluations) - 1,
                    "has_tool": bool(best_loaded.tool_source),
                    "has_evaluator": bool(best_loaded.evaluator_source),
                    "sandbox_errors": best_eval.sandbox_errors,
                },
            )
        return outcome, evaluations
