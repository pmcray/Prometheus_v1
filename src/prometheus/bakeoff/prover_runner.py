"""Phase 3 Lean 4 Prover Bake-Off Runner (Goedel-Prover-V2-8B & cortex comparison).

Runs resumable, Drive-checkpointed Lean 4 theorem-proving benchmarks with:
- Separate Lean 4.9.0 toolchain support (``lean_compat="4.9"`` +
  ``lean/PrometheusProver49``) kept completely isolated from the ``v4.34.1``
  ``decide`` ground-truth verification project (``lean/PrometheusLaws``).
- ``pass@k`` sampling (``attempts_per_world >= 1``).
- Strict anti-cheat validation on every attempt (never weakens
  :func:`validate_prover_source`).
- Optional :class:`Gate` heartbeat checks so the workstation kill switch halts
  long prover runs cleanly.
- Structured per-family pass rates, error breakdown, and Observatory-compatible
  JSON checkpoints (``prover_<model>.json``).
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..harness.client import ModelClient, ModelClientError
from ..harness.prover import ProverResult, run_prover_episode
from ..lab.lean_layer import PROVER_LEAN_TOOLCHAIN, prover_lean_project_dir
from ..lab.world import HiddenLawWorld
from ..runtime.gate import Gate
from .models import MODEL_REGISTRY, ModelSpec, spec_min_max_model_len

PROVER_BAKEOFF_MODELS: tuple[str, ...] = ("goedel-prover-v2-8b", "qwen3-8b")


@dataclass
class ProverBakeoffConfig:
    """Configuration for one Phase 3 Lean 4 prover bake-off run."""

    model_name: str = "goedel-prover-v2-8b"
    n_worlds: int = 50
    seeds: list[int] | None = None
    attempts_per_world: int = 1
    temperature: float = 0.0
    sample_temperature: float = 0.6
    max_tokens: int | None = None
    per_theorem_max_tokens: int | None = None
    fail_fast_on_400: bool = True
    client_timeout: float = 240.0
    client_max_retries: int = 1
    lean_compat: str = "4.9"
    lean_toolchain: str = PROVER_LEAN_TOOLCHAIN
    use_mathlib: bool = False
    use_structural_hints: bool = False
    use_lemma_handoff: bool = False
    prove_mode: str = "whole_file"
    prompt_style: str = "auto"
    repair_rounds: int = 0
    lean_project_dir: str | None = None
    lean_timeout: int = 60
    vllm_base_url: str = "http://localhost:8000/v1"
    checkpoint_path: str | None = None
    hf_commit: str | None = None
    check_health: bool = True

    def checkpoint_config_key(self) -> dict[str, Any]:
        """Return the config dimensions that must match to safely resume a checkpoint."""
        return {
            "model_name": self.model_name,
            "lean_toolchain": self.lean_toolchain,
            "lean_compat": self.lean_compat,
            "use_mathlib": bool(self.use_mathlib),
            "use_structural_hints": bool(self.use_structural_hints),
            "use_lemma_handoff": bool(self.use_lemma_handoff),
            "prove_mode": self.prove_mode,
            "prompt_style": self.prompt_style,
            "repair_rounds": int(self.repair_rounds),
            "attempts_per_world": int(self.attempts_per_world),
        }

    def __post_init__(self) -> None:
        if self.seeds is None:
            self.seeds = list(range(self.n_worlds))
        elif len(self.seeds) < self.n_worlds:
            raise ValueError(
                f"seeds length ({len(self.seeds)}) is smaller than n_worlds ({self.n_worlds})"
            )
        if self.lean_compat not in ("4.9", "4.34"):
            raise ValueError(f"unsupported lean_compat {self.lean_compat!r}")
        if self.attempts_per_world < 1:
            raise ValueError("attempts_per_world must be >= 1")
        if self.prove_mode not in ("whole_file", "per_theorem"):
            raise ValueError(f"unsupported prove_mode {self.prove_mode!r}")
        if self.repair_rounds < 0:
            raise ValueError("repair_rounds must be >= 0")

    def model_spec(self) -> ModelSpec:
        if self.model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model {self.model_name!r}. Known: {sorted(MODEL_REGISTRY)}"
            )
        return MODEL_REGISTRY[self.model_name]


@dataclass
class ProverBakeoffSummary:
    model_name: str
    hf_id: str
    hf_commit: str | None
    lean_toolchain: str
    lean_compat: str
    attempts_per_world: int
    n_worlds: int
    n_proved: int
    pass_rate: float
    mean_latency_s: float
    per_family_pass_rate: dict[str, float]
    error_breakdown: dict[str, int]
    results: list[ProverResult]
    use_mathlib: bool = False
    use_structural_hints: bool = False
    use_lemma_handoff: bool = False
    prove_mode: str = "whole_file"
    repair_rounds: int = 0
    mean_theorem_pass_rate: float = 0.0
    total_repairs_used: int = 0
    total_lemmas_handed_off: int = 0
    per_theorem_pass_rate: dict[str, float] = None  # type: ignore[assignment]
    repair_turn_histogram: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.per_theorem_pass_rate is None:
            self.per_theorem_pass_rate = {}
        if self.repair_turn_histogram is None:
            self.repair_turn_histogram = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "hf_id": self.hf_id,
            "hf_commit": self.hf_commit,
            "lean_toolchain": self.lean_toolchain,
            "lean_compat": self.lean_compat,
            "attempts_per_world": self.attempts_per_world,
            "use_mathlib": self.use_mathlib,
            "use_structural_hints": self.use_structural_hints,
            "use_lemma_handoff": self.use_lemma_handoff,
            "prove_mode": self.prove_mode,
            "repair_rounds": self.repair_rounds,
            "n_worlds": self.n_worlds,
            "n_proved": self.n_proved,
            "pass_rate": round(self.pass_rate, 4),
            "mean_theorem_pass_rate": round(self.mean_theorem_pass_rate, 4),
            "total_repairs_used": self.total_repairs_used,
            "total_lemmas_handed_off": self.total_lemmas_handed_off,
            "mean_latency_s": round(self.mean_latency_s, 3),
            "per_family_pass_rate": self.per_family_pass_rate,
            "per_theorem_pass_rate": self.per_theorem_pass_rate,
            "repair_turn_histogram": self.repair_turn_histogram,
            "error_breakdown": self.error_breakdown,
        }


def _is_fatal_http_400(error: str | None) -> bool:
    if not error:
        return False
    low = error.lower()
    return (
        "error code: 400" in low
        or "badrequesterror" in low
        or "maximum context length" in low
    )


def _save_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def summarise_prover_results(
    *,
    model_name: str,
    hf_id: str,
    hf_commit: str | None,
    lean_toolchain: str,
    lean_compat: str,
    attempts_per_world: int,
    results: list[ProverResult],
    use_mathlib: bool = False,
    use_structural_hints: bool = False,
    use_lemma_handoff: bool = False,
    prove_mode: str = "whole_file",
    repair_rounds: int = 0,
) -> ProverBakeoffSummary:
    n = len(results)
    if n == 0:
        return ProverBakeoffSummary(
            model_name=model_name,
            hf_id=hf_id,
            hf_commit=hf_commit,
            lean_toolchain=lean_toolchain,
            lean_compat=lean_compat,
            attempts_per_world=attempts_per_world,
            n_worlds=0,
            n_proved=0,
            pass_rate=0.0,
            mean_latency_s=0.0,
            per_family_pass_rate={},
            error_breakdown={},
            results=[],
            use_mathlib=use_mathlib,
            use_structural_hints=use_structural_hints,
            use_lemma_handoff=use_lemma_handoff,
            prove_mode=prove_mode,
            repair_rounds=repair_rounds,
            mean_theorem_pass_rate=0.0,
            total_repairs_used=0,
            total_lemmas_handed_off=0,
        )

    n_proved = sum(1 for r in results if r.proved)
    mean_lat = sum(r.latency_s for r in results) / n
    fam_totals: dict[str, list[bool]] = {}
    thm_totals: dict[str, list[bool]] = {}
    turn_counts: Counter[str] = Counter()
    err_counts: Counter[str] = Counter()
    thm_rates: list[float] = []
    total_repairs = 0
    total_handoffs = 0
    for r in results:
        fam_totals.setdefault(r.family, []).append(r.proved)
        if not r.proved:
            err_counts[r.error_kind or "unknown"] += 1
        if r.theorems_total > 0:
            thm_rates.append(r.theorems_proved / r.theorems_total)
        else:
            thm_rates.append(1.0 if r.proved else 0.0)
        for thm_name, ok in (r.per_theorem_status or {}).items():
            base_law = thm_name[4:] if thm_name.startswith("not_") else thm_name
            thm_totals.setdefault(base_law, []).append(bool(ok))
        for _thm_name, turn_idx in (r.per_theorem_winning_turn or {}).items():
            turn_counts[f"turn_{int(turn_idx)}"] += 1
        total_repairs += int(r.repairs_used)
        total_handoffs += int(getattr(r, "lemmas_handed_off", 0))

    per_family = {
        fam: round(sum(vals) / len(vals), 4)
        for fam, vals in sorted(fam_totals.items())
    }
    per_theorem = {
        law: round(sum(vals) / len(vals), 4)
        for law, vals in sorted(thm_totals.items())
    }
    mean_thm_rate = sum(thm_rates) / len(thm_rates) if thm_rates else 0.0
    return ProverBakeoffSummary(
        model_name=model_name,
        hf_id=hf_id,
        hf_commit=hf_commit,
        lean_toolchain=lean_toolchain,
        lean_compat=lean_compat,
        attempts_per_world=attempts_per_world,
        n_worlds=n,
        n_proved=n_proved,
        pass_rate=n_proved / n,
        mean_latency_s=mean_lat,
        per_family_pass_rate=per_family,
        error_breakdown=dict(sorted(err_counts.items())),
        results=results,
        use_mathlib=use_mathlib,
        use_structural_hints=use_structural_hints,
        use_lemma_handoff=use_lemma_handoff,
        prove_mode=prove_mode,
        repair_rounds=repair_rounds,
        mean_theorem_pass_rate=mean_thm_rate,
        total_repairs_used=total_repairs,
        total_lemmas_handed_off=total_handoffs,
        per_theorem_pass_rate=per_theorem,
        repair_turn_histogram=dict(sorted(turn_counts.items())),
    )


class ProverBakeoffRunner:
    """Resumable Lean 4 prover bake-off runner (supports Lean 4.9 & pass@k)."""

    def __init__(
        self,
        config: ProverBakeoffConfig,
        *,
        client: ModelClient | None = None,
        gate: Gate | None = None,
    ) -> None:
        self.config = config
        self.spec = config.model_spec()
        self._client = client
        self.gate = gate

    def _make_client(self) -> ModelClient:
        if self._client is not None:
            return self._client
        if self.config.max_tokens is not None:
            max_tokens = int(self.config.max_tokens)
        else:
            max_tokens = int(self.spec.default_max_tokens)
            min_ctx = spec_min_max_model_len(self.spec)
            if min_ctx is not None:
                # Leave room for system/user prompt tokens so vLLM never returns HTTP 400.
                safe_cap = max(512, min_ctx - 1024)
                max_tokens = min(max_tokens, safe_cap)
        return ModelClient(
            base_url=self.config.vllm_base_url,
            model_id=self.spec.hf_id,
            temperature=self.config.temperature,
            max_tokens=max_tokens,
            timeout=self.config.client_timeout,
            max_retries=self.config.client_max_retries,
            extra_body=dict(self.spec.extra_body),
        )

    def _resolve_project_dir(self) -> Path | None:
        if self.config.lean_project_dir:
            return Path(self.config.lean_project_dir)
        if self.config.lean_compat == "4.9":
            return prover_lean_project_dir()
        return None

    def _checkpoint_compatible(self, state: dict[str, Any]) -> bool:
        expected = self.config.checkpoint_config_key()
        for k, v in expected.items():
            if k not in state:
                # Legacy checkpoint missing new fields: only match if model/toolchain/compat agree
                # and an explicitly enabled new feature (like structural hints) isn't being turned on.
                if k in ("model_name", "lean_toolchain", "lean_compat"):
                    return False
                if k in ("use_structural_hints", "use_lemma_handoff") and bool(v):
                    return False
                continue
            if state.get(k) != v:
                return False
        return True

    def run(self, *, on_world: Any = None, on_theorem: Any = None) -> ProverBakeoffSummary:
        cfg = self.config
        client = self._make_client()
        proj_dir = self._resolve_project_dir()
        per_thm_max = cfg.per_theorem_max_tokens or self.spec.per_theorem_max_tokens
        if per_thm_max is None:
            per_thm_max = min(int(getattr(client, "max_tokens", 2048)), 2048)

        ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path else None
        if ckpt_path and ckpt_path.is_file():
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if self._checkpoint_compatible(loaded):
                state = loaded
            else:
                # Preserve previous checkpoint with mismatched config so nothing is lost
                backup = ckpt_path.with_name(f".{ckpt_path.stem}.prev.json")
                try:
                    backup.write_text(ckpt_path.read_text(encoding="utf-8"), encoding="utf-8")
                except OSError:
                    pass
                state = None
        else:
            state = None

        if state is None:
            state = {
                **cfg.checkpoint_config_key(),
                "hf_id": self.spec.hf_id,
                "hf_commit": cfg.hf_commit or self.spec.revision,
                "results": {},
            }

        assert cfg.seeds is not None
        target_seeds = cfg.seeds[: cfg.n_worlds]
        remaining_seeds = [s for s in target_seeds if str(s) not in state["results"]]

        if remaining_seeds and cfg.check_health:
            if not client.health_check():
                detail = (
                    f" ({client.last_health_error})"
                    if getattr(client, "last_health_error", None)
                    else ""
                )
                raise ModelClientError(
                    f"vLLM server at {cfg.vllm_base_url} failed health check for "
                    f"prover model {self.spec.hf_id!r}{detail}."
                )

        for idx, seed in enumerate(target_seeds, start=1):
            key = str(seed)
            if key in state["results"]:
                continue
            if self.gate is not None:
                self.gate.check_heartbeat()
            world = HiddenLawWorld(seed=seed)
            res = run_prover_episode(
                world,
                client,
                lean_timeout=cfg.lean_timeout,
                lean_compat=cfg.lean_compat,
                use_mathlib=cfg.use_mathlib,
                project_dir=proj_dir,
                attempts=cfg.attempts_per_world,
                sample_temperature=cfg.sample_temperature,
                prove_mode=cfg.prove_mode,
                prompt_style=cfg.prompt_style,
                repair_rounds=cfg.repair_rounds,
                per_theorem_max_tokens=per_thm_max,
                on_theorem=on_theorem,
                use_structural_hints=cfg.use_structural_hints,
                use_lemma_handoff=cfg.use_lemma_handoff,
            )
            if (
                cfg.fail_fast_on_400
                and not res.proved
                and res.error_kind == "client_error"
                and res.theorems_proved == 0
                and _is_fatal_http_400(res.error)
            ):
                raise ModelClientError(
                    f"Fatal HTTP 400 from vLLM on seed {seed} for model "
                    f"{self.spec.name!r} ({self.spec.hf_id}): {res.error} "
                    f"(checkpoint not written; check --max-model-len vs max_tokens "
                    f"and ensure MODEL_NAME matches the running vLLM server)."
                )
            state["results"][key] = res.to_dict()
            if ckpt_path is not None:
                _save_atomic(ckpt_path, state)
            if on_world is not None:
                on_world(idx, res)

        ordered_results: list[ProverResult] = []
        for s in target_seeds:
            raw = state["results"].get(str(s))
            if isinstance(raw, dict):
                ordered_results.append(
                    ProverResult(
                        seed=int(raw["seed"]),
                        family=str(raw["family"]),
                        proved=bool(raw["proved"]),
                        latency_s=float(raw.get("latency_s", 0.0)),
                        error=raw.get("error"),
                        attempts=int(raw.get("attempts", 1)),
                        winning_attempt=raw.get("winning_attempt"),
                        error_kind=raw.get("error_kind"),
                        lean_compat=str(raw.get("lean_compat", cfg.lean_compat)),
                        theorems_proved=int(raw.get("theorems_proved", 0)),
                        theorems_total=int(raw.get("theorems_total", 0)),
                        per_theorem_status=dict(raw.get("per_theorem_status") or {}),
                        per_theorem_repairs=dict(raw.get("per_theorem_repairs") or {}),
                        per_theorem_winning_turn=dict(raw.get("per_theorem_winning_turn") or {}),
                        repairs_used=int(raw.get("repairs_used", 0)),
                        used_mathlib=bool(raw.get("used_mathlib", cfg.use_mathlib)),
                        used_structural_hints=bool(raw.get("used_structural_hints", cfg.use_structural_hints)),
                        used_lemma_handoff=bool(raw.get("used_lemma_handoff", cfg.use_lemma_handoff)),
                        lemmas_handed_off=int(raw.get("lemmas_handed_off", 0)),
                        prove_mode=str(raw.get("prove_mode", cfg.prove_mode)),
                        prompt_style=str(raw.get("prompt_style", cfg.prompt_style)),
                    )
                )

        summary = summarise_prover_results(
            model_name=cfg.model_name,
            hf_id=self.spec.hf_id,
            hf_commit=state.get("hf_commit"),
            lean_toolchain=str(state.get("lean_toolchain", cfg.lean_toolchain)),
            lean_compat=str(state.get("lean_compat", cfg.lean_compat)),
            attempts_per_world=cfg.attempts_per_world,
            results=ordered_results,
            use_mathlib=bool(state.get("use_mathlib", cfg.use_mathlib)),
            use_structural_hints=bool(state.get("use_structural_hints", cfg.use_structural_hints)),
            use_lemma_handoff=bool(state.get("use_lemma_handoff", cfg.use_lemma_handoff)),
            prove_mode=str(state.get("prove_mode", cfg.prove_mode)),
            repair_rounds=int(state.get("repair_rounds", cfg.repair_rounds)),
        )
        if ckpt_path is not None:
            state["summary"] = summary.to_dict()
            _save_atomic(ckpt_path, state)
        return summary


def inspect_prover_checkpoint(path: Path | str) -> dict[str, Any]:
    """Read-only summary inspector for a resumable ``prover_<model>.json`` checkpoint."""
    p = Path(path)
    if not p.is_file():
        return {"exists": False, "path": str(p)}
    data = json.loads(p.read_text(encoding="utf-8"))
    results = data.get("results") or {}
    completed_seeds = sorted(int(k) for k in results if str(k).isdigit())
    n_proved = sum(1 for v in results.values() if isinstance(v, dict) and v.get("proved"))
    summary = data.get("summary") or {}
    return {
        "exists": True,
        "path": str(p),
        "model_name": data.get("model_name"),
        "lean_compat": data.get("lean_compat"),
        "prove_mode": data.get("prove_mode"),
        "use_mathlib": bool(data.get("use_mathlib", False)),
        "use_structural_hints": bool(data.get("use_structural_hints", False)),
        "use_lemma_handoff": bool(data.get("use_lemma_handoff", False)),
        "completed_worlds": len(completed_seeds),
        "proved_worlds": n_proved,
        "pass_rate": round(n_proved / max(1, len(completed_seeds)), 4) if completed_seeds else 0.0,
        "completed_seeds": completed_seeds,
        "summary": summary,
    }
