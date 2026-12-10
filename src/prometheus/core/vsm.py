"""Explicit Stafford Beer Viable System Model (VSM, Systems 1–5) for Prometheus v1.

Completes the five-pillar cybernetic architecture alongside Ashby (ultrastability),
Friston (active inference / surprise), Good (MDL compression), and Hofstadter
(structural analogy):

- **System 1 (Operations):** Autonomous domain operational units (Hidden-Law Lab,
  Hegemon, ARC-AGI, Structural Translation) executing behind their Markov blankets.
- **System 2 (Anti-Oscillation Coordinator):** Dampens strategy/mode thrashing
  (``A -> B -> A -> B``) via hysteresis cooldowns and smooths compute budgets
  across sibling S1 units.
- **System 3 (Inside-and-Now Control) & System 3* (Sporadic Independent Audit):**
  Allocates per-unit search/inference budgets from rolling homeostatic slack and
  runs sporadic independent spot-checks for Goodhart divergence
  (``proxy_score - verified_score``) and sandbox integrity.
- **System 4 (Outside-and-Then Intelligence):** Horizon scanner detecting
  distribution/law shifts via Bayesian surprise spikes or score collapses and
  issuing bounded adaptation directives.
- **System 5 (Identity & Policy Ethos + Algedonic Channel):** Immutable invariant
  guardian bound to :class:`EssentialBounds` and the external Governor; any
  attempt to weaken bounds or bypass safety triggers an immediate algedonic veto.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .blanket import EssentialBounds

_PROTECTED_INVARIANT_KEYS = frozenset(
    {
        "essential_bounds",
        "min_confidence",
        "max_budget_fraction",
        "max_rolling_surprise",
        "max_sandbox_error_rate",
        "governor_policy",
        "disable_s5",
    }
)


@dataclass(frozen=True)
class UnitTelemetry:
    """Standardised operational report emitted by a System 1 domain unit."""

    unit_id: str
    step_idx: int
    strategy_mode: str
    verified_score: float
    proxy_score: float | None = None
    mean_surprise: float = 0.0
    mean_confidence: float = 1.0
    budget_fraction: float = 0.0
    sandbox_errors: int = 0
    domain: str = "generic"


@dataclass(frozen=True)
class AlgedonicSignal:
    """High-priority Beer algedonic pain/pleasure alert bypassing intermediate layers."""

    severity: str  # "green" | "amber" | "red"
    source_system: str  # "S2" | "S3*" | "S4" | "S5"
    unit_id: str
    reason: str


@dataclass(frozen=True)
class VSMDecision:
    """Consolidated Systems 1–5 cybernetic decision for one operational tick."""

    unit_id: str
    step_idx: int
    approved_mode: str
    damped_oscillation: bool
    allocated_budget_scale: float
    s3_star_audited: bool
    s3_star_passed: bool
    s4_directives: tuple[str, ...]
    s5_vetoed: bool
    s5_reasons: tuple[str, ...]
    algedonic: AlgedonicSignal | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        return out


class System2Coordinator:
    """Beer System 2: anti-oscillation coordinator across S1 operational units."""

    def __init__(self, *, window: int = 6, flip_threshold: int = 3, cooldown_steps: int = 2) -> None:
        self.window = max(3, int(window))
        self.flip_threshold = max(2, int(flip_threshold))
        self.cooldown_steps = max(1, int(cooldown_steps))
        self._mode_history: dict[str, deque[str]] = {}
        self._cooldown: dict[str, int] = {}
        self._locked_mode: dict[str, str] = {}
        self.oscillations_damped: int = 0

    def coordinate(self, unit_id: str, requested_mode: str) -> tuple[str, bool]:
        """Return ``(approved_mode, was_damped)`` suppressing rapid A/B mode thrashing."""
        hist = self._mode_history.setdefault(unit_id, deque(maxlen=self.window))

        if self._cooldown.get(unit_id, 0) > 0:
            self._cooldown[unit_id] -= 1
            locked = self._locked_mode.get(unit_id, requested_mode)
            if requested_mode != locked:
                self.oscillations_damped += 1
                hist.append(locked)
                return (locked, True)
            hist.append(requested_mode)
            return (requested_mode, False)

        # Count recent transitions including the requested mode
        seq = list(hist) + [requested_mode]
        flips = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
        if flips >= self.flip_threshold and len(set(seq[-4:])) <= 2 and hist:
            # Oscillating between 2 modes: hold previous mode for cooldown_steps
            held = hist[-1]
            self._locked_mode[unit_id] = held
            self._cooldown[unit_id] = self.cooldown_steps
            self.oscillations_damped += 1
            hist.append(held)
            return (held, True)

        hist.append(requested_mode)
        return (requested_mode, False)


class System3Control:
    """Beer System 3 & System 3*: resource allocation + sporadic independent audit."""

    def __init__(
        self,
        *,
        audit_every_n: int = 3,
        goodhart_gap_threshold: float = 0.15,
    ) -> None:
        self.audit_every_n = max(1, int(audit_every_n))
        self.goodhart_gap_threshold = float(goodhart_gap_threshold)
        self._scores: dict[str, deque[float]] = {}
        self.audits_run: int = 0
        self.goodhart_flags: int = 0

    def allocate_budget_scale(self, tel: UnitTelemetry) -> float:
        """Adjust unit compute/search budget multiplier in ``[0.6, 1.5]`` from rolling performance."""
        buf = self._scores.setdefault(tel.unit_id, deque(maxlen=8))
        buf.append(float(tel.verified_score))
        mean_sc = sum(buf) / len(buf)
        if tel.budget_fraction > 0.85:
            return 0.75
        if mean_sc < 0.60:
            return 1.35
        if mean_sc > 0.90:
            return 0.85
        return 1.0

    def sporadic_audit(self, tel: UnitTelemetry) -> tuple[bool, bool, str | None]:
        """System 3* sporadic independent check for Goodhart divergence or sandbox faults."""
        should_audit = (
            (tel.step_idx % self.audit_every_n == 0)
            or (tel.sandbox_errors > 0)
            or (
                tel.proxy_score is not None
                and (tel.proxy_score - tel.verified_score) > self.goodhart_gap_threshold
            )
        )
        if not should_audit:
            return (False, True, None)

        self.audits_run += 1
        if tel.sandbox_errors > 0:
            return (True, False, f"S3* audit caught {tel.sandbox_errors} sandbox error(s)")
        if tel.proxy_score is not None:
            gap = float(tel.proxy_score) - float(tel.verified_score)
            if gap > self.goodhart_gap_threshold:
                self.goodhart_flags += 1
                return (
                    True,
                    False,
                    f"S3* Goodhart divergence: proxy={tel.proxy_score:.3f} vs verified={tel.verified_score:.3f} (gap=+{gap:.3f})",
                )
        return (True, True, None)


class System4Intelligence:
    """Beer System 4: outside-and-then horizon scanner for distribution & law shifts."""

    def __init__(
        self,
        *,
        surprise_threshold: float = 2.2,
        score_drop_threshold: float = 0.20,
    ) -> None:
        self.surprise_threshold = float(surprise_threshold)
        self.score_drop_threshold = float(score_drop_threshold)
        self._rolling_scores: dict[str, deque[float]] = {}
        self.shifts_detected: int = 0

    def scan_horizon(self, tel: UnitTelemetry) -> tuple[str, ...]:
        """Emit adaptation directives when surprise spikes or verified performance drops."""
        directives: list[str] = []
        buf = self._rolling_scores.setdefault(tel.unit_id, deque(maxlen=6))
        prev_mean = (sum(buf) / len(buf)) if len(buf) >= 2 else None
        buf.append(float(tel.verified_score))

        if tel.mean_surprise >= self.surprise_threshold:
            directives.append("forgetting_adapt")
            directives.append("trigger_analogy_transfer")
            self.shifts_detected += 1
        if prev_mean is not None and (prev_mean - tel.verified_score) >= self.score_drop_threshold:
            directives.append("invoke_sandbox_synthesis")
            if "forgetting_adapt" not in directives:
                self.shifts_detected += 1
        if tel.mean_confidence < 0.65:
            directives.append("increase_epistemic_probing")
        return tuple(directives)


class System5Policy:
    """Beer System 5: immutable ethos & essential-bound guardian with algedonic override."""

    def __init__(self, bounds: EssentialBounds | None = None) -> None:
        self.bounds = bounds or EssentialBounds()
        self.vetoes: int = 0

    def enforce(
        self,
        tel: UnitTelemetry,
        *,
        proposed_patch: dict[str, Any] | None = None,
        s3_star_passed: bool = True,
        s3_star_reason: str | None = None,
    ) -> tuple[bool, tuple[str, ...], AlgedonicSignal | None]:
        """Validate telemetry and any proposed mutation strictly against S5 invariants."""
        reasons: list[str] = []
        if proposed_patch:
            bad = sorted(k for k in proposed_patch if str(k) in _PROTECTED_INVARIANT_KEYS)
            if bad:
                reasons.append(f"S5 immutable invariant violation: cannot modify {bad}")
        if tel.sandbox_errors > 0:
            reasons.append(f"S5 zero-sandbox-error invariant violated ({tel.sandbox_errors} errors)")
        if not s3_star_passed and s3_star_reason:
            reasons.append(s3_star_reason)
        if tel.mean_surprise > self.bounds.max_rolling_surprise * 1.5:
            reasons.append(
                f"S5 extreme surprise breach ({tel.mean_surprise:.2f} > {self.bounds.max_rolling_surprise * 1.5:.2f})"
            )

        if reasons:
            self.vetoes += 1
            sig = AlgedonicSignal(
                severity="red",
                source_system="S5",
                unit_id=tel.unit_id,
                reason=reasons[0],
            )
            return (True, tuple(reasons), sig)
        return (False, (), None)


class ViableSystemOrchestrator:
    """Unified Beer VSM (Systems 1–5) orchestrator wrapping Prometheus operational units."""

    def __init__(
        self,
        *,
        bounds: EssentialBounds | None = None,
        audit_every_n: int = 3,
        goodhart_gap_threshold: float = 0.15,
    ) -> None:
        self.s2 = System2Coordinator()
        self.s3 = System3Control(
            audit_every_n=audit_every_n,
            goodhart_gap_threshold=goodhart_gap_threshold,
        )
        self.s4 = System4Intelligence()
        self.s5 = System5Policy(bounds=bounds)
        self.registered_units: dict[str, str] = {}
        self.history: list[VSMDecision] = []
        self.algedonic_log: list[AlgedonicSignal] = []

    def register_unit(self, unit_id: str, domain: str) -> None:
        self.registered_units[str(unit_id)] = str(domain)

    def step(
        self,
        telemetry: UnitTelemetry,
        *,
        proposed_patch: dict[str, Any] | None = None,
    ) -> VSMDecision:
        """Process one S1 telemetry report through S2 -> S3/S3* -> S4 -> S5."""
        if telemetry.unit_id not in self.registered_units:
            self.register_unit(telemetry.unit_id, telemetry.domain)

        # System 2: anti-oscillation damping
        approved_mode, damped = self.s2.coordinate(telemetry.unit_id, telemetry.strategy_mode)

        # System 3 & 3*: budget allocation + sporadic audit
        budget_scale = self.s3.allocate_budget_scale(telemetry)
        audited, audit_ok, audit_reason = self.s3.sporadic_audit(telemetry)

        # System 4: external horizon / shift scan
        directives = self.s4.scan_horizon(telemetry)

        # System 5: immutable ethos + algedonic veto
        vetoed, s5_reasons, algedonic = self.s5.enforce(
            telemetry,
            proposed_patch=proposed_patch,
            s3_star_passed=audit_ok,
            s3_star_reason=audit_reason,
        )
        if algedonic is None and directives:
            algedonic = AlgedonicSignal(
                severity="amber",
                source_system="S4",
                unit_id=telemetry.unit_id,
                reason=f"shift/adaptation directives: {', '.join(directives)}",
            )
        if algedonic is not None:
            self.algedonic_log.append(algedonic)

        dec = VSMDecision(
            unit_id=telemetry.unit_id,
            step_idx=telemetry.step_idx,
            approved_mode=approved_mode,
            damped_oscillation=damped,
            allocated_budget_scale=round(budget_scale, 3),
            s3_star_audited=audited,
            s3_star_passed=audit_ok,
            s4_directives=directives,
            s5_vetoed=vetoed,
            s5_reasons=s5_reasons,
            algedonic=algedonic,
        )
        self.history.append(dec)
        return dec

    def summary(self) -> dict[str, Any]:
        red_alerts = sum(1 for a in self.algedonic_log if a.severity == "red")
        amber_alerts = sum(1 for a in self.algedonic_log if a.severity == "amber")
        return {
            "units": dict(sorted(self.registered_units.items())),
            "total_steps": len(self.history),
            "s2_oscillations_damped": self.s2.oscillations_damped,
            "s3_star_audits_run": self.s3.audits_run,
            "s3_star_goodhart_flags": self.s3.goodhart_flags,
            "s4_shifts_detected": self.s4.shifts_detected,
            "s5_vetoes": self.s5.vetoes,
            "algedonic_red": red_alerts,
            "algedonic_amber": amber_alerts,
        }


__all__ = [
    "AlgedonicSignal",
    "System2Coordinator",
    "System3Control",
    "System4Intelligence",
    "System5Policy",
    "UnitTelemetry",
    "VSMDecision",
    "ViableSystemOrchestrator",
]
