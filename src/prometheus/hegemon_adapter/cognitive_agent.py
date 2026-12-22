"""Closed-loop Stage-2 Ultraintelligence Cognitive Agent for Hegemon.

Integrates all five Prometheus v1 pillars plus Stafford Beer's Viable System
Model (VSM S1–S5) strictly behind Hegemon's fog-of-war Markov blanket
(:class:`RestrictedHegemonWorld`):

1. **Immutable Markov Blanket** (:class:`RestrictedHegemonWorld`): fogged
   observations & legal actions only (no god-view, no ruleset-hash peeking).
2. **Friston Active Inference** (:class:`StrategicActiveInference`): exact
   Bayesian posterior over ``8 × 5 = 40`` hidden ``(variant_regime, opponent)``
   hypotheses + per-rival posteriors in multi-civ games, Bayesian surprise
   tracking, changepoint forgetting, and phase-aware EFE role prioritisation.
3. **Good's MDL Memory** (:class:`StrategicAssemblyMemory`): compresses
   experienced campaigns into structural motifs; strictly read-only
   (``learn=False``) during held-out audit evaluation.
4. **Hofstadter Analogy Transfer** (:class:`StrategicAnalogyTransfer`):
   cross-variant prior & role-boost transfer with anti-dogmatism surprise veto.
5. **Ashby Ultrastability & Beer VSM (S1–S5)**: emits :class:`EssentialMetrics`
   for :class:`HomeostaticMonitor`, suppresses mode thrashing (S2), scales
   MCTS compute dynamically (S3), adapts to horizon shocks (S4), enforces
   immutable bounds & scenario contract invariants (S5), and optionally
   invokes sandboxed ``harness/tools/strategy.py`` via ``sandbox.run()``.
"""

from __future__ import annotations

import json
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..core.ablations import DEFAULT_ABLATION, AblationConfig
from ..core.blanket import EssentialBounds, EssentialMetrics
from ..core.harness_loader import run_harness_tool
from ..core.vsm import UnitTelemetry, ViableSystemOrchestrator
from ..harness.client import ModelClient, ModelClientError
from .blanket import (
    RestrictedHegemonWorld,
    StrategicContract,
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
from .metrics import hegemon_composite_score
from .transfer import StrategicAnalogyTransfer

# Hegemon map directions (0..7, clockwise from north; matches crates/core/src/map.rs)
_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
)

_NON_MILITARY_UNITS = frozenset({"settlers", "diplomat", "caravan"})
_DEFENSIVE_UNITS = frozenset({"phalanx", "pikemen", "musketeers", "riflemen", "mech_inf", "militia"})
_OFFENSIVE_UNITS = frozenset(
    {
        "legion",
        "cavalry",
        "chariot",
        "catapult",
        "knights",
        "dragoon",
        "cannon",
        "artillery",
        "armor",
        "crusaders",
        "bomber",
        "fighter",
        "airship",
    }
)
_SEA_UNITS = frozenset(
    {
        "trireme",
        "caravel",
        "sail",
        "frigate",
        "ironclad",
        "cruiser",
        "destroyer",
        "battleship",
        "carrier",
        "transport",
        "submarine",
        "battlesub",
    }
)
_GOOD_CITY_TERRAIN = frozenset({"grassland", "river", "plains", "hills", "forest"})

# Prerequisite-aware research priority tables (ordered highest priority first)
_TECH_PRIORITY_BY_GOAL: dict[str, tuple[str, ...]] = {
    "monarchy": (
        "monarchy",
        "ceremonial_burial",
        "code_of_laws",
        "alphabet",
        "bronze_working",
        "pottery",
        "writing",
        "literacy",
    ),
    "science": (
        "alphabet",
        "writing",
        "literacy",
        "code_of_laws",
        "ceremonial_burial",
        "monarchy",
        "the_republic",
        "currency",
        "trade",
        "mathematics",
        "astronomy",
        "university",
        "printing_press",
        "economics",
        "computers",
    ),
    "singularity": (
        "artificial_general_intelligence",
        "recursive_self_improvement",
        "machine_learning",
        "computers",
        "electronics",
        "electricity",
        "magnetism",
        "alphabet",
        "writing",
        "literacy",
        "code_of_laws",
        "ceremonial_burial",
        "monarchy",
        "the_republic",
    ),
    "circumnavigation": (
        "navigation",
        "magnetism",
        "map_making",
        "alphabet",
        "astronomy",
        "optics",
        "code_of_laws",
        "ceremonial_burial",
        "monarchy",
    ),
    "climate": (
        "recycling",
        "mass_transit",
        "electronics",
        "sanitation",
        "ceremonial_burial",
        "mysticism",
        "alphabet",
        "code_of_laws",
        "monarchy",
    ),
    "military": (
        "bronze_working",
        "iron_working",
        "horseback_riding",
        "the_wheel",
        "masonry",
        "mathematics",
        "chivalry",
        "gunpowder",
        "metallurgy",
        "conscription",
        "monarchy",
    ),
    "space": (
        "space_flight",
        "plastics",
        "superconductor",
        "rocketry",
        "computers",
        "robotics",
        "nuclear_power",
        "fusion_power",
    ),
    "peaceful_wonder": (
        "bronze_working",
        "pottery",
        "ceremonial_burial",
        "alphabet",
        "code_of_laws",
        "masonry",
        "writing",
        "monarchy",
        "literacy",
    ),
    "epistemic_probe": (
        "monarchy",
        "feudalism",
        "bronze_working",
        "masonry",
        "ceremonial_burial",
        "code_of_laws",
        "alphabet",
        "mathematics",
        "mysticism",
        "astronomy",
        "optics",
        "map_making",
        "writing",
        "literacy",
        "navigation",
    ),
}


def resolve_scenario_path(scenario: str, *, rules_root: str | None = None) -> Path:
    """Resolve a Hegemon scenario ID or TOML path to an existing file."""
    p = Path(scenario)
    if p.is_file():
        return p
    import hegemon

    root = Path(rules_root) if rules_root is not None else Path(hegemon.rules_path()).parent
    cand = root / "scenarios" / (scenario if scenario.endswith(".toml") else f"{scenario}.toml")
    if cand.is_file():
        return cand
    # Fallback to sibling ../hegemon/rules/scenarios if present
    alt = Path(__file__).resolve().parents[4] / "hegemon" / "rules" / "scenarios" / cand.name
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Hegemon scenario not found: {scenario!r} (checked {cand})")


def load_scenario_contract(scenario_path: Path | str) -> StrategicContract:
    """Parse ONLY the public mission objective & constraints from a scenario TOML."""
    p = Path(scenario_path)
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    obj = data.get("objective") or {}
    kind = str(obj.get("kind", "")) or None
    max_cities = int(obj["max_cities"]) if obj.get("max_cities") is not None else None
    max_mil = int(obj["max_military"]) if obj.get("max_military") is not None else None
    target_cities = int(obj["count"]) if kind == "found_cities" and obj.get("count") is not None else None
    target_techs = int(obj["count"]) if kind == "research_count" and obj.get("count") is not None else None
    target_adv = str(obj["advance"]).lower() if kind == "learn_advance" and obj.get("advance") else None
    hold_xy = (
        (int(obj["x"]), int(obj["y"]))
        if kind == "hold_city" and "x" in obj and "y" in obj
        else None
    )
    survive = int(obj["turns"]) if kind == "survive_turns" and obj.get("turns") is not None else None
    peace_min = (
        int(obj["min_score"])
        if kind == "peaceful_score" and obj.get("min_score") is not None
        else None
    )
    return StrategicContract(
        scenario_id=str(data.get("id", p.stem)),
        objective_kind=kind,
        max_cities=max_cities,
        max_military=max_mil,
        target_cities=target_cities,
        target_techs=target_techs,
        target_advance=target_adv,
        hold_city_xy=hold_xy,
        survive_turns=survive,
        peaceful_min_score=peace_min,
        launch_spaceship=(kind == "launch_spaceship"),
    )


def _rel_role(role_scores: dict[str, float], role: str) -> float:
    """Normalize *role*'s EFE priority relative to the mean across roles, clamped to [0.25, 2.75]."""
    if not role_scores:
        return 1.0
    mean_v = sum(max(0.05, float(v)) for v in role_scores.values()) / max(1, len(role_scores))
    if mean_v <= 1e-6:
        return 1.0
    return max(0.25, min(2.75, float(role_scores.get(role, mean_v)) / mean_v))


def _torus_dist(
    x1: int, y1: int, x2: int, y2: int, *, width: int, wraps: bool
) -> int:
    dx = abs(x1 - x2)
    if wraps and width > 0:
        dx = min(dx, width - dx)
    return max(dx, abs(y1 - y2))


def _step_coord(
    x: int, y: int, direction: int, *, width: int, height: int, wraps: bool
) -> tuple[int, int] | None:
    dx, dy = _DIRECTIONS[direction % 8]
    ny = y + dy
    if not (0 <= ny < height):
        return None
    nx = x + dx
    if wraps and width > 0:
        nx %= width
    elif not (0 <= nx < width):
        return None
    return (nx, ny)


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
    objective_met: bool | None = None
    bugs_fired: int = 0
    scenario: str | None = None
    opponents: tuple[str, ...] = ()
    vsm_summary: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
            "bugs_fired": self.bugs_fired,
        }
        if self.objective_met is not None:
            out["objective_met"] = self.objective_met
        if self.scenario is not None:
            out["scenario"] = self.scenario
        if self.opponents:
            out["opponents"] = list(self.opponents)
        if self.vsm_summary:
            out["vsm_summary"] = dict(self.vsm_summary)
        return out


class HegemonCognitiveAgent:
    """Stage-2 Prometheus cognitive agent operating strictly across ``StrategicWorldView``."""

    def __init__(
        self,
        *,
        harness: LoadedHegemonHarness | None = None,
        memory: StrategicAssemblyMemory | None = None,
        client: ModelClient | None = None,
        rng_seed: int = 0,
        ablation: AblationConfig | None = None,
    ) -> None:
        self.harness = harness or LoadedHegemonHarness()
        self.ablation = ablation or DEFAULT_ABLATION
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

    # ---- Beer System 5 invariant filter ------------------------------------

    def _is_action_permitted_by_s5(
        self,
        act: dict[str, Any],
        *,
        s_obs: StrategicObservation,
        contract: StrategicContract | None,
    ) -> bool:
        """Enforce immutable safety & mission-contract invariants (Beer S5)."""
        atype = str(act.get("type", ""))
        if atype == "disband" and self.harness.hegemon_params.forbid_disband:
            return False
        if contract is None:
            return True

        # Hard city-cap invariant (e.g. one_city: max_cities=1)
        if contract.max_cities is not None and s_obs.own_cities >= contract.max_cities:
            if atype == "found_city":
                return False
            if atype == "set_production" and str(act.get("unit", "")).lower() == "settlers":
                return False

        # Hard pacifist invariant (e.g. pure_diplomacy: max_military=0)
        if contract.max_military is not None and contract.max_military == 0:
            if atype == "declare_war":
                return False
            if atype == "set_production" and "unit" in act:
                uk = str(act.get("unit", "")).lower()
                if uk not in _NON_MILITARY_UNITS:
                    return False

        return True

    # ---- Strategic-tactical decision helpers (strictly fog-only) -----------

    def _select_interrupt(
        self,
        legal: Sequence[dict[str, Any]],
        *,
        raw_obs: dict[str, Any] | None = None,
        player: int = 0,
        s_obs: StrategicObservation,
        belief: StrategicBelief,
        contract: StrategicContract | None,
    ) -> dict[str, Any] | None:
        """Handle mandatory interrupts & spaceship placement/launch first."""
        # 1. Diplomatic proposal awaiting mandatory answer
        answers = [a for a in legal if a.get("type") == "answer"]
        if answers:
            want_peace = (
                belief.map_regime == "earth_park"
                or (contract is not None and contract.max_military == 0)
                or s_obs.threatened_cities > 0
                or s_obs.own_military_units < s_obs.visible_enemy_units + 2
            )
            for a in answers:
                if bool(a.get("accept")) == want_peace:
                    return a
            return answers[0]

        # 2. Choose government after revolution
        govs = [a for a in legal if a.get("type") == "set_government"]
        if govs:
            prefer_rep = (
                belief.map_regime in ("earth_park", "singularity")
                or (contract is not None and (contract.max_cities == 1 or contract.max_military == 0))
            )
            order = (
                ("democracy", "republic", "monarchy", "communism", "despotism")
                if prefer_rep
                else ("monarchy", "republic", "communism", "democracy", "despotism")
            )
            by_g = {str(a.get("government", "")).lower(): a for a in govs}
            for g in order:
                if g in by_g:
                    return by_g[g]
            return govs[0]

        # 3. Free advance / spoils selection
        takes = [a for a in legal if a.get("type") in ("take_advance", "take_spoils")]
        if takes:
            return self._choose_research_action(takes, belief=belief, contract=contract)

        # 4. Spaceship placement (balanced across fuel/propulsion & hab/life/solar!) & launch!
        place_acts = [a for a in legal if a.get("type") == "place_part"]
        if place_acts:
            placed: dict[str, int] = {}
            if raw_obs is not None:
                own_civ = next(
                    (c for c in (raw_obs.get("civs") or []) if int(c.get("index", -1)) == player),
                    {},
                )
                placed = {
                    str(k).lower(): int(v)
                    for k, v in ((own_civ.get("spaceship") or {}).get("parts") or {}).items()
                }
            # Prioritize habitation first among modules so launch unlocks immediately, then life_support, solar_panel
            pref_order = ("structural", "propulsion", "fuel", "habitation", "life_support", "solar_panel")
            return min(
                place_acts,
                key=lambda a: (
                    placed.get(str(a.get("part", "")).lower(), 0),
                    pref_order.index(str(a.get("part", "")).lower())
                    if str(a.get("part", "")).lower() in pref_order
                    else 99,
                ),
            )

        launch_acts = [a for a in legal if a.get("type") == "launch"]
        if launch_acts and not s_obs.own_spaceship_launched:
            if s_obs.own_spaceship_success_pct >= 80 or (
                contract is not None and contract.launch_spaceship
            ):
                return launch_acts[0]
        return None

    def _choose_research_action(
        self,
        res_actions: Sequence[dict[str, Any]],
        *,
        belief: StrategicBelief,
        contract: StrategicContract | None,
    ) -> dict[str, Any]:
        """Pick the highest-priority research advance for current regime/contract."""
        by_adv = {str(a.get("advance", "")).lower(): a for a in res_actions}
        if contract is not None and contract.target_advance:
            if contract.target_advance in by_adv:
                return by_adv[contract.target_advance]
            goal = "monarchy" if contract.target_advance == "monarchy" else "science"
        elif contract is not None and contract.launch_spaceship:
            goal = "space"
        elif contract is not None and contract.peaceful_min_score is not None:
            goal = "peaceful_wonder"
        elif contract is not None and contract.target_techs is not None:
            goal = "science"
        elif belief.map_regime == "singularity":
            goal = "singularity"
        elif belief.map_regime == "circumnavigation":
            goal = "circumnavigation"
        elif belief.map_regime in ("climate_breakdown", "earth_park"):
            goal = "climate"
        elif belief.map_opponent == "aggressive_conqueror":
            goal = "military"
        elif contract is None and belief.regime_entropy_bits >= 1.35:
            goal = "epistemic_probe"
        else:
            goal = "monarchy"

        for adv in _TECH_PRIORITY_BY_GOAL.get(goal, ()):
            if adv in by_adv:
                return by_adv[adv]
        return res_actions[0]

    def _choose_rates_action(
        self,
        legal: Sequence[dict[str, Any]],
        *,
        raw_obs: dict[str, Any],
        s_obs: StrategicObservation,
        belief: StrategicBelief,
        role_scores: dict[str, float] | None = None,
        contract: StrategicContract | None,
        player: int,
    ) -> dict[str, Any] | None:
        """Choose tax/lux rates once per turn when current rates diverge from target."""
        rates_acts = [a for a in legal if a.get("type") == "set_rates"]
        if not rates_acts:
            return None
        own_civ = next((c for c in (raw_obs.get("civs") or []) if int(c.get("index", -1)) == player), {})
        cur_tax = int(own_civ.get("tax", 50))
        cur_lux = int(own_civ.get("lux", 0))

        # Determine target (tax, lux); remaining percentage goes to science
        want_lux = 20 if s_obs.own_disorder_cities > 0 else 0
        rs = role_scores or {}
        if contract is not None and contract.launch_spaceship:
            # High tax to rush-buy spaceship parts with surplus shields/gold
            want_tax = 80 if s_obs.own_disorder_cities == 0 else 60
        elif contract is not None and contract.peaceful_min_score is not None:
            # Research Bronze Working/Pottery first (0% tax) until a Wonder is available,
            # then switch to 80% tax to rush-buy a 200-shield Wonder (+20 score!) + granaries.
            known_t = {str(t).lower() for t in (own_civ.get("known") or [])}
            has_wonder_tech = bool(known_t & {"bronze_working", "pottery", "masonry", "map_making", "mysticism"})
            if not has_wonder_tech and s_obs.turn < 25:
                want_tax = 0
            else:
                want_tax = 80 if s_obs.own_disorder_cities == 0 else 60
        elif contract is not None and (contract.target_techs is not None or contract.target_advance is not None):
            want_tax = 0 if s_obs.own_gold >= 20 else 20
        elif belief.map_regime == "singularity":
            want_tax = 20
        else:
            econ_rel = _rel_role(rs, "economy")
            sci_rel = _rel_role(rs, "science")
            exp_rel = _rel_role(rs, "expand")
            if econ_rel + 0.35 * exp_rel > sci_rel * 1.35:
                want_tax = 60 if s_obs.own_disorder_cities == 0 else 40
            elif econ_rel > sci_rel * 1.05 or s_obs.own_gold < 20:
                want_tax = 40
            elif sci_rel > econ_rel * 1.25 and s_obs.own_gold >= 30:
                want_tax = 0
            else:
                want_tax = 20

        if cur_tax == want_tax and cur_lux == want_lux:
            return None
        best = min(
            rates_acts,
            key=lambda a: abs(int(a.get("tax", 0)) - want_tax) + 2 * abs(int(a.get("lux", 0)) - want_lux),
        )
        if int(best.get("tax", 0)) == cur_tax and int(best.get("lux", 0)) == cur_lux:
            return None
        return best

    def _choose_city_production(
        self,
        city: dict[str, Any],
        city_prods: Sequence[dict[str, Any]],
        *,
        s_obs: StrategicObservation,
        belief: StrategicBelief,
        role_scores: dict[str, float],
        contract: StrategicContract | None,
        defenders_in_city: int,
        city_threatened: bool,
        city_is_coastal: bool,
        ship_counts: dict[str, int],
        in_flight_wonders: set[str] | None = None,
    ) -> dict[str, Any] | None:
        """Score legal ``set_production`` options for one city, respecting S5 & avoiding shield waste."""
        if not city_prods:
            return None

        cur_b = city.get("building") or {}
        cur_shields = int(city.get("shields", 0))
        cur_id = str(
            cur_b.get("unit")
            or cur_b.get("improvement")
            or cur_b.get("wonder")
            or cur_b.get("part")
            or ""
        ).lower()
        cur_is_forbidden = (
            contract is not None
            and contract.max_military == 0
            and "unit" in cur_b
            and cur_id not in _NON_MILITARY_UNITS
        ) or (
            contract is not None
            and contract.max_cities is not None
            and s_obs.own_cities >= contract.max_cities
            and cur_id == "settlers"
        )

        # Beer S2 city-level stability: never wipe accumulated shields mid-build unless
        # current build is forbidden by S5, a space-race/siege emergency, or a newly
        # grown size-2 city switching from a low-shield building to REX settlers!
        c_size = int(city.get("size", 1))
        c_shields = int((city.get("accounts") or {}).get("shields", 1))
        c_imps = {str(x).lower() for x in (city.get("improvements") or [])}
        pacifist = contract is not None and contract.max_military == 0
        settle_goal = contract is not None and contract.target_cities is not None
        city_cap_hit = contract is not None and contract.max_cities is not None and s_obs.own_cities >= contract.max_cities

        exp_rel = _rel_role(role_scores, "expand")
        found_rel = _rel_role(role_scores, "found_city")
        mil_rel = _rel_role(role_scores, "military")
        def_rel = _rel_role(role_scores, "defend")
        sci_rel = _rel_role(role_scores, "science")
        econ_rel = _rel_role(role_scores, "economy")
        won_rel = _rel_role(role_scores, "wonder")
        clean_rel = _rel_role(role_scores, "clean_pollution")
        nav_rel = _rel_role(role_scores, "naval_explore")
        dip_rel = _rel_role(role_scores, "diplomacy")

        dyn_city_target = max(2, min(14, int(round(6.0 * (0.5 * exp_rel + 0.5 * found_rel)))))
        target_n_cities = (
            contract.target_cities
            if (contract is not None and contract.target_cities is not None)
            else (5 if pacifist else dyn_city_target)
        )
        max_settlers_active = 1 if pacifist else (3 if (settle_goal or (exp_rel + found_rel) >= 2.6) else (1 if (exp_rel + found_rel) < 1.3 else 2))
        need_settlers = (
            not city_cap_hit
            and (s_obs.own_cities + s_obs.own_settlers) < target_n_cities
            and (
                (settle_goal and c_size >= 2 and s_obs.own_settlers < 3)
                or (pacifist and c_size >= 2 and s_obs.own_settlers < 1 and s_obs.turn <= 45)
                or (
                    not settle_goal
                    and not pacifist
                    and c_size >= 2
                    and s_obs.own_settlers < max_settlers_active
                    and (defenders_in_city >= 1 or s_obs.own_cities < max(2, dyn_city_target // 2))
                )
            )
            and not (contract is not None and (contract.launch_spaceship or contract.survive_turns is not None or contract.hold_city_xy is not None))
        )
        space_needs_def = (
            contract is not None
            and contract.launch_spaceship
            and city_threatened
            and defenders_in_city < 1
            and not pacifist
        )
        allow_rex_switch = (
            need_settlers
            and cur_id != "settlers"
            and cur_shields < 14
            and ("improvement" in cur_b or "wonder" in cur_b)
        )
        space_overbuilt_part = (
            contract is not None
            and contract.launch_spaceship
            and "part" in cur_b
            and (
                (cur_id == "module" and (ship_counts.get("module", 0) + ship_counts.get("habitation", 0) + ship_counts.get("life_support", 0) + ship_counts.get("solar_panel", 0)) >= 1)
                or (cur_id == "component" and (ship_counts.get("component", 0) + ship_counts.get("propulsion", 0) + ship_counts.get("fuel", 0)) >= 2)
                or (cur_id == "structure" and (ship_counts.get("structure", 0) + ship_counts.get("structural", 0)) >= 3)
            )
        )
        allow_pacifist_wonder_switch = (
            pacifist
            and s_obs.wonder_score == 0
            and not in_flight_wonders
            and "wonder" not in cur_b
            and c_size >= 2
            and c_shields >= 2
            and any("wonder" in a for a in city_prods)
        )
        if (
            not cur_is_forbidden
            and not allow_rex_switch
            and not allow_pacifist_wonder_switch
            and not space_overbuilt_part
            and cur_shields > 0
            and not (city_threatened and defenders_in_city == 0)
            and not space_needs_def
        ):
            if not (contract is not None and contract.launch_spaceship and "part" not in cur_b and not space_needs_def):
                return None

        best_act: dict[str, Any] | None = None
        best_sc = -1e9
        for act in city_prods:
            if not self._is_action_permitted_by_s5(act, s_obs=s_obs, contract=contract):
                continue
            role = classify_action_role(act)
            role_mult = 1.0 if contract is not None else _rel_role(role_scores, role)
            sc = float(role_scores.get(role, 0.5)) * (0.35 if contract is not None else 2.2)

            if "part" in act:
                part = str(act["part"]).lower()
                # Exact launchable spaceship balance:
                # 3+ structure (connects components/modules), 2 components (propulsion+fuel), 1+ module (habitation)
                n_s = ship_counts.get("structural", 0) + ship_counts.get("structure", 0)
                n_c = (
                    ship_counts.get("component", 0)
                    + ship_counts.get("propulsion", 0)
                    + ship_counts.get("fuel", 0)
                )
                n_m = (
                    ship_counts.get("module", 0)
                    + ship_counts.get("habitation", 0)
                    + ship_counts.get("life_support", 0)
                    + ship_counts.get("solar_panel", 0)
                )
                if contract is not None and contract.launch_spaceship:
                    sc += 10.0 if space_needs_def else 48.0
                else:
                    sc += 12.0
                if part == "module" and n_m < 1:
                    sc += 24.0
                elif part == "component" and n_c < 2:
                    sc += 21.0 - 4.0 * n_c
                elif part == "structure" and n_s < 3:
                    sc += 18.0 - 3.0 * n_s
                elif part == "module" and n_m < 3:
                    sc += 10.0 - 2.0 * n_m

            elif "wonder" in act:
                wid = str(act["wonder"]).lower()
                if in_flight_wonders and wid in in_flight_wonders:
                    # Never build the same wonder in two cities simultaneously!
                    sc -= 40.0
                elif wid == "singularity_project":
                    sc += 55.0
                elif pacifist and not in_flight_wonders and s_obs.wonder_score == 0 and c_size >= 2 and c_shields >= 2:
                    # Dedicate one productive city to a 200-shield Wonder (+20 score directly toward PeacefulScore >= 25!)
                    cheap_bonus = 12.0 if wid in ("colossus", "hanging_gardens", "lighthouse", "great_wall") else 0.0
                    sc += 42.0 + cheap_bonus
                elif c_size < 4 or c_shields < 4:
                    # Never stall a tiny size 1-3 city on a 200-shield wonder!
                    sc -= 12.0
                elif belief.map_regime == "earth_park":
                    sc += 18.0 * (1.0 if contract is not None else won_rel)
                elif contract is not None and contract.max_cities == 1 and "library" in c_imps:
                    sc += 11.0
                elif s_obs.own_cities >= 4 and not city_threatened:
                    sc += 7.5 * (1.0 if contract is not None else won_rel)
                else:
                    sc -= 4.0

            elif "improvement" in act:
                imp = str(act["improvement"]).lower()
                if imp == "city_walls" and (city_threatened or belief.map_opponent == "aggressive_conqueror"):
                    sc += 16.0 * (1.0 if contract is not None else def_rel)
                elif imp in ("recycling_center", "mass_transit", "hydro_plant", "solar_plant"):
                    if belief.map_regime in ("climate_breakdown", "earth_park") or s_obs.polluted_seen > 0 or s_obs.warming_bouts > 0:
                        sc += 15.0 * (1.0 if contract is not None else clean_rel)
                    else:
                        sc += 2.0 * (1.0 if contract is not None else clean_rel)
                elif imp == "granary":
                    # Granary is the premier growth engine in Hegemon!
                    if c_size <= 6 and not settle_goal and not (contract is not None and contract.hold_city_xy is not None):
                        base_g = 16.0 if (pacifist or c_size <= 3) else 10.0
                        sc += base_g * (1.0 if contract is not None else (0.55 * econ_rel + 0.45 * exp_rel))
                    else:
                        sc += 4.0 * (1.0 if contract is not None else econ_rel)
                elif imp in ("library", "university"):
                    base_s = 16.0 if (
                        contract is not None and (contract.target_techs is not None or contract.target_advance is not None)
                        or belief.map_regime in ("singularity", "tech_tree")
                    ) else (8.5 if "granary" in c_imps or c_size >= 3 else 4.5)
                    sc += base_s * (1.0 if contract is not None else sci_rel)
                elif imp in ("temple", "colosseum", "cathedral"):
                    base_t = 18.0 if (city.get("disorder") or s_obs.own_disorder_cities > 0) else (8.5 if (pacifist or c_size >= 3) else 3.0)
                    sc += base_t * (1.0 if contract is not None else (0.6 * econ_rel + 0.4 * won_rel))
                elif imp in ("marketplace", "bank"):
                    sc += (9.0 if (pacifist or c_size >= 3) else 4.0) * (1.0 if contract is not None else econ_rel)
                elif imp == "barracks":
                    if not pacifist and (city_threatened or (contract is not None and contract.hold_city_xy is not None)):
                        sc += 9.5 * (1.0 if contract is not None else mil_rel)
                    elif not pacifist and s_obs.own_cities >= 2 and c_size >= 2:
                        sc += 5.5 * (1.0 if contract is not None else mil_rel)
                    else:
                        sc -= 1.0
                elif imp == "sdi_defense":
                    sc += (16.0 if belief.map_regime == "nuclear_armageddon" else 2.5) * (1.0 if contract is not None else def_rel)
                elif imp == "factory":
                    sc += (5.5 * (1.0 if contract is not None else econ_rel)) if belief.map_regime != "climate_breakdown" else -2.0

            elif "unit" in act:
                uk = str(act["unit"]).lower()
                if uk == "settlers":
                    if need_settlers:
                        base_set = 26.0 if (settle_goal or pacifist) else 16.0 * (0.5 * exp_rel + 0.5 * found_rel)
                        sc += base_set
                    elif s_obs.polluted_seen > 0 and s_obs.own_settlers == 0:
                        sc += 12.0 * (1.0 if contract is not None else clean_rel)
                    elif contract is not None and contract.max_cities == 1 and s_obs.own_settlers == 0:
                        sc += 8.0
                    else:
                        sc += 0.5 * role_mult
                elif uk in _SEA_UNITS:
                    if city_is_coastal and s_obs.own_sea_units < 2 and (
                        belief.map_regime == "circumnavigation" or (s_obs.own_cities >= 3 and s_obs.explored_longitude_fraction < 0.7)
                    ):
                        sc += (18.0 if belief.map_regime == "circumnavigation" else 8.5) * (1.0 if contract is not None else nav_rel)
                    else:
                        sc += 1.0 * (1.0 if contract is not None else nav_rel)
                elif uk in _DEFENSIVE_UNITS:
                    if space_needs_def:
                        sc += 42.0 + (3.0 if uk in ("phalanx", "pikemen", "musketeers", "riflemen", "mech_inf") else 0.0)
                    elif city_threatened or (defenders_in_city == 0 and not settle_goal and not pacifist and not (contract is not None and contract.max_cities == 1)):
                        base_d = 14.5 + (3.0 if uk in ("phalanx", "pikemen", "musketeers", "riflemen", "mech_inf") else 0.0)
                        sc += base_d * (1.0 if contract is not None else def_rel)
                    elif defenders_in_city < 2 and (
                        contract is not None and contract.survive_turns is not None
                        or belief.map_opponent == "aggressive_conqueror"
                    ):
                        sc += 13.0 * (1.0 if contract is not None else def_rel)
                    else:
                        sc += 3.0 * (1.0 if contract is not None else def_rel)
                elif uk in _OFFENSIVE_UNITS:
                    if space_needs_def and uk in ("artillery", "armor", "cavalry", "cannon"):
                        sc += 45.0
                    elif contract is not None and contract.hold_city_xy is not None:
                        if (int(city.get("x", -1)), int(city.get("y", -1))) == contract.hold_city_xy and defenders_in_city < 2:
                            sc += 8.0
                        else:
                            sc += 20.0
                    elif belief.map_opponent in ("aggressive_conqueror", "seafaring_raider") or s_obs.at_war_rivals > 0:
                        sc += 12.0 * (1.0 if contract is not None else mil_rel)
                    else:
                        sc += 6.5 * (1.0 if contract is not None else mil_rel)
                elif uk in ("diplomat", "caravan"):
                    sc += (9.0 if (pacifist or belief.map_regime == "earth_park") else 3.5) * (1.0 if contract is not None else dip_rel)

            if sc > best_sc:
                best_sc = sc
                best_act = act

        if best_act is None:
            return None
        best_id = str(
            best_act.get("unit")
            or best_act.get("improvement")
            or best_act.get("wonder")
            or best_act.get("part")
            or ""
        ).lower()
        if best_id == cur_id:
            return None
        return best_act

    def _choose_unit_action(
        self,
        unit: dict[str, Any],
        unit_acts: Sequence[dict[str, Any]],
        *,
        raw_obs: dict[str, Any],
        s_obs: StrategicObservation,
        belief: StrategicBelief,
        role_scores: dict[str, float],
        contract: StrategicContract | None,
        rng: random.Random,
        player: int,
    ) -> dict[str, Any]:
        """Fog-safe spatial tactical decision for a single movable unit."""
        ux, uy = int(unit.get("x", 0)), int(unit.get("y", 0))
        ukind = str(unit.get("kind", "")).lower()
        m = raw_obs.get("map") or {}
        mw = int(m.get("width", 1))
        mh = int(m.get("height", 1))
        wraps = bool(m.get("wraps_east_west", False))
        known_arr = m.get("known") or []
        terrain_arr = m.get("terrain") or []

        cities = raw_obs.get("cities") or []
        units = raw_obs.get("units") or []
        own_cities = [(int(c["x"]), int(c["y"]), int(c["id"])) for c in cities if int(c.get("owner", -1)) == player]
        enemy_cities = [(int(c["x"]), int(c["y"])) for c in cities if int(c.get("owner", -1)) != player]
        enemy_units = [(int(u["x"]), int(u["y"]), str(u.get("kind", "")).lower()) for u in units if int(u.get("owner", -1)) != player]

        filtered = [a for a in unit_acts if self._is_action_permitted_by_s5(a, s_obs=s_obs, contract=contract)]
        if not filtered:
            return {"type": "skip", "unit": int(unit["id"])}

        # 1. Settler logic: found cities at well-spaced tiles, clean pollution, improve land
        if "settler" in ukind:
            exp_rel = _rel_role(role_scores, "expand")
            found_rel = _rel_role(role_scores, "found_city")
            found_a = next((a for a in filtered if a.get("type") == "found_city"), None)
            if found_a is not None:
                min_city_d = min((_torus_dist(ux, uy, cx, cy, width=mw, wraps=wraps) for cx, cy, _ in own_cities), default=99)
                t_here = str(terrain_arr[uy * mw + ux]).lower() if (0 <= uy * mw + ux < len(terrain_arr)) else "plains"
                pref_spacing = 2 if (contract is not None and contract.max_military == 0) else (3 if (contract is not None or found_rel >= 0.85) else 4)
                want_fast_found = (
                    not own_cities
                    or min_city_d >= pref_spacing
                    or (min_city_d >= 2 and contract is not None and contract.target_cities is not None and s_obs.turn >= 45)
                    or (min_city_d >= 2 and contract is None and found_rel >= 1.55 and t_here in _GOOD_CITY_TERRAIN)
                )
                if want_fast_found and (not own_cities or min_city_d >= pref_spacing or t_here in _GOOD_CITY_TERRAIN):
                    return found_a

            # Clean pollution immediately if standing on polluted tile
            clean_a = next(
                (a for a in filtered if a.get("type") == "work" and "clean" in str(a.get("job", "")).lower()),
                None,
            )
            if clean_a is not None:
                return clean_a

            # Only switch settlers to land improvements once city cap or empire target is met
            # (never hoard idle road-building settlers that drain food upkeep from tiny cities!)
            at_cap = contract is not None and contract.max_cities is not None and s_obs.own_cities >= contract.max_cities
            dyn_cap = max(2, min(14, int(round(6.0 * (0.5 * exp_rel + 0.5 * found_rel)))))
            empire_full = len(own_cities) >= (
                contract.target_cities
                if (contract is not None and contract.target_cities is not None)
                else (5 if (contract is not None and contract.max_military == 0) else dyn_cap)
            )
            if at_cap or empire_full:
                for pref_job in ("irrigate", "road", "mine"):
                    wa = next(
                        (a for a in filtered if a.get("type") == "work" and str(a.get("job", "")).lower() == pref_job),
                        None,
                    )
                    if wa is not None:
                        return wa

            # Move settler toward good open settlement site away from existing own cities
            moves = [a for a in filtered if a.get("type") == "move"]
            if moves:
                best_m = moves[0]
                best_sc = -1e9
                for mv in moves:
                    nxt = _step_coord(ux, uy, int(mv.get("dir", 0)), width=mw, height=mh, wraps=wraps)
                    if nxt is None:
                        continue
                    nx, ny = nxt
                    cur_min_d = min((_torus_dist(ux, uy, cx, cy, width=mw, wraps=wraps) for cx, cy, _ in own_cities), default=6)
                    min_d = min((_torus_dist(nx, ny, cx, cy, width=mw, wraps=wraps) for cx, cy, _ in own_cities), default=6)
                    tname = str(terrain_arr[ny * mw + nx]).lower() if (0 <= ny * mw + nx < len(terrain_arr)) else "plains"
                    # Strongly move outward until min_d >= 3, prefer fertile land, avoid adjacent enemies
                    sc = (min_d - cur_min_d) * 5.0 + min(min_d, 4) * 2.5 + (2.5 if tname in _GOOD_CITY_TERRAIN else 0.0)
                    near_e = min((_torus_dist(nx, ny, ex, ey, width=mw, wraps=wraps) for ex, ey, _ in enemy_units), default=99)
                    if near_e <= 1:
                        sc -= 15.0
                    # Bonus for stepping toward unexplored tiles
                    for d2 in range(8):
                        nn = _step_coord(nx, ny, d2, width=mw, height=mh, wraps=wraps)
                        if nn is not None:
                            kidx = nn[1] * mw + nn[0]
                            if kidx < len(known_arr) and int(known_arr[kidx]) == 0:
                                sc += 0.45
                    sc += rng.uniform(0.0, 0.15)
                    if sc > best_sc:
                        best_sc = sc
                        best_m = mv
                return best_m

        # 2. Garrison & siege discipline: hold inside our own city when needed!
        in_own_city = any(cx == ux and cy == uy for cx, cy, _ in own_cities)
        if in_own_city:
            allies_here = sum(
                1
                for u in units
                if int(u.get("owner", -1)) == player
                and int(u.get("x", -1)) == ux
                and int(u.get("y", -1)) == uy
                and "settler" not in str(u.get("kind", "")).lower()
            )
            near_enemy = min(
                (_torus_dist(ux, uy, ex, ey, width=mw, wraps=wraps) for ex, ey, _ in enemy_units),
                default=99,
            )
            hold_here = (
                (contract is not None and contract.survive_turns is not None)
                or (contract is not None and contract.hold_city_xy == (ux, uy) and allies_here <= 3)
                or (
                    contract is not None
                    and contract.launch_spaceship
                    and ukind in _DEFENSIVE_UNITS
                    and allies_here <= 1
                )
                or (allies_here <= 1 and (near_enemy <= 5 or ukind in _DEFENSIVE_UNITS))
                or (allies_here <= 2 and near_enemy <= 3 and ukind in _DEFENSIVE_UNITS)
            )
            if hold_here:
                fort = next((a for a in filtered if a.get("type") == "fortify"), None)
                if fort is not None:
                    return fort
                sk = next((a for a in filtered if a.get("type") == "skip"), None)
                if sk is not None:
                    return sk

        # 3. Movement scoring for military, sea, and explorer units
        moves = [a for a in filtered if a.get("type") == "move"]
        if moves:
            is_sea = ukind in _SEA_UNITS
            # Precompute unexplored longitude columns for naval / circumnavigation steering
            unexplored_cols: set[int] = set()
            if is_sea and mw > 0 and mh > 0 and len(known_arr) >= mw * mh:
                for col in range(mw):
                    if all(int(known_arr[row * mw + col]) == 0 for row in range(mh)):
                        unexplored_cols.add(col)

            # Determine primary spatial objective for land combat/explorer units
            target_xy: tuple[int, int] | None = None
            hold_city_raze_risk = False
            hold_xy = contract.hold_city_xy if contract is not None else None
            if hold_xy is not None:
                hx, hy = hold_xy
                hold_enemy_city = next(
                    (c for c in cities if int(c.get("owner", -1)) != player and int(c.get("x", -1)) == hx and int(c.get("y", -1)) == hy),
                    None,
                )
                if hold_enemy_city is not None and int(hold_enemy_city.get("size", 2)) <= 1:
                    # Civ I / Hegemon anti-raze discipline: capturing a size-1 unwalled city
                    # destroys it instead of capturing it, which would fail a hold_city contract!
                    hold_city_raze_risk = True
                # Prioritize clearing enemy field units outside the fortress first so they
                # do not retreat inside and drain city population to 0 during siege!
                field_enemies = [
                    (ex, ey) for ex, ey, _ in enemy_units if (ex, ey) != (hx, hy)
                ]
                if not any(cx == hx and cy == hy for cx, cy, _ in own_cities):
                    if field_enemies and any(
                        _torus_dist(ux, uy, ex, ey, width=mw, wraps=wraps) <= 5 for ex, ey in field_enemies
                    ):
                        target_xy = min(
                            field_enemies,
                            key=lambda xy: _torus_dist(ux, uy, xy[0], xy[1], width=mw, wraps=wraps),
                        )
                    else:
                        target_xy = (hx, hy)
                else:
                    # We already captured hold_city_xy! Reinforce its garrison up to 3 defenders
                    # so a counterattack cannot recapture and raze a newly captured size-1 city.
                    garr_at_hold = sum(
                        1
                        for u in units
                        if int(u.get("owner", -1)) == player
                        and int(u.get("x", -1)) == hx
                        and int(u.get("y", -1)) == hy
                        and "settler" not in str(u.get("kind", "")).lower()
                    )
                    if garr_at_hold < 3 and (ux, uy) != (hx, hy):
                        target_xy = (hx, hy)
                    elif field_enemies:
                        target_xy = min(
                            field_enemies,
                            key=lambda xy: _torus_dist(ux, uy, xy[0], xy[1], width=mw, wraps=wraps),
                        )
            if target_xy is None and enemy_cities and not is_sea and (ukind in _OFFENSIVE_UNITS or role_scores.get("military", 0.0) >= role_scores.get("explore", 0.0)):
                target_xy = min(
                    enemy_cities,
                    key=lambda xy: _torus_dist(ux, uy, xy[0], xy[1], width=mw, wraps=wraps),
                )
            elif target_xy is None and not is_sea and ukind in _OFFENSIVE_UNITS and enemy_units:
                # Strike incoming threats proactively (critical for high-attack glass cannons like Artillery!)
                ex, ey, _ = min(
                    enemy_units,
                    key=lambda eu: _torus_dist(ux, uy, eu[0], eu[1], width=mw, wraps=wraps),
                )
                target_xy = (ex, ey)

            best_m = moves[0]
            best_sc = -1e9
            for mv in moves:
                nxt = _step_coord(ux, uy, int(mv.get("dir", 0)), width=mw, height=mh, wraps=wraps)
                if nxt is None:
                    continue
                nx, ny = nxt
                sc = 0.0
                # Immediate attack on enemy city or unit (with anti-raze guard for hold_city_xy)
                if hold_city_raze_risk and hold_xy == (nx, ny):
                    sc -= 80.0
                elif any(ex == nx and ey == ny for ex, ey in enemy_cities):
                    sc += 25.0
                if any(ex == nx and ey == ny for ex, ey, _ in enemy_units):
                    if not (hold_city_raze_risk and hold_xy == (nx, ny)):
                        sc += 28.0 if (hold_xy is not None and (nx, ny) != hold_xy) else (14.0 if ukind in _OFFENSIVE_UNITS else 6.0)

                # Advance toward spatial target (border_war fortress or enemy city)
                if target_xy is not None:
                    cur_d = _torus_dist(ux, uy, target_xy[0], target_xy[1], width=mw, wraps=wraps)
                    new_d = _torus_dist(nx, ny, target_xy[0], target_xy[1], width=mw, wraps=wraps)
                    sc += (cur_d - new_d) * 5.0

                # Sea units: sweep unexplored longitude columns for circumnavigation!
                if is_sea and unexplored_cols:
                    cur_cd = min(
                        (min(abs(ux - c), mw - abs(ux - c)) if wraps else abs(ux - c))
                        for c in unexplored_cols
                    )
                    new_cd = min(
                        (min(abs(nx - c), mw - abs(nx - c)) if wraps else abs(nx - c))
                        for c in unexplored_cols
                    )
                    sc += (cur_cd - new_cd) * 7.5
                    if nx in unexplored_cols:
                        sc += 8.0

                # Fog-frontier exploration bonus
                fog_gain = 0
                for d2 in range(8):
                    nn = _step_coord(nx, ny, d2, width=mw, height=mh, wraps=wraps)
                    if nn is not None:
                        kidx = nn[1] * mw + nn[0]
                        if kidx < len(known_arr) and int(known_arr[kidx]) == 0:
                            fog_gain += 1
                sc += fog_gain * (1.8 if (is_sea or role_scores.get("explore", 1.0) >= 1.0) else 0.9)

                # If a city is undefended and close, defensive units step toward it
                if ukind in _DEFENSIVE_UNITS and own_cities and not in_own_city:
                    nearest_c = min(
                        own_cities,
                        key=lambda c: _torus_dist(ux, uy, c[0], c[1], width=mw, wraps=wraps),
                    )
                    cd0 = _torus_dist(ux, uy, nearest_c[0], nearest_c[1], width=mw, wraps=wraps)
                    cd1 = _torus_dist(nx, ny, nearest_c[0], nearest_c[1], width=mw, wraps=wraps)
                    if cd0 <= 6:
                        sc += (cd0 - cd1) * 2.5

                sc += rng.uniform(0.0, 0.25)
                if sc > best_sc:
                    best_sc = sc
                    best_m = mv
            return best_m

        # Fallback: fortify or skip
        for pref in ("fortify", "sentry", "skip"):
            a = next((x for x in filtered if x.get("type") == pref), None)
            if a is not None:
                return a
        return filtered[0]

    def _pick_legal_action_by_role(
        self,
        legal: Sequence[dict[str, Any]],
        role_scores: dict[str, float],
        rng: random.Random,
    ) -> dict[str, Any]:
        """Select the highest-priority non-disband legal JSON action (kept for compatibility)."""
        candidates = [a for a in legal if a.get("type") != "disband"] or list(legal)
        non_end = [a for a in candidates if a.get("type") != "end_turn"]
        pool = non_end if non_end else candidates

        best_score = -1e18
        best_act = pool[0]
        for act in pool:
            atype = str(act.get("type", ""))
            role = classify_action_role(act)
            sc = float(role_scores.get(role, 0.5))
            if atype == "found_city":
                sc += 0.35
            elif atype == "skip":
                sc -= 0.45
            sc += rng.uniform(0.0, 0.03)
            if sc > best_score:
                best_score = sc
                best_act = act
        return best_act

    def _plan_simultaneous_turn(
        self,
        raw_obs: dict[str, Any],
        *,
        s_obs: StrategicObservation,
        belief: StrategicBelief,
        role_scores: dict[str, float],
        contract: StrategicContract | None,
        rng: random.Random,
        player: int,
    ) -> list[dict[str, Any]]:
        """Build a clean single-turn command list for simultaneous-turn Hegemon games."""
        legal = raw_obs.get("legal") or []
        plan: list[dict[str, Any]] = []
        if not legal:
            return plan

        # Interrupts first
        intr = self._select_interrupt(
            legal, raw_obs=raw_obs, player=player, s_obs=s_obs, belief=belief, contract=contract
        )
        if intr is not None:
            plan.append(intr)

        # Research once
        if s_obs.researching is None:
            res_acts = [a for a in legal if a.get("type") == "set_research"]
            if res_acts:
                plan.append(self._choose_research_action(res_acts, belief=belief, contract=contract))

        # Rates once
        rate_act = self._choose_rates_action(
            legal, raw_obs=raw_obs, s_obs=s_obs, belief=belief, contract=contract, player=player
        )
        if rate_act is not None:
            plan.append(rate_act)

        # Per-city production once
        units = raw_obs.get("units") or []
        cities = raw_obs.get("cities") or []
        own_civ = next((c for c in (raw_obs.get("civs") or []) if int(c.get("index", -1)) == player), {})
        ship_counts = dict((own_civ.get("spaceship") or {}).get("parts") or {})
        m = raw_obs.get("map") or {}
        mw, _mh = int(m.get("width", 1)), int(m.get("height", 1))
        wraps = bool(m.get("wraps_east_west", False))
        enemy_coords = [(int(u["x"]), int(u["y"])) for u in units if int(u.get("owner", -1)) != player]

        for city in cities:
            if int(city.get("owner", -1)) != player:
                continue
            cid = int(city["id"])
            cx, cy = int(city["x"]), int(city["y"])
            c_prods = [a for a in legal if a.get("type") == "set_production" and int(a.get("city", -1)) == cid]
            defs = sum(
                1
                for u in units
                if int(u.get("owner", -1)) == player
                and int(u.get("x", -1)) == cx
                and int(u.get("y", -1)) == cy
                and "settler" not in str(u.get("kind", "")).lower()
            )
            threat = any(_torus_dist(cx, cy, ex, ey, width=mw, wraps=wraps) <= 4 for ex, ey in enemy_coords)
            chosen_p = self._choose_city_production(
                city,
                c_prods,
                s_obs=s_obs,
                belief=belief,
                role_scores=role_scores,
                contract=contract,
                defenders_in_city=defs,
                city_threatened=threat,
                city_is_coastal=(s_obs.own_coastal_cities > 0),
                ship_counts=ship_counts,
            )
            if chosen_p is not None:
                plan.append(chosen_p)

        # One action per movable own unit
        for u in units:
            if int(u.get("owner", -1)) != player or int(u.get("moves_thirds", 0)) <= 0:
                continue
            uid = int(u["id"])
            u_acts = [a for a in legal if a.get("unit") == uid]
            if not u_acts:
                continue
            plan.append(
                self._choose_unit_action(
                    u,
                    u_acts,
                    raw_obs=raw_obs,
                    s_obs=s_obs,
                    belief=belief,
                    role_scores=role_scores,
                    contract=contract,
                    rng=rng,
                    player=player,
                )
            )
        return plan

    def start_session(
        self,
        *,
        episode_seed: int = 0,
        max_actions_per_turn: int = 48,
        contract: StrategicContract | None = None,
    ) -> "HegemonTurnSession":
        """Create a stateful turn-by-turn session for multi-agent / tournament loops."""
        return HegemonTurnSession(
            self,
            episode_seed=episode_seed,
            max_actions_per_turn=max_actions_per_turn,
            contract=contract,
        )

    def play_view(
        self,
        view: StrategicWorldView,
        *,
        episode_seed: int = 0,
        max_actions_per_turn: int = 48,
        contract: StrategicContract | None = None,
    ) -> dict[str, Any]:
        """Play one complete Hegemon episode strictly across the Markov blanket.

        Integrates Friston Active Inference, Good's MDL Memory, Hofstadter
        Analogy Transfer, Ashby Sandboxed Strategy Tools, and Stafford Beer's
        Viable System Model (S1–S5) without touching any host-only ground truth.
        """
        session = self.start_session(
            episode_seed=episode_seed,
            max_actions_per_turn=max_actions_per_turn,
            contract=contract,
        )
        is_sim = bool(getattr(view, "is_simultaneous", False))
        while not view.done:
            if not is_sim and view.active_agent != view.player:
                break
            session.step_turn(view)
        return session.finalize(view)


class HegemonTurnSession:
    """Stateful per-episode turn runner for :class:`HegemonCognitiveAgent`.

    Preserves Friston beliefs, Beer VSM state, Hofstadter transfer telemetry,
    sandboxed tool caches, and RNG across individual ``step_turn`` calls so
    Prometheus can play head-to-head against non-scripted opponents (PPO, MCTS,
    LLM, human, or another Prometheus agent) in external tournament loops.
    """

    def __init__(
        self,
        agent: HegemonCognitiveAgent,
        *,
        episode_seed: int = 0,
        max_actions_per_turn: int = 48,
        contract: StrategicContract | None = None,
    ) -> None:
        self.agent = agent
        self.max_actions_per_turn = int(max_actions_per_turn)
        self.contract = contract

        hp = agent.harness.hegemon_params
        self.rng = random.Random(agent.rng_seed * 1000003 + int(episode_seed))
        agent.inference.reset()
        self.vsm = ViableSystemOrchestrator(bounds=EssentialBounds())

        self.history: list[StrategicObservation] = []
        self.role_usage: dict[str, float] = {r: 0.0 for r in STRATEGIC_ROLES}

        self.last_obs_turn = -1
        self.prev_obs: StrategicObservation | None = None
        self.cur_raw_obs: dict[str, Any] = {}
        self.cur_s_obs: StrategicObservation | None = None
        self.cur_bel: StrategicBelief = agent.inference.belief()
        self.actions_taken = 0
        self.turns_observed = 0
        self.transfer_hints_used = 0
        self.transfer_vetoes = 0
        self.sandbox_errors = 0
        self.llm_calls = 0

        self.role_scores: dict[str, float] = {r: 1.0 for r in STRATEGIC_ROLES}
        self.role_prior_accum: dict[str, float] = {r: 0.0 for r in STRATEGIC_ROLES}
        self.prefer_mcts = bool(hp.use_mcts)
        self.s3_budget_scale = 1.0
        self.cached_tool_overrides: dict[str, float] | None = None
        self.cached_tool_mcts: bool | None = None
        self.last_tool_turn = -999
        self.last_tool_regime = ""
        self.last_tool_threat = -1

        # Per-turn anti-spin guards (never loop on non-consuming empire/city config actions!)
        self.turn_action_count = 0
        self.turn_mcts_count = 0
        self.configured_rates = False
        self.configured_research = False
        self.configured_revolution = False
        self.configured_cities: set[int] = set()
        self.bought_cities: set[int] = set()
        self.unit_step_counts: dict[int, int] = {}

    def step_turn(self, view: StrategicWorldView) -> int:
        """Execute a single turn (or simultaneous command plan) on *view*."""
        agent = self.agent
        hp = agent.harness.hegemon_params
        contract = self.contract
        is_sim = bool(getattr(view, "is_simultaneous", False))
        start_actions = self.actions_taken

        if view.done:
            return 0
        if not is_sim and view.active_agent != view.player:
            return 0

        start_turn = view.turn
        while not view.done:
            if not is_sim and view.active_agent != view.player:
                break
            cur_turn = view.turn
            if cur_turn != start_turn and self.actions_taken > start_actions:
                break

            if cur_turn != self.last_obs_turn:
                self.last_obs_turn = cur_turn
                self.turn_action_count = 0
                self.turn_mcts_count = 0
                self.configured_rates = False
                self.configured_research = False
                self.configured_revolution = False
                self.configured_cities = set()
                self.bought_cities = set()
                self.unit_step_counts = {}

                self.cur_raw_obs = view.observation()
                s_obs = extract_strategic_observation(
                    self.cur_raw_obs, view.player, prev=self.prev_obs
                )
                self.prev_obs = s_obs
                self.cur_s_obs = s_obs
                self.history.append(s_obs)
                self.turns_observed += 1

                # 1. Friston Bayesian belief update + surprise (gated by ablation.use_epistemic)
                abl = agent.ablation
                if abl.use_epistemic:
                    agent.inference.observe(s_obs)
                    bel = agent.inference.belief()
                    mean_s, max_s = agent.inference.surprise_stats()
                else:
                    bel = agent.inference.belief()
                    mean_s, max_s = 0.0, 0.0
                self.cur_bel = bel

                # 2. Hofstadter structural transfer (gated by ablation.use_transfer & use_memory)
                boosts: dict[str, float] = {}
                hint = (
                    agent.transfer.propose_transfer(
                        belief=bel,
                        history=self.history,
                        memory=agent.memory,
                        mean_surprise=mean_s,
                        max_surprise=max_s,
                    )
                    if (abl.use_transfer and abl.use_memory)
                    else None
                )
                if hint is not None:
                    if hint.vetoed_by_surprise:
                        self.transfer_vetoes += 1
                    else:
                        self.transfer_hints_used += 1
                        if abl.use_epistemic:
                            agent.inference.blend_prior(
                                prior_regime_probs=hint.prior_regime_probs,
                                prior_opponent_probs=hint.prior_opponent_probs,
                                weight=min(hp.prior_blend, 0.25 * hint.confidence),
                            )
                        boosts = dict(hint.role_prior_boosts)
                        for pr in hint.probe_roles:
                            boosts[pr] = boosts.get(pr, 0.0) + 0.35

                # 3. Friston EFE role scoring (uniform when epistemic ablated)
                if abl.use_epistemic:
                    efe_scores = agent.inference.score_roles(s_obs, role_boosts=boosts)
                    self.role_scores = {s.role: s.priority for s in efe_scores}
                else:
                    self.role_scores = {r: 1.0 + boosts.get(r, 0.0) for r in STRATEGIC_ROLES}
                for _rk, _rv in self.role_scores.items():
                    if _rk in self.role_prior_accum:
                        self.role_prior_accum[_rk] += max(0.0, float(_rv))
                self.prefer_mcts = bool(hp.use_mcts) if abl.use_mcts is None else bool(abl.use_mcts)

                # 4. Beer VSM S1–S5 tick (gated by ablation.use_vsm; independent proxy_score per I-7)
                if abl.use_vsm:
                    top_role = max(self.role_scores, key=lambda r: self.role_scores[r])
                    prog_score = min(
                        1.0, max(0.0, 0.5 + 0.02 * s_obs.score_delta + 0.002 * s_obs.own_score)
                    )
                    vsm_dec = self.vsm.step(
                        UnitTelemetry(
                            unit_id="hegemon_s1",
                            step_idx=self.turns_observed,
                            strategy_mode=top_role,
                            verified_score=prog_score,
                            proxy_score=float(bel.mean_confidence),
                            mean_surprise=mean_s,
                            mean_confidence=bel.mean_confidence,
                            budget_fraction=min(1.0, self.turns_observed / max(1, view.max_turns)),
                            sandbox_errors=self.sandbox_errors,
                            domain="hegemon",
                        )
                    )
                    if vsm_dec.damped_oscillation and vsm_dec.approved_mode in self.role_scores:
                        self.role_scores[vsm_dec.approved_mode] = max(self.role_scores.values()) + 0.25
                    self.s3_budget_scale = float(vsm_dec.allocated_budget_scale)
                    if vsm_dec.s4_directives:
                        self.role_scores["defend"] = self.role_scores.get("defend", 1.0) + 0.6
                        self.role_scores["explore"] = self.role_scores.get("explore", 1.0) + 0.4
                else:
                    self.s3_budget_scale = 1.0

                # 5. Optional local vLLM strategic advisor on high entropy
                if (
                    hp.use_llm_advisor
                    and agent.client is not None
                    and self.llm_calls < hp.max_llm_calls_per_episode
                    and bel.entropy_bits >= hp.llm_entropy_trigger_bits
                ):
                    self.llm_calls += 1
                    adv_role = agent._consult_llm_advisor(view, bel)
                    if adv_role is not None:
                        self.role_scores[adv_role] = self.role_scores.get(adv_role, 1.0) + 1.5

                # 6. Optional sandboxed Python strategy hook (harness/tools/strategy.py)
                # Refresh on turn 1, every 5 turns, or immediately on regime/threat change.
                if hp.use_tool_hook and agent.harness.tool_source:
                    need_tool_refresh = (
                        self.cached_tool_overrides is None
                        or (self.turns_observed - self.last_tool_turn) >= 5
                        or bel.map_regime != self.last_tool_regime
                        or int(s_obs.threatened_cities) != self.last_tool_threat
                    )
                    if need_tool_refresh:
                        self.last_tool_turn = self.turns_observed
                        self.last_tool_regime = bel.map_regime
                        self.last_tool_threat = int(s_obs.threatened_cities)
                        t_in = {
                            "observation": s_obs.to_summary_dict(),
                            "belief": bel.to_summary_dict(),
                            "role_scores": dict(self.role_scores),
                        }
                        tres = run_harness_tool(agent.harness.tool_source, t_in)
                        if tres.error:
                            self.sandbox_errors += 1
                            self.cached_tool_overrides = {}
                            self.cached_tool_mcts = None
                        elif isinstance(tres.return_value, dict):
                            parsed_rs: dict[str, float] = {}
                            new_rs = tres.return_value.get("role_scores")
                            if isinstance(new_rs, dict):
                                for k, v in new_rs.items():
                                    if (
                                        k in STRATEGIC_ROLES
                                        and isinstance(v, (int, float))
                                        and not isinstance(v, bool)
                                    ):
                                        parsed_rs[k] = max(0.05, min(25.0, float(v)))
                            self.cached_tool_overrides = parsed_rs
                            self.cached_tool_mcts = (
                                bool(tres.return_value["prefer_mcts"])
                                if isinstance(tres.return_value.get("prefer_mcts"), bool)
                                else None
                            )
                    if self.cached_tool_overrides:
                        for k, v in self.cached_tool_overrides.items():
                            self.role_scores[k] = v
                    if self.cached_tool_mcts is not None:
                        self.prefer_mcts = self.cached_tool_mcts and bool(hp.use_mcts)

                # Simultaneous-turn mode: submit complete player command plan in one call
                if is_sim:
                    plan = agent._plan_simultaneous_turn(
                        self.cur_raw_obs,
                        s_obs=s_obs,
                        belief=bel,
                        role_scores=self.role_scores,
                        contract=contract,
                        rng=self.rng,
                        player=view.player,
                    )
                    for act in plan:
                        r = classify_action_role(act)
                        if r in self.role_usage:
                            self.role_usage[r] += 1.0
                    self.actions_taken += max(1, len(plan))
                    view.step_simultaneous(plan)  # type: ignore[attr-defined]
                    break

            # Sequential turn execution (4-stage non-looping controller)
            assert self.cur_s_obs is not None
            self.turn_action_count += 1
            if self.turn_action_count > self.max_actions_per_turn:
                view.step_action({"type": "end_turn"})
                self.actions_taken += 1
                break

            legal = view.legal_actions()
            if not legal:
                view.step_action({"type": "end_turn"})
                self.actions_taken += 1
                break

            # Refresh obs after state-changing actions so own_cities/units stay exact
            if self.turn_action_count > 1:
                self.cur_raw_obs = view.observation()
                self.cur_s_obs = extract_strategic_observation(
                    self.cur_raw_obs, view.player, prev=self.prev_obs
                )

            # Stage 1: Mandatory interrupts & spaceship placement/launch
            intr = agent._select_interrupt(
                legal,
                raw_obs=self.cur_raw_obs,
                player=view.player,
                s_obs=self.cur_s_obs,
                belief=self.cur_bel,
                contract=contract,
            )
            if intr is not None:
                role = classify_action_role(intr)
                if role in self.role_usage:
                    self.role_usage[role] += 1.0
                view.step_action(intr)
                self.actions_taken += 1
                continue

            # Ablation hook (I-9): when hand-written Civ rules are disabled, select
            # strictly via role_scores (Friston/transfer) + optional MCTS, never
            # invoking the hand-crafted Stage 2/3 tactical heuristics.
            if not agent.ablation.use_hand_rules:
                if self.prefer_mcts and self.turn_mcts_count < max(1, hp.mcts_actor_cap):
                    self.turn_mcts_count += 1
                    verb, _ = view.mcts_choose_verb(
                        simulations=max(4, int(round(hp.simulations * self.s3_budget_scale))),
                        determinisations=hp.determinisations,
                        rollout_turns=hp.rollout_turns,
                        c_puct=hp.c_puct,
                        max_depth=hp.max_depth,
                        forbid_disband=hp.forbid_disband,
                        seed=self.rng.randrange(0, 2**31),
                    )
                    view.step_verb(verb)
                    self.actions_taken += 1
                    continue
                non_disband = [a for a in legal if a.get("type") != "disband"] or legal
                non_end = [a for a in non_disband if a.get("type") != "end_turn"]
                if not non_end or self.turn_action_count >= 12:
                    view.step_action({"type": "end_turn"})
                    self.actions_taken += 1
                    break
                chosen_ab = max(
                    non_end,
                    key=lambda a: (
                        self.role_scores.get(classify_action_role(a), 0.5)
                        + 0.05 * self.rng.random()
                    ),
                )
                r_ab = classify_action_role(chosen_ab)
                if r_ab in self.role_usage:
                    self.role_usage[r_ab] += 1.0
                view.step_action(chosen_ab)
                self.actions_taken += 1
                continue

            # Stage 2a: Research selection (once per turn when unset)
            if not self.configured_research:
                res_acts = [a for a in legal if a.get("type") == "set_research"]
                if res_acts and self.cur_s_obs.researching is None:
                    self.configured_research = True
                    chosen_r = agent._choose_research_action(
                        res_acts, belief=self.cur_bel, contract=contract
                    )
                    self.role_usage["science"] += 1.0
                    view.step_action(chosen_r)
                    self.actions_taken += 1
                    continue
                self.configured_research = True

            # Stage 2b: Empire tax/lux/science rates (at most once per turn)
            if not self.configured_rates:
                self.configured_rates = True
                rate_act = agent._choose_rates_action(
                    legal,
                    raw_obs=self.cur_raw_obs,
                    s_obs=self.cur_s_obs,
                    belief=self.cur_bel,
                    role_scores=self.role_scores,
                    contract=contract,
                    player=view.player,
                )
                if rate_act is not None:
                    self.role_usage["economy"] += 1.0
                    view.step_action(rate_act)
                    self.actions_taken += 1
                    continue

            # Stage 2c: Government revolution when upgraded government unlocked
            # Avoid revolution into Monarchy while a pacifist scenario has excess settlers
            # (Monarchy doubles settler food upkeep to 2/turn, starving tiny cities).
            if not self.configured_revolution:
                self.configured_revolution = True
                pacifist_hold_rev = (
                    contract is not None
                    and contract.max_military == 0
                    and (self.cur_s_obs.own_settlers >= 2 or self.cur_s_obs.own_cities < 3)
                )
                if (
                    self.cur_s_obs.government == "despotism"
                    and self.cur_s_obs.own_cities >= 1
                    and self.cur_s_obs.threatened_cities == 0
                    and not pacifist_hold_rev
                ):
                    own_civ = next(
                        (
                            c
                            for c in (self.cur_raw_obs.get("civs") or [])
                            if int(c.get("index", -1)) == view.player
                        ),
                        {},
                    )
                    known_t = {str(t).lower() for t in (own_civ.get("known") or [])}
                    if "monarchy" in known_t or "the_republic" in known_t:
                        rev_act = next((a for a in legal if a.get("type") == "revolution"), None)
                        if rev_act is not None:
                            self.role_usage["economy"] += 1.0
                            view.step_action(rev_act)
                            self.actions_taken += 1
                            continue

            # Stage 2d: Per-city production & rush-buy (at most once per city per turn!)
            cities_list = [
                c
                for c in (self.cur_raw_obs.get("cities") or [])
                if int(c.get("owner", -1)) == view.player
            ]
            units_list = self.cur_raw_obs.get("units") or []
            enemy_coords = [
                (int(u["x"]), int(u["y"]))
                for u in units_list
                if int(u.get("owner", -1)) != view.player
            ]
            m_obj = self.cur_raw_obs.get("map") or {}
            mw = int(m_obj.get("width", 1))
            wraps = bool(m_obj.get("wraps_east_west", False))
            own_civ = next(
                (
                    c
                    for c in (self.cur_raw_obs.get("civs") or [])
                    if int(c.get("index", -1)) == view.player
                ),
                {},
            )
            ship_obj = own_civ.get("spaceship") or {}
            ship_counts: dict[str, int] = {}
            for k, v in (ship_obj.get("parts") or {}).items():
                ship_counts[str(k)] = ship_counts.get(str(k), 0) + int(v)
            for k, v in (ship_obj.get("pending") or {}).items():
                ship_counts[str(k)] = ship_counts.get(str(k), 0) + int(v)

            # Base spaceship counts (placed + pending); per-city call adds OTHER cities' in-flight builds
            city_acted = False
            for city in cities_list:
                cid = int(city["id"])
                if cid in self.configured_cities:
                    continue
                self.configured_cities.add(cid)
                cx, cy = int(city["x"]), int(city["y"])
                c_prods = [
                    a
                    for a in legal
                    if a.get("type") == "set_production" and int(a.get("city", -1)) == cid
                ]
                other_ship_counts = dict(ship_counts)
                other_wonders: set[str] = set()
                for c_other in cities_list:
                    if int(c_other["id"]) == cid:
                        continue
                    ob = c_other.get("building") or {}
                    if "part" in ob:
                        pk = str(ob["part"]).lower()
                        other_ship_counts[pk] = other_ship_counts.get(pk, 0) + 1
                    if "wonder" in ob:
                        other_wonders.add(str(ob["wonder"]).lower())
                defs_here = sum(
                    1
                    for u in units_list
                    if int(u.get("owner", -1)) == view.player
                    and int(u.get("x", -1)) == cx
                    and int(u.get("y", -1)) == cy
                    and "settler" not in str(u.get("kind", "")).lower()
                )
                c_threat = any(
                    _torus_dist(cx, cy, ex, ey, width=mw, wraps=wraps) <= 4
                    for ex, ey in enemy_coords
                )
                chosen_p = agent._choose_city_production(
                    city,
                    c_prods,
                    s_obs=self.cur_s_obs,
                    belief=self.cur_bel,
                    role_scores=self.role_scores,
                    contract=contract,
                    defenders_in_city=defs_here,
                    city_threatened=c_threat,
                    city_is_coastal=(self.cur_s_obs.own_coastal_cities > 0),
                    ship_counts=other_ship_counts,
                    in_flight_wonders=other_wonders,
                )
                if chosen_p is not None:
                    r = classify_action_role(chosen_p)
                    if r in self.role_usage:
                        self.role_usage[r] += 1.0
                    view.step_action(chosen_p)
                    self.actions_taken += 1
                    city_acted = True
                    break
            if city_acted:
                continue

            # Emergency / spaceship rush-buy (at most once per city per turn)
            # Civ I discipline: buying at 0 shields costs 2x! Wait for shields > 0 unless
            # an unguarded city is under immediate siege.
            buy_acted = False
            own_gold = int(own_civ.get("gold", 0))
            for city in cities_list:
                cid = int(city["id"])
                if cid in self.bought_cities or city.get("bought", False):
                    continue
                bprice = int(city.get("buy_price", 0) or 0)
                if bprice <= 0 or own_gold < bprice:
                    continue
                c_sh = int(city.get("shields", 0))
                b_obj = city.get("building") or {}
                urgent_space = (
                    contract is not None
                    and contract.launch_spaceship
                    and "part" in b_obj
                    and c_sh > 0
                )
                cx, cy = int(city["x"]), int(city["y"])
                c_threat = any(
                    _torus_dist(cx, cy, ex, ey, width=mw, wraps=wraps) <= 4
                    for ex, ey in enemy_coords
                )
                urgent_def = (
                    (c_threat or (contract is not None and contract.hold_city_xy == (cx, cy)))
                    and bprice <= own_gold
                    and (
                        str(b_obj.get("improvement", "")).lower() == "city_walls"
                        or str(b_obj.get("unit", "")).lower() in _DEFENSIVE_UNITS
                    )
                )
                building_wonder = any("wonder" in (c2.get("building") or {}) for c2 in cities_list)
                pacifist_saving_for_wonder = (
                    contract is not None
                    and contract.max_military == 0
                    and self.cur_s_obs.wonder_score == 0
                    and building_wonder
                    and "wonder" not in b_obj
                )
                urgent_expand = (
                    not pacifist_saving_for_wonder
                    and (
                        contract is not None
                        and (contract.target_cities is not None or contract.max_military == 0)
                    )
                    and (
                        "wonder" in b_obj
                        or (
                            not building_wonder
                            and (
                                str(b_obj.get("unit", "")).lower() == "settlers"
                                or str(b_obj.get("improvement", "")).lower() == "granary"
                            )
                        )
                    )
                    and c_sh > 0
                    and own_gold >= bprice + (0 if "wonder" in b_obj else 10)
                )
                econ_rel_b = _rel_role(self.role_scores, "economy")
                exp_rel_b = _rel_role(self.role_scores, "expand")
                rush_reserve = int(
                    max(
                        12,
                        min(
                            140,
                            round(95.0 / max(0.45, 0.55 * econ_rel_b + 0.45 * exp_rel_b)),
                        ),
                    )
                )
                rush_min_sh = (
                    1
                    if (econ_rel_b + exp_rel_b) >= 2.5
                    else (8 if (econ_rel_b + exp_rel_b) < 1.3 else 4)
                )
                allow_general_rush = (
                    not pacifist_saving_for_wonder
                    and c_sh >= rush_min_sh
                    and own_gold >= bprice + rush_reserve
                )
                if urgent_space or urgent_def or urgent_expand or allow_general_rush:
                    buy_a = next(
                        (
                            a
                            for a in legal
                            if a.get("type") == "buy" and int(a.get("city", -1)) == cid
                        ),
                        None,
                    )
                    if buy_a is not None:
                        self.bought_cities.add(cid)
                        self.role_usage["economy"] += 1.0
                        view.step_action(buy_a)
                        self.actions_taken += 1
                        buy_acted = True
                        break
            if buy_acted:
                continue

            # Stage 3: Per-unit tactical execution (plus Beer S3-gated Rust PUCT MCTS in combat!)
            movable_units = [
                u
                for u in units_list
                if int(u.get("owner", -1)) == view.player
                and int(u.get("moves_thirds", 0)) > 0
                and self.unit_step_counts.get(int(u["id"]), 0) < 6
            ]
            unit_acted = False
            if movable_units:
                # Check if Beer S3-gated MCTS should steer a contested combat unit
                eff_mcts_cap = max(1, int(round(hp.mcts_actor_cap * self.s3_budget_scale)))
                eff_sims = max(4, int(round(hp.simulations * self.s3_budget_scale)))
                actor = view.actor()
                s5_strict = contract is not None and (
                    contract.max_cities is not None
                    or contract.max_military is not None
                    or contract.survive_turns is not None
                    or contract.hold_city_xy is not None
                )
                if (
                    self.prefer_mcts
                    and not s5_strict
                    and actor is not None
                    and actor[0] == "unit"
                    and self.turn_mcts_count < eff_mcts_cap
                ):
                    au = next((u for u in movable_units if int(u["id"]) == actor[1]), None)
                    if au is not None and "settler" not in str(au.get("kind", "")).lower():
                        ax, ay = int(au["x"]), int(au["y"])
                        in_contact = any(
                            _torus_dist(ax, ay, ex, ey, width=mw, wraps=wraps) <= 4
                            for ex, ey in enemy_coords
                        )
                        if in_contact:
                            self.turn_mcts_count += 1
                            self.unit_step_counts[actor[1]] = (
                                self.unit_step_counts.get(actor[1], 0) + 1
                            )
                            mcts_seed = self.rng.randrange(0, 2**31)
                            verb, _ = view.mcts_choose_verb(
                                simulations=eff_sims,
                                determinisations=hp.determinisations,
                                rollout_turns=hp.rollout_turns,
                                c_puct=hp.c_puct,
                                max_depth=hp.max_depth,
                                forbid_disband=hp.forbid_disband,
                                seed=mcts_seed,
                            )
                            view.step_verb(verb)
                            top_role = max(self.role_scores, key=lambda r: self.role_scores[r])
                            self.role_usage[top_role] += 1.0
                            self.actions_taken += 1
                            continue

                for u in movable_units:
                    uid = int(u["id"])
                    u_acts = [a for a in legal if a.get("unit") == uid]
                    if not u_acts:
                        self.unit_step_counts[uid] = 6
                        continue
                    self.unit_step_counts[uid] = self.unit_step_counts.get(uid, 0) + 1
                    chosen_u = agent._choose_unit_action(
                        u,
                        u_acts,
                        raw_obs=self.cur_raw_obs,
                        s_obs=self.cur_s_obs,
                        belief=self.cur_bel,
                        role_scores=self.role_scores,
                        contract=contract,
                        rng=self.rng,
                        player=view.player,
                    )
                    r = classify_action_role(chosen_u)
                    if r in self.role_usage:
                        self.role_usage[r] += 1.0
                    view.step_action(chosen_u)
                    self.actions_taken += 1
                    unit_acted = True
                    break
            if unit_acted:
                continue

            # Stage 4: All empire/city/unit decisions done for this turn -> clean end_turn
            view.step_action({"type": "end_turn"})
            self.actions_taken += 1
            break

        return self.actions_taken - start_actions

    def finalize(self, view: StrategicWorldView) -> dict[str, Any]:
        """Emit final belief, essential metrics, and telemetry for the completed episode."""
        final_belief = self.agent.inference.belief()
        mean_surp, max_surp = self.agent.inference.surprise_stats()
        max_t = max(1, view.max_turns)
        budget_frac = min(1.0, self.turns_observed / max_t)
        metrics = EssentialMetrics(
            mean_confidence=final_belief.mean_confidence,
            final_entropy_bits=final_belief.entropy_bits,
            budget_spent=float(self.turns_observed),
            budget_fraction=budget_frac,
            observations_used=max(1, self.turns_observed),
            mean_surprise=mean_surp,
            max_surprise=max_surp,
            mdl_compression_bits=0.0,
            llm_calls=self.llm_calls,
            sandbox_errors=self.sandbox_errors,
        )
        return {
            "final_belief": final_belief,
            "essential_metrics": metrics,
            "history": self.history,
            "role_usage": self.role_usage,
            "active_role_prior": self.role_prior_accum,
            "actions_taken": self.actions_taken,
            "turns_observed": self.turns_observed,
            "transfer_hints_used": self.transfer_hints_used,
            "transfer_vetoes": self.transfer_vetoes,
            "changepoints_detected": self.agent.inference.changepoints_detected,
            "sandbox_errors": self.sandbox_errors,
            "llm_calls": self.llm_calls,
            "vsm_summary": self.vsm.summary(),
        }


class HegemonTournamentPlayer:
    """Turn-by-turn adapter exposing :class:`HegemonCognitiveAgent` to Hegemon's
    ``tools/tournament.py`` (matching ``MCTSAgent.play_turn(raw, player=active)``).

    Enforces :class:`RestrictedHegemonWorld` (strict fog-of-war Markov blanket)
    on every turn without exposing any god-view or ruleset-hash ground truth.
    """

    def __init__(
        self,
        *,
        harness: LoadedHegemonHarness | None = None,
        memory: StrategicAssemblyMemory | None = None,
        client: ModelClient | None = None,
        seed: int = 0,
        max_turns: int = 150,
        max_actions_per_turn: int = 48,
        contract: StrategicContract | None = None,
    ) -> None:
        self.agent = HegemonCognitiveAgent(
            harness=harness,
            memory=memory,
            client=client,
            rng_seed=int(seed),
        )
        self.seed = int(seed)
        self.max_turns = int(max_turns)
        self.max_actions_per_turn = int(max_actions_per_turn)
        self.contract = contract
        self._session: HegemonTurnSession | None = None
        self._view: RestrictedHegemonWorld | None = None
        self._env_id: int | None = None

    def play_turn(self, raw_env: Any, player: int = 0) -> int:
        """Play one complete turn for *player* strictly behind ``RestrictedHegemonWorld``."""
        env_key = id(raw_env)
        if self._session is None or self._view is None or self._env_id != env_key:
            self._env_id = env_key
            self._view = RestrictedHegemonWorld(
                raw_env, player=int(player), max_turns=self.max_turns
            )
            self._session = self.agent.start_session(
                episode_seed=self.seed,
                max_actions_per_turn=self.max_actions_per_turn,
                contract=self.contract,
            )
        return self._session.step_turn(self._view)

    def summary(self) -> dict[str, Any]:
        """Return finalised telemetry for the current game session (if started)."""
        if self._session is None or self._view is None:
            return {}
        return self._session.finalize(self._view)


def run_hegemon_episode(
    agent: HegemonCognitiveAgent,
    *,
    seed: int,
    ruleset: str = "micro",
    opponent: str = "builder",
    opponents: Sequence[str] | None = None,
    max_turns: int = 20,
    fixed: bool = True,
    fixes: Sequence[str] | None = None,
    level: int = 0,
    rules_root: str | None = None,
    record_actions: bool = True,
    learn: bool = False,
    simultaneous: bool = False,
    scenario: str | None = None,
) -> HegemonEpisodeResult:
    """Host wrapper that creates ``RawEnv`` (or ``RawEnv.from_scenario``),
    enforces :class:`RestrictedHegemonWorld`, runs *agent*, and optionally
    exports a ``hegemon-save-1`` replay."""
    import hegemon
    from hegemon.audit import resolve_ruleset_dir

    contract: StrategicContract | None = None
    scen_path: Path | None = None
    eff_ruleset = ruleset
    eff_opponents: tuple[str, ...]
    eff_max_turns = int(max_turns)

    if scenario is not None:
        scen_path = resolve_scenario_path(scenario, rules_root=rules_root)
        eff_root = str(Path(rules_root)) if rules_root is not None else str(Path(hegemon.rules_path()).parent)
        raw, meta_s = hegemon.RawEnv.from_scenario(eff_root, str(scen_path), int(seed))
        meta = json.loads(meta_s)
        eff_ruleset = str(meta.get("ruleset", ruleset))
        eff_max_turns = int(meta.get("max_turns", max_turns))
        ctrls = list(raw.controllers())
        eff_opponents = tuple(str(c) for c in ctrls[1:]) if len(ctrls) > 1 else ("idle",)
        contract = load_scenario_contract(scen_path)
    else:
        rdir = resolve_ruleset_dir(ruleset, rules_root=rules_root)
        if fixes is not None:
            eff_fixes = list(fixes)
        elif fixed:
            eff_fixes = list(hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1).all_fix_flags())
        else:
            eff_fixes = []
        opp_list = list(opponents) if opponents is not None else [opponent]
        eff_opponents = tuple(str(o) for o in opp_list)
        raw = hegemon.RawEnv(
            rdir,
            ["agent", *opp_list],
            seed=seed,
            level=level,
            max_turns=eff_max_turns,
            fixes=eff_fixes,
            simultaneous=bool(simultaneous),
            record_actions=record_actions,
        )

    view = RestrictedHegemonWorld(raw, player=0, max_turns=eff_max_turns)
    out = agent.play_view(view, episode_seed=seed, contract=contract)

    score = int(raw.score(0))
    n_civs = int(raw.civs)
    opp_scores = [int(raw.score(c)) for c in range(1, n_civs)]
    opp_score = max(opp_scores) if opp_scores else 0
    winners = raw.winners()
    won = bool(winners is not None and 0 in winners)
    alive = bool(raw.alive(0))
    leading = bool(alive and score > opp_score)
    turns = int(raw.turn)
    save_obj = json.loads(raw.export_save_json()) if (record_actions and scenario is None and not simultaneous) else None
    obj_met = bool(raw.objective_met(str(scen_path), 0)) if scen_path is not None else None
    bugs_raw = raw.bugs_fired() if hasattr(raw, "bugs_fired") else {}
    bugs_total = sum(int(v) for v in bugs_raw.values()) if isinstance(bugs_raw, dict) else 0

    mdl_action = "read_only"
    mdl_gain = 0.0
    if learn:
        outcome_q = max(
            0.05,
            hegemon_composite_score(
                won=won,
                leading=leading,
                alive=alive,
                score=score,
                opponent_max_score=opp_score,
                objective_met=obj_met,
            ),
        )
        sig = extract_structural_signature(out["history"])
        mdl_action, mdl_gain = agent.memory.absorb(
            signature=sig,
            belief=out["final_belief"],
            role_usage=out["role_usage"],
            outcome_quality=outcome_q,
            active_role_prior=out.get("active_role_prior"),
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
        ruleset=eff_ruleset,
        opponent="+".join(eff_opponents),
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
        objective_met=obj_met,
        bugs_fired=bugs_total,
        scenario=(contract.scenario_id if contract is not None else None),
        opponents=eff_opponents,
        vsm_summary=out.get("vsm_summary", {}),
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
    "load_scenario_contract",
    "resolve_scenario_path",
    "run_hegemon_episode",
    "run_hegemon_shift_benchmark",
]
