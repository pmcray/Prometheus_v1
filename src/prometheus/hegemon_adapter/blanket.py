"""Immutable Strategic Markov Blanket for Hegemon (Stage 2).

Protected core code: mutable harness variants may NEVER weaken or bypass this
blanket.  :class:`RestrictedHegemonWorld` wraps a live ``hegemon.RawEnv`` and
exposes **only** the lawful fog-of-war sensory/active boundary for ``player``:

- Strips god-view, ``land_mass``, ``controllers``, ``playing``, ``ruleset_hash``
  (preventing hash-lookup cheating on hidden Phase 8 variants), ``export_save_json``,
  and raw ``_env`` access.
- Distills fog-safe :class:`StrategicObservation` snapshots from the player's
  fogged observation JSON alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

_NEW_UNIT_IDS = frozenset({"pikemen", "dragoon", "caravel", "destroyer", "airship"})
_TECH_TREE_IDS = frozenset({"printing_press", "optics", "economics", "biotechnology"})
_SINGULARITY_TECH_IDS = frozenset(
    {"machine_learning", "recursive_self_improvement", "artificial_general_intelligence"}
)
_SEA_UNIT_HINTS = frozenset(
    {"trireme", "sail", "frigate", "ironclad", "cruiser", "battlesub", "battleship",
     "carrier", "transport", "submarine", "caravel", "destroyer"}
)
_AIR_UNIT_HINTS = frozenset({"fighter", "bomber", "airship"})
_CLEAN_BUILD_HINTS = frozenset({"recycling_center", "mass_transit", "hydro_plant", "solar_plant", "temple"})
_SCIENCE_BUILD_HINTS = frozenset({"library", "university", "palace", "courthouse"})
_DEFENSE_BUILD_HINTS = frozenset({"city_walls", "barracks", "sdi_defense", "coastal_fortress"})


@runtime_checkable
class StrategicWorldView(Protocol):
    """Sensory/active Markov blanket protocol for turn-based strategic worlds."""

    @property
    def player(self) -> int: ...

    @property
    def turn(self) -> int: ...

    @property
    def max_turns(self) -> int: ...

    @property
    def done(self) -> bool: ...

    @property
    def active_agent(self) -> int | None: ...

    def actor(self) -> tuple[str, int] | None: ...

    def legal_verbs(self) -> list[int]: ...

    def legal_actions(self) -> list[dict[str, Any]]: ...

    def observation(self) -> dict[str, Any]: ...

    def briefing(self, detail: str = "standard") -> str: ...

    def own_score(self) -> int: ...

    def step_verb(self, verb: int) -> tuple[list[float], bool, bool]: ...

    def step_action(self, action: dict[str, Any]) -> tuple[list[float], bool, bool]: ...

    def mcts_choose_verb(
        self,
        *,
        simulations: int = 16,
        determinisations: int = 2,
        rollout_turns: int = 3,
        c_puct: float = 1.4,
        max_depth: int = 5,
        forbid_disband: bool = True,
        seed: int = 0,
    ) -> tuple[int, dict[int, float]]: ...


_BLOCKED_ATTRS = frozenset(
    {
        "_env",
        "env",
        "raw",
        "god_observation_json",
        "land_mass",
        "controllers",
        "playing",
        "ruleset_hash",
        "export_save_json",
        "bugs_fired",
        "all_fix_flags",
        "winners",
        "score",
        "state_hash",
    }
)


class RestrictedHegemonWorld:
    """Strict fog-of-war Markov-blanket proxy around ``hegemon.RawEnv``.

    Ground-truth and host-only methods (``god_observation_json``, ``land_mass``,
    ``controllers``, ``playing``, ``ruleset_hash``, ``export_save_json``,
    ``_env``) are blocked so the cognitive core interacts strictly through
    fog-of-war observations and legal actions.
    """

    __slots__ = ("__env", "_player", "_max_turns")

    def __init__(self, raw_env: Any, *, player: int = 0, max_turns: int = 60) -> None:
        object.__setattr__(self, "_RestrictedHegemonWorld__env", raw_env)
        object.__setattr__(self, "_player", int(player))
        object.__setattr__(self, "_max_turns", max(1, int(max_turns)))

    def __getattribute__(self, name: str) -> Any:
        if name in _BLOCKED_ATTRS or name == "_RestrictedHegemonWorld__env":
            raise AttributeError(
                f"RestrictedHegemonWorld blocks access to protected attribute {name!r}"
            )
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RestrictedHegemonWorld is immutable across the Markov blanket")

    def _raw(self) -> Any:
        return object.__getattribute__(self, "_RestrictedHegemonWorld__env")

    @property
    def player(self) -> int:
        return object.__getattribute__(self, "_player")

    @property
    def turn(self) -> int:
        return int(self._raw().turn)

    @property
    def max_turns(self) -> int:
        return object.__getattribute__(self, "_max_turns")

    @property
    def done(self) -> bool:
        return bool(self._raw().done())

    @property
    def active_agent(self) -> int | None:
        a = self._raw().agent()
        return int(a) if a is not None else None

    def actor(self) -> tuple[str, int] | None:
        a = self._raw().actor()
        return (str(a[0]), int(a[1])) if a is not None else None

    def legal_verbs(self) -> list[int]:
        raw_mask = self._raw().mask()
        return [i for i, b in enumerate(raw_mask) if b]

    def legal_actions(self) -> list[dict[str, Any]]:
        return json.loads(self._raw().legal_json())

    def observation(self) -> dict[str, Any]:
        """Fogged observation for ``self.player`` with ruleset hash stripped."""
        obs = json.loads(self._raw().observation_json(self.player))
        obs.pop("ruleset", None)
        obs["god_view"] = False
        return obs

    def state_view(self) -> dict[str, Any]:
        view = json.loads(self._raw().state_view_json(self.player))
        view.pop("ruleset", None)
        return view

    def briefing(self, detail: str = "standard") -> str:
        return str(self._raw().briefing(self.player, detail))

    def own_score(self) -> int:
        return int(self._raw().score(self.player))

    def step_verb(self, verb: int) -> tuple[list[float], bool, bool]:
        rewards, terminated, truncated = self._raw().step(int(verb))
        return ([float(r) for r in rewards], bool(terminated), bool(truncated))

    def step_action(self, action: dict[str, Any]) -> tuple[list[float], bool, bool]:
        rewards, terminated, truncated = self._raw().step_json(json.dumps(action))
        return ([float(r) for r in rewards], bool(terminated), bool(truncated))

    def commands(self, actions: Sequence[dict[str, Any]], on_error: str = "skip") -> tuple[list[Any], list[float], bool, bool]:
        res_s, rewards, terminated, truncated = self._raw().commands(json.dumps(list(actions)), on_error)
        return (json.loads(res_s), [float(r) for r in rewards], bool(terminated), bool(truncated))

    def mcts_choose_verb(
        self,
        *,
        simulations: int = 16,
        determinisations: int = 2,
        rollout_turns: int = 3,
        c_puct: float = 1.4,
        max_depth: int = 5,
        forbid_disband: bool = True,
        seed: int = 0,
    ) -> tuple[int, dict[int, float]]:
        best, pairs = self._raw().mcts_choose_verb(
            self.player,
            max(1, int(simulations)),
            max(1, int(determinisations)),
            max(0, int(rollout_turns)),
            float(c_puct),
            max(1, int(max_depth)),
            bool(forbid_disband),
            int(seed),
        )
        return int(best), {int(v): float(p) for v, p in pairs}


@dataclass(frozen=True)
class StrategicObservation:
    """Distilled fog-safe sensory vector extracted strictly from player's view."""

    turn: int
    year: int
    own_cities: int
    own_pop: int
    own_units: int
    own_settlers: int
    own_military_units: int
    own_sea_units: int
    own_air_units: int
    own_nuclear_units: int
    own_gold: int
    own_techs: int
    own_score: int
    score_delta: int
    peace_score: int
    peace_delta: int
    wonder_score: int
    pollution_score: int
    circumnavigation_score: int
    polluted_seen: int
    warming_bouts: int
    sun_indicator: int
    explored_tiles: int
    explored_fraction: float
    visible_enemy_units: int
    visible_enemy_cities: int
    visible_enemy_sea_units: int
    known_rivals: int
    at_war_rivals: int
    peace_rivals: int
    seen_new_units: tuple[str, ...] = ()
    seen_tech_tree_advances: tuple[str, ...] = ()
    seen_singularity_clues: tuple[str, ...] = ()
    seen_early_nuclear_clue: bool = False
    seen_no_sdi_clue: bool = False
    legal_action_count: int = 0
    extra_tags: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact JSON-safe dict passed across the sandbox boundary."""
        return {
            "turn": self.turn,
            "year": self.year,
            "own_cities": self.own_cities,
            "own_pop": self.own_pop,
            "own_units": self.own_units,
            "own_settlers": self.own_settlers,
            "own_military_units": self.own_military_units,
            "own_sea_units": self.own_sea_units,
            "own_air_units": self.own_air_units,
            "own_gold": self.own_gold,
            "own_techs": self.own_techs,
            "own_score": self.own_score,
            "score_delta": self.score_delta,
            "peace_score": self.peace_score,
            "peace_delta": self.peace_delta,
            "wonder_score": self.wonder_score,
            "pollution_score": self.pollution_score,
            "circumnavigation_score": self.circumnavigation_score,
            "polluted_seen": self.polluted_seen,
            "warming_bouts": self.warming_bouts,
            "sun_indicator": self.sun_indicator,
            "explored_fraction": round(self.explored_fraction, 4),
            "visible_enemy_units": self.visible_enemy_units,
            "visible_enemy_cities": self.visible_enemy_cities,
            "visible_enemy_sea_units": self.visible_enemy_sea_units,
            "known_rivals": self.known_rivals,
            "at_war_rivals": self.at_war_rivals,
            "peace_rivals": self.peace_rivals,
        }


@dataclass(frozen=True)
class StrategicAction:
    """One active-state strategic decision across the Hegemon Markov blanket."""

    role: str
    verb: int | None = None
    action_json: dict[str, Any] = field(default_factory=dict)
    actor_kind: str = ""
    actor_id: int = 0


def extract_strategic_observation(
    obs: dict[str, Any],
    player: int,
    *,
    prev: StrategicObservation | None = None,
) -> StrategicObservation:
    """Extract a fog-safe :class:`StrategicObservation` solely from fogged JSON."""
    turn = int(obs.get("turn", 0))
    year = int(obs.get("year", -4000))
    civs = obs.get("civs") or []
    own_civ: dict[str, Any] = {}
    known_rivals = 0
    at_war_rivals = 0
    peace_rivals = 0
    for c in civs:
        idx = int(c.get("index", -1))
        if idx == player:
            own_civ = c
        elif not c.get("barbarian", False) and c.get("alive", False):
            if c.get("contact", False) or c.get("peace", False) or c.get("embassies"):
                known_rivals += 1
                if c.get("peace", False):
                    peace_rivals += 1
                else:
                    at_war_rivals += 1

    score_obj = own_civ.get("score") or {}
    own_score = int(score_obj.get("total", 0))
    peace_score = int(score_obj.get("peace", 0))
    wonder_score = int(score_obj.get("wonders", 0))
    pollution_score = int(score_obj.get("pollution", 0))
    circ_score = int(score_obj.get("circumnavigation", 0))
    score_delta = own_score - prev.own_score if prev is not None else 0
    peace_delta = peace_score - prev.peace_score if prev is not None else 0

    own_cities = 0
    own_pop = 0
    vis_enemy_cities = 0
    for c in obs.get("cities") or []:
        if int(c.get("owner", -1)) == player:
            own_cities += 1
            own_pop += int(c.get("size", 1))
        else:
            vis_enemy_cities += 1

    own_units = 0
    own_settlers = 0
    own_mil = 0
    own_sea = 0
    own_air = 0
    own_nuke = 0
    vis_enemy_units = 0
    vis_enemy_sea = 0
    seen_new_units: set[str] = set(prev.seen_new_units) if prev is not None else set()
    for u in obs.get("units") or []:
        kind = str(u.get("kind", "")).lower()
        if kind in _NEW_UNIT_IDS:
            seen_new_units.add(kind)
        if int(u.get("owner", -1)) == player:
            own_units += 1
            if "settler" in kind:
                own_settlers += 1
            elif kind == "nuclear":
                own_nuke += 1
                own_mil += 1
            elif kind in _SEA_UNIT_HINTS:
                own_sea += 1
            elif kind in _AIR_UNIT_HINTS:
                own_air += 1
                own_mil += 1
            else:
                own_mil += 1
        else:
            vis_enemy_units += 1
            if kind in _SEA_UNIT_HINTS:
                vis_enemy_sea += 1

    # Inspect legal actions (strictly inside the player's own fogged view!)
    seen_tech_tree: set[str] = set(prev.seen_tech_tree_advances) if prev is not None else set()
    seen_sing: set[str] = set(prev.seen_singularity_clues) if prev is not None else set()
    early_nuke = bool(prev.seen_early_nuclear_clue) if prev is not None else False
    legal = obs.get("legal") or []
    own_known_techs = {str(t).lower() for t in (own_civ.get("known") or [])}
    for t in own_known_techs:
        if t in _TECH_TREE_IDS:
            seen_tech_tree.add(t)
        if t in _SINGULARITY_TECH_IDS:
            seen_sing.add(t)

    for act in legal:
        atype = act.get("type")
        if atype in ("set_research", "choose_research"):
            adv = str(act.get("advance", "")).lower()
            if adv in _TECH_TREE_IDS:
                seen_tech_tree.add(adv)
            if adv in _SINGULARITY_TECH_IDS:
                seen_sing.add(adv)
        elif atype == "set_production":
            prod = act.get("production") or {}
            pkind = str(
                act.get("unit")
                or act.get("improvement")
                or act.get("wonder")
                or act.get("part")
                or prod.get("id")
                or prod.get("kind")
                or ""
            ).lower()
            if pkind in _NEW_UNIT_IDS:
                seen_new_units.add(pkind)
            if pkind == "singularity_project":
                seen_sing.add(pkind)
            if pkind == "nuclear" and "rocketry" not in own_known_techs:
                early_nuke = True

    m = obs.get("map") or {}
    known_arr = m.get("known") or []
    total_tiles = max(1, len(known_arr))
    explored_tiles = sum(1 for k in known_arr if int(k) > 0)
    explored_fraction = explored_tiles / total_tiles

    warming_raw = obs.get("warming", 0)
    warming_bouts = int(warming_raw) if isinstance(warming_raw, int) else 0

    return StrategicObservation(
        turn=turn,
        year=year,
        own_cities=own_cities,
        own_pop=own_pop,
        own_units=own_units,
        own_settlers=own_settlers,
        own_military_units=own_mil,
        own_sea_units=own_sea,
        own_air_units=own_air,
        own_nuclear_units=own_nuke,
        own_gold=int(own_civ.get("gold", 0)),
        own_techs=len(own_known_techs),
        own_score=own_score,
        score_delta=score_delta,
        peace_score=peace_score,
        peace_delta=peace_delta,
        wonder_score=wonder_score,
        pollution_score=pollution_score,
        circumnavigation_score=circ_score,
        polluted_seen=int(own_civ.get("polluted_seen", 0)),
        warming_bouts=warming_bouts,
        sun_indicator=int(own_civ.get("sun", 0)),
        explored_tiles=explored_tiles,
        explored_fraction=explored_fraction,
        visible_enemy_units=vis_enemy_units,
        visible_enemy_cities=vis_enemy_cities,
        visible_enemy_sea_units=vis_enemy_sea,
        known_rivals=known_rivals,
        at_war_rivals=at_war_rivals,
        peace_rivals=peace_rivals,
        seen_new_units=tuple(sorted(seen_new_units)),
        seen_tech_tree_advances=tuple(sorted(seen_tech_tree)),
        seen_singularity_clues=tuple(sorted(seen_sing)),
        seen_early_nuclear_clue=early_nuke,
        seen_no_sdi_clue=bool(prev.seen_no_sdi_clue) if prev is not None else False,
        legal_action_count=len(legal),
    )


def classify_action_role(action: dict[str, Any]) -> str:
    """Map one Hegemon legal JSON action to a high-level strategic role."""
    atype = str(action.get("type", ""))
    if atype == "found_city":
        return "found_city"
    if atype == "fortify":
        return "defend"
    if atype == "work":
        job = str(action.get("job", "")).lower()
        if "clean" in job or "pollut" in job:
            return "clean_pollution"
        return "economy"
    if atype in ("set_research", "choose_research", "place_part"):
        return "science"
    if atype == "set_production":
        prod = action.get("production") or {}
        if "wonder" in action or str(prod.get("kind", "")).lower() == "wonder":
            return "wonder"
        if "part" in action:
            return "science"
        pid = str(
            action.get("unit")
            or action.get("improvement")
            or action.get("wonder")
            or prod.get("id")
            or ""
        ).lower()
        if pid == "singularity_project":
            return "wonder"
        if pid in _CLEAN_BUILD_HINTS:
            return "clean_pollution"
        if pid in _SCIENCE_BUILD_HINTS:
            return "science"
        if pid in _DEFENSE_BUILD_HINTS:
            return "defend"
        if "settler" in pid:
            return "expand"
        if pid in _SEA_UNIT_HINTS:
            return "naval_explore"
        if "unit" in action or str(prod.get("kind", "")).lower() == "unit":
            return "military"
        return "economy"
    if atype in ("propose", "answer", "answer_proposal", "mission", "diplomat_mission", "caravan_mission"):
        return "diplomacy"
    if atype in ("move", "goto"):
        return "explore"
    if atype in ("pillage", "nuclear", "declare_war"):
        return "military"
    if atype in ("set_rates", "buy", "sell", "revolution", "set_government", "change_government"):
        return "economy"
    return "economy"


__all__ = [
    "RestrictedHegemonWorld",
    "StrategicAction",
    "StrategicObservation",
    "StrategicWorldView",
    "classify_action_role",
    "extract_strategic_observation",
]
