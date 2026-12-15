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
        "objective_met",
        "from_scenario",
        "set_controllers",
        "set_joint",
        "restore_from",
        "reseed_rng",
        "round_commands",
        "round_joint",
        "watch",
    }
)


@dataclass(frozen=True)
class StrategicContract:
    """Public mission contract passed to an agent before a scenario or campaign.

    Contains ONLY the lawful public objective & hard constraints (analogous to
    a human player's mission briefing) — never hidden map state or ground truth.
    Beer System 5 enforces ``max_cities`` and ``max_military`` as hard invariants.
    """

    scenario_id: str | None = None
    objective_kind: str | None = None
    max_cities: int | None = None
    max_military: int | None = None
    target_cities: int | None = None
    target_techs: int | None = None
    target_advance: str | None = None
    hold_city_xy: tuple[int, int] | None = None
    survive_turns: int | None = None
    peaceful_min_score: int | None = None
    launch_spaceship: bool = False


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

    def step_simultaneous(self, actions: Sequence[dict[str, Any]]) -> tuple[list[float], bool, bool]:
        """Submit a simultaneous-turn command list strictly for ``self.player`` only."""
        rewards, terminated, truncated, _acc, _rej = self._raw().round_commands(
            [(int(self.player), json.dumps(list(actions)))]
        )
        return ([float(r) for r in rewards], bool(terminated), bool(truncated))

    @property
    def is_simultaneous(self) -> bool:
        return self.active_agent is None and not self.done and bytes(self._raw().deciders()) != b""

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
    # Long-horizon & multi-rival fog-safe telemetry (defaults keep backward compat)
    own_shields_per_turn: int = 0
    own_science_per_turn: int = 0
    own_disorder_cities: int = 0
    own_coastal_cities: int = 0
    own_spaceship_parts: int = 0
    own_spaceship_success_pct: int = 0
    own_spaceship_launched: bool = False
    explored_longitudes: int = 0
    explored_longitude_fraction: float = 0.0
    threatened_cities: int = 0
    barbarian_units_seen: int = 0
    government: str = "despotism"
    researching: str | None = None
    seen_climate_clue: bool = False
    warming_threshold: int = 8
    rivals_detail: tuple[tuple[int, bool, bool, int, int, int], ...] = ()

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
            "warming_threshold": self.warming_threshold,
            "sun_indicator": self.sun_indicator,
            "explored_fraction": round(self.explored_fraction, 4),
            "explored_longitude_fraction": round(self.explored_longitude_fraction, 4),
            "visible_enemy_units": self.visible_enemy_units,
            "visible_enemy_cities": self.visible_enemy_cities,
            "visible_enemy_sea_units": self.visible_enemy_sea_units,
            "known_rivals": self.known_rivals,
            "at_war_rivals": self.at_war_rivals,
            "peace_rivals": self.peace_rivals,
            "own_shields_per_turn": self.own_shields_per_turn,
            "own_science_per_turn": self.own_science_per_turn,
            "own_disorder_cities": self.own_disorder_cities,
            "threatened_cities": self.threatened_cities,
            "barbarian_units_seen": self.barbarian_units_seen,
            "own_spaceship_parts": self.own_spaceship_parts,
            "own_spaceship_success_pct": self.own_spaceship_success_pct,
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
    barbarian_ids: set[int] = set()
    rival_status: dict[int, tuple[bool, bool]] = {}
    for c in civs:
        idx = int(c.get("index", -1))
        if c.get("barbarian", False):
            barbarian_ids.add(idx)
            continue
        if idx == player:
            own_civ = c
        elif c.get("alive", False):
            contacted = bool(c.get("contact", False) or c.get("peace", False) or c.get("embassies"))
            is_peace = bool(c.get("peace", False))
            if contacted:
                known_rivals += 1
                if is_peace:
                    peace_rivals += 1
                else:
                    at_war_rivals += 1
                rival_status[idx] = (not is_peace, is_peace)

    score_obj = own_civ.get("score") or {}
    own_score = int(score_obj.get("total", 0))
    peace_score = int(score_obj.get("peace", 0))
    wonder_score = int(score_obj.get("wonders", 0))
    pollution_score = int(score_obj.get("pollution", 0))
    circ_score = int(score_obj.get("circumnavigation", 0))
    score_delta = own_score - prev.own_score if prev is not None else 0
    peace_delta = peace_score - prev.peace_score if prev is not None else 0

    m = obs.get("map") or {}
    map_w = int(m.get("width", 0))
    map_h = int(m.get("height", 0))
    terrain_arr = m.get("terrain") or []
    known_arr = m.get("known") or []

    own_cities = 0
    own_pop = 0
    vis_enemy_cities = 0
    own_shields_per_turn = 0
    own_science_per_turn = 0
    own_disorder_cities = 0
    own_coastal_cities = 0
    own_city_coords: list[tuple[int, int]] = []
    own_city_imps: list[set[str]] = []
    rival_cities_count: dict[int, int] = {}
    for c in obs.get("cities") or []:
        owner = int(c.get("owner", -1))
        if owner == player:
            own_cities += 1
            own_pop += int(c.get("size", 1))
            acct = c.get("accounts") or {}
            own_shields_per_turn += int(acct.get("shields", 0))
            own_science_per_turn += int(acct.get("science", 0))
            if c.get("disorder", False):
                own_disorder_cities += 1
            cx, cy = int(c.get("x", -1)), int(c.get("y", -1))
            own_city_coords.append((cx, cy))
            own_city_imps.append({str(i).lower() for i in (c.get("improvements") or [])})
            # Detect coastal city strictly from fogged terrain around (cx, cy)
            if map_w > 0 and map_h > 0 and terrain_arr and 0 <= cy < map_h:
                is_coast = False
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if not (0 <= ny < map_h):
                        continue
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = (cx + dx) % map_w if m.get("wraps_east_west", False) else (cx + dx)
                        if 0 <= nx < map_w:
                            tidx = ny * map_w + nx
                            if tidx < len(terrain_arr) and str(terrain_arr[tidx]).lower() == "ocean":
                                is_coast = True
                                break
                    if is_coast:
                        break
                if is_coast:
                    own_coastal_cities += 1
        else:
            vis_enemy_cities += 1
            if owner not in barbarian_ids:
                rival_cities_count[owner] = rival_cities_count.get(owner, 0) + 1

    own_units = 0
    own_settlers = 0
    own_mil = 0
    own_sea = 0
    own_air = 0
    own_nuke = 0
    vis_enemy_units = 0
    vis_enemy_sea = 0
    barbarian_units_seen = 0
    enemy_unit_coords: list[tuple[int, int]] = []
    rival_units_count: dict[int, int] = {}
    rival_sea_count: dict[int, int] = {}
    seen_new_units: set[str] = set(prev.seen_new_units) if prev is not None else set()
    for u in obs.get("units") or []:
        kind = str(u.get("kind", "")).lower()
        owner = int(u.get("owner", -1))
        if kind in _NEW_UNIT_IDS:
            seen_new_units.add(kind)
        if owner == player:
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
            ux, uy = int(u.get("x", -100)), int(u.get("y", -100))
            enemy_unit_coords.append((ux, uy))
            if owner in barbarian_ids:
                barbarian_units_seen += 1
            else:
                rival_units_count[owner] = rival_units_count.get(owner, 0) + 1
                if kind in _SEA_UNIT_HINTS:
                    rival_sea_count[owner] = rival_sea_count.get(owner, 0) + 1
            if kind in _SEA_UNIT_HINTS:
                vis_enemy_sea += 1

    # Count own cities with a visible enemy unit within Chebyshev distance <= 4
    threatened_cities = 0
    for cx, cy in own_city_coords:
        for ux, uy in enemy_unit_coords:
            dx = abs(cx - ux)
            if map_w > 0 and m.get("wraps_east_west", False):
                dx = min(dx, map_w - dx)
            if max(dx, abs(cy - uy)) <= 4:
                threatened_cities += 1
                break

    # Build sorted fog-safe per-rival detail tuple
    all_seen_rivals = sorted(
        set(rival_status) | set(rival_units_count) | set(rival_cities_count)
    )
    rivals_detail = tuple(
        (
            ridx,
            rival_status.get(ridx, (True, False))[0],
            rival_status.get(ridx, (False, False))[1],
            rival_units_count.get(ridx, 0),
            rival_cities_count.get(ridx, 0),
            rival_sea_count.get(ridx, 0),
        )
        for ridx in all_seen_rivals
    )

    # Inspect legal actions (strictly inside the player's own fogged view!)
    seen_tech_tree: set[str] = set(prev.seen_tech_tree_advances) if prev is not None else set()
    seen_sing: set[str] = set(prev.seen_singularity_clues) if prev is not None else set()
    early_nuke = bool(prev.seen_early_nuclear_clue) if prev is not None else False
    no_sdi = bool(prev.seen_no_sdi_clue) if prev is not None else False
    legal = obs.get("legal") or []
    own_known_techs = {str(t).lower() for t in (own_civ.get("known") or [])}
    for t in own_known_techs:
        if t in _TECH_TREE_IDS:
            seen_tech_tree.add(t)
        if t in _SINGULARITY_TECH_IDS:
            seen_sing.add(t)

    # Inspect public World Wonders roster (lawful F7 Wonders screen inside fogged obs)
    for w_entry in obs.get("wonders") or []:
        if isinstance(w_entry, dict):
            wid = str(w_entry.get("id") or w_entry.get("kind") or w_entry.get("wonder") or "").lower()
            if wid == "singularity_project":
                seen_sing.add(wid)

    legal_build_ids: set[str] = set()
    for act in legal:
        atype = act.get("type")
        if atype in ("set_research", "choose_research", "take_advance", "take_spoils"):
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
            if pkind:
                legal_build_ids.add(pkind)
            if pkind in _NEW_UNIT_IDS:
                seen_new_units.add(pkind)
            if pkind == "singularity_project":
                seen_sing.add(pkind)
            if pkind == "nuclear" and "rocketry" not in own_known_techs:
                early_nuke = True

    if (
        "laser" in own_known_techs
        and own_cities > 0
        and legal_build_ids
        and "sdi_defense" not in legal_build_ids
        and any("sdi_defense" not in imps for imps in own_city_imps)
    ):
        no_sdi = True

    total_tiles = max(1, len(known_arr))
    explored_tiles = sum(1 for k in known_arr if int(k) > 0)
    explored_fraction = explored_tiles / total_tiles

    explored_cols = 0
    if map_w > 0 and map_h > 0 and len(known_arr) >= map_w * map_h:
        for col in range(map_w):
            for row in range(map_h):
                if int(known_arr[row * map_w + col]) > 0:
                    explored_cols += 1
                    break
        explored_lon_frac = explored_cols / float(map_w)
    else:
        explored_lon_frac = 0.0

    warming_raw = obs.get("warming", 0)
    if isinstance(warming_raw, dict):
        warming_bouts = int(warming_raw.get("bouts", 0) or 0)
        warming_threshold = int(warming_raw.get("threshold", 8) or 8)
    else:
        warming_bouts = int(warming_raw) if isinstance(warming_raw, int) else 0
        warming_threshold = int(prev.warming_threshold) if prev is not None else 8
    sun_ind = int(own_civ.get("sun", 0))
    poll_seen = int(own_civ.get("polluted_seen", 0))
    seen_climate = bool(
        (prev.seen_climate_clue if prev is not None else False)
        or warming_bouts > 0
        or sun_ind >= 2
        or warming_threshold <= 3
        or (poll_seen > 0 and abs(pollution_score) / max(1, poll_seen) >= 20.0)
    )

    ship = own_civ.get("spaceship") or {}
    parts_dict = ship.get("parts") or {}
    pending_dict = ship.get("pending") or {}
    ship_parts = sum(int(v) for v in parts_dict.values() if isinstance(v, (int, float))) + sum(
        int(v) for v in pending_dict.values() if isinstance(v, (int, float))
    )
    ship_pct = int(ship.get("success_pct", 0) or 0)
    ship_launched = ship.get("launched") is not None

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
        polluted_seen=poll_seen,
        warming_bouts=warming_bouts,
        sun_indicator=sun_ind,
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
        seen_no_sdi_clue=no_sdi,
        legal_action_count=len(legal),
        own_shields_per_turn=own_shields_per_turn,
        own_science_per_turn=own_science_per_turn,
        own_disorder_cities=own_disorder_cities,
        own_coastal_cities=own_coastal_cities,
        own_spaceship_parts=ship_parts,
        own_spaceship_success_pct=ship_pct,
        own_spaceship_launched=ship_launched,
        explored_longitudes=explored_cols,
        explored_longitude_fraction=explored_lon_frac,
        threatened_cities=threatened_cities,
        barbarian_units_seen=barbarian_units_seen,
        government=str(own_civ.get("government", "despotism")).lower(),
        researching=(str(own_civ["research"]).lower() if own_civ.get("research") else None),
        seen_climate_clue=seen_climate,
        warming_threshold=warming_threshold,
        rivals_detail=rivals_detail,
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
    if atype in ("set_research", "choose_research", "place_part", "launch", "take_advance", "take_spoils"):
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
    "StrategicContract",
    "StrategicObservation",
    "StrategicWorldView",
    "classify_action_role",
    "extract_strategic_observation",
]
