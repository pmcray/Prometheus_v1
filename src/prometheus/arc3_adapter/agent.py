"""Active-Inference World-Model Agent for Interactive Unknown-Rule ARC-AGI-3.

Demonstrates non-autoregressive principles operating from ZERO prior knowledge
of colors or controls strictly behind :class:`RestrictedArc3Env`:

1. **Online Causal Discovery (Friston Active Inference):**
   - Infers which color is the avatar from the first non-zero frame diff.
   - Actively probes untested actions (``ACTION1..ACTION4``) to identify the
     unknown action-to-direction control law ``action -> (dr, dc)``.
   - **Surprise-triggered forgetting (Ashby/Friston):** if a previously learned
     action suddenly produces an unexpected movement vector (e.g., mid-episode
     control inversion in ``rule_shift_arena``), immediately resets the control
     posterior and re-identifies controls online in 1-2 probes!
   - Builds an online **causal transition world model** from frame diffs:
     classifies colors into ``wall``, ``floor``, ``pushable_box``, ``portal``,
     ``ice``, ``switch_or_special``, and learns which tiles open barriers.
2. **Expected Free Energy (EFE) Planning:**
   - **Epistemic value:** actively visits unexplored non-wall singleton colors
     (switches, portals, goals, pads) and tests ``ACTION5`` on novel special
     tiles to collapse uncertainty about hidden mechanics.
   - **Pragmatic value:** runs deterministic shortest-path planning (BFS) over
     the learned world model — including pushing discovered boxes toward
     discovered pads, taking portals across sealed walls, and stepping onto
     opened doors / goal tiles!
3. **Good's MDL Mechanic Memory (:class:`Arc3MechanicMemory`):**
   - Stores color-invariant, control-invariant structural schemas (e.g.,
     ``interact_cycles_needed``, ``singleton_is_interactive``) compressed across
     solved episodes to reduce exploration steps on new games.
4. **Full Ablation Switches:** supports ``use_epistemic``, ``use_world_model``,
   ``use_memory``, and ``use_shift_forgetting`` for clean principle ablations.
"""

from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import Any

from .blanket import ARC3_ACTIONS, Arc3EnvView, Arc3Frame, Grid


@dataclass
class Arc3MechanicMemory:
    """Color- & control-invariant MDL schema memory across ARC-AGI-3 episodes."""

    observed_interact_cycles: int = 1
    portal_schema_seen: bool = False
    box_push_schema_seen: bool = False
    rule_shift_schema_seen: bool = False
    episodes_absorbed: int = 0
    mdl_bits_saved: float = 0.0

    def absorb(
        self,
        *,
        won: bool,
        max_interact_on_tile: int,
        saw_portal: bool,
        saw_box: bool,
        saw_shift: bool,
    ) -> None:
        if not won:
            return
        self.episodes_absorbed += 1
        if max_interact_on_tile > self.observed_interact_cycles:
            self.observed_interact_cycles = min(4, int(max_interact_on_tile))
            self.mdl_bits_saved += 2.0
        if saw_portal and not self.portal_schema_seen:
            self.portal_schema_seen = True
            self.mdl_bits_saved += 3.0
        if saw_box and not self.box_push_schema_seen:
            self.box_push_schema_seen = True
            self.mdl_bits_saved += 3.5
        if saw_shift and not self.rule_shift_schema_seen:
            self.rule_shift_schema_seen = True
            self.mdl_bits_saved += 4.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Arc3EpisodeResult:
    seed: int
    family: str
    won: bool
    steps: int
    max_steps: int
    optimal_steps: int
    efficiency: float
    control_shifts_detected: int
    discovered_roles: dict[str, list[int]] = field(default_factory=dict)
    action_trace: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _grid_positions_by_color(grid: Grid) -> dict[int, list[tuple[int, int]]]:
    out: dict[int, list[tuple[int, int]]] = {}
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            out.setdefault(int(val), []).append((r, c))
    return out


def _infer_border_wall_color(grid: Grid) -> int | None:
    h, w = len(grid), len(grid[0])
    border: list[int] = []
    for c in range(w):
        border.append(grid[0][c])
        border.append(grid[h - 1][c])
    for r in range(1, h - 1):
        border.append(grid[r][0])
        border.append(grid[r][w - 1])
    if not border:
        return None
    top_color, cnt = Counter(border).most_common(1)[0]
    if cnt >= 0.7 * len(border) and top_color != 0:
        return int(top_color)
    return None


class Arc3ActiveInferenceAgent:
    """Online causal world-model + Friston EFE agent for unknown-rule ARC-AGI-3."""

    def __init__(
        self,
        *,
        memory: Arc3MechanicMemory | None = None,
        use_epistemic: bool = True,
        use_world_model: bool = True,
        use_memory: bool = True,
        use_shift_forgetting: bool = True,
        rng_seed: int = 0,
    ) -> None:
        self.memory = memory if memory is not None else Arc3MechanicMemory()
        self.use_epistemic = bool(use_epistemic)
        self.use_world_model = bool(use_world_model)
        self.use_memory = bool(use_memory)
        self.use_shift_forgetting = bool(use_shift_forgetting)
        self._rng = random.Random(int(rng_seed))

    def play(self, env: Arc3EnvView, *, learn: bool = False) -> dict[str, Any]:
        """Play one unknown-rule episode strictly across :class:`Arc3EnvView`."""
        frame = env.observe()
        h, w = frame.height, frame.width
        wall_color = _infer_border_wall_color(frame.grid)

        # Latent causal beliefs (learned purely online from frame deltas!)
        avatar_color: int | None = None
        avatar_pos: tuple[int, int] | None = None
        controls: dict[str, tuple[int, int]] = {}  # action -> unit (dr, dc)
        blocked_colors: set[int] = {wall_color} if wall_color is not None else set()
        passable_colors: set[int] = {0}
        box_color: int | None = None
        box_satisfied = False
        portal_links: dict[tuple[int, int], tuple[int, int]] = {}
        portal_color: int | None = None
        visited_positions: set[tuple[int, int]] = set()
        tried_blocked_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        interacted_at: dict[tuple[int, int], int] = {}
        control_shifts_detected = 0
        probed_actions: set[str] = set()
        # Remember static background grid (colors underneath avatar/box)
        bg_grid = [list(row) for row in frame.grid]

        # Track singleton colors at episode start (candidate avatar / switch / goal / box / pad / door)
        init_counts = Counter(v for row in frame.grid for v in row)
        singleton_colors = {c for c, cnt in init_counts.items() if cnt == 1 and c != 0 and c != wall_color}

        def _update_bg(g: Grid, av: tuple[int, int] | None, bx: tuple[int, int] | None) -> None:
            for r in range(h):
                for c in range(w):
                    v = g[r][c]
                    if av is not None and (r, c) == av:
                        continue
                    if bx is not None and (r, c) == bx:
                        continue
                    bg_grid[r][c] = v

        def _find_color_pos(g: Grid, color: int) -> list[tuple[int, int]]:
            return [(r, c) for r in range(h) for c in range(w) if g[r][c] == color]

        def _is_walkable(r: int, c: int, g: Grid) -> bool:
            if not (0 <= r < h and 0 <= c < w):
                return False
            v = g[r][c]
            if v in blocked_colors:
                return False
            return True

        def _bfs_next_action(
            start: tuple[int, int],
            targets: set[tuple[int, int]],
            g: Grid,
            *,
            avoid_box: tuple[int, int] | None = None,
        ) -> str | None:
            if not targets or not controls:
                return None
            if start in targets:
                return None
            dir_to_act = {vec: act for act, vec in controls.items()}
            q: deque[tuple[tuple[int, int], str | None]] = deque([(start, None)])
            seen = {start}
            while q:
                pos, first_act = q.popleft()
                for vec, act in dir_to_act.items():
                    nr, nc = pos[0] + vec[0], pos[1] + vec[1]
                    nxt = (nr, nc)
                    if (pos, nxt) in tried_blocked_edges:
                        continue
                    if avoid_box is not None and nxt == avoid_box:
                        continue
                    if not _is_walkable(nr, nc, g) and nxt not in targets:
                        continue
                    # Follow learned portal link
                    dest = portal_links.get(nxt, nxt)
                    fa = first_act or act
                    if nxt in targets or dest in targets:
                        return fa
                    if dest not in seen:
                        seen.add(dest)
                        q.append((dest, fa))
            return None

        def _bfs_box_push_action(
            av_start: tuple[int, int],
            bx_start: tuple[int, int],
            pad_targets: set[tuple[int, int]],
            g: Grid,
        ) -> str | None:
            """Joint (avatar, box) BFS inside the learned causal world model."""
            if not controls or not pad_targets:
                return None
            dir_to_act = {vec: act for act, vec in controls.items()}
            q: deque[tuple[tuple[int, int], tuple[int, int], str | None]] = deque(
                [(av_start, bx_start, None)]
            )
            seen = {(av_start, bx_start)}
            expansions = 0
            while q and expansions < 1800:
                expansions += 1
                av, bx, first_act = q.popleft()
                if bx in pad_targets:
                    return first_act
                for vec, act in dir_to_act.items():
                    nxt = (av[0] + vec[0], av[1] + vec[1])
                    if not (0 <= nxt[0] < h and 0 <= nxt[1] < w):
                        continue
                    if nxt == bx:
                        bn = (bx[0] + vec[0], bx[1] + vec[1])
                        if not (0 <= bn[0] < h and 0 <= bn[1] < w):
                            continue
                        if g[bn[0]][bn[1]] in blocked_colors:
                            continue
                        st = (nxt, bn)
                    else:
                        if g[nxt[0]][nxt[1]] in blocked_colors:
                            continue
                        if (av, nxt) in tried_blocked_edges:
                            continue
                        st = (nxt, bx)
                    if st not in seen:
                        seen.add(st)
                        q.append((st[0], st[1], first_act or act))
            return None

        while not frame.done:
            prev_grid = frame.grid
            prev_av = avatar_pos
            prev_bx = _find_color_pos(prev_grid, box_color)[0] if (box_color is not None and _find_color_pos(prev_grid, box_color)) else None
            if avatar_pos is not None:
                visited_positions.add(avatar_pos)

            # Decide next action using Friston EFE (epistemic + pragmatic)
            chosen_action: str | None = None

            if not self.use_epistemic and not self.use_world_model:
                # Fully ablated random legal policy
                chosen_action = self._rng.choice(frame.available_actions)
            else:
                # 1. Epistemic control-law discovery: probe unknown directional actions
                if self.use_epistemic:
                    unknown_move_acts = [a for a in ARC3_ACTIONS[:4] if a not in controls]
                    # Prioritize actions not yet probed at all, or unknown after a control shift
                    fresh_acts = [a for a in unknown_move_acts if a not in probed_actions]
                    if fresh_acts:
                        chosen_action = fresh_acts[0]
                    elif unknown_move_acts and len(controls) < 4:
                        # Only re-probe an unmapped action if we haven't mapped all 4 directions yet
                        # and we're at a new position where it might not be blocked by a wall
                        unblocked_try = [
                            a for a in unknown_move_acts
                            if (avatar_pos is None) or (self._rng.random() < 0.65)
                        ]
                        if unblocked_try:
                            chosen_action = unblocked_try[0]

                # 2. If standing on an interesting singleton non-floor tile, test ACTION5 (interact)
                if chosen_action is None and avatar_pos is not None and self.use_epistemic:
                    under_c = bg_grid[avatar_pos[0]][avatar_pos[1]]
                    max_cycles = self.memory.observed_interact_cycles if self.use_memory else 2
                    target_cycles = max(2, max_cycles)
                    if (
                        under_c != 0
                        and under_c != wall_color
                        and under_c != avatar_color
                        and under_c != portal_color
                        and interacted_at.get(avatar_pos, 0) < target_cycles
                    ):
                        chosen_action = "ACTION5"

                # 3. Pragmatic & Epistemic World-Model Planning (BFS)
                if chosen_action is None and self.use_world_model and avatar_pos is not None and controls:
                    # 3a. If we discovered a pushable box (and it hasn't yet unlocked a barrier),
                    # plan pushing it onto any reachable candidate singleton pad (preferring interior open pads)!
                    if box_color is not None and prev_bx is not None and not box_satisfied:
                        cur_counts = Counter(v for row in prev_grid for v in row)
                        open_pads: set[tuple[int, int]] = set()
                        all_pads: set[tuple[int, int]] = set()
                        for r in range(h):
                            for c in range(w):
                                v = prev_grid[r][c]
                                if (
                                    v != 0
                                    and v != wall_color
                                    and v != avatar_color
                                    and v != box_color
                                    and v not in blocked_colors
                                    and cur_counts[v] == 1
                                ):
                                    all_pads.add((r, c))
                                    # Prefer tiles not adjacent to border walls (open interior pads)
                                    if 1 < r < h - 2 and 1 < c < w - 2:
                                        open_pads.add((r, c))
                        pad_cands = open_pads or all_pads
                        if pad_cands:
                            act_push = _bfs_box_push_action(avatar_pos, prev_bx, pad_cands, prev_grid)
                            if act_push is not None:
                                chosen_action = act_push

                    # 3b. Target unvisited special/singleton tiles (switches, goals, portals, boxes)
                    if chosen_action is None:
                        cur_counts = Counter(v for row in prev_grid for v in row)
                        special_targets: set[tuple[int, int]] = set()
                        for r in range(h):
                            for c in range(w):
                                v = prev_grid[r][c]
                                if (
                                    v != 0
                                    and v != wall_color
                                    and v != avatar_color
                                    and (box_color is None or v != box_color)
                                    and v not in blocked_colors
                                    and cur_counts[v] <= 2
                                    and (r, c) not in visited_positions
                                ):
                                    special_targets.add((r, c))
                        if special_targets:
                            chosen_action = _bfs_next_action(
                                avatar_pos,
                                special_targets,
                                prev_grid,
                                avoid_box=prev_bx,
                            )

                    # 3c. If portals were discovered, also check if teleporting reaches unvisited cells!
                    if chosen_action is None and portal_color is not None:
                        p_tiles = {p for p in _find_color_pos(prev_grid, portal_color) if p != avatar_pos}
                        if p_tiles:
                            chosen_action = _bfs_next_action(avatar_pos, p_tiles, prev_grid, avoid_box=prev_bx)

                    # 3d. If a singleton tile was visited and might be a box, try pushing into it!
                    if chosen_action is None and box_color is None:
                        cur_counts = Counter(v for row in prev_grid for v in row)
                        cands = {
                            (r, c)
                            for r in range(h)
                            for c in range(w)
                            if prev_grid[r][c] in singleton_colors
                            and prev_grid[r][c] != avatar_color
                            and prev_grid[r][c] not in blocked_colors
                            and cur_counts[prev_grid[r][c]] == 1
                            and (r, c) != avatar_pos
                        }
                        if cands:
                            chosen_action = _bfs_next_action(avatar_pos, cands, prev_grid)

                    # 3e. Epistemic frontier exploration: nearest unvisited walkable cell
                    if chosen_action is None and self.use_epistemic:
                        frontier = {
                            (r, c)
                            for r in range(h)
                            for c in range(w)
                            if _is_walkable(r, c, prev_grid) and (r, c) not in visited_positions
                        }
                        if frontier:
                            chosen_action = _bfs_next_action(avatar_pos, frontier, prev_grid, avoid_box=prev_bx)

                # 4. Fallback: pick an action with valid move or random legal move
                if chosen_action is None:
                    move_acts = list(ARC3_ACTIONS[:4])
                    self._rng.shuffle(move_acts)
                    chosen_action = move_acts[0]

            probed_actions.add(chosen_action)
            if chosen_action == "ACTION5" and avatar_pos is not None:
                interacted_at[avatar_pos] = interacted_at.get(avatar_pos, 0) + 1

            # Execute action across the Markov blanket
            next_frame = env.step(chosen_action)
            next_grid = next_frame.grid

            # --- Online Causal World-Model Update from Frame Diff Δ(prev_grid, action, next_grid) ---
            diffs = [
                (r, c, prev_grid[r][c], next_grid[r][c])
                for r in range(h)
                for c in range(w)
                if prev_grid[r][c] != next_grid[r][c]
            ]

            # A. Detect avatar color & movement from first diff
            if chosen_action != "ACTION5" and diffs:
                if avatar_color is None:
                    # Avatar color appears at a new cell and vanishes from an old cell
                    appeared = {nv for _, _, _, nv in diffs if nv != 0 and nv != wall_color}
                    vanished = {ov for _, _, ov, _ in diffs if ov != 0 and ov != wall_color}
                    moving = appeared & vanished
                    if moving:
                        # Prefer singleton moving color
                        sing_mov = moving & singleton_colors
                        avatar_color = min(sing_mov) if sing_mov else min(moving)
                        for r, c, ov, nv in diffs:
                            if ov == avatar_color:
                                prev_av = (r, c)
                                bg_grid[r][c] = nv
                            if nv == avatar_color:
                                avatar_pos = (r, c)
                else:
                    av_cells = _find_color_pos(next_grid, avatar_color)
                    if len(av_cells) == 1:
                        new_av = av_cells[0]
                        if prev_av is not None and new_av != prev_av:
                            # Record background revealed under old avatar cell
                            bg_grid[prev_av[0]][prev_av[1]] = next_grid[prev_av[0]][prev_av[1]]
                            dr = new_av[0] - prev_av[0]
                            dc = new_av[1] - prev_av[1]
                            manhattan = abs(dr) + abs(dc)
                            if manhattan == 1:
                                step_vec = (dr, dc)
                                # Check for mid-episode rule shift (surprise-triggered forgetting!)
                                if chosen_action in controls and controls[chosen_action] != step_vec:
                                    if self.use_shift_forgetting:
                                        control_shifts_detected += 1
                                        # Invert or reset all learned controls!
                                        controls = {chosen_action: step_vec}
                                        probed_actions.difference_update(ARC3_ACTIONS[:4])
                                        probed_actions.add(chosen_action)
                                        tried_blocked_edges.clear()
                                else:
                                    controls[chosen_action] = step_vec
                                    # Deduce opposite/remaining action if 3 of 4 are known
                                    if len(controls) == 3:
                                        rem_act = next(a for a in ARC3_ACTIONS[:4] if a not in controls)
                                        used_dirs = set(controls.values())
                                        all_dirs = {(-1, 0), (1, 0), (0, -1), (0, 1)}
                                        rem_dir = next(iter(all_dirs - used_dirs))
                                        controls[rem_act] = rem_dir
                                # Detect pushable box: another singleton color also shifted by step_vec!
                                for r, c, ov, nv in diffs:
                                    if nv != 0 and nv != avatar_color and nv != wall_color:
                                        # Did color nv vanish from new_av and appear at new_av + step_vec?
                                        target_box_pos = (new_av[0] + step_vec[0], new_av[1] + step_vec[1])
                                        if (r, c) == target_box_pos and prev_grid[new_av[0]][new_av[1]] == nv:
                                            box_color = nv
                                            blocked_colors.discard(box_color)
                            elif (dr == 0 or dc == 0) and manhattan > 1:
                                # Ice slide! Unit direction is sign(dr), sign(dc)
                                step_vec = (
                                    (1 if dr > 0 else (-1 if dr < 0 else 0)),
                                    (1 if dc > 0 else (-1 if dc < 0 else 0)),
                                )
                                if chosen_action in controls and controls[chosen_action] != step_vec:
                                    if self.use_shift_forgetting:
                                        control_shifts_detected += 1
                                        controls = {chosen_action: step_vec}
                                        probed_actions.difference_update(ARC3_ACTIONS[:4])
                                        probed_actions.add(chosen_action)
                                else:
                                    controls[chosen_action] = step_vec
                            else:
                                # Non-collinear jump -> Teleporter portal discovered!
                                if chosen_action in controls:
                                    step_vec = controls[chosen_action]
                                    entered = (prev_av[0] + step_vec[0], prev_av[1] + step_vec[1])
                                    if 0 <= entered[0] < h and 0 <= entered[1] < w:
                                        portal_links[entered] = new_av
                                        portal_links[new_av] = entered
                                        pc = prev_grid[entered[0]][entered[1]]
                                        if pc != 0 and pc != wall_color:
                                            portal_color = pc
                        avatar_pos = new_av

                # Detect doors opening (a previously non-zero tile vanished to 0 without avatar entering it)
                for r, c, ov, nv in diffs:
                    if ov != 0 and nv == 0 and (r, c) != prev_av and (r, c) != avatar_pos:
                        blocked_colors.discard(ov)
                        if box_color is not None and ov != box_color:
                            box_satisfied = True
                        # Door opened -> clear blocked edges and allow re-exploring newly opened area!
                        tried_blocked_edges.clear()
                        if avatar_pos is not None:
                            visited_positions = {avatar_pos}

            elif chosen_action != "ACTION5" and not diffs and prev_av is not None:
                # Action was blocked! Record blocked edge/color if we know action's direction.
                if chosen_action in controls:
                    vec = controls[chosen_action]
                    blk = (prev_av[0] + vec[0], prev_av[1] + vec[1])
                    if 0 <= blk[0] < h and 0 <= blk[1] < w:
                        bc = prev_grid[blk[0]][blk[1]]
                        tried_blocked_edges.add((prev_av, blk))
                        if bc != 0 and bc != box_color and bc not in passable_colors:
                            # If it's a wall/locked-door color, mark temporarily blocked
                            blocked_colors.add(bc)
                    # Check if a control shift happened (moving into an open cell got blocked!)
                    if (
                        self.use_shift_forgetting
                        and 0 <= blk[0] < h
                        and 0 <= blk[1] < w
                        and prev_grid[blk[0]][blk[1]] == 0
                    ):
                        # Moving into empty floor (0) failed -> control law must have shifted!
                        control_shifts_detected += 1
                        controls.clear()
                        probed_actions.difference_update(ARC3_ACTIONS[:4])
                        tried_blocked_edges.clear()

            elif chosen_action == "ACTION5" and diffs:
                # Interact caused a world change (e.g. unlocked door!)
                for r, c, ov, nv in diffs:
                    if ov != 0 and nv == 0:
                        blocked_colors.discard(ov)
                        tried_blocked_edges.clear()
                        if avatar_pos is not None:
                            visited_positions = {avatar_pos}

            _update_bg(next_grid, avatar_pos, _find_color_pos(next_grid, box_color)[0] if (box_color is not None and _find_color_pos(next_grid, box_color)) else None)
            frame = next_frame

        if learn and self.use_memory:
            self.memory.absorb(
                won=frame.won,
                max_interact_on_tile=max(interacted_at.values(), default=0),
                saw_portal=bool(portal_links),
                saw_box=box_color is not None,
                saw_shift=control_shifts_detected > 0,
            )

        return {
            "won": bool(frame.won),
            "steps": int(frame.step),
            "max_steps": int(frame.max_steps),
            "control_shifts_detected": int(control_shifts_detected),
            "discovered_roles": {
                "avatar": [avatar_color] if avatar_color is not None else [],
                "wall_or_blocked": sorted(blocked_colors),
                "box": [box_color] if box_color is not None else [],
                "portal": [portal_color] if portal_color is not None else [],
            },
            "controls_learned": len(controls),
        }


__all__ = [
    "Arc3ActiveInferenceAgent",
    "Arc3EpisodeResult",
    "Arc3MechanicMemory",
]
