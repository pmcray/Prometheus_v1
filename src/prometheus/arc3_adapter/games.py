"""Procedural interactive unknown-rule ARC-AGI-3 game generator.

Generates deterministic, zero-instruction 2D grid environments across 6 diverse
causal mechanic families where BOTH:
  - **Color-to-role bindings** (avatar, wall, goal, switch, door, box, pad,
    ice, portal, hazard) are randomly permuted per seed, AND
  - **Action-to-direction control mappings** (``ACTION1..ACTION4`` -> cardinal
    directions, ``ACTION5`` -> interact/toggle) can be unknown or even shift
    mid-episode (``rule_shift_arena``).

Because colors and controls are unknown at episode start, pure pattern-matching
or memorized policy weights fail out-of-distribution; an agent must actively
experiment, infer the latent transition laws from frame deltas, and plan over
its learned causal world model.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from .blanket import ARC3_ACTIONS, Arc3Frame, Grid

ARC3_FAMILIES: tuple[str, ...] = (
    "switch_door",
    "box_push",
    "ice_slide",
    "color_cycle_lock",
    "teleporter_maze",
    "rule_shift_arena",
)

_CARDINAL_DIRS: tuple[tuple[int, int], ...] = (
    (-1, 0),  # up
    (1, 0),   # down
    (0, -1),  # left
    (0, 1),   # right
)


@dataclass(frozen=True)
class Arc3GameSpec:
    seed: int
    family: str
    height: int
    width: int
    max_steps: int
    permute_colors: bool = True
    permute_controls: bool = True


class Arc3Game:
    """Deterministic interactive unknown-rule ARC-AGI-3 environment."""

    def __init__(
        self,
        seed: int,
        *,
        family: str | None = None,
        permute_colors: bool = True,
        permute_controls: bool = True,
        max_steps: int | None = None,
    ) -> None:
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        if family is None:
            self.family = ARC3_FAMILIES[self.seed % len(ARC3_FAMILIES)]
        else:
            if family not in ARC3_FAMILIES:
                raise ValueError(f"unknown ARC-AGI-3 family: {family!r}")
            self.family = family

        self.permute_colors = bool(permute_colors)
        self.permute_controls = bool(permute_controls)
        self.available_actions = ARC3_ACTIONS
        self.step_count = 0
        self.done = False
        self.won = False
        self._last_changed = False

        # Assign distinct colors (1..9) to latent roles; 0 is always empty floor
        palette = list(range(1, 10))
        if self.permute_colors:
            self._rng.shuffle(palette)
        self._colors: dict[str, int] = {
            "avatar": palette[0],
            "wall": palette[1],
            "goal": palette[2],
            "switch": palette[3],
            "door": palette[4],
            "box": palette[5],
            "pad": palette[6],
            "ice": palette[7],
            "portal": palette[8],
        }

        # Action-to-direction control law for ACTION1..ACTION4 (ACTION5 = interact/toggle)
        dirs = list(_CARDINAL_DIRS)
        if self.permute_controls:
            self._rng.shuffle(dirs)
        self._controls: dict[str, tuple[int, int]] = {
            "ACTION1": dirs[0],
            "ACTION2": dirs[1],
            "ACTION3": dirs[2],
            "ACTION4": dirs[3],
        }
        self._control_shifted = False
        self._shift_step = 0

        # Build deterministic solvable grid layout for the selected family
        self.height = 7
        self.width = 7
        self._walls: set[tuple[int, int]] = set()
        self._ice: set[tuple[int, int]] = set()
        self._portals: dict[tuple[int, int], tuple[int, int]] = {}
        self._avatar: tuple[int, int] = (1, 1)
        self._goal: tuple[int, int] = (5, 5)
        self._switch: tuple[int, int] | None = None
        self._door: tuple[int, int] | None = None
        self._door_open: bool = True
        self._box: tuple[int, int] | None = None
        self._pad: tuple[int, int] | None = None
        self._cycle_target: int = 0
        self._cycle_state: int = 0

        self._build_level()
        self.max_steps = int(max_steps) if max_steps is not None else self._default_max_steps()

    def _default_max_steps(self) -> int:
        if self.family in ("rule_shift_arena", "color_cycle_lock"):
            return 55
        if self.family in ("box_push", "teleporter_maze"):
            return 50
        return 45

    def _add_border_walls(self) -> None:
        for r in range(self.height):
            self._walls.add((r, 0))
            self._walls.add((r, self.width - 1))
        for c in range(self.width):
            self._walls.add((0, c))
            self._walls.add((self.height - 1, c))

    def _build_level(self) -> None:
        self._add_border_walls()
        flip_h = bool(self._rng.randrange(2))
        flip_v = bool(self._rng.randrange(2))

        def _tx(pos: tuple[int, int]) -> tuple[int, int]:
            r, c = pos
            if flip_v:
                r = self.height - 1 - r
            if flip_h:
                c = self.width - 1 - c
            return (r, c)

        if self.family == "switch_door":
            # Vertical dividing wall at col 3 with a locked door at (3, 3)
            for r in range(1, self.height - 1):
                if r != 3:
                    self._walls.add(_tx((r, 3)))
            self._door = _tx((3, 3))
            self._door_open = False
            av_r = self._rng.choice([1, 2, 4, 5])
            sw_r = 5 if av_r <= 2 else 1
            self._avatar = _tx((av_r, 1))
            self._switch = _tx((sw_r, 2))
            self._goal = _tx((self._rng.choice([1, 5]), 5))

        elif self.family == "box_push":
            # Push box from (3, 2) onto pad at (3, 4) -> opens door / unlocks goal at (1, 5)
            # Keep clean push corridor with interior walls that never trap the box
            self._walls.add(_tx((1, 3)))
            self._walls.add(_tx((5, 3)))
            self._avatar = _tx((self._rng.choice([2, 3, 4]), 1))
            self._box = _tx((3, 2))
            self._pad = _tx((3, 4))
            self._goal = _tx((1, 5))
            self._door = _tx((2, 5))
            self._walls.add(_tx((1, 4)))
            self._door_open = False

        elif self.family == "ice_slide":
            # Ice corridor across middle rows; stopper walls create a clean solvable puzzle
            for r in range(2, 5):
                for c in range(2, 5):
                    self._ice.add(_tx((r, c)))
            # Stopper wall at (3, 5) is already border wall; add strategic stoppers
            self._walls.add(_tx((1, 3)))
            self._walls.add(_tx((4, 2)))
            self._avatar = _tx((1, 1))
            self._goal = _tx((5, 5))
            self._door_open = True

        elif self.family == "color_cycle_lock":
            # Divider wall with door; pressing ACTION5 on switch cycles lock 2 times to unlock!
            for r in range(1, self.height - 1):
                if r != 3:
                    self._walls.add(_tx((r, 3)))
            self._door = _tx((3, 3))
            self._door_open = False
            self._avatar = _tx((2, 1))
            self._switch = _tx((4, 2))
            self._goal = _tx((self._rng.choice([1, 5]), 5))
            self._cycle_target = 2
            self._cycle_state = 0

        elif self.family == "teleporter_maze":
            # Completely sealed vertical wall at col 3; ONLY portal (1,2) <-> (5,4) crosses!
            for r in range(1, self.height - 1):
                self._walls.add(_tx((r, 3)))
            p_a = _tx((self._rng.choice([1, 5]), 2))
            p_b = _tx((self._rng.choice([1, 5]), 4))
            self._portals[p_a] = p_b
            self._portals[p_b] = p_a
            self._avatar = _tx((3, 1))
            self._goal = _tx((3, 5))
            self._door_open = True

        elif self.family == "rule_shift_arena":
            # Switch opens door AND flips the control law (inverting all 4 movement vectors)!
            for r in range(1, self.height - 1):
                if r != 3:
                    self._walls.add(_tx((r, 3)))
            self._door = _tx((3, 3))
            self._door_open = False
            self._avatar = _tx((1, 1))
            self._switch = _tx((5, 2))
            self._goal = _tx((1, 5))
            self._shift_step = 0  # triggers when switch is activated

    def _is_blocked(self, pos: tuple[int, int]) -> bool:
        if pos in self._walls:
            return True
        if self._door is not None and not self._door_open and pos == self._door:
            return True
        return False

    def render_frame(self) -> Arc3Frame:
        grid = [[0 for _ in range(self.width)] for _ in range(self.height)]
        for r, c in self._walls:
            grid[r][c] = self._colors["wall"]
        for r, c in self._ice:
            grid[r][c] = self._colors["ice"]
        for r, c in self._portals:
            grid[r][c] = self._colors["portal"]
        if self._pad is not None:
            grid[self._pad[0]][self._pad[1]] = self._colors["pad"]
        if self._switch is not None:
            # In color_cycle_lock, switch shows slight visual cue only via door opening
            grid[self._switch[0]][self._switch[1]] = self._colors["switch"]
        if self._door is not None and not self._door_open:
            grid[self._door[0]][self._door[1]] = self._colors["door"]
        grid[self._goal[0]][self._goal[1]] = self._colors["goal"]
        if self._box is not None:
            grid[self._box[0]][self._box[1]] = self._colors["box"]
        grid[self._avatar[0]][self._avatar[1]] = self._colors["avatar"]
        return Arc3Frame(
            grid=tuple(tuple(row) for row in grid),
            step=self.step_count,
            max_steps=self.max_steps,
            done=self.done,
            won=self.won,
            available_actions=self.available_actions,
            frame_changed=self._last_changed,
        )

    def _trigger_switch(self) -> bool:
        if self._switch is None or self._avatar != self._switch:
            return False
        if self.family == "color_cycle_lock":
            if self._door_open:
                return False
            self._cycle_state += 1
            if self._cycle_state >= self._cycle_target:
                self._door_open = True
            return True
        if not self._door_open:
            self._door_open = True
            if self.family == "rule_shift_arena" and not self._control_shifted:
                # Mid-episode rule shift: invert all 4 directional controls!
                self._controls = {k: (-dr, -dc) for k, (dr, dc) in self._controls.items()}
                self._control_shifted = True
            return True
        return False

    def step(self, action: str) -> Arc3Frame:
        if self.done:
            return self.render_frame()
        if action not in self.available_actions:
            raise ValueError(f"illegal action: {action!r}")

        prev_grid = self.render_frame().grid
        self.step_count += 1

        if action == "ACTION5":
            # Interact / toggle on switch (or adjacent switch for color_cycle_lock)
            self._trigger_switch()
        else:
            dr, dc = self._controls[action]
            nr, nc = self._avatar[0] + dr, self._avatar[1] + dc
            nxt = (nr, nc)

            # Box push mechanic
            if self._box is not None and nxt == self._box:
                bn = (self._box[0] + dr, self._box[1] + dc)
                if not self._is_blocked(bn) and bn != self._goal:
                    self._box = bn
                    self._avatar = nxt
                    if self._pad is not None and self._box == self._pad:
                        self._door_open = True
            elif not self._is_blocked(nxt):
                self._avatar = nxt
                # Ice sliding mechanic: keep sliding while standing on ice
                if self._avatar in self._ice:
                    slide_guard = 0
                    while self._avatar in self._ice and slide_guard < 10:
                        slide_guard += 1
                        sn = (self._avatar[0] + dr, self._avatar[1] + dc)
                        if self._is_blocked(sn):
                            break
                        self._avatar = sn
                        if self._avatar == self._goal:
                            break
                # Teleporter mechanic
                if self._avatar in self._portals:
                    self._avatar = self._portals[self._avatar]
                # Auto-trigger switch on step-in for switch_door and rule_shift_arena
                if self.family in ("switch_door", "rule_shift_arena"):
                    self._trigger_switch()

        if self._avatar == self._goal:
            self.won = True
            self.done = True
        elif self.step_count >= self.max_steps:
            self.done = True

        new_frame = self.render_frame()
        self._last_changed = new_frame.grid != prev_grid
        return Arc3Frame(
            grid=new_frame.grid,
            step=new_frame.step,
            max_steps=new_frame.max_steps,
            done=new_frame.done,
            won=new_frame.won,
            available_actions=new_frame.available_actions,
            frame_changed=self._last_changed,
        )

    def optimal_steps_oracle(self) -> int:
        """Exact BFS optimal step count (for benchmark efficiency scoring ONLY — never exposed across blanket)."""
        # Save state snapshot and run BFS on deterministic clones
        start_state = (self._avatar, self._box, self._door_open, self._cycle_state, self._control_shifted)
        q: deque[tuple[tuple[Any, ...], int]] = deque([(start_state, 0)])
        seen = {start_state}
        orig_controls = dict(self._controls)
        while q:
            (av, bx, d_open, cyc, shifted), dist = q.popleft()
            if av == self._goal:
                return dist
            if dist >= self.max_steps:
                continue
            ctrls = {k: (-dr, -dc) for k, (dr, dc) in orig_controls.items()} if shifted else orig_controls
            for act in self.available_actions:
                n_av, n_bx, n_open, n_cyc, n_sh = av, bx, d_open, cyc, shifted
                if act == "ACTION5":
                    if self._switch is not None and n_av == self._switch:
                        if self.family == "color_cycle_lock" and not n_open:
                            n_cyc += 1
                            if n_cyc >= self._cycle_target:
                                n_open = True
                        elif not n_open:
                            n_open = True
                            if self.family == "rule_shift_arena" and not n_sh:
                                n_sh = True
                else:
                    dr, dc = ctrls[act]
                    nxt = (n_av[0] + dr, n_av[1] + dc)
                    blocked = (nxt in self._walls) or (self._door is not None and not n_open and nxt == self._door)
                    if n_bx is not None and nxt == n_bx:
                        bn = (n_bx[0] + dr, n_bx[1] + dc)
                        bn_blocked = (bn in self._walls) or (self._door is not None and not n_open and bn == self._door) or (bn == self._goal)
                        if not bn_blocked:
                            n_bx = bn
                            n_av = nxt
                            if self._pad is not None and n_bx == self._pad:
                                n_open = True
                    elif not blocked:
                        n_av = nxt
                        if n_av in self._ice:
                            g = 0
                            while n_av in self._ice and g < 10:
                                g += 1
                                sn = (n_av[0] + dr, n_av[1] + dc)
                                if (sn in self._walls) or (self._door is not None and not n_open and sn == self._door):
                                    break
                                n_av = sn
                                if n_av == self._goal:
                                    break
                        if n_av in self._portals:
                            n_av = self._portals[n_av]
                        if self.family in ("switch_door", "rule_shift_arena") and self._switch is not None and n_av == self._switch and not n_open:
                            n_open = True
                            if self.family == "rule_shift_arena":
                                n_sh = True
                st = (n_av, n_bx, n_open, n_cyc, n_sh)
                if st not in seen:
                    seen.add(st)
                    q.append((st, dist + 1))
        return self.max_steps


__all__ = [
    "ARC3_FAMILIES",
    "Arc3Game",
    "Arc3GameSpec",
]
