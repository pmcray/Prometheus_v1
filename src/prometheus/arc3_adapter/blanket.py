"""Strict immutable Markov blanket for Interactive ARC-AGI-3 unknown-rule games.

Exposes ONLY rendered 2D color frames, legal discrete actions, step/budget
counters, and terminal win/done flags. Ground-truth color-to-role bindings,
control permutations, hidden switch links, and goal locations are strictly
inaccessible across the blanket boundary (closure-isolated ``__slots__``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

Grid = tuple[tuple[int, ...], ...]

ARC3_ACTIONS: tuple[str, ...] = (
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
)


@dataclass(frozen=True)
class Arc3Frame:
    """Single observable frame across the ARC-AGI-3 Markov blanket."""

    grid: Grid
    step: int
    max_steps: int
    done: bool
    won: bool
    available_actions: tuple[str, ...] = ARC3_ACTIONS
    frame_changed: bool = False

    @property
    def height(self) -> int:
        return len(self.grid)

    @property
    def width(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def to_ascii(self) -> str:
        return "\n".join(" ".join(str(c) for c in row) for row in self.grid)


@runtime_checkable
class Arc3EnvView(Protocol):
    """Protocol implemented by :class:`RestrictedArc3Env` (and external ARC-AGI-3 clients)."""

    @property
    def available_actions(self) -> tuple[str, ...]: ...

    @property
    def step_count(self) -> int: ...

    @property
    def max_steps(self) -> int: ...

    @property
    def done(self) -> bool: ...

    @property
    def won(self) -> bool: ...

    def observe(self) -> Arc3Frame: ...

    def step(self, action: str) -> Arc3Frame: ...


class RestrictedArc3Env:
    """Closure-isolated Markov blanket around an underlying ARC-AGI-3 game."""

    __slots__ = ("_api",)

    def __init__(self, game: Any) -> None:
        # Hold the real game exclusively inside private closure frames.
        trace: list[str] = []

        def _observe() -> Arc3Frame:
            return game.render_frame()

        def _step(action: str) -> Arc3Frame:
            act = str(action)
            if act not in game.available_actions:
                raise ValueError(f"illegal ARC-AGI-3 action: {act!r}")
            trace.append(act)
            return game.step(act)

        def _meta(key: str) -> Any:
            if key == "available_actions":
                return tuple(game.available_actions)
            if key == "step_count":
                return int(game.step_count)
            if key == "max_steps":
                return int(game.max_steps)
            if key == "done":
                return bool(game.done)
            if key == "won":
                return bool(game.won)
            if key == "trace":
                return tuple(trace)
            raise AttributeError(key)

        object.__setattr__(self, "_api", (_observe, _step, _meta))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RestrictedArc3Env is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("RestrictedArc3Env is immutable")

    @property
    def available_actions(self) -> tuple[str, ...]:
        return self._api[2]("available_actions")

    @property
    def step_count(self) -> int:
        return self._api[2]("step_count")

    @property
    def max_steps(self) -> int:
        return self._api[2]("max_steps")

    @property
    def done(self) -> bool:
        return self._api[2]("done")

    @property
    def won(self) -> bool:
        return self._api[2]("won")

    @property
    def action_trace(self) -> tuple[str, ...]:
        return self._api[2]("trace")

    def observe(self) -> Arc3Frame:
        return self._api[0]()

    def step(self, action: str) -> Arc3Frame:
        return self._api[1](action)


__all__ = [
    "ARC3_ACTIONS",
    "Arc3EnvView",
    "Arc3Frame",
    "Grid",
    "RestrictedArc3Env",
]
