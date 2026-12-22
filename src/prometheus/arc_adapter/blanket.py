"""Immutable Markov blanket, ARC-AGI JSON loader, and deterministic procedural ARC task generator.

Enforces the same strict information boundary as ``RestrictedWorld`` and
``RestrictedHegemonWorld``: solvers receive ONLY ``(train_inputs, train_outputs)``
and ``test_inputs`` through :class:`RestrictedArcTask`. Ground-truth
``test_outputs`` and task family labels remain strictly host-only for the
workstation Governor's :class:`ArcAuditBackend` and offline benchmarking.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

Grid = tuple[tuple[int, ...], ...]

MAX_GRID_DIM = 30
MIN_COLOR = 0
MAX_COLOR = 9


def normalize_grid(raw: Sequence[Sequence[Any]]) -> Grid:
    """Validate and convert a nested sequence of ints (0..9) into an immutable :data:`Grid`."""
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("grid must be a non-empty 2D list/tuple")
    if len(raw) > MAX_GRID_DIM:
        raise ValueError(f"grid height {len(raw)} exceeds {MAX_GRID_DIM}")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for r in raw:
        if not isinstance(r, (list, tuple)) or not r:
            raise ValueError("each grid row must be a non-empty list/tuple")
        if len(r) > MAX_GRID_DIM:
            raise ValueError(f"grid width {len(r)} exceeds {MAX_GRID_DIM}")
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise ValueError("grid must be rectangular")
        row_ints: list[int] = []
        for cell in r:
            if isinstance(cell, bool) or not isinstance(cell, int):
                raise ValueError(f"grid cell must be int, got {cell!r}")
            if not (MIN_COLOR <= cell <= MAX_COLOR):
                raise ValueError(f"grid colour {cell} outside [{MIN_COLOR}, {MAX_COLOR}]")
            row_ints.append(int(cell))
        rows.append(tuple(row_ints))
    return tuple(rows)


def grid_to_list(grid: Grid) -> list[list[int]]:
    return [list(r) for r in grid]


@dataclass(frozen=True)
class ArcPair:
    input: Grid
    output: Grid


@dataclass(frozen=True)
class ArcTask:
    """Host-side ARC task (may include ground-truth ``test_outputs`` for grading)."""

    task_id: str
    train: tuple[ArcPair, ...]
    test_inputs: tuple[Grid, ...]
    test_outputs: tuple[Grid, ...] | None = None
    family: str = "external"

    def to_blanket(self) -> "RestrictedArcTask":
        return RestrictedArcTask(
            task_id=self.task_id,
            train=self.train,
            test_inputs=self.test_inputs,
        )


_ALLOWED_BLANKET_ATTRS = frozenset({"task_id", "train", "test_inputs"})


class RestrictedArcTask:
    """Immutable Markov blanket view of an ARC task (never exposes test_outputs or family)."""

    def __init__(
        self,
        *,
        task_id: str,
        train: tuple[ArcPair, ...],
        test_inputs: tuple[Grid, ...],
    ) -> None:
        object.__setattr__(self, "_task_id", str(task_id))
        object.__setattr__(self, "_train", tuple(train))
        object.__setattr__(self, "_test_inputs", tuple(test_inputs))

    def __getattribute__(self, name: str) -> Any:
        if name in _ALLOWED_BLANKET_ATTRS:
            return object.__getattribute__(self, f"_{name}")
        if name in ("__class__", "__repr__"):
            return object.__getattribute__(self, name)
        raise AttributeError(f"RestrictedArcTask denies access to {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RestrictedArcTask is immutable")

    def __repr__(self) -> str:
        tid = object.__getattribute__(self, "_task_id")
        tr = object.__getattribute__(self, "_train")
        ti = object.__getattribute__(self, "_test_inputs")
        return f"RestrictedArcTask(task_id={tid!r}, train={len(tr)}, test={len(ti)})"


def load_arc_json(path: Path | str, *, family: str = "external") -> ArcTask:
    """Load a standard ARC-AGI-1 / ARC-AGI-2 JSON task file."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: ARC task must be a JSON object")
    train_pairs = tuple(
        ArcPair(input=normalize_grid(item["input"]), output=normalize_grid(item["output"]))
        for item in raw.get("train", [])
    )
    if not train_pairs:
        raise ValueError(f"{p}: ARC task has no train pairs")
    test_items = raw.get("test", [])
    if not test_items:
        raise ValueError(f"{p}: ARC task has no test items")
    test_inputs = tuple(normalize_grid(item["input"]) for item in test_items)
    has_outputs = all("output" in item and item["output"] is not None for item in test_items)
    test_outputs = (
        tuple(normalize_grid(item["output"]) for item in test_items) if has_outputs else None
    )
    return ArcTask(
        task_id=p.stem,
        train=train_pairs,
        test_inputs=test_inputs,
        test_outputs=test_outputs,
        family=family,
    )


def load_arc_directory(directory: Path | str, *, limit: int | None = None) -> list[ArcTask]:
    """Load sorted ``*.json`` ARC tasks from *directory*."""
    d = Path(directory)
    files = sorted(d.glob("*.json"))
    if limit is not None:
        files = files[: max(0, int(limit))]
    return [load_arc_json(fp) for fp in files]


# ----- deterministic procedural ARC task generator (12 diverse families) ----

ARC_PROCEDURAL_FAMILIES: tuple[str, ...] = (
    "rotate_90",
    "flip_h",
    "transpose",
    "color_remap",
    "crop_nonzero",
    "scale_2x",
    "tile_2x2",
    "gravity_down",
    "mirror_complete_h",
    "hollow_objects",
    "outline_objects",
    "largest_object_crop",
    "recolor_by_size",
    "crop_then_rot90",
    "gravity_then_remap",
    "flip_then_tile",
)


def _rand_pattern_grid(
    rng: random.Random,
    h: int,
    w: int,
    colors: Sequence[int],
    density: float = 0.45,
) -> Grid:
    rows: list[tuple[int, ...]] = []
    for _ in range(h):
        rows.append(tuple(rng.choice(colors) if rng.random() < density else 0 for _ in range(w)))
    # Ensure at least one non-zero pixel
    if all(c == 0 for row in rows for c in row):
        r0, c0 = rng.randrange(h), rng.randrange(w)
        rlist = list(rows[r0])
        rlist[c0] = colors[0]
        rows[r0] = tuple(rlist)
    return tuple(rows)


def _rect_canvas_grid(rng: random.Random, h: int, w: int, n_rects: int, colors: Sequence[int]) -> Grid:
    buf = [[0] * w for _ in range(h)]
    for idx in range(n_rects):
        rh = rng.randint(2, min(4, h - 1))
        rw = rng.randint(2, min(4, w - 1))
        r0 = rng.randint(0, h - rh)
        c0 = rng.randint(0, w - rw)
        col = colors[idx % len(colors)]
        for r in range(r0, r0 + rh):
            for c in range(c0, c0 + rw):
                buf[r][c] = col
    return tuple(tuple(r) for r in buf)


def _disjoint_objects_grid(rng: random.Random, h: int, w: int, colors: Sequence[int]) -> Grid:
    """Create a grid with 2–3 cleanly separated connected rectangular components of distinct sizes."""
    buf = [[0] * w for _ in range(h)]
    # Large component in top-left quadrant
    c1 = colors[0]
    for r in range(1, min(h - 1, 4)):
        for c in range(1, min(w - 1, 4)):
            buf[r][c] = c1
    # Smaller component in bottom-right
    c2 = colors[1 % len(colors)]
    r_lo = max(5, h - 3)
    c_lo = max(5, w - 3)
    for r in range(r_lo, min(h, r_lo + 2)):
        for c in range(c_lo, min(w, c_lo + 2)):
            buf[r][c] = c2
    # Optional single dot component if room
    if h >= 7 and w >= 7 and rng.random() < 0.7:
        buf[1][w - 2] = colors[2 % len(colors)]
    return tuple(tuple(r) for r in buf)


def _solid_rects_for_hollow(rng: random.Random, h: int, w: int, col: int) -> Grid:
    buf = [[0] * w for _ in range(h)]
    rh = rng.randint(3, min(5, h - 1))
    rw = rng.randint(3, min(5, w - 1))
    r0 = rng.randint(0, h - rh)
    c0 = rng.randint(0, w - rw)
    for r in range(r0, r0 + rh):
        for c in range(c0, c0 + rw):
            buf[r][c] = col
    return tuple(tuple(r) for r in buf)


def _half_drawn_grid(rng: random.Random, h: int, w_half: int, colors: Sequence[int]) -> Grid:
    """Left half has a pattern; right half is blank (for mirror completion)."""
    w = w_half * 2
    buf = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w_half):
            if rng.random() < 0.5:
                buf[r][c] = rng.choice(colors)
    if all(buf[r][c] == 0 for r in range(h) for c in range(w_half)):
        buf[0][0] = colors[0]
    return tuple(tuple(r) for r in buf)


def generate_arc_task(seed: int, *, family: str | None = None) -> ArcTask:
    """Deterministically generate an ARC-style reasoning task from *seed*."""
    from .dsl import (
        apply_color_remap,
        op_crop_nonzero,
        op_flip_h,
        op_gravity_down,
        op_hollow_objects,
        op_largest_object_crop,
        op_mirror_complete_h,
        op_outline_nonzero,
        op_recolor_by_size,
        op_rot90,
        op_scale_2x,
        op_tile_2x2,
        op_transpose,
    )

    rng = random.Random(int(seed) * 2654435761 + 17)
    fam = family or ARC_PROCEDURAL_FAMILIES[int(seed) % len(ARC_PROCEDURAL_FAMILIES)]
    palette = rng.sample(list(range(1, 10)), 5)
    n_train = 3
    n_test = 1

    train_pairs: list[ArcPair] = []
    test_in: list[Grid] = []
    test_out: list[Grid] = []

    if fam == "color_remap":
        c_in = palette[:3]
        c_out = [palette[3], palette[4], palette[0]]
        cmap = dict(zip(c_in, c_out, strict=False))
    elif fam == "gravity_then_remap":
        c_in = palette[:2]
        c_out = [palette[2], palette[3]]
        cmap = dict(zip(c_in, c_out, strict=False))
    else:
        cmap = {}

    outline_col = palette[3]
    large_col, small_col = palette[3], palette[4]

    for idx in range(n_train + n_test):
        if fam == "rotate_90":
            g = _rand_pattern_grid(rng, rng.randint(3, 5), rng.randint(3, 5), palette[:3])
            out = op_rot90(g)
        elif fam == "flip_h":
            g = _rand_pattern_grid(rng, rng.randint(3, 5), rng.randint(3, 5), palette[:3])
            out = op_flip_h(g)
        elif fam == "transpose":
            g = _rand_pattern_grid(rng, rng.randint(3, 5), rng.randint(3, 5), palette[:3])
            out = op_transpose(g)
        elif fam == "color_remap":
            # Ensure all mapped colours appear across training pairs
            g = _rand_pattern_grid(rng, 4, 4, list(cmap.keys()), density=0.65)
            # Force every key to appear in training pair 0
            if idx == 0:
                gl = [list(r) for r in g]
                for ki, k in enumerate(cmap.keys()):
                    gl[0][ki] = k
                g = tuple(tuple(r) for r in gl)
            out = apply_color_remap(g, cmap)
        elif fam == "crop_nonzero":
            g = _rect_canvas_grid(rng, 6, 6, 1, palette[:2])
            out = op_crop_nonzero(g)
        elif fam == "scale_2x":
            g = _rand_pattern_grid(rng, rng.randint(2, 3), rng.randint(2, 3), palette[:3], density=0.55)
            out = op_scale_2x(g)
        elif fam == "tile_2x2":
            g = _rand_pattern_grid(rng, rng.randint(2, 3), rng.randint(2, 3), palette[:3], density=0.55)
            out = op_tile_2x2(g)
        elif fam == "gravity_down":
            g = _rand_pattern_grid(rng, 5, 5, palette[:2], density=0.35)
            out = op_gravity_down(g)
        elif fam == "mirror_complete_h":
            g = _half_drawn_grid(rng, rng.randint(4, 5), rng.randint(2, 3), palette[:2])
            out = op_mirror_complete_h(g)
        elif fam == "hollow_objects":
            g = _solid_rects_for_hollow(rng, 6, 6, palette[0])
            out = op_hollow_objects(g)
        elif fam == "outline_objects":
            g = _rect_canvas_grid(rng, 6, 6, 1, [palette[0]])
            out = op_outline_nonzero(g, outline_col)
        elif fam == "largest_object_crop":
            g = _disjoint_objects_grid(rng, 7, 7, palette[:3])
            out = op_largest_object_crop(g)
        elif fam == "recolor_by_size":
            g = _disjoint_objects_grid(rng, 7, 7, [palette[0], palette[0], palette[0]])
            out = op_recolor_by_size(g, large_col, small_col)
        elif fam == "crop_then_rot90":
            g = _rect_canvas_grid(rng, 6, 6, 2, palette[:2])
            out = op_rot90(op_crop_nonzero(g))
        elif fam == "gravity_then_remap":
            g = _rand_pattern_grid(rng, 5, 4, list(cmap.keys()), density=0.45)
            if idx == 0:
                gl = [list(r) for r in g]
                for ki, k in enumerate(cmap.keys()):
                    gl[0][ki] = k
                g = tuple(tuple(r) for r in gl)
            out = apply_color_remap(op_gravity_down(g), cmap)
        elif fam == "flip_then_tile":
            g = _rand_pattern_grid(rng, rng.randint(2, 3), rng.randint(2, 3), palette[:3], density=0.55)
            out = op_tile_2x2(op_flip_h(g))
        else:
            raise ValueError(f"unknown ARC family: {fam!r}")

        if idx < n_train:
            train_pairs.append(ArcPair(input=g, output=out))
        else:
            test_in.append(g)
            test_out.append(out)

    return ArcTask(
        task_id=f"arc_{seed}_{fam}",
        train=tuple(train_pairs),
        test_inputs=tuple(test_in),
        test_outputs=tuple(test_out),
        family=fam,
    )


__all__ = [
    "ARC_PROCEDURAL_FAMILIES",
    "ArcPair",
    "ArcTask",
    "Grid",
    "RestrictedArcTask",
    "generate_arc_task",
    "grid_to_list",
    "load_arc_directory",
    "load_arc_json",
    "normalize_grid",
]
