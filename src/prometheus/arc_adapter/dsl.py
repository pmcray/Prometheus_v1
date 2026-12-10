"""Composable ARC-AGI grid transformation DSL and Good's MDL program scorer.

Every DSL primitive is pure, deterministic, and carries an explicit description
length in bits (``mdl_bits``). Programs can be single primitives, inferred
parameterized mappings (colour remap, outline colour, size-based recolouring),
depth-2 compositions, or sandboxed Python grid programs validated through
Prometheus's 3-stage sandbox.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..core.harness_loader import run_harness_tool
from .blanket import ArcPair, Grid, grid_to_list, normalize_grid
from .dsl_ops import EXTENDED_UNARY_PRIMITIVES, PARAMETERIZED_OPS

# ----- core grid primitives -------------------------------------------------


def op_identity(g: Grid) -> Grid:
    return g


def op_rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return tuple(tuple(g[h - 1 - r][c] for r in range(h)) for c in range(w))


def op_rot180(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in reversed(g))


def op_rot270(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return tuple(tuple(g[r][w - 1 - c] for r in range(h)) for c in range(w))


def op_flip_h(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in g)


def op_flip_v(g: Grid) -> Grid:
    return tuple(reversed(g))


def op_transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return tuple(tuple(g[r][c] for r in range(h)) for c in range(w))


def op_crop_nonzero(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    nz = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not nz:
        return g
    r0 = min(r for r, _ in nz)
    r1 = max(r for r, _ in nz)
    c0 = min(c for _, c in nz)
    c1 = max(c for _, c in nz)
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def op_scale_2x(g: Grid) -> Grid:
    out: list[tuple[int, ...]] = []
    for row in g:
        scaled = tuple(val for val in row for _ in range(2))
        out.append(scaled)
        out.append(scaled)
    return tuple(out)


def op_tile_2x2(g: Grid) -> Grid:
    doubled = [row + row for row in g]
    return tuple(doubled + doubled)


def op_gravity_down(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    cols: list[list[int]] = []
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        cols.append([0] * (h - len(nz)) + nz)
    return tuple(tuple(cols[c][r] for c in range(w)) for r in range(h))


def op_gravity_up(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    cols: list[list[int]] = []
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        cols.append(nz + [0] * (h - len(nz)))
    return tuple(tuple(cols[c][r] for c in range(w)) for r in range(h))


def op_gravity_right(g: Grid) -> Grid:
    out: list[tuple[int, ...]] = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append(tuple([0] * (len(row) - len(nz)) + nz))
    return tuple(out)


def op_gravity_left(g: Grid) -> Grid:
    out: list[tuple[int, ...]] = []
    for row in g:
        nz = [v for v in row if v != 0]
        out.append(tuple(nz + [0] * (len(row) - len(nz))))
    return tuple(out)


def op_mirror_complete_h(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            mc = w - 1 - c
            if buf[r][c] != 0 and buf[r][mc] == 0:
                buf[r][mc] = buf[r][c]
            elif buf[r][mc] != 0 and buf[r][c] == 0:
                buf[r][c] = buf[r][mc]
    return tuple(tuple(r) for r in buf)


def op_mirror_complete_v(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    buf = [list(r) for r in g]
    for r in range(h):
        mr = h - 1 - r
        for c in range(w):
            if buf[r][c] != 0 and buf[mr][c] == 0:
                buf[mr][c] = buf[r][c]
            elif buf[mr][c] != 0 and buf[r][c] == 0:
                buf[r][c] = buf[mr][c]
    return tuple(tuple(r) for r in buf)


def connected_components(g: Grid) -> list[list[tuple[int, int]]]:
    """Extract 4-connected non-zero foreground components sorted deterministically."""
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    comps: list[list[tuple[int, int]]] = []
    for r in range(h):
        for c in range(w):
            if g[r][c] == 0 or seen[r][c]:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            seen[r][c] = True
            cells: list[tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] != 0:
                        seen[nr][nc] = True
                        q.append((nr, nc))
            comps.append(cells)
    comps.sort(key=lambda pts: (-len(pts), min(pts)))
    return comps


def op_largest_object_crop(g: Grid) -> Grid:
    comps = connected_components(g)
    if not comps:
        return g
    pts = set(comps[0])
    r0 = min(r for r, _ in pts)
    r1 = max(r for r, _ in pts)
    c0 = min(c for _, c in pts)
    c1 = max(c for _, c in pts)
    return tuple(
        tuple(g[r][c] if (r, c) in pts else 0 for c in range(c0, c1 + 1))
        for r in range(r0, r1 + 1)
    )


def op_smallest_object_crop(g: Grid) -> Grid:
    comps = connected_components(g)
    if not comps:
        return g
    pts = set(comps[-1])
    r0 = min(r for r, _ in pts)
    r1 = max(r for r, _ in pts)
    c0 = min(c for _, c in pts)
    c1 = max(c for _, c in pts)
    return tuple(
        tuple(g[r][c] if (r, c) in pts else 0 for c in range(c0, c1 + 1))
        for r in range(r0, r1 + 1)
    )


def op_hollow_objects(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == 0:
                continue
            if (
                0 < r < h - 1
                and 0 < c < w - 1
                and g[r - 1][c] == v
                and g[r + 1][c] == v
                and g[r][c - 1] == v
                and g[r][c + 1] == v
            ):
                buf[r][c] = 0
    return tuple(tuple(r) for r in buf)


def op_outline_nonzero(g: Grid, outline_color: int) -> Grid:
    h, w = len(g), len(g[0])
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] != 0:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != 0:
                    buf[r][c] = int(outline_color)
                    break
    return tuple(tuple(r) for r in buf)


def op_recolor_by_size(g: Grid, large_color: int, small_color: int) -> Grid:
    comps = connected_components(g)
    if not comps:
        return g
    h, w = len(g), len(g[0])
    buf = [[0] * w for _ in range(h)]
    max_sz = len(comps[0])
    for pts in comps:
        col = int(large_color) if len(pts) == max_sz else int(small_color)
        for r, c in pts:
            buf[r][c] = col
    return tuple(tuple(r) for r in buf)


def apply_color_remap(g: Grid, mapping: dict[int, int]) -> Grid:
    return tuple(tuple(int(mapping.get(v, v)) for v in row) for row in g)


# ----- primitive registry with explicit MDL bit costs -----------------------

UNARY_PRIMITIVES: dict[str, tuple[Callable[[Grid], Grid], float]] = {
    "identity": (op_identity, 1.0),
    "rot90": (op_rot90, 4.0),
    "rot180": (op_rot180, 4.0),
    "rot270": (op_rot270, 4.0),
    "flip_h": (op_flip_h, 4.0),
    "flip_v": (op_flip_v, 4.0),
    "transpose": (op_transpose, 4.5),
    "crop_nonzero": (op_crop_nonzero, 5.0),
    "scale_2x": (op_scale_2x, 5.0),
    "tile_2x2": (op_tile_2x2, 5.0),
    "gravity_down": (op_gravity_down, 5.5),
    "gravity_up": (op_gravity_up, 5.5),
    "gravity_left": (op_gravity_left, 5.5),
    "gravity_right": (op_gravity_right, 5.5),
    "mirror_complete_h": (op_mirror_complete_h, 6.0),
    "mirror_complete_v": (op_mirror_complete_v, 6.0),
    "hollow_objects": (op_hollow_objects, 6.5),
    "largest_object_crop": (op_largest_object_crop, 7.0),
    "smallest_object_crop": (op_smallest_object_crop, 7.0),
    **EXTENDED_UNARY_PRIMITIVES,
}


# ----- inductive parameter learners (from training pairs only) --------------


def infer_color_remap(pairs: Sequence[ArcPair]) -> dict[int, int] | None:
    """Induce a consistent pixel-wise colour map if all pairs share shapes."""
    mapping: dict[int, int] = {}
    for p in pairs:
        if len(p.input) != len(p.output) or len(p.input[0]) != len(p.output[0]):
            return None
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                src, dst = p.input[r][c], p.output[r][c]
                if src in mapping and mapping[src] != dst:
                    return None
                mapping[src] = dst
    # Must actually change at least one colour
    if all(k == v for k, v in mapping.items()):
        return None
    return mapping


def infer_outline_color(pairs: Sequence[ArcPair]) -> int | None:
    """Infer an outline colour if ``op_outline_nonzero(in, c) == out`` across pairs."""
    cand_colors: set[int] = set()
    for p in pairs:
        if len(p.input) != len(p.output) or len(p.input[0]) != len(p.output[0]):
            return None
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                if p.input[r][c] == 0 and p.output[r][c] != 0:
                    cand_colors.add(p.output[r][c])
    if len(cand_colors) != 1:
        return None
    col = next(iter(cand_colors))
    if all(op_outline_nonzero(p.input, col) == p.output for p in pairs):
        return col
    return None


def infer_recolor_by_size(pairs: Sequence[ArcPair]) -> tuple[int, int] | None:
    """Infer ``(large_color, small_color)`` for connected-component size recolouring."""
    large_c: int | None = None
    small_c: int | None = None
    for p in pairs:
        if len(p.input) != len(p.output) or len(p.input[0]) != len(p.output[0]):
            return None
        comps = connected_components(p.input)
        if len(comps) < 2:
            return None
        max_sz = len(comps[0])
        for pts in comps:
            vals = {p.output[r][c] for r, c in pts}
            if len(vals) != 1:
                return None
            v = next(iter(vals))
            if len(pts) == max_sz:
                if large_c is not None and large_c != v:
                    return None
                large_c = v
            else:
                if small_c is not None and small_c != v:
                    return None
                small_c = v
    if large_c is None or small_c is None:
        return None
    if all(op_recolor_by_size(p.input, large_c, small_c) == p.output for p in pairs):
        return (large_c, small_c)
    return None


# ----- ArcProgram & MDL scoring ---------------------------------------------


@dataclass(frozen=True)
class ArcProgram:
    """Executable ARC transformation program with explicit Good-MDL bit cost."""

    ops: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)
    mdl_bits: float = 4.0
    python_source: str | None = None

    def label(self) -> str:
        if self.python_source is not None:
            return "sandbox_python"
        return " -> ".join(self.ops)

    def apply(self, grid: Grid) -> Grid:
        if self.python_source is not None:
            res = run_harness_tool(self.python_source, {"grid": grid_to_list(grid)})
            if res.error or res.return_value is None:
                raise RuntimeError(f"sandbox ARC program failed: {res.error}")
            return normalize_grid(res.return_value)

        cur = grid
        for op_name in self.ops:
            if op_name in UNARY_PRIMITIVES:
                fn, _bits = UNARY_PRIMITIVES[op_name]
                cur = fn(cur)
            elif op_name == "color_remap":
                raw_map = self.params.get("color_map", {})
                cur = apply_color_remap(cur, {int(k): int(v) for k, v in raw_map.items()})
            elif op_name == "outline_nonzero":
                cur = op_outline_nonzero(cur, int(self.params["outline_color"]))
            elif op_name == "recolor_by_size":
                cur = op_recolor_by_size(
                    cur, int(self.params["large_color"]), int(self.params["small_color"])
                )
            elif op_name in PARAMETERIZED_OPS:
                sub_p = self.params.get(op_name, self.params)
                cur = PARAMETERIZED_OPS[op_name](cur, sub_p)
            else:
                raise ValueError(f"unknown ARC DSL op: {op_name!r}")
        return cur


@dataclass(frozen=True)
class ArcProgramEvaluation:
    program: ArcProgram
    exact_matches: int
    total_pairs: int
    pixel_accuracy: float
    residual_bits: float
    total_mdl_bits: float

    @property
    def exact(self) -> bool:
        return self.exact_matches == self.total_pairs and self.total_pairs > 0


def grid_pixel_accuracy(pred: Grid, truth: Grid) -> float:
    if len(pred) != len(truth) or len(pred[0]) != len(truth[0]):
        return 0.0
    total = len(truth) * len(truth[0])
    matches = sum(
        1 for r in range(len(truth)) for c in range(len(truth[0])) if pred[r][c] == truth[r][c]
    )
    return matches / max(1, total)


def score_program_mdl(program: ArcProgram, pairs: Sequence[ArcPair]) -> ArcProgramEvaluation:
    """Compute Good's MDL = ``program.mdl_bits + residual_error_bits`` on *pairs*."""
    exact = 0
    pix_accs: list[float] = []
    residual_bits = 0.0
    for p in pairs:
        try:
            pred = program.apply(p.input)
        except Exception:
            pix_accs.append(0.0)
            residual_bits += len(p.output) * len(p.output[0]) * math.log2(10.0) + 16.0
            continue
        if pred == p.output:
            exact += 1
            pix_accs.append(1.0)
        else:
            pa = grid_pixel_accuracy(pred, p.output)
            pix_accs.append(pa)
            if len(pred) != len(p.output) or len(pred[0]) != len(p.output[0]):
                residual_bits += len(p.output) * len(p.output[0]) * math.log2(10.0) + 12.0
            else:
                wrong = sum(
                    1
                    for r in range(len(p.output))
                    for c in range(len(p.output[0]))
                    if pred[r][c] != p.output[r][c]
                )
                residual_bits += wrong * math.log2(10.0)
    n = max(1, len(pairs))
    return ArcProgramEvaluation(
        program=program,
        exact_matches=exact,
        total_pairs=len(pairs),
        pixel_accuracy=sum(pix_accs) / n,
        residual_bits=round(residual_bits, 4),
        total_mdl_bits=round(program.mdl_bits + residual_bits, 4),
    )


__all__ = [
    "ArcProgram",
    "ArcProgramEvaluation",
    "UNARY_PRIMITIVES",
    "apply_color_remap",
    "connected_components",
    "grid_pixel_accuracy",
    "infer_color_remap",
    "infer_outline_color",
    "infer_recolor_by_size",
    "op_crop_nonzero",
    "op_flip_h",
    "op_flip_v",
    "op_gravity_down",
    "op_gravity_left",
    "op_gravity_right",
    "op_gravity_up",
    "op_hollow_objects",
    "op_identity",
    "op_largest_object_crop",
    "op_mirror_complete_h",
    "op_mirror_complete_v",
    "op_outline_nonzero",
    "op_recolor_by_size",
    "op_rot180",
    "op_rot270",
    "op_rot90",
    "op_scale_2x",
    "op_smallest_object_crop",
    "op_tile_2x2",
    "op_transpose",
    "score_program_mdl",
]
