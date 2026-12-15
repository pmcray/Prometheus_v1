"""Principled object-centric, topological, symmetry, and panel-algebra ARC-AGI DSL extensions.

All operators and inductive parameter learners here are strictly general, pure,
deterministic, and bounded by ``MAX_GRID_DIM = 30``. Every induced hypothesis is
fitted solely from ``task.train`` pairs and carries an explicit Good's MDL cost.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .blanket import MAX_GRID_DIM, ArcPair, Grid

# ----- background & object extraction ---------------------------------------


def infer_bg_color(g: Grid) -> int:
    """Infer background colour (preferring 0 if present & frequent, else modal border/global)."""
    h, w = len(g), len(g[0])
    counts = Counter(v for row in g for v in row)
    if not counts:
        return 0
    if 0 in counts:
        # 0 is standard ARC background unless another colour strictly dominates the border & >60% of grid
        top_c, top_n = counts.most_common(1)[0]
        if top_c == 0 or counts[0] >= 0.20 * (h * w):
            return 0
    border: Counter[int] = Counter()
    for c in range(w):
        border[g[0][c]] += 1
        border[g[h - 1][c]] += 1
    for r in range(h):
        border[g[r][0]] += 1
        border[g[r][w - 1]] += 1
    return border.most_common(1)[0][0]


@dataclass(frozen=True)
class ArcObject:
    cells: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]  # (r0, c0, r1, c1)
    color: int  # dominant or mono colour
    palette: frozenset[int]
    area: int
    h: int
    w: int
    hole_count: int
    is_rect: bool
    is_sym_h: bool
    is_sym_v: bool
    touches_border: bool
    shape_key: tuple[tuple[int, ...], ...]
    subgrid: Grid


def _count_object_holes(pts_set: set[tuple[int, int]], r0: int, c0: int, r1: int, c1: int) -> int:
    """Count 4-connected background pockets strictly enclosed inside an object's bbox."""
    hh = r1 - r0 + 1
    ww = c1 - c0 + 1
    if hh < 3 or ww < 3:
        return 0
    seen = [[False] * ww for _ in range(hh)]
    # Mark border background cells as outside
    q: deque[tuple[int, int]] = deque()
    for r in range(hh):
        for c in range(ww):
            if r in (0, hh - 1) or c in (0, ww - 1):
                if (r0 + r, c0 + c) not in pts_set and not seen[r][c]:
                    seen[r][c] = True
                    q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < hh and 0 <= nc < ww and not seen[nr][nc] and (r0 + nr, c0 + nc) not in pts_set:
                seen[nr][nc] = True
                q.append((nr, nc))
    holes = 0
    for r in range(1, hh - 1):
        for c in range(1, ww - 1):
            if not seen[r][c] and (r0 + r, c0 + c) not in pts_set:
                holes += 1
                q2: deque[tuple[int, int]] = deque([(r, c)])
                seen[r][c] = True
                while q2:
                    cr, cc = q2.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < hh and 0 <= nc < ww and not seen[nr][nc] and (r0 + nr, c0 + nc) not in pts_set:
                            seen[nr][nc] = True
                            q2.append((nr, nc))
    return holes


def extract_objects(
    g: Grid,
    *,
    bg: int | None = None,
    connectivity: int = 4,
    multicolor: bool = False,
) -> list[ArcObject]:
    """Extract connected foreground objects with rich colour-invariant descriptors."""
    h, w = len(g), len(g[0])
    bg_c = infer_bg_color(g) if bg is None else int(bg)
    dirs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if connectivity == 4
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )
    seen = [[False] * w for _ in range(h)]
    objs: list[ArcObject] = []
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == bg_c or seen[r][c]:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            seen[r][c] = True
            pts: list[tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                pts.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc]:
                        nv = g[nr][nc]
                        if nv != bg_c and (multicolor or nv == v):
                            seen[nr][nc] = True
                            q.append((nr, nc))
            pts.sort()
            pts_set = set(pts)
            r0 = min(pr for pr, _ in pts)
            r1 = max(pr for pr, _ in pts)
            c0 = min(pc for _, pc in pts)
            c1 = max(pc for _, pc in pts)
            oh, ow = r1 - r0 + 1, c1 - c0 + 1
            sub = tuple(
                tuple(g[rr][cc] if (rr, cc) in pts_set else bg_c for cc in range(c0, c1 + 1))
                for rr in range(r0, r1 + 1)
            )
            shape = tuple(
                tuple(1 if (rr, cc) in pts_set else 0 for cc in range(c0, c1 + 1))
                for rr in range(r0, r1 + 1)
            )
            col_counts = Counter(g[pr][pc] for pr, pc in pts)
            dom_col = col_counts.most_common(1)[0][0]
            holes = _count_object_holes(pts_set, r0, c0, r1, c1)
            objs.append(
                ArcObject(
                    cells=tuple(pts),
                    bbox=(r0, c0, r1, c1),
                    color=dom_col,
                    palette=frozenset(col_counts),
                    area=len(pts),
                    h=oh,
                    w=ow,
                    hole_count=holes,
                    is_rect=(len(pts) == oh * ow),
                    is_sym_h=all(row == tuple(reversed(row)) for row in shape),
                    is_sym_v=(shape == tuple(reversed(shape))),
                    touches_border=(r0 == 0 or c0 == 0 or r1 == h - 1 or c1 == w - 1),
                    shape_key=shape,
                    subgrid=sub,
                )
            )
    objs.sort(key=lambda o: (-o.area, o.bbox))
    return objs


# ----- extended unary grid primitives ---------------------------------------


def op_anti_transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return tuple(tuple(g[h - 1 - r][w - 1 - c] for r in range(h)) for c in range(w))


def op_crop_nonbg(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    h, w = len(g), len(g[0])
    fg = [(r, c) for r in range(h) for c in range(w) if g[r][c] != bg]
    if not fg:
        return g
    r0 = min(r for r, _ in fg)
    r1 = max(r for r, _ in fg)
    c0 = min(c for _, c in fg)
    c1 = max(c for _, c in fg)
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def op_crop_interior_box(g: Grid) -> Grid:
    """Crop the strict interior of the largest hollow rectangular object."""
    objs = extract_objects(g, connectivity=4, multicolor=False)
    for o in objs:
        if o.hole_count >= 1 and o.h >= 3 and o.w >= 3:
            r0, c0, r1, c1 = o.bbox
            return tuple(tuple(g[r][c0 + 1 : c1]) for r in range(r0 + 1, r1))
    return g


def op_mirror_complete_4way(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    buf = [list(r) for r in g]
    for r in range(h):
        mr = h - 1 - r
        for c in range(w):
            mc = w - 1 - c
            vals = [g[r][c], g[r][mc], g[mr][c], g[mr][mc]]
            fg = [v for v in vals if v != bg]
            if fg and buf[r][c] == bg:
                buf[r][c] = fg[0]
    return tuple(tuple(r) for r in buf)


def op_mirror_complete_diag(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    if h != w:
        return g
    bg = infer_bg_color(g)
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            if buf[r][c] == bg and g[c][r] != bg:
                buf[r][c] = g[c][r]
    return tuple(tuple(r) for r in buf)


def op_mirror_complete_antidiag(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    if h != w:
        return g
    bg = infer_bg_color(g)
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            ar, ac = w - 1 - c, h - 1 - r
            if buf[r][c] == bg and g[ar][ac] != bg:
                buf[r][c] = g[ar][ac]
    return tuple(tuple(r) for r in buf)


def op_fill_enclosed_same_color(g: Grid) -> Grid:
    """Fill 4-connected interior background holes with their enclosing wall colour."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    outside = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in range(w):
            if r in (0, h - 1) or c in (0, w - 1):
                if g[r][c] == bg and not outside[r][c]:
                    outside[r][c] = True
                    q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not outside[nr][nc] and g[nr][nc] == bg:
                outside[nr][nc] = True
                q.append((nr, nc))

    buf = [list(r) for r in g]
    visited = [[False] * w for _ in range(h)]
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if g[r][c] != bg or outside[r][c] or visited[r][c]:
                continue
            comp: list[tuple[int, int]] = []
            walls: Counter[int] = Counter()
            q2: deque[tuple[int, int]] = deque([(r, c)])
            visited[r][c] = True
            while q2:
                cr, cc = q2.popleft()
                comp.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if g[nr][nc] == bg and not outside[nr][nc] and not visited[nr][nc]:
                            visited[nr][nc] = True
                            q2.append((nr, nc))
                        elif g[nr][nc] != bg:
                            walls[g[nr][nc]] += 1
            if walls:
                fill_c = walls.most_common(1)[0][0]
                for hr, hc in comp:
                    buf[hr][hc] = fill_c
    return tuple(tuple(r) for r in buf)


def op_connect_aligned_same_color_hv(g: Grid) -> Grid:
    """Connect pairs of same-colour pixels sharing a row or column."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    buf = [list(r) for r in g]
    for r in range(h):
        by_c: dict[int, list[int]] = {}
        for c in range(w):
            v = g[r][c]
            if v != bg:
                by_c.setdefault(v, []).append(c)
        for col, xs in by_c.items():
            if len(xs) >= 2:
                for c in range(xs[0], xs[-1] + 1):
                    if buf[r][c] == bg:
                        buf[r][c] = col
    for c in range(w):
        by_c = {}
        for r in range(h):
            v = g[r][c]
            if v != bg:
                by_c.setdefault(v, []).append(r)
        for col, ys in by_c.items():
            if len(ys) >= 2:
                for r in range(ys[0], ys[-1] + 1):
                    if buf[r][c] == bg:
                        buf[r][c] = col
    return tuple(tuple(r) for r in buf)


def op_denoise_isolated(g: Grid) -> Grid:
    """Remove 1-pixel isolated foreground specks whose 8 neighbours are all background."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    buf = [list(r) for r in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg:
                continue
            has_nb = False
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                        has_nb = True
                        break
                if has_nb:
                    break
            if not has_nb:
                buf[r][c] = bg
    return tuple(tuple(r) for r in buf)


def op_kronecker_self(g: Grid) -> Grid:
    """Fractal self-tiling: replace each non-zero pixel with ``g``, zeros with zero blocks."""
    h, w = len(g), len(g[0])
    if h * h > MAX_GRID_DIM or w * w > MAX_GRID_DIM:
        return g
    bg = infer_bg_color(g)
    out = [[bg] * (w * w) for _ in range(h * h)]
    for br in range(h):
        for bc in range(w):
            if g[br][bc] != bg:
                for r in range(h):
                    for c in range(w):
                        out[br * h + r][bc * w + c] = g[r][c]
    return tuple(tuple(r) for r in out)


def op_tile_mirror_h(g: Grid) -> Grid:
    if len(g[0]) * 2 > MAX_GRID_DIM:
        return g
    return tuple(row + tuple(reversed(row)) for row in g)


def op_tile_mirror_v(g: Grid) -> Grid:
    if len(g) * 2 > MAX_GRID_DIM:
        return g
    return g + tuple(reversed(g))


def op_tile_mirror_2x2(g: Grid) -> Grid:
    if len(g) * 2 > MAX_GRID_DIM or len(g[0]) * 2 > MAX_GRID_DIM:
        return g
    top = tuple(row + tuple(reversed(row)) for row in g)
    return top + tuple(reversed(top))


def op_tile_2x1(g: Grid) -> Grid:
    if len(g) * 2 > MAX_GRID_DIM:
        return g
    return g + g


def op_tile_1x2(g: Grid) -> Grid:
    if len(g[0]) * 2 > MAX_GRID_DIM:
        return g
    return tuple(row + row for row in g)


def op_scale_3x(g: Grid) -> Grid:
    if len(g) * 3 > MAX_GRID_DIM or len(g[0]) * 3 > MAX_GRID_DIM:
        return g
    out: list[tuple[int, ...]] = []
    for row in g:
        s = tuple(v for v in row for _ in range(3))
        out.extend((s, s, s))
    return tuple(out)


def op_keep_largest_object(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=True)
    if not objs:
        return g
    pts = set(objs[0].cells)
    return tuple(
        tuple(g[r][c] if (r, c) in pts else bg for c in range(len(g[0])))
        for r in range(len(g))
    )


def op_keep_smallest_object(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=True)
    if not objs:
        return g
    pts = set(objs[-1].cells)
    return tuple(
        tuple(g[r][c] if (r, c) in pts else bg for c in range(len(g[0])))
        for r in range(len(g))
    )


def op_extract_unique_color_obj(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
    if not objs:
        return g
    cc = Counter(o.color for o in objs)
    uniq = [o for o in objs if cc[o.color] == 1]
    return uniq[0].subgrid if uniq else objs[0].subgrid


def op_extract_unique_shape_obj(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
    if not objs:
        return g
    sc = Counter(o.shape_key for o in objs)
    uniq = [o for o in objs if sc[o.shape_key] == 1]
    return uniq[0].subgrid if uniq else objs[0].subgrid


def op_extract_most_colorful_obj(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=True)
    if not objs:
        return g
    best = max(objs, key=lambda o: (len(o.palette), o.area))
    return best.subgrid


def op_extract_rarest_color_crop(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    counts = Counter(v for row in g for v in row if v != bg)
    if not counts:
        return g
    rarest = min(counts, key=lambda c: (counts[c], c))
    pts = [(r, c) for r in range(len(g)) for c in range(len(g[0])) if g[r][c] == rarest]
    r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
    c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def op_extract_dominant_fg_crop(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    counts = Counter(v for row in g for v in row if v != bg)
    if not counts:
        return g
    dom = counts.most_common(1)[0][0]
    pts = [(r, c) for r in range(len(g)) for c in range(len(g[0])) if g[r][c] == dom]
    r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
    c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def op_keep_unique_shape_objects(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
    if not objs:
        return g
    sc = Counter(o.shape_key for o in objs)
    keep = {pt for o in objs if sc[o.shape_key] == 1 for pt in o.cells}
    return tuple(
        tuple(g[r][c] if (r, c) in keep else bg for c in range(len(g[0])))
        for r in range(len(g))
    )


def op_keep_objects_with_holes(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
    keep = {pt for o in objs if o.hole_count >= 1 for pt in o.cells}
    if not keep:
        return g
    return tuple(
        tuple(g[r][c] if (r, c) in keep else bg for c in range(len(g[0])))
        for r in range(len(g))
    )


def op_remove_border_objects(g: Grid) -> Grid:
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
    keep = {pt for o in objs if not o.touches_border for pt in o.cells}
    return tuple(
        tuple(g[r][c] if (r, c) in keep else bg for c in range(len(g[0])))
        for r in range(len(g))
    )


def op_color_invert_fg_bg(g: Grid) -> Grid:
    """Swap background and unique foreground colour (for 2-colour grids)."""
    counts = Counter(v for row in g for v in row)
    if len(counts) != 2:
        return g
    a, b = list(counts.keys())
    return tuple(tuple(b if v == a else a for v in row) for row in g)


EXTENDED_UNARY_PRIMITIVES: dict[str, tuple[Callable[[Grid], Grid], float]] = {
    "anti_transpose": (op_anti_transpose, 4.5),
    "crop_nonbg": (op_crop_nonbg, 5.0),
    "crop_interior_box": (op_crop_interior_box, 6.5),
    "mirror_complete_4way": (op_mirror_complete_4way, 6.0),
    "mirror_complete_diag": (op_mirror_complete_diag, 6.0),
    "mirror_complete_antidiag": (op_mirror_complete_antidiag, 6.0),
    "fill_enclosed_same_color": (op_fill_enclosed_same_color, 6.5),
    "connect_aligned_hv": (op_connect_aligned_same_color_hv, 6.5),
    "denoise_isolated": (op_denoise_isolated, 6.0),
    "kronecker_self": (op_kronecker_self, 6.5),
    "tile_mirror_h": (op_tile_mirror_h, 5.5),
    "tile_mirror_v": (op_tile_mirror_v, 5.5),
    "tile_mirror_2x2": (op_tile_mirror_2x2, 6.0),
    "tile_2x1": (op_tile_2x1, 5.0),
    "tile_1x2": (op_tile_1x2, 5.0),
    "scale_3x": (op_scale_3x, 5.5),
    "keep_largest_object": (op_keep_largest_object, 6.5),
    "keep_smallest_object": (op_keep_smallest_object, 6.5),
    "extract_unique_color_obj": (op_extract_unique_color_obj, 7.0),
    "extract_unique_shape_obj": (op_extract_unique_shape_obj, 7.0),
    "extract_most_colorful_obj": (op_extract_most_colorful_obj, 7.0),
    "extract_rarest_color_crop": (op_extract_rarest_color_crop, 7.0),
    "extract_dominant_fg_crop": (op_extract_dominant_fg_crop, 7.0),
    "keep_unique_shape_objects": (op_keep_unique_shape_objects, 7.0),
    "keep_objects_with_holes": (op_keep_objects_with_holes, 7.0),
    "remove_border_objects": (op_remove_border_objects, 7.0),
    "color_invert_fg_bg": (op_color_invert_fg_bg, 5.5),
}


# ----- Parameterized General Operators & Inductive Learners -----------------


def _extract_panels(g: Grid, mode: str) -> list[Grid] | None:
    """Split *g* into uniform panels via divider rows/cols or direct halving."""
    h, w = len(g), len(g[0])
    if mode == "sep_h":
        # Find solid mono-colour divider row(s)
        sep_rows = [r for r in range(1, h - 1) if len(set(g[r])) == 1 and g[r][0] != 0]
        if not sep_rows:
            return None
        bounds = [-1, *sep_rows, h]
        panels = [
            tuple(g[r] for r in range(bounds[i] + 1, bounds[i + 1]))
            for i in range(len(bounds) - 1)
            if bounds[i + 1] > bounds[i] + 1
        ]
        if len(panels) >= 2 and len({(len(p), len(p[0])) for p in panels}) == 1:
            return panels
        return None

    if mode == "sep_v":
        sep_cols = [c for c in range(1, w - 1) if len({g[r][c] for r in range(h)}) == 1 and g[0][c] != 0]
        if not sep_cols:
            return None
        bounds = [-1, *sep_cols, w]
        panels = [
            tuple(tuple(g[r][bounds[i] + 1 : bounds[i + 1]]) for r in range(h))
            for i in range(len(bounds) - 1)
            if bounds[i + 1] > bounds[i] + 1
        ]
        if len(panels) >= 2 and len({(len(p), len(p[0])) for p in panels}) == 1:
            return panels
        return None

    if mode == "sep_grid":
        sep_rows = [r for r in range(1, h - 1) if len(set(g[r])) == 1 and g[r][0] != 0]
        sep_cols = [c for c in range(1, w - 1) if len({g[r][c] for r in range(h)}) == 1 and g[0][c] != 0]
        if not sep_rows or not sep_cols:
            return None
        rb = [-1, *sep_rows, h]
        cb = [-1, *sep_cols, w]
        panels = []
        for i in range(len(rb) - 1):
            if rb[i + 1] <= rb[i] + 1:
                continue
            for j in range(len(cb) - 1):
                if cb[j + 1] <= cb[j] + 1:
                    continue
                panels.append(
                    tuple(tuple(g[r][cb[j] + 1 : cb[j + 1]]) for r in range(rb[i] + 1, rb[i + 1]))
                )
        if len(panels) >= 2 and len({(len(p), len(p[0])) for p in panels}) == 1:
            return panels
        return None

    if mode == "half_h" and h % 2 == 0 and h >= 2:
        mid = h // 2
        return [g[:mid], g[mid:]]
    if mode == "half_v" and w % 2 == 0 and w >= 2:
        mid = w // 2
        return [
            tuple(row[:mid] for row in g),
            tuple(row[mid:] for row in g),
        ]
    if mode == "quad_2x2" and h % 2 == 0 and w % 2 == 0 and h >= 2 and w >= 2:
        mh, mw = h // 2, w // 2
        return [
            tuple(row[:mw] for row in g[:mh]),
            tuple(row[mw:] for row in g[:mh]),
            tuple(row[:mw] for row in g[mh:]),
            tuple(row[mw:] for row in g[mh:]),
        ]
    return None


def apply_panel_op(g: Grid, params: dict[str, Any]) -> Grid:
    mode = str(params["split_mode"])
    op = str(params["panel_op"])
    out_col = params.get("out_color")
    bg = int(params.get("bg", 0))
    panels = _extract_panels(g, mode)
    if not panels:
        return g
    ph, pw = len(panels[0]), len(panels[0][0])

    if op.startswith("select_idx_"):
        idx = int(op.split("_")[-1])
        return panels[idx] if 0 <= idx < len(panels) else panels[0]
    if op == "select_unique":
        cnt = Counter(panels)
        uniq = [p for p in panels if cnt[p] == 1]
        return uniq[0] if uniq else panels[0]
    if op == "select_max_fg":
        return max(panels, key=lambda p: sum(1 for row in p for v in row if v != bg))
    if op == "select_min_fg":
        return min(panels, key=lambda p: sum(1 for row in p for v in row if v != bg))
    if op == "select_most_colors":
        return max(panels, key=lambda p: len({v for row in p for v in row if v != bg}))

    out = [[bg] * pw for _ in range(ph)]
    for r in range(ph):
        for c in range(pw):
            vals = [p[r][c] for p in panels]
            fg = [v for v in vals if v != bg]
            if op == "or":
                if fg:
                    out[r][c] = int(out_col) if out_col is not None else fg[0]
            elif op == "and":
                if len(fg) == len(panels):
                    out[r][c] = int(out_col) if out_col is not None else fg[0]
            elif op == "xor":
                if len(fg) == 1:
                    out[r][c] = int(out_col) if out_col is not None else fg[0]
            elif op == "nor":
                if not fg:
                    out[r][c] = int(out_col) if out_col is not None else 1
            elif op == "xnor":
                if len(fg) == 0 or len(fg) == len(panels):
                    out[r][c] = int(out_col) if out_col is not None else (fg[0] if fg else 1)
            elif op == "diff_01":
                if vals[0] != bg and vals[1] == bg:
                    out[r][c] = int(out_col) if out_col is not None else vals[0]
            elif op == "diff_10":
                if len(vals) >= 2 and vals[1] != bg and vals[0] == bg:
                    out[r][c] = int(out_col) if out_col is not None else vals[1]
            elif op == "overlay_first":
                out[r][c] = fg[0] if fg else bg
            elif op == "overlay_last":
                out[r][c] = fg[-1] if fg else bg
            elif op == "majority":
                out[r][c] = Counter(vals).most_common(1)[0][0]
    return tuple(tuple(r) for r in out)


def infer_panel_operation(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    """Induce divider/subgrid panel algebra ops matching all training pairs."""
    if not pairs:
        return []
    # Quick shape guard: output must be strictly smaller than input in at least one dimension
    if not all(
        len(p.output) <= len(p.input)
        and len(p.output[0]) <= len(p.input[0])
        and (len(p.output) < len(p.input) or len(p.output[0]) < len(p.input[0]))
        for p in pairs
    ):
        return []

    found: list[tuple[dict[str, Any], float]] = []
    # Infer candidate single output fg colour (if outputs are monochrome foreground)
    out_fg_colors = {v for p in pairs for row in p.output for v in row if v != 0}
    mono_out = next(iter(out_fg_colors)) if len(out_fg_colors) == 1 else None

    for mode in ("sep_h", "sep_v", "sep_grid", "half_h", "half_v", "quad_2x2"):
        p0 = _extract_panels(pairs[0].input, mode)
        if not p0 or len(p0[0]) != len(pairs[0].output) or len(p0[0][0]) != len(pairs[0].output[0]):
            continue
        ops_to_try: list[tuple[str, int | None]] = [
            ("or", None), ("and", None), ("xor", None), ("diff_01", None), ("diff_10", None),
            ("overlay_first", None), ("overlay_last", None), ("majority", None),
            ("select_unique", None), ("select_max_fg", None), ("select_min_fg", None), ("select_most_colors", None),
        ]
        if mono_out is not None:
            for bop in ("or", "and", "xor", "nor", "xnor", "diff_01", "diff_10"):
                ops_to_try.append((bop, mono_out))
        for idx in range(min(4, len(p0))):
            ops_to_try.append((f"select_idx_{idx}", None))

        for op_name, oc in ops_to_try:
            params = {"split_mode": mode, "panel_op": op_name, "out_color": oc, "bg": 0}
            if all(apply_panel_op(p.input, params) == p.output for p in pairs):
                bits = 7.5 + (1.5 if oc is not None else 0.0)
                found.append((params, bits))
                if len(found) >= 3:
                    return found
    return found


def apply_scale_tile_downsample(g: Grid, params: dict[str, Any]) -> Grid:
    kind = str(params["kind"])
    kh = int(params["kh"])
    kw = int(params["kw"])
    h, w = len(g), len(g[0])
    if kind == "scale":
        if h * kh > MAX_GRID_DIM or w * kw > MAX_GRID_DIM:
            return g
        out: list[tuple[int, ...]] = []
        for row in g:
            s = tuple(v for v in row for _ in range(kw))
            for _ in range(kh):
                out.append(s)
        return tuple(out)
    if kind == "tile":
        if h * kh > MAX_GRID_DIM or w * kw > MAX_GRID_DIM:
            return g
        flip_alt = bool(params.get("flip_alt", False))
        rows: list[tuple[int, ...]] = []
        for br in range(kh):
            src_rows = tuple(reversed(g)) if (flip_alt and br % 2 == 1) else g
            for row in src_rows:
                full: list[int] = []
                for bc in range(kw):
                    full.extend(reversed(row) if (flip_alt and bc % 2 == 1) else row)
                rows.append(tuple(full))
        return tuple(rows)
    if kind == "downsample":
        if h % kh != 0 or w % kw != 0:
            return g
        mode = str(params.get("mode", "first"))
        bg = infer_bg_color(g)
        oh, ow = h // kh, w // kw
        out_rows: list[tuple[int, ...]] = []
        for r in range(oh):
            prow: list[int] = []
            for c in range(ow):
                block = [g[r * kh + dr][c * kw + dc] for dr in range(kh) for dc in range(kw)]
                if mode == "first":
                    prow.append(block[0])
                elif mode == "nonbg":
                    fg = [v for v in block if v != bg]
                    prow.append(fg[0] if fg else bg)
                else:
                    prow.append(Counter(block).most_common(1)[0][0])
            out_rows.append(tuple(prow))
        return tuple(out_rows)
    return g


def infer_scale_tile_downsample(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    found: list[tuple[dict[str, Any], float]] = []
    # 1. Upscale or tile by exact integer ratio (kh, kw)
    ratios_up: set[tuple[int, int]] = set()
    ok_up = True
    for p in pairs:
        hi, wi = len(p.input), len(p.input[0])
        ho, wo = len(p.output), len(p.output[0])
        if ho >= hi and wo >= wi and ho % hi == 0 and wo % wi == 0 and (ho > hi or wo > wi):
            ratios_up.add((ho // hi, wo // wi))
        else:
            ok_up = False
            break
    if ok_up and len(ratios_up) == 1:
        kh, kw = next(iter(ratios_up))
        for params, bits in (
            ({"kind": "scale", "kh": kh, "kw": kw}, 5.5),
            ({"kind": "tile", "kh": kh, "kw": kw, "flip_alt": False}, 6.0),
            ({"kind": "tile", "kh": kh, "kw": kw, "flip_alt": True}, 6.5),
        ):
            if all(apply_scale_tile_downsample(p.input, params) == p.output for p in pairs):
                found.append((params, bits))

    # 2. Downsample by exact integer ratio (kh, kw)
    ratios_dn: set[tuple[int, int]] = set()
    ok_dn = True
    for p in pairs:
        hi, wi = len(p.input), len(p.input[0])
        ho, wo = len(p.output), len(p.output[0])
        if hi >= ho and wi >= wo and hi % ho == 0 and wi % wo == 0 and (hi > ho or wi > wo):
            ratios_dn.add((hi // ho, wi // wo))
        else:
            ok_dn = False
            break
    if ok_dn and len(ratios_dn) == 1:
        kh, kw = next(iter(ratios_dn))
        for mode in ("first", "nonbg", "majority"):
            params = {"kind": "downsample", "kh": kh, "kw": kw, "mode": mode}
            if all(apply_scale_tile_downsample(p.input, params) == p.output for p in pairs):
                found.append((params, 6.0))
                break
    return found


def apply_subgrid_cell_summary(g: Grid, params: dict[str, Any]) -> Grid:
    """Compress an R×C divider-separated grid into an R×C summary grid (1 pixel per cell)."""
    h, w = len(g), len(g[0])
    sep_rows = [r for r in range(1, h - 1) if len(set(g[r])) == 1 and g[r][0] != 0]
    sep_cols = [c for c in range(1, w - 1) if len({g[r][c] for r in range(h)}) == 1 and g[0][c] != 0]
    if not sep_rows and not sep_cols:
        return g
    rb = [-1, *sep_rows, h]
    cb = [-1, *sep_cols, w]
    r_spans = [(rb[i] + 1, rb[i + 1]) for i in range(len(rb) - 1) if rb[i + 1] > rb[i] + 1]
    c_spans = [(cb[j] + 1, cb[j + 1]) for j in range(len(cb) - 1) if cb[j + 1] > cb[j] + 1]
    if not r_spans or not c_spans:
        return g
    mode = str(params.get("mode", "nonbg"))
    fill_c = params.get("fill_color")
    bg = int(params.get("bg", 0))
    out: list[tuple[int, ...]] = []
    for r0, r1 in r_spans:
        row_out: list[int] = []
        for c0, c1 in c_spans:
            vals = [g[r][c] for r in range(r0, r1) for c in range(c0, c1)]
            fg = [v for v in vals if v != bg]
            if mode == "nonbg":
                row_out.append(fg[0] if fg else bg)
            elif mode == "majority_fg":
                row_out.append(Counter(fg).most_common(1)[0][0] if fg else bg)
            elif mode == "has_fg":
                row_out.append(int(fill_c) if (fg and fill_c is not None) else (1 if fg else bg))
            else:
                row_out.append(Counter(vals).most_common(1)[0][0])
        out.append(tuple(row_out))
    return tuple(out)


def infer_subgrid_cell_summary(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    if not all(len(p.output) < len(p.input) or len(p.output[0]) < len(p.input[0]) for p in pairs):
        return []
    out_fg = {v for p in pairs for row in p.output for v in row if v != 0}
    mono = next(iter(out_fg)) if len(out_fg) == 1 else None
    cands: list[dict[str, Any]] = [
        {"mode": "nonbg", "bg": 0},
        {"mode": "majority_fg", "bg": 0},
        {"mode": "majority", "bg": 0},
    ]
    if mono is not None:
        cands.append({"mode": "has_fg", "fill_color": mono, "bg": 0})
    for params in cands:
        if all(apply_subgrid_cell_summary(p.input, params) == p.output for p in pairs):
            return [(params, 7.5)]
    return []


def apply_fill_enclosed_color(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = int(params.get("bg", infer_bg_color(g)))
    fill_color = int(params["fill_color"])
    outside = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()
    for r in range(h):
        for c in range(w):
            if r in (0, h - 1) or c in (0, w - 1):
                if g[r][c] == bg and not outside[r][c]:
                    outside[r][c] = True
                    q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not outside[nr][nc] and g[nr][nc] == bg:
                outside[nr][nc] = True
                q.append((nr, nc))
    return tuple(
        tuple(fill_color if (g[r][c] == bg and not outside[r][c]) else g[r][c] for c in range(w))
        for r in range(h)
    )


def infer_fill_enclosed_color(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    # Find colours added onto bg pixels
    added: set[int] = set()
    for p in pairs:
        bg = infer_bg_color(p.input)
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                if p.input[r][c] == bg and p.output[r][c] != bg:
                    added.add(p.output[r][c])
    if len(added) != 1:
        return []
    fc = next(iter(added))
    params = {"fill_color": fc}
    if all(apply_fill_enclosed_color(p.input, params) == p.output for p in pairs):
        return [(params, 7.0)]
    return []


def apply_object_property_recolor(g: Grid, params: dict[str, Any]) -> Grid:
    prop = str(params["prop"])
    mapping = params["mapping"]
    conn = int(params.get("conn", 4))
    multicolor = bool(params.get("multicolor", False))
    bg = infer_bg_color(g)
    objs = extract_objects(g, bg=bg, connectivity=conn, multicolor=multicolor)
    if not objs:
        return g
    buf = [list(r) for r in g]
    areas = sorted({o.area for o in objs})
    max_a, min_a = areas[-1], areas[0]
    shape_counts = Counter(o.shape_key for o in objs)

    for o in objs:
        key: str
        if prop == "area":
            key = str(o.area)
        elif prop == "size_rank":
            key = "max" if o.area == max_a else ("min" if o.area == min_a else "mid")
        elif prop == "has_hole":
            key = "1" if o.hole_count > 0 else "0"
        elif prop == "is_rect":
            key = "1" if o.is_rect else "0"
        elif prop == "touches_border":
            key = "1" if o.touches_border else "0"
        elif prop == "sym_hv":
            key = f"{int(o.is_sym_h)}{int(o.is_sym_v)}"
        elif prop == "unique_shape":
            key = "1" if shape_counts[o.shape_key] == 1 else "0"
        elif prop == "orientation":
            key = "sq" if o.h == o.w else ("tall" if o.h > o.w else "wide")
        else:
            continue
        if key in mapping:
            col = int(mapping[key])
            for pr, pc in o.cells:
                buf[pr][pc] = col
    return tuple(tuple(r) for r in buf)


def infer_object_property_recolor(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    for conn in (4, 8):
        for prop in ("size_rank", "has_hole", "is_rect", "touches_border", "unique_shape", "orientation", "sym_hv", "area"):
            mapping: dict[str, int] = {}
            consistent = True
            for p in pairs:
                bg = infer_bg_color(p.input)
                objs = extract_objects(p.input, bg=bg, connectivity=conn, multicolor=False)
                if not objs:
                    consistent = False
                    break
                areas = sorted({o.area for o in objs})
                max_a, min_a = areas[-1], areas[0]
                sc = Counter(o.shape_key for o in objs)
                for o in objs:
                    out_cols = {p.output[pr][pc] for pr, pc in o.cells}
                    if len(out_cols) != 1:
                        consistent = False
                        break
                    oc = next(iter(out_cols))
                    if prop == "area":
                        key = str(o.area)
                    elif prop == "size_rank":
                        key = "max" if o.area == max_a else ("min" if o.area == min_a else "mid")
                    elif prop == "has_hole":
                        key = "1" if o.hole_count > 0 else "0"
                    elif prop == "is_rect":
                        key = "1" if o.is_rect else "0"
                    elif prop == "touches_border":
                        key = "1" if o.touches_border else "0"
                    elif prop == "sym_hv":
                        key = f"{int(o.is_sym_h)}{int(o.is_sym_v)}"
                    elif prop == "unique_shape":
                        key = "1" if sc[o.shape_key] == 1 else "0"
                    else:
                        key = "sq" if o.h == o.w else ("tall" if o.h > o.w else "wide")
                    if key in mapping and mapping[key] != oc:
                        consistent = False
                        break
                    mapping[key] = oc
                if not consistent:
                    break
            if consistent and mapping and len(mapping) <= 6:
                params = {"prop": prop, "mapping": mapping, "conn": conn, "multicolor": False}
                if all(apply_object_property_recolor(p.input, params) == p.output for p in pairs):
                    bits = 7.5 + 1.5 * len(mapping)
                    return [(params, bits)]
    return []


def apply_crop_quadrant_or_color(g: Grid, params: dict[str, Any]) -> Grid:
    mode = str(params["mode"])
    h, w = len(g), len(g[0])
    if mode == "top_half":
        return g[: h // 2]
    if mode == "bottom_half":
        return g[h - h // 2 :]
    if mode == "left_half":
        return tuple(row[: w // 2] for row in g)
    if mode == "right_half":
        return tuple(row[w - w // 2 :] for row in g)
    if mode == "crop_color":
        col = int(params["color"])
        pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == col]
        if not pts:
            return g
        r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
        c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
        if params.get("interior", False) and r1 - r0 >= 2 and c1 - c0 >= 2:
            return tuple(tuple(g[r][c0 + 1 : c1]) for r in range(r0 + 1, r1))
        return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))
    return g


def infer_crop_quadrant_or_color(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    if not all(len(p.output) <= len(p.input) and len(p.output[0]) <= len(p.input[0]) for p in pairs):
        return []
    for mode in ("top_half", "bottom_half", "left_half", "right_half"):
        params = {"mode": mode}
        if all(apply_crop_quadrant_or_color(p.input, params) == p.output for p in pairs):
            return [(params, 5.5)]
    # Common colours across all inputs
    common_colors = set.intersection(*[{v for row in p.input for v in row} for p in pairs])
    for col in sorted(common_colors):
        for interior in (False, True):
            params = {"mode": "crop_color", "color": col, "interior": interior}
            if all(apply_crop_quadrant_or_color(p.input, params) == p.output for p in pairs):
                return [(params, 6.5 if not interior else 7.0)]
    return []


def apply_shift_or_gravity_obstacle(g: Grid, params: dict[str, Any]) -> Grid:
    kind = str(params["kind"])
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    if kind == "shift":
        dr, dc = int(params["dr"]), int(params["dc"])
        wrap = bool(params.get("wrap", False))
        out = [[bg] * w for _ in range(h)]
        for r in range(h):
            for c in range(w):
                nr, nc = r + dr, c + dc
                if wrap:
                    out[nr % h][nc % w] = g[r][c]
                elif 0 <= nr < h and 0 <= nc < w:
                    out[nr][nc] = g[r][c]
        return tuple(tuple(r) for r in out)
    if kind == "gravity_obstacle":
        dr, dc = int(params["dr"]), int(params["dc"])
        wall = int(params["wall_color"])
        buf = [list(r) for r in g]
        # Iteratively slide movable pixels one step in (dr, dc) until fixed point
        for _ in range(max(h, w)):
            moved = False
            r_iter = range(h - 1, -1, -1) if dr > 0 else range(h)
            c_iter = range(w - 1, -1, -1) if dc > 0 else range(w)
            for r in r_iter:
                for c in c_iter:
                    v = buf[r][c]
                    if v == bg or v == wall:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and buf[nr][nc] == bg:
                        buf[nr][nc] = v
                        buf[r][c] = bg
                        moved = True
            if not moved:
                break
        return tuple(tuple(r) for r in buf)
    return g


def infer_shift_or_gravity_obstacle(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    # 1. Constant (dr, dc) translation inferred from foreground bounding-box displacement
    disps: set[tuple[int, int]] = set()
    for p in pairs:
        bg = infer_bg_color(p.input)
        in_fg = [(r, c) for r in range(len(p.input)) for c in range(len(p.input[0])) if p.input[r][c] != bg]
        out_fg = [(r, c) for r in range(len(p.output)) for c in range(len(p.output[0])) if p.output[r][c] != bg]
        if not in_fg or not out_fg:
            disps.clear()
            break
        dr = min(r for r, _ in out_fg) - min(r for r, _ in in_fg)
        dc = min(c for _, c in out_fg) - min(c for _, c in in_fg)
        disps.add((dr, dc))
    if len(disps) == 1:
        dr, dc = next(iter(disps))
        if (dr, dc) != (0, 0):
            for wrap in (False, True):
                params = {"kind": "shift", "dr": dr, "dc": dc, "wrap": wrap}
                if all(apply_shift_or_gravity_obstacle(p.input, params) == p.output for p in pairs):
                    return [(params, 6.5)]

    # 2. Gravity with fixed wall colour
    common = set.intersection(*[{v for row in p.input for v in row} for p in pairs])
    for wall in sorted(common):
        if wall == 0:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            params = {"kind": "gravity_obstacle", "dr": dr, "dc": dc, "wall_color": wall}
            if all(apply_shift_or_gravity_obstacle(p.input, params) == p.output for p in pairs):
                return [(params, 7.5)]
    return []


def apply_symmetry_or_periodic_repair(g: Grid, params: dict[str, Any]) -> Grid:
    """Repair an occluded mask colour via symmetry or periodic tiling (full grid or cropped patch)."""
    h, w = len(g), len(g[0])
    mask_color = int(params["mask_color"])
    mode = str(params["mode"])
    crop_patch = bool(params.get("crop_patch", False))
    mask_pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] == mask_color]
    if not mask_pts:
        return g
    buf = [list(r) for r in g]

    if mode in ("sym_h", "sym_v", "sym_rot180", "sym_4way"):
        for r, c in mask_pts:
            cands: list[tuple[int, int]] = []
            if mode in ("sym_h", "sym_4way"):
                cands.append((r, w - 1 - c))
            if mode in ("sym_v", "sym_4way"):
                cands.append((h - 1 - r, c))
            if mode in ("sym_rot180", "sym_4way"):
                cands.append((h - 1 - r, w - 1 - c))
            for cr, cc in cands:
                if g[cr][cc] != mask_color:
                    buf[r][c] = g[cr][cc]
                    break
    elif mode == "periodic":
        # Infer smallest (ph, pw) period consistent with non-masked cells
        best_p: tuple[int, int] | None = None
        for ph in range(1, min(h, 12) + 1):
            ok_h = True
            for r in range(h - ph):
                for c in range(w):
                    a, b = g[r][c], g[r + ph][c]
                    if a != mask_color and b != mask_color and a != b:
                        ok_h = False
                        break
                if not ok_h:
                    break
            if not ok_h:
                continue
            for pw in range(1, min(w, 12) + 1):
                ok_w = True
                for r in range(h):
                    for c in range(w - pw):
                        a, b = g[r][c], g[r][c + pw]
                        if a != mask_color and b != mask_color and a != b:
                            ok_w = False
                            break
                    if not ok_w:
                        break
                if ok_w:
                    best_p = (ph, pw)
                    break
            if best_p is not None:
                break
        if best_p is not None:
            ph, pw = best_p
            # Fill tile lookup from non-masked cells
            tile: dict[tuple[int, int], int] = {}
            for r in range(h):
                for c in range(w):
                    if g[r][c] != mask_color:
                        tile[(r % ph, c % pw)] = g[r][c]
            for r, c in mask_pts:
                v = tile.get((r % ph, c % pw))
                if v is not None:
                    buf[r][c] = v

    if crop_patch:
        r0 = min(r for r, _ in mask_pts)
        r1 = max(r for r, _ in mask_pts)
        c0 = min(c for _, c in mask_pts)
        c1 = max(c for _, c in mask_pts)
        return tuple(tuple(buf[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))
    return tuple(tuple(r) for r in buf)


def infer_symmetry_or_periodic_repair(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    same_shape = all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    )
    smaller = all(
        len(p.output) <= len(p.input) and len(p.output[0]) <= len(p.input[0]) for p in pairs
    )
    if not same_shape and not smaller:
        return []
    common = set.intersection(*[{v for row in p.input for v in row} for p in pairs])
    for mask_c in sorted(common):
        # Quick check: in crop_patch mode, mask_c bbox must match output shape on pair 0
        p0 = pairs[0]
        pts0 = [(r, c) for r in range(len(p0.input)) for c in range(len(p0.input[0])) if p0.input[r][c] == mask_c]
        if not pts0 or len(pts0) > 0.65 * len(p0.input) * len(p0.input[0]):
            continue
        r0, r1 = min(r for r, _ in pts0), max(r for r, _ in pts0)
        c0, c1 = min(c for _, c in pts0), max(c for _, c in pts0)
        modes_to_try = ("sym_h", "sym_v", "sym_rot180", "sym_4way", "periodic")
        if same_shape:
            for mode in modes_to_try:
                params = {"mask_color": mask_c, "mode": mode, "crop_patch": False}
                if all(apply_symmetry_or_periodic_repair(p.input, params) == p.output for p in pairs):
                    return [(params, 7.5)]
        elif (r1 - r0 + 1) == len(p0.output) and (c1 - c0 + 1) == len(p0.output[0]):
            for mode in modes_to_try:
                params = {"mask_color": mask_c, "mode": mode, "crop_patch": True}
                if all(apply_symmetry_or_periodic_repair(p.input, params) == p.output for p in pairs):
                    return [(params, 8.0)]
    return []


def apply_line_or_ray_rule(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    buf = [list(r) for r in g]
    if kind == "connect_hv":
        fill_c = params.get("fill_color")
        for r in range(h):
            by_c: dict[int, list[int]] = {}
            for c in range(w):
                if g[r][c] != bg:
                    by_c.setdefault(g[r][c], []).append(c)
            for col, xs in by_c.items():
                if len(xs) >= 2:
                    fc = int(fill_c) if fill_c is not None else col
                    for c in range(xs[0] + 1, xs[-1]):
                        if buf[r][c] == bg:
                            buf[r][c] = fc
        for c in range(w):
            by_c = {}
            for r in range(h):
                if g[r][c] != bg:
                    by_c.setdefault(g[r][c], []).append(r)
            for col, ys in by_c.items():
                if len(ys) >= 2:
                    fc = int(fill_c) if fill_c is not None else col
                    for r in range(ys[0] + 1, ys[-1]):
                        if buf[r][c] == bg:
                            buf[r][c] = fc
    elif kind == "connect_diag":
        fill_c = params.get("fill_color")
        by_c: dict[int, list[tuple[int, int]]] = {}
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    by_c.setdefault(g[r][c], []).append((r, c))
        for col, pts in by_c.items():
            fc = int(fill_c) if fill_c is not None else col
            for i in range(len(pts)):
                r1, c1 = pts[i]
                for j in range(i + 1, len(pts)):
                    r2, c2 = pts[j]
                    if abs(r2 - r1) == abs(c2 - c1) and abs(r2 - r1) >= 2:
                        sr = 1 if r2 > r1 else -1
                        sc = 1 if c2 > c1 else -1
                        for k in range(1, abs(r2 - r1)):
                            nr, nc = r1 + k * sr, c1 + k * sc
                            if buf[nr][nc] == bg:
                                buf[nr][nc] = fc
    elif kind == "ray":
        src_col = int(params["src_color"])
        dr, dc = int(params["dr"]), int(params["dc"])
        fill_c = int(params.get("fill_color", src_col))
        for r in range(h):
            for c in range(w):
                if g[r][c] == src_col:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < h and 0 <= nc < w and g[nr][nc] == bg:
                        buf[nr][nc] = fill_c
                        nr += dr
                        nc += dc
    elif kind == "outline_8":
        oc = int(params["outline_color"])
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    continue
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w and g[nr][nc] != bg:
                            buf[r][c] = oc
                            break
                    if buf[r][c] != bg:
                        break
    return tuple(tuple(r) for r in buf)


def infer_line_or_ray_rule(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    added: set[int] = set()
    for p in pairs:
        bg = infer_bg_color(p.input)
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                if p.input[r][c] == bg and p.output[r][c] != bg:
                    added.add(p.output[r][c])
    if not added:
        return []
    mono = next(iter(added)) if len(added) == 1 else None
    for kind in ("connect_hv", "connect_diag"):
        for fc in ((None, mono) if mono is not None else (None,)):
            params = {"kind": kind, "fill_color": fc}
            if all(apply_line_or_ray_rule(p.input, params) == p.output for p in pairs):
                return [(params, 7.0)]
    if mono is not None:
        params8 = {"kind": "outline_8", "outline_color": mono}
        if all(apply_line_or_ray_rule(p.input, params8) == p.output for p in pairs):
            return [(params8, 7.0)]
        common = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
        for sc in sorted(common):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                pr = {"kind": "ray", "src_color": sc, "dr": dr, "dc": dc, "fill_color": mono}
                if all(apply_line_or_ray_rule(p.input, pr) == p.output for p in pairs):
                    return [(pr, 7.5)]
    return []


def apply_palette_summary(g: Grid, params: dict[str, Any]) -> Grid:
    kind = str(params["kind"])
    bg = infer_bg_color(g)
    counts = Counter(v for row in g for v in row if v != bg)
    if not counts:
        return ((bg,),)
    if kind == "uniform_dom":
        col = counts.most_common(1)[0][0]
        h, w = int(params["h"]), int(params["w"])
        return tuple(tuple(col for _ in range(w)) for _ in range(h))
    if kind == "uniform_rare":
        col = min(counts, key=lambda c: (counts[c], c))
        h, w = int(params["h"]), int(params["w"])
        return tuple(tuple(col for _ in range(w)) for _ in range(h))
    if kind == "unique_colors_row":
        cols = sorted(counts, key=lambda c: (-counts[c], c)) if params.get("by_freq") else sorted(counts)
        return (tuple(cols),)
    if kind == "unique_colors_col":
        cols = sorted(counts, key=lambda c: (-counts[c], c)) if params.get("by_freq") else sorted(counts)
        return tuple((c,) for c in cols)
    return g


def infer_palette_summary(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    out_shapes = {(len(p.output), len(p.output[0])) for p in pairs}
    if len(out_shapes) == 1:
        oh, ow = next(iter(out_shapes))
        if oh <= 5 and ow <= 5:
            for kind in ("uniform_dom", "uniform_rare"):
                params = {"kind": kind, "h": oh, "w": ow}
                if all(apply_palette_summary(p.input, params) == p.output for p in pairs):
                    return [(params, 6.5)]
    for kind in ("unique_colors_row", "unique_colors_col"):
        for bf in (False, True):
            params = {"kind": kind, "by_freq": bf}
            if all(apply_palette_summary(p.input, params) == p.output for p in pairs):
                return [(params, 6.5)]
    return []


# Registry of parameterized operators & their inductive learners
PARAMETERIZED_OPS: dict[str, Callable[[Grid, dict[str, Any]], Grid]] = {
    "panel_op": apply_panel_op,
    "scale_tile_ds": apply_scale_tile_downsample,
    "subgrid_cell_summary": apply_subgrid_cell_summary,
    "fill_enclosed_color": apply_fill_enclosed_color,
    "object_property_recolor": apply_object_property_recolor,
    "crop_quadrant_or_color": apply_crop_quadrant_or_color,
    "shift_or_gravity": apply_shift_or_gravity_obstacle,
    "symmetry_periodic_repair": apply_symmetry_or_periodic_repair,
    "line_or_ray": apply_line_or_ray_rule,
    "palette_summary": apply_palette_summary,
}

INDUCTIVE_LEARNERS: tuple[tuple[str, Callable[[Sequence[ArcPair]], list[tuple[dict[str, Any], float]]]], ...] = (
    ("panel_op", infer_panel_operation),
    ("scale_tile_ds", infer_scale_tile_downsample),
    ("subgrid_cell_summary", infer_subgrid_cell_summary),
    ("fill_enclosed_color", infer_fill_enclosed_color),
    ("object_property_recolor", infer_object_property_recolor),
    ("crop_quadrant_or_color", infer_crop_quadrant_or_color),
    ("shift_or_gravity", infer_shift_or_gravity_obstacle),
    ("symmetry_periodic_repair", infer_symmetry_or_periodic_repair),
    ("line_or_ray", infer_line_or_ray_rule),
    ("palette_summary", infer_palette_summary),
)


from .dsl_ops_v2 import EXTENDED_UNARY_V2, INDUCTIVE_LEARNERS_V2, PARAMETERIZED_OPS_V2
from .dsl_ops_v3 import INDUCTIVE_LEARNERS_V3, PARAMETERIZED_OPS_V3

EXTENDED_UNARY_PRIMITIVES.update(EXTENDED_UNARY_V2)
PARAMETERIZED_OPS.update(PARAMETERIZED_OPS_V2)
PARAMETERIZED_OPS.update(PARAMETERIZED_OPS_V3)
INDUCTIVE_LEARNERS = INDUCTIVE_LEARNERS + INDUCTIVE_LEARNERS_V2 + INDUCTIVE_LEARNERS_V3


__all__ = [
    "ArcObject",
    "EXTENDED_UNARY_PRIMITIVES",
    "INDUCTIVE_LEARNERS",
    "PARAMETERIZED_OPS",
    "extract_objects",
    "infer_bg_color",
]
