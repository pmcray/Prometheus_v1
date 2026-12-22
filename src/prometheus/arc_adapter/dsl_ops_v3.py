"""Principled Phase 5 / v0.12 general geometric, symmetry, docking & summary ARC DSL extensions.

All operators and inductive learners are strictly general, pure, deterministic,
bounded by ``MAX_GRID_DIM = 30``, and fitted solely from ``task.train`` pairs with
explicit Good's MDL bit costs. Zero task-specific hardcoding.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

from .blanket import MAX_GRID_DIM, ArcPair, Grid
from .dsl_ops import extract_objects, infer_bg_color

# ----- 1. Object-local & foreground-bbox symmetry completion ----------------


def _bbox_of_fg(g: Grid, bg: int) -> tuple[int, int, int, int] | None:
    h, w = len(g), len(g[0])
    pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] != bg]
    if not pts:
        return None
    return (
        min(r for r, _ in pts),
        min(c for _, c in pts),
        max(r for r, _ in pts),
        max(c for _, c in pts),
    )


def apply_bbox_symmetry_op(g: Grid, params: dict[str, Any]) -> Grid:
    """Complete symmetry inside the foreground bounding box or per-object bbox."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    fill_override = params.get("fill_color")
    buf = [list(r) for r in g]

    def _complete_box(r0: int, c0: int, r1: int, c1: int, mode: str) -> None:
        bh, bw = r1 - r0 + 1, c1 - c0 + 1
        for r in range(r0, r1 + 1):
            mr = r0 + r1 - r
            for c in range(c0, c1 + 1):
                mc = c0 + c1 - c
                if buf[r][c] != bg:
                    continue
                cands: list[int] = []
                if mode in ("h", "hv", "rot4"):
                    if g[r][mc] != bg:
                        cands.append(g[r][mc])
                if mode in ("v", "hv", "rot4"):
                    if g[mr][c] != bg:
                        cands.append(g[mr][c])
                if mode in ("hv", "rot180", "rot4"):
                    if g[mr][mc] != bg:
                        cands.append(g[mr][mc])
                if mode == "rot4" and bh == bw:
                    dr, dc = r - r0, c - c0
                    r90, c90 = r0 + dc, c1 - dr
                    r270, c270 = r1 - dc, c0 + dr
                    if g[r90][c90] != bg:
                        cands.append(g[r90][c90])
                    if g[r270][c270] != bg:
                        cands.append(g[r270][c270])
                if cands:
                    buf[r][c] = int(fill_override) if fill_override is not None else cands[0]

    if kind.startswith("fg_bbox_"):
        mode = kind.removeprefix("fg_bbox_")
        bb = _bbox_of_fg(g, bg)
        if bb is not None:
            _complete_box(*bb, mode)
    elif kind.startswith("per_obj_"):
        mode = kind.removeprefix("per_obj_")
        conn = int(params.get("conn", 4))
        objs = extract_objects(g, bg=bg, connectivity=conn, multicolor=True)
        for o in objs:
            if o.area >= 2:
                _complete_box(*o.bbox, mode)
    elif kind == "tile_periodic_2d":
        pr, pc = int(params["pr"]), int(params["pc"])
        lut: dict[tuple[int, int], int] = {}
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    lut[(r % pr, c % pc)] = g[r][c]
        for r in range(h):
            for c in range(w):
                if buf[r][c] == bg and (r % pr, c % pc) in lut:
                    buf[r][c] = lut[(r % pr, c % pc)]

    return tuple(tuple(r) for r in buf)


def infer_bbox_symmetry_op(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    added: set[int] = set()
    removed = False
    for p in pairs:
        bg = infer_bg_color(p.input)
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                iv, ov = p.input[r][c], p.output[r][c]
                if iv == bg and ov != bg:
                    added.add(ov)
                elif iv != bg and ov != iv:
                    removed = True
    if not added or removed:
        return []
    mono = next(iter(added)) if len(added) == 1 else None
    fc_opts: tuple[int | None, ...] = (None, mono) if mono is not None else (None,)

    # 1. Foreground-bbox symmetry (fast O(H*W), no object extraction needed)
    for mode in ("h", "v", "hv", "rot180", "rot4"):
        for fc in fc_opts:
            params: dict[str, Any] = {"kind": f"fg_bbox_{mode}", "fill_color": fc}
            if all(apply_bbox_symmetry_op(p.input, params) == p.output for p in pairs):
                return [(params, 7.0 if fc is None else 7.5)]

    # 2. Per-object bbox symmetry (skip noisy grids with >25 objects)
    p0_objs = extract_objects(pairs[0].input, bg=infer_bg_color(pairs[0].input), connectivity=4, multicolor=True)
    if 1 <= len(p0_objs) <= 25:
        for mode in ("h", "v", "hv", "rot180", "rot4"):
            for fc in fc_opts:
                params = {"kind": f"per_obj_{mode}", "fill_color": fc}
                if all(apply_bbox_symmetry_op(p.input, params) == p.output for p in pairs):
                    return [(params, 7.0 if fc is None else 7.5)]

    # 3. Sparse-to-full 2D periodic tiling completion (only when output is nearly full)
    p0_bg = infer_bg_color(pairs[0].input)
    p0_out_fg = sum(1 for row in pairs[0].output for v in row if v != p0_bg)
    if p0_out_fg >= 0.5 * len(pairs[0].output) * len(pairs[0].output[0]):
        for pr in range(2, 7):
            for pc in range(2, 7):
                if pr > len(pairs[0].input) or pc > len(pairs[0].input[0]):
                    continue
                params = {"kind": "tile_periodic_2d", "pr": pr, "pc": pc}
                if all(apply_bbox_symmetry_op(p.input, params) == p.output for p in pairs):
                    return [(params, 7.5)]
    return []


# ----- 2. Spatial Attraction, Docking, Row-Col Intersections & Divider Fill -


def apply_spatial_relation_op(g: Grid, params: dict[str, Any]) -> Grid:
    """General object attraction/docking, marker intersections, and divider cell ops."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    buf = [list(r) for r in g]

    if kind == "row_col_marker_intersect":
        # Border/isolated markers on a row and a col project to their intersection cell
        fill_c = params.get("fill_color")
        keep_markers = bool(params.get("keep_markers", True))
        marker_c = params.get("marker_color")
        row_marks: dict[int, int] = {}
        col_marks: dict[int, int] = {}
        # Detect markers on edges (row 0 / h-1 -> col markers; col 0 / w-1 -> row markers)
        for c in range(w):
            for rr in (0, h - 1):
                v = g[rr][c]
                if v != bg and (marker_c is None or v == int(marker_c)):
                    col_marks[c] = v
        for r in range(h):
            for cc in (0, w - 1):
                v = g[r][cc]
                if v != bg and (marker_c is None or v == int(marker_c)):
                    row_marks[r] = v
        if not keep_markers:
            buf = [[bg] * w for _ in range(h)]
        for r, rv in row_marks.items():
            for c, cv in col_marks.items():
                if r in (0, h - 1) or c in (0, w - 1):
                    continue
                buf[r][c] = int(fill_c) if fill_c is not None else (rv if rv == cv else rv)
        return tuple(tuple(r) for r in buf)

    if kind == "magnet_to_stripe":
        # Full-row or full-col uniform stripes attract matching-color isolated pixels/objects
        keep_unmatched = bool(params.get("keep_unmatched", False))
        h_stripes = {g[r][0]: r for r in range(h) if g[r][0] != bg and all(g[r][c] == g[r][0] for c in range(w))}
        v_stripes = {g[0][c]: c for c in range(w) if g[0][c] != bg and all(g[r][c] == g[0][c] for r in range(h))}
        out = [[bg] * w for _ in range(h)]
        for col, r in h_stripes.items():
            for c in range(w):
                out[r][c] = col
        for col, c in v_stripes.items():
            for r in range(h):
                out[r][c] = col
        for r in range(h):
            for c in range(w):
                v = g[r][c]
                if v == bg:
                    continue
                if v in h_stripes and r == h_stripes[v]:
                    continue
                if v in v_stripes and c == v_stripes[v]:
                    continue
                if v in h_stripes:
                    sr = h_stripes[v]
                    nr = sr - 1 if r < sr else sr + 1
                    if 0 <= nr < h and out[nr][c] == bg:
                        out[nr][c] = v
                elif v in v_stripes:
                    sc = v_stripes[v]
                    nc = sc - 1 if c < sc else sc + 1
                    if 0 <= nc < w and out[r][nc] == bg:
                        out[r][nc] = v
                elif keep_unmatched:
                    out[r][c] = v
        return tuple(tuple(r) for r in out)

    if kind == "recolor_to_nearest_line":
        # Two (or more) full-row or full-col reference lines; recolor each non-line pixel/object
        # to the colour of the nearest reference line.
        h_lines = [(r, g[r][0]) for r in range(h) if g[r][0] != bg and all(g[r][c] == g[r][0] for c in range(w))]
        v_lines = [(c, g[0][c]) for c in range(w) if g[0][c] != bg and all(g[r][c] == g[0][c] for r in range(h))]
        if len(h_lines) >= 2:
            line_rows = {r for r, _ in h_lines}
            objs = extract_objects(g, bg=bg, connectivity=8, multicolor=False)
            for o in objs:
                if all(r in line_rows for r, _ in o.cells):
                    continue
                cr = sum(r for r, _ in o.cells) / len(o.cells)
                best_col = min(h_lines, key=lambda lr: abs(lr[0] - cr))[1]
                for r, c in o.cells:
                    buf[r][c] = best_col
            return tuple(tuple(r) for r in buf)
        if len(v_lines) >= 2:
            line_cols = {c for c, _ in v_lines}
            objs = extract_objects(g, bg=bg, connectivity=8, multicolor=False)
            for o in objs:
                if all(c in line_cols for _, c in o.cells):
                    continue
                cc = sum(c for _, c in o.cells) / len(o.cells)
                best_col = min(v_lines, key=lambda lc: abs(lc[0] - cc))[1]
                for r, c in o.cells:
                    buf[r][c] = best_col
            return tuple(tuple(r) for r in buf)
        return g

    if kind == "dock_object_to_anchor":
        # Rigidly translate movable object (color != anchor) along row/col until 4-adjacent to anchor
        anchor_c = int(params["anchor_color"])
        objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
        anchor_cells = {(r, c) for r in range(h) for c in range(w) if g[r][c] == anchor_c}
        if not anchor_cells:
            return g
        ar0 = min(r for r, _ in anchor_cells)
        ar1 = max(r for r, _ in anchor_cells)
        ac0 = min(c for _, c in anchor_cells)
        ac1 = max(c for _, c in anchor_cells)
        out = [[bg] * w for _ in range(h)]
        for r, c in anchor_cells:
            out[r][c] = anchor_c
        for o in objs:
            if o.color == anchor_c:
                continue
            r0, c0, r1, c1 = o.bbox
            dr, dc = 0, 0
            # Check vertical alignment (overlapping columns)
            if not (c1 < ac0 or c0 > ac1):
                dr = 1 if r1 < ar0 else (-1 if r0 > ar1 else 0)
            # Check horizontal alignment (overlapping rows)
            elif not (r1 < ar0 or r0 > ar1):
                dc = 1 if c1 < ac0 else (-1 if c0 > ac1 else 0)
            step = 0
            if (dr, dc) != (0, 0):
                while True:
                    nxt = [(r + (step + 1) * dr, c + (step + 1) * dc) for r, c in o.cells]
                    if all(0 <= nr < h and 0 <= nc < w and out[nr][nc] == bg for nr, nc in nxt):
                        step += 1
                    else:
                        break
            for r, c in o.cells:
                out[r + step * dr][c + step * dc] = g[r][c]
        return tuple(tuple(r) for r in out)

    if kind == "divider_connect_cells":
        # In a uniform-divider grid, fill cells strictly between two same-color cells in the same super-row/col
        sep_c = int(params["sep_color"])
        sep_rows = [r for r in range(h) if all(g[r][c] == sep_c for c in range(w))]
        sep_cols = [c for c in range(w) if all(g[r][c] == sep_c for r in range(h))]
        rb = [-1, *sep_rows, h]
        cb = [-1, *sep_cols, w]
        r_spans = [(rb[i] + 1, rb[i + 1]) for i in range(len(rb) - 1) if rb[i + 1] > rb[i] + 1]
        c_spans = [(cb[j] + 1, cb[j + 1]) for j in range(len(cb) - 1) if cb[j + 1] > cb[j] + 1]
        if len(r_spans) < 2 and len(c_spans) < 2:
            return g
        nr, nc = len(r_spans), len(c_spans)
        cell_col: list[list[int]] = [[bg] * nc for _ in range(nr)]
        for i, (r0, r1) in enumerate(r_spans):
            for j, (c0, c1) in enumerate(c_spans):
                fg = [g[r][c] for r in range(r0, r1) for c in range(c0, c1) if g[r][c] != bg and g[r][c] != sep_c]
                if fg:
                    cell_col[i][j] = Counter(fg).most_common(1)[0][0]
        # Connect along super-rows
        for i in range(nr):
            by_c: dict[int, list[int]] = {}
            for j in range(nc):
                if cell_col[i][j] != bg:
                    by_c.setdefault(cell_col[i][j], []).append(j)
            for col, js in by_c.items():
                if len(js) >= 2:
                    r0, r1 = r_spans[i]
                    for j in range(js[0], js[-1] + 1):
                        c0, c1 = c_spans[j]
                        for r in range(r0, r1):
                            for c in range(c0, c1):
                                if buf[r][c] == bg:
                                    buf[r][c] = col
        # Connect along super-cols
        for j in range(nc):
            by_c = {}
            for i in range(nr):
                if cell_col[i][j] != bg:
                    by_c.setdefault(cell_col[i][j], []).append(i)
            for col, is_ in by_c.items():
                if len(is_) >= 2:
                    c0, c1 = c_spans[j]
                    for i in range(is_[0], is_[-1] + 1):
                        r0, r1 = r_spans[i]
                        for r in range(r0, r1):
                            for c in range(c0, c1):
                                if buf[r][c] == bg:
                                    buf[r][c] = col
        return tuple(tuple(r) for r in buf)

    if kind == "diag_cross_from_color":
        # Shoot 45-degree diagonal rays in all 4 directions from every pixel of src_color
        src_c = int(params["src_color"])
        fill_c = int(params.get("fill_color", src_c))
        stop_at_fg = bool(params.get("stop_at_fg", False))
        for r in range(h):
            for c in range(w):
                if g[r][c] != src_c:
                    continue
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < h and 0 <= nc < w:
                        if g[nr][nc] != bg:
                            if stop_at_fg:
                                break
                        else:
                            buf[nr][nc] = fill_c
                        nr += dr
                        nc += dc
        return tuple(tuple(r) for r in buf)

    return tuple(tuple(r) for r in buf)


def infer_spatial_relation_op(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    p0 = pairs[0].input
    h0, w0 = len(p0), len(p0[0])
    bg0 = infer_bg_color(p0)

    # 1. Stripe magnet & nearest-line recolor (only if pair 0 actually has a uniform stripe!)
    has_stripe = any(
        p0[r][0] != bg0 and all(p0[r][c] == p0[r][0] for c in range(w0)) for r in range(h0)
    ) or any(
        p0[0][c] != bg0 and all(p0[r][c] == p0[0][c] for r in range(h0)) for c in range(w0)
    )
    if has_stripe:
        for ku in (False, True):
            params: dict[str, Any] = {"kind": "magnet_to_stripe", "keep_unmatched": ku}
            if all(apply_spatial_relation_op(p.input, params) == p.output for p in pairs):
                return [(params, 7.5)]
        params_nl = {"kind": "recolor_to_nearest_line"}
        if all(apply_spatial_relation_op(p.input, params_nl) == p.output for p in pairs):
            return [(params_nl, 7.5)]

        # Divider super-row / super-col cell connection
        common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
        for sc in sorted(common_fg):
            if any(all(p0[r][c] == sc for c in range(w0)) for r in range(h0)) or any(
                all(p0[r][c] == sc for r in range(h0)) for c in range(w0)
            ):
                params_dc = {"kind": "divider_connect_cells", "sep_color": sc}
                if all(apply_spatial_relation_op(p.input, params_dc) == p.output for p in pairs):
                    return [(params_dc, 7.5)]

    # 2. Row-col border marker intersection
    added: set[int] = set()
    for p in pairs:
        bg = infer_bg_color(p.input)
        for r in range(len(p.input)):
            for c in range(len(p.input[0])):
                if p.input[r][c] == bg and p.output[r][c] != bg:
                    added.add(p.output[r][c])
    mono_add = next(iter(added)) if len(added) == 1 else None
    if added:
        for km in (True, False):
            for fc in ((None, mono_add) if mono_add is not None else (None,)):
                params_ix = {"kind": "row_col_marker_intersect", "fill_color": fc, "keep_markers": km}
                if all(apply_spatial_relation_op(p.input, params_ix) == p.output for p in pairs):
                    return [(params_ix, 7.5)]

    # 3. Rigid docking to an anchor color (only if same foreground color set preserved)
    common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
    if len(common_fg) >= 2:
        for ac in sorted(common_fg)[:4]:
            params_dk = {"kind": "dock_object_to_anchor", "anchor_color": ac}
            if all(apply_spatial_relation_op(p.input, params_dk) == p.output for p in pairs):
                return [(params_dk, 7.5)]

    # 4. 4-way diagonal rays from marker color
    if added and common_fg:
        for sc in sorted(common_fg)[:4]:
            for fc in ((sc, mono_add) if (mono_add is not None and mono_add != sc) else (sc,)):
                for stop in (False, True):
                    params_dr = {
                        "kind": "diag_cross_from_color",
                        "src_color": sc,
                        "fill_color": fc,
                        "stop_at_fg": stop,
                    }
                    if all(apply_spatial_relation_op(p.input, params_dr) == p.output for p in pairs):
                        return [(params_dr, 7.5)]
    return []


# ----- 3. General Extraction, Period Tile & Mirror Concatenation ------------


def apply_extract_or_concat_op(g: Grid, params: dict[str, Any]) -> Grid:
    """Extract minimal periodic tile, corner-marked subgrid, or mirror-concatenated output."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])

    if kind == "extract_min_period_tile":
        pr, pc = int(params["pr"]), int(params["pc"])
        if pr <= h and pc <= w:
            return tuple(tuple(g[r][:pc]) for r in range(pr))
        return g

    if kind == "extract_object_by_prop":
        prop = str(params["prop"])
        conn = int(params.get("conn", 4))
        mc = bool(params.get("multicolor", False))
        objs = extract_objects(g, bg=bg, connectivity=conn, multicolor=mc)
        if not objs:
            return g
        if prop == "most_holes":
            chosen = max(objs, key=lambda o: (o.hole_count, o.area))
        elif prop == "most_symmetric":
            chosen = max(objs, key=lambda o: (int(o.is_sym_h) + int(o.is_sym_v), o.area))
        elif prop == "asymmetric":
            asym = [o for o in objs if not (o.is_sym_h and o.is_sym_v)]
            chosen = asym[0] if asym else objs[0]
        elif prop == "unique_color":
            cc = Counter(o.color for o in objs)
            uniq = [o for o in objs if cc[o.color] == 1]
            chosen = uniq[0] if uniq else objs[0]
        elif prop == "not_border":
            inner = [o for o in objs if not o.touches_border]
            chosen = inner[0] if inner else objs[0]
        else:
            chosen = objs[0]
        r0, c0, r1, c1 = chosen.bbox
        if params.get("raw_bbox", True):
            return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))
        return chosen.subgrid

    if kind == "concat_transform":
        axis = str(params["axis"])
        xform = str(params["xform"])
        if xform == "flip_h":
            g2 = tuple(tuple(reversed(row)) for row in g)
        elif xform == "flip_v":
            g2 = tuple(reversed(g))
        elif xform == "rot180":
            g2 = tuple(tuple(reversed(row)) for row in reversed(g))
        elif xform == "identity":
            g2 = g
        else:
            return g
        if axis == "h" and w * 2 <= MAX_GRID_DIM:
            return tuple(r1 + r2 for r1, r2 in zip(g, g2, strict=False))
        if axis == "v" and h * 2 <= MAX_GRID_DIM:
            return g + g2
        return g

    if kind == "color_count_bars":
        # Compact sorted colour-count bar chart (1 row per colour, width = count or max_count)
        orient = str(params.get("orient", "h"))
        by_freq = bool(params.get("by_freq", True))
        counts = Counter(v for row in g for v in row if v != bg)
        if not counts:
            return ((bg,),)
        cols = sorted(counts, key=lambda c: (-counts[c], c)) if by_freq else sorted(counts)
        max_n = max(counts.values())
        if max_n > MAX_GRID_DIM or len(cols) > MAX_GRID_DIM:
            return g
        if orient == "h":
            return tuple(tuple(c if i < counts[c] else bg for i in range(max_n)) for c in cols)
        return tuple(tuple(c if r < counts[c] else bg for c in cols) for r in range(max_n))

    return g


def infer_extract_or_concat_op(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    all_shrunk = all(
        len(p.output) <= len(p.input)
        and len(p.output[0]) <= len(p.input[0])
        and (len(p.output) < len(p.input) or len(p.output[0]) < len(p.input[0]))
        for p in pairs
    )
    if all_shrunk:
        # 1. Fixed-shape minimal periodic tile extraction
        out_shapes = {(len(p.output), len(p.output[0])) for p in pairs}
        if len(out_shapes) == 1:
            pr, pc = next(iter(out_shapes))
            if pr <= 10 and pc <= 10:
                params = {"kind": "extract_min_period_tile", "pr": pr, "pc": pc}
                # Only accept if input is actually periodic with period (pr, pc)
                is_per = all(
                    all(
                        p.input[r][c] == p.input[r % pr][c % pc]
                        for r in range(len(p.input))
                        for c in range(len(p.input[0]))
                    )
                    for p in pairs
                )
                if is_per and all(apply_extract_or_concat_op(p.input, params) == p.output for p in pairs):
                    return [(params, 6.5)]

        # 2. Extract distinguished object by invariant property (extract objects ONCE per (conn, mc)!)
        oh0, ow0 = len(pairs[0].output), len(pairs[0].output[0])
        for conn in (4, 8):
            for mc in (False, True):
                bg0 = infer_bg_color(pairs[0].input)
                objs0 = extract_objects(pairs[0].input, bg=bg0, connectivity=conn, multicolor=mc)
                if not objs0 or len(objs0) > 40:
                    continue
                # Quick shape filter on pair 0: at least one object must match output bbox shape!
                if not any(o.h == oh0 and o.w == ow0 for o in objs0):
                    continue
                for prop in ("most_holes", "most_symmetric", "asymmetric", "unique_color", "not_border"):
                    for rb in (True, False):
                        params = {
                            "kind": "extract_object_by_prop",
                            "prop": prop,
                            "conn": conn,
                            "multicolor": mc,
                            "raw_bbox": rb,
                        }
                        if all(apply_extract_or_concat_op(p.input, params) == p.output for p in pairs):
                            return [(params, 7.0)]

    # 3. Horizontal/vertical self-concatenation with D4 mirror/rot
    if all(
        (len(p.output) == len(p.input) and len(p.output[0]) == 2 * len(p.input[0]))
        or (len(p.output) == 2 * len(p.input) and len(p.output[0]) == len(p.input[0]))
        for p in pairs
    ):
        for axis in ("h", "v"):
            for xf in ("flip_h", "flip_v", "rot180", "identity"):
                params = {"kind": "concat_transform", "axis": axis, "xform": xf}
                if all(apply_extract_or_concat_op(p.input, params) == p.output for p in pairs):
                    return [(params, 6.0)]

    # 4. Sorted colour-count bar chart
    for orient in ("h", "v"):
        for bf in (True, False):
            params = {"kind": "color_count_bars", "orient": orient, "by_freq": bf}
            if all(apply_extract_or_concat_op(p.input, params) == p.output for p in pairs):
                return [(params, 7.0)]
    return []


PARAMETERIZED_OPS_V3: dict[str, Callable[[Grid, dict[str, Any]], Grid]] = {
    "bbox_symmetry_op": apply_bbox_symmetry_op,
    "spatial_relation_op": apply_spatial_relation_op,
    "extract_or_concat_op": apply_extract_or_concat_op,
}

INDUCTIVE_LEARNERS_V3: tuple[
    tuple[str, Callable[[Sequence[ArcPair]], list[tuple[dict[str, Any], float]]]], ...
] = (
    ("bbox_symmetry_op", infer_bbox_symmetry_op),
    ("spatial_relation_op", infer_spatial_relation_op),
    ("extract_or_concat_op", infer_extract_or_concat_op),
)

__all__ = ["INDUCTIVE_LEARNERS_V3", "PARAMETERIZED_OPS_V3"]
