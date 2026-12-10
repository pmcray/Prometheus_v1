"""Phase 4 Iteration 2 general relational, rigid-body, CA, divider & Kronecker ARC DSL extensions.

Strictly general, pure, deterministic, bounded by ``MAX_GRID_DIM = 30``, and
fitted solely from ``task.train`` pairs with explicit Good's MDL bit costs.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

from .blanket import MAX_GRID_DIM, ArcPair, Grid
from .dsl_ops import extract_objects, infer_bg_color

# ----- 1. Rigid-body object sliding, docking & in-place transforms ----------


def apply_rigid_object_move(g: Grid, params: dict[str, Any]) -> Grid:
    """Slide or dock connected objects as intact rigid bodies."""
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    conn = int(params.get("conn", 4))
    multicolor = bool(params.get("multicolor", False))

    if kind == "slide_rigid":
        dr, dc = int(params["dr"]), int(params["dc"])
        wall = params.get("wall_color")
        objs = extract_objects(g, bg=bg, connectivity=conn, multicolor=multicolor)
        # Sort objects front-to-back along movement direction so leading objects stop first
        if dr > 0:
            objs.sort(key=lambda o: -o.bbox[2])
        elif dr < 0:
            objs.sort(key=lambda o: o.bbox[0])
        elif dc > 0:
            objs.sort(key=lambda o: -o.bbox[3])
        elif dc < 0:
            objs.sort(key=lambda o: o.bbox[1])

        buf = [[bg] * w for _ in range(h)]
        # Place stationary wall pixels first
        if wall is not None:
            for r in range(h):
                for c in range(w):
                    if g[r][c] == int(wall):
                        buf[r][c] = int(wall)
        for o in objs:
            if wall is not None and o.color == int(wall):
                for r, c in o.cells:
                    buf[r][c] = g[r][c]
                continue
            pts = list(o.cells)
            # Slide entire rigid body step by step until blocked
            step = 0
            while True:
                nxt = [(r + (step + 1) * dr, c + (step + 1) * dc) for r, c in pts]
                if all(0 <= nr < h and 0 <= nc < w and buf[nr][nc] == bg for nr, nc in nxt):
                    step += 1
                else:
                    break
            for r, c in pts:
                buf[r + step * dr][c + step * dc] = g[r][c]
        return tuple(tuple(r) for r in buf)

    if kind == "reflect_across_line":
        line_c = int(params["line_color"])
        # Detect horizontal or vertical axis line of line_color
        h_rows = [r for r in range(h) if sum(1 for c in range(w) if g[r][c] == line_c) >= max(2, w // 2)]
        v_cols = [c for c in range(w) if sum(1 for r in range(h) if g[r][c] == line_c) >= max(2, h // 2)]
        buf = [list(r) for r in g]
        if h_rows:
            axis_r = h_rows[0]
            axis_r2 = h_rows[-1]
            for r in range(h):
                for c in range(w):
                    if g[r][c] != bg and g[r][c] != line_c:
                        mr = axis_r + axis_r2 - r
                        if 0 <= mr < h and buf[mr][c] == bg:
                            buf[mr][c] = g[r][c]
        elif v_cols:
            axis_c = v_cols[0]
            axis_c2 = v_cols[-1]
            for r in range(h):
                for c in range(w):
                    if g[r][c] != bg and g[r][c] != line_c:
                        mc = axis_c + axis_c2 - c
                        if 0 <= mc < w and buf[r][mc] == bg:
                            buf[r][mc] = g[r][c]
        return tuple(tuple(r) for r in buf)

    return g


def infer_rigid_object_move(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs or not all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    ):
        return []
    # Check rigid-body sliding in 4 cardinal directions (with or without stationary wall)
    common = set.intersection(*[{v for row in p.input for v in row} for p in pairs])
    walls: list[int | None] = [None, *[c for c in sorted(common) if c != 0][:4]]
    for wall in walls:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for mc in (False, True):
                params = {"kind": "slide_rigid", "dr": dr, "dc": dc, "wall_color": wall, "conn": 4, "multicolor": mc}
                if all(apply_rigid_object_move(p.input, params) == p.output for p in pairs):
                    return [(params, 7.0 if wall is None else 8.0)]
    for lc in sorted(common):
        if lc == 0:
            continue
        params = {"kind": "reflect_across_line", "line_color": lc}
        if all(apply_rigid_object_move(p.input, params) == p.output for p in pairs):
            return [(params, 7.5)]
    return []


# ----- 2. Stripe / Row-Col Propagation, BBox Filling & Marker-Pair Rects ----


def apply_stripe_or_box_rule(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    buf = [list(r) for r in g]

    if kind == "fill_row_with_color":
        src = params.get("src_color")
        for r in range(h):
            fg = [v for v in g[r] if v != bg and (src is None or v == int(src))]
            if fg:
                col = int(params.get("fill_color", fg[0]))
                for c in range(w):
                    if buf[r][c] == bg:
                        buf[r][c] = col
    elif kind == "fill_col_with_color":
        src = params.get("src_color")
        for c in range(w):
            fg = [g[r][c] for r in range(h) if g[r][c] != bg and (src is None or g[r][c] == int(src))]
            if fg:
                col = int(params.get("fill_color", fg[0]))
                for r in range(h):
                    if buf[r][c] == bg:
                        buf[r][c] = col
    elif kind == "fill_cross_with_color":
        src = params.get("src_color")
        pts = [(r, c, g[r][c]) for r in range(h) for c in range(w) if g[r][c] != bg and (src is None or g[r][c] == int(src))]
        for r, c, v in pts:
            col = int(params.get("fill_color", v))
            for cc in range(w):
                if buf[r][cc] == bg:
                    buf[r][cc] = col
            for rr in range(h):
                if buf[rr][c] == bg:
                    buf[rr][c] = col
    elif kind == "fill_color_bbox":
        mode = str(params.get("bbox_mode", "fill"))
        fill_c = params.get("fill_color")
        by_c: dict[int, list[tuple[int, int]]] = {}
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    by_c.setdefault(g[r][c], []).append((r, c))
        for col, pts in by_c.items():
            if len(pts) < 2:
                continue
            r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
            c0, c1 = min(c for _, c in pts), max(c for _, c in pts)
            fc = int(fill_c) if fill_c is not None else col
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    on_edge = r in (r0, r1) or c in (c0, c1)
                    if mode == "fill" and buf[r][c] == bg:
                        buf[r][c] = fc
                    elif mode == "outline" and on_edge and buf[r][c] == bg:
                        buf[r][c] = fc
                    elif mode == "interior" and not on_edge and buf[r][c] == bg:
                        buf[r][c] = fc
    elif kind == "fill_obj_bboxes":
        mode = str(params.get("bbox_mode", "fill"))
        fill_c = params.get("fill_color")
        objs = extract_objects(g, bg=bg, connectivity=4, multicolor=False)
        for o in objs:
            r0, c0, r1, c1 = o.bbox
            fc = int(fill_c) if fill_c is not None else o.color
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if mode == "fill" and buf[r][c] == bg:
                        buf[r][c] = fc
                    elif mode == "outline" and (r in (r0, r1) or c in (c0, c1)) and buf[r][c] == bg:
                        buf[r][c] = fc
    elif kind == "fill_between_any_hv":
        fill_c = int(params["fill_color"])
        for r in range(h):
            xs = [c for c in range(w) if g[r][c] != bg]
            if len(xs) >= 2:
                for c in range(xs[0] + 1, xs[-1]):
                    if buf[r][c] == bg:
                        buf[r][c] = fill_c
        for c in range(w):
            ys = [r for r in range(h) if g[r][c] != bg]
            if len(ys) >= 2:
                for r in range(ys[0] + 1, ys[-1]):
                    if buf[r][c] == bg:
                        buf[r][c] = fill_c
    return tuple(tuple(r) for r in buf)


def infer_stripe_or_box_rule(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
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
    common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])

    for kind in ("fill_row_with_color", "fill_col_with_color", "fill_cross_with_color"):
        cands: list[dict[str, Any]] = [{"kind": kind}]
        if mono is not None:
            cands.append({"kind": kind, "fill_color": mono})
        for sc in sorted(common_fg)[:4]:
            cands.append({"kind": kind, "src_color": sc})
            if mono is not None:
                cands.append({"kind": kind, "src_color": sc, "fill_color": mono})
        for params in cands:
            if all(apply_stripe_or_box_rule(p.input, params) == p.output for p in pairs):
                return [(params, 7.0)]

    for kind in ("fill_color_bbox", "fill_obj_bboxes"):
        for bmode in ("fill", "outline", "interior"):
            if kind == "fill_obj_bboxes" and bmode == "interior":
                continue
            for fc in ((None, mono) if mono is not None else (None,)):
                params = {"kind": kind, "bbox_mode": bmode, "fill_color": fc}
                if all(apply_stripe_or_box_rule(p.input, params) == p.output for p in pairs):
                    return [(params, 7.0)]

    if mono is not None:
        params = {"kind": "fill_between_any_hv", "fill_color": mono}
        if all(apply_stripe_or_box_rule(p.input, params) == p.output for p in pairs):
            return [(params, 7.0)]
    return []


# ----- 3. Local 3x3 Cellular Automaton / Morphological Pattern Rewrite ------


def apply_local_ca_rule(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    steps = int(params.get("steps", 1))
    cur = [list(r) for r in g]

    for _ in range(steps):
        nxt = [list(r) for r in cur]
        changed = False
        if kind == "bg_if_nb_ge":
            k = int(params["k"])
            conn = int(params.get("conn", 4))
            fc = params.get("fill_color")
            dirs = ((-1, 0), (1, 0), (0, -1), (0, 1)) if conn == 4 else (
                (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)
            )
            for r in range(h):
                for c in range(w):
                    if cur[r][c] != bg:
                        continue
                    nbs = [
                        cur[r + dr][c + dc]
                        for dr, dc in dirs
                        if 0 <= r + dr < h and 0 <= c + dc < w and cur[r + dr][c + dc] != bg
                    ]
                    if len(nbs) >= k:
                        nxt[r][c] = int(fc) if fc is not None else Counter(nbs).most_common(1)[0][0]
                        changed = True
        elif kind == "fg_recolor_by_nb4":
            mapping = params["mapping"]
            for r in range(h):
                for c in range(w):
                    if cur[r][c] == bg:
                        continue
                    cnt = sum(
                        1
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < h and 0 <= c + dc < w and cur[r + dr][c + dc] != bg
                    )
                    key = str(cnt)
                    if key in mapping:
                        nxt[r][c] = int(mapping[key])
                        changed = True
        elif kind == "stamp_3x3_on_color":
            src_c = int(params["src_color"])
            kernel = params["kernel"]  # list of (dr, dc, color)
            for r in range(h):
                for c in range(w):
                    if cur[r][c] == src_c:
                        for dr, dc, col in kernel:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w:
                                nxt[nr][nc] = int(col)
                                changed = True
        cur = nxt
        if not changed:
            break
    return tuple(tuple(r) for r in cur)


def infer_local_ca_rule(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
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
    mono = next(iter(added)) if len(added) == 1 else None

    # 1. Background gap-fill by neighbour threshold (1-step or iterated)
    if added:
        for conn in (4, 8):
            k_vals = (2, 3, 4) if conn == 4 else (3, 4, 5, 6)
            for k in k_vals:
                for steps in (1, 4):
                    for fc in ((None, mono) if mono is not None else (None,)):
                        params = {"kind": "bg_if_nb_ge", "k": k, "conn": conn, "steps": steps, "fill_color": fc}
                        if all(apply_local_ca_rule(p.input, params) == p.output for p in pairs):
                            return [(params, 7.5)]

    # 2. Foreground pixel recolouring by 4-neighbour count (endpoints, corners, interior)
    mapping: dict[str, int] = {}
    ok_nb = True
    for p in pairs:
        h, w = len(p.input), len(p.input[0])
        bg = infer_bg_color(p.input)
        for r in range(h):
            for c in range(w):
                if p.input[r][c] == bg:
                    if p.output[r][c] != bg:
                        ok_nb = False
                        break
                    continue
                cnt = sum(
                    1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < h and 0 <= c + dc < w and p.input[r + dr][c + dc] != bg
                )
                key = str(cnt)
                ov = p.output[r][c]
                if key in mapping and mapping[key] != ov:
                    ok_nb = False
                    break
                mapping[key] = ov
            if not ok_nb:
                break
        if not ok_nb:
            break
    if ok_nb and mapping:
        params = {"kind": "fg_recolor_by_nb4", "mapping": mapping, "steps": 1}
        if all(apply_local_ca_rule(p.input, params) == p.output for p in pairs):
            return [(params, 7.5 + len(mapping))]

    # 3. 3x3 fixed kernel stamp around every pixel of an isolated marker colour
    # Anti-overfitting locality guard: grid must be >= 4x4 and marker must appear >= 2 times
    # across training pairs so a 3x3 kernel genuinely generalizes rather than memorizing a tiny grid.
    if all(len(p.input) >= 4 and len(p.input[0]) >= 4 for p in pairs):
        common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
        for sc in sorted(common_fg):
            offset_col: dict[tuple[int, int], int] = {}
            ok_k = True
            occurrences = 0
            for p in pairs:
                h, w = len(p.input), len(p.input[0])
                bg = infer_bg_color(p.input)
                for r in range(h):
                    for c in range(w):
                        if p.input[r][c] != sc:
                            continue
                        occurrences += 1
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < h and 0 <= nc < w:
                                    ov = p.output[nr][nc]
                                    if ov != bg or (dr == 0 and dc == 0):
                                        if (dr, dc) in offset_col and offset_col[(dr, dc)] != ov:
                                            ok_k = False
                                            break
                                        offset_col[(dr, dc)] = ov
                            if not ok_k:
                                break
                        if not ok_k:
                            break
                    if not ok_k:
                        break
                if not ok_k:
                    break
            if ok_k and occurrences >= 2 and len(offset_col) >= 2:
                kernel = [[dr, dc, col] for (dr, dc), col in sorted(offset_col.items())]
                params = {"kind": "stamp_3x3_on_color", "src_color": sc, "kernel": kernel, "steps": 1}
                if all(apply_local_ca_rule(p.input, params) == p.output for p in pairs):
                    return [(params, 8.0 + 0.5 * len(kernel))]
    return []


# ----- 4. Generalized Kronecker & Divider-In-Place Completion ---------------


def apply_general_kronecker(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    if h * h > MAX_GRID_DIM or w * w > MAX_GRID_DIM:
        return g
    bg = infer_bg_color(g)
    mode = str(params["mode"])
    out = [[bg] * (w * w) for _ in range(h * h)]
    for br in range(h):
        for bc in range(w):
            bv = g[br][bc]
            if mode == "recolor_self":
                if bv != bg:
                    for r in range(h):
                        for c in range(w):
                            if g[r][c] != bg:
                                out[br * h + r][bc * w + c] = bv
            elif mode == "invert_self":
                if bv == bg:
                    for r in range(h):
                        for c in range(w):
                            out[br * h + r][bc * w + c] = g[r][c]
            elif mode == "fg_and_bg":
                c_fg = int(params.get("fg_color", 1))
                for r in range(h):
                    for c in range(w):
                        if bv != bg:
                            out[br * h + r][bc * w + c] = g[r][c]
                        else:
                            out[br * h + r][bc * w + c] = c_fg if g[r][c] == bg else bg
    return tuple(tuple(r) for r in out)


def infer_general_kronecker(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    if not all(
        len(p.output) == len(p.input) * len(p.input) and len(p.output[0]) == len(p.input[0]) * len(p.input[0])
        for p in pairs
    ):
        return []
    for mode in ("recolor_self", "invert_self"):
        params = {"mode": mode}
        if all(apply_general_kronecker(p.input, params) == p.output for p in pairs):
            return [(params, 7.0)]
    return []


# ----- 5. Relational Object Recolor by Adjacent Dot / Subgrid Cell Fill -----


def apply_relational_object_op(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])
    buf = [list(r) for r in g]

    if kind == "recolor_obj_from_marker_dot":
        base_c = int(params["base_color"])
        conn = int(params.get("conn", 4))
        remove_dot = bool(params.get("remove_dot", False))
        objs = extract_objects(g, bg=bg, connectivity=conn, multicolor=False)
        for o in objs:
            if o.color != base_c or o.area < 2:
                continue
            pts_set = set(o.cells)
            # Search 8-neighbours of object for a single-pixel indicator dot of another colour
            marker_c: int | None = None
            marker_pos: tuple[int, int] | None = None
            for r, c in o.cells:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in pts_set:
                            nv = g[nr][nc]
                            if nv != bg and nv != base_c:
                                marker_c = nv
                                marker_pos = (nr, nc)
                                break
                    if marker_c is not None:
                        break
                if marker_c is not None:
                    break
            if marker_c is not None:
                for r, c in o.cells:
                    buf[r][c] = marker_c
                if remove_dot and marker_pos is not None:
                    buf[marker_pos[0]][marker_pos[1]] = bg

    elif kind == "divider_cell_fill_from_marker":
        # Grid divided by uniform divider lines: fill each non-empty cell uniformly with its marker colour
        sep_c = int(params["sep_color"])
        sep_rows = [r for r in range(h) if all(g[r][c] == sep_c for c in range(w))]
        sep_cols = [c for c in range(w) if all(g[r][c] == sep_c for r in range(h))]
        rb = [-1, *sep_rows, h]
        cb = [-1, *sep_cols, w]
        fill_override = params.get("fill_color")
        for i in range(len(rb) - 1):
            r0, r1 = rb[i] + 1, rb[i + 1]
            if r1 <= r0:
                continue
            for j in range(len(cb) - 1):
                c0, c1 = cb[j] + 1, cb[j + 1]
                if c1 <= c0:
                    continue
                fg = [g[r][c] for r in range(r0, r1) for c in range(c0, c1) if g[r][c] != bg and g[r][c] != sep_c]
                if fg:
                    col = int(fill_override) if fill_override is not None else Counter(fg).most_common(1)[0][0]
                    for r in range(r0, r1):
                        for c in range(c0, c1):
                            buf[r][c] = col

    elif kind == "zero_sep_panel_op":
        # Panels separated by an all-bg (0) divider row or column!
        axis = str(params["axis"])
        op = str(params["op"])
        out_col = params.get("out_color")
        if axis == "h":
            sep_rows = [r for r in range(1, h - 1) if all(g[r][c] == bg for c in range(w))]
            bounds = [-1, *sep_rows, h]
            panels = [
                tuple(g[r] for r in range(bounds[i] + 1, bounds[i + 1]))
                for i in range(len(bounds) - 1)
                if bounds[i + 1] > bounds[i] + 1
            ]
        else:
            sep_cols = [c for c in range(1, w - 1) if all(g[r][c] == bg for r in range(h))]
            bounds = [-1, *sep_cols, w]
            panels = [
                tuple(tuple(g[r][bounds[i] + 1 : bounds[i + 1]]) for r in range(h))
                for i in range(len(bounds) - 1)
                if bounds[i + 1] > bounds[i] + 1
            ]
        if len(panels) >= 2 and len({(len(p), len(p[0])) for p in panels}) == 1:
            ph, pw = len(panels[0]), len(panels[0][0])
            out_g = [[bg] * pw for _ in range(ph)]
            for r in range(ph):
                for c in range(pw):
                    vals = [p[r][c] for p in panels]
                    fg = [v for v in vals if v != bg]
                    if op == "or" and fg:
                        out_g[r][c] = int(out_col) if out_col is not None else fg[0]
                    elif op == "and" and len(fg) == len(panels):
                        out_g[r][c] = int(out_col) if out_col is not None else fg[0]
                    elif op == "xor" and len(fg) == 1:
                        out_g[r][c] = int(out_col) if out_col is not None else fg[0]
                    elif op == "overlay_first":
                        out_g[r][c] = fg[0] if fg else bg
                    elif op == "overlay_last":
                        out_g[r][c] = fg[-1] if fg else bg
            return tuple(tuple(r) for r in out_g)
        return g

    return tuple(tuple(r) for r in buf)


def infer_relational_object_op(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    same_shape = all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    )
    if same_shape:
        common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
        # 1. Recolour object from adjacent/embedded single-pixel indicator dot
        for bc in sorted(common_fg):
            for rem in (False, True):
                params = {"kind": "recolor_obj_from_marker_dot", "base_color": bc, "conn": 4, "remove_dot": rem}
                if all(apply_relational_object_op(p.input, params) == p.output for p in pairs):
                    return [(params, 7.5)]
        # 2. Divider-grid cell fill from marker
        for sc in sorted(common_fg):
            p0 = pairs[0].input
            has_sep = any(all(p0[r][c] == sc for c in range(len(p0[0]))) for r in range(len(p0))) or any(
                all(p0[r][c] == sc for r in range(len(p0))) for c in range(len(p0[0]))
            )
            if not has_sep:
                continue
            params = {"kind": "divider_cell_fill_from_marker", "sep_color": sc}
            if all(apply_relational_object_op(p.input, params) == p.output for p in pairs):
                return [(params, 7.5)]
    else:
        # 3. Zero/background-separated panel algebra
        if all(len(p.output) < len(p.input) or len(p.output[0]) < len(p.input[0]) for p in pairs):
            out_fg = {v for p in pairs for row in p.output for v in row if v != 0}
            mono = next(iter(out_fg)) if len(out_fg) == 1 else None
            for axis in ("h", "v"):
                for op in ("or", "and", "xor", "overlay_first", "overlay_last"):
                    for oc in ((None, mono) if mono is not None and op in ("or", "and", "xor") else (None,)):
                        params = {"kind": "zero_sep_panel_op", "axis": axis, "op": op, "out_color": oc}
                        if all(apply_relational_object_op(p.input, params) == p.output for p in pairs):
                            return [(params, 7.5)]
    return []


# ----- 6. Compression, Diagonal Periodicity & Template-to-Marker Stamping ---


def op_compress_empty_rows_cols(g: Grid) -> Grid:
    """Remove rows and columns consisting solely of background pixels."""
    bg = infer_bg_color(g)
    rows = [r for r in g if any(v != bg for v in r)]
    if not rows:
        return g
    keep_cols = [c for c in range(len(rows[0])) if any(row[c] != bg for row in rows)]
    if not keep_cols:
        return g
    return tuple(tuple(row[c] for c in keep_cols) for row in rows)


def op_dedup_rows_cols(g: Grid) -> Grid:
    """Collapse consecutive identical rows and consecutive identical columns."""
    out_r: list[tuple[int, ...]] = []
    for row in g:
        if not out_r or row != out_r[-1]:
            out_r.append(row)
    w = len(out_r[0])
    keep_c: list[int] = []
    prev_col: tuple[int, ...] | None = None
    for c in range(w):
        col = tuple(row[c] for row in out_r)
        if col != prev_col:
            keep_c.append(c)
            prev_col = col
    return tuple(tuple(row[c] for c in keep_c) for row in out_r)


def apply_diagonal_or_template_op(g: Grid, params: dict[str, Any]) -> Grid:
    h, w = len(g), len(g[0])
    bg = infer_bg_color(g)
    kind = str(params["kind"])

    if kind in ("diag_plus_periodic", "diag_minus_periodic"):
        # Complete grid using diagonal invariance (r+c) % p or (r-c) % p inferred from non-bg cells
        p = int(params["period"])
        sign = 1 if kind == "diag_plus_periodic" else -1
        lut: dict[int, int] = {}
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    lut[(r + sign * c) % p] = g[r][c]
        return tuple(
            tuple(lut.get((r + sign * c) % p, g[r][c]) for c in range(w))
            for r in range(h)
        )

    if kind == "template_stamp_at_markers":
        # Largest multi-pixel object is the template; stamp it centered at every 1-pixel marker
        recolor_to_marker = bool(params.get("recolor_to_marker", True))
        keep_template = bool(params.get("keep_template", True))
        objs = extract_objects(g, bg=bg, connectivity=8, multicolor=True)
        if len(objs) < 2:
            return g
        tmpl = objs[0]
        if tmpl.area < 2:
            return g
        r0, c0, r1, c1 = tmpl.bbox
        cr = (r0 + r1) // 2
        cc = (c0 + c1) // 2
        rel_pts = [(r - cr, c - cc, g[r][c]) for r, c in tmpl.cells]
        buf = [[bg] * w for _ in range(h)]
        if keep_template:
            for r, c in tmpl.cells:
                buf[r][c] = g[r][c]
        for o in objs[1:]:
            if o.area != 1:
                for r, c in o.cells:
                    buf[r][c] = g[r][c]
                continue
            mr, mc = o.cells[0]
            mcol = g[mr][mc]
            for dr, dc, tcol in rel_pts:
                nr, nc = mr + dr, mc + dc
                if 0 <= nr < h and 0 <= nc < w:
                    buf[nr][nc] = mcol if recolor_to_marker else tcol
        return tuple(tuple(r) for r in buf)

    if kind == "remove_color_and_crop":
        rem_c = int(params["remove_color"])
        cleaned = tuple(tuple(bg if v == rem_c else v for v in row) for row in g)
        fg = [(r, c) for r in range(h) for c in range(w) if cleaned[r][c] != bg]
        if not fg:
            return cleaned
        r0, r1 = min(r for r, _ in fg), max(r for r, _ in fg)
        c0, c1 = min(c for _, c in fg), max(c for _, c in fg)
        return tuple(tuple(cleaned[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))

    return g


def infer_diagonal_or_template_op(pairs: Sequence[ArcPair]) -> list[tuple[dict[str, Any], float]]:
    if not pairs:
        return []
    same_shape = all(
        len(p.input) == len(p.output) and len(p.input[0]) == len(p.output[0]) for p in pairs
    )
    if same_shape:
        # 1. Diagonal periodic pattern completion (periods 2..8)
        for kind in ("diag_plus_periodic", "diag_minus_periodic"):
            for period in range(2, 9):
                params = {"kind": kind, "period": period}
                if all(apply_diagonal_or_template_op(p.input, params) == p.output for p in pairs):
                    return [(params, 7.0)]
        # 2. Template stamping at isolated 1-pixel markers
        for recolor in (True, False):
            for keep_t in (True, False):
                params = {
                    "kind": "template_stamp_at_markers",
                    "recolor_to_marker": recolor,
                    "keep_template": keep_t,
                }
                if all(apply_diagonal_or_template_op(p.input, params) == p.output for p in pairs):
                    return [(params, 8.0)]
    elif all(len(p.output) <= len(p.input) and len(p.output[0]) <= len(p.input[0]) for p in pairs):
        common_fg = set.intersection(*[{v for row in p.input for v in row if v != 0} for p in pairs])
        for rc in sorted(common_fg):
            params = {"kind": "remove_color_and_crop", "remove_color": rc}
            if all(apply_diagonal_or_template_op(p.input, params) == p.output for p in pairs):
                return [(params, 7.0)]
    return []


EXTENDED_UNARY_V2: dict[str, tuple[Callable[[Grid], Grid], float]] = {
    "compress_empty_rows_cols": (op_compress_empty_rows_cols, 5.5),
    "dedup_rows_cols": (op_dedup_rows_cols, 5.5),
}

PARAMETERIZED_OPS_V2: dict[str, Callable[[Grid, dict[str, Any]], Grid]] = {
    "rigid_object_move": apply_rigid_object_move,
    "stripe_or_box": apply_stripe_or_box_rule,
    "local_ca": apply_local_ca_rule,
    "general_kronecker": apply_general_kronecker,
    "relational_object_op": apply_relational_object_op,
    "diag_or_template": apply_diagonal_or_template_op,
}

INDUCTIVE_LEARNERS_V2: tuple[tuple[str, Callable[[Sequence[ArcPair]], list[tuple[dict[str, Any], float]]]], ...] = (
    ("rigid_object_move", infer_rigid_object_move),
    ("stripe_or_box", infer_stripe_or_box_rule),
    ("local_ca", infer_local_ca_rule),
    ("general_kronecker", infer_general_kronecker),
    ("relational_object_op", infer_relational_object_op),
    ("diag_or_template", infer_diagonal_or_template_op),
)

__all__ = ["EXTENDED_UNARY_V2", "INDUCTIVE_LEARNERS_V2", "PARAMETERIZED_OPS_V2"]
