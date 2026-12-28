"""Pure-numpy morphological thinning, chain tracing, and geometric primitive fitting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
)


def _build_zhang_suen_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute 256-entry lookup tables for Zhang-Suen thinning sub-iterations.

    Neighbor bit order (clockwise from North):
      bit 0: P2 (N)
      bit 1: P3 (NE)
      bit 2: P4 (E)
      bit 3: P5 (SE)
      bit 4: P6 (S)
      bit 5: P7 (SW)
      bit 6: P8 (W)
      bit 7: P9 (NW)
    """
    lut1 = np.zeros(256, dtype=np.uint8)
    lut2 = np.zeros(256, dtype=np.uint8)
    for mask in range(256):
        p = [(mask >> i) & 1 for i in range(8)]
        p2, p4, p6, p8 = p[::2]
        b_val = sum(p)
        if b_val < 2 or b_val > 6:
            continue
        seq = p + [p2]
        a_val = sum(1 for i in range(8) if seq[i] == 0 and seq[i + 1] == 1)
        if a_val != 1:
            continue
        if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
            lut1[mask] = 1
        if (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0):
            lut2[mask] = 1
    return lut1, lut2


_ZS_LUT1, _ZS_LUT2 = _build_zhang_suen_luts()

# 8-connected neighbor offsets: (dy, dx), 4-connected first for clean traversal.
_NEIGHBORS_4: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
_NEIGHBORS_DIAG: tuple[tuple[int, int], ...] = ((-1, 1), (1, 1), (1, -1), (-1, -1))
_NEIGHBORS_8: tuple[tuple[int, int], ...] = _NEIGHBORS_4 + _NEIGHBORS_DIAG


def skeletonize_zhang_suen(binary_mask: np.ndarray, max_iters: int = 60) -> np.ndarray:
    """Thin only foreground pixels, with simultaneous deletions in each substep."""
    mask = np.asarray(binary_mask, dtype=bool)
    if mask.ndim != 2:
        return np.zeros_like(mask)

    stride = mask.shape[1] + 2
    offsets = (-stride, 1 - stride, 1, 1 + stride, stride, stride - 1, -1, -stride - 1)
    padded = np.pad(mask, 1)
    flat = padded.ravel()
    active = np.flatnonzero(flat)
    if not active.size:
        return np.zeros_like(mask)

    # Cache the clockwise neighbor bits. Deleting p only clears bit i at p-offset[i].
    # Within one offset all destinations are distinct, even for adjacent deletions.
    codes = np.zeros(flat.size, dtype=np.uint8)
    for bit, offset in enumerate(offsets):
        codes[active] |= flat[active + offset].astype(np.uint8) << bit

    def remove(selected: np.ndarray) -> None:
        nonlocal active
        deleted = active[selected]
        if not deleted.size:
            return
        active = active[~selected]
        flat[deleted] = False
        for bit, offset in enumerate(offsets):
            codes[deleted - offset] &= 255 ^ (1 << bit)

    for _ in range(max_iters):
        before = active.size
        for lut in (_ZS_LUT1, _ZS_LUT2):
            remove(lut[codes[active]].astype(bool))
        if active.size == before:
            break

    # Ordered L-corner templates. Each sees the live bits left by the previous
    # template. Require the two adjacent arms and exclude the opposite quadrant.
    for _ in range(2):
        before = active.size
        for bit in (0, 2, 4, 6):
            arms = (1 << bit) | (1 << ((bit + 2) % 8))
            opposite = sum(1 << ((bit + k) % 8) for k in (4, 5, 6))
            remove((codes[active] & (arms | opposite)) == arms)
        if active.size == before:
            break

    return flat.reshape(padded.shape)[1:-1, 1:-1]


def _compute_degree_map(skel: np.ndarray) -> np.ndarray:
    """Compute 8-neighbor degree map for foreground pixels in a skeleton."""
    h, w = skel.shape
    pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = skel
    deg = (
        pad[:-2, 1:-1]
        + pad[:-2, 2:]
        + pad[1:-1, 2:]
        + pad[2:, 2:]
        + pad[2:, 1:-1]
        + pad[2:, :-2]
        + pad[1:-1, :-2]
        + pad[:-2, :-2]
    )
    deg[~skel] = 0
    return deg


def _build_skeleton_adjacency(
    skel: np.ndarray,
) -> tuple[dict[int, list[int]], int]:
    """Build planarized 8-neighbor adjacency list skipping diagonal L-clique shortcuts."""
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    adj: dict[int, list[int]] = {}
    if ys.size == 0:
        return adj, w

    fg_set = set((ys.astype(np.int64) * w + xs.astype(np.int64)).tolist())
    for y_i, x_i in zip(ys.tolist(), xs.tolist()):
        u = y_i * w + x_i
        nbs: list[int] = []
        # Always include 4-neighbors
        has_n = ((y_i - 1) * w + x_i) in fg_set if y_i > 0 else False
        has_e = (y_i * w + (x_i + 1)) in fg_set if x_i + 1 < w else False
        has_s = ((y_i + 1) * w + x_i) in fg_set if y_i + 1 < h else False
        has_w = (y_i * w + (x_i - 1)) in fg_set if x_i > 0 else False

        if has_n:
            nbs.append((y_i - 1) * w + x_i)
        if has_e:
            nbs.append(y_i * w + (x_i + 1))
        if has_s:
            nbs.append((y_i + 1) * w + x_i)
        if has_w:
            nbs.append(y_i * w + (x_i - 1))

        # Include diagonal neighbors only when neither bridging 4-neighbor is present.
        if y_i > 0 and x_i + 1 < w and not (has_n or has_e):
            v = (y_i - 1) * w + (x_i + 1)
            if v in fg_set:
                nbs.append(v)
        if y_i + 1 < h and x_i + 1 < w and not (has_s or has_e):
            v = (y_i + 1) * w + (x_i + 1)
            if v in fg_set:
                nbs.append(v)
        if y_i + 1 < h and x_i > 0 and not (has_s or has_w):
            v = (y_i + 1) * w + (x_i - 1)
            if v in fg_set:
                nbs.append(v)
        if y_i > 0 and x_i > 0 and not (has_n or has_w):
            v = (y_i - 1) * w + (x_i - 1)
            if v in fg_set:
                nbs.append(v)

        adj[u] = nbs
    return adj, w


def _trace_chains(skel: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Trace open chains (endpoint/junction bounded) and closed loops from a 1px skeleton.

    Returns a list of `(points_xy, is_closed)` where `points_xy` is an `(N, 2)` float64
    array of `(x, y)` coordinates.
    """
    adj, w = _build_skeleton_adjacency(skel)
    if not adj:
        return []

    deg = {u: len(nbs) for u, nbs in adj.items()}
    endpoints = [u for u, d in deg.items() if d == 1]
    junctions = [u for u, d in deg.items() if d >= 3]
    junction_set = set(junctions)

    visited_edges: set[tuple[int, int]] = set()
    chains: list[tuple[np.ndarray, bool]] = []

    def _edge_key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def _to_xy(node_ids: list[int]) -> np.ndarray:
        arr = np.empty((len(node_ids), 2), dtype=np.float64)
        for idx, nid in enumerate(node_ids):
            arr[idx, 0] = float(nid % w)
            arr[idx, 1] = float(nid // w)
        return arr

    # A junction pixel has one half-edge for every adjacent skeleton pixel.
    # Pair only genuinely straight-through half-edges.  This keeps a diagonal
    # line continuous across a crossing while leaving the third arm of a T
    # junction as an independent chain.
    continuation: dict[tuple[int, int], int] = {}

    def _halfedge_tangent(junction: int, neighbour: int) -> np.ndarray:
        jy, jx = divmod(junction, w)
        prev, curr = junction, neighbour
        points = [(float(jx), float(jy)), (float(curr % w), float(curr // w))]
        for _ in range(4):
            if deg.get(curr, 0) != 2:
                break
            cands = adj[curr]
            nxt = cands[0] if cands[1] == prev else cands[1]
            points.append((float(nxt % w), float(nxt // w)))
            prev, curr = curr, nxt
        vec = np.asarray(points[-1], dtype=np.float64) - points[0]
        norm = float(np.hypot(vec[0], vec[1]))
        if norm < 1e-6:
            vec = np.asarray(points[1], dtype=np.float64) - points[0]
            norm = float(np.hypot(vec[0], vec[1]))
        return vec / max(norm, 1e-6)

    def _pair_halfedges(junction: int) -> None:
        neighbours = adj[junction]
        if len(neighbours) < 3:
            return
        tangents = [_halfedge_tangent(junction, nb) for nb in neighbours]
        options: list[tuple[float, int, int]] = []
        for i in range(len(neighbours)):
            for k in range(i + 1, len(neighbours)):
                # Outward vectors are opposite on a straight continuation.
                turn = math.degrees(math.acos(float(np.clip(-np.dot(tangents[i], tangents[k]), -1.0, 1.0))))
                if turn <= 15.0:
                    options.append((turn, i, k))
        if not options:
            return

        # Maximise the number of straight pairs, then minimise total turn.
        by_first: dict[int, list[tuple[float, int, int]]] = {}
        for option in options:
            by_first.setdefault(option[1], []).append(option)
        best: list[tuple[float, int, int]] = []

        def search(start: int, used: set[int], selected: list[tuple[float, int, int]]) -> None:
            nonlocal best
            while start < len(neighbours) and start in used:
                start += 1
            if start >= len(neighbours):
                score = (len(selected), -sum(item[0] for item in selected))
                best_score = (len(best), -sum(item[0] for item in best))
                if score > best_score:
                    best = selected.copy()
                return
            search(start + 1, used, selected)
            for turn, i, k in by_first.get(start, ()):
                if i in used or k in used:
                    continue
                used.update((i, k))
                selected.append((turn, i, k))
                search(start + 1, used, selected)
                selected.pop()
                used.remove(i)
                used.remove(k)

        search(0, set(), [])
        for _, i, k in best:
            continuation[(junction, neighbours[i])] = neighbours[k]
            continuation[(junction, neighbours[k])] = neighbours[i]

    for junction in junctions:
        _pair_halfedges(junction)

    def _walk(start: int, nxt: int) -> tuple[list[int], bool]:
        ek = _edge_key(start, nxt)
        visited_edges.add(ek)
        path = [start, nxt]
        prev = start
        curr = nxt
        while True:
            if curr == start:
                return path, True
            if deg[curr] == 2:
                cands = adj[curr]
                next_node = cands[0] if cands[1] == prev else cands[1]
            elif deg[curr] >= 3:
                next_node = continuation.get((curr, prev))
                if next_node is None:
                    # An unpaired half-edge is a branch endpoint at a T/Y node.
                    return path, False
            else:
                return path, False
            ek2 = _edge_key(curr, next_node)
            if ek2 in visited_edges:
                return path, (next_node == start)
            visited_edges.add(ek2)
            path.append(next_node)
            prev = curr
            curr = next_node

    # Phase 1: chains starting at endpoints (deg == 1).
    for ep in endpoints:
        for nb in adj[ep]:
            if _edge_key(ep, nb) in visited_edges:
                continue
            path, closed = _walk(ep, nb)
            if len(path) >= 2:
                chains.append((_to_xy(path), closed))

    # Phase 2: chains between junctions (and lassos returning to the same junction).
    for jn in junctions:
        for nb in adj[jn]:
            if _edge_key(jn, nb) in visited_edges:
                continue
            path, closed = _walk(jn, nb)
            if len(path) >= 2:
                chains.append((_to_xy(path), closed))

    # Phase 3: standalone junction-free closed loops (all deg == 2).
    for u, d in deg.items():
        if d != 2:
            continue
        for nb in adj[u]:
            if _edge_key(u, nb) in visited_edges:
                continue
            path, closed = _walk(u, nb)
            if len(path) >= 3:
                chains.append((_to_xy(path), closed))

    return chains


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def _max_chord_sagitta(pts: np.ndarray) -> float:
    """Maximum perpendicular distance from chain points to the chord connecting endpoints."""
    if len(pts) < 3:
        return 0.0
    p0 = pts[0]
    p1 = pts[-1]
    vec = p1 - p0
    chord = float(math.hypot(vec[0], vec[1]))
    if chord < 1e-6:
        diffs = pts - p0
        return float(np.hypot(diffs[:, 0], diffs[:, 1]).max())
    rel = pts[1:-1] - p0
    cross = np.abs(rel[:, 0] * vec[1] - rel[:, 1] * vec[0])
    return float(cross.max() / chord)


def _angular_coverage_deg(pts: np.ndarray, cx: float, cy: float) -> float:
    """Angular coverage in degrees [0, 360] around (cx, cy)."""
    if len(pts) < 3:
        return 0.0
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    ang.sort()
    gaps = np.diff(ang)
    wrap_gap = (2.0 * math.pi) - (float(ang[-1]) - float(ang[0]))
    max_gap = max(float(gaps.max()) if gaps.size else 2.0 * math.pi, wrap_gap)
    return max(0.0, min(360.0, 360.0 - math.degrees(max_gap)))


_MAX_RADIAL_RMS = 1.05
_MAX_RADIAL_ERROR = 2.2
_ARC_MAX_RADIAL_ERROR = 1.25
_MIN_ARC_POINTS = 6
_MIN_ARC_RADIUS = 1.5
_MIN_ARC_LENGTH = 5.2


def _radial_fit_ok(pts: np.ndarray, cx: float, cy: float, r: float, rms: float) -> bool:
    """Use pixel-space residuals even when the fitted center is far off the sheet."""
    if rms > _MAX_RADIAL_RMS:
        return False
    residual = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
    return bool(np.max(np.abs(residual)) <= _MAX_RADIAL_ERROR)


def _arc_radial_fit_ok(pts: np.ndarray, cx: float, cy: float, r: float, rms: float) -> bool:
    """Apply the tighter residual contract used for emitted circular arcs."""
    if rms > _MAX_RADIAL_RMS:
        return False
    residual = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
    return bool(np.max(np.abs(residual)) <= _ARC_MAX_RADIAL_ERROR)


def _line_fit_rms(pts: np.ndarray) -> float:
    """Least-squares perpendicular residual of an ordered point set."""
    if len(pts) < 2:
        return math.inf
    centered = pts - np.mean(pts, axis=0)
    try:
        _, singular, _ = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return math.inf
    if len(singular) < 2:
        return 0.0
    return float(singular[1] / math.sqrt(len(pts)))


def _arc_curvature_direction_ok(
    pts: np.ndarray,
    cx: float | None = None,
    cy: float | None = None,
    *,
    circle_rms: float | None = None,
    main_ratio_min: float = 0.85,
    reject_piecewise_corner: bool = True,
) -> bool:
    """Reject corners and reversals before accepting a circular model.

    A two-pixel tangent window is tolerant of raster stair steps while still
    exposing a true right-angle corner.  Curvature must keep one signed
    direction over the supported samples.
    """
    if len(pts) < _MIN_ARC_POINTS:
        return False

    has_center = cx is not None and cy is not None
    if not has_center or circle_rms is None:
        fit = _fit_circle_geometric(pts)
        if fit is None:
            return False
        if not has_center:
            cx, cy = fit[:2]
        circle_rms = fit[3]

    # A raster corner can have a monotone sweep and almost zero radial
    # residual. Keep a pixel-space floor for the two-line comparison.
    line_rms_limit = max(0.14, 0.65 * circle_rms)
    if len(pts) <= 12:
        split_candidates = set(range(2, len(pts) - 2))
    else:
        split_candidates = {round((len(pts) - 1) * f) for f in (0.25, 0.33, 0.5, 0.67, 0.75)}
        # On an asymmetric L the vertex need not be near any fixed fraction.
        chord = pts[-1] - pts[0]
        rel = pts[2:-2] - pts[0]
        offsets = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0])
        split_candidates.add(2 + int(offsets.argmax()))
    if reject_piecewise_corner:
        for split in split_candidates:
            first_vec = pts[split] - pts[0]
            second_vec = pts[-1] - pts[split]
            first_len = float(np.hypot(first_vec[0], first_vec[1]))
            second_len = float(np.hypot(second_vec[0], second_vec[1]))
            if first_len <= 1e-6 or second_len <= 1e-6:
                continue
            corner = abs(math.degrees(math.atan2(
                float(first_vec[0] * second_vec[1] - first_vec[1] * second_vec[0]),
                float(first_vec[0] * second_vec[0] + first_vec[1] * second_vec[1]),
            )))
            if corner < 35.0:
                continue
            first_rms = _line_fit_rms(pts[: split + 1])
            second_rms = _line_fit_rms(pts[split:])
            if max(first_rms, second_rms) <= line_rms_limit:
                return False

    # Once a circle center is available, the polar sweep is more robust than
    # local tangent turns on a one-pixel raster staircase.  Keep the tangent
    # based fallback below for callers that do not provide a fitted center.
    if has_center:
        angles = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
        diffs = np.diff(angles)
        diffs = diffs[np.abs(diffs) >= 1e-5]
        if not diffs.size:
            return False
        direction = 1.0 if float(np.sum(diffs)) >= 0.0 else -1.0
        signed = diffs * direction
        main_ratio = float(np.count_nonzero(signed >= 0.0)) / float(len(diffs))
        net_sweep = abs(float(np.sum(diffs)))
        total_sweep = float(np.abs(diffs).sum())
        return main_ratio >= main_ratio_min and net_sweep >= 0.88 * total_sweep

    # A short moving average removes one-pixel raster stair steps before the
    # tangent test.  Very short chains stay unsmoothed so a right-angle corner
    # is exposed immediately.
    smooth = 5 if len(pts) >= 20 else 3 if len(pts) >= 9 else 1
    work = pts
    if smooth > 1:
        work = np.column_stack(
            [np.convolve(pts[:, axis], np.ones(smooth) / smooth, mode="same") for axis in (0, 1)]
        )
        half = smooth // 2
        work[:half] = pts[:half]
        work[-half:] = pts[-half:]
    window = 5 if len(pts) >= 20 else 2 if len(pts) >= 9 else 1
    for i in range(window, len(work) - window):
        v1 = work[i] - work[i - window]
        v2 = work[i + window] - work[i]
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        turn = math.degrees(math.atan2(
            float(v1[0] * v2[1] - v1[1] * v2[0]),
            float(v1[0] * v2[0] + v1[1] * v2[1]),
        ))
        if abs(turn) > 25.0:
            return False
    angular = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    delta = np.diff(angular)
    delta = delta[np.abs(delta) >= 1e-5]
    if not delta.size:
        return False
    direction = 1.0 if float(np.median(delta)) > 0.0 else -1.0
    opposite = int(np.count_nonzero(delta * direction < 0.0))
    return opposite <= max(1, int(0.15 * len(delta)))


def _fit_circle_geometric(pts: np.ndarray) -> tuple[float, float, float, float] | None:
    """Kasa algebraic circle fit followed by damped Gauss-Newton geometric refinement.

    Returns `(cx, cy, r, radial_rms)` or `None` if degenerate/collinear.
    """
    n = len(pts)
    if n < 4:
        return None

    x = pts[:, 0]
    y = pts[:, 1]
    mx = float(x.mean())
    my = float(y.mean())
    u = x - mx
    v = y - my

    # Solve: 2*u*a + 2*v*b + c = u^2 + v^2
    mat = np.column_stack((2.0 * u, 2.0 * v, np.ones(n, dtype=np.float64)))
    rhs = u * u + v * v
    try:
        sol, _, rank, _ = np.linalg.lstsq(mat, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3 or not np.all(np.isfinite(sol)):
        return None

    a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = c + a * a + b * b
    if r_sq <= 1e-6:
        return None

    cx = mx + a
    cy = my + b
    r = math.sqrt(r_sq)
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
        return None

    # Refine geometrically with a few damped Gauss-Newton iterations.
    dx = x - cx
    dy = y - cy
    dist = np.hypot(dx, dy)
    res = dist - r
    rms = float(math.sqrt(np.mean(res * res)))

    for _ in range(6):
        safe_d = np.maximum(dist, 1e-6)
        jac = np.column_stack((-dx / safe_d, -dy / safe_d, -np.ones(n, dtype=np.float64)))
        try:
            # Shallow arcs have a weakly constrained center along the chord normal.
            jtj = jac.T @ jac + 1e-9 * np.eye(3, dtype=np.float64)
            step = -np.linalg.solve(jtj, jac.T @ res)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        step_norm = float(math.hypot(step[0], step[1]))
        if max(step_norm, abs(step[2])) > max(50.0, 0.5 * r):
            break
        ncx = cx + float(step[0])
        ncy = cy + float(step[1])
        nr = r + float(step[2])
        if nr <= 1.0:
            break
        ndx = x - ncx
        ndy = y - ncy
        ndist = np.hypot(ndx, ndy)
        nres = ndist - nr
        nrms = float(math.sqrt(np.mean(nres * nres)))
        if nrms < rms:
            cx, cy, r = ncx, ncy, nr
            dx, dy, dist, res, rms = ndx, ndy, ndist, nres, nrms
            if step_norm < 1e-3 and abs(step[2]) < 1e-3:
                break
        else:
            break

    return cx, cy, r, rms


def _refine_arc_circle_minimax(
    pts: np.ndarray, cx: float, cy: float, r: float, rms: float
) -> tuple[float, float, float, float]:
    """Center a raster arc between its innermost and outermost samples.

    Least-squares fitting can leave a clean one-pixel raster arc with a
    slightly asymmetric residual range.  A tiny coordinate descent preserves
    the geometric fit while reducing the worst radial pixel error.
    """
    def score(xc: float, yc: float) -> tuple[float, float, float]:
        distances = np.hypot(pts[:, 0] - xc, pts[:, 1] - yc)
        radius = 0.5 * (float(distances.min()) + float(distances.max()))
        residual = distances - radius
        return float(np.max(np.abs(residual))), radius, float(math.sqrt(np.mean(residual * residual)))

    best_error, best_r, best_rms = score(cx, cy)
    for step in (1.0, 0.5, 0.25, 0.125):
        candidate = (cx, cy, best_error, best_r, best_rms)
        for dx in (-step, 0.0, step):
            for dy in (-step, 0.0, step):
                if dx == 0.0 and dy == 0.0:
                    continue
                err, radius, new_rms = score(cx + dx, cy + dy)
                if err + 1e-9 < candidate[2]:
                    candidate = (cx + dx, cy + dy, err, radius, new_rms)
        if candidate[2] + 1e-9 < best_error:
            cx, cy, best_error, best_r, best_rms = candidate
    return cx, cy, best_r, best_rms


def _detect_sharp_corners(
    pts: np.ndarray,
    closed: bool,
    window: int = 5,
    angle_thresh_deg: float = 40.0,
    min_prominence_deg: float = 16.0,
) -> list[int]:
    """Detect sharp corner indices on a chain using turning-angle windowing.

    Suppresses uniform high curvature (e.g., small circles) by requiring a local
    prominence above the surrounding window baseline.
    """
    work = pts[:-1] if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]) else pts
    n = len(work)
    if closed:
        if n < 12:
            return []
        w = min(window, max(4, n // 10))
    else:
        if n < 2 * window + 3:
            w = max(3, (n - 3) // 2)
            if w < 3 or n < 2 * w + 3:
                return []
        else:
            w = window

    angles = np.zeros(n, dtype=np.float64)
    if closed:
        idx = np.arange(n)
        v1 = work[idx] - work[(idx - w) % n]
        v2 = work[(idx + w) % n] - work[idx]
        n1 = np.hypot(v1[:, 0], v1[:, 1])
        n2 = np.hypot(v2[:, 0], v2[:, 1])
        valid = (n1 > 1e-6) & (n2 > 1e-6)
        cos_a = np.ones(n, dtype=np.float64)
        cos_a[valid] = (
            v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]
        ) / (n1[valid] * n2[valid])
        angles = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    else:
        v1 = work[w : n - w] - work[: n - 2 * w]
        v2 = work[2 * w :] - work[w : n - w]
        n1 = np.hypot(v1[:, 0], v1[:, 1])
        n2 = np.hypot(v2[:, 0], v2[:, 1])
        valid = (n1 > 1e-6) & (n2 > 1e-6)
        cos_a = np.ones(len(v1), dtype=np.float64)
        cos_a[valid] = (
            v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]
        ) / (n1[valid] * n2[valid])
        angles[w : n - w] = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    nms_r = max(4, w)
    # Candidate peaks above angle threshold
    peaks: list[tuple[float, int]] = []
    for i in range(n):
        a = float(angles[i])
        if a <= angle_thresh_deg:
            continue
        if not closed and (i < w or i >= n - w):
            continue
        # Compare against local neighborhood
        if closed:
            nb_vals = [float(angles[(i + d) % n]) for d in range(-nms_r, nms_r + 1) if d != 0]
            flank_l = float(angles[(i - 2 * w) % n])
            flank_r = float(angles[(i + 2 * w) % n])
        else:
            lo = max(0, i - nms_r)
            hi = min(n, i + nms_r + 1)
            nb_vals = [float(angles[j]) for j in range(lo, hi) if j != i]
            flank_l = float(angles[max(0, i - 2 * w)])
            flank_r = float(angles[min(n - 1, i + 2 * w)])
        if nb_vals and a < max(nb_vals):
            continue
        baseline = 0.5 * (flank_l + flank_r)
        if a >= 65.0 or (a - baseline) >= min_prominence_deg:
            peaks.append((a, i))

    # Greedy NMS keeping strongest peaks separated by at least nms_r
    peaks.sort(reverse=True)
    selected: list[int] = []
    for _, idx in peaks:
        too_close = False
        for s in selected:
            dist = abs(idx - s)
            if closed:
                dist = min(dist, n - dist)
            if dist < nms_r + 1:
                too_close = True
                break
        if not too_close:
            selected.append(idx)
    selected.sort()
    return selected


def _split_chain_at_corners(
    pts: np.ndarray,
    closed: bool,
    corners: list[int],
) -> list[tuple[np.ndarray, bool]]:
    """Split a chain at detected corner indices."""
    if not corners:
        return [(pts, closed)]
    if closed:
        work = pts[:-1] if len(pts) > 1 and np.allclose(pts[0], pts[-1]) else pts
        if len(corners) == 1:
            c = corners[0]
            rotated = np.vstack([work[c:], work[: c + 1]])
            return [(rotated, False)]
        segs: list[tuple[np.ndarray, bool]] = []
        for k in range(len(corners)):
            a = corners[k]
            b = corners[(k + 1) % len(corners)]
            if b > a:
                seg = work[a : b + 1]
            else:
                seg = np.vstack([work[a:], work[: b + 1]])
            if len(seg) >= 2:
                segs.append((seg, False))
        return segs

    segs = []
    cuts = [0] + corners + [len(pts) - 1]
    for a, b in pairwise(cuts):
        if b > a:
            segs.append((pts[a : b + 1], False))
    return segs


def svg_arc_midpoint(
    x1: float,
    y1: float,
    r: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> tuple[float, float, float, float] | None:
    """Compute exact W3C SVG 1.1 circular arc center and midpoint.

    Returns `(mid_x, mid_y, cx, cy)` or `None` for degenerate endpoints.
    """
    dx2 = 0.5 * (x1 - x2)
    dy2 = 0.5 * (y1 - y2)
    d_sq = dx2 * dx2 + dy2 * dy2
    if d_sq < 1e-12 or r <= 1e-6:
        return None
    r_sq = r * r
    if d_sq > r_sq:
        # Scale radius up per SVG spec F.6.6
        r = math.sqrt(d_sq)
        r_sq = d_sq

    num = max(0.0, r_sq - d_sq)
    denom = max(d_sq, 1e-12)
    coef = math.sqrt(num / denom)
    if (1 if large_arc else 0) == (1 if sweep else 0):
        coef = -coef

    cxp = coef * dy2
    cyp = -coef * dx2
    cx = cxp + 0.5 * (x1 + x2)
    cy = cyp + 0.5 * (y1 + y2)

    theta1 = math.atan2(y1 - cy, x1 - cx)
    theta2 = math.atan2(y2 - cy, x2 - cx)
    dtheta = theta2 - theta1
    if sweep:
        if dtheta <= 0.0:
            dtheta += 2.0 * math.pi
    else:
        if dtheta >= 0.0:
            dtheta -= 2.0 * math.pi

    if large_arc and abs(dtheta) < math.pi:
        dtheta = dtheta + (2.0 * math.pi if dtheta > 0 else -2.0 * math.pi)
    elif (not large_arc) and abs(dtheta) > math.pi:
        dtheta = dtheta - (2.0 * math.pi if dtheta > 0 else -2.0 * math.pi)

    theta_mid = theta1 + 0.5 * dtheta
    mx = cx + r * math.cos(theta_mid)
    my = cy + r * math.sin(theta_mid)
    return mx, my, cx, cy


def _project_point_to_circle(
    px: float, py: float, cx: float, cy: float, r: float
) -> tuple[float, float]:
    vx = px - cx
    vy = py - cy
    d = math.hypot(vx, vy)
    if d < 1e-6:
        return cx + r, cy
    s = r / d
    return cx + vx * s, cy + vy * s


def _fit_arc_model(
    pts: np.ndarray, min_r: float, max_r: float, min_span_deg: float, max_span_deg: float
) -> tuple[float, float, float, np.ndarray] | None:
    """Apply the same pixel support and curvature tests to arcs and co-circular stubs."""
    if len(pts) < 4:
        return None
    fit = _fit_circle_geometric(pts)
    if fit is None:
        return None
    cx, cy, r, rms = fit
    raw_max_error = float(np.max(np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)))
    if raw_max_error > 1.0 and raw_max_error <= 1.6 and rms <= 0.8 and len(pts) <= 250:
        cx, cy, r, rms = _refine_arc_circle_minimax(pts, cx, cy, r, rms)

    # Pixel-sized arcs need a separate contract.  Their fitted radius is
    # intentionally allowed below the historical six-point/2.2px gate, while
    # the ordinary branch below remains unchanged for all larger primitives.
    small_radius = 1.5 <= r <= 6.0 + 1e-6
    if small_radius:
        if len(pts) < 4:
            return None
        residual = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
        if rms > 0.85 or float(np.max(np.abs(residual))) > 1.5:
            return None
    elif len(pts) < _MIN_ARC_POINTS:
        return None
    elif not (max(_MIN_ARC_RADIUS, min_r) <= r <= max_r) or not _arc_radial_fit_ok(
        pts, cx, cy, r, rms
    ):
        return None
    if not (1.5 <= r <= max_r):
        return None

    # A circular model must improve on the best straight model by a visible
    # pixel amount.  This suppresses shallow/noisy line fragments that happen
    # to have a large algebraic radius.
    min_rms_gain = 0.10 if small_radius else min(0.24, max(0.13, 0.045 * r))
    if _line_fit_rms(pts) - rms < min_rms_gain:
        return None

    angles = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    travel = float(angles[-1] - angles[0])
    span = abs(travel)
    span_deg = math.degrees(span)
    min_span = max(25.0, min_span_deg) if small_radius else max(10.0, min_span_deg)
    if not (min_span <= span_deg < max_span_deg):
        return None
    if r * span < (4.0 if small_radius else _MIN_ARC_LENGTH):
        return None
    if not small_radius:
        sagitta_limit = max(0.36, min(0.50, 0.09 * r))
        if _max_chord_sagitta(pts) < sagitta_limit or r * (1.0 - math.cos(span * 0.5)) < sagitta_limit:
            return None
    if span < 0.95 * np.abs(np.diff(angles)).sum():
        return None
    if small_radius and len(pts) >= 5:
        # A true tiny arc distributes its turn across samples.  A right-angle
        # raster corner concentrates it in one step and is rejected here,
        # while the broader piecewise-line test remains disabled for sparse
        # circular samples.
        for first, second in zip(np.diff(pts[:-1], axis=0), np.diff(pts[1:], axis=0)):
            n_first = float(np.hypot(first[0], first[1]))
            n_second = float(np.hypot(second[0], second[1]))
            if n_first <= 1e-6 or n_second <= 1e-6:
                continue
            turn = abs(math.degrees(math.atan2(
                float(first[0] * second[1] - first[1] * second[0]),
                float(first[0] * second[0] + first[1] * second[1]),
            )))
            if turn >= 55.0:
                return None
    if not _arc_curvature_direction_ok(
        pts,
        cx,
        cy,
        circle_rms=rms,
        main_ratio_min=0.80 if small_radius else 0.85,
        reject_piecewise_corner=not small_radius,
    ):
        return None
    return cx, cy, r, angles


def _try_fit_arc(
    pts: np.ndarray,
    stroke_width: float = 1.5,
    min_r: float = _MIN_ARC_RADIUS,
    max_r: float = math.inf,
    min_span_deg: float = 10.0,
    max_span_deg: float = 310.0,
) -> tuple[ArcPrimitive, float, float, float, float] | None:
    """Fit an ordered circular arc and verify support at uniform angular intervals."""
    model = _fit_arc_model(pts, min_r, max_r, min_span_deg, max_span_deg)
    if model is None:
        return None
    cx, cy, r, angles = model
    travel = float(angles[-1] - angles[0])

    # Raster stair steps have direction-dependent lengths. Interpolate along
    # the observed polyline by angle, so each part of the sweep has equal weight.
    progress = (angles - angles[0]) / travel
    ordered = np.maximum.accumulate(progress)
    fractions = np.linspace(0, 1, 33)
    phi = angles[0] + travel * fractions
    dx = np.interp(fractions, ordered, pts[:, 0]) - (cx + r * np.cos(phi))
    dy = np.interp(fractions, ordered, pts[:, 1]) - (cy + r * np.sin(phi))
    # The sampled support check guards angular gaps.  The contractual radial
    # error bound is applied to the fitted pixels above, while interpolation
    # can add a fraction of a raster step on sparse chains.
    if np.max(np.hypot(dx, dy)) > _MAX_RADIAL_ERROR:
        return None

    arc = _project_arc(pts, cx, cy, r, travel, stroke_width)
    if arc is None:
        return None
    return arc, cx, cy, r, math.degrees(abs(travel))


def _project_arc(
    pts: np.ndarray, cx: float, cy: float, r: float, travel: float, stroke_width: float
) -> ArcPrimitive | None:
    # Project endpoints onto the same circle. Ordered travel uniquely fixes
    # the two SVG flags, including sweeps across the atan2 branch cut.
    x1, y1 = _project_point_to_circle(float(pts[0, 0]), float(pts[0, 1]), cx, cy, r)
    x2, y2 = _project_to_non_degenerate_end(pts, x1, y1, cx, cy, r)
    if x2 is None or y2 is None:
        return None
    # SVG's circular arc is only valid when its radius can span the endpoint
    # chord.  The projection above normally guarantees this, but keep the
    # explicit guard for tiny fitted arcs and hand-built candidates.
    if r + 1e-6 < 0.5 * math.hypot(x2 - x1, y2 - y1):
        return None
    return ArcPrimitive(
        x1=x1, y1=y1, rx=r, ry=r, large_arc=int(abs(travel) > math.pi), sweep=int(travel > 0),
        x2=x2, y2=y2, cx=cx, cy=cy, stroke_width=stroke_width,
    )


def _project_to_non_degenerate_end(
    pts: np.ndarray, x1: float, y1: float, cx: float, cy: float, r: float
) -> tuple[float | None, float | None]:
    x2, y2 = _project_point_to_circle(float(pts[-1, 0]), float(pts[-1, 1]), cx, cy, r)
    if math.hypot(x2 - x1, y2 - y1) < 1.5:
        return None, None
    return x2, y2


def _rdp(pts: np.ndarray, epsilon: float = 1.6) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker polyline simplification."""
    n = len(pts)
    if n <= 2:
        return pts

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        p0 = pts[start]
        p1 = pts[end]
        vec = p1 - p0
        seg_len = float(math.hypot(vec[0], vec[1]))
        sub = pts[start + 1 : end]
        rel = sub - p0
        if seg_len < 1e-6:
            dists = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dists = np.abs(rel[:, 0] * vec[1] - rel[:, 1] * vec[0]) / seg_len
        rel_idx = int(np.argmax(dists))
        max_d = float(dists[rel_idx])
        if max_d > epsilon:
            split = start + 1 + rel_idx
            keep[split] = True
            stack.append((start, split))
            stack.append((split, end))

    return pts[keep]


def _profile_ink(ink: np.ndarray, gray: np.ndarray | None) -> np.ndarray:
    """Separate adjacent antialiased ridges without erasing isolated light strokes."""
    if gray is None:
        return ink
    dark = ink & (np.asarray(gray) <= 160)
    adjacent = np.zeros_like(ink)
    adjacent[1:] |= dark[:-1]
    adjacent[:-1] |= dark[1:]
    adjacent[:, 1:] |= dark[:, :-1]
    adjacent[:, :-1] |= dark[:, 1:]
    return dark | (ink & ~adjacent)


def _ink_runs(
    ink: np.ndarray, x: np.ndarray, y: np.ndarray, vertical: np.ndarray | bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the contiguous ink run through each point along the selected pixel axis.

    Allow a one-pixel center error, but stop at the first white pixel on either
    side so a nearby parallel stroke never contributes to the measured width.
    """
    h, w = ink.shape
    offsets = np.arange(-12, 13)
    delta = np.asarray(vertical)[..., None]
    xs = np.rint(x).astype(np.intp)[..., None] + offsets * ~delta
    ys = np.rint(y).astype(np.intp)[..., None] + offsets * delta
    valid = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    hits = valid & ink[ys.clip(0, h - 1), xs.clip(0, w - 1)]
    mid = len(offsets) // 2
    seed = np.where(hits[..., mid], 0, np.where(hits[..., mid - 1], -1, 1))
    lo = np.max(np.where(~hits & (offsets <= seed[..., None]), offsets, offsets[0] - 1), axis=-1)
    hi = np.min(np.where(~hits & (offsets >= seed[..., None]), offsets, offsets[-1] + 1), axis=-1)
    return (lo + hi) * 0.5, np.maximum(0, hi - lo - 1)


def supported_tip_lengths(ink: np.ndarray, points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Distance to the last connected ink sample along each outward tangent.

    Probe one pixel on either side for quantized diagonal ridges. The extra
    samples beyond the correction range distinguish an isolated cap from
    a continuing stroke. Out-of-bounds pixels always terminate the run.
    """
    offsets = np.arange(12)[:, None] + 1j * np.arange(-1, 2)
    samples = points[:, None, None] + directions[:, None, None] * offsets
    xs, ys = np.rint(samples.real).astype(np.intp), np.rint(samples.imag).astype(np.intp)
    h, w = ink.shape
    valid = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    mask = np.zeros_like(valid)
    mask[valid] = ink[ys[valid], xs[valid]]
    return np.cumprod(mask.any(axis=2), axis=1).sum(axis=1) - 1


def _measure_ink_widths(
    ink: np.ndarray,
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
) -> None:
    """Measure local normal thickness first, then choose a sheet-wide display style."""
    primitives = [*lines, *arcs, *circles]
    if not primitives:
        return

    # Eleven interior profiles per primitive. Measure on the more nearly normal
    # pixel axis and project back onto the unit normal to correct for obliquity.
    fraction = (np.arange(11) + 0.5) / 11
    x, y, nx, ny = np.empty((4, len(primitives), len(fraction)))
    n = len(lines)
    if lines:
        coords = np.array([(p.x1, p.y1, p.x2, p.y2) for p in lines], dtype=float)
        x1, y1, x2, y2 = coords.T[:, :, None]
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy)
        x[:n], y[:n] = x1 + fraction * dx, y1 + fraction * dy
        nx[:n], ny[:n] = -dy / length, dx / length
    for i, p in enumerate(primitives[n:], n):
        if isinstance(p, ArcPrimitive):
            radius = p.rx
            start = math.atan2(p.y1 - p.cy, p.x1 - p.cx)
            end = math.atan2(p.y2 - p.cy, p.x2 - p.cx)
            travel = (end - start) % math.tau if p.sweep else -((start - end) % math.tau)
        else:
            radius, start, travel = p.r, 0.0, math.tau
        a = start + fraction * travel
        nx[i], ny[i] = np.cos(a), np.sin(a)
        x[i], y[i] = p.cx + radius * nx[i], p.cy + radius * ny[i]

    widths = np.zeros(len(primitives))
    for first in range(0, len(primitives), 1024):
        block = slice(first, first + 1024)
        ax, ay = np.abs(nx[block]), np.abs(ny[block])
        _, runs = _ink_runs(ink, x[block], y[block], ay >= ax)
        measured = runs * np.maximum(ax, ay)
        supported = np.any(runs > 0, axis=1)
        measured[runs == 0] = np.nan
        widths[block][supported] = np.nanmedian(measured[supported], axis=1)

    valid = widths > 0
    if not valid.any():
        return
    widths[valid] = np.round(widths[valid], 2)
    median = float(np.median(widths[valid]))
    thin_sheet = max(ink.shape) >= 2000 and median <= 3.0
    thick_threshold = max(3.2, 1.85 * median)
    for primitive, width in zip(primitives, widths.tolist()):
        if width > 0:
            primitive.ink_width = width
            primitive.stroke_width = 1.5 if thin_sheet and width < thick_threshold else width


def _add_small_rings(
    rings: Sequence[tuple[float, float, float]],
    circles: list[CirclePrimitive],
    arcs: list[ArcPrimitive],
) -> None:
    """Restore rings lost to text separation, including on an empty graphic layer."""
    if not rings:
        return
    represented = [(c.cx, c.cy, c.r) for c in circles]
    represented_arcs = list(arcs)
    for cx, cy, r in rings:
        if any(
            abs(r - pr) <= 2.5 and math.hypot(cx - px, cy - py) <= 3.0
            for px, py, pr in represented
        ):
            continue
        matching_arcs = [
            arc
            for arc in represented_arcs
            if abs(r - arc.rx) <= 2.5 and math.hypot(cx - arc.cx, cy - arc.cy) <= 3.0
        ]
        if matching_arcs and not (r <= 5.0 and any(arc.rx < 7.0 for arc in matching_arcs)):
            continue
        arcs[:] = [
            arc
            for arc in arcs
            if not (abs(r - arc.rx) <= 2.5 and math.hypot(cx - arc.cx, cy - arc.cy) <= 3.0)
        ]
        circles.append(CirclePrimitive(cx=cx, cy=cy, r=r))
        represented.append((cx, cy, r))


_ArcCandidate = tuple[np.ndarray, float, float, float, ArcPrimitive | None]


def _recover_crossed_rings(
    candidates: list[_ArcCandidate], used: list[bool], skel: np.ndarray, graphic: np.ndarray,
) -> list[tuple[CirclePrimitive, list[int]]]:
    """Verify small rings whose individual fits drifted at crossing strokes."""
    max_radius = 16
    indices = [i for i, (_, _, _, r, _) in enumerate(candidates) if not used[i] and r <= max_radius]
    if len(indices) < 2:
        return []
    chains = [candidates[i][0] for i in indices]
    mid = np.array([p[len(p) // 2] for p in chains])
    # Four-way junctions provide center hypotheses independent of the short fits.
    crosses = (
        skel[1:-1, 1:-1] & skel[1:-1, :-2] & skel[1:-1, 2:]
        & skel[:-2, 1:-1] & skel[2:, 1:-1]
    )
    ys, xs = np.nonzero(crosses)
    radii = np.arange(1.5, max_radius + 0.5, 0.5)
    angles = np.arange(96) * (math.tau / 96)
    # Check contrast on both sides so a filled junction cannot count as a ring.
    probes = radii[:, None, None] + np.array([-2.5, 0.0, 2.5])[:, None]
    dx = np.rint(probes * np.cos(angles)).astype(np.intp)
    dy = np.rint(probes * np.sin(angles)).astype(np.intp)
    margin = max_radius + 3
    h, w = graphic.shape
    recovered = []
    for cx, cy in zip(xs + 1, ys + 1):
        if not (margin <= cx < w - margin and margin <= cy < h - margin):
            continue
        dist = np.hypot(mid[:, 0] - cx, mid[:, 1] - cy)
        if np.count_nonzero(dist <= max_radius + _MAX_RADIAL_ERROR) < 2:
            continue
        inner, support, outer = graphic[cy + dy, cx + dx].mean(axis=2).T
        strong = (support >= 0.96) & (np.maximum(inner, outer) < 0.70)
        if not strong.any():
            continue
        r = float(radii[np.argmax(support * strong)])
        group = []
        for j in np.flatnonzero(np.abs(dist - r) <= _MAX_RADIAL_ERROR):
            if used[indices[j]]:
                continue
            residual = np.hypot(chains[j][:, 0] - cx, chains[j][:, 1] - cy) - r
            if np.mean(residual**2) <= (1.5 if r < 5.0 else 1.6) ** 2 and np.max(
                np.abs(residual)
            ) <= (1.5 if r < 5.0 else 2.2):
                group.append(indices[j])
        if r < 5.0 and len(group) < 3:
            continue
        if len(group) < 2:
            continue
        points = np.vstack([candidates[i][0] for i in group])
        if _angular_coverage_deg(points, cx, cy) < (210.0 if r < 5.0 else 180.0):
            continue
        if r < 5.0:
            support_angles = support >= 0.96
            if np.count_nonzero(support_angles) == 0:
                continue
            outer_contrast = float(np.mean(outer[support_angles] < 0.70))
            if outer_contrast < 0.90:
                continue
        if r < 5.0 and _angular_coverage_deg(points, cx, cy) < 210.0:
            continue
        recovered.append((CirclePrimitive(cx=float(cx), cy=float(cy), r=r), group))
        for i in group:
            used[i] = True
    return recovered


def _straight_run_offsets(directions: Sequence[float]) -> np.ndarray:
    """Offsets for 18-pixel runs along sheet axes and dominant line families."""
    angles = np.radians([0.0, *directions])
    angles = np.concatenate((angles, angles + math.pi / 2))
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    axes /= np.abs(axes).max(axis=1, keepdims=True)
    width = 18
    steps = np.arange(1 - width, width)
    return np.rint(axes[:, None, :] * steps[:, None]).astype(np.intp)


def _on_straight_runs(pts: np.ndarray, graphic: np.ndarray, offsets: np.ndarray) -> bool:
    """Check if extended straight ink explains a bend introduced by thinning."""
    h, w = graphic.shape
    # Axes are ordered by sample, direction and position along the line.
    x = pts[:, 0].astype(np.intp)[:, None, None] + offsets[:, :, 0]
    y = pts[:, 1].astype(np.intp)[:, None, None] + offsets[:, :, 1]
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ink = valid & graphic[y.clip(0, h - 1), x.clip(0, w - 1)]
    # Slide each run across its support point to include corners and T junctions.
    width = offsets.shape[1] // 2 + 1
    counts = np.pad(np.cumsum(ink, axis=2), ((0, 0), (0, 0), (1, 0)))
    best = (counts[:, :, width:] - counts[:, :, :-width]).max(axis=(1, 2))
    return bool(np.mean(best >= 0.85 * width) >= 0.80)


def _glyph_context(artifacts: PreprocessArtifacts) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Estimate label scale and separate text-only glyphs from rescued graphics."""
    glyphs = artifacts.glyph_components
    if len(glyphs) < 2:
        return None
    sizes = []
    text_only = []
    for glyph in glyphs:
        x0, y0, x1, y1 = glyph.bbox
        sizes.append(max(x1 - x0, y1 - y0))
        text_only.append(not np.any(artifacts.graphic_mask[y0:y1, x0:x1] & glyph.mask))
    return float(np.median(sizes)), np.array([g.centroid for g in glyphs]), np.array(text_only)


def _in_label_run(
    pts: np.ndarray, context: tuple[float, np.ndarray, np.ndarray], text: np.ndarray, skel: np.ndarray,
) -> bool:
    """Catch compact letter strokes joined to rulings or rescued with a text row."""
    size, centers, text_only = context
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if np.max(hi - lo) > 1.5 * size:
        return False
    # Nearby labels alone cannot explain an isolated graphic arc. A character
    # must overlap the text layer or connect to other strokes (e.g. a ruling).
    x, y = pts[len(pts) // 2].astype(np.intp)
    if not text[y, x] and all(
        np.count_nonzero(skel[max(0, py - 1):py + 2, max(0, px - 1):px + 2]) <= 2
        for px, py in pts[[0, -1]].astype(np.intp)
    ):
        return False
    delta = np.abs(centers - (lo + hi) * 0.5)
    near = delta.max(axis=1) <= 4 * size
    if np.count_nonzero(near & text_only) >= 2:
        return True
    aligned = near & (delta.min(axis=1) <= size)
    return bool(np.any(aligned & text_only) and np.count_nonzero(aligned) >= 2)


def _merge_cocircular_candidates(
    candidates: list[_ArcCandidate],
    *,
    artifacts: PreprocessArtifacts | None = None,
    skel: np.ndarray | None = None,
    directions: Sequence[float] = (),
) -> tuple[list[CirclePrimitive], list[ArcPrimitive], list[int]]:
    """Merge co-circular sub-arcs (e.g. circles crossed by lines) into CirclePrimitives.

    Each entry in `candidates` is `(pts, cx, cy, r, arc_or_none)`.
    Returns `(merged_circles, remaining_arcs, consumed_indices)`.
    """
    n = len(candidates)
    used = [False] * n
    circles: list[CirclePrimitive] = []
    arcs: list[ArcPrimitive] = []
    consumed_indices: list[int] = []

    def _per_arc_ok(group_idxs: list[int], cx: float, cy: float, r: float) -> bool:
        max_error = 1.5 if r < 6.0 else _MAX_RADIAL_ERROR
        max_rms = 0.85 if r < 6.0 else _MAX_RADIAL_RMS
        for idx in group_idxs:
            pts_k = candidates[idx][0]
            d = np.hypot(pts_k[:, 0] - cx, pts_k[:, 1] - cy) - r
            if np.mean(d * d) > max_rms**2 or np.max(np.abs(d)) > max_error:
                return False
        return True

    def _try_merge_group(group_idxs: list[int]) -> CirclePrimitive | None:
        if len(group_idxs) < 2:
            return None
        hint_r = float(np.median([candidates[idx][3] for idx in group_idxs]))
        # A sub-five-pixel ring must be supported by three independent chains.
        # Two short fits can be the two sides of an L corner.
        if 1.5 <= hint_r < 6.0 and len(group_idxs) < 3:
            return None
        all_pts = np.vstack([candidates[idx][0] for idx in group_idxs])
        fit = _fit_circle_geometric(all_pts)
        if fit is None:
            return None
        cx, cy, r, rms = fit
        if not (1.5 <= r <= 300.0):
            return None
        if not _radial_fit_ok(all_pts, cx, cy, r, rms):
            return None
        if _angular_coverage_deg(all_pts, cx, cy) < 310.0:
            return None
        if not _per_arc_ok(group_idxs, cx, cy, r):
            return None
        tol = max(1.5, 0.12 * r)
        for idx in group_idxs:
            _, cxi, cyi, ri, _ = candidates[idx]
            if math.hypot(cxi - cx, cyi - cy) > tol or abs(ri - r) > tol:
                return None

        return CirclePrimitive(cx=cx, cy=cy, r=r)

    # Pass 1: tight co-circular clustering (center dist <= 2.5px, radius diff <= 2.5px).
    for i in range(n):
        if used[i]:
            continue
        _, cxi, cyi, ri, _ = candidates[i]
        group = [i]
        for j in range(i + 1, n):
            if used[j]:
                continue
            _, cxj, cyj, rj, _ = candidates[j]
            if math.hypot(cxi - cxj, cyi - cyj) <= 2.5 and abs(ri - rj) <= 2.5:
                group.append(j)
        merged = _try_merge_group(group)
        if merged is not None:
            circles.append(merged)
            for idx in group:
                used[idx] = True
                consumed_indices.append(idx)

    # Pass 2: short sub-arcs (e.g. 90 deg quadrants of a circle crossed by + or X)
    # experience ~2-4px independent-fit wobble. Seed pairwise and grow with any other
    # unconsumed arc whose points lie strictly on the refitted circle.
    for i in range(n):
        if used[i]:
            continue
        _, cxi, cyi, ri, _ = candidates[i]
        if ri < 1.5 or ri > 300.0:
            continue
        coarse_tol = max(5.5, 0.16 * ri)
        group = [i]
        for j in range(i + 1, n):
            if used[j]:
                continue
            _, cxj, cyj, rj, _ = candidates[j]
            if math.hypot(cxi - cxj, cyi - cyj) <= coarse_tol and abs(ri - rj) <= coarse_tol:
                group.append(j)
        if len(group) < 2:
            continue
        # Iteratively prune any outlier member that hurts the joint fit.
        while len(group) >= 2:
            all_pts = np.vstack([candidates[idx][0] for idx in group])
            fit = _fit_circle_geometric(all_pts)
            if fit is None:
                break
            cx, cy, r, rms = fit
            if not (1.5 <= r <= 300.0):
                break
            if 1.5 <= r < 6.0 and len(group) < 3:
                break
            per_rms = []
            for idx in group:
                pk = candidates[idx][0]
                d = np.hypot(pk[:, 0] - cx, pk[:, 1] - cy) - r
                per_rms.append(float(math.sqrt(np.mean(d * d))))
            worst_pos = int(np.argmax(per_rms))
            if per_rms[worst_pos] <= _MAX_RADIAL_RMS and _radial_fit_ok(all_pts, cx, cy, r, rms):
                tol = max(1.5, 0.12 * r)
                metadata_ok = all(
                    math.hypot(candidates[idx][1] - cx, candidates[idx][2] - cy) <= tol
                    and abs(candidates[idx][3] - r) <= tol
                    for idx in group
                )
                if metadata_ok and _angular_coverage_deg(all_pts, cx, cy) >= 310.0:

                    circles.append(CirclePrimitive(cx=cx, cy=cy, r=r))
                    for idx in group:
                        used[idx] = True
                        consumed_indices.append(idx)
                break
            group.pop(worst_pos)

    # Give co-circular evidence priority over local straight strokes or glyphs.
    if artifacts is not None and skel is not None and not all(used):
        graphic = np.asarray(artifacts.graphic_mask, dtype=bool)
        for circle, group in _recover_crossed_rings(candidates, used, skel, graphic):
            circles.append(circle)
            consumed_indices.extend(group)
        context = _glyph_context(artifacts)
        offsets = _straight_run_offsets(directions)
        for idx, (pts, _, _, _, arc) in enumerate(candidates):
            if used[idx] or arc is None:
                continue
            if len(pts) <= offsets.shape[1] and _on_straight_runs(pts, graphic, offsets):
                # Leave these pixels available for line recovery below.
                used[idx] = True
            elif context is not None and _in_label_run(pts, context, artifacts.text_mask, skel):
                used[idx] = True
                consumed_indices.append(idx)

    # Emit remaining unmerged valid standalone ArcPrimitives.
    for idx in range(n):
        if used[idx]:
            continue
        arc = candidates[idx][4]
        if arc is not None:
            arcs.append(arc)
            consumed_indices.append(idx)

    return circles, arcs, consumed_indices


def _tile_directions(
    x: np.ndarray, y: np.ndarray, image_width: int, side: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Principal axes of local skeleton strips, independent of chain junctions."""
    tile = (y // side) * (image_width // side + 1) + x // side
    x, y = x % side, y % side
    count = np.bincount(tile)
    occupied = count >= 14

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(tile, values)[occupied] / count[occupied]

    mx, my = mean(x), mean(y)
    xx = mean(x * x) - mx * mx
    yy = mean(y * y) - my * my
    xy = mean(x * y) - mx * my
    spread = xx + yy
    minor = spread - np.hypot(xx - yy, 2 * xy)
    # Larger windows also admit close parallel strokes that fragment together.
    limit = 1.4 if side == 40 else np.minimum(20, 0.025 * spread)
    narrow = (spread > 20) & (minor < limit)
    local = np.degrees(0.5 * np.arctan2(2 * xy[narrow], xx[narrow] - yy[narrow])) % 90
    return local, count[occupied][narrow]


def _dominant_directions(lines: list[LinePrimitive], skel: np.ndarray) -> list[float]:
    """Estimate orthogonal direction families even when no long chain survived."""
    y, x = np.nonzero(skel)
    if len(x) < 16:
        return []
    local, support = _tile_directions(x, y, skel.shape[1], 40)
    if not np.any((local > 2) & (local < 88)):
        local, support = _tile_directions(x, y, skel.shape[1], 128)

    delta = np.array([(p.x2 - p.x1, p.y2 - p.y1) for p in lines]).reshape(-1, 2)
    lengths = np.hypot(*delta.T)
    long = lengths >= (70 if len(x) >= 200 else 22)
    angles = np.degrees(np.arctan2(delta[long, 1], delta[long, 0])) % 90
    votes = np.concatenate((local, angles))
    weights = np.concatenate((support, lengths[long]))
    hist = np.bincount(np.rint(votes).astype(int) % 90, weights, minlength=90)
    families: list[float] = []
    for peak in np.argsort(-hist):
        if hist[peak] < max(16, len(x) * 0.005) or len(families) >= 4:
            break
        if min(peak, 90 - peak) <= 2 or any(abs(peak - a) <= 3 for a in families):
            continue
        near = np.abs(local - peak) <= 1.5
        if support[near].sum() >= 100:
            angle = np.average(local[near], weights=support[near])
        else:
            near = np.abs(votes - peak) <= 1.5
            angle = np.average(votes[near], weights=weights[near])
        families.append(float(angle))
    return families


def _project_ink_runs(
    major: np.ndarray, minor: np.ndarray, size: int, slope: float,
) -> np.ndarray:
    """Shear foreground into rows and return (intercept, first, last) supported runs."""
    # One tangent bin per major-axis pixel avoids artificial holes near 45 degrees.
    # Overlapping two-pixel strips catch ridges centered on a bin boundary.
    stride = size + 4
    keys = np.floor(minor - slope * major).astype(np.intp) * stride + major
    bins = np.concatenate((keys, keys + stride))
    bins.sort()
    bins = bins[np.r_[True, np.diff(bins) != 0]]
    cuts = np.r_[0, np.flatnonzero(np.diff(bins) > 3) + 1, len(bins)]
    starts, ends = bins[cuts[:-1]], bins[cuts[1:] - 1]
    span = ends - starts
    keep = (span * math.hypot(1, slope) >= 22) & (np.diff(cuts) >= 0.85 * (span + 1))
    return np.column_stack((starts[keep] // stride, starts[keep] % stride, ends[keep] % stride))


def _fit_ink_ridge(
    ink: np.ndarray, skel: np.ndarray, slope: float, row: int, first: int, last: int,
) -> tuple[float, float, float, float] | None:
    """Refit a projected strip to the centers of consistent local ink profiles."""
    x = np.arange(first, last + 1)
    expected = row + slope * x
    offset, width = _ink_runs(ink, x, expected, True)
    typical = np.median(width)
    if not 1 <= typical <= 8:
        return None
    y = np.rint(expected) + offset
    good = (width > 0) & (np.abs(width - typical) <= max(1, 0.4 * typical))
    if np.count_nonzero(good) < 0.70 * len(x):
        return None

    # Crossings can widen isolated profiles. Only the consistent sections vote
    # on the centerline, but the complete interval must be backed by real ink.
    mx, my = x[good].mean(), y[good].mean()
    dx = x[good] - mx
    fitted = dx @ (y[good] - my) / (dx @ dx)
    center = my + fitted * (x - mx)
    scale = math.hypot(1, fitted)
    if abs(fitted - slope) > 0.035 * scale or (last - first) * scale < 22:
        return None
    if np.mean((center[good] - y[good]) ** 2) > (0.55 * scale) ** 2:
        return None
    yi = np.rint(center).astype(np.intp)
    if yi.min() < 0 or yi.max() >= ink.shape[0]:
        return None
    if np.count_nonzero(ink[yi, x]) < 0.85 * len(x):
        return None
    # Text and already-fitted curves must not seed new tangent lines.
    nearby = skel[yi, x] | skel[(yi - 1).clip(0), x] | skel[(yi + 1).clip(max=ink.shape[0] - 1), x]
    if np.count_nonzero(nearby) < 0.45 * len(x):
        return None
    return float(first), float(center[0]), float(last), float(center[-1])


def _replace_covered_lines(
    lines: list[LinePrimitive], ridges: list[tuple[float, float, float, float]],
) -> None:
    """Replace evidence for the same ridge once, preserving transverse branches."""
    if not ridges:
        return
    ridges.sort(key=lambda p: math.hypot(p[2] - p[0], p[3] - p[1]), reverse=True)
    coords = np.array([(p.x1, p.y1, p.x2, p.y2) for p in lines] + ridges)
    active = np.arange(len(coords)) < len(lines)
    x1, y1, x2, y2 = coords.T
    lengths = np.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / lengths, (y2 - y1) / lengths
    for i in range(len(lines), len(coords)):
        length, tx, ty = lengths[i], ux[i], uy[i]
        # Test containment against the longer line's normal. Extrapolating a
        # short fit over a long line amplifies tiny angular errors.
        longer = active & (lengths > length)
        longer &= np.abs((y1[i] - y1) * ux - (x1[i] - x1) * uy) <= 1.4
        longer &= np.abs((y2[i] - y1) * ux - (x2[i] - x1) * uy) <= 1.4
        if longer.any():
            start = (x1[i] - x1) * ux + (y1[i] - y1) * uy
            end = (x2[i] - x1) * ux + (y2[i] - y1) * uy
            overlap = np.minimum(lengths, np.maximum(start, end)) - np.maximum(0, np.minimum(start, end))
            if np.any(longer & (overlap >= 0.8 * length)):
                continue
        # Both endpoints must lie on the same centerline. The absolute bound
        # allows quantized short steps but excludes adjacent parallel boundaries.
        near = active & (np.abs((y1 - y1[i]) * tx - (x1 - x1[i]) * ty) <= 1.4)
        near &= np.abs((y2 - y1[i]) * tx - (x2 - x1[i]) * ty) <= 1.4
        ids = np.flatnonzero(near)
        if ids.size:
            a = (x1[ids] - x1[i]) * tx + (y1[ids] - y1[i]) * ty
            b = (x2[ids] - x1[i]) * tx + (y2[ids] - y1[i]) * ty
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            overlap = np.minimum(length, hi) - np.maximum(0, lo)
            same = (overlap >= 0.8 * (hi - lo)) & (lo >= -2) & (hi <= length + 2)
            if np.any(~same & (overlap > 2)):
                # Keep a longer original or a previously accepted overlapping strip.
                continue
            active[ids[same]] = False
        active[i] = True
    lines[:] = [p for i, p in enumerate(lines) if active[i]] + [
        LinePrimitive(*coords[i].tolist()) for i in np.flatnonzero(active) if i >= len(lines)
    ]


def _remove_duplicate_micro_fragments(lines: list[LinePrimitive]) -> None:
    """Drop short duplicate fragments while preserving intentionally parallel lines.

    Raster junctions can leave two nearly coincident five-pixel segments on
    adjacent skeleton ridges.  Longer parallel strokes are meaningful CAD
    boundaries, so this cleanup is deliberately limited to short fragments and
    uses a tight normal-distance test.
    """
    short = [
        (idx, math.hypot(ln.x2 - ln.x1, ln.y2 - ln.y1))
        for idx, ln in enumerate(lines)
        if 4.5 <= math.hypot(ln.x2 - ln.x1, ln.y2 - ln.y1) <= 8.0
    ]
    if len(short) < 2:
        return

    # Process longer fragments first and use a small midpoint hash to avoid a
    # quadratic scan over the thousands of primitives in a real drawing.
    short.sort(key=lambda item: item[1], reverse=True)
    cell = 8.0
    buckets: dict[tuple[int, int], list[int]] = {}
    removed = np.zeros(len(lines), dtype=bool)

    for idx, length in short:
        if removed[idx]:
            continue
        ln = lines[idx]
        dx = ln.x2 - ln.x1
        dy = ln.y2 - ln.y1
        tx, ty = dx / length, dy / length
        nx, ny = -ty, tx
        angle = math.atan2(dy, dx) % math.pi
        mx = 0.5 * (ln.x1 + ln.x2)
        my = 0.5 * (ln.y1 + ln.y2)
        bx, by = math.floor(mx / cell), math.floor(my / cell)

        duplicate = False
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                for other_idx in buckets.get((bx + ox, by + oy), ()):
                    if removed[other_idx]:
                        continue
                    other = lines[other_idx]
                    other_dx = other.x2 - other.x1
                    other_dy = other.y2 - other.y1
                    other_len = math.hypot(other_dx, other_dy)
                    other_angle = math.atan2(other_dy, other_dx) % math.pi
                    angle_diff = abs(angle - other_angle)
                    angle_diff = min(angle_diff, math.pi - angle_diff)
                    if angle_diff > math.radians(2.0):
                        continue
                    normal_1 = (other.x1 - ln.x1) * nx + (other.y1 - ln.y1) * ny
                    normal_2 = (other.x2 - ln.x1) * nx + (other.y2 - ln.y1) * ny
                    if max(abs(normal_1), abs(normal_2)) > 1.25:
                        continue
                    a = (other.x1 - ln.x1) * tx + (other.y1 - ln.y1) * ty
                    b = (other.x2 - ln.x1) * tx + (other.y2 - ln.y1) * ty
                    overlap = min(length, max(a, b)) - max(0.0, min(a, b))
                    if overlap >= 0.8 * min(length, other_len):
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                break
        if duplicate:
            removed[idx] = True
            continue
        buckets.setdefault((bx, by), []).append(idx)

    if removed.any():
        lines[:] = [ln for idx, ln in enumerate(lines) if not removed[idx]]


def _recover_dominant_direction_lines(
    lines: list[LinePrimitive], ink: np.ndarray, skel: np.ndarray, families: Sequence[float],
) -> None:
    """Recover supported oblique lines and their orthogonals from original ink."""
    if not families or not ink.any():
        return
    y, x = np.nonzero(ink)
    ridges = []
    for angle in families:
        slope = math.tan(math.radians(angle if angle <= 45 else angle - 90))
        for transposed in (False, True):
            mask, support = (ink.T, skel.T) if transposed else (ink, skel)
            major, minor = (y, x) if transposed else (x, y)
            tangent = -slope if transposed else slope
            runs = _project_ink_runs(major, minor, mask.shape[1], tangent)
            for row, start, end in runs.tolist():
                fit = _fit_ink_ridge(mask, support, tangent, row, start, end)
                if fit is not None:
                    x1, y1, x2, y2 = fit
                    ridges.append((y1, x1, y2, x2) if transposed else fit)
    _replace_covered_lines(lines, ridges)


def _mark_dashed_collinear_lines(lines: list[LinePrimitive]) -> None:
    """Flag collinear runs of short segments separated by periodic gaps as `is_dashed=True`."""
    short_indices = [
        i
        for i, ln in enumerate(lines)
        if 6.0 <= math.hypot(ln.x2 - ln.x1, ln.y2 - ln.y1) <= 45.0
    ]
    if len(short_indices) < 3:
        return

    # Precompute orientation unit vector, normal offset, and tangent projection.
    meta: list[tuple[int, float, float, float, float, float, float]] = []
    for idx in short_indices:
        ln = lines[idx]
        dx = ln.x2 - ln.x1
        dy = ln.y2 - ln.y1
        ang = math.atan2(dy, dx)
        # Fold angle into [0, pi)
        if ang < 0.0:
            ang += math.pi
        if ang >= math.pi:
            ang -= math.pi
        tx = math.cos(ang)
        ty = math.sin(ang)
        nx = -ty
        ny = tx
        mx = 0.5 * (ln.x1 + ln.x2)
        my = 0.5 * (ln.y1 + ln.y2)
        d_norm = mx * nx + my * ny
        t1 = ln.x1 * tx + ln.y1 * ty
        t2 = ln.x2 * tx + ln.y2 * ty
        meta.append((idx, ang, tx, ty, d_norm, min(t1, t2), max(t1, t2)))

    # Cluster into collinear groups (angle diff <= 3.5 deg, perpendicular offset <= 2.5px).
    angle_tol = math.radians(3.5)
    used = [False] * len(meta)
    for i in range(len(meta)):
        if used[i]:
            continue
        used[i] = True
        idx_i, ang_i, tx_i, ty_i, _, _, _ = meta[i]
        nx_i, ny_i = -ty_i, tx_i
        # Recompute anchor normal offset for seed segment
        l0 = lines[idx_i]
        m0x = 0.5 * (l0.x1 + l0.x2)
        m0y = 0.5 * (l0.y1 + l0.y2)
        d0 = m0x * nx_i + m0y * ny_i

        group = [i]
        for j in range(i + 1, len(meta)):
            if used[j]:
                continue
            idx_j, ang_j, _, _, _, _, _ = meta[j]
            da = abs(ang_i - ang_j)
            da = min(da, math.pi - da)
            if da > angle_tol:
                continue
            lj = lines[idx_j]
            mjx = 0.5 * (lj.x1 + lj.x2)
            mjy = 0.5 * (lj.y1 + lj.y2)
            dj = mjx * nx_i + mjy * ny_i
            if abs(dj - d0) <= 2.5:
                used[j] = True
                group.append(j)

        if len(group) < 3:
            continue

        # Project all segments in group onto the seed tangent axis.
        intervals: list[tuple[float, float, int]] = []
        for g_pos in group:
            s_idx = meta[g_pos][0]
            ls = lines[s_idx]
            t1 = ls.x1 * tx_i + ls.y1 * ty_i
            t2 = ls.x2 * tx_i + ls.y2 * ty_i
            intervals.append((min(t1, t2), max(t1, t2), s_idx))
        intervals.sort(key=lambda item: item[0])

        # Find contiguous runs with periodic gaps in [5.0, 26.0] px.
        run_start = 0
        while run_start < len(intervals):
            run_end = run_start
            gaps: list[float] = []
            while run_end + 1 < len(intervals):
                gap = intervals[run_end + 1][0] - intervals[run_end][1]
                if 5.0 <= gap <= 26.0:
                    gaps.append(gap)
                    run_end += 1
                else:
                    break
            run_len = run_end - run_start + 1
            if run_len >= 3 and gaps:
                med_gap = float(np.median(gaps))
                spread = max(gaps) - min(gaps)
                if spread <= max(6.0, 0.75 * med_gap):
                    for k in range(run_start, run_end + 1):
                        lines[intervals[k][2]].is_dashed = True
            run_start = run_end + 1


def _try_cocircular_stub(
    pts: np.ndarray,
    min_r: float = _MIN_ARC_RADIUS,
) -> _ArcCandidate | None:
    """Detect short curved fragments (< 35 deg) that may belong to a circle cut by lines."""
    model = _fit_arc_model(pts, min_r, max_r=300.0, min_span_deg=10.0, max_span_deg=35.0)
    if model is None:
        return None
    cx, cy, r, angles = model
    arc = _project_arc(pts, cx, cy, r, float(angles[-1] - angles[0]), stroke_width=1.5)
    if arc is None:
        return None
    return pts, cx, cy, r, arc


def _refine_line_endpoint(
    point: np.ndarray,
    tangent: np.ndarray,
    inward: float,
    ink: np.ndarray,
) -> np.ndarray:
    """Use a local +/-2.5px lateral ink centroid to correct skeleton bias."""
    h, w = ink.shape
    x0, y0 = float(point[0]), float(point[1])
    radius = 5
    xa, xb = max(0, int(math.floor(x0)) - radius), min(w, int(math.floor(x0)) + radius + 1)
    ya, yb = max(0, int(math.floor(y0)) - radius), min(h, int(math.floor(y0)) + radius + 1)
    yy, xx = np.nonzero(ink[ya:yb, xa:xb])
    if len(xx) < 2:
        return point
    coords = np.column_stack((xx.astype(np.float64) + xa, yy.astype(np.float64) + ya))
    rel = coords - point
    normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
    along = rel @ tangent
    lateral = rel @ normal
    keep = (inward * along >= -1.5) & (inward * along <= 4.5) & (np.abs(lateral) <= 2.5)
    # Check continuity in each column or row before pooling normal offsets.
    # Projecting the whole strip at once can hide gaps between sloped strokes.
    vertical = abs(normal[1]) >= abs(normal[0])
    axis = int(vertical)
    offsets = lateral[keep]
    centers = coords[keep]
    centers[:, axis] = np.rint(centers[:, axis] - offsets / normal[axis])
    shift, width = _ink_runs(ink, centers[:, 0], centers[:, 1], vertical)
    distance = coords[keep, axis] - centers[:, axis] - shift
    offsets = offsets[np.abs(distance) < width * 0.5]
    if offsets.size < 2:
        return point
    offset = float(np.mean(offsets))
    if not math.isfinite(offset):
        return point
    return point + normal * float(np.clip(offset, -2.5, 2.5))


def _emit_lines_from_chain(
    pts: np.ndarray,
    out_lines: list[LinePrimitive],
    rdp_epsilon: float = 1.6,
    min_len: float = 4.5,
    ink: np.ndarray | None = None,
) -> None:
    """Simplify a chain via RDP and emit non-tiny LinePrimitives."""
    simp = _rdp(pts, epsilon=rdp_epsilon)
    for k in range(len(simp) - 1):
        x1, y1 = float(simp[k, 0]), float(simp[k, 1])
        x2, y2 = float(simp[k + 1, 0]), float(simp[k + 1, 1])
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_len:
            continue
        if ink is not None and np.ndim(ink) == 2:
            tangent = np.array([(x2 - x1) / length, (y2 - y1) / length], dtype=np.float64)
            p0 = _refine_line_endpoint(np.array((x1, y1)), tangent, 1.0, ink)
            p1 = _refine_line_endpoint(np.array((x2, y2)), tangent, -1.0, ink)
            x1, y1 = float(p0[0]), float(p0[1])
            x2, y2 = float(p1[0]), float(p1[1])
        out_lines.append(LinePrimitive(x1=x1, y1=y1, x2=x2, y2=y2))


def _is_full_circle(pts: np.ndarray, closed: bool) -> tuple[float, float, float] | None:
    """Check if a closed or near-closed chain is a clean full circle."""
    if len(pts) < 8:
        return None
    end_gap = float(math.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]))
    if not closed and end_gap > 6.0:
        return None

    # Reject polygons/door-boxes that exhibit prominent sharp corners.
    # Tiny raster circles have only a few samples per revolution.  A shorter
    # turning window avoids labelling their uniform curvature as polygon
    # vertices while preserving the sharp-corner rejection itself.
    corner_window = 2 if len(pts) <= 24 else 5
    corners = _detect_sharp_corners(
        pts, closed=closed, window=corner_window, angle_thresh_deg=45.0, min_prominence_deg=22.0
    )
    if len(corners) >= 2:
        return None

    work = pts[:-1] if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]) else pts
    fit = _fit_circle_geometric(work)
    if fit is None:
        return None
    cx, cy, r, rms = fit
    small_circle = 1.5 <= r < 5.0
    if not ((1.5 if small_circle else 5.0) <= r <= 300.0):
        return None
    if not _radial_fit_ok(work, cx, cy, r, rms):
        return None
    cov = _angular_coverage_deg(work, cx, cy)
    if cov < (330.0 if small_circle else 310.0):
        return None
    return cx, cy, r


def extract_geometric_primitives(
    artifacts: PreprocessArtifacts,
) -> tuple[list[LinePrimitive], list[ArcPrimitive], list[CirclePrimitive]]:
    """Extract lines, constant-radius circular arcs, and circles from preprocessed masks."""
    graphic_mask = np.asarray(artifacts.graphic_mask, dtype=bool)
    if graphic_mask.ndim != 2:
        return [], [], []

    raw_ink = np.asarray(artifacts.ink_mask, dtype=bool)
    ink = _profile_ink(raw_ink, artifacts.gray)
    max_radius = 2.0 * math.hypot(*graphic_mask.shape)
    skel = skeletonize_zhang_suen(graphic_mask)

    chains = _trace_chains(skel)
    lines: list[LinePrimitive] = []
    circles: list[CirclePrimitive] = []

    # Candidate circular arcs/stubs queued for co-circular full-circle merging.
    arc_candidates: list[_ArcCandidate] = []

    for pts, closed in chains:
        if len(pts) < 2:
            continue

        # 1. Check standalone / near-closed full circle BEFORE corner splitting
        #    (small circles can show uniform curvature near 40 deg).
        circ = _is_full_circle(pts, closed)
        if circ is not None:
            cx, cy, r = circ
            circles.append(CirclePrimitive(cx=cx, cy=cy, r=r))
            skel[pts[:, 1].astype(np.intp), pts[:, 0].astype(np.intp)] = False
            continue

        # Fit the unsplit chain once.  Raster corner scoring can mark a few
        # samples on a genuine arc as sharp, and fitting before that split
        # preserves the continuous circular path when the global model passes.
        whole_arc = _try_fit_arc(pts, max_r=max_radius)
        if whole_arc is not None:
            arc, cx, cy, r, _ = whole_arc
            arc_candidates.append((pts, cx, cy, r, arc))
            continue

        # 2. Split composite loops (e.g., hollow rectangle, door pie) and sharp-corner chains.
        corners = _detect_sharp_corners(
            pts, closed=closed, window=5, angle_thresh_deg=40.0, min_prominence_deg=16.0
        )
        sub_chains = _split_chain_at_corners(pts, closed=closed, corners=corners)

        for sub_pts, sub_closed in sub_chains:
            if len(sub_pts) < 2:
                continue
            if sub_closed:
                sub_circ = _is_full_circle(sub_pts, True)
                if sub_circ is not None:
                    cx, cy, r = sub_circ
                    circles.append(CirclePrimitive(cx=cx, cy=cy, r=r))
                    skel[sub_pts[:, 1].astype(np.intp), sub_pts[:, 0].astype(np.intp)] = False
                    continue

            # 3. Allow centers far outside the drawing for shallow structural arcs.
            arc_res = _try_fit_arc(sub_pts, max_r=max_radius)
            if arc_res is not None:
                arc, cx, cy, r, _ = arc_res
                arc_candidates.append((sub_pts, cx, cy, r, arc))
                continue

            # 4. Also check short curved stubs that might merge with sibling arcs into a circle.
            stub = _try_cocircular_stub(sub_pts)
            if stub is not None:
                arc_candidates.append(stub)
                continue

            # 5. Otherwise extract straight line segments via RDP.
            _emit_lines_from_chain(sub_pts, out_lines=lines, ink=raw_ink)

    directions = _dominant_directions(lines, skel)
    merged_circles, remaining_arcs, consumed = _merge_cocircular_candidates(
        arc_candidates, artifacts=artifacts, skel=skel, directions=directions,
    )
    circles.extend(merged_circles)
    consumed_set = set(consumed)
    for idx, (spts, *_) in enumerate(arc_candidates):
        if idx in consumed_set:
            skel[spts[:, 1].astype(np.intp), spts[:, 0].astype(np.intp)] = False
        else:
            _emit_lines_from_chain(spts, out_lines=lines, ink=raw_ink)

    _recover_dominant_direction_lines(lines, ink, skel, directions)
    _remove_duplicate_micro_fragments(lines)
    _add_small_rings(artifacts.small_rings, circles, remaining_arcs)
    _measure_ink_widths(ink, lines, remaining_arcs, circles)

    # Detect dashed collinear runs of short segments.
    _mark_dashed_collinear_lines(lines)

    return lines, remaining_arcs, circles


__all__ = [
    "extract_geometric_primitives",
    "skeletonize_zhang_suen",
    "svg_arc_midpoint",
]
