"""Topological refinement, angle snapping, deduplication, and corner junction closure."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from png2svg.contracts import ArcPrimitive, CirclePrimitive, LinePrimitive
from png2svg.geometry import supported_tip_lengths, svg_arc_midpoint

if TYPE_CHECKING:
    from png2svg.contracts import TopologyContext

_CELL = 32.0
_DIAGONAL = 1.0 / math.sqrt(2.0)


def _line_len(ln: LinePrimitive) -> float:
    return math.hypot(ln.x2 - ln.x1, ln.y2 - ln.y1)


def _line_angle_mod_pi(ln: LinePrimitive) -> float:
    ang = math.atan2(ln.y2 - ln.y1, ln.x2 - ln.x1)
    if ang < 0.0:
        ang += math.pi
    if ang >= math.pi:
        ang -= math.pi
    return ang


def _angle_diff_mod_pi(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _snap_line_angle(
    ln: LinePrimitive,
    ortho_tol_deg: float = 2.2,
    diag_tol_deg: float = 1.8,
    min_len: float = 12.0,
    snap_angles_rad: tuple[float, ...] = (),
) -> None:
    """Rotate about the midpoint only if both endpoints move at most 0.90 px."""
    length = _line_len(ln)
    if length < min_len:
        return

    angle = _line_angle_mod_pi(ln)
    step = math.pi / 4
    nearest = round(angle / step)
    delta = abs(angle - nearest * step)
    tol_rad = math.radians(diag_tol_deg if nearest % 2 else ortho_tol_deg)
    target = None
    for extra in snap_angles_rad:
        diff = _angle_diff_mod_pi(angle, extra)
        if diff < delta:
            target, delta = extra, diff
            tol_rad = math.radians(ortho_tol_deg)

    # The chord swept by either endpoint is length * sin(delta / 2).
    max_delta_rad = min(tol_rad, 2.0 * math.asin(min(1.0, 0.90 / max(length, 1.0))))
    if delta > max_delta_rad:
        return
    if target is not None:
        ux, uy = math.cos(target), math.sin(target)
    elif nearest == 2:
        ux, uy = 0.0, 1.0
    elif nearest % 2:
        ux, uy = (_DIAGONAL if nearest == 1 else -_DIAGONAL), _DIAGONAL
    else:
        ux, uy = 1.0, 0.0

    mx = 0.5 * (ln.x1 + ln.x2)
    my = 0.5 * (ln.y1 + ln.y2)
    half = 0.5 * length
    if (ln.x2 - ln.x1) * ux + (ln.y2 - ln.y1) * uy < 0.0:
        half = -half
    ln.x1, ln.y1 = mx - ux * half, my - uy * half
    ln.x2, ln.y2 = mx + ux * half, my + uy * half


def _snap_angles(lines: list[LinePrimitive], snap_angles_rad: tuple[float, ...] = ()) -> None:
    """Normalize extra directions once per drawing before applying the endpoint cap."""
    targets = tuple(angle % math.pi for angle in snap_angles_rad)
    for ln in lines:
        _snap_line_angle(ln, snap_angles_rad=targets)


def _point_to_line_dist(px: float, py: float, ln: LinePrimitive) -> float:
    dx = ln.x2 - ln.x1
    dy = ln.y2 - ln.y1
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return math.hypot(px - ln.x1, py - ln.y1)
    return abs((px - ln.x1) * dy - (py - ln.y1) * dx) / length


def _keep_widest_ink(
    kept: LinePrimitive | ArcPrimitive | CirclePrimitive,
    other: LinePrimitive | ArcPrimitive | CirclePrimitive,
) -> None:
    if other.ink_width is not None and (kept.ink_width is None or other.ink_width > kept.ink_width):
        kept.ink_width = other.ink_width


def _mask_value(mask: object | None, x: float, y: float) -> bool:
    """Read a raster mask at the nearest pixel without requiring NumPy at import time."""
    if mask is None:
        return False
    shape = getattr(mask, "shape", None)
    if shape is None or len(shape) < 2:
        return False
    ix, iy = round(x), round(y)
    if ix < 0 or iy < 0 or iy >= int(shape[0]) or ix >= int(shape[1]):
        return False
    return bool(mask[iy, ix])


def _mask_neighborhood_value(mask: object | None, x: float, y: float, radius: float) -> bool:
    if mask is None:
        return False
    reach = max(0, math.ceil(radius))
    for iy in range(round(y) - reach, round(y) + reach + 1):
        for ix in range(round(x) - reach, round(x) + reach + 1):
            if _mask_value(mask, ix, iy):
                return True
    return False


def _sample_segment_fraction(
    mask: object | None,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    radius: float = 0.0,
    spacing: float = 0.5,
) -> float:
    if mask is None:
        return 0.0
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 1e-9:
        return 1.0 if _mask_neighborhood_value(mask, x1, y1, radius) else 0.0
    count = max(1, math.ceil(length / max(spacing, 0.1)))
    hits = 0
    for i in range(count):
        t = (i + 0.5) / count
        if _mask_neighborhood_value(mask, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, radius):
            hits += 1
    return hits / count


def _point_to_segment_dist(px: float, py: float, ln: LinePrimitive) -> float:
    dx = ln.x2 - ln.x1
    dy = ln.y2 - ln.y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return math.hypot(px - ln.x1, py - ln.y1)
    t = ((px - ln.x1) * dx + (py - ln.y1) * dy) / length_sq
    t = _clamp(t, 0.0, 1.0)
    return math.hypot(px - (ln.x1 + t * dx), py - (ln.y1 + t * dy))


def _dedupe_circles(circles: list[CirclePrimitive]) -> list[CirclePrimitive]:
    """Scale both distance thresholds to the smaller ring below a 10 px radius."""
    ordered = sorted(circles, key=lambda c: (-c.confidence, -c.r))
    kept: list[CirclePrimitive] = []
    for c in ordered:
        if c.r < 3.0 or not (math.isfinite(c.cx) and math.isfinite(c.cy) and math.isfinite(c.r)):
            continue
        is_dup = False
        for k in kept:
            r_min = min(c.r, k.r)
            tol = 0.35 * r_min if r_min < 10.0 else 2.5
            if abs(c.r - k.r) <= tol and math.hypot(c.cx - k.cx, c.cy - k.cy) <= tol:
                _keep_widest_ink(k, c)
                is_dup = True
                break
        if not is_dup:
            kept.append(c)
    return kept


def _dedupe_arcs(
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
) -> list[ArcPrimitive]:
    """Deduplicate overlapping arcs and drop arcs already represented by a full circle."""
    ordered = sorted(arcs, key=lambda a: (-a.confidence, -a.rx))
    kept: list[ArcPrimitive] = []

    def _arc_center_and_mid(a: ArcPrimitive) -> tuple[float, float, float, float]:
        res = svg_arc_midpoint(a.x1, a.y1, a.rx, a.large_arc, a.sweep, a.x2, a.y2)
        if res is not None:
            mx, my, cx, cy = res
            return cx, cy, mx, my
        return a.cx, a.cy, 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)

    kept_meta: list[tuple[float, float, float, float]] = []

    for a in ordered:
        if a.rx < 1.25 or not (
            math.isfinite(a.x1)
            and math.isfinite(a.y1)
            and math.isfinite(a.x2)
            and math.isfinite(a.y2)
            and math.isfinite(a.rx)
        ):
            continue
        if math.hypot(a.x2 - a.x1, a.y2 - a.y1) < 1.5 and a.large_arc == 0:
            continue

        cx, cy, mx, my = _arc_center_and_mid(a)
        a.cx = cx
        a.cy = cy

        # Drop if redundant with a kept full circle.
        covered_by_circle = False
        for c in circles:
            if math.hypot(cx - c.cx, cy - c.cy) <= 2.5 and abs(a.rx - c.r) <= 2.5:
                _keep_widest_ink(c, a)
                covered_by_circle = True
                break
        if covered_by_circle:
            continue

        is_dup = False
        for k, (kcx, kcy, kmx, kmy) in zip(kept, kept_meta):
            if math.hypot(cx - kcx, cy - kcy) > 2.5 or abs(a.rx - k.rx) > 2.5:
                continue
            d_fwd = math.hypot(a.x1 - k.x1, a.y1 - k.y1) + math.hypot(a.x2 - k.x2, a.y2 - k.y2)
            d_rev = math.hypot(a.x1 - k.x2, a.y1 - k.y2) + math.hypot(a.x2 - k.x1, a.y2 - k.y1)
            d_mid = math.hypot(mx - kmx, my - kmy)
            if min(d_fwd, d_rev) <= 8.0 and d_mid <= 3.0:
                _keep_widest_ink(k, a)
                is_dup = True
                break
        if not is_dup:
            kept.append(a)
            kept_meta.append((cx, cy, mx, my))
    return kept


def _line_cells(ln: LinePrimitive, pad: float = 0.0) -> Iterator[tuple[int, int]]:
    """Cover the segment and its padding, including interiors and negative coordinates."""
    left, right = (ln.x1, ln.x2) if ln.x1 <= ln.x2 else (ln.x2, ln.x1)
    top, bottom = (ln.y1, ln.y2) if ln.y1 <= ln.y2 else (ln.y2, ln.y1)
    x0, x1 = math.floor((left - pad) / _CELL), math.floor((right + pad) / _CELL)
    y0, y1 = math.floor((top - pad) / _CELL), math.floor((bottom + pad) / _CELL)
    if x0 == x1 and y0 == y1:
        yield x0, y0
        return
    if right - left < 2 * _CELL or bottom - top < 2 * _CELL:
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                yield x, y
        return

    # For long diagonals, intersect each padded column with the supporting
    # line. This avoids filling a potentially canvas-sized bounding box.
    slope = (ln.y2 - ln.y1) / (ln.x2 - ln.x1)
    reach = (_CELL * 0.5 + pad) * abs(slope) + pad
    for x in range(x0, x1 + 1):
        mid = ln.y1 + ((x + 0.5) * _CELL - ln.x1) * slope
        lo = max(y0, math.floor((mid - reach) / _CELL))
        hi = min(y1, math.floor((mid + reach) / _CELL))
        for y in range(lo, hi + 1):
            yield x, y


class _LineGrid:
    """A 32 px spatial hash per orientation bucket, with circular neighbors."""

    def __init__(self, angle_tol: float) -> None:
        # Center a bin on zero. A bin wider than twice the tolerance means
        # any query spans at most two bins, often just one for CAD axes.
        radius = angle_tol + 1e-12
        count = max(1, int(math.pi / (2 * max(radius, math.pi / 180))))
        self.scale = count / math.pi
        self.radius = radius * self.scale
        self.grids: list[dict[tuple[int, int], list[int]]] = [{} for _ in range(count)]

    def add(self, index: int, ln: LinePrimitive, angle: float, pad: float = 0.0) -> None:
        grid = self.grids[int(angle * self.scale + 0.5) % len(self.grids)]
        for cell in _line_cells(ln, pad):
            grid.setdefault(cell, []).append(index)

    def query(self, angle: float, cells: Iterable[tuple[int, int]]) -> set[int]:
        center = angle * self.scale + 0.5
        first = self.grids[math.floor(center - self.radius) % len(self.grids)]
        last = self.grids[math.floor(center + self.radius) % len(self.grids)]
        indices: set[int] = set()
        for cell in cells:
            if hits := first.get(cell):
                indices.update(hits)
            if first is not last and (hits := last.get(cell)):
                indices.update(hits)
        return indices


def _merge_collinear_lines(
    lines: list[LinePrimitive],
    angle_tol_deg: float = 2.2,
    perp_tol: float = 1.8,
    max_gap: float = 3.5,
    *,
    _merge_guard: object | None = None,
) -> list[LinePrimitive]:
    """Merge touching or micro-gap (<= 3.5px) collinear line segments.

    Query the growing base after each merge, preserving the greedy angle order.
    """
    n = len(lines)
    if n < 2:
        return list(lines)

    angle_tol = math.radians(angle_tol_deg)

    def _pack(ln: LinePrimitive):
        return (
            ln,
            _line_angle_mod_pi(ln),
            _line_len(ln),
            min(ln.x1, ln.x2),
            max(ln.x1, ln.x2),
            min(ln.y1, ln.y2),
            max(ln.y1, ln.y2),
        )

    items = [item for item in map(_pack, lines) if item[2] >= 1e-6]
    items.sort(key=lambda it: it[1])
    grid = _LineGrid(angle_tol)
    for i, item in enumerate(items):
        grid.add(i, item[0], item[1])
    used = [False] * len(items)
    pad = max_gap + perp_tol + 0.5
    out: list[LinePrimitive] = []

    for i, base_it in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        candidates = grid.query(base_it[1], _line_cells(base_it[0], pad))

        while True:
            base, ang_i, len_i, bminx, bmaxx, bminy, bmaxy = base_it
            tx = (base.x2 - base.x1) / len_i
            ty = (base.y2 - base.y1) / len_i
            if ty < 0.0 or (ty == 0.0 and tx < 0.0):
                tx, ty = -tx, -ty
            nx, ny = -ty, tx
            ox = 0.5 * (base.x1 + base.x2)
            oy = 0.5 * (base.y1 + base.y2)
            b_t1 = (base.x1 - ox) * tx + (base.y1 - oy) * ty
            b_t2 = (base.x2 - ox) * tx + (base.y2 - oy) * ty
            b_lo, b_hi = (b_t1, b_t2) if b_t1 <= b_t2 else (b_t2, b_t1)
            q_minx, q_maxx = bminx - pad, bmaxx + pad
            q_miny, q_maxy = bminy - pad, bmaxy + pad

            # All earlier bases are consumed. Scan forward, then visit the
            # wrapped tail in descending order, just as in the full angle scan.
            ordered = sorted(candidates)
            if ang_i <= angle_tol:
                tail = len(ordered)
                while tail and items[ordered[tail - 1]][1] - ang_i > angle_tol:
                    tail -= 1
                if tail < len(ordered):
                    ordered[tail:] = reversed(ordered[tail:])
            for j in ordered:
                if used[j]:
                    candidates.remove(j)
                    continue
                cand, cand_angle, len_j, left, right, top, bottom = items[j]
                if right < q_minx or left > q_maxx or bottom < q_miny or top > q_maxy:
                    continue
                d_ang = abs(ang_i - cand_angle)
                if d_ang > math.pi * 0.5:
                    d_ang = math.pi - d_ang
                if d_ang > angle_tol:
                    continue

                c_d1 = (cand.x1 - ox) * nx + (cand.y1 - oy) * ny
                if abs(c_d1) > perp_tol:
                    continue
                c_d2 = (cand.x2 - ox) * nx + (cand.y2 - oy) * ny
                if abs(c_d2) > perp_tol:
                    continue

                c_t1 = (cand.x1 - ox) * tx + (cand.y1 - oy) * ty
                c_t2 = (cand.x2 - ox) * tx + (cand.y2 - oy) * ty
                c_lo, c_hi = (c_t1, c_t2) if c_t1 <= c_t2 else (c_t2, c_t1)
                gap = c_lo - b_hi if c_lo > b_hi else (b_lo - c_hi if b_lo > c_hi else -1.0)
                if gap > max_gap:
                    continue
                if base.is_dashed != cand.is_dashed and gap > 0.5:
                    continue
                if _merge_guard is not None and not _merge_guard(
                    base,
                    cand,
                    gap,
                    d_ang,
                    c_d1,
                    c_d2,
                    tx,
                    ty,
                    ox,
                    oy,
                    b_lo,
                    b_hi,
                    c_lo,
                    c_hi,
                ):
                    continue

                new_lo = min(b_lo, c_lo)
                new_hi = max(b_hi, c_hi)
                w_tot = max(len_i + len_j, 1e-6)
                shift_n = (len_j * 0.5 * (c_d1 + c_d2)) / w_tot
                ink_width = base.ink_width
                if ink_width is None:
                    ink_width = cand.ink_width
                elif cand.ink_width is not None:
                    ink_width = (ink_width * len_i + cand.ink_width * len_j) / w_tot
                new_ln = LinePrimitive(
                    x1=ox + tx * new_lo + nx * shift_n,
                    y1=oy + ty * new_lo + ny * shift_n,
                    x2=ox + tx * new_hi + nx * shift_n,
                    y2=oy + ty * new_hi + ny * shift_n,
                    semantic=base.semantic or cand.semantic,
                    confidence=max(base.confidence, cand.confidence),
                    stroke_width=round((base.stroke_width * len_i + cand.stroke_width * len_j) / w_tot, 2),
                    is_dashed=base.is_dashed or cand.is_dashed,
                    ink_width=ink_width,
                )
                base_it = _pack(new_ln)
                used[j] = True
                # For an exactly horizontal or vertical run, the two padded
                # boxes overlap across the gap and cover the merged box. Only
                # query the added piece, even for a chain thousands of cells long.
                if (
                    base.y1 == base.y2 == cand.y1 == cand.y2
                    or base.x1 == base.x2 == cand.x1 == cand.x2
                ):
                    candidates.update(grid.query(ang_i, _line_cells(cand, pad)))
                    candidates.remove(j)
                else:
                    candidates = grid.query(base_it[1], _line_cells(new_ln, pad))
                break
            else:
                break

        out.append(base)

    return out


def _context_intersection_fraction(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    base: LinePrimitive,
    cand: LinePrimitive,
    lines: list[LinePrimitive],
    *,
    radius: float = 2.0,
) -> float:
    """Estimate how much of a gap lies in a nearby non-parallel junction."""
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 1e-9:
        return 0.0
    count = max(1, math.ceil(length / 0.5))
    covered = 0
    gap_left = min(x1, x2) - radius
    gap_right = max(x1, x2) + radius
    gap_top = min(y1, y2) - radius
    gap_bottom = max(y1, y2) + radius
    for i in range(count):
        t = (i + 0.5) / count
        px = x1 + (x2 - x1) * t
        py = y1 + (y2 - y1) * t
        for other in lines:
            if other is base or other is cand:
                continue
            if (
                max(other.x1, other.x2) < gap_left
                or min(other.x1, other.x2) > gap_right
                or max(other.y1, other.y2) < gap_top
                or min(other.y1, other.y2) > gap_bottom
            ):
                continue
            if _angle_diff_mod_pi(_line_angle_mod_pi(base), _line_angle_mod_pi(other)) <= math.radians(15.0):
                continue
            if _point_to_segment_dist(px, py, other) <= radius:
                covered += 1
                break
    return covered / count


def _context_periodic_gap(
    base: LinePrimitive,
    cand: LinePrimitive,
    gap: float,
    tx: float,
    ty: float,
    ox: float,
    oy: float,
    lines: list[LinePrimitive],
) -> bool:
    """Recognize repeated same-direction fragment spacing before joining a gap."""
    if gap <= 0.5:
        return False
    base_len = _line_len(base)
    cand_len = _line_len(cand)
    intervals: list[tuple[float, float, float]] = []
    for ln in lines:
        if ln is base or ln is cand:
            continue
        if _angle_diff_mod_pi(_line_angle_mod_pi(base), _line_angle_mod_pi(ln)) > math.radians(1.5):
            continue
        length = _line_len(ln)
        if length <= 1e-9:
            continue
        if not (0.5 * min(base_len, cand_len) <= length <= 1.8 * max(base_len, cand_len)):
            continue
        t1 = (ln.x1 - ox) * tx + (ln.y1 - oy) * ty
        t2 = (ln.x2 - ox) * tx + (ln.y2 - oy) * ty
        intervals.append((min(t1, t2), max(t1, t2), length))

    b1 = (base.x1 - ox) * tx + (base.y1 - oy) * ty
    b2 = (base.x2 - ox) * tx + (base.y2 - oy) * ty
    c1 = (cand.x1 - ox) * tx + (cand.y1 - oy) * ty
    c2 = (cand.x2 - ox) * tx + (cand.y2 - oy) * ty
    intervals.append((min(b1, b2), max(b1, b2), base_len))
    intervals.append((min(c1, c2), max(c1, c2), cand_len))
    if len(intervals) < 3:
        return False
    intervals.sort(key=lambda item: item[0])
    gaps = [
        intervals[i + 1][0] - intervals[i][1]
        for i in range(len(intervals) - 1)
        if intervals[i + 1][0] - intervals[i][1] > 0.5
    ]
    if len(gaps) < 2:
        return False
    median = sorted(gaps)[len(gaps) // 2]
    return abs(gap - median) <= max(0.75, 0.35 * median)


def _context_merge_allowed(
    base: LinePrimitive,
    cand: LinePrimitive,
    gap: float,
    d_ang: float,
    c_d1: float,
    c_d2: float,
    tx: float,
    ty: float,
    ox: float,
    oy: float,
    b_lo: float,
    b_hi: float,
    c_lo: float,
    c_hi: float,
    *,
    context: object,
    source_lines: list[LinePrimitive],
) -> bool:
    """Apply raster evidence to a prospective collinear merge."""
    ink_mask = getattr(context, "ink_mask", None)
    text_mask = getattr(context, "text_mask", None)
    hard_stop_mask = getattr(context, "hard_stop_mask", None)

    if gap > 0.5 and (base.is_dashed or cand.is_dashed):
        # Dashed fragments are a deliberate segmentation signal in evidence mode.
        return False
    if _context_periodic_gap(base, cand, gap, tx, ty, ox, oy, source_lines):
        return False

    if gap <= 0.0:
        return d_ang <= math.radians(0.75) and max(abs(c_d1), abs(c_d2)) <= 0.75

    if gap <= 1.25:
        if d_ang > math.radians(0.75) or max(abs(c_d1), abs(c_d2)) > 0.75:
            return False
        if _sample_segment_fraction(
            hard_stop_mask,
            ox + tx * b_hi,
            oy + ty * b_hi,
            ox + tx * c_lo,
            oy + ty * c_lo,
            radius=0.75,
        ) > 0.0:
            return False
        stroke_radius = max(0.5, min(1.5, 0.5 * max(base.stroke_width, cand.stroke_width)))
        return _sample_segment_fraction(
            ink_mask,
            ox + tx * b_hi,
            oy + ty * b_hi,
            ox + tx * c_lo,
            oy + ty * c_lo,
            radius=stroke_radius,
        ) >= 0.92

    if gap > 5.0:
        return False
    if _sample_segment_fraction(
        hard_stop_mask,
        ox + tx * b_hi,
        oy + ty * b_hi,
        ox + tx * c_lo,
        oy + ty * c_lo,
        radius=0.75,
    ) > 0.0:
        return False

    local_direction_ok = d_ang <= math.radians(15.0)
    strict_direction_ok = d_ang <= math.radians(1.5) and max(abs(c_d1), abs(c_d2)) <= 1.2
    if not (strict_direction_ok or local_direction_ok):
        return False
    text_fraction = _sample_segment_fraction(
        text_mask,
        ox + tx * b_hi,
        oy + ty * b_hi,
        ox + tx * c_lo,
        oy + ty * c_lo,
        radius=2.0,
    )
    junction_fraction = _context_intersection_fraction(
        ox + tx * b_hi,
        oy + ty * b_hi,
        ox + tx * c_lo,
        oy + ty * c_lo,
        base,
        cand,
        source_lines,
    )
    return max(text_fraction, junction_fraction) >= 0.75


def _dedupe_overlapping_lines(
    lines: list[LinePrimitive],
    angle_tol_deg: float = 2.2,
    perp_tol: float = 2.0,
    overlap_ratio: float = 0.85,
) -> list[LinePrimitive]:
    """Remove duplicate or nearly wholly contained overlapping collinear segments."""
    angle_tol = math.radians(angle_tol_deg)
    grid = _LineGrid(angle_tol)
    # Only the midpoint is constrained in this pass. At either end the
    # normal offset from the kept segment can grow by half the length * sin(d).
    drift = 0.5 * math.sin(min(angle_tol, math.pi / 2))
    shortest_kept = math.inf
    ordered = sorted(lines, key=lambda ln: (-ln.confidence, -_line_len(ln)))
    kept: list[LinePrimitive] = []
    kept_meta: list[tuple[float, float, float, float, float, float, float, float]] = []

    for ln in ordered:
        len_l = _line_len(ln)
        if len_l < 1e-6:
            continue
        ang_l = _line_angle_mod_pi(ln)
        l_mx = 0.5 * (ln.x1 + ln.x2)
        l_my = 0.5 * (ln.y1 + ln.y2)
        lminx, lmaxx = (ln.x1, ln.x2) if ln.x1 <= ln.x2 else (ln.x2, ln.x1)
        lminy, lmaxy = (ln.y1, ln.y2) if ln.y1 <= ln.y2 else (ln.y2, ln.y1)
        is_dup = False

        # If the required overlap covers at least half the query's length,
        # its projected midpoint must fall inside the kept interval. The
        # kept grid already includes the perpendicular tolerance. A shorter
        # high-confidence segment may instead match near either end.
        cells: Iterable[tuple[int, int]]
        if overlap_ratio * min(len_l, shortest_kept) >= 0.5 * len_l:
            cells = ((math.floor(l_mx / _CELL), math.floor(l_my / _CELL)),)
        else:
            cells = _line_cells(ln, len_l * drift)
        for j in sorted(grid.query(ang_l, cells)):
            k = kept[j]
            ang_k, len_k, tx, ty, kminx, kmaxx, kminy, kmaxy = kept_meta[j]
            if (
                lmaxx < kminx - perp_tol or lminx > kmaxx + perp_tol
                or lmaxy < kminy - perp_tol or lminy > kmaxy + perp_tol
            ):
                continue
            d_ang = abs(ang_l - ang_k)
            if d_ang > math.pi * 0.5:
                d_ang = math.pi - d_ang
            if d_ang > angle_tol:
                continue
            d_mid = abs((l_mx - k.x1) * ty - (l_my - k.y1) * tx)
            if d_mid > perp_tol:
                continue
            l_t1 = (ln.x1 - k.x1) * tx + (ln.y1 - k.y1) * ty
            l_t2 = (ln.x2 - k.x1) * tx + (ln.y2 - k.y1) * ty
            l_lo, l_hi = (l_t1, l_t2) if l_t1 <= l_t2 else (l_t2, l_t1)
            ov = min(len_k, l_hi) - max(0.0, l_lo)
            if ov >= overlap_ratio * min(len_k, len_l):
                _keep_widest_ink(k, ln)
                is_dup = True
                break
        if not is_dup:
            grid.add(len(kept), ln, ang_l, perp_tol)
            shortest_kept = min(shortest_kept, len_l)
            kept.append(ln)
            tx = (ln.x2 - ln.x1) / len_l
            ty = (ln.y2 - ln.y1) / len_l
            kept_meta.append((ang_l, len_l, tx, ty, lminx, lmaxx, lminy, lmaxy))
    return kept


def _intersect_infinite_lines(
    a: LinePrimitive, b: LinePrimitive
) -> tuple[float, float] | None:
    dax = a.x2 - a.x1
    day = a.y2 - a.y1
    dbx = b.x2 - b.x1
    dby = b.y2 - b.y1
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-8:
        return None
    t = ((b.x1 - a.x1) * dby - (b.y1 - a.y1) * dbx) / denom
    return a.x1 + t * dax, a.y1 + t * day


def _snap_corners_and_tjunctions(
    lines: list[LinePrimitive],
    snap_dist: float = 3.5,
    min_angle_deg: float = 15.0,
    max_dir_shift_deg: float = 2.5,
    *,
    ink_mask: object | None = None,
) -> None:
    """Close L-corners and T-junctions within snap_dist using spatial cell hashing."""
    min_angle = math.radians(min_angle_deg)
    max_shift = math.radians(max_dir_shift_deg)
    n = len(lines)
    if n < 2:
        return

    cell = max(16.0, snap_dist * 6.0)
    angs = [_line_angle_mod_pi(ln) for ln in lines]
    lens = [_line_len(ln) for ln in lines]

    def _ep_bucket(x: float, y: float) -> tuple[int, int]:
        return math.floor(x / cell), math.floor(y / cell)

    def _ink_support_near(ln: LinePrimitive, ix: float, iy: float) -> bool:
        if ink_mask is None:
            return True
        length = _line_len(ln)
        if length <= 1e-9:
            return False
        tx = (ln.x2 - ln.x1) / length
        ty = (ln.y2 - ln.y1) / length
        span = min(3.0, 0.5 * length)
        return _sample_segment_fraction(
            ink_mask,
            ix - tx * span,
            iy - ty * span,
            ix + tx * span,
            iy + ty * span,
            radius=max(0.5, min(1.5, 0.5 * ln.stroke_width)),
        ) >= 0.5

    # Spatial index for endpoints -> list of (line_idx, endpoint_idx 0|1)
    ep_grid: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, a in enumerate(lines):
        for ea, px, py in ((0, a.x1, a.y1), (1, a.x2, a.y2)):
            ep_grid.setdefault(_ep_bucket(px, py), []).append((i, ea))

    # Pass 1: L-corners between nearby endpoints of non-parallel lines.
    for i in range(n):
        a = lines[i]
        ang_a = angs[i]
        for ea in (0, 1):
            ax, ay = (a.x1, a.y1) if ea == 0 else (a.x2, a.y2)
            bx0, by0 = _ep_bucket(ax, ay)
            best = None
            best_d = snap_dist + 1e-9
            for dx_c in (-1, 0, 1):
                for dy_c in (-1, 0, 1):
                    for j, eb in ep_grid.get((bx0 + dx_c, by0 + dy_c), ()):
                        if j <= i:
                            continue
                        b = lines[j]
                        bx, by = (b.x1, b.y1) if eb == 0 else (b.x2, b.y2)
                        if abs(ax - bx) > snap_dist or abs(ay - by) > snap_dist:
                            continue
                        d = math.hypot(ax - bx, ay - by)
                        if d > snap_dist or d <= 1e-4 or d >= best_d:
                            continue
                        d_ang = abs(ang_a - angs[j])
                        if d_ang > math.pi * 0.5:
                            d_ang = math.pi - d_ang
                        if d_ang < min_angle:
                            continue
                        best_d = d
                        best = (j, eb, bx, by)
            if best is None:
                continue
            j, eb, bx, by = best
            b = lines[j]
            inter = _intersect_infinite_lines(a, b)
            if inter is None:
                continue
            ix, iy = inter
            if math.hypot(ix - ax, iy - ay) > snap_dist or math.hypot(ix - bx, iy - by) > snap_dist:
                continue
            new_a_len = math.hypot(a.x2 - ix, a.y2 - iy) if ea == 0 else math.hypot(ix - a.x1, iy - a.y1)
            new_b_len = math.hypot(b.x2 - ix, b.y2 - iy) if eb == 0 else math.hypot(ix - b.x1, iy - b.y1)
            if new_a_len < 3.0 or new_b_len < 3.0:
                continue
            if not _ink_support_near(b, ix, iy) or not _ink_support_near(a, ix, iy):
                continue
            if ea == 0:
                a.x1, a.y1 = ix, iy
            else:
                a.x2, a.y2 = ix, iy
            if eb == 0:
                b.x1, b.y1 = ix, iy
            else:
                b.x2, b.y2 = ix, iy
            lens[i] = new_a_len
            lens[j] = new_b_len

    # Keep the original short-before-long tie order. Index long segments too,
    # so a drawing full of diagonals does not trigger a scan at every endpoint.
    seg_grid: dict[tuple[int, int], list[int]] = {}
    long_grid: dict[tuple[int, int], list[int]] = {}

    def _padded_bounds(b: LinePrimitive) -> tuple[float, float, float, float]:
        return (
            min(b.x1, b.x2) - snap_dist, max(b.x1, b.x2) + snap_dist,
            min(b.y1, b.y2) - snap_dist, max(b.y1, b.y2) + snap_dist,
        )

    bounds = [_padded_bounds(b) for b in lines]
    for j, b in enumerate(lines):
        if lens[j] < 3.0:
            continue
        left, right, top, bottom = bounds[j]
        x0, y0 = _ep_bucket(left, top)
        x1, y1 = _ep_bucket(right, bottom)
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 64:
            # A previous junction may already have moved either endpoint by snap_dist.
            for key in _line_cells(b, 2 * snap_dist + 0.5):
                long_grid.setdefault(key, []).append(j)
            continue
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                seg_grid.setdefault((cx, cy), []).append(j)

    # Pass 2: T-junctions where an endpoint of A approaches the interior of B.
    for i in range(n):
        a = lines[i]
        ang_a = angs[i]
        for ea in (0, 1):
            px, py = (a.x1, a.y1) if ea == 0 else (a.x2, a.y2)
            ox, oy = (a.x2, a.y2) if ea == 0 else (a.x1, a.y1)
            key = _ep_bucket(px, py)
            cands = seg_grid.get(key, ())
            long_lines = long_grid.get((math.floor(px / _CELL), math.floor(py / _CELL)), ())
            best_pt: tuple[float, float] | None = None
            best_d = snap_dist + 1e-9

            for src in (cands, long_lines):
                for j in src:
                    if i == j:
                        continue
                    left, right, top, bottom = bounds[j]
                    if px < left or px > right or py < top or py > bottom:
                        continue
                    d_ang = abs(ang_a - angs[j])
                    if d_ang > math.pi * 0.5:
                        d_ang = math.pi - d_ang
                    if d_ang < min_angle:
                        continue

                    b = lines[j]
                    inter = _intersect_infinite_lines(a, b)
                    if inter is None:
                        continue
                    ix, iy = inter
                    d_move = math.hypot(ix - px, iy - py)
                    if d_move > snap_dist or d_move <= 1e-4 or d_move >= best_d:
                        continue

                    len_b = lens[j]
                    tx = (b.x2 - b.x1) / len_b
                    ty = (b.y2 - b.y1) / len_b
                    proj = (ix - b.x1) * tx + (iy - b.y1) * ty
                    if not (-0.5 <= proj <= len_b + 0.5):
                        continue

                    new_ang = math.atan2(iy - oy, ix - ox)
                    if new_ang < 0.0:
                        new_ang += math.pi
                    if new_ang >= math.pi:
                        new_ang -= math.pi
                    if _angle_diff_mod_pi(ang_a, new_ang) > max_shift:
                        continue
                    if math.hypot(ix - ox, iy - oy) < 3.0:
                        continue
                    if not _ink_support_near(b, ix, iy):
                        continue

                    best_d = d_move
                    best_pt = (ix, iy)

            if best_pt is not None:
                if ea == 0:
                    a.x1, a.y1 = best_pt
                else:
                    a.x2, a.y2 = best_pt
                bounds[i] = _padded_bounds(a)


def _junction_candidates(
    lines: list[LinePrimitive], cluster_radius: float, min_arm_length: float, min_angle: float
) -> list[tuple[float, float, int, int, float]]:
    """Find supported intersections in the original (i, j) order for greedy clustering."""
    lens = [_line_len(ln) for ln in lines]
    angles = [_line_angle_mod_pi(ln) for ln in lines]
    margins = [cluster_radius / max(length, 1.0) for length in lens]
    # Each projection may extend a segment by at most margin * length <= radius.
    pad = cluster_radius + 1e-6
    bounds = [
        (
            min(ln.x1, ln.x2) - pad, max(ln.x1, ln.x2) + pad,
            min(ln.y1, ln.y2) - pad, max(ln.y1, ln.y2) + pad,
        )
        for ln in lines
    ]
    grid: dict[tuple[int, int], list[int]] = {}
    cells: dict[int, list[tuple[int, int]]] = {}
    tiny: set[int] = set()
    for i, ln in enumerate(lines):
        if lens[i] < min_arm_length:
            continue
        # The projection denominator floor can admit more distant intersections
        # for exceptionally short arms. Keep those pairs outside spatial pruning.
        if lens[i] * lens[i] < 1e-9:
            tiny.add(i)
        cells[i] = list(_line_cells(ln, pad=pad))
        for cell in cells[i]:
            grid.setdefault(cell, []).append(i)

    def _projection(ln: LinePrimitive, ix: float, iy: float) -> float:
        dx, dy = ln.x2 - ln.x1, ln.y2 - ln.y1
        denom = dx * dx + dy * dy
        return ((ix - ln.x1) * dx + (iy - ln.y1) * dy) / max(denom, 1e-9)

    candidates: list[tuple[float, float, int, int, float]] = []
    for i, keys in cells.items():
        neighbors = set(cells) if i in tiny else tiny.copy()
        for cell in keys:
            neighbors.update(grid[cell])
        left, right, top, bottom = bounds[i]
        for j in sorted(j for j in neighbors if j > i):
            x0, x1, y0, y1 = bounds[j]
            if i not in tiny and j not in tiny and (
                right < x0 or left > x1 or bottom < y0 or top > y1
            ):
                continue
            if _angle_diff_mod_pi(angles[i], angles[j]) < min_angle:
                continue
            point = _intersect_infinite_lines(lines[i], lines[j])
            if point is None:
                continue
            ix, iy = point
            ti, tj = _projection(lines[i], ix, iy), _projection(lines[j], ix, iy)
            if not (-margins[i] <= ti <= 1.0 + margins[i]):
                continue
            if not (-margins[j] <= tj <= 1.0 + margins[j]):
                continue
            weight = max(1e-3, lines[i].confidence * lines[j].confidence)
            candidates.append((ix, iy, i, j, weight))
    return candidates


def _consolidate_high_degree_junctions(
    lines: list[LinePrimitive],
    *,
    ink_mask: object | None = None,
    cluster_radius: float = 2.5,
    min_arm_length: float = 3.0,
    min_angle_deg: float = 15.0,
) -> None:
    """Move nearby multi-arm intersections onto one weighted-median node.

    This pass is deliberately context-only.  It uses finite-segment support for
    candidate intersections, leaves line ordering and semantic fields intact,
    and only moves an endpoint when that move is within the cluster radius.
    """
    if len(lines) < 3:
        return
    min_angle = math.radians(min_angle_deg)
    candidates = _junction_candidates(lines, cluster_radius, min_arm_length, min_angle)
    if not candidates:
        return

    clusters: list[dict[str, object]] = []
    for ix, iy, i, j, weight in candidates:
        chosen: dict[str, object] | None = None
        for cluster in clusters:
            cx, cy = cluster["center"]  # type: ignore[misc]
            if math.hypot(ix - cx, iy - cy) <= cluster_radius:
                chosen = cluster
                break
        if chosen is None:
            clusters.append({"center": (ix, iy), "points": [(ix, iy, weight)], "lines": {i, j}})
        else:
            points = chosen["points"]  # type: ignore[assignment]
            points.append((ix, iy, weight))
            chosen["lines"].update((i, j))  # type: ignore[union-attr]
            total = sum(p[2] for p in points)
            chosen["center"] = (
                sum(p[0] * p[2] for p in points) / total,
                sum(p[1] * p[2] for p in points) / total,
            )

    def _weighted_median(values: list[tuple[float, float]]) -> float:
        values.sort(key=lambda item: item[0])
        target = 0.5 * sum(weight for _, weight in values)
        running = 0.0
        for value, weight in values:
            running += weight
            if running >= target:
                return value
        return values[-1][0]

    for cluster in clusters:
        points = cluster["points"]  # type: ignore[assignment]
        line_ids = cluster["lines"]  # type: ignore[assignment]
        if not points or len(line_ids) < 3:
            continue
        joint_x = _weighted_median([(p[0], p[2]) for p in points])
        joint_y = _weighted_median([(p[1], p[2]) for p in points])
        arms: list[tuple[int, int | None, float, float, float]] = []
        for idx in line_ids:
            ln = lines[idx]
            length = _line_len(ln)
            if length < min_arm_length:
                continue
            dx, dy = ln.x2 - ln.x1, ln.y2 - ln.y1
            tx, ty = dx / length, dy / length
            proj = ((joint_x - ln.x1) * dx + (joint_y - ln.y1) * dy) / (length * length)
            # Interior crossings contribute two opposite arms.  Endpoint
            # junctions contribute the arm toward the farther endpoint.
            if min_arm_length / length <= proj <= 1.0 - min_arm_length / length:
                for ex, ey in ((ln.x1, ln.y1), (ln.x2, ln.y2)):
                    vx, vy = ex - joint_x, ey - joint_y
                    arm_len = math.hypot(vx, vy)
                    if arm_len >= min_arm_length:
                        arms.append((idx, None, vx / arm_len, vy / arm_len, arm_len))
            else:
                endpoint = 0 if proj <= 0.5 else 1
                ex, ey = (ln.x1, ln.y1) if endpoint == 0 else (ln.x2, ln.y2)
                ox, oy = (ln.x2, ln.y2) if endpoint == 0 else (ln.x1, ln.y1)
                vx, vy = ox - joint_x, oy - joint_y
                arm_len = math.hypot(vx, vy)
                if arm_len >= min_arm_length:
                    arms.append((idx, endpoint, vx / arm_len, vy / arm_len, arm_len))
        if len(arms) < 3:
            continue
        angles = [math.atan2(arm[3], arm[2]) % math.tau for arm in arms]
        if any(
            min(abs(a - b), math.tau - abs(a - b)) < min_angle
            for pos, a in enumerate(angles)
            for b in angles[pos + 1 :]
        ):
            continue
        if ink_mask is not None:
            supported = 0
            for _, _, ux, uy, arm_len in arms:
                reach = min(6.0, arm_len)
                if _sample_segment_fraction(
                    ink_mask, joint_x, joint_y, joint_x + ux * reach, joint_y + uy * reach,
                    radius=1.0,
                ) >= 0.5:
                    supported += 1
            if supported / len(arms) < 0.5:
                continue
        for idx, endpoint, _, _, _ in arms:
            if endpoint is None:
                continue
            ln = lines[idx]
            ex, ey = (ln.x1, ln.y1) if endpoint == 0 else (ln.x2, ln.y2)
            if math.hypot(joint_x - ex, joint_y - ey) > cluster_radius:
                continue
            if endpoint == 0:
                ln.x1, ln.y1 = joint_x, joint_y
            else:
                ln.x2, ln.y2 = joint_x, joint_y


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def refine_topology(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    width: int,
    height: int,
    *,
    snap_angles_rad: tuple[float, ...] = (),
    context: TopologyContext | None = None,
) -> tuple[list[LinePrimitive], list[ArcPrimitive], list[CirclePrimitive]]:
    """Refine geometry, optionally snapping to extra undirected angles in radians."""
    w = float(max(0, width))
    h = float(max(0, height))

    ref_lines = [copy.copy(ln) for ln in lines]
    ref_arcs = [copy.copy(ar) for ar in arcs]
    ref_circles = [copy.copy(ci) for ci in circles]

    # 1. Angle snapping on straight segments >= 12px.
    _snap_angles(ref_lines, snap_angles_rad)

    # 2. Deduplicate circles and arcs (also drops arcs covered by full circles).
    ref_circles = _dedupe_circles(ref_circles)
    ref_arcs = _dedupe_arcs(ref_arcs, ref_circles)

    # 3. Merge line fragments. The no-context path intentionally retains the
    # historical thresholds and greedy ordering used by geometry tests.
    if context is None:
        ref_lines = _merge_collinear_lines(ref_lines)
        ref_lines = _dedupe_overlapping_lines(ref_lines)
        _snap_corners_and_tjunctions(ref_lines)
    else:
        source_lines = ref_lines

        def _merge_guard(
            base: LinePrimitive,
            cand: LinePrimitive,
            gap: float,
            d_ang: float,
            c_d1: float,
            c_d2: float,
            tx: float,
            ty: float,
            ox: float,
            oy: float,
            b_lo: float,
            b_hi: float,
            c_lo: float,
            c_hi: float,
        ) -> bool:
            return _context_merge_allowed(
                base,
                cand,
                gap,
                d_ang,
                c_d1,
                c_d2,
                tx,
                ty,
                ox,
                oy,
                b_lo,
                b_hi,
                c_lo,
                c_hi,
                context=context,
                source_lines=source_lines,
            )

        ref_lines = _merge_collinear_lines(
            ref_lines,
            angle_tol_deg=15.0,
            perp_tol=1.2,
            max_gap=5.0,
            _merge_guard=_merge_guard,
        )
        ref_lines = _dedupe_overlapping_lines(ref_lines, angle_tol_deg=0.75, perp_tol=0.75)
        _snap_corners_and_tjunctions(
            ref_lines,
            snap_dist=1.25,
            min_angle_deg=15.0,
            max_dir_shift_deg=1.5,
            ink_mask=getattr(context, "ink_mask", None),
        )
        _consolidate_high_degree_junctions(
            ref_lines,
            ink_mask=getattr(context, "ink_mask", None),
            cluster_radius=2.5,
        )
        # A final context-only cleanup removes duplicates exposed by endpoint
        # consolidation.  The 1.25px perpendicular bound deliberately keeps
        # parallel double-line borders farther apart.
        ref_lines = _dedupe_overlapping_lines(
            ref_lines, angle_tol_deg=1.0, perp_tol=1.25, overlap_ratio=0.80
        )

    # 6. Clamp coordinates cleanly inside [0, width] x [0, height] and drop degenerates.
    final_lines: list[LinePrimitive] = []
    for ln in ref_lines:
        ln.x1 = _clamp(float(ln.x1), 0.0, w)
        ln.y1 = _clamp(float(ln.y1), 0.0, h)
        ln.x2 = _clamp(float(ln.x2), 0.0, w)
        ln.y2 = _clamp(float(ln.y2), 0.0, h)
        if _line_len(ln) >= 3.0:
            final_lines.append(ln)

    final_circles: list[CirclePrimitive] = []
    for ci in ref_circles:
        ci.cx = _clamp(float(ci.cx), 0.0, w)
        ci.cy = _clamp(float(ci.cy), 0.0, h)
        if ci.r >= 3.0:
            final_circles.append(ci)

    final_arcs: list[ArcPrimitive] = []
    for ar in ref_arcs:
        ar.x1 = _clamp(float(ar.x1), 0.0, w)
        ar.y1 = _clamp(float(ar.y1), 0.0, h)
        ar.x2 = _clamp(float(ar.x2), 0.0, w)
        ar.y2 = _clamp(float(ar.y2), 0.0, h)
        ar.cx = _clamp(float(ar.cx), 0.0, w)
        ar.cy = _clamp(float(ar.cy), 0.0, h)
        if ar.rx >= 1.25 and (math.hypot(ar.x2 - ar.x1, ar.y2 - ar.y1) >= 1.5 or ar.large_arc == 1):
            final_arcs.append(ar)

    return final_lines, final_arcs, final_circles


def _ends(line: LinePrimitive) -> tuple[complex, complex]:
    return complex(line.x1, line.y1), complex(line.x2, line.y2)


def _with_ends(line: LinePrimitive, a: complex, b: complex) -> LinePrimitive:
    return replace(line, x1=a.real, y1=a.imag, x2=b.real, y2=b.imag)


def _track_index(lines, min_length, pad):
    grid = defaultdict(list)
    for line in lines:
        if _line_len(line) >= min_length:
            for key in _line_cells(line, pad):
                grid[key].append(line)
    return grid


def _near(grid, point):
    return grid.get((math.floor(point.real / _CELL), math.floor(point.imag / _CELL)), ())


def _covered_step(line, grid):
    """A thinning zigzag can switch between the ridges of a narrow ribbon."""
    a, b = _ends(line)
    if line.semantic or line.is_dashed or abs(b - a) > 16:
        return False
    tracks = []
    for rail in _near(grid, (a + b) / 2):
        p, q = _ends(rail)
        axis = ((q - p) / abs(q - p)).conjugate()
        v, w = (a - p) * axis, (b - p) * axis
        if min(v.real, w.real) < -1 or max(v.real, w.real) > abs(q - p) + 1:
            continue
        distance = max(abs(v.imag), abs(w.imag))
        if distance <= 1.6 and abs(v.real - w.real) > abs(b - a) * 0.8:
            return True
        # Allow a wider quantization step only if one end is on the
        # ridge and the fragment turns away from it. A distinct parallel
        # stroke, even a very close one, must not be removed this way.
        if (distance <= 2.25 and min(abs(v.imag), abs(w.imag)) <= 1.5
                and abs(v.imag - w.imag) >= 0.5
                and abs(v.real - w.real) > 0.85 * abs(b - a)):
            return True
        # Each tip must be on a different rail. Preserve transverse jambs.
        if distance <= 4 and abs(v.imag - w.imag) < 0.55 * abs(b - a):
            tracks.append((v.imag, w.imag, axis))
    for x, _, axis in tracks:
        if abs(x) > 1.4:
            continue
        for v, w, other in tracks:
            rotation = axis * other.conjugate()
            if abs(w) <= 1.4 and abs(rotation.imag) < 0.04 and abs(v * rotation.real - x) > 1.4:
                return True
    return False


def _continuous_ink(ink, p, q):
    count = math.ceil(abs(q - p))
    for k in range(1, count):
        z = p + (q - p) * (k / count)
        if not _mask_value(ink, z.real, z.imag):
            return False
    return True


def _join_tracks(lines, ink):
    """Only extend same-material rails across a supported seam.

    Measure drift against the original seed on both ends of each candidate.
    Opposite ends of a doorway can lie on exactly the same support line.
    """
    classes = {"concrete_beam", "steel_beam", "wall", "glass"}
    tips = [p for line in lines for p in _ends(line)]
    tree = cKDTree([(z.real, z.imag) for z in tips])
    out = list(lines)
    used = set()
    for i in sorted(range(len(lines)), key=lambda k: -_line_len(lines[k])):
        line = lines[i]
        if i in used or line.is_dashed or line.semantic not in classes or _line_len(line) < 24:
            continue
        used.add(i)
        a, b = _ends(line)
        unit = (b - a) / abs(b - a)
        ends = []
        for side, axis in enumerate((-unit, unit)):
            tip = 2 * i + side
            while True:
                p = tips[tip]
                choices = []
                nearby = tree.query_ball_point((p.real, p.imag), 9)
                for j in nearby:
                    k = j // 2
                    other = lines[k]
                    if k in used or other.is_dashed or other.semantic != line.semantic:
                        continue
                    q, r = tips[j], tips[j ^ 1]
                    gap = (q - p) * axis.conjugate()
                    step = (r - q) * axis.conjugate()
                    if step.real < 5 or abs(step.imag) > max(1.25, 0.04 * step.real):
                        continue
                    if gap.real < -1.25 or abs(gap.imag) > 1.75:
                        continue
                    if max(abs(((z - a) * axis.conjugate()).imag) for z in (q, r)) > 2:
                        continue
                    if gap.real > 1 and not _continuous_ink(ink, p, q):
                        continue
                    if any(lines[h // 2].semantic in _STOPS and abs(tips[h] - p) <= abs(gap) + 1
                           for h in nearby):
                        continue
                    choices.append((abs(gap.imag) * 2 + abs(gap.real), j))
                if not choices:
                    break
                j = min(choices)[1]
                used.add(j // 2)
                out[j // 2] = None
                tip = j ^ 1
            ends.append(tips[tip])
        if ends != [a, b]:
            out[i] = _with_ends(line, *ends)
    return [line for line in out if line is not None]


_STOPS = frozenset({"single_leaf_door", "double_leaf_door", "sliding_door", "other_door",
                    "unequal_leaf_double_door", "opening", "concrete_column"})


def _crossings(grid, point, direction, *, dimensions=False):
    for rail in _near(grid, point):
        if dimensions and rail.semantic not in (None, "annotation", "grid"):
            continue
        x, y = ((z - point) * direction.conjugate() for z in _ends(rail))
        slope, reach = (0.04, 2) if dimensions else (0.12, 2.5)
        if abs(x.real - y.real) > slope * abs(x - y):
            continue
        if min(x.imag, y.imag) > reach or max(x.imag, y.imag) < -reach:
            continue
        yield x.real - x.imag * (y.real - x.real) / (y.imag - x.imag)


def _dimension_span(line, grid):
    """Trim paired witness overruns, keeping asymmetric leaders intact."""
    if line.semantic not in (None, "annotation") or _line_len(line) < 160 or line.is_dashed:
        return line
    a, b = _ends(line)
    axis = (b - a) / abs(b - a)
    cuts = []
    for point, direction in ((a, axis), (b, -axis)):
        hits = _crossings(grid, point, direction, dimensions=True)
        cuts.append(min((x for x in hits if 3 < x <= 20), default=0))
    lo, hi = cuts
    if min(lo, hi) > 0 and abs(lo - hi) < 3:
        return _with_ends(line, a + axis * lo, b - axis * hi)
    return line


def restore_straight_runs(lines: list[LinePrimitive], ink: np.ndarray) -> list[LinePrimitive]:
    """Conservative second pass once material labels and split ownership exist."""
    tracks = _track_index(lines, 28, 4)
    kept = [line for line in lines if not _covered_step(line, tracks)]
    if not kept:
        return []
    result = _join_tracks(kept, ink)
    for j, line in enumerate(result):
        length = _line_len(line)
        if length < 24:
            continue
        # Final junction edits may have tilted a cardinal run. Limit each
        # endpoint to a pixel of normal displacement around the midpoint.
        drift = min(2, length * 0.04)
        if abs(line.x1 - line.x2) <= drift:
            x = (line.x1 + line.x2) / 2
            result[j] = replace(line, x1=x, x2=x)
        elif abs(line.y1 - line.y2) <= drift:
            y = (line.y1 + line.y2) / 2
            result[j] = replace(line, y1=y, y2=y)
    witnesses = _track_index(result, 24, 20)
    return [_dimension_span(line, witnesses) for line in result]


def extend_supported_tips(lines: list[LinePrimitive], ink: np.ndarray) -> list[LinePrimitive]:
    """Recover short skeleton losses without moving a shared split or bridging a gap."""
    if not lines:
        return []
    tracks = _track_index(lines, 9, 10)
    tips = [z for line in lines for z in _ends(line)]
    tree = cKDTree([(z.real, z.imag) for z in tips])
    records = []
    for i, line in enumerate(lines):
        if line.semantic not in (None, "annotation", "wall", "glass", "concrete_beam",
                                  "steel_beam", "concrete_column", "stairs"):
            continue
        if line.is_dashed or _line_len(line) < 24:
            continue
        for side in (0, 1):
            tip = 2 * i + side
            p, q = tips[tip], tips[tip ^ 1]
            u = (p - q) / abs(p - q)
            # Even a slightly skew continuation owns its own interval.
            nearby = tree.query_ball_point((p.real, p.imag), 10)
            if any(k // 2 != i and abs(((tips[k] - p) * u.conjugate()).imag) < 1.75
                   and ((tips[k ^ 1] - tips[k]) * u.conjugate()).real > 0.92 * abs(tips[k ^ 1] - tips[k])
                   for k in nearby):
                continue
            hit = min((v for v in _crossings(tracks, p, u) if -2 <= v <= 9), default=10)
            if hit >= 1:
                records.append((i, side, p, u, hit))
    if not records:
        return lines
    reach = supported_tip_lengths(
        ink, np.array([r[2] for r in records]), np.array([r[3] for r in records])
    )
    out = list(lines)
    h, w = ink.shape
    for (i, side, p, u, hit), count in zip(records, reach, strict=True):
        if hit <= 9 and count >= hit - 1.5:
            move = hit
        elif 2 <= count <= 9 and count <= hit:
            # A free, round pen cap projects half a stroke beyond its center.
            width = lines[i].ink_width or lines[i].stroke_width
            move = count - min(2, max(0.5, width / 2))
        else:
            continue
        z = p + u * move
        if move > 0 and 0 <= z.real <= w and 0 <= z.imag <= h:
            a, b = _ends(out[i])
            out[i] = _with_ends(out[i], a, z) if side else _with_ends(out[i], z, b)
    return out


def align_drafting_runs(lines: list[LinePrimitive], ink: np.ndarray) -> list[LinePrimitive]:
    """Project adjacent portions of a drafting stroke onto its longest axis.

    Keep annotation/grid ownership and source direction. Each extension has
    to agree with the original axis at both ends, including after a turn at
    a crowded witness line. Do not consume short ticks as extensions.
    """
    ids = [i for i, line in enumerate(lines)
           if line.semantic in (None, "annotation", "grid") and _line_len(line) >= 5]
    if len(ids) < 2:
        return lines
    points = [p for i in ids for p in _ends(lines[i])]
    tree = cKDTree([(z.real, z.imag) for z in points])
    out = list(lines)
    seen = set()
    order = sorted(range(len(ids)), key=lambda i: (
        lines[ids[i]].semantic != "grid", -_line_len(lines[ids[i]])
    ))
    height, width = ink.shape
    for i in order:
        seed = lines[ids[i]]
        if i in seen or _line_len(seed) < 100:
            continue
        seen.add(i)
        a, b = _ends(seed)
        u = (b - a) / abs(b - a)
        for p, axis in ((a, -u), (b, u)):
            while True:
                options = []
                for j in tree.query_ball_point((p.real, p.imag), 11):
                    k = j // 2
                    if k in seen:
                        continue
                    line = lines[ids[k]]
                    if seed.semantic != "grid" and (line.semantic == "grid" or _line_len(line) < 16):
                        continue
                    q, r = points[j], points[j ^ 1]
                    v, w = (q - p) * axis.conjugate(), (r - p) * axis.conjugate()
                    if not (-2 <= v.real <= 10 and w.real > 3):
                        continue
                    if max(abs(v.imag), abs(w.imag)) > 2.5:
                        continue
                    if abs(w.imag - v.imag) > max(1.75, 0.03 * (w.real - v.real)):
                        continue
                    if v.real > 2 and not _continuous_ink(ink, p, q):
                        continue
                    end = p + axis * w.real
                    if 0 <= end.real <= width and 0 <= end.imag <= height:
                        options.append((abs(v.imag) * 2 + abs(v.real), j, end))
                if not options:
                    break
                _, j, end = min(options)
                seen.add(j // 2)
                start, stop = (end, p) if j % 2 else (p, end)
                index = ids[j // 2]
                out[index] = _with_ends(lines[index], start, stop)
                p = end
    return out


def straighten_junction_tips(lines: list[LinePrimitive], ink: np.ndarray) -> list[LinePrimitive]:
    """Fold a short skeleton bevel back to the supported intersection.

    A perpendicular rail fixes the end independently of stroke width. A
    beam can also end at the measured tip of the bevel. Preserve explicitly
    labelled cuts, jambs and already seated intersections.
    """
    if not lines:
        return lines
    tips = [z for line in lines for z in _ends(line)]
    tree = cKDTree([(z.real, z.imag) for z in tips])
    tracks = _track_index(lines, 9, 20)
    out = list(lines)
    h, w = ink.shape
    for i, line in enumerate(lines):
        beam = line.semantic in ("concrete_beam", "steel_beam")
        if not beam and line.semantic not in ("wall", "stairs", None, "annotation"):
            continue
        if line.is_dashed or _line_len(line) < 32:
            continue
        width = line.ink_width or line.stroke_width
        for side in (0, 1):
            tip = 2 * i + side
            p, q = tips[tip], tips[tip ^ 1]
            u = (p - q) / abs(p - q)
            crossings = list(_crossings(tracks, p, u))
            if any(abs(d) < 1 for d in crossings):
                continue
            near = tree.query_ball_point((p.real, p.imag), 3)
            # A wall face can sit half a partition width off a door axis.
            guards = tree.query_ball_point((p.real, p.imag), 6) if line.semantic == "wall" else near
            if any(lines[j // 2].semantic in _STOPS or lines[j // 2].semantic == "glass"
                   for j in guards):
                continue
            choices = []
            for j in near:
                k = j // 2
                stub = lines[k]
                if out[k] is None or stub.semantic or stub.is_dashed or _line_len(stub) > 16:
                    continue
                if line.semantic == "wall" and (stub.ink_width or 0) > _line_len(stub):
                    continue  # a filled corner, not a measured tangent
                a, b = (tips[j] - p) * u.conjugate(), (tips[j ^ 1] - p) * u.conjugate()
                if abs(a.imag) > 1.75 or b.real < 2.5 or b.real - a.real < 0.78 * abs(b - a):
                    continue
                if abs(b.imag) > max(2.5, min(4, width / 2 + 1)):
                    continue
                hits = [d for d in crossings if d > 1 and abs(d - b.real) < 2.5]
                if not hits and not beam:
                    continue
                move = min(hits, key=lambda v: abs(v - b.real), default=b.real)
                z = p + u * move
                if not (0 <= z.real <= w and 0 <= z.imag <= h):
                    continue
                if _continuous_ink(ink, p, p + (z - p) * 0.85):
                    choices.append((abs(b.imag) + abs(a.real), k, z))
            if choices:
                _, k, z = min(choices)
                a, b = _ends(out[i])
                out[i] = _with_ends(out[i], a, z) if side else _with_ends(out[i], z, b)
                out[k] = None
    return [line for line in out if line is not None]


__all__ = [
    "align_drafting_runs", "extend_supported_tips", "refine_topology",
    "restore_straight_runs", "straighten_junction_tips",
]
