"""Furniture recognition in the local coordinates of each piece of furniture.

Use original ink for topology, including strokes assigned to OCR. Vector-only
inputs use the same tests on a temporary raster. Complex numbers represent
drawing points (x + iy) and unit directions, so projection is a single rotation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .drawing_frame import FrameSet
from .evaluator import arc_endpoint_to_center
from .geometry import _rdp, _trace_chains, skeletonize_zhang_suen
from .semantics_plumbing import _CurveRecovery, recover_fixture_arcs

__all__ = ["FurnitureResult", "detect_furniture"]

_CLASSES = {"bed", "sofa", "table", "chair"}
_CANONICAL_DOOR = 34.0
_COVERAGE_TOLERANCE = 3.5


@dataclass
class FurnitureResult:
    line_labels: dict[int, str] = field(default_factory=dict)
    arc_labels: dict[int, str] = field(default_factory=dict)
    circle_labels: dict[int, str] = field(default_factory=dict)
    recovered_lines: list[LinePrimitive] = field(default_factory=list)
    recovered_arcs: list[ArcPrimitive] = field(default_factory=list)
    furniture_boxes: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    furniture_regions: tuple[tuple[float, float, float, float, str], ...] = ()


@dataclass(frozen=True, slots=True)
class _Box:
    c: complex
    u: complex
    w: float
    h: float

    def local(self, points):
        return (points - self.c) * self.u.conjugate()

    def along(self, axis):
        return (self.w, self.h) if abs((axis / self.u).real) > 0.7071 else (self.h, self.w)

    def bounds(self):
        x, y = abs(self.u.real), abs(self.u.imag)
        dx, dy = (self.w * x + self.h * y) / 2, (self.h * x + self.w * y) / 2
        return (self.c.real - dx, self.c.imag - dy, self.c.real + dx, self.c.imag + dy)


@dataclass(frozen=True, slots=True)
class _Hole(_Box):
    fill: float
    door: float | None
    room: int = 0

    def sized(self, length, lo, hi):
        return self.door is None or lo * self.door <= length <= hi * self.door


@dataclass
class _Item:
    name: str
    box: _Box
    pad: float
    outline: np.ndarray | None = None
    circle: int | None = None
    arc_ids: tuple[int, ...] = ()
    # Finite contours measured from ink. A long wall through a desk can
    # support one of its edges without belonging to the desk as a whole.
    edges: tuple[tuple[complex, complex], ...] = ()
    bends: tuple[_Arc, ...] = ()
    # A dining group protects the chairs too, without widening the path
    # ownership or recovery window of the tabletop itself.
    envelope: _Box | None = None
    details: tuple[_Hole, ...] = ()


@dataclass(frozen=True, slots=True)
class _Arc:
    c: complex
    r: float
    start: float
    span: float

    @property
    def facing(self):
        return np.exp(1j * (self.start + self.span / 2))

    def points(self, n):
        return self.c + self.r * np.exp(1j * np.linspace(self.start, self.start + self.span, n))


def _arc(a):
    x, y, r, start, span = arc_endpoint_to_center(a.x1, a.y1, a.rx, a.large_arc, a.sweep, a.x2, a.y2)
    return _Arc(complex(x, y), r, start, span)


@dataclass(frozen=True)
class _Axes:
    directions: tuple[complex, ...]
    door: float | None


def _frames(frameset: FrameSet | None, full: bool) -> _Axes:
    # FrameSet shares one measured scale across wings. A zero-confidence
    # estimate is a canvas prior, so use local part ratios on crops.
    d = _CANONICAL_DOOR if full else None
    scale = getattr(frameset, "scale", None)
    if scale and scale.scale_confidence > 0:
        d = scale.door_r_median or 0.9 * scale.px_per_m
    frames = getattr(frameset, "frames", ())
    return _Axes(tuple(np.exp(1j * f.theta_rad) for f in frames) or (1 + 0j,), d)


def _raster(segments, arcs, circles, d):
    """Rasterize at native scale with a border, also supporting negative coordinates."""
    paths = list(segments)
    for a in arcs + [_Arc(complex(o.cx, o.cy), o.r, 0, math.tau) for o in circles]:
        paths.append(a.points(max(9, math.ceil(abs(a.span) * a.r) + 1)))
    if not paths:
        return np.zeros((1, 1), bool), 0j
    pts = np.concatenate(paths)
    stroke = max(1, round(0.035 * d))
    margin = 1 + stroke
    x, y = math.floor(pts.real.min()) - margin, math.floor(pts.imag.min()) - margin
    size = (math.ceil(pts.real.max()) - x + margin + 1, math.ceil(pts.imag.max()) - y + margin + 1)
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    for path in paths:
        draw.line([(round(p.real) - x, round(p.imag) - y) for p in path], 1, stroke)
    return np.asarray(image, dtype=bool), complex(x, y)


def _obb(points, axes):
    centered = points - points.mean()
    # The argument of E[(x+iy)^2] is twice the principal covariance angle.
    covariance = np.mean(centered**2)
    principal = np.exp(0.5j * np.angle(covariance))
    candidates = (*axes.directions, principal)
    # A square has no unique covariance axis. Its fourth moment still
    # distinguishes a rotated seat from its axis-aligned bounding box.
    if len(points) <= (2.7 * (axes.door or _CANONICAL_DOOR)) ** 2:
        fourth = np.mean(centered**4)
        if fourth:
            candidates += (np.exp(0.25j * np.angle(-fourth)),)
    best = None
    for u in candidates:
        local = points / u
        x, y = local.real, local.imag
        w, h = np.ptp(x) + 1, np.ptp(y) + 1
        if best is None or w * h < best.w * best.h * 0.985:
            c = complex((x.min() + x.max()) / 2, (y.min() + y.max()) / 2) * u
            best = _Box(c, u, w, h) if w >= h else _Box(c, 1j * u, h, w)
    return _Hole(best.c, best.u, best.w, best.h, len(points) / (best.w * best.h), axes.door)


def _surrounding_room(hole, labels, exterior, origin):
    """A detached rectangle has a continuous strip of floor around its rim."""
    clearance = max(2.5, 0.08 * (hole.door or _CANONICAL_DOOR))
    floor = 0
    for pad in (clearance, clearance + 1.5):
        w, h = hole.w / 2 + pad, hole.h / 2 + pad
        corners = np.array([-w-h*1j, w-h*1j, w+h*1j, -w+h*1j])
        rim = np.linspace(corners, np.roll(corners, 1), math.ceil(2 * w) + 1)
        points = hole.c - origin + rim * hole.u
        x, y = np.rint(points.real).astype(int), np.rint(points.imag).astype(int)
        if x.min() < 0 or y.min() < 0 or x.max() >= labels.shape[1] or y.max() >= labels.shape[0]:
            return 0
        ids = labels[y, x]
        room = int(ids[0, 0])
        if room and room not in exterior and floor in (0, room) and np.all(ids == room):
            return room
        # Allow a thicker outline, but never step across a room boundary.
        visible = ids[ids != 0]
        if visible.size:
            floor = int(visible[0])
            if floor in exterior or np.any(visible != floor):
                return 0
    return 0


def _cavities(ink, origin, axes):
    labels, _ = ndi.label(~ink, structure=ndi.generate_binary_structure(2, 1))
    exterior = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    areas = np.bincount(labels.ravel())
    min_d = axes.door or _CANONICAL_DOOR
    height, width = ink.shape
    for i, (rows, cols) in enumerate(ndi.find_objects(labels), 1):
        if not rows.start or not cols.start or rows.stop == height or cols.stop == width:
            continue
        if areas[i] < max(4, 0.009 * min_d**2):
            continue
        # Slices only restrict the pixel lookup. All measurements use the OBB.
        y, x = np.nonzero(labels[rows, cols] == i)
        hole = _obb(origin + (x + cols.start) + 1j * (y + rows.start), axes)
        if hole.h >= 1.6 and hole.fill >= 0.18:
            if hole.fill >= 0.86 and 0.16 * min_d <= hole.h + 1 <= hole.w + 1 <= 2.6 * min_d:
                hole = replace(hole, room=_surrounding_room(hole, labels, exterior, origin))
            yield hole


def _xy(z):
    return np.column_stack((z.real, z.imag))


class _Scene:
    def __init__(self, ink, origin, axes):
        self.ink, self.origin, self.axes = ink, origin, axes
        self.holes = list(_cavities(ink, origin, axes))
        self.index = cKDTree(_xy(np.array([h.c for h in self.holes])))

    def near(self, center, radius):
        ids = self.index.query_ball_point([center.real, center.imag], radius)
        return [self.holes[i] for i in sorted(ids)]

    def sample(self, points):
        p = points - self.origin
        x, y = np.rint(p.real).astype(int), np.rint(p.imag).astype(int)
        h, w = self.ink.shape
        valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        return valid & self.ink[y.clip(0, h - 1), x.clip(0, w - 1)]


def _group(parts, u):
    centers = np.array([h.c / u for h in parts])
    w, h = np.array([p.along(u) for p in parts]).T / 2
    x0, x1 = min(centers.real - w), max(centers.real + w)
    y0, y1 = min(centers.imag - h), max(centers.imag + h)
    return _Box(complex(x0 + x1, y0 + y1) * u / 2, u, x1 - x0, y1 - y0)


def _beds(scene):
    for m in scene.holes:
        if not (
            m.fill > 0.90
            and 1.25 <= m.w / m.h <= 1.85
            and m.sized(m.w, 1.25, 2.10)
            and m.sized(m.h, 0.82, 1.45)
        ):
            continue
        pillows, folds = [], []
        for p in scene.near(m.c, 1.55 * m.h):
            z = m.local(p.c) / m.h
            w, h = p.along(m.u)
            if (
                0.27 <= w / m.h <= 0.55
                and 0.66 <= h / m.h <= 0.95
                and p.fill > 0.80
                and 1 <= abs(z.real) <= 1.5
                and abs(z.imag) < 0.10
            ):
                pillows.append((p, z.real))
            if (
                0.09 <= w / m.h <= 0.23
                and 0.58 <= h / m.h <= 0.90
                and p.fill > 0.58
                and 0.06 <= abs(z.real) - m.w / (2 * m.h) <= 0.26
                and 0.045 <= abs(z.imag) <= 0.21
            ):
                folds.append((p, z.real))
        for p, x in pillows:
            fold = next((part for part, y in folds if 0 < y / x < 1), None)
            if fold is not None:
                # Include the double headboard beyond the pillow.
                box = _group([m, p], m.u)
                extra = 0.16 * m.h * math.copysign(1, x)
                yield _Item(
                    "bed", _Box(box.c + extra * m.u / 2, m.u, box.w + abs(extra), m.h), 0.09 * m.h,
                    details=(p, fold),
                )

    # A transverse fold splits the mattress into a head panel (containing
    # the pillows) and a foot panel. Without a fold both share one cavity.
    for panel in scene.holes:
        if panel.fill < 0.22 or not panel.sized(panel.w, 0.75, 3.6):
            continue
        for u, length, width in ((panel.u, panel.w, panel.h), (panel.u * 1j, panel.h, panel.w)):
            if not 0.17 <= length / width <= 2.65:
                continue
            pillows = []
            for p in scene.near(panel.c, panel.w * 0.62):
                z = (p.c - panel.c) / u
                w, h = p.along(u)
                if (
                    p.fill > 0.79
                    and 0.10 <= w / width <= 0.48
                    and 0.22 <= h / width <= 0.49
                    and abs(z.real) + w / 2 <= length * 0.51
                    and abs(z.imag) + h / 2 <= width * 0.51
                ):
                    pillows.append((z / width, w / width, h / width))
            for (a, pw, ph), (b, qw, qh) in combinations(pillows, 2):
                if (
                    abs(a.real - b.real) > 0.09
                    or abs(a.imag + b.imag) > 0.13
                    or a.imag * b.imag >= 0
                    or abs(ph - qh) > 0.09
                    or abs(pw - qw) > 0.08
                    or abs(a.imag - b.imag) < 0.30
                ):
                    continue
                if length >= 0.96 * width and length / 2 - abs(a.real) * width <= 0.40 * width:
                    yield _Item("bed", panel, 0.05 * width)
                elif length <= 0.85 * width:
                    for foot in scene.near(panel.c, 1.5 * width):
                        z = (foot.c - panel.c) / u
                        fw, fh = foot.along(u)
                        gap = abs(z.real) - (fw + length) / 2
                        if (
                            foot.fill > 0.72
                            and 0.91 < fh / width < 1.09
                            and abs(z.imag) < 0.07 * width
                            and -0.38 < gap / width < 0.13
                            and 0.54 < fw / width < 2.35
                        ):
                            box = _group([panel, foot], u)
                            if 0.96 <= box.w / box.h <= 2.85:
                                yield _Item("bed", box, 0.055 * width)


def _sofas(scene):
    for back in scene.holes:
        if not back.sized(back.w, 1.9, 3.45):
            continue
        length = back.w
        slit = back.fill > 0.75 and 0.025 <= back.h / length <= 0.19 and back.sized(back.h, 0.06, 0.38)
        # A single continuous U-shaped rail can enclose all the cushions.
        rail = 0.20 <= back.fill < 0.59 and 0.23 <= back.h / length <= 0.65
        if not slit and not rail:
            continue
        near = scene.near(back.c, 0.76 * length)
        for side in (-1, 1):
            arms, seats = [], []
            for p in near:
                z = back.local(p.c) / length
                x, y = z.real, z.imag * side
                w, h = (dim / length for dim in p.along(back.u))
                if slit and not 0.105 <= y <= 0.39 or rail and not 0.01 <= y <= 0.135:
                    continue
                if (
                    0.045 <= w <= 0.16
                    and 0.15 <= h <= 0.54
                    and 0.355 <= abs(x) <= 0.55
                    and p.fill > 0.73
                    and w < 0.68 * h
                ):
                    arms.append((x, p))
                elif 0.125 <= w <= 0.46 and 0.16 <= h <= 0.56 and abs(x) <= 0.39 and p.fill > 0.50:
                    seats.append((x, p))
            seats.sort(key=lambda pair: pair[0])
            if not 2 <= len(seats) <= 4:
                continue
            row = [p for _, p in seats]
            box = _group(row, back.u)
            offset = back.local(box.c)
            if (
                abs(offset.real) > 0.07 * length
                or not 0.55 <= box.w / length <= (1.04 if slit else 0.91)
                or sum(p.along(back.u)[0] for p in row) < 0.81 * box.w
                or any(
                    abs(box.local(p.c).imag) > 0.13 * box.h or p.along(back.u)[1] < 0.73 * box.h
                    for p in row
                )
            ):
                continue
            if rail:
                if abs(abs(offset.imag) + box.h / 2 - back.h / 2) < 0.055 * length:
                    yield _Item("sofa", back, 0.04 * length)
            elif (
                any(x < 0 for x, _ in arms)
                and any(x > 0 for x, _ in arms)
                and abs(offset.imag) <= (box.h + back.h) / 2 + 0.085 * length
            ):
                parts = (back, *(p for _, p in arms))
                yield _Item("sofa", _group([*parts, *row], back.u), 0.042 * length,
                            details=parts + tuple(row) if len(arms) == 2 else ())


@dataclass(frozen=True)
class _Seat:
    box: _Box
    back: complex
    parts: tuple[_Hole, ...] = ()
    arc_ids: tuple[int, ...] = ()

    def item(self):
        b = self.box
        if len(self.parts) == 2:
            # The outer rail lies beyond the last white cavity.
            rail = 0.20 * b.h
            b = _Box(b.c + self.back * rail / 2, b.u, b.w + rail, b.h)
        return _Item("chair", b, 0.14 * max(b.w, b.h), arc_ids=self.arc_ids)


def _office_seats(scene):
    for seat in scene.holes:
        if seat.fill < 0.76 or seat.w > 2.25 * seat.h or not seat.sized(seat.w, 0.33, 1.06):
            continue
        for back in scene.near(seat.c, 1.1 * seat.w):
            if back.fill < 0.55 or back.w < 2.1 * back.h:
                continue
            z = back.local(seat.c)
            w, h = seat.along(back.u)
            if (
                0.66 <= back.w / w <= 1.23
                and 0.085 <= back.h / w <= 0.43
                and 0.45 <= h / w <= 1.45
                and back.h < 0.63 * h
                and abs(z.real) < 0.17 * w
                and -0.03 <= (abs(z.imag) - (back.h + h) / 2) / w <= 0.32
            ):
                axis = back.u * 1j * math.copysign(1, -z.imag)
                yield _Seat(_group([seat, back], axis), axis, (seat, back))


def _desk_edges(box, middle, sides):
    # Shared dividers give both the centerlines and an estimate of the
    # stroke width missing from the outside of the three white bays.
    gaps, dividers = [], []
    for side in sides:
        x = middle.local(side.c).real
        gap = abs(x) - (middle.w + side.along(middle.u)[0]) / 2
        gaps.append(gap)
        dividers.append(middle.c + middle.u * math.copysign((middle.w + gap) / 2, x))
    stroke = np.clip(np.mean(gaps), 1.0, 0.14 * box.h)
    dx = box.u * (box.w + stroke) / 2
    dy = box.u * 1j * (box.h + stroke) / 2
    return (
        (box.c - dx - dy, box.c + dx - dy),
        (box.c - dx + dy, box.c + dx + dy),
        *((p - dy, p + dy) for p in (box.c - dx, *dividers, box.c + dx)),
    )


def _desks(scene, seats):
    for m in scene.holes:
        if (
            m.fill < 0.64
            or not m.sized(m.w, 1.15, 1.95)
            or not m.sized(m.h, 0.56, 0.96)
            or not 1.05 <= m.w / m.h <= 3.10
        ):
            continue
        sides = {}
        for p in scene.near(m.c, 1.7 * m.w):
            z = m.local(p.c)
            w, h = p.along(m.u)
            if (
                0.38 <= w / m.w <= 1.21
                and 0.87 <= h / m.h <= 1.14
                and abs(z.imag) < 0.10 * m.h
                and -0.055 <= (abs(z.real) - (w + m.w) / 2) / m.h <= 0.24
            ):
                sides[math.copysign(1, z.real)] = p
        if len(sides) != 2:
            continue
        # A second, parallel row of matching bays is a cellular grid. Its
        # middle cell and one narrow divider can otherwise resemble a seat.
        if any(
            abs(m.local(p.c).real) < 0.1 * m.w
            and 0.9 * m.h < abs(m.local(p.c).imag) < 1.3 * m.h
            and abs(p.along(m.u)[0] - m.w) < 0.12 * m.w
            and abs(p.along(m.u)[1] - m.h) < 0.12 * m.h
            for p in scene.near(m.c, 1.4 * m.h)
        ):
            continue
        for seat in seats:
            z = m.local(seat.box.c)
            if (
                abs(z.real) > 0.27 * m.w
                or not 0.26 <= abs(z.imag) / m.h <= 1.65
                or (seat.back / m.u).imag * math.copysign(1, z.imag) < 0.91
                or not 0.39 <= seat.box.h / m.h <= 1.42
            ):
                continue
            if m.fill <= 0.91 and abs(z.imag) < 0.65 * m.h:
                # A chair crossing the central bay leaves the two cavities
                # on the same side of its center, with the back farther out.
                large, small = seat.parts
                a, b = m.local(large.c) / m.h, m.local(small.c) / m.h
                if (
                    max(abs(a.real), abs(b.real)) > 0.21
                    or a.imag * b.imag <= 0
                    or not 0.16 <= abs(a.imag) <= 0.42
                    or not 0.56 <= abs(b.imag) <= 0.80
                    or not 0.48 <= large.w / m.h <= 0.77
                    or not 0.29 <= large.h / m.h <= 0.56
                    or not 0.43 <= small.w / m.h <= 0.70
                    or not 0.075 <= small.h / m.h <= 0.25
                ):
                    continue
            box = _group([m, *sides.values()], m.u)
            yield _Item("table", box, 0.105 * m.h, edges=_desk_edges(box, m, sides.values()))
            yield seat.item()


def _arc_pairs(arcs):
    """Index nearly concentric arcs without testing every arc pair."""
    if not arcs:
        return
    tree = cKDTree(_xy(np.array([a.c for a in arcs])))
    for i, a in enumerate(arcs):
        for j in tree.query_ball_point((a.c.real, a.c.imag), 0.105 * a.r):
            if j > i:
                yield i, j


def _curved_seats(scene, arcs, pairs):
    paired = set()
    for i, j in pairs:
        outer, inner = sorted((arcs[i], arcs[j]), key=lambda a: -a.r)
        d = scene.axes.door
        if (
            (d and not 0.22 * d <= outer.r <= 0.74 * d)
            or not 0.56 <= inner.r / outer.r <= 0.92
            or not 1.35 <= abs(outer.span) <= 4
            or abs(abs(outer.span) - abs(inner.span)) > 0.48
            or abs(outer.facing - inner.facing) > 0.24
        ):
            continue
        paired.update((i, j))
        yield _Seat(_Box(outer.c, outer.facing, 2 * outer.r, 2 * outer.r), outer.facing, arc_ids=(i, j))

    # A single semicircular back is sufficient when it actually closes a
    # seat. Require the crown and both endpoints to lie on the cavity rim.
    for i, a in enumerate(arcs):
        if i in paired or not 2.05 <= abs(a.span) <= 3.48 or a.r <= 0:
            continue
        for p in scene.near(a.c, 0.7 * a.r):
            if not (0.81 <= p.fill <= 0.97 and p.sized(a.r, 0.22, 0.74)):
                continue
            z = (p.c - a.c) / a.facing
            depth, width = p.along(a.facing)
            chord = 2 * a.r * math.sin(abs(a.span) / 2)
            if (
                abs(z.imag) < 0.16 * a.r
                and abs(z.real + depth / 2 - a.r) < 0.20 * a.r
                and abs(width - chord) < 0.22 * a.r
                and 0.67 < depth / width < 1.35
            ):
                yield _Seat(_Box(p.c, a.facing, depth, width), a.facing, (p,), (i,))
                break


def _round_tops(circles, arcs, pairs, blocked):
    for i, circle in enumerate(circles):
        if i not in blocked and circle.semantic in (None, "table") and circle.r > 0:
            yield complex(circle.cx, circle.cy), circle.r, i, ()
    for i, j in pairs:
        a, b = arcs[i], arcs[j]
        if (
            abs(a.r - b.r) > 0.06 * a.r
            or abs(abs(a.span) + abs(b.span) - math.tau) > 0.15
            or abs(a.facing + b.facing) > 0.16
        ):
            continue
        ends = abs(a.points(2)[:, None] - b.points(2))
        if np.max(ends.min(axis=1)) <= 0.09 * a.r:
            yield (a.c + b.c) / 2, (a.r + b.r) / 2, None, (i, j)


def _ink_tops(scene):
    """Measure closed circular cavities independently of vector ownership."""
    rays = np.exp(1j * np.linspace(0, math.tau, 96, endpoint=False))
    for hole in scene.holes:
        r = (hole.w + hole.h) / 4
        if not (
            hole.sized(r, 0.38, 2.25)
            and 0.72 <= hole.fill <= 0.84
            and hole.w <= 1.09 * hole.h
        ):
            continue
        # Sample thin rims at subpixel intervals even for large tops.
        radii = np.linspace(0.94 * r, 1.14 * r, max(17, math.ceil(0.8 * r) + 1))
        support = scene.sample(hole.c + radii[:, None] * rays).mean(axis=1)
        if support.max() >= 0.85:
            radius = float(np.median(radii[support >= support.max() - 0.02]))
            # One-pixel diagonal arcs may slip between radial samples.
            # Require continuous support within one pixel on those rims.
            if support.max() < 0.90:
                rim = hole.c + radius * rays
                if not scene.sample(rim + np.array([0, 1, -1, 1j, -1j])[:, None]).any(axis=0).all():
                    continue
            yield hole.c, radius, None, ()


def _radial_seats(scene, c, r, arcs):
    """Find a ring of distinct, similarly sized seats facing a hollow top."""
    d = scene.axes.door or _CANONICAL_DOOR
    if not 0.42 * d <= r <= 2.25 * d:
        return []
    rays = np.exp(1j * np.arange(24) * (math.tau / 24))
    if scene.sample(c + r * np.array([0.25, 0.5, 0.75])[:, None] * rays).mean() > 0.08:
        return []
    candidates = []
    for p in scene.near(c, 1.90 * r + 1):
        distance = abs(p.c - c)
        # A rotated small rectangle can lose a fraction of a pixel per
        # scanline at its two rasterized edges.
        if not (1.02 * r - 0.75 <= distance <= 1.90 * r + 0.75
                and p.fill >= max(0.80, 0.84 - 0.4 / p.h) and 0.10 * r <= p.h <= p.w <= 1.32 * r
                and 0.16 * d <= p.w + 1 <= 1.16 * d and p.w <= 4 * p.h):
            continue
        axis = (p.c - c) / distance
        z = axis / p.u
        if p.w > 1.18 * p.h and max(abs(z.real), abs(z.imag)) < 0.92:
            continue
        candidates.append(_Seat(p, axis, (p,)))
    for i, a in enumerate(arcs):
        delta = a.c - c
        if (1.02 * r <= abs(delta) <= 1.90 * r and 1.45 <= abs(a.span) <= 3.9
                and 0.08 * r <= a.r <= 0.65 * r and 0.08 * d <= a.r <= 0.58 * d
                and (delta / a.facing).real >= 0.86 * abs(delta)):
            candidates.append(_Seat(_Box(a.c, a.facing, 2 * a.r, 2 * a.r), a.facing, arc_ids=(i,)))
    if len(candidates) < 3:
        return []
    best = []
    for seed in candidates:
        ring = []
        b = seed.box
        for seat in candidates:
            s = seat.box
            if (abs(s.w - b.w) > max(2, 0.22 * b.w)
                    or abs(s.h - b.h) > max(2, 0.25 * b.h)
                    or abs(abs(s.c - c) - abs(b.c - c)) > 0.20 * r
                    or any(abs(s.c - other.box.c) < 0.7 * b.w for other in ring)):
                continue
            ring.append(seat)
        if len(ring) < 3 or len(ring) <= len(best):
            continue
        angles = sorted(math.atan2((s.box.c - c).imag, (s.box.c - c).real) for s in ring)
        gaps = np.diff([*angles, angles[0] + math.tau])
        pitch = math.tau / len(ring)
        # Allow a missing place, but not a cluster on one side of the rim.
        if gaps.min() >= 0.48 * pitch and gaps.max() <= min(math.pi + 0.12, 1.8 * pitch):
            best = ring
    return best


def _round_tables(scene, tops, curves, arcs, *, rings_only=False, reserved=()):
    for c, r, idx, ids in tops:
        from_ink = idx is None and not ids
        ring = _radial_seats(scene, c, r, arcs)
        if ring:
            if from_ink and any(abs(c - center) < 0.15 * r for center in reserved):
                continue
            top = _Box(c, 1 + 0j, 2 * r, 2 * r)
            chairs = [s.item() for s in ring]
            bounds = [top.bounds()]
            for chair in chairs:
                # The box measures the white cavity. Include a two-pixel
                # chair outline even when its corners are rounded to pixels.
                chair.pad = max(2.25, chair.pad)
                x, y, u, v = chair.box.bounds()
                bounds.append((x - chair.pad, y - chair.pad, u + chair.pad, v + chair.pad))
            left, above, right, below = zip(*bounds)
            x, y, u, v = min(left), min(above), max(right), max(below)
            envelope = _Box(complex(x + u, y + v) / 2, 1 + 0j, u - x, v - y)
            bends = tuple(_Arc(c, r, start, math.pi) for start in (0, math.pi)) if from_ink else ()
            yield _Item("table", top, 0, circle=idx, arc_ids=ids, envelope=envelope, bends=bends)
            yield from chairs
            continue
        # Larger ink-only circles require a full seat ring. Keep the original
        # size bound for the two-seat fallback on measured drawings.
        if rings_only or (from_ink and scene.axes.door and r > 0.85 * scene.axes.door):
            continue
        chairs = []
        for s in curves:
            delta = (s.box.c - c) / r
            if (
                1.20 <= abs(delta) <= 2.65
                and 0.48 <= s.box.w / r <= 1.86
                and (delta / s.back).real > 0.6 * abs(delta)
            ):
                chairs.append(s)
        # Single curved backs can also survive as standalone vector arcs.
        for i, a in enumerate(arcs):
            if i in ids or not 1.20 <= abs(a.span) <= 3.86 or not 0.23 <= a.r / r <= 0.94:
                continue
            delta = (a.c - c) / r
            if (
                1.20 <= abs(delta) <= 2.65
                and (delta / a.facing).real > 0.8 * abs(delta)
                and not any(abs(a.c - s.box.c) < 0.43 * r for s in chairs)
            ):
                chairs.append(_Seat(_Box(a.c, a.facing, 2 * a.r, 2 * a.r), a.facing, arc_ids=(i,)))
        for p in scene.near(c, 2.18 * r):
            distance = abs(p.c - c)
            if (
                1.50 <= distance / r <= 2.18
                and 0.78 <= p.h / r <= 1.09
                and 0.93 <= p.w / r <= 1.30
                and 0.82 <= p.fill <= 0.97
                and p.sized(r, 0.42, 0.79)
                and not any(abs(p.c - s.box.c) < 0.55 * r for s in chairs)
            ):
                axis = (p.c - c) / distance
                chairs.append(_Seat(_Box(p.c, axis, 1.38 * r, 1.38 * r), axis, (p,)))
        valid = set()
        for a, b in combinations(chairs, 2):
            x, y = a.box.c - c, b.box.c - c
            vector = a.arc_ids and b.arc_ids
            # Two independently quantized cavity centers can contribute
            # half a pixel each per coordinate to the midpoint residual.
            if abs(abs(x) - abs(y)) < (0.42 if vector else 0.22) * r and (
                abs(x + y) < 0.34 * r + math.sqrt(2) or vector and abs(x - y) > 1.1 * r
            ):
                valid.update((a, b))
        # Retain the two-seat test for curved and rounded chair symbols.
        if len(valid) >= 2:
            bends = ()
            if idx is None and not ids:
                # No free circle. Keep the measured rim in the same arc
                # representation used for other recovered curved strokes.
                bends = tuple(_Arc(c, r, start, math.pi) for start in (0, math.pi))
            yield _Item("table", _Box(c, 1 + 0j, 2 * r, 2 * r), 0, circle=idx, arc_ids=ids, bends=bends)
            for seat in chairs:
                if seat in valid:
                    yield seat.item()


def _array_tables(scene):
    """Match congruent free-standing tops within one connected room."""
    d = scene.axes.door or _CANONICAL_DOOR
    rooms = defaultdict(list)
    for p in scene.holes:
        if p.room and p.fill >= max(0.88, 0.92 - 0.5 / p.h) and p.h + 1 >= 0.45 * d:
            rooms[p.room].append(p)
    chairs = set()
    accepted = set()
    for top in (p for group in rooms.values() if len(group) >= 3 for p in group):
        peers = set()
        for p in rooms[top.room]:
            if p == top:
                continue
            w, h = p.along(top.u)
            if (abs(w - top.w) <= max(2, 0.08 * top.w)
                    and abs(h - top.h) <= max(2, 0.08 * top.h)
                    and abs((p.u / top.u) ** 4 - 1) <= 0.5):
                peers.add(p)
        if len(peers) < 2:
            continue
        seats = []
        for p in scene.near(top.c, top.w + 1.6 * d):
            if (p.room == top.room and p.w < 0.80 * top.w and p.h < 0.85 * top.h
                    and 0.22 * d <= p.w <= d and p.w < 2.5 * p.h):
                z = top.local(p.c)
                w, h = p.along(top.u)
                dx, dy = abs(z.real) - top.w / 2, abs(z.imag) - top.h / 2
                if ((0.45 * w <= dx <= 1.6 * w and dy < 0)
                        or (0.45 * h <= dy <= 1.6 * h and dx < 0)):
                    seats.append(p)
        for a, b in combinations(seats, 2):
            if (abs(a.w - b.w) + abs(a.h - b.h) <= 0.3 * a.w
                    and abs(a.c + b.c - 2 * top.c) <= 0.3 * a.w):
                chairs.update((a, b))
                accepted.add(top)
        # Look both ways from the middle table. End tables belong to the
        # same run even when they have only one immediate neighbor.
        rows, columns = [], []
        for p in peers:
            z = top.local(p.c)
            if abs(z) > 6 * d or min(abs(z.real), abs(z.imag)) > 0.10 * abs(z):
                continue
            (rows if abs(z.real) > abs(z.imag) else columns).append(p)
            for q in scene.near(2 * top.c - p.c, 0.12 * abs(z)):
                if q in peers:
                    accepted.update((p, top, q))
        # A two-by-two array has no middle table. Require its fourth
        # corner, so an arbitrary L of three symbols is not sufficient.
        for row in rows:
            for col in columns:
                opposite = row.c + col.c - top.c
                for q in scene.near(opposite, 0.12 * min(abs(row.c - top.c), abs(col.c - top.c))):
                    if q in peers:
                        accepted.update((top, row, col, q))
    for p in scene.holes:
        if p in chairs:
            yield _Item("chair", p, max(1.6, 0.14 * p.w))
        elif p in accepted:
            yield _Item("table", p, max(2.0, 0.07 * p.h))


def _paired_dining_tables(scene):
    """Find repeated facing seats, even when no separate backrest survives."""
    for m in scene.holes:
        if m.fill < 0.93 or not 1.25 <= m.w / m.h <= 3.2:
            continue
        # Work in tabletop coordinates. Several matching seats supply a local
        # scale when the frame's door estimate comes from small repeated marks.
        sides = ([], [])
        for seat in scene.near(m.c, m.w):
            if seat.fill < 0.76 or seat.w > 1.35 * seat.h:
                continue
            z = m.local(seat.c)
            w, d = seat.along(m.u)
            gap = abs(z.imag) - (m.h + d) / 2
            if (0.36 * m.h <= min(w, d) <= max(w, d) <= 0.75 * m.h
                    and -0.06 * d <= gap <= 0.25 * d
                    and abs(z.real) + 0.4 * w <= m.w / 2):
                sides[int(z.imag > 0)].append((z, seat))
        pairs = []
        for a, left in sides[0]:
            for b, right in sides[1]:
                if abs(a - b.conjugate()) <= 0.18 * left.h:
                    pairs.append(((a.real + b.real) / 2, left, right))
        for (x, a, b), (y, c, d) in combinations(pairs, 2):
            seats = (a, b, c, d)
            if (abs(x + y) > 0.25 * a.w or abs(x - y) < 1.12 * a.w
                    or max(s.w for s in seats) > 1.2 * min(s.w for s in seats)
                    or max(s.h for s in seats) > 1.2 * min(s.h for s in seats)):
                continue
            # The box describes white space. Step to the first ink pixel and
            # let the normal coverage check clip any missing or owned spans.
            dx, dy = m.u * (m.w + 1) / 2, 1j * m.u * (m.h + 1) / 2
            corners = (m.c - dx - dy, m.c + dx - dy, m.c + dx + dy, m.c - dx + dy)
            yield _Item("table", m, 0.065 * m.h, edges=tuple(pairwise((*corners, corners[0]))))
            for seat in seats:
                yield _Item("chair", seat, 0.12 * seat.h)
            break


def _dining_tables(scene, seats):
    for m in scene.holes:
        if m.fill < 0.93 or not m.sized(m.h, 0.70, 2.35) or not 1 <= m.w / m.h <= 4.6:
            continue
        nearby = []
        for s in seats:
            z = m.local(s.box.c)
            edge = max(abs(z.real) - m.w / 2, abs(z.imag) - m.h / 2)
            if not (0.22 <= s.box.h / m.h <= 1.08 and 0.27 <= edge / s.box.w <= 1.25):
                continue
            if (s.box.c - m.c).real * s.back.real + (s.box.c - m.c).imag * s.back.imag <= 0:
                continue
            nearby.append(s)
        for a, b in combinations(nearby, 2):
            if abs(a.back + b.back) > 0.29 or abs(a.box.h - b.box.h) > 0.25 * a.box.h:
                continue
            x, y = (a.box.c - m.c) / a.back, (b.box.c - m.c) / a.back
            depth, width = m.along(a.back)
            if (
                abs(x.real + y.real) < 0.29 * a.box.w
                and abs(x.imag - y.imag) < 0.36 * a.box.h
                and abs(x.imag) < width * 0.54
                and x.real > depth / 2
                and y.real < -depth / 2
            ):
                yield _Item("table", m, 0.055 * m.h)
                yield a.item()
                yield b.item()


def _parallel_offsets(segments, origin, along, across, length, d):
    delta = segments - origin
    x, y = (delta / along).real, -(delta / across).real
    t = y.mean(axis=1)
    parallel = abs(y[:, 1] - y[:, 0]) < 0.13 * t
    overlap = np.minimum(x.max(axis=1), length) - np.maximum(x.min(axis=1), 0)
    keep = parallel & (overlap > 0.53 * length) & (t < 0.72 * length)
    if d:
        keep &= (t > 0.46 * d) & (t < 0.93 * d)
    else:
        keep &= t > 0.052 * length
    return t[keep]


def _corner_item(scene, origin, u, v, a, b, t):
    # Arms extend from the virtual inner intersection along u and v.
    # March along each edge and both caps, tolerating sub-stroke offsets.
    tolerance = max(1.0, 0.078 * t)
    for along, across, length in ((u, v, a), (v, u, b)):
        x = np.linspace(0.74 * t, length, 49)
        edges = origin + x * along - t * np.array([0, 1, 0.3, 0.4, 0.5, 0.6, 0.7])[:, None] * across
        cap = origin + length * along - np.linspace(0, t, 21) * across
        offsets = np.linspace(-tolerance, tolerance, 5)[:, None]
        if (
            scene.sample(edges[2:]).mean(axis=1).max() > 0.33
            or scene.sample(cap + offsets * along).any(axis=0).mean() < 0.72
            or scene.sample(edges[:2, None, :] + offsets * across).any(axis=1).mean(axis=1).min() < 0.72
        ):
            return None
    # The center of the bend must itself be curved. Endpoints alone also
    # match square corners, and a wall can cross the true outer fillet.
    radii = t * np.linspace(0.12, 0.87, 16)
    theta = np.linspace(0, math.pi / 2, 29)
    ray = np.cos(theta) * u + np.sin(theta) * v
    center = origin + radii * (u + v)
    inner = center[:, None] - radii[:, None] * ray
    outer = inner - t * ray
    delta = np.linspace(-tolerance, tolerance, 5)[:, None] * ray
    hits = scene.sample(np.stack([inner, outer])[:, :, None, :] + delta).any(axis=2)
    support = hits.mean(axis=2)
    # Reject dense structural junctions: the two fillets, like the arms,
    # must bound a clear strip across the entire bend.
    strip = inner[:, None, :] - t * np.linspace(0.22, 0.78, 9)[:, None] * ray
    clear = scene.sample(strip).mean(axis=(1, 2)) < 0.18
    valid = (
        clear & (support[0] >= 0.70) & (support[1] >= 0.78) & (hits[1, :, 9:20].mean(axis=1) >= 0.82)
    )
    if not valid.any():
        return None
    k = np.argmax(valid * support.sum(axis=0))
    radius = radii[k]
    edges = []
    for along, across, length in ((u, v, a), (v, u, b)):
        p, q = origin + radius * along, origin + length * along
        edges.extend(((p, q), (p - t * across, q - t * across), (q, q - t * across)))
    bends = tuple(
        _Arc(center[k], r, np.angle(-u), np.angle(v / u)) for r in (radius, radius + t)
    )
    # Sample the entire finite edges up to their actual tangencies, including
    # the section between a small fillet and the first support probe.
    outline = np.concatenate(
        [np.linspace(p, q, math.ceil(abs(q - p)) + 1) for p, q in edges] + [inner[k], outer[k]]
    )
    middle = origin + ((a - t) * u + (b - t) * v) / 2
    box = _Box(middle, u, a + t, b + t)
    return _Item("table", box, 0.18 * t, outline, edges=tuple(edges), bends=bends)


def _corner_tables(scene, segments):
    if len(segments) < 2:
        return
    lengths = abs(segments[:, 1] - segments[:, 0])
    min_d = scene.axes.door or 0
    segments = segments[lengths > max(2.0, 0.84 * min_d)]
    ends = segments.ravel()
    tree = cKDTree(_xy(ends))
    for i, p in enumerate(ends):
        a = abs(ends[i ^ 1] - p)
        u = (ends[i ^ 1] - p) / a
        d = scene.axes.door
        for j in tree.query_ball_point([p.real, p.imag], 1.2 * d if d else 0.72 * a):
            if j <= i:
                continue
            q = ends[j]
            b = abs(ends[j ^ 1] - q)
            direction = (ends[j ^ 1] - q) / b
            if abs((direction / u).real) > 0.065:
                continue
            v = 1j * u * math.copysign(1, (direction / u).imag)
            x, y = ((p - q) / u).real, ((q - p) / v).real
            reach = d or min(a, b) * 0.65
            if min(x, y) < -0.13 * reach or max(x, y) > 0.82 * reach:
                continue
            origin = p - x * u
            first = _parallel_offsets(segments, origin, u, v, a + x, d)
            if not len(first):
                continue
            second = _parallel_offsets(segments, origin, v, u, b + y, d)
            for t1 in first:
                for t2 in second:
                    if abs(t1 - t2) > 0.12 * max(t1, t2):
                        continue
                    t = (t1 + t2) / 2
                    if not 2.6 * t < max(a + x, b + y) < 18 * t or min(a + x, b + y) < 1.5 * t:
                        continue
                    item = _corner_item(scene, origin, u, v, a + x, b + y, t)
                    if item is not None:
                        yield item


def _counter_pairs(segments, d):
    """Long parallel edges terminating together at both ends."""
    long = segments[abs(segments[:, 1] - segments[:, 0]) > 2.5 * d]
    for i, (p, q) in enumerate(long):
        a = abs(q - p)
        u = (q - p) / a
        z = (long[i + 1:] - p) / u
        offset = z.imag.mean(axis=1)
        t = abs(offset)
        lo, hi = z.real.min(axis=1), z.real.max(axis=1)
        match = (
            (t > 0.46 * d) & (t < 0.93 * d)
            & (a > 4 * t) & (a < 18 * t)
            & (abs(z[:, 0].imag - z[:, 1].imag) < 0.10 * t)
            & (abs(lo) < 0.46 * t) & (abs(hi - a) < 0.46 * t)
        )
        for j in np.flatnonzero(match):
            yield p + u * max(0, lo[j]), q + u * min(0, hi[j] - a), 1j * u * np.sign(offset[j]), t[j]


def _probe_return(scene, p, q, v, t):
    """Look for the shorter arm when only the long arm survived vectorization."""
    u = (q - p) / abs(q - p)
    # Search for both parallel strokes of the return, allowing for the
    # unknown fillet radius and the quantization of the long arm's endpoints.
    shifts = np.linspace(-0.95 * t, 0.35 * t, math.ceil(1.3 * t) + 1)
    origins = p + t * v + shifts * u
    samples = v * np.linspace(0.9 * t, 1.45 * t, 15)
    sides = origins[:, None, None] + samples - u * np.array([0, t])[:, None]
    score = scene.sample(sides).mean(axis=2).min(axis=1)
    if score.max() < 0.75:
        return None
    origin = origins[score.argmax()]
    a = ((q - origin) / u).real
    heights = np.arange(1.5 * t, a + 1)
    cross = origin - u * np.linspace(0.1 * t, 0.9 * t, 17)
    cap = scene.sample(cross + heights[:, None] * v).mean(axis=1)
    for b in heights[cap >= 0.8]:
        item = _corner_item(scene, origin, u, v, a, b, t)
        if item is not None:
            return item
    return None


def _fitted_counters(scene, free, corners):
    d = scene.axes.door
    if not d:
        return
    depths = [c.bends[1].r - c.bends[0].r for c in corners]
    straight = []
    for p, q, v, t in _counter_pairs(free, d):
        u = (q - p) / abs(q - p)
        caps = np.array([p, q])[:, None] + v * np.linspace(0, t, 17)
        closed = scene.sample(caps + u * np.array([-1, 0, 1])[:, None, None]).any(axis=0).mean(axis=1)
        if min(closed) >= 0.85:
            straight.append((p, q, u, v, t))
        elif max(closed) >= 0.85:
            if closed[0] > closed[1]:
                p, q = q, p
            for start, direction in ((p, v), (p + t * v, -v)):
                item = _probe_return(scene, start, start + q - p, direction, t)
                if item is not None:
                    depths.append(t)
                    yield item
                    break

    # A plain rectangle alone is ambiguous. Require the same worktop
    # depth as a rounded counter and two side walls bounding an alcove.
    for p, q, u, v, t in straight:
        if not any(abs(depth - t) < 0.10 * t for depth in depths):
            continue
        ends = np.array([p, q])[:, None]
        extension = v * np.linspace(0.1 * t, 0.9 * t, 17)
        walls = np.stack([ends - extension, ends + t * v + extension])
        hits = scene.sample(walls + u * np.array([-1, 0, 1])[:, None, None, None]).any(axis=0)
        if hits.mean(axis=2).min(axis=1).max() < 0.85:
            continue
        strip = np.linspace(p, q, 65) + v * np.linspace(0.25 * t, 0.75 * t, 9)[:, None]
        if scene.sample(strip).mean() > 0.08:
            continue
        r, s = p + t * v, q + t * v
        box = _Box((p + s) / 2, u, abs(q - p), t)
        yield _Item("table", box, 0.24 * t, edges=((p, q), (r, s), (p, r), (q, s)))

 

def _ink_counters(scene, grid_segments):
    """Recover a complete small rectangle when the grid pass owns one rail."""
    d = scene.axes.door
    if not d:
        return
    for p, q in grid_segments:
        length = abs(q - p)
        if not (4.0 * d < length < 18.0 * d):
            continue
        u = (q - p) / length
        v = 1j * u
        for sign in (-1, 1):
            for t in np.linspace(0.46 * d, 0.93 * d, 20):
                r, s = p + sign * t * v, q + sign * t * v
                path = np.linspace(r, s, 65)
                support = scene.sample(path + np.array([-1, 0, 1])[:, None] * v).any(axis=0).mean()
                if support < 0.72:
                    continue
                cap = np.linspace(0, sign * t, 17)
                caps = np.stack(
                    [
                        scene.sample(p + cap * v + u * off).mean()
                        for off in (-1.0, 0.0, 1.0)
                    ]
                    + [
                        scene.sample(q + cap * v + u * off).mean()
                        for off in (-1.0, 0.0, 1.0)
                    ]
                )
                if (caps.reshape(2, 3) >= 0.75).sum(axis=1).min() < 2:
                    continue
                interior = np.stack(
                    [
                        scene.sample(
                            np.linspace(p + sign * alpha * t * v, q + sign * alpha * t * v, 65)
                        ).mean()
                        for alpha in np.linspace(0.22, 0.78, 5)
                    ]
                )
                if interior.max() > 0.15:
                    continue
                box = _Box((p + s) / 2, u, length, t)
                yield _Item("table", box, 0.18 * t, edges=((p, q), (r, s), (p, r), (q, s)))
                break


def _inside(box, points, pad):
    z = box.local(points)
    return (abs(z.real) <= box.w / 2 + pad) & (abs(z.imag) <= box.h / 2 + pad)


def _follows_outline(paths, outline, pad):
    dist, _ = cKDTree(_xy(outline)).query(_xy(paths.ravel()))
    return (dist.reshape(paths.shape) <= pad).all(axis=1)


def _claim(item, paths, line_count):
    if not len(paths):
        return []
    inside = _inside(item.box, paths, item.pad).all(axis=1)
    if item.outline is not None:
        ids = np.flatnonzero(inside)
        inside[ids] &= _follows_outline(paths[ids], item.outline, item.pad)
        if item.name == "table":
            # A rail can be vectorized as a line or a shallow arc. Keep
            # aligned traces, but reject diagonal fragments at the fillets.
            ids = np.flatnonzero(inside)
            axis = (paths[ids, -1] - paths[ids, 0]) / item.box.u
            aligned = np.maximum(abs(axis.real), abs(axis.imag)) > 0.94 * abs(axis)
            inside[ids] = aligned
            # A quarter arc has a diagonal chord. Only accept such an arc
            # when its entire path follows one of the two finite bends.
            arc_ids = ids[(ids >= line_count) & ~aligned]
            if len(arc_ids):
                for bend in item.bends:
                    samples = bend.points(math.ceil(abs(bend.span) * bend.r) + 1)
                    inside[arc_ids] |= _follows_outline(paths[arc_ids], samples, item.pad)
    elif item.name == "table":
        z = item.box.local(paths)
        # Only edges or full-depth dividers. Leave the knee space to the chair.
        edge = (abs(abs(z.imag) - item.box.h / 2) < item.pad).all(axis=1)
        divider = (np.ptp(z.real, axis=1) < item.pad) & (np.ptp(z.imag, axis=1) > 0.65 * item.box.h)
        inside &= edge | divider
    return np.flatnonzero(inside)


def _outline_distance(item, path):
    if item.outline is not None:
        distances, _ = cKDTree(_xy(item.outline)).query(_xy(path))
        return distances.mean()
    z = item.box.local(path)
    dx = abs(z.real) - item.box.w / 2
    dy = abs(z.imag) - item.box.h / 2
    # Beyond a corner, measure to the endpoint of each finite edge.
    vertical = np.hypot(dx, np.maximum(dy, 0))
    horizontal = np.hypot(dy, np.maximum(dx, 0))
    return np.minimum(vertical, horizontal).mean()


def _path_owners(items, paths, line_count):
    """Resolve overlaps before filtering classes. Paths are lines followed by arcs."""
    explicit = {}
    candidates = defaultdict(list)
    for item in items:
        # A back or tabletop identified by its arc takes precedence over
        # another object's padded bounding box.
        for i in item.arc_ids:
            explicit.setdefault(line_count + i, item.name)
        if item.name == "table" and (item.circle is not None or item.arc_ids or not item.pad):
            continue
        for i in _claim(item, paths, line_count):
            candidates[int(i)].append(item)

    for i, matches in candidates.items():
        if i in explicit:
            continue
        # A desk edge can run through a tucked-in seat, while a nearby
        # chair edge can lie just inside the desk's tolerance.
        owner = matches[0]
        if len(matches) > 1:
            owner = min(matches, key=lambda item: _outline_distance(item, paths[i]))
        yield i, owner.name
    yield from explicit.items()


def _coverage(paths):
    """Index strokes at pixel spacing, including long unsplit desk edges."""
    points = []
    for path in paths:
        steps = max(1, math.ceil(abs(np.diff(path)).max()))
        points.append(np.linspace(path[:-1], path[1:], steps, endpoint=False).ravel())
        points.append(path[-1:])
    return cKDTree(_xy(np.concatenate(points) if points else np.empty(0, complex)))


def _missing_runs(scene, covered, path, normal, *, circular_rim=False):
    # Only reconstruct ink-supported portions of a confirmed contour.
    hits = scene.sample(path + normal * np.array([-1, 0, 1])[:, None]).any(axis=0)
    if circular_rim:
        hits |= scene.sample(path + np.array([1, -1, 1j, -1j])[:, None]).any(axis=0)
    if hits.mean() < 0.80:
        return
    distance, _ = covered.query(_xy(path))
    missing = hits & (distance > _COVERAGE_TOLERANCE)
    changes = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    for start, end in changes.reshape(-1, 2):
        if end - start >= 4:
            yield max(0, start - 1), min(len(path) - 1, end)


def _recover_table(item, scene, covered, out):
    for p, q in item.edges:
        path = np.linspace(p, q, math.ceil(abs(q - p)) + 1)
        normal = 1j * (q - p) / abs(q - p)
        for i, j in _missing_runs(scene, covered, path, normal):
            a, b = path[i], path[j]
            out.recovered_lines.append(LinePrimitive(a.real, a.imag, b.real, b.imag, semantic="table"))
    for bend in item.bends:
        path = bend.points(math.ceil(abs(bend.span) * bend.r) + 1)
        for i, j in _missing_runs(scene, covered, path, (path - bend.c) / bend.r,
                                  circular_rim=item.envelope is not None):
            a, b = path[i], path[j]
            out.recovered_arcs.append(
                ArcPrimitive(
                    a.real, a.imag, bend.r, bend.r, 0, int(bend.span > 0),
                    b.real, b.imag, bend.c.real, bend.c.imag, semantic="table",
                )
            )
    if item.outline is None or not scene.axes.door:
        return
    # Raster extraction often loses the two circular strokes at a rounded
    # corner while retaining the straight rails. Search the confirmed
    # worktop's four corners for a pair of concentric quarter arcs.
    u = item.box.u
    v = 1j * u
    d = scene.axes.door
    offsets = np.linspace(0.55 * d, 1.45 * d, 13)
    radii = np.linspace(0.20 * d, 1.45 * d, 42)
    theta = np.linspace(0, math.pi / 2, 25)
    candidates = []
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        for ox in offsets:
            for oy in offsets:
                corner = item.box.c + sx * u * item.box.w / 2 + sy * v * item.box.h / 2
                center = corner - sx * ox * u - sy * oy * v
                values = []
                for r in radii:
                    ray = sx * np.cos(theta) * u + sy * np.sin(theta) * v
                    path = center + r * ray
                    normal = ray
                    support = scene.sample(
                        path[None, :] + np.array([-1, 0, 1])[:, None] * normal
                    ).any(axis=0).mean()
                    values.append(support)
                values = np.asarray(values)
                good = np.flatnonzero(values >= 0.74)
                if len(good) < 2:
                    continue
                for a, b in combinations(good, 2):
                    if radii[b] - radii[a] < 0.20 * d or values[a] + values[b] < 1.65:
                        continue
                    if not 0.30 <= radii[a] / radii[b] <= 0.78:
                        continue
                    endpoint_a = center + sx * radii[b] * u
                    endpoint_b = center + sy * radii[b] * v
                    za = (endpoint_a - item.box.c) / u
                    zb = (endpoint_b - item.box.c) / u
                    boundary = abs(abs(za.real) - item.box.w / 2) + abs(abs(zb.imag) - item.box.h / 2)
                    if boundary > 0.20 * d:
                        continue
                    candidates.append(
                        (values[a] + values[b] - 0.02 * boundary / d, center, sx, sy, radii[a], radii[b])
                    )
    if not candidates:
        return
    _, center, sx, sy, inner_r, outer_r = max(candidates, key=lambda x: (x[0], x[5]))
    for radius in (inner_r, outer_r):
        ray = sx * np.cos(theta) * u + sy * np.sin(theta) * v
        path = center + radius * ray
        distance, _ = covered.query(_xy(path))
        if (distance <= _COVERAGE_TOLERANCE).all():
            continue
        a, b = path[0], path[-1]
        out.recovered_arcs.append(
            ArcPrimitive(
                    a.real, a.imag, radius, radius, 0, 0,
                b.real, b.imag, center.real, center.imag, semantic="table",
            )
        )


def _recover_chair(item, scene, covered):
    """Trace only missing ink in the confirmed chair, in original coordinates."""
    x0, y0, x1, y1 = item.box.bounds()
    left, top = max(0, math.floor(x0 - item.pad)), max(0, math.floor(y0 - item.pad))
    right, bottom = math.ceil(x1 + item.pad) + 1, math.ceil(y1 + item.pad) + 1
    roi = np.s_[top:bottom, left:right]
    ink = scene.ink[roi]
    yy, xx = np.indices(ink.shape)
    points = (xx + left) + 1j * (yy + top)
    local = ink & _inside(item.box, points, item.pad * 0.55)
    if not local.any():
        return
    size = max(item.box.w, item.box.h)
    # A diagonal pixel adjacent to an existing chair edge is covered too.
    margin = max(1.5, 0.055 * size)
    distance, _ = covered.query(_xy(points[local]))
    missing = local.copy()
    missing[local] = distance > margin
    if not missing.any():
        return
    skeleton = skeletonize_zhang_suen(local)
    for chain, _ in _trace_chains(skeleton):
        simplified = _rdp(chain, epsilon=max(0.65, 0.029 * size))
        for p, q in pairwise(simplified):
            length = np.linalg.norm(p - q)
            if length < 0.08 * size:
                continue
            x, y = np.rint(np.linspace(p, q, 9)).astype(int).T
            if missing[y, x].mean() >= 0.44:
                yield LinePrimitive(
                    p[0] + left,
                    p[1] + top,
                    q[0] + left,
                    q[1] + top,
                    semantic="chair",
                    stroke_width=max(1.0, 0.052 * size),
                )


def _fold_arcs(item, curves):
    """A turned-down cover has a diagonal edge and a parallel curved fold."""
    b = item.box
    pillow, fold = item.details
    u = b.u if b.local(pillow.c).real > 0 else -b.u
    z = (fold.c-b.c)/u
    side = -math.copysign(1., z.imag)
    w, h = fold.along(u)
    # Work from the head-facing edge of the narrow cavity. Check for
    # the diagonal in the open half before rounding any straight seams.
    edge = z.real + w/2 + 1
    slope = (w+2)/(b.h/4)
    y = np.linspace(.18, .46, 17)*b.h
    path = b.c + u*(edge + w/2 - slope*y + 1j*side*y)
    support = path + np.arange(-1, 2)[:, None]*u
    hits = ndi.map_coordinates(curves.ink, (support.imag, support.real), order=0)
    if hits.any(0).mean() < .8:
        return

    def seam(center, radius, start, stop):
        # Mirroring reverses traversal. Keep every output sweep negative.
        normal = u*np.exp(1j*side*(start if side < 0 else stop))
        curves.bend("bed", b.c + u*center, radius, normal, stop-start)

    angle = math.atan(slope)
    radius = h/2
    half_gap = (w+2)/6
    axis = 1j*side
    seam(edge - radius - axis*half_gap, radius, 0., angle)
    # The second seam starts with a tight turn, then flattens towards
    # the side rail. Solve the radius from the remaining transverse span
    # and keep the tangent continuous across the change of curvature.
    start = edge - radius + axis*half_gap
    join = angle/3
    seam(start, radius, 0., join)
    point = start + radius*np.exp(axis*join)
    stop = join + angle/2
    outer = (b.h/2 - abs(point.imag))/(math.sin(stop) - math.sin(join))
    if outer > radius:
        seam(point - outer*np.exp(axis*join), outer, join, stop)


def _upholstery_arcs(item, curves):
    b = item.box
    if item.name == "sofa":
        back, left, right, *seats = item.details
        for arm in (left, right):
            w, h = arm.along(b.u)
            curves.corners("sofa", arm.c, b.u, w+2, h+2, .24*w)
        # The continuous back gives the span of the upholstered body.
        curves.corners("sofa", b.c, b.u, back.w+2, b.h+2, .07*b.h)
        # Only the shared ends of adjacent seats have a pair of
        # independent fillets. The armrests occupy the outside edges.
        for a, z in pairwise(seats):
            aw, ah = a.along(b.u)
            zw, zh = z.along(b.u)
            gap = ((z.c-a.c)/b.u).real - (aw+zw)/2
            if abs(gap) > .25*min(aw, zw):
                continue
            seam = (a.c+z.c)/2 + b.u*(aw-zw)/4
            r = .06*min(ah, zh)
            for sign in (-1, 1):
                curves.corners("sofa", seam-sign*2*r*b.u, b.u, 4*r, (ah+zh)/2+2, r, (sign,))
    if item.name == "bed":
        _fold_arcs(item, curves)
        # A thin headboard sits outside the rounded mattress.
        head = b.local(item.details[0].c).real
        board = .06*b.h
        c = b.c - math.copysign(board/2, head)*b.u
        curves.corners("bed", c, b.u, b.w-board, b.h+2, .09*b.h)
        pillow = item.details[0]
        width, length = pillow.along(b.u)
        # The short seams bow into the pillow, with sagitta measured
        # relative to the end chord, independently of mattress length.
        chord = width + 2
        sag = .07*chord
        radius = chord**2/(8*sag) + sag/2
        angle = math.asin(chord/(2*radius))
        for side in (-1, 1):
            axis = 1j*side*b.u
            center = pillow.c + axis*(length/2 + 1 + radius-sag)
            curves.bend("bed", center, radius, -axis*np.exp(1j*angle), 2*angle)


def _unique(items):
    kept = []
    for item in items:
        b = item.box
        if any(
            other.name == item.name and abs(other.box.c - b.c) < 0.33 * min(b.w, b.h) for other in kept
        ):
            continue
        kept.append(item)
    return kept


def detect_furniture(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    frameset: FrameSet | None,
    artifacts: PreprocessArtifacts | None = None,
    *,
    blocked_line_indices=None,
    blocked_circle_indices=None,
    allowed_semantics=None,
    verified_door_count=0,
    structural_mode=False,
    probe: bool | None = None,
) -> FurnitureResult:
    """Return ownership, local repairs and world-space AABBs for furniture.

    Probe mode runs the same candidate recognition but returns only immutable
    furniture regions, leaving every primitive ownership field empty.
    """
    out = FurnitureResult()
    probing = probe is True
    allowed = _CLASSES if allowed_semantics is None else _CLASSES.intersection(allowed_semantics)
    if structural_mode:
        return out
    ink = getattr(artifacts, "ink_mask", None)
    size = max(
        (getattr(obj, key, 0) for obj in (artifacts, frameset) for key in ("width", "height")),
        default=0,
    )
    if ink is not None:
        ink = np.asarray(ink, dtype=bool)
        size = max(size, *ink.shape)
    if not size:
        # Estimated frames use the canvas center as their common origin.
        origin_xy = getattr(getattr(frameset, "primary", None), "origin", (0, 0))
        size = 2 * max(origin_xy)
    if not size:
        size = max(
            [
                0,
                *(max(l.x1, l.y1, l.x2, l.y2) for l in lines),
                *(max(o.cx, o.cy) + o.r for o in circles),
                *(max(a.x1, a.y1, a.x2, a.y2) for a in arcs),
            ]
        )
    full = size >= 2500
    # A complete seat ring or a repeated group inside a closed room supplies
    # its own architectural evidence, even on a sheet with few door swings.
    groups_only = full and verified_door_count < 3
    # This is the first recovery stage with an arc output after fixture
    # ownership has been established. Only labelled fixtures participate.
    if ink is not None and not (probing or groups_only):
        out.recovered_arcs.extend(recover_fixture_arcs(
            lines, arcs, circles, ink, frameset, allowed_semantics
        ))
    if not allowed or (groups_only and not allowed.intersection({"table", "chair"})):
        return out

    axes = _frames(frameset, full)
    segments = np.array(
        [(complex(l.x1, l.y1), complex(l.x2, l.y2)) for l in lines], dtype=complex
    ).reshape(-1, 2)
    curves = [_arc(a) for a in arcs]
    origin = 0j
    raster = ink is None or not ink.any()
    if raster:
        ink, origin = _raster(segments, curves, circles, axes.door or _CANONICAL_DOOR)
    scene = _Scene(ink, origin, axes)
    blocked = set() if blocked_line_indices is None else set(blocked_line_indices)
    blocked_circles = set() if blocked_circle_indices is None else set(blocked_circle_indices)
    # Keep competitors even for a single-class request. For example, a
    # cushion and armrest look like an office chair without the whole sofa.
    items = [] if groups_only else [*_beds(scene), *_sofas(scene)]
    pairs = list(_arc_pairs(curves))
    curved = [] if groups_only else list(_curved_seats(scene, curves, pairs))
    office = [] if groups_only else list(_office_seats(scene))
    tops = _round_tops(circles, curves, pairs, blocked_circles)
    items.extend(_round_tables(scene, tops, curved, curves, rings_only=groups_only))
    items.extend(_array_tables(scene))
    if not raster:
        reserved = [complex(o.cx, o.cy) for i, o in enumerate(circles)
                    if i in blocked_circles or o.semantic not in (None, "table")]
        items.extend(_round_tables(scene, _ink_tops(scene), (), (), rings_only=groups_only, reserved=reserved))
    if not groups_only:
        items.extend(_desks(scene, office))
        items.extend(_dining_tables(scene, office + curved))
        items.extend(_paired_dining_tables(scene))
        corners = list(_corner_tables(scene, segments))
        items.extend(corners)
    if not raster and not groups_only:
        # Grid ownership is provisional at this stage. A complete, ink-
        # supported counter may reclaim its outline even when the grid pass
        # locked the four constituent segments.
        free = [
            i for i, line in enumerate(lines)
            if line.semantic in (None, "table", "grid")
        ]
        items.extend(_fitted_counters(scene, segments[free], corners))
        grid = np.flatnonzero([line.semantic == "grid" for line in lines])
        if len(grid):
            items.extend(_ink_counters(scene, segments[grid]))
    if not full:
        # In crops an isolated chair may be the entire drawing.
        items.extend(s.item() for s in curved)
        for seat in office:
            if not any(_inside(i.box, seat.box.c, i.pad) for i in items):
                items.append(seat.item())

    if not any(item.name in allowed for item in items):
        return out
    line_paths = np.linspace(segments[:, 0], segments[:, 1], 25, axis=1)
    arc_paths = np.array([a.points(25) for a in curves], dtype=complex).reshape(-1, 25)
    paths = np.concatenate([line_paths, arc_paths])
    items = sorted(_unique(items), key=lambda i: i.name == "table")
    regions = tuple(
        (*map(float, (item.envelope or item.box).bounds()), item.name)
        for item in items
        if item.name in allowed
    )
    if probing:
        return FurnitureResult(furniture_regions=regions)
    out.furniture_regions = regions
    out.furniture_boxes.extend(regions)
    owned = defaultdict(list)
    for i, name in _path_owners(items, paths, len(lines)):
        if i < len(lines):
            available = i not in blocked and lines[i].semantic in (None, name)
        else:
            available = arcs[i - len(lines)].semantic in (None, name)
        if not available:
            continue
        owned[name].append(paths[i])
        if name not in allowed:
            continue
        if i < len(lines):
            out.line_labels[i] = name
        else:
            out.arc_labels[i - len(lines)] = name

    if not raster:
        upholstery = [i for i in items if i.name in allowed and i.details]
        if upholstery:
            recovery = _CurveRecovery(ink, arcs)
            for item in upholstery:
                _upholstery_arcs(item, recovery)
            out.recovered_arcs.extend(recovery.arcs)

    # A chair touching the tabletop is not evidence that the top itself
    # has been traced. Only table strokes count towards its coverage.
    covered = None if raster or "table" not in allowed else _coverage(owned["table"])
    for item in items:
        if item.name in allowed:
            if item.circle is not None:
                out.circle_labels[item.circle] = item.name
            if item.name == "table" and covered is not None:
                _recover_table(item, scene, covered, out)
    if not raster and "chair" in allowed and any(item.name == "chair" for item in items):
        # Include table contours even for a chair-only request, so a desk
        # edge crossing a tucked seat cannot be traced as a chair stroke.
        for item in items:
            if item.name == "table":
                owned["table"].extend(np.array(edge) for edge in item.edges)
                if item.circle is not None or (item.bends and not item.edges):
                    b = item.box
                    owned["table"].append(_Arc(b.c, b.w / 2, 0, math.tau).points(65))
        covered = _coverage(owned["table"] + owned["chair"])
        for item in items:
            if item.name == "chair":
                out.recovered_lines.extend(_recover_chair(item, scene, covered))
    return out
