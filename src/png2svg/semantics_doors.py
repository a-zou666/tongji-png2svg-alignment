"""Door assemblies from radial leaves, verified swing sectors and wall gaps.

Coordinates are complex numbers in the drawing plane. Dividing a displacement
by a unit direction yields its along-axis and signed transverse coordinates.
Arc indices are stable. Verified swings can replace clipped arcs in place
or add missing strokes at the end of a mutable list.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Collection, Iterable, Iterator, MutableSequence, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain

import numpy as np
from scipy.spatial import cKDTree

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .drawing_frame import FrameSet
from .geometry import svg_arc_midpoint

__all__ = ["DoorResult", "detect_doors"]

_SINGLE = "single_leaf_door"
_DOUBLE = "double_leaf_door"
_UNEQUAL = "unequal_leaf_double_door"
_OTHER = "other_door"
_CLASSES = {_SINGLE, _DOUBLE, _UNEQUAL, _OTHER}
_EPS = 1e-7
_MIN_INK = 0.85
_MIN_RATIO = 0.36
_HINGE_CLIP = 0.22
_DOUBLE_WIDTH = (1.75, 2.35)  # opening width in units of the observed radius
_STANDARD_SPANS = (60.0, 90.0)
_END_TOLERANCE = 4


@dataclass
class DoorResult:
    """Count physical assemblies, record one radius per swing and one gap per door."""

    line_labels: dict[int, str] = field(default_factory=dict)
    arc_labels: dict[int, str] = field(default_factory=dict)
    verified_door_count: int = 0
    door_radii: list[float] = field(default_factory=list)
    door_openings: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Line:
    idx: int
    a: complex
    b: complex

    @property
    def length(self) -> float:
        return abs(self.b - self.a)

    def oriented(self, origin: complex) -> tuple[complex, complex]:
        return (self.a, self.b) if abs(self.a - origin) <= abs(self.b - origin) else (self.b, self.a)


class _Lines:
    """Index both endpoints so short nearby pieces can be found on large sheets."""

    def __init__(self, lines: Sequence[LinePrimitive]):
        self.items = [
            _Line(i, complex(l.x1, l.y1), complex(l.x2, l.y2))
            for i, l in enumerate(lines)
            if not l.is_dashed and (l.x1, l.y1) != (l.x2, l.y2)
        ]
        self.by_id = {line.idx: line for line in self.items}
        points = [(p.real, p.imag) for line in self.items for p in (line.a, line.b)]
        self.tree = cKDTree(np.asarray(points).reshape(-1, 2))

    def near(self, p: complex, distance: float) -> Iterator[_Line]:
        ids = self.tree.query_ball_point((p.real, p.imag), distance)
        for i in sorted({j // 2 for j in ids}):
            yield self.items[i]


@dataclass(frozen=True, slots=True)
class _Arc:
    idx: int
    center: complex
    r: float
    points: tuple[complex, ...]
    span: float


@dataclass(frozen=True, slots=True)
class _Swing:
    hinge: complex
    tip: complex  # open leaf tip, determines the side of the swing
    closed: complex  # only this end of the arc may meet its partner
    leaf_lines: tuple[int, ...]
    arc_indices: tuple[int, ...]
    r: float
    span_deg: float
    leaf_ink: float
    arc_ink: float
    error: float

    def as_arc(self) -> ArcPrimitive:
        start, end = self.tip, self.closed
        if ((end - self.hinge) / (start - self.hinge)).imag > 0:
            start, end = end, start
        return ArcPrimitive(
            start.real, start.imag, self.r, self.r, 0, 0,
            end.real, end.imag, self.hinge.real, self.hinge.imag,
        )


def _radius_limits(frameset: FrameSet | None, artifacts: PreprocessArtifacts | None) -> tuple[float, float]:
    scale = getattr(frameset, "scale", frameset)
    size = 4120 * getattr(frameset, "_canvas_factor", getattr(scale, "canvas_factor", 0.0))
    for canvas in (frameset, artifacts):
        size = max(size, getattr(canvas, "width", 0), getattr(canvas, "height", 0))
    if getattr(artifacts, "ink_mask", None) is not None:
        size = max(size, *artifacts.ink_mask.shape)
    return (13.0, 130.0) if size >= 2500 else (10.0, 140.0)


def _circular_arc(idx: int, arc: ArcPrimitive) -> _Arc | None:
    a, b = complex(arc.x1, arc.y1), complex(arc.x2, arc.y2)
    r = arc.rx
    if arc.large_arc or r <= 0 or abs(b - a) < _EPS:
        return None
    center = complex(arc.cx, arc.cy)
    if center == 0 or max(abs(abs(p - center) - r) for p in (a, b)) > max(0.5, 0.02 * r):
        svg = svg_arc_midpoint(arc.x1, arc.y1, r, arc.large_arc, arc.sweep, arc.x2, arc.y2)
        if svg is None:
            return None
        center = complex(svg[2], svg[3])
    angle = cmath.phase((b - center) / (a - center))
    span = abs(math.degrees(angle))
    if span > 115 + _EPS:
        return None
    points = tuple(center + (a - center) * cmath.exp(1j * angle * k / 4) for k in range(5))
    return _Arc(idx, center, r, points, span)


# A small neighborhood tolerates subpixel SVG coordinates and thin raster strokes.
_OFFSETS = {d: np.mgrid[-d : d + 1, -d : d + 1].reshape(2, -1, 1) for d in (1, 2)}
_T = np.linspace(0, 1, 65)


def _coverage(mask: np.ndarray, path: np.ndarray, r: float) -> float:
    height, width = mask.shape
    dy, dx = _OFFSETS[2 if r >= 70 else 1]
    x = np.rint(path.real).astype(int) + dx
    y = np.rint(path.imag).astype(int) + dy
    valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    ink = mask[y.clip(0, height - 1), x.clip(0, width - 1)]
    return float(np.mean(np.any(valid & (ink != 0), axis=0)))


def _vector_swings(arc: _Arc, line: _Line) -> Iterator[_Swing]:
    """Without a raster, a leaf must reach the center and an actual arc endpoint."""
    h, p = line.oriented(arc.center)
    r = arc.r
    if abs(h - arc.center) > max(1.5, 0.14 * r) or not 0.85 * r <= line.length <= 1.18 * r:
        return
    tip, closed = sorted((arc.points[0], arc.points[-1]), key=lambda q: abs(p - q))
    if abs(p - tip) <= max(1.5, 0.15 * r):
        error = (abs(h - arc.center) + abs(p - tip)) / r
        yield _Swing(arc.center, tip, closed, (line.idx,), (arc.idx,), r, arc.span, 1, 1, error)


def _fits(arc: _Arc, h: complex, p: complex) -> Iterator[tuple[complex, float]]:
    """Refit a short arc with its center constrained to the observed leaf axis.

    Fit radius by mean distance at each trial center. A clipped leaf may start
    inside the swing, while a biased short-arc center may fall off the leaf.
    """
    yield arc.center, arc.r
    unit = (p - h) / abs(p - h)
    projection = ((arc.center - h) / unit).real
    for shift in (projection, *(arc.r * i / 20 for i in range(-5, 5))):
        center = h + shift * unit
        radius = sum(abs(q - center) for q in arc.points) / len(arc.points)
        if 0.64 * arc.r <= radius <= 1.36 * arc.r:
            yield center, radius


def _ink_swings(
    arc: _Arc, line: _Line, mask: np.ndarray, limits: tuple[float, float]
) -> Iterator[_Swing]:
    h, p = line.oriented(arc.center)
    if min(abs(p - arc.points[0]), abs(p - arc.points[-1])) > 0.67 * arc.r:
        return
    unit = (p - h) / abs(p - h)
    best: dict[int, _Swing] = {}
    for center, r in _fits(arc, h, p):
        if not limits[0] - _EPS <= r <= limits[1] + _EPS:
            continue
        tip = center + r * unit
        if line.length > 1.18 * r or abs(tip - p) > 0.27 * r or abs(h - center) > 0.32 * r:
            continue
        residual = math.sqrt(sum((abs(q - center) - r) ** 2 for q in arc.points) / len(arc.points))
        if residual > 0.052 * r + 0.75:
            continue
        # Project the fitted piece into the leaf's reference frame. Only extend
        # in the direction away from that leaf, never flip the two endpoints.
        angles = [math.degrees(cmath.phase((q - center) / unit)) for q in arc.points]
        sign = 1 if sum(angles) > 0 else -1
        start, end = sorted((sign * angles[0], sign * angles[-1]))
        if not -10 <= start <= 40 or end > 115 + _EPS:
            continue
        leaf_ink = _coverage(mask, center + r * unit * _T, r)
        if leaf_ink < _MIN_INK:
            continue
        for span in (end, *_STANDARD_SPANS):
            if span < 32 - _EPS or not -_END_TOLERANCE <= span - end <= 50:
                continue
            sector = center + r * unit * np.exp(1j * math.radians(sign * span) * _T)
            arc_ink = _coverage(mask, sector, r)
            if arc_ink < _MIN_INK:
                continue
            error = (
                2 - leaf_ink - arc_ink + residual / r
                + 0.25 * (abs(h - center) + abs(tip - p)) / r
                + 0.05 * abs(r - arc.r) / arc.r
            )
            # Prefer a supported continuation over stopping at a fragment.
            if span not in _STANDARD_SPANS:
                error += 0.04
            key = round(span)
            if key not in best or error < best[key].error:
                best[key] = _Swing(
                    center, tip, complex(sector[-1]), (line.idx,), (arc.idx,), r, span,
                    leaf_ink, arc_ink, error,
                )
    yield from best.values()


def _include_fragments(s: _Swing, arcs: list[_Arc], *, mirror: bool = False) -> _Swing:
    """Own only pieces inside the verified sector, including short split arcs."""
    direction = s.tip - s.hinge
    sign = 1 if ((s.closed - s.hinge) / direction).imag > 0 else -1
    indices = list(s.arc_indices)
    # A clipped mirror arc can have a biased fitted center. Its samples
    # must still follow the circle fixed by the opposite leaf.
    center_tol, radial_tol, angle_tol = (0.5, 0.065, 6) if mirror else (0.3, 0.045, 3)
    for arc in arcs:
        if arc.idx in indices or abs(arc.center - s.hinge) > center_tol * s.r:
            continue
        for p in arc.points:
            z = (p - s.hinge) / direction
            angle = sign * math.degrees(cmath.phase(z))
            if abs(abs(z) - 1) > radial_tol or not -angle_tol <= angle <= s.span_deg + angle_tol:
                break
        else:
            indices.append(arc.idx)
    return replace(s, arc_indices=tuple(indices)) if len(indices) > len(s.arc_indices) else s


def _swings(
    lines: _Lines, arcs: list[_Arc], blocked: set[int], mask: np.ndarray | None,
    limits: tuple[float, float],
) -> list[_Swing]:
    swings = []
    for arc in arcs:
        if mask is None and arc.span < 32 - _EPS:
            continue
        for line in lines.near(arc.center, 0.56 * arc.r + 1.5):
            if line.idx in blocked or not 0.48 * arc.r <= line.length <= 1.68 * arc.r:
                continue
            if mask is None:
                swings.extend(_vector_swings(arc, line))
            else:
                swings.extend(_ink_swings(arc, line, mask, limits))
    if mask is not None:
        swings = [_include_fragments(s, arcs) for s in swings]
    return sorted(swings, key=lambda swing: swing.error)


def _pair(a: _Swing, b: _Swing) -> tuple[float, str] | None:
    r = max(a.r, b.r)
    ratio = min(a.r, b.r) / r
    gap = abs(a.closed - b.closed)
    axis = b.hinge - a.hinge
    mismatch = abs(abs(axis) / (a.r + b.r) - 1)
    if ratio < _MIN_RATIO - _EPS or gap > max(4.5, 0.14 * r) or mismatch > 0.18:
        return None
    # Both closed radii must point along the opening, toward one another.
    e = axis / abs(axis)
    alignment = min(((a.closed - a.hinge) / e).real / a.r, ((b.hinge - b.closed) / e).real / b.r)
    if alignment < math.cos(math.radians(12)):
        return None
    # The imaginary projection is cross(e, open_tip - hinge).
    if ((a.tip - a.hinge) / e).imag * ((b.tip - b.hinge) / e).imag <= 0:
        return None
    label = _DOUBLE if ratio >= 0.82 - _EPS else _UNEQUAL
    return a.error + b.error + gap / r + mismatch, label


def _arc_pairs(swings: list[_Swing]) -> Iterator[tuple[_Swing, _Swing]]:
    if not swings:
        return
    tree = cKDTree([(s.closed.real, s.closed.imag) for s in swings])
    for i, j in sorted(tree.query_pairs(max(4.5, 0.14 * max(s.r for s in swings)))):
        yield swings[i], swings[j]


def _assemblies(
    swings: list[_Swing], recovered: Iterable[tuple[_Swing, _Swing]],
    mirrors: Iterable[tuple[_Swing, _Swing]] = (),
) -> Iterator[tuple[str, tuple[_Swing, ...]]]:
    """Keep inferred sectors with their supporting partner and reserve pairs before singles."""
    pairs = []
    for a, b in chain(_arc_pairs(swings), recovered):
        # A short tangent at the meeting point can belong to both sectors.
        # Radial leaves and fitted arcs must remain independent.
        if (
            a.leaf_lines[0] in b.leaf_lines or b.leaf_lines[0] in a.leaf_lines
            or set(a.arc_indices).intersection(b.arc_indices)
        ):
            continue
        match = _pair(a, b)
        if match is not None:
            pairs.append((*match, a, b))

    used_lines: set[int] = set()
    used_arcs: set[int] = set()

    def available(s: _Swing) -> bool:
        return used_lines.isdisjoint(s.leaf_lines) and used_arcs.isdisjoint(s.arc_indices)

    # Reserve independently fitted pairs before trying symmetric completions.
    fitted = ((label, a, b) for _, label, a, b in sorted(pairs, key=lambda pair: pair[:2]))
    for label, a, b in chain(fitted, ((_DOUBLE, a, b) for a, b in mirrors)):
        if available(a) and available(b):
            for s in (a, b):
                used_lines.update(s.leaf_lines)
                used_arcs.update(s.arc_indices)
            if a.arc_indices and b.arc_indices:
                yield label, tuple(sorted((a, b), key=lambda s: s.arc_indices))
            else:
                yield label, tuple(sorted((a, b), key=lambda s: s.leaf_lines[0]))
    for s in swings:
        if available(s):
            used_lines.update(s.leaf_lines)
            used_arcs.update(s.arc_indices)
            yield _SINGLE, (s,)


def _polyline_sector(
    lines: _Lines, blocked: set[int], mask: np.ndarray, leaf: int,
    h: complex, tip: complex, meeting: complex,
) -> _Swing | None:
    """When no arc survived fitting, verify the union of tangent chord intervals."""
    r = abs(tip - h)
    u = (tip - h) / r
    angle = cmath.phase((meeting - h) / u)
    span = abs(math.degrees(angle))
    if not 32 - _EPS <= span <= 115 + _EPS:
        return None
    pieces = []
    for line in lines.near(h, 1.07 * r):
        if line.idx in blocked or line.idx == leaf or line.length > 0.72 * r:
            continue
        a, b = (line.a - h) / u, (line.b - h) / u
        if max(abs(abs(a) - r), abs(abs(b) - r)) > max(1.5, 0.065 * r):
            continue
        if abs(abs(a) - abs(b)) > 0.25 * line.length:
            continue
        lo, hi = sorted((cmath.phase(a) / angle, cmath.phase(b) / angle))
        if -0.08 <= lo < 1 and 0 < hi <= 1.08:
            pieces.append((max(0.0, lo), min(1.0, hi), line.idx))
    extent = covered = 0.0
    for lo, hi, _ in sorted(pieces):
        covered += max(0.0, hi - max(lo, extent))
        extent = max(extent, hi)
    if covered < 0.70:
        return None
    leaf_ink = _coverage(mask, h + r * u * _T, r)
    arc_ink = _coverage(mask, h + r * u * np.exp(1j * angle * _T), r)
    if min(leaf_ink, arc_ink) < _MIN_INK:
        return None
    ids = (leaf, *(i for _, _, i in pieces))
    error = (1 - covered) + (2 - leaf_ink - arc_ink)
    return _Swing(h, tip, meeting, ids, (), r, span, leaf_ink, arc_ink, error)


def _mixed_pairs(
    anchor: _Swing, lines: _Lines, mask: np.ndarray, blocked: set[int], limits: tuple[float, float],
) -> Iterator[tuple[_Swing, _Swing]]:
    """Fit the other leaf independently along the verified closed radius."""
    axis = (anchor.closed - anchor.hinge) / anchor.r
    low = max(limits[0], anchor.r * _MIN_RATIO)
    high = min(limits[1], anchor.r / _MIN_RATIO)
    middle = anchor.closed + axis * (low + high) / 2
    for line in lines.near(middle, (high - low) / 2 + _HINGE_CLIP * high):
        if line.idx in blocked or not (1 - _HINGE_CLIP) * low <= line.length <= (1 + _HINGE_CLIP) * high:
            continue
        for h, p in ((line.a, line.b), (line.b, line.a)):
            u = (p - h) / line.length
            # From the meeting point to the open tip we travel r along the
            # opening, then r along the leaf. The hinge end may be clipped.
            if abs(axis + u) < _EPS:
                continue
            r = ((p - anchor.closed) / (axis + u)).real
            if not low - _EPS <= r <= high + _EPS:
                continue
            hinge = anchor.closed + r * axis
            tip = hinge + r * u
            if abs(h - hinge) > _HINGE_CLIP * r or abs(p - tip) > max(1.5, 0.08 * r):
                continue
            other = _polyline_sector(lines, blocked, mask, line.idx, hinge, tip, anchor.closed)
            if other is not None:
                yield anchor, other


def _mixed_anchors(swings: list[_Swing]) -> Iterable[_Swing]:
    """Fix the hinge and radius before using the arc to infer a second leaf."""
    anchors: dict[tuple[int, int], _Swing] = {}
    for s in swings:  # best fits first
        key = (s.arc_indices[0], s.leaf_lines[0])
        best = anchors.setdefault(key, s)
        # Snapping a complete arc to 60 or 90 degrees rotates the entire
        # inferred opening. Prefer its observed end on the same fitted circle
        # when both sectors have equally good raster support.
        if (
            best.span_deg in _STANDARD_SPANS and s.span_deg not in _STANDARD_SPANS
            and s.hinge == best.hinge and s.r == best.r and s.arc_ink >= best.arc_ink
            and abs(s.span_deg - best.span_deg) <= _END_TOLERANCE
        ):
            anchors[key] = s
    return anchors.values()


def _polyline_pairs(
    lines: _Lines, mask: np.ndarray, occupied: set[int], limits: tuple[float, float], swings: list[_Swing],
) -> Iterator[tuple[_Swing, _Swing]]:
    """An arc fixes the opening axis. Only two missing arcs need a mirror hypothesis."""
    blocked = occupied.union(s.leaf_lines[0] for s in swings)
    for anchor in _mixed_anchors(swings):
        yield from _mixed_pairs(anchor, lines, mask, blocked, limits)

    # The midpoint fit shares the transverse error between tips.
    # Thus (1 - clip) * r <= length + half the transverse error.
    transverse = 0.14
    max_shift = (_HINGE_CLIP + transverse / 2) / (1 - _HINGE_CLIP)
    for line in lines.items:
        length = line.length
        if not limits[0] <= length <= limits[1] or line.idx in blocked:
            continue
        for h, p in ((line.a, line.b), (line.b, line.a)):
            u = (p - h) / length
            for degrees in (-90, 90, -60, 60):
                rotation = cmath.exp(1j * math.radians(degrees))
                axis = u * rotation
                # Each open tip is displaced inward by r*cos(span).
                factor = 2 * (1 - rotation.real)
                predicted = p + length * factor * axis
                reach = math.hypot(factor * max_shift, transverse)
                for other in lines.near(predicted, reach * length):
                    if other.idx <= line.idx or other.idx in blocked:
                        continue
                    q, k = other.oriented(predicted)
                    diff = (q - p) / axis
                    r = diff.real / factor
                    if abs(diff.imag) > transverse * length or not limits[0] <= r <= limits[1]:
                        continue
                    meeting = (p + q) / 2 + 1j * axis * r * rotation.imag
                    a, b = meeting - r * axis, meeting + r * axis
                    if max(abs(h - a), abs(k - b)) > _HINGE_CLIP * r:
                        continue
                    first = _polyline_sector(lines, blocked, mask, line.idx, a, a + r * u, meeting)
                    if first is None:
                        continue
                    second = _polyline_sector(lines, blocked, mask, other.idx, b, b - axis * rotation * r, meeting)
                    if second is not None:
                        yield first, second


def _mirror(s: _Swing) -> tuple[complex, complex]:
    """Reflect the hinge and open tip across the seam at the closed tip."""
    axis = (s.closed - s.hinge) / s.r
    hinge = 2 * s.closed - s.hinge
    return hinge, hinge - axis * ((s.tip - s.hinge) / axis).conjugate()


def _mirror_pairs(
    swings: list[_Swing], lines: _Lines, arcs: list[_Arc], mask: np.ndarray,
    blocked: set[int], limits: tuple[float, float],
) -> Iterator[tuple[_Swing, _Swing]]:
    """Test both standard continuations, even if a shorter fragment fits better."""
    for s in swings:
        if s.span_deg not in _STANDARD_SPANS:
            continue
        h, m, r = s.hinge, s.closed, s.r
        axis = (m - h) / r
        k, reflected = _mirror(s)
        for line in lines.near(k, _HINGE_CLIP * r):
            if line.idx in blocked or line.idx in s.leaf_lines:
                continue
            base, end = line.oriented(k)
            direction = (end - base) / line.length
            if abs(end - reflected) > 0.14 * r or abs(direction - (reflected - k) / r) > 0.20:
                continue
            if _wall_gap(lines, h, m, r) or not _wall_gap(lines, h, k, r, mask=mask):
                continue
            # A skewed leaf shifts the predicted tip. Also test the observed
            # tip, keeping the opening axis fixed and checking both strokes.
            for tip in (reflected, end):
                radius = abs(tip - k)
                if not limits[0] <= radius <= limits[1]:
                    continue
                angle = cmath.phase(-axis / (tip - k))
                leaf = _coverage(mask, k + (tip - k) * _T, radius)
                arc = _coverage(mask, k + (tip - k) * np.exp(1j * angle * _T), radius)
                if min(leaf, arc) < _MIN_INK:
                    continue
                other = _Swing(
                    k, tip, k - radius * axis, (line.idx,), (), radius,
                    abs(math.degrees(angle)), leaf, arc, 2 - leaf - arc,
                )
                other = _include_fragments(other, arcs, mirror=True)
                if set(other.arc_indices).isdisjoint(s.arc_indices):
                    yield s, other
                break


def _polyline_singles(
    lines: _Lines, mask: np.ndarray, blocked: set[int], limits: tuple[float, float],
) -> Iterator[_Swing]:
    """Recover a quarter swing only with two jambs and a nearly complete chord chain."""
    for line in lines.items:
        length = line.length
        if line.idx in blocked or not limits[0] <= length <= limits[1]:
            continue
        for base, end in ((line.a, line.b), (line.b, line.a)):
            direction = end - base
            if not any(
                part.idx not in blocked and part.length <= 0.72 * length
                and abs(((part.b - part.a) / direction).real) * length <= 0.4 * part.length
                for part in lines.near(end, 0.12 * length)
            ):
                continue
            for sign in (-1, 1):
                # Stroke intersections can clip both ends of the leaf.
                for clip in (0.0, 0.05):
                    h, tip = base - clip * direction, end + clip * direction
                    r = abs(tip - h)
                    closed = h + sign * 1j * (tip - h)
                    if r > limits[1] or not _wall_gap(lines, h, closed, r):
                        continue
                    swing = _polyline_sector(lines, blocked, mask, line.idx, h, tip, closed)
                    if swing and len(swing.leaf_lines) >= 4 and swing.error <= 0.12:
                        yield swing
                        break


def _valid_single(
    s: _Swing, singles: list[_Swing], typical: float, lines: _Lines, mask: np.ndarray | None,
    arcs: list[_Arc],
) -> bool:
    """An isolated arc needs stronger evidence than one with a verified partner."""
    h, r = s.hinge, s.r
    single_gap = _wall_gap(lines, h, s.closed, r)
    # A missing opposite leaf is not evidence for a single in a wide gap.
    low, high = _DOUBLE_WIDTH
    far = h + (low + high) / 2 * (s.closed - h)
    if not single_gap and _wall_gap(lines, h, far, r, far_tolerance=(high - low) / 2):
        return False
    if mask is None:
        # Without ink, an orphan mirror arc can veto a single but cannot
        # supply a missing radial line. Respect existing (even blocked) leaves.
        k, tip = _mirror(s)
        if not single_gap and not any(abs(l.oriented(k)[1] - tip) <= 0.15 * r
                                      for l in lines.near(k, _HINGE_CLIP * r)):
            for arc in arcs:
                if abs(arc.center - k) > 0.12 * r:
                    continue
                a, b = sorted((arc.points[0], arc.points[-1]), key=lambda p: abs(p - tip))
                if max(abs(a - tip), abs(b - s.closed)) <= 0.12 * r:
                    return False
        return True
    direction = s.tip - h
    angle = cmath.phase((s.closed - h) / direction)
    if not single_gap:
        # An unsupported symmetric motif may be furniture. Neither half
        # qualifies as a standalone door solely because its mate lost a fit.
        k, tip = _mirror(s)
        if (_coverage(mask, k + (tip - k) * _T, r) >= _MIN_INK
                and _coverage(mask, k + (tip - k) * np.exp(-1j * angle * _T), r) >= _MIN_INK):
            return False
    # A continuous circular enclosure can have a radial spoke at either end.
    outside = np.sign(angle) * np.radians(10 + 45 * _T)
    if (_coverage(mask, h + direction * np.exp(-1j * outside), r) >= _MIN_INK
        and _coverage(mask, h + direction * np.exp(1j * (angle + outside)), r) >= _MIN_INK
        and _coverage(mask, h + 0.6 * direction * np.exp(1j * angle * _T), r) < 0.5):
        return False
    # Small repeated partitions inside a row of fixtures mimic quarter swings.
    if r < 0.60 * typical and any(
        other is not s and 0.8 * r < abs(other.hinge - h) < 2.6 * r and abs(other.r - r) < 0.15 * r
        for other in singles
    ):
        return False
    if single_gap:
        return True
    # A long overrun indicates a crossing stroke. Large refits of short
    # sectors also need jambs. Separate fit quality from the ink gates.
    fit_error = s.error - (2 - s.leaf_ink - s.arc_ink)
    return (lines.by_id[s.leaf_lines[0]].length <= 1.12 * r
            and fit_error <= (0.06 if s.span_deg < 50 else 0.15)
            and s.error <= 0.18)


def _split_leaf_edge(lines: _Lines, leaf: _Line, hinge: complex, occupied: set[int]) -> Iterator[int]:
    """Two contiguous, parallel fragments can form the other side of a leaf."""
    base, end = leaf.oriented(hinge)
    axis = end - base
    for first in lines.near(base, 0.2 * leaf.length):
        if first.idx in occupied or first.idx == leaf.idx:
            continue
        a, b = first.oriented(base)
        x, y = (a - base) / axis, (b - base) / axis
        if not (abs(x.real) <= 0.15 and 0.2 <= y.real <= 0.9
                and 0.015 <= abs(x.imag) <= 0.10 and abs(y.imag - x.imag) <= 0.035):
            continue
        for last in lines.near(b, 0.12 * leaf.length):
            if last.idx in occupied or last.idx in (leaf.idx, first.idx):
                continue
            c, d = last.oriented(b)
            z, w = (c - base) / axis, (d - base) / axis
            if (abs(w.real - 1) <= 0.12 and w.real - z.real >= 0.08
                    and 0.75 <= (first.length + last.length) / leaf.length <= 1.15
                    and all(t.imag * x.imag > 0 and abs(t.imag - x.imag) <= 0.04 for t in (y, z, w))):
                yield first.idx
                yield last.idx
                return


def _companion_lines(lines: _Lines, swing: _Swing) -> Iterator[int]:
    """Recover a thin rectangular leaf and short returns at its hinge."""
    r, h = swing.r, swing.hinge
    u = (swing.tip - h) / r
    closed = (swing.closed - h) / r
    leaf = lines.by_id[swing.leaf_lines[0]]
    base, end = leaf.oriented(h)
    nearby = list(lines.near(h, 0.30 * r))
    caps = list(lines.near(end, 0.20 * r)) + nearby
    for line in nearby:
        if line.idx in swing.leaf_lines:
            continue
        a, b = line.oriented(h)
        x, y = (a - h) / u, (b - h) / u
        if (line.length <= 0.25 * r and abs(x) <= 0.08 * r
            and any(((b - a) / axis).real < -0.98 * line.length for axis in (u, closed))):
            yield line.idx
        if abs(x.real) > 0.15 * r or abs(y.real - r) > 0.15 * r or y.real - x.real < 0.8 * r:
            continue
        if max(abs(((a - base) / u).imag), abs(((b - end) / u).imag)) > 0.12 * r + _EPS:
            continue
        if abs(x.imag - y.imag) > math.sin(math.radians(4)) * line.length:
            continue
        yield line.idx
        for cap in caps:
            if cap.length > 0.12 * r + _EPS or abs(((cap.b - cap.a) / u).real) > 0.18 * cap.length:
                continue
            for edge, anchor in ((a, base), (b, end)):
                near, far = cap.oriented(edge)
                if max(abs(near - edge), abs(far - anchor)) <= max(0.65, 0.035 * r):
                    yield cap.idx


def _wall_gap(
    lines: _Lines, a: complex, b: complex, r: float, *, track: bool = False,
    mask: np.ndarray | None = None, far_tolerance: float = 0.18,
) -> bool:
    """Require wall runs terminating at the gap or short transverse jambs."""
    u = (b - a) / abs(b - a)
    for end, outward, tolerance in ((a, -u, 0.18), (b, u, far_tolerance)):
        found = False
        reach = 0.85 if mask is not None else max(0.32, tolerance + 0.14)
        for line in lines.near(end, reach * r):
            p, q = line.oriented(end)
            x, y = (p - end) / outward, (q - end) / outward
            if abs(x.imag) > 0.32 * r:
                continue
            flank = line.length >= 0.45 * r and (y - x).real >= 0.99 * line.length
            if abs(x.real) > (0.08 if track else tolerance) * r + _EPS:
                # A recessed hinge can connect to the wall by a thin return
                # that survives only in the raster.
                if mask is None or not flank or x.real < 0:
                    continue
                if _coverage(mask, end + outward * x.real * _T, r) < _MIN_INK:
                    continue
            jamb = (
                0.15 * r <= line.length <= 0.55 * r and abs(x.real - y.real) <= 0.10 * line.length
                and x.imag * y.imag <= 0 and abs(x.imag + y.imag) < 0.14 * r
            )
            if flank or jamb:
                found = True
                break
        if not found:
            return False
    return True


def _hinge_threshold(lines: _Lines, swing: _Swing, companions: set[int]) -> Iterator[int]:
    """A finite sill can run past both jambs of a rectangular open leaf."""
    if not 85 <= swing.span_deg <= 95:
        return
    h, r = swing.hinge, swing.r
    radial = (swing.closed - h) / r
    leaf = lines.by_id[swing.leaf_lines[0]]
    base, _ = leaf.oriented(h)
    if not any(lines.by_id[j].length >= 0.8 * r for j in companions):
        return
    for part in lines.near(h, 0.25 * r):
        a, b = part.oriented(h)
        x, y = (a - h) / radial, (b - h) / radial
        # The jamb stroke must meet the actual hinge end, run parallel
        # to the closed radius and finish within a wall thickness of it.
        if (-0.2 * r <= x.real <= 0 and r <= y.real <= 1.3 * r
                and abs(x.imag - y.imag) < 0.04 * r
                and abs(((base - a) / radial).imag) < 0.04 * r
                and max(abs(x.imag), abs(y.imag)) < 0.09 * r):
            yield part.idx


def _sills(lines: _Lines, a: complex, b: complex, r: float) -> Iterator[int]:
    if not _wall_gap(lines, a, b, r):
        return
    width = abs(b - a)
    u = (b - a) / width
    for line in lines.near(a, 0.3 * r):
        p, q = line.oriented(a)
        x, y = (p - a) / u, (q - b) / u
        if line.length > 2.2 * r or max(abs(x.real), abs(y.real)) > 0.16 * r:
            continue
        if max(abs(x.imag), abs(y.imag)) <= 0.22 * r and abs(x.imag - y.imag) <= 0.09 * line.length:
            yield line.idx


def _inset_tracks(lines: _Lines, a: complex, b: complex, p: complex, q: complex,
                  occupied: set[int]) -> bool:
    """Paired short inset rails distinguish framed panels from through glazing."""
    for start, end, opposite in ((a, b, p), (p, q, a)):
        axis = end - start
        offset = ((opposite - start) / axis).imag
        if abs(offset) < 0.03:
            return False
        for part in lines.near((start + end) / 2, 0.38 * abs(axis)):
            if part.idx in occupied or not 0.22 <= part.length / abs(axis) <= 0.65:
                continue
            x, y = ((v - start) / axis for v in (part.a, part.b))
            if (abs(x.real + y.real - 1) < 0.20
                    and max(abs(x.imag - offset), abs(y.imag - offset)) < 0.018):
                break
        else:
            return False
    return True


def _sliders(
    lines: _Lines, occupied: set[int], limits: tuple[float, float]
) -> Iterator[tuple[complex, complex, int, int]]:
    """Look for two overlapping, staggered tracks bounded by a break in a wall."""
    for first in lines.items:
        length = first.length
        if first.idx in occupied or not limits[0] <= length <= limits[1]:
            continue
        for a, inner in ((first.a, first.b), (first.b, first.a)):
            u = (inner - a) / length
            for second in lines.near(inner, 0.33 * length):
                if second.idx <= first.idx or second.idx in occupied:
                    continue
                p, b = second.oriented(inner)
                overlap = ((inner - p) / u).real / length
                offset = ((p - inner) / u).imag / length
                if not (0.04 <= overlap <= 0.30 and 0.02 <= abs(offset) <= 0.12):
                    continue
                if not 0.85 <= second.length / length <= 1.18 or ((b - p) / u).real < 0.9986 * second.length:
                    continue
                end = a + u * ((b - a) / u).real
                # A framed pair may have a continuous sill. Require matched
                # inset rails and jambs to disambiguate this case.
                framed = _inset_tracks(lines, a, inner, p, b, occupied)
                if not _wall_gap(lines, a, end, length, track=not framed):
                    continue
                # Continuous glazing, beams and wall edges are not pocket tracks.
                if not framed and any(
                    abs(((line.a - a) / u).imag) < 0.22 * length
                    and abs(((line.b - a) / u).imag) < 0.22 * length
                    and min(((line.a - a) / u).real, ((line.b - a) / u).real) <= 0.1 * length
                    and max(((line.a - end) / u).real, ((line.b - end) / u).real) >= -0.1 * length
                    for line in lines.items
                ):
                    continue
                yield a, end, first.idx, second.idx
                break
            if first.idx in occupied:
                break


def _quarter_swing(
    swing: _Swing, partner: _Swing | None, mask: np.ndarray | None,
) -> _Swing | None:
    """Keep the fitted leaf and put a paired closed radius on the opening axis."""
    if partner is None:
        return swing if 80.0 <= swing.span_deg <= 100.0 else None

    axis = partner.hinge - swing.hinge
    radius = swing.r * axis / abs(axis)
    angle = cmath.phase((swing.tip - swing.hinge) / radius)
    span = abs(math.degrees(angle))
    if not 80.0 <= span <= 100.0:
        # A real oblique opening (e.g. 60 degrees) must keep its own sector
        # unless the whole quarter circle is supported independently.
        if mask is None:
            return None
        quarter = math.copysign(math.pi / 2, angle)
        path = swing.hinge + radius * np.exp(1j * quarter * _T)
        if _coverage(mask, path, swing.r) < _MIN_INK:
            return None
    return replace(swing, closed=swing.hinge + radius, span_deg=span)


def detect_doors(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    frameset: FrameSet | None,
    artifacts: PreprocessArtifacts | None = None,
    *,
    blocked_line_indices: Collection[int] | None = None,
    allowed_semantics: Collection[str] | None = None,
) -> DoorResult:
    """Verify swing pairs before singles.

    Preserve grid and annotation indices when refitting an existing arc.
    Append missing raster-verified strokes only on mutable inputs.
    """
    result = DoorResult()
    allowed = _CLASSES if allowed_semantics is None else _CLASSES.intersection(allowed_semantics)
    if not allowed or not lines:
        return result

    limits = _radius_limits(frameset, artifacts)
    index = _Lines(lines)
    occupied = set(blocked_line_indices or ())
    mask = getattr(artifacts, "ink_mask", None)
    candidates = [
        arc for i, item in enumerate(arcs)
        if item.semantic is None and limits[0] <= item.rx <= limits[1]
        and (arc := _circular_arc(i, item)) is not None
    ]
    swings = _swings(index, candidates, occupied, mask, limits)
    recovered: Iterable[tuple[_Swing, _Swing]] = ()
    mirrors: Iterable[tuple[_Swing, _Swing]] = ()
    if mask is not None and allowed.intersection({_SINGLE, _DOUBLE, _UNEQUAL}):
        recovered = _polyline_pairs(index, mask, occupied, limits, swings)
        mirrors = _mirror_pairs(swings, index, candidates, mask, occupied, limits)
    doors = list(_assemblies(swings, recovered, mirrors))
    if mask is not None and _SINGLE in allowed:
        reserved = occupied.union(i for _, group in doors for s in group for i in s.leaf_lines)
        for s in _polyline_singles(index, mask, reserved, limits):
            if reserved.isdisjoint(s.leaf_lines):
                doors.append((_SINGLE, (s,)))
                reserved.update(s.leaf_lines)
    singles = [group[0] for label, group in doors if label == _SINGLE]
    if singles:
        radii = [s.r for _, group in doors for s in group]
        scale = getattr(frameset, "scale", None)
        typical = float(np.percentile(radii, 75))
        if getattr(scale, "scale_confidence", 0) >= 0.5:
            typical = min(typical, scale.door_r_median)
        doors = [(label, group) for label, group in doors
                 if label != _SINGLE or _valid_single(group[0], singles, typical, index, mask, candidates)]
    for _, group in doors:
        for swing in group:
            occupied.update(swing.leaf_lines)
    arc_lengths = {arc.idx: arc.r * arc.span for arc in candidates}
    for label, group in doors:
        if label not in allowed:
            continue
        a = group[0].hinge
        b = group[1].hinge if len(group) == 2 else group[0].closed
        radius = max(s.r for s in group)
        for i, swing in enumerate(group):
            indices = swing.arc_indices
            leaves = swing.leaf_lines
            if isinstance(arcs, MutableSequence) and label in {_SINGLE, _DOUBLE, _UNEQUAL}:
                partner = group[1 - i] if len(group) == 2 else None
                fitted = _quarter_swing(swing, partner, mask)
                if indices and fitted is not None:
                    # _include_fragments verified the pieces against this sector.
                    # Leave their slots intact for grid and annotation indices.
                    primary = max(indices, key=arc_lengths.__getitem__)
                    old = arcs[primary]
                    arcs[primary] = replace(
                        fitted.as_arc(), confidence=old.confidence,
                        stroke_width=old.stroke_width, ink_width=old.ink_width,
                    )
                    indices = (primary,)
                elif not indices and (len(leaves) == 1 or _wall_gap(index, a, b, radius)):
                    # Mirrors already passed the wall check. Chord chains need jambs.
                    indices = (len(arcs),)
                    arcs.append((fitted or swing).as_arc())
                    leaves = leaves[:1]
            result.arc_labels.update(dict.fromkeys(indices, label))
            result.line_labels.update(dict.fromkeys(leaves, label))
        result.door_openings.append((a.real, a.imag, b.real, b.imag))
        result.door_radii.extend(s.r for s in group)
        extra = {i for s in group for i in _companion_lines(index, s)}
        for swing in group:
            edge = index.by_id[swing.leaf_lines[0]]
            extra.update(_split_leaf_edge(index, edge, swing.hinge, occupied))
        if label == _SINGLE and mask is not None:
            extra.update(_hinge_threshold(index, group[0], extra))
        extra.update(_sills(index, a, b, radius))
        result.line_labels.update(dict.fromkeys(extra - occupied, label))
        occupied.update(extra)

    if _OTHER in allowed:
        for a, b, i, j in _sliders(index, occupied, limits):
            result.line_labels[i] = result.line_labels[j] = _OTHER
            occupied.update((i, j))
            result.door_openings.append((a.real, a.imag, b.real, b.imag))

    result.verified_door_count = len(result.door_openings)
    return result
