"""Wall and window ownership in local, oriented CAD ribbons.

All claims use input indices until the final interval sweep. Additional pens
measured in a fused raster band use source -1, preserving upstream masks.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

import numpy as np
from scipy.ndimage import map_coordinates

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .topology import _ends, _line_len, _with_ends

__all__ = [
    "WallGlassResult", "detect_walls_and_glass", "resolve_grid_overprints",
    "restore_glass_panes", "snap_glass_jambs",
]


@dataclass
class WallGlassResult:
    lines: list[LinePrimitive]
    wall_line_indices: set[int]
    glass_line_indices: set[int]
    glass_arc_indices: set[int]
    index_map: list[int]


# L is also an axis label. Permit alphabetic beam series, e.g. WKL-A12.
_BEAM = re.compile(
    r"(?<![A-Z0-9])(?:(?:W?KL|KZL|JZL|WL|LL|GL|钢?梁)(?![A-Z])"
    r"|(?:W?KL|KZL|JZL|WL|LL|GL|L)[- ]*[A-Z]{0,3}[- ]*\d)"
)
_DIMENSION = re.compile(r"(?:[ØΦ±]?\d{2,}(?:\.\d+)?)(?:MM|M)?$")
_WALL_CALLOUT = re.compile(r"(?:Q\s*\d+|剪力墙|暗柱|端柱|墙)")
_PARALLEL = math.sin(math.radians(2.5))


@dataclass(frozen=True, slots=True)
class _Axis:
    """Complex multiplication by unit maps local (s, t) to drawing (x, y)."""

    index: int
    origin: complex
    unit: complex
    length: float

    def project(self, point: complex) -> complex:
        return (point - self.origin) * self.unit.conjugate()

    def point(self, s: float) -> complex:
        return self.origin + self.unit * s


@dataclass(frozen=True, slots=True)
class _Rail:
    index: int
    lo: float
    hi: float
    offset: float
    slope: float
    forward: bool

    def at(self, s: float) -> float:
        return self.offset + self.slope * s

    def aligned(self, a: float, b: float, tol: float) -> bool:
        return abs(self.lo - a) <= tol and abs(self.hi - b) <= tol

    def fraction(self, s: float) -> float:
        distance = s - self.lo if self.forward else self.hi - s
        return min(1.0, max(0.0, distance / (self.hi - self.lo)))


@dataclass(frozen=True, slots=True)
class _Cap:
    index: int
    s: float
    lo: float
    hi: float


@dataclass(frozen=True, slots=True)
class _Label:
    p: complex
    size: float
    beam: bool
    wall: bool = False


def _labels(texts: Sequence[TextPrimitive]) -> list[_Label]:
    out = []
    for text in texts:
        value = unicodedata.normalize("NFKC", text.content).upper().strip()
        beam = bool(_BEAM.search(value))
        wall = bool(_WALL_CALLOUT.search(value))
        if beam or wall or _DIMENSION.fullmatch(value):
            out.append(_Label(complex(text.x, text.y), text.font_size, beam, wall))
    return out


def _double_border(lines, scale):
    """Without canvas metadata require two long rules on all four sides."""
    if len(lines) < 8:
        return set()
    x0 = min(min(p.x1, p.x2) for p in lines)
    x1 = max(max(p.x1, p.x2) for p in lines)
    y0 = min(min(p.y1, p.y2) for p in lines)
    y1 = max(max(p.y1, p.y2) for p in lines)
    margin = min(42 * scale, 0.12 * min(x1 - x0, y1 - y0))
    sides = [set() for _ in range(4)]
    for i, p in enumerate(lines):
        if abs(p.x1 - p.x2) >= 0.8 * (x1 - x0) and abs(p.y1 - p.y2) < scale:
            if p.y1 <= y0 + margin:
                sides[0].add(i)
            elif p.y1 >= y1 - margin:
                sides[1].add(i)
        if abs(p.y1 - p.y2) >= 0.8 * (y1 - y0) and abs(p.x1 - p.x2) < scale:
            if p.x1 <= x0 + margin:
                sides[2].add(i)
            elif p.x1 >= x1 - margin:
                sides[3].add(i)
    return set.union(*sides) if min(map(len, sides)) >= 2 else set()


def _axes(lines, protected, size, scale):
    """Exclude reserved strokes and long sheet borders before building pairs."""
    width, height = size
    if not (width and height):
        protected.update(_double_border(lines, scale))
    axes = {}
    for i, line in enumerate(lines):
        if i in protected or line.is_dashed or line.semantic is not None:
            continue
        origin = complex(line.x1, line.y1)
        delta = complex(line.x2, line.y2) - origin
        length = abs(delta)
        if length < 2 * scale:
            continue
        mid = origin + delta / 2
        if width and height:
            if (abs(delta.real) >= 0.72 * width and abs(delta.imag) <= 0.025 * length
                    and min(mid.imag, height - mid.imag) <= 0.08 * height):
                continue
            if (abs(delta.imag) >= 0.72 * height and abs(delta.real) <= 0.025 * length
                    and min(mid.real, width - mid.real) <= 0.08 * width):
                continue
        axes[i] = _Axis(i, origin, delta / length, length)
    return axes


def _neighborhoods(axes, radius):
    """Index strokes by tiles traversed, including long oblique strokes."""
    tiles = defaultdict(list)
    paths = {}
    cell = radius * 2
    for i, axis in axes.items():
        n = math.ceil(axis.length / radius)
        path = set()
        for k in range(n + 1):
            p = axis.point(axis.length * k / n)
            path.add((math.floor(p.real / cell), math.floor(p.imag / cell)))
        paths[i] = path
        for key in path:
            tiles[key].append(i)
    for i, path in paths.items():
        adjacent = {(x + dx, y + dy) for x, y in path
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        yield axes[i], [axes[j] for j in sorted({j for key in adjacent for j in tiles.get(key, ())})]


def _local_geometry(axis, nearby, scale):
    rails, caps, ticks = [], [], []
    for other in nearby:
        direction = other.unit * axis.unit.conjugate()
        a = axis.project(other.origin)
        b = a + other.length * direction
        if abs(direction.imag) <= _PARALLEL and other.length >= 10 * scale:
            lo, hi = sorted((a.real, b.real))
            if hi < -3 * scale or lo > axis.length + 3 * scale:
                continue
            slope = direction.imag / direction.real
            rails.append(_Rail(other.index, lo, hi, a.imag - slope * a.real,
                               slope, direction.real > 0))
        elif abs(direction.real) < 0.12 or (
            abs(direction.real) <= 0.42 and abs(a.real - b.real) <= 2.5 * scale
        ):
            lo, hi = sorted((a.imag, b.imag))
            s = (a.real + b.real) / 2
            if -3 * scale <= s <= axis.length + 3 * scale:
                caps.append(_Cap(other.index, s, lo, hi))
        elif other.length < 20 * scale and 0.45 < abs(direction.real) < 0.88:
            mid = (a + b) / 2
            if abs(mid.imag) < 2 * scale and -2 * scale <= mid.real <= axis.length + 2 * scale:
                ticks.append(mid.real)
    return rails, caps, ticks


def _dimension(axis, ticks, caps, labels, scale):
    # A number near a wall is common. Require actual ticks or extension lines.
    if ticks and max(ticks) - min(ticks) > 0.55 * axis.length:
        return True
    extensions = [c.s for c in caps if c.lo <= scale and c.hi >= -scale]
    if not ticks and not (extensions and max(extensions) - min(extensions) > 0.6 * axis.length):
        return False
    for label in labels:
        p = axis.project(label.p)
        if (
            not label.beam
            and not label.wall
            and 0 <= p.real <= axis.length
            and abs(p.imag) <= max(10 * scale, 1.4 * label.size)
        ):
            return True
    return False


def _treads(axis, rails, scale):
    """Reject a regular run of five or more aligned treads, including subpacks."""
    tol = max(2 * scale, 0.04 * axis.length)
    offsets = sorted(r.at(axis.length / 2) for r in rails
                     if r.aligned(0, axis.length, tol))
    if len(offsets) < 5:
        return False
    for j in range(len(offsets) - 4):
        if offsets[j] > scale or offsets[j + 4] < -scale:
            continue
        pitch = (offsets[j + 4] - offsets[j]) / 4
        if 3 * scale <= pitch <= 26 * scale and all(
            abs(offsets[k + 1] - offsets[k] - pitch) < 0.22 * pitch for k in range(j, j + 4)
        ):
            return True
    return False


def _beam_near(axis, labels, start, end, gap, scale):
    for label in labels:
        if label.beam:
            p = axis.project(label.p)
            if (start - label.size <= p.real <= end + label.size
                    and abs(p.imag - gap / 2) <= abs(gap) / 2 + max(14 * scale, 1.4 * label.size)):
                return True
    return False


@dataclass(frozen=True, slots=True)
class _Ink:
    thirds: bool
    middle: bool
    overprinted: bool
    doublet: bool
    separation: float


def _profile(gray, axis, other, a, b, scale):
    """Median transverse ink P(r) from the original, unskeletonized grayscale.

    The two fitted edges can drift slightly. Interpolate their actual separation
    at each sample. Coordinates of extracted lines are raster pixel centers.
    """
    gap = other.at((a + b) / 2)
    width = abs(gap)
    n = math.ceil(width / min(0.2 * scale, 0.25))
    step = width / n
    pad = math.ceil(3 * scale / step)
    r = np.arange(-pad, n + pad + 1) / n
    s = np.linspace(a, b, 29)[2:-2, None]
    points = axis.origin + axis.unit * (s + 1j * other.at(s) * r)
    samples = map_coordinates(gray, (points.imag, points.real), order=1,
                              output=np.float32, mode="constant", cval=255)
    p = 1.0 - np.median(samples, axis=0) / 255.0

    def peak(center, radius):
        mask = np.abs(r - center) <= radius
        j = int(np.argmax(np.where(mask, p, -1)))
        return p[j], r[j]

    edge_radius = min(0.18, 1.6 * scale / width)
    left, _ = peak(0, edge_radius)
    right, _ = peak(1, edge_radius)
    if min(left, right) < 0.32:
        return None
    interior = np.abs(r - 0.5) <= 0.30
    if p[interior].min() > 0.64:  # solid fill, no distinct interior strokes
        return None
    first, x = peak(1 / 3, 0.09)
    last, y = peak(2 / 3, 0.09)
    center, _ = peak(0.5, 0.08)
    mass = p[interior].sum() * step
    # Use the actual two outside pen widths to distinguish a merged center
    # doublet from a single centerline, even for scans with heavier pens.
    edge_band = min(0.19, 3 * scale / width)
    pen = (p[np.abs(r) <= edge_band].sum() + p[np.abs(r - 1) <= edge_band].sum()) * step / 2
    central = p[np.abs(r - 0.5) <= 0.13].sum() * step
    thirds = (min(first, last) >= 0.43 and y - x >= 0.22
              and mass >= 1.34 * max(pen, 0.9 * scale))
    doublet = (center >= 0.48 and mass >= 1.32 * max(pen, scale)
               and central >= 0.82 * mass)
    middle = center >= 0.52 and mass >= 0.70 * pen
    # Compare equal bands so a heavy pen or ink elsewhere in the ribbon
    # cannot supply the extra center ink required for a one-sided termination.
    overprinted = (center >= 0.8 and 1.12 <= mass / (1.5 * scale) <= 1.45
                   and p[np.abs(r - 0.5) <= edge_band].sum() * step >= 1.12 * pen)
    return _Ink(thirds and not doublet, middle, overprinted, doublet, y - x)


@dataclass(frozen=True, slots=True)
class _Interval:
    a: float
    b: float
    left: list[_Cap]
    right: list[_Cap]

    @property
    def closed(self) -> bool:
        return bool(self.left and self.right)


def _breaks(start, end, gap, rails, caps, tol):
    """Snap inner rail endpoints to jambs or column faces, never to a crossing grid."""
    lower, upper = sorted((0.0, gap))
    width = abs(gap)
    jambs = []
    for cap in caps:
        if not start - tol <= cap.s <= end + tol:
            continue
        overlap = min(upper, cap.hi) - max(lower, cap.lo)
        touches = min(abs(t - edge) for edge in (lower, upper) for t in (cap.lo, cap.hi)) <= tol
        spanning = overlap >= 0.55 * width and cap.hi - cap.lo <= 3 * width
        if spanning or (touches and overlap >= -tol):
            jambs.append(cap)

    cuts = [start]
    for cap in sorted(jambs, key=lambda c: c.s):
        if start + tol < cap.s < end - tol and cap.s - cuts[-1] > tol:
            cuts.append(cap.s)
    cuts.append(end)
    endpoints = sorted(s for rail in rails for s in (rail.lo, rail.hi) if start < s < end)
    for s in endpoints:
        if all(abs(s - cut) > tol for cut in cuts):
            cuts.append(s)
    cuts.sort()
    for a, b in pairwise(cuts):
        left = [c for c in jambs if abs(c.s - a) <= tol]
        right = [c for c in jambs if abs(c.s - b) <= tol]
        yield _Interval(a, b, left, right)


def _wider_jaws(rails, a, b, gap, tol, scale):
    """A narrow window can sit between two interrupted, thicker wall pairs."""
    low, high = sorted((0.0, gap))
    for s, side in ((a, -1), (b, 1)):
        offsets = [r.at(s) for r in rails
                   if abs((r.hi if side < 0 else r.lo) - s) <= tol
                   and r.hi - r.lo >= 10 * scale]
        if not any(x <= low + scale and y >= high - scale
                   and 1.2 * abs(gap) <= y - x <= 42 * scale
                   and abs(x + y - gap) < 0.35 * (y - x)
                   for x in offsets for y in offsets):
            return False
    return True


# Priorities distinguish competing interpretations of the same strokes. In
# particular the first three rails of a four-rail window also form a triplet.
_WALL, _TRIPLE, _FOUR, _EMBEDDED = 1, 2, 3, 4


@dataclass(frozen=True, slots=True)
class _Claim:
    start: float
    end: float
    priority: int
    semantic: str


def _claim(claims, rail, a, b, priority, semantic, tol):
    # Keep the source endpoint when it and a fitted jamb represent one vertex.
    lo = rail.lo if a - rail.lo <= tol else a
    hi = rail.hi if rail.hi - b <= tol else b
    t0, t1 = sorted((rail.fraction(lo), rail.fraction(hi)))
    if t1 > t0:
        claims[rail.index].append(_Claim(t0, t1, priority, semantic))


@dataclass(frozen=True, slots=True)
class _Scene:
    scale: float
    wall_range: tuple[float, float]
    gray: np.ndarray | None
    labels: list[_Label]
    beam_gap: float | None
    architectural: bool


def _glazing(scene, axis, other, interval, inner, rails, tol):
    """Return the strongest pack and just the rails explaining its interior."""
    a, b = interval.a, interval.b
    mid = (a + b) / 2
    gap = other.at(mid)
    width = abs(gap)
    scale, gray = scene.scale, scene.gray
    aligned = a <= tol and b >= axis.length - tol and other.aligned(a, b, tol)
    if not inner and not interval.closed and not (gray is not None and (aligned or width >= 18 * scale)):
        return _WALL, []
    ink = _profile(gray, axis, other, a, b, scale) if gray is not None else None
    if gray is not None and ink is None:
        return _WALL, []

    thirds = [(t, r) for t, r in inner if abs(abs(t - 0.5) - 1 / 6) <= 0.09]
    first = [t for t, _ in thirds if t < 0.5]
    last = [t for t, _ in thirds if t > 0.5]
    both = bool(first and last)
    # On gridded plans missing rails can hide several windows in a single
    # vector interval. Let the local scan split it instead of assigning the
    # median profile to its entire length.
    resolved = gray is None or not scene.architectural or any(r.aligned(a, b, tol) for _, r in thirds)
    if resolved and (both if ink is None else ink.thirds) and (both or interval.closed or aligned):
        separation = min(last) - max(first) if both else ink.separation
        through = min(a, a - other.lo, axis.length - b, other.hi - b) > tol
        # Inset rails are further apart (~0.4H) than a four-rail replacement.
        embedded = through and interval.closed and separation >= 0.37
        return (_EMBEDDED if embedded else _FOUR), [r for _, r in thirds]

    centers = [r for t, r in inner if abs(t - 0.5) <= 0.085]
    if 18 * scale - 1e-6 <= width <= max(36 * scale, 2 * (scene.beam_gap or 0)) + 1e-6:
        doublet = ink.doublet if ink is not None else any(
            scale <= abs(l.at(mid) - r.at(mid)) <= 2.6 * scale
            for l in centers for r in centers
        )
        if doublet:
            return _FOUR, centers

    if width < 18 * scale and (ink is None or ink.middle):
        terminating = any(r.aligned(a, b, tol) for r in centers)
        if ink is not None and ink.overprinted:
            # Only the jamb at the terminating end supports a continuing rail.
            terminating |= any(
                (interval.left and abs(r.lo - a) <= tol)
                or (interval.right and abs(r.hi - b) <= tol)
                for r in centers
            )
        if terminating and len(inner) == len(centers):
            return _TRIPLE, centers
        if interval.closed and ink is not None and not inner and not scene.architectural:
            # With no vector midline, check for a local change against any
            # neighboring wall. A continuous grayscale grid is not an opening.
            depth = max(8 * scale, width)
            flanks = [(a - depth, a), (b, b + depth)]
            adjacent = [_profile(gray, axis, other, x, y, scale) for x, y in flanks
                        if x >= max(0, other.lo) and y <= min(axis.length, other.hi)]
            if (ink.overprinted or adjacent) and not any(profile and profile.middle for profile in adjacent):
                return _TRIPLE, []
    if not inner and aligned and interval.closed and _wider_jaws(rails, a, b, gap, tol, scale):
        return _TRIPLE, []
    return _WALL, []


def _sheet_context(lines, arcs) -> tuple[bool, bool, bool]:
    """Separate framing from architectural plans and mixed roof/structure views.

    Upstream beam/column assignments are useful when OCR missed the beam tags.
    A doorless site drawing can contain both beam bays and curtain walls.
    """
    doors = any(p.semantic and p.semantic.endswith("_door") for group in (lines, arcs) for p in group)
    beams = sum(p.semantic in ("concrete_beam", "steel_beam") for p in lines)
    columns = sum(p.semantic in ("concrete_column", "steel_column") for p in lines)
    grid = sum(p.semantic == "grid" for p in lines)
    # Roof plans can have a dense concrete frame but no building grid.
    # Require independent grid evidence for the OCR fallback.
    framing = not doors and grid >= 4 and beams >= max(12, 0.08 * len(lines)) and columns >= 4
    mixed = not doors and beams >= 6 and columns >= 4
    return framing, mixed, doors or (grid >= 4 and not mixed)


def _parking_line_indices(lines, regions):
    """Return car-outline strokes that must never become wall rails."""
    normalized = []
    for region in regions or ():
        try:
            x0, y0, x1, y1 = map(float, region[:4])
        except (TypeError, ValueError):
            continue
        normalized.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    protected = set()
    for index, line in enumerate(lines):
        if not normalized:
            break
        start = complex(line.x1, line.y1)
        end = complex(line.x2, line.y2)
        center = (start + end) / 2
        for x0, y0, x1, y1 in normalized:
            inside = lambda point: x0 <= point.real <= x1 and y0 <= point.imag <= y1
            if inside(center) or (inside(start) and inside(end)):
                protected.add(index)
                break
    return protected


def _repeated_section(axes, local, protected, gap):
    """Confirm the scale estimate with independent, coextensive beam pairs."""
    paired = set()
    for i, (rails, _) in local.items():
        length = axes[i].length
        if length < 4 * gap or i in paired:
            continue
        for r in rails:
            if r.index <= i or r.index in protected or r.index in paired:
                continue
            if r.aligned(0, length, 0.25 * gap) and abs(abs(r.at(length / 2)) - gap) <= 0.12 * gap:
                paired.update((i, r.index))
                if len(paired) >= 4:
                    return True
                break
    return False


# A displaced exterior rail needs support over most of its own length.
_OFFSET = 5


@dataclass(frozen=True, slots=True)
class _Sash:
    axis: _Axis
    start: float
    end: float
    center: float
    pens: tuple[float, ...]
    separation: float = 0.0


def _recessed_sash(q):
    """Three narrow ridges grouped well away from the outside curtain face."""
    if q[:2].max() < 0.45 or q[3:10].max() > 0.25:
        return None
    peaks = np.flatnonzero((q[1:-1] > 0.58) & (q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:])) + 1
    group = peaks[peaks >= 10]
    if len(group) != 3:
        return None
    first, mid, last = group
    if (4 <= last - first <= 7 and abs(2 * mid - first - last) <= 2
            and 4.3 <= q[first - 1:last + 2].sum() <= 6.2):
        return mid, (first, last)
    return None


def _assigned_section(lines, gap, scale):
    """Check the spacing of already classified beams without claiming them.

    Once the structural detector has claimed most bays, the remaining free
    strokes alone may no longer contain two complete examples of the section.
    """
    beams = [replace(line, semantic=None) for line in lines
             if line.semantic in ("concrete_beam", "steel_beam")]
    axes = _axes(beams, set(), (0, 0), scale)
    local = {axis.index: _local_geometry(axis, nearby, scale)[:2]
             for axis, nearby in _neighborhoods(axes, 2 * gap)
             if axis.length >= 4 * gap}
    return _repeated_section(axes, local, set(), gap)


def _strip_vote(p: np.ndarray, center: int) -> int:
    """Classify narrow wall sections by resolved peaks and integrated pen mass.

    Columns are one nominal pixel apart. Look to either side of a source:
    a face or the center of a compressed band can survive vectorization.
    """
    peaks = np.flatnonzero((p[1:-1] > 0.45) & (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:])) + 1
    if len(peaks) < 2 or p[center - 1:center + 2].max() < 0.35:
        return 0
    if len(peaks) >= 4 and (_recessed_sash(p[center:]) or _recessed_sash(p[center::-1])):
        return _FOUR
    fallback = 0
    if len(peaks) == 2:
        # Closely spaced, thin partitions may have just one surviving axis.
        left, right = peaks
        if (2 <= right - left <= 6 and min(abs(left - center), abs(right - center)) <= 2
                and 2.6 < p[left - 2:right + 3].sum() < 3.4):
            return _WALL
    if len(peaks) == 3 and min(abs(peaks - center)) <= 1:
        # An axis may also run just outside a thicker pair of faces.
        gaps = np.diff(peaks)
        if 3 <= min(gaps) <= 6 and 10 <= max(gaps) <= 18:
            fallback = _WALL
    for i, left in enumerate(peaks[:-2]):
        if left > center + 2:
            break
        for j in range(i + 2, min(i + 5, len(peaks))):
            right = peaks[j]
            if right < center - 2:
                continue
            width = right - left
            if width < 7 or width > 21:
                continue
            edge = min(abs(left - center), abs(right - center)) <= 2
            inside = p[left + 2:right - 1]
            mass = inside.sum()
            first, last = peaks[i + 1], peaks[j - 1]
            # A displaced curtain rail alongside a compact, multi-pen sash.
            if (edge and width >= 14 and mass >= 3.0
                    and (first - left >= 0.65 * width or right - last >= 0.65 * width)):
                return _FOUR
            if edge and width >= 14 and max(first - left, right - last) >= 6 and mass > 5:
                fallback = _OFFSET
            if width > 18:
                continue
            # A short rail bracketed by the two continuous wall faces.
            if (j == i + 3 and width <= 13 and left + 2 <= center <= right - 2
                    and min(abs(first - center), abs(last - center)) <= 1
                    and max(first - left, last - first, right - last) <= 0.50 * width
                    and min(first - left, right - last) >= 3):
                return _EMBEDDED
            # A grid over two third-points can fuse them into a broad ridge.
            if (mass >= 3.35 and inside.min() < 0.8
                    and p[left + round(width / 3)] > 0.42
                    and p[right - round(width / 3)] > 0.42
                    and p[left + width // 2] > 0.55
                    and abs(inside @ np.linspace(-1, 1, len(inside))) < 0.8):
                return _FOUR
            if not edge or i + 2 != j:
                continue
            if abs(2 * first - left - right) > 1:
                if min(first - left, right - first) >= 3:
                    fallback = max(fallback, _WALL)
                continue
            # Compare integrated darkness as well as height: an ordinary axis
            # crossing a wall has the same pen width as its two faces.
            pen = (p[left - 1:left + 2].sum() + p[right - 1:right + 2].sum()) / 2
            if not 1.0 < pen < 2.1 or not 1.15 < mass < 2.15:
                continue
            if mass > 1.68 and mass > 1.15 * pen and p[first] > 0.75:
                return _TRIPLE
            fallback = max(fallback, _WALL)
    return fallback


def _sample_strip(gray, axis, s, t):
    """Sample darkness in the seed's local frame, at raster pixel centers."""
    points = axis.origin + axis.unit * (s + 1j * t)
    return 1 - map_coordinates(gray, (points.imag, points.real), order=1,
                               output=np.float32, mode="constant", cval=255) / 255.0


def _bands(p, radius):
    """Position and integrated darkness of each separated pen or fused group."""
    edges = np.flatnonzero(np.diff(p > 0.28, prepend=False, append=False))
    bands = []
    for a, b in zip(edges[::2], edges[1::2]):
        if a == 0 or b == len(p) or p[a:b].max() < 0.55:
            continue
        x = np.arange(a - 1, b + 1)
        mass = float(p[x].sum())
        bands.append((float(x @ p[x] / mass - radius), mass))
    return bands


def _closed_ends(gray, axis, start, end, gap, reach, scale):
    # Search just the clear interior. A crossing at the centerline alone
    # cannot close the ribbon. Mitres can displace a return by one thickness.
    t = gap * np.linspace(0.24, 0.76, 9)
    n = math.ceil(reach / scale)
    returns = False
    for s in (start, end):
        x = s + scale * np.arange(-n, n + 1)[:, None]
        across = _sample_strip(gray, axis, x, t)
        hits = np.count_nonzero(across > 0.44, axis=1) >= 8
        if not hits.any():
            return False
        # At least one return must stop at a face. A pair of through-grid
        # crossings does not close a beam into a wall.
        for side in (-gap, gap):
            beyond = _sample_strip(gray, axis, x[hits], t + side)
            returns |= bool((np.count_nonzero(beyond > 0.44, axis=1) < 5).any())
    return returns


def _core_face(scene, axis, claims):
    """An overprinted core boundary can lose its second face to a grid.

    Require two heavy pens, one reinforced, clear space between, and two
    returns. Claim only the free face and only its doubly inked extent.
    """
    scale = scene.scale
    if axis.length < 48 * scale:
        return
    radius = 28
    positions = np.linspace(0, 1, 101)
    s = positions[:, None] * axis.length
    samples = _sample_strip(scene.gray, axis, s, scale * np.arange(-radius, radius + 1))
    bands = _bands(np.median(samples, axis=0), radius)
    for left, right in pairwise(bands):
        (offset, pen), (other, heavy) = sorted((left, right), key=lambda b: abs(b[0]))
        width = abs(other - offset)
        if (abs(offset) > 1.5 or not 8 <= width <= 24 or axis.length < 6 * width * scale
                or pen < 1.8 or heavy < max(2.85, 1.4 * pen)):
            continue
        gap = other * scale
        if not _closed_ends(scene.gray, axis, 0, axis.length, gap, 1.25 * abs(gap), scale):
            continue
        j = radius + round(other)
        reinforced = samples[:, j - 3:j + 4].sum(axis=1) >= 3.0
        if reinforced.mean() < 0.45:
            continue
        # Ignore isolated crossings where the second pen is thin.
        dense = np.convolve(np.pad(reinforced, 4, mode="edge"), np.ones(9), "valid") >= 6
        ends = np.flatnonzero(np.diff(dense, prepend=False, append=False))
        for a, b in zip(ends[::2], ends[1::2]):
            if b - a >= 0.4 * len(positions):
                claims[axis.index].append(_Claim(positions[a], positions[b - 1], _WALL, "wall"))
                return


def _shear_wall_ribbons(scene, axes, local, claims):
    """Recover closed hollow structural shear-wall piers without claiming open beams.

    Require clean parallel faces with white interior, NO nearby beam callout,
    explicit perpendicular closing end-cap segments at BOTH ends, and no
    same-face rail continuing past either cap.  The latter is what separates a
    closed pier from an open-span framing bay.
    """
    scale = scene.scale
    gray = scene.gray
    candidates = []
    used_pairs = set()
    for i, (rails, caps) in local.items():
        axis = axes[i]
        if axis.length < 28 * scale:
            continue
        for other in rails:
            if other.index <= i or other.index not in local:
                continue
            pair_key = (i, other.index)
            if pair_key in used_pairs:
                continue
            a, b = max(0.0, other.lo), min(axis.length, other.hi)
            length = b - a
            gap = other.at(0.5 * (a + b))
            width = abs(gap)
            if (
                not 7.5 * scale <= width <= 22.0 * scale
                or length < max(28.0 * scale, 2.8 * width)
                or length * abs(other.slope) > 1.8 * scale
            ):
                continue
            if _beam_near(axis, scene.labels, a, b, gap, scale):
                continue
            # Both observed faces must terminate at the fitted end caps.  A
            # cap crossing two rails in the middle of a longer span is a beam
            # bay, even when its raster corridor happens to be white.
            endpoint_tol = max(2.0 * scale, 0.20 * width)
            if (
                a > endpoint_tol
                or axis.length - b > endpoint_tol
                or abs(other.lo - a) > endpoint_tol
                or abs(other.hi - b) > endpoint_tol
            ):
                continue
            # Reject another collinear rail that carries either face through
            # an end cap.  Compare at the corridor midpoint so oblique rails
            # cannot be mistaken for the two fitted faces.
            face_tol = max(1.5 * scale, 0.16 * width)
            mid = 0.5 * (a + b)
            if any(
                r.index not in pair_key
                and abs(r.at(mid)) <= face_tol
                and (r.lo < a - endpoint_tol or r.hi > b + endpoint_tol)
                for r in rails
            ) or any(
                r.index not in pair_key
                and abs(r.at(mid) - gap) <= face_tol
                and (r.lo < a - endpoint_tol or r.hi > b + endpoint_tol)
                for r in rails
            ):
                continue
            # Reject if a third rail splits the interior.
            if any(
                r.index not in pair_key
                and min(b, r.hi) - max(a, r.lo) > 0.55 * length
                and min(gap, 0.0) + 1.5 * scale < r.at(0.5 * (a + b)) < max(gap, 0.0) - 1.5 * scale
                for r in rails
            ):
                continue
            # Verify clear white interior between the two faces.
            if gray is not None:
                s = np.linspace(a + 0.08 * length, b - 0.08 * length, 25)[:, None]
                prof = np.median(
                    _sample_strip(gray, axis, s, other.at(s) * np.linspace(0.0, 1.0, 21)),
                    axis=0,
                )
                if min(prof[:3].max(), prof[-3:].max()) < 0.50:
                    continue
                if prof[5:16].mean() > 0.14 or prof[5:16].max() > 0.35:
                    continue
            # Require explicit unassigned perpendicular closing caps at BOTH ends.
            end_caps = []
            tol = max(2.8 * scale, 0.28 * width)
            lo_t, hi_t = min(0.0, gap), max(0.0, gap)
            matched_ok = True
            for end_s in (a, b):
                found = None
                for cap in caps:
                    if abs(cap.s - end_s) > tol:
                        continue
                    c_lo, c_hi = min(cap.lo, cap.hi), max(cap.lo, cap.hi)
                    cap_tol = max(1.8 * scale, 0.18 * width)
                    if (
                        abs(c_lo - lo_t) <= cap_tol
                        and abs(c_hi - hi_t) <= cap_tol
                        and 0.70 * width <= (c_hi - c_lo) <= 1.38 * width
                    ):
                        found = cap
                        break
                if found is None:
                    matched_ok = False
                    break
                end_caps.append(found)
            if not matched_ok:
                continue
            used_pairs.add(pair_key)
            candidates.append((axis, other, a, b, width, end_caps))

    if len(candidates) < 3 and not any(label.wall for label in scene.labels):
        return
    for axis, other, a, b, width, end_caps in candidates:
        outer = _Rail(axis.index, 0, axis.length, 0, 0, True)
        for rail in (outer, other):
            _claim(claims, rail, a, b, _WALL, "wall", max(1.5 * scale, width * 0.45))
        for cap in end_caps:
            claims[cap.index].append(_Claim(0.0, 1.0, _WALL, "wall"))


def _footing_faces(scene, axis, rails, claims):
    """Recognize closed, elongated strip footings centered on a setting-out axis."""
    scale = scene.scale
    for other in rails:
        if other.index <= axis.index:
            continue
        a, b = max(0, other.lo), min(axis.length, other.hi)
        gap = other.at((a + b) / 2)
        width = abs(gap)
        if (not 9 * scale <= width <= 44 * scale or b - a < 6 * width
                or b - a < 0.75 * min(axis.length, other.hi - other.lo)
                or (b - a) * abs(other.slope) > 2 * scale):
            continue
        # A centered free divider can instead be a schedule or a frame.
        if any(abs(r.at((a + b) / 2) - gap / 2) < 2 * scale
               and min(b, r.hi) - max(a, r.lo) > 0.6 * (b - a) for r in rails):
            continue
        s = np.linspace(a, b, 51)[:, None]
        p = np.median(_sample_strip(scene.gray, axis, s, other.at(s) * np.linspace(0, 1, 41)), axis=0)
        if (min(p[:4].max(), p[-4:].max(), p[17:24].max()) < 0.56
                or max(p[6:15].mean(), p[26:35].mean()) > 0.16):
            continue
        if not _closed_ends(scene.gray, axis, a, b, gap, 1.35 * width, scale):
            continue
        outer = _Rail(axis.index, 0, axis.length, 0, 0, True)
        for rail in (outer, other):
            _claim(claims, rail, a, b, _WALL, "wall", width / 2)


def _curtain_section(p, radius):
    """Resolve a wide doublet even if only one of the three ridges survived."""
    bands = _bands(p, radius)
    for (lo, left), (mid, mass), (hi, right) in zip(bands, bands[1:], bands[2:]):
        width = hi - lo
        if not 18 <= width <= radius - 3 or abs(mid - (lo + hi) / 2) > 1.5:
            continue
        if min(abs(lo), abs(mid), abs(hi)) > 1.8:
            continue
        # Compare the *integral* with both outside pens, so three uniform
        # heavy strokes cannot pass. The excess is the fused pen separation.
        pen = (left + right) / 2
        if (1.0 <= min(left, right) and max(left, right) <= 2.05
                and 1.4 * max(left, right) <= mass <= 2.2 * pen
                and 0.75 < mass - pen < 2.6):
            return mid, mass - pen, width
    return None


def _curtain_runs(scene, axis, rail, claims, details):
    """Pool cross sections in short blocks to find changes along joined faces."""
    scale = scene.scale
    count = int(axis.length / (16 * scale))
    if count < 4:
        return
    stride = axis.length / count
    radius = 52
    s = (np.arange(count)[:, None, None] + np.linspace(0.1, 0.9, 11)[None, :, None]) * stride
    samples = _sample_strip(scene.gray, axis, s, scale * np.arange(-radius, radius + 1))
    sections = [_curtain_section(p, radius) for p in np.median(samples, axis=1)]
    start = 0
    while start < count:
        base = sections[start]
        if base is None:
            start += 1
            continue
        end = start + 1
        while end < count:
            nxt = sections[end]
            if nxt is None or abs(nxt[0] - base[0]) > 1.8 or abs(nxt[2] - base[2]) > 2:
                break
            end += 1
        a, b = start * stride, end * stride
        if end - start >= 4 and b - a >= 2 * base[2] * scale:
            mid, separation, _ = np.median(sections[start:end], axis=0) * scale
            if not _beam_near(axis, scene.labels, a, b, 2 * mid, scale):
                _claim(claims, rail, a, b, _FOUR, "glass", 2 * scale)
                if abs(mid) > 2 * scale:
                    details.append(_Sash(axis, a, b, mid, (), separation))
        start = end


def _sash_section(p, center, vote):
    """Measure a local overprint or closely spaced panes over a through-axis."""
    for sign in (-1, 1):
        q = p[center::sign]
        if q[:2].max() < 0.45:
            continue
        recessed = _recessed_sash(q) if vote == _FOUR else None
        if recessed:
            mid, pens = recessed
            return sign * mid, tuple(sign * t for t in pens)
        peaks = np.flatnonzero((q[1:-1] > 0.5) & (q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:])) + 1
        for w in peaks:
            if not 8 <= w <= 21:
                continue
            inside = q[2:w - 1]
            mass = float(inside.sum())
            offset = float(inside @ np.arange(2, w - 1) / mass) if mass else 0
            if vote == _TRIPLE:
                if 1.68 < mass < 2.15 and abs(offset - w / 2) <= 0.75:
                    return sign * offset, (sign * offset,)
            elif 3.35 < mass < 5.25 and abs(offset - w / 2) < 0.75:
                # The grid occupies the central ridge. Measure the ink on
                # either side, not the center of the merged vector.
                if min(q[round(w / 3)], q[round(2 * w / 3)], q[w // 2]) > 0.42:
                    return sign * offset, tuple(sign * w * f / 3 for f in (1, 2))
    return None


def _restore_sashes(result, details, lines, scale):
    """Recover pens fused into a framing member or overprinted on a grid.

    Qualify extra ink from a free face first. Only then check existing
    ownership, including other fitted rails, to avoid duplicating a stroke.
    A grid alone needs multiple separate openings with local overprint.
    """
    sources = []
    for i, line in enumerate(lines):
        z = complex(line.x1, line.y1)
        d = complex(line.x2, line.y2) - z
        if abs(d) >= 10 * scale:
            sources.append(_Axis(i, z, d / abs(d), abs(d)))

    proposals = defaultdict(list)
    bounded = set()
    for detail in details:
        axis, a, b = detail.axis, detail.start, detail.end
        s = (a + b) / 2
        rails, _, _ = _local_geometry(axis, sources, scale)
        covering = [r for r in rails if min(b, r.hi) - max(a, r.lo) >= 0.65 * (b - a)]
        for r in covering:
            label = lines[r.index].semantic
            if label != "grid" and not (detail.separation and label in ("concrete_beam", "steel_beam")):
                continue
            error = detail.center - r.at(s)
            if (abs(error) > 1.6 * scale or (b - a) * abs(r.slope) > 2 * scale
                    or min(b, r.hi) - max(a, r.lo) < 0.8 * (b - a)):
                continue
            pens = detail.pens
            if detail.separation:
                # Measure the unrepresented half of a fused doublet on the
                # side away from the vector that survived fitting.
                pens = (detail.center + math.copysign(detail.separation / 2, error),)
            key = r.index, len(detail.pens)
            # If neither end of a grid run belongs to the opening, demand
            # independent openings on that same axis before deblending.
            if detail.separation or (len(pens) == 2 and b - a >= 0.8 * (r.hi - r.lo)):
                bounded.add(key)
            for t in pens:
                if any(v.index != r.index and abs(v.at(s) - t) < scale for v in covering):
                    continue
                p, q = axis.point(a + 1j * t), axis.point(b + 1j * t)
                proposals[key].append((p, q))
            break

    for key, candidates in proposals.items():
        if key not in bounded:
            p, q = candidates[0]
            if all(abs(u + v - p - q) < 1.5 * abs(q - p) for u, v in candidates):
                continue
        kept = []
        for p, q in sorted(candidates, key=lambda pq: -abs(pq[1] - pq[0])):
            unit = (q - p) / abs(q - p)
            mid = (p + q) / 2
            if any(abs(((z - p) * unit.conjugate()).imag) < 1.25 * scale
                   and abs(z - mid) < span / 2 for z, span in kept):
                continue
            kept.append((mid, abs(q - p)))
            result.glass_line_indices.add(len(result.lines))
            result.index_map.append(-1)
            result.lines.append(LinePrimitive(p.real, p.imag, q.real, q.imag, semantic="glass"))


def _raster_runs(scene, axis, rail, claims, details, caps=(), *, glazing_only=False):
    """Find changes of section inside joined faces, including oblique ones.

    Pool longitudinally to suppress isolated crossing strokes. Measure in the
    seed's own frame, so a blocked grid or missing face is never a vector seed.
    """
    scale = scene.scale
    count = int(axis.length / (6 * scale))
    if count < 3:
        return
    stride = axis.length / count
    s = (np.arange(count)[:, None, None] + 0.5) * stride
    s = s + np.arange(-2, 3)[None, :, None] * scale
    radius = 24
    samples = _sample_strip(scene.gray, axis, s, scale * np.arange(-radius, radius + 1))
    profiles = np.median(samples, axis=1)
    votes = [_strip_vote(p, radius) for p in profiles]
    # Bridge one crossing only with matching support on both sides.
    for i in range(1, count - 1):
        if votes[i - 1] == votes[i + 1] and votes[i - 1]:
            votes[i] = votes[i - 1]
    # Refine block boundaries at actual rail terminations. A grid crossing
    # both sides of a face cannot provide a jamb position.
    jambs = [c.s for c in caps if min(abs(c.lo), abs(c.hi)) <= 2 * scale
             and c.hi - c.lo >= 3 * scale]

    def boundary(index):
        s = index * stride
        if index in (0, count) or not jambs:
            return s
        nearest = min(jambs, key=lambda x: abs(x - s))
        return nearest if abs(nearest - s) <= stride / 2 else s

    start = 0
    for end in range(1, count + 1):
        vote = votes[start]
        if end < count and votes[end] == vote:
            continue
        # Overprinting must be local to an opening. Two coincident grid
        # lines can otherwise appear heavier along the entire wall.
        flanks = votes[max(0, start - 2):start] + votes[end:end + 2]
        if vote == _TRIPLE and _FOUR in flanks:
            vote = _WALL
        if vote in (_EMBEDDED, _OFFSET) and end - start < 0.70 * count:
            vote = 0
        if vote == _OFFSET:
            vote = _FOUR
        if glazing_only and vote != _FOUR:
            vote = 0
        if vote and end - start >= (4 if vote == _TRIPLE else 3):
            a, b = boundary(start), boundary(end)
            if not _beam_near(axis, scene.labels, a, b, 0, scale):
                # A short inset can leave both wall faces intact. A resolved
                # central overprint between two panes instead marks a full
                # replacement section, even on a joined wall vector.
                sash = None
                if vote in (_TRIPLE, _FOUR) and end - start >= 6:
                    profile = np.median(profiles[start:end], axis=0)
                    sash = _sash_section(profile, radius, vote)
                inset = (vote in (_TRIPLE, _FOUR) and _WALL in flanks
                         and b - a < 0.78 * axis.length)
                if inset and sash:
                    mid, pens = sash
                    if len(pens) == 2:
                        # An off-center axis can coincide with just one pane.
                        # Require ink on both sides of the section midpoint.
                        k = radius + round(mid)
                        inset = min(profile[k - 1], profile[k + 1]) < 0.20
                    elif b - a >= 8 * abs(mid) * scale:
                        inset = False
                owner = "wall" if vote == _WALL or inset else "glass"
                _claim(claims, rail, a, b, vote, owner, 2 * scale)
                if sash:
                    mid, pens = sash
                    details.append(_Sash(axis, a, b, mid * scale, tuple(t * scale for t in pens)))
        start = end


def _classify_pair(scene, axis, outer, other, rails, caps, claims):
    scale, wall_range = scene.scale, scene.wall_range
    start, end = max(0.0, other.lo), min(axis.length, other.hi)
    overlap = end - start
    if overlap < max(10 * scale, 0.56 * min(axis.length, other.hi - other.lo)):
        return
    gap = other.at((start + end) / 2)
    width = abs(gap)
    wall_width = wall_range[0] - 1e-6 <= width <= wall_range[1] + 1e-6
    glass_width = 6 * scale - 1e-6 <= width <= max(44 * scale, 2 * (scene.beam_gap or 0)) + 1e-6
    if not (wall_width or glass_width) or overlap < 1.6 * width:
        return
    if overlap * abs(other.slope) > max(2.4 * scale, 0.12 * width):
        return
    tol = max(2.25 * scale, 0.12 * width)
    between = []
    for r in rails:
        if r.index in (axis.index, other.index):
            continue
        lo, hi = max(start, r.lo), min(end, r.hi)
        if hi - lo < 10 * scale:
            continue
        mid = (lo + hi) / 2
        if 0.11 < r.at(mid) / gap < 0.89 and (hi - lo) * abs(r.slope) <= max(tol, 0.15 * width):
            between.append(r)
    for interval in _breaks(start, end, gap, between, caps, tol):
        a, b = interval.a, interval.b
        if _beam_near(axis, scene.labels, a, b, gap, scale):
            continue
        mid = (a + b) / 2
        inner = [(r.at(mid) / gap, r) for r in between
                 if min(b, r.hi) - max(a, r.lo) >= 0.75 * (b - a)]
        priority, participating = _WALL, []
        if glass_width and b - a >= max(12 * scale, 1.6 * width):
            priority, participating = _glazing(scene, axis, other, interval, inner, rails, tol)

        if priority == _WALL:
            if not wall_width or inner:
                continue
            if scene.beam_gap and abs(width - scene.beam_gap) <= 0.12 * scene.beam_gap:
                # Mitred corners stagger the two faces by one wall thickness.
                stagger = (abs(other.lo), abs(other.hi - axis.length))
                if not any(abs(offset - width) <= tol for offset in stagger):
                    continue
            # Don't attach an entire unrelated long axis to a short stroke.
            if (max(axis.length, other.hi - other.lo) > 3 * overlap
                    and not (interval.left or interval.right or between)):
                continue
        edge_owner = "wall" if priority in (_WALL, _EMBEDDED) else "glass"
        # A wide fused doublet or a pair of resolved third-point rails
        # establishes a glazed section up to both faces. A long adjoining
        # wall alone cannot make that section an inset.
        replacement = priority == _FOUR and (
            width >= 18 * scale or (interval.closed and len(participating) >= 2)
        )
        if (scene.architectural and wall_width and edge_owner == "glass" and not replacement
                and max(axis.length, other.hi - other.lo) >= 1.35 * (b - a)):
            # Jambs can subdivide a continuous curtain. Require an actual
            # sash termination or a section of bare wall beside the opening.
            local_sash = any(r.aligned(a, b, tol) for r in participating)
            flank = any(
                y - x > tol and not any(min(y, r.hi) - max(x, r.lo) > tol for r in between)
                for x, y in ((max(start, a - width), a), (b, min(end, b + width)))
            )
            if local_sash or flank:
                edge_owner = "wall"
        for edge in (outer, other):
            _claim(claims, edge, a, b, priority, edge_owner, tol)
        for r in participating:
            _claim(claims, r, a, b, priority, "glass", tol)
        for cap in interval.left + interval.right:
            if abs(cap.lo - min(0, gap)) <= tol and abs(cap.hi - max(0, gap)) <= tol:
                owner = "glass" if priority == _EMBEDDED else "wall"
                claims[cap.index].append(_Claim(0, 1, priority, owner))


def _pieces(claims: Sequence[_Claim], allowed: set[str], tolerance: float):
    """Sweep normalized source positions, snapping coincident fitted cuts.

    Group events before resolving ownership so two estimates of the same jamb
    cannot leave a hairline unclassified piece between them.
    """
    events = sorted((x, c.priority, c.semantic, delta)
                    for c in claims for x, delta in ((c.start, 1), (c.end, -1)))
    active = defaultdict(int)
    start = 0.0
    previous = None
    i = 0
    while i < len(events):
        cut, priority, _, _ = events[i]
        # A stronger claim can move the cut forward. Measure the next gap
        # from that winning position, even within the same group.
        while i < len(events) and events[i][0] <= cut + tolerance:
            x, rank, name, delta = events[i]
            active[rank, name] += delta
            if rank > priority:
                cut, priority = x, rank
            i += 1
        if cut <= tolerance:
            cut = 0.0
        elif cut >= 1 - tolerance:
            cut = 1.0
        _, owner = max((k for k, count in active.items() if count),
                       key=lambda k: (k[0], k[1] == "glass"), default=(0, None))
        if owner not in allowed:
            owner = None
        if owner != previous:
            if cut > start:
                yield start, cut, previous
            start, previous = cut, owner
    if start < 1.0:
        yield start, 1.0, previous


def _materialize(lines, claims, allowed, scale=1.0):
    result = WallGlassResult([], set(), set(), set(), [])
    # Include the 1.5 px boundary despite roundoff in projected fractions.
    snap_px = max(1.5, scale) + 1e-6
    for i, line in enumerate(lines):
        dx, dy = line.x2 - line.x1, line.y2 - line.y1
        tolerance = snap_px / max(math.hypot(dx, dy), 2 * snap_px)
        for a, b, owner in _pieces(claims.get(i, ()), allowed, tolerance):
            j = len(result.lines)
            if owner == "wall":
                result.wall_line_indices.add(j)
            elif owner == "glass":
                result.glass_line_indices.add(j)
            result.lines.append(replace(
                line,
                x1=line.x1 + a * dx if a else line.x1,
                y1=line.y1 + a * dy if a else line.y1,
                x2=line.x1 + b * dx if b < 1 else line.x2,
                y2=line.y1 + b * dy if b < 1 else line.y2,
                semantic=owner or line.semantic,
            ))
            result.index_map.append(i)
    return result


def detect_walls_and_glass(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    frameset,
    artifacts: PreprocessArtifacts | None = None,
    *,
    assigned_line_indices: Collection[int] | None = None,
    blocked_line_indices: Collection[int] | None = None,
    allowed_semantics: Collection[str] | None = None,
    structural_mode: bool = False,
    analysis_mode: Literal["architectural", "structural", "hybrid"] | None = None,
    domain_type: str = "thin_mono_cad",
    parking_regions: Sequence[tuple[float, float, float, float]] = (),
) -> WallGlassResult:
    """Detect ribbons in every frame, including free-angle curtain sections.

    Indices in both input masks refer to the original list. The returned wall
    and glass indices address the new list. The four supported glass conventions
    use straight sections, so arcs and circles stay with their upstream owners.
    """
    allowed = {"wall", "glass"}
    if allowed_semantics is not None:
        allowed.intersection_update(allowed_semantics)
    claims = defaultdict(list)
    details = []
    framing, mixed, sheet_architectural = _sheet_context(lines, arcs)
    if analysis_mode is None:
        # Preserve the legacy sheet-level inference for existing callers.
        architectural = sheet_architectural
        structural = structural_mode or framing
    else:
        # An explicit mode owns the global strategy. Sheet context remains
        # available only through local evidence such as the mixed beam gap.
        architectural = analysis_mode in ("architectural", "hybrid")
        structural = analysis_mode == "structural"
    curtain_context = any(
        getattr(line, "semantic", None) == "glass"
        for line in lines
    ) or any(
        any(token in unicodedata.normalize("NFKC", text.content).upper()
            for token in ("幕墙", "玻璃", "窗", "CURTAIN", "GLAZING", "GL"))
        for text in texts
    )
    gray = getattr(artifacts, "gray", None)
    if structural and (not curtain_context or gray is None):
        allowed.discard("glass")
    if not allowed:
        return _materialize(lines, claims, allowed)

    dimensions = getattr(frameset, "scale", None)
    scale = float(getattr(dimensions, "geometry_factor", 1.0))
    wall_range = getattr(dimensions, "wall_gap_range", None)
    if wall_range is None or getattr(dimensions, "scale_confidence", 1.0) <= 0:
        wall_range = (5 * scale, 42 * scale)
    if gray is not None:
        gray = np.asarray(gray)
        height, width = gray.shape
    else:
        width = getattr(artifacts, "width", getattr(frameset, "width", 0))
        height = getattr(artifacts, "height", getattr(frameset, "height", 0))

    protected = (set(assigned_line_indices or ()) | set(blocked_line_indices or ()) |
                 _parking_line_indices(lines, parking_regions))
    # Grid pitch can dominate the gap estimate. An architectural partition
    # wider than 650 mm needs stronger evidence than a bare parallel pair.
    ppm = getattr(dimensions, "px_per_m", None)
    if architectural and not structural and gray is not None and ppm and getattr(dimensions, "scale_confidence", 0) >= 0.5:
        wall_range = wall_range[0], min(wall_range[1], 0.65 * ppm)
    axes = _axes(lines, protected, (width, height), scale)
    beam_gap = getattr(dimensions, "wall_gap_median", None) if mixed else None
    scene = _Scene(scale, wall_range, gray, _labels(texts), None, architectural)
    footings = structural and any(p.semantic == "foundation" for p in lines)
    local = {}
    # A separate local tangent per seed covers both axes of every DrawingFrame
    # without quantizing an oblique window to the nearest dominant direction.
    radius = max(44 * scale, wall_range[1], 2 * (beam_gap or 0))
    for axis, nearby in _neighborhoods(axes, radius):
        if axis.length < 10 * scale:
            continue
        rails, caps, ticks = _local_geometry(axis, nearby, scale)
        if _treads(axis, rails, scale):
            protected.add(axis.index)
        elif structural:
            if not ticks and not _beam_near(axis, scene.labels, 0, axis.length, 0, scale):
                local[axis.index] = rails, caps
        elif _dimension(axis, ticks, caps, scene.labels, scale):
            # A nearby number plus extension lines is ambiguous. Do not let
            # it seed pairs, but keep independently resolved four-rail ink.
            if not ticks and architectural and gray is not None:
                outer = _Rail(axis.index, 0, axis.length, 0, 0, True)
                _raster_runs(scene, axis, outer, claims, details, glazing_only=True)
            protected.add(axis.index)
        else:
            local[axis.index] = rails, caps

    if structural:
        glazing_claims = defaultdict(list)
        for i, (rails, caps) in local.items():
            rails = [rail for rail in rails if rail.index not in protected]
            caps = [cap for cap in caps if cap.index not in protected]
            local[i] = rails, caps
            axis = axes[i]
            if "wall" in allowed and gray is not None:
                _core_face(scene, axis, claims)
                if footings:
                    _footing_faces(scene, axis, rails, claims)
            if "glass" in allowed:
                outer = _Rail(i, 0, axis.length, 0, 0, True)
                for other in rails:
                    if other.index > i:
                        _classify_pair(scene, axis, outer, other, rails, caps, glazing_claims)
        if "wall" in allowed:
            _shear_wall_ribbons(scene, axes, local, claims)
        # Explicit curtain glazing can coexist with structural walls. Ordinary
        # parallel pairs from the glazing pass cannot establish a wall here.
        for i, candidates in glazing_claims.items():
            claims[i].extend(c for c in candidates if c.semantic == "glass")
        return _materialize(lines, claims, allowed, scale)

    if beam_gap and (_repeated_section(axes, local, protected, beam_gap)
                     or _assigned_section(lines, beam_gap, scale)):
        scene = replace(scene, beam_gap=beam_gap)

    for i, (rails, caps) in local.items():
        rails = [rail for rail in rails if rail.index not in protected]
        caps = [cap for cap in caps if cap.index not in protected]
        axis = axes[i]
        outer = _Rail(i, 0, axis.length, 0, 0, True)
        if architectural and gray is not None:
            _raster_runs(scene, axis, outer, claims, details, caps)
        elif gray is not None and mixed:
            _curtain_runs(scene, axis, outer, claims, details)
        for other in rails:
            if other.index > i:
                _classify_pair(scene, axis, outer, other, rails, caps, claims)

    result = _materialize(lines, claims, allowed, scale)
    if details and "glass" in allowed:
        _restore_sashes(result, details, lines, scale)
    return result


def _jamb_shift(gray, p, unit, lo, hi):
    """Find a transverse cap using only the clear channels between pens."""
    offsets = np.linspace(lo + 1, hi - 1, max(3, round(hi - lo)))
    steps = np.arange(-10, 11)
    points = p + unit * (steps[:, None] + 1j * offsets)
    values = 1 - map_coordinates(gray, (points.imag, points.real), order=1, cval=255) / 255
    free = np.quantile(values, 0.2, axis=0) < 0.38
    if free.sum() < 2:
        return p
    signal = values[:, free].mean(axis=1)
    weights = np.convolve(signal, [0.2, 0.6, 0.2], mode="same")
    k = np.argmax(weights - 0.009 * abs(steps))
    if weights[k] < 0.47 or signal[k] < 0.55 or abs(steps[k]) > 8:
        return p
    return p + unit * steps[k]


def snap_glass_jambs(lines: list[LinePrimitive], gray: np.ndarray) -> list[LinePrimitive]:
    """Reconcile raster section cuts with actual closure strokes.

    Keep both sides of a shared wall/window cut together. An uninterrupted
    wall face that passes a window has no tip at the cut and stays intact.
    """
    rails = [_ends(line) for line in lines if line.semantic == "glass"
             and _line_len(line) >= 32]
    changes = {}
    for a, b in rails:
        length = abs(b - a)
        unit = (b - a) / length
        offsets = [0.0]
        for c, d in rails:
            x, y = (c - a) * unit.conjugate(), (d - a) * unit.conjugate()
            if x.real > y.real:
                x, y = y, x
            if max(abs(x.real), abs(y.real - length)) > 10 or abs(y.imag - x.imag) > 2:
                continue
            if 2.2 < abs(x.imag) < 18:
                offsets.append(x.imag)
        lo, hi = min(offsets), max(offsets)
        if hi - lo < 4:
            continue
        for p in (a, b):
            z = _jamb_shift(gray, p, unit, lo, hi)
            if z != p and 0 <= z.real <= gray.shape[1] and 0 <= z.imag <= gray.shape[0]:
                changes[p] = z
    if not changes:
        return lines
    out = list(lines)
    for i, line in enumerate(lines):
        if line.semantic not in ("wall", "glass", None):
            continue
        a, b = _ends(line)
        c, d = changes.get(a, a), changes.get(b, b)
        if (a, b) == (c, d) or abs(d - c) < 4 or a == b:
            continue
        delta = (d - c) / (b - a)
        if delta.real > 0 and abs(delta.imag) < 0.04:
            out[i] = _with_ends(line, c, d)
    return out


def _four_pane_offsets(profile, radius):
    """Find two outer strokes bracketing two panes fused with a through-axis."""
    peaks = np.flatnonzero(
        (profile[1:-1] > 0.56) & (profile[1:-1] >= profile[:-2]) & (profile[1:-1] > profile[2:])
    ) + 1
    for left in peaks:
        for right in peaks:
            width = right - left
            if not 8 <= width <= 12 or not left - 1 <= radius <= right + 1:
                continue
            pens = np.linspace(left, right, 4)
            inner = profile[left + 2:right - 1]
            # As in _sash_section, the center must have enough ink for
            # multiple pens. Require clear troughs next to both outer faces.
            if (3.35 < inner.sum() < 5.25
                    and abs(inner @ np.linspace(-1, 1, len(inner))) < 0.85
                    and min(profile[round(k)] for k in (*pens[1:3], (left + right) / 2)) > 0.42
                    and max(min(profile[left:round(pens[1])]),
                            min(profile[round(pens[2]) + 1:right + 1])) < 0.46):
                yield pens - radius


def restore_glass_panes(lines: list[LinePrimitive], gray: np.ndarray) -> list[LinePrimitive]:
    """Recover missing parallel strokes only between two measured jambs."""
    panes = [line for line in lines if line.semantic == "glass" and _line_len(line) >= 32]
    out = list(lines)
    for i, line in enumerate(panes):
        a, b = _ends(line)
        length = abs(b - a)
        unit = (b - a) / length
        peers = []
        for j, other in enumerate(panes):
            x, y = sorted(((z - a) * unit.conjugate() for z in _ends(other)), key=lambda z: z.real)
            if (max(abs(x.real), abs(y.real - length)) <= 4 and abs(y.imag - x.imag) <= 1.5
                    and abs(x.imag) <= 13):
                peers.append((j, (x.imag + y.imag) / 2))
        if not 2 <= len(peers) < 4 or peers[0][0] != i:
            continue
        radius = 15
        offsets = 1j * np.arange(-radius, radius + 1)
        z = a + unit * (length * np.linspace(0.08, 0.92, 25)[:, None] + offsets)
        values = map_coordinates(gray, (z.imag, z.real), order=1, output=float, cval=255)
        profile = 1 - np.median(values, axis=0) / 255
        for pens in _four_pane_offsets(profile, radius):
            occupied = {np.argmin(abs(pens - t)) for _, t in peers}
            if len(occupied) != len(peers) or any(min(abs(pens - t)) > 1.6 for _, t in peers):
                continue
            # An uninterrupted section beyond the supposed jamb indicates
            # a fragment of a longer sash, so the cut is not trustworthy.
            s = np.arange(5, 17)
            outside = a + unit * (np.r_[-s, length + s][:, None] + offsets)
            flank = map_coordinates(gray, (outside.imag, outside.real), order=1, output=float, cval=255)
            left, right = (1 - np.median(part, axis=0) / 255 for part in np.split(flank, 2))
            if any(np.mean(abs(p - profile)[3:-3]) < 0.05 for p in (left, right)):
                continue
            for index, t in enumerate(pens):
                if index in occupied:
                    continue
                c, d = a + 1j * unit * t, b + 1j * unit * t
                if all(0 <= p.real <= gray.shape[1] and 0 <= p.imag <= gray.shape[0] for p in (c, d)):
                    out.append(_with_ends(line, c, d))
            break
    return out


def _through_grid_role(line, axes, gray):
    """Distinguish a double-printed through grid from a local sash overprint."""
    a, b = _ends(line)
    length = abs(b - a)
    unit = (b - a) / length
    mid = (a + b) / 2
    offsets = []
    for start, end in axes:
        x, y = (start - mid) * unit.conjugate(), (end - mid) * unit.conjugate()
        if x.real > y.real:
            x, y = y, x
        if (x.real > -0.38 * length or y.real < 0.38 * length
                or abs(y.imag - x.imag) > 0.02 * abs(x - y) or abs(x - y) < 1.2 * length):
            continue
        center = x.imag - x.real * (y.imag - x.imag) / (y.real - x.real)
        if abs(center) <= 10:
            offsets.append(center)
    if not offsets:
        return "glass"
    loc = mid + unit * (np.linspace(-0.42, 0.42, 23)[:, None] * length + 1j * np.arange(-16, 17))
    samples = map_coordinates(gray, (loc.imag, loc.real), order=1, cval=255, output=float)
    p = 1 - np.median(samples, axis=0) / 255
    peaks = np.flatnonzero((p[1:-1] > 0.55) & (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])) + 1
    for x, y, z in zip(peaks, peaks[1:], peaks[2:]):
        if not (3 <= y - x <= 8 and abs(z + x - 2 * y) <= 1 and z - y >= 3
                and min(abs(o + 16 - y) for o in offsets) < 2.5
                and max(min(p[x:y]), min(p[y:z])) < 0.22 and p[y - 1:y + 2].sum() < 2.18):
            continue
        # Apply the same integrated-ink test as _strip_vote beyond both
        # jambs. A local triple sash should lose its extra mass there.
        delta = np.arange(y - 1, y + 2)
        cy = (delta @ p[delta]) / p[delta].sum() - 16
        test = np.linspace(6, 54, 25)
        points = a + unit * (np.r_[-test, length + test][:, None] + 1j * (cy + np.arange(-1, 2)))
        mass = (1 - map_coordinates(gray, (points.imag, points.real), order=1, cval=255) / 255).sum(axis=1)
        if np.median(mass) < 1.68:
            continue
        if min(abs(x - 16), abs(z - 16)) <= 1:
            return "wall"
        if abs(y - 16) <= 1:
            return "grid"
    return "glass"


def resolve_grid_overprints(lines: list[LinePrimitive], gray: np.ndarray) -> list[LinePrimitive]:
    """Retain the through axis once, and restore its two wall faces."""
    axes = [_ends(line) for line in lines if line.semantic == "grid" and _line_len(line) > 100]
    if not axes:
        return lines
    out = []
    for line in lines:
        if line.semantic == "glass" and _line_len(line) >= 40:
            role = _through_grid_role(line, axes, gray)
            if role == "grid":
                continue
            if role == "wall":
                line = replace(line, semantic="wall")
        out.append(line)
    return out
