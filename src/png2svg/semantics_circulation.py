"""Frame-local detectors for circulation and small architectural symbols.

All labels refer to input primitives. Joined strokes are used only for measuring
support. Returned boxes are axis-aligned in the original image coordinates.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

from .contracts import TARGET_SEMANTIC_SET
from .drawing_frame import DrawingFrame, FrameSet

__all__ = ["CirculationResult", "detect_circulation_and_misc"]

_Box = tuple[float, float, float, float]
_Point = tuple[float, float]


@dataclass
class CirculationResult:
    line_labels: dict[int, str] = field(default_factory=dict)
    arc_labels: dict[int, str] = field(default_factory=dict)
    circle_labels: dict[int, str] = field(default_factory=dict)
    elevator_boxes: list[_Box] = field(default_factory=list)
    stair_boxes: list[_Box] = field(default_factory=list)
    parking_regions: tuple[tuple[float, float, float, float], ...] = ()
    parking_evidence: tuple[tuple[str, float], ...] = ()


_DOORS = {"single_leaf_door", "double_leaf_door", "unequal_leaf_double_door", "other_door"}


@dataclass(frozen=True, slots=True)
class _Span:
    lo: float
    hi: float
    t: float
    ids: tuple[int, ...]

    @property
    def width(self):
        return self.hi - self.lo

    @property
    def mid(self):
        return (self.lo + self.hi) / 2


@dataclass(frozen=True, slots=True)
class _Slant:
    x: float
    y: float
    u: float
    v: float
    ids: tuple[int, ...]

    @property
    def box(self):
        return self.x, min(self.y, self.v), self.u, max(self.y, self.v)

    @property
    def center(self):
        return (self.x + self.u) / 2, (self.y + self.v) / 2


class _Axis:
    """Index parallel segments by distance along their normal."""

    def __init__(self, spans):
        self.spans = sorted(spans, key=lambda s: s.t)
        self.positions = [s.t for s in self.spans]

    def between(self, lo, hi):
        i = bisect_left(self.positions, lo)
        j = bisect_right(self.positions, hi)
        return self.spans[i:j]

    def support(self, lo, hi, t, tolerance):
        # Measure the union, so duplicate strokes cannot fill holes.
        parts = sorted(self.between(t - tolerance, t + tolerance), key=lambda s: s.lo)
        end, length, ids = lo, 0.0, set()
        for s in parts:
            if s.lo >= hi or s.hi <= lo:
                continue
            length += max(0.0, min(hi, s.hi) - max(end, s.lo))
            end = max(end, s.hi)
            if s.width <= 1.45 * (hi - lo):
                ids.update(s.ids)
        return length / (hi - lo), ids

    def joined(self):
        """Bridge extraction gaps while retaining the separate candidates."""
        for s in self.spans:
            if s.width < 4:
                continue
            yield s
            current = s
            nearby = self.between(s.t - 1.8, s.t + 1.8)
            for _ in range(3):
                part = min(
                    (p for p in nearby if p.hi > current.hi + 2
                     and -2 <= p.lo - current.hi <= min(9, 1.5 + 0.16 * current.width)),
                    key=lambda p: abs(p.lo - current.hi) + abs(p.t - s.t),
                    default=None,
                )
                if part is None:
                    break
                current = _Span(s.lo, part.hi, (s.t + part.t) / 2, current.ids + part.ids)
                yield current


@dataclass
class _Plane:
    frame: DrawingFrame
    rows: _Axis
    cols: _Axis
    slants: list[_Slant]
    ink: np.ndarray | None
    ppm: float | None
    pitch_range: tuple[float, float]
    width_range: tuple[float, float]
    swapped: bool = False

    def world(self, x, y):
        point = (y, x) if self.swapped else (x, y)
        return tuple(self.frame.unproject_points(point)[0])

    def bounds(self, box):
        x, y, u, v = box
        xs, ys = zip(*(self.world(a, b) for a in (x, u) for b in (y, v)))
        return min(xs), min(ys), max(xs), max(ys)

    def coverage(self, strokes, *, samples=51, tolerance=1):
        """Sample local segments on the source mask, optionally allowing registration error."""
        ends = np.array([(self.world(x, y), self.world(u, v)) for x, y, u, v in strokes])
        p = np.linspace(ends[:, 0], ends[:, 1], samples, axis=1)
        x, y = np.rint(p).astype(int).transpose(2, 0, 1)
        h, w = self.ink.shape
        hits = np.zeros(x.shape, bool)
        offsets = range(-tolerance, tolerance + 1)
        for dx in offsets:
            for dy in offsets:
                i, j = x + dx, y + dy
                valid = (i >= 0) & (i < w) & (j >= 0) & (j < h)
                hits[valid] |= self.ink[j[valid], i[valid]] != 0
        return hits.mean(axis=1)


def _planes(frame, lines, ink, scale):
    rows, cols, slants, transposed = [], [], [], []
    endpoints = [(s.x1, s.y1, s.x2, s.y2) for _, s in lines]
    projected = frame.project_points(endpoints).reshape(-1, 4).tolist()
    for (idx, _), (x, y, u, v) in zip(lines, projected):
        dx, dy = abs(u - x), abs(v - y)
        if max(dx, dy) < 1:
            continue
        # Keep the documented ten-degree direction tolerance.  The former
        # nine-percent slope gate was only about five degrees and discarded
        # valid rotated stair and parking strokes before fitting.
        if dy <= math.tan(math.radians(10)) * dx:
            rows.append(_Span(min(x, u), max(x, u), (y + v) / 2, (idx,)))
        elif dx <= math.tan(math.radians(10)) * dy:
            cols.append(_Span(min(y, v), max(y, v), (x + u) / 2, (idx,)))
        else:
            if x > u:
                x, y, u, v = u, v, x, y
            slants.append(_Slant(x, y, u, v, (idx,)))
            transposed.append(_Slant(y, x, v, u, (idx,)) if y < v else _Slant(v, u, y, x, (idx,)))
    a, b = _Axis(rows), _Axis(cols)
    ppm = scale.px_per_m if scale is not None and scale.scale_confidence > 0 else None
    # Apply physical bounds even to a small crop when its scale is supplied.
    # Widen both ranges for weak estimates and keep pixel limits without scale.
    factor = max(1.0, max(ink.shape) / 4120) if ink is not None else 1.0
    pitch_range = (4, 46 * factor)
    width_range = (13, 9 * pitch_range[1])
    if ppm:
        if scale.scale_confidence >= 0.4:
            pitch_range = (max(4, 0.16 * ppm), min(46 * factor, 0.46 * ppm))
            width_range = (max(13, 0.70 * ppm), 2.65 * ppm)
        else:
            pitch_range = (max(4, 0.12 * ppm), min(46 * factor, 0.55 * ppm))
            width_range = (max(13, 0.55 * ppm), 3.15 * ppm)
    return (_Plane(frame, a, b, slants, ink, ppm, pitch_range, width_range),
            _Plane(frame, b, a, transposed, ink, ppm, pitch_range, width_range, True))


def _distance(x, y, box):
    a, b, c, d = box
    return math.hypot(max(a - x, 0, x - c), max(b - y, 0, y - d))


def _text_distance(text, x, y):
    theta = math.radians(text.rotate_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - text.x, y - text.y
    size = text.font_size
    width = size * sum(1 if ord(ch) > 127 else 0.58 for ch in text.content)
    return _distance(dx * c + dy * s, dy * c - dx * s, (0, -size, width, size * 0.2))


def _near_label(texts, point, radius):
    return any(_text_distance(t, *point) <= radius for t in texts)


# Stair flights ---------------------------------------------------------------


@dataclass
class _Flight:
    box: _Box
    pitch: float
    treads: list[_Span]
    ids: set[int]
    context: bool = False


def _fit_lattice(seed, group, pitch):
    # Re-fit the intercept and slope against integer indices, not raw gaps.
    origin = seed.t
    for _ in range(3):
        slots = {0: seed}
        for s in group:
            k = round((s.t - origin) / pitch)
            if k < 1:
                continue
            if k > max(slots) + 2:
                break
            error = abs(s.t - (origin + k * pitch))
            if error <= 0.19 * pitch and (k not in slots or error < abs(slots[k].t - origin - k * pitch)):
                slots[k] = s
        if len(slots) < 4 or len(slots) < 0.80 * (max(slots) + 1):
            return None
        # Four treads are valid when they are the complete run.  Once a
        # larger candidate group exists, do not rescue a four-line subset of
        # a beam/grid sequence.
        if len(group) >= 4 and len(slots) < 5:
            return None
        km = sum(slots) / len(slots)
        tm = sum(s.t for s in slots.values()) / len(slots)
        pitch = sum((k - km) * (s.t - tm) for k, s in slots.items()) / sum((k - km) ** 2 for k in slots)
        origin = tm - pitch * km
    if any(abs(s.t - origin - k * pitch) > 0.16 * pitch for k, s in slots.items()):
        return None
    treads = list(slots.values())
    # Three or more coincident strokes are a repeated beam/grid artifact, not
    # independent stair treads.  Two source fragments remain valid because
    # vectorization commonly duplicates a thick member's edges.
    duplicate_tol = max(1.5, 0.025 * seed.width)
    if any(sum(abs(candidate.t - s.t) <= duplicate_tol for candidate in group) > 2 for s in treads):
        return None
    lengths = np.asarray([s.width for s in treads], dtype=float)
    if lengths.size < 4 or lengths.max() / max(lengths.min(), 1e-9) > 1.85:
        return None
    # Measure spacing after expanding an intentionally omitted tread into its
    # fitted pitch.  This keeps support for a clipped/missing step while
    # rejecting genuinely irregular runs under the contract CV limit.
    ordered = sorted(slots)
    gaps = np.diff([slots[k].t for k in ordered])
    if gaps.size and max(gaps) <= 1.35 * pitch:
        if float(np.std(gaps) / max(np.mean(gaps), 1e-9)) > 0.20:
            return None
    left = median(s.lo for s in treads)
    right = median(s.hi for s in treads)
    if not 2.6 <= (right - left) / pitch <= 8.5:
        return None
    ids = {i for s in treads for i in s.ids}
    return _Flight((left, origin, right, origin + max(slots) * pitch), pitch, treads, ids)


def _framing_grid(plane, flight):
    """Detect repeated members continuing across several bays, even with axes removed."""
    x, _, u, _ = flight.box
    width = u - x
    gap = 0.4 * flight.pitch
    tolerance = max(1.2, 0.10 * flight.pitch)
    continued = paired = 0
    for tread in flight.treads[1:-1]:
        # Two skins of each beam can lie inside the lattice fitting tolerance.
        # Ignore duplicate vectors and isolated lines at a stair break.
        if any(max(1.5, 0.10 * flight.pitch) < abs(s.t - tread.t) <= gap
               and min(u, s.hi) - max(x, s.lo) >= 0.45 * width
               for s in plane.rows.between(tread.t - gap, tread.t + gap)):
            paired += 1
            if paired >= 0.5 * (len(flight.treads) - 2):
                return True
        rows = plane.rows.between(tread.t - tolerance, tread.t + tolerance)
        # Trace both ways through small interruptions at beam intersections.
        # A single adjacent flight can account for one extra width on one side.
        left, right = x, u
        for s in sorted(rows, key=lambda s: s.hi, reverse=True):
            if s.hi >= left - gap:
                left = min(left, s.lo)
        for s in sorted(rows, key=lambda s: s.lo):
            if s.lo <= right + gap:
                right = max(right, s.hi)
        if min(x - left, right - u) >= 0.3 * width or right - left >= 2.35 * width:
            continued += 1
            if continued >= 3:
                return True
    return False


def _clear_treads(plane, flight, *, paired=False):
    x, y, u, v = flight.box
    pitch = flight.pitch
    # A structural grid often contains many parallel beams *between* the
    # apparently regular rows. They must not be silently skipped by the fit.
    extra = {round((s.t - y) / pitch, 1) for s in plane.rows.between(y, v)
             if min(u, s.hi) - max(x, s.lo) >= 0.7 * (u - x)
             and abs(s.t - y - round((s.t - y) / pitch) * pitch) > 0.22 * pitch}
    if len(extra) > len(flight.treads) * 0.2 or _framing_grid(plane, flight):
        return False
    if plane.ink is None:
        return True
    tread_ink = plane.coverage([(x, s.t, u, s.t) for s in flight.treads])
    if (tread_ink >= 0.72).mean() < 0.9:
        return False
    # Measure actual ink across the entire width in every fitted interval.
    # Dilation here would artificially thicken arrowheads and break marks.
    gaps = [y + (k + 0.5) * pitch for k in range(round((v - y) / pitch))]
    gap_ink = plane.coverage([(x, t, u, t) for t in gaps], samples=math.ceil(u - x) + 1, tolerance=0)
    if (gap_ink <= 0.25).all():
        return True
    if not paired:
        return False
    # Only a second run registered to a clear flight can use this allowance.
    # Thick stringers contribute nearly constant ink in *every* gap. A local
    # spike still needs a measured oblique cut crossing that particular gap.
    baseline = 0.25
    if all(plane.cols.support(y, v, edge, 0.2 * pitch)[0] >= 0.8 for edge in (x, u)):
        baseline = min(0.31, max(0.25, float(np.median(gap_ink)) + 0.04))
    for t, density in zip(gaps, gap_ink):
        if density <= baseline:
            continue
        if density > 0.42 or not any(
            x - 0.1 * (u - x) <= d.x < d.u <= u + 0.1 * (u - x)
            and d.u - d.x >= 0.18 * (u - x)
            and min(d.y, d.v) - 1 <= t <= max(d.y, d.v) + 1
            for d in plane.slants
        ):
            return False
    return True


def _flights(plane):
    # Index by left endpoint to avoid searching unrelated rows on a whole sheet.
    bins = defaultdict(list)
    min_pitch, max_pitch = plane.pitch_range
    min_width, max_width = plane.width_range
    for s in plane.rows.joined():
        if max(13, 0.84 * min_width) <= s.width <= min(9 * max_pitch, 1.16 * max_width):
            bins[math.floor(s.lo / 24)].append(s)
    taken = set()
    rejected_tails = set()
    flights = []
    for seed in sorted((s for spans in bins.values() for s in spans), key=lambda s: (s.t, -s.width)):
        if taken.intersection(seed.ids):
            continue
        w = seed.width
        tol = max(2.0, 0.16 * w)
        group = sorted(
            (s for b in range(math.floor((seed.lo - tol) / 24), math.floor((seed.lo + tol) / 24) + 1)
             for s in bins[b] if seed.t < s.t <= seed.t + 10 * w
             and abs(s.lo - seed.lo) <= tol and abs(s.hi - seed.hi) <= tol
             and not taken.intersection(s.ids)),
            key=lambda s: s.t,
        )
        # ``group`` excludes the seed span, so four physical treads produce
        # three companions here.
        if len(group) < 3:
            continue
        pitches = set()
        for s in group:
            if s.t - seed.t > 2 * w / 2.45:
                break
            for k in (1, 2, 3, 4):
                p = (s.t - seed.t) / k
                if 0.84 * min_pitch <= p <= 1.16 * max_pitch and 2.45 <= w / p <= 9:
                    pitches.add(round(p, 1))
        candidates = []
        for p in sorted(pitches):
            f = _fit_lattice(seed, group, p)
            if f:
                candidates.append(f)
        for f in sorted(candidates, key=lambda f: len(f.treads), reverse=True):
            if not (min_pitch <= f.pitch <= max_pitch and min_width <= f.box[2] - f.box[0] <= max_width):
                continue
            # A fresh seed can hide a grid or blocked gap by fitting only
            # the last four treads of a run that already failed validation.
            tail = tuple(s.ids for s in f.treads[-4:])
            if len(f.treads) == 4 and tail in rejected_tails:
                continue
            if not _clear_treads(plane, f):
                if len(f.treads) > 4:
                    rejected_tails.add(tail)
                continue
            taken.update(f.ids)
            flights.append(f)
            break
    return flights


def _complete_pairs(plane, flights):
    """Register a fragmented return run against an intact tread lattice."""
    for run in sorted(flights, key=lambda f: -len(f.treads)):
        x, y, u, v = run.box
        w, p = u - x, run.pitch
        count = round((v - y) / p) + 1
        if count < 7 or run not in flights:
            continue
        rows = plane.rows.between(y - 0.16 * p, v + 0.16 * p)
        for right in (False, True):
            aligned = []
            for s in rows:
                gap = s.lo - u if right else x - s.hi
                k = round((s.t - y) / p)
                if (0.35 * p <= gap <= 0.55 * w and 0.65 * w <= s.width <= 1.45 * w
                        and abs(s.t - y - k * p) <= 0.16 * p):
                    aligned.append((k, s))
            if len(aligned) < 5:
                continue
            a = median(s.lo for _, s in aligned)
            b = median(s.hi for _, s in aligned)
            if not (plane.width_range[0] <= b - a <= plane.width_range[1]
                    and 2.6 <= (b - a) / p <= 8.5 and 0.72 <= (b - a) / w <= 1.4):
                continue
            slots = {}
            for k, s in aligned:
                if max(abs(s.lo - a), abs(s.hi - b)) <= 0.20 * (b - a):
                    slots[k] = s
            if len(slots) < max(5, 0.65 * count) or min(slots) > 1 or max(slots) < count - 2:
                continue
            ids = {i for s in slots.values() for i in s.ids}
            overlaps = [f for f in flights if ids & f.ids]
            # A previously fitted tread may join several original fragments.
            # Require a match at each old position and keep all its pieces.
            if any(len(f.treads) >= len(slots) or any(ids.isdisjoint(s.ids) for s in f.treads)
                   for f in overlaps):
                continue
            twin = _Flight((a, y, b, v), p, list(slots.values()), ids)
            if _clear_treads(plane, twin, paired=True):
                # Replace a short independent fit, never count its treads twice.
                for f in overlaps:
                    twin.ids.update(f.ids)
                    flights.remove(f)
                flights.append(twin)


def _landing(plane, flight, tolerance):
    """Look for a clear extension closed by a crossbar and two side returns."""
    x, y, u, v = flight.box
    p = flight.pitch
    for end, sign in ((y, -1), (v, 1)):
        lo, hi = sorted((end, end + sign * (u - x)))
        rows = plane.rows.between(lo, hi)
        for cap in sorted(rows, key=lambda s: abs(s.t - end)):
            if abs(cap.t - end) < 0.5 * p or min(u, cap.hi) - max(x, cap.lo) < 0.7 * (u - x):
                continue
            if (abs(cap.t - end) >= 1.75 * p
                    and max(abs(cap.lo - x), abs(cap.hi - u)) <= tolerance):
                a, b = sorted((end, cap.t))
                if all(plane.cols.support(a, b, edge, tolerance)[0] >= 0.85 for edge in (x, u)):
                    return True
            # An intervening tread or beam interrupts the landing.
            break
    return False


def _break_marks(plane, flight):
    """Follow a cut across the run, including its jog and clipped end treads."""
    x, y, u, v = flight.box
    w, p = u - x, flight.pitch
    parts = [d for d in plane.slants if x - 0.1 * w <= d.x < d.u <= u + 0.1 * w
             and y - 3.6 * p <= min(d.y, d.v) and max(d.y, d.v) <= v + 3.6 * p]
    left = [d for d in parts if d.x <= x + 0.20 * w and d.u - d.x >= 0.12 * w]
    right = [d for d in parts if d.u >= u - 0.20 * w and d.u - d.x >= 0.12 * w]
    for a in left:
        for b in right:
            if (a.u > b.x + 0.06 * w or a.u - a.x + b.u - b.x < 0.35 * w
                    or (a.v - a.y) * (b.v - b.y) <= 0
                    or not 0.6 * p <= abs(b.v - a.y) <= 1.1 * w
                    or min(a.y, b.v) > v + p or max(a.y, b.v) < y - p):
                continue
            slope = (b.v - a.y) / (b.u - a.x)

            def cut(t, start=a, gradient=slope):
                return start.y + (t - start.x) * gradient

            if max(abs(cut(a.u) - a.v), abs(cut(b.x) - b.y)) > 0.45 * p:
                continue
            for d in parts:
                if max(abs(cut(d.x) - d.y), abs(cut(d.u) - d.v)) <= 0.62 * p:
                    flight.ids.update(d.ids)
            lo, hi = sorted((cut(x), cut(u)))
            for s in plane.rows.between(lo - 0.4 * p, hi + 0.4 * p):
                if (x - 0.08 * w <= s.lo < s.hi <= u + 0.08 * w
                        and abs(s.t - y - round((s.t - y) / p) * p) <= 0.18 * p
                        and min(abs(s.t - cut(s.lo)), abs(s.t - cut(s.hi))) <= 0.7 * p):
                    flight.ids.update(s.ids)
            return True
    return False


def _stair_details(plane, flight):
    x, y, u, v = flight.box
    w, p = u - x, flight.pitch
    center = (x + u) / 2
    rails, stems = set(), []
    # A vectorizer may cut a stringer at every tread. Count the union of
    # collinear pieces once, including only those overlapping the flight.
    edge_tol = max(1.5, 0.10 * p, 0.04 * w)
    pieces = _Axis([s for s in plane.cols.between(x - edge_tol, u + edge_tol)
                    if s.width <= (v - y) + max(6 * p, 0.5 * (v - y)) and s.hi > y and s.lo < v])
    tolerance = max(1.2, 0.08 * p)
    previous = -math.inf
    for s in pieces.spans:
        if s.t <= previous + tolerance:
            continue
        previous = s.t
        fraction, _ = pieces.support(y, v, s.t, tolerance)
        group = pieces.between(s.t - tolerance, s.t + tolerance)
        if abs(s.t - center) <= 0.12 * w and fraction * (v - y) >= 2.8 * p:
            # Direction lines can extend onto the landing beyond the length
            # limit for ordinary side support.
            stems.extend(group)
        elif min(abs(s.t - x), abs(s.t - u)) <= edge_tol and fraction >= 0.4:
            if fraction >= 0.75:
                rails.add(s.t < center)
            # A wall meeting the first step is support, but most of the
            # stroke must belong to the flight to call it a stringer.
            group = [r for r in group if min(v, r.hi) - max(y, r.lo) >= 0.5 * r.width
                     and r.width <= 1.45 * (v - y)]
        else:
            continue
        flight.ids.update(i for part in group for i in part.ids)
    flight.context = len(rails) == 2 or _landing(plane, flight, edge_tol)
    if _break_marks(plane, flight) and rails and stems:
        flight.context = True

    # Break marks cross the run. Short arrow wings must share a tip at a stem.
    nearby = [d for d in plane.slants if x - 0.2 * w <= d.x < d.u <= u + 0.2 * w
              and min(d.y, d.v) >= y - 2.5 * p and max(d.y, d.v) <= v + 2.5 * p]
    for d in nearby:
        if (d.u - d.x >= 0.5 * w and d.x < center < d.u
                and y - p <= d.center[1] <= v + p and 0.55 * p <= abs(d.y - d.v) <= 1.3 * w):
            flight.ids.update(d.ids)
    # A V with a shared tip on the centerline may survive without its shaft.
    wings = [(a, b, c - a, e - b, d.ids) for d in nearby
             for a, b, c, e in ((d.x, d.y, d.u, d.v), (d.u, d.v, d.x, d.y))
             if abs(a - center) <= 0.12 * w and y - p <= b <= v + p
             and 0.04 * w <= abs(c - a) <= 0.25 * w and 0.25 * p <= abs(e - b) <= 2 * p]
    for i, (a, b, dx, dy, ids) in enumerate(wings):
        for c, e, du, dv, pair in wings[i + 1:]:
            if (dx * du < 0 and dy * dv > 0 and math.hypot(a - c, b - e) <= 0.18 * p
                    and abs(dx + du) <= 0.15 * p and abs(dy - dv) <= 0.25 * p):
                flight.context = True
                flight.ids.update(ids + pair)
        # A single surviving wing must point back along a stem from its tip.
        for stem in stems:
            tip = stem.lo if dy > 0 else stem.hi
            if math.hypot(a - stem.t, b - tip) <= 0.20 * p:
                flight.context = True
                flight.ids.update(ids)

    # Recover split treads and duplicate strokes only on fitted lattice lines.
    for s in plane.rows.between(y - 0.2 * p, v + 0.2 * p):
        if (x - 0.14 * w <= s.lo < s.hi <= u + 0.14 * w and s.width >= 0.18 * w
                and abs(s.t - y - round((s.t - y) / p) * p) <= 0.18 * p
                and (s.lo <= x + 0.15 * w or s.hi >= u - 0.15 * w)):
            flight.ids.update(s.ids)


def _paired_landing(plane, left, right, turn):
    """Follow the U-turn to a cap closed by two returns at the outer edges."""
    x, y, u, v = left.box
    c = right.box[2]
    p = left.pitch
    end, far = (y, v) if turn < y else (v, y)
    limit = end + math.copysign(1.8 * (u - x), turn - end)
    caps = plane.rows.between(*sorted((turn, limit)))
    for cap in sorted(caps, key=lambda r: abs(r.t - end)):
        if max(abs(cap.lo - x), abs(cap.hi - c)) > 0.55 * p:
            continue
        lo, hi = sorted((cap.t, end))
        if not all(plane.cols.support(lo, hi, edge, 0.25 * p)[0] >= 0.85 for edge in (x, c)):
            continue
        sides = [r for edge in (x, c) for r in plane.cols.between(edge - 0.25 * p, edge + 0.25 * p)
                 if min(r.hi, hi) - max(r.lo, lo) >= 0.8 * (hi - lo)]
        # Continuous enclosure walls can also bound a landing. At least
        # one return must terminate at the first or last step.
        tips = [r.hi if turn < y else r.lo for r in sides]
        if not any(min(abs(t - end), abs(t - far)) <= 0.5 * p
                   or (lo <= t <= hi and abs(t - end) <= p) for t in tips):
            continue
        left.ids.update(cap.ids)
        for r in sides:
            if (min(abs(r.lo - cap.t), abs(r.hi - cap.t)) <= 0.25 * p
                    and r.width <= v - y + 2.5 * (hi - lo)):
                left.ids.update(r.ids)
        break


def _direction_leg(plane, flight, t, turn, tol):
    """Require a connected stem from the turn into at least one step."""
    _, y, _, v = flight.box
    p = flight.pitch
    lo, hi = sorted((turn, y + p if turn < y else v - p))
    parts = [r for r in plane.cols.between(t - tol, t + tol)
             if r.width <= v - y + 7 * p and r.hi > lo and r.lo < hi]
    if not any(min(abs(r.lo - turn), abs(r.hi - turn)) <= tol for r in parts):
        return set()
    if _Axis(parts).support(lo, hi, t, tol)[0] < 0.85:
        return set()
    return {i for r in parts for i in r.ids}


def _pair_details(plane, one, two):
    """Shared end treads, newel returns and the U-shaped direction line."""
    left, right = sorted((one, two), key=lambda f: f.box[0])
    x, y, u, v = left.box
    a, b, c, d = right.box
    p = left.pitch
    mid1, mid2 = (x + u) / 2, (a + c) / 2
    tol = max(0.45 * p, 0.11 * (u - x))
    for s in plane.rows.between(min(y, b) - 5 * p, max(v, d) + 5 * p):
        if max(abs(s.lo - x), abs(s.hi - c)) <= 1.2 * p:
            if abs(s.t - y - round((s.t - y) / p) * p) <= 0.18 * p and y - 1.2 * p <= s.t <= v + 1.2 * p:
                left.ids.update(s.ids)
        elif max(abs(s.lo - u), abs(s.hi - a)) <= tol:
            if min(abs(s.t - t) for t in (y, b, v, d)) <= 2 * p:
                left.ids.update(s.ids)
        elif max(abs(s.lo - mid1), abs(s.hi - mid2)) <= tol:
            if min(y, b) <= s.t <= max(v, d):
                continue
            # Both ends must turn down the centers of their respective runs.
            first = _direction_leg(plane, left, s.lo, s.t, tol)
            second = _direction_leg(plane, right, s.hi, s.t, tol)
            if first and second:
                left.ids.update(s.ids)
                left.ids.update(first | second)
                _paired_landing(plane, left, right, s.t)


def _stairs(plane, result):
    flights = _flights(plane)
    _complete_pairs(plane, flights)
    for f in flights:
        _stair_details(plane, f)
    for i, f in enumerate(flights):
        x, y, u, v = f.box
        for other in flights[i + 1:]:
            a, b, c, d = other.box
            if (abs(f.pitch - other.pitch) <= 0.12 * f.pitch
                    and 0.72 <= (c - a) / (u - x) <= 1.4
                    and 0.35 * f.pitch <= max(a - u, x - c) <= 0.55 * (u - x)
                    and min(abs(y - b), abs(v - d)) <= 1.25 * f.pitch
                    and min(v, d) - max(y, b) >= 2.5 * f.pitch):
                f.context = other.context = True
                _pair_details(plane, f, other)
                inset = 0.30 * f.pitch
                for s in plane.cols.between(min(u, c) - inset, max(x, a) + inset):
                    if (s.width <= max(v - y, d - b) + 4 * f.pitch
                            and min(v, d, s.hi) - max(y, b, s.lo) >= 0.7 * f.pitch):
                        f.ids.update(s.ids)
        if f.context and any(idx not in result.line_labels for s in f.treads for idx in s.ids):
            result.stair_boxes.append(plane.bounds(f.box))
            result.line_labels.update(dict.fromkeys(f.ids, "stairs"))

# Shafts ----------------------------------------------------------------------


def _crosses(slants):
    """Join near-collinear halves at the center before pairing opposite slopes."""
    parts = [s for s in slants if s.u - s.x >= 5 and 0.5 <= abs(s.v - s.y) / (s.u - s.x) <= 2]
    if not parts:
        return
    starts = cKDTree([(s.x, s.y) for s in parts])
    diagonals = list(parts)
    for s in parts:
        dx, dy = s.u - s.x, s.v - s.y
        for j in starts.query_ball_point((s.u, s.v), max(3, 0.32 * dx)):
            r = parts[j]
            if (0.50 <= (r.u - r.x) / dx <= 2
                    and abs((r.v - r.y) / (r.u - r.x) - dy / dx) <= 0.18
                    and abs((r.y - s.v) - dy / dx * (r.x - s.u)) <= max(2, 0.1 * dx)):
                diagonals.append(_Slant(s.x, s.y, r.u, r.v, s.ids + r.ids))
    centers = cKDTree([s.center for s in diagonals])
    for s in diagonals:
        if s.y >= s.v:
            continue
        m = min(s.u - s.x, s.v - s.y)
        if m < 14:
            continue
        for j in centers.query_ball_point(s.center, 0.12 * m):
            r = diagonals[j]
            if r.y <= r.v:
                continue
            if max(abs(a - b) for a, b in zip(s.box, r.box)) > 0.18 * m:
                continue
            box = tuple((a + b) / 2 for a, b in zip(s.box, r.box))
            x, y, u, v = box
            if max(u - x, v - y) <= 1.42 * min(u - x, v - y):
                # The two diagonals must meet close to the shaft centre.  A
                # pair of offset braces can otherwise look like an X after
                # their bounding boxes are averaged.
                dx1, dy1 = s.u - s.x, s.v - s.y
                dx2, dy2 = r.u - r.x, r.v - r.y
                determinant = dx1 * dy2 - dy1 * dx2
                if abs(determinant) < 1e-9:
                    continue
                qx, qy = r.x - s.x, r.y - s.y
                alpha = (qx * dy2 - qy * dx2) / determinant
                ix, iy = s.x + alpha * dx1, s.y + alpha * dy1
                m = min(u - x, v - y)
                if max(abs(ix - (x + u) / 2), abs(iy - (y + v) / 2)) > 0.12 * m:
                    continue
                yield box, s.ids + r.ids


def _box_sides(plane, box, tol, *, check_cross=False):
    x, y, u, v = box
    sides = (
        plane.rows.support(x, u, y, tol), plane.rows.support(x, u, v, tol),
        plane.cols.support(y, v, x, tol), plane.cols.support(y, v, u, tol),
    )
    if check_cross and plane.ink is not None:
        coverage = plane.coverage([(x, y, u, v), (x, v, u, y), (x, y, u, y),
                                   (x, v, u, v), (x, y, x, v), (u, y, u, v)])
        if min(coverage[:2]) < 0.72:
            return None
        if any(max(c, ink) < 0.70 for (c, _), ink in zip(sides, coverage[2:])):
            return None
    elif any(c < 0.70 for c, _ in sides):
        return None
    return set().union(*(ids for _, ids in sides))


def _shaft_chords(frame, arcs):
    """Short, shallow arc fits can replace an entire straight shaft face."""
    rows, cols = [], []
    for i, arc in enumerate(arcs):
        if getattr(arc, "semantic", None) or arc.large_arc:
            continue
        (x, y), (u, v) = frame.project_points([(arc.x1, arc.y1), (arc.x2, arc.y2)])
        if not 12 <= math.hypot(u - x, v - y) <= 0.6 * min(arc.rx, arc.ry):
            continue
        if abs(v - y) <= 0.06 * abs(u - x):
            rows.append(_Span(min(x, u), max(x, u), (y + v) / 2, (i,)))
        elif abs(u - x) <= 0.06 * abs(v - y):
            cols.append(_Span(min(y, v), max(y, v), (x + u) / 2, (i,)))
    return _Axis(rows), _Axis(cols)


def _refine_shaft(plane, box, chords):
    # Endpoints of diagonals often stop several pixels short of a wall.
    x, y, u, v = box
    tol = max(2, 0.09 * min(u - x, v - y))

    arcs = set()

    def nearest(axis, lo, hi, t):
        positions = [s.t for s in axis.between(t - tol, t + tol)
                     if min(s.hi, hi) - max(s.lo, lo) >= 0.55 * (hi - lo)]
        if positions:
            return min(positions, key=lambda value: abs(value - t))
        # Diagonals stop short at the junctions. Check the actual straight
        # ink ridge near the chord before moving a face or claiming the arc.
        if plane.ink is not None:
            horizontal = axis is plane.rows
            candidates = chords[0 if horizontal else 1].between(t - tol, t + tol)
            for s in candidates:
                if max(abs(s.lo - lo), abs(s.hi - hi)) > 1.5 * tol:
                    continue
                offsets = sorted(range(-math.ceil(tol), math.ceil(tol) + 1), key=abs)
                levels = [s.t + k for k in offsets if abs(s.t + k - t) <= tol]
                strokes = [(lo, z, hi, z) if horizontal else (z, lo, z, hi) for z in levels]
                for z, score in zip(levels, plane.coverage(strokes)):
                    if score >= 0.85:
                        arcs.update(s.ids)
                        return z
        return t

    refined = (nearest(plane.cols, y, v, x), nearest(plane.rows, x, u, y),
               nearest(plane.cols, y, v, u), nearest(plane.rows, x, u, v))
    return refined, arcs


def _shaft_extras(plane, box):
    """Examine both faces along one axis, including shallow attached outer boxes."""
    x, y, u, v = box
    width = u - x
    m = min(width, v - y)
    tol = max(1.5, 0.035 * m)
    counter, sills, trim = set(), set(), set()
    for wall in (y, v):
        sign = 1 if wall == y else -1
        nearby = plane.rows.between(wall - 0.85 * m, wall + 0.85 * m)
        # Two sliding leaves sometimes collapse to one slightly tilted
        # stroke spanning the entrance. It is trim, never proof of a lift.
        trim.update(i for s in nearby if -0.38 * m <= sign * (s.t - wall) <= -0.1 * m
                    and 0.94 * width < s.width <= 1.16 * width
                    and max(abs(s.lo - x), abs(s.hi - u)) <= 0.16 * width for i in s.ids)
        parts = [s for s in nearby if x - tol <= s.lo and s.hi <= u + tol
                 and 0.24 * width <= s.width <= 0.94 * width]
        for s in parts:
            depth = sign * (s.t - wall)
            if s.width >= 0.32 * width:
                # The shaft wall may also close the fourth side of the counterweight.
                edges = [wall] + [r.t for r in nearby if abs(r.lo - s.lo) <= 0.15 * m
                                  and abs(r.hi - s.hi) <= 0.15 * m]
                for edge in edges:
                    if not 0.10 * m <= abs(s.t - edge) <= 0.55 * m:
                        continue
                    if min(abs(depth), abs(edge - wall)) > 0.30 * m:
                        continue
                    lo, hi = sorted((s.t, edge))
                    rect = s.lo, lo, s.hi, hi
                    ids = _box_sides(plane, rect, min(tol, (hi - lo) / 4))
                    if ids is not None:
                        counter.update(ids)
                    elif plane.ink is not None:
                        # A thin return can disappear from the vectorization.
                        # Require both returns in ink plus both long edges.
                        opposite, other = plane.rows.support(s.lo, s.hi, edge, tol)
                        if opposite >= 0.7 and min(plane.coverage(
                                [(t, lo, t, hi) for t in (s.lo, s.hi)])) >= 0.75:
                            counter.update(other)
                            counter.update(s.ids)
            if abs(depth) > 0.38 * m or abs(depth) < tol * 0.6:
                continue
            if abs(s.mid - (x + u) / 2) <= 0.20 * width:
                trim.update(s.ids)
            for r in parts:
                # Sills are short paired tracks, distinct from continuous wall skins.
                if (0.018 * m <= abs(r.t - s.t) <= 0.12 * m
                        and tol * 0.6 <= abs(r.t - wall) <= 0.38 * m
                        and (r.t - wall) * (s.t - wall) > 0
                        and 0.6 <= r.width / s.width <= 1.65
                        and min(s.hi, r.hi) - max(s.lo, r.lo) >= -0.04 * m
                        and abs((s.mid + r.mid - x - u) / 2) <= 0.20 * width):
                    sills.update(s.ids + r.ids)
    return counter | sills, trim


def _architectural_neighbor(box, stairs, doors):
    x, y, u, v = box
    m = min(u - x, v - y)
    if any(_distance(a, b, box) <= 2 * m for a, b in doors):
        return True
    return any(math.hypot(max(a - u, x - c, 0), max(b - v, y - d, 0)) <= 1.5 * m
               for a, b, c, d in stairs)


def _counterweight_ink(plane, box, glyphs):
    """A detached counterweight can be separated as a rectangular glyph."""
    if plane.ink is None:
        return False
    x, y, u, v = box
    m = min(u - x, v - y)
    for a, b, c, d in glyphs:
        if not (0.10 * m <= c - a <= 0.55 * m and 0.32 * (v - y) <= d - b <= 0.90 * (v - y)
                and -0.03 * m <= max(x - c, a - u) <= 0.16 * m
                and abs(b + d - y - v) <= 0.35 * (v - y)):
            continue
        mid = (a + c) / 2
        scores = plane.coverage([(a, b, c, b), (a, d, c, d), (a, b, a, d), (c, b, c, d),
                                 (mid, b, mid, d)])
        if min(scores[:4]) >= 0.85 and scores[4] <= 0.3:
            return True
    return False


def _elevators(planes, result, doors, verified_door_count, arcs, artifacts):
    plane, other = planes
    chords = _shaft_chords(plane.frame, arcs)
    glyphs = []
    if verified_door_count and artifacts is not None:
        for g in getattr(artifacts, "glyph_components", ()):
            x, y, u, v = g.bbox
            if min(u - x, v - y) < 6:
                continue
            corners = plane.frame.project_points([(a, b) for a in (x, u - 1) for b in (y, v - 1)])
            glyphs.append((*corners.min(axis=0), *corners.max(axis=0)))
    transposed = [(b, a, d, c) for a, b, c, d in glyphs]
    for box, cross in _crosses(plane.slants):
        if any(idx in result.line_labels for idx in cross):
            continue
        box, faces = _refine_shaft(plane, box, chords)
        x, y, u, v = box
        m = min(u - x, v - y)
        if max(u - x, v - y) > 1.42 * m:
            continue
        sides = _box_sides(plane, box, max(2, 0.05 * m), check_cross=True)
        if sides is None:
            continue
        extras, trim = _shaft_extras(plane, box)
        more, ends = _shaft_extras(other, (y, x, v, u))
        world = plane.bounds(box)
        # A complete two-stroke X inside a closed near-square frame is
        # sufficient evidence by itself.  Fragmented diagonals retain the
        # historical counterweight/sill or local-door safeguards.
        complete_cross = len(set(cross)) <= 2
        if not (complete_cross or extras or more or (verified_door_count >= 1 and (
                _architectural_neighbor(world, result.stair_boxes, doors)
                or _counterweight_ink(plane, box, glyphs)
                or _counterweight_ink(other, (y, x, v, u), transposed)))):
            continue
        result.elevator_boxes.append(world)
        result.arc_labels.update(dict.fromkeys(faces, "elevator"))
        for idx in sides | set(cross) | extras | more | trim | ends:
            result.line_labels.setdefault(idx, "elevator")

# Drain rings -----------------------------------------------------------------


_FIXTURES = {"sink", "bathtub", "urinal", "toilet", "squat_toilet", "other_plumbing_fixture"}
_DRAIN = re.compile("地漏|PVC落水管|排水口", re.IGNORECASE)


def _point(node):
    if hasattr(node, "x"):
        return node.x, node.y
    if hasattr(node, "cx"):
        return node.cx, node.cy
    return node[0], node[1]


def _fixture_boxes(lines, arcs, circles):
    """Bound connected fixture outlines, keeping disjoint fixtures separate."""
    boxes = []
    for item in (*lines, *arcs, *circles):
        if getattr(item, "semantic", None) not in _FIXTURES:
            continue
        if hasattr(item, "cx"):
            radius = item.rx if hasattr(item, "rx") else item.r
            x, y, u, v = item.cx - radius, item.cy - radius, item.cx + radius, item.cy + radius
        else:
            x, u = sorted((item.x1, item.x2))
            y, v = sorted((item.y1, item.y2))
        for a, b, c, d in boxes.copy():
            if max(x - c, a - u, y - d, b - v) <= 2:
                boxes.remove((a, b, c, d))
                x, y, u, v = min(x, a), min(y, b), max(u, c), max(v, d)
        boxes.append((x, y, u, v))
    return boxes


def _ring_clear(artifacts, x, y, r, edges):
    # A ring between both edges of a narrow channel can touch the outer
    # sampling circle. A nearby T-junction of long members indicates a node.
    channel = False
    for line, dx, dy, offset, reach in edges:
        for other, ux, uy, side, span in edges:
            dot = dx * ux + dy * uy
            if (abs(dot) >= 0.98 and offset * side * dot < 0 and min(reach, span) >= 2 * r
                    and 1.2 * r <= min(abs(offset), abs(side)) and max(abs(offset), abs(side)) <= 1.65 * r):
                channel = True
            # The stem must run alongside the ring. Its endpoint must meet
            # the interior of the crossbar, excluding corners and extensions.
            if abs(dot) > 0.12 or reach < 0 or span < r:
                continue
            for a, b in ((line.x1, line.y1), (line.x2, line.y2)):
                if math.hypot(a - x, b - y) > 2.5 * r:
                    continue
                before = (a - other.x1) * ux + (b - other.y1) * uy
                after = (other.x2 - a) * ux + (other.y2 - b) * uy
                if min(before, after) >= r and abs((a - other.x1) * uy - (b - other.y1) * ux) <= 0.2 * r:
                    return False
    if artifacts is None:
        return True
    ink = artifacts.ink_mask
    h, w = ink.shape
    if min(x, y, w - 1 - x, h - 1 - y) < r + 2:
        return False
    text = getattr(artifacts, "text_mask", None)
    if text is not None:
        # An isolated ring itself may be in the preprocessing text mask.
        # Look for a run around it, or a glyph crossing its center.
        a, b = round(x), round(y)
        k = math.ceil(r + 1)
        patch = text[max(0, b - 2 * k):b + 2 * k + 1, max(0, a - 2 * k):a + 2 * k + 1]
        inside = text[b - k:b + k + 1, a - k:a + k + 1]
        if text[b, a] or (inside.any() and np.count_nonzero(patch) - np.count_nonzero(inside) > 2 * r):
            return False
    theta = np.arange(48) * (math.pi / 24)
    radii = np.array([r - 2, r, r + 2])[:, None]
    px = np.rint(x + radii * np.cos(theta)).astype(int)
    py = np.rint(y + radii * np.sin(theta)).astype(int)
    inner, ring, outer = (ink[py, px] != 0).mean(axis=1)
    return inner <= 0.20 and ring >= 0.70 and outer <= (0.50 if channel else 0.25)


def _drain_group_context(circles, index):
    """Return whether a ring belongs to a repeated, regular drain layout."""
    c = circles[index]
    neighbours = []
    for j, other in enumerate(circles):
        if j == index or abs(other.r - c.r) > max(7.0, 0.65 * c.r):
            continue
        distance = math.hypot(other.cx - c.cx, other.cy - c.cy)
        if max(4.0 * c.r, 18.0) <= distance <= max(18.0 * c.r, 180.0):
            neighbours.append((distance, math.atan2(other.cy - c.cy, other.cx - c.cx)))
    if len(neighbours) < 2:
        return False
    # Two neighbours on one axis are enough for a row. A pair of roughly
    # perpendicular neighbours is also a common grate layout.
    for i, (a, theta) in enumerate(neighbours):
        for b, phi in neighbours[i + 1:]:
            delta = abs((theta - phi + math.pi) % (2 * math.pi) - math.pi)
            parallel = min(delta, abs(math.pi - delta)) <= math.radians(16)
            regular = 0.45 <= a / b <= 2.2
            if parallel and regular:
                return True
    return False


def _drain_grate_context(lines, x, y, r):
    """Recognise a small cross grate without accepting long axes through a ring."""
    directions = []
    for line in lines:
        dx, dy = line.x2 - line.x1, line.y2 - line.y1
        length = math.hypot(dx, dy)
        if not 1.5 * r <= length <= 7.0 * r:
            continue
        t = ((x - line.x1) * dx + (y - line.y1) * dy) / max(length * length, 1e-9)
        if not 0.15 <= t <= 0.85:
            continue
        distance = abs((x - line.x1) * dy - (y - line.y1) * dx) / length
        if distance <= 0.35 * r:
            directions.append(math.atan2(dy, dx))
    for i, theta in enumerate(directions):
        for phi in directions[i + 1:]:
            delta = abs((theta - phi + math.pi) % (2 * math.pi) - math.pi)
            delta = min(delta, abs(math.pi - delta))
            if abs(delta - math.pi / 2) <= math.radians(22):
                return True
    return False


def _drain_wet_context(lines, x, y, r):
    """Require a channel, corner, or T-junction around an unlabeled ring."""
    nearby = []
    for line in lines:
        if getattr(line, "is_dashed", False):
            continue
        dx, dy = line.x2 - line.x1, line.y2 - line.y1
        length = math.hypot(dx, dy)
        if length < 3 * r:
            continue
        t = ((x - line.x1) * dx + (y - line.y1) * dy) / max(length * length, 1e-9)
        k = min(1, max(0, t))
        distance = math.hypot(line.x1 + k * dx - x, line.y1 + k * dy - y)
        if distance <= 2.5 * r:
            nearby.append((line, dx / length, dy / length, distance))
    for i, (line, dx, dy, _) in enumerate(nearby):
        for other, ux, uy, _ in nearby[i + 1:]:
            dot = dx * ux + dy * uy
            if abs(dot) <= 0.45:
                # A nearby corner or T is a wet-zone boundary context.
                return True
            if abs(dot) >= 0.96:
                # Use the first line's orientation for both signed offsets,
                # since independently stored segments may point oppositely.
                offsets = [
                    (x - line.x1) * dy - (y - line.y1) * dx,
                    (x - other.x1) * dy - (y - other.y1) * dx,
                ]
                if offsets[0] * offsets[1] < 0 and min(abs(v) for v in offsets) >= 1.1 * r:
                    return True
    return False


def _drains(lines, arcs, circles, texts, artifacts, blocked, nodes, result):
    labels = [t for t in texts if t.confidence >= 0.6 and _DRAIN.search(t.content)]
    nodes = [_point(n) for n in nodes] if nodes is not None else []
    fixtures = _fixture_boxes(lines, arcs, circles)
    for i, c in enumerate(circles):
        if (i in blocked or i in result.circle_labels
                or getattr(c, "semantic", None) not in (None, "drain")):
            continue
        x, y, r = c.cx, c.cy, c.r
        labeled = _near_label(labels, (x, y), max(40, 4 * r))
        if not (2.6 <= r <= 10.5 or (labeled and 1.5 <= r <= 18)):
            continue
        if any(math.hypot(x - a, y - b) <= max(3, 1.25 * r) for a, b in nodes):
            continue
        if any(_distance(x, y, box) <= r / 2 for box in fixtures):
            continue
        fixture_adjacent = any(_distance(x, y, box) <= max(2.5 * r, 0.25 * min(box[2] - box[0], box[3] - box[1]))
                               for box in fixtures)
        # OCR can read an isolated drain as a zero, or a boxed ring as 回.
        # Require a separately measured circular cavity and a nearby solid
        # edge for that ambiguity. Ordinary text, including runs, still wins.
        overlaps = [t for t in texts if _text_distance(t, x, y) <= r * 0.75]
        if overlaps:
            if len(overlaps) != 1 or overlaps[0].content.strip() not in {"0", "O", "o", "〇", "回"}:
                continue
            if not any(math.hypot(a - x, b - y) <= 1 and abs(radius - r) <= 0.5
                       for a, b, radius in getattr(artifacts, "small_rings", ())):
                continue
        concentric = any(
            j != i and math.hypot(x - d.cx, y - d.cy) <= max(1.5, 0.20 * max(r, d.r))
            and abs(d.r - r) >= max(0.6, 0.12 * r)
            for j, d in enumerate(circles)
        )
        if any(j != i and math.hypot(x - d.cx, y - d.cy) < d.r + 0.75 * r
               and not (concentric and math.hypot(x - d.cx, y - d.cy) <= max(1.5, 0.20 * max(r, d.r)))
               for j, d in enumerate(circles)):
            continue
        # Reject axes through the ring or terminating at a bubble. On a full
        # drawing an unlabeled ring must also be close to building geometry.
        local = False
        edges = []
        grate = _drain_grate_context(lines, x, y, r)
        for line in lines:
            dx, dy = line.x2 - line.x1, line.y2 - line.y1
            length = math.hypot(dx, dy)
            if length < 2 * r:
                continue
            t = ((x - line.x1) * dx + (y - line.y1) * dy) / (length * length)
            k = min(1, max(0, t))
            dist = math.hypot(line.x1 + k * dx - x, line.y1 + k * dy - y)
            if not grate and (dist <= 0.65 * r or (dist <= 1.35 * r and length >= 6 * r and
                                    (getattr(line, "is_dashed", False) or getattr(line, "semantic", None) == "grid"))):
                break
            if dist <= 2.5 * r and length >= 6 * r and not getattr(line, "is_dashed", False):
                offset = ((x - line.x1) * dy - (y - line.y1) * dx) / length
                edges.append((line, dx / length, dy / length, offset, min(t, 1 - t) * length))
            if (dist <= (2.5 * r if overlaps else max(42, 6 * r))
                    and length >= 3 * r and not getattr(line, "is_dashed", False)
                    and getattr(line, "semantic", None) in (None, "wall", "glass", "stairs", "concrete_column")):
                local = True
        else:
            grouped = _drain_group_context(circles, i)
            wet = _drain_wet_context(lines, x, y, r)
            qualified = labeled or fixture_adjacent or concentric or grate or grouped or wet or (overlaps and local)
            if qualified and (concentric or _ring_clear(artifacts, x, y, r, edges)):
                result.circle_labels[i] = "drain"

# Parking and fire cabinets ----------------------------------------------------


def _tick_dividers(plane):
    """Pair two opposed T marks into a virtual stall divider."""
    ticks = []
    for s in plane.rows.spans:
        if not 3 <= s.width <= (1.2 * plane.ppm if plane.ppm else 48):
            continue
        for x in (s.lo, s.hi):
            for cap in plane.cols.between(x - 1.5, x + 1.5):
                if cap.lo <= s.t <= cap.hi and 0.4 * s.width <= cap.width <= 3 * s.width:
                    ticks.append((x, s, cap))
    for x, s, cap in ticks:
        if x != s.lo:
            continue
        for u, other, end in ticks:
            if (u == other.hi and abs(s.t - other.t) <= 1.5
                    and 0.5 <= other.width / s.width <= 2
                    and 4 * s.width <= u - x <= 22 * s.width):
                yield _Span(x, u, s.t, s.ids + cap.ids + other.ids + end.ids)


def _record_parking_region(result, box, evidence=()):
    """Add a normalized region and immutable evidence entries once."""
    x, y, u, v = box
    region = (float(min(x, u)), float(min(y, v)), float(max(x, u)), float(max(y, v)))
    if not any(max(abs(a - region[0]), abs(b - region[1]), abs(c - region[2]), abs(d - region[3])) <= 1.25
               for a, b, c, d in result.parking_regions):
        result.parking_regions = (*result.parking_regions, region)
    for item in evidence:
        kind, score = str(item[0]), float(item[1])
        if (kind, score) not in result.parking_evidence:
            result.parking_evidence = (*result.parking_evidence, (kind, score))


def _parking_text_kind(content):
    token = content.strip()
    if not token:
        return None
    if "车位" in token or "停车" in token:
        return "parking_text"
    if re.fullmatch(r"[A-Za-z]?\d{1,4}[A-Za-z]?", token):
        return "parking_number"
    return None


class _ParkingGeometry:
    """Query car strokes locally, independently of their direction or length."""

    def __init__(self, available, arcs, circles, texts):
        self.lines = dict(available)
        self.indices = list(self.lines)
        self.points = np.array([(s.x1, s.y1, s.x2, s.y2) for s in self.lines.values()]).reshape(-1, 2, 2)
        self.centers = cKDTree(self.points.mean(axis=1))
        self.rounds = cKDTree(np.array([(a.cx, a.cy) for a in (*arcs, *circles)
                                        if hasattr(a, "cx")]).reshape(-1, 2))
        self.numbers = [t for t in texts if _parking_text_kind(t.content) == "parking_number"]
        self.labels = [t for t in texts if t.confidence >= 0.7 and _parking_text_kind(t.content) == "parking_text"]
        self.interior = set()

    def inspect(self, plane, first, second):
        # Use the outer extent, not the overlap of two imperfectly aligned
        # dividers. Include actual endpoints lost by snapping onto the frame.
        x, u = min(first.lo, second.lo), max(first.hi, second.hi)
        y, v = first.t, second.t
        depth, width = u - x, v - y
        bounds = plane.bounds((x, y, u, v))
        ends = [self.lines[i] for i in first.ids + second.ids]
        region = (min(bounds[0], *(min(s.x1, s.x2) for s in ends)),
                  min(bounds[1], *(min(s.y1, s.y2) for s in ends)),
                  max(bounds[2], *(max(s.x1, s.x2) for s in ends)),
                  max(bounds[3], *(max(s.y1, s.y2) for s in ends)))
        center = plane.world((x + u) / 2, (y + v) / 2)
        radius = math.hypot(depth, width) / 2

        def inside(points):
            local = plane.frame.project_points(points)
            s, t = local.T[::-1] if plane.swapped else local.T
            # Leave a subpixel tolerance for projection error. Even a
            # one-pixel gap separates a bumper from the cell boundary.
            margin = min(0.5, 0.01 * width)
            return (x + margin < s) & (s < u - margin) & (y + margin < t) & (t < v - margin)

        nearby = self.centers.query_ball_point(center, radius)
        mask = inside(self.points[nearby]).reshape(-1, 2).all(axis=1)
        interior = {self.indices[i] for i, keep in zip(nearby, mask) if keep}
        arcs = self.rounds.query_ball_point(center, radius)
        evidence = []
        if len(interior) >= 2 or inside(self.rounds.data[arcs]).any():
            evidence.append(("vehicle", min(0.98, 0.68 + 0.08 * len(interior))))
        if _near_label(self.labels, center, 0.65 * depth):
            evidence.append(("parking_text", 0.95))
        if self.numbers:
            hits = inside([(t.x, t.y) for t in self.numbers])
            if len({t.content for t, hit in zip(self.numbers, hits) if hit}) >= 2:
                evidence.append(("parking_number", 0.88))
        return region, interior, evidence


def _inset_vehicle_side(plane, divider, span):
    """A long car side can nearly match the divider at both ends."""
    if min(span.lo - divider.lo, divider.hi - span.hi) <= 0.5:
        return False
    # Require a return at each end so ordinary dividers of slightly
    # different lengths still participate in the pitch measurement.
    tol = max(1.0, 0.012 * span.width)
    return all(any(min(abs(s.lo - span.t), abs(s.hi - span.t)) <= tol
                   for s in plane.cols.between(x - tol, x + tol))
               for x in (span.lo, span.hi))


def _parking(plane, geometry, result, divider_ids, *, ticks=True):
    minimum = 3.9 * plane.ppm if plane.ppm else 8
    marks = _tick_dividers(plane) if ticks else ()
    dividers = _Axis([s for s in (*plane.rows.spans, *marks)
                      if s.width >= minimum and s.ids[0] in divider_ids
                      and all(result.line_labels.get(i) in (None, "parking_space") for i in s.ids)])
    neighbors = defaultdict(list)
    confirmed = []
    for first in sorted(dividers.spans, key=lambda span: -span.width):
        length = first.width
        if plane.ppm and length > 6.5 * plane.ppm:
            continue
        if geometry.interior.intersection(first.ids):
            continue
        # Match both endpoints BEFORE fitting the pitch. Parallel car sides
        # and rows elsewhere on the sheet must not interrupt this sequence.
        match = [s for s in dividers.between(first.t - length, first.t + 2 * length)
                 if max(abs(s.lo - first.lo), abs(s.hi - first.hi)) <= 0.05 * length
                 and not geometry.interior.intersection(s.ids)
                 and not _inset_vehicle_side(plane, first, s)]
        for second in match:
            width = second.t - first.t
            if not 0.16 * length <= width <= length:
                continue
            if plane.ppm and not 1.8 <= width / plane.ppm <= 3.4:
                continue
            if any(first.t + 0.08 * width < s.t < second.t - 0.08 * width for s in match):
                continue
            if any(0.03 * width <= min(abs(s.t - first.t), abs(s.t - second.t)) <= 0.18 * width
                   for s in match):
                continue
            repeat = any(min(abs(s.t - first.t + width), abs(s.t - second.t - width)) <= 0.10 * width
                         for s in match)
            if not repeat and not geometry.labels:
                continue
            region, interior, evidence = geometry.inspect(plane, first, second)
            labeled = any(kind == "parking_text" for kind, _ in evidence)
            if not repeat and not labeled:
                continue
            ids = set(first.ids + second.ids)
            closed = set()
            stops = set()
            tick_count = 0
            for s in plane.cols.between(first.lo - 0.06 * width, first.hi + 0.06 * width):
                offset = min(abs(s.t - first.lo), abs(s.t - first.hi))
                if offset <= 0.06 * width:
                    if s.lo <= first.t + 0.1 * width and s.hi >= second.t - 0.1 * width:
                        closed.add(s.t < first.mid)
                        if s.width <= 1.2 * width:
                            ids.update(s.ids)
                    elif min(abs(s.mid - first.t), abs(s.mid - second.t)) <= 0.08 * width and s.width < 0.55 * width:
                        ids.update(s.ids)
                        tick_count += 1
                elif (offset <= 0.25 * length and 0.16 * width <= s.width <= 0.85 * width
                      and first.t < s.lo < s.hi < second.t):
                    stops.update(s.ids)
            for end in (first.lo, first.hi):
                coverage, _ = plane.cols.support(first.t, second.t, end, 0.08 * width)
                if coverage >= 0.80:
                    closed.add(end < first.mid)
            # A single isolated stop is a marking. A transverse segment in
            # a vehicle outline (including a chamfered bumper) is evidence only.
            if len(interior) == 1 and interior == stops:
                ids.update(stops)
                interior.clear()
            regular = (plane.ppm or length >= 28) and 1.75 <= length / width <= 2.65
            marked = bool(stops) or tick_count >= 2 or 2 - 1e-8 <= length / width <= 2.45 + 1e-8
            if regular and not evidence and not marked and not closed:
                # For unusually wide or narrow empty bays require at least
                # four full pitches. Duplicate edges cannot add a pitch.
                positions = ((s.t - first.t) / width for s in match)
                slots = {round(t) for t in positions if abs(t - round(t)) <= 0.05}
                marked = any(all(start + k in slots for k in range(5)) for start in range(-3, 1))
            if not evidence and not (regular and len(closed) < 2 and marked):
                neighbors[first].append((second, width, region, ids, interior))
                neighbors[second].append((first, width, region, ids, interior))
                continue
            confirmed.extend(((first, width), (second, width)))
            geometry.interior.update(interior)
            for i in ids - interior:
                result.line_labels.setdefault(i, "parking_space")
            _record_parking_region(result, region, evidence or (("repeated_dividers", 0.72),))

    # Empty bays can lack supporting strokes. Extend only through a shared
    # divider at the measured pitch, never to an unrelated parallel row.
    while confirmed:
        divider, pitch = confirmed.pop()
        for other, width, region, ids, interior in neighbors.pop(divider, ()):
            if abs(width - pitch) > 0.10 * pitch or geometry.interior.intersection(other.ids):
                continue
            geometry.interior.update(interior)
            for i in ids - interior:
                result.line_labels.setdefault(i, "parking_space")
            _record_parking_region(result, region, (("repeated_dividers", 0.72),))
            confirmed.append((other, pitch))


def _parking_rows(views, available, arcs, circles, texts, scale, result):
    geometry = _ParkingGeometry(available, arcs, circles, texts)
    # The ten-degree stair tolerance is too wide for fitting both endpoints
    # of a parking row. Give each divider one frame so a slightly rotated row
    # cannot also emit overlapping regions in the main drawing frame.
    angles = defaultdict(list)
    for i, line in available:
        angle = math.atan2(line.y2 - line.y1, line.x2 - line.x1) % (math.pi / 2)
        if angle > math.radians(87.5):
            angle -= math.pi / 2
        angles[round(math.degrees(angle) / 5)].append((angle, i))
    covered = [pair[0].frame.theta_rad for pair in views]
    assigned = defaultdict(set)
    for group in sorted(angles.values(), key=len, reverse=True):
        angle = median(a for a, _ in group)
        error, k = min(((abs(math.remainder(angle - theta, math.pi / 2)), k)
                        for k, theta in enumerate(covered)), default=(math.inf, 0))
        # A one-degree skew already displaces a 100 px bumper by almost
        # a pixel at either end, enough to put it on the cell boundary.
        if len(group) >= 3 and error > math.radians(0.5):
            k = len(covered)
            covered.append(angle)
        assigned[k].update(i for _, i in group)
    for k, angle in enumerate(covered):
        if not assigned[k]:
            continue
        pair = views[k] if k < len(views) else _planes(DrawingFrame(angle), available, None, scale)
        for plane in pair:
            _parking(plane, geometry, result, assigned[k], ticks=k < len(views))
    for i in geometry.interior:
        if result.line_labels.get(i) == "parking_space":
            del result.line_labels[i]


def _hydrants(plane, labels, circles, blocked, result):
    if not labels:
        return
    for face in plane.rows.spans:
        if not 7 <= face.width <= (1.35 * plane.ppm if plane.ppm else 95):
            continue
        x, u, y = face.lo, face.hi, face.t
        w = face.width
        if not _near_label(labels, plane.world(face.mid, y), max(25, 1.6 * w)):
            continue
        tol = max(1.2, w * 0.05)
        for side in plane.cols.between(x - tol, x + tol):
            if not w / 4.5 <= side.width <= w / 1.25 or min(abs(side.lo - y), abs(side.hi - y)) > tol:
                continue
            box = x, side.lo, u, side.hi
            ids = _box_sides(plane, box, tol)
            if not ids or any(i in result.line_labels for i in ids):
                continue
            if not any(wall.width >= 1.4 * w and wall.lo <= u and wall.hi >= x
                       for edge in (side.lo, side.hi)
                       for wall in plane.rows.between(edge - 0.18 * w, edge + 0.18 * w)):
                continue
            symbols = [d for d in plane.slants if max(abs(a - b) for a, b in zip(d.box, box)) <= 2 * tol]
            if len({d.y < d.v for d in symbols}) > 1:
                continue
            rings = set()
            for i, circle in enumerate(circles):
                if i in blocked or i in result.circle_labels:
                    continue
                a, b = plane.frame.project_points((circle.cx, circle.cy))[0]
                if plane.swapped:
                    a, b = b, a
                if (0.14 * side.width <= circle.r <= 0.52 * side.width and x + circle.r <= a <= u - circle.r
                        and abs(b - side.mid) <= side.width * 0.25):
                    rings.add(i)
            if symbols or rings:
                ids.update(i for d in symbols for i in d.ids)
                result.line_labels.update(dict.fromkeys(ids, "fire_hydrant"))
                result.circle_labels.update(dict.fromkeys(rings, "fire_hydrant"))


def detect_circulation_and_misc(
    lines, arcs, circles, texts, frameset: FrameSet | None, artifacts=None, *,
    blocked_line_indices=None, blocked_circle_indices=None, structural_nodes=None,
    allowed_semantics=None, verified_door_count=0, probe: bool | None = None,
) -> CirculationResult:
    """Return independent claims without mutating geometry or relabeling locked indices."""
    result = CirculationResult()
    allowed = TARGET_SEMANTIC_SET if allowed_semantics is None else set(allowed_semantics)
    blocked = set() if blocked_line_indices is None else set(blocked_line_indices)
    blocked_circles = set() if blocked_circle_indices is None else set(blocked_circle_indices)
    available = [(getattr(line, "idx", i), line) for i, line in enumerate(lines)
                 if getattr(line, "idx", i) not in blocked and not getattr(line, "is_dashed", False)]
    ink = artifacts.ink_mask if artifacts is not None else None
    doors = [(item.cx, item.cy) for item in arcs if getattr(item, "semantic", None) in _DOORS
             or 65 <= getattr(item, "span_deg", 0) <= 115]
    doors.extend(((item.x1 + item.x2) / 2, (item.y1 + item.y2) / 2)
                 for item in lines if getattr(item, "semantic", None) in _DOORS)
    hydrants = [t for t in texts if t.confidence >= 0.8
                and re.fullmatch(r"(?:室内)?消火栓(?:箱)?|XHS", t.content.strip(), re.IGNORECASE)]
    if available and (allowed & {"stairs", "elevator", "fire_hydrant", "parking_space"} or probe is True):
        frames = frameset.frames if frameset is not None else (DrawingFrame(),)
        views = [_planes(f, available, ink, getattr(frameset, "scale", None)) for f in frames]
        if "stairs" in allowed or probe is True:
            for pair in views:
                for plane in pair:
                    _stairs(plane, result)
        for pair in views:
            if "elevator" in allowed or probe is True:
                _elevators(pair, result, doors, verified_door_count, arcs, artifacts)
            for plane in pair:
                if "fire_hydrant" in allowed and probe is not True:
                    _hydrants(plane, hydrants, circles, blocked_circles, result)
        if "parking_space" in allowed or probe is True:
            _parking_rows(views, available, arcs, circles, texts, getattr(frameset, "scale", None), result)
    if "drain" in allowed and circles and probe is not True:
        _drains(lines, arcs, circles, texts, artifacts, blocked_circles, structural_nodes, result)
    if probe is True:
        return CirculationResult(
            elevator_boxes=list(result.elevator_boxes),
            stair_boxes=list(result.stair_boxes),
            parking_regions=result.parking_regions,
            parking_evidence=result.parking_evidence,
        )
    return result
