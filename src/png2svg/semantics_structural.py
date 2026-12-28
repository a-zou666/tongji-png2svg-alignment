"""Local, orientation-independent structural evidence and interval ownership.

Points and unit vectors are complex numbers. Multiplying by u.conjugate()
projects onto a member's tangent and normal, so even neighboring frames can
have different rotations. All indices stay in input space until materialization.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import combinations, pairwise, product
from typing import Literal

import numpy as np
from scipy import ndimage

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .geometry import svg_arc_midpoint

__all__ = [
    "StructuralResult",
    "detect_structural_and_openings",
    "find_closed_cap_wall_edges",
]


@dataclass
class StructuralResult:
    """Line labels use output indices. Recovered ink has source index -1."""

    lines: list[LinePrimitive] = field(default_factory=list)
    index_map: list[int] = field(default_factory=list)
    line_labels: dict[int, str] = field(default_factory=dict)
    arc_labels: dict[int, str] = field(default_factory=dict)
    circle_labels: dict[int, str] = field(default_factory=dict)
    column_nodes: list[tuple[float, float, float]] = field(default_factory=list)
    recovered_circles: list[tuple[CirclePrimitive, str]] = field(default_factory=list)
    suppressed_line_indices: set[int] = field(default_factory=set)


_PATTERNS = {
    "foundation": re.compile(r"(?:JC|DJ|CT|TJ|FD|J)-?\d+[A-Za-z]?"),
    "concrete_column": re.compile(r"(?:KZ|Z|AZ|XZ|YBZ)-?\d+"),
    "steel_column": re.compile(r"(?:XZGK?Z|GK?Z)-?\d+"),
    "concrete_beam": re.compile(r"(?:WKL|KZL|JZL|KL|WL|LL|XL|DKL|L)-?\d+"),
    # Steel schedules occur both as the traditional XZGL/XZGKL forms and as
    # compact G4/G6 (sometimes followed by a concrete grade).  Keep the
    # numeric suffix requirement so an isolated grid bubble labelled ``G``
    # cannot seed a steel member.
    "steel_beam": re.compile(r"(?:XZ)?G(?:[XK]?L-?\d+|\d+(?:C\d+)?)"),
    "pile": re.compile(r"ZH-?\d+"),
    "rebar": re.compile(
        r"(?:[1-9]\d*\s*[ABCEΦØФ⌀]\s*[1-9]\d?|[ABCEΦØФ⌀]\s*[1-9]\d?\s*@\s*\d{2,3}(?!\d))"
    ),
}
_OPENING_CALLOUT = re.compile(r"(?:另详|洞口|上空)")
_WALL_EVIDENCE = re.compile(
    r"^(?:Q|JQ|YQ|NQ|剪力墙|墙|YBZ|GBZ|AZ)(?:\d|[-_/A-Z]|$)"
)
_PRIORITY = {name: rank for rank, name in enumerate((
    "steel_beam", "concrete_beam", "concrete_column", "steel_column",
    "pile", "foundation", "rebar", "opening",
))}


def _dot(a: complex, b: complex) -> float:
    return a.real * b.real + a.imag * b.imag


def _angle(a: complex, b: complex) -> float:
    return math.degrees(math.acos(min(1., abs(_dot(a, b)))))


def _unit(degrees: float) -> complex:
    angle = math.radians(degrees)
    return complex(math.cos(angle), math.sin(angle))


@dataclass(frozen=True, slots=True)
class _Segment:
    i: int
    a: complex
    b: complex
    u: complex
    length: float

    @classmethod
    def make(cls, a, b, i=-1):
        length = abs(b - a)
        return cls(i, a, b, (b - a) / length if length else 0j, length)

    @property
    def mid(self):
        return (self.a + self.b) * .5

    def local(self, p):
        return (p - self.a) * self.u.conjugate()

    def distance(self, p):
        q = self.local(p)
        return math.hypot(max(-q.real, q.real - self.length, 0), q.imag)


class _Grid:
    """Spatial index for segment intersections, endpoint chains and beam spans."""

    def __init__(self, segments, size):
        self.size = size
        self.cells = defaultdict(list)
        for s in segments:
            for key in self.keys(s.a, s.b, 0):
                self.cells[key].append(s.i)

    def keys(self, a, b, pad):
        if not all(math.isfinite(v) for v in (a.real, a.imag, b.real, b.imag, pad)):
            return
        # Tile long tilted segments as a chain of short bounding boxes.
        n = max(1, math.ceil(min(abs((b-a).real), abs((b-a).imag)) / self.size))
        step = (b - a) / n
        for j in range(n):
            p, q = a + j * step, a + (j + 1) * step
            x0 = math.floor((min(p.real, q.real) - pad) / self.size)
            x1 = math.floor((max(p.real, q.real) + pad) / self.size)
            y0 = math.floor((min(p.imag, q.imag) - pad) / self.size)
            y1 = math.floor((max(p.imag, q.imag) + pad) / self.size)
            yield from product(range(x0, x1 + 1), range(y0, y1 + 1))

    def query(self, a, b, pad):
        return {i for key in self.keys(a, b, pad) for i in self.cells.get(key, ())}


@dataclass(slots=True)
class _Edge:
    span: _Segment
    sources: list[_Segment]
    gaps: list[tuple[float, float]]
    coverage: float


@dataclass(slots=True, eq=False)
class _Box:
    center: complex
    u: complex
    w: float
    h: float
    edges: list[_Edge]
    solid: bool = False

    @property
    def short(self):
        return min(self.w, self.h)

    @property
    def long(self):
        return max(self.w, self.h)

    @property
    def ids(self):
        return {s.i for edge in self.edges for s in edge.sources}

    def distance(self, p):
        local = (p - self.center) * self.u.conjugate()
        return math.hypot(max(0, abs(local.real) - self.w/2), max(0, abs(local.imag) - self.h/2))

    def contains(self, inner):
        return all(self.distance(e.span.a) < 1e-6 for e in inner.edges)

    def extensions(self, eps):
        return {s.i for e in self.edges for s in e.sources
                if any(t < -eps or t > e.span.length + eps
                       for t in (e.span.local(s.a).real, e.span.local(s.b).real))}


@dataclass(frozen=True, slots=True)
class _Tag:
    point: complex
    u: complex
    height: float
    text: str = ""
    confidence: float = 1.0


def _frame_axes(frameset):
    primary = getattr(frameset, "primary", frameset)
    frames = getattr(frameset, "frames", (primary, *getattr(frameset, "secondary", ())))
    for frame in frames:
        if hasattr(frame, "theta_deg"):
            yield _unit(frame.theta_deg)
        elif hasattr(frame, "u"):
            yield complex(*frame.u)
        elif hasattr(frame, "cos_theta"):
            yield complex(frame.cos_theta, frame.sin_theta)


class _Drawing:
    def __init__(self, lines, texts, frameset, artifacts, blocked, allowed, structural, doors,
                 protected_regions=None, axis_bubble_regions=(), analysis_mode=None):
        if analysis_mode not in (None, "architectural", "structural", "hybrid"):
            raise ValueError("analysis_mode must be architectural, structural, hybrid, or None")
        self.lines = lines
        scale = getattr(frameset, "scale", None)
        self.k = float(getattr(scale, "geometry_factor", getattr(frameset, "_canvas_factor", 1.)))
        if not math.isfinite(self.k) or self.k <= 0:
            raise ValueError("geometry_factor must be positive and finite")
        col_range = getattr(scale, "col_size_range", None)
        self.column_modulus = (
            .5 * (float(col_range[0]) + float(col_range[1]))
            if col_range and len(col_range) == 2 else 8 * self.k
        )
        self.eps = max(1., 1.8 * self.k)
        self.axes = tuple(_frame_axes(frameset)) or (1+0j,)
        self.mask = None if (artifacts is None or getattr(artifacts, "ink_mask", None) is None) else np.asarray(artifacts.ink_mask, dtype=bool)
        self.texts = tuple(texts)
        self.trace_mask = None
        self.segs = [_Segment.make(complex(l.x1, l.y1), complex(l.x2, l.y2), i)
                     for i, l in enumerate(lines)]
        self.grid = _Grid(self.segs, 48 * self.k)
        self.blocked = set(blocked or ()) | {s.i for s in self.segs
                                             if lines[s.i].is_dashed or s.length < 1e-6}
        self.allowed = set(_PRIORITY) if allowed is None else set(allowed)
        self.analysis_mode = analysis_mode
        self.architectural = analysis_mode == "architectural"
        self.structural_only = structural or analysis_mode == "structural"
        self.structural = self.structural_only or analysis_mode == "hybrid"
        self.doors = doors
        self.protected_regions = tuple(
            (min(float(x0), float(x1)), min(float(y0), float(y1)),
             max(float(x0), float(x1)), max(float(y0), float(y1)), str(kind))
            for x0, y0, x1, y1, kind in (protected_regions or ())
        )
        self.axis_bubble_regions = tuple(
            (float(x), float(y), float(radius)) for x, y, radius in axis_bubble_regions
        )
        canvas = getattr(frameset, "_canvas_factor", None)
        if artifacts is not None:
            extent = max(artifacts.width, artifacts.height)
        elif canvas is not None:
            extent = 4120 * canvas
        else:
            extent = max((max(l.x1, l.x2, l.y1, l.y2) for l in lines), default=0)
        self.full = extent >= 2500
        self.floor_plan = self.full and doors >= 2
        self.footing_plan = False
        self.tags = defaultdict(list)
        self.opening_callouts = []
        self.wall_evidence = False
        for t in texts:
            name = "".join(unicodedata.normalize("NFKC", t.content).upper().split()).replace("−", "-")
            # The word recognizer sometimes substitutes 2 for the final Z.
            # Require the original glyphs to confirm the steel section prefix.
            if name.startswith("XZGK2"):
                glyphs = "".join(g[0] for g in getattr(t, "glyph_placements", ())).upper()
                if glyphs == "XZGKZ" + name[5:]:
                    name = glyphs
            tag = _Tag(complex(t.x, t.y), _unit(t.rotate_deg),
                       max(4 * self.k, t.font_size), name, getattr(t, "confidence", 1.0))
            if _WALL_EVIDENCE.match(name) or any(word in name for word in ("暗柱", "端柱", "扶壁")):
                self.wall_evidence = True
            for kind, pattern in _PATTERNS.items():
                if pattern.fullmatch(name):
                    self.tags[kind].append(tag)
                    break
            else:
                if _OPENING_CALLOUT.search(name):
                    self.opening_callouts.append(tag)
        self.claims = defaultdict(list)
        self.recovered = {}
        self.frame_edges = {}
        self.result = StructuralResult()
        self.protected = set(self.blocked)
        self.joints = defaultdict(list)
        self.crossings = defaultdict(dict)
        self._connect()

    @staticmethod
    def _inside_region(point, region):
        x0, y0, x1, y1, _ = region
        return x0 <= point.real <= x1 and y0 <= point.imag <= y1

    def geometry_protected(self, center, radius=0., points=()):
        """Return whether a column-like candidate belongs to reserved ink.

        Candidate samples make the area threshold independent of primitive type.
        The center test remains decisive for small circles and axis bubbles.
        """
        center = complex(center)
        if any(abs(center-complex(x, y)) <= max(r * 1.15, r + 3.0)
               for x, y, r in self.axis_bubble_regions):
            return True
        if not self.protected_regions:
            return False
        samples = [center, *(complex(point) for point in points)]
        if radius > 0:
            # A small, deterministic disk stencil estimates the covered area.
            for y in np.linspace(-radius, radius, 7):
                for x in np.linspace(-radius, radius, 7):
                    if x*x + y*y <= radius*radius:
                        samples.append(center + complex(x, y))
        for region in self.protected_regions:
            if (self.structural and self.doors < 2
                    and self._protected_region_candidate_exempt(center, radius, points, region)):
                continue
            if self._inside_region(center, region):
                return True
            if len(samples) > 1 and sum(self._inside_region(point, region)
                                       for point in samples) / len(samples) >= .5:
                return True
        return False

    def _protected_region_candidate_exempt(self, center, radius, points, region):
        """Allow evidenced structural columns through a provisional rectangle.

        Axis bubbles are handled before this method and therefore remain hard
        exclusions in every analysis mode.  Furniture table regions retain
        their protection when the candidate has the same round footprint.
        """
        center = complex(center)
        extent = max([float(radius), *(abs(complex(point) - center) for point in points)], default=0.)
        for kind in self.tags["concrete_column"] + self.tags["steel_column"]:
            if abs(kind.point - center) <= max(3 * kind.height, extent + 2 * self.eps):
                return True
        kind = str(region[4]).lower()
        if "table" in kind and radius > 0:
            width = float(region[2]) - float(region[0])
            height = float(region[3]) - float(region[1])
            table_radius = .25 * (abs(width) + abs(height))
            if table_radius > 0 and .65 * table_radius <= radius <= 1.35 * table_radius:
                return False
        reach = max(2.5 * self.eps, extent + self.eps, 4 * self.k)
        nearby = [s for s in self.near(center, reach)
                  if s.i not in self.blocked and not self.lines[s.i].is_dashed
                  and s.length >= max(10 * self.k, 1.5 * max(extent, self.k))]
        axes = []
        ends = []
        for segment in nearby:
            local = segment.local(center)
            if abs(local.imag) > 1.25 * max(extent, self.k) + self.eps:
                continue
            if max(extent, self.k) < local.real < segment.length - max(extent, self.k):
                axes.append(segment)
            elif min(abs(center - segment.a), abs(center - segment.b)) <= reach:
                ends.append(segment)
        return any(_angle(first.u, second.u) >= 55
                   for first, second in combinations((*axes, *ends), 2))

    def box_protected(self, box):
        points = []
        for real in np.linspace(-box.w/2, box.w/2, 7):
            for imag in np.linspace(-box.h/2, box.h/2, 7):
                points.append(box.center + box.u * complex(real, imag))
        return self.geometry_protected(box.center, points=points)

    def segment_protected(self, segment, a=None, b=None):
        a = segment.a if a is None else complex(a)
        b = segment.b if b is None else complex(b)
        points = [a + (b-a)*fraction for fraction in np.linspace(.05, .95, 21)]
        center = (a + b) / 2
        radius = abs(b-a) / 2
        if any(abs(point-complex(x, y)) <= max(r * 1.15, r + 3.0)
               for x, y, r in self.axis_bubble_regions
               for point in points):
            return True
        return any(self._inside_region(point, region)
                   and not (self.structural and self.doors < 2
                            and self._protected_region_candidate_exempt(center, radius, (), region))
                   for region in self.protected_regions
                   for point in points)

    @property
    def generic_beams(self):
        return not self.floor_plan and not self.footing_plan

    @property
    def suppress_unlabelled_steel_guesses(self):
        """Require explicit steel text before guessing isolated full-sheet steel.

        Legacy callers without an explicit analysis mode retain their geometry
        only behavior.  Explicit large-sheet structural or hybrid analysis must
        have at least one steel callout before promoting isolated members.
        """
        return (self.full and self.analysis_mode is not None
                and not self.tags["steel_beam"] and not self.tags["steel_column"])

    def near(self, p, radius):
        for i in sorted(self.grid.query(p, p, radius)):
            s = self.segs[i]
            if s.length and s.distance(p) <= radius:
                yield s

    def _connect(self):
        """Keep endpoint adjacency distinct from intersections of merged lines."""
        for s in self.segs:
            if s.i in self.blocked:
                continue
            for i in sorted(self.grid.query(s.a, s.b, self.eps)):
                if i <= s.i or i in self.blocked:
                    continue
                t = self.segs[i]
                for a, b in product((s.a, s.b), (t.a, t.b)):
                    if abs(a-b) <= min(self.eps, .42 * min(s.length, t.length)):
                        self.joints[s.i, a].append((t, t.b if b == t.a else t.a))
                        self.joints[i, b].append((s, s.b if a == s.a else s.a))
                if abs(_dot(s.u, t.u)) > .105:
                    continue
                d = s.local(t.a)
                v = t.u * s.u.conjugate()
                y = -d.imag / v.imag
                x = d.real + y * v.real
                if (-self.eps <= x <= s.length + self.eps and
                        -self.eps <= y <= t.length + self.eps):
                    self.crossings[s.i][i] = x
                    self.crossings[i][s.i] = y

    def ink(self, a, b, trim=0.):
        delta = b-a
        n = max(3, math.ceil(abs(delta) * (1-2*trim) / .75))
        centers = a + np.linspace(trim, 1-trim, n) * delta
        normal = 1j * delta / abs(delta)
        radius = max(.8, self.k)
        samples = centers[:, None] + normal * np.linspace(-radius, radius, 2*math.ceil(radius)+1)
        x, y = np.rint(samples.real).astype(int), np.rint(samples.imag).astype(int)
        h, w = self.mask.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return (self.mask[y.clip(0, h-1), x.clip(0, w-1)] & valid).any(axis=1).mean()

    def edge(self, a, b):
        span = _Segment.make(a, b)
        sources, intervals = [], []
        for i in sorted(self.grid.query(a, b, self.eps)):
            s = self.segs[i]
            if abs(_dot(s.u, span.u)) < .996 or self.lines[i].is_dashed:
                continue
            p, q = span.local(s.a), span.local(s.b)
            lo, hi = max(0., min(p.real, q.real)), min(span.length, max(p.real, q.real))
            if hi-lo < min(self.eps, .2 * span.length):
                continue
            if max(s.distance(a + span.u*x) for x in (lo, hi)) > self.eps:
                continue
            sources.append(s)
            intervals.append((lo, hi))
        end, gaps = 0., []
        for lo, hi in sorted(intervals):
            if lo > end:
                gaps.append((end, lo))
            end = max(end, hi)
        if end < span.length:
            gaps.append((end, span.length))
        return _Edge(span, sources, gaps, 1 - sum(y-x for x, y in gaps)/span.length)

    def box(self, a, b, u, threshold, solid=False):
        """a,b are opposite corners. The sign of each extent is immaterial."""
        side = u * _dot(b-a, u)
        corners = (a, a+side, b, b-side)
        edges = []
        for p, q in zip(corners, corners[1:] + corners[:1]):
            e = self.edge(p, q)
            if self.mask is None:
                if e.coverage + 1e-8 < threshold:
                    return None
            elif self.ink(p, q) < threshold:
                return None
            edges.append(e)
        return _Box((a+b)/2, u, abs(side), abs(b-a-side), edges, solid)

    def claim(self, s, kind, a=None, b=None):
        if s.i in self.blocked:
            return
        if kind in {"concrete_column", "steel_column"} and self.segment_protected(s, a, b):
            return
        lo, hi = 0., s.length
        if a is not None:
            lo, hi = sorted((s.local(a).real, s.local(b).real))
            lo, hi = max(0., lo), min(s.length, hi)
        if hi - lo > 1e-6:
            self.claims[s.i].append((lo, hi, kind))

    def gap_key(self, a, b):
        return tuple(sorted((round(z.real/self.eps), round(z.imag/self.eps)) for z in (a, b)))

    def claim_edge(self, edge, kind):
        s = edge.span
        for t in edge.sources:
            self.claim(t, kind, s.a, s.b)
        if kind == "steel_column" and edge.sources:
            return
        if self.mask is None or kind not in self.allowed:
            return
        for lo, hi in edge.gaps:
            if hi-lo <= self.eps:
                continue
            a, b = s.a + s.u * lo, s.a + s.u * hi
            # Short sloping returns can lose one end sample to pixel rounding.
            threshold = {"opening": .78, "rebar": .80}.get(kind, .85)
            if self.ink(a, b) < threshold:
                continue
            key = self.gap_key(a, b)
            if key not in self.recovered or _PRIORITY[kind] > _PRIORITY[self.recovered[key][1]]:
                self.recovered[key] = (LinePrimitive(a.real, a.imag, b.real, b.imag), kind)

    def claim_box(self, box, kind):
        for edge in box.edges:
            self.claim_edge(edge, kind)

    def materialize(self):
        out = self.result

        def append(line, idx, kind):
            if kind in self.allowed:
                out.line_labels[len(out.lines)] = kind
            out.lines.append(line)
            out.index_map.append(idx)

        absorbed = {i for _, _, others in self.frame_edges.values() for i in others}
        for s, line in zip(self.segs, self.lines):
            if s.i in absorbed:
                continue
            if s.i in self.frame_edges:
                edge, kind, _ = self.frame_edges[s.i]
                append(edge, s.i, kind)
                continue
            claims = self.claims.get(s.i)
            if not claims:
                append(line, s.i, None)
                continue
            cuts = sorted({0., s.length, *(x for lo, hi, _ in claims for x in (lo, hi))})
            pieces = []
            for a, b in pairwise(cuts):
                # Projecting a shared endpoint twice can leave a roundoff
                # sliver. Ignore it before coalescing adjacent equal labels.
                if b-a <= 1e-7:
                    continue
                kind = max((k for lo, hi, k in claims if lo <= a and hi >= b),
                           key=_PRIORITY.get, default=None)
                if kind not in self.allowed:
                    kind = None
                if pieces and pieces[-1][2] == kind:
                    a = pieces.pop()[0]
                pieces.append((a, b, kind))
            for lo, hi, kind in pieces:
                if len(pieces) == 1:
                    append(line, s.i, kind)
                else:
                    a, b = s.a + s.u*lo, s.a + s.u*hi
                    append(replace(line, x1=a.real, y1=a.imag, x2=b.real, y2=b.imag), s.i, kind)
        for line, kind in self.recovered.values():
            append(line, -1, kind)
        return out


def _elevator_match(box, elevator_boxes, eps):
    corners = [e.span.a for e in box.edges]
    bounds = (min(z.real for z in corners), min(z.imag for z in corners),
              max(z.real for z in corners), max(z.imag for z in corners))
    for item in elevator_boxes:
        if hasattr(item, "x0"):
            other = item.x0, item.y0, item.x1, item.y1
        elif hasattr(item, "bbox"):
            other = item.bbox
        else:
            other = item
        if all(abs(x-y) <= max(3*eps, .1*box.short) for x, y in zip(bounds, other, strict=True)):
            return True
    return False


def _opening_paths(d):
    """Trace corner-to-corner paths, including straight diagonals split at an X."""
    for s in d.segs:
        if s.i in d.blocked or s.i in d.claims or s.length < 2*d.k:
            continue
        yield s.a, None, s.b, (s,)
        for joint, a in ((s.a, s.b), (s.b, s.a)):
            for t, b in d.joints[s.i, joint]:
                if t.i <= s.i:
                    continue
                bend = (joint + (t.a if b == t.b else t.b)) / 2
                if abs(b-a) < 6*d.k:
                    continue
                pos = (bend-a)/(b-a)
                if not 0 < pos.real < 1:
                    continue
                error = abs(pos.imag)*abs(b-a)
                if error < d.eps and _angle(s.u, t.u) <= 5:
                    yield a, None, b, (s, t)
                elif error >= 1.5*d.k and _angle(s.u, t.u) >= 8:
                    yield a, bend, b, (s, t)


def _scale_value(frameset) -> float:
    """Read the detector scale without depending on a particular FrameSet type."""
    if frameset is None:
        return 1.0
    scale = getattr(frameset, "scale", None)
    value = getattr(scale, "geometry_factor", getattr(frameset, "_canvas_factor", 1.0))
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 1.0
    return value if math.isfinite(value) and value > 0 else 1.0


def _wall_pair_geometry(a, b, tolerance=2.5):
    """Return longitudinal overlap, gap and the pair's local coordinates."""
    if _angle(a.u, b.u) > 4.5:
        return None
    u = a.u
    normal = 1j * u
    a0, a1 = sorted((0.0, a.length))
    bcoords = [(p - a.a) * u.conjugate() for p in (b.a, b.b)]
    b0, b1 = sorted((p.real for p in bcoords))
    overlap = min(a1, b1) - max(a0, b0)
    if overlap <= 0:
        return None
    offset = sum(((p - a.a) * normal.conjugate()).real for p in (b.a, b.b)) / 2
    drift = max(abs(((p - a.a) * normal.conjugate()).real - offset) for p in (b.a, b.b))
    if drift > tolerance:
        return None
    gap = abs(offset)
    if gap <= 0:
        return None
    return overlap / min(a.length, b.length), gap, (max(a0, b0), min(a1, b1)), u, normal, offset


def _closed_cap_wall_edges(
    segments: list[_Segment],
    mask=None,
    *,
    k: float = 1.0,
    blocked=frozenset(),
) -> frozenset[int]:
    """Find finite, hollow double rails with a cap at each end.

    The test intentionally operates on source segments only. A capped ribbon is
    reserved from beam ownership, while its lines remain available to the wall
    detector that runs after structural ownership.
    """
    active = [s for s in segments if s.i not in blocked and s.length >= 4 * k]
    if len(active) < 4:
        return frozenset()
    eps = max(1.5 * k, 1.0)
    grid = _Grid(active, max(64.0, 32.0 * k))
    by_id = {s.i: s for s in active}
    order = {s.i: idx for idx, s in enumerate(active)}
    result: set[int] = set()

    def nearby_pairs():
        # At any shared longitudinal coordinate the gap can grow by at most
        # the 2.5 * eps endpoint drift allowed by _wall_pair_geometry.
        pad_pair = 26.0 * k + 3.5 * eps
        for idx_a, a in enumerate(active):
            later = (nid for nid in grid.query(a.a, a.b, pad_pair) if order[nid] > idx_a)
            for nid in sorted(later, key=order.__getitem__):
                yield a, by_id[nid]

    def cap_for(x, rail, other, side):
        p_cap = rail.a + rail.u * x
        gap = abs(other["offset"])
        along_tol = max(2.5 * eps, .10 * gap)
        pad_cap = 3.0 * gap + 6.0 * k + along_tol + 2.0 * eps
        normal = 1j * rail.u
        rlo, rhi = sorted((0.0, other["offset"]))
        for nid in sorted(grid.query(p_cap, p_cap, pad_cap), key=order.__getitem__):
            cap = by_id[nid]
            if cap.i in (rail.i, other["segment"].i):
                continue
            if _angle(cap.u, rail.u) < 82:
                continue
            along = (cap.mid - rail.a) * rail.u.conjugate()
            if abs(along.real - x) > along_tol:
                continue
            values = [((p - rail.a) * normal.conjugate()).real for p in (cap.a, cap.b)]
            lo, hi = sorted(values)
            # A cap must bridge the two rails, with only a small overhang.
            if hi - lo < .68 * gap or lo > rlo + 2 * eps or hi < rhi - 2 * eps:
                continue
            if hi - lo > 2.8 * gap + 6 * k:
                continue
            return cap
        return None

    # Continuation checks constrain the midpoint offset. At x a tilted
    # segment can deviate further by up to half its length times sin(4.5°).
    max_drift = .5 * max(s.length for s in active) * math.sin(math.radians(4.5))
    pad_cont = max(4.0 * eps + 2.0 * k, 2.5 * eps + max_drift)

    def has_continuation(rail, x, toward):
        # A straight rail that survives past the cap is the defining negative
        # control for an open-span framing beam.
        normal = 1j * rail.u
        rail_offset = ((rail.mid - rail.a) * normal.conjugate()).real
        p_end = rail.a + rail.u * x + normal * rail_offset
        for nid in grid.query(p_end, p_end, pad_cont):
            other = by_id[nid]
            if other.i == rail.i or _angle(other.u, rail.u) > 4.5:
                continue
            offset = ((other.mid - rail.a) * normal.conjugate()).real
            if abs(offset - rail_offset) > 2.5 * eps:
                continue
            lo, hi = sorted(((p - rail.a) * rail.u.conjugate()).real for p in (other.a, other.b))
            if toward < 0 and lo < x - 2 * eps and hi > x + eps:
                return True
            if toward > 0 and lo < x - eps and hi > x + 2 * eps:
                return True
        return False

    for a, b in nearby_pairs():
        geometry = _wall_pair_geometry(a, b, 2.5 * eps)
        if geometry is None:
            continue
        overlap_ratio, gap, (lo, hi), u, normal, offset = geometry
        if not (overlap_ratio >= .72 and 4 * k <= gap <= 26 * k and
                hi - lo >= max(4 * gap, 16 * k)):
            continue
        other = {"offset": offset, "segment": b}
        left = cap_for(lo, a, other, -1)
        right = cap_for(hi, a, other, 1)
        if left is None or right is None or left.i == right.i:
            continue
        if has_continuation(a, lo, -1) or has_continuation(a, hi, 1):
            continue
        # Check the second rail as well, using its own longitudinal limits.
        bcoords = sorted(((p - a.a) * u.conjugate()).real for p in (b.a, b.b))
        if has_continuation(b, bcoords[0], -1) or has_continuation(b, bcoords[1], 1):
            continue
        if mask is not None:
            h, w = mask.shape
            samples = []
            overlap_length = hi - lo
            for x in np.linspace(lo + .12 * overlap_length, hi - .12 * overlap_length, 13):
                for fraction in (.22, .5, .78):
                    p = a.a + u * x + normal * (fraction * offset)
                    ix, iy = int(round(p.real)), int(round(p.imag))
                    if 0 <= ix < w and 0 <= iy < h:
                        samples.append(bool(mask[iy, ix]))
            if samples and sum(samples) / len(samples) > .42:
                continue
        result.update((a.i, b.i, left.i, right.i))
    return frozenset(result)


def find_closed_cap_wall_edges(
    lines,
    frameset=None,
    artifacts=None,
    *,
    blocked_line_indices=None,
) -> frozenset[int]:
    """Return source line indices belonging to closed-cap hollow wall ribbons.

    This read-only helper accepts either detector inputs or an internal drawing
    object, which keeps focused geometry tests independent of the full pipeline.
    """
    if isinstance(lines, _Drawing):
        d = lines
        return _closed_cap_wall_edges(d.segs, d.mask, k=d.k, blocked=d.blocked)
    segments = [_Segment.make(complex(line.x1, line.y1), complex(line.x2, line.y2), i)
                for i, line in enumerate(lines)]
    mask = None if (artifacts is None or getattr(artifacts, "ink_mask", None) is None) else np.asarray(artifacts.ink_mask, dtype=bool)
    return _closed_cap_wall_edges(
        segments,
        mask,
        k=_scale_value(frameset),
        blocked=set(blocked_line_indices or ()),
    )


def _point_in_polygon(point, polygon):
    inside = False
    x, y = point.real, point.imag
    for a, b in pairwise((*polygon, polygon[0])):
        if (a.imag > y) != (b.imag > y):
            crossing = (b.real - a.real) * (y - a.imag) / (b.imag - a.imag) + a.real
            if x < crossing:
                inside = not inside
    return inside


def _polygon_cycles(d):
    """Walk local faces of the endpoint graph, once per directed edge."""
    tol = max(1.5 * d.eps, 1.5 * d.k)
    nodes: list[complex] = []
    cells = defaultdict(list)
    adjacency = defaultdict(dict)

    def node_for(point):
        x, y = math.floor(point.real / tol), math.floor(point.imag / tol)
        # Keep the first matching endpoint even across cell boundaries.
        match = min((i for u in range(x-1, x+2) for v in range(y-1, y+2)
                     for i in cells.get((u, v), ()) if abs(point-nodes[i]) <= tol),
                    default=None)
        if match is not None:
            return match
        cells[x, y].append(len(nodes))
        nodes.append(point)
        return len(nodes) - 1

    for s in d.segs:
        if s.i in d.blocked or s.i in d.claims or d.lines[s.i].is_dashed or s.length < 1.35 * d.k:
            continue
        a, b = node_for(s.a), node_for(s.b)
        if a != b:
            adjacency[a].setdefault(b, s.i)
            adjacency[b].setdefault(a, s.i)

    # At each junction take the next clockwise edge relative to the incoming
    # edge's reverse. This is a permutation, so chains close without branching
    # into exponentially many walks on a segmented beam grid.
    successor = {}
    for node, neighbors in adjacency.items():
        p = nodes[node]
        order = sorted(neighbors, key=lambda i: math.atan2((nodes[i]-p).imag, (nodes[i]-p).real))
        for j, prev in enumerate(order):
            successor[prev, node] = (node, order[j-1])

    bounded_edges = set()
    exterior = []
    for start in tuple(successor):
        if start not in successor:
            continue
        edge = start
        path = []
        while True:
            path.append(edge[0])
            edge = successor.pop(edge)
            if edge == start:
                break
        if not 3 <= len(path) <= 18 or len(set(path)) != len(path):
            continue
        pairs = list(pairwise((*path, path[0])))
        ids = frozenset(adjacency[a][b] for a, b in pairs)
        area = .5 * sum((nodes[a].conjugate() * nodes[b]).imag for a, b in pairs)
        if abs(area) < 16 * d.k * d.k:
            continue
        points = [nodes[i] for i in path]
        if area > 0:
            bounded_edges.update(ids)
            yield ids, points
        else:
            exterior.append((ids, points))

    # Unsplit X marks can leave only the reverse walk around an isolated
    # rim. Never use a grid's outer boundary in place of its individual cells.
    for ids, points in exterior:
        if ids.isdisjoint(bounded_edges):
            yield ids, points


def _polygon_void_strength(d, points):
    if d.mask is None:
        return None
    xs = [p.real for p in points]
    ys = [p.imag for p in points]
    x0, x1 = max(0, int(math.floor(min(xs)))), min(d.mask.shape[1] - 1, int(math.ceil(max(xs))))
    y0, y1 = max(0, int(math.floor(min(ys)))), min(d.mask.shape[0] - 1, int(math.ceil(max(ys))))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    samples = []
    for y in np.linspace(y0 + .1 * (y1-y0), y1 - .1 * (y1-y0), 9):
        for x in np.linspace(x0 + .1 * (x1-x0), x1 - .1 * (x1-x0), 9):
            p = complex(x, y)
            if _point_in_polygon(p, points):
                samples.append(bool(d.mask[int(round(y)), int(round(x))]))
    return (sum(samples) / len(samples)) if samples else 1.0


def _polygon_opening_evidence(d, points, edge_ids):
    """Require void-like evidence in addition to a closed contour."""
    center = sum(points, 0j) / len(points)
    xs = [p.real for p in points]
    ys = [p.imag for p in points]
    pad = max(3 * d.k, .08 * max(max(xs)-min(xs), max(ys)-min(ys)))
    callout = any(_point_in_polygon(t.point, points) or abs(t.point-center) <= pad
                  for t in d.opening_callouts)
    diameter = math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    def perimeter_distance(point):
        return min(
            _Segment.make(a, b).distance(point)
            for a, b in pairwise((*points, points[0]))
        )

    def proper_crossing(a, b):
        r, s = a.b - a.a, b.b - b.a
        cross = (r.conjugate() * s).imag
        if abs(cross) <= 1e-9:
            return None
        q = b.a - a.a
        t = (q.conjugate() * s).imag / cross
        u = (q.conjugate() * r).imag / cross
        if 0 < t < 1 and 0 < u < 1:
            return a.a + t * r
        return None

    # Apply the full-sheet minimum span before admitting a tiny crossed glyph.
    if d.full and not callout and diameter < 24 * d.k:
        return False, None
    if callout:
        return True, _polygon_void_strength(d, points)
    midpoint = complex(min(xs) + max(xs), min(ys) + max(ys)) / 2
    interior = [s for s in d.near(midpoint, diameter / 2 + d.eps)
                if s.i not in edge_ids and s.i not in d.blocked
                and s.length >= max(1.5 * d.k, .72 * diameter)
                and _point_in_polygon(s.mid, points)]
    for a, b in combinations(interior, 2):
        if _angle(a.u, b.u) < 18:
            continue
        crossing = proper_crossing(a, b)
        if crossing is None or abs(crossing - center) > .28 * diameter:
            continue
        if not _point_in_polygon(crossing, points):
            continue
        if all(perimeter_distance(endpoint) <= 2.5 * d.eps
               for segment in (a, b) for endpoint in (segment.a, segment.b)):
            return True, _polygon_void_strength(d, points)
    return False, None


def _polygonal_openings(d, elevator_boxes):
    accepted = set()
    for edge_ids, points in _polygon_cycles(d):
        center = sum(points, 0j) / len(points)
        if any(
            hasattr(item, "x0") and item.x0 - d.eps <= center.real <= item.x1 + d.eps
            and item.y0 - d.eps <= center.imag <= item.y1 + d.eps
            or hasattr(item, "bbox") and item.bbox[0] - d.eps <= center.real <= item.bbox[2] + d.eps
            and item.bbox[1] - d.eps <= center.imag <= item.bbox[3] + d.eps
            or isinstance(item, (tuple, list)) and len(item) == 4
            and item[0] - d.eps <= center.real <= item[2] + d.eps
            and item[1] - d.eps <= center.imag <= item[3] + d.eps
            for item in elevator_boxes
        ):
            continue
        evidence, void = _polygon_opening_evidence(d, points, edge_ids)
        if not evidence:
            continue
        if void is not None and void > .48:
            continue
        if edge_ids & accepted:
            continue
        for i in edge_ids:
            d.claim(d.segs[i], "opening")
        # X-crossed slab contours often consist entirely of short chords. Own
        # interior evidence too, while leaving unrelated room/grid lines free.
        for s in d.segs:
            if s.i in edge_ids or s.i in d.blocked or s.i in d.claims:
                continue
            if _point_in_polygon(s.mid, points) and s.length >= 1.5 * d.k:
                if any(_angle(s.u, edge.u) >= 18 for edge in (d.segs[i] for i in edge_ids)):
                    d.claim(s, "opening")
        accepted.update(edge_ids)


def _snap_corner(d, p, u, limit):
    """Allow a diagonal to stop a few pixels before the actual rim junction."""
    candidates = []
    for side in d.near(p, limit):
        if _angle(side.u, u) > 5:
            continue
        for i, offset in d.crossings[side.i].items():
            corner = side.a + side.u*offset
            if abs(p-corner) <= limit and _angle(d.segs[i].u, u) >= 85:
                candidates.append(corner)
    return min(candidates, key=lambda q: abs(q-p), default=p)


def _openings(d, elevator_boxes):
    if d.opening_callouts or (d.structural and d.doors == 0):
        _polygonal_openings(d, elevator_boxes)
    reserved = set()
    visited = set()
    for start, bend, end, path in _opening_paths(d):
        if abs(end-start) < (26 if d.full else 6)*d.k:
            continue
        sides = [s for p in (start, end) for s in d.near(p, d.eps)
                 if s not in path and not d.lines[s.i].is_dashed]
        axes = [s.u for s in sides]
        if d.mask is not None or axes:
            axes.extend(d.axes)
        tried = []
        for u in axes:
            if any(abs(_dot(u**2, v**2)) > .9994 for v in tried):
                continue
            tried.append(u)
            a, b = start, end
            delta = (b-a)*u.conjugate()
            short, long = sorted((abs(delta.real), abs(delta.imag)))
            if d.full and (short < max(12., 15*d.k) or long < 24*d.k or long > 12*short):
                continue
            if short < 4.5*d.k or long > 22*short:
                continue
            if bend is not None:
                limit = min(3*d.eps, .17*short)
                a, b = (_snap_corner(d, p, u, limit) for p in (start, end))
                delta = (b-a)*u.conjugate()
                k = (bend-a)*u.conjugate()
                x, y = k.real/delta.real, k.imag/delta.imag
                if d.full and (min(x, y, 1-x, 1-y)*short < d.k
                               or min(abs(bend-a), abs(bend-b)) < 8*d.k):
                    continue
                if not (0 < x < 1 and 0 < y < 1 and abs(x-y) > .08):
                    continue
            # Discard ordinary elbows before doing any pixel sampling.
            if (d.mask is None or sides) and not any(
                    _angle(s.u, u) < 5 or _angle(s.u, u) > 85 for s in sides):
                continue
            key = (a, b, bend, u)
            if key in visited:
                continue
            visited.add(key)
            if d.mask is not None:
                if bend is not None:
                    strength = min(d.ink(start, bend, .14), d.ink(bend, end, .14))
                    if strength < .80 or strength <= d.ink(a, b, .14) + .15:
                        continue
                elif d.ink(a, b, .14) < .80:
                    continue
            elif bend is not None and d.edge(a, b).coverage >= .85:
                continue
            box = d.box(a, b, u, .78)
            if box is None:
                continue
            if bend is None:
                # On tiny glyphs a single stroke can supply both a side and
                # the supposed diagonal. Require distinct corner evidence.
                side_count = sum(e.coverage >= .65 for e in box.edges)
                if side_count < 2 or (short < 12*d.k and side_count < 4):
                    continue
                other = d.edge(box.edges[1].span.a, box.edges[3].span.a)
                crossed = other.coverage >= .85
                if d.mask is not None:
                    crossed = d.ink(other.span.a, other.span.b, .14) >= (.88 if d.full else .80)
                    if not crossed and side_count < 3:
                        continue
                elevator = _elevator_match(box, elevator_boxes, d.eps)
                if crossed or elevator:
                    reserved.update(box.ids)
                    reserved.update(s.i for s in path)
                    reserved.update(s.i for s in other.sources)
                if elevator:
                    break
                framing = (d.structural or len(box.extensions(d.eps)) >= 2
                           or any(box.distance(t.point) < 3*t.height
                                  for name in ("concrete_beam", "steel_beam") for t in d.tags[name]))
                if crossed:
                    if long/short < 1.38 and not (framing and d.doors == 0):
                        break
                    d.claim_edge(other, "opening")
                elif d.full or not framing:
                    break
            d.claim_box(box, "opening")
            for s in path:
                d.claim(s, "opening")
            break
    # A rejected shaft must not become a column or a beam.
    d.protected.update(reserved - d.claims.keys())
    if d.full and d.mask is not None:
        _interrupted_openings(d, elevator_boxes)


def _rim_corners(d, p, direction, u, reach):
    """Find a real orthogonal junction, including blocked grid context."""
    rows, cols = [], []
    for s in d.near(p, reach+3*d.eps):
        if s.length < 14*d.k:
            continue
        z = (s.mid-p)*u.conjugate()
        if _angle(s.u, u) <= 4:
            rows.append((s, z.imag))
        elif _angle(s.u, u) >= 86:
            cols.append((s, z.real))
    options = []
    for (row, y), (col, x) in product(rows, cols):
        corner = p + complex(x, y)*u
        z = (corner-p)*direction.conjugate()
        if not (-3*d.eps <= z.real <= reach and abs(z.imag) <= 2*d.eps+.045*abs(z.real)):
            continue
        if max(row.distance(corner), col.distance(corner)) <= 4*d.eps:
            options.append((abs(z.imag) + .045*abs(z.real), corner))
    for _, corner in sorted(options, key=lambda item: item[0])[:5]:
        yield corner


def _crossed_bays(d, u, obliques, elevator_boxes):
    """Rejoin separated diagonal fragments across an X and verify both chords."""
    for s, t in combinations(obliques, 2):
        if min(s.length, t.length) < 22*d.k or _angle(s.u, t.u) > 6:
            continue
        z = s.local(t.mid)
        if abs(z.imag) > 4*d.eps or abs(z.real) > 500*d.k:
            continue
        start, end = sorted((s.a, s.b, t.a, t.b), key=lambda p: s.local(p).real)[::3]
        if abs(end-start) < max(s.length, t.length)+12*d.k:
            continue
        left = _rim_corners(d, start, -s.u, u, 35*d.k)
        right = _rim_corners(d, end, s.u, u, 35*d.k)
        for a, b in product(left, right):
            side = _dot(b-a, u)*u
            short, long = sorted((abs(side), abs(b-a-side)))
            if short < 20*d.k or long > 9*short:
                continue
            if min(d.ink(a, b, .06), d.ink(a+side, b-side, .06)) < .84:
                continue
            box = d.box(a, b, u, .80)
            if box is None or _elevator_match(box, elevator_boxes, d.eps):
                continue
            d.claim_box(box, "opening")
            d.claim_edge(d.edge(a, b), "opening")
            d.claim_edge(d.edge(a+side, b-side), "opening")
            break


def _frame_junctions(d, u):
    """Rim corners, including tracks interrupted by a grid or a column."""
    corners = set()
    pad = 4*d.eps
    for s in d.segs:
        if s.length < 16*d.k or _angle(s.u, u) > 3 or d.lines[s.i].is_dashed:
            continue
        for i in d.grid.query(s.a, s.b, pad):
            t = d.segs[i]
            if t.length < 16*d.k or _angle(t.u, u) < 87 or d.lines[i].is_dashed:
                continue
            z = (t.mid-s.mid)*u.conjugate()
            corner = s.mid + z.real*u
            if max(t.distance(corner), s.distance(corner)) <= pad:
                corners.add(corner)
    return np.array(sorted(corners, key=lambda p: (p.real, p.imag)), dtype=complex)


def _trace(d, a, b):
    """Check continuous diagonal ink allowing for raster stair steps.

    Sampling a one-pixel diagonal only along its normal can skip both
    neighbors at a pixel corner. Include the adjacent tangential pixels.
    """
    if d.trace_mask is None:
        d.trace_mask = ndimage.maximum_filter(d.mask, size=3, mode="constant")
    points = a + np.linspace(.03, .97, max(12, math.ceil(abs(b-a))))*(b-a)
    return _pixels_from_image(d.trace_mask, points).mean()


def _pixels_from_image(image, points):
    """Nearest binary samples with a white exterior for edge-of-sheet tests."""
    x, y = np.rint(points.real).astype(int), np.rint(points.imag).astype(int)
    h, w = image.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return image[y.clip(0, h-1), x.clip(0, w-1)] & inside


def _projected_openings(d, u, strokes, elevator_boxes):
    """Fit rim-to-rim chords to partial diagonal evidence on framing plans.

    A grid can cut both diagonals into several unequal pieces. One surviving
    stroke proposes a chord, but ink must independently verify its full
    length, the rim and (for an X) the other diagonal.
    """
    corners = _frame_junctions(d, u)
    seen = set()

    def options(z, distance, reach):
        error = np.abs(z.imag)
        ids = np.flatnonzero((distance >= -3*d.eps) & (distance <= reach)
                             & (error <= 2*d.eps+.05*np.abs(distance)))
        return corners[ids[np.argsort(error[ids]+.025*np.abs(distance[ids]))[:7]]]

    for s in sorted(strokes, key=lambda s: -s.length):
        if s.length < 25*d.k or s.i in d.claims:
            continue
        z = (corners-s.a)*s.u.conjugate()
        reach = min(360*d.k, 4*s.length)

        for a, b in product(options(z, -z.real, reach), options(z, z.real-s.length, reach)):
            side = _dot(b-a, u)*u
            short, long = sorted((abs(side), abs(b-a-side)))
            if short < 16*d.k or long > 10*short or long < 40*d.k:
                continue
            key = frozenset((a, b))
            if key in seen:
                continue
            seen.add(key)
            if _trace(d, a, b) < .90:
                continue
            c, e = a+side, b-side
            # A column notch can move one end of the second diagonal.
            normal = 1j*(e-c)/abs(e-c)
            other = max(((_trace(d, c+shift, e+shift), shift)
                         for shift in (0j, d.eps*normal, -d.eps*normal)),
                        key=lambda item: item[0])
            crossed = other[0] >= .84
            box = d.box(a, b, u, .68 if crossed else .88)
            if box is None or _elevator_match(box, elevator_boxes, d.eps):
                continue
            if not crossed and (len(box.extensions(d.eps)) < 2 or
                                sum(edge.coverage >= .7 for edge in box.edges) < 3):
                continue
            d.claim_box(box, "opening")
            d.claim_edge(d.edge(a, b), "opening")
            if crossed:
                d.claim_edge(d.edge(c+other[1], e+other[1]), "opening")
            break


def _interrupted_openings(d, elevator_boxes):
    """Rim intersections can truncate both legs of a bent opening symbol.

    Intersect two oblique strokes, then extend them outwards to real rim
    corners. Test the entire inferred path and its empty chord against ink.
    """
    seen = set()
    framing = d.structural and not d.doors
    for u in d.axes:
        def oblique(s, u=u):
            return (s.i not in d.protected and s.length >= 12*d.k
                    and (2 if framing else 4) <= _angle(s.u, u) <= (88 if framing else 86))

        strokes = [s for s in d.segs if oblique(s)]
        if framing:
            _crossed_bays(d, u, strokes, elevator_boxes)
            _projected_openings(d, u, strokes, elevator_boxes)
        for s in strokes:
            if s.i in d.claims:
                continue
            for start, inner in ((s.a, s.b), (s.b, s.a)):
                v = (inner-start)/s.length
                reach = min(150*d.k, 1.75*s.length) if framing else min(95*d.k, .95*s.length)
                for t in d.near(inner, reach):
                    if t.i == s.i or not oblique(t) or t.i in d.claims or _angle(v, t.u) < 14:
                        continue
                    # Signed distances to the intersection of the infinite legs.
                    z = (t.a-inner)*v.conjugate()
                    w = t.u*v.conjugate()
                    y = -z.imag/w.imag
                    x = z.real + y*w.real
                    gap = min(150*d.k, 1.75*t.length) if framing else min(95*d.k, .95*t.length)
                    if not (-2*d.eps <= x <= reach and -gap <= min(y, t.length-y) <= 2*d.eps):
                        continue
                    bend = inner + v*x
                    end, out = (t.b, t.u) if y < t.length/2 else (t.a, -t.u)
                    if abs(end-start) < 28*d.k:
                        continue
                    left = _rim_corners(d, start, -v, u, reach if framing else min(60*d.k, .75*s.length))
                    right = _rim_corners(d, end, out, u, gap if framing else min(60*d.k, .75*t.length))
                    for a, b in product(left, right):
                        delta = (b-a)*u.conjugate()
                        short, long = sorted((abs(delta.real), abs(delta.imag)))
                        if short < max(12., (12 if framing else 15)*d.k) or long > 12*short or long < 26*d.k:
                            continue
                        k = (bend-a)*u.conjugate()
                        rx, ry = k.real/delta.real, k.imag/delta.imag
                        if not (.025 < rx < .975 and .025 < ry < .975 and abs(rx-ry) > .12):
                            continue
                        key = a, b, bend
                        if key in seen:
                            continue
                        seen.add(key)
                        strength = (min(_trace(d, a, bend), _trace(d, bend, b)) if framing
                                    else min(d.ink(a, bend, .07), d.ink(bend, b, .07)))
                        if strength < .87 or d.ink(a, b, .12) > .60:
                            continue
                        box = d.box(a, b, u, .66 if framing else .85)
                        if box is None and framing and short >= 65*d.k and strength >= .95:
                            # A setback or curved end can interrupt one rim.
                            # Only own sides actually present in the image.
                            side = _dot(b-a, u)*u
                            points = (a, a+side, b, b-side, a)
                            edges = [d.edge(p, q) for p, q in pairwise(points)]
                            present = [e for e in edges if _trace(d, e.span.a, e.span.b) >= .8]
                            if len(present) >= 3:
                                box = _Box((a+b)/2, u, abs(side), abs(b-a-side), edges)
                        else:
                            present = box.edges if box else []
                        if box is None or _elevator_match(box, elevator_boxes, d.eps):
                            continue
                        for edge in present:
                            d.claim_edge(edge, "opening")
                        for p, q in ((a, bend), (bend, b)):
                            d.claim_edge(d.edge(p, q), "opening")
                        break


def _pixels(d, points):
    return _pixels_from_image(d.mask, points)


def _inward_hooks(d):
    """Find shallow inward returns whose roots merged into the main stroke.

    Follow the ink past vector breaks. In the local frame a return diverges
    from the stem, ends abruptly and leaves clear space on the other side.
    The two ends must exhibit opposite offsets and matching lengths.
    """
    scale = max(.8, d.k)
    reach = round(60*scale)
    axis = np.arange(-reach, reach+1)
    x = np.arange(3, round(24*scale))
    y = np.arange(2, round(9*scale))
    found = []
    partial = []
    for s in d.segs:
        if (s.i in d.protected or s.i in d.claims or s.length < 30*scale
                or s.length > 600*scale):
            continue
        tips = []
        for p, v in ((s.a, s.u), (s.b, -s.u)):
            along = p + v*axis[:, None]
            hit = _pixels(d, along + 1j*v*np.array([-.7, 0, .7])).any(axis=1)
            ends = np.flatnonzero(~hit[:-1] & ~hit[1:] & (axis[1:] <= 3))
            if not len(ends):
                tips.append([])
                continue
            root = p + v*(axis[ends[-1]]+2)
            # Both hooks have the same handedness in the inward frame.
            pts = root + v*(x + 1j*y[:, None])
            sides = (_pixels(d, pts), _pixels(d, 2*(root+v*x)-pts))
            options = []
            for sign, side, other in ((1, *sides), (-1, *reversed(sides))):
                # Locate an isolated oblique tip. Require negative evidence
                # beyond it to exclude perpendicular beam edges and grids.
                for j in range(round(6*scale), len(x)-3):
                    ys = y[side[:, j]]
                    if not len(ys) or side[:, j+1:j+4].any():
                        continue
                    h = ys.mean()
                    if not .22 <= h/x[j] <= .65 or h < 3*scale:
                        continue
                    slope = h/x[j]
                    path = abs(y[:, None] - x*slope) <= 1.2
                    if (np.mean((side & path)[:, j//3:j+1].any(axis=0)) < .85
                            or other[:, :j+1].mean() > .15
                            or side[:, :j+1].mean() > .52):
                        continue
                    options.append((sign, root, root + v*complex(x[j], sign*h)))
            tips.append(options)
        partial.extend((v, a, p) for v, options in zip((s.u, -s.u), tips)
                       for _, a, p in options)
        for (l, a, p), (r, b, q) in product(*tips):
            if (l != r or not .75 <= abs(p-a)/abs(q-b) <= 1.33
                    or max(abs(p-a), abs(q-b)) > .42*abs(b-a)
                    or d.ink(a, b) < .94):
                continue
            found.append((p, a, b, q))
            break
    # A through line can hide one root. Transfer the dimensions of a
    # repeated complete symbol only when both returns have independent ink.
    lengths = [abs(a-b) for _, a, b, _ in found]
    repeated = {round(n/scale)*scale for n in lengths
                if sum(abs(n-m) < 2*scale for m in lengths) >= 3}
    for v, a, p in partial:
        for length in sorted(repeated):
            b = a + length*v
            q = b - (p-a)
            if (d.ink(a, b) >= .965 and d.ink(b, q, .12) >= .90
                    and d.ink(b, b - v*((p-a)/v).conjugate(), .18) < .4
                    and d.ink(q, q-6*scale*v, .15) < .6):
                found.append((p, a, b, q))
                break
    for p, a, b, q in found:
        for start, end in pairwise((p, a, b, q)):
            d.claim_edge(d.edge(start, end), "rebar")


def _bent_up_joints(d):
    """Recover short five-stroke saddles merged into a beam intersection.

    Sample both flanks of a through axis between two horizontal or vertical
    rails. The flanks must taper together, with white space inside and out.
    A simple rectangular crossing has no taper. The vector chain detector
    handles detached symbols in arbitrary orientations.
    """
    unit = max(.85, d.k)
    for rotated, mask in enumerate((d.mask, d.mask.T)):
        # Narrow, continuous perpendicular axes crossing both rails.
        axes = ndimage.minimum_filter1d(mask, round(21*unit), axis=0, mode="constant")
        ys, xs = np.nonzero(axes & ~np.roll(axes, 1, axis=1))
        pad = round(17*unit)
        keep = ((xs > pad) & (xs < mask.shape[1]-pad) &
                (ys > pad) & (ys < mask.shape[0]-pad))
        xs, ys = xs[keep], ys[keep]
        mid = xs + .5*axes[ys, xs+1]
        span = round(10*unit)
        # Locate the inside edge of each rail on both sides of the axis.
        rails = (mask[ys, xs-span] & mask[ys, xs+span]
                 & mask[ys, xs-span-2] & mask[ys, xs+span+2])
        accepted = []
        for sign in (-1, 1):
            top = rails & ~mask[ys+sign, xs-span] & ~mask[ys+sign, xs+span]
            x, y = xs[top], ys[top]
            for depth in range(round(4*unit), round(10*unit)+1):
                base = y+sign*depth
                valid = (mask[base, x-span] & mask[base, x+span]
                         & mask[base, x-span-2] & mask[base, x+span+2]
                         & ~mask[base-sign, x-span] & ~mask[base-sign, x+span])
                for cx, cy in zip(mid[top][valid], y[valid]):
                    rows = cy + sign*np.arange(1, depth)
                    # Ignore a possible thin centerline parallel to the rails.
                    cols = np.arange(round(cx)-span, round(cx)+span+1)
                    region = mask[rows[:, None], cols]
                    region = region[region.mean(axis=1) < .70]
                    if len(region) < max(3, depth-3):
                        continue
                    sides = []
                    for direction in (-1, 1):
                        offsets = direction*(cols-cx)
                        sel = (offsets >= 2*unit) & (offsets <= 8*unit)
                        flank = region[:, sel]
                        counts = flank.sum(axis=1)
                        if not np.all((counts >= 1) & (counts <= 4*unit)):
                            break
                        centers = (flank @ offsets[sel])/counts
                        taper = centers[0]-centers[-1]
                        if not (.7*unit <= taper <= .7*depth and
                                max(np.diff(centers)) <= 1 and
                                2.5*unit <= centers[-1] <= 6*unit):
                            break
                        sides.append(centers)
                    if len(sides) < 2 or max(abs(sides[0]-sides[1])) > 1.5*unit:
                        continue
                    half = (sides[0][-1]+sides[1][-1])/2
                    rise = (sides[0][0]+sides[1][0])/2
                    if rise-half < 1.2*unit:
                        continue
                    center = complex(cx, cy+sign*depth)
                    if any(abs(center-z) < 4*unit for z in accepted):
                        continue
                    points = [complex(cx+dx, cy+sign*dy) for dx, dy in (
                        (-rise-2*unit, 0), (-rise, 0), (-half, depth), (half, depth),
                        (rise, 0), (rise+2*unit, 0))]
                    if rotated:
                        points = [complex(p.imag, p.real) for p in points]
                    if min(d.ink(a, b) for a, b in pairwise(points)) < .80:
                        continue
                    accepted.append(center)
                    for a, b in pairwise(points):
                        d.claim_edge(d.edge(a, b), "rebar")


def _bent_bars(d):
    """Follow both ends of a candidate stem in its own tangent frame."""
    for s in d.segs:
        if s.i in d.protected or s.i in d.claims or s.length < 4*d.k:
            continue
        if d.full and not d.structural and s.length < 24*d.k:
            continue
        left, right = d.joints[s.i, s.a], d.joints[s.i, s.b]
        for (l, p), (r, q) in product(left, right):
            if l == r or any(t.i in d.claims or t.i in d.protected for t in (l, r)):
                continue
            if not .7 <= l.length/r.length <= 1.43:
                continue
            a, b = s.local(p), s.local(q) - s.length
            la, ra = _angle(s.u, l.u), _angle(s.u, r.u)
            if (12-1e-6 <= min(la, ra) and max(la, ra) <= 45+1e-6
                    and abs(la-ra) <= 7 and a.real > 0 > b.real
                    and a.imag*b.imag < 0 and max(l.length, r.length) <= .5*s.length):
                for t in (l, s, r):
                    d.claim(t, "rebar")
                break
            if d.full and not d.structural:
                continue
            if not (60-1e-6 <= min(la, ra) and max(la, ra) <= 80+1e-6 and
                    abs(la-ra) <= 8 and a.real < 0 < b.real and a.imag*b.imag > 0):
                continue
            def tips(bend, outer, sign, s=s):
                for t, end in d.joints[bend.i, outer]:
                    if (t.i not in d.protected and t.i not in d.claims
                            and _angle(s.u, t.u) <= 8 and sign*_dot(end-outer, s.u) > 0
                            and t.length <= 1.5*s.length):
                        yield t

            matched = next(((x, y) for x, y in product(tips(l, p, -1), tips(r, q, 1))
                            if .67 <= x.length/y.length <= 1.5), None)
            if matched:
                for t in (s, l, r, *matched):
                    d.claim(t, "rebar")
                break


@dataclass(frozen=True, slots=True)
class _Pair:
    first: _Segment
    second: _Segment
    axis: _Segment
    gap: float
    overlap: float

    @property
    def ids(self):
        return self.first.i, self.second.i


def _beam_pairs(d):
    """Measure both coverage ratios and drift over the common interval."""
    thin = d.full and not d.doors
    minimum = (3.5 if thin else 8)*d.k
    for s in d.segs:
        if s.i in d.protected or s.length < 18*d.k:
            continue
        for i in sorted(d.grid.query(s.a, s.b, 96*d.k)):
            if i <= s.i or i in d.protected:
                continue
            t = d.segs[i]
            if abs(_dot(t.u, s.u)) < .9986:
                continue
            a, b = s.local(t.a), s.local(t.b)
            lo, hi = max(0., min(a.real, b.real)), min(s.length, max(a.real, b.real))
            length = hi-lo
            if length < .7*min(s.length, t.length):
                continue
            slope = (b.imag-a.imag)/(b.real-a.real)
            offset = a.imag + ((lo+hi)/2 - a.real)*slope
            gap = abs(offset)
            if (not minimum-1e-6 <= gap <= 95*d.k+1e-6 or length < 2.5*gap
                    or abs(slope)*length > max(d.eps, .15*gap)):
                continue
            origin = s.a + .5j*offset*s.u
            axis = _Segment.make(origin + lo*s.u, origin + hi*s.u)
            yield _Pair(s, t, axis, gap, length/max(s.length, t.length))


def _tick_cap(d, line, width, a, b):
    for sign in (-1, 1):
        origin = line.a + .5j*sign*width*line.u
        p, q = origin + a*line.u, origin + b*line.u
        if (d.ink(p, q) if d.mask is not None else d.edge(p, q).coverage) >= .85:
            return True
    return False


def _leader_ticks(d):
    """A 2+2 symbol can split each rail into five unrelated primitives.

    Start at the continuous leader instead. The outer endpoints of the ticks
    must trace the two sides of the same beam, including across a joint.
    """
    groups = []
    for line in d.segs:
        if line.i in d.protected or line.i in d.claims or line.length < 22*d.k:
            continue
        ticks = []
        for i, pos in d.crossings[line.i].items():
            t = d.segs[i]
            if (i not in d.protected and i not in d.claims
                    and 10*d.k <= t.length <= min(70*d.k, .7*line.length)
                    and abs(line.local(t.mid).imag) <= max(d.eps, .10*t.length)):
                ticks.append((pos, i))
        ticks.sort()
        for j in range(len(ticks)-3):
            group = ticks[j:j+4]
            lengths = [d.segs[i].length for _, i in group]
            width = sum(lengths)/4
            if min(lengths) < .80*max(lengths):
                continue
            a, b, c = [y[0]-x[0] for x, y in pairwise(group)]
            if not (.17*width <= min(a, c) and max(a, c) <= .58*width
                    and min(a, c) >= .7*max(a, c) and 2.4 <= 2*b/(a+c) <= 5.6):
                continue
            # At an orthogonal intersection the central interval is
            # interrupted on both sides. Check the two end caps separately.
            if not all(_tick_cap(d, line, width, a, b)
                       for (a, _), (b, _) in (group[:2], group[2:])):
                continue
            groups.append((line, group, width))
    for line, group, width in groups:
        # In a repeated detail, OCR may cover only a few of the callouts.
        if (len(groups) >= 3 or any(line.distance(t.point) <= max(3*t.height, 2*width)
                                   for t in d.tags["rebar"])):
            d.protected.add(line.i)
            for _, i in group:
                d.claim(d.segs[i], "rebar")


def _tick_groups(d, pairs):
    """A transverse 2+2 group requires a real leader and a nearby bar spec."""
    confirmed = set()
    for pair in pairs:
        s, width = pair.axis, pair.gap
        ticks = []
        for i in d.crossings[pair.first.i].keys() & d.crossings[pair.second.i].keys():
            t = d.segs[i]
            pos = s.local(t.mid)
            if (i not in d.protected and .8*width <= t.length <= 1.2*width
                    and abs(pos.imag) <= 1.4*d.eps and 0 <= pos.real <= s.length):
                ticks.append((pos.real, i))
        ticks.sort()
        for j in range(len(ticks)-3):
            group = ticks[j:j+4]
            a, b, c = [y[0]-x[0] for x, y in pairwise(group)]
            if not (.16*width <= min(a, c) and max(a, c) <= .6*width
                    and min(a, c) >= .75*max(a, c) and 2.4 <= 2*b/(a+c) <= 5.6):
                continue
            pts = [d.segs[i].mid for _, i in group]
            for line in d.near(pts[0], .2*width):
                if (line.i in pair.ids or _angle(line.u, s.u) > 8 or
                        any(line.distance(p) > .2*width for p in pts)):
                    continue
                # Even without OCR these are not independent column boxes.
                d.protected.add(line.i)
                if any(line.distance(t.point) <= max(3*t.height, 1.5*width)
                       for t in d.tags["rebar"]):
                    for _, i in group:
                        d.claim(d.segs[i], "rebar")
                    confirmed.add(pair.ids)
                else:
                    d.protected.update(i for _, i in group)
                break
    return confirmed


def _steel_sections(d):
    nodes = []
    for web in d.segs:
        if (web.i in d.protected or web.i in d.claims or not 6*d.k <= web.length <= 75*d.k):
            continue
        def flanges(p, web=web):
            return [s for s in d.near(p, max(d.eps, .25*web.length))
                    if s.i not in d.protected and s.i not in d.claims and
                    .45*web.length <= s.length <= 2.2*web.length and
                    _angle(s.u, web.u) >= 84 and abs(s.mid-p) <= max(d.eps, .15*s.length)]

        for l, r in product(flanges(web.a), flanges(web.b)):
            if _angle(l.u, r.u) > 5 or not .8 <= l.length/r.length <= 1.25:
                continue
            # A web must actually join the flanges. Long flange lengths
            # alone cannot justify a gap at both T junctions.
            if max(l.distance(web.a), r.distance(web.b)) > d.eps:
                continue
            if not ((d.structural and (not d.full or web.length >= 12*d.k))
                    or any(abs(t.point-web.mid) <= max(4*t.height, web.length)
                                        for t in d.tags["steel_column"])):
                continue
            if (d.geometry_protected(web.mid, radius=max(web.length, l.length)/2)
                    or any(d.segment_protected(member) for member in (l, r, web))):
                continue
            for s in (l, r, web):
                d.claim(s, "steel_column")
            nodes.append((web.mid, max(web.length, l.length)/2))
            break
    return nodes


def _solid_boxes(d):
    """Connected EDT cores retain filled columns lost during skeletonization."""
    if d.mask is None or not d.mask.any():
        return
    margin = max(2, round(3*d.k))
    # Padding also defines the background for shapes touching a canvas edge.
    distance = ndimage.distance_transform_edt(np.pad(d.mask, 1))[1:-1, 1:-1]
    components, _ = ndimage.label(distance > margin)
    for label, slices in enumerate(ndimage.find_objects(components), 1):
        sy, sx = slices
        if (max(sx.stop-sx.start, sy.stop-sy.start) > 170*d.k
                or distance[slices].max() < max(margin+1, 3.5*d.k)):
            continue
        y, x = np.nonzero(components[slices] == label)
        pts = x + sx.start + 1j*(y + sy.start)
        best = None
        for u in (*d.axes, 1+0j):
            projection = pts*u.conjugate()
            lo = complex(projection.real.min(), projection.imag.min())
            hi = complex(projection.real.max(), projection.imag.max())
            area = (hi.real-lo.real+1)*(hi.imag-lo.imag+1)
            if best is None or area < best[0]:
                best = area, u, lo, hi
        area, u, lo, hi = best
        if len(pts) < .84*area:
            continue
        half = complex(margin, margin)
        a, b = (lo-half)*u, (hi+half)*u
        w, h = sorted(((hi-lo).real+2*margin, (hi-lo).imag+2*margin))
        if not (6*d.k <= w <= 95*d.k and h <= min(3.6*w, 170*d.k)):
            continue
        box = d.box(a, b, u, .85, solid=True)
        if box is None:
            continue
        contrast = 0
        for e in box.edges:
            shift = -1j*e.span.u * (d.eps+1)
            contrast += d.ink(e.span.a+shift, e.span.b+shift) < .45
        if contrast >= 3:
            yield box


def _opposite_ink(d, s, rail):
    """Find the far edge of an L when the adjoining rail runs past it.

    Probe entire rows in the local frame, then verify all four sides in box().
    Through axes are deliberately left in the mask and rejected by ownership.
    """
    limit = min(3.6*s.length, 170*d.k if s.length <= 95*d.k else 95*d.k)
    lo = max(4*d.k, s.length/3.6)
    a, b = sorted((s.local(rail.a).imag, s.local(rail.b).imag))
    height, width = d.mask.shape
    samples = s.a + np.linspace(.1,.9, max(5, math.ceil(s.length*.8)))*s.u*s.length
    for sign, extent in ((1, b),(-1, -a)):
        if extent < lo or extent < .75*s.length:
            continue
        offsets = np.arange(math.ceil(lo), min(extent, limit)+1)
        points = samples + (1j*s.u*sign)*offsets[:,None]
        x, y = np.rint(points.real).astype(int), np.rint(points.imag).astype(int)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        ink = d.mask[y.clip(0,height-1), x.clip(0,width-1)] & valid
        hits = ink.mean(axis=1) >= .8
        for depth in offsets[hits & ~np.roll(hits, 1)]:
            yield sign*depth


def _rectangle_seeds(d, limit, excluded):
    """Intersect finite tracks. A partial L can suggest two missing raster sides."""
    for s in d.segs:
        if s.i in excluded or s.length < 3*d.k:
            continue
        cross = sorted((x, i) for i, x in d.crossings[s.i].items() if i not in excluded)
        if d.mask is not None and 5*d.k <= s.length <= 170*d.k:
            for x, i in cross:
                rail = d.segs[i]
                if min(abs(x), abs(s.length-x)) <= d.eps and rail.length > 1.5*s.length:
                    for y in _opposite_ink(d, s, rail):
                        yield s.a, s.b + 1j*s.u*y, s.u
                    break
        for j, (x, i) in enumerate(cross):
            left = d.segs[i]
            start = s.a + x*s.u
            if d.mask is not None and s.length <= limit and abs(min(x, s.length-x)) <= d.eps:
                # No opposite vector needed when both adjacent edges end at corners.
                end = s.b if x < s.length/2 else s.a
                for p in (left.a, left.b):
                    y = s.local(p).imag
                    if 4*d.k <= abs(y) <= limit:
                        yield start, end + 1j*s.u*y, s.u
            for z, k in cross[j+1:]:
                if z-x > limit:
                    break
                if z-x < 4*d.k:
                    continue
                right = d.segs[k]
                end = s.a + z*s.u
                # Common opposite tracks also handle four merged boundaries.
                common = d.crossings[i].keys() & d.crossings[k].keys()
                depths = []
                for other in sorted(common - excluded - {s.i}):
                    if other < s.i:
                        continue
                    point = left.a + left.u*d.crossings[i][other]
                    depths.append(s.local(point).imag)
                if d.mask is not None:
                    depths.extend(s.local(p).imag for p in (left.a, left.b, right.a, right.b))
                elif d.structural and not common - {s.i}:
                    # The opposite face may consist of two touching strokes,
                    # one crossing each return. box() checks full coverage.
                    for p in (left.a, left.b):
                        if any(abs(s.local(p).imag-s.local(q).imag) <= d.eps
                               for q in (right.a, right.b)):
                            depths.append(s.local(p).imag)
                for y in depths:
                    if 4*d.k <= abs(y) <= limit:
                        yield start, end + 1j*s.u*y, s.u


def _rectangles(d):
    excluded = d.protected | d.claims.keys()
    limit = (600 if d.tags["foundation"] else 170)*d.k
    seen = set()
    solids = list(_solid_boxes(d))
    boxes = list(solids)
    for a, b, u in _rectangle_seeds(d, limit, excluded):
        diag = (b-a)*u.conjugate()
        w, h = sorted((abs(diag.real), abs(diag.imag)))
        cap = (d.tags["foundation"] and 90*d.k-1e-6 <= w and h <= 600*d.k+1e-6)
        if not cap and not (4*d.k <= w <= 95*d.k and h <= min(3.6*w, 170*d.k)):
            continue
        center = (a+b)/2
        key = tuple(round(v/d.eps) for v in (center.real, center.imag, w, h, u.real**2*w))
        if key in seen:
            continue
        seen.add(key)
        if cap and h > 170*d.k and not any(abs(t.point-center) <= .75*w + abs(b-a)/2
                                           for t in d.tags["foundation"]):
            continue
        box = d.box(a, b, u, .85)
        if box is None or box.ids & excluded:
            continue
        if any(solid.distance(center) < d.eps for solid in solids):
            continue
        boxes.append(box)
    # Center lines through one column also form half and quarter rectangles.
    # Prefer the outline that actually terminates at its corners.
    ranked = sorted(boxes, key=lambda box: (not box.solid, len(box.extensions(d.eps)),
                                             -box.w*box.h))
    kept, by_side = [], defaultdict(list)
    for box in ranked:
        if any((prev.contains(box) or box.contains(prev) or
                (abs(box.center-prev.center) <= d.eps and abs(box.long-prev.long) <= 2*d.eps))
               for i in box.ids for prev in by_side[i]):
            continue
        kept.append(box)
        for i in box.ids:
            by_side[i].append(box)
    return kept


def _matching_groups(items):
    """Group like-sized, distinct pile symbols without assuming a fixed spacing."""
    return {item for item, center, size in items
            if any(abs(other_size-size) <= .10*min(size, other_size)
                   and abs(other_center-center) > size+other_size
                   for _, other_center, other_size in items)}


def _cap_cores(d, outer):
    """Reassemble closed ink contours split into light cells by grid lines.

    Work inside the actual rotated footing. Background connected to the crop
    border is exterior. Only merge cells separated by a thin stroke, and
    require the resulting outer contour to pass the same four ink tests.
    """
    origin = outer.center - outer.u*complex(outer.w, outer.h)/2
    pad = math.ceil(2*d.eps)
    x, y = np.arange(pad, outer.w-pad), np.arange(pad, outer.h-pad)
    if x.size == 0 or y.size == 0:
        return []
    pts = origin + outer.u*(x + 1j*y[:,None])
    patch = ndimage.map_coordinates(d.mask, (pts.imag, pts.real), order=0, cval=0)
    cells, n = ndimage.label(~patch)
    sizes = np.bincount(cells.ravel(), minlength=n+1)
    interior = np.zeros(n+1, dtype=bool)
    for label, (sy, sx) in enumerate(ndimage.find_objects(cells), 1):
        w, h = sx.stop-sx.start, sy.stop-sy.start
        if (sx.start and sy.start and sx.stop < len(x) and sy.stop < len(y)
                and min(w,h) >= 2*d.k and w < .6*outer.w and h < .6*outer.h
                and sizes[label] >= .55*w*h):
            interior[label] = True
    radius = max(1, round(1.5*d.k))
    merged, _ = ndimage.label(ndimage.maximum_filter(interior[cells], size=2*radius+1))
    boxes = []
    for sy, sx in ndimage.find_objects(merged):
        a = complex(x[sx.start],y[sy.start])
        b = complex(x[sx.stop-1],y[sy.stop-1])
        w, h = sorted(((b-a).real, (b-a).imag))
        if (max(5*d.k, .045*outer.short) <= w <= 95*d.k and
                h <= min(3.6*w, 170*d.k) and w*h <= .25*outer.w*outer.h):
            box = d.box(origin+outer.u*a, origin+outer.u*b, outer.u, .85)
            if box is not None:
                boxes.append(box)
    return boxes


def _footings(d, boxes, circles, blocked_circles):
    columns, caps, piles, rings = set(), set(), set(), set()
    compact = [b for b in boxes if b.short <= 95*d.k and b.long <= min(170*d.k, 3.6*b.short)]
    for b in compact:
        if b.long <= 1.15*b.short and any(b.distance(t.point) <= 2*t.height for t in d.tags["pile"]):
            piles.add(b)
    for i, c in enumerate(circles):
        if i not in blocked_circles and any(abs(complex(c.cx, c.cy)-t.point) <= c.r+2*t.height
                                             for t in d.tags["pile"]):
            rings.add(i)
    fragments = set()
    for outer in boxes:
        if (not 90*d.k-1e-6 <= outer.short or outer.long > 600*d.k+1e-6
                or len(outer.extensions(d.eps)) > 2
                or not any(outer.distance(t.point) <= .75*outer.short for t in d.tags["foundation"])):
            continue
        inner = [b for b in compact if b not in piles and b is not outer
                 and b.w*b.h <= .25*outer.w*outer.h and outer.contains(b)]
        if d.mask is not None:
            cores = _cap_cores(d, outer)
            if cores:
                # Keep the exact vector footprint where it is available.
                for i, core in enumerate(cores):
                    aligned = [b for b in inner if abs(core.center-b.center) <= d.eps and
                               abs(core.short-b.short) <= 2*d.eps and abs(core.long-b.long) <= 2*d.eps]
                    if aligned:
                        cores[i] = max(aligned, key=lambda b: sum(e.coverage for e in b.edges))
                extras = [b for b in inner if all(c.distance(b.center) > d.eps for c in cores)
                          and (b.solid or (len(b.extensions(d.eps)) <= 1 and
                               all(e.coverage >= .85 for e in b.edges)))]
                inner = cores + extras
        # Two identical inner columns are a combined footing, not two piles.
        # For a mixed group separate the smaller repeated square symbols first.
        square_piles = set()
        if len(inner) > 2:
            largest = max(b.short for b in inner)
            square_piles = _matching_groups([(b, b.center, b.short/2) for b in inner
                                              if b.short < .8*largest and b.long <= 1.15*b.short])
            inner = [b for b in inner if b not in square_piles]
        if len(inner) not in (1, 2):
            continue
        mean = sum(b.center for b in inner) / len(inner)
        if abs(mean-outer.center) > .25*outer.long:
            continue
        caps.add(outer)
        fragments.update(b for b in compact if outer.contains(b))
        columns.update(inner)
        piles.update(square_piles)
        d.claim_box(outer, "foundation")
        inside = []
        for i, c in enumerate(circles):
            p = complex(c.cx, c.cy)
            q = (p-outer.center)*outer.u.conjugate()
            if (i not in blocked_circles and abs(q.real)+c.r <= outer.w/2 and
                    abs(q.imag)+c.r <= outer.h/2):
                inside.append((i, p, c.r))
        rings.update(_matching_groups(inside))
    for b in piles:
        d.claim_box(b, "pile")
    if "pile" in d.allowed:
        d.result.circle_labels.update(dict.fromkeys(rings, "pile"))
    # Count accepted footing outlines, never their individual edge fragments.
    d.footing_plan = d.full and len(caps) >= 10
    # Let uncertain OCR guide the cap search, but without a matching cap it
    # cannot establish foundation context on a rasterized framing sheet.
    if d.full and d.mask is not None and not caps:
        d.tags["foundation"] = [t for t in d.tags["foundation"] if t.confidence >= .75]
    available = [b for b in compact if b not in caps | piles | fragments]
    available.extend(sorted(columns, key=lambda b: (b.center.real,b.center.imag)))
    return available, columns, rings


def _connections(d, center, radius, ids=()):
    """Count directions of through axes and members terminating on the outline."""
    axes, ends = [], []
    for s in d.near(center, 1.55*radius + d.eps):
        if s.i in ids or s.length < max(10*d.k, 1.5*radius):
            continue
        p = s.local(center)
        if abs(p.imag) > 1.25*radius + d.eps:
            continue
        if radius < p.real < s.length-radius:
            axes.append(s)
        elif min(abs(center-s.a), abs(center-s.b)) <= 1.55*radius + d.eps:
            ends.append(s)
    crossing = any(_angle(a.u, b.u) >= 55 for a, b in combinations(axes+ends, 2))
    return crossing, ends


def _grid_columns(d):
    """Repeated square outlines centered on two long orthogonal axes.

    A centerline can split all four sides of a column into half edges, or
    become part of a longer merged rail. Measure each side independently in
    the raster. Require consensus on the section across distinct crossings.
    """
    if not (d.full and d.structural and d.generic_beams and d.mask is not None):
        return []
    mask = d.mask
    run = max(30, round(60*d.k))
    rows = ndimage.minimum_filter1d(mask, run, axis=1, mode="constant")
    cols = ndimage.minimum_filter1d(mask, run, axis=0, mode="constant")
    y, x = np.nonzero(rows & cols & ~np.roll(rows, 1, axis=0) & ~np.roll(cols, 1, axis=1))
    pad = round(32*d.k)+2
    inside = ((x > pad) & (x < mask.shape[1]-pad) &
              (y > pad) & (y < mask.shape[0]-pad))
    x, y = x[inside], y[inside]
    if len(x) < 4:
        return []
    cx = x + .5*cols[y, x+1]
    cy = y + .5*rows[y+1, x]
    candidates = defaultdict(list)
    for radius in range(max(5, round(5*d.k)), pad-2):
        offsets = np.arange(-radius, radius+1)
        score = []
        for sign in (-1, 1):
            for image, a, b in ((mask, cx, cy), (mask.T, cy, cx)):
                along = np.rint(a[:, None]+offsets).astype(int)
                depth = np.rint(b[:, None]+sign*radius).astype(int)
                score.append(np.maximum.reduce([image[depth+j, along].mean(axis=1)
                                                for j in (-1, 0, 1)]))
        for i in np.flatnonzero(np.min(score, axis=0) >= .85):
            candidates[i].append(radius)
    radii = {i: float(np.median(values)) for i, values in candidates.items()}
    sizes = defaultdict(int)
    for r in radii.values():
        sizes[round(r)] += 1
    result = []
    for i, r in radii.items():
        if sum(sizes[j] for j in range(round(r)-1, round(r)+2)) < 4:
            continue
        c = complex(cx[i], cy[i])
        delta = complex(r, r)
        box = d.box(c-delta, c+delta, 1+0j, .85)
        if box is None:
            continue
        # A beam crossing continues straight through all four corners.
        through = 0
        for edge in box.edges:
            s = edge.span
            reach = max(5*d.k, r)*s.u
            through += min(d.ink(s.a-reach, s.a), d.ink(s.b, s.b+reach)) > .8
        if through < 3:
            result.append(box)
    return result


def _floor_sections(d):
    """Vote for repeated outer squares, even when offset axes divide the rim."""
    mask = d.mask
    run = max(6, round(10*d.k))
    rows = ndimage.minimum_filter1d(mask, run, axis=1, mode="constant")
    cols = ndimage.minimum_filter1d(mask, run, axis=0, mode="constant")
    rows[1:] &= ~rows[:-1]
    cols[:, 1:] &= ~cols[:, :-1]
    y, x = np.nonzero(rows)
    candidates = []
    for size in range(max(12, round(15*d.k)), round(65*d.k)+1):
        half = size//2
        inside = ((x >= half+5) & (x+size-half+5 < mask.shape[1])
                  & (y >= 5) & (y+size+5 < mask.shape[0]))
        a, b = x[inside]-half, y[inside]
        keep = ((rows[b+size, a+half] | rows[b+size-1, a+half])
                & cols[b+half, a] & (cols[b+half, a+size] | cols[b+half, a+size-1]))
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        extensions = np.zeros(len(a), dtype=int)
        complete = np.ones(len(a), dtype=bool)
        for image, start, level in ((mask, a, b), (mask, a, b+size),
                                    (mask.T, b, a), (mask.T, b, a+size)):
            along = start[:, None]+np.arange(1, size)
            track = (image[level[:, None], along] | image[level[:, None]+1, along]
                     | image[level[:, None]-1, along])
            complete &= track.mean(axis=1) >= .86
            for pos in (start-4, start+size+4):
                extensions += image[level, pos] | image[level+1, pos] | image[level-1, pos]
        # Two continuous pairs of rails often enclose a square of empty
        # space. At least half the side ends must stop at the corners.
        for i in np.flatnonzero(complete & (extensions <= 4)):
            candidates.append((complex(a[i], b[i]), size))
    sizes = Counter(size for _, size in candidates)
    result = []
    for corner, size in sorted(candidates, key=lambda item: -sizes[item[1]]):
        if sum(sizes[size+j] for j in (-1, 0, 1)) < 6:
            continue
        box = d.box(corner, corner+complex(size, size), 1+0j, .85)
        if box and not any(abs(b.center-box.center) < .5*size for b in result):
            result.append(box)
    return result if len(result) >= 5 else []


def _hollow_sections(d, pairs):
    """On wide paired-beam plans a column leaves a compact enclosed face.

    The background component survives T junctions that merge the sides into
    long through lines. Infer the scale from independent long beam pairs.
    """
    widths = Counter(round(p.gap) for p in pairs
                     if p.overlap >= .6 and p.axis.length >= 5*p.gap)
    if not widths:
        return []
    width, count = widths.most_common(1)[0]
    if width < 12*d.k or count < 8:
        return []
    labels, _ = ndimage.label(~d.mask)
    result = []
    for label, (sy, sx) in enumerate(ndimage.find_objects(labels), 1):
        w, h = sorted((sx.stop-sx.start, sy.stop-sy.start))
        if w < .8*width or w > 4*width or h > min(3.6*w, 7*width):
            continue
        face = labels[sy, sx] == label
        if face.mean() < .76:
            continue
        a = complex(sx.start-1, sy.start-1)
        b = complex(sx.stop, sy.stop)
        box = d.box(a, b, 1+0j, .84)
        if box is None or box.ids & d.claims.keys():
            continue
        if w < 1.25*width and (h > 1.15*w or len(box.extensions(d.eps)) > 1):
            continue
        crossing, ends = _connections(d, box.center, box.long/2, box.ids)
        if crossing or len(ends) >= 2:
            result.append(box)
    return result


def _tagged_steel_boxes(d, boxes):
    """Recover compact tagged sections whose center grid splits their rim."""
    if not d.full or d.mask is None:
        return []
    existing = {(round(b.center.real/d.eps), round(b.center.imag/d.eps)) for b in boxes}
    result = []
    for tag in d.tags["steel_column"]:
        if not tag.text.startswith("XZG"):
            continue
        limit = max(3*d.eps, 2.8*tag.height)
        crossings = {}
        for s in d.segs:
            if abs(s.mid-tag.point) > limit+s.length/2:
                continue
            for i in d.grid.query(s.a, s.b, limit):
                if i <= s.i:
                    continue
                t = d.segs[i]
                if abs(_dot(s.u, t.u)) > .105:
                    continue
                local = s.local(t.a)
                direction = t.u*s.u.conjugate()
                y = -local.imag/direction.imag
                x = local.real+y*direction.real
                if not (-d.eps <= x <= s.length+d.eps and
                        -d.eps <= y <= t.length+d.eps):
                    continue
                p = s.a+s.u*x
                if abs(p-tag.point) <= limit:
                    crossings[round(p.real/d.eps), round(p.imag/d.eps)] = p
        for center in crossings.values():
            offsets = [[], []]
            for s in d.near(center, limit):
                if s.i in d.protected:
                    continue
                local = s.local(center)
                angle = _angle(s.u, 1+0j)
                if angle <= 8 and abs(local.imag) >= 3*d.k:
                    offsets[1].append(abs(local.imag))
                elif angle >= 82 and abs(local.imag) >= 3*d.k:
                    offsets[0].append(abs(local.imag))
            if not all(offsets):
                continue
            half_width = min(offsets[0])
            half_height = min(offsets[1])
            side = 2*max(half_width, half_height)
            side = round(side)
            if not 6*d.k <= side <= 40*d.k:
                continue
            key = (round(center.real/d.eps), round(center.imag/d.eps))
            if (key in existing or any(abs(center-b.center) <= d.eps for b in result)
                    or any(abs(center-b.center) <= d.eps and b.long <= 1.45*b.short for b in boxes)):
                continue
            candidates = []
            for u in d.axes:
                half = .5*side
                a = center-u*complex(half, half)
                b = center+u*complex(half, half)
                box = d.box(a, b, u, .70)
                if box is None or box.ids & d.claims.keys():
                    continue
                sources = sum(bool(edge.sources) for edge in box.edges)
                if sources < 2 or box.long > 1.45*box.short:
                    continue
                candidates.append((sum(edge.coverage for edge in box.edges), box))
            if candidates:
                result.append(max(candidates, key=lambda item: item[0])[1])
                existing.add(key)
    return result


def _hollow_beam_bay(d, box, modulus, rails):
    """Reject the void between beams, even if a pair of axes crosses it."""
    if (box.solid or len(box.edges) != 4
            or any(box.distance(tag.point) <= max(2*tag.height, d.eps)
                   for kind in ("concrete_column", "steel_column") for tag in d.tags[kind])):
        return False
    if box.long < 2.2 * modulus:
        # A sheet-wide column prior can exceed a whole local bay. Only
        # override it when narrow paired rails continue past all four sides.
        through = box.extensions(d.eps)
        for edge in box.edges:
            narrow = [s for s in edge.sources if rails.get(s.i, math.inf) <= box.short/3]
            if not narrow:
                return False
            if any(s.i in through for s in narrow):
                continue
            # An intersection can split a through rail exactly at the
            # corner. Require collinear continuations outside both ends.
            side = edge.span
            reach = max(3*d.eps, min(rails[s.i] for s in narrow)) * side.u
            for a, b in ((side.a-reach, side.a), (side.b, side.b+reach)):
                run = d.edge(a, b)
                if run.coverage < .85 or any(t.i in d.protected for t in run.sources):
                    return False
    # Ends of beams abutting a real section do not run along its sides.
    # Test the actual footprint, including raster-only continuations.
    for edge in box.edges:
        s = edge.span
        if any(t.i in rails or t.length > s.length + 2*d.eps for t in edge.sources):
            continue
        reach = max(3*d.eps, .5*modulus) * s.u
        extensions = ((s.a-reach, s.a), (s.b, s.b+reach))
        if not any(d.edge(a, b).coverage >= .85 or
                   (d.mask is not None and d.ink(a, b) >= .85) for a, b in extensions):
            return False
    if d.mask is not None and _box_internal_whitespace(d, box, dense=True) <= .75:
        return False
    # Sparse section hatching can occupy very little area.
    hatches = []
    for s in d.near(box.center, .5*box.long):
        if (s.i not in box.ids and s.length >= .4*box.short and box.distance(s.mid) == 0
                and 15 <= _angle(s.u, box.u) <= 75):
            if any(_angle(s.u, other.u) < 5 for other in hatches):
                return False
            hatches.append(s)
    return True


def _columns(d, boxes, embedded, pairs):
    grid = _grid_columns(d)
    if d.full and d.mask is not None and not (embedded or d.footing_plan):
        if d.floor_plan and not d.structural:
            grid = _floor_sections(d)
        elif not grid and not d.doors:
            grid = _hollow_sections(d, pairs)
    grid = [b for b in grid if not d.box_protected(b)]
    boxes = [b for b in list(boxes) + _tagged_steel_boxes(d, boxes)
             if not d.box_protected(b)]
    if d.structural and d.generic_beams:
        rails = {s.i: math.inf for s in d.segs if d.lines[s.i].semantic in {"concrete_beam", "steel_beam"}}
        for p in pairs:
            if p.axis.length >= 3*p.gap:
                for i in p.ids:
                    rails[i] = min(rails.get(i, math.inf), p.gap)
        # A repeated empty cell must not vote itself into the section prior.
        sizes = [b.short for b in grid + boxes if b.long <= 1.33*b.short
                 and (b.solid or (len(b.extensions(d.eps)) <= 2 and not b.ids <= rails.keys()))]
        modulus = float(np.median(sizes)) if len(sizes) >= 3 else d.column_modulus
        grid = [b for b in grid if not _hollow_beam_bay(d, b, modulus, rails)]
        boxes = [b for b in boxes if b in embedded or not _hollow_beam_bay(d, b, modulus, rails)]
    excluded = d.protected | d.claims.keys()
    # The repeated square sections provide the local column modulus.  A
    # fallback from the calibrated range keeps the test scale-relative on
    # sheets where the raster pass found no complete square.
    square_moduli = [c.short for c in grid if c.long <= 1.33*c.short]
    column_modulus = float(np.median(square_moduli)) if square_moduli else d.column_modulus

    def typical_section(b):
        return (b.long <= 1.33*b.short
                and .5*column_modulus**2 <= b.w*b.h <= 2*column_modulus**2)

    # Grid sections already have independent support. Only discard long,
    # hollow beam bays, leaving the modulus test for isolated outlines.
    grid = [b for b in grid if not (
        not b.solid and b.long >= 2.5*b.short
        and (d.mask is None or _box_internal_whitespace(d, b) >= .65)
    )]
    columns = dict.fromkeys(grid, "concrete_column")
    for b in boxes:
        if b not in embedded and b.ids & excluded:
            continue
        crossing, ends = _connections(d, b.center, b.long/2, b.ids)
        steel_tags = (d.tags["steel_column"] if not d.full else
                      [t for t in d.tags["steel_column"] if t.text.startswith("XZG")])
        steel = (not d.footing_plan and b.long <= 1.45*b.short and
                 any(b.distance(t.point) <= 2.5*t.height for t in steel_tags))
        named = any(b.distance(t.point) <= max(2*t.height, b.short) for t in d.tags["concrete_column"])
        # box() verified all four sides, including raster-only edges. A nearby
        # tag or a crossing inside a visibly hollow bay cannot make it a column.
        if (not b.solid and b.long >= 2.5*b.short
                and (_box_internal_whitespace(d, b) >= .65
                     or (d.mask is None and not (named or b in embedded)))):
            continue
        if not (named or steel or b in embedded):
            # A capped, high-aspect-ratio pair is a finite beam span. Treating
            # its outline as a column makes both rails lose to column priority.
            if b.long >= 3 * b.short and b.long >= 12 * d.k:
                continue
            if d.footing_plan and not (b.solid or crossing or len(ends) >= 2):
                continue
            if grid and any(abs(c.center-b.center) < .55*c.short for c in grid):
                continue
            if (len(grid) >= 6 and not b.solid
                    and (b.long > 2.2*b.short or not any(
                        .72*c.short <= b.short <= 1.8*c.short for c in grid))):
                continue
            if d.floor_plan and (b.short < (9 if b.solid else 16)*d.k
                                 or b.long > 65*d.k or b.long > 2*b.short):
                continue
            if d.full and d.structural and not b.solid and b.short < 9*d.k:
                continue
        near_steel = any(any(t.distance(tag.point) < 3*tag.height for tag in d.tags["steel_beam"])
                         or d.lines[t.i].semantic == "steel_beam" for t in ends)
        extensions = b.extensions(d.eps)
        # A short patch delimited by through rails is usually the space
        # between two beams or ticks. Look for a real support at its center.
        center_axes = [s for s in d.near(b.center, .24*b.short) if s.i not in b.ids
                       and s.length >= 1.5*b.long and
                       min(abs(s.a-b.center), abs(s.b-b.center)) >= .6*b.short]
        on_grid = any(_angle(a.u,c.u) >= 55 for a,c in combinations(center_axes,2))
        if (d.floor_plan and not d.structural and not (b.solid or named or steel or b in embedded)
                and not (on_grid and b.long <= 1.4*b.short)
                and not any(abs(b.short-c.short) <= 2*d.eps and
                            abs(b.long-c.long) <= 2*d.eps for c in grid)):
            # An isolated outline in a fitted room needs independent support.
            continue
        terminating = [s for s in ends if s.length >= b.long and
                       b.distance(s.mid) > .25*b.short]
        complete = sum(e.coverage >= .65 for e in b.edges)
        strong = (complete >= 2 and len(extensions) <= 2 and
                  (b.long <= 1.5*b.short or (complete >= 3 and len(extensions) <= 1)))
        # Use the approximate section size only for an isolated outline.
        # Filled cores, grid crossings and members ending here give direct evidence.
        isolated = complete == 4 and not extensions and typical_section(b)
        if (b.solid or b in embedded or named or steel or near_steel or
                (on_grid and (complete >= 2 or b.long <= 1.4*b.short)) or
                (strong and (len(terminating) >= 2 or
                   (d.structural and (terminating or isolated))
                   or (crossing and not extensions and complete >= 3)))):
            columns[b] = "steel_column" if steel else "concrete_column"
    return columns


def _box_internal_whitespace(d, box, *, dense=False):
    """Estimate the empty fraction strictly inside a fitted rectangle."""
    if d.mask is None or box.short <= 2 * d.eps:
        return 0.0
    inset = min(2 * d.eps, .18 * box.short)
    def samples(size):
        half = size/2 - inset
        count = min(192, max(9, round(2*half)+1)) if dense else 9
        return np.linspace(-half, half, count)

    points = box.center + box.u * (samples(box.w) + 1j*samples(box.h)[:, None])
    x, y = np.rint(points.real).astype(int), np.rint(points.imag).astype(int)
    valid = (x >= 0) & (x < d.mask.shape[1]) & (y >= 0) & (y < d.mask.shape[0])
    return float((~d.mask[y[valid], x[valid]]).mean()) if valid.any() else 0.0


@dataclass(frozen=True, slots=True)
class _Arc:
    i: int
    center: complex
    r: float
    start: float
    span: float
    semantic: str | None = None

    def overlap(self, other):
        return max(0., *(min(self.start+self.span, x+other.span) - max(self.start, x)
                         for x in (other.start-math.tau, other.start, other.start+math.tau)))


def _arc_geometry(arcs):
    result = []
    for i, a in enumerate(arcs):
        p, q = complex(a.x1, a.y1), complex(a.x2, a.y2)
        r = max(a.rx, abs(q-p)/2)
        if abs(q-p) < 1e-6 or r <= 0:
            continue
        c = complex(a.cx, a.cy)
        if max(abs(abs(z-c)-r) for z in (p, q)) > max(.5, .01*r):
            _, _, x, y = svg_arc_midpoint(a.x1, a.y1, r, a.large_arc, a.sweep, a.x2, a.y2)
            c = complex(x, y)
        start = (p if a.sweep else q) - c
        span = 2*math.asin(min(1., abs(q-p)/(2*r)))
        result.append(_Arc(i, c, r, math.atan2(start.imag, start.real) % math.tau,
                           math.tau-span if a.large_arc else span, a.semantic))
    return result


def _distinct_round_peers(d, radius, peers):
    """Count overlapping circle centers only once for row and grid evidence."""
    tol = max(2 * d.eps, .5 * radius)
    cells = defaultdict(list)
    distinct = []
    for p in peers:
        x, y = math.floor(p.real / tol), math.floor(p.imag / tol)
        if any(abs(p - q) <= tol for i in (x-1, x, x+1) for j in (y-1, y, y+1)
               for q in cells.get((i, j), ())):
            continue
        cells[x, y].append(p)
        distinct.append(p)
    return distinct


def _round_grid_support(d, center, radius, shapes):
    """Require a round node to sit on a measured grid intersection.

    A circular table top can have nearby chair strokes, but those strokes do
    not pass through the centre and therefore cannot satisfy this test.  The
    spacing is measured from parallel long members in the same neighbourhood
    or from repeated candidate nodes.
    """
    center = complex(center)
    minimum = max(8 * d.k, 1.25 * radius)
    nearby = [s for s in d.near(center, 8*radius + 6*d.k) if s.length >= minimum]
    if len(nearby) < 2:
        return False
    families = []
    for segment in nearby:
        placed = False
        for family in families:
            if _angle(segment.u, family[0].u) <= 5:
                family.append(segment)
                placed = True
                break
        if not placed:
            families.append([segment])
    offsets = []
    for family in families:
        if len(family) < 2:
            continue
        normal = 1j * family[0].u
        values = sorted((segment.mid-center).real * normal.real
                        + (segment.mid-center).imag * normal.imag
                        for segment in family)
        gaps = [b-a for a, b in pairwise(values) if b-a > max(2*d.eps, d.k)]
        if gaps:
            offsets.extend(gaps)
    peers = [p-center for p, other_radius, _, _ in shapes
             if p != center and .85*radius <= other_radius <= 1.18*radius
             and abs(p-center) > 2*radius]
    peers = _distinct_round_peers(d, radius, peers)
    for first, second in combinations(peers, 2):
        if _angle(first/abs(first), second/abs(second)) <= 5:
            offsets.append(abs(first-second))
    spacing = float(np.median(offsets)) if offsets else 0.0
    if not math.isfinite(spacing) or spacing <= 0:
        return False
    tolerance = .25 * spacing
    # A wide bay must not bring tangential chair strokes into the center.
    aligned = [s for s in nearby if s.distance(center) <= min(tolerance, .5*radius)]
    if len(aligned) < 2:
        return False
    orientations = []
    for segment in aligned:
        if not any(_angle(segment.u, axis) <= 5 for axis in orientations):
            orientations.append(segment.u)
    crossing = any(_angle(a, b) >= 55 for a, b in combinations(orientations, 2))
    interior = [s for s in aligned
                if s.length/2 > abs(s.local(center).real - s.length/2) + radius]
    four_way = any(_angle(a.u, b.u) >= 55 for a, b in combinations(interior, 2))
    repeated = any(
        abs(abs(peer) - spacing) <= tolerance or
        abs(abs(peer) / spacing - round(abs(peer) / spacing)) <= .25
        for peer in peers
    )
    return four_way or (crossing and repeated)


def _round_crop_support(d, center, radius):
    """A crop may end before the next parallel grid axis is visible."""
    members = [s for s in d.near(center, radius + d.eps)
               if s.length >= max(10*d.k, 2*radius)
               and abs(s.local(center).imag) <= .5*radius
               and d.lines[s.i].semantic in (None, "grid", "wall", "concrete_beam", "steel_beam")]
    through = [s for s in members if radius < s.local(center).real < s.length-radius]
    if any(_angle(a.u, b.u) >= 55 for a, b in combinations(through, 2)):
        return True
    # Several fits of the same arm (or parallel rails) count only once.
    arms = []
    for s in members:
        u = s.u if s.local(center).real < .5*s.length else -s.u
        if all(_dot(u, v) < .8 for v in arms):
            arms.append(u)
    return len(arms) >= 3


def _grid_quarter_rings(d, arcs, circles):
    """Join a rim split at both grid axes, including hollow column symbols."""
    groups = defaultdict(list)
    for arc in arcs:
        if (arc.semantic or not 6*d.k <= arc.r <= 24*d.k
                or abs(arc.span-math.pi/2) > .45):
            continue
        axes = [s for s in d.near(arc.center, .45*arc.r)
                if d.lines[s.i].semantic == "grid" and s.length >= 6*arc.r
                and arc.r < s.local(arc.center).real < s.length-arc.r]
        for a, b in combinations(axes, 2):
            if _angle(a.u, b.u) >= 80:
                groups[a, b].append(arc)
    for (a, b), parts in groups.items():
        if len(parts) != 4:
            continue
        center = b.a - b.u*a.local(b.a).imag / (b.u*a.u.conjugate()).imag
        ends = [(arc.center + arc.r*np.exp(1j*arc.start),
                 arc.center + arc.r*np.exp(1j*(arc.start+arc.span))) for arc in parts]
        ends.sort(key=lambda pair: math.atan2((pair[0]-center).imag, (pair[0]-center).real))
        radius = float(np.mean([abs(p-center) for pair in ends for p in pair]))
        if (any(abs(end-start) > d.eps for (_, end), (start, _) in zip(ends, ends[1:]+ends[:1]))
                or any(abs(abs(p-center)-radius) > d.eps for pair in ends for p in pair)
                or any(abs(complex(c.cx, c.cy)-center) <= radius+c.r+2*d.k for c in circles)):
            continue
        yield center, radius, tuple(arc.i for arc in parts), None


def _filled_ring_core(d, center, r):
    """Measure only the interior, excluding the rim and clipped pixels."""
    if d.mask is None:
        return False
    x, y = round(center.real), round(center.imag)
    half = max(1, round(.6*r))
    core = d.mask[max(0, y-half):max(0, y+half+1), max(0, x-half):max(0, x+half+1)]
    return bool(core.size and core.mean() >= .52)


def _near_column_number(d, center, r):
    return any(abs(tag.point-center) <= max(24*d.k, 3*r)
               for kind in ("concrete_column", "steel_column") for tag in d.tags[kind])


def _axis_ring(d, center, r):
    """A one-sided radial leader is not a bearing, even in a row of rings."""
    tol = max(d.eps, .25*r)
    contacts = []
    diameter = False
    for s in d.near(center, r + tol + d.eps):
        a, b = sorted((s.a-center, s.b-center), key=abs)
        if abs(s.local(center).imag) > tol:
            continue
        if abs(b) <= r + tol:
            # A diameter separating the two fields of a grid bubble can
            # itself be vectorized as two radii.
            diameter |= (abs(a) <= tol and abs(b) >= r-tol) or (
                abs(a) >= r-tol and _dot(a, b) < 0
            )
            continue
        if abs(a) > r + tol and _dot(a, b) < 0:
            return False  # through axis
        # Vectorization can trim a radial leader just outside the rim
        # or extend it partway into the hollow center.
        if abs(b) >= 1.8*r:
            contacts.append(b/abs(b))
    if not contacts and not diameter:
        # A cropped grid head may lose its leader altogether. At a sheet
        # edge, a row of empty rings alone cannot establish a bearing.
        if d.mask is None:
            return False
        h, w = d.mask.shape
        margin = min(center.real, center.imag, w-1-center.real, h-1-center.imag)
        if margin > 2*r or _near_column_number(d, center, r):
            return False
    if contacts and any(_dot(contacts[0], u) < .8 for u in contacts[1:]):
        return False
    # Filled disks can have one exposed support at the edge of a crop.
    return not _filled_ring_core(d, center, r)


def _seated_ring(d, center, r, arcs):
    """Keep a hollow top with radial chair backs out of column voting."""
    if _near_column_number(d, center, r):
        return False
    backs = []
    for s in d.near(center, 2*r):
        v = s.mid-center
        if (d.lines[s.i].semantic in (None, "chair") and not d.lines[s.i].is_dashed
                and .15*r <= s.length <= 1.25*r and 1.05*r <= abs(v) <= 2*r
                and abs(_dot(s.u, v)) <= .3*abs(v)):
            backs.append((v, s.length))
    for a in arcs:
        v = a.center-center
        if (a.semantic in (None, "chair") and 1.05*r <= abs(v) <= 2*r
                and .08*r <= a.r <= .65*r and 1.45 <= a.span <= 3.9
                and _dot(np.exp(1j*(a.start+a.span/2)), v) >= .85*abs(v)):
            backs.append((v, 2*a.r))
    if len(backs) < 3 or _filled_ring_core(d, center, r):
        return False
    # Three similarly sized strokes distributed around the rim. Opposite
    # sides of one chair must not count as two seats.
    for seed, size in backs:
        directions = []
        for v, length in backs:
            if abs(length-size) > .3*size or abs(abs(v)-abs(seed)) > .22*r:
                continue
            u = v/abs(v)
            if all(_dot(u, w) < .8 for w in directions):
                directions.append(u)
        if len(directions) >= 3:
            angles = sorted(math.atan2(u.imag, u.real) for u in directions)
            if max(b-a for a, b in pairwise(angles + [angles[0]+math.tau])) <= math.pi+.1:
                return True
    return False


def _round_columns(d, arcs, circles, excluded):
    shapes = [(complex(c.cx, c.cy), c.r, (), i) for i, c in enumerate(circles)
              if i not in excluded and 2.5*d.k <= c.r <= 48*d.k
              and not d.geometry_protected(complex(c.cx, c.cy), radius=c.r)]
    halves = [a for a in arcs if a.semantic in (None, "concrete_column")
              and abs(a.span-math.pi) <= .18 and a.r <= 48*d.k
              and not d.geometry_protected(a.center, radius=a.r)]
    paired = set()
    for ring in _grid_quarter_rings(d, arcs, circles):
        if paired.intersection(ring[2]):
            continue
        shapes.append(ring)
        paired.update(ring[2])
    for a, b in combinations(halves, 2):
        if (a.i not in paired and b.i not in paired and abs(a.center-b.center) <= d.eps
                and abs(a.r-b.r) <= d.eps and a.overlap(b) <= .20):
            shapes.append(((a.center+b.center)/2, (a.r+b.r)/2, (a.i, b.i), None))
            paired.update((a.i, b.i))
    # A reserved circle can also be represented by a pair of semicircles
    # or a second fit. Neither may lend row or spacing evidence to peers.
    reserved = [(complex(c.cx, c.cy), c.r) for i, c in enumerate(circles) if i in excluded]
    shapes = [(p, r, ids, i) for p, r, ids, i in shapes
              if not (ids and d.geometry_protected(p, radius=r))
              and not any(abs(p-q) <= d.eps and abs(r-size) <= d.eps for q, size in reserved)
              and not _axis_ring(d, p, r) and not _seated_ring(d, p, r, arcs)]
    nodes = []
    for center, r, ids, i in shapes:
        if d.floor_plan and r < 8*d.k:
            continue
        # A whole circle and two separately fitted halves describe one
        # footprint. Prefer the full circle, which enters shapes first.
        if any(abs(center-p) <= d.eps and abs(r-size) <= d.eps for p, size in nodes):
            continue
        crossing, ends = _connections(d, center, r)
        peers = [p-center for p, radius, _, _ in shapes if .9*r <= radius <= 1.1*r
                 and 2*r < abs(p-center) <= 60*r]
        peers = _distinct_round_peers(d, r, peers)
        row = any(_angle(x/abs(x), y/abs(y)) <= 5 for x, y in combinations(peers, 2))
        if d.floor_plan and not d.structural and not crossing and not row:
            continue
        crop_support = not d.full and _round_crop_support(d, center, r)
        if not (crossing or row or len(ends) >= 2 or (d.structural and ends) or crop_support):
            continue
        dark = not row and r >= 3.5*d.k and _filled_ring_core(d, center, r)
        # A filled disk can be supported at a single crossing, without enough
        # parallel axes to measure spacing. One line alone may be a drain.
        if dark and len(ends) < 2 and not crop_support:
            axes = [s for s in d.near(center, .5*r) if s.length >= max(10*d.k, 1.5*r)
                    and r < s.local(center).real < s.length-r]
            if not any(_angle(a.u, b.u) >= 55 for a, b in combinations(axes, 2)):
                continue
        if not (dark or row or crop_support or len(ids) == 4
                or _round_grid_support(d, center, r, shapes)):
            continue
        if "concrete_column" in d.allowed:
            if ids:
                d.result.arc_labels.update(dict.fromkeys(ids, "concrete_column"))
            else:
                d.result.circle_labels[i] = "concrete_column"
        nodes.append((center, r))
    return nodes, paired


def _attached_cap_edges(d, a, b, cap_edges):
    geometry = _wall_pair_geometry(a, b, 2.5 * max(1.5 * d.k, 1.0))
    if geometry is None:
        return set()
    _, gap, (lo, hi), _, _normal, _ = geometry
    released = {a.i, b.i}
    tolerance = max(2.5 * d.eps, .10 * gap)
    for cap in d.segs:
        if cap.i not in cap_edges or cap.i in released or _angle(cap.u, a.u) < 82:
            continue
        along = (cap.mid - a.a) * a.u.conjugate()
        if min(abs(along.real - lo), abs(along.real - hi)) > tolerance:
            continue
        if (min(a.distance(cap.a), a.distance(cap.b)) <= 2 * d.eps and
                min(b.distance(cap.a), b.distance(cap.b)) <= 2 * d.eps and
                cap.length <= 2.8 * gap + 6 * d.k):
            released.add(cap.i)
    return released


def _disk_bounds(d, center, radius):
    half = int(math.ceil(radius + 4 * d.k + 2))
    x, y = math.floor(center.real), math.floor(center.imag)
    h, w = d.mask.shape
    return max(0, x - half), min(w, x + half + 1), max(0, y - half), min(h, y + half + 1)


def _filled_disk_radii(d, center, radii):
    """Test the exact interior ink threshold using one distance map per junction."""
    x0_m, x1_m, y0_m, y1_m = _disk_bounds(d, center, float(radii[-1]))
    if x1_m <= x0_m or y1_m <= y0_m:
        return
    yy_m, xx_m = np.ogrid[y0_m:y1_m, x0_m:x1_m]
    dist_max = np.hypot(xx_m - center.real, yy_m - center.imag)
    local_max = d.mask[y0_m:y1_m, x0_m:x1_m]
    for radius in radii:
        x0, x1, y0, y1 = _disk_bounds(d, center, float(radius))
        if x1 <= x0 or y1 <= y0:
            continue
        window = (slice(y0 - y0_m, y1 - y0_m), slice(x0 - x0_m, x1 - x0_m))
        inner = dist_max[window] <= radius
        if not inner.any() or float(local_max[window][inner].mean()) < .70:
            continue
        yield radius


def _disk_metrics(d, center, radius):
    if d.mask is None or d.mask.ndim != 2 or not (math.isfinite(center.real) and math.isfinite(center.imag) and math.isfinite(radius) and radius > 0):
        return None
    x0, x1, y0, y1 = _disk_bounds(d, center, radius)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.indices((y1 - y0, x1 - x0))
    xx = xx + x0
    yy = yy + y0
    distance = np.hypot(xx - center.real, yy - center.imag)
    local = d.mask[y0:y1, x0:x1]
    inner = distance <= radius
    outer = (distance >= radius + 2 * d.k) & (distance <= radius + 4 * d.k)
    boundary = (distance >= radius - 1.5 * d.k) & (distance < radius)
    spokes = np.zeros_like(outer)
    for segment in d.near(center, radius + 4 * d.k + d.eps):
        if segment.distance(center) > radius + 1.5 * d.k:
            continue
        q = ((xx + 1j * yy) - segment.a) * segment.u.conjugate()
        perpendicular = np.abs(q.imag)
        longitudinal = np.maximum.reduce((-q.real, q.real - segment.length, np.zeros_like(q.real)))
        spokes |= np.hypot(longitudinal, perpendicular) <= max(1.5 * d.k, 1.0)
    if not inner.any() or not outer.any() or not (outer & ~spokes).any():
        return None
    radii = np.linspace(radius - 1.5 * d.k, radius + 1.5 * d.k, 7)
    angles = np.linspace(0, math.tau, 72, endpoint=False)
    samples = center + radii[:, None] * np.exp(1j * angles)[None, :]
    sx = np.rint(samples.real).astype(int)
    sy = np.rint(samples.imag).astype(int)
    valid = ((sx >= 0) & (sx < d.mask.shape[1]) &
             (sy >= 0) & (sy < d.mask.shape[0]))
    angular_values = np.zeros(len(angles), dtype=float)
    for i in range(len(angles)):
        if valid[:, i].any():
            angular_values[i] = d.mask[sy[:, i][valid[:, i]], sx[:, i][valid[:, i]]].mean()
    interior = float(local[inner].mean())
    exterior = float(local[outer & ~spokes].mean())
    if not np.any(boundary):
        return None
    contrast = float(local[boundary].mean()) - exterior
    angular = float(np.mean(angular_values >= .5))
    return interior, exterior, contrast, angular


def _recover_filled_columns(d, curves, circles, blocked_circles):
    if d.mask is None or d.mask.ndim != 2 or "concrete_column" not in d.allowed:
        return []
    points = []
    segs = [s for s in d.segs if s.length >= 4 * d.k and not d.lines[s.i].is_dashed]
    for s in segs:
        for i in sorted(d.grid.query(s.a, s.b, d.eps)):
            if i <= s.i:
                continue
            t = d.segs[i]
            if t.length < 4 * d.k or d.lines[t.i].is_dashed:
                continue
            for a, b in product((s.a, s.b), (t.a, t.b)):
                if abs(a - b) <= min(d.eps, .42 * min(s.length, t.length)) and _angle(s.u, t.u) >= 55:
                    points.append(.5 * (a + b))
            if abs(_dot(s.u, t.u)) <= .35:
                loc = s.local(t.a)
                v = t.u * s.u.conjugate()
                if abs(v.imag) > 1e-6:
                    y = -loc.imag / v.imag
                    x = loc.real + y * v.real
                    if -d.eps <= x <= s.length + d.eps and -d.eps <= y <= t.length + d.eps:
                        points.append(s.a + s.u * x)
    cell = max(1.0, 3.0 * d.k)
    buckets = defaultdict(list)
    candidates = []
    for point in sorted(points, key=lambda value: (value.real, value.imag)):
        cx, cy = math.floor(point.real / cell), math.floor(point.imag / cell)
        if any(abs(point - other) <= 3 * d.k
               for ix in range(cx - 1, cx + 2) for iy in range(cy - 1, cy + 2)
               for other in buckets.get((ix, iy), ())):
            continue
        buckets[cx, cy].append(point)
        candidates.append(point)
    shapes = [(complex(c.cx, c.cy), c.r, math.tau, i in blocked_circles, False)
              for i, c in enumerate(circles)]
    shapes.extend((a.center, a.r, a.span, False, a.semantic is None and a.i not in d.result.arc_labels)
                  for a in curves)
    accepted = []
    radii = np.arange(8 * d.k, 24 * d.k + .25 * d.k, .5 * d.k)
    for point in candidates:
        if d.geometry_protected(point):
            continue
        px, py = int(round(point.real)), int(round(point.imag))
        x0, x1 = max(0, px - 4), min(d.mask.shape[1], px + 5)
        y0, y1 = max(0, py - 4), min(d.mask.shape[0], py + 5)
        if x1 <= x0 or y1 <= y0 or not d.mask[y0:y1, x0:x1].mean() >= .45:
            continue
        nearby_unblocked = [s for s in d.near(point, 25 * d.k + d.eps)
                            if s.i not in d.blocked and not d.lines[s.i].is_dashed and s.length >= 12 * d.k]
        if not nearby_unblocked:
            continue
        junction = [s for s in d.near(point, 2.5 * d.k + d.eps)
                    if not d.lines[s.i].is_dashed and s.length >= 4 * d.k]
        if not any(_angle(a.u, b.u) >= 55 for a, b in combinations(junction, 2)):
            continue
        nearby = [(abs(point-center), size, span, blocked, free_arc)
                  for center, size, span, blocked, free_arc in shapes
                  if abs(point-center) <= radii[-1] + size + 2*d.k]
        best = None
        for radius in _filled_disk_radii(d, point, radii):
            if any(blocked and distance <= radius + size + 2*d.k
                   for distance, size, _, blocked, _ in nearby):
                continue
            # Only an unclaimed rim can belong to the disk itself. A lone
            # arc inside even the smallest disk still needs grid support.
            # All radii must pass the high-contrast disk test below.
            conflicts = [(distance, size, span) for distance, size, span, _, free_arc in nearby
                         if .5*radius <= size <= 2*radius and distance <= radius + size + 2*d.k
                         and not (free_arc and distance <= .45*radius and abs(size-radius) <= .35*radius
                                  and (distance+size >= radii[0] or len(nearby) > 1))]
            if conflicts and (
                    any(span >= math.pi/2 or distance + size > radius + d.eps
                        for distance, size, span in conflicts)
                    or not _round_grid_support(d, point, radius, ())):
                continue
            if any(abs(point - complex(t.x, t.y)) <= radius + max(2 * t.font_size, .7 * len(t.content) * t.font_size)
                   for t in d.texts):
                continue
            metrics = _disk_metrics(d, point, float(radius))
            if metrics is None:
                continue
            interior, exterior, contrast, angular = metrics
            if interior < .70 or exterior > .25 or contrast < .65 or angular < .92:
                continue
            score = interior + contrast + angular - exterior
            if best is None or score > best[0]:
                best = score, float(radius)
        if best is None:
            continue
        radius = best[1]
        if d.geometry_protected(point, radius=radius):
            continue
        if any(abs(point - center) <= max(radius, size) for center, size in accepted):
            continue
        recovered = CirclePrimitive(point.real, point.imag, radius,
                                    semantic="concrete_column", stroke_width=1.5)
        d.result.recovered_circles.append((recovered, "concrete_column"))
        accepted.append((point, radius))
        for segment in d.near(point, radius + 2.0 * d.k):
            line = d.lines[segment.i]
            if (line.semantic is None and segment.i not in d.claims and
                    segment.i not in d.protected and segment.i not in d.blocked and
                    segment.length <= 2.2 * radius and
                    max(abs(segment.a - point), abs(segment.b - point)) <= radius + 1.5 * d.k):
                d.result.suppressed_line_indices.add(segment.i)
    return accepted


def _tag_score(s, tag, radius):
    angle = _angle(s.u, tag.u)
    distance = s.distance(tag.point)
    if angle > 15 or distance > radius:
        return math.inf
    return distance / tag.height + angle/15


def _closest_by_tag(members, tags, reach):
    """A beam designation can describe one local member, not every nearby rail."""
    matches = set()
    for tag in tags:
        best = min(((_tag_score(s, tag, reach*tag.height+pad), key)
                    for key, s, pad in members), default=None)
        if best and math.isfinite(best[0]):
            matches.add(best[1])
    return matches


def _supported(p, nodes, beams, tol):
    return (any(abs(c-p) <= r*1.45 + tol for c, r in nodes)
            or any(s.distance(p) <= width/2 + tol for s, width in beams))


def _spans(s, nodes, beams, tol):
    return all(_supported(p, nodes, beams, tol) for p in (s.a, s.b))


def _parallel_ink(d, s, widths, tail=None):
    """Check one fixed offset along the rail and any disputed end interval."""
    if d.mask is None:
        return False
    for width in sorted(widths):
        for sign in (-1, 1):
            shift = sign*1j*width*d.k*s.u
            if (d.ink(s.a+shift, s.b+shift, .08) >= .9
                    and (tail is None or d.ink(tail[0]+shift, tail[1]+shift, .08) >= .9)):
                return True
    return False


def _offset_coverage(d, points, normals, widths):
    """Test whole companion tracks at constant offsets, including curved ones."""
    shifts = np.asarray(sorted(widths), dtype=float)*d.k
    shifts = np.concatenate((shifts, -shifts))
    samples = points + shifts[:, None]*normals
    ink = _pixels_from_image(d.mask, samples)
    # A fitted stroke can drift by a pixel across the run. Keep the two
    # sides separate so two unrelated half tracks cannot supply one mate.
    tracks = ink.reshape(2, len(widths), -1)
    return np.max((tracks[:, 1:] | tracks[:, :-1]).mean(axis=2))


def _framing_spans(d, candidates, pairs, overlaps, nodes):
    """Resolve secondary joists and interrupted beam rails on dense frames.

    Infer a section scale from long pairs. Equal spacing of adjacent joists
    can exceed a beam width many times over and is not evidence of concrete.
    Require two transverse supports and an independent neighboring span for
    these singles. Never use one inferred joist to support the next.
    """
    width_votes = Counter(round(p.gap/d.k) for p in pairs
                          if p.overlap >= .6 and p.axis.length >= max(50*d.k, 5*p.gap))
    if not width_votes:
        return set(), set(), ()
    mode, count = width_votes.most_common(1)[0]
    if count < 12 or mode > 18:
        return set(), set(), ()
    upper = max(10, min(round(1.5*mode), 20))
    widths = range(3, upper+1)
    rails, singles = set(), []
    for s in candidates:
        if s.length < 22*d.k:
            continue
        points = s.a + np.linspace(.06, .94, min(160, math.ceil(s.length)))*(s.b-s.a)
        coverage = _offset_coverage(d, points, 1j*s.u, widths)
        # A rim or a column may own only a short interval of a long rail.
        # Leave arbitration to materialize(), which gives both priority.
        if coverage >= (.90 if s.length < 30*d.k else .79):
            if s.i in overlaps:
                # Never promote a centered grid axis flanked on both sides.
                if any(d.ink(s.a+shift, s.b+shift, .08) >= .80
                       and d.ink(s.a-shift, s.b-shift, .08) >= .80
                       for shift in (1j*s.u*w*d.k for w in widths)):
                    continue
            rails.add(s.i)
            continue
        if (s.i in overlaps or s.i in d.claims or coverage >= .68
                or not 35*d.k <= s.length <= 500*d.k):
            continue
        bearings = []
        for p in (s.a, s.b):
            if _supported(p, nodes, (), 2*d.eps):
                bearings.append(2)
                continue
            tracks = [t for t in d.near(p, max(10, mode)*d.k) if _angle(s.u, t.u) >= 80
                      and t.length >= 25*d.k and not d.lines[t.i].is_dashed]
            # An interior T on a long transverse member is stronger than
            # contact with another endpoint (e.g. a dimension chain).
            interior = any(t.length >= 70*d.k and 10*d.k < t.local(p).real < t.length-10*d.k
                           for t in tracks)
            bearings.append(2 if interior else int(bool(tracks)))
        if all(bearings):
            singles.append((s, sum(bearings)))
    joists = set()
    for s, strength in singles:
        if strength == 4 and 60*d.k <= s.length <= 300*d.k:
            joists.add(s.i)
    for (s, _), (t, _) in combinations(singles, 2):
        if _angle(s.u, t.u) > 3:
            continue
        offset = s.local(t.mid)
        if not upper*d.k < abs(offset.imag) <= min(180*d.k, 2*s.length):
            continue
        if abs(offset.real-s.length/2) + .5*abs(s.length-t.length) <= 7*d.eps:
            joists.update((s.i, t.i))
    # Dense structural framing can carry valid steel joists even when OCR
    # reduced every G/XZGL callout to a single glyph.  The span geometry above
    # already requires repeated widths and transverse bearings, so keep those
    # high-confidence candidates instead of discarding the whole family.
    return rails, joists, widths


def _beam_line_width(d, segment):
    line = d.lines[segment.i]
    value = line.ink_width if line.ink_width is not None else line.stroke_width
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 1.5
    return max(.5, value) / d.k


def _collinear_connected(a, b, tolerance):
    if _angle(a.u, b.u) > 3.0:
        return False
    for p in (b.a, b.b):
        if a.distance(p) <= tolerance:
            return True
    return min(abs(a.a-b.a), abs(a.a-b.b), abs(a.b-b.a), abs(a.b-b.b)) <= tolerance


def _propagate_seeded_steel(d, candidates, seeds):
    """Propagate only through connected, collinear, same-width fragments."""
    seeds = {i for i in seeds if i in {s.i for s in candidates}}
    if not seeds:
        return set()
    initial = {d.segs[i] for i in seeds}
    widths = [_beam_line_width(d, s) for s in initial]
    propagated = set(seeds)
    tolerance = max(2.5 * d.eps, 3 * d.k)
    for s in candidates:
        if s.i in propagated or d.lines[s.i].semantic == "concrete_beam":
            continue
        width = _beam_line_width(d, s)
        if not any(abs(width - known) <= max(.9, .35 * known) for known in widths):
            continue
        if any(_collinear_connected(seed, s, tolerance) for seed in initial):
            propagated.add(s.i)
    return propagated - seeds


def _has_parallel_member(d, segment, candidates):
    for other in candidates:
        if other.i == segment.i or _angle(other.u, segment.u) > 4.5:
            continue
        local = segment.local(other.mid)
        if 4 * d.k <= abs(local.imag) <= 26 * d.k:
            lo, hi = sorted(segment.local(p).real for p in (other.a, other.b))
            overlap = min(segment.length, hi) - max(0., lo)
            if overlap >= .65 * min(segment.length, other.length):
                return True
    return False


def _curtain_pair(d, pair, nodes):
    """Keep exterior walls and multi-rail glazing available to the wall pass."""
    axis, gap = pair.axis, pair.gap
    # A continuous facade can run along the outer column row. For a
    # coextensive pair, require clear separation from the support centers
    # so a beam centered on the last row is still eligible.
    if len(nodes) >= 4:
        offsets = [axis.local(center).imag for center, _ in nodes]
        low, high = min(offsets), max(offsets)
        clearance = d.eps if pair.overlap >= .7 else -d.eps
        if high-low >= 4*gap and (low > clearance or high < -clearance):
            return True
    # Check the two adjacent pairs too. A long outer face often spans
    # several bays while the inner rails stop at each mullion.
    for rail in d.near(axis.mid, 1.8*gap):
        if (rail.i in pair.ids or d.lines[rail.i].is_dashed or
                d.lines[rail.i].semantic == "grid" or _angle(rail.u, axis.u) > 3):
            continue
        a, b = axis.local(rail.a), axis.local(rail.b)
        lo, hi = sorted((a.real, b.real))
        if min(axis.length, hi) - max(0., lo) < .7*axis.length:
            continue
        offset = abs(rail.local(axis.mid).imag)
        if offset <= .25*gap or abs(offset-1.5*gap) <= .25*gap:
            return True
    # A fused middle ridge can disappear during vectorization.
    return d.mask is not None and gap >= 6*d.k and d.ink(axis.a, axis.b, .1) >= .80


def _curtain_pier_faces(d, pairs):
    """Split a shared facade line at supported piers between glazing runs."""
    runs = defaultdict(list)
    for p in pairs:
        face, inner = sorted((p.first, p.second), key=lambda s: -s.length)
        if (face.length < 2*inner.length or p.axis.length < 5*p.gap
                or not any(k == "concrete_column" for _, _, k in d.claims.get(face.i, ()))):
            continue
        lo, hi = sorted((face.local(inner.a).real, face.local(inner.b).real))
        if lo < -d.eps or hi > face.length+d.eps:
            continue
        # Both inner strokes must stop at the same jambs. An ordinary
        # interrupted beam pair cannot establish a curtain section.
        if any(t.i not in p.ids and t.i not in d.protected and abs(t.length-inner.length) <= 2*d.eps
               and max(t.distance(p.axis.a), t.distance(p.axis.b)) <= d.eps
               for t in d.near(p.axis.mid, d.eps)):
            runs[face.i].append((lo, hi, face.local(inner.mid).imag))
    for i, spans in runs.items():
        face = d.segs[i]
        for (_, a, gap), (b, _, offset) in pairwise(sorted(spans)):
            if abs(offset-gap) > d.eps or not abs(gap) < b-a < 7*abs(gap):
                continue
            ends = [face.a+x*face.u for x in (a, b)]
            if any(d.edge(z, z+1j*face.u*gap).coverage < .9 for z in ends):
                continue
            # Require two transverse faces terminating on the opposite
            # side of the pier. Leave the glazing to the wall pass.
            bearings = [x for j, x in d.crossings[i].items() if a <= x <= b
                        and j not in d.protected and d.segs[j].length >= 3*abs(gap)
                        and face.local(d.segs[j].mid).imag * gap < 0
                        and min(face.distance(z) for z in (d.segs[j].a, d.segs[j].b)) <= d.eps]
            if bearings and max(bearings)-min(bearings) >= .5*abs(gap):
                d.claim(face, "concrete_column", *ends)


def _frame_chain(d, seed, eligible):
    """Follow touching end points, never extrapolate across missing ink."""
    ids = {seed.i}
    ends = []
    for point, sign in ((seed.a, -1), (seed.b, 1)):
        current = seed
        while True:
            choices = [(sign * _dot(q-point, seed.u), t.i, q)
                       for t, q in d.joints[current.i, point]
                       if t.i not in ids and eligible(t)
                       and abs(seed.local(q).imag) <= d.eps
                       and sign * _dot(q-point, seed.u) >= .95*t.length]
            if not choices:
                break
            _, i, point = max(choices)
            ids.add(i)
            current = d.segs[i]
        ends.append(point)
    return _Segment.make(*ends), ids


def _frame_end_sections(d, edge, offset, pairs, paired, columns, eligible):
    """Find repeated square bearings where paired beams end on a perimeter."""
    width = abs(offset)
    sections = []
    for p in pairs:
        if (abs(p.gap-width) > max(d.eps, .15*width) or p.axis.length < 3*width
                or abs(_dot(p.axis.u, edge.u)) > .05
                or p.axis not in paired.get(p.first.i, ())):
            continue
        near, far = sorted((p.axis.a, p.axis.b), key=edge.distance)
        if (edge.distance(near) > d.eps or edge.local(far).imag*offset <= 0
                or not any(b.distance(far) <= 2*d.eps for b in columns)):
            continue
        x = edge.local(near).real
        if not width < x < edge.length-width:
            continue
        if any(min(edge.distance(t.a), edge.distance(t.b)) > d.eps for t in (p.first, p.second)):
            continue
        a = edge.a + (x-p.gap/2)*edge.u
        box = d.box(a, a + edge.u*complex(p.gap, offset), edge.u, .85)
        if (box is None or any(not eligible(d.segs[i]) for i in box.ids) or d.box_protected(box)
                or any(abs(box.center-b.center) < width for b in sections)
                or any(b.distance(box.center) <= d.eps for b in columns)):
            continue
        sections.append(box)
    return sections if len(sections) >= 3 else []


def _frame_tips(d, mate, end, width):
    """Prefer touching fragments, then look across a short, inked seam."""
    yield from d.joints[mate.i, end]
    if d.mask is None:
        return
    reach = min(2*d.eps, .35*width)
    for tip in d.near(end, reach):
        if tip.i == mate.i or tip.length > width:
            continue
        start, q = sorted((tip.a, tip.b), key=lambda p: abs(p-end))
        if (not d.eps < abs(start-end) <= reach or abs(mate.local(start).imag) > d.eps
                or abs(q-end) > width or abs(_dot(mate.u, tip.u)) < .9):
            continue
        if d.ink(end, start) >= .9:
            yield tip, q


def _blocked_frame_extension(d, a, b, paired):
    """Check the whole extension, including the seam before a short tip."""
    span = _Segment.make(a, b)
    for t in d.near(span.mid, .5*span.length + d.eps):
        if abs(_dot(t.u, span.u)) > .9:
            if t.i in d.protected:
                lo, hi = sorted((span.local(t.a).real, span.local(t.b).real))
                if (min(hi, span.length) > max(lo, 0.)
                        and t.distance(a + span.u*(max(lo, 0.)+min(hi, span.length))/2) <= d.eps):
                    return True
            continue
        if abs(_dot(t.u, span.u)) > .35:
            continue
        x = -t.local(a).imag / (span.u*t.u.conjugate()).imag
        if not -d.eps <= x < span.length-d.eps:
            continue
        y = t.local(a + x*span.u).real
        if not -d.eps <= y <= t.length+d.eps:
            continue
        if (t.i in paired or d.lines[t.i].semantic in ("concrete_column", "steel_column")
                or any(k.endswith("_column") and lo-d.eps <= y <= hi+d.eps
                       for lo, hi, k in d.claims.get(t.i, ()))):
            return True
    return False


def _inked_frame_corner(d, p, direction, width, paired, free):
    """Find a paired return whose own endpoint is clipped at the same corner."""
    reach = .35*width
    nearest = p
    limit = reach
    for t in d.near(p, math.sqrt(2)*reach):
        if t.i not in paired or not free(t) or abs(_dot(direction, t.u)) > .1:
            continue
        along = -t.local(p).imag / (direction*t.u.conjugate()).imag
        if not d.eps < along <= limit:
            continue
        q = p + along*direction
        end = min((t.a, t.b), key=lambda z: abs(z-q))
        gap = abs(q-end)
        # The return may stop short too, but must not run through the corner.
        if gap > reach or gap > t.distance(q)+d.eps:
            continue
        if not any(max(gap, along) <= .35 * 2*abs(t.local(axis.mid).imag)
                   and -d.eps <= axis.local(end).real <= axis.length+d.eps
                   for axis in paired[t.i]):
            continue
        if (d.ink(p, q) >= .9 and (gap <= d.eps or d.ink(end, q) >= .9)
                and not _blocked_frame_extension(d, p, q, paired)
                and (gap <= d.eps or not _blocked_frame_extension(d, end, q, paired))):
            nearest = q
            limit = along
    return nearest


def _finish_frame_mate(d, mate, width, paired, eligible, used):
    """Follow a short corner fragment only to an independently paired return."""
    if any(k != "concrete_beam" for _, _, k in d.claims.get(mate.i, ())):
        return
    ends = [mate.a, mate.b]
    absorbed = set()
    for index, end in enumerate(ends):
        for tip, q in _frame_tips(d, mate, end, width):
            if (tip.length > width or abs(q-end) > width or not eligible(tip) or tip.i in d.claims
                    or abs(_dot(mate.u, tip.u)) < .9 or abs(mate.local(q).imag) > d.eps
                    or (2*index-1)*_dot(q-end, mate.u) < .9*tip.length):
                continue
            if (any(t.i in paired and eligible(t) and abs(_dot(t.u, mate.u)) <= .1
                    for t, _ in d.joints[tip.i, q])
                    and not _blocked_frame_extension(d, end, q, paired)):
                ends[index] = q
                absorbed.add(tip.i)
                break
    if absorbed:
        a, b = ends
        line = replace(d.lines[mate.i], x1=a.real, y1=a.imag, x2=b.real, y2=b.imag)
        d.frame_edges[mate.i] = line, "concrete_beam", absorbed
        used.update(absorbed | {mate.i})


def _continuous_frame_edges(d, pairs, paired, steel, overlaps, columns, nodes):
    """Resolve the common outside face after individual clear spans win."""
    if not (d.structural and d.generic_beams) or d.architectural:
        return
    mates = defaultdict(list)
    for p in pairs:
        for rail, mate in ((p.first, p.second), (p.second, p.first)):
            if p.axis.length < max(3*p.gap, .85*mate.length):
                continue
            if mate.i in steel:
                kind = "steel_beam"
            elif p.axis in paired.get(rail.i, ()) or d.lines[mate.i].semantic == "concrete_beam":
                kind = "concrete_beam"
            else:
                continue
            mates[rail.i].append((mate, kind))

    used = set()
    fixed = {i for b in columns if b.solid for i in b.ids}
    for i in sorted(mates, key=lambda i: -d.segs[i].length):
        if i in used:
            continue
        seed = d.segs[i]
        kind = mates[i][0][1]
        if kind not in d.allowed:
            continue

        def eligible(t, kind=kind):
            return (t.i not in used and t.i not in d.protected and t.i not in overlaps
                    and t.i not in fixed and d.lines[t.i].semantic in (None, kind)
                    and all(k in (kind, "concrete_column") or (kind == "steel_beam" and k == "steel_column")
                            for _, _, k in d.claims.get(t.i, ())))

        if not eligible(seed):
            continue
        edge, ids = _frame_chain(d, seed, eligible)
        spans = [(edge.local(t.mid).imag, t, label) for j in ids for t, label in mates.get(j, ())]
        if len(spans) < 2:
            continue
        offset = float(np.median([v for v, _, _ in spans]))
        width = abs(offset)
        if any(label != kind or abs(v-offset) > max(d.eps, .12*width) for v, _, label in spans):
            continue
        intervals = sorted(tuple(sorted((edge.local(t.a).real, edge.local(t.b).real)))
                           for _, t, _ in spans)
        gaps = [b[0]-a[1] for a, b in pairwise(intervals)]
        if (min(gaps) < -d.eps or max(gaps) < .45*width or max(gaps) > 5*width
                or sum(b-a for a, b in intervals) < .65*edge.length):
            continue
        # A naked pair with a gap could just be two unrelated rails.
        # Require a flush column face or two inward frame returns, and
        # reject interior beams crossed by outward framing.
        flush = any(k.endswith("_column") for j in ids for _, _, k in d.claims.get(j, ()))
        corners = set()
        outward = False
        for j in d.grid.query(edge.a, edge.b, 2*d.eps):
            t = d.segs[j]
            if (t.i in d.protected or t.length < 2*width or abs(_dot(t.u, edge.u)) > .1
                    or d.lines[j].semantic == "grid"):
                continue
            a, b = edge.local(t.a), edge.local(t.b)
            x = (a.real+b.real)/2
            if not -2*d.eps <= x <= edge.length+2*d.eps:
                continue
            lo, hi = sorted((a.imag/offset, b.imag/offset))
            if lo < -1 and hi >= -d.eps/width and (j in paired or j in steel):
                outward = True
                break
            if lo <= 2*d.eps/width and hi >= 1.5 and min(x, edge.length-x) <= 2*d.eps:
                corners.add(0 if x < edge.length/2 else 1)
        if outward or not (flush or len(corners) == 2):
            continue
        # Inside faces stop one beam width short of a verified return.
        # Still require companion ink along the rest of a long tail.
        shift = 1j*edge.u*offset
        tails = ((width if 0 in corners else 0., intervals[0][0]),
                 (intervals[-1][1], edge.length - (width if 1 in corners else 0.)))
        if any(b-a > 3*width and (d.mask is None or
               d.ink(edge.a+a*edge.u+shift, edge.a+b*edge.u+shift) < .8)
               for a, b in tails):
            continue
        # An outer seam may truncate the paired interval. A broken corner
        # on the inside can occur even when the outside is a single rail.
        if kind == "concrete_beam":
            for p in pairs:
                if p.axis not in paired.get(p.first.i, ()) or ids.isdisjoint(p.ids):
                    continue
                t = p.second if p.first.i in ids else p.first
                if len(ids) == 1 and p.axis.length < t.length-d.eps:
                    continue
                if eligible(t) and all(-d.eps <= z.real <= edge.length+d.eps
                                       and abs(z.imag-offset) <= max(d.eps, .12*width)
                                       for z in (edge.local(t.a), edge.local(t.b))):
                    d.claim(t, "concrete_beam")
                    _finish_frame_mate(d, t, width, paired, eligible, used)
        if kind == "concrete_beam" and len(corners) == 2:
            for box in _frame_end_sections(d, edge, offset, pairs, paired, columns, eligible):
                columns[box] = "concrete_column"
                d.claim_box(box, "concrete_column")
                nodes.append((box.center, box.long/2))
        # Repeated bearings are distinct structural sections. Fill the
        # clear spans to the corners without overwriting those faces.
        faces = [edge.local(d.segs[j].a + .5*(a+b)*d.segs[j].u).real
                 for j in ids for a, b, k in d.claims.get(j, ()) if k.endswith("_column")]
        if faces and max(faces)-min(faces) > 2*width:
            for j in ids:
                d.claim(d.segs[j], kind)
            used.update(ids)
            continue
        line = d.lines[i]
        if len(ids) > 1:
            line = replace(line, x1=edge.a.real, y1=edge.a.imag, x2=edge.b.real, y2=edge.b.imag)
        d.frame_edges[i] = line, kind, ids - {i}
        used.update(ids)

    # The same clipped tips occur at interior junctions. Only finish a
    # single fully owned span here, never the unpaired tail of a longer rail.
    if d.mask is None or "concrete_beam" not in d.allowed:
        return

    def free(t):
        return (t.i not in used and t.i not in d.protected and t.i not in overlaps
                and d.lines[t.i].semantic in (None, "concrete_beam")
                and all(k == "concrete_beam" for _, _, k in d.claims.get(t.i, ())))

    spans = []
    for i, axes in paired.items():
        s = d.segs[i]
        if len(axes) != 1 or not free(s):
            continue
        width = 2*abs(s.local(axes[0].mid).imag)
        if (s.length >= 3*width and axes[0].length >= .85*s.length
                and any(hi-lo >= s.length-1e-6 for lo, hi, _ in d.claims.get(i, ()))):
            _finish_frame_mate(d, s, width, paired, free, used)
            spans.append((s, width))

    # Use the original fits for both sides, independent of input order.
    # A clipped corner extends the owners without consuming a third stroke.
    for s, width in spans:
        if s.i in used:
            continue
        a = _inked_frame_corner(d, s.a, -s.u, width, paired, free)
        b = _inked_frame_corner(d, s.b, s.u, width, paired, free)
        if a != s.a or b != s.b:
            line = replace(d.lines[s.i], x1=a.real, y1=a.imag, x2=b.real, y2=b.imag)
            d.frame_edges[s.i] = line, "concrete_beam", set()


def _finish_column_faces(d, columns):
    """Emit a verified section side once when its own fragments drift apart."""
    if d.mask is None or not d.structural or "concrete_column" not in d.allowed:
        return
    used = set(d.frame_edges)
    for _, _, absorbed in d.frame_edges.values():
        used.update(absorbed)
    for box, kind in columns.items():
        if kind != "concrete_column":
            continue
        for edge in box.edges:
            s = edge.span
            if not edge.sources or edge.coverage < .65:
                continue
            gaps = [d.gap_key(s.a+lo*s.u, s.a+hi*s.u)
                    for lo, hi in edge.gaps if hi-lo > d.eps]
            if len(edge.sources) < 2 and not gaps:
                continue
            # Only consume gap strokes already accepted by claim_edge.
            if any(key not in d.recovered or d.recovered[key][1] != kind for key in gaps):
                continue
            # A through rail, a mixed claim or a protected source must
            # still be split by materialize at its own interval boundaries.
            if any(t.i in used or t.i in d.protected or d.lines[t.i].semantic not in (None, kind)
                   or max(s.distance(t.a), s.distance(t.b)) > d.eps
                   or not d.claims.get(t.i) or any(k != kind for _, _, k in d.claims[t.i])
                   for t in edge.sources):
                continue
            owner = max(edge.sources, key=lambda t: t.length)
            a, b = (s.a, s.b) if _dot(owner.u, s.u) > 0 else (s.b, s.a)
            ids = {t.i for t in edge.sources}
            line = replace(d.lines[owner.i], x1=a.real, y1=a.imag, x2=b.real, y2=b.imag)
            d.frame_edges[owner.i] = line, kind, ids - {owner.i}
            used.update(ids)
            for key in gaps:
                del d.recovered[key]


def _finish_beam_intervals(d, paired, rails, overlaps, sections):
    """Resolve unequal rail ends on the source segment, never across a bearing."""
    for i in rails | paired.keys():
        s = d.segs[i]
        if (not paired.get(i) or i in overlaps or not d.structural or d.architectural
                or d.lines[i].semantic not in (None, "concrete_beam")):
            if i in rails:
                d.claim(s, "concrete_beam")
            continue
        # Only the outermost intervals can grow. Keep the interior of
        # independently ink-supported rails, including split companions.
        limits = [0., s.length]
        ends = [(s.local(p).real, axis) for axis in paired[i] for p in (axis.a, axis.b)]
        for index, (end, sign) in enumerate(((0., 1), (s.length, -1))):
            x, axis = min(ends, key=lambda item: sign*item[0])
            length = sign*(x-end)
            offset = 2*s.local(axis.mid).imag
            if not 1e-6 < length <= min(3*abs(offset), .4*axis.length):
                continue
            column = False
            interior_column = False
            stops = []
            for j, pos in d.crossings[i].items():
                along = sign*(pos-end)
                if not -d.eps <= along <= length+d.eps:
                    continue
                y = d.crossings[j][i]
                bearing = any(k.endswith("_column") and lo-d.eps <= y <= hi+d.eps
                              for lo, hi, k in d.claims.get(j, ()))
                if along <= d.eps:
                    column |= bearing
                    continue
                # A perpendicular member ending here does not cut the
                # through rail. Test the original pair, independent of
                # the order in which the two rails are completed.
                t = d.segs[j]
                interior_column |= bearing
                if bearing or (j not in overlaps and d.eps < y < t.length-d.eps
                               and any(-d.eps <= p.local(t.a+y*t.u).real <= p.length+d.eps
                                       for p in paired.get(j, ()))):
                    stops.append(along)
            a, b = s.a + end*s.u, s.a + x*s.u
            if i in rails:
                if stops:
                    # A wide pair spanning a bay cannot set the cut on a
                    # dense rail with a much closer, continuous companion.
                    # A real column still takes precedence over either pair.
                    narrow = [w for w in sections if 3*w*d.k <= abs(offset)]
                    if not interior_column and narrow and _parallel_ink(d, s, narrow, tail=(a, b)):
                        continue
                    limits[index] = end + sign*max(stops)
            elif not stops:
                shift = 1j*offset*s.u
                if column or (d.mask is not None and d.ink(a+shift, b+shift) >= .85):
                    d.claim(s, "concrete_beam", a, b)
        if i in rails:
            d.claim(s, "concrete_beam", *(s.a + p*s.u for p in limits))


def _beams(d, pairs, ticks, nodes, overlaps, columns):
    candidates = [s for s in d.segs if s.i not in d.protected and s.length >= 12*d.k
                  and sum(hi-lo for lo, hi, _ in d.claims.get(s.i, ())) < .5*s.length]
    ids = {s.i for s in candidates}
    companion = {i for p in pairs if p.overlap >= .5 or d.full for i in p.ids}
    pairs = [p for p in pairs if set(p.ids) <= ids]
    curtain = set()
    if not d.structural_only and not d.architectural and not d.tags["concrete_beam"]:
        if d.analysis_mode == "hybrid" and d.generic_beams:
            _curtain_pier_faces(d, pairs)
        curtain = {p.ids for p in pairs if p.ids not in ticks and _curtain_pair(d, p, nodes)}
        pairs = [p for p in pairs if p.ids not in curtain]
    concrete = _closest_by_tag([(p.ids, p.axis, p.gap/2) for p in pairs],
                                d.tags["concrete_beam"], 3)
    steel = _closest_by_tag([(s.i, s, 0) for s in candidates], d.tags["steel_beam"], 3)
    steel.update(s.i for s in candidates if d.lines[s.i].semantic == "steel_beam")
    seeded_steel = set(steel)
    steel.update(_propagate_seeded_steel(d, candidates, seeded_steel))
    # A steel callout can sit beside a parallel pair that would otherwise be
    # selected as concrete.  Remove that overlap before the concrete pass so
    # materialization cannot let the lower-priority concrete claim win.
    concrete = {ids for ids in concrete if not set(ids) & steel}
    rails, joists, sections = set(), set(), ()
    foundation_only = d.footing_plan or (
        bool(d.tags["foundation"]) and not d.tags["steel_beam"] and not d.tags["steel_column"]
    )
    if (not foundation_only and not d.architectural and d.full and d.structural and not d.doors
            and d.generic_beams and d.mask is not None):
        rails, joists, sections = _framing_spans(d, candidates, pairs, overlaps, nodes)
        rails.difference_update(i for key in curtain for i in key)
        joists.difference_update(i for key in concrete | ticks for i in key)
    supports = [(s, 0.) for s in d.segs if d.lines[s.i].semantic in {"concrete_beam", "steel_beam"}]
    paired = defaultdict(list)
    # An unlabelled framing sheet can still have many spans of the same
    # section. Count independent, long, parallel runs rather than fragments.
    widths = defaultdict(set)
    if d.full and not d.doors and d.generic_beams:
        for p in pairs:
            if p.axis.length >= max(50*d.k, 4*p.gap) and p.overlap >= .6:
                widths[round(p.gap/d.k)].update(p.ids)
    repeated = {w for w in widths if len(widths[w]) >= 12}
    # Allow split rails only when the combined coverage of the same side
    # and width meets the overlap requirement.
    runs = defaultdict(list)
    if d.structural:
        for p in pairs:
            for edge in (p.first, p.second):
                x, y = sorted((edge.local(p.axis.a).real, edge.local(p.axis.b).real))
                offset = round(2*edge.local(p.axis.mid).imag/d.k)
                runs[edge.i, offset].append((x, y, p.ids))
    split = set()
    for (i, _), intervals in runs.items():
        if len(intervals) < 2:
            continue
        total = end = 0.
        for lo, hi, _ in sorted(intervals):
            total += max(0., hi-max(end, lo))
            end = max(end, hi)
        if total >= .7*d.segs[i].length:
            split.update(key for _, _, key in intervals)
    # Limit propagation to one generation of secondary spans. Weak candidates
    # from this pass cannot serve as each other's sole supports.
    single_members = steel | joists
    for _ in range(2):
        ranked = []
        for p in pairs:
            s = p.axis
            anchored = _spans(s, nodes, supports, max(2*d.eps, .6*p.gap))
            direct = p.ids in ticks or p.ids in concrete
            if set(p.ids) & steel:
                continue
            if not d.generic_beams and p.ids not in concrete:
                continue
            typical = round(p.gap/d.k) in repeated and s.length >= max(24*d.k, 3*p.gap)
            if not direct and (set(p.ids) & single_members or not (d.structural or anchored or typical)):
                continue
            if not (direct or anchored or typical or p.ids in split) and p.overlap < .5:
                continue
            if d.full and not direct:
                if s.length < 20*d.k:
                    continue
                # Dimension chains and grid tracks also form parallel
                # pairs. A multi-bay run needs evidence beyond overlap.
                grid_pair = all(d.lines[i].semantic == "grid" for i in p.ids)
                if grid_pair or (s.length > 35*p.gap and not (
                        typical and d.structural and not set(p.ids) & overlaps)):
                    continue
            rank = (direct, typical, anchored, p.overlap, -p.gap)
            ranked.append((rank, p))
        # Parallel sides of an empty bay can overlap perfectly while each
        # has its own much closer companion ending at a transverse beam.
        narrow = {}
        if d.structural:
            for _, p in ranked:
                if ((p.overlap >= .7 or p.ids in split) and not overlaps.intersection(p.ids)
                        and all(d.lines[i].semantic != "grid" for i in p.ids)):
                    for i in p.ids:
                        narrow[i] = min(narrow.get(i, math.inf), p.gap)
        for rank, p in sorted(ranked, key=lambda item: item[0], reverse=True):
            direct = rank[0]
            if not direct and all(3*narrow.get(i, math.inf) <= p.gap for i in p.ids):
                continue
            if d.architectural and p.ids not in concrete:
                continue
            # One long rail may face several disjoint pieces. Assign
            # intervals, without allowing a second mate over the same run.
            if any(min(t.length, max(t.local(p.axis.a).real, t.local(p.axis.b).real))
                   - max(0., min(t.local(p.axis.a).real, t.local(p.axis.b).real)) > d.eps
                   for i in p.ids for t in paired.get(i, ())):
                continue
            for s in (p.first, p.second):
                d.claim(s, "concrete_beam", p.axis.a, p.axis.b)
                paired[s.i].append(p.axis)
            supports.append((p.axis, p.gap))
    _finish_beam_intervals(d, paired, rails - steel, overlaps, sections)
    for i in joists:
        d.claim(d.segs[i], "steel_beam")
    # A line that lost the competition for a stable parallel companion
    # must not silently switch material.
    singles = [s for s in candidates if s.i not in paired and
               (s.i in steel or (s.i not in companion and s.i not in d.claims))]
    # Never use a newly guessed steel span as the support for another.
    for s in singles:
        if s.i in d.claims:
            continue
        if s.i not in steel:
            if foundation_only or d.architectural or d.suppress_unlabelled_steel_guesses:
                continue
            if not d.structural or not d.generic_beams or s.length < max(45., 50*d.k):
                continue
            if _has_parallel_member(d, s, candidates):
                continue
            transverse = [(t, gap) for t, gap in supports if _angle(s.u, t.u) >= 45]
            if (not _spans(s, nodes, transverse, 2*d.eps)
                    or (d.full and (s.i in overlaps or _parallel_ink(d, s, repeated)))):
                continue
        if d.footing_plan:
            continue
        d.claim(s, "steel_beam")
        # A beam tag can select a coincident grid track many bays long.
        # Its distant endpoints do not establish the material of a column.
        if d.lines[s.i].semantic == "grid" or s.i in overlaps:
            continue
        for box in columns:
            if (box.long <= min(1.35*box.short, 30*d.k)
                    and min(box.distance(s.a), box.distance(s.b)) <= max(2*d.eps, .35*box.short)
                    and abs(s.local(box.center).imag) <= .25*box.short
                    and (not d.full or s.i in steel)):
                columns[box] = "steel_column"
    for i in steel:
        if i in {s.i for s in candidates}:
            d.claim(d.segs[i], "steel_beam")
    if not foundation_only:
        _continuous_frame_edges(d, pairs, paired, steel, overlaps, columns, nodes)
    return supports, companion, sections


def _curved_beams(d, arcs, paired, nodes, supports, sections):
    if "concrete_beam" not in d.allowed:
        return
    for a, b in combinations(arcs, 2):
        if a.i in paired or b.i in paired or abs(a.center-b.center) > 1.25*d.eps:
            continue
        gap = abs(a.r-b.r)
        if not 2*d.k-1e-6 <= gap <= 95*d.k+1e-6 or a.overlap(b) < .7*min(a.span, b.span):
            continue
        mid = (a.r+b.r)/2
        if min(a.span, b.span)*mid < max(8*d.k, 1.5*gap):
            continue
        ends = [a.center+mid*complex(math.cos(x), math.sin(x)) for x in (a.start, a.start+a.span)]
        connected = any(_supported(p, nodes, supports, max(3*d.eps, gap)) for p in ends)
        named = any(abs(abs(t.point-a.center)-mid) < 3*t.height for t in d.tags["concrete_beam"])
        if named or (not d.architectural and d.generic_beams and (d.structural or connected)):
            d.result.arc_labels.update(dict.fromkeys((a.i, b.i), "concrete_beam"))
    if sections:
        # Short fitted arcs often have unstable centers. Verify concentricity
        # in image space rather than demanding two identical circle fits.
        for a in arcs:
            if (d.architectural or a.i in paired or a.r < 20*d.k
                    or a.span*a.r < 25*d.k):
                continue
            normals = np.exp(1j*(a.start + a.span*np.linspace(.05, .95, 64)))
            if _offset_coverage(d, a.center + a.r*normals, normals, sections) >= .82:
                d.result.arc_labels[a.i] = "concrete_beam"


def _specified_bars(d, companion):
    for tag in d.tags["rebar"]:
        options = []
        for s in d.near(tag.point, 1.8*tag.height):
            if (s.i in d.protected or s.i in d.claims or s.i in companion
                    or s.length < 8*d.k or _angle(s.u, tag.u) > 12):
                continue
            attached = [t for p in (s.a, s.b) for t, _ in d.joints[s.i, p]]
            hooks = [t for t in attached if _angle(s.u, t.u) >= 35 and
                     t.length <= .5*s.length and t.i not in d.claims and t.i not in d.protected]
            if len(hooks) != len(attached) or len(hooks) > 2:
                continue
            options.append((_tag_score(s, tag, 1.8*tag.height), s, hooks))
        options.sort(key=lambda item: item[0])
        if options and (len(options) == 1 or options[0][0]+.25 < options[1][0]):
            for s in (options[0][1], *options[0][2]):
                d.claim(s, "rebar")


def _suppress_weak_rebar(d):
    """Drop a handful of unsupported short fragments before materialization."""
    source_ids = [i for i, claims in d.claims.items()
                  if any(kind == "rebar" for _, _, kind in claims)]
    recovered = [(key, line) for key, (line, kind) in d.recovered.items()
                 if kind == "rebar"]
    total = len(source_ids) + len(recovered)
    if not total or total > 5:
        return
    members = [d.segs[i] for i in source_ids]
    members.extend(_Segment.make(complex(line.x1, line.y1), complex(line.x2, line.y2))
                   for _, line in recovered)
    # A connected chain is a continuous bar even when vector extraction split
    # it into several short strokes. Interior crossings count as continuity.
    tolerance = max(2.5*d.eps, 2*d.k)
    adjacency = [set() for _ in members]
    for i, first in enumerate(members):
        for j in range(i):
            second = members[j]
            if min(first.distance(second.a), first.distance(second.b),
                   second.distance(first.a), second.distance(first.b)) <= tolerance:
                adjacency[i].add(j)
                adjacency[j].add(i)
    seen, components = set(), []
    for start in range(len(members)):
        if start in seen:
            continue
        stack, seen = [start], seen | {start}
        component = set()
        while stack:
            current = stack.pop()
            component.add(current)
            for other in adjacency[current] - seen:
                seen.add(other)
                stack.append(other)
        components.append(component)
    short = all(member.length <= 12*d.k for member in members)
    repeated = False
    if len(members) >= 3:
        for first in members:
            group = [member for member in members
                     if _angle(first.u, member.u) <= 5
                     and .7 <= member.length/first.length <= 1.3]
            if len(group) < 3:
                continue
            normal = 1j * first.u
            offsets = sorted((member.mid-first.mid).real*normal.real
                             + (member.mid-first.mid).imag*normal.imag
                             for member in group)
            gaps = np.diff(offsets)
            positive = gaps[gaps > max(2*d.eps, .35*d.k)]
            if len(positive) >= 2:
                median = float(np.median(positive))
                if median > 0 and float(np.max(positive)-np.min(positive)) <= .45*median:
                    repeated = True
                    break
    if not short and not any(member.length <= 12*d.k for member in members):
        return
    supported = set()
    for component in components:
        text_supported = any(
            members[index].distance(tag.point) <= max(3*tag.height, 6*d.k)
            for index in component
            for tag in d.tags["rebar"]
        )
        if (len(component) >= 2 or text_supported or repeated
                or any(members[index].length > 12*d.k for index in component)):
            supported.update(component)
    if len(supported) == len(members):
        return
    keep_source_ids = {source_ids[index] for index in supported if index < len(source_ids)}
    keep_recovered = {recovered[index][0] for index in supported if index >= len(source_ids)}
    for i in source_ids:
        if i in keep_source_ids:
            continue
        claims = [claim for claim in d.claims[i] if claim[2] != "rebar"]
        if claims:
            d.claims[i] = claims
        else:
            d.claims.pop(i, None)
    for key, _ in recovered:
        if key not in keep_recovered:
            d.recovered.pop(key, None)


def detect_structural_and_openings(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    texts: list[TextPrimitive],
    frameset,
    artifacts: PreprocessArtifacts | None = None,
    *,
    blocked_line_indices=None,
    blocked_circle_indices=None,
    elevator_boxes=(),
    allowed_semantics=None,
    verified_door_count=0,
    beam_overlap_candidates=None,
    structural_mode=False,
    protected_regions: tuple[tuple[float, float, float, float, str], ...] | None = None,
    axis_bubble_regions: tuple[tuple[float, float, float], ...] = (),
    analysis_mode: Literal["architectural", "structural", "hybrid"] | None = None,
) -> StructuralResult:
    """Find structural members without mutating inputs or consuming protected ink.

    Blocked primitives may provide context (e.g. an axis crossing a column).
    The allowlist filters output ownership, not evidence for other detectors.
    Arc and circle indices are unchanged. All coordinates remain in image space.
    """
    d = _Drawing(lines, texts, frameset, artifacts, blocked_line_indices,
                 allowed_semantics, structural_mode, verified_door_count,
                 protected_regions, axis_bubble_regions, analysis_mode)
    # Reserve finite hollow wall ribbons before any opening or beam pass can
    # assign their rails. They remain unclaimed for detect_walls_and_glass.
    if (analysis_mode != "structural" and not structural_mode) or d.wall_evidence:
        cap_edges = find_closed_cap_wall_edges(d)
        beam_tags = d.tags["concrete_beam"]
        if beam_tags and cap_edges:
            cap_segments = [d.segs[i] for i in cap_edges]
            released = set()
            for a, b in combinations(cap_segments, 2):
                if _wall_pair_geometry(a, b, 2.5 * max(1.5 * d.k, 1.0)) is None:
                    continue
                near_beam_tag = any(
                    abs(tag.point - rail.mid) <= max(6 * d.k, 2 * tag.height)
                    for tag in beam_tags for rail in (a, b)
                )
                if near_beam_tag:
                    released.update(_attached_cap_edges(d, a, b, cap_edges))
            cap_edges = frozenset(set(cap_edges) - released)
        d.protected.update(cap_edges)
    blocked_circles = set(blocked_circle_indices or ())
    blocked_circles.update(i for i, circle in enumerate(circles)
                           if circle.semantic not in (None, "concrete_column"))
    # Footing recognition needs the intact inner column and all four outer
    # edges. Determine the sheet context before a diagonal can own either.
    footings = None
    if d.full and d.tags["foundation"]:
        footings = _footings(d, _rectangles(d), circles, blocked_circles)
    if not d.footing_plan:
        _openings(d, elevator_boxes)
    if d.generic_beams and (not d.full or d.structural or not d.doors):
        _bent_bars(d)
    if d.full and d.structural and d.generic_beams:
        if d.mask is not None:
            _inward_hooks(d)
            _bent_up_joints(d)
        _leader_ticks(d)
    pairs = list(_beam_pairs(d)) if d.generic_beams or d.tags["concrete_beam"] else []
    ticks = _tick_groups(d, pairs) if d.generic_beams else set()
    nodes = _steel_sections(d) if d.generic_beams else []
    if footings is None:
        footings = _footings(d, _rectangles(d), circles, blocked_circles)
    boxes, embedded, piles = footings
    columns = _columns(d, boxes, embedded, pairs)
    for box, kind in columns.items():
        d.claim_box(box, kind)
        nodes.append((box.center, box.long/2))
    curves = _arc_geometry(arcs)
    round_nodes, paired = _round_columns(d, curves, circles, blocked_circles | piles)
    nodes.extend(round_nodes)
    nodes.extend(_recover_filled_columns(d, curves, circles, blocked_circles))
    supports, companion, sections = _beams(d, pairs, ticks, nodes,
                                           set(beam_overlap_candidates or ()), columns)
    for box, kind in columns.items():
        if kind == "steel_column":
            d.claim_box(box, kind)
    _curved_beams(d, curves, paired, nodes, supports, sections)
    if not d.floor_plan:
        _specified_bars(d, companion)
    _suppress_weak_rebar(d)
    _finish_column_faces(d, columns)
    d.result.column_nodes = [(p.real, p.imag, r) for p, r in nodes]
    return d.materialize()
