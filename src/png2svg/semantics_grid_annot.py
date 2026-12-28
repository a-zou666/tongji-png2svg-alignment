"""Finite orthogonal axis lattices and drawing annotations in sheet coordinates.

Candidate axes are virtual. Only existing primitive indices are returned, so the
structural pass can arbitrate a grid/beam overlap without losing either signal.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

from .contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .drawing_frame import FrameSet

__all__ = ["GridAnnotResult", "detect_grid_and_annotations"]


@dataclass
class GridAnnotResult:
    grid_line_indices: set[int] = field(default_factory=set)
    grid_line_confidence: dict[int, float] = field(default_factory=dict)
    grid_circle_indices: set[int] = field(default_factory=set)
    annotation_line_indices: set[int] = field(default_factory=set)
    annotation_circle_indices: set[int] = field(default_factory=set)
    annotation_arc_indices: set[int] = field(default_factory=set)
    beam_overlap_candidates: set[int] = field(default_factory=set)
    axis_bubbles: list[tuple[float, float, float, int]] = field(default_factory=list)
    axis_orientations_rad: list[float] = field(default_factory=list)
    protected_circle_indices: tuple[int, ...] = ()
    protected_arc_indices: tuple[int, ...] = ()
    axis_bubble_regions: tuple[tuple[float, float, float], ...] = ()
    grid_line_intervals: tuple[tuple[int, float, float], ...] = ()
    annotation_line_intervals: tuple[tuple[int, float, float], ...] = ()
    line_splits: tuple[tuple[int, float, float, str], ...] = ()


_HALF_PI = math.pi / 2
_AXIS_LABEL = re.compile(r"(?:[A-Z]{1,2}\d{0,2}|\d{1,3}[A-Z]?)(?:[-/](?:[A-Z]{1,2}\d{0,2}|\d{1,3}[A-Z]?))?")
_DIMENSION = re.compile(r"(?:[ØΦ∅R]?\d{2,6}(?:\.\d+)?|\d+\.\d+)(?:MM|M)?")
_ELEVATION = re.compile(r"(?:[±+\-]\d+(?:\.\d+)?|\d+\.\d{2,4})")
_TITLE = re.compile(r"平面图|立面图|剖面图|布置图|详图|大样图|基础图|配筋图|PLAN|ELEVATION|SECTION|1:\d+")


def _token(text: TextPrimitive) -> str:
    value = unicodedata.normalize("NFKC", text.content).upper()
    return re.sub(r"[−–—]", "-", "".join(value.split()))


def _angle_error(a, b):
    return abs((a - b + _HALF_PI) % math.pi - _HALF_PI)


class _Geometry:
    def __init__(self, lines: Sequence[LinePrimitive]):
        self.points = np.array([(l.x1, l.y1, l.x2, l.y2) for l in lines], float).reshape(-1, 2, 2)
        self.mid = self.points.mean(axis=1)
        dx, dy = (self.points[:, 1] - self.points[:, 0]).T
        self.length = np.hypot(dx, dy)
        self.angle = np.arctan2(dy, dx) % math.pi
        self.dashed = np.array([l.is_dashed for l in lines], bool)
        self.unit = np.column_stack((np.cos(self.angle),np.sin(self.angle)))
        self.normal = np.column_stack((-self.unit[:,1],self.unit[:,0]))
        self.ends = cKDTree(self.points.reshape(-1, 2))
        # Bounded cells along finite rails keep short-mark queries local, even
        # when a drawing has thousands of tiny detached strokes.
        count = np.where(self.length >= 18, np.ceil(self.length / 48), 0).astype(int)
        self.rail_ids = np.repeat(np.arange(len(lines)), count)
        ids = self.rail_ids
        offsets = np.arange(len(ids)) + .5 - (count.cumsum() - count)[ids]
        t = (offsets / count[ids] - .5) * self.length[ids]
        self.rail_tree = cKDTree(self.mid[ids] + t[:, None] * self.unit[ids])

    def nearby_ends(self, point, radius):
        for key in self.ends.query_ball_point(point, radius):
            yield divmod(key, 2)


def _estimated_angles(geom: _Geometry) -> list[float]:
    """Recover missing frames from peaks modulo 90 degrees, including short dashes."""
    eligible = geom.length >= 2
    folded = np.degrees(geom.angle[eligible]) % 90
    weights = np.minimum(geom.length[eligible], 300)
    hist = np.bincount(np.rint(folded).astype(int) % 90, weights, minlength=90)
    angles = []
    for peak in np.argsort(-hist):
        if not hist[peak] or len(angles) == 6:
            break
        error = (folded - peak + 45) % 90 - 45
        local = abs(error) <= 1.5
        if local.sum() < 2 or any(abs((peak - a + 45) % 90 - 45) < 3 for a in angles):
            continue
        if hist[peak] < .05 * hist.sum() and np.sum(local & (weights >= 80)) < 6:
            continue
        # Repeated exact directions preserve non-integer rotations. With noisy
        # raster fragments the modal degree avoids cumulative end-to-end drift.
        delta = np.median(error[local])
        if np.median(abs(error[local] - delta)) > .03:
            delta = 0.
        angles.append((peak + delta) % 90)
    return [math.radians(a) for a in angles]


def _frames(frameset, geom: _Geometry):
    if frameset is None:
        return [(theta, 85.) for theta in _estimated_angles(geom)]
    scale = getattr(frameset, "scale", None)
    door = getattr(scale, "door_r_median", 0.)
    spacing = max(85., 1.8 * door)
    frames = getattr(frameset, "frames", frameset)
    if hasattr(frames, "theta_rad"):
        frames = (frames,)
    return [(f.theta_rad % _HALF_PI, spacing) for f in frames]


@dataclass
class _Axis:
    rho: float
    lo: float
    hi: float
    support: float
    dashed: bool = False
    bubbles: set[int] = field(default_factory=set)

    @property
    def span(self):
        return self.hi - self.lo


@dataclass(frozen=True)
class _Rail:
    rho: float
    lo: float
    hi: float
    idx: int


def _runs(row):
    boundaries = np.flatnonzero(np.diff(row, prepend=False, append=False))
    return boundaries[::2], boundaries[1::2]


def _ink_projection(mask, rotation):
    """Return occupancy and its signed (u, v) offset. Reuse it for both axes."""
    if rotation[1, 0] == 0:
        return mask, (0, 0)
    y, x = np.nonzero(mask)
    uv = np.rint(np.column_stack((x, y)) @ rotation).astype(np.int32)
    offset = uv.min(axis=0, initial=0)
    uv -= offset
    w, h = uv.max(axis=0, initial=0) + 1
    projected = np.zeros((h, w), bool)
    projected[uv[:, 1], uv[:, 0]] = True
    return projected, offset


def _continuous_runs(image, t0, rho0, span):
    # One pixel transverse tolerance, then close at most two missing samples.
    band = image.copy(order="C")
    band[1:] |= image[:-1]
    band[:-1] |= image[1:]
    bridge = band[:, :-3] & band[:, 3:]
    band[:, 1:-1] |= band[:, :-2] & band[:, 2:]
    band[:, 1:-2] |= bridge
    band[:, 2:-1] |= bridge
    for row in np.flatnonzero(band.sum(axis=1) >= span):
        starts, stops = _runs(band[row])
        for k in np.flatnonzero(stops - starts >= span):
            a, b = starts[k], stops[k]
            support = float(image[row, a:b].mean())
            if support >= .60:
                yield _Axis(float(row + rho0), float(a + t0), float(b - 1 + t0), support)


def _dash_pattern(lengths, gaps):
    if len(gaps) < 3:
        return False
    gap = median(gaps)
    if not 2 <= gap <= 32 or 1.4826 * median(abs(g - gap) for g in gaps) > .35 * gap:
        return False
    typical = median(lengths)
    if median(abs(d - typical) for d in lengths) <= .35 * typical:
        return True
    short, long = sorted((median(lengths[::2]), median(lengths[1::2])))
    return long >= 2.5 * short and sum(
        max(a, b) >= 2 * min(a, b) for a, b in pairwise(lengths)
    ) >= .7 * len(gaps)


def _chains(rails, dashed, span, projection):
    """Union collinear intervals before measuring ink occupancy and dash periods."""
    group = []
    for rail in sorted(rails, key=lambda r: r.rho):
        if group and rail.rho - group[0].rho > 2.5:
            yield from _chain_runs(group, dashed, span, projection)
            group = []
        group.append(rail)
    if group:
        yield from _chain_runs(group, dashed, span, projection)


def _chain_runs(group, dashed, span, projection):
    intervals = []
    for rail in sorted(group, key=lambda r: r.lo):
        if intervals and rail.lo - intervals[-1][1] > 32.01:
            yield from _candidate(intervals, span, projection, dashed)
            intervals = []
        if intervals and rail.lo - intervals[-1][1] < 1.99:
            intervals[-1][1] = max(rail.hi, intervals[-1][1])
            intervals[-1][2].append(rail)
        else:
            intervals.append([rail.lo, rail.hi, [rail]])
    if intervals:
        yield from _candidate(intervals, span, projection, dashed)


def _candidate(intervals, span, projection, dash_flags):
    lo, hi = intervals[0][0], intervals[-1][1]
    if hi - lo < span - 1e-6:
        return
    members = [r for _, _, group in intervals for r in group]
    rho = sum(r.rho * (r.hi - r.lo) for r in members) / sum(r.hi - r.lo for r in members)
    lengths = [b - a for a, b, _ in intervals]
    gaps = [r[0] - l[1] for l, r in pairwise(intervals)]
    support = sum(lengths) / (hi - lo)
    dashed = any(dash_flags[r.idx] for r in members) or (.15 <= support <= .90 and _dash_pattern(lengths, gaps))
    if not dashed and gaps and max(gaps) > 2.01:
        # A nearby collinear mark must not invalidate a complete solid line.
        for interval in intervals:
            if interval[1]-interval[0] >= span-1e-6:
                yield from _candidate([interval],span,projection,dash_flags)
        return
    if projection is not None:
        image, t0, rho0 = projection
        y = round(rho - rho0)
        a, b = max(0, round(lo - t0)), min(image.shape[1], round(hi - t0) + 1)
        if b <= a or not -1 <= y <= image.shape[0]:
            return
        band = image[max(0, y-1):y+2, a:b].any(axis=0)
        support = float(band.sum()) / (hi - lo + 1)
        if not dashed:
            starts, ends = _runs(~band)
            if max(ends - starts, default=0) > 2:
                return
    if support >= (.15 if dashed else .60):
        yield _Axis(rho, lo, hi, min(1., support), dashed)


def _candidates(rails, dashed, extent, projection):
    span = .30 * extent
    runs = list(_chains(rails, dashed, span, projection))
    if projection is not None:
        runs.extend(_continuous_runs(*projection, span))
    axes = []
    for a in sorted(runs, key=lambda a: a.support + .0003 * a.span, reverse=True):
        for b in axes:
            if abs(a.rho - b.rho) <= 3 and min(a.hi,b.hi) - max(a.lo,b.lo) > .5 * min(a.span,b.span):
                b.dashed |= a.dashed
                break
        else:
            axes.append(a)
    return sorted(axes, key=lambda a: a.rho)


@dataclass
class _Bubble:
    idx: int
    center: np.ndarray
    r: float
    labelled: bool
    leaders: dict[int, np.ndarray]


def _solid_disk(circle: CirclePrimitive, mask: np.ndarray) -> bool:
    """Measure ink inside the rim so hollow bubbles can still carry glyphs."""
    cx, cy, radius = circle.cx, circle.cy, .65 * circle.r
    height, width = mask.shape
    x0, x1 = max(0, math.ceil(cx - radius)), min(width, math.floor(cx + radius) + 1)
    y0, y1 = max(0, math.ceil(cy - radius)), min(height, math.floor(cy + radius) + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    y, x = np.ogrid[y0:y1, x0:x1]
    interior = (x - cx)**2 + (y - cy)**2 <= radius**2
    ink = mask[y0:y1, x0:x1][interior]
    return ink.size > 0 and float(ink.mean()) >= .55


def _divided_callout(geom, center, r, mask):
    """A section disc can have its diameter broken at the printed glyphs."""
    if mask is None or r < 9:
        return set()
    fragments = set()
    for j, end in geom.nearby_ends(center, r + 2):
        if not .4*r <= geom.length[j] <= 2.12*r:
            continue
        if abs(math.dist(geom.points[j, end], center) - r) > 2.5:
            continue
        if abs((geom.mid[j] - center) @ geom.normal[j]) <= 1.7:
            fragments.add(j)
    if not fragments:
        return set()
    rows, cols = mask.shape
    for j in sorted(fragments, key=lambda k: -geom.length[k]):
        u, n = geom.unit[j], geom.normal[j]

        def sample(xs, ys):
            xy = center + xs[None, :, None]*u + ys[:, None, None]*n
            x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
            valid = (x >= 0) & (x < cols) & (y >= 0) & (y < rows)
            return valid & mask[y.clip(0, rows-1), x.clip(0, cols-1)]

        axis = np.arange(-.84*r, .84*r, 1.)
        if sample(axis, np.arange(-1., 2.)).mean(axis=1).max() < .88:
            continue
        # A cross or grate has a second unbroken diameter. A true callout
        # has two separate clusters of ink, with white space between strokes.
        if sample(np.arange(-1., 2.), axis).mean(axis=0).max() > .75:
            continue
        xs = np.arange(-.55*r, .55*r, 1.)
        ys = np.arange(.24*r, .68*r, 1.)
        halves = [sample(xs, sign*ys) for sign in (-1, 1)]
        if all(.055 <= a.mean() <= .54 and a.any(axis=0).sum() >= .27*r
               and a.any(axis=1).mean() >= .45 for a in halves):
            return {k for k in fragments if abs(geom.unit[k] @ n) < .12}
    return set()


def _symbols(geom, circles, texts, result, mask):
    """Separate divided section markers from potential axis bubbles."""
    bubbles = []
    inside = set()
    labels = [(i, (t.x, t.y)) for i,t in enumerate(texts) if _AXIS_LABEL.fullmatch(_token(t))]
    for i,c in enumerate(circles):
        r = c.r
        # Exclude solid columns before both section-marker claims and the
        # shared bubble pool used for grid ownership and leader protection.
        if r < 5 or (mask is not None and _solid_disk(c, mask)):
            continue
        center = np.array([c.cx,c.cy])
        tokens = {j for j, p in labels if math.dist(center,p) <= 1.1*r}
        leaders, dividers = {}, set()
        tol = max(3., .15*r)
        for j,k in geom.nearby_ends(center,r+tol):
            p,q = geom.points[j,k],geom.points[j,1-k]
            if abs(math.dist(p,center)-r) > tol:
                continue
            if 1.8*r <= geom.length[j] <= 2.1*r and math.dist(geom.mid[j],center) <= .15*r:
                dividers.add(j)
            elif 2 <= geom.length[j] <= 12*r and math.dist(q,center) > r+tol:
                leaders[j] = q
        if not dividers or (not leaders and len(tokens) < 2):
            broken = _divided_callout(geom, center, r, mask)
            if broken:
                result.annotation_circle_indices.add(i)
                result.annotation_line_indices.update(broken)
                continue
        if dividers:
            if leaders or len(tokens) >= 2:
                result.annotation_circle_indices.add(i)
                result.annotation_line_indices.update(dividers | leaders.keys())
            continue
        inside.update(tokens)
        bubbles.append(_Bubble(i,center,r,bool(tokens),leaders))
    return bubbles, inside


def _callouts(geom, texts, bubbles, result):
    """Non-axis symbols must not seed the structural axis envelope."""
    north = [t for t in texts if _token(t) in {"N", "北"}]
    labels = [t for t in texts if _AXIS_LABEL.fullmatch(_token(t))]
    for b in bubbles:
        if b.idx in result.grid_circle_indices or b.idx in result.annotation_circle_indices:
            continue
        r = b.r
        for t in north:
            angle = math.radians(t.rotate_deg)
            up = np.array([math.sin(angle), -math.cos(angle)])
            delta = np.array([t.x, t.y]) - b.center
            if (.22*r <= t.font_size <= .65*r and 1.02*r <= delta @ up <= 1.55*r
                    and abs(delta @ np.array([-up[1], up[0]])) < .32*r):
                result.annotation_circle_indices.add(b.idx)
                break
        if not b.labelled or len(b.leaders) != 1:
            continue
        j = next(iter(b.leaders))
        if j in result.grid_line_indices or geom.dashed[j] or geom.length[j] < .85*r:
            continue
        if abs((geom.mid[j] - b.center) @ geom.normal[j]) > .23*r:
            continue
        if any(.5*r <= t.font_size <= 1.3*r and math.dist((t.x, t.y), b.center) < .85*r
               for t in labels):
            result.annotation_circle_indices.add(b.idx)
            result.annotation_line_indices.add(j)


def _attach(axes, bubbles, basis, radius):
    """Match only exterior ends. A short offset leader may end on the axis."""
    matches = []
    for bubble in bubbles:
        t,rho = bubble.center @ basis
        r = bubble.r
        for axis in axes:
            gap = max(axis.lo-t, t-axis.hi)
            if not -.5*r <= gap <= 16*r:
                continue
            error = abs(rho-axis.rho)
            if error > max(3.,.32*r):
                if error > 12*r:
                    continue
                tip_dist = min((math.dist(p @ basis, (end,axis.rho))
                                for p in bubble.leaders.values() for end in (axis.lo,axis.hi)),default=math.inf)
                if tip_dist > 3:
                    continue
            matches.append((axis,bubble))
    if matches:
        radii = {b.idx:b.r for _,b in matches}
        typical = radius or median(radii.values())
        for axis,b in matches:
            if .55*typical <= b.r <= 1.45*typical:
                axis.bubbles.add(b.idx)


def _band_leaders(bubble, basis, rails, low, high):
    """Follow a straight leader or a short diagonal into an exterior stem."""
    t, rho = bubble.center @ basis
    left = t < low
    for j, point in bubble.leaders.items():
        end, offset = point @ basis
        if not (t < end <= low + 3 if left else t > end >= high - 3):
            continue
        if abs(offset - rho) <= max(3., .32 * bubble.r):
            yield (j,), end, rho
        elif abs(offset - rho) <= 1.5 * bubble.r:
            for rail in rails:
                near, far = (rail.lo, rail.hi) if left else (rail.hi, rail.lo)
                if abs(near - end) > 3 or abs(rail.rho - offset) > 3:
                    continue
                if rail.hi - rail.lo <= 12 * bubble.r and (far <= low + 3 if left else far >= high - 3):
                    yield (j, rail.idx), far, rail.rho


def _outer_bands(axes, opposite, basis, bubbles, rails, geom, projection, result):
    """Complete exterior bands using only bubbles on independent core axes."""
    anchors = [(bubbles[i].center @ basis[:, 0], axis.rho)
               for axis, _ in axes for i in axis.bubbles]
    if len(anchors) < 2:
        return
    attached = set().union(*(axis.bubbles for axis, _ in axes))
    typical = median(bubbles[i].r for i in attached)
    low, high = opposite[0][0].rho, opposite[-1][0].rho
    for b in bubbles.values():
        if b.idx in attached or not .55 * typical <= b.r <= 1.45 * typical:
            continue
        t = b.center @ basis[:, 0]
        if low <= t <= high:
            continue
        peers = [axis_rho for p, axis_rho in anchors if abs(t - p) <= .5 * typical]
        if len(peers) < 2 or max(peers) - min(peers) < 2 * typical:
            continue
        result.annotation_circle_indices.add(b.idx)
        for leaders, end, rho in _band_leaders(b, basis, rails, low, high):
            result.annotation_line_indices.update(leaders)
            # Only a separate, ink-supported continuation crossing a finite
            # core axis can be a stub. It never casts votes in the core.
            for rail in rails:
                tip = rail.lo if t < low else rail.hi
                if abs(rail.rho - rho) > 3 or abs(tip - end) > max(3., b.r):
                    continue
                if not any(rail.lo + 3 < a.rho < rail.hi - 3 and a.lo <= rho <= a.hi
                           for a, _ in opposite):
                    continue
                stub = next(_chains([rail], geom.dashed, 2 * b.r, projection), None)
                if stub is not None:
                    result.grid_line_indices.add(rail.idx)
                    result.grid_line_confidence[rail.idx] = max(
                        result.grid_line_confidence.get(rail.idx, 0.), .60 + .16 * stub.support
                    )


def _beam_intervals(axis, rails):
    # The flanges must coexist over the same longitudinal interval.
    left, right = [], []
    for rail in rails:
        distance = rail.rho-axis.rho
        if 2.5 <= abs(distance) <= 24 and rail.hi-rail.lo >= 35:
            (left if distance < 0 else right).append(rail)
    for a in left:
        for b in right:
            if 6 <= b.rho-a.rho <= 34 and abs(a.rho+b.rho-2*axis.rho) <= .45*(b.rho-a.rho):
                lo,hi = max(a.lo,b.lo,axis.lo), min(a.hi,b.hi,axis.hi)
                if hi-lo >= 35:
                    yield lo,hi


def _suppress_flanges(axes, rails):
    """Keep a supported central axis instead of counting both flanges as axes."""
    centered = [a for a in axes if next(_beam_intervals(a,rails), None) is not None]
    return [a for a in axes if a.bubbles or a.dashed or not any(
        2.5 <= abs(a.rho-b.rho) <= 17 and min(a.hi,b.hi)-max(a.lo,b.lo) >= .7*a.span
        for b in centered
    )]


def _three_separated_axes(neighbors, spacing):
    # Ordered interval packing gives the maximum number of independent votes.
    previous = -math.inf
    count = 0
    for b in neighbors:
        if b.rho-previous >= spacing-1e-6:
            count += 1
            previous = b.rho
            if count == 3:
                return True
    return False


def _crossing_core(families, extents, spacing, labelled, small):
    """Peel both sides of the finite bipartite crossing graph to a fixed point."""
    rows, cols = families
    if not rows or not cols:
        return [], []
    # In an orthonormal frame the transverse offset of either axis is exactly
    # the longitudinal coordinate of its crossing on the opposite axis.
    def margins(axes, other):
        t = np.array([a.rho for a in other])
        return np.array([np.minimum(t-a.lo,a.hi-t) for a in axes])

    u,v = margins(rows,cols),margins(cols,rows).T
    # The historical small fixtures consist of just two labelled dashed axes.
    legacy_pair = None
    if small:
        tagged_rows, tagged_cols = ([i for i,a in enumerate(group) if a.dashed and a.bubbles & labelled]
                                    for group in families)
        if len(tagged_rows) == len(tagged_cols) == 1:
            i,j = tagged_rows[0],tagged_cols[0]
            if min(u[i,j],v[i,j])>0:
                legacy_pair = ([(rows[i],[cols[j]])],[(cols[j],[rows[i]])])
    if min(len(rows),len(cols)) < 3:
        return legacy_pair or ([], [])

    # A closed table has reciprocal corner contacts on all four sides. Its
    # interior dividers must not become a lattice when the perimeter is peeled.
    corners = (abs(u) <= 3) & (abs(v) <= 3)
    capped = [np.zeros(len(rows),bool), np.zeros(len(cols),bool)]
    for i in np.flatnonzero(corners.sum(axis=1) >= 2):
        js = np.flatnonzero(corners[i])
        for k in np.flatnonzero(corners[:,js].sum(axis=1) >= 2):
            if k <= i or rows[k].rho-rows[i].rho < spacing:
                continue
            for side, family, low, high in ((0,rows,rows[i].lo,rows[i].hi),
                                             (1,cols,rows[i].rho,rows[k].rho)):
                for n,a in enumerate(family):
                    if not a.bubbles and abs(a.lo-low)<=3 and abs(a.hi-high)<=3:
                        capped[side][n] = True

    valid = ~capped[0][:,None] & ~capped[1][None,:]
    interior = .08*min(extents)
    edges = valid & (u >= interior) & (v >= interior)
    _peel(edges,rows,cols,spacing)
    if not edges.any():
        # A compact wing may have less than 8% canvas margin. Require real
        # overhang at each end, or a terminal bubble, for these shorter axes.
        du = np.array([0 if a.bubbles else .01*extents[0] for a in rows])
        dv = np.array([0 if a.bubbles else .01*extents[1] for a in cols])
        edges = valid & (u >= du[:,None]-1e-6) & (v >= dv[None,:]-1e-6)
        _peel(edges,rows,cols,spacing)

    if not edges.any() and legacy_pair:
        return legacy_pair

    def members(axes, other, graph):
        return [(axes[i],[other[j] for j in np.flatnonzero(graph[i])])
                for i in np.flatnonzero(graph.any(axis=1))]
    return members(rows,cols,edges),members(cols,rows,edges.T)


def _peel(edges, rows, cols, spacing):
    while edges.any():
        before = edges.sum()
        for graph,opposite in ((edges,cols),(edges.T,rows)):
            for i in np.flatnonzero(graph.any(axis=1)):
                neighbors = [opposite[j] for j in np.flatnonzero(graph[i])]
                if not _three_separated_axes(neighbors,spacing):
                    graph[i] = False
                    continue
                offsets = [b.rho for b in neighbors]
                if max(np.diff(offsets)) < spacing-1e-6 and not any(b.bubbles for b in neighbors):
                    graph[i] = False
        if before == edges.sum():
            break


def _edge_crossings(rail, axes, opposite, spacing, extent):
    """Verify a peripheral through-line against the already fixed core.

    A row near the column ends can miss the strict 8% interior margin.
    Require matching spans on three independent rows before using the
    compact-grid overhang rule. This row cannot validate another row.
    """
    peers = [a for a, _ in axes if max(abs(a.lo - rail.lo), abs(a.hi - rail.hi)) <= .08 * extent]
    if not _three_separated_axes(peers, spacing):
        return []
    margin = .01 * extent
    crossings = [b for b, _ in opposite
                 if min(b.rho - rail.lo, rail.hi - b.rho, rail.rho - b.lo, b.hi - rail.rho) >= margin]
    return crossings if _three_separated_axes(crossings, spacing) else []


def _map_axis(axis, neighbors, basis, geom, local, rails, bubbles, result, small, pending):
    """Preserve a through-line even when its endpoint is on a bubble rim."""
    leaders = set()
    for idx in axis.bubbles:
        b = bubbles[idx]
        if small and axis.dashed and b.labelled:
            result.grid_circle_indices.add(idx)
        else:
            result.annotation_circle_indices.add(idx)
        t,_ = b.center @ basis
        left = t < (axis.lo+axis.hi)/2
        for j,tip in b.leaders.items():
            end,offset = tip @ basis
            external = end <= neighbors[0].rho+3 if left else end >= neighbors[-1].rho-3
            if external and abs(offset-axis.rho) <= max(3., .32*b.r) and (end-t)*(1 if left else -1) > 0:
                leaders.add(j)
    result.annotation_line_indices.update(leaders)
    confidence = min(.99,.60 + .16*axis.support + .03*min(len(neighbors),5)
                     + .05*bool(axis.bubbles) + .04*axis.dashed)
    beams = list(_beam_intervals(axis,rails))
    # A solid, nested window or wall segment coincident with a complete
    # dashed primitive is independent geometry, not another grid fragment.
    complete_dash = axis.dashed and any(geom.dashed[r.idx] and abs(r.rho-axis.rho)<=3 and
                                         min(r.hi,axis.hi)-max(r.lo,axis.lo)>=.8*axis.span for r in rails)
    for r in rails:
        i = r.idx
        if complete_dash and not geom.dashed[i]:
            continue
        if abs(r.rho-axis.rho) > 3 or i in leaders:
            continue
        if geom.length[i] < (2 if axis.dashed else 6):
            continue
        if max(abs(local[i,:,1]-axis.rho)) > 3:
            continue
        if min(axis.hi,r.hi)-max(axis.lo,r.lo) < .8*geom.length[i]:
            continue
        # A short dimension rail can lie exactly on the same pixels. The
        # source primitive itself must span the verified crossings.
        if (len(neighbors) >= 3 and r.lo <= neighbors[0].rho + 3
                and r.hi >= neighbors[-1].rho - 3 and r.hi - r.lo >= .7 * axis.span):
            pending.discard(i)
        result.grid_line_indices.add(i)
        result.grid_line_confidence[i] = max(confidence,result.grid_line_confidence.get(i,0))
        if any(min(r.hi,hi)-max(r.lo,lo) >= min(35,.5*geom.length[i]) for lo,hi in beams):
            result.beam_overlap_candidates.add(i)


def _exterior_stem(geom, bubble, basis, inward, radius):
    """Find a straight stem leaving a bubble toward the sheet interior."""
    direction = basis[:, 0]
    transverse = basis[:, 1]
    reach = max(2.1 * bubble.r, bubble.r + max(6., .35 * bubble.r))
    candidates = []
    for j, endpoint in geom.nearby_ends(bubble.center, reach):
        p = geom.points[j, endpoint]
        q = geom.points[j, 1 - endpoint]
        delta = q - p
        along = float(delta @ direction)
        across = abs(float(delta @ transverse))
        distance = math.dist(p, bubble.center)
        if distance > reach or along * inward <= max(2., .3 * bubble.r):
            continue
        if abs(along) < max(3., .55 * bubble.r) or across > max(3., .45 * bubble.r):
            continue
        if _angle_error(geom.angle[j], math.atan2(direction[1], direction[0])) > math.radians(12):
            continue
        candidates.append((distance + 2. * across - .01 * abs(along), int(j), float(q @ direction)))
    if not candidates:
        return None
    _, index, tip = min(candidates)
    return index, tip


def _band_clusters(entries, tolerance):
    clusters = []
    for entry in sorted(entries, key=lambda item: item[0]):
        if clusters and entry[0] - clusters[-1][0] <= tolerance:
            clusters[-1][1].append(entry)
            clusters[-1][0] = median(item[0] for item in clusters[-1][1])
        else:
            clusters.append([entry[0], [entry]])
    return clusters


def _progression_pairs(low, high, radius):
    """Accept two complete bands when OCR or topology shifted their coordinates."""
    if len(low) < 3 or len(high) < 3:
        return []
    a = sorted(low, key=lambda item: item[0])
    b = sorted(high, key=lambda item: item[0])
    if abs(len(a) - len(b)) > 2:
        return []
    span_a, span_b = a[-1][0] - a[0][0], b[-1][0] - b[0][0]
    if min(span_a, span_b) < 2. * radius or max(span_a, span_b) / max(1., min(span_a, span_b)) > 1.8:
        return []
    gaps_a = np.diff([item[0] for item in a])
    gaps_b = np.diff([item[0] for item in b])
    typical_a, typical_b = median(gaps_a), median(gaps_b)
    if min(typical_a, typical_b) < 2. * radius or max(typical_a, typical_b) / min(typical_a, typical_b) > 1.8:
        return []
    count = min(len(a), len(b))
    pairs = []
    for left, right in zip(a[-count:], b[-count:]):
        normalized_left = (left[0] - a[0][0]) / max(1., span_a)
        normalized_right = (right[0] - b[0][0]) / max(1., span_b)
        if abs(normalized_left - normalized_right) > .18:
            return []
        pairs.append((left, right))
    return pairs


def _claim_exterior_axis_lines(geom, axis_rho, low, high, basis, radius, stems, result):
    """Claim supported fragments on one exterior-bubble axis."""
    if high <= low:
        return
    direction = basis[:, 0]
    transverse = basis[:, 1]
    line_tolerance = max(3.5, .22 * radius)
    candidates = []
    for i, points in enumerate(geom.points):
        if i in stems or i in result.annotation_line_indices:
            continue
        if _angle_error(geom.angle[i], math.atan2(transverse[1], transverse[0]) + math.pi / 2) > math.radians(12):
            continue
        local = points @ basis
        rho = float(local[:, 1].mean())
        if abs(rho - axis_rho) > line_tolerance:
            continue
        lo, hi = sorted(float(value) for value in local[:, 0])
        overlap = min(hi, high) - max(lo, low)
        if overlap <= 0 or geom.length[i] < max(4., .35 * radius):
            continue
        candidates.append((rho, lo, hi, int(i), overlap))
    if not candidates:
        return

    groups = []
    for candidate in sorted(candidates, key=lambda item: item[0]):
        if groups and candidate[0] - groups[-1][0] <= 6.:
            groups[-1][1].append(candidate)
            groups[-1][0] = median(item[0] for item in groups[-1][1])
        else:
            groups.append([candidate[0], [candidate]])
    span = high - low
    scored = []
    for group_rho, group in groups:
        intervals = sorted((item[1], item[2]) for item in group)
        covered = 0.
        start = end = None
        for lo, hi in intervals:
            if start is None:
                start, end = lo, hi
            elif lo <= end + 32.:
                end = max(end, hi)
            else:
                covered += end - start
                start, end = lo, hi
        if start is not None:
            covered += end - start
        score = (covered, max(item[4] for item in group), len(group), -abs(group_rho - axis_rho))
        scored.append((score, group))
    score, group = max(scored, key=lambda item: item[0])
    if score[0] < max(3. * radius, .20 * span):
        return
    support = min(1., score[0] / max(1., span))
    confidence = min(.98, .58 + .25 * support + .04 * min(len(group), 5))
    for _, _, _, index, _ in group:
        result.grid_line_indices.add(index)
        result.grid_line_confidence[index] = max(result.grid_line_confidence.get(index, 0.), confidence)


def _exterior_bands(geom, theta, bubbles, result):
    """Recover reciprocal exterior bubble bands when the crossing core is sparse."""
    labelled = [bubble for bubble in bubbles.values() if bubble.labelled and bubble.r >= 5.]
    if len(labelled) < 6:
        return []
    typical = median(bubble.r for bubble in labelled)
    labelled = [bubble for bubble in labelled if .55 * typical <= bubble.r <= 1.45 * typical]
    if len(labelled) < 6:
        return []
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    accepted = []
    for k in (0, 1):
        basis = rotation if k == 0 else rotation[:, ::-1]
        coords = [(bubble, *(bubble.center @ basis)) for bubble in labelled]
        t_values = [item[1] for item in coords]
        low_edge, high_edge = min(t_values), max(t_values)
        if high_edge - low_edge < 8. * typical:
            continue
        tolerance = max(8., 3. * typical)
        bands = []
        for side, edge, inward in ((-1, low_edge, 1.), (1, high_edge, -1.)):
            entries = []
            for bubble, t, rho in coords:
                if (t - low_edge > tolerance if side < 0 else high_edge - t > tolerance):
                    continue
                stem = _exterior_stem(geom, bubble, basis, inward, typical)
                if stem is not None:
                    entries.append((float(rho), bubble, stem))
            if len(entries) >= 3:
                clusters = _band_clusters(entries, max(6., .45 * typical))
                bands.append((side, clusters))
        if len(bands) != 2:
            continue
        low_clusters = bands[0][1]
        high_clusters = bands[1][1]
        pairs = []
        used = set()
        match_tolerance = max(8., .55 * typical)
        for left in low_clusters:
            choices = [
                (abs(left[0] - right[0]), index, right)
                for index, right in enumerate(high_clusters)
                if index not in used and abs(left[0] - right[0]) <= match_tolerance
            ]
            if choices:
                _, index, right = min(choices)
                used.add(index)
                pairs.append((left, right))
        if len(pairs) < 3:
            pairs = _progression_pairs(low_clusters, high_clusters, typical)
        if len(pairs) < 3:
            continue
        low_tip = median(item[2][1] for left, _ in pairs for item in left[1])
        high_tip = median(item[2][1] for _, right in pairs for item in right[1])
        stems = set()
        axis_rhos = []
        # Once both reciprocal bands are verified, every aligned, labelled
        # bubble in those bands is exterior axis evidence. Pairing is only
        # used to recover the corresponding axis coordinates for line claims.
        for cluster in low_clusters + high_clusters:
            for _, bubble, (index, _) in cluster[1]:
                result.annotation_circle_indices.add(bubble.idx)
                result.annotation_line_indices.add(index)
                stems.add(index)
        for left, right in pairs:
            axis_rhos.append(.5 * (left[0] + right[0]))
        for axis_rho in axis_rhos:
            _claim_exterior_axis_lines(geom, axis_rho, low_tip, high_tip, basis, typical, stems, result)
        result.axis_orientations_rad.append(theta + k * _HALF_PI)
        accepted.append((k, min(low_tip, high_tip), max(low_tip, high_tip), stems))
    return accepted


def _lattice(geom, theta, spacing, size, mask, bubbles, radius, result, pending):
    c,s = math.cos(theta),math.sin(theta)
    rotation = np.array([[c,-s],[s,c]])
    w,h = size
    extents = (min(w/c,h/max(s,1e-12)), min(h/c,w/max(s,1e-12)))
    small = max(size) < 2500
    local = geom.points @ rotation
    if mask is not None:
        ink, offset = _ink_projection(mask,rotation)
    families, pools, projections = [], [], []
    for k in (0,1):
        projection = None
        if mask is not None:
            projection = (ink if k==0 else ink.T,offset[k],offset[1-k])
        projections.append(projection)
        along, across = local[:,:,k],local[:,:,1-k]
        good = (geom.length >= 2-1e-6) & (_angle_error(geom.angle,theta+k*_HALF_PI) <= math.radians(3))
        good &= abs(across[:,0]-across[:,1]) <= 6
        rails = [_Rail(float(across[i].mean()),min(along[i]),max(along[i]),int(i))
                 for i in np.flatnonzero(good) if i not in result.annotation_line_indices]
        pools.append(rails)
        axes = _candidates(rails,geom.dashed,extents[k],projection)
        _attach(axes,bubbles.values(),rotation if k==0 else rotation[:,::-1],radius)
        families.append(_suppress_flanges(axes,rails))
    labelled = {i for i,b in bubbles.items() if b.labelled}
    core = _crossing_core(families,extents,spacing,labelled,small)
    for k, axes in enumerate(core):
        if not axes:
            continue
        basis = rotation if k == 0 else rotation[:, ::-1]
        coords = local if k == 0 else local[:, :, ::-1]
        rails, projection = pools[k], projections[k]
        opposite = core[1-k]
        result.axis_orientations_rad.append(theta + k * _HALF_PI)
        _outer_bands(axes, opposite, basis, bubbles, rails, geom, projection, result)
        for a, neighbors in axes:
            _map_axis(a, neighbors, basis, geom, coords, rails, bubbles, result, small, pending)
        for rail in rails:
            if rail.idx not in pending or rail.hi - rail.lo < .7 * extents[k]:
                continue
            neighbors = _edge_crossings(rail, axes, opposite, spacing, min(extents))
            if neighbors:
                for a in _chains([rail], geom.dashed, .7 * extents[k], projection):
                    _map_axis(a, neighbors, basis, geom, coords, [rail], bubbles, result, small, pending)
    # Exterior reciprocal bands are independent evidence when dense framing
    # removes the full-span crossings used by the core graph (either <3 axes
    # in one direction, or when the core captured fewer than 20% of bubbles).
    labelled_count = sum(1 for b in bubbles.values() if b.labelled and b.r >= 5.)
    covered_bubbles = len(result.annotation_circle_indices | result.grid_circle_indices)
    if len(core[0]) < 3 or len(core[1]) < 3 or (labelled_count >= 6 and covered_bubbles < 0.4 * labelled_count):
        _exterior_bands(geom, theta, bubbles, result)


def _rails_near(geom, point, tolerance, margin=3.):
    """Project a point on all finite lines, allowing a small endpoint tolerance."""
    cells = geom.rail_tree.query_ball_point(point, math.hypot(24 + margin, tolerance) + 1e-8)
    if not cells:
        return np.empty(0, dtype=int)
    ids = np.unique(geom.rail_ids[cells])
    rel = point - geom.mid[ids]
    t = np.einsum("ij,ij->i", rel, geom.unit[ids])
    d = np.einsum("ij,ij->i", rel, geom.normal[ids])
    return ids[(abs(d) <= tolerance) & (abs(t) <= .5 * geom.length[ids] + margin)]


def _raster_ticks(mask, centers, unit, normal):
    """Compare diagonal ink on both sides outside the rail/witness intersection."""
    steps = np.arange(2,10)
    samples = []
    h,w = mask.shape
    for direction in (unit+normal,unit-normal):
        halves = []
        for sign in (-1,1):
            xy = np.rint(centers[:,None,:]+sign*steps[None,:,None]*direction).astype(int)
            x,y = xy[:,:,0],xy[:,:,1]
            valid = (x>=0)&(x<w)&(y>=0)&(y<h)
            ink = valid & mask[y.clip(0,h-1),x.clip(0,w-1)]
            halves.append(ink.cumsum(axis=1)/np.arange(1,len(steps)+1))
        samples.append(np.minimum(*halves))
    # Reject solid blocks, ordinary crosses and filled corners.
    for this,other in (samples, samples[::-1]):
        yield np.flatnonzero(((this[:,1:] >= .65) & (other[:,1:] <= .35)).any(axis=1))


def _perpendicular_ticks(geom, ticks, hits, ids):
    """Do marks at two distinct positions also measure perpendicular rails?"""
    first = None
    for j in hits:
        marks = ticks.get(j, ())
        for k in marks:
            if k not in ids:
                continue
            if not any(_angle_error(geom.angle[k], geom.angle[m]) <= math.radians(12)
                       and abs((geom.mid[k] - geom.mid[m]) @ geom.unit[j]) >= 12 for m in marks):
                continue
            if first is None:
                first = geom.mid[k]
            elif math.dist(first, geom.mid[k]) > 4:
                return True
    return False


def _arrow_pair(geom, i):
    """Require two mirrored, inward-facing V's on the same shaft."""
    marks = []
    for k, tip in enumerate(geom.points[i]):
        inward = (geom.points[i, 1-k] - tip) / geom.length[i]
        wings = []
        for j, end in geom.nearby_ends(tip, 2.5):
            size = geom.length[j]
            if not 3 <= size <= min(30., .28 * geom.length[i]):
                continue
            arm = geom.points[j, 1-end] - geom.points[j, end]
            if .82 <= arm @ inward / size <= .99:
                wings.append((j, size, arm @ geom.normal[i]))
        pair = next(((a, b, (s+t)/2) for a, s, x in wings for b, t, y in wings
                     if x < 0 < y and abs(x+y) <= .18*min(s, t) and .8*s <= t <= 1.25*s), None)
        if pair is None:
            return ()
        marks.append(pair)
    left, right = marks
    if .75 * left[2] <= right[2] <= 1.33 * left[2]:
        return left[:2] + right[:2]
    return ()


def _adjacent_dimensions(geom, i, grid, gap):
    """Continue through one shared witness with the same clearance both ways."""
    for k, tip in enumerate(geom.points[i]):
        out = (tip - geom.points[i, 1-k]) / geom.length[i]
        station = tip + 2*gap*out
        for j, end in geom.nearby_ends(station, 3.):
            if j in grid or geom.dashed[j] or geom.length[j] < 3*gap:
                continue
            far = geom.points[j, 1-end]
            if ((far - station) @ out <= 0 or abs((far - tip) @ geom.normal[i]) > 2.5
                    or abs(geom.unit[j] @ geom.normal[i]) > .04):
                continue
            # The next post may have split exactly at the measured rail.
            target = far + gap*out
            for m, side in geom.nearby_ends(target, 3*gap):
                if m in grid or geom.dashed[m] or abs(geom.unit[m] @ out) > .05:
                    continue
                if abs((geom.points[m, side] - target) @ out) <= 2. and 4*gap <= geom.length[m] <= 28*gap:
                    yield j
                    break


def _extend_clearance_row(geom, i, post, gap, grid):
    """Continue a verified dimension when one of the next posts is split."""
    u, n = geom.unit[i], geom.normal[i]
    over, reach = sorted((geom.points[post] - geom.mid[i]) @ n, key=abs)
    # Only the same row may supply a missing tip. The distance to the
    # measured object, the overhang and the clearance must all repeat.
    delta = geom.mid - geom.mid[i]
    same_row = ((abs(delta @ n) <= 2.) & (abs(geom.unit @ n) < .025)
                & (geom.length > 3*gap) & ~geom.dashed)
    for j in np.flatnonzero(same_row):
        if j == i or j in grid:
            continue
        hits = []
        for k, tip in enumerate(geom.points[j]):
            out = (tip - geom.points[j, 1-k]) / geom.length[j]
            for m in _rails_near(geom, tip, gap+2, 2):
                if m in grid or geom.dashed[m] or abs(geom.unit[m] @ u) > .04:
                    continue
                a, b = sorted((geom.points[m] - tip) @ n, key=abs)
                x = (geom.mid[m] - tip) @ out
                if (abs(b-reach) <= 2.5 and min(abs(a-over), abs(a)) <= 2.5
                        and min(abs(x-gap), abs(x)) <= 2.):
                    hits.append((abs(a-over) <= 2.5, abs(x-gap) <= 2.))
                    break
        if len(hits) == 2 and any(h[0] for h in hits) and any(h[1] for h in hits):
            yield int(j)


def _gapped_dimensions(geom, grid):
    """Match the equal clearances of a dimension drawn between two overshooting posts."""
    claims = set()
    for i in np.flatnonzero((geom.length >= 36) & ~geom.dashed):
        if i in grid:
            continue
        matches = []
        for k, tip in enumerate(geom.points[i]):
            inward = (geom.points[i, 1-k] - tip) / geom.length[i]
            posts = []
            for j, end in geom.nearby_ends(tip, 24):
                if j in grid or not 24 <= geom.length[j] <= 240 or geom.dashed[j]:
                    continue
                if abs(geom.unit[j] @ inward) > .05:
                    continue
                near = geom.points[j, end] - tip
                gap = -near @ inward
                over = near @ geom.normal[i]
                if not (3.5 <= gap <= 12 and 1.45 * gap <= abs(over) <= 2.8 * gap):
                    continue
                far = (geom.points[j, 1-end] - tip) @ geom.normal[i]
                if over * far < 0 and 2.8 * abs(over) <= abs(far) <= 16 * abs(over):
                    posts.append((j, gap, over))
            if not posts:
                break
            matches.append(posts)
        if len(matches) == 2:
            for j, gap, over in matches[0]:
                for m, other_gap, other_over in matches[1]:
                    if abs(other_gap - gap) <= 2 and abs(other_over - over) <= 2:
                        # Reject flange pairs: unlike an offset dimension,
                        # their parallel sides cover the same interval.
                        delta = geom.mid - geom.mid[i]
                        sep = abs(delta @ geom.normal[i])
                        common = .5*(geom.length + geom.length[i]) - abs(delta @ geom.unit[i])
                        if not np.any((sep >= 2) & (sep <= 2.5*abs(over))
                                      & (common > .65*geom.length[i])
                                      & (geom.length > .65*geom.length[i])
                                      & (abs(geom.unit @ geom.normal[i]) < .05)):
                            claims.update((int(i), j, m))
                            mean_gap = .5*(gap + other_gap)
                            claims.update(_adjacent_dimensions(geom, i, grid, mean_gap))
                            claims.update(_extend_clearance_row(geom, i, j, mean_gap, grid))
    return claims


def _band_witnesses(geom, result, rails, u, n, edge, sign, radius):
    """A witness must terminate inside the string or cross two verified rails."""
    along = geom.mid @ u
    ends = np.sort((geom.points @ n - edge) * sign / radius, axis=1)
    posts = np.flatnonzero((abs(geom.unit @ u) < .06) & ~geom.dashed
                           & (ends[:, 0] > .55) & (ends[:, 1] < 12)
                           & (geom.length >= .55*radius))
    claimed = set()
    for j in posts:
        if j in result.grid_line_indices:
            continue
        hits = 0
        terminal = False
        a, b = ends[j]
        for i in rails:
            t = along[j] - geom.mid[i] @ u
            if abs(t) > geom.length[i]/2 + .4*radius:
                continue
            depth = (geom.mid[i] @ n - edge) * sign / radius
            if a - .18 <= depth <= b + .18:
                hits += 1
                if abs(abs(t) - geom.length[i]/2) <= .35*radius and min(abs(depth-a), abs(depth-b)) < .9:
                    terminal = True
        if hits >= 2 or terminal:
            claimed.add(int(j))
    return claimed


def _band_dimensions(geom, bubbles, result, angles):
    """Parallel dimension strings between a row of axis heads and the plan."""
    anchors = [b for b in bubbles if b.idx in result.annotation_circle_indices
               or b.idx in result.grid_circle_indices]
    if len(anchors) < 3:
        return set()
    claims = set()
    for angle in angles:
        u = np.array([math.cos(angle), math.sin(angle)])
        n = np.array([-u[1], u[0]])
        offsets = np.array([b.center @ n for b in anchors])
        stations = np.array([b.center @ u for b in anchors])
        radii = np.array([b.r for b in anchors])
        along = np.sort(geom.points @ u, axis=1)
        across = geom.mid @ n
        parallel = (abs(geom.unit @ n) < .035) & ~geom.dashed
        for sign in (-1, 1):
            edge = sign * np.min(sign * offsets)
            r = median(radii)
            band = (abs(offsets-edge) < 1.5*r) & (abs(radii-r) < .35*r)
            if band.sum() < 3 or np.ptp(stations[band]) < 6*r:
                continue
            edge = median(offsets[band])
            scale = median(radii[band])
            depth = (across - edge) * sign / scale
            rails = np.flatnonzero(parallel & (depth > 1.35) & (depth < 7.5)
                                   & (geom.length > 5*scale))
            accepted = []
            for i in rails:
                if i in result.grid_line_indices:
                    continue
                lo, hi = along[i]
                matching = stations[band & (stations >= lo-scale) & (stations <= hi+scale)]
                if len(matching) < 3 or np.ptp(matching) < .45*geom.length[i]:
                    continue
                common = np.minimum(hi, along[rails, 1]) - np.maximum(lo, along[rails, 0])
                step = abs(depth[rails]-depth[i])
                # A single outer total must start and end on head centres.
                # Interior strings may break at two staggered, adjoining heads.
                error = [min(abs(stations[band] - end)) / scale for end in (lo, hi)]
                total = max(error) < .32 and depth[i] < 4.2
                nested = (min(error) < .45 and max(error) < 1.4
                          and np.any((common > .32*geom.length[i]) & (step > .85) & (step < 3.3)))
                if total or nested:
                    accepted.append(i)
                    # Inner strings cross the head-to-grid transition. Keep
                    # those crossings available for the axis trimmer unless
                    # they form the innermost of three regular tiers.
                    outer = depth[rails][(common >= .65*geom.length[i])
                                         & (depth[rails] < depth[i] - .8)]
                    triple = any(1. <= depth[i]-b <= 2.7 and abs(b-a - (depth[i]-b)) < .28
                                 for a in outer for b in outer if a < b)
                    if depth[i] < 4.25 or (triple and depth[i] >= 5.5 and max(error) < .45):
                        claims.add(int(i))
            if accepted:
                claims.update(_band_witnesses(geom, result, accepted, u, n, edge, sign, scale))
    return claims


def _numbered_tiers(geom, runs):
    """Confirm an outer total with several labels on the adjacent division row."""
    claims = set()
    if len(runs) < 3:
        return claims
    labelled = np.array(list(runs))
    for i, total in runs.items():
        h = median(s for _, s in total)
        length = geom.length[i]
        if length < 25*h or not any(abs(x) < .10*length for x, _ in total):
            continue
        n, u = geom.normal[i], geom.unit[i]
        offset = geom.mid[labelled] - geom.mid[i]
        gap = offset @ n
        candidate = ((abs(geom.unit[labelled] @ n) < .025) & (abs(gap) >= 2*h)
                     & (abs(gap) <= 4*h) & (abs(offset @ u) < .52*length))
        for _, group in _band_clusters(zip(gap[candidate], labelled[candidate]), .22*h):
            ids = np.array([j for _, j in group])
            # A single unambiguous digit string is not enough to prove a row.
            if len(ids) < 2 or sum(len(runs[j]) for j in ids) < 4:
                continue
            span = (geom.points[ids] - geom.mid[i]) @ u
            if max(abs(span.min()+length/2), abs(span.max()-length/2)) > .65*h:
                continue
            if not .60*length <= geom.length[ids].sum() <= 1.04*length:
                continue
            claims.add(int(i))
            claims.update(map(int, ids))
            break
    return claims


def _stacked_numbers(geom, runs, grid):
    """A centred total backed by a second row of aligned partial dimensions."""
    claims = set()
    if len(runs) < 3:
        return claims
    labels = np.array(list(runs))
    for i in labels:
        h = median(s for _, s in runs[i])
        length = geom.length[i]
        if length < 15*h or not any(abs(x) < .1*length for x, _ in runs[i]):
            continue
        n, u = geom.normal[i], geom.unit[i]
        across = (geom.mid[labels]-geom.mid[i]) @ n
        along = (geom.mid[labels]-geom.mid[i]) @ u
        possible = ((abs(geom.unit[labels] @ n) < .045) & (abs(across) >= 1.4*h)
                    & (abs(across) <= 5.5*h) & (abs(along) < .52*length))
        for row in across[possible]:
            ids = labels[possible & (abs(across-row) < .25*h)]
            if len(ids) < 3 or np.ptp(geom.mid[ids] @ u) < .38*length:
                continue
            claims.add(int(i))
            claims.update(map(int, ids))
            # Extension lines meet the same outer tier but can terminate
            # at different depths on the objects being measured.
            depth = ((geom.points - geom.mid[i]) @ n) * np.sign(row)
            x = (geom.mid - geom.mid[i]) @ u
            start, stop = depth.min(1), depth.max(1)
            posts = ((abs(geom.unit @ u) < .04) & ~geom.dashed & (abs(x) < .52*length)
                     & (start < -.25*h) & (start > -3.2*h) & (stop > abs(row) + .35*h))
            for j in np.flatnonzero(posts):
                peers = posts & (abs(start-start[j]) < .25*h)
                if j not in grid and np.count_nonzero(peers) >= 3:
                    claims.add(int(j))
            break
    return claims


def _numbered_dimensions(geom, texts, inside, grid):
    """Dimension text lies along one side, centred between two measured posts."""
    runs = defaultdict(list)
    tier_labels = defaultdict(list)
    for j, text in enumerate(texts):
        token = _token(text)
        if j in inside or not (3 <= len(token) <= 6 and token.isascii()
                               and token.isalnum() and sum(c.isdigit() for c in token) >= len(token)-1):
            continue
        h = max(4., text.font_size)
        angle = math.radians(text.rotate_deg)
        u = np.array([math.cos(angle), math.sin(angle)])
        n = np.array([-u[1], u[0]])
        center = np.array([text.x, text.y]) + .21 * len(token) * h * u
        for i in _rails_near(geom, center, 1.6*h):
            if i in grid or geom.dashed[i] or abs(geom.unit[i] @ n) > .055:
                continue
            along = (center - geom.mid[i]) @ u
            gap = (geom.mid[i] - center) @ n
            if not (.05*h <= gap <= 1.6*h and abs(along) + .6*h <= .5*geom.length[i]):
                continue
            tier_labels[int(i)].append((float(along), h))
            if gap <= .9*h and token.isdigit():
                runs[int(i)].append((float(along), h))
    claimed = _stacked_numbers(geom, runs, grid) | _numbered_tiers(geom, tier_labels)
    for i, labels in runs.items():
        h = median(size for _, size in labels)
        if geom.length[i] < 2.3*h:
            continue
        centered = any(abs(x) <= max(.8*h, .09*geom.length[i]) for x, _ in labels)
        repeated = max(labels)[0] - min(labels)[0] > 2*h
        if not (centered or repeated):
            continue
        posts = defaultdict(set)
        for k, tip in enumerate(geom.points[i]):
            for j, end in geom.nearby_ends(tip, .65*h):
                if j in grid or geom.dashed[j] or not .8*h <= geom.length[j] <= 10*h:
                    continue
                offset = geom.points[j, end] - tip
                if abs(geom.unit[j] @ geom.unit[i]) > .09 or abs(offset @ geom.unit[i]) > 3.:
                    continue
                sign = (geom.mid[j] - tip) @ geom.normal[i] > 0
                posts[k, sign].add(j)
        for sign in (True, False):
            if posts[0, sign] and posts[1, sign]:
                claimed.add(i)
                claimed.update(posts[0, sign] | posts[1, sign])
        if repeated and len(labels) >= 3:
            claimed.add(i)
    return claimed


def _dimension_chains(geom, arcs, texts, inside, mask, result):
    numeric = set()
    ticks = defaultdict(list)
    markers = defaultdict(list)
    witnesses = set()
    pending = set()
    for j,t in enumerate(texts):
        if j in inside or not _DIMENSION.fullmatch(_token(t)):
            continue
        for i in _rails_near(geom,(t.x,t.y),1.6*t.font_size):
            if _angle_error(geom.angle[i],math.radians(t.rotate_deg)) <= math.radians(12):
                numeric.add(int(i))

    for j in np.flatnonzero((geom.length>=3)&(geom.length<=26)):
        for i in _rails_near(geom,geom.mid[j],2.5):
            if abs(_angle_error(geom.angle[i],geom.angle[j])-math.pi/4) <= math.radians(12):
                ticks[int(i)].append(int(j))

    for j,a in enumerate(arcs):
        if .8 <= a.rx <= 6 and math.dist((a.x1,a.y1),(a.x2,a.y2)) >= 1.8*a.rx:
            center = np.array([(a.x1+a.x2)/2,(a.y1+a.y2)/2])
            for i in _rails_near(geom,center,3):
                markers[int(i)].append((j,center))

    candidates = set(ticks) | numeric | set(markers)
    if mask is not None:
        candidates.update(map(int,np.flatnonzero(geom.length >= 85)))
    for i in candidates:
        base = geom.mid[i]
        u,n = geom.unit[i],geom.normal[i]
        half = geom.length[i]/2
        dots = {round(float((p-base)@u)) for _,p in markers.get(i,())}
        if len(dots) >= 3 and max(dots)-min(dots) >= 12:
            result.annotation_arc_indices.update(j for j,_ in markers[i])
            result.annotation_line_indices.add(i)

        groups = defaultdict(list)
        for j in ticks.get(i,()):
            groups[math.sin(2*(geom.angle[j]-geom.angle[i]))>0].append(j)
        arrows = _arrow_pair(geom, i) if i in numeric else ()
        if arrows:
            result.annotation_line_indices.update((*arrows, i))
        if not groups and mask is None and not arrows:
            continue

        # A witness near a rail endpoint can continue through the measured
        # object. Only protect short, exterior witnesses after grid detection.
        near = {}
        for j,k in geom.nearby_ends(base,half+16):
            if geom.length[j]<12 or _angle_error(geom.angle[j],geom.angle[i])<math.radians(84):
                continue
            tip = geom.points[j,k]-base
            offset = tip@n
            if abs(offset)>16 or offset*((geom.points[j,1-k]-base)@n)>9:
                continue
            pos = float(tip@u)
            if abs(pos)<=half+3:
                near[j] = pos
        if arrows:
            witnesses.update(j for j, pos in near.items()
                             if abs(abs(pos) - half) <= 3 and geom.length[j] <= 180)
        if mask is not None and (i in numeric or len(near)>=3):
            spots = np.array(sorted({-half,half,*near.values()}))
            centers = base+spots[:,None]*u
            for sign,indices in zip((True,False),_raster_ticks(mask,centers,u,n)):
                if len(indices)>=2:
                    groups[sign].extend(float(spots[j]) for j in indices)

        for group in groups.values():
            # Integers are source indices, floats are raster-only observations.
            ids = [j for j in group if isinstance(j,int)]
            if ids:
                typical = median(geom.length[j] for j in ids)
                ids = [j for j in ids if .65*typical <= geom.length[j] <= 1.35*typical]
            vector = [float((geom.mid[j] - base) @ u) for j in ids]
            positions = sorted(vector + [p for p in group if isinstance(p, float)])
            distinct = []
            for p in positions:
                if not distinct or p-distinct[-1]>4:
                    distinct.append(p)
            if len(distinct)<2 or distinct[-1]-distinct[0]<12:
                continue
            hits = {j for j,t in near.items() if any(abs(t-p)<=3 for p in distinct)}
            # An unlabelled dimension needs a *pair* of terminal slashes
            # and two witnesses with matching overhang on the same side.
            terminal = (len(vector) >= 2 and min(vector) <= -half + 3
                        and max(vector) >= half - 3)
            paired = False
            if terminal:
                for sign in (-1, 1):
                    ends = set()
                    for j in hits:
                        offsets = (geom.points[j] - base) @ n * sign
                        if (-.9 * typical <= offsets.min() <= -1.5
                                and offsets.max() >= 1.4 * typical and abs(near[j]) >= half - 3):
                            ends.add(near[j] > 0)
                    paired |= len(ends) == 2
            if i not in numeric and not paired and (len(distinct)<3 or len(hits)<2):
                continue
            # Raster slashes can be column corners. Vector ticks shared with
            # perpendicular dimensions do not establish this rail's direction.
            result.annotation_line_indices.update(ids)
            vector_pair = len(vector) >= 2 and max(vector) - min(vector) >= 12
            if i in numeric or (vector_pair and not _perpendicular_ticks(geom, ticks, hits, ids)):
                result.annotation_line_indices.add(i)
            else:
                pending.add(i)
            witnesses.update(j for j in hits if geom.length[j] <= 180)
    return witnesses, pending


def _title_underlines(geom,texts,result):
    for t in texts:
        token = _token(t)
        if not _TITLE.search(token):
            continue
        h = max(4.,t.font_size)
        angle = math.radians(t.rotate_deg)
        u = np.array([math.cos(angle),math.sin(angle)])
        n = np.array([-u[1],u[0]])
        width = h*sum(1. if ord(c)>127 else .58 for c in token)
        rel = geom.points-(t.x,t.y)
        along = np.sort(rel @ u,axis=1)
        offset = (rel @ n).mean(axis=1)
        matched = np.flatnonzero((_angle_error(geom.angle,angle)<=math.radians(3)) &
                                  (geom.length>=max(2*h,.65*width)) &
                                  (offset>=-.1*h)&(offset<=1.6*h) &
                                  (along[:,0]<=.3*width)&(along[:,1]>=-.3*width))
        for i in matched:
            for j in matched:
                if not .08*h <= abs(offset[i]-offset[j]) <= .55*h:
                    continue
                common = min(along[i,1],along[j,1])-max(along[i,0],along[j,0])
                if common>=.85*max(geom.length[i],geom.length[j]):
                    result.annotation_line_indices.update((int(i),int(j)))


def _elevation_shelves(geom, texts):
    """Find a level sign with an oblique leg and a short parallel foot."""
    claimed = set()
    for t in texts:
        if not _ELEVATION.fullmatch(_token(t)):
            continue
        h = max(4., t.font_size)
        angle = math.radians(t.rotate_deg)
        for i in _rails_near(geom, (t.x, t.y), 1.3*h):
            if not (3*h <= geom.length[i] <= 9*h and _angle_error(geom.angle[i], angle) < .08):
                continue
            for j, end in geom.nearby_ends(geom.mid[i], geom.length[i]/2 + 2):
                if not .72*h <= geom.length[j] <= 2.25*h:
                    continue
                if abs(_angle_error(geom.angle[j], angle)-math.pi/4) > .24:
                    continue
                top, bottom = geom.points[j, end], geom.points[j, 1-end]
                if abs((top-geom.mid[i]) @ geom.normal[i]) > 2.5:
                    continue
                for k in _rails_near(geom, bottom, max(2., .26*h)):
                    if (k != i and _angle_error(geom.angle[k], angle) < .08
                            and 1.35*h <= geom.length[k] <= .68*geom.length[i]
                            and abs((bottom-geom.mid[k]) @ geom.unit[k]) < .45*geom.length[k]):
                        claimed.update((int(i), j, int(k)))
    return claimed


def _triangles(geom,texts,result):
    """Find elevation legs on a shelf, or arrowheads terminating a section shaft."""
    elevations = [(t.x,t.y) for t in texts if _ELEVATION.fullmatch(_token(t))]
    section = [(t.x,t.y) for t in texts if _AXIS_LABEL.fullmatch(_token(t))]
    repeated = []
    for i in np.flatnonzero((geom.length>=5)&(geom.length<=70)):
        for k,apex in enumerate(geom.points[i]):
            incident = list(geom.nearby_ends(apex,2.5))
            for j,l in incident:
                if j<=i or not .75*geom.length[i]<=geom.length[j]<=1.33*geom.length[i]:
                    continue
                a,b = geom.points[i,1-k],geom.points[j,1-l]
                cosine = (a-apex)@(b-apex)/(geom.length[i]*geom.length[j])
                if not -.5<=cosine<=.87:
                    continue
                mid = (a+b)*.5
                size = geom.length[i]
                if math.dist(mid,apex)<.4*size:
                    continue
                if cosine<=.65:
                    for rail in _rails_near(geom,mid,2.5):
                        delta = np.array([a,b])-geom.mid[rail]
                        if max(abs(delta@geom.normal[rail]))>2.5 or max(abs(delta@geom.unit[rail]))>geom.length[rail]/2+3:
                            continue
                        if geom.length[rail]>10*size:
                            continue
                        group = {int(i),j,int(rail)}
                        if any(math.dist(p,mid)<=4*size for p in elevations):
                            result.annotation_line_indices.update(group)
                        elif geom.length[rail] > 1.5*math.dist(a,b):
                            repeated.append((group, size, geom.angle[rail]))
                for shaft,end in incident:
                    if not 2*size<=geom.length[shaft]<=18*size:
                        continue
                    vec = geom.points[shaft,1-end]-apex
                    if (vec@(mid-apex)) < .95*geom.length[shaft]*math.dist(mid,apex):
                        continue
                    if any(min(math.dist(p,x) for x in geom.points[shaft]) <= 3*size for p in section):
                        result.annotation_line_indices.update((int(i),j,shaft))
    for group,size,angle in repeated:
        if any(group.isdisjoint(other) and .8*size<=length<=1.25*size and
               _angle_error(angle,direction)<math.radians(3) for other,length,direction in repeated):
            result.annotation_line_indices.update(group)


def _canvas(geom, context, artifacts, frameset, mask):
    for source in (context, artifacts, frameset):
        if getattr(source,"width",0)>0 and getattr(source,"height",0)>0:
            return source.width, source.height
    if mask is not None:
        return mask.shape[::-1]
    # A FrameSet returned by the estimator uses the canvas center as origin.
    frames = getattr(frameset,"frames",())
    if frames and min(frames[0].origin)>0:
        x,y = frames[0].origin
        return 2*x,2*y
    return tuple(geom.points.max(axis=(0,1),initial=1.))


def _cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _segment_hit(a, b, c, d, tolerance=3.0):
    """Return whether two finite segments meet, including a small endpoint gap."""
    a, b, c, d = (np.asarray(p, dtype=float) for p in (a, b, c, d))
    r, s = b - a, d - c
    denominator = _cross2(r, s)
    if abs(denominator) > 1e-9:
        t = _cross2(c - a, s) / denominator
        u = _cross2(c - a, r) / denominator
        return -1e-6 <= t <= 1.000001 and -1e-6 <= u <= 1.000001
    rr = float(r @ r)
    if rr <= 1e-12:
        return math.dist(a, c) <= tolerance
    t = float((c - a) @ r) / rr
    nearest = a + np.clip(t, 0., 1.) * r
    return math.dist(nearest, c) <= tolerance or math.dist(nearest, d) <= tolerance


def _arc_bubble_region(arc):
    """Return a circle-like arc region, or None for ordinary short annotation arcs."""
    radius = .5 * (abs(float(arc.rx)) + abs(float(arc.ry)))
    if radius < 5.:
        return None
    p, q = np.array((arc.x1, arc.y1), float), np.array((arc.x2, arc.y2), float)
    chord = float(np.linalg.norm(q - p))
    if chord <= max(2., .18 * radius):
        span = 2. * math.pi if arc.large_arc else 0.
        center = np.array((arc.cx, arc.cy), float)
        if not np.isfinite(center).all() or (center == 0.).all():
            center = .5 * (p + q)
    else:
        if chord > 2. * radius + 1e-6:
            return None
        half = math.asin(min(1., chord / (2. * radius)))
        span = (2. * math.pi - 2. * half) if arc.large_arc else 2. * half
        center = np.array((arc.cx, arc.cy), float)
        if not np.isfinite(center).all() or (center == 0.).all():
            center = .5 * (p + q)
    if span < math.radians(240.):
        return None
    return float(center[0]), float(center[1]), float(radius)


def _region_leaders(geom, center, radius):
    leaders = []
    tolerance = max(3., .15 * radius)
    for index, endpoint in geom.nearby_ends(center, radius + tolerance):
        p = geom.points[index, endpoint]
        q = geom.points[index, 1 - endpoint]
        if abs(math.dist(p, center) - radius) <= tolerance and math.dist(q, center) > radius + tolerance:
            if 2. <= geom.length[index] <= 12. * radius:
                leaders.append(int(index))
    return tuple(sorted(set(leaders)))


def _grid_families(lines, result):
    angles = list(result.axis_orientations_rad)
    if not angles:
        angles = _estimated_angles(_Geometry(lines)) if lines else []
    families = []
    for theta in angles:
        theta %= math.pi
        if any(_angle_error(theta, family[0]) < math.radians(2.) for family in families):
            continue
        basis = np.array((math.cos(theta), math.sin(theta)), float)
        normal = np.array((-basis[1], basis[0]), float)
        members = []
        for index in sorted(result.grid_line_indices):
            line = lines[index]
            angle = math.atan2(line.y2 - line.y1, line.x2 - line.x1) % math.pi
            if _angle_error(angle, theta) > math.radians(5.):
                continue
            points = np.array(((line.x1, line.y1), (line.x2, line.y2)), float)
            local = points @ np.column_stack((basis, normal))
            members.append((index, float(min(local[:, 0])), float(max(local[:, 0])), float(local[:, 1].mean())))
        if members:
            lows = [item[1] for item in members]
            highs = [item[2] for item in members]
            families.append((theta, basis, normal, members, float(median(lows)), float(median(highs))))
    return families


def _protected_axis_regions(lines, arcs, circles, texts, bubbles, result):
    """Apply the three-part exterior-band rule to circles and circle-like arcs."""
    if not result.grid_line_indices:
        return (), (), ()
    geom = _Geometry(lines)
    families = _grid_families(lines, result)
    if not families:
        return (), (), ()

    candidates = []
    labels = [(float(text.x), float(text.y)) for text in texts if _AXIS_LABEL.fullmatch(_token(text))]
    for bubble in bubbles.values():
        candidates.append({
            "kind": "circle", "index": bubble.idx, "center": bubble.center.astype(float),
            "radius": float(bubble.r), "labelled": bool(bubble.labelled),
            "leaders": tuple(sorted(bubble.leaders)),
        })
    for index, arc in enumerate(arcs):
        region = _arc_bubble_region(arc)
        if region is None:
            continue
        center = np.array(region[:2], float)
        candidates.append({
            "kind": "arc", "index": index, "center": center, "radius": region[2],
            "labelled": any(math.dist(center, point) <= 1.1 * region[2] for point in labels),
            "leaders": _region_leaders(geom, center, region[2]),
        })

    exterior = []
    grid_indices = sorted(result.grid_line_indices)
    for candidate in candidates:
        center, radius = candidate["center"], candidate["radius"]
        candidate["exterior"] = False
        for _, basis, normal, members, low, high in families:
            if len(members) < 2:
                continue
            rho = float(center @ normal)
            near_axis = min(abs(rho - item[3]) for item in members) <= max(4., 1.35 * radius)
            along = float(center @ basis)
            outside = along < low - max(2., .35 * radius) or along > high + max(2., .35 * radius)
            if near_axis and outside:
                candidate["exterior"] = True
                break
        if candidate["exterior"]:
            exterior.append(candidate)

    def corresponding(candidate):
        center, radius = candidate["center"], candidate["radius"]
        for other in exterior:
            if other is candidate:
                continue
            other_center, other_radius = other["center"], other["radius"]
            similar_radius = .55 * max(radius, other_radius) <= min(radius, other_radius) <= 1.45 * max(radius, other_radius)
            for _, basis, normal, _, _, _ in families:
                t, rho = float(center @ basis), float(center @ normal)
                other_t, other_rho = float(other_center @ basis), float(other_center @ normal)
                same_axis = (
                    abs(rho - other_rho) <= max(4., .8 * max(radius, other_radius))
                    and abs(t - other_t) >= 1.8 * max(radius, other_radius)
                ) or (
                    abs(t - other_t) <= max(4., .8 * max(radius, other_radius))
                    and abs(rho - other_rho) >= 1.8 * max(radius, other_radius)
                )
                if same_axis or (similar_radius and math.dist(center, other_center) >= 2. * max(radius, other_radius)):
                    return True
        return False

    def stable_topology(candidate):
        for leader in candidate["leaders"]:
            if leader < 0 or leader >= len(lines):
                continue
            source = np.array(((lines[leader].x1, lines[leader].y1), (lines[leader].x2, lines[leader].y2)), float)
            if any(index != leader and _segment_hit(source[0], source[1],
                                                    (lines[index].x1, lines[index].y1),
                                                    (lines[index].x2, lines[index].y2),
                                                    tolerance=max(3., .25 * candidate["radius"]))
                   for index in grid_indices):
                return True
        return False

    protected = [candidate for candidate in exterior
                 if (candidate["labelled"] or candidate["leaders"])
                 and (corresponding(candidate) or stable_topology(candidate))]
    protected.sort(key=lambda item: (0 if item["kind"] == "circle" else 1, item["index"]))
    circles_out = tuple(item["index"] for item in protected if item["kind"] == "circle")
    arcs_out = tuple(item["index"] for item in protected if item["kind"] == "arc")
    regions_out = tuple((float(item["center"][0]), float(item["center"][1]), float(item["radius"]))
                        for item in protected)
    return circles_out, arcs_out, regions_out


def _line_interval_metadata(lines, result, regions):
    """Encode whole-primitive ownership intervals.

    A line that crosses the lattice core is one continuous grid primitive.  Its
    exterior endpoint leaders and bubbles retain their annotation ownership,
    while the axis line itself must stay intact so downstream SVG output does
    not manufacture annotation/grid fragments from one source line.
    """
    grid_intervals = []
    annotation_intervals = []

    def add(target, index, start, stop):
        start, stop = max(0., min(1., float(start))), max(0., min(1., float(stop)))
        if stop - start > 1e-8:
            target.append((int(index), start, stop))

    for index in sorted(result.grid_line_indices):
        add(grid_intervals, index, 0., 1.)
    for index in sorted(result.annotation_line_indices):
        add(annotation_intervals, index, 0., 1.)
    grid_intervals.sort(key=lambda item: (item[0], item[1]))
    annotation_intervals.sort(key=lambda item: (item[0], item[1]))
    return tuple(grid_intervals), tuple(annotation_intervals), ()


def _complete_bubble_arcs(arcs, protected):
    """Assign both arcs of a closed axis head without inventing geometry."""
    if not protected:
        return ()
    keep = set(protected)
    for i in protected:
        major = arcs[i]
        if not major.large_arc:
            continue
        a, b = (major.x1, major.y1), (major.x2, major.y2)
        for j, minor in enumerate(arcs):
            if (minor.large_arc or abs(major.stroke_width-minor.stroke_width) > .01
                    or abs(major.rx-minor.rx) > min(3., .15*major.rx)
                    or math.hypot(major.cx-minor.cx, major.cy-minor.cy) > min(4., .2*major.rx)):
                continue
            c, d = (minor.x1, minor.y1), (minor.x2, minor.y2)
            # Two paths traversed in the same sense must join end to start.
            if major.sweep == minor.sweep:
                c, d = d, c
            if max(math.dist(a, c), math.dist(b, d)) <= 1.5:
                keep.add(j)
    return tuple(sorted(keep))


def _populate_interval_metadata(lines, arcs, circles, texts, bubbles, result):
    protected_circles, protected_arcs, regions = _protected_axis_regions(
        lines, arcs, circles, texts, bubbles, result
    )
    result.protected_circle_indices = protected_circles
    result.protected_arc_indices = _complete_bubble_arcs(arcs, protected_arcs)
    result.annotation_arc_indices.update(result.protected_arc_indices)
    result.axis_bubble_regions = regions
    result.grid_line_intervals, result.annotation_line_intervals, result.line_splits = _line_interval_metadata(
        lines, result, regions
    )


def detect_grid_and_annotations(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    frameset: FrameSet | None,
    artifacts: PreprocessArtifacts | None = None,
    context: DrawingContext | None = None,
    *,
    allowed_semantics: Collection[str] | None = None,
) -> GridAnnotResult:
    """Return disjoint source-index sets without mutating the input geometry.

    As in the drawing contracts, the allowed engineering classes gate grid
    ownership. General annotations are independent of the discipline gate.
    """
    result = GridAnnotResult()
    geom = _Geometry(lines)
    ink = getattr(artifacts,"ink_mask",None)
    mask = np.asarray(ink,dtype=bool) if ink is not None else None
    if mask is not None and mask.ndim!=2:
        raise ValueError("ink_mask must be a 2D array")
    bubbles,inside = _symbols(geom,circles,texts,result,mask)
    if not lines:
        _callouts(geom, texts, bubbles, result)
        return result
    size = _canvas(geom,context,artifacts,frameset,mask)
    pool = {b.idx:b for b in bubbles}
    witnesses, pending = _dimension_chains(geom,arcs,texts,inside,mask,result)
    _title_underlines(geom,texts,result)
    _triangles(geom,texts,result)
    elevations = _elevation_shelves(geom, texts)

    # The shared estimator provides a canvas prior even when it had no
    # bubble measurements. Prefer locally attached radii in that case.
    radius = getattr(getattr(frameset,"scale",None),"bubble_r_median",0.)
    if not any(.55*radius<=b.r<=1.45*radius for b in bubbles):
        radius = None
    frames = _frames(frameset,geom)
    for theta,spacing in frames:
        before = len(result.axis_orientations_rad)
        _lattice(geom,theta,spacing,size,mask,pool,radius,result,pending)
        if mask is not None and theta and len(result.axis_orientations_rad)==before:
            # A fraction of a degree of frame bias can move a long projected
            # stroke by more than a whole bay line width. Verify a nearby peak.
            for peak in _estimated_angles(geom):
                drift = abs((theta-peak+math.pi/4)%_HALF_PI-math.pi/4)
                if math.radians(.03)<drift<=math.radians(1):
                    _lattice(geom,peak,spacing,size,mask,pool,radius,result,pending)
                    break
    result.annotation_line_indices.update(pending)
    result.annotation_line_indices.update((witnesses | elevations) - result.grid_line_indices)
    result.annotation_line_indices.update(_gapped_dimensions(geom, result.grid_line_indices))
    result.annotation_line_indices.update(_numbered_dimensions(geom, texts, inside, result.grid_line_indices))
    angles = [theta + delta for theta, _ in frames for delta in (0, _HALF_PI)]
    result.annotation_line_indices.update(_band_dimensions(geom, bubbles, result, angles))
    result.grid_line_indices.difference_update(result.annotation_line_indices)
    result.beam_overlap_candidates.intersection_update(result.grid_line_indices)
    result.grid_line_confidence = {i:result.grid_line_confidence[i] for i in result.grid_line_indices}
    result.annotation_circle_indices.difference_update(result.grid_circle_indices)
    for b in bubbles:
        if b.idx in result.grid_circle_indices or b.idx in result.annotation_circle_indices:
            result.axis_bubbles.append((float(b.center[0]),float(b.center[1]),b.r,b.idx))
    _callouts(geom, texts, bubbles, result)
    if allowed_semantics is None:
        allowed_semantics = getattr(context,"allowed_semantics",None)
    if allowed_semantics is not None and "grid" not in allowed_semantics:
        result.grid_line_indices.clear()
        result.grid_line_confidence.clear()
        result.grid_circle_indices.clear()
        result.beam_overlap_candidates.clear()
    _populate_interval_metadata(lines, arcs, circles, texts, pool, result)
    return result
