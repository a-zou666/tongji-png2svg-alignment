"""Detect plumbing symbols from enclosed ink, before assigning generic wall labels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations, pairwise

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .contracts import ArcPrimitive, CirclePrimitive, LinePrimitive
from .drawing_frame import DrawingFrame, FrameSet
from .evaluator import (
    arc_endpoint_to_center,
    sample_arc_points,
    sample_circle_points,
    sample_line_points,
)
from .geometry import _rdp

__all__ = ["PlumbingResult", "detect_plumbing_fixtures", "recover_fixture_arcs"]

_PRIMARY = {"sink", "bathtub", "toilet", "squat_toilet", "urinal"}
_OTHER = "other_plumbing_fixture"


def _normalise_fixture_region(raw, kind=None):
    values = tuple(raw)
    if len(values) == 4:
        coords = values
        label = kind
    elif len(values) == 5:
        coords = values[:4]
        label = values[4] if values[4] is not None else kind
    else:
        raise ValueError("fixture region must contain four coordinates and an optional kind")
    if label is None:
        label = _OTHER
    return (*[float(value) for value in coords], str(label))


def _append_fixture_region(result, raw, kind=None):
    region = _normalise_fixture_region(raw, kind)
    result.fixture_boxes.append(region)
    result.fixture_regions += (region,)


@dataclass
class PlumbingResult:
    line_labels: dict[int, str] = field(default_factory=dict)
    arc_labels: dict[int, str] = field(default_factory=dict)
    circle_labels: dict[int, str] = field(default_factory=dict)
    recovered_lines: list[LinePrimitive] = field(default_factory=list)
    recovered_circles: list[CirclePrimitive] = field(default_factory=list)
    fixture_boxes: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    fixture_regions: tuple[tuple[float, float, float, float, str], ...] = ()

    def __post_init__(self):
        boxes = tuple(self.fixture_boxes or ())
        regions = tuple(self.fixture_regions or ())
        if boxes:
            normalised = []
            for index, box in enumerate(boxes):
                kind = None
                if len(tuple(box)) == 4 and index < len(regions):
                    candidate = tuple(regions[index])
                    if len(candidate) == 5:
                        kind = candidate[4]
                normalised.append(_normalise_fixture_region(box, kind))
        else:
            normalised = [_normalise_fixture_region(region) for region in regions]
        self.fixture_boxes = normalised
        self.fixture_regions = tuple(normalised)


def _normal(u):
    return np.array([-u[1], u[0]])


def _frame_axes(frameset: FrameSet | None):
    frames = getattr(frameset, "frames", ()) or (DrawingFrame(),)
    return [axis for frame in frames for axis in (frame.unit_u, frame.unit_v)]


def _door_scale(frameset: FrameSet | None, extent: int):
    scale = getattr(frameset, "scale", None)
    radius = getattr(scale, "door_r_median", None)
    # A crop with no scale evidence gets a canvas-size prior from the frame
    # estimator. It describes the crop, not the physical size of its symbols.
    if radius and radius > 0 and (extent >= 2500 or getattr(scale, "scale_confidence", 1) > 0):
        return radius
    return 35.0 if extent >= 2500 else None


@dataclass
class _Box:
    center: np.ndarray
    u: np.ndarray
    width: float
    height: float

    @property
    def v(self):
        return _normal(self.u)

    def local(self, points):
        return (points - self.center) @ np.column_stack((self.u, self.v))

    def bounds(self):
        half = (abs(self.u) * self.width + abs(self.v) * self.height) / 2
        return (*map(float, self.center - half), *map(float, self.center + half))

    def sample(self, ink, x, y):
        """Sample a grid of offsets in local pixels, with white outside the drawing."""
        p = (self.center + np.asarray(x)[..., None] * self.u
             + np.asarray(y)[..., None] * self.v)
        return ndi.map_coordinates(ink, np.moveaxis(p[..., ::-1], -1, 0), order=0)


def _fit_box(points, u):
    basis = np.column_stack((u, _normal(u)))
    xy = points @ basis
    lo, hi = xy.min(0), xy.max(0)
    w, h = hi - lo + np.abs(u).sum()
    return _Box(basis @ ((lo + hi) / 2), u, w, h)


@dataclass
class _Void(_Box):
    points: np.ndarray
    w_eq: float
    h_eq: float

    @property
    def fill(self):
        return len(self.points) / (self.width * self.height)

    @property
    def moment_fill(self):
        # A rotated pixel at a corner can add a whole row to a fitted box.
        # The equivalent rectangle uses both principal second moments instead.
        return len(self.points) / (self.w_eq * self.h_eq)

    @property
    def aspect(self):
        return self.width / self.height


def _moments(points, axes):
    centered = points - points.mean(0)
    values, basis = np.linalg.eigh(centered.T @ centered / len(points))
    w, h = np.sqrt(12 * np.maximum(values[::-1], 0) + 1)
    u = basis[:, 1]
    # Quantization can skew the principal axis of a tiny curved symbol. Snap
    # only to a nearby axis, considering every wing, never force the main frame.
    if axes:
        nearest = max(axes, key=lambda a: abs(u @ a))
        if abs(u @ nearest) >= math.cos(math.radians(8)):
            u = nearest
    box = _fit_box(points, u)
    return _Void(box.center, u, box.width, box.height, points, w, h)


def _cavities(ink, axes, limit):
    labels, _ = ndi.label(~ink)  # default cross structure, exactly one background pass
    height, width = ink.shape
    result = []
    for index, slices in enumerate(ndi.find_objects(labels), 1):
        sy, sx = slices
        if not sx.start or not sy.start or sx.stop == width or sy.stop == height:
            continue
        if max(sx.stop - sx.start, sy.stop - sy.start) > limit:
            continue
        y, x = np.nonzero(labels[slices] == index)
        # A one-pixel-deep mounting slot may split at a diagonal step.
        if len(x) >= 2:
            result.append(_moments(np.column_stack((x + sx.start, y + sy.start)), axes))
    return result


@dataclass
class _Fixture:
    kind: str
    box: _Box
    holes: tuple[_Void, ...]
    rectangular: bool = False


def _patch(ink, box, margin=2):
    x0, y0, x1, y1 = box.bounds()
    x, y = max(0, math.floor(x0) - margin), max(0, math.floor(y0) - margin)
    return ink[y:math.ceil(y1) + margin + 1, x:math.ceil(x1) + margin + 1], np.array([x, y])


def _silhouette(patch, origin, hole):
    """Find the filled outer rim, including a disconnected nested inner rim."""
    filled = ndi.binary_fill_holes(patch)
    seed = np.zeros_like(patch)
    x, y = hole.points[0] - origin
    if not filled[y, x]:
        return seed
    seed[y, x] = True
    return ndi.binary_propagation(seed, mask=filled)


def _symmetric(points, box, axis, tolerance):
    local = box.local(points) / (box.width, box.height)
    reflection = local.copy()
    reflection[:, axis] *= -1
    return np.mean(cKDTree(local).query(reflection)[0] <= tolerance)


def _rectangular_sink(ink, q):
    """A near-rectangular bowl with a detached drain and a second rim."""
    if not (q.height >= 12 and 1.15 <= q.aspect <= 2.1 and 0.91 <= q.fill < 0.99):
        return
    # Enclosed islands exclude taps, hatching and lines crossing the bowl.
    lo = q.points.min(axis=0)
    void = np.zeros(tuple((q.points.max(axis=0) - lo + 1)[::-1]), bool)
    void[tuple((q.points - lo).T[::-1])] = True
    islands = ndi.binary_fill_holes(void) & ~void
    points = np.argwhere(islands)[:, ::-1] + lo
    if not 0.006 * q.width * q.height <= len(points) <= 0.05 * q.width * q.height:
        return
    size = np.ptp(points, axis=0) + 1
    # Tiny raster discs lose a large fraction of their bounding square at the corners.
    if (ndi.label(islands)[1] != 1 or size.max() > 1.3 * size.min() or len(points) < 0.55 * np.prod(size)
            or np.linalg.norm(q.local(points.mean(axis=0)) / (q.width, q.height)) > 0.22):
        return
    # Require two separated long rails on both sides of the bowl.
    along = np.linspace(-0.38, 0.38, 41) * q.width
    offsets = q.height / 2 + np.arange(0, 0.25 * q.height + 1)
    for sign in (-1, 1):
        hits = q.sample(ink, along, sign * offsets[:, None]).mean(axis=1)
        if np.count_nonzero(np.diff(np.r_[False, hits >= 0.72].astype(int)) == 1) < 2:
            return
    return _Fixture("sink", _Box(q.center, q.u, q.width + 2, q.height + 2), (q,), rectangular=True)


def _sink(ink, q, axes, scale):
    if not (1.04 <= q.aspect <= 2.05 and .47 < q.fill < .91):
        return
    patch, origin = _patch(ink, _Box(q.center, q.u, 2.3*q.width, 2.7*q.height))
    filled = _silhouette(patch, origin, q)
    points = np.argwhere(filled)[:, ::-1] + origin
    if not len(points):
        return
    rim = _moments(points, axes)
    w, h = rim.width, rim.height
    if scale and not .54 <= w / scale <= .98:
        return
    if not (1.07 <= rim.aspect <= 1.63 and .65 <= rim.fill <= .88):
        return
    a, b = rim.local(q.center) / (w, h)
    if abs(a) > .09 or abs(b) > .16 or abs(rim.u @ q.u) < .86:
        return
    area = w * h
    coverage = (filled & patch).sum() / area
    ratio = len(q.points) / area
    # At drawing resolution the nested strokes usually merge. At higher
    # resolution a white annulus separates the two thinner elliptical strokes.
    if not (.16 <= ratio <= .52 and .09 <= coverage <= .63):
        return
    if coverage < .40 or ratio > .35:
        rays = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        r = np.linspace(.14, .55, 50)[:, None]
        bands = rim.sample(ink, w*r*np.cos(rays), h*r*np.sin(rays))
        if (np.count_nonzero(bands[1:] & ~bands[:-1], axis=0) >= 2).mean() < .55:
            return
    xy = rim.local(points) / (w, h)
    radii = np.linalg.norm(xy, axis=1)
    overlap = (radii <= .5).sum()
    if overlap / (len(points) + math.pi * area / 4 - overlap) < .83:
        return
    central = np.count_nonzero(patch[filled] & (radii < .17)) / area
    if not .003 < central < .075:
        return
    if np.linalg.norm(rim.local(q.points) / (w, h), axis=1).min() > .15:
        return
    if _symmetric(points, rim, 0, .055) < .92:
        return
    return _Fixture("sink", rim, (q,))


def _bathtub(ink, q):
    if not (1.55 <= q.aspect <= 2.85 and .64 < q.fill < 1):
        return
    w, h = q.width, q.height
    # A vanity frame may also have two parallel rails, but encloses a basin.
    middle = np.abs(q.local(q.points) / (w, h)) <= (.20, .28)
    if np.all(middle, axis=1).sum() < .19*w*h:
        return
    # Scan across each long side for two distinct strokes, not just one thick rail.
    offsets = np.linspace(.32, .78, 81)
    x = np.linspace(-.34, .34, 81) * w
    sides = []
    for sign in (-1, 1):
        p = q.sample(ink, x, sign * h * offsets[:, None]).mean(1)
        peaks = np.flatnonzero(p >= .64)
        pairs = [(i, j) for i in peaks for j in peaks
                 if .072 <= offsets[j] - offsets[i] <= .205 and p[i:j].min() < .50]
        if not pairs:
            return
        _, j = min(pairs, key=lambda pair: pair[1])
        sides.append(offsets[j])
    end = np.linspace(.39, .59, 41) * w
    y = np.linspace(-.21, .21, 41)[:, None] * h
    density = [q.sample(ink, s * end, y).mean() for s in (-1, 1)]
    if max(density) <= .48 or abs(density[0] - density[1]) <= .11:
        # A single drain can be much smaller than a bank of taps. It must
        # lie inside the cavity, well away from its rounded ends and rails.
        end = np.linspace(.22, .43, 41) * w
        density = [q.sample(ink, s * end, y).mean() for s in (-1, 1)]
        if max(density) < .035 or abs(density[0] - density[1]) < .028 or q.fill > .99:
            return
    u = q.u if density[1] > density[0] else -q.u
    depth = max(1.254, 2*max(sides) + .12) * h
    return _Fixture("bathtub", _Box(q.center + .045*w*u, u, 1.28*w, depth), (q,))


def _toilet(bowl, tank, scale):
    if scale and not .42 < tank.w_eq / scale < .81:
        return
    if not (2 <= tank.w_eq / tank.h_eq <= 4.25
            and .95 < tank.moment_fill < 1.035):
        return
    w, h = bowl.width, bowl.height
    dx, dy = bowl.local(tank.center)
    x = abs(dx)
    if not (abs(bowl.u @ tank.u) < .21 and .72 <= x/w <= 1.16 and abs(dy) < .15*h
            and .80 <= tank.w_eq/w <= 1.55 and .25 <= tank.h_eq/h <= .85
            and .04 <= (x - (w + tank.h_eq)/2) / h <= .55):
        return
    u = np.sign(dx)*bowl.u
    along = (bowl.points - bowl.center) @ u
    taper = (along < -.27*w).sum() / max(1, (along > .27*w).sum())
    # Smooth oval bowls have equal ends. Admit them only when tightly
    # coupled to a wider tank and both ends narrow relative to the middle.
    if taper >= .87 and (x > .92*w or tank.w_eq < 1.2*h or max((along < -.33*w).sum(),
            (along > .33*w).sum()) > .14*len(along)):
        return
    if _symmetric(bowl.points, bowl, 1, .09) < .89:
        return
    rear = x + tank.h_eq/2 + .23*h
    box = _Box(bowl.center + u*(rear - .71*w)/2, u, rear + .71*w, 1.26*tank.w_eq)
    return _Fixture("toilet", box, (bowl, tank))


def _squat(ink, body, cap):
    h, w = body.width, body.height
    dx, dy = body.local(cap.center)
    distance = abs(dx)
    if not (abs(dy) <= .16*w + .5 and .58 <= distance/h <= 1.05 and abs(body.u @ cap.u) < .32):
        return
    # Compare centerline widths. The measured crossbar between the voids
    # estimates stroke thickness. Use the rectangular moment width for the
    # body, and average span and moment width for the curved, tapered cap.
    stroke = max(0., distance - (body.w_eq + cap.h_eq)/2)
    body_w = body.h_eq + stroke
    cap_w = (cap.width + cap.w_eq)/2 + stroke
    if not (1.06*body_w - 1 <= cap_w <= 1.38*body_w + .5
            and .11 <= cap.h_eq/h <= .32
            and .12 <= len(cap.points) / len(body.points) <= .38 and .80 <= cap.moment_fill <= 1.03):
        return
    u = np.sign(dx)*body.u
    # A rectangular cell can have the same moment fill. Require a change
    # in width with depth, allowing either taper direction on a coarse grid.
    depth = (cap.points - cap.center) @ u
    lateral = np.abs((cap.points - cap.center) @ _normal(u))
    if np.isclose((depth - depth.mean()) @ lateral, 0):
        return
    box = _Box(body.center + .17*dx*body.u, u, 2.36*distance, 1.28*distance)
    along = np.linspace(-.8, .52, 22) * distance
    outside = np.linspace(-.84, .84, 22) * distance
    for s in (-1, 1):
        if box.sample(ink, along, s*.45*distance).mean() < .78:
            return
        if box.sample(ink, outside, s*.78*distance).mean() > .23:
            return
    # Continuous rails on drawings can mimic a pair of adjacent voids.
    # The sides of a pan stop just beyond the rim at both ends.
    ends = box.sample(ink, np.array([-1.30, 1.30])[:, None]*distance,
                      np.linspace(-.42, .42, 19)*distance)
    if ends.mean() > .05:
        return
    # Require the transverse tread separating the pan and the rounded trap.
    bars = np.linspace(.5*h, distance - .35*cap.h_eq, 9)[:, None]
    if body.sample(ink, np.sign(dx)*bars, np.linspace(-.44, .44, 15)*w).mean(1).max() < .8:
        return
    return _Fixture("squat_toilet", box, (body, cap))


def _urinal(ink, front, nearby, axes):
    area = len(front.points)
    # Allow one lost pixel per slot on a coarse grid. Larger symbols still
    # require holes proportional to the front opening, never just pinholes.
    mounts = [q for q in nearby if max(2, .10*area - 1) <= len(q.points) <= 1.18*area
              and q.moment_fill >= .55]
    centroid = front.points.mean(0)
    for left, right in combinations(mounts, 2):
        la, ra = len(left.points), len(right.points)
        delta = right.center - left.center
        separation = np.linalg.norm(delta)
        if not (.65*front.width <= separation <= 1.75*front.width
                and min(la, ra) >= .24*max(la, ra) and max(la, ra)+1 >= .12*area):
            continue
        # A nearly isotropic front has an unstable PCA axis. The two mounts
        # also give a local direction when the drawing frame is unavailable.
        for axis in (front.u, *axes, delta/separation):
            main = _fit_box(front.points, axis)
            w, h = main.width, main.height
            if not (w + 1 >= 1.08*h and w/h <= 1.8):
                continue
            # The centroid lies toward the broad, mounted end. A continuous
            # offset is less sensitive to aliasing than counting end rows.
            offset = (centroid - main.center) @ main.v
            if abs(offset) < .03*h:
                continue
            u = -np.sign(offset)*axis
            rear = [_fit_box(q.points, u) for q in (left, right)]
            basis = np.column_stack((u, -_normal(u)))
            (lx, ly), (rx, ry) = [(q.center - main.center) @ basis for q in rear]
            if not (lx*rx < 0 and .19*w <= min(abs(lx), abs(rx))
                    and max(abs(lx), abs(rx)) <= .96*w and .46*w <= min(ly, ry)
                    and max(ly, ry) <= 1.10*w and abs(ly-ry) <= .23*h
                    and abs(lx+rx) <= .29*w+1 and .76*w <= abs(lx-rx) <= 1.48*w+1):
                continue
            lw, rw = (q.width for q in rear)
            # A diagonal step can also shorten the visible span of each slot.
            if not (all(.10*h <= q.height <= 1.15*h for q in rear)
                    and min(lw, rw)+.5 >= .28*w and max(lw, rw) <= w+1
                    and max(lw, rw)+2 >= .50*w and lw+rw+3 >= .86*w):
                continue
            span = 2.15*(w + abs(lx-rx))/2
            box = _Box(main.center - .25*h*_normal(u), u, 1.28*span, 1.13*span)
            back = box.sample(ink, np.linspace(-.4, .4, 19)*span,
                              np.linspace(-.54, -.29, 11)[:, None]*span)
            # A wall can stand close to one side. Look for clearance between
            # the shoulder and that wall over a narrow band of offsets.
            sides = np.linspace(.58, .72, 6)[:, None]*np.array([-1, 1])
            outside = box.sample(ink, sides*span, np.linspace(-.15, .36, 21)[:, None, None]*span)
            clearance = outside.mean(0).min(0)
            if back.mean(1).max() < .80 or np.any(clearance > .22):
                continue
            # Verify solid shoulders on both sides of the wide end.
            x = np.linspace(.5, .8, 11)*w
            y = np.linspace(-.45, .05, 11)[:, None]*h*np.sign(-offset)
            if all(main.sample(ink, sign*x, y).mean() >= .83 for sign in (-1, 1)):
                return _Fixture("urinal", box, (front, left, right))


def _discover(ink, axes, scale):
    holes = _cavities(ink, axes, 3*scale if scale else max(ink.shape))
    if not holes:
        return []
    tree = cKDTree([q.center for q in holes])
    candidates = []
    for q in holes:
        w = q.width
        if w < 5:
            continue
        basin = _rectangular_sink(ink, q)
        if basin:
            candidates.append(basin)
            continue
        relative = w / scale if scale else None
        if (not scale or 1.45 <= relative <= 2.63) and w >= 24:
            tub = _bathtub(ink, q)
            if tub:
                candidates.append(tub)
                continue
        if (not scale or .30 <= relative <= .82) and w >= 10:
            basin = _sink(ink, q, axes, scale)
            if basin:
                candidates.append(basin)
                continue
        if scale and not .13 <= relative <= .75:
            continue
        neighbors = [holes[i] for i in sorted(tree.query_ball_point(q.center, 1.6*w))
                     if holes[i] is not q]
        if not neighbors:
            continue
        if 1.12 <= q.aspect <= 1.65 and .63 <= q.fill <= .92 and w >= 10:
            for tank in neighbors:
                toilet = _toilet(q, tank, scale)
                if toilet:
                    candidates.append(toilet)
                    break
        if (1.65 <= q.w_eq/q.h_eq <= 2.85 and q.moment_fill >= .90
                and w >= 9):
            for cap in neighbors:
                pan = _squat(ink, q, cap)
                if pan:
                    candidates.append(pan)
                    break
        if ((not scale or relative <= .41) and len(q.points) >= 12
                and .75 <= q.moment_fill <= .99 and q.w_eq <= 1.8*q.h_eq):
            urinal = _urinal(ink, q, neighbors, axes)
            if urinal:
                candidates.append(urinal)
    return candidates


def _boundary(mask):
    """Walk oriented grid edges around a filled component, with no OpenCV dependency."""
    y, x = np.nonzero(mask)
    edges = {}
    for dx, dy, ax, ay, bx, by in (
        (0, -1, 0, 0, 1, 0), (1, 0, 1, 0, 1, 1),
        (0, 1, 1, 1, 0, 1), (-1, 0, 0, 1, 0, 0),
    ):
        exposed = ~mask[y + dy, x + dx]
        for i, j in zip(x[exposed], y[exposed]):
            edges.setdefault((i+ax, j+ay), []).append((i+bx, j+by))
    longest = []
    while edges:
        start = next(iter(edges))
        loop = [start]
        while True:
            outgoing = edges[loop[-1]]
            end = outgoing.pop()
            if not outgoing:
                del edges[loop[-1]]
            loop.append(end)
            if end == start:
                break
        if len(loop) > len(longest):
            longest = loop
    return np.asarray(longest, dtype=float) - .5


def _contour(region, ink, epsilon):
    # Both sides of a stroke are traced from their respective ink-adjacent
    # boundary. Recentre on observed ink to avoid outlining individual pixels.
    edge = _boundary(np.pad(region, 1)) - 1
    smoothed = []
    for x, y in edge:
        i, j = max(0, int(x)-1), max(0, int(y)-1)
        rows, cols = np.nonzero(ink[j:int(y)+3, i:int(x)+3])
        if len(rows):
            smoothed.append((i + cols.mean(), j + rows.mean()))
    if len(smoothed) < 4:
        return np.empty((0, 2))
    path = np.asarray(smoothed)
    split = np.argmax(np.linalg.norm(path - path[0], axis=1))
    return np.vstack((_rdp(path[:split+1], epsilon)[:-1], _rdp(path[split:], epsilon)))


def _merged_rim(b, q, ink):
    # Test the band between the two boundaries. With a white annulus
    # the independent contours can still be recovered directly.
    t = np.linspace(0, math.tau, 48, endpoint=False)
    mid = (b.center + q.center)/2
    radii = (b.width+q.width)/4, (b.height+q.height)/4
    xy = (mid + np.outer(radii[0]*np.cos(t), b.u)
          + np.outer(radii[1]*np.sin(t), b.v))
    return ndi.map_coordinates(ink, xy[:, ::-1].T, order=0).mean() > .65


def _tap_side(b, ink):
    """The stem projects inward from a wide deck on only one short side."""
    x = np.linspace(-.16, .16, 13)*b.width
    y = np.linspace(.10, .34, 13)[:, None]*b.height
    density = [b.sample(ink, x, side*y).mean() for side in (-1, 1)]
    if max(density) >= .65 and abs(density[1]-density[0]) > .30:
        return 1 if density[1] > density[0] else -1
    return 0


def _fixture_circles(fixture, ink, vectors, result):
    """Recover small fittings only within an independently verified fixture."""
    b = fixture.box

    def add(center, r):
        if not .35 <= r <= .15*min(b.width, b.height):
            return
        angles = np.linspace(0, math.tau, 24, endpoint=False)
        ring = center + r*np.column_stack((np.cos(angles), np.sin(angles)))
        if ndi.map_coordinates(ink, ring[:, ::-1].T, order=0).mean() < .75:
            return
        if vectors.centers.query_ball_point(center, max(1., 1.35*r)):
            return
        if any(math.hypot(c.cx-center[0], c.cy-center[1]) < max(c.r, r)
               for c in result.recovered_circles):
            return
        result.recovered_circles.append(CirclePrimitive(*map(float, center), float(r),
                                                        semantic=fixture.kind))

    if fixture.kind == "sink" and not fixture.rectangular:
        side = _tap_side(b, ink)
        if side:
            hub = b.center + side*.33*b.height*b.v
            add(hub, .02*b.height)
            for sign in (-1, 1):
                add(hub + sign*.10*b.height*b.u, .04*b.height)

    if fixture.kind == "bathtub":
        # The drain lies just inside the wet end. Exclude the end rail
        # and isolate the inward projection even if it touches the taps.
        hole = fixture.holes[0]
        w, h = hole.width, hole.height
        patch, origin = _patch(ink, hole, margin=math.ceil(.15*w))
        points = np.argwhere(patch)[:, ::-1] + origin
        x, y = ((points-hole.center) @ np.column_stack((b.u, b.v))).T
        drain = points[(x > .23*w) & (x < .445*w) & (abs(y) < .24*h)]
        if len(drain) >= 4:
            size = np.ptp(drain, axis=0)+1
            if size.max() <= .32*h and size.max() <= 2.5*size.min():
                # A bank of controls spans the end deck beyond the drain.
                # Find its outer face from the occupied transverse band.
                y0 = (drain.mean(0)-hole.center) @ b.v
                deck = (x > .50*w) & (x < .59*w) & (abs(y-y0) < .16*h)
                mid = (hole.center-b.center) @ b.u
                cross = b.sample(ink, mid + np.linspace(.51, .57, 11)*w,
                                 y0 + np.linspace(-.12, .12, 11)[:, None]*h)
                if (deck.sum() > .027*h*h and np.ptp(x[deck]) > .08*h
                        and cross.mean(1).max() >= .7):
                    # Require an occupied deck. An isolated dot at an
                    # otherwise blank end can be text or loose debris.
                    add(drain.mean(0), .32*size.mean())
                    face = hole.center + np.percentile(x[deck], 90)*b.u + y0*b.v
                    add(face, .035*h)
                    for side in (-1, 1):
                        add(face - .06*h*b.u + side*.10*h*b.v, .024*h)

    if fixture.kind == "urinal":
        # A small fixing separates the two mounting slots. Measure it at
        # their facing edges rather than at the centre of the bowl.
        _, left, right = fixture.holes
        l, r = sorted((b.local(q.points) for q in (left, right)), key=lambda a: a[:, 0].mean())
        x0, x1 = l[:, 0].max(), r[:, 0].min()
        gap = x1 - x0 - 1
        # A broad web of solid porcelain does not identify a fixing.
        if .04*b.width < gap < min(.28*b.width, (left.width+right.width)/2 + .5):
            y = (l[:, 1].mean() + r[:, 1].mean())/2
            add(b.center + (x0+x1)/2*b.u + y*b.v, max(.04*b.width, .25*gap))


def _recover(fixture, ink, samples, result):
    box, kind = fixture.box, fixture.kind
    patch, origin = _patch(ink, box)
    yy, xx = np.indices(patch.shape)
    xy = np.stack((xx, yy), axis=-1) + origin
    inside = (np.abs(box.local(xy)) <= (box.width/2, box.height/2)).all(axis=-1)
    local = inside & patch
    regions = []
    for hole in fixture.holes:
        region = np.zeros_like(local)
        x, y = (hole.points - origin).T
        region[y, x] = True
        regions.append(ndi.binary_fill_holes(region))
    outer = _silhouette(local, origin, fixture.holes[0])
    if outer.any():
        local &= outer
    if not local.any():
        return
    short = min(box.width, box.height)
    tolerance = max(1.25, .067 * short)
    covered = np.zeros_like(local)
    if samples:
        distances = cKDTree(np.vstack(samples)).query(xy)[0]
        covered = distances <= tolerance
        if covered[local].mean() >= .70:
            return
    # A detached drain is an island inside the filled basin. A projecting tap
    # is part of the outer rim and must never create a synthetic circle.
    if kind == "sink":
        island = local & regions[0]
        points = xy[island]
        if 3 <= len(points) <= .07*box.width*box.height and not covered[island].any():
            center = points.mean(0)
            diameter = np.ptp(points, axis=0) + 1
            radius = math.sqrt(len(points)/math.pi) - .043*short
            if (radius > 0 and diameter.max() <= 1.6*diameter.min()
                    and np.linalg.norm(center-box.center) < .19*short
                    and len(points) >= .48*np.prod(diameter)):
                result.recovered_circles.append(CirclePrimitive(*map(float, center), radius, semantic=kind))
        # Do not polygonise thick elliptical bands that will instead
        # be modelled as smooth rims in the subsequent arc pass.
        if (not fixture.rectangular and _merged_rim(box, fixture.holes[0], ink)
                and 1.10 <= (box.width-2)/(box.height-2) <= 1.75
                and any(c.semantic == kind and math.hypot(c.cx-box.center[0], c.cy-box.center[1]) < short/2
                        for c in result.recovered_circles)):
            return
    if outer.any():
        regions.insert(0, outer)
    support = ndi.distance_transform_edt(~local)
    for region in regions:
        path = _contour(region, local, max(.48, .035*short))
        for a, b in pairwise(path):
            if np.linalg.norm(b-a) < .7:
                continue
            pts = sample_line_points(*a, *b, step=.5)
            x, y = np.rint(pts).astype(int).T
            if (support[y, x] <= 1).mean() < .9 or covered[y, x].mean() >= .80:
                continue
            result.recovered_lines.append(LinePrimitive(*map(float, a+origin), *map(float, b+origin),
                                                        semantic=kind))
            covered[y, x] = True


class _Vectors:
    """Spatial queries preserve original primitive indices throughout recovery."""

    def __init__(self, lines, arcs, circles, blocked):
        self.lines, self.arcs, self.circles = lines, arcs, circles
        self.blocked = set(blocked)
        self.ends = np.array([[(l.x1, l.y1), (l.x2, l.y2)] for l in lines], float).reshape(-1, 2, 2)
        self.lengths = np.linalg.norm(self.ends[:, 1] - self.ends[:, 0], axis=1)
        self.midpoints = cKDTree(self.ends.mean(axis=1))
        self.starts = cKDTree(np.array([(a.x1, a.y1) for a in arcs]).reshape(-1, 2))
        self.centers = cKDTree(np.array([(c.cx, c.cy) for c in circles]).reshape(-1, 2))

    def free(self, i, result):
        """All secondary claims must respect input labels and this pass's primary claims."""
        return (i not in self.blocked and i not in result.line_labels
                and self.lines[i].semantic not in _PRIMARY and not self.lines[i].is_dashed)

    def assign(self, f, result, enabled):
        box, kind = f.box, f.kind
        half = np.array([box.width, box.height])/2 + .6
        radius = np.linalg.norm(half)
        samples = []
        for i in self.midpoints.query_ball_point(box.center, radius):
            if (np.abs(box.local(self.ends[i])) > half).any():
                continue
            line = self.lines[i]
            samples.append(sample_line_points(line.x1, line.y1, line.x2, line.y2, step=.6))
            if enabled and i not in self.blocked and line.semantic in (None, kind, "wall", "concrete_beam"):
                result.line_labels.setdefault(i, kind)
            self.blocked.add(i)
        for i in self.starts.query_ball_point(box.center, radius):
            arc = self.arcs[i]
            pts = sample_arc_points(arc.x1, arc.y1, arc.rx, arc.large_arc, arc.sweep,
                                    arc.x2, arc.y2, step=.6)
            if (np.abs(box.local(pts)) <= half).all():
                samples.append(pts)
                if enabled and (arc.semantic not in _PRIMARY or arc.semantic == kind):
                    result.arc_labels.setdefault(i, kind)
        for i in self.centers.query_ball_point(box.center, radius):
            c = self.circles[i]
            if (np.abs(box.local(np.array([c.cx, c.cy]))) + c.r <= half).all():
                samples.append(sample_circle_points(c.cx, c.cy, c.r, step=.6))
                if enabled and (c.semantic not in _PRIMARY or c.semantic == kind):
                    result.circle_labels.setdefault(i, kind)
        return samples


def _counters_and_stalls(fixtures, vectors, result, ink):
    pans = [f.box for f in fixtures if f.kind == "squat_toilet"]
    for f in fixtures:
        b = f.box
        if f.kind == "sink":
            for i in vectors.midpoints.query_ball_point(b.center, 2.3*b.width):
                if not vectors.free(i, result) or not 1.85 <= vectors.lengths[i]/b.width <= 4.5:
                    continue
                x, y = b.local(vectors.ends[i]).T
                if (abs(y[1]-y[0]) > .14*vectors.lengths[i] or min(x) > -.44*b.width
                        or max(x) < .44*b.width or not .60 <= abs(y.mean())/b.height <= .86):
                    continue
                # A second dense band immediately outside is a wall pair.
                beyond = y.mean() + np.sign(y.mean()) * b.height * np.linspace(.13, .20, 5)
                band = b.sample(ink, np.linspace(-.45, .45, 23)*b.width, beyond[:, None])
                if band.mean(axis=1).max() > .65:
                    continue
                result.line_labels[i] = _OTHER
                # End returns must connect to the counter and span the basin depth.
                for j in vectors.midpoints.query_ball_point(b.center, 2.6*b.width):
                    if not vectors.free(j, result) or not .98 <= vectors.lengths[j]/b.height <= 1.85:
                        continue
                    a, d = b.local(vectors.ends[j]).T
                    if (abs(a[1]-a[0]) < .14*vectors.lengths[j] and d[0]*d[1] < 0
                            and np.min(np.hypot(a[:, None]-x, d[:, None]-y)) < .12*b.height):
                        side = a.mean() + np.sign(a.mean()) * b.width * np.linspace(.11, .35, 9)
                        band = b.sample(ink, side[:, None], np.linspace(-.46, .46, 23)*b.height)
                        if band.mean(axis=1).max() < .5:
                            result.line_labels[j] = _OTHER
    # The midpoint of an adjacent pair fixes the divider plane, including
    # when two thin partition edges have collapsed to a single vector.
    for k, b in enumerate(pans):
        for other in pans[k+1:]:
            dx, dy = b.local(other.center)
            pitch = abs(dy)
            if not (b.u @ other.u > .984 and abs(dx) < .28*b.width
                    and .82 <= b.height/other.height <= 1.22 and 2.65 <= pitch/(b.height/1.28) <= 3.85):
                continue
            center = (b.center + other.center)/2
            for i in vectors.midpoints.query_ball_point(center, .38*pitch):
                if not vectors.free(i, result) or not .9 <= vectors.lengths[i]/pitch <= 1.55:
                    continue
                along, offset = ((vectors.ends[i]-center) @ np.column_stack((b.u, b.v))).T
                if (abs(offset.mean()) <= .12*pitch and abs(offset[1]-offset[0]) <= .14*vectors.lengths[i]
                        and min(along) < -.25*pitch and max(along) > .25*pitch):
                    result.line_labels[i] = _OTHER


def _round_heads(vectors):
    for i, a in enumerate(vectors.arcs):
        if not a.large_arc or a.semantic in _PRIMARY:
            continue
        x, y, r, start, sweep = arc_endpoint_to_center(a.x1, a.y1, a.rx, a.large_arc,
                                                       a.sweep, a.x2, a.y2)
        if 270 <= abs(math.degrees(sweep)) <= 310:
            angle = start + sweep/2
            yield i, np.array([x, y]), r, np.array([math.cos(angle), math.sin(angle)])
    for i, c in enumerate(vectors.circles):
        if c.semantic not in _PRIMARY:
            yield i, np.array([c.cx, c.cy]), c.r, None


def _stem_profile(ink, base, direction, length):
    """Width of the contiguous ink crossing the rod, ignoring nearby strokes."""
    box = _Box(base, direction, length, length)
    t = np.linspace(-.30, 1.45, 36)
    cross = np.linspace(-.60, .60, 49)
    grid = box.sample(ink, t[:, None]*length, cross*length)
    left = np.cumprod(grid[:, 23::-1], axis=1).sum(1)
    right = np.cumprod(grid[:, 25:], axis=1).sum(1)
    widths = (left + right + 1)*grid[:, 24]/40
    if widths[t < .18].max() < .84 or widths[t >= 1.34].max() > .13:
        return
    rod = np.median(widths[(t >= .22) & (t <= .65)])
    head = widths[(t >= .73) & (t <= 1.22)].max()
    if not (.045 <= rod <= .24 and .23 <= head <= .54 and head >= 1.45*rod):
        return
    peak = (t >= .73) & (t <= 1.22) & (widths >= .85*head)
    center = base + t[peak].mean()*length*direction
    return center, (head - .65*rod)*length/2


def _rows(stems):
    """Return indices in rows of four or more regularly spaced, parallel rods."""
    if len(stems) < 4:
        return set()
    keep = set()
    tree = cKDTree([s[1] for s in stems])
    for k, (_, center, u, length, _) in enumerate(stems):
        row = []
        for j in tree.query_ball_point(center, 12*length):
            _, p, axis, size, _ = stems[j]
            if (axis @ u > .99 and abs(size/length-1) < .32
                    and abs((p-center) @ u) < .26*length):
                row.append(((p-center) @ _normal(u), j))
        row.sort()
        for i in range(len(row)-3):
            group = row[i:i+4]
            gaps = np.diff([d for d, _ in group])/length
            if gaps.min() >= 1.8 and gaps.max() <= 3.8 and gaps.max()/gaps.min() < 1.3:
                keep.update(j for _, j in group)
    return keep


def _showers(ink, vectors, result, scale, probe=False):
    # A surviving round primitive gives the center directly. The arc opening
    # must face the rod. A full circle has no preferred gap direction.
    endpoints = cKDTree(vectors.ends.reshape(-1, 2))
    probe_lines = set()
    probe_rounds = set()
    for index, center, r, facing in _round_heads(vectors):
        if scale and not .03 <= r/scale <= .14:
            continue
        for key in endpoints.query_ball_point(center, max(1., .55*r)):
            i, end = divmod(key, 2)
            length = vectors.lengths[i]
            if ((probe and index in probe_rounds) or i in probe_lines
                    or not vectors.free(i, result)
                    or length <= 0 or not .08 <= r/length <= .21):
                continue
            base = vectors.ends[i, 1-end]
            if facing is not None and (center-base) @ facing < .78*length:
                continue
            if probe:
                _append_fixture_region(result, (*np.minimum(base, center-r),
                                                *np.maximum(base, center+r), _OTHER))
                probe_lines.add(i)
                probe_rounds.add(index)
                break
            # A closed ring provides a centre but no directional evidence
            # for an open rose. Preserve the input ring and its label.
            if facing is not None:
                if index in result.arc_labels:
                    continue
                result.arc_labels[index] = _OTHER
            result.line_labels[i] = _OTHER
            _append_fixture_region(result, (*np.minimum(base, center-r),
                                            *np.maximum(base, center+r), _OTHER))
            break
    if ink is None:
        return
    # Tiny heads are commonly lost entirely in vectorization. For these
    # ambiguous silhouette-only matches require a regular bank of showers.
    stems = []
    for i, length in enumerate(vectors.lengths):
        if not vectors.free(i, result) or length < 8 or (scale and not .28 <= length/scale <= .86):
            continue
        for end in (0, 1):
            base = vectors.ends[i, end]
            u = (vectors.ends[i, 1-end] - base)/length
            profile = _stem_profile(ink, base, u, length)
            if profile:
                center, radius = profile
                stems.append((i, center, u, length, radius))
    for k in sorted(_rows(stems)):
        i, center, u, length, r = stems[k]
        if i in probe_lines or not vectors.free(i, result):
            continue
        if probe:
            lo = np.minimum(vectors.ends[i].min(0), center-r)
            hi = np.maximum(vectors.ends[i].max(0), center+r)
            _append_fixture_region(result, (*lo, *hi, _OTHER))
            probe_lines.add(i)
            continue
        result.line_labels[i] = _OTHER
        # A shower rose joins a rod at a gap. The silhouette alone cannot
        # establish a closed ring under the generic plumbing label.
        lo = np.minimum(vectors.ends[i].min(0), center-r)
        hi = np.maximum(vectors.ends[i].max(0), center+r)
        _append_fixture_region(result, (*lo, *hi, _OTHER))


class _CurveRecovery:
    """Verify full candidate arcs against ink and leave traced arcs intact."""

    def __init__(self, ink, arcs):
        self.ink = ink
        paths = [sample_arc_points(a.x1, a.y1, a.rx, a.large_arc, a.sweep,
                                   a.x2, a.y2, step=.65) for a in arcs]
        self.traced = cKDTree(np.vstack(paths) if paths else np.empty((0, 2)))
        self.arcs = []

    def bend(self, kind, center, radius, start, span):
        # Complex unit vectors use the drawing's positive-down Y direction.
        # Walk in the sweep-zero direction throughout.
        t = np.linspace(0, -span, max(9, math.ceil(radius*span)+1))
        normal = start*np.exp(1j*t)
        path = center + radius*normal
        samples = path + normal*np.array([-.85, 0., .85])[:, None]
        hits = ndi.map_coordinates(self.ink, (samples.imag, samples.real), order=0)
        if hits.any(0).mean() < .8:
            return
        xy = np.column_stack((path.real, path.imag))
        tolerance = max(1.1, .45*radius) if kind == "bathtub" else 1.1
        if (self.traced.query(xy)[0] < tolerance).mean() >= .75:
            return
        a, b = path[0], path[-1]
        self.arcs.append(ArcPrimitive(
            a.real, a.imag, radius, radius, int(span > math.pi), 0,
            b.real, b.imag, center.real, center.imag, semantic=kind,
        ))

    def oval(self, center, u, a, b, *, secondary=False):
        """Approximate a noncircular rim by osculating arcs through triplets.

        Bound the chord sagitta in pixels. A nearly circular contour is
        ambiguous with a single ring and must not be divided into pieces.
        """
        if not 1.10 <= a/b <= 1.75:
            return
        n = math.ceil(math.pi/(4*math.acos(1 - .27/a)))
        t = np.linspace(0, -math.tau, 8*n+1)
        points = center + u*(a*np.cos(t) + 1j*b*np.sin(t))
        if secondary:
            # A partially traced outside stroke makes a narrow double
            # lip ambiguous. Do not fill its gaps with another contour.
            xy = np.column_stack((points.real, points.imag))
            if self.traced.query(xy)[0].min() < 1.1:
                return
        for p, m, q in zip(points[::2], points[1::2], points[2::2]):
            chord = q-p
            z = (m-p)/chord
            offset = (abs(z)**2 - z.real)/(2*z.imag)
            c = p + chord*complex(.5, offset)
            r = abs(p-c)
            span = 2*math.asin(min(1., abs(chord)/(2*r)))
            self.bend("sink", c, r, (p-c)/r, span)

    def corners(self, kind, c, u, w, h, radius, ends=(-1, 1)):
        """Fillets tangent to each pair of adjacent straight edges."""
        for x in ends:
            for y in (-1, 1):
                center = c + u*complex(x*(w/2-radius), y*(h/2-radius))
                start = u*(x if x*y < 0 else 1j*y)
                self.bend(kind, center, radius, start, math.pi/2)


def _lip_inset(b, ink):
    """Estimate a rolled lip from excess ink width along split rim normals.

    Use only profiles where a white gap resolves the outer and inner
    strokes. The inner stroke gives the local pen width. A wide solid
    band by itself is insufficient evidence of a second outside edge.
    """
    t = np.linspace(0, math.tau, 128, endpoint=False)
    a, d = b.width/2 - 1, b.height/2 - 1
    x, y = np.cos(t), np.sin(t)
    nx, ny = x/a, y/d
    depth = np.arange(-.30*b.height, 3., .1)[:, None] / np.hypot(nx, ny)
    hits = b.sample(ink, a*x + depth*nx, d*y + depth*ny)
    excess = []
    for ray in hits.T:
        cuts = np.flatnonzero(np.diff(np.r_[False, ray, False]))
        if len(cuts) < 4 or cuts[-1] == len(ray):
            continue
        inner, gap, outer = .1*np.diff(cuts[-4:])
        if .6 <= inner <= 3.2 and gap >= .4 and outer <= 4:
            excess.append(outer-inner)
    if len(excess) < 6:
        return 0.
    offset = np.median(excess)
    return min(offset, .04*b.height) if offset > .45 else 0.


def _toilet_arcs(f, curves):
    """Join the rounded nose to two symmetric flanks with common tangents."""
    bowl, tank = f.holes
    u = complex(*f.box.u)
    # Estimate the centreline from the void plus half a pen on either side.
    length, depth = bowl.width + 2, bowl.height + 2
    width, height = tank.h_eq + 2, tank.w_eq + 2
    curves.corners(f.kind, complex(*tank.center), u, width, height, .15*width)
    # The existing detector also accepts an elliptical bowl beside a tank.
    # Only a tapered bowl has a distinct nose and a straight rear closure.
    x = (bowl.points - bowl.center) @ f.box.u
    if (x < -.27*bowl.width).sum() >= .87*(x > .27*bowl.width).sum():
        return
    nose_r = depth / 3
    flank_r = length
    nose = complex(*bowl.center) - (length/2 - nose_r)*u
    # A side arc is internally tangent to the nose. Its centre lies on
    # the intersection of two circles about the nose and the rear corner.
    rear = complex(length - nose_r, .43*depth)
    gap = flank_r - nose_r
    along = (abs(rear)**2 + gap**2 - flank_r**2) / (2*abs(rear))
    if not 0 < along < gap:
        return
    offset = rear/abs(rear) * complex(along, -math.sqrt(gap**2 - along**2))
    contact = -offset/gap
    end = (rear - offset)/flank_r
    turn = np.angle(contact/end)
    if not 0 < turn < math.pi/2 or contact.real >= 0:
        return
    curves.bend(f.kind, nose, nose_r, u*contact.conjugate(), 2*math.acos(-contact.real))
    curves.bend(f.kind, nose + u*offset, flank_r, u*contact, turn)
    curves.bend(f.kind, nose + u*offset.conjugate(), flank_r, u*end.conjugate(), turn)


def _deep_urinal_arcs(f, curves):
    """Fit a symmetric bowl with concave cheeks and a rounded tip."""
    b = f.box
    origin, u = complex(*b.center), complex(*b.u)
    width = b.width/1.28
    # Construct one cheek in local coordinates. A sixty-degree turn
    # has a radius equal to the chord between shoulder and taper.
    shoulder = width/2
    end = complex(width/8, .30*b.height)
    cheek = (shoulder+end)/2 - 1j*math.sqrt(.75)*(end-shoulder)
    radius = abs(end-shoulder)
    contact = (cheek-end)/radius

    def pair(center, r, start, stop):
        span = np.angle(start/stop)
        if 0 < span < math.pi:
            curves.bend(f.kind, origin + u*center, r, u*start, span)
            curves.bend(f.kind, origin - u*center.conjugate(), r, -u*stop.conjugate(), span)

    pair(cheek, radius, (shoulder-cheek)/radius, -contact)
    # Intersect the cheek's contact normal with the symmetry axis.
    nose_r = end.real/contact.real
    nose = end - nose_r*contact
    pair(nose, nose_r, 1j, contact)

    rear_r = .75*b.width
    rear = 1j*(rear_r - .11*b.height)
    # The inner taper is an offset of the outer curve. Reserve a small
    # return for the shoulder where it meets the concave rear lip.
    thickness = (.75*width - f.holes[0].width)/3
    lip_normal = np.exp(1j*(math.asin(.30*b.width/rear_r) - math.pi/2))
    if 1 < thickness < nose_r:
        inner = radius + thickness
        fillet = min(thickness/3, .02*b.width)
        # The rounding centre is inside the rear circle and outside
        # the cheek circle. Intersect their offset radii for tangency.
        delta = cheek - rear
        d = abs(delta)
        a, z = rear_r - fillet, inner + fillet
        x = (a*a - z*z + d*d)/(2*d)
        if abs(x) < a:
            junction = rear + delta/d*complex(x, -math.sqrt(a*a - x*x))
            lip_normal = (junction-rear)/a
            side_normal = (junction-cheek)/z
            pair(junction, fillet, -side_normal, lip_normal)
            pair(cheek, inner, side_normal, -contact)
            pair(nose, nose_r-thickness, 1j, contact)
    curves.bend(f.kind, origin + u*rear, rear_r, u*lip_normal, 2*np.angle(1j*lip_normal))


def _rim_arcs(f, curves):
    b = f.box
    u = complex(*b.u)
    q = f.holes[0]
    if f.kind == "sink":
        if f.rectangular:
            return
        center = complex(*b.center)
        curves.oval(center, u, (b.width-2)/2, (b.height-2)/2)
        # The inner rim follows the observed void. A projecting tap
        # displaces its centre independently of the outside silhouette.
        curves.oval(complex(*q.center), u, (q.width+2)/2, (q.height+2)/2)
        side = _tap_side(b, curves.ink)
        if side:
            if _merged_rim(b, q, curves.ink):
                inset = _lip_inset(b, curves.ink)
                if inset:
                    curves.oval(center, u, b.width/2-1-inset, b.height/2-1-inset,
                                secondary=True)
            # The exposed end of the spout is a single rounded bulb.
            # Locate its tip at the first ink on the central axis.
            axis = 1j*side*u
            t = np.linspace(-.10, .25, 36)*b.height
            ink = b.sample(curves.ink, np.linspace(-1, 1, 3), side*t[:, None])
            tips = np.flatnonzero(ink.mean(1) >= .5)
            if len(tips) and tips[0] > 0:
                r = .065*b.height
                c = center + (t[tips[0]]+r)*axis
                curves.bend("sink", c, r, axis*np.exp(-1j*math.pi/6), 5*math.pi/3)
    if f.kind == "urinal":
        # Shallow mounts leave straight, tapered cheeks. Their common
        # tangents subtend about a third-turn at the rounded nose.
        if max(slot.h_eq for slot in f.holes[1:]) < .5*q.height:
            c = complex(*b.center) + 1j*u*(.15*b.height)
            for r in (.17*b.width, .11*b.width):
                curves.bend(f.kind, c, r, u*np.exp(5j*math.pi/6), 2*math.pi/3)
            # Turn from vertical mounting edges to the two tapered sides.
            for side in (-1, 1):
                turn = math.pi/6
                start = np.exp(1j*turn) if side == 1 else -1
                shoulder = complex(*b.center) + u*complex(side*.26*b.width, -.15*b.height)
                curves.bend(f.kind, shoulder, .105*b.width, u*start, turn)
                # A much tighter return turns from the ledge into the
                # inner taper, tangent to the same side direction.
                lip = complex(*b.center) + u*complex(side*.25*b.width, -.10*b.height)
                normal = start if side == 1 else -1j
                curves.bend(f.kind, lip, .022*b.width, u*normal, math.pi/2+turn)
        else:
            _deep_urinal_arcs(f, curves)
    if f.kind == "toilet":
        _toilet_arcs(f, curves)
    if f.kind == "squat_toilet":
        # The transverse bar meets two large fillets around the rounded
        # trap. Both radii are bounded by the same measured cap depth.
        cap = f.holes[1]
        h = (cap.width + b.height)/2
        c = complex(*b.center)
        curves.corners(f.kind, c, u, .90*b.width, h, .39*h, (1,))
        # At the opposite end, the two parallel treads turn about
        # concentric corners. The inner radius is reduced by the kerb.
        curves.corners(f.kind, c, u, .90*b.width, h, .14*h, (-1,))
        inset = .10*h
        curves.corners(f.kind, c, u, .90*b.width-2*inset, h-2*inset, .14*h-inset, (-1,))
    if f.kind == "bathtub":
        # The nested rounded liner stops before the tap deck. Its width
        # and corner size are constrained by the two measured side rails.
        h = q.height
        # The rail can overrun a bend or stop short of it. Locate the
        # tangent point on each end by sliding the quarter arc along
        # the end wall, with a soft preference for the nominal junction.
        r = h/6
        for x in (-1, 1):
            for y in (-1, 1):
                start = u*(x if x*y < 0 else 1j*y)
                c = complex(*q.center) + u*complex(x*(q.width/2-r), y*(.45*h-r))
                shifts = np.linspace(-.8, .2, 11)*y*r
                arc = r*start*np.exp(-1j*np.linspace(0, math.pi/2, 17))
                probes = c + shifts[:, None]*1j*u + arc
                hits = ndi.map_coordinates(curves.ink, (probes.imag, probes.real), order=0)
                best = shifts[np.argmax(hits.mean(1) - .25*abs(shifts)/r)]
                curves.bend(f.kind, c + best*1j*u, r, start, math.pi/2)


def recover_fixture_arcs(lines, arcs, circles, ink, frameset, allowed_semantics):
    """Restore open contours in the final arc pass, after ownership is known."""
    allowed = _PRIMARY | {_OTHER}
    if allowed_semantics is not None:
        allowed &= set(allowed_semantics)
    claimed = {p.semantic for group in (lines, arcs, circles) for p in group} & allowed
    if not claimed:
        return []
    out = []
    scale = _door_scale(frameset, max(ink.shape))
    kinds = claimed & _PRIMARY
    if kinds:
        curves = _CurveRecovery(ink, arcs)
        owners = {kind: cKDTree(np.array([
            ((p.x1+p.x2)/2, (p.y1+p.y2)/2) for group in (lines, arcs)
            for p in group if p.semantic == kind
        ] + [(c.cx, c.cy) for c in circles if c.semantic == kind]).reshape(-1, 2))
                  for kind in kinds}
        for f in _discover(ink, _frame_axes(frameset), scale):
            if f.kind not in kinds:
                continue
            b = f.box
            tree = owners[f.kind]
            indices = tree.query_ball_point(b.center, .55*b.width)
            half = np.array([b.width, b.height])/2 + .6
            if indices and (np.abs(b.local(tree.data[indices])) <= half).all(axis=1).any():
                _rim_arcs(f, curves)
        out.extend(curves.arcs)
    if _OTHER in claimed:
        # Re-check the terminal bulb of each accepted stem. Leave complete
        # vector heads alone, including circles already owned by annotations.
        heads = [center for _, center, _, _ in _round_heads(_Vectors([], arcs, circles, ()))]
        stems = []
        for line in lines:
            if line.semantic != _OTHER:
                continue
            a = np.array([line.x1, line.y1])
            b = np.array([line.x2, line.y2])
            length = np.linalg.norm(b-a)
            if length < 8 or (scale and not .28 <= length/scale <= .86):
                continue
            for start, end in ((a, b), (b, a)):
                u = (end-start)/length
                profile = _stem_profile(ink, start, u, length)
                if not profile:
                    continue
                c, r = profile
                if any(np.linalg.norm(q-c) < r for q in heads):
                    break
                stems.append((line, c, u, length, r))
                break
        for k in sorted(_rows(stems)):
            _, c, u, _, r = stems[k]
            # Tangent shoulders of the bulb leave a gap around the stem.
            x, y = c - math.sqrt(.75)*r*u, .5*r*_normal(u)
            out.append(ArcPrimitive(*(x+y), r, r, 1, 0, *(x-y), *c, semantic=_OTHER))
    return out


def detect_plumbing_fixtures(lines, arcs, circles, texts, frameset, artifacts=None, *,
                             blocked_line_indices=None, allowed_semantics=None,
                             verified_door_count=0, structural_mode=False,
                             probe: bool | None = None) -> PlumbingResult:
    """Return claims on input indices and separate, already classified recovery geometry.

    OCR does not establish ownership. Geometry is measured in drawing pixels,
    even when the original ink fell entirely into the text layer. A true probe
    returns candidate regions and evidence without assigning primitive ownership.
    """
    result = PlumbingResult()
    allowed = _PRIMARY | {_OTHER}
    if allowed_semantics is not None:
        allowed = allowed.intersection(allowed_semantics)
    if structural_mode or not allowed:
        return result
    ink = None if artifacts is None else np.asarray(artifacts.ink_mask, dtype=bool)
    extent = max(getattr(frameset, "width", 0), getattr(frameset, "height", 0))
    if ink is not None:
        extent = max(extent, *ink.shape, getattr(artifacts, "width", 0), getattr(artifacts, "height", 0))
    else:
        extent = max(extent, max((max(l.x1, l.y1, l.x2, l.y2) for l in lines), default=0))
    if extent >= 2500 and verified_door_count < 3:
        return result
    scale = _door_scale(frameset, extent)
    vectors = _Vectors(lines, arcs, circles, () if blocked_line_indices is None else blocked_line_indices)
    fixtures = _discover(ink, _frame_axes(frameset), scale) if ink is not None else []
    for f in fixtures:
        if probe is True:
            if f.kind in allowed:
                _append_fixture_region(result, f.box.bounds(), f.kind)
            continue
        samples = vectors.assign(f, result, f.kind in allowed)
        if f.kind not in allowed:
            continue
        _append_fixture_region(result, f.box.bounds(), f.kind)
        _fixture_circles(f, ink, vectors, result)
        if f.kind in {"sink", "squat_toilet", "urinal"}:
            _recover(f, ink, samples, result)
    if probe is True:
        if _OTHER in allowed:
            _showers(ink, vectors, result, scale, probe=True)
        return result
    if _OTHER in allowed:
        _counters_and_stalls(fixtures, vectors, result, ink)
        _showers(ink, vectors, result, scale)
    return result
