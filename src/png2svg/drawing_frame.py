"""Local orthogonal frames and estimated pixel dimensions for CAD drawings.

Angles follow image coordinates (positive clockwise). No source primitive is
modified. World dimensions are estimates based on typical architectural sizes,
not calibrated measurements. Annotation sizes have their own pixel scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .contracts import ArcPrimitive, CirclePrimitive, ConnectedGlyph, LinePrimitive
from .geometry import svg_arc_midpoint


def _endpoints(lines: Sequence[LinePrimitive] | np.ndarray) -> np.ndarray:
    if isinstance(lines, np.ndarray):
        return np.asarray(lines, dtype=float).reshape(-1, 2, 2)
    return np.asarray([(l.x1, l.y1, l.x2, l.y2) for l in lines], dtype=float).reshape(
        -1, 2, 2
    )


def _wrap(angle):
    """Signed residual in degrees between orthogonal systems."""
    return (angle + 45.0) % 90.0 - 45.0


@dataclass(frozen=True, slots=True)
class DrawingFrame:
    """An orthonormal coordinate system about an image-space origin."""

    theta_rad: float = 0.0
    weight_fraction: float = 1.0
    origin: tuple[float, float] = (0.0, 0.0)
    _axes: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        theta = self.theta_rad % (math.pi / 2)
        if theta == math.pi / 2:  # A tiny negative angle can round up on modulo.
            theta = 0.0
        c, s = math.cos(theta), math.sin(theta)
        axes = np.array(((c, s), (-s, c)))
        axes.setflags(write=False)
        object.__setattr__(self, "theta_rad", theta)
        object.__setattr__(self, "_axes", axes)

    @property
    def theta_deg(self) -> float:
        """Canonical angle in [0, 90)."""
        return math.degrees(self.theta_rad)

    @property
    def unit_u(self) -> np.ndarray:
        return self._axes[0]

    @property
    def unit_v(self) -> np.ndarray:
        return self._axes[1]

    def project_points(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy, dtype=float).reshape(-1, 2) - self.origin) @ self._axes.T

    def unproject_points(self, uv: np.ndarray) -> np.ndarray:
        return np.asarray(uv, dtype=float).reshape(-1, 2) @ self._axes + self.origin

    def classify_line_axes(
        self, lines: Sequence[LinePrimitive] | np.ndarray, tol_deg: float = 3.5
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify undirected lines. Zero-length segments belong to neither axis."""
        if not 0 <= tol_deg < 45:
            raise ValueError("tol_deg must be in [0, 45)")
        xy = _endpoints(lines)
        u, v = np.abs((xy[:, 1] - xy[:, 0]) @ self._axes.T).T
        slope = math.tan(math.radians(tol_deg)) + 1e-14
        return (u > 0) & (v <= slope * u), (v > 0) & (u <= slope * v)


@dataclass(frozen=True, slots=True)
class DrawingScale:
    """Feature sizes and inclusive search ranges in pixels, confidence in [0, 1]."""

    px_per_m: float
    door_r_median: float
    door_r_range: tuple[float, float]
    wall_gap_median: float
    wall_gap_range: tuple[float, float]
    tread_pitch_median: float
    tread_pitch_range: tuple[float, float]
    col_size_range: tuple[float, float]
    scale_confidence: float
    bubble_r_median: float
    glyph_h_median: float


@dataclass(frozen=True, slots=True)
class FrameSet:
    """Active wings by decreasing support. Local tangents are separate hints."""

    frames: tuple[DrawingFrame, ...]
    scale: DrawingScale
    local_tangents: tuple[DrawingFrame, ...] = ()
    _support: tuple[np.ndarray, ...] = field(default=(), repr=False, compare=False)
    _canvas_factor: float = field(default=1.0, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.frames:
            object.__setattr__(self, "frames", (DrawingFrame(weight_fraction=0.0),))
            return
        order = sorted(
            range(len(self.frames)), key=lambda i: -self.frames[i].weight_fraction
        )
        object.__setattr__(self, "frames", tuple(self.frames[i] for i in order))
        if self._support:
            object.__setattr__(self, "_support", tuple(self._support[i] for i in order))

    @property
    def primary(self) -> DrawingFrame:
        return self.frames[0]

    @property
    def has_curved_wing(self) -> bool:
        return bool(self.local_tangents)

    def non_cardinal_angles_deg(self, min_weight: float = 0.05) -> tuple[float, ...]:
        """Return signed rotations in [-45, 45), including a rotated primary."""
        return tuple(
            _wrap(f.theta_deg)
            for f in self.frames
            if f.weight_fraction >= min_weight and abs(_wrap(f.theta_deg)) > 2
        )

    def best_frame_for_line(self, line: LinePrimitive) -> DrawingFrame:
        dx, dy = line.x2 - line.x1, line.y2 - line.y1
        if not (dx or dy):
            return self.best_frame_for_bbox(line.x1, line.y1, line.x2, line.y2)
        angle = math.degrees(math.atan2(dy, dx))
        return min(self.frames, key=lambda f: abs(_wrap(angle - f.theta_deg)))

    def best_frame_for_bbox(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> DrawingFrame:
        """Vote by length and distance to supporting segments in a padded box."""
        if len(self.frames) == 1 or not self._support:
            return self.primary
        center = np.array((x0 + x1, y0 + y1)) / 2
        radii = np.abs([x1 - x0, y1 - y0]) / 2 + 100 * self._canvas_factor
        scores = []
        for segments in self._support:
            # Nearest point on each segment in coordinates scaled to the box.
            a = (segments[:, 0] - center) / radii
            delta = segments[:, 1] - segments[:, 0]
            b = delta / radii
            t = np.clip(-(a * b).sum(axis=1) / (b * b).sum(axis=1), 0, 1)
            d2 = ((a + t[:, None] * b) ** 2).sum(axis=1)
            weights = np.minimum(np.hypot(*delta.T), 600 * self._canvas_factor)
            scores.append(np.sum(weights / (1 + d2) ** 2))
        return self.frames[int(np.argmax(scores))]


@dataclass(slots=True)
class _Peak:
    angle: float
    fraction: float
    indices: np.ndarray


def _peaks(angles: np.ndarray, weights: np.ndarray) -> list[_Peak]:
    """Circular KDE on quarter-degree bins, then refine on unbinned data."""
    bins = np.rint(4 * angles).astype(int) % 360
    hist = np.bincount(bins, weights, minlength=360)
    smooth = gaussian_filter1d(hist, 3.2, mode="wrap")
    maxima = (smooth > 0) & (smooth == maximum_filter1d(smooth, 9, mode="wrap"))
    candidates = []
    for seed in np.flatnonzero(maxima) / 4:
        for _ in range(2):
            delta = _wrap(angles - seed)
            near = np.abs(delta) <= 2
            seed += np.average(delta[near], weights=weights[near])
        ids = np.flatnonzero(np.abs(_wrap(angles - seed)) <= 2)
        fraction = float(weights[ids].sum() / weights.sum())
        angle = 0.0 if abs(_wrap(seed)) < 0.1 else float(seed % 90)
        candidates.append(_Peak(angle, fraction, ids))

    peaks: list[_Peak] = []
    for peak in sorted(candidates, key=lambda p: -p.fraction):
        if all(abs(_wrap(peak.angle - p.angle)) >= 5 for p in peaks):
            peaks.append(peak)
    return peaks


def _orthogonal_wing(
    peak: _Peak, xy: np.ndarray, lengths: np.ndarray, q: float
) -> bool:
    if peak.fraction < 0.025:
        return False
    ids = peak.indices
    frame = DrawingFrame(math.radians(peak.angle))
    u, v = frame.classify_line_axes(xy[ids])
    # Coherent, high-support wings can have disconnected or fragmented edges.
    if peak.fraction >= 0.05 and min(u.sum(), v.sum()) >= max(
        min(2, len(ids) // 2), 0.1 * len(ids)
    ):
        return True
    # Weak peaks need actual crossing lines, not just two sets of hatch marks.
    long = lengths[ids] >= 80 * q
    if long.sum() < 12 or min((u & long).sum(), (v & long).sum()) < 3:
        return False
    uv = frame.project_points(xy[ids]).reshape(-1, 2, 2)
    horizontal, vertical = uv[u & long], uv[v & long]
    xs = vertical[:, :, 0].mean(axis=1)
    y0, y1 = np.sort(vertical[:, :, 1], axis=1).T
    crossed = np.zeros(len(vertical), dtype=bool)
    count = 0
    pad = 6 * q
    for edge in horizontal:
        lo, hi = sorted(edge[:, 0])
        y = edge[:, 1].mean()
        hits = (xs >= lo - pad) & (xs <= hi + pad) & (y >= y0 - pad) & (y <= y1 + pad)
        crossed |= hits
        count += int(hits.any())
        if count >= 3 and crossed.sum() >= 3:
            return True
    return False


def _curved_peaks(
    peaks: list[_Peak], xy: np.ndarray, lengths: np.ndarray, q: float
) -> list[_Peak]:
    """Find spatially adjacent, gradually changing directions across the 45° seam."""
    groups = []
    for peak in peaks:
        ids = peak.indices[lengths[peak.indices] >= 80 * q]
        # Fragmentation can split a small tangent below 1%. Require a stronger
        # collective vote and nearby long segments across at least three peaks.
        if peak.fraction >= 0.0075 and len(ids) >= 3:
            groups.append((peak, cKDTree(xy[ids].mean(axis=1))))
    best: list[_Peak] = []
    best_support = 0.0
    for seed, _ in groups:
        window = [(p, tree) for p, tree in groups if (p.angle - seed.angle) % 90 <= 22]
        if len(window) < 3 or sum(p.fraction for p, _ in window) < 0.05:
            continue
        for _, tree in window:
            nearby = [
                p for p, other in window if tree.count_neighbors(other, 512 * q) >= 2
            ]
            support = sum(p.fraction for p in nearby)
            if len(nearby) >= 3 and support >= 0.05 and support > best_support:
                best, best_support = nearby, support
    return best


def _orientations(xy: np.ndarray, origin: tuple[float, float], q: float):
    delta = xy[:, 1] - xy[:, 0]
    lengths = np.hypot(*delta.T)
    eligible = lengths >= 24 * q
    if not eligible.any():
        return (DrawingFrame(0.0, 0.0, origin),), (), ()
    xy, lengths = xy[eligible], lengths[eligible]
    weights = np.minimum(lengths, 600 * q)
    angles = np.degrees(np.arctan2(*delta[eligible, ::-1].T))
    peaks = _peaks(angles, weights)
    active = [peaks[0]]
    for peak in peaks[1:]:
        if _orthogonal_wing(peak, xy, lengths, q):
            active.append(peak)
        if len(active) == 4:
            break

    # A weak orthogonal peak can itself be part of a curved wing.
    fixed = {p.angle for p in active if p is peaks[0] or p.fraction >= 0.05}
    curved = _curved_peaks([p for p in peaks if p.angle not in fixed], xy, lengths, q)
    local_angles = {p.angle for p in curved}
    active = [p for p in active if p.angle not in local_angles]
    frames = tuple(
        DrawingFrame(math.radians(p.angle), p.fraction, origin) for p in active
    )
    support = tuple(xy[p.indices] for p in active)
    tangents = []
    for p in curved:
        mids = xy[p.indices].mean(axis=1)
        nearby = cKDTree(mids).query_ball_point(mids, 180 * q, return_length=True)
        distance = np.linalg.norm(mids - mids[nearby.argmax()], axis=1)
        local = weights[p.indices] * np.exp(-0.5 * (distance / (180 * q)) ** 2)
        anchor = np.average(mids, weights=local, axis=0)
        phase = np.exp(4j * np.radians(angles[p.indices]))
        theta = float(np.angle(np.dot(local, phase))) / 4
        tangents.append(DrawingFrame(theta, p.fraction, tuple(anchor)))
    return frames, support, tuple(tangents)


def _mode(
    values: np.ndarray,
    bandwidth: float,
    relative: float,
    weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Densest absolute/relative tolerance window, preserving original indices."""
    order = values.argsort()
    x = values[order]
    width = np.maximum(bandwidth, relative * x)
    left = x.searchsorted(x - width)
    right = x.searchsorted(x + width, side="right")
    mass = right - left
    if weights is not None:
        cumulative = np.r_[0.0, np.cumsum(weights[order])]
        mass = cumulative[right] - cumulative[left]
    i = int(mass.argmax())
    ids = order[left[i] : right[i]]
    return float(np.median(values[ids])), ids


def _door_radius(
    arcs: Sequence[ArcPrimitive], xy: np.ndarray, q: float
) -> tuple[float, float]:
    """Measure independent quarter swings, preferring a corroborating door leaf."""
    if len(arcs) < 4:
        return 0.0, 0.0
    ends = xy.reshape(-1, 2)
    tree = cKDTree(ends)
    candidates = []
    for arc in arcs:
        r = float(arc.rx)
        if arc.large_arc or not 10 * q <= r <= 120 * q:
            continue
        chord = math.hypot(arc.x2 - arc.x1, arc.y2 - arc.y1)
        span = 2 * math.degrees(math.asin(min(1.0, chord / (2 * r))))
        if not 70 <= span <= 110:
            continue
        points = np.array([[arc.x1, arc.y1], [arc.x2, arc.y2]])
        hinge = np.array([arc.cx, arc.cy])
        tol = max(3 * q, 0.13 * r)
        if (
            not hinge.any()
            or np.max(np.abs(np.linalg.norm(points - hinge, axis=1) - r)) > tol
        ):
            geom = svg_arc_midpoint(
                arc.x1, arc.y1, r, arc.large_arc, arc.sweep, arc.x2, arc.y2
            )
            if geom is None:
                continue
            hinge = np.array(geom[2:])
        leaf = False
        for k in tree.query_ball_point(hinge, tol):
            other = ends[k ^ 1]
            if (
                0.72 * r <= math.dist(ends[k], other) <= 1.28 * r
                and np.linalg.norm(points - other, axis=1).min() <= tol
            ):
                leaf = True
                break
        # The chord midpoint is invariant under reversal of the same swing.
        candidates.append((leaf, r, span, hinge, points.mean(axis=0)))

    supported, isolated = [], []
    seen = []
    for leaf, r, span, hinge, mid in sorted(candidates, key=lambda c: not c[0]):
        eps = max(2 * q, 0.07 * r)
        if any(
            math.dist(hinge, h) <= eps and math.dist(mid, m) <= eps for h, m in seen
        ):
            continue
        seen.append((hinge, mid))
        if leaf:
            supported.append(r)
        elif abs(span - 90) <= 4:
            isolated.append(r)
    if len(supported) >= 4:
        radius = float(np.median(supported))
        spread = np.median(np.abs(np.asarray(supported) - radius)) / radius
        confidence = min(1.0, len(supported) / 12) * math.exp(-((spread / 0.30) ** 2))
        return radius, confidence
    # In a sparse drawing the straight leaves may be entirely missing. Only
    # trust a repeated, tight mode of near-right-angle arcs, at low confidence.
    if len(supported) + len(isolated) >= 4:
        radius, ids = _mode(np.asarray(supported + isolated), q, 0.08)
        if len(ids) >= max(4, 0.6 * (len(supported) + len(isolated))):
            return radius, 0.25
    return 0.0, 0.0


def _mutual_pairs(i: np.ndarray, j: np.ndarray, gap: np.ndarray, n: int) -> np.ndarray:
    """Nearest compatible neighbor on each side of a line."""
    left, right = np.full((2, n), np.inf)
    np.minimum.at(right, i, gap)
    np.minimum.at(left, j, gap)
    return (gap == right[i]) & (gap == left[j])


def _parallel_votes(
    edges: np.ndarray, cross: np.ndarray, q: float
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, bool]]]:
    """Work in (along, normal) coordinates for one axis family of a wing."""
    walls, stairs = [], []
    edges = edges[np.argsort(edges[:, :, 1].mean(axis=1))]
    n = len(edges)
    if n < 2:
        return walls, stairs
    center, normal = edges.mean(axis=1).T
    lo, hi = np.sort(edges[:, :, 0], axis=1).T
    length = hi - lo
    slope = (
        np.diff(edges[:, :, 1], axis=1)[:, 0] / np.diff(edges[:, :, 0], axis=1)[:, 0]
    )

    # Enumerate only the narrow band of plausible neighbors on the positive side.
    starts = normal.searchsorted(normal + 3 * q)
    counts = normal.searchsorted(normal + 48 * q, side="right") - starts
    i = np.repeat(np.arange(n), counts)
    j = np.arange(len(i)) + np.repeat(starts - counts.cumsum() + counts, counts)
    shorter = np.minimum(length[i], length[j])
    overlap = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
    ok = (overlap >= 0.8 * shorter) & (
        np.abs(slope[i] - slope[j]) <= math.tan(math.radians(1.5))
    )
    i, j, shorter, overlap = i[ok], j[ok], shorter[ok], overlap[ok]
    gap = normal[j] - normal[i]
    if not len(i):
        return walls, stairs

    # Opposite edges provide independent endpoint evidence for walls and stairs.
    caps = cKDTree(cross.reshape(-1, 2))
    closed = caps.query(edges, distance_upper_bound=3 * q)[0] < 3 * q
    stair = (
        (np.maximum(length[i], length[j]) <= 1.15 * shorter)
        & (np.abs(center[i] - center[j]) <= 0.10 * shorter)
        & (overlap >= 0.85 * shorter)
        & (shorter >= 2.5 * gap)
        & (shorter <= 12 * gap)
    )
    a, b, d = i[stair], j[stair], gap[stair]
    mutual = _mutual_pairs(a, b, d, n)
    successor = np.full(n, -1)
    successor[a[mutual]] = b[mutual]
    in_run = np.zeros(n, dtype=bool)
    for start in np.flatnonzero(successor >= 0):
        # Four consecutive, consistent gaps require five distinct treads.
        run = [start]
        for _ in range(4):
            nxt = successor[run[-1]]
            if nxt < 0:
                break
            run.append(nxt)
        if len(run) == 5:
            pitches = np.diff(normal[run])
            pitch = float(np.median(pitches))
            if np.max(np.abs(pitches - pitch)) <= max(1.6 * q, 0.12 * pitch):
                stairs.append((pitch, bool(closed[run].any())))
                in_run[run] = True

    valid = (shorter >= 36 * q) & ~in_run[i] & ~in_run[j]
    i, j, gap, overlap = i[valid], j[valid], gap[valid], overlap[valid]
    mutual = _mutual_pairs(i, j, gap, n)
    i, j, gap, overlap = i[mutual], j[mutual], gap[mutual], overlap[mutual]
    # Remove both sides of regular packs even if too short for a stair run.
    before, after = np.zeros((2, n))
    before[j], after[i] = gap, gap
    regular = (
        (before > 0)
        & (after > 0)
        & (np.abs(before - after) <= np.maximum(q, 0.12 * before))
    )
    for a, b, g, span in zip(i, j, gap, overlap):
        if regular[a] or regular[b]:
            continue
        weight = min(span, 200 * q) * (0.4 + 0.3 * (closed[a] | closed[b]).sum())
        walls.append((g, weight, center[a], normal[a]))
    return walls, stairs


def _line_scales(
    frames: tuple[DrawingFrame, ...], xy: np.ndarray, q: float
) -> tuple[float, float, float, float]:
    walls, stairs = [], []
    for frame in frames:
        uv = frame.project_points(xy).reshape(-1, 2, 2)
        u, v = frame.classify_line_axes(xy, tol_deg=2.0)
        for edges, cross in ((uv[u], uv[v]), (uv[v, :, ::-1], uv[u, :, ::-1])):
            long = np.abs(edges[:, 1, 0] - edges[:, 0, 0]) >= 30 * q
            pairs, runs = _parallel_votes(edges[long], cross, q)
            walls.extend(pairs)
            stairs.extend(runs)

    wall = wall_conf = tread = tread_conf = 0.0
    if len(walls) >= 3:
        gaps, weights, x, y = np.asarray(walls).T
        mode, ids = _mode(gaps, 0.8 * q, 0.06, weights)
        if len(ids) >= 3:
            wall = mode
            cells = np.column_stack((x[ids], y[ids])) // (512 * q)
            if len(ids) >= 8 and len(np.unique(cells, axis=0)) >= 3:
                wall_conf = 0.3
    if stairs:
        pitches, bounded = np.asarray(stairs).T
        tread, ids = _mode(pitches, 1.6 * q, 0.12)
        tread_conf = 0.75 if bounded[ids].any() else 0.35
    return wall, wall_conf, tread, tread_conf


def _sheet_sizes(
    xy: np.ndarray,
    circles: Sequence[CirclePrimitive],
    glyphs: Sequence[ConnectedGlyph] | None,
    ink: np.ndarray | None,
    q: float,
) -> tuple[float, float]:
    heights = []
    centers = []
    if glyphs is not None:
        for glyph in glyphs:
            x0, y0, x1, y1 = glyph.bbox
            short, long = sorted((x1 - x0, y1 - y0))
            if short >= 3 * q and 7 * q <= long <= 80 * q and long <= 3 * short:
                heights.append(long)
                centers.append(glyph.centroid)
    glyph_h = float(np.median(heights)) if heights else 16 * q
    if len(circles) < 4:
        return 20 * q, glyph_h
    radii, weights = [], []
    delta = xy[:, 1] - xy[:, 0]
    lengths = np.hypot(*delta.T)
    glyph_tree = cKDTree(np.asarray(centers).reshape(-1, 2))
    for circle in circles:
        x, y, r = circle.cx, circle.cy, circle.r
        if not 7 * q <= r <= 65 * q:
            continue
        center = (x, y)
        offset = xy[:, 0] - center
        dist = np.abs(offset[:, 0] * delta[:, 1] - offset[:, 1] * delta[:, 0])
        axial = (lengths >= 5 * r) & (dist <= lengths * max(2.5 * q, 0.12 * r))
        axis = np.any(np.linalg.norm(xy[axial] - center, axis=2) <= 12 * r)
        interior = glyph_tree.query(center)[0] <= 0.7 * r
        if not interior and ink is not None:
            half = r * 0.5
            patch = ink[
                max(0, int(y - half)) : int(y + half),
                max(0, int(x - half)) : int(x + half),
            ]
            interior = patch.size > 0 and 0.02 <= np.mean(patch != 0) <= 0.65
        radii.append(r)
        weights.append(1.0 + 2 * int(axis) + int(interior))
    if len(radii) >= 4:
        bubble, ids = _mode(np.asarray(radii), q, 0.05, np.asarray(weights))
        if len(ids) >= 4:
            return bubble, glyph_h
    return 20 * q, glyph_h


def _physical_scale(
    q: float, cues: Sequence[tuple[float, float, float]]
) -> tuple[float, float]:
    """Weighted median of (px/m, confidence, prior), discounting disagreement."""
    votes = sorted((value, conf * prior) for value, conf, prior in cues if conf >= 0.25)
    if not votes:
        return 40 * q, 0.0
    total = sum(weight for _, weight in votes)
    cumulative = 0.0
    for ppm, weight in votes:
        cumulative += weight
        if cumulative >= total / 2:
            break
    # Independent cues within a factor of 1.6 reinforce the chosen estimate.
    # Inconsistent evidence reduces confidence without pulling the median.
    agreement = [w for value, w in votes if max(value, ppm) <= 1.6 * min(value, ppm)]
    confidence = (1 - math.prod(1 - w for w in agreement)) * (sum(agreement) / total)
    return float(np.clip(ppm, 14 * q, 140 * q)), confidence


def _estimate_scale(
    frames: tuple[DrawingFrame, ...],
    xy: np.ndarray,
    dashed: np.ndarray,
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    ink: np.ndarray | None,
    glyphs: Sequence[ConnectedGlyph] | None,
    q: float,
) -> DrawingScale:
    door, door_conf = _door_radius(arcs, xy, q)
    wall, wall_conf, tread, tread_conf = _line_scales(frames, xy[~dashed], q)
    bubble, glyph = _sheet_sizes(xy, circles, glyphs, ink, q)

    # Canonical priors at 40 px/m are 36 px per leaf, 14 per tread and 9 per
    # wall. Favor independent door measurements over ambiguous parallel packs.
    ppm, confidence = _physical_scale(
        q,
        [
            (door / 0.9, door_conf, 1.0),
            (tread / 0.35, tread_conf, 0.9),
            (wall / 0.225, wall_conf, 0.35),
        ],
    )
    door = door or 0.9 * ppm
    tread = tread or 0.35 * ppm
    wall = wall or 0.225 * ppm
    return DrawingScale(
        px_per_m=ppm,
        door_r_median=door,
        door_r_range=(0.55 * door, 1.6 * door),
        wall_gap_median=wall,
        wall_gap_range=(min(0.5 * wall, 0.10 * ppm), max(1.8 * wall, 0.4 * ppm)),
        tread_pitch_median=tread,
        tread_pitch_range=(min(0.7 * tread, 0.22 * ppm), max(1.35 * tread, 0.45 * ppm)),
        col_size_range=(0.25 * ppm, 1.5 * ppm),
        scale_confidence=confidence,
        bubble_r_median=bubble,
        glyph_h_median=glyph,
    )


def estimate_drawing_frames(
    lines: Sequence[LinePrimitive] | np.ndarray,
    arcs: Sequence[ArcPrimitive] = (),
    circles: Sequence[CirclePrimitive] = (),
    width: int = 4120,
    height: int = 2913,
    ink_mask: np.ndarray | None = None,
    glyph_components: Sequence[ConnectedGlyph] | None = None,
) -> FrameSet:
    """Estimate up to four wings and scale from image-space geometry.

    Active frames share the canvas center. The weight of each is its fraction
    of eligible, capped line length, so unexplained directions keep their mass.
    With no usable features the result is a zero-support cardinal frame and
    canvas-relative priors with zero physical scale confidence.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Canvas dimensions must be positive")
    q = max(width, height) / 4120
    xy = _endpoints(lines)
    if not np.isfinite(xy).all():
        raise ValueError("Line endpoints must be finite")
    if isinstance(lines, np.ndarray):
        dashed = np.zeros(len(xy), dtype=bool)
    else:
        dashed = np.array([line.is_dashed for line in lines], dtype=bool)
    frames, support, tangents = _orientations(xy, (width / 2, height / 2), q)
    scale = _estimate_scale(
        frames, xy, dashed, arcs, circles, ink_mask, glyph_components, q
    )
    return FrameSet(frames, scale, tangents, support, q)
