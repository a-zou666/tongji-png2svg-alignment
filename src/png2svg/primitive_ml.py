"""Drawing-local primitive features and NumPy-only ExtraTrees inference.

Rows are lines, arcs, then circles, all in input order. The only semantic inputs
are frozen rule labels. A model prefix (full or fold_<id>) owns *all* its data,
including the class vocabulary, training drawing support and probability floors.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import (
    GENERAL_ANNOTATION_CLASS,
    TARGET_SEMANTIC_CLASSES,
    TARGET_SEMANTIC_SET,
)

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "primitive_oof_model.npz"
_RULES = (*TARGET_SEMANTIC_CLASSES, GENERAL_ANNOTATION_CLASS)
_TEXT_PATTERNS = {
    "beam": r"^(?:W?KL|KZL|JZL|WL|LL|L|GL|GG|钢?梁)",
    "rebar": r"[ΦφØøϕФ⌀@]|\d+\s*[ABCE]\s*\d{1,2}\b",
    "foundation": r"^(?:JC|DJ|CT|TJ|FD|独立基础|条形基础|基础)",
    "column": r"^(?:KZ|GZ|ZZ|Z|柱)",
    "axis": r"^(?:[A-Z]|[1-9]\d?|[1-9]\d?/[A-Z]|[A-Z]/[1-9]\d?)$",
}
_EPS = 1e-8
_PARALLEL = np.cos(np.deg2rad(7.5))
_PERP = np.sin(np.deg2rad(7.5))


def _labels(primitives, override):
    if override is None:
        return [p.semantic for p in primitives]
    if isinstance(override, Mapping):
        return [override.get(i) for i in range(len(primitives))]
    if len(override) != len(primitives):
        raise ValueError("Rule label count does not match primitive count")
    return list(override)


def _frame(frameset, mid, delta, size, n_lines):
    """Use DrawingScale and the primary axis, or estimate them from geometry."""
    primary = getattr(frameset, "primary", frameset)
    scale = getattr(frameset, "scale", getattr(primary, "scale", None))
    # DrawingScale's canonical distances are defined at 40 px per metre.
    physical = scale.px_per_m / 40 if hasattr(scale, "px_per_m") else scale
    # The contact graph operates at drawing resolution. In enlarged details
    # one metre may span hundreds of pixels, while stroke gaps remain tiny.
    lengths = size[size > 0]
    radius = np.linalg.norm(mid - mid.mean(axis=0), axis=1) if len(mid) else []
    factor = max(np.quantile(radius, .95) / 2048 if len(radius) else 0,
                 np.median(lengths) / 64 if len(lengths) else 0)
    if factor == 0:  # no spatial extent or nonzero-length primitive
        factor = 1.0
    if physical is None:
        physical = factor
    if not np.isfinite(physical) or physical <= 0 or not np.isfinite(factor):
        raise ValueError("Drawing scale must be finite and positive")

    if hasattr(primary, "unit_u") and getattr(primary, "weight_fraction", 1) > 0:
        angle = np.arctan2(primary.unit_u[1], primary.unit_u[0])
    else:
        # A fourth angular moment is invariant to reversing a line or
        # interchanging the two axes. Suppress ambiguous orientations.
        dx, dy = delta[:n_lines].T
        w = np.minimum(size[:n_lines] / factor, 64)
        z = w @ np.exp(4j * np.arctan2(dy, dx))
        if abs(z) <= _EPS * w.sum():
            return factor, physical, None
        angle = np.angle(z) / 4
    return factor, physical, angle


def _pairs(query, points, radius):
    """Sparse radius join. Search three contiguous cell ranges per query."""
    if not len(query) or not len(points):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0)
    cell = radius + _EPS
    q = np.floor(query / cell).astype(np.int64)
    p = np.floor(points / cell).astype(np.int64)
    stride = max(p[:, 0].max(), q[:, 0].max()) - min(p[:, 0].min(), q[:, 0].min()) + 4
    keys = p[:, 1] * stride + p[:, 0]
    order = keys.argsort()
    keys = keys[order]
    center = (q[:, 1] * stride + q[:, 0])[:, None] + np.array([-stride, 0, stride])
    start = keys.searchsorted(center.ravel() - 1)
    counts = keys.searchsorted(center.ravel() + 2) - start
    runs = np.repeat(np.arange(len(start)), counts)
    i = runs // 3
    j = order[np.arange(len(runs)) + (start - counts.cumsum() + counts)[runs]]
    dx = query[i, 0] - points[j, 0]
    dy = query[i, 1] - points[j, 1]
    d2 = dx * dx + dy * dy
    keep = d2 <= cell * cell
    return i[keep], j[keep], np.sqrt(d2[keep])


def _nearest(query, targets, target_ids=None):
    """Exact distances to sparse landmarks with bounded scratch space."""
    distances = np.full(len(query), np.inf)
    for start in range(0, len(targets), 128):
        x, y = targets[start:start + 128].T
        dx = query[:, 0, None] - x
        dy = query[:, 1, None] - y
        d2 = dx * dx + dy * dy
        if target_ids is not None:
            d2[target_ids[start:start + len(x)], np.arange(len(x))] = np.inf
        distances = np.minimum(distances, d2.min(axis=1))
    return np.sqrt(distances)


def _endpoint_features(features, ends, direction, n):
    # Two endpoints per open primitive. Ignore both endpoints of self.
    points = ends.reshape(-1, 2)
    i, j, dist = _pairs(points, points, 12)
    other = i // 2 != j // 2
    i, j, dist = i[other], j[other], dist[other]
    cos = np.abs((direction[i // 2] * direction[j // 2]).sum(axis=1))
    contact = dist <= 2 + _EPS
    gap = np.full(len(points), 12.)
    np.minimum.at(gap, i, dist)
    for name, values in (
        ("gap", gap),
        ("degree", np.bincount(i[contact], minlength=len(points))),
        ("parallel", np.bincount(i[cos >= _PARALLEL - _EPS], minlength=len(points))),
        ("corner", np.bincount(i[contact & (cos <= _PERP + _EPS)], minlength=len(points))),
    ):
        lo, hi = np.sort(values.reshape(-1, 2), axis=1).T
        for side, val in (("min", lo), ("max", hi)):
            features[f"end_{name}_{side}"] = np.pad(np.log1p(val), (0, n - len(val)))


def _neighborhood(features, mid, direction, length, width, labels):
    n = len(mid)
    i, j, d = _pairs(mid, mid, 64)
    other = i != j
    i, j, d = i[other], j[other], d[other]
    ux, uy = direction[i].T
    vx, vy = direction[j].T
    dx, dy = (mid[j] - mid[i]).T
    dot = np.abs(ux * vx + uy * vy)
    parallel = (dot >= _PARALLEL - _EPS) & features["line"][i] & features["line"][j]
    perpendicular = (dot <= _PERP + _EPS) & features["line"][i] & features["line"][j]
    normal = np.abs(dx * uy - dy * ux)
    offset = dx * ux + dy * uy
    along = np.abs(offset)
    projected = length[j] * dot
    shorter = np.minimum(projected, length[i])
    overlap = np.clip(((length[i] + projected) * .5 - along) / np.maximum(shorter, _EPS), 0, 1)
    partner = parallel & (overlap > _EPS) & (normal > _EPS)
    separation = np.full(n, 64.)
    best = np.zeros(n)
    np.minimum.at(separation, i[partner], normal[partner])
    np.maximum.at(best, i[partner], overlap[partner])
    features["parallel_distance"] = np.log1p(separation)
    features["parallel_overlap"] = best
    features["parallel_partners"] = np.log1p(np.bincount(i[partner], minlength=n))
    similar = np.maximum(length[i], length[j]) <= 1.5 * np.minimum(length[i], length[j]) + _EPS
    # Broken axes have repeated collinear fragments on both sides. A wall
    # pair or a bank of treads instead repeats in the normal direction.
    collinear = parallel & (normal <= 1.5 + _EPS)
    for name, selected, signed in (
        ("continuation", collinear & (overlap <= .1 + _EPS), offset),
        ("rail", partner & (overlap >= .8 - _EPS), dx * uy - dy * ux),
    ):
        negative = np.bincount(i[selected & (signed < -_EPS)], minlength=n)
        positive = np.bincount(i[selected & (signed > _EPS)], minlength=n)
        features[name + "_both"] = np.log1p(np.minimum(negative, positive))
        features[name + "_one"] = np.log1p(np.maximum(negative, positive))
        features[name + "_similar"] = np.log1p(np.bincount(i[selected & similar], minlength=n))
    log_length = np.log1p(length)
    assigned = np.array([label is not None for label in labels], dtype=bool)
    for radius in (16, 64):
        near = d <= radius + _EPS
        src, dst = i[near], j[near]
        count = np.bincount(src, minlength=n)
        denom = np.maximum(1, count)
        closest = np.full(n, float(radius))
        np.minimum.at(closest, src, d[near])
        prefix = f"local_{radius}_"
        features[prefix + "count"] = np.log1p(count)
        features[prefix + "gap"] = np.log1p(closest)
        for name, value in (
            ("line", features["line"][dst]),
            ("arc", features["arc"][dst]),
            ("circle", features["circle"][dst]),
            ("dashed", features["dashed"][dst]),
            ("parallel", parallel[near]),
            ("perpendicular", perpendicular[near]),
            ("collinear", collinear[near]),
            ("similar", similar[near]),
            ("distance", d[near] / radius),
            ("length", log_length[dst]),
            ("width", width[dst]),
            ("assigned", assigned[dst]),
        ):
            features[prefix + name] = np.bincount(src, weights=value, minlength=n) / denom
        second = np.bincount(src, weights=log_length[dst] ** 2, minlength=n) / denom
        features[prefix + "length_std"] = np.sqrt(np.maximum(second - features[prefix + "length"] ** 2, 0))

    # One joint histogram, excluding self, over the fixed rule vocabulary.
    codes = {name: k for k, name in enumerate(_RULES)}
    ids = np.array([codes.get(name, len(codes)) for name in labels], dtype=np.intp)
    bins = len(codes) + 1
    counts = np.bincount(i * bins + ids[j], minlength=n * bins).reshape(n, bins)
    for name, k in codes.items():
        features["near_" + name] = np.log1p(counts[:, k])


def _landmarks(features, mid, radius, span, labels, texts, origin, scale):
    # Only generic OCR categories enter the graph. Transform anchors about
    # explicit SVG rotation pivots before measuring distances.
    anchors = np.array([(t.x, t.y) for t in texts], dtype=float).reshape(-1, 2)
    for k, t in enumerate(texts):
        if t.rotate_cx is not None and t.rotate_cy is not None and t.rotate_deg:
            a = np.deg2rad(t.rotate_deg)
            x, y = t.x - t.rotate_cx, t.y - t.rotate_cy
            anchors[k] = (t.rotate_cx + x * np.cos(a) - y * np.sin(a),
                          t.rotate_cy + x * np.sin(a) + y * np.cos(a))
    if not np.isfinite(anchors).all():
        raise ValueError("Non-finite OCR text anchor coordinates")
    anchors = (anchors - origin) / scale
    src, _, d = _pairs(mid, anchors, 64)
    for r in (16, 64):
        features[f"text_count_{r}"] = np.log1p(np.bincount(src[d <= r + _EPS], minlength=len(mid)))
    for name, pattern in _TEXT_PATTERNS.items():
        match = re.compile(pattern, re.IGNORECASE).search
        selected = np.array([bool(match(t.content.strip())) for t in texts], dtype=bool)
        distance = _nearest(mid, anchors[selected])
        features[f"distance_{name}_text"] = np.log1p(np.minimum(distance, 4096))
        if name == "axis":
            axis_text = distance

    door = features["arc"] & (np.isin(labels, ["single_leaf_door", "double_leaf_door",
                                               "unequal_leaf_double_door", "other_door"])
                               | ((np.abs(span - np.pi / 2) <= .35 + _EPS) & (radius >= 6 - _EPS)))
    bubble = features["circle"] & ((labels == "grid") | (axis_text <= radius + 4 + _EPS))
    for name, mask in (("arc", features["arc"]), ("circle", features["circle"]),
                       ("door_arc", door), ("axis_bubble", bubble)):
        idx = np.flatnonzero(mask)
        distance = _nearest(mid, mid[idx], idx)
        features[f"distance_{name}"] = np.log1p(np.minimum(distance, 4096))


def _robust_drawing_frame(ends, radius, angle):
    """Return a candidate-geometry-only, rotation-aware robust drawing frame.

    The frame deliberately never sees reference geometry or semantic labels. A
    few very distant candidate fragments should not determine every ratio, so
    the central 96 percent of the candidate extent is used when it is
    non-degenerate. The full extent remains a floor for tiny drawings and
    supplies a deterministic local scale.
    """
    raw_points = np.asarray(ends, dtype=float).reshape(-1, 2)
    raw_centers = np.asarray(ends, dtype=float).mean(axis=1)
    if angle is not None:
        c, s = np.cos(angle), np.sin(angle)
        points = np.column_stack((raw_points[:, 0] * c + raw_points[:, 1] * s,
                                  -raw_points[:, 0] * s + raw_points[:, 1] * c))
        centers = np.column_stack((raw_centers[:, 0] * c + raw_centers[:, 1] * s,
                                   -raw_centers[:, 0] * s + raw_centers[:, 1] * c))
    else:
        points, centers = raw_points, raw_centers
    if len(radius):
        radius = np.maximum(np.asarray(radius, dtype=float), 0)
        points = np.vstack((points, centers + np.column_stack((radius, np.zeros(len(radius)))),
                            centers - np.column_stack((radius, np.zeros(len(radius)))),
                            centers + np.column_stack((np.zeros(len(radius)), radius)),
                            centers - np.column_stack((np.zeros(len(radius)), radius))))
    if not len(points):
        return np.zeros(2), np.ones(2), np.ones(2), np.ones(2)
    local = points
    finite = np.isfinite(local).all(axis=1)
    local = local[finite]
    if not len(local):
        return np.zeros(2), np.ones(2), np.ones(2), np.ones(2)
    full_lo, full_hi = local.min(axis=0), local.max(axis=0)
    robust_lo, robust_hi = np.quantile(local, (.02, .98), axis=0)
    full_span = np.maximum(full_hi - full_lo, 0.)
    robust_span = np.maximum(robust_hi - robust_lo, 0.)
    # Keep enough of the true candidate extent to avoid collapsing a drawing
    # made from only one or two primitives, while still resisting outliers.
    span = np.maximum(robust_span, full_span * .25)
    positive = full_span[full_span > _EPS]
    fallback = float(np.median(positive)) if len(positive) else 1.
    span = np.maximum(span, fallback * 1e-3)
    center = (robust_lo + robust_hi) * .5
    return center, span, full_span, local


def extract_primitive_features(lines, arcs, circles, texts, frameset,
                               rule_line_labels=None, rule_arc_labels=None,
                               rule_circle_labels=None) -> tuple[np.ndarray, dict]:
    """Return a float32 matrix and ordered column names / primitive row slices.

    Pass None for frameset to estimate scale and orthogonal axes locally.
    Rule overrides can be index mappings or sequences, one per primitive kind.
    """
    primitives = [*lines, *arcs, *circles]
    n, nl, ne = len(primitives), len(lines), len(lines) + len(arcs)
    labels = np.array(_labels(lines, rule_line_labels) + _labels(arcs, rule_arc_labels)
                      + _labels(circles, rule_circle_labels), dtype=object)
    ends = np.array([(p.x1, p.y1, p.x2, p.y2) for p in primitives[:ne]]
                    + [(p.cx, p.cy, p.cx, p.cy) for p in circles], dtype=float).reshape(n, 2, 2)
    mid = ends.mean(axis=1)
    delta = ends[:, 1] - ends[:, 0]
    chord = np.linalg.norm(delta, axis=1)
    radius = np.array([0.] * nl + [p.rx for p in arcs] + [p.r for p in circles], dtype=float)
    radius = np.maximum(radius, np.where(np.arange(n) >= nl, chord / 2, 0))
    raw_chord, raw_radius = chord.copy(), radius.copy()
    scale, physical, angle = _frame(frameset, mid, delta, np.maximum(chord, radius), nl)
    extent_angle = angle
    if frameset is None and n >= 2:
        centered = mid - mid.mean(axis=0)
        covariance = centered.T @ centered / n
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[-1] > eigenvalues[0] * (1 + 1e-6):
            principal = eigenvectors[:, -1]
            # A third-moment sign removes the PCA vector's arbitrary reversal
            # while remaining invariant under rigid motion.
            if np.mean((centered @ principal) ** 3) < 0:
                principal = -principal
            extent_angle = float(np.arctan2(principal[1], principal[0]))
    extent_center, extent_span, full_span, extent_local = _robust_drawing_frame(
        ends, radius, extent_angle
    )
    origin = mid.mean(axis=0) if n else np.zeros(2)
    mid = (mid - origin) / scale
    chord /= scale
    radius /= scale
    direction = delta / scale / np.maximum(chord[:, None], _EPS)
    valid = chord > _EPS
    direction[~valid] = 0
    line, circle = np.arange(n) < nl, np.arange(n) >= ne
    arc = ~(line | circle)
    large = np.zeros(n, dtype=bool)
    large[nl:ne] = [p.large_arc for p in arcs]
    half = chord[arc] / np.maximum(2 * radius[arc], _EPS)
    span = np.zeros(n)
    span[arc] = 2 * np.arcsin(np.where(half >= 1 - 1e-12, 1., half))
    span[large] = 2 * np.pi - span[large]
    span[circle] = 2 * np.pi
    length = np.where(line, chord, radius * span)
    theta = np.arctan2(delta[:, 1], delta[:, 0]) - (angle or 0.)
    oriented = valid & (angle is not None)
    u, v = np.abs(np.cos(theta)) * oriented, np.abs(np.sin(theta)) * oriented
    widths = np.array([p.ink_width if p.ink_width is not None else p.stroke_width
                       for p in primitives], dtype=float)
    positive = widths[widths > 0]
    width = np.maximum(widths, 0) / (np.median(positive) if len(positive) else 1.)
    # These ratios are based on the candidate drawing itself. They remain
    # stable when an SVG is uniformly resized, including when no DrawingScale
    # is available. ``extent_local`` is in the same raw coordinate frame as
    # ``ends`` and is intentionally independent of rule labels.
    local_mid = np.column_stack((
        (mid * scale + origin)[:, 0] * np.cos(extent_angle or 0)
        + (mid * scale + origin)[:, 1] * np.sin(extent_angle or 0),
        -(mid * scale + origin)[:, 0] * np.sin(extent_angle or 0)
        + (mid * scale + origin)[:, 1] * np.cos(extent_angle or 0),
    )) if n else np.empty((0, 2))
    normalized_mid = (local_mid - extent_center) / np.maximum(extent_span, _EPS)
    drawing_extent = max(float(np.max(extent_span)), _EPS)
    primitive_size = np.maximum(raw_chord, raw_radius)
    positive_size = primitive_size[primitive_size > _EPS]
    local_scale = float(np.median(positive_size)) if len(positive_size) else drawing_extent
    local_scale = max(local_scale, drawing_extent * 1e-3, _EPS)
    raw_length = np.where(line, raw_chord, raw_radius * span)
    component_count = max(n, 1)
    normalized_area = max(float(np.prod(extent_span / drawing_extent)), _EPS)
    component_density = component_count / normalized_area
    features = {
        "line": line, "arc": arc, "circle": circle,
        "drawing_mid_x": normalized_mid[:, 0],
        "drawing_mid_y": normalized_mid[:, 1],
        "drawing_extent_x_ratio": np.full(n, extent_span[0] / drawing_extent),
        "drawing_extent_y_ratio": np.full(n, extent_span[1] / drawing_extent),
        "drawing_extent_log": np.full(n, np.log1p(drawing_extent / local_scale)),
        "length_extent_ratio": raw_length / drawing_extent,
        "length_local_ratio": raw_length / local_scale,
        "radius_extent_ratio": raw_radius / drawing_extent,
        "radius_local_ratio": raw_radius / local_scale,
        "stroke_extent_ratio": np.maximum(widths, 0) / drawing_extent,
        "stroke_local_ratio": np.maximum(widths, 0) / local_scale,
        "component_density": np.full(n, np.log1p(component_density)),
        "line_fraction": np.full(n, float(line.mean()) if n else 0.),
        "arc_fraction": np.full(n, float(arc.mean()) if n else 0.),
        "circle_fraction": np.full(n, float(circle.mean()) if n else 0.),
        "relative_length": np.log1p(length * scale / physical),
        "relative_radius": np.log1p(radius * scale / physical),
        "length": np.log1p(length), "chord": np.log1p(chord), "radius": np.log1p(radius),
        "sagitta": np.log1p(radius * (1 - np.cos(span / 2))),
        "chord_ratio": chord / np.maximum(length, _EPS), "turns": span / (2 * np.pi),
        "large_arc": large, "ink_width_ratio": width,
        "dashed": np.array([p.is_dashed for p in lines] + [False] * (n - nl), dtype=bool),
        "oriented": oriented, "cos4": np.cos(4 * theta) * oriented,
        "sin4": np.sin(4 * theta) * oriented, "axis_alignment": np.maximum(u, v),
        "major_projection": np.log1p(chord * np.maximum(u, v)),
        "minor_projection": np.log1p(chord * np.minimum(u, v)),
    }
    _endpoint_features(features, (ends[:ne] - origin) / scale, direction, n)
    _neighborhood(features, mid, direction, length, width, labels)
    _landmarks(features, mid, radius, span, labels, texts, origin, scale)
    # Scale-free local density and gap cues. The joins use the robust drawing
    # extent, so a 0.5x or 2x copy visits the same normalized neighborhoods.
    extent_points = local_mid
    for fraction in (.05, .20):
        radius_limit = drawing_extent * fraction
        src, dst, distances = _pairs(extent_points, extent_points, radius_limit)
        other = src != dst
        src, distances = src[other], distances[other]
        count = np.bincount(src, minlength=n)
        closest = np.full(n, radius_limit)
        if len(src):
            np.minimum.at(closest, src, distances)
        key = str(int(fraction * 100))
        features[f"extent_local_{key}_count"] = np.log1p(count)
        features[f"extent_local_{key}_gap"] = closest / drawing_extent
        features[f"extent_local_{key}_density"] = count / max(n * fraction * fraction, 1.)
    matrix = np.column_stack(tuple(features.values())).astype(np.float32)
    matrix[np.abs(matrix) < 1e-7] = 0  # remove roundoff on aligned axes and constant neighborhoods
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite primitive features")
    return matrix, {"feature_names": tuple(features), "lines": slice(0, nl),
                    "arcs": slice(nl, ne), "circles": slice(ne, n)}


@dataclass(frozen=True)
class _Forest:
    """Nodes have global child indices and -1 children for leaves.

    Roots are offsets into the packed arrays. Only leaf rows of value hold
    class probabilities. All other rows are zero and compress cheaply.
    """
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    roots: np.ndarray
    classes: np.ndarray
    supported_classes: np.ndarray
    min_prob_per_class: np.ndarray
    training_ids: np.ndarray
    class_drawing_counts: np.ndarray
    temperature: float = 1.0

    @classmethod
    def load(cls, bundle, exclude_id, feature_names):
        prefix = "full" if exclude_id is None else f"fold_{exclude_id}"
        if prefix + "_feature" not in bundle:
            raise KeyError(f"Missing primitive model {prefix}")
        expected_count = len(feature_names)
        try:
            model_feature_names = np.asarray(bundle["feature_names"])
        except KeyError:
            raise ValueError(
                f"Incompatible primitive model features: expected {expected_count} features, "
                "but model feature count is unavailable because feature_names metadata is "
                "missing. Retrain the model bundle."
            ) from None
        model_count = int(model_feature_names.size)
        if (model_feature_names.ndim != 1
                or model_count != expected_count
                or not np.array_equal(model_feature_names, feature_names)):
            raise ValueError(
                f"Incompatible primitive model features: expected {expected_count} features, "
                f"model bundle has {model_count}. Check feature_names metadata and retrain "
                "the model bundle."
            )
        arrays = {k: bundle[f"{prefix}_{k}"] for k in cls.__annotations__ if k != "temperature"}
        key = f"{prefix}_temperature"
        forest = cls(**arrays, temperature=float(bundle[key].item()) if key in bundle else 1.0)
        if exclude_id is not None and str(exclude_id) in forest.training_ids:
            raise ValueError("Excluded drawing appears in training IDs")
        forest._validate(len(feature_names))
        return forest

    def _validate(self, n_features):
        n, k = len(self.feature), len(self.classes)
        if (not n or not k or self.classes.shape != (k,) or len(set(self.classes)) != k
                or self.value.shape != (n, k) or self.threshold.shape != (n,)
                or self.min_prob_per_class.shape != (k,) or self.class_drawing_counts.shape != (k,)
                or self.supported_classes.ndim != 1 or self.training_ids.ndim != 1
                or self.roots.ndim != 1 or not len(self.roots)
                or any(a.shape != (n,) for a in (self.feature, self.left, self.right))
                or any(a.dtype.kind not in "iu" for a in (self.feature, self.left, self.right,
                                                           self.roots, self.class_drawing_counts))):
            raise ValueError("Invalid primitive model arrays")
        counts = self.class_drawing_counts
        eligible = set(self.classes[counts >= 3]) & TARGET_SEMANTIC_SET
        if (len(set(self.training_ids)) != len(self.training_ids) or np.any(counts < 0)
                or np.any(counts > len(self.training_ids)) or not set(self.supported_classes) <= eligible):
            raise ValueError("Inconsistent class support in primitive model")
        if (not 0.5 <= self.temperature <= 5
                or not np.isfinite(self.threshold).all() or not np.isfinite(self.value).all()
                or not np.isfinite(self.min_prob_per_class).all()
                or np.any((self.min_prob_per_class < 0) | (self.min_prob_per_class > 1))
                or np.any(self.value < 0)):
            raise ValueError("Invalid primitive model probabilities or thresholds")
        leaf = self.left == -1
        if (self.roots[0] != 0 or self.roots[-1] >= n or np.any(np.diff(self.roots) <= 0)
                or not np.allclose(self.value[leaf].sum(axis=1), 1)
                or np.any(self.right[leaf] != -1)
                or np.any((self.feature[~leaf] < 0) | (self.feature[~leaf] >= n_features))):
            raise ValueError("Invalid tree roots, leaves or split features")
        # Forward-only edges within each tree prevent cycles and cross-tree jumps.
        ends = np.r_[self.roots[1:], n]
        stop = np.repeat(ends, ends - self.roots)
        for child in (self.left, self.right):
            if np.any(~leaf & ((child <= np.arange(n)) | (child >= stop))):
                raise ValueError("Invalid tree child index")

    def predict_proba(self, x):
        # Evaluate all rows and trees together. Finished lanes stay at their
        # leaf until the deepest lane has finished.
        leaf = self.left == -1
        feature = np.where(leaf, 0, self.feature)
        ids = np.arange(len(leaf), dtype=np.int32)
        left = np.where(leaf, ids, self.left)
        right = np.where(leaf, ids, self.right)
        rows = np.arange(len(x))[:, None]
        node = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        while not leaf[node].all():
            go_left = x[rows, feature[node]] <= self.threshold[node]
            node = np.where(go_left, left[node], right[node])
        return _calibrate(self.value[node].mean(axis=1, dtype=np.float64), self.temperature)


def _calibrate(probabilities, temperature):
    """Scalar temperature scaling. Zero votes stay zero, and argmax is unchanged."""
    if temperature == 1.0:
        return probabilities
    adjusted = probabilities ** (1.0 / temperature)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def refine_unassigned_primitives(lines, arcs, circles, texts, frameset, *,
                                 model_path=None, oof_exclude_id=None, prob_threshold=0.72,
                                 only_existing_classes=True,
                                 min_unseen_class_count: int | None = None,
                                 protected_indices: Collection[int] | None = None,
                                 eligible_classes: Collection[str] | None = None) -> dict[str, int]:
    """Fill unassigned primitives in place and return counts by class.

    Offline evaluation must pass the held-out drawing's exact string ID.
    Only a missing file is optional. A missing fold never selects full.
    """
    path = DEFAULT_MODEL if model_path is None else Path(model_path)
    if not path.exists():
        return {}
    if not 0 <= prob_threshold <= 1:
        raise ValueError("prob_threshold must be in [0, 1]")
    if (min_unseen_class_count is not None
            and (isinstance(min_unseen_class_count, bool)
                 or not isinstance(min_unseen_class_count, (int, np.integer))
                 or min_unseen_class_count < 1)):
        raise ValueError("min_unseen_class_count must be a positive integer or None")
    primitives = [*lines, *arcs, *circles]
    existing = {p.semantic for p in primitives if p.semantic is not None}
    protected = set() if protected_indices is None else set(protected_indices)
    pending = np.array(
        [i for i, p in enumerate(primitives)
         if p.semantic is None and i not in protected],
        dtype=np.intp,
    )
    x, info = extract_primitive_features(lines, arcs, circles, texts, frameset)
    with np.load(path, allow_pickle=False) as bundle:
        model = _Forest.load(bundle, oof_exclude_id, info["feature_names"])
    eligible = set(model.supported_classes)
    if only_existing_classes:
        eligible &= existing
    elif min_unseen_class_count is not None:
        support = dict(zip(map(str, model.classes), model.class_drawing_counts))
        eligible = {name for name in eligible
                    if name in existing or support.get(str(name), 0) >= min_unseen_class_count}
    if eligible_classes is not None:
        eligible &= set(eligible_classes)
    if not len(pending) or not eligible:
        return {}
    probabilities = model.predict_proba(x[pending])
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite primitive model probabilities")
    # Reject an ineligible winner; never promote a lower-ranked class.
    winner = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(pending)), winner]
    class_floors = np.asarray(model.min_prob_per_class, dtype=np.float64)
    accepted = (scores >= prob_threshold) & (scores >= class_floors[winner])
    counts = Counter()
    for idx, k, score in zip(pending[accepted], winner[accepted], scores[accepted]):
        label = str(model.classes[k])
        if label in eligible:
            primitives[idx].semantic = label
            primitives[idx].confidence = float(score)
            counts[label] += 1
    return dict(counts)
