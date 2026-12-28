"""Decide semantic class activation without modifying reconstructed geometry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import chain
from math import atan2, degrees, hypot, pi
from statistics import median

from .contracts import (
    TARGET_SEMANTIC_CLASSES,
    TARGET_SEMANTIC_SET,
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
)

ClassEvidence = Mapping[str, float | int | None] | tuple[float, float]

# Repeated motifs need corroboration on full sheets. Shared architectural and
# structural classes have no discipline-dependent minimum.
_FULL_SHEET_MIN_INSTANCES = {
    "concrete_beam": 2,
    "foundation": 2,
    "pile": 2,
    "rebar": 3,
    "table": 2,
    "chair": 2,
    "parking_space": 3,
}

# A few classes are particularly easy to hallucinate from short, unrelated
# strokes.  Their evidence needs a geometric relationship in addition to a
# class score.  The threshold is deliberately below the single-instance
# override so a closed, well-supported object remains eligible.
_WEAK_FRAGMENT_CLASSES = frozenset(
    {
        "rebar",
        "drain",
        "table",
        "concrete_column",
        "steel_column",
        "concrete_beam",
        "steel_beam",
        "foundation",
        "pile",
        "parking_space",
    }
)
_MIN_INDEPENDENT_SUPPORT = 0.35
_STRONG_SINGLE_INSTANCE = 0.72
_STRONG_PRESENCE = 0.90
_STRONG_EXPECTED_F1 = 0.72


def _primitive_endpoints(primitive: LinePrimitive | ArcPrimitive | CirclePrimitive) -> tuple[tuple[float, float], ...]:
    if isinstance(primitive, CirclePrimitive):
        return ((float(primitive.cx), float(primitive.cy)),)
    return (
        (float(primitive.x1), float(primitive.y1)),
        (float(primitive.x2), float(primitive.y2)),
    )


def _primitive_size(primitive: LinePrimitive | ArcPrimitive | CirclePrimitive) -> float:
    if isinstance(primitive, CirclePrimitive):
        return max(0.0, 2.0 * pi * float(primitive.r))
    if isinstance(primitive, LinePrimitive):
        return hypot(float(primitive.x2) - float(primitive.x1), float(primitive.y2) - float(primitive.y1))
    chord = hypot(float(primitive.x2) - float(primitive.x1), float(primitive.y2) - float(primitive.y1))
    radius = max(abs(float(primitive.rx)), abs(float(primitive.ry)))
    if radius <= 1e-6:
        return chord
    # A missing centre is common for imported arcs.  The chord is still a
    # conservative independent-size estimate in that case.
    return max(chord, radius)


def _point_distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return hypot(left[0] - right[0], left[1] - right[1])


def _line_orientation(primitive: LinePrimitive | ArcPrimitive) -> float | None:
    dx = float(primitive.x2) - float(primitive.x1)
    dy = float(primitive.y2) - float(primitive.y1)
    if hypot(dx, dy) <= 1e-6:
        return None
    return degrees(atan2(dy, dx)) % 180.0


def _angle_distance(left: float, right: float) -> float:
    delta = abs(left - right) % 180.0
    return min(delta, 180.0 - delta)


def _validated_instance_count(value: object) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("instance_count must be a nonnegative integer") from exc
    if numeric < 0 or not numeric.is_integer():
        raise ValueError("instance_count must be a nonnegative integer")
    return int(numeric)


def _connected_components(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    tolerance: float,
) -> list[list[int]]:
    if not primitives:
        return []
    parents = list(range(len(primitives)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    endpoints = [_primitive_endpoints(primitive) for primitive in primitives]
    for left in range(len(primitives)):
        for right in range(left + 1, len(primitives)):
            if any(_point_distance(a, b) <= tolerance for a in endpoints[left] for b in endpoints[right]):
                union(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(primitives)):
        groups[find(index)].append(index)
    return list(groups.values())


def _component_shape_strength(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    indices: Sequence[int],
    tolerance: float,
) -> float:
    """Estimate whether one connected component has object-level structure."""
    selected = [primitives[index] for index in indices]
    if any(isinstance(item, CirclePrimitive) for item in selected):
        # A circle is already a closed primitive.  Confidence is retained as
        # the limiting factor, while the closure itself supplies the support.
        return min(0.95, max(0.72, median(float(item.confidence) for item in selected)))

    endpoint_degrees: dict[tuple[int, int], int] = defaultdict(int)

    def key(point: tuple[float, float]) -> tuple[int, int]:
        scale = max(tolerance, 1.0)
        return (round(point[0] / scale), round(point[1] / scale))

    for item in selected:
        for point in _primitive_endpoints(item):
            endpoint_degrees[key(point)] += 1
    closed = len(selected) >= 3 and endpoint_degrees and min(endpoint_degrees.values()) >= 2

    pair_support = False
    for left_index, left in enumerate(selected):
        left_angle = _line_orientation(left) if isinstance(left, (LinePrimitive, ArcPrimitive)) else None
        if left_angle is None:
            continue
        for right in selected[left_index + 1 :]:
            right_angle = _line_orientation(right) if isinstance(right, (LinePrimitive, ArcPrimitive)) else None
            if right_angle is None or _angle_distance(left_angle, right_angle) > 5.0:
                continue
            left_points = _primitive_endpoints(left)
            right_points = _primitive_endpoints(right)
            if min(_point_distance(a, b) for a in left_points for b in right_points) <= 6.0 * tolerance:
                pair_support = True
                break
        if pair_support:
            break

    confidence = max(0.0, min(1.0, median(float(item.confidence) for item in selected)))
    if closed:
        return min(0.95, max(0.78, confidence))
    if pair_support:
        return min(0.88, max(0.64, confidence * 0.9))
    if len(selected) >= 2:
        return min(0.55, max(0.25, confidence * 0.45))
    return min(0.30, confidence * 0.30)


def _has_parallel_pair(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    tolerance: float,
) -> bool:
    candidates = [
        (item, _primitive_size(item), _line_orientation(item))
        for item in primitives
        if isinstance(item, LinePrimitive)
    ]
    for left_index, (left, left_size, left_angle) in enumerate(candidates):
        if left_angle is None or left_size <= 1e-6:
            continue
        ux = (float(left.x2) - float(left.x1)) / left_size
        uy = (float(left.y2) - float(left.y1)) / left_size
        for right, right_size, right_angle in candidates[left_index + 1 :]:
            if right_angle is None or _angle_distance(left_angle, right_angle) > 5.0:
                continue
            dx = float(right.x1) - float(left.x1)
            dy = float(right.y1) - float(left.y1)
            gap = abs(dx * uy - dy * ux)
            if gap <= max(1.5, 0.5 * tolerance) or gap > 12.0 * tolerance:
                continue
            projections = [
                (float(right.x1) - float(left.x1)) * ux
                + (float(right.y1) - float(left.y1)) * uy,
                (float(right.x2) - float(left.x1)) * ux
                + (float(right.y2) - float(left.y1)) * uy,
            ]
            overlap = min(left_size, max(projections)) - max(0.0, min(projections))
            if overlap >= 0.7 * min(left_size, right_size):
                return True
    return False


def _has_line_node(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    tolerance: float,
) -> bool:
    lines = [item for item in primitives if isinstance(item, LinePrimitive)]
    for left_index, left in enumerate(lines):
        left_length = _primitive_size(left)
        if left_length <= 1e-6:
            continue
        for point in _primitive_endpoints(left):
            for right_index, right in enumerate(lines):
                if left_index == right_index:
                    continue
                dx = float(right.x2) - float(right.x1)
                dy = float(right.y2) - float(right.y1)
                right_length_sq = dx * dx + dy * dy
                if right_length_sq <= 1e-6:
                    continue
                projection = (
                    (point[0] - float(right.x1)) * dx
                    + (point[1] - float(right.y1)) * dy
                ) / right_length_sq
                if not 0.08 <= projection <= 0.92:
                    continue
                distance = abs(
                    (point[0] - float(right.x1)) * dy
                    - (point[1] - float(right.y1)) * dx
                ) / hypot(dx, dy)
                if distance <= tolerance:
                    return True
    return False


def compute_minimal_class_evidence(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    allowed_semantics: Iterable[str] | None = None,
    analysis_mode: str | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Compute conservative, geometry-only evidence for labeled primitives.

    The result is deliberately small and can be merged into calibrated class
    evidence.  ``instance_count`` counts connected components, while
    ``independent_support`` reports the strongest object-level relationship.
    Short isolated strokes stay weak even when their raw primitive count is
    high.  ``analysis_mode`` is accepted for callers that share a router mode
    with the semantic pass.  The current conservative analysis has one mode,
    so the value is recorded rather than changing the geometric thresholds.
    """
    if isinstance(allowed_semantics, str):
        allowed = {allowed_semantics}
    else:
        allowed = set(TARGET_SEMANTIC_SET if allowed_semantics is None else allowed_semantics)
    allowed.intersection_update(TARGET_SEMANTIC_SET)
    grouped: dict[str, list[LinePrimitive | ArcPrimitive | CirclePrimitive]] = defaultdict(list)
    for primitive in chain(lines, arcs, circles):
        if primitive.semantic in allowed:
            grouped[primitive.semantic].append(primitive)

    result: dict[str, dict[str, float | int | None]] = {}
    for name, primitives in grouped.items():
        sizes = [_primitive_size(primitive) for primitive in primitives]
        nonzero_sizes = [size for size in sizes if size > 1e-6]
        scale = median(nonzero_sizes) if nonzero_sizes else 1.0
        tolerance = max(1.0, min(12.0, scale * 0.08))
        components = _connected_components(primitives, tolerance)
        strengths = [
            _component_shape_strength(primitives, component, tolerance)
            for component in components
        ]
        relational_support = _has_parallel_pair(primitives, tolerance) or _has_line_node(
            primitives, tolerance
        )
        confidence = max(0.0, min(1.0, median(float(item.confidence) for item in primitives)))
        structured = [strength for strength in strengths if strength >= _STRONG_SINGLE_INSTANCE]
        if structured or relational_support:
            independent_support = max(
                max(structured, default=0.0),
                min(0.85, max(0.72, confidence * 0.85)),
            )
        elif len(primitives) > 5:
            independent_support = min(0.50, max(0.25, confidence * 0.50))
        else:
            independent_support = min(0.30, max(0.0, confidence * 0.30))
        result[name] = {
            "instance_count": len(components),
            "independent_support": float(independent_support),
            "single_instance_strength": float(max(strengths, default=0.0)),
            "primitive_count": len(primitives),
            "primitive_confidence": confidence,
            "fragment_prone": name in _WEAK_FRAGMENT_CLASSES,
            "analysis_mode": analysis_mode,
        }
    return result


def expected_delta_macro(p_present: float, q_expected_f1: float, baseline_macro_f1: float) -> float:
    """Return marginal utility before the common positive denominator.

    A true class already belongs to the evaluator's union. Only a false
    activation dilutes the other classes' mean.
    """
    if not all(0.0 <= value <= 1.0 for value in (p_present, q_expected_f1, baseline_macro_f1)):
        raise ValueError("Presence probability and F1 scores must be in [0, 1]")
    return p_present * q_expected_f1 - (1.0 - p_present) * baseline_macro_f1


def gate_semantic_classes(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    class_evidence: Mapping[str, ClassEvidence] | None = None,
    baseline_macro_f1: float = 0.35,
    is_full_sheet: bool = True,
    safety_margin: float = 0.015,
) -> tuple[list[str], dict[str, dict]]:
    """Evaluate labeled or explicitly proposed classes in official class order.

    Evidence is a (p_present, q_expected_f1) pair or a mapping with those
    fields and optional independent-support fields. Supplied estimates without
    a count are treated as already incorporating multiplicity.

    For unscored labels, median primitive confidence is an uncalibrated proxy
    for both estimates. Primitive count is only an upper bound on independent
    instances, never an extra vote in the utility calculation.
    """
    if not 0.0 <= safety_margin <= 1.0:
        raise ValueError("safety_margin must be in [0, 1]")
    evidence = class_evidence or {}
    confidences: dict[str, list[float]] = defaultdict(list)
    for primitive in chain(lines, arcs, circles):
        if primitive.semantic in TARGET_SEMANTIC_SET:
            confidences[primitive.semantic].append(primitive.confidence)
    # Calibrated callers may provide only p/q and let the geometry supply the
    # minimum independent-support fields.  Restrict this fallback to classes
    # that are known to produce convincing short fragments, preserving the
    # historical confidence-only behavior for ordinary architectural labels.
    computed_support = compute_minimal_class_evidence(lines, arcs, circles)

    kept = []
    diagnostics = {}
    for name in TARGET_SEMANTIC_CLASSES:
        values = confidences.get(name, [])
        if not values and name not in evidence:
            continue
        instances = None
        independent_support = None
        single_instance_strength = None
        has_explicit_support = False
        if name not in evidence:
            p = q = float(median(values))
        else:
            item = evidence[name]
            if isinstance(item, Mapping):
                p = float(item["p_present"])
                q = float(item["q_expected_f1"])
                instances = item.get("instance_count")
                if instances is not None:
                    instances = _validated_instance_count(instances)
                computed = computed_support.get(name, {})
                if name in _WEAK_FRAGMENT_CLASSES and instances is None:
                    computed_instances = computed.get("instance_count")
                    if computed_instances is not None:
                        instances = _validated_instance_count(computed_instances)
                if "independent_support" in item:
                    independent_support = item.get("independent_support")
                    has_explicit_support = independent_support is not None
                elif name in _WEAK_FRAGMENT_CLASSES:
                    independent_support = computed.get("independent_support", 0.0)
                    has_explicit_support = True
                if "single_instance_strength" in item:
                    single_instance_strength = item.get("single_instance_strength")
                elif name in _WEAK_FRAGMENT_CLASSES and instances is None:
                    single_instance_strength = computed.get("single_instance_strength", 0.0)
                if independent_support is not None:
                    independent_support = float(independent_support)
                    if not 0.0 <= independent_support <= 1.0:
                        raise ValueError("independent_support must be in [0, 1]")
                if single_instance_strength is not None:
                    single_instance_strength = float(single_instance_strength)
                    if not 0.0 <= single_instance_strength <= 1.0:
                        raise ValueError("single_instance_strength must be in [0, 1]")
            else:
                p, q = (float(item[0]), float(item[1]))

        delta = expected_delta_macro(p, q, baseline_macro_f1)
        minimum = _FULL_SHEET_MIN_INSTANCES.get(name, 1) if is_full_sheet else 1
        support = instances if name in evidence else len(values)
        strong_single = (
            single_instance_strength is not None
            and single_instance_strength >= _STRONG_SINGLE_INSTANCE
        )
        # Median primitive confidence is an uncalibrated proxy.  It may not
        # bypass a full-sheet instance floor by itself.
        strong_probability = (
            name in evidence
            and p >= _STRONG_PRESENCE
            and q >= _STRONG_EXPECTED_F1
        )
        strong_override = strong_single or strong_probability
        weak_independent = (
            has_explicit_support
            and independent_support is not None
            and independent_support < _MIN_INDEPENDENT_SUPPORT
        )
        if weak_independent and not strong_override:
            reason = "insufficient_independent_support"
        elif support is not None and support < minimum and not strong_override:
            reason = "insufficient_support"
        elif delta <= safety_margin:
            reason = "insufficient_utility"
        else:
            reason = "keep"
            kept.append(name)
        diagnostics[name] = {
            "keep": reason == "keep",
            "reason": reason,
            "p_present": p,
            "q_expected_f1": q,
            "expected_delta_macro": delta,
            "primitive_count": len(values),
            "instance_count": instances,
            "min_instances": minimum,
            "independent_support": independent_support,
            "single_instance_strength": single_instance_strength,
            "strong_single_instance": strong_single,
            "strong_probability_evidence": strong_probability,
            "source": "class_evidence" if name in evidence else "primitive_confidence",
        }
    return kept, diagnostics


def apply_class_gate(
    lines: Sequence[LinePrimitive],
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
    kept_classes: Collection[str],
) -> None:
    """Clear rejected target labels in place. Preserve annotations and geometry."""
    rejected = TARGET_SEMANTIC_SET.difference(kept_classes)
    for primitive in chain(lines, arcs, circles):
        if primitive.semantic in rejected:
            primitive.semantic = None
