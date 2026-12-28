"""Priority-ordered semantic integration for engineering drawing primitives."""

from __future__ import annotations

import inspect
import math
import os
import re
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from itertools import chain, combinations, pairwise, product
from numbers import Real
from typing import Any, TypeVar

import numpy as np

from .class_gate import (
    ClassEvidence,
    apply_class_gate,
    gate_semantic_classes,
)
from .contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    GENERAL_ANNOTATION_CLASS,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_SET,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    IntranetVLMConfig,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from .discipline_router import _REBAR, profile_drawing
from .drawing_frame import FrameSet, estimate_drawing_frames
from .neural_semantics import OPENING_CLASSES, predict_floorcad_seg
from .primitive_ml import refine_unassigned_primitives
from .semantics_circulation import detect_circulation_and_misc
from .semantics_doors import detect_doors
from .semantics_furniture import detect_furniture
from .semantics_grid_annot import detect_grid_and_annotations
from .semantics_plumbing import detect_plumbing_fixtures
from .semantics_structural import detect_structural_and_openings
from .semantics_walls_glass import (
    detect_walls_and_glass,
    resolve_grid_overprints,
    restore_glass_panes,
    snap_glass_jambs,
)
from .topology import (
    align_drafting_runs,
    extend_supported_tips,
    restore_straight_runs,
    straighten_junction_tips,
)
from .vlm_adapter import IntranetVLMClient

_Primitive = TypeVar("_Primitive", LinePrimitive, ArcPrimitive, CirclePrimitive)

# Structural walls share the wall label with architectural partitions.
_STRUCTURAL_DENY_CLASSES = ARCHITECTURAL_ONLY_CLASSES


def _supports_keyword(func: Any, name: str, *, explicit_only: bool = False) -> bool:
    """Return whether a callable can safely receive an optional keyword.

    Tests frequently replace detector functions with ``Mock`` instances.  A
    mock with ``wraps`` must be checked against the wrapped function's real
    signature, while a bare mock is deliberately treated as an old-style
    stub.  That keeps compatibility with both pre-probe stubs and upgraded
    detector implementations.
    """
    wrapped = getattr(func, "_mock_wraps", None)
    if wrapped is not None:
        func = wrapped
    elif func.__class__.__module__.startswith("unittest.mock"):
        return False
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    if name in signature.parameters:
        return True
    return not explicit_only and any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _optional_keywords(func: Any, **keywords: Any) -> dict[str, Any]:
    """Filter newly introduced keywords against the target callable."""
    return {name: value for name, value in keywords.items() if _supports_keyword(func, name)}


def split_line_primitives(
    lines: Sequence[LinePrimitive],
    line_splits: Sequence[tuple[int, float, float, str]] | None = None,
) -> tuple[list[LinePrimitive], tuple[int, ...], dict[int, tuple[int, ...]]]:
    """Split source lines into disjoint, source-owned semantic segments.

    ``t0`` and ``t1`` are positions along each source line, so reversing a
    source line preserves its direction in every output segment.  Overlapping
    or out-of-range proposals are clipped to the first accepted interval, and
    the unclaimed complement remains an unlabelled segment.
    """
    if not line_splits:
        return list(lines), tuple(range(len(lines))), {i: (i,) for i in range(len(lines))}

    by_source: dict[int, list[tuple[float, float, str]]] = defaultdict(list)
    for item in line_splits:
        if len(item) != 4:
            continue
        try:
            source, raw_t0, raw_t1, raw_label = item
            source_index = int(source)
            t0 = float(raw_t0)
            t1 = float(raw_t1)
        except (TypeError, ValueError):
            continue
        if not 0 <= source_index < len(lines) or not math.isfinite(t0) or not math.isfinite(t1):
            continue
        lo, hi = sorted((max(0.0, min(1.0, t0)), max(0.0, min(1.0, t1))))
        if hi <= lo:
            continue
        label = "grid" if str(raw_label).strip().lower() == "grid" else "annotation"
        by_source[source_index].append((lo, hi, label))

    output: list[LinePrimitive] = []
    source_indices: list[int] = []
    source_to_output: dict[int, tuple[int, ...]] = {}

    for source_index, source_line in enumerate(lines):
        intervals = sorted(by_source.get(source_index, ()), key=lambda item: (item[0], item[1]))
        accepted: list[tuple[float, float, str | None]] = []
        cursor = 0.0
        for lo, hi, label in intervals:
            lo = max(cursor, lo)
            if lo > cursor:
                accepted.append((cursor, lo, None))
            if hi <= lo:
                continue
            accepted.append((lo, hi, label))
            cursor = hi
        if cursor < 1.0:
            accepted.append((cursor, 1.0, None))
        if not accepted:
            accepted = [(0.0, 1.0, None)]

        owned: list[int] = []
        dx = float(source_line.x2) - float(source_line.x1)
        dy = float(source_line.y2) - float(source_line.y1)
        for t0, t1, label in accepted:
            if t1 - t0 <= 1e-12:
                continue
            piece = replace(
                source_line,
                x1=float(source_line.x1) + dx * t0,
                y1=float(source_line.y1) + dy * t0,
                x2=float(source_line.x1) + dx * t1,
                y2=float(source_line.y1) + dy * t1,
                semantic=label,
            )
            owned.append(len(output))
            output.append(piece)
            source_indices.append(source_index)
        source_to_output[source_index] = tuple(owned)

    return output, tuple(source_indices), source_to_output


def _append_recovered(
    primitives: list[_Primitive],
    labels: dict[int, str],
    recovered: list[_Primitive],
    allowed: set[str],
) -> None:
    for primitive in recovered:
        if primitive.semantic in allowed:
            labels[len(primitives)] = primitive.semantic
            primitives.append(primitive)


@dataclass(kw_only=True)
class CalibratedDrawingContext(DrawingContext):
    """Opt in to gating with independently calibrated estimates for this drawing."""

    class_evidence: Mapping[str, ClassEvidence]


@dataclass(frozen=True)
class _LineInfo:
    idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    length: float
    dx: float
    dy: float
    midx: float
    midy: float
    minx: float
    maxx: float
    miny: float
    maxy: float
    is_horiz: bool
    is_vert: bool


@dataclass(frozen=True)
class _ArcInfo:
    idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    r: float
    span_deg: float


@dataclass(frozen=True)
class FramingDecision:
    """Normalized decision for suppressing architectural glass on framing sheets."""

    beam_count: int
    verified_door_count: int
    arch_evidence: float
    has_arch_context: bool
    strong_framing: bool
    suppress_glass: bool

    @classmethod
    def evaluate(
        cls,
        *,
        beam_count: int,
        verified_door_count: int,
        profile_arch_evidence: float,
        structural_mode: bool,
        labels: Any,
        texts: list[TextPrimitive],
    ) -> "FramingDecision":
        context_labels = {
            "stairs",
            "drain",
            "elevator",
            "opening",
            "sink",
            "toilet",
            "squat_toilet",
            "urinal",
            "bathtub",
            "other_plumbing_fixture",
            "table",
            "chair",
            "bed",
            "sofa",
            "single_leaf_door",
            "double_leaf_door",
            "unequal_leaf_double_door",
            "other_door",
            "wall",
            "glass",
        }
        has_label_context = any(label in context_labels for label in labels)
        curtain_words = re.compile(r"幕墙|玻璃|窗|curtain|glazing|window", re.IGNORECASE)
        has_curtain_context = any(curtain_words.search(text.content or "") for text in texts)
        has_arch_context = bool(profile_arch_evidence > 0.0 or has_label_context or has_curtain_context)
        strong_framing = verified_door_count == 0 and beam_count >= 40
        return cls(
            beam_count=beam_count,
            verified_door_count=verified_door_count,
            arch_evidence=float(profile_arch_evidence),
            has_arch_context=has_arch_context,
            strong_framing=strong_framing,
            suppress_glass=not structural_mode and strong_framing and not has_arch_context,
        )


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    d = min(d, math.pi - d)
    return math.degrees(d)


def _point_to_segment_dist(px: float, py: float, li: _LineInfo) -> float:
    if li.length < 1e-6:
        return _dist(px, py, li.x1, li.y1)
    t = ((px - li.x1) * li.dx + (py - li.y1) * li.dy) / (li.length * li.length)
    t = max(0.0, min(1.0, t))
    return _dist(px, py, li.x1 + t * li.dx, li.y1 + t * li.dy)


def _text_anchor_and_center(t: TextPrimitive) -> tuple[tuple[float, float], tuple[float, float]]:
    content = t.content or ""
    fs = max(4.0, float(t.font_size))
    est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in content)
    rad = math.radians(float(t.rotate_deg))
    cx = float(t.x) + math.cos(rad) * (est_w * 0.5) - math.sin(rad) * (-fs * 0.35)
    cy = float(t.y) + math.sin(rad) * (est_w * 0.5) + math.cos(rad) * (-fs * 0.35)
    return (float(t.x), float(t.y)), (cx, cy)


def _dist_segment_to_text(li: _LineInfo, t: TextPrimitive) -> float:
    a, c = _text_anchor_and_center(t)
    return min(_point_to_segment_dist(a[0], a[1], li), _point_to_segment_dist(c[0], c[1], li))


def _effective_allowed_semantics(context: DrawingContext) -> set[str]:
    allowed = set(context.allowed_semantics) & TARGET_SEMANTIC_SET
    disc = (context.discipline or "").strip().lower()
    if disc in {"architectural", "architecture", "arch"}:
        allowed -= STRUCTURAL_ONLY_CLASSES
    elif disc in {"structural", "structure", "struct"}:
        allowed -= ARCHITECTURAL_ONLY_CLASSES
    return allowed


def _build_line_info(idx: int, ln: LinePrimitive) -> _LineInfo:
    dx = float(ln.x2 - ln.x1)
    dy = float(ln.y2 - ln.y1)
    length = math.hypot(dx, dy)
    angle = math.atan2(dy, dx) % math.pi
    is_horiz = length > 0.0 and (abs(dy) <= max(2.5, 0.04 * length) or _angle_diff_deg(angle, 0.0) <= 5.0)
    is_vert = length > 0.0 and (
        abs(dx) <= max(2.5, 0.04 * length) or _angle_diff_deg(angle, math.pi * 0.5) <= 5.0
    )
    return _LineInfo(
        idx=idx,
        x1=float(ln.x1),
        y1=float(ln.y1),
        x2=float(ln.x2),
        y2=float(ln.y2),
        length=length,
        dx=dx,
        dy=dy,
        midx=0.5 * float(ln.x1 + ln.x2),
        midy=0.5 * float(ln.y1 + ln.y2),
        minx=min(float(ln.x1), float(ln.x2)),
        maxx=max(float(ln.x1), float(ln.x2)),
        miny=min(float(ln.y1), float(ln.y2)),
        maxy=max(float(ln.y1), float(ln.y2)),
        is_horiz=is_horiz,
        is_vert=is_vert,
    )


def _derive_arc_center_and_span(arc: ArcPrimitive) -> tuple[float, float, float, float]:
    """Compute circular SVG arc center ``(cx, cy)``, effective radius, and span degrees."""
    x1, y1 = float(arc.x1), float(arc.y1)
    x2, y2 = float(arc.x2), float(arc.y2)
    r = max(1e-6, 0.5 * (abs(float(arc.rx)) + abs(float(arc.ry))))
    chord = _dist(x1, y1, x2, y2)
    rr = max(r, 0.5 * chord)
    if chord < 1e-6:
        return float(arc.cx), float(arc.cy), rr, 360.0 if arc.large_arc else 0.0

    half_angle = math.asin(min(1.0, chord / (2.0 * rr)))
    span_deg = math.degrees((2.0 * math.pi - 2.0 * half_angle) if arc.large_arc else (2.0 * half_angle))

    # Check if caller-provided center is already consistent with endpoints and radius.
    if not (arc.cx == 0.0 and arc.cy == 0.0):
        e1 = abs(_dist(x1, y1, float(arc.cx), float(arc.cy)) - rr)
        e2 = abs(_dist(x2, y2, float(arc.cx), float(arc.cy)) - rr)
        tol = max(2.5, 0.12 * rr)
        if e1 <= tol and e2 <= tol:
            return float(arc.cx), float(arc.cy), rr, span_deg

    dx = 0.5 * (x1 - x2)
    dy = 0.5 * (y1 - y2)
    d2 = dx * dx + dy * dy
    d = math.sqrt(d2)
    h = math.sqrt(max(0.0, rr * rr - d2))
    sign = -1.0 if (int(bool(arc.large_arc)) == int(bool(arc.sweep))) else 1.0
    mx = 0.5 * (x1 + x2)
    my = 0.5 * (y1 + y2)
    cx = mx + sign * h * (dy / d)
    cy = my + sign * h * (-dx / d)
    return cx, cy, rr, span_deg


def _build_arc_info(idx: int, arc: ArcPrimitive) -> _ArcInfo:
    cx, cy, r, span_deg = _derive_arc_center_and_span(arc)
    return _ArcInfo(
        idx=idx,
        x1=float(arc.x1),
        y1=float(arc.y1),
        x2=float(arc.x2),
        y2=float(arc.y2),
        cx=cx,
        cy=cy,
        r=r,
        span_deg=span_deg,
    )


def _lock_frame_and_title_block(
    line_infos: list[_LineInfo],
    width: float,
    height: float,
) -> set[int]:
    """Identify outer drawing frame (including double border) and bottom-right title block."""
    locked: set[int] = set()
    if width <= 0 or height <= 0:
        return locked

    horiz_frame: list[_LineInfo] = []
    vert_frame: list[_LineInfo] = []

    for li in line_infos:
        if li.is_horiz and li.length >= 0.72 * width:
            if li.midy <= 0.08 * height or li.midy >= 0.92 * height:
                locked.add(li.idx)
                horiz_frame.append(li)
        elif (
            li.is_vert and li.length >= 0.72 * height and (li.midx <= 0.08 * width or li.midx >= 0.92 * width)
        ):
            locked.add(li.idx)
            vert_frame.append(li)

    # Double-border offset lines within 18px of any outer frame line.
    if horiz_frame or vert_frame:
        for li in line_infos:
            if li.idx in locked:
                continue
            if li.is_horiz and li.length >= 0.72 * width:
                if any(abs(li.midy - hf.midy) <= 18.0 for hf in horiz_frame):
                    locked.add(li.idx)
                    horiz_frame.append(li)
            elif (
                li.is_vert
                and li.length >= 0.72 * height
                and any(abs(li.midx - vf.midx) <= 18.0 for vf in vert_frame)
            ):
                locked.add(li.idx)
                vert_frame.append(li)

        # Short corner connector ticks between double borders.
        if horiz_frame and vert_frame:
            min_fx = min(v.midx for v in vert_frame)
            max_fx = max(v.midx for v in vert_frame)
            min_fy = min(h.midy for h in horiz_frame)
            max_fy = max(h.midy for h in horiz_frame)
            for li in line_infos:
                if li.idx in locked or li.length > 22.0:
                    continue
                near_left = abs(li.midx - min_fx) <= 20.0
                near_right = abs(li.midx - max_fx) <= 20.0
                near_top = abs(li.midy - min_fy) <= 20.0
                near_bot = abs(li.midy - max_fy) <= 20.0
                if (near_left or near_right) and (near_top or near_bot):
                    locked.add(li.idx)

    # Bottom-right title block inside [0.65*W..W, 0.78*H..H].
    tb_x0 = 0.65 * width - 4.0
    tb_y0 = 0.78 * height - 4.0
    tb_x1 = width + 4.0
    tb_y1 = height + 4.0

    tb_lines = [
        li
        for li in line_infos
        if li.idx not in locked
        and (li.is_horiz or li.is_vert)
        and tb_x0 <= li.minx
        and li.maxx <= tb_x1
        and tb_y0 <= li.miny
        and li.maxy <= tb_y1
    ]
    tb_h = [l for l in tb_lines if l.is_horiz]
    tb_v = [l for l in tb_lines if l.is_vert]
    if len(tb_h) >= 2 and len(tb_v) >= 2:
        bx0 = min(l.minx for l in tb_lines)
        by0 = min(l.miny for l in tb_lines)
        bx1 = max(l.maxx for l in tb_lines)
        by1 = max(l.maxy for l in tb_lines)
        if (bx1 - bx0) >= 60.0 and (by1 - by0) >= 30.0:
            for li in tb_lines:
                locked.add(li.idx)
            # Also lock any short interior divider/symbol segments strictly inside title block box.
            for li in line_infos:
                if li.idx in locked:
                    continue
                if (
                    bx0 - 2.0 <= li.minx
                    and li.maxx <= bx1 + 2.0
                    and by0 - 2.0 <= li.miny
                    and li.maxy <= by1 + 2.0
                ):
                    locked.add(li.idx)

    return locked


def _apply_vlm_refinement(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    line_infos: list[_LineInfo],
    arc_infos: list[_ArcInfo],
    texts: list[TextPrimitive],
    context: DrawingContext,
    allowed: set[str],
    locked: set[int],
    line_sem: dict[int, str],
    arc_sem: dict[int, str],
    circle_sem: dict[int, str],
    artifacts: PreprocessArtifacts | None,
    vlm_config: IntranetVLMConfig | None,
) -> None:
    if vlm_config is None:
        return
    client = IntranetVLMClient(vlm_config)
    if not client.is_available():
        return

    n_lines = len(lines)
    n_arcs = len(arcs)
    candidates: list[dict[str, Any]] = []

    for li in line_infos:
        if li.idx in locked or li.idx in line_sem or li.length < 10.0:
            continue
        nearby_txt = [
            (t.content or "").strip()
            for t in texts
            if _dist_segment_to_text(li, t) <= 50.0 and (t.content or "").strip()
        ][:3]
        candidates.append(
            {
                "index": li.idx,
                "kind": "line",
                "bbox": [round(li.minx, 1), round(li.miny, 1), round(li.maxx, 1), round(li.maxy, 1)],
                "length": round(li.length, 1),
                "nearby_texts": nearby_txt,
            }
        )
        if len(candidates) >= 40:
            break

    for ai in arc_infos:
        if len(candidates) >= 50:
            break
        if ai.idx in arc_sem:
            continue
        candidates.append(
            {
                "index": n_lines + ai.idx,
                "kind": "arc",
                "bbox": [
                    round(min(ai.x1, ai.x2, ai.cx - ai.r), 1),
                    round(min(ai.y1, ai.y2, ai.cy - ai.r), 1),
                    round(max(ai.x1, ai.x2, ai.cx + ai.r), 1),
                    round(max(ai.y1, ai.y2, ai.cy + ai.r), 1),
                ],
                "r": round(ai.r, 1),
                "span_deg": round(ai.span_deg, 1),
            }
        )

    for ci, c in enumerate(circles):
        if len(candidates) >= 60:
            break
        if ci in circle_sem:
            continue
        cx, cy, r = float(c.cx), float(c.cy), float(c.r)
        candidates.append(
            {
                "index": n_lines + n_arcs + ci,
                "kind": "circle",
                "bbox": [round(cx - r, 1), round(cy - r, 1), round(cx + r, 1), round(cy + r, 1)],
                "r": round(r, 1),
            }
        )

    if not candidates:
        return

    image_rgb = artifacts.rgb if artifacts is not None else None
    updates = client.refine_semantics(image_rgb, context, candidates)
    valid_set = allowed | {GENERAL_ANNOTATION_CLASS}
    for global_idx, sem in updates.items():
        if sem not in valid_set:
            continue
        if 0 <= global_idx < n_lines:
            if global_idx not in locked:
                line_sem[global_idx] = sem
        elif n_lines <= global_idx < n_lines + n_arcs:
            arc_sem[global_idx - n_lines] = sem
        elif n_lines + n_arcs <= global_idx < n_lines + n_arcs + len(circles):
            circle_sem[global_idx - n_lines - n_arcs] = sem


def _apply_neural_semantics(
    line_infos: list[_LineInfo],
    arc_infos: list[_ArcInfo],
    circles: list[CirclePrimitive],
    allowed: set[str],
    locked: set[int],
    line_sem: dict[int, str],
    arc_sem: dict[int, str],
    circle_sem: dict[int, str],
    artifacts: PreprocessArtifacts | None,
    width: float,
    height: float,
    *,
    domain_type: str,
    structural_mode: bool = False,
) -> None:
    """Fuse domain-appropriate FloorCAD detections into unassigned primitives."""
    if domain_type == "thin_mono_cad" and os.environ.get("PNG2SVG_FORCE_NEURAL", "").strip() != "1":
        return
    suppressed_lines: set[int] = set()
    if artifacts is None or artifacts.rgb is None:
        return
    if min(width, height) < 320.0 or len(line_infos) < 15:
        return

    preds = predict_floorcad_seg(
        artifacts.rgb,
        conf_thresh=0.28,
        allowed_semantics=allowed,
        domain_type=domain_type,
    )
    if preds is None or not preds.detections:
        return

    # Drawing-level activation gating to avoid 0.0 Macro-F1 penalties on absent classes.
    max_conf_by_cls: dict[str, float] = {}
    for det in preds.detections:
        if not det.is_negative and det.tianchi_class is not None:
            prev = max_conf_by_cls.get(det.tianchi_class, 0.0)
            if det.confidence > prev:
                max_conf_by_cls[det.tianchi_class] = det.confidence

    active_cls = {
        cls
        for cls, mc in max_conf_by_cls.items()
        if mc >= (
            0.35
            if cls in {"wall", "single_leaf_door", "double_leaf_door", "glass", "other_door"}
            else 0.40
        )
    }

    skipped_classes = {"parking_space"}
    pos_boxes = [
        d
        for d in preds.detections
        if (not d.is_negative)
        and d.tianchi_class in active_cls
        and d.tianchi_class != "wall"
        and d.tianchi_class not in skipped_classes
        and d.confidence >= (0.32 if d.tianchi_class in OPENING_CLASSES else 0.36)
        and (d.tianchi_class != "stairs" or d.confidence >= 0.38)
    ]
    # Prefer smaller-area high-confidence boxes when objects overlap (e.g., chair next to table).
    pos_boxes.sort(key=lambda d: (d.x1 - d.x0) * (d.y1 - d.y0) / max(0.1, d.confidence))

    neg_boxes = [d for d in preds.detections if d.is_negative and d.confidence >= 0.42]

    def _line_in_box(li: _LineInfo, bx0: float, by0: float, bx1: float, by1: float, pad: float = 4.0) -> bool:
        bmax = max(bx1 - bx0, by1 - by0)
        if li.length > 1.25 * bmax + 14.0:
            return False
        hits = 0
        for k in range(7):
            t = k / 6.0
            px = li.x1 + t * li.dx
            py = li.y1 + t * li.dy
            if bx0 - pad <= px <= bx1 + pad and by0 - pad <= py <= by1 + pad:
                hits += 1
        return hits >= 5

    def _arc_in_box(ai: _ArcInfo, bx0: float, by0: float, bx1: float, by1: float, pad: float = 5.0) -> bool:
        bmax = max(bx1 - bx0, by1 - by0)
        if 2.0 * ai.r > 1.35 * bmax + 18.0:
            return False
        pts = ((ai.x1, ai.y1), (ai.x2, ai.y2), (0.5 * (ai.x1 + ai.x2), 0.5 * (ai.y1 + ai.y2)))
        hits = sum(1 for px, py in pts if bx0 - pad <= px <= bx1 + pad and by0 - pad <= py <= by1 + pad)
        return hits >= 2

    def _circle_in_box(
        c: CirclePrimitive, bx0: float, by0: float, bx1: float, by1: float, pad: float = 4.0
    ) -> bool:
        bmax = max(bx1 - bx0, by1 - by0)
        if 2.0 * float(c.r) > 1.30 * bmax + 14.0:
            return False
        return bx0 - pad <= float(c.cx) <= bx1 + pad and by0 - pad <= float(c.cy) <= by1 + pad

    def _line_mask_probability_support(li: _LineInfo, det: Any) -> bool:
        """Use an optional instance probability map as a refinement signal."""
        probabilities = getattr(det, "mask_probability", None)
        if probabilities is None:
            return True
        values = np.asarray(probabilities)
        if values.ndim == 0:
            return bool(float(values) >= 0.30)
        if values.ndim != 2 or not values.size:
            return False
        mh, mw = values.shape
        sx = (mw - 1) / max(width - 1.0, 1.0)
        sy = (mh - 1) / max(height - 1.0, 1.0)
        radius_x = max(1, round(3.0 * sx))
        radius_y = max(1, round(3.0 * sy))
        hits = 0
        for k in range(7):
            t = k / 6.0
            px = round((li.x1 + t * li.dx) * sx)
            py = round((li.y1 + t * li.dy) * sy)
            x0, x1 = max(0, px - radius_x), min(mw, px + radius_x + 1)
            y0, y1 = max(0, py - radius_y), min(mh, py + radius_y + 1)
            if x0 < x1 and y0 < y1 and float(np.max(values[y0:y1, x0:x1])) >= 0.30:
                hits += 1
        return hits >= 3

    def _line_overlaps_negative_interior(li: _LineInfo, det: Any) -> bool:
        """Reject glass overrides whose interior samples cross a negative box."""
        for k in range(1, 10):
            t = k / 10.0
            px = li.x1 + t * li.dx
            py = li.y1 + t * li.dy
            if det.x0 - 3.0 <= px <= det.x1 + 3.0 and det.y0 - 3.0 <= py <= det.y1 + 3.0:
                return True
        return False

    # 1. Assign countable positive object boxes to lines, arcs, and circles.
    for det in pos_boxes:
        cls = det.tianchi_class
        if cls is None:
            continue
        candidate_lines = [
            li.idx
            for li in line_infos
            if li.idx not in locked and li.idx not in line_sem
            and _line_in_box(li, det.x0, det.y0, det.x1, det.y1)
        ]
        if cls == "stairs" and len(candidate_lines) < 3:
            continue
        for idx in candidate_lines:
            line_sem[idx] = cls
        for ai in arc_infos:
            if ai.idx in arc_sem:
                continue
            if _arc_in_box(ai, det.x0, det.y0, det.x1, det.y1):
                arc_sem[ai.idx] = cls
        for ci, c in enumerate(circles):
            if ci in circle_sem:
                continue
            if _circle_in_box(c, det.x0, det.y0, det.x1, det.y1):
                circle_sem[ci] = cls

    # 2. Suppress neural wall claims inside negative cabinet/appliance boxes.
    for det in neg_boxes:
        for li in line_infos:
            if li.idx in locked:
                continue
            can_remove_deterministic_wall = (
                domain_type == "colorful_or_thick_cad"
                and not structural_mode
                and line_sem.get(li.idx) == "wall"
            )
            if li.idx in line_sem and not can_remove_deterministic_wall:
                continue
            if _line_in_box(li, det.x0, det.y0, det.x1, det.y1, pad=2.0):
                if can_remove_deterministic_wall:
                    del line_sem[li.idx]
                suppressed_lines.add(li.idx)

    # 3. Pixel-level neural wall segmentation mask (when wall is active).
    if "wall" in active_cls and preds.wall_mask is not None and preds.wall_mask.any():
        wm = preds.wall_mask
        h_m, w_m = wm.shape[:2]
        for li in line_infos:
            if li.idx in locked or li.idx in line_sem or li.idx in suppressed_lines:
                continue
            if li.length < 8.0:
                continue
            # Sample 7 points along line with tiny 2px cross check for thin skeletonized strokes.
            hits = 0
            for k in range(7):
                t = k / 6.0
                px = round(li.x1 + t * li.dx)
                py = round(li.y1 + t * li.dy)
                if 0 <= px < w_m and 0 <= py < h_m:
                    y0, y1 = max(0, py - 2), min(h_m, py + 3)
                    x0, x1 = max(0, px - 2), min(w_m, px + 3)
                    if wm[y0:y1, x0:x1].any():
                        hits += 1
            if hits >= 5:
                line_sem[li.idx] = "wall"

    # On colorful/thick CAD only, a confident opening may refine a deterministic
    # wall claim. Geometry remains the recall gate, while an optional mask map
    # supplies a soft per-line bonus when W6-P1-NEURAL provides one.
    if domain_type == "colorful_or_thick_cad" and not structural_mode:
        override_thresholds = {
            "other_door": 0.40,
            "glass": 0.45,
            "single_leaf_door": 0.50,
            "double_leaf_door": 0.50,
        }
        opening_dets = [
            det
            for det in preds.detections
            if not det.is_negative
            and det.tianchi_class in OPENING_CLASSES
            and det.confidence >= override_thresholds[det.tianchi_class]
        ]
        opening_dets.sort(key=lambda det: -det.confidence)
        for det in opening_dets:
            cls = det.tianchi_class
            if cls is None:
                continue
            for li in line_infos:
                if li.idx in locked or li.idx in suppressed_lines or line_sem.get(li.idx) != "wall":
                    continue
                if not _line_in_box(li, det.x0, det.y0, det.x1, det.y1):
                    continue
                if not _line_mask_probability_support(li, det):
                    continue
                if cls == "glass" and any(_line_overlaps_negative_interior(li, neg) for neg in neg_boxes):
                    continue
                line_sem[li.idx] = cls


def _crop_footings(lines, circles, texts, artifacts, blocked, blocked_circles):
    """Recover nested outlines missing from small structural crops with labeled axes."""
    ink = artifacts.ink_mask
    h, w = ink.shape
    axes = []
    for ci, c in enumerate(circles):
        if ci in blocked_circles or not 8 <= c.r <= 28:
            continue
        if not any(
            re.fullmatch(r"[A-Z]|\d{1,2}", t.content.strip())
            and math.hypot(t.x - c.cx, t.y - c.cy) <= c.r + 4
            for t in texts
        ):
            continue
        for i, line in enumerate(lines):
            if i in blocked:
                continue
            if (
                min(math.hypot(x - c.cx, y - c.cy) for x, y in ((line.x1, line.y1), (line.x2, line.y2)))
                > c.r + 4
            ):
                continue
            if line.is_horiz and abs(line.midy - c.cy) <= 2 and line.length >= 0.3 * w:
                axes.append((line, ci))
            if line.is_vert and abs(line.midx - c.cx) <= 2 and line.length >= 0.3 * h:
                axes.append((line, ci))

    def offsets(plane, x, y):
        # Both opposite sides must cross the axis and continue on either side.
        band = plane[y - 5 : y + 6].mean(axis=0) >= 0.8
        return [d for d in range(7, min(86, x, len(band) - x)) if band[x - d] and band[x + d]]

    for row, a in axes:
        for col, b in axes:
            if not row.is_horiz or not col.is_vert:
                continue
            x, y = round(col.midx), round(row.midy)
            if not (row.minx < x < row.maxx and col.miny < y < col.maxy and 7 < x < w - 7 and 7 < y < h - 7):
                continue
            boxes = []
            for dx, dy in product(offsets(ink, x, y), offsets(ink.T, y, x)):
                patch = ink[y - dy : y + dy + 1, x - dx : x + dx + 1]
                if min(edge.mean() for edge in (patch[0], patch[-1], patch[:, 0], patch[:, -1])) >= 0.85:
                    boxes.append((dx, dy))
            if not boxes:
                continue
            inner, outer = min(boxes), max(boxes)
            if max(inner) > 32 or min(outer[0] - inner[0], outer[1] - inner[1]) < 7:
                continue
            dx, dy = outer
            # Only recover absent vectors. Never duplicate an existing outline.
            if any(
                i.idx not in (row.idx, col.idx) and abs(i.midx - x) <= dx + 2 and abs(i.midy - y) <= dy + 2
                for i in lines
            ):
                continue
            yield row.idx, col.idx, a, b, x, y, inner, outer


def _crop_table_sets(lines, blocked):
    """Recognize simple vector tables flanked by two identical detached box seats."""
    # Reject joined outlines. A room edge attached to a partition is not furniture.
    neighbors = defaultdict(list)
    for i, line in enumerate(lines):
        a, b = (line.x1, line.y1), (line.x2, line.y2)
        neighbors[a].append((b, i))
        neighbors[b].append((a, i))
    boxes = []
    for start in neighbors:
        p = start
        ids = []
        corners = []
        for _ in range(4):
            if len(neighbors[p]) != 2:
                break
            corners.append(p)
            (q, i), other = neighbors[p]
            p, i = other if i in ids else (q, i)
            ids.append(i)
        if p != start or len(set(ids)) != 4 or blocked.intersection(ids) or start != min(corners):
            continue
        x, y = start
        u, v = max(corners)
        if set(corners) == {(x, y), (x, v), (u, y), (u, v)} and x < u and y < v:
            boxes.append(((x + u) / 2, (y + v) / 2, u - x, v - y, ids))
    labels = {}
    for x, y, w, h, top in boxes:
        if not (50 <= min(w, h) and max(w, h) <= 200):
            continue
        seats = [b for b in boxes if 14 <= min(b[2:4]) and max(b[2:4]) <= 0.55 * min(w, h)]
        for (ax, ay, aw, ah, left), (bx, by, bw, bh, right) in combinations(seats, 2):
            if (aw, ah) != (bw, bh) or abs(ax + bx - 2 * x) > 4 or abs(ay + by - 2 * y) > 4:
                continue
            if (abs(ay - by) <= 4 and 0 < abs(ax - bx) - w - aw <= 2 * aw) or (
                abs(ax - bx) <= 4 and 0 < abs(ay - by) - h - ah <= 2 * ah
            ):
                labels.update(dict.fromkeys(top, "table"))
                labels.update(dict.fromkeys(left + right, "chair"))
    return labels


def _align_crop_glass(lines, indices, index_map, ink):
    """Tighten a split three-rail window to the thin run shared by both edges."""
    groups = defaultdict(list)
    for i in indices:
        line = lines[i]
        if line.y1 == line.y2 or line.x1 == line.x2:
            horizontal = line.y1 == line.y2
            a, b = (line.x1, line.x2) if horizontal else (line.y1, line.y2)
            groups[horizontal, round(min(a, b)), round(max(a, b))].append(i)

    for (horizontal, a, b), ids in groups.items():
        if len(ids) != 3 or b - a < 28:
            continue
        plane = ink if horizontal else ink.T
        lo, mid, hi = sorted(round(lines[i].y1 if horizontal else lines[i].x1) for i in ids)
        if not (0 < lo < mid < hi < len(plane) - 1 and 0 <= a < b < plane.shape[1]):
            continue
        if abs((hi - mid) - (mid - lo)) > 1 or hi - lo > 20:
            continue
        thin = plane[mid, a : b + 1].copy()
        for side in (lo, hi):
            thin &= plane[side, a : b + 1] & ~plane[side - 1, a : b + 1] & ~plane[side + 1, a : b + 1]
        changes = np.flatnonzero(np.diff(thin, prepend=False, append=False)) + a
        if not changes.size:
            continue
        start, end = max(zip(changes[::2], changes[1::2], strict=True), key=lambda t: t[1] - t[0])
        if end - start < 0.65 * (b - a) or (start == a and end == b + 1):
            continue
        # Move the adjacent wall endpoints along with their glass boundary.
        for i in ids:
            for j in (i - 1, i, i + 1):
                if not 0 <= j < len(lines) or index_map[j] != index_map[i]:
                    continue
                line = lines[j]
                for key in ("x1", "x2") if horizontal else ("y1", "y2"):
                    pos = round(getattr(line, key))
                    if pos in (a, b):
                        setattr(line, key, float(start if pos == a else end))


def _remap_lines(
    lines: list[LinePrimitive],
    index_map: list[int],
    line_sem: dict[int, str],
    locked: set[int],
) -> tuple[dict[int, str], set[int]]:
    """Each output piece inherits its source ownership. New ink has source -1."""
    remapped = {}
    protected = set()
    for i, (line, source) in enumerate(zip(lines, index_map, strict=True)):
        # A detector may already have stamped the proposed label on its pieces.
        # Only accept it through the same priority checks as other claims.
        line.semantic = line_sem.get(source)
        if source in locked:
            protected.add(i)
        elif line.semantic is not None:
            remapped[i] = line.semantic
    return remapped, protected


def _drop_suppressed_structural_lines(
    lines: list[LinePrimitive],
    index_map: list[int],
    line_sem: dict[int, str],
    locked: set[int],
    structural_labels: Mapping[int, str],
    suppressed_sources: set[int],
) -> tuple[
    list[LinePrimitive],
    list[int],
    dict[int, str],
    set[int],
    dict[int, str],
]:
    """Drop only unclaimed structural output pieces from suppressed inputs."""
    if not suppressed_sources:
        return lines, index_map, line_sem, locked, dict(structural_labels)

    kept_lines: list[LinePrimitive] = []
    kept_sources: list[int] = []
    old_to_new: dict[int, int] = {}
    for old_index, (line, source) in enumerate(zip(lines, index_map, strict=True)):
        if source in suppressed_sources and old_index not in line_sem and old_index not in locked:
            continue
        old_to_new[old_index] = len(kept_lines)
        kept_lines.append(line)
        kept_sources.append(source)

    remapped_sem = {old_to_new[i]: label for i, label in line_sem.items() if i in old_to_new}
    remapped_locked = {old_to_new[i] for i in locked if i in old_to_new}
    remapped_structural = {
        old_to_new[i]: label for i, label in structural_labels.items() if i in old_to_new
    }
    return kept_lines, kept_sources, remapped_sem, remapped_locked, remapped_structural


def _append_coincident_grid_glass(
    lines: list[LinePrimitive],
    line_sem: dict[int, str],
    frameset: FrameSet,
    allowed: set[str],
    *,
    structural_mode: bool,
    suppress_framing_glass: bool,
) -> None:
    """Give a grid rail a clipped glass companion when a glass rail proves glazing."""
    if structural_mode or suppress_framing_glass or "glass" not in allowed:
        return
    if any(label in {"concrete_beam", "steel_beam"} for label in line_sem.values()):
        return

    glass_indices = [i for i, label in line_sem.items() if label == "glass" and 0 <= i < len(lines)]
    if not glass_indices:
        return
    scale = getattr(getattr(frameset, "scale", None), "geometry_factor", 1.0)
    try:
        geometry_factor = float(scale)
    except (TypeError, ValueError):
        geometry_factor = 1.0
    if not math.isfinite(geometry_factor) or geometry_factor <= 0.0:
        geometry_factor = 1.0

    grid_indices = [i for i, label in line_sem.items() if label == "grid" and 0 <= i < len(lines)]
    for grid_index in grid_indices:
        grid = lines[grid_index]
        if grid.is_dashed:
            continue
        grid_dx = float(grid.x2 - grid.x1)
        grid_dy = float(grid.y2 - grid.y1)
        grid_length = math.hypot(grid_dx, grid_dy)
        if grid_length <= 1e-6:
            continue
        ux, uy = grid_dx / grid_length, grid_dy / grid_length
        nx, ny = -uy, ux
        grid_angle = math.atan2(grid_dy, grid_dx) % math.pi
        for partner_index in glass_indices:
            if partner_index == grid_index:
                continue
            partner = lines[partner_index]
            if partner.is_dashed:
                continue
            partner_dx = float(partner.x2 - partner.x1)
            partner_dy = float(partner.y2 - partner.y1)
            partner_length = math.hypot(partner_dx, partner_dy)
            if partner_length <= 1e-6:
                continue
            partner_angle = math.atan2(partner_dy, partner_dx) % math.pi
            if _angle_diff_deg(grid_angle, partner_angle) > 5.0:
                continue
            signed_offset = (
                (0.5 * (partner.x1 + partner.x2) - 0.5 * (grid.x1 + grid.x2)) * nx
                + (0.5 * (partner.y1 + partner.y2) - 0.5 * (grid.y1 + grid.y2)) * ny
            )
            offset = abs(signed_offset)
            if not 2.0 * geometry_factor <= offset <= 8.0 * geometry_factor:
                continue
            partner_start = (partner.x1 - grid.x1) * ux + (partner.y1 - grid.y1) * uy
            partner_end = (partner.x2 - grid.x1) * ux + (partner.y2 - grid.y1) * uy
            overlap_start = max(0.0, min(partner_start, partner_end))
            overlap_end = min(grid_length, max(partner_start, partner_end))
            overlap = max(0.0, overlap_end - overlap_start)
            if overlap < 0.80 * min(grid_length, partner_length):
                continue
            # A through-axis between two already resolved panes is not a
            # third pane. An overlapping copy also interrupts the continuous
            # axis when its exterior leaders are separated from the body.
            origin = complex(grid.x1, grid.y1)
            project = complex(ux, -uy)
            for other_index in glass_indices:
                p, q = _line_points(lines[other_index])
                p, q = (p - origin) * project, (q - origin) * project
                if (max(abs(p.imag), abs(q.imag)) <= 8 * geometry_factor
                        and p.imag * signed_offset < 0 and q.imag * signed_offset < 0
                        and min(overlap_end, max(p.real, q.real))
                        - max(overlap_start, min(p.real, q.real)) >= 0.8 * overlap):
                    break
            else:
                other_index = None
            if other_index is not None:
                continue
            x1 = grid.x1 + ux * overlap_start
            y1 = grid.y1 + uy * overlap_start
            x2 = grid.x1 + ux * overlap_end
            y2 = grid.y1 + uy * overlap_end
            duplicate_index = len(lines)
            lines.append(
                LinePrimitive(
                    x1,
                    y1,
                    x2,
                    y2,
                    semantic="glass",
                    confidence=grid.confidence,
                    stroke_width=grid.stroke_width,
                    is_dashed=False,
                    ink_width=grid.ink_width,
                )
            )
            line_sem[duplicate_index] = "glass"
            break


def _apply_calibrated_gate(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    evidence: Mapping[str, ClassEvidence],
) -> None:
    # Never let the gate substitute geometric fit confidence for class presence
    # or expected F1. Only scored classes can be rejected.
    scored = {name: item for name, item in evidence.items() if name in TARGET_SEMANTIC_SET}
    if not scored:
        return
    kept, _ = gate_semantic_classes(
        [p for p in lines if p.semantic in scored],
        [p for p in arcs if p.semantic in scored],
        [p for p in circles if p.semantic in scored],
        class_evidence=scored,
        is_full_sheet=True,
    )
    keep = TARGET_SEMANTIC_SET.difference(scored) | set(kept) | {GENERAL_ANNOTATION_CLASS}
    apply_class_gate(lines, arcs, circles, keep)


def _line_unit_direction(line: LinePrimitive) -> tuple[float, float] | None:
    dx = float(line.x2) - float(line.x1)
    dy = float(line.y2) - float(line.y1)
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return None
    ux, uy = dx / length, dy / length
    # Orient equivalent lines consistently so their normal offsets and
    # projections can be compared without a 180-degree special case.
    if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0.0):
        ux, uy = -ux, -uy
    return ux, uy


_COLLINEAR_CONTINUITY_CLASSES = ("concrete_beam", "wall", "annotation", "steel_beam")
_COLLINEAR_TRUNCATING_CLASSES = frozenset(
    {"concrete_column", "single_leaf_door", "double_leaf_door", "sliding_door"}
)


def _line_points(line: LinePrimitive) -> tuple[complex, complex]:
    return complex(line.x1, line.y1), complex(line.x2, line.y2)


def _propagate_collinear_same_class_gaps(
    lines: Sequence[LinePrimitive], *, locked: set[int] | None = None,
) -> list[LinePrimitive]:
    """Recover two-sided bridges, then grow straight runs from their longest strokes."""
    working = list(lines)
    # Each tip stores its point and outward unit tangent. Index the opposite
    # (inward) tangent so a lookup only finds strokes extending past the tip.
    tips: dict[tuple[int, int], tuple[complex, complex]] = {}
    lengths: dict[int, float] = {}
    cells: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    blockers: dict[tuple[int, int], list[tuple[complex, complex]]] = defaultdict(list)
    bridges: list[int] = []
    block_size = 16.0
    eps = 1e-9  # Keep inclusive pixel thresholds stable under rotation.

    def cell(point: complex, direction: complex) -> tuple[int, int, int]:
        angle = math.degrees(math.atan2(direction.imag, direction.real))
        return math.floor(point.real / 5), math.floor(point.imag / 5), math.floor(angle / 3) % 120

    def index_tips(i: int) -> None:
        for side in (0, 1):
            point, outward = tips[i, side]
            cells[cell(point, -outward)].append((i, side))

    for i, line in enumerate(lines):
        if (
            line.semantic is not None
            and line.semantic not in _COLLINEAR_CONTINUITY_CLASSES
            and line.semantic not in _COLLINEAR_TRUNCATING_CLASSES
        ):
            continue
        a, b = _line_points(line)
        length = abs(b - a)
        if length <= 1e-9:
            continue
        if line.semantic in _COLLINEAR_TRUNCATING_CLASSES:
            # Rasterize long diagonals along their length, not their bounding box.
            steps = math.ceil(length / block_size)
            occupied = set()
            for k in range(steps + 1):
                p = a + (b - a) * (k / steps)
                occupied.add((math.floor(p.real / block_size), math.floor(p.imag / block_size)))
            for key in occupied:
                blockers[key].append((a, b))
            continue
        if line.semantic is None:
            if length > 45.0 + eps or (locked and i in locked):
                continue
            bridges.append(i)
        u = (b - a) / length
        lengths[i] = length
        tips[i, 0], tips[i, 1] = (a, -u), (b, u)
        if line.semantic is not None:
            index_tips(i)

    def neighbors(tip: tuple[int, int], *, bridge: bool):
        i, _ = tip
        p, u = tips[tip]
        ix, iy, angle = cell(p, u)
        cosine = math.cos(math.radians(1.5 if bridge else 1.0))
        for dx, dy, da in product((-1, 0, 1), repeat=3):
            for other in cells.get((ix + dx, iy + dy, (angle + da) % 120), ()):
                j, _ = other
                if i == j or working[i].is_dashed != working[j].is_dashed:
                    continue
                q, v = tips[other]
                alignment = (-v * u.conjugate()).real
                if alignment < cosine - 1e-12:
                    continue
                gap = (q - p) * u.conjugate()
                # Small overlaps are allowed, but a duplicate or nested stroke
                # does not extend the run on the requested side.
                if gap.real < -2.0 - eps or gap.real <= eps - min(lengths[i], lengths[j] * alignment):
                    continue
                if bridge:
                    if gap.real <= 4.0 + eps and abs(gap.imag) <= 1.5 + eps:
                        yield other
                elif abs(gap) <= 2.5 + eps and abs(gap.imag) <= 1.0 + eps:
                    yield other

    # Take evidence only from the original labels. Conflicting witnesses at
    # either end must not be resolved by iteration order or by a prior fill.
    filled = []
    for i in bridges:
        sides = [
            {lines[j].semantic for j, _ in neighbors((i, side), bridge=True)}
            for side in (0, 1)
        ]
        if len(sides[0]) == 1 and sides[0] == sides[1]:
            working[i] = copy(lines[i])
            working[i].semantic = next(iter(sides[0]))
            filled.append(i)
    for i in filled:
        index_tips(i)

    def blocked(p: complex, u: complex, q: complex) -> bool:
        if not blockers:
            return False
        ix, iy = math.floor(p.real / block_size), math.floor(p.imag / block_size)
        gap = ((q - p) * u.conjugate()).real
        for dx, dy in product((-1, 0, 1), repeat=2):
            for a, b in blockers.get((ix + dx, iy + dy), ()):
                start = (a - p) * u.conjugate()
                delta = (b - a) * u.conjugate()
                if abs(delta.imag) <= abs(delta) * math.sin(math.radians(15)) + eps:
                    continue
                fraction = -start.imag / delta.imag
                if -eps <= fraction <= 1.0 + eps:
                    crossing = start.real + fraction * delta.real
                    if min(0.0, gap) - 3.0 - eps <= crossing <= max(0.0, gap) + 3.0 + eps:
                        return True
        return False

    used: set[int] = set()
    removed: set[int] = set()
    for seed in sorted(lengths, key=lengths.__getitem__, reverse=True):
        source = working[seed]
        if seed in used or source.semantic is None:
            continue
        used.add(seed)
        members = [seed]
        ends = []
        for side in (0, 1):
            tip = (seed, side)
            origin, axis = tips[tip]
            while True:
                p, u = tips[tip]
                candidates = []
                for other in neighbors(tip, bridge=False):
                    j, _ = other
                    if j in used or working[j].semantic != source.semantic:
                        continue
                    q, v = tips[other]
                    # Also constrain the entire chain against the seed to
                    # prevent gradual turns or lateral drift across many joins.
                    if (-v * axis.conjugate()).real < math.cos(math.radians(1)) - 1e-12:
                        continue
                    if abs(((q - origin) * axis.conjugate()).imag) > 1.0 + eps or blocked(p, u, q):
                        continue
                    candidates.append((abs(q - p), other))
                if not candidates:
                    ends.append(p)
                    break
                _, (j, near) = min(candidates)
                members.append(j)
                used.add(j)
                tip = (j, 1 - near)
        if len(members) == 1:
            continue

        total = sum(lengths[j] for j in members)
        stroke = sum(lengths[j] * working[j].stroke_width for j in members) / total
        ink = [(lengths[j], working[j].ink_width) for j in members if working[j].ink_width is not None]
        first = min(members)
        working[first] = replace(
            source, x1=ends[0].real, y1=ends[0].imag, x2=ends[1].real, y2=ends[1].imag,
            confidence=max(working[j].confidence for j in members),
            stroke_width=stroke,
            ink_width=sum(w * value for w, value in ink) / sum(w for w, _ in ink) if ink else None,
        )
        removed.update(j for j in members if j != first)
    return [line for i, line in enumerate(working) if i not in removed]


def _normalise_axis_bubble_regions(
    regions: Sequence[Any] | None, *, indexed_circles: bool = False,
) -> tuple[tuple[float, float, float], ...]:
    """Normalize circle triples, legacy indexed circles and bounding boxes."""
    def coordinates(region: Any) -> Sequence[Any]:
        def get(key: str) -> Any:
            return region.get(key) if isinstance(region, Mapping) else getattr(region, key, None)

        radius = get("r") if get("r") is not None else get("radius")
        center = get("center")
        if radius is not None and get("cx") is not None and get("cy") is not None:
            return get("cx"), get("cy"), radius
        if radius is not None and isinstance(center, (tuple, list, np.ndarray)) and np.shape(center) == (2,):
            return center[0], center[1], radius
        if get("x0") is not None:
            return get("x0"), get("y0"), get("x1"), get("y1")
        if isinstance(region, (tuple, list)) or (isinstance(region, np.ndarray) and region.ndim == 1):
            return region[:3] if indexed_circles else region
        return ()

    result = []
    for region in (() if regions is None else regions):
        values = coordinates(region)
        if len(values) not in (3, 4) or not all(isinstance(v, Real) and math.isfinite(v) for v in values):
            continue
        if len(values) == 3:
            cx, cy, radius = map(float, values)
        else:
            x0, y0, x1, y1 = map(float, values)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            radius = max(abs(x1 - x0), abs(y1 - y0)) / 2
        if radius >= 0.0:
            result.append((cx, cy, radius))
    return tuple(result)


def _aligned_with_axis_bubble(
    line: LinePrimitive, bubbles: Sequence[tuple[float, float, float]],
) -> bool:
    if line.is_dashed:
        return True
    direction = _line_unit_direction(line)
    if direction is None:
        return False
    ux, uy = direction
    return any(
        abs(ux * (cy - line.y1) - uy * (cx - line.x1)) <= max(5.0, 0.35 * r)
        for cx, cy, r in bubbles
    )


def _grid_axis_clusters(out_lines: Sequence[LinePrimitive]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, line in enumerate(out_lines):
        if line.semantic != "grid":
            continue
        direction = _line_unit_direction(line)
        if direction is None:
            continue
        ux, uy = direction
        nx, ny = -uy, ux
        t0 = ux * float(line.x1) + uy * float(line.y1)
        t1 = ux * float(line.x2) + uy * float(line.y2)
        lo, hi = sorted((t0, t1))
        offset = nx * float(line.x1) + ny * float(line.y1)
        records.append(
            {
                "index": index,
                "line": line,
                "ux": ux,
                "uy": uy,
                "nx": nx,
                "ny": ny,
                "offset": offset,
                "lo": lo,
                "hi": hi,
            }
        )

    clusters: list[dict[str, Any]] = []
    # Fit short fragments in the longest stroke's coordinates. Comparing
    # their own projections magnifies small angle errors far from the origin.
    for record in sorted(records, key=lambda item: item["lo"] - item["hi"]):
        target = None
        for cluster in clusters:
            angle = abs(math.degrees(math.atan2(
                record["ux"] * cluster["uy"] - record["uy"] * cluster["ux"],
                abs(record["ux"] * cluster["ux"] + record["uy"] * cluster["uy"]),
            )))
            if angle > 1.2:
                continue
            a, b = _line_points(record["line"])
            unit = complex(cluster["ux"], cluster["uy"])
            mid = (a + b) * 0.5 * unit.conjugate()
            if abs(mid.imag - cluster["offset"]) <= 2.0:
                record["lo"], record["hi"] = sorted(((a * unit.conjugate()).real, (b * unit.conjugate()).real))
                target = cluster
                break
        if target is None:
            target = {
                "ux": record["ux"],
                "uy": record["uy"],
                "nx": record["nx"],
                "ny": record["ny"],
                "offset": record["offset"],
                "records": [],
            }
            clusters.append(target)
        target["records"].append(record)
    return clusters


@dataclass(frozen=True)
class _GridSpan:
    """One axis in a common local coordinate system, including gaps between dashes."""

    origin: complex
    unit: complex
    length: float
    indices: list[int]


def _grid_spans(cluster: dict[str, Any], max_gap: float) -> list[_GridSpan]:
    # A long stroke gives a more stable tangent than a short exterior dash.
    records = cluster["records"]
    longest = max(records, key=lambda r: r["hi"] - r["lo"])
    a, b = _line_points(longest["line"])
    unit = (b - a) / abs(b - a)
    intervals = []
    for record in records:
        p, q = _line_points(record["line"])
        lo, hi = sorted((((p - a) * unit.conjugate()).real, ((q - a) * unit.conjugate()).real))
        intervals.append((lo, hi, record["index"]))

    # Separate independent views on the same infinite line. Keep exterior
    # fragments within the dimension search window with their grid body.
    intervals.sort()
    start, stop, first = intervals[0]
    indices = [first]
    spans = []
    for lo, hi, index in intervals[1:]:
        if lo - stop > max(max_gap, 460.0):
            spans.append(_GridSpan(a + start * unit, unit, stop - start, indices))
            start, indices = lo, []
        stop = max(stop, hi)
        indices.append(index)
    spans.append(_GridSpan(a + start * unit, unit, stop - start, indices))
    return spans


def _recover_grid_heads(lines, bubbles, ink):
    """Look for missing hollow rims only on an established head row."""
    if ink is None or not bubbles:
        return bubbles
    h, w = ink.shape
    directions = np.exp(2j * np.pi * np.arange(48) / 48)
    recovered = list(bubbles)
    for group in _grid_axis_clusters(lines):
        for span in _grid_spans(group, 0):
            for origin, inward in ((span.origin, span.unit),
                                   (span.origin + span.length * span.unit, -span.unit)):
                candidates = []
                for x, y, r in bubbles:
                    z = (complex(x, y) - origin) * inward.conjugate()
                    if r > 0 and -7.5 * r <= z.real <= -0.55 * r and span.length >= 10 * r:
                        candidates.append((z, r))
                if len(candidates) < 2 or any(abs(z.imag) <= max(5, 0.35 * r) for z, r in candidates):
                    continue
                t, radius = np.median([(z.real, r) for z, r in candidates], axis=0)
                center = origin + t * inward
                radii = [0.65 * radius, radius - 2, radius - 1, radius, radius + 1, radius + 2]
                pts = center + directions[:, None] * radii
                x, y = np.rint(pts.real).astype(int), np.rint(pts.imag).astype(int)
                if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h:
                    continue
                hits = ink[y, x]
                if hits[:, 1:].any(axis=1).mean() >= 0.8 and hits[:, 0].mean() < 0.5:
                    recovered.append((center.real, center.imag, radius))
    return recovered


def _grid_family_support(lines, bubbles):
    """Keep unlabelled axes that terminate on the same bands as their peers."""
    spans = [span for group in _grid_axis_clusters(lines) for span in _grid_spans(group, 0)]
    supported = set()
    for span in spans:
        if any(_aligned_with_axis_bubble(lines[i], bubbles) for i in span.indices):
            supported.update(span.indices)
            continue
        # A head can be omitted entirely on an internal axis. Its body then
        # ends at both inner block boundaries, with no leaders to trim.
        u = span.unit.conjugate()
        heads = [(((complex(x, y) - span.origin) * u).real, r) for x, y, r in bubbles]
        if sum(abs(t + 11 * r) <= 0.4 * r for t, r in heads) >= 2 and sum(
            abs(t - span.length - 11 * r) <= 0.4 * r for t, r in heads
        ) >= 2:
            supported.update(span.indices)
            continue
        # In a rotated or cropped view only a few heads may be recovered.
        # Require a dense, repeated span reaching an exterior band. Parallel
        # facade strokes inside the building do not reach that band.
        if sum(math.dist((lines[i].x1, lines[i].y1), (lines[i].x2, lines[i].y2))
               for i in span.indices) < 0.9 * span.length:
            continue
        for t, r in heads:
            if span.length < 20 * r or min(abs(t + r), abs(t - span.length - r)) > 0.4 * r:
                continue
            peers = 0
            for other in spans:
                if other is span or abs((other.unit * u).imag) > 0.02:
                    continue
                a = (other.origin - span.origin) * u
                b = a + other.length * other.unit * u
                if abs(a.imag) > 2 * r and abs(min(a.real, b.real)) < 0.4 * r and (
                    abs(max(a.real, b.real) - span.length) < 0.4 * r
                ):
                    peers += 1
            if peers >= 2:
                supported.update(span.indices)
            break
    return supported


def _dimension_crossings(
    lines: Sequence[LinePrimitive], spans: Sequence[_GridSpan], long_threshold: float,
) -> list[list[float]]:
    """Find finite annotation crossings, counting each parallel axis only once."""
    cuts: list[list[float]] = [[] for _ in spans]
    annotations = [_line_points(line) for line in lines if line.semantic == "annotation"]
    if not annotations:
        return cuts
    a, b = np.asarray(annotations, dtype=complex).T
    delta = b - a
    lengths = np.abs(delta)
    short_hits: dict[int, list[tuple[int, float]]] = defaultdict(list)
    # Vectorize over annotations, keeping only the intersections for each span.
    for i, span in enumerate(spans):
        start = (a - span.origin) * span.unit.conjugate()
        step = delta * span.unit.conjugate()
        transverse = (lengths > 1e-9) & (abs(step.imag) >= (math.sin(math.radians(75)) - 1e-12) * lengths)
        hits = np.flatnonzero(transverse & (start.imag * (start.imag + step.imag) <= 1e-9))
        positions = start.real[hits] - start.imag[hits] * step.real[hits] / step.imag[hits]
        for j, t in zip(hits, positions, strict=True):
            if not 0 <= t <= span.length:
                continue
            if lengths[j] >= long_threshold - 1e-9:
                cuts[i].append(float(t))
            else:
                short_hits[j].append((i, float(t)))

    for hits in short_hits.values():
        if len(hits) < 3:
            continue
        angles = sorted(math.atan2(spans[i].unit.imag, spans[i].unit.real) % math.pi for i, _ in hits)
        angles.extend(angle + math.pi for angle in angles[:2])
        if any(angles[k + 2] - angles[k] <= math.radians(1.2) for k in range(len(hits))):
            for i, t in hits:
                cuts[i].append(t)
    return cuts


def _grid_envelope_crossings(lines, spans):
    """Finite transverse axes and long wall faces in each span's frame."""
    candidates = [
        _line_points(line) for line in lines if line.semantic in ("grid", "wall")
    ]
    if not candidates:
        return [[] for _ in spans]
    a, b = np.asarray(candidates, dtype=complex).T
    lengths = abs(b - a)
    result = []
    for span in spans:
        u = span.unit.conjugate()
        start = (a - span.origin) * u
        step = (b - a) * u
        mask = (lengths >= 80) & (abs(step.imag) >= 0.98 * lengths)
        hits = mask & (start.imag * (start.imag + step.imag) <= 0)
        positions = start.real[hits] - start.imag[hits] * step.real[hits] / step.imag[hits]
        result.append(positions.tolist())
    return result


def _witness_boundary(parallel, rim, sign, radius, distance):
    """Infer an asymmetric head block from repeated dimension witness tips."""
    if parallel is None:
        return None
    a, b = parallel
    left, right = sign * (a.real - rim), sign * (b.real - rim)
    start, stop = np.minimum(left, right), np.maximum(left, right)
    # The witnesses run inward from the dimension chain, stopping short
    # of the body. Short ticks and the axis itself cannot supply this vote.
    mask = ((start >= 0) & (stop - start >= 0.6 * radius)
            & (stop >= 6 * radius) & (stop <= 10.5 * radius))
    for tip in stop[mask]:
        group = mask & (abs(stop - tip) <= 0.15 * radius)
        if group.sum() < 3 or np.ptp(a.imag[group]) < 4 * radius:
            continue
        tip = float(np.median(stop[group]))
        # Prefer an observed break on a neighboring axis to a nominal
        # block length. Both ends of the break must lie on the same row.
        bodies = ((start - tip >= 0.5 * radius) & (start - tip <= 1.25 * radius)
                  & (stop - start >= 4 * radius))
        for j in np.flatnonzero(bodies):
            if np.min(abs(a.imag[group] - a.imag[j])) <= 0.2 * radius:
                return float(start[j])
        # A nearby transverse grid bounds the leader. Allow the standard
        # clearance between the witness tips and the first grid crossing.
        if 3 * radius <= distance - tip <= 3.5 * radius:
            return distance - 2.5 * radius
    return None


def _grid_inner_interval(
    span: _GridSpan, bubbles: Sequence[tuple[complex, float]], crossings: Sequence[float],
    intervals: Sequence[tuple[float, float]], envelope: Sequence[float],
    parallel: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Prefer a real break after the leader to an inferred CAD block boundary."""
    eps = 1e-9
    local = [((p - span.origin) * span.unit.conjugate(), r) for p, r in bubbles if r > 0]

    def options(end: float, sign: int) -> list[float]:
        # A dimension intersection can hide the first few radii of a leader.
        # An axis already starting well inside the sheet needs no trimming.
        nearby = [
            (p, r) for p, r in local
            if abs(p.imag) <= max(5.0, 0.35 * r) and 0.55 * r <= sign * (end - p.real) <= 7.5 * r
        ]
        if not nearby:
            return []
        bubble, r = min(nearby, key=lambda item: (abs(item[0].imag), abs(item[0].real - end)))
        rim = bubble.real + sign * r

        def valid(t):
            return eps < sign * (t - end) <= span.length - 80.0 + eps

        runs = sorted(tuple(sorted((sign * (a - rim), sign * (b - rim)))) for a, b in intervals)
        reach = runs[0][1]
        for start, stop in runs[1:]:
            if start - reach >= 3.0 - eps and r <= reach <= 11.5 * r:
                cut = rim + sign * reach
                if valid(cut):
                    return [cut]
            reach = max(reach, stop)

        dims = [t for t in crossings if valid(t) and 3.5 * r <= sign * (t - rim) <= 11.2 * r]
        if dims:
            return dims
        distance = min((sign * (t - rim) for t in envelope if sign * (t - rim) > 0), default=0.0)
        if distance < 5.8 * r:
            return []
        boundary = _witness_boundary(parallel, rim, sign, r, distance)
        if boundary is not None and valid(rim + sign * boundary):
            return [rim + sign * boundary]
        cut = rim + sign * (10.0 if distance >= 9.8 * r else 5.0) * r
        return [cut] if valid(cut) else []

    lower, upper = options(0.0, 1), options(span.length, -1)
    lo, hi = max(lower, default=0.0), min(upper, default=span.length)
    if hi - lo >= 80.0 - eps:
        return lo, hi
    # On short axes the search windows can overlap. A single shared rail
    # belongs to the nearer end. Otherwise seek the deepest compatible pair.
    if lower and upper and len(set(lower + upper)) == 1:
        return (lo, span.length) if lo < span.length - hi else (0.0, hi)
    upper.sort()
    best = (0.0, span.length)
    for left in lower:
        k = bisect_left(upper, left + 80.0 - eps)
        if k < len(upper) and upper[k] - left < best[1] - best[0]:
            best = (left, upper[k])
    return best


def _cut_grid_extensions_at_dimensions(
    lines: Sequence[LinePrimitive], clusters: Sequence[dict[str, Any]],
    bubbles: Sequence[tuple[complex, float]], long_threshold: float, max_gap: float,
    *, infer_heads: bool = True,
) -> Sequence[LinePrimitive]:
    spans = [span for cluster in clusters for span in _grid_spans(cluster, max_gap)]
    crossings = _dimension_crossings(lines, spans, long_threshold)
    envelopes = _grid_envelope_crossings(lines, spans) if infer_heads else [[] for _ in spans]
    witnesses = [_line_points(line) for line in lines
                 if infer_heads and line.semantic in (None, "annotation")]
    if witnesses:
        a, b = np.asarray(witnesses, dtype=complex).T
        delta = b - a
        origins = a
    pieces: dict[int, list[LinePrimitive]] = {}
    for span, cuts, envelope in zip(spans, crossings, envelopes, strict=True):
        projected = {}
        for index in span.indices:
            a, b = _line_points(lines[index])
            start = ((a - span.origin) * span.unit.conjugate()).real
            stop = ((b - span.origin) * span.unit.conjugate()).real
            projected[index] = (start, stop)
        parallel = None
        if witnesses and envelope:
            u = span.unit.conjugate()
            mask = abs((delta * u).imag) <= 2.0
            starts = (origins[mask] - span.origin) * u
            parallel = starts, starts + delta[mask] * u
        lo, hi = _grid_inner_interval(span, bubbles, cuts, list(projected.values()), envelope, parallel)
        if lo == 0.0 and hi == span.length:
            continue
        # A nominal cut can fall in a real gap. Preserve both ink endpoints.
        inner_start, inner_end = hi, lo
        for start, stop in projected.values():
            left, right = sorted((start, stop))
            if min(right, hi) > max(left, lo) + 1e-9:
                inner_start = min(inner_start, max(left, lo))
                inner_end = max(inner_end, min(right, hi))
        if inner_end - inner_start < 80.0 - 1e-9:
            continue
        for index, (start, stop) in projected.items():
            line = lines[index]
            a, b = _line_points(line)
            step = stop - start
            if abs(step) <= 1e-9:
                continue
            # Fractions keep source order even when the dash runs backwards.
            bounds = [0.0, 1.0]
            for cut in (lo, hi):
                f = (cut - start) / step
                if 1e-9 < f < 1.0 - 1e-9:
                    bounds.append(f)
            bounds.sort()
            if len(bounds) == 2:
                if not lo <= start + step / 2 <= hi:
                    pieces[index] = [replace(line, semantic="annotation")]
                continue
            pieces[index] = []
            for left, right in pairwise(bounds):
                p, q = a + left * (b - a), a + right * (b - a)
                inside = lo <= start + step * (left + right) / 2 <= hi
                pieces[index].append(replace(
                    line, x1=p.real, y1=p.imag, x2=q.real, y2=q.imag,
                    semantic="grid" if inside else "annotation",
                ))
    if not pieces:
        return lines
    return [piece for i, line in enumerate(lines) for piece in pieces.get(i, (line,))]


def _merge_collinear_grid_lines(
    out_lines: Sequence[LinePrimitive], width: float, height: float,
    axis_bubble_regions: Sequence[Any] = (),
    *, infer_heads: bool = True,
) -> list[LinePrimitive]:
    """Trim dimension extensions, then merge short, same-axis grid fragments.

    The input is never mutated.  A merged replacement occupies the position of
    the first source fragment, and all non-grid objects retain their original
    order and object values.
    """
    max_gap = max(140.0, 0.06 * max(float(width), float(height)))
    clusters = _grid_axis_clusters(out_lines)
    bubbles = [(complex(cx, cy), r) for cx, cy, r in _normalise_axis_bubble_regions(axis_bubble_regions)]
    if bubbles and clusters:
        trimmed = _cut_grid_extensions_at_dimensions(
            out_lines, clusters, bubbles, 0.25 * min(width, height), max_gap, infer_heads=infer_heads
        )
        if trimmed is not out_lines:
            out_lines = trimmed
            clusters = _grid_axis_clusters(out_lines)
    if not any(len(cluster["records"]) > 1 for cluster in clusters):
        return list(out_lines)

    blockers = [line for line in out_lines if line.semantic not in (None, "grid")]

    def blocked_gap(cluster: dict[str, Any], start: float, end: float) -> bool:
        if end <= start:
            return False
        ux, uy = cluster["ux"], cluster["uy"]
        nx, ny = cluster["nx"], cluster["ny"]
        offset = cluster["offset"]
        for line in blockers:
            direction = _line_unit_direction(line)
            if direction is None:
                continue
            vx, vy = direction
            angle = abs(math.degrees(math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)))
            if angle > 3.0:
                continue
            line_offset = nx * float(line.x1) + ny * float(line.y1)
            if abs(line_offset - offset) > 3.0:
                continue
            a = ux * float(line.x1) + uy * float(line.y1)
            b = ux * float(line.x2) + uy * float(line.y2)
            line_lo, line_hi = sorted((a, b))
            if min(end, line_hi) - max(start, line_lo) > 1e-9:
                return True
        return False

    replacements: dict[int, LinePrimitive] = {}
    removed: set[int] = set()
    for cluster in clusters:
        ordered = sorted(cluster["records"], key=lambda item: (item["lo"], item["hi"], item["index"]))
        if len(ordered) < 2:
            continue
        groups: list[list[dict[str, Any]]] = []
        current = [ordered[0]]
        current_end = ordered[0]["hi"]
        for record in ordered[1:]:
            gap = record["lo"] - current_end
            if gap <= max_gap and not blocked_gap(cluster, current_end, record["lo"]):
                current.append(record)
                current_end = max(current_end, record["hi"])
            else:
                groups.append(current)
                current = [record]
                current_end = record["hi"]
        groups.append(current)

        for group in groups:
            if len(group) < 2:
                continue
            first = min(group, key=lambda item: item["index"])
            start = min(item["lo"] for item in group)
            end = max(item["hi"] for item in group)
            ux, uy = cluster["ux"], cluster["uy"]
            nx, ny = cluster["nx"], cluster["ny"]
            offset = cluster["offset"]
            merged = LinePrimitive(
                nx * offset + ux * start,
                ny * offset + uy * start,
                nx * offset + ux * end,
                ny * offset + uy * end,
                semantic="grid",
                confidence=float(first["line"].confidence),
                stroke_width=float(first["line"].stroke_width),
                is_dashed=True,
                ink_width=first["line"].ink_width,
            )
            replacements[first["index"]] = merged
            removed.update(item["index"] for item in group if item is not first)

    if not replacements:
        return list(out_lines)
    return [
        replacements.get(index, line)
        for index, line in enumerate(out_lines)
        if index not in removed
    ]


def _closed_component_count(primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive]) -> int:
    """Count closed line/ring components among a class's primitives."""
    if not primitives:
        return 0
    endpoints: list[tuple[tuple[float, float], ...]] = []
    for primitive in primitives:
        if isinstance(primitive, CirclePrimitive):
            endpoints.append(((float(primitive.cx), float(primitive.cy)),))
        else:
            endpoints.append(
                (
                    (float(primitive.x1), float(primitive.y1)),
                    (float(primitive.x2), float(primitive.y2)),
                )
            )
    scale_values = []
    for primitive in primitives:
        if isinstance(primitive, CirclePrimitive):
            scale_values.append(2.0 * math.pi * abs(float(primitive.r)))
        else:
            scale_values.append(
                math.hypot(float(primitive.x2) - float(primitive.x1), float(primitive.y2) - float(primitive.y1))
            )
    nonzero = [value for value in scale_values if value > 1e-6]
    tolerance = max(2.0, min(10.0, 0.04 * (float(np.median(nonzero)) if nonzero else 1.0)))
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

    for left in range(len(primitives)):
        for right in range(left + 1, len(primitives)):
            if any(
                math.hypot(a[0] - b[0], a[1] - b[1]) <= tolerance
                for a in endpoints[left]
                for b in endpoints[right]
            ):
                union(left, right)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(primitives)):
        groups[find(index)].append(index)
    closed = 0
    for members in groups.values():
        if any(isinstance(primitives[index], CirclePrimitive) for index in members):
            closed += 1
            continue
        if len(members) < 3:
            continue
        nodes: list[tuple[float, float]] = []
        degrees: list[int] = []
        for index in members:
            for point in endpoints[index]:
                node = next(
                    (node_index for node_index, existing in enumerate(nodes)
                     if math.hypot(point[0] - existing[0], point[1] - existing[1]) <= tolerance),
                    None,
                )
                if node is None:
                    nodes.append(point)
                    degrees.append(1)
                else:
                    degrees[node] += 1
        if len(nodes) >= 3 and min(degrees, default=0) >= 2:
            closed += 1
    return closed


def _parking_row_evidence(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    regions: Sequence[Any] = (),
) -> bool:
    boxes: list[tuple[float, float, float, float]] = []
    for region in regions or ():
        try:
            values = tuple(float(value) for value in region[:4])
        except (TypeError, ValueError, IndexError):
            continue
        if len(values) == 4:
            boxes.append(values)
    if len(boxes) >= 3:
        centers = [((left + right) * 0.5, (top + bottom) * 0.5) for left, top, right, bottom in boxes]
        for i, (x, y) in enumerate(centers):
            horizontal = [
                (other_x, other_y) for j, (other_x, other_y) in enumerate(centers)
                if i != j and abs(other_y - y) <= max(12.0, 0.22 * max(abs(other_x - x), 1.0))
            ]
            if len(horizontal) >= 2 and max(item[0] for item in horizontal) - min(item[0] for item in horizontal) >= 20.0:
                return True
            vertical = [
                (other_x, other_y) for j, (other_x, other_y) in enumerate(centers)
                if i != j and abs(other_x - x) <= max(12.0, 0.22 * max(abs(other_y - y), 1.0))
            ]
            if len(vertical) >= 2 and max(item[1] for item in vertical) - min(item[1] for item in vertical) >= 20.0:
                return True

    points: list[tuple[float, float]] = []
    for primitive in primitives:
        if isinstance(primitive, CirclePrimitive):
            points.append((float(primitive.cx), float(primitive.cy)))
        elif isinstance(primitive, ArcPrimitive):
            points.append((float(primitive.cx), float(primitive.cy)))
        else:
            points.append(((float(primitive.x1) + float(primitive.x2)) * 0.5,
                           (float(primitive.y1) + float(primitive.y2)) * 0.5))
    for i, (x, y) in enumerate(points):
        horizontal = [other_x for j, (other_x, other_y) in enumerate(points)
                      if j != i and abs(other_y - y) <= 18.0]
        if len(horizontal) >= 2 and max(horizontal) - min(horizontal) >= 20.0:
            return True
        vertical = [other_y for j, (other_x, other_y) in enumerate(points)
                    if j != i and abs(other_x - x) <= 18.0]
        if len(vertical) >= 2 and max(vertical) - min(vertical) >= 20.0:
            return True
    return False


def _solid_column_node(
    primitive: LinePrimitive | ArcPrimitive | CirclePrimitive,
    artifacts: PreprocessArtifacts | None,
    column_nodes: Sequence[tuple[float, float, float]],
) -> bool:
    if isinstance(primitive, CirclePrimitive):
        # _round_columns registers the circle itself, even for a hollow ring.
        own_node = (primitive.cx, primitive.cy, primitive.r)
        column_nodes = [node for node in column_nodes if node != own_node]
    if _near_column_node(primitive, list(column_nodes)):
        return True
    mask = getattr(artifacts, "ink_mask", None) if artifacts is not None else None
    if mask is None:
        return False
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        return False
    if isinstance(primitive, CirclePrimitive):
        cx, cy, radius = float(primitive.cx), float(primitive.cy), abs(float(primitive.r))
        x0, x1 = int(math.floor(cx - radius)), int(math.ceil(cx + radius)) + 1
        y0, y1 = int(math.floor(cy - radius)), int(math.ceil(cy + radius)) + 1
    else:
        x0 = int(math.floor(min(float(primitive.x1), float(primitive.x2))))
        x1 = int(math.ceil(max(float(primitive.x1), float(primitive.x2)))) + 1
        y0 = int(math.floor(min(float(primitive.y1), float(primitive.y2))))
        y1 = int(math.ceil(max(float(primitive.y1), float(primitive.y2)))) + 1
        padding = max(3, int(round(0.04 * max(x1 - x0, y1 - y0, 1))))
        x0 -= padding
        x1 += padding
        y0 -= padding
        y1 += padding
    x0, x1 = max(0, x0), min(mask.shape[1], x1)
    y0, y1 = max(0, y0), min(mask.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return False
    patch = mask[y0:y1, x0:x1]
    return patch.size >= 9 and float(patch.mean()) >= 0.62


def _explicitly_restricted_classes(context: DrawingContext) -> set[str]:
    notes = str(getattr(context, "notes", "") or "")
    if "restricted_to=" in notes:
        return set(context.allowed_semantics) & TARGET_SEMANTIC_SET
    discipline = (context.discipline or "").strip().lower()
    default = set(TARGET_SEMANTIC_SET)
    if discipline in {"architectural", "architecture", "arch"}:
        default -= STRUCTURAL_ONLY_CLASSES
    elif discipline in {"structural", "structure", "struct"}:
        default -= ARCHITECTURAL_ONLY_CLASSES
    supplied = set(context.allowed_semantics) & TARGET_SEMANTIC_SET
    return supplied if supplied != default else set()


def _has_nearby_rebar_spec(
    primitives: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    texts: Sequence[TextPrimitive],
) -> bool:
    lines = [
        _build_line_info(i, primitive)
        for i, primitive in enumerate(primitives)
        if isinstance(primitive, LinePrimitive)
    ]
    return any(
        _dist_segment_to_text(line, text) <= 140.0
        for text in texts
        if _REBAR.search(unicodedata.normalize("NFKC", text.content or "").upper().replace("−", "-"))
        for line in lines
    )


def _clear_low_support_full_sheet_noise(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    texts: Sequence[TextPrimitive],
    *,
    profile: Any,
    context: DrawingContext,
    analysis_mode: str,
    verified_door_count: int,
    artifacts: PreprocessArtifacts | None,
    column_nodes: Sequence[tuple[float, float, float]],
    parking_regions: Sequence[Any] = (),
    preserved_primitives: set[int] | None = None,
) -> None:
    if not profile.is_full_sheet or isinstance(context, CalibratedDrawingContext):
        return
    restricted = _explicitly_restricted_classes(context)
    preserved = preserved_primitives or set()
    # Recovering geometry alone does not establish support for these labels.
    # Keep explicitly recovered steel columns so upstream structural tests stay intact.
    low_support_classes = ("parking_space", "rebar", "steel_beam")
    all_primitives = [*lines, *arcs, *circles]
    class_primitives = {
        name: [primitive for primitive in all_primitives if primitive.semantic == name]
        for name in (*low_support_classes, "steel_column", "concrete_column")
    }

    def clear(name: str) -> None:
        if name in restricted:
            return
        for primitive in class_primitives[name]:
            if name in low_support_classes or id(primitive) not in preserved:
                primitive.semantic = None

    parking_count = len(class_primitives["parking_space"])
    if parking_count < 8 and not _parking_row_evidence(class_primitives["parking_space"], parking_regions):
        clear("parking_space")
    rebar = class_primitives["rebar"]
    if 0 < len(rebar) <= 8 and (
        profile.rebar_spec_count == 0 or not _has_nearby_rebar_spec(rebar, texts)
    ):
        clear("rebar")

    steel_beam_label = re.compile(r"G[XK]?L\s*[-]?\s*\d", re.IGNORECASE)
    steel_column_label = re.compile(r"GK?Z\s*[-]?\s*\d", re.IGNORECASE)
    has_steel_beam_label = any(steel_beam_label.search(text.content or "") for text in texts)
    has_steel_column_label = any(steel_column_label.search(text.content or "") for text in texts)
    if len(class_primitives["steel_beam"]) <= 4 and not has_steel_beam_label:
        clear("steel_beam")
    if (
        len(class_primitives["steel_column"]) <= 4
        and not has_steel_column_label
        and _closed_component_count(class_primitives["steel_column"]) < 2
    ):
        clear("steel_column")

    if (
        analysis_mode == "architectural"
        and verified_door_count >= 5
        and len(class_primitives["concrete_column"]) == 1
        and not any(
            re.search(r"(?:KZ|Z)(?:\s*[-]?\s*\d+)?\b", text.content or "", re.IGNORECASE)
            for text in texts
        )
        and not _solid_column_node(class_primitives["concrete_column"][0], artifacts, column_nodes)
    ):
        clear("concrete_column")


def _near_column_node(
    primitive: LinePrimitive | ArcPrimitive | CirclePrimitive,
    column_nodes: list[tuple[float, float, float]],
) -> bool:
    if not column_nodes:
        return False
    if isinstance(primitive, CirclePrimitive):
        px, py = float(primitive.cx), float(primitive.cy)
        distance = lambda cx, cy: math.hypot(px - cx, py - cy)
    elif isinstance(primitive, ArcPrimitive):
        info = _build_arc_info(0, primitive)
        px, py = info.cx, info.cy
        distance = lambda cx, cy: math.hypot(px - cx, py - cy)
    else:
        line = _build_line_info(0, primitive)
        distance = lambda cx, cy: _point_to_segment_dist(cx, cy, line)
    return any(distance(cx, cy) <= max(12.0, 1.8 * float(radius)) for cx, cy, radius in column_nodes)


def _arc_pair_closes_ring(first: ArcPrimitive, second: ArcPrimitive) -> bool:
    a = _build_arc_info(0, first)
    b = _build_arc_info(0, second)
    radius = max(1.0, min(a.r, b.r))
    center_tol = max(5.0, 0.12 * radius)
    endpoint_tol = max(5.0, 0.12 * radius)
    if math.hypot(a.cx - b.cx, a.cy - b.cy) > center_tol or abs(a.r - b.r) > center_tol:
        return False
    direct = max(_dist(a.x1, a.y1, b.x1, b.y1), _dist(a.x2, a.y2, b.x2, b.y2))
    crossed = max(_dist(a.x1, a.y1, b.x2, b.y2), _dist(a.x2, a.y2, b.x1, b.y1))
    return min(direct, crossed) <= endpoint_tol


def _filter_isolated_column_claims(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    *,
    grid_annotation_lines: set[int],
    grid_annotation_arcs: set[int],
    grid_annotation_circles: set[int],
    drain_lines: set[int],
    drain_arcs: set[int],
    drain_circles: set[int],
    fixture_lines: set[int],
    fixture_arcs: set[int],
    fixture_circles: set[int],
    column_nodes: list[tuple[float, float, float]],
) -> None:
    """Remove only isolated line fragments from the architectural full-sheet guard."""
    candidate_lines = [
        i
        for i, primitive in enumerate(lines)
        if primitive.semantic == "concrete_column"
        and i not in grid_annotation_lines
        and i not in drain_lines
        and i not in fixture_lines
    ]
    if candidate_lines:
        infos = {i: _build_line_info(i, lines[i]) for i in candidate_lines}
        components: list[set[int]] = []
        remaining = set(candidate_lines)
        while remaining:
            root = remaining.pop()
            component = {root}
            queue = [root]
            while queue:
                current = queue.pop()
                first = infos[current]
                linked = set()
                for other in remaining:
                    second = infos[other]
                    tolerance = max(6.0, min(12.0, 0.04 * min(first.length, second.length)))
                    endpoint_distance = min(
                        _dist(first.x1, first.y1, second.x1, second.y1),
                        _dist(first.x1, first.y1, second.x2, second.y2),
                        _dist(first.x2, first.y2, second.x1, second.y1),
                        _dist(first.x2, first.y2, second.x2, second.y2),
                    )
                    if endpoint_distance <= tolerance:
                        linked.add(other)
                remaining -= linked
                component.update(linked)
                queue.extend(linked)
            components.append(component)

        keep_lines = {
            i
            for component in components
            if len(component) >= 3
            for i in component
        }
        keep_lines.update(
            i for i in candidate_lines if _near_column_node(lines[i], column_nodes)
        )
        for i in candidate_lines:
            if i not in keep_lines:
                lines[i].semantic = None

    candidate_arcs = [
        i
        for i, primitive in enumerate(arcs)
        if primitive.semantic == "concrete_column"
        and i not in grid_annotation_arcs
        and i not in drain_arcs
        and i not in fixture_arcs
    ]
    keep_arcs = {
        i
        for i in candidate_arcs
        if _near_column_node(arcs[i], column_nodes)
    }
    for first_pos, first_idx in enumerate(candidate_arcs):
        for second_idx in candidate_arcs[first_pos + 1 :]:
            if _arc_pair_closes_ring(arcs[first_idx], arcs[second_idx]):
                keep_arcs.update((first_idx, second_idx))
    for i in candidate_arcs:
        if i not in keep_arcs:
            arcs[i].semantic = None

    # A circular column is a complete primitive and is retained independently
    # of the number of line-based columns on the sheet.
    for i, primitive in enumerate(circles):
        if primitive.semantic != "concrete_column":
            continue
        if i in grid_annotation_circles or i in drain_circles or i in fixture_circles:
            primitive.semantic = None


_COLUMN_NUMBER = re.compile(r"(?<![A-Z])(?:KZ|GZ|AZ|XZ|YBZ|Z)\s*[-_]?\s*\d+", re.I)


def _unlabelled_round_columns(circles, labels, texts) -> set[int]:
    callouts = [
        point for text in texts
        if _COLUMN_NUMBER.search(unicodedata.normalize("NFKC", text.content))
        for point in _text_anchor_and_center(text)
    ]
    return {
        i for i, label in labels.items()
        if label == "concrete_column" and circles[i].r > 0
        and not any(math.hypot(x - circles[i].cx, y - circles[i].cy) <= max(24.0, 3 * circles[i].r)
                    for x, y in callouts)
    }


def _seated_tables(furniture, candidates, lines, arcs, circles) -> set[int]:
    tables = [i for i in candidates if furniture.circle_labels.get(i) == "table"]
    if not tables:
        return set()
    seats = [
        primitives[i]
        for primitives, labels in ((lines, furniture.line_labels), (arcs, furniture.arc_labels),
                                   (circles, furniture.circle_labels))
        for i, label in labels.items() if label == "chair" and 0 <= i < len(primitives)
    ]
    seats.extend(p for p in chain(furniture.recovered_lines, furniture.recovered_arcs) if p.semantic == "chair")
    centers = [
        (p.cx, p.cy) if isinstance(p, CirclePrimitive) else ((p.x1 + p.x2) / 2, (p.y1 + p.y2) / 2)
        for p in seats
    ]
    return {
        i for i in tables
        if sum(math.hypot(x - circles[i].cx, y - circles[i].cy) <= 2.2 * circles[i].r
               for x, y in centers) >= 3
    }


def _finish_line_geometry(lines, ink, gray, *, allow_wall):
    """Finish projected rails after all source-indexed semantic claims."""
    if ink is None or np.ndim(ink) != 2 or not lines:
        return lines
    out = restore_straight_runs(lines, ink)
    use_gray = gray is not None and np.shape(gray) == np.shape(ink)
    if use_gray:
        out = snap_glass_jambs(out, gray)
    out = extend_supported_tips(out, ink)
    if use_gray and allow_wall:
        out = resolve_grid_overprints(out, gray)
    out = align_drafting_runs(out, ink)
    out = straighten_junction_tips(out, ink)
    return restore_glass_panes(out, gray) if use_gray else out


def classify_semantics(
    lines: list[LinePrimitive],
    arcs: list[ArcPrimitive],
    circles: list[CirclePrimitive],
    texts: list[TextPrimitive],
    context: DrawingContext,
    artifacts: PreprocessArtifacts | None = None,
    vlm_config: IntranetVLMConfig | None = None,
    *,
    frameset: FrameSet | None = None,
    oof_exclude_id: str | None = None,
    enable_primitive_ml: bool = True,
) -> tuple[list[LinePrimitive], list[ArcPrimitive], list[CirclePrimitive]]:
    """Classify copies in priority order. Only an explicit fold selects OOF inference.

    CalibratedDrawingContext supplies presence probability and expected F1
    per class for optional marginal gating on full sheets.
    """
    out_lines = [replace(ln, semantic=None) for ln in lines]
    out_arcs = [replace(ar, semantic=None) for ar in arcs]
    out_circles = [replace(ci, semantic=None) for ci in circles]
    if artifacts is None and not out_lines and not out_arcs and not out_circles:
        return out_lines, out_arcs, out_circles

    width, height = context.width, context.height
    if frameset is None:
        frameset = estimate_drawing_frames(
            out_lines,
            out_arcs,
            out_circles,
            width=int(width),
            height=int(height),
            ink_mask=artifacts.ink_mask if artifacts is not None else None,
        )
    allowed = _effective_allowed_semantics(context)
    valid = allowed | {GENERAL_ANNOTATION_CLASS}
    line_sem: dict[int, str] = {}
    arc_sem: dict[int, str] = {}
    circle_sem: dict[int, str] = {}
    pre_split_locked_sources = _lock_frame_and_title_block(
        [_build_line_info(i, ln) for i, ln in enumerate(out_lines)], width, height
    )

    grid_res = detect_grid_and_annotations(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        frameset,
        artifacts=artifacts,
        context=context,
        allowed_semantics=allowed,
    )
    line_splits = getattr(grid_res, "line_splits", ()) or ()
    out_lines, split_sources, split_source_to_output = split_line_primitives(out_lines, line_splits)

    has_line_splits = bool(line_splits)

    def remap_line_indices(indices: Any, semantic: str | None = None) -> set[int]:
        return {
            output_index
            for source_index in (indices or ())
            for output_index in split_source_to_output.get(int(source_index), ())
            if semantic is None or not has_line_splits or out_lines[output_index].semantic == semantic
        }

    def remap_line_mapping(mapping: Any) -> dict[int, str]:
        remapped: dict[int, str] = {}
        for source_index, label in (mapping or {}).items():
            for output_index in split_source_to_output.get(int(source_index), ()):
                remapped[output_index] = label
        return remapped

    grid_line_indices = remap_line_indices(
        getattr(grid_res, "grid_line_indices", ()), "grid"
    )
    annotation_line_indices = remap_line_indices(
        getattr(grid_res, "annotation_line_indices", ()), "annotation"
    )
    beam_overlap_candidates = remap_line_indices(
        getattr(grid_res, "beam_overlap_candidates", ()), "grid"
    )
    grid_line_confidence = {
        output_index: float(getattr(grid_res, "grid_line_confidence", {}).get(source_index, 0.0))
        for source_index in (getattr(grid_res, "grid_line_confidence", {}) or {})
        for output_index in split_source_to_output.get(int(source_index), ())
        if not has_line_splits or out_lines[output_index].semantic == "grid"
    }
    protected_arc_indices = {int(i) for i in (getattr(grid_res, "protected_arc_indices", ()) or ())}
    protected_circle_indices = {int(i) for i in (getattr(grid_res, "protected_circle_indices", ()) or ())}
    axis_bubble_regions = getattr(grid_res, "axis_bubble_regions", None)
    structural_bubbles = _normalise_axis_bubble_regions(
        getattr(grid_res, "axis_bubbles", ()) if axis_bubble_regions is None else axis_bubble_regions,
        indexed_circles=axis_bubble_regions is None,
    )

    line_infos = [_build_line_info(i, ln) for i, ln in enumerate(out_lines)]
    locked = _lock_frame_and_title_block(line_infos, width, height)
    locked.update(remap_line_indices(pre_split_locked_sources))

    # The label maps are also the assigned-index sets. Keep primitives in sync
    # because downstream geometric tests consult previously verified objects.
    def claim(
        line_labels: Mapping[int, str],
        arc_labels: Mapping[int, str],
        circle_labels: Mapping[int, str],
    ) -> None:
        for i, label in line_labels.items():
            if 0 <= i < len(out_lines) and i not in locked and i not in line_sem and label in valid:
                line_sem[i] = out_lines[i].semantic = label
        for i, label in arc_labels.items():
            if 0 <= i < len(out_arcs) and i not in arc_sem and label in valid:
                arc_sem[i] = out_arcs[i].semantic = label
        for i, label in circle_labels.items():
            if 0 <= i < len(out_circles) and i not in circle_sem and label in valid:
                circle_sem[i] = out_circles[i].semantic = label

    claim(
        dict.fromkeys(annotation_line_indices, GENERAL_ANNOTATION_CLASS),
        dict.fromkeys(getattr(grid_res, "annotation_arc_indices", ()), GENERAL_ANNOTATION_CLASS),
        dict.fromkeys(getattr(grid_res, "annotation_circle_indices", ()), GENERAL_ANNOTATION_CLASS),
    )
    claim(
        dict.fromkeys(grid_line_indices, "grid"),
        {},
        dict.fromkeys(getattr(grid_res, "grid_circle_indices", ()), "grid"),
    )

    # Axis circles and arc callouts are annotation-owned regardless of which
    # detector happens to run next.  They remain protected through ML too.
    claim(
        {},
        dict.fromkeys(protected_arc_indices, GENERAL_ANNOTATION_CLASS),
        dict.fromkeys(protected_circle_indices, GENERAL_ANNOTATION_CLASS),
    )

    door_res = detect_doors(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        frameset,
        artifacts=artifacts,
        blocked_line_indices=locked | line_sem.keys(),
        allowed_semantics=allowed,
    )
    claim(door_res.line_labels, door_res.arc_labels, {})
    verified_door_count = int(getattr(door_res, "verified_door_count", 0))

    # Probe-capable detectors provide inexpensive, non-owning evidence before
    # the discipline profile is finalized.  Old detectors and bare mocks are
    # intentionally skipped by the signature compatibility helper.
    probe_evidence: dict[str, Any] = {}
    protected_regions: list[Any] = []

    def collect_probe(result: Any) -> None:
        if result is None:
            return

        def add_regions(regions: Any) -> None:
            for region in regions or ():
                try:
                    values = tuple(region)
                except TypeError:
                    continue
                if len(values) == 4:
                    region = (*values, "protected")
                elif len(values) != 5:
                    continue
                else:
                    region = values
                if region not in protected_regions:
                    protected_regions.append(region)

        for field in ("probe_evidence", "probe_scores", "evidence"):
            values = getattr(result, field, None)
            if isinstance(values, Mapping):
                for key, value in values.items():
                    try:
                        numeric = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(numeric):
                        probe_evidence[key] = numeric
        regions = getattr(result, "protected_regions", ())
        add_regions(regions)
        region_values: dict[str, tuple[Any, ...]] = {}
        for field in ("fixture_regions", "furniture_regions", "fixture_boxes", "furniture_boxes"):
            try:
                values = tuple(getattr(result, field, ()) or ())
            except TypeError:
                values = ()
            region_values[field] = values
            add_regions(values)
        parking_evidence = getattr(result, "parking_evidence", ())
        if parking_evidence:
            for name, score in parking_evidence:
                try:
                    score_value = float(score)
                    key = str(name)
                    probe_evidence[key] = max(score_value, float(probe_evidence.get(key, 0.0)))
                    if key.startswith("parking") or key in {"repeated_dividers", "parking_number"}:
                        probe_evidence["parking"] = max(score_value, float(probe_evidence.get("parking", 0.0)))
                except (TypeError, ValueError):
                    continue
        def count_boxes(field: str) -> tuple[Any, ...]:
            try:
                return tuple(getattr(result, field, ()) or ())
            except TypeError:
                return ()

        fixture_regions = region_values.get("fixture_regions", ())
        furniture_regions = region_values.get("furniture_regions", ())
        stair_boxes = count_boxes("stair_boxes")
        elevator_boxes = count_boxes("elevator_boxes")
        if stair_boxes:
            probe_evidence["stairs"] = max(
                float(probe_evidence.get("stairs", 0.0)), min(1.0, len(stair_boxes) / 2.0)
            )
        if elevator_boxes:
            probe_evidence["elevator"] = max(
                float(probe_evidence.get("elevator", 0.0)), min(1.0, len(elevator_boxes) / 2.0)
            )
        if fixture_regions:
            probe_evidence["plumbing"] = max(
                float(probe_evidence.get("plumbing", 0.0)), min(1.0, len(fixture_regions) / 4.0)
            )
        if furniture_regions:
            probe_evidence["furniture"] = max(
                float(probe_evidence.get("furniture", 0.0)), min(1.0, len(furniture_regions) / 4.0)
            )

    probe_common = dict(
        artifacts=artifacts,
        blocked_line_indices=locked | line_sem.keys(),
        allowed_semantics=allowed,
        verified_door_count=verified_door_count,
    )
    if _supports_keyword(detect_circulation_and_misc, "probe", explicit_only=True):
        collect_probe(
            detect_circulation_and_misc(
                out_lines,
                out_arcs,
                out_circles,
                texts,
                frameset,
                blocked_circle_indices=set(circle_sem),
                **probe_common,
                probe=True,
            )
        )
    if _supports_keyword(detect_plumbing_fixtures, "probe", explicit_only=True):
        collect_probe(
            detect_plumbing_fixtures(
                out_lines,
                out_arcs,
                out_circles,
                texts,
                frameset,
                **probe_common,
                probe=True,
            )
        )
    if _supports_keyword(detect_furniture, "probe", explicit_only=True):
        collect_probe(
            detect_furniture(
                out_lines,
                out_arcs,
                out_circles,
                texts,
                frameset,
                blocked_circle_indices=set(circle_sem),
                **probe_common,
                probe=True,
            )
        )
    profile = profile_drawing(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        context,
        artifacts=artifacts,
        verified_door_count=verified_door_count,
        evidence=probe_evidence,
    )
    structural_mode = profile.structural_mode
    analysis_mode = getattr(profile, "mode", "structural" if structural_mode else "architectural")
    structural_callout_count = (
        int(getattr(profile, "beam_label_count", 0))
        + int(getattr(profile, "foundation_label_count", 0))
        + int(getattr(profile, "rebar_spec_count", 0))
    )
    max_stray_doors = 5 if structural_callout_count >= 12 else 3
    if analysis_mode == "structural" and 0 < verified_door_count <= max_stray_doors:
        provisional_doors = {
            "single_leaf_door",
            "double_leaf_door",
            "unequal_leaf_double_door",
            "other_door",
        }
        for labels, primitives in ((line_sem, out_lines), (arc_sem, out_arcs)):
            for index, label in tuple(labels.items()):
                if label in provisional_doors:
                    del labels[index]
                    primitives[index].semantic = None
        verified_door_count = 0
    if analysis_mode == "hybrid":
        # A hybrid profile owns both channels.  Preserve the caller's explicit
        # class restriction while avoiding the discipline shortcut that would
        # otherwise remove one side before the profile is known.
        allowed = set(context.allowed_semantics) & TARGET_SEMANTIC_SET
        valid = allowed | {GENERAL_ANNOTATION_CLASS}
    if analysis_mode == "structural" or structural_mode:
        # Legacy profiles can set structural_mode independently of mode.
        allowed.difference_update(_STRUCTURAL_DENY_CLASSES)
        valid.difference_update(_STRUCTURAL_DENY_CLASSES)

    elif len(structural_bubbles) >= 4:
        # A long solid facade can satisfy the lattice detector's length
        # heuristic. Release it before either structural or wall pairing.
        structural_bubbles = _recover_grid_heads(
            out_lines, structural_bubbles, getattr(artifacts, "ink_mask", None)
        )
        supported = _grid_family_support(out_lines, structural_bubbles)
        for i in grid_line_indices:
            if line_sem.get(i) == "grid" and i not in supported:
                del line_sem[i]
                out_lines[i].semantic = None
                beam_overlap_candidates.discard(i)

    small_crop = not profile.is_full_sheet and max(width, height) < 2000
    ink = artifacts.ink_mask if artifacts is not None else None

    circulation_optional = _optional_keywords(detect_circulation_and_misc, structural_mode=structural_mode)
    circ_res = detect_circulation_and_misc(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        frameset,
        artifacts=artifacts,
        blocked_line_indices=locked | line_sem.keys(),
        blocked_circle_indices=set(circle_sem),
        allowed_semantics=allowed,
        verified_door_count=verified_door_count,
        **circulation_optional,
    )
    pending_drains = {i for i, label in circ_res.circle_labels.items() if label == "drain"}
    claim(
        circ_res.line_labels,
        circ_res.arc_labels,
        {i: label for i, label in circ_res.circle_labels.items() if i not in pending_drains},
    )

    plumb_res = detect_plumbing_fixtures(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        frameset,
        artifacts=artifacts,
        blocked_line_indices=locked | line_sem.keys(),
        allowed_semantics=allowed,
        verified_door_count=verified_door_count,
        structural_mode=structural_mode,
    )
    claim(plumb_res.line_labels, plumb_res.arc_labels, plumb_res.circle_labels)
    _append_recovered(out_lines, line_sem, plumb_res.recovered_lines, allowed)
    _append_recovered(out_circles, circle_sem, plumb_res.recovered_circles, allowed)

    # Structural detection skips every blocked edge. Release only provisional
    # grid coincidences, and only a verified beam may take their claimed spans.
    overlaps = {i for i in beam_overlap_candidates if line_sem.get(i) == "grid"}
    # Vector-only crops often preserve native symbol sizes while their canvas
    # prior scales down. Use the detector's native scale only absent measurements.
    structural_frames = frameset
    if small_crop and artifacts is None and frameset.scale.scale_confidence == 0:
        structural_frames = replace(frameset, _canvas_factor=1.0)
    structural_optional = _optional_keywords(
        detect_structural_and_openings,
        protected_regions=() if analysis_mode == "structural" else tuple(protected_regions),
        axis_bubble_regions=structural_bubbles,
        analysis_mode=analysis_mode,
    )
    struct_res = detect_structural_and_openings(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        structural_frames,
        artifacts=artifacts,
        blocked_line_indices=locked | (line_sem.keys() - overlaps),
        blocked_circle_indices=set(circle_sem),
        elevator_boxes=getattr(circ_res, "elevator_boxes", ()),
        allowed_semantics=allowed,
        verified_door_count=verified_door_count,
        beam_overlap_candidates=(
            overlaps if structural_mode else beam_overlap_candidates
        ),
        structural_mode=structural_mode,
        **structural_optional,
    )
    out_lines = struct_res.lines
    line_sem, locked = _remap_lines(out_lines, struct_res.index_map, line_sem, locked)
    # Beam pairing needs to see the central axis, but a local parallel pair
    # is weaker evidence than a confident through-axis on a framing sheet.
    # Measure the original line, before the structural pass split it up.
    through_axes = {
        i for i in overlaps
        if structural_mode and profile.is_full_sheet
        and grid_line_confidence.get(i, 0.0) >= 0.90
        and line_infos[i].length >= 0.20 * max(width, height)
    }
    for i, label in struct_res.line_labels.items():
        source = struct_res.index_map[i]
        if source not in overlaps or source in through_axes:
            continue
        if label in {"concrete_beam", "steel_beam"} and label in allowed:
            del line_sem[i]

    if small_crop and structural_mode and ink is not None and {"foundation", "concrete_column"} <= allowed:
        infos = [_build_line_info(i, ln) for i, ln in enumerate(out_lines)]
        for row, col, a, b, x, y, inner, outer in _crop_footings(
            infos,
            out_circles,
            texts,
            artifacts,
            locked | line_sem.keys(),
            set(circle_sem),
        ):
            claim({row: "grid", col: "grid"}, {}, {a: "grid", b: "grid"})
            struct_res.column_nodes.append((x, y, max(inner)))
            for (dx, dy), label in ((inner, "concrete_column"), (outer, "foundation")):
                points = [(x - dx, y - dy), (x + dx, y - dy), (x + dx, y + dy), (x - dx, y + dy)]
                edges = [
                    LinePrimitive(*p, *q, semantic=label)
                    for p, q in zip(points, points[1:] + points[:1], strict=True)
                ]
                _append_recovered(out_lines, line_sem, edges, allowed)
            if "pile" in allowed:
                # Only add rings actually measured by preprocessing inside the footing.
                for cx, cy, r in artifacts.small_rings:
                    if abs(cx - x) + r >= outer[0] or abs(cy - y) + r >= outer[1]:
                        continue
                    match = next(
                        (i for i, c in enumerate(out_circles) if math.hypot(c.cx - cx, c.cy - cy) < r), None
                    )
                    if match is None:
                        match = len(out_circles)
                        out_circles.append(CirclePrimitive(cx, cy, r))
                    claim({}, {}, {match: "pile"})

    # A structural claim on the ring itself outranks a provisional drain.
    # For nearby nodes, compare centers at the scale of the smaller symbol.
    # A box's half-length can otherwise exclude a drain near its corner.
    claim(struct_res.line_labels, struct_res.arc_labels, struct_res.circle_labels)
    recovered_circle_ids: set[int] = set()
    for circle_prim, label in getattr(struct_res, "recovered_circles", ()):
        if label not in allowed:
            continue
        radius = float(circle_prim.r)
        distance_limit = max(4.0, 0.6 * radius)
        if any(
            circle_sem.get(i) == label
            and math.hypot(existing.cx - circle_prim.cx, existing.cy - circle_prim.cy)
            <= distance_limit
            for i, existing in enumerate(out_circles)
        ):
            continue
        circle_index = len(out_circles)
        out_circles.append(circle_prim)
        recovered_circle_ids.add(id(circle_prim))
        claim({}, {}, {circle_index: label})

    suppressed_sources = {
        int(source) for source in getattr(struct_res, "suppressed_line_indices", ())
    }
    if suppressed_sources:
        (
            out_lines,
            struct_res.index_map,
            line_sem,
            locked,
            struct_res.line_labels,
        ) = _drop_suppressed_structural_lines(
            out_lines,
            struct_res.index_map,
            line_sem,
            locked,
            getattr(struct_res, "line_labels", {}),
            suppressed_sources,
        )
        struct_res.lines = out_lines
    drains = {}
    for i in pending_drains:
        circle = out_circles[i]
        if not any(
            math.hypot(circle.cx - cx, circle.cy - cy) <= max(6.0, 1.5 * min(radius, circle.r))
            for cx, cy, radius in struct_res.column_nodes
        ):
            drains[i] = "drain"
    claim({}, {}, drains)

    # A small ring on the perimeter of a measured support is a valid corner
    # drain even when the lightweight detector only returned its repeated
    # neighbours.  Rings at a node centre, and rings already claimed by a
    # structural detector, remain excluded.
    if "drain" in allowed and any(label == "drain" for label in circ_res.circle_labels.values()):
        for i, circle in enumerate(out_circles):
            if i in circle_sem or i in protected_circle_indices:
                continue
            for cx, cy, radius in struct_res.column_nodes:
                node_radius = float(radius)
                distance = math.hypot(float(circle.cx) - cx, float(circle.cy) - cy)
                if (
                    node_radius >= 10.0
                    and 0.70 * node_radius <= distance <= 1.35 * node_radius
                    and distance >= 3.0 * max(float(circle.r), 1.0)
                ):
                    claim({}, {}, {i: "drain"})
                    break

    # Keep detached, symmetric seat outlines out of wall pairing. Defer
    # their fallback labels until the furniture detector has had first choice.
    crop_tables = {}
    if small_crop and artifacts is None and not structural_mode and allowed & {"table", "chair"}:
        crop_tables = _crop_table_sets(out_lines, locked | line_sem.keys())

    # Dense structural framing sheets with zero verified doors and many beams
    # may lack enough OCR beam labels to trip text-based structural_mode.
    # Run wall/glass detection with its normal evidence first, then decide
    # whether a framing-only sheet may keep architectural glazing.
    beam_count = sum(1 for lab in line_sem.values() if lab in {"concrete_beam", "steel_beam"})
    wg_allowed = allowed

    parking_regions = getattr(circ_res, "parking_regions", ()) or ()
    walls_optional = _optional_keywords(
        detect_walls_and_glass,
        analysis_mode=analysis_mode,
        parking_regions=parking_regions,
    )
    wg_res = detect_walls_and_glass(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        frameset,
        artifacts=artifacts,
        assigned_line_indices=set(line_sem),
        blocked_line_indices=locked | line_sem.keys() | crop_tables.keys(),
        allowed_semantics=wg_allowed,
        structural_mode=structural_mode,
        domain_type=profile.domain_type,
        **walls_optional,
    )
    out_lines = wg_res.lines
    line_sem, locked = _remap_lines(out_lines, wg_res.index_map, line_sem, locked)

    def _line_center_in_parking_region(line: LinePrimitive) -> bool:
        cx = 0.5 * (float(line.x1) + float(line.x2))
        cy = 0.5 * (float(line.y1) + float(line.y2))
        for region in parking_regions:
            try:
                values = tuple(region)
                if len(values) < 4:
                    continue
                x0, y0, x1, y1 = (float(value) for value in values[:4])
            except (TypeError, ValueError):
                continue
            lo_x, hi_x = sorted((x0, x1))
            lo_y, hi_y = sorted((y0, y1))
            if lo_x <= cx <= hi_x and lo_y <= cy <= hi_y:
                return True
        return False

    # A parking-region-aware detector is preferred, but retain this local
    # guard for old detectors and for any line split introduced by the wall
    # pass itself.  Parking dividers are never allowed to become walls.
    wall_line_indices = {
        int(index)
        for index in getattr(wg_res, "wall_line_indices", ())
        if 0 <= int(index) < len(out_lines)
        and not _line_center_in_parking_region(out_lines[int(index)])
    }
    for index in set(getattr(wg_res, "wall_line_indices", ())) - wall_line_indices:
        try:
            if 0 <= int(index) < len(out_lines):
                out_lines[int(index)].semantic = None
        except (TypeError, ValueError):
            continue
    structural_recovered_line_indices = {
        output_index
        for output_index, structural_index in enumerate(getattr(wg_res, "index_map", ()))
        if 0 <= int(structural_index) < len(getattr(struct_res, "index_map", ()))
        and int(struct_res.index_map[int(structural_index)]) < 0
    }
    if small_crop and ink is not None:
        _align_crop_glass(
            out_lines, wg_res.glass_line_indices - locked - line_sem.keys(), wg_res.index_map, ink
        )
    framing_labels = chain(
        line_sem.values(),
        arc_sem.values(),
        circle_sem.values(),
        circ_res.line_labels.values(),
        circ_res.arc_labels.values(),
        circ_res.circle_labels.values(),
        plumb_res.line_labels.values(),
        plumb_res.arc_labels.values(),
        plumb_res.circle_labels.values(),
        struct_res.line_labels.values(),
        struct_res.arc_labels.values(),
        struct_res.circle_labels.values(),
    )
    framing_decision = FramingDecision.evaluate(
        beam_count=beam_count,
        verified_door_count=verified_door_count,
        profile_arch_evidence=profile.arch_evidence,
        structural_mode=structural_mode,
        labels=framing_labels,
        texts=texts,
    )
    suppress_framing_glass = structural_mode or framing_decision.suppress_glass
    if framing_decision.suppress_glass:
        allowed.discard("glass")
        valid.discard("glass")
        allowed.discard("parking_space")
        valid.discard("parking_space")
    claim(
        dict.fromkeys(wall_line_indices, "wall")
        | ({} if suppress_framing_glass else dict.fromkeys(wg_res.glass_line_indices, "glass")),
        {} if suppress_framing_glass else dict.fromkeys(wg_res.glass_arc_indices, "glass"),
        {},
    )
    _append_coincident_grid_glass(
        out_lines,
        line_sem,
        frameset,
        allowed,
        structural_mode=structural_mode,
        suppress_framing_glass=suppress_framing_glass,
    )

    # Furniture checks both the ownership mask and the circle itself.
    # Let it inspect unnumbered columns without releasing the original claim.
    candidates = _unlabelled_round_columns(out_circles, circle_sem, texts) if "table" in allowed else set()
    furniture_circles = [replace(c, semantic=None) if i in candidates else c for i, c in enumerate(out_circles)]
    furn_res = detect_furniture(
        out_lines,
        out_arcs,
        furniture_circles,
        texts,
        frameset,
        artifacts=artifacts,
        blocked_line_indices=locked | line_sem.keys(),
        blocked_circle_indices=circle_sem.keys() - candidates,
        allowed_semantics=allowed,
        verified_door_count=verified_door_count,
        structural_mode=structural_mode,
    )
    for i in _seated_tables(furn_res, candidates, out_lines, out_arcs, out_circles):
        del circle_sem[i]
    claim(furn_res.line_labels, furn_res.arc_labels, furn_res.circle_labels)
    _append_recovered(out_lines, line_sem, furn_res.recovered_lines, allowed)
    _append_recovered(out_arcs, arc_sem, furn_res.recovered_arcs, allowed)

    line_infos = [_build_line_info(i, ln) for i, ln in enumerate(out_lines)]
    arc_infos = [_build_arc_info(i, ar) for i, ar in enumerate(out_arcs)]
    if not structural_mode and analysis_mode != "structural":
        _apply_neural_semantics(
            line_infos,
            arc_infos,
            out_circles,
            allowed,
            locked,
            line_sem,
            arc_sem,
            circle_sem,
            artifacts,
            width,
            height,
            domain_type=profile.domain_type,
            structural_mode=structural_mode,
        )
    _apply_vlm_refinement(
        out_lines,
        out_arcs,
        out_circles,
        line_infos,
        arc_infos,
        texts,
        context,
        allowed,
        locked,
        line_sem,
        arc_sem,
        circle_sem,
        artifacts,
        vlm_config,
    )

    if small_crop and artifacts is None and not structural_mode:
        if crop_tables:
            claim(
                {i: crop_tables[src] for i, src in enumerate(wg_res.index_map) if src in crop_tables}, {}, {}
            )
        # Small vector sketches sometimes supply only a fixture or slider callout.
        for text in texts:
            word = text.content.strip().lower()
            if word in {"wc", "toilet", "马桶", "坐便器"}:
                label, reach = "toilet", 65.0
            elif word in {"推拉门", "卷帘门", "折叠门", "移门", "tlm", "jlm"}:
                label, reach = "other_door", 55.0
            else:
                continue
            claim(
                {
                    li.idx: label
                    for li in line_infos
                    if li.length <= 110 and _dist_segment_to_text(li, text) <= reach
                },
                {},
                {},
            )

    for primitives, labels in ((out_lines, line_sem), (out_arcs, arc_sem), (out_circles, circle_sem)):
        for i, primitive in enumerate(primitives):
            label = labels.get(i)
            primitive.semantic = label if label in valid else None

    if enable_primitive_ml:
        # The forest needs the entire geometry as context. Undo any changes it
        # makes to the unlabelled frame, including its geometric confidence.
        frame_confidence = {i: out_lines[i].confidence for i in locked if 0 <= i < len(out_lines)}
        protected_line_indices = {
            i
            for i, primitive in enumerate(out_lines)
            if i in locked or primitive.semantic in {"grid", GENERAL_ANNOTATION_CLASS}
        }
        protected_arc_indices.update(
            i
            for i, primitive in enumerate(out_arcs)
            if primitive.semantic in {"grid", GENERAL_ANNOTATION_CLASS}
        )
        protected_circle_indices.update(
            i
            for i, primitive in enumerate(out_circles)
            if primitive.semantic in {"grid", GENERAL_ANNOTATION_CLASS}
        )
        ml_protected_indices = {
            *protected_line_indices,
            *(len(out_lines) + i for i in protected_arc_indices),
            *(len(out_lines) + len(out_arcs) + i for i in protected_circle_indices),
        }
        ml_eligible_classes = set(allowed) & TARGET_SEMANTIC_SET
        if analysis_mode == "structural" or structural_mode:
            ml_eligible_classes.difference_update(_STRUCTURAL_DENY_CLASSES)
        ml_optional = _optional_keywords(
            refine_unassigned_primitives,
            protected_indices=ml_protected_indices,
            eligible_classes=ml_eligible_classes,
        )
        refine_unassigned_primitives(
            out_lines,
            out_arcs,
            out_circles,
            texts,
            frameset,
            oof_exclude_id=oof_exclude_id,
            **ml_optional,
        )
        for primitive in chain(out_lines, out_arcs, out_circles):
            if primitive.semantic not in valid:
                primitive.semantic = None
        for i, confidence in frame_confidence.items():
            out_lines[i].semantic = None
            out_lines[i].confidence = confidence

    if profile.is_full_sheet and not structural_mode and verified_door_count >= 5:
        fixture_classes = {
            "sink",
            "toilet",
            "squat_toilet",
            "urinal",
            "bathtub",
            "other_plumbing_fixture",
        }

        def _remap_line_sources(source_indices: set[int]) -> set[int]:
            structural_indices = {
                i for i, source in enumerate(struct_res.index_map) if source in source_indices
            }
            return {
                i for i, source in enumerate(wg_res.index_map) if source in structural_indices
            }

        _filter_isolated_column_claims(
            out_lines,
            out_arcs,
            out_circles,
            grid_annotation_lines=_remap_line_sources(annotation_line_indices),
            grid_annotation_arcs=set(getattr(grid_res, "annotation_arc_indices", ())),
            grid_annotation_circles=set(getattr(grid_res, "annotation_circle_indices", ())),
            drain_lines=_remap_line_sources(
                {i for i, label in circ_res.line_labels.items() if label == "drain"}
            ),
            drain_arcs={i for i, label in circ_res.arc_labels.items() if label == "drain"},
            drain_circles={i for i, label in circ_res.circle_labels.items() if label == "drain"},
            fixture_lines=_remap_line_sources(
                {i for i, label in plumb_res.line_labels.items() if label in fixture_classes}
            ),
            fixture_arcs={i for i, label in plumb_res.arc_labels.items() if label in fixture_classes},
            fixture_circles={
                i for i, label in plumb_res.circle_labels.items() if label in fixture_classes
            },
            column_nodes=struct_res.column_nodes,
        )
        all_primitives = (*out_lines, *out_arcs, *out_circles)
        if (
            sum(primitive.semantic == "concrete_beam" for primitive in all_primitives) <= 12
            and profile.beam_label_count == 0
        ):
            for primitive in all_primitives:
                if primitive.semantic == "concrete_beam":
                    primitive.semantic = None

    _clear_low_support_full_sheet_noise(
        out_lines,
        out_arcs,
        out_circles,
        texts,
        profile=profile,
        context=context,
        analysis_mode=analysis_mode,
        verified_door_count=verified_door_count,
        artifacts=artifacts,
        column_nodes=getattr(struct_res, "column_nodes", ()),
        parking_regions=getattr(circ_res, "parking_regions", ()),
        preserved_primitives=recovered_circle_ids | {
            id(out_lines[index])
            for index in structural_recovered_line_indices
            if 0 <= index < len(out_lines)
        },
    )
    if profile.is_full_sheet and isinstance(context, CalibratedDrawingContext):
        _apply_calibrated_gate(out_lines, out_arcs, out_circles, context.class_evidence)
    out_lines = _propagate_collinear_same_class_gaps(out_lines, locked=locked)
    if profile.is_full_sheet:
        out_lines = _merge_collinear_grid_lines(
            out_lines, width, height, axis_bubble_regions=structural_bubbles,
            infer_heads=not structural_mode and analysis_mode != "structural",
        )
    out_lines = _finish_line_geometry(
        out_lines, ink, getattr(artifacts, "gray", None), allow_wall="wall" in allowed
    )
    if parking_regions:
        # Refinement and gap filling can assign walls after the detector pass.
        for line in out_lines:
            if line.semantic == "wall" and _line_center_in_parking_region(line):
                line.semantic = None
    if analysis_mode == "structural" or structural_mode:
        for primitive in chain(out_lines, out_arcs, out_circles):
            if primitive.semantic in _STRUCTURAL_DENY_CLASSES:
                primitive.semantic = None
        if profile.is_full_sheet:
            # Count final segments so splits and later refinements cannot
            # leave an isolated wall on a beam-only sheet.
            walls = [line for line in out_lines if line.semantic == "wall"]
            if len(walls) <= 4:
                for line in walls:
                    line.semantic = None
    # Drop sub-pixel split slivers that collapse to identical coordinates when
    # serialized to 2 decimal places in SVG (keeps pipeline/writer/parser counts exact).
    out_lines = [
        line for line in out_lines if math.hypot(line.x2 - line.x1, line.y2 - line.y1) >= 0.02
    ]
    return out_lines, out_arcs, out_circles
