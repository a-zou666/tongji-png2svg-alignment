"""Door detection uses primitive indices and only verified geometry."""

from __future__ import annotations

import cmath
import math
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import ArcPrimitive, LinePrimitive, TextPrimitive
from png2svg.drawing_frame import estimate_drawing_frames
from png2svg.semantics_doors import DoorResult, detect_doors

SINGLE = "single_leaf_door"
DOUBLE = "double_leaf_door"
UNEQUAL = "unequal_leaf_double_door"
OTHER = "other_door"


def _point(h, r, deg):
    return h + cmath.rect(r, math.radians(deg))


def _line(a, b):
    return LinePrimitive(a.real, a.imag, b.real, b.imag)


def _arc(h, r, start, end):
    a, b = _point(h, r, start), _point(h, r, end)
    return ArcPrimitive(a.real, a.imag, r, r, 0, int(end > start), b.real, b.imag, h.real, h.imag)


def _pair(r1=60, r2=60, span=90, *, side=1):
    left = 50 + 100j
    right = left + r1 + r2
    lines = [
        _line(left, _point(left, r1, -span)),
        _line(_point(right, r2, 180 + side * span), right),
    ]
    return lines, [_arc(left, r1, 0, -span), _arc(right, r2, 180 + side * span, 180)]


def _sector_ink(sectors, omit=None):
    mask = np.zeros((260, 280), dtype=bool)
    t = np.linspace(0, 1, 600)
    for i, (h, r, start, delta) in enumerate(sectors):
        arc = h + r * np.exp(1j * np.radians(start + t * delta))
        for name, points in (("arc", arc), ("leaf", h + (arc[-1] - h) * t)):
            if omit != (i, name):
                mask[np.rint(points.imag).astype(int), np.rint(points.real).astype(int)] = True
    return SimpleNamespace(ink_mask=mask)


def _ink(*, omit=None, span=60):
    return _sector_ink(((50 + 100j, 60, 0, -span), (170 + 100j, 60, 180, span)), omit)


def test_single_rectangular_leaf_and_caps():
    lines = [
        LinePrimitive(40, 100, 40, 50),
        LinePrimitive(42, 50, 42, 100),
        LinePrimitive(40, 50, 42, 50),
        LinePrimitive(42, 100, 40, 100),
        LinePrimitive(47, 100, 47, 50),  # beyond the thickness limit
    ]
    arc = ArcPrimitive(90, 100, 50, 50, 0, 0, 40, 50)  # SVG center is implicit
    result = detect_doors(lines, [arc], [], [], None)
    assert result == DoorResult(dict.fromkeys(range(4), SINGLE), {0: SINGLE}, 1, [50], [(40, 100, 90, 100)])
    assert arc.semantic is None and all(line.semantic is None for line in lines)


def test_60_degree_double_door_paired_before_singles():
    lines, arcs = _pair(73, 73, 60)
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == result.arc_labels == {0: DOUBLE, 1: DOUBLE}
    assert result.verified_door_count == 1
    assert result.door_radii == [73, 73]
    assert result.door_openings == [(50, 100, 196, 100)]


@pytest.mark.parametrize("small, expected", [(60, DOUBLE), (49.2, DOUBLE), (49, UNEQUAL), (30, UNEQUAL), (21.6, UNEQUAL)])
def test_rotated_pair_and_ratio_boundaries(small, expected):
    h = 120 + 90j
    k = _point(h, 60 + small, 37)
    lines = [_line(h, _point(h, 60, 127)), _line(k, _point(k, small, 127))]
    arcs = [_arc(h, 60, 37, 127), _arc(k, small, 127, 217)]
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == result.arc_labels == {0: expected, 1: expected}
    assert result.verified_door_count == 1
    assert result.door_radii == [60, small]


def test_opposite_sides_do_not_pair_even_when_closed_tips_coincide():
    lines, arcs = _pair(60, 30, side=-1)
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == result.arc_labels == {0: SINGLE, 1: SINGLE}
    assert result.verified_door_count == 2


def test_open_tip_at_meeting_point_cannot_substitute_for_closed_tip():
    lines, arcs = _pair(60, 30)
    lines[0] = LinePrimitive(50, 100, 110, 100)
    result = detect_doors(lines, arcs, [], [], None)
    assert result.arc_labels == {0: SINGLE, 1: SINGLE}


@pytest.mark.parametrize("r, size, accepted", [
    (18, 4120, True), (13, 2500, True), (130, 4120, True), (12, 4120, False),
    (131, 4120, False), (10, 600, True), (140, 600, True), (141, 600, False),
])
def test_sheet_and_crop_radii(r, size, accepted):
    h = 200 + 200j
    lines = [_line(h, h - r * 1j)]
    arcs = [_arc(h, r, 0, -90)]
    frames = estimate_drawing_frames(lines, arcs, width=size, height=400)
    result = detect_doors(lines, arcs, [], [], frames)
    assert result.verified_door_count == int(accepted)
    assert result.door_radii == ([r] if accepted else [])


@pytest.mark.parametrize("span, accepted", [(31, False), (32, True), (115, True), (116, False)])
def test_swing_span_limits(span, accepted):
    lines, arcs = _pair(span=span)
    result = detect_doors(lines[:1], arcs[:1], [], [], None)
    assert result.verified_door_count == int(accepted)


def test_blocked_leaf_and_semantic_filter_preserve_ownership():
    lines, arcs = _pair()
    result = detect_doors(lines, arcs, [], [], None, blocked_line_indices={1})
    assert result.line_labels == result.arc_labels == {0: SINGLE}
    assert detect_doors(lines, arcs, [], [], None, allowed_semantics={SINGLE}) == DoorResult()
    assert detect_doors(lines, arcs, [], [], None, allowed_semantics=set()) == DoorResult()


@pytest.mark.parametrize("omitted", [(0, "arc"), (0, "leaf"), (1, "arc"), (1, "leaf")])
def test_missing_raster_evidence_cannot_borrow_partner_support(omitted):
    lines, arcs = _pair(span=60)
    result = detect_doors(lines, arcs, [], [], None, _ink(omit=omitted))
    assert result.arc_labels == result.line_labels == {1 - omitted[0]: SINGLE}


def test_raster_continuation_recovers_both_60_degree_sectors_and_split_pieces():
    lines, _ = _pair(span=60)
    arcs = [
        _arc(50 + 100j, 60, -18, -56),
        _arc(170 + 100j, 60, 237, 196),
        _arc(50 + 100j, 60, -2, -15),
        _arc(50 + 100j, 60, 35, 78),  # unrelated sector on the same circle
    ]
    result = detect_doors(lines, arcs, [], [], None, _ink())
    assert result.line_labels == {0: DOUBLE, 1: DOUBLE}
    assert result.arc_labels == {0: DOUBLE, 1: DOUBLE, 2: DOUBLE}
    assert result.verified_door_count == 1
    assert result.door_openings[0] == pytest.approx((50, 100, 170, 100))


@pytest.mark.parametrize("retained", [0, 1])
def test_tangent_chords_can_restore_one_or_both_missing_arcs_before_pairing(retained):
    lines, arcs = _pair()
    for h, start, end in [(50 + 100j, -90, 0), (170 + 100j, 270, 180)][retained:]:
        points = [_point(h, 60, angle) for angle in np.linspace(start, end, 6)]
        lines.extend(_line(p, q) for p, q in pairwise(points))
    result = detect_doors(lines, arcs[:retained], [], [], None, _ink(span=90))
    assert result.verified_door_count == 1
    assert result.arc_labels == dict.fromkeys(range(retained), DOUBLE)
    assert result.line_labels == dict.fromkeys(range(len(lines)), DOUBLE)
    no_arc = detect_doors(lines[:2], arcs[:retained], [], [], None, _ink(span=90))
    assert DOUBLE not in no_arc.line_labels.values()


def test_clipped_leaves_can_share_a_short_tangent_at_the_closed_tips():
    lines, _ = _pair()
    lines[0].y1 = lines[1].y2 = 88
    lines.append(LinePrimitive(110, 100, 110, 90))
    for h, start, end in [(50 + 100j, -10, -90), (170 + 100j, 190, 270)]:
        points = [_point(h, 60, angle) for angle in np.linspace(start, end, 6)]
        lines.extend(_line(p, q) for p, q in pairwise(points))
    result = detect_doors(lines, [], [], [], None, _ink(span=90))
    assert result.verified_door_count == 1
    assert result.line_labels == dict.fromkeys(range(len(lines)), DOUBLE)
    assert result.door_radii == pytest.approx([60, 60])


def _mixed_pair(r1=60, r2=36, span=75, *, arc_span=60, bend=0, omit=None):
    h, angle = 70 + 110j, 23
    meeting = _point(h, r1, angle)
    k = _point(meeting, r2, angle + bend)
    back = angle + bend + 180
    arc = _arc(h, r1, angle, angle - arc_span)
    points = [_point(k, r2, deg) for deg in np.linspace(back, back + span, 21)]
    lines = [_line(h, _point(h, r1, angle - arc_span)), _line(points[-1], k)]
    lines.extend(_line(q, p) for p, q in pairwise(points))
    ink = _sector_ink(((h, r1, angle, -arc_span), (k, r2, back, span)), omit)
    return lines, [arc], ink, h, k


@pytest.mark.parametrize("r1,r2,span,expected", [
    (60, 60, 75, DOUBLE), (60, 36, 90, UNEQUAL), (30, 60, 60, UNEQUAL),
])
def test_one_arc_and_short_polyline_form_one_rotated_door(r1, r2, span, expected):
    lines, arcs, ink, h, k = _mixed_pair(r1, r2, span)
    result = detect_doors(lines, arcs, [], [], None, ink)
    assert result.verified_door_count == 1
    assert result.line_labels == dict.fromkeys(range(len(lines)), expected)
    assert result.arc_labels == {0: expected}
    assert result.door_radii == pytest.approx([r1, r2])
    assert result.door_openings[0] == pytest.approx((h.real, h.imag, k.real, k.imag))


def test_mixed_pair_preserves_observed_arc_axis_and_recovers_clipped_hinge():
    lines, arcs, ink, h, k = _mixed_pair(r2=21.6, span=-75, arc_span=-62)
    tip = complex(lines[1].x1, lines[1].y1)
    lines[1] = _line(k + 0.2 * (tip - k), tip)
    result = detect_doors(lines, arcs, [], [], None, ink)
    assert result.arc_labels == {0: UNEQUAL}
    assert result.line_labels == dict.fromkeys(range(len(lines)), UNEQUAL)
    assert result.door_radii == pytest.approx([60, 21.6])
    assert result.door_openings[0] == pytest.approx((h.real, h.imag, k.real, k.imag))


@pytest.mark.parametrize("kwargs", [
    {"span": -75}, {"bend": 40}, {"span": 25}, {"span": 120},
    {"omit": (1, "arc")}, {"omit": (1, "leaf")}, {"r2": 20},
])
def test_mixed_pair_requires_aligned_same_side_swings_and_independent_ink(kwargs):
    lines, arcs, ink, _, _ = _mixed_pair(**kwargs)
    result = detect_doors(lines, arcs, [], [], None, ink)
    assert result.arc_labels == result.line_labels == {0: SINGLE}


def test_mixed_pair_cannot_use_blocked_chords_or_infer_ink_from_lines():
    lines, arcs, ink, _, _ = _mixed_pair()
    for mask, blocked in [(None, set()), (ink, {1}), (ink, set(range(2, 12)))]:
        result = detect_doors(lines, arcs, [], [], None, mask, blocked_line_indices=blocked)
        assert result.arc_labels == result.line_labels == {0: SINGLE}


def test_circular_enclosure_with_spoke_is_not_a_swing():
    lines, arcs = _pair()
    ink = _ink(span=90)
    circle = 50 + 100j + 60 * np.exp(1j * np.linspace(-math.pi, math.pi, 720))
    circle = circle[circle.real >= 0]
    ink.ink_mask[np.rint(circle.imag).astype(int), np.rint(circle.real).astype(int)] = True
    assert detect_doors(lines[:1], arcs[:1], [], [], None, ink) == DoorResult()


@pytest.mark.parametrize("gap,small", [(10, 60), (0, 21)])
def test_tips_too_far_apart_or_radius_ratio_too_small(gap, small):
    lines, arcs = _pair(60, small)
    lines[1].x1 += gap
    lines[1].x2 += gap
    arcs[1].cx += gap
    arcs[1].x1 += gap
    arcs[1].x2 += gap
    result = detect_doors(lines, arcs, [], [], None)
    assert result.arc_labels == {0: SINGLE, 1: SINGLE}


def test_threshold_requires_wall_gap_and_returns_are_length_limited():
    lines, arcs = _pair()
    lines.extend([
        LinePrimitive(50, 100, 170, 100),
        LinePrimitive(50, 100, 40, 100),
        LinePrimitive(170, 100, 186, 100),
    ])
    assert detect_doors(lines, arcs, [], [], None).line_labels == {0: DOUBLE, 1: DOUBLE, 3: DOUBLE}
    lines.extend([LinePrimitive(0, 95, 50, 95), LinePrimitive(170, 95, 250, 95)])
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == dict.fromkeys(range(4), DOUBLE)


def test_staggered_tracks_need_wall_opening_even_with_keyword():
    texts = [TextPrimitive(80, 95, "推拉门", 10)]
    lines = [LinePrimitive(50, 100, 110, 100), LinePrimitive(100, 104, 160, 104)]
    assert detect_doors(lines, [], [], texts, None) == DoorResult()
    lines.extend([LinePrimitive(0, 100, 50, 100), LinePrimitive(160, 100, 240, 100)])
    result = detect_doors(lines, [], [], [], None)
    assert result == DoorResult({0: OTHER, 1: OTHER}, {}, 1, [], [(50, 100, 160, 100)])
    lines.append(LinePrimitive(0, 105, 235, 105))
    assert detect_doors(lines, [], [], texts, None) == DoorResult()


def test_split_companion_needs_both_unblocked_fragments():
    h = 50 + 110j
    leaf = _line(h, h - 80j)
    arcs = [_arc(h, 80, -90, 0)]
    parts = [_line(h + 4, h + 4 - 40j), _line(h + 4 - 41j, h + 4 - 79j)]
    lines = [leaf, *parts]
    assert detect_doors(lines, arcs, [], [], None).line_labels == dict.fromkeys(range(3), SINGLE)
    result = detect_doors(lines, arcs, [], [], None, blocked_line_indices={2})
    assert result.line_labels == {0: SINGLE}
    lines[2] = _line(h + 4 - 41j, h + 16 - 79j)
    assert detect_doors(lines, arcs, [], [], None).line_labels == {0: SINGLE}


@pytest.mark.parametrize("angle", [0, 33, 90])
def test_framed_slider_requires_both_insets_and_a_wall_break(angle):
    u = cmath.rect(1, math.radians(angle))

    def rail(start, stop, offset):
        return _line(150 + 100j + u * complex(start, offset), 150 + 100j + u * complex(stop, offset))

    panels = [rail(0, 80, 0), rail(74, 154, 5)]
    inset = [rail(25, 55, 5), rail(99, 129, 0)]
    walls = [rail(-60, 0, 0), rail(154, 205, 0), rail(-60, 205, 12)]
    assert detect_doors(panels + inset, [], [], [], None) == DoorResult()
    assert detect_doors(panels + walls + inset[:1], [], [], [], None) == DoorResult()
    result = detect_doors(panels + walls + inset, [], [], [], None)
    assert result.line_labels == {0: OTHER, 1: OTHER}
    assert result.verified_door_count == 1


def test_threshold_extension_requires_a_supported_rectangular_leaf():
    h = 60 + 130j
    leaf = _line(h, h - 80j)
    twin = _line(h + 4, h + 4 - 80j)
    arcs = [_arc(h, 80, -90, 0)]
    ink = _sector_ink([(h, 80, 0, -90)])
    sill = _line(h - 8, h + 94)
    lines = [leaf, twin, sill]
    assert detect_doors(lines, arcs, [], [], None, ink).line_labels[2] == SINGLE
    assert 1 not in detect_doors([leaf, sill], arcs, [], [], None, ink).line_labels
    lines[2] = _line(h - 8, h + 140)
    assert 2 not in detect_doors(lines, arcs, [], [], None, ink).line_labels
