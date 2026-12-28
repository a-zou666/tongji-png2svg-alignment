"""Geometric and ownership boundaries for swing doors on rotated openings."""

import cmath
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import ArcPrimitive, LinePrimitive
from png2svg.semantics_doors import DoorResult, detect_doors

SINGLE = "single_leaf_door"
DOUBLE = "double_leaf_door"
UNEQUAL = "unequal_leaf_double_door"
ORIGIN = 180 + 180j


def _line(a, b):
    return LinePrimitive(a.real, a.imag, b.real, b.imag)


def _arc(h, closed_radius, start, stop):
    a = h + closed_radius * cmath.exp(1j * start)
    b = h + closed_radius * cmath.exp(1j * stop)
    r = abs(closed_radius)
    return ArcPrimitive(a.real, a.imag, r, r, 0, int(stop > start), b.real, b.imag, h.real, h.imag)


def _pair(left, right, bearing, turns, *, gap=0):
    axis = cmath.rect(1, math.radians(bearing))
    far = ORIGIN + (left + right + gap) * axis
    lines, arcs = [], []
    for h, radius, turn in ((ORIGIN, left * axis, turns[0]), (far, -right * axis, turns[1])):
        arc = _arc(h, radius, 0, math.radians(turn))
        tip = complex(arc.x2, arc.y2)
        lines.append(_line(h, tip) if h == ORIGIN else _line(tip, h))
        arcs.append(arc)
    return lines, arcs, far


def _split_pair():
    axis = cmath.rect(1, math.radians(153))
    far = ORIGIN + 102 * axis
    mask = np.zeros((360, 360), dtype=bool)
    t = np.linspace(0, 1, 512)
    lines, pieces = [], []
    for h, radius, turn in ((ORIGIN, 64 * axis, -math.pi / 2), (far, -38 * axis, math.pi / 2)):
        sector = h + radius * np.exp(1j * turn * t)
        for path in (sector, h + (sector[-1] - h) * t):
            mask[np.rint(path.imag).astype(int), np.rint(path.real).astype(int)] = True
        lines.append(_line(h, sector[-1]))
        pieces.append(_arc(h, radius, 0, 0.18 * turn))
        pieces.append(_arc(h, radius, turn, 0.23 * turn))
    return lines, pieces, SimpleNamespace(ink_mask=mask)


@pytest.mark.parametrize("left,right,bearing,turns,label", [
    (56, 56, 174, (67, -73), DOUBLE),
    (42, 68, -159, (-60, 90), UNEQUAL),
    (68, 42, 28, (90, -60), UNEQUAL),
])
def test_rotated_pair_with_distinct_swing_angles(left, right, bearing, turns, label):
    lines, arcs, far = _pair(left, right, bearing, turns)
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == result.arc_labels == {0: label, 1: label}
    assert result.verified_door_count == 1
    assert result.door_radii == pytest.approx([left, right])
    assert result.door_openings[0] == pytest.approx((ORIGIN.real, ORIGIN.imag, far.real, far.imag))


@pytest.mark.parametrize("radius,gap,paired", [
    (20, 4.49, True), (20, 4.51, False),  # absolute tolerance on small leaves
    (50, 6.99, True), (50, 7.01, False),  # proportional tolerance on larger leaves
])
def test_closed_tip_gap_on_rotated_opening(radius, gap, paired):
    lines, arcs, _ = _pair(radius, radius, 171, (-74, 65), gap=gap)
    result = detect_doors(lines, arcs, [], [], None)
    expected = DOUBLE if paired else SINGLE
    assert result.line_labels == result.arc_labels == {0: expected, 1: expected}
    assert result.verified_door_count == (1 if paired else 2)


def test_touching_closed_tips_cannot_pair_across_a_bent_opening():
    seam = ORIGIN + 80
    far = seam + cmath.rect(32, math.radians(20))
    arcs = [_arc(ORIGIN, 80, 0, -math.pi / 2), _arc(far, seam - far, 0, math.pi / 2)]
    lines = [_line(h, complex(a.x2, a.y2)) for h, a in zip((ORIGIN, far), arcs)]
    result = detect_doors(lines, arcs, [], [], None)
    assert result.verified_door_count == 2
    assert result.line_labels == result.arc_labels == {0: SINGLE, 1: SINGLE}


def test_both_fragmented_leaves_refit_to_one_seam_without_reindexing():
    lines, pieces, ink = _split_pair()
    grid = replace(pieces[1], semantic="grid")
    main = replace(pieces[3], stroke_width=2.25, ink_width=3.5, confidence=0.74)
    arcs = [pieces[0], grid, pieces[1], pieces[2], main]
    seam = ORIGIN + cmath.rect(64, math.radians(153))
    for _ in range(2):
        result = detect_doors(lines, arcs, [], [], None, ink)
        assert result.verified_door_count == 1
        assert result.line_labels == {0: UNEQUAL, 1: UNEQUAL}
        assert result.arc_labels == {2: UNEQUAL, 4: UNEQUAL}
        assert result.door_radii == pytest.approx([64, 38])
        assert len(arcs) == 5
        assert arcs[0] is pieces[0] and arcs[1] is grid and arcs[3] is pieces[2]
        assert (arcs[4].stroke_width, arcs[4].ink_width, arcs[4].confidence) == (2.25, 3.5, 0.74)
        for arc, line, radius in zip((arcs[2], arcs[4]), lines, (64, 38)):
            assert (arc.large_arc, arc.sweep) == (0, 0)
            assert (arc.cx, arc.cy, arc.rx, arc.ry) == pytest.approx((line.x1, line.y1, radius, radius))
        assert complex(arcs[2].x1, arcs[2].y1) == pytest.approx(seam)
        assert complex(arcs[4].x2, arcs[4].y2) == pytest.approx(seam)
        assert (arcs[2].x2, arcs[2].y2) == pytest.approx((lines[0].x2, lines[0].y2))
        assert (arcs[4].x1, arcs[4].y1) == pytest.approx((lines[1].x2, lines[1].y2))


def test_read_only_fragments_keep_all_four_labels_and_original_geometry():
    lines, pieces, ink = _split_pair()
    original = [replace(a) for a in pieces]
    result = detect_doors(lines, tuple(pieces), [], [], None, ink)
    assert result.verified_door_count == 1
    assert result.arc_labels == dict.fromkeys(range(4), UNEQUAL)
    assert result.line_labels == {0: UNEQUAL, 1: UNEQUAL}
    assert pieces == original


def test_filtered_unequal_pair_cannot_fall_back_to_singles_or_replace_fragments():
    lines, pieces, ink = _split_pair()
    original = [replace(a) for a in pieces]
    result = detect_doors(lines, pieces, [], [], None, ink, allowed_semantics={SINGLE, DOUBLE})
    assert result == DoorResult()
    assert pieces == original


@pytest.mark.parametrize("invalid", ["large_arc", "zero_chord", "dashed_leaf", "owned_arc"])
def test_invalid_single_never_claims_or_refits_input(invalid):
    lines, arcs, _ = _pair(55, 55, 33, (-90, 90))
    line, arc = lines[0], arcs[0]
    if invalid == "large_arc":
        arc.large_arc = 1
    elif invalid == "zero_chord":
        arc.x2, arc.y2 = arc.x1, arc.y1
    elif invalid == "dashed_leaf":
        line.is_dashed = True
    else:
        arc.semantic = "annotation"
    original = replace(arc)
    inputs = [arc]
    assert detect_doors([line], inputs, [], [], None) == DoorResult()
    assert inputs == [original]


@pytest.mark.parametrize("degrees,detected,refitted", [
    (31.99, False, False),
    (32, True, False),
    (79.99, True, False),
    (80, True, True),
    (100, True, True),
    (100.01, True, False),
    (115, True, False),
    (115.01, False, False),
])
def test_swing_acceptance_and_quarter_arc_refit_have_distinct_limits(degrees, detected, refitted):
    turn = math.radians(degrees)
    arc = _arc(ORIGIN, 64, 0, turn)
    tip = complex(arc.x2, arc.y2)
    arcs = [arc]
    result = detect_doors([_line(ORIGIN, tip)], arcs, [], [], None)
    if detected:
        assert result.line_labels == result.arc_labels == {0: SINGLE}
        assert result.verified_door_count == 1
    else:
        assert result == DoorResult()
    if refitted:
        # Reversing the SVG sweep must preserve the actual angular extent.
        assert arcs[0].sweep == 0
        start = complex(arcs[0].x1, arcs[0].y1) - ORIGIN
        end = complex(arcs[0].x2, arcs[0].y2) - ORIGIN
        assert cmath.phase(end / start) == pytest.approx(-turn)
    else:
        assert arcs[0] is arc
        assert arc.sweep == 1


@pytest.mark.parametrize("height,radius,accepted", [
    (2499, 9.99, False), (2499, 10, True),
    (2499, 140, True), (2499, 140.01, False),
    (2500, 12.99, False), (2500, 13, True),
    (2500, 130, True), (2500, 130.01, False),
])
def test_radius_boundaries_with_implicit_svg_center(height, radius, accepted):
    arc = _arc(ORIGIN, radius, 0, math.pi / 2)
    arcs = [replace(arc, cx=0, cy=0)]
    line = _line(ORIGIN + radius * 1j, ORIGIN)
    result = detect_doors([line], arcs, [], [], SimpleNamespace(width=500, height=height))
    if not accepted:
        assert result == DoorResult()
        assert (arcs[0].cx, arcs[0].cy) == (0, 0)
        return
    assert result.arc_labels == result.line_labels == {0: SINGLE}
    assert result.door_radii == pytest.approx([radius])
    assert complex(arcs[0].cx, arcs[0].cy) == pytest.approx(ORIGIN)
    assert complex(arcs[0].x1, arcs[0].y1) == pytest.approx(ORIGIN + radius * 1j)
    assert complex(arcs[0].x2, arcs[0].y2) == pytest.approx(ORIGIN + radius)


@pytest.mark.parametrize("ratio,label", [
    (0.3599, SINGLE), (0.36, UNEQUAL), (0.8199, UNEQUAL), (0.82, DOUBLE),
])
def test_smaller_leaf_first_at_both_pairing_thresholds(ratio, label):
    lines, arcs, _ = _pair(80 * ratio, 80, 179, (-65, 75))
    result = detect_doors(lines, arcs, [], [], None)
    assert result.line_labels == result.arc_labels == {0: label, 1: label}
    assert result.verified_door_count == (2 if label == SINGLE else 1)
    assert sorted(result.door_radii) == pytest.approx([80 * ratio, 80])
