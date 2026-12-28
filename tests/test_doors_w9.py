"""Regression tests for clipped door sectors and missing mirror arcs."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import ArcPrimitive, LinePrimitive
from png2svg.semantics_doors import DoorResult, detect_doors

SINGLE = "single_leaf_door"
DOUBLE = "double_leaf_door"
HINGE = 60 + 110j
R = 48


def _line(a, b):
    return LinePrimitive(a.real, a.imag, b.real, b.imag)


def _arc(center, start, end):
    r = abs(start - center)
    sweep = int(((end - center) / (start - center)).imag > 0)
    return ArcPrimitive(start.real, start.imag, r, r, 0, sweep, end.real, end.imag, center.real, center.imag)


def _walls(width):
    far = HINGE + width
    return [_line(HINGE - R, HINGE), _line(far, far + R)]


def _scene(*, mirror=True, span=90):
    t = np.linspace(0.0, 1.0, 500)
    mask = np.zeros((180, 240), dtype=bool)
    lines, arcs = [], []
    for sign in ((1, -1) if mirror else (1,)):
        h = HINGE + (1 - sign) * R
        sector = h + sign * R * np.exp(-1j * sign * np.radians(span) * t)
        tip = sector[-1]
        lines.append(_line(h, tip))
        arcs.append(_arc(h, tip, sector[0]))
        for path in (sector, h + t * (tip - h)):
            mask[np.rint(path.imag).astype(int), np.rint(path.real).astype(int)] = True
    return lines, arcs, SimpleNamespace(ink_mask=mask)


@pytest.mark.parametrize("span", [60, 90])
def test_wall_and_mirror_ink_recover_a_missing_arc_once(span):
    leaves, arcs, ink = _scene(span=span)
    lines = leaves + _walls(2 * R)
    arcs.pop()
    original = arcs[0]
    result = detect_doors(lines, arcs, [], [], None, ink)
    assert result.verified_door_count == 1
    assert result.line_labels == result.arc_labels == {0: DOUBLE, 1: DOUBLE}
    assert result.door_openings[0] == pytest.approx((60, 110, 156, 110))
    if span == 60:
        assert arcs[0] is original
    else:
        assert arcs[0].sweep == 0
    assert arcs[1].sweep == 0
    assert detect_doors(lines, arcs, [], [], None, ink).arc_labels == result.arc_labels
    assert len(arcs) == 2


def test_biased_mirror_arc_is_reused_instead_of_adding_a_duplicate():
    leaves, arcs, ink = _scene()
    k = HINGE + 2 * R
    # The short fragment follows the mirror sector, but its fitted center
    # is displaced towards the middle of the stroke.
    center = k - (0.23 + 0.23j) * R
    points = center + 0.68 * R * np.exp(1j * np.radians([205, 245]))
    arcs[1] = _arc(center, *points)
    result = detect_doors(leaves + _walls(2 * R), arcs, [], [], None, ink)
    assert result.arc_labels == result.line_labels == {0: DOUBLE, 1: DOUBLE}
    assert len(arcs) == 2


def test_short_anchor_can_continue_past_sixty_degrees_to_meet_its_mirror():
    leaves, _, ink = _scene()
    fragment = _arc(HINGE, HINGE - R * 1j, HINGE + R * np.exp(-1j * np.pi / 4))
    result = detect_doors(leaves + _walls(2 * R), (fragment,), [], [], None, ink)
    assert result.line_labels == {0: DOUBLE, 1: DOUBLE}
    assert result.arc_labels == {0: DOUBLE}
    assert result.door_openings[0] == pytest.approx((60, 110, 156, 110))


def test_orphan_vector_arc_vetoes_single_without_claiming_furniture():
    leaves, arcs, _ = _scene()
    assert detect_doors(leaves[:1], arcs, [], [], None) == DoorResult()


@pytest.mark.parametrize("width", [1.75, 2.0, 2.35])
def test_wide_opening_alone_suppresses_half_door_without_inventing_a_leaf(width):
    leaves, arcs, ink = _scene(mirror=False)
    assert detect_doors(leaves + _walls(width * R), arcs, [], [], None, ink) == DoorResult()
    assert len(arcs) == 1


def test_blocked_leaf_is_never_used_to_complete_a_wide_opening():
    leaves, arcs, ink = _scene()
    result = detect_doors(leaves + _walls(2 * R), arcs, [], [], None, ink, blocked_line_indices={1})
    assert result == DoorResult()


def test_single_width_jamb_takes_precedence_over_more_distant_wall():
    leaves, arcs, ink = _scene(mirror=False)
    lines = leaves + _walls(R) + _walls(2 * R)[1:]
    result = detect_doors(lines, arcs, [], [], None, ink)
    assert result.line_labels == result.arc_labels == {0: SINGLE}
    assert result.verified_door_count == 1


def test_isolated_furniture_with_mirror_ink_cannot_claim_either_door_class():
    leaves, arcs, ink = _scene()
    arcs.pop()
    assert detect_doors(leaves, arcs, [], [], None, ink) == DoorResult()
    assert len(arcs) == 1


def test_chord_chain_needs_wall_opening_to_restore_a_single_swing():
    leaves, _, ink = _scene(mirror=False)
    points = HINGE + R * np.exp(-1j * np.linspace(0, np.pi / 2, 6))
    lines = leaves + [_line(p, q) for p, q in pairwise(points)]
    arcs = []
    assert detect_doors(lines, arcs, [], [], None, ink) == DoorResult()
    result = detect_doors(lines + _walls(R), arcs, [], [], None, ink)
    assert result.line_labels == result.arc_labels == {0: SINGLE}
    assert len(arcs) == 1
    assert arcs[0].rx == pytest.approx(R)


def _assert_arc(arc, hinge, start, end):
    assert (arc.large_arc, arc.sweep) == (0, 0)
    assert complex(arc.cx, arc.cy) == pytest.approx(hinge)
    assert complex(arc.x1, arc.y1) == pytest.approx(start)
    assert complex(arc.x2, arc.y2) == pytest.approx(end)
    assert (arc.rx, arc.ry) == pytest.approx((abs(start - hinge), abs(end - hinge)))


@pytest.mark.parametrize("right_r, label", [(R, DOUBLE), (30, "unequal_leaf_double_door")])
def test_clipped_pair_meets_on_opening_axis(right_r, label):
    mask = np.zeros((180, 240), dtype=bool)
    t = np.linspace(0, 1, 500)
    axis = np.exp(1j * np.radians(18))
    meeting = HINGE + R * axis
    far = meeting + right_r * axis
    leaves, arcs = [], []
    for h, sign in ((HINGE, 1), (far, -1)):
        # A slightly skewed leaf makes a naive 90-degree continuation miss the seam.
        radius = meeting - h
        angle = -sign * np.radians(87)
        tip = h + radius * np.exp(1j * angle)
        for path in (h + radius * np.exp(1j * angle * t), h + (tip - h) * t):
            mask[np.rint(path.imag).astype(int), np.rint(path.real).astype(int)] = True
        leaves.append(_line(h, tip))
        arcs.append(_arc(h, tip, h + radius * np.exp(1j * angle * 0.15)))

    result = detect_doors(leaves, arcs, [], [], None, SimpleNamespace(ink_mask=mask))
    assert result.arc_labels == result.line_labels == {0: label, 1: label}
    assert len(arcs) == 2
    _assert_arc(arcs[0], HINGE, meeting, complex(leaves[0].x2, leaves[0].y2))
    _assert_arc(arcs[1], far, complex(leaves[1].x2, leaves[1].y2), meeting)


@pytest.mark.parametrize("mirror", [False, True])
def test_refit_labels_only_longest_piece_and_keeps_external_indices(mirror):
    leaves, _, ink = _scene(mirror=mirror)
    lines = leaves + _walls(2 * R if mirror else R)
    tip, closed = HINGE - R * 1j, HINGE + R
    short = _arc(HINGE, HINGE + R * np.exp(-0.2j), closed)
    main = _arc(HINGE, tip, HINGE + R * np.exp(-0.3j))
    main.confidence, main.stroke_width, main.ink_width = 0.8, 2.5, 3.0
    protected = _arc(HINGE, tip, closed)
    protected.semantic = "annotation"
    unrelated = _arc(HINGE, closed, HINGE + R * 1j)
    arcs = [short, protected, main, unrelated]
    for _ in range(2):
        result = detect_doors(lines, arcs, [], [], None, ink)
        if mirror:
            assert result.arc_labels == {2: DOUBLE, 4: DOUBLE}
            assert result.line_labels == {0: DOUBLE, 1: DOUBLE}
            assert len(arcs) == 5
            _assert_arc(arcs[4], HINGE + 2 * R, tip + 2 * R, closed)
        else:
            assert result.arc_labels == {2: SINGLE}
            assert result.line_labels == {0: SINGLE}
            assert len(arcs) == 4
        assert arcs[0] is short and arcs[1] is protected and arcs[3] is unrelated
        _assert_arc(arcs[2], HINGE, closed, tip)
        assert (arcs[2].confidence, arcs[2].stroke_width, arcs[2].ink_width) == (0.8, 2.5, 3.0)


@pytest.mark.parametrize("full_quarter", [False, True])
def test_oblique_pair_requires_independent_quarter_ink_to_refit(full_quarter):
    leaves, arcs, ink = _scene(span=60)
    if full_quarter:
        ink.ink_mask |= _scene()[2].ink_mask
    tip = complex(leaves[0].x2, leaves[0].y2)
    fragment = _arc(HINGE, tip, HINGE + R * np.exp(-0.2j))
    arcs[0] = fragment
    result = detect_doors(leaves + _walls(2 * R), arcs, [], [], None, ink)
    assert result.arc_labels == {0: DOUBLE, 1: DOUBLE}
    if full_quarter:
        _assert_arc(arcs[0], HINGE, HINGE + R, tip)
    else:
        assert arcs[0] is fragment
