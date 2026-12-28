"""Orientation and scale checks using geometry independent of the estimator."""

import math
from itertools import pairwise

import pytest

from png2svg.contracts import ArcPrimitive, CirclePrimitive, LinePrimitive
from png2svg.drawing_frame import estimate_drawing_frames


def _wing(angle, center, count, length):
    """Make a square grid with count lines in each of two perpendicular directions."""
    theta = math.radians(angle)
    unit = complex(math.cos(theta), math.sin(theta))
    lines = []
    for axis in (unit, 1j * unit):
        for i in range(count):
            offset = length * (i / (count - 1) - 0.5)
            a = center + axis * complex(-length / 2, offset)
            b = center + axis * complex(length / 2, offset)
            lines.append(LinePrimitive(a.real, a.imag, b.real, b.imag))
    return lines


@pytest.mark.parametrize(
    ("dense_angle", "long_angle", "signed_angles"),
    [
        (0, 30, (30,)),
        (45, 0, (-45,)),
        (60, 0, (-30,)),
        (30, 45, (30, -45)),
        (30, 60, (30, -30)),
        (45, 60, (-45, -30)),
    ],
)
def test_two_wings_rank_by_capped_support_and_keep_local_axes(
    dense_angle, long_angle, signed_angles
):
    dense = _wing(dense_angle, 900 + 1200j, count=5, length=450)
    long = _wing(long_angle, 3100 + 1200j, count=3, length=900)
    result = estimate_drawing_frames(long + dense)

    # The six 900 px lines win by raw length, but each contributes at most 600 px.
    assert len(result.frames) == 2
    assert not result.has_curved_wing
    assert result.non_cardinal_angles_deg() == pytest.approx(signed_angles)
    primary, secondary = result.frames
    assert (primary.theta_deg, secondary.theta_deg) == pytest.approx(
        (dense_angle, long_angle)
    )
    assert (primary.weight_fraction, secondary.weight_fraction) == pytest.approx(
        (5 / 9, 4 / 9)
    )
    assert result.best_frame_for_bbox(850, 1150, 950, 1250) is primary
    assert result.best_frame_for_bbox(3050, 1150, 3150, 1250) is secondary
    for wing, frame in ((dense, primary), (long, secondary)):
        assert all(result.best_frame_for_line(line) is frame for line in wing)
        u, v = frame.classify_line_axes(wing)
        half = len(wing) // 2
        assert u.tolist() == [True] * half + [False] * half
        assert v.tolist() == [False] * half + [True] * half


def test_quarter_turn_between_wings_uses_one_orthogonal_frame():
    a = _wing(0, 900 + 1200j, count=5, length=450)
    b = _wing(90, 3100 + 1200j, count=3, length=900)
    result = estimate_drawing_frames(a + b)
    assert len(result.frames) == 1
    assert result.primary.theta_deg == pytest.approx(0)
    assert result.primary.weight_fraction == pytest.approx(1)
    assert result.non_cardinal_angles_deg() == ()


@pytest.mark.parametrize("width,height", [(2060, 1456), (2913, 4120), (8240, 5826)])
def test_isolated_doorless_outline_and_circles_use_canvas_scale(width, height):
    factor = max(width, height) / 4120
    corners = [(200, 200), (520, 200), (520, 380), (200, 380), (200, 200)]
    outline = [
        LinePrimitive(x * factor, y * factor, u * factor, v * factor)
        for (x, y), (u, v) in pairwise(corners)
    ]
    circles = [
        CirclePrimitive(x * factor, 800 * factor, 31 * factor)
        for x in (300, 600, 900, 1200)
    ]
    result = estimate_drawing_frames(outline, circles=circles, width=width, height=height)

    assert result.primary.weight_fraction == pytest.approx(1)
    scale = result.scale
    assert scale.bubble_r_median == pytest.approx(31 * factor)
    assert scale.scale_confidence == 0
    assert scale.px_per_m == pytest.approx(40 * factor)
    assert scale.door_r_median == pytest.approx(36 * factor)
    assert scale.wall_gap_median == pytest.approx(9 * factor)
    assert scale.tread_pitch_median == pytest.approx(14 * factor)


def _wall_pairs(count, gap=18):
    lines = []
    for i in range(count):
        x, y = 300 + 900 * (i // 3), 350 + 140 * (i % 3)
        for offset in (0, gap):
            lines.append(LinePrimitive(x, y + offset, x + 240, y + offset))
    return lines


@pytest.mark.parametrize("count,expected_gap", [(2, 9), (3, 18), (7, 18)])
def test_local_wall_gap_precedes_sheet_calibration(count, expected_gap):
    scale = estimate_drawing_frames(_wall_pairs(count)).scale
    assert scale.wall_gap_median == pytest.approx(expected_gap)
    assert scale.wall_gap_range[0] < expected_gap < scale.wall_gap_range[1]
    assert scale.scale_confidence == 0
    assert scale.px_per_m == pytest.approx(40)
    assert scale.door_r_median == pytest.approx(36)


def test_eighth_distributed_wall_pair_can_calibrate_a_doorless_sheet():
    scale = estimate_drawing_frames(_wall_pairs(8)).scale
    assert scale.wall_gap_median == pytest.approx(18)
    assert scale.px_per_m == pytest.approx(80)
    assert 0 < scale.scale_confidence < 0.25
    assert scale.door_r_median == pytest.approx(72)


def test_wall_gap_disagreement_reduces_confidence_without_moving_stair_scale():
    treads = [
        LinePrimitive(3200, y, 3320, y) for y in (1100 + 14.7 * i for i in range(6))
    ]
    treads.append(LinePrimitive(3200, 1100, 3200, 1173.5))
    narrow = estimate_drawing_frames(treads + _wall_pairs(8, gap=6)).scale
    wide = estimate_drawing_frames(treads + _wall_pairs(8, gap=34)).scale
    assert 0 < wide.scale_confidence < narrow.scale_confidence <= 1
    for scale, gap in ((narrow, 6), (wide, 34)):
        assert scale.wall_gap_median == pytest.approx(gap)
        assert scale.wall_gap_range[0] < gap < scale.wall_gap_range[1]
        assert scale.tread_pitch_median == pytest.approx(14.7)
        assert scale.px_per_m == pytest.approx(42)


def test_disparate_door_radii_keep_the_median_but_fall_back_to_canvas_scale():
    def measure(radii):
        leaves, swings = [], []
        for i, r in enumerate(radii):
            x, y = 300 + 200 * i, 700
            leaves.append(LinePrimitive(x, y, x + r, y))
            swings.append(ArcPrimitive(x + r, y, r, r, 0, 1, x, y + r, cx=x, cy=y))
        return estimate_drawing_frames(leaves, arcs=swings).scale

    spread = measure((30, 30, 60, 60))
    tight = measure((45, 45, 45, 45))
    assert spread.door_r_median == tight.door_r_median == 45
    assert spread.scale_confidence == 0
    assert spread.px_per_m == pytest.approx(40)
    assert tight.scale_confidence > 0
    assert tight.px_per_m == pytest.approx(50)
