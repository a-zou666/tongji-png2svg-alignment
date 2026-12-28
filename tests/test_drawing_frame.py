"""Synthetic geometry tests independent of the official drawing directories."""

import math
from dataclasses import replace

import numpy as np
import pytest

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    ConnectedGlyph,
    LinePrimitive,
)
from png2svg.drawing_frame import DrawingFrame, FrameSet, estimate_drawing_frames


def _segment(angle, center, length):
    theta = math.radians(angle)
    dx, dy = math.cos(theta) * length / 2, math.sin(theta) * length / 2
    x, y = center
    return LinePrimitive(x - dx, y - dy, x + dx, y + dy)


def _grid(angle, center=(600, 700), count=8, length=320):
    """Rotate a centered grid independently of the implementation's transforms."""
    result = []
    for axis in (angle, angle + 90):
        theta = math.radians(axis)
        for offset in np.linspace(-0.45 * length, 0.45 * length, count):
            x = center[0] - offset * math.sin(theta)
            y = center[1] + offset * math.cos(theta)
            result.append(_segment(axis, (x, y), length))
    return result


@pytest.mark.parametrize(
    "rotations",
    [(0,), (15,), (0, -7.7), (0, 29.8), (0, 24.7, -25), (-12, 31.5), (-12, 8, 28, -37)],
)
def test_wings_and_local_selection(rotations):
    centers = [(450 + 900 * i, 700) for i in range(len(rotations))]
    wings = [
        _grid(angle, center, 14 - 2 * i)
        for i, (angle, center) in enumerate(zip(rotations, centers))
    ]
    lines = [line for wing in wings for line in wing]
    if rotations[0] != 0:
        lines.append(_segment(0, (20, 50), 32))  # A small cardinal annotation.
    original = [replace(line) for line in lines]
    result = estimate_drawing_frames(lines)
    assert lines == original
    assert len(result.frames) == len(rotations)
    assert result.primary is result.frames[0]
    assert result.non_cardinal_angles_deg() == pytest.approx(
        tuple(a for a in rotations if a)
    )
    assert result.non_cardinal_angles_deg(min_weight=1) == ()
    assert not result.has_curved_wing
    fractions = [frame.weight_fraction for frame in result.frames]
    assert fractions == sorted(fractions, reverse=True)
    for frame, angle, wing, (x, y) in zip(result.frames, rotations, wings, centers):
        assert 0 <= frame.theta_rad < math.pi / 2
        assert frame.theta_deg == pytest.approx(angle % 90)
        assert result.best_frame_for_bbox(x - 80, y - 50, x + 80, y + 50) is frame
        assert result.best_frame_for_line(wing[-1]) is frame
        assert result.best_frame_for_line(LinePrimitive(x, y, x, y)) is frame


def test_circular_histogram_and_incidental_parallel_lines():
    lines = _grid(0.6) + _grid(-0.6)
    lines += [_segment(27, (900, 1000 + d), 135) for d in range(0, 120, 8)]
    lines += [_segment(-35, (200, 200), 7) for _ in range(1000)]
    result = estimate_drawing_frames(lines)
    assert len(result.frames) == 1
    assert result.primary.theta_deg == pytest.approx(0)
    assert result.primary.weight_fraction == pytest.approx(
        32 * 320 / (32 * 320 + 15 * 135)
    )
    assert not result.has_curved_wing


def test_projection_round_trip_and_axis_masks():
    frame = estimate_drawing_frames(_grid(15)).primary
    xy = np.random.default_rng(42).uniform(-1000, 5000, (1000, 2))
    uv = frame.project_points(xy)
    assert uv.shape == (1000, 2)
    np.testing.assert_allclose(frame.unproject_points(uv), xy, atol=1e-9, rtol=0)
    np.testing.assert_allclose(frame.project_points([frame.origin]), [[0, 0]])
    np.testing.assert_allclose(
        frame.unit_u, [math.cos(math.pi / 12), math.sin(math.pi / 12)]
    )
    np.testing.assert_allclose(
        frame.unit_v, [-math.sin(math.pi / 12), math.cos(math.pi / 12)]
    )
    lines = [_segment(a, (0, 0), 100) for a in [15, 195, 105, -75, 18.4, 18.6, -30]]
    lines.append(LinePrimitive(1, 1, 1, 1))
    is_u, is_v = frame.classify_line_axes(lines)
    assert is_u.dtype == is_v.dtype == np.bool_
    assert is_u.tolist() == [True, True, False, False, True, False, False, False]
    assert is_v.tolist() == [False, False, True, True, False, False, False, False]
    assert not frame.classify_line_axes(lines, tol_deg=3)[0][4]
    assert frame.project_points([]).shape == (0, 2)
    assert frame.classify_line_axes([])[0].shape == (0,)
    assert DrawingFrame(-math.pi / 6).theta_deg == pytest.approx(60)


def test_curved_wing_across_signed_angle_seam():
    main = _grid(0, count=50)
    bent, scattered = [], []
    angles = (34.5, 42.4, 47.6, 55.6)
    for i, (angle, count) in enumerate(zip(angles, [3, 4, 15, 3])):
        for j in range(count):
            bent.append(_segment(angle, (800 + i * 150, 900 + j * 8), 100))
            scattered.append(_segment(angle, (400 + i * 1000, 900 + j * 8), 100))
    result = estimate_drawing_frames(main + bent)
    assert result.has_curved_wing
    assert len(result.frames) == 1
    assert sorted(t.theta_deg for t in result.local_tangents) == pytest.approx(angles)
    assert not estimate_drawing_frames(main + scattered).has_curved_wing


def _swings(radius, factor=1.0, count=12):
    r = radius * factor
    lines, arcs = [], []
    for i in range(count):
        x, y = (150 + 200 * i) * factor, 500 * factor
        # Omitting the stored center exercises recovery from SVG parameters.
        arcs.append(ArcPrimitive(x + r, y, r, r, 0, 1, x, y + r))
        lines.append(LinePrimitive(x + r, y, x, y))
    return lines, arcs


def test_physical_scale_spread_and_sheet_independence():
    circles = [CirclePrimitive(150 + i * 200, 200, 23) for i in range(8)]
    glyphs = [
        ConnectedGlyph((x, 193, x + 8, 207), None, (x + 4, 200), 65)
        for x in range(146, 1700, 200)
    ]
    scales = []
    for radius in (18, 79):
        lines, arcs = _swings(radius)
        # Duplicated false observations, small semicircles and large facade arcs.
        junk = [
            ArcPrimitive(0, 0, 30, 30, 0, 1, 30, 30),
            ArcPrimitive(0, 0, 14, 14, 0, 1, 28, 0),
            ArcPrimitive(2000, 0, 2000, 2000, 0, 1, 0, 2000),
        ]
        scale = estimate_drawing_frames(
            lines, arcs + junk * 50, circles, glyph_components=glyphs
        ).scale
        assert scale.door_r_median == pytest.approx(radius)
        assert scale.door_r_range[0] < radius < scale.door_r_range[1]
        assert scale.px_per_m == pytest.approx(radius / 0.9)
        assert 0.8 <= scale.scale_confidence <= 1
        assert scale.glyph_h_median == 14
        assert scale.bubble_r_median == 23
        scales.append(scale)
    small, large = scales
    assert large.px_per_m / small.px_per_m == pytest.approx(4.45, rel=0.02)
    assert large.col_size_range[0] > small.col_size_range[0] * 4
    assert large.wall_gap_median > small.wall_gap_median * 4
    assert large.tread_pitch_median > small.tread_pitch_median * 4


@pytest.mark.parametrize("factor", [0.5, 0.75, 1.5, 2.0])
def test_resize_equivariance_and_arc_only_evidence(factor):
    lines, arcs = _swings(36, factor)
    kwargs = {"width": int(4120 * factor), "height": int(2900 * factor)}
    scale = estimate_drawing_frames(lines, arcs, **kwargs).scale
    assert scale.px_per_m == pytest.approx(40 * factor)
    _, isolated = _swings(79, factor)
    sparse = estimate_drawing_frames([], isolated, **kwargs).scale
    assert sparse.door_r_median == pytest.approx(79 * factor)
    assert 0 < sparse.scale_confidence < scale.scale_confidence


def test_rotated_stair_and_independent_wall_pairs():
    angle = math.radians(29.8)
    c, s = math.cos(angle), math.sin(angle)

    def point(x, y):
        return (800 + c * x - s * y, 400 + s * x + c * y)

    treads = [_segment(29.8, point(0, i * 21), 120) for i in range(8)]
    treads.append(LinePrimitive(*point(-60, 0), *point(-60, 7 * 21)))
    walls = [
        _segment(29.8, point(x, y), 280)
        for x in (600, 1500, 2400)
        for y in (0, 11, 150, 161, 300, 311)
    ]
    scale = estimate_drawing_frames(walls + treads).scale
    assert scale.wall_gap_median == pytest.approx(11)
    assert scale.tread_pitch_median == pytest.approx(21)
    assert scale.wall_gap_range[0] < 11 < scale.wall_gap_range[1]
    assert scale.tread_pitch_range[0] < 21 < scale.tread_pitch_range[1]
    assert scale.px_per_m == pytest.approx(60)
    assert estimate_drawing_frames(walls).scale.px_per_m == pytest.approx(11 / 0.225)


def test_empty_and_duplicate_evidence_fallback():
    empty = estimate_drawing_frames([])
    assert len(empty.frames) == 1
    assert empty.primary.theta_rad == empty.primary.weight_fraction == 0
    assert empty.scale.scale_confidence == 0
    assert empty.scale.px_per_m > 0
    lines, arcs = _swings(79, count=1)
    sparse = estimate_drawing_frames(lines, arcs * 30, [CirclePrimitive(0, 0, 40)])
    assert sparse.scale == empty.scale
    with pytest.raises(ValueError, match="positive"):
        estimate_drawing_frames([], width=0)
    with pytest.raises(ValueError, match="finite"):
        estimate_drawing_frames([LinePrimitive(0, 0, math.nan, 40)])


def test_conflicting_physical_cues_preserve_direct_measurements():
    lines, arcs = _swings(72)
    steps = [LinePrimitive(100, y, 180, y) for y in range(100, 171, 10)]
    steps.append(LinePrimitive(100, 100, 100, 170))
    strong = estimate_drawing_frames(lines + steps, arcs).scale
    assert strong.px_per_m == pytest.approx(80)
    assert (
        0
        < strong.scale_confidence
        < estimate_drawing_frames(lines, arcs).scale.scale_confidence
    )
    weak = estimate_drawing_frames(steps, arcs).scale
    assert weak.px_per_m == pytest.approx(10 / 0.35)
    for scale in (strong, weak):
        assert scale.door_r_median == 72
        assert scale.tread_pitch_median == 10


def test_manual_frame_set_keeps_primary_invariant():
    scale = estimate_drawing_frames([]).scale
    assert FrameSet((), scale).primary.weight_fraction == 0
    a, b = DrawingFrame(0, 0.2), DrawingFrame(0.3, 0.8)
    assert FrameSet((a, b), scale).frames == (b, a)
