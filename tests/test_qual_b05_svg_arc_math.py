"""Geometric invariants for circular SVG paths and evaluator sampling."""

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

from png2svg.contracts import ArcPrimitive, DrawingContext, ReconstructionResult
from png2svg.evaluator import (
    arc_endpoint_to_center,
    sample_arc_points,
    sample_circle_points,
)
from png2svg.svg_writer import write_canonical_svg
from png2svg.validator import parse_constant_radius_arc, parse_svg_root


def _written_arcs(*arcs):
    drawing = ReconstructionResult(
        DrawingContext("arc-math", 128, 128), [], list(arcs), [], []
    )
    root = parse_svg_root(write_canonical_svg(drawing))
    paths = [
        parse_constant_radius_arc(path.attrib["d"]) for path in root.findall("{*}path")
    ]
    assert all(path is not None for path in paths)
    return paths


@pytest.mark.parametrize("start_deg", [30, 120, -150, -60])
@pytest.mark.parametrize(
    "span_deg, large, sweep", [(75, 0, 1), (-75, 0, 0), (255, 1, 1), (-255, 1, 0)]
)
def test_center_and_signed_span_in_each_quadrant(start_deg, span_deg, large, sweep):
    center = (7.25, -10.5)
    radius = 13.0

    def point(degrees):
        angle = math.radians(degrees)
        return (
            center[0] + radius * math.cos(angle),
            center[1] + radius * math.sin(angle),
        )

    actual = arc_endpoint_to_center(
        *point(start_deg), radius, large, sweep, *point(start_deg + span_deg)
    )
    expected = (*center, radius, math.radians(start_deg), math.radians(span_deg))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("large", [0, 1])
@pytest.mark.parametrize("sweep, midpoint", [(0, (0, 9)), (1, (8, 3))])
def test_undersized_radius_expands_to_a_directed_semicircle(large, sweep, midpoint):
    arc = (1, 2, 2, large, sweep, 7, 10)
    center_x, center_y, radius, _, span = arc_endpoint_to_center(*arc)
    assert (center_x, center_y, radius) == (4, 6, 5)
    assert span == pytest.approx(math.pi if sweep else -math.pi, abs=1e-14)
    points = sample_arc_points(*arc, step=100)
    np.testing.assert_allclose(points, [(1, 2), midpoint, (7, 10)], rtol=0, atol=1e-12)


@pytest.mark.parametrize("large", [0, 1])
def test_radius_one_ulp_above_half_chord_keeps_distinct_centers(large):
    half_chord = 100
    radius = math.nextafter(half_chord, math.inf)
    offset = math.sqrt(Fraction(radius) ** 2 - half_chord**2)
    center_x, center_y, effective, _, span = arc_endpoint_to_center(
        -half_chord, 0, radius, large, 1, half_chord, 0
    )
    assert (center_x, effective) == (0, radius)
    expected_y = -offset if large else offset
    assert center_y == pytest.approx(expected_y, rel=1e-12, abs=0)
    assert span == pytest.approx(2 * math.atan2(half_chord, expected_y), abs=1e-14)


@pytest.mark.parametrize("chord", [0.0, 1e-10])
def test_indistinguishable_endpoints_do_not_create_a_full_turn(chord):
    arc = (0, 3, 8, 1, 1, chord, 3)
    assert arc_endpoint_to_center(*arc) == (0, 3, 8, 0, 0)
    np.testing.assert_array_equal(sample_arc_points(*arc), [(0, 3), (chord, 3)])


@pytest.mark.parametrize("sweep, sign", [(0, -1), (1, 1)])
def test_short_chord_distinguishes_tiny_arc_from_almost_full_turn(sweep, sign):
    chord = 1e-7
    minor = (0, 3, 8, 0, sweep, chord, 3)
    major = (0, 3, 8, 1, sweep, chord, 3)
    angle = 2 * math.asin(chord / 16)
    assert arc_endpoint_to_center(*minor)[4] == pytest.approx(sign * angle, abs=1e-15)
    assert arc_endpoint_to_center(*major)[4] == pytest.approx(
        sign * (math.tau - angle), abs=1e-15
    )
    np.testing.assert_array_equal(sample_arc_points(*minor), [(0, 3), (chord, 3)])
    points = sample_arc_points(*major, step=2)
    assert points.shape == (27, 2)
    assert np.isfinite(points).all()
    np.testing.assert_allclose(
        points[[0, -1]], [(0, 3), (chord, 3)], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "large, sweep, middle_y", [(0, 0, 9), (0, 1, 7), (1, 0, 17), (1, 1, -1)]
)
def test_coarse_arc_preserves_endpoints_and_signed_sagitta(large, sweep, middle_y):
    """A half-chord of 3 and radius of 5 give sagittas of 1 and 9."""
    points = sample_arc_points(2, 8, 5, large, sweep, 8, 8, step=100)
    np.testing.assert_allclose(
        points, [(2, 8), (5, middle_y), (8, 8)], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("step, intervals", [(2.5, 16), (0.1, 76)])
def test_major_arc_has_uniform_signed_steps_across_angle_wrap(step, intervals):
    points = sample_arc_points(11, -6, 8, 1, 0, 3, 2, step=step)
    assert points.shape == (intervals + 1, 2)
    np.testing.assert_allclose(points[[0, -1]], [(11, -6), (3, 2)], rtol=0, atol=1e-12)
    offsets = points - (3, -6)
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 8, rtol=0, atol=1e-12)
    angles = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
    np.testing.assert_allclose(
        np.diff(angles), -1.5 * math.pi / intervals, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("large", [0, 1])
@pytest.mark.parametrize("sweep", [0, 1])
def test_reversing_endpoints_and_sweep_reverses_the_same_arc(large, sweep):
    forward = (-4, 11, 15.25, large, sweep, 16, 20)
    reverse = (16, 20, 15.25, large, 1 - sweep, -4, 11)
    first = arc_endpoint_to_center(*forward)
    second = arc_endpoint_to_center(*reverse)
    np.testing.assert_allclose(first[:3], second[:3], rtol=0, atol=1e-12)
    assert first[4] == pytest.approx(-second[4], abs=1e-12)
    np.testing.assert_allclose(
        sample_arc_points(*forward, step=0.875),
        sample_arc_points(*reverse, step=0.875)[::-1],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "radius, step, count", [(0.5, 3, 12), (10, 2, 32), (5, 0.1, 63)]
)
def test_circle_has_uniform_spacing_including_the_closing_gap(radius, step, count):
    points = sample_circle_points(5, -2, radius, step=step)
    assert points.shape == (count, 2)
    np.testing.assert_allclose(points[0], (5 + radius, -2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(points - (5, -2), axis=1), radius, rtol=0, atol=1e-12
    )
    gaps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    np.testing.assert_allclose(
        gaps, 2 * radius * math.sin(math.pi / count), rtol=0, atol=1e-12
    )


def test_subpixel_circle_survives_large_translation():
    shift = 2**30
    translated = sample_circle_points(shift, -shift, 0.125)
    reference = sample_circle_points(0, 0, 0.125)
    assert translated.dtype == np.float64
    assert np.isfinite(translated).all()
    np.testing.assert_allclose(
        translated - (shift, -shift), reference, rtol=0, atol=math.ulp(shift)
    )


@pytest.mark.parametrize("sweep", [0, 1])
def test_four_quarters_reconstruct_circle_without_duplicate_seams(sweep):
    stops = [(34, 15), (24, 25), (14, 15), (24, 5), (34, 15)]
    circle = sample_circle_points(24, 15, 10, step=2)
    if not sweep:
        stops.reverse()
        circle = np.roll(circle[::-1], 1, axis=0)
    quarters = [
        sample_arc_points(*start, 10, 0, sweep, *end, step=2)[:-1]
        for start, end in pairwise(stops)
    ]
    np.testing.assert_allclose(np.vstack(quarters), circle, rtol=0, atol=1e-12)


@pytest.mark.parametrize("large", [0, 1])
@pytest.mark.parametrize("sweep", [0, 1])
def test_writer_normalizes_sweep_to_zero_without_changing_the_sector(large, sweep):
    arc = ArcPrimitive(16, 20, 12.25, 12.25, large, sweep, 32, 27)
    (path,) = _written_arcs(arc)
    start, end = ((32, 27), (16, 20)) if sweep else ((16, 20), (32, 27))
    assert path == (*start, 12.25, large, 0, *end)
    original = sample_arc_points(16, 20, 12.25, large, sweep, 32, 27)
    expected = original[::-1] if sweep else original
    np.testing.assert_allclose(sample_arc_points(*path), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "start, end, rounded_end, expected_radius",
    [
        ((10.004, 12.004), (30.996, 22.996), (31, 23), 11.88),
        ((9.996, 11.996), (16.004, 20.004), (16, 20), 5.02),
    ],
)
def test_writer_minimum_radius_for_rounded_chord(
    start, end, rounded_end, expected_radius
):
    forward = ArcPrimitive(*start, 1, 1, 0, 0, *end)
    reverse = ArcPrimitive(*end, 1, 1, 0, 1, *start)
    (path,) = _written_arcs(forward, reverse)
    assert path == (10, 12, expected_radius, 0, 0, *rounded_end)
    minimum = math.dist(path[:2], path[-2:]) / 2 + 0.02
    assert path[2] - 0.01 < minimum <= path[2]


def test_writer_drops_only_chords_collapsed_by_rounding():
    collapsed = ArcPrimitive(10.001, 20, 5, 5, 1, 0, 10.004, 20)
    distinct = ArcPrimitive(10.001, 20, 5, 5, 1, 0, 10.006, 20)
    assert _written_arcs(collapsed, distinct) == [(10, 20, 5, 1, 0, 10.01, 20)]
