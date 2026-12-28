"""Micro-element capacity, grid exclusions and glyph scoring in the official evaluator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from png2svg.evaluator import (
    _official_capacity_f1,
    _official_primitive_samples,
    _parse_svg,
    evaluate_svg_pair_official,
)


WIDTH, HEIGHT = 300, 200


def _svg(body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" stroke="black" fill="none">{body}</svg>'
    )


def _score(pred: str, ref: str):
    report = evaluate_svg_pair_official(_svg(pred), _svg(ref), WIDTH, HEIGHT)
    assert report.valid and report.zero_score_reason is None
    return report


def _samples(body: str):
    return _official_primitive_samples(_parse_svg(_svg(body)))


def _horizontal(start: float, end: float, row: float, label: str = "wall") -> str:
    return (
        f'<line x1="{start}" y1="{row}" x2="{end}" y2="{row}" '
        f'data-semantic-name="{label}"/>'
    )


def _bubble(label: str, leader_end: float) -> str:
    circle = f'<circle cx="20" cy="40" r="10" data-semantic-name="{label}"/>'
    return circle + _horizontal(30, leader_end, 40, label)


def _text(content: str, center: float = 70, size: float = 20) -> str:
    return (
        f'<text x="{center}" y="60" font-size="{size}" text-anchor="middle" '
        f'dominant-baseline="central" stroke="none" fill="black">{content}</text>'
    )


def test_reversed_fractional_line_has_equal_midpoint_weights() -> None:
    points, weights, angles, radii, valid = _samples(_horizontal(12.4, 10, 20))["line"]
    np.testing.assert_allclose(points, [[12, 20], [11.2, 20], [10.4, 20]])
    np.testing.assert_allclose(weights, [0.8, 0.8, 0.8])
    assert valid.all() and not angles.any() and not radii.any()


def test_quarter_arc_samples_preserve_length_radius_and_midpoint_tangents() -> None:
    arc = '<path d="M 35 30 A 5 5 0 0 1 30 35"/>'
    points, weights, angles, radii, valid = _samples(arc)["arc"]
    assert points.shape == (8, 2)
    np.testing.assert_allclose(np.linalg.norm(points - [30, 30], axis=1), 5)
    np.testing.assert_allclose(weights, 5 * math.pi / 16)
    np.testing.assert_allclose(angles[[0, -1]], np.array([17, 31]) * math.pi / 32)
    assert valid.all() and (radii == 5).all()


def test_subpixel_capacity_can_split_across_neighbors_but_not_be_reused() -> None:
    whole = _samples(_horizontal(10, 10.75, 20))
    parts = _samples("".join(_horizontal(start, start + 0.25, 20) for start in (10, 10.25, 10.5)))
    assert _official_capacity_f1(whole, parts) == 1.0
    assert _official_capacity_f1(parts, whole) == 1.0
    repeated = _samples(_horizontal(10, 10.75, 20) * 2)
    assert _official_capacity_f1(repeated, parts) == pytest.approx(2 / 3)


def test_impossible_arc_chord_counts_as_unmatchable_length_even_against_itself() -> None:
    line = _horizontal(10, 30, 20)
    impossible = '<path d="M 10 20 A 4 4 0 0 1 20 20"/>'
    mixed = _samples(line + impossible)
    _, weights, _, _, valid = mixed["arc"]
    assert weights.sum() == pytest.approx(10)
    assert not valid.any()
    assert _official_capacity_f1(mixed, mixed) == pytest.approx(2 / 3)
    assert _score(line + impossible, line).vector_f1 == 0.8


@pytest.mark.parametrize(("offset", "expected"), [(4, 1.0), (4.001, 0.0)])
def test_parallel_line_distance_includes_four_pixels(offset: float, expected: float) -> None:
    report = _score(_horizontal(50, 10, 20 + offset), _horizontal(10, 50, 20))
    assert report.vector_f1 == report.per_class_f1["wall"] == expected


@pytest.mark.parametrize(("degrees", "expected"), [(14.9, 1), (15.1, 0), (165.1, 1), (164.9, 0)])
def test_short_lines_use_unoriented_tangent_tolerance(degrees: float, expected: int) -> None:
    radians = math.radians(degrees)
    end_x = 10 + 0.5 * math.cos(radians)
    end_y = 20 + 0.5 * math.sin(radians)
    pred = f'<line x1="10" y1="20" x2="{end_x}" y2="{end_y}"/>'
    assert _score(pred, _horizontal(10, 10.5, 20)).vector_f1 == expected


@pytest.mark.parametrize(
    ("ref_radius", "pred_radius", "matches"),
    [(8, 12, True), (8, 12.01, False), (40, 50, True), (40, 50.01, False),
     (40, 30, True), (40, 29.99, False)],
)
def test_arc_radius_tolerance_uses_four_pixels_or_quarter_reference_radius(
    ref_radius: float, pred_radius: float, matches: bool
) -> None:
    def short_arc(radius: float) -> str:
        return f'<path d="M 50 60 A {radius} {radius} 0 0 1 52 60"/>'

    report = _score(short_arc(pred_radius), short_arc(ref_radius))
    lengths = [2 * radius * math.asin(1 / radius) for radius in (ref_radius, pred_radius)]
    expected = 2 * min(lengths) / sum(lengths) if matches else 0.0
    assert report.vector_f1 == pytest.approx(expected, abs=1e-6)


def test_missing_axis_bubble_is_exempt_only_from_grid_semantics() -> None:
    wall = _horizontal(50, 150, 120)
    report = _score(wall, wall + _bubble("grid", 150))
    assert report.per_class_f1 == {"wall": 1.0}
    assert report.semantic_macro_f1 == 1.0
    assert report.vector_f1 == pytest.approx(200 / (200 + 120 + 20 * math.pi), abs=1e-6)
    assert 0 < report.render_f1 < 1


def test_grid_leader_longer_than_twelve_radii_remains_mandatory() -> None:
    wall = _horizontal(50, 150, 120)
    report = _score(wall, wall + _bubble("grid", 151))
    assert report.per_class_f1 == {"wall": 1.0, "grid": 0.0}
    assert report.semantic_macro_f1 == 0.5


def test_grid_mask_excludes_only_samples_within_four_pixels_of_reference_leader() -> None:
    axis = _horizontal(100, 120, 140, "grid")
    report = _score(axis + _bubble("grid", 64), axis + _bubble("annotation", 50))
    assert report.per_class_f1 == {"grid": 2 * 20 / (20 + 20 + 10)}


def test_predicted_bubble_cannot_supply_its_own_grid_exemption() -> None:
    wall = _horizontal(50, 150, 120)
    report = _score(wall + _bubble("grid", 50), wall)
    assert report.per_class_f1 == {"wall": 1.0, "grid": 0.0}


def test_text_matching_reserves_the_only_candidate_of_a_neighbor() -> None:
    pred = _text("A", 73) + _text("A", 62)
    ref = _text("A", 70) + _text("A", 78)
    assert _score(pred, ref).text_f1 == 1.0


def test_duplicate_glyph_reduces_only_the_ten_percent_text_component() -> None:
    glyph = _text("A")
    report = _score(glyph * 2, glyph)
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == 1.0
    assert report.text_f1 == pytest.approx(2 / 3, abs=1e-6)
    assert report.total_score == 96.67


@pytest.mark.parametrize(
    ("center", "size", "expected"),
    [(80, 20, 1), (80.01, 20, 0), (70, 10, 1), (70, 9.99, 0), (70, 40, 1), (70, 40.01, 0)],
)
def test_glyph_position_and_size_use_reference_height(
    center: float, size: float, expected: int
) -> None:
    assert _score(_text("A", center, size), _text("A")).text_f1 == expected


def test_split_diameter_code_counts_as_one_glyph() -> None:
    ref = _text("%%1<tspan>30</tspan>25")
    assert _score(_text("Ø25"), ref).text_f1 == 1.0
    assert _score(_text("X25"), ref).text_f1 == pytest.approx(2 / 3, abs=1e-6)
