"""Strict SVG scoring at geometry, assignment and report boundaries."""

import math

import pytest

from png2svg.evaluator import evaluate_svg_pair_strict


def _svg(body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" '
        f'viewBox="0 0 160 120" stroke="black" fill="none">{body}</svg>'
    )


def _score(pred: str, ref: str):
    report = evaluate_svg_pair_strict(_svg(pred), _svg(ref), 160, 120)
    assert report.valid
    assert report.zero_score_reason is None
    return report


def _line(x1, y1, x2, y2, *, semantic="wall", width=1.5) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke-width="{width}" data-semantic-name="{semantic}"/>'
    )


_CIRCLE = '<circle cx="80" cy="60" r="10" stroke-width="1.5" data-semantic-name="pile"/>'


def _point(degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return 80 + 10 * math.cos(angle), 60 + 10 * math.sin(angle)


def _arc(start, end, *, radius=10, sweep=1, semantic="pile", width=1.5) -> str:
    return (
        f'<path d="M {start[0]} {start[1]} A {radius} {radius} 0 0 {sweep} {end[0]} {end[1]}" '
        f'stroke-width="{width}" data-semantic-name="{semantic}"/>'
    )


@pytest.mark.parametrize(
    ("gap", "expected"),
    [(-0.01, 0.0), (0, 1.0), (4, 1.0), (4.01, 0.0)],
)
def test_reversed_vertical_parts_merge_only_across_small_nonnegative_gaps(gap, expected):
    pred = _line(40, 100, 40, 60 + gap) + _line(40, 60, 40, 20)
    report = _score(pred, _line(40, 20, 40, 100))
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.render_f1 == 1.0


def test_geometry_only_merge_still_respects_stroke_width():
    pred = _line(20, 60, 80, 60) + _line(80, 60, 140, 60, width=2)
    report = _score(pred, _line(20, 60, 140, 60))
    assert report.vector_f1 == report.semantic_macro_f1 == 0.0
    assert report.render_f1 == 1.0


def test_adjacent_lines_of_different_classes_do_not_merge_for_vector_or_semantic_matching():
    pred = _line(20, 60, 80, 60) + _line(80, 60, 140, 60, semantic="concrete_beam")
    report = _score(pred, _line(20, 60, 140, 60))
    assert report.vector_f1 == 0.0
    assert report.render_f1 == report.text_f1 == 1.0
    assert report.per_class_f1 == {"wall": 0.0, "concrete_beam": 0.0}
    assert report.semantic_macro_f1 == 0.0
    assert report.total_score == 30.0


@pytest.mark.parametrize("extra_on_prediction", [True, False])
def test_contained_overlap_charges_its_length_even_if_render_is_identical(extra_on_prediction):
    whole = _line(20, 60, 140, 60)
    overlap = whole + _line(110, 60, 50, 60)
    report = _score(overlap, whole) if extra_on_prediction else _score(whole, overlap)
    assert report.vector_f1 == report.semantic_macro_f1 == 2 * 120 / (180 + 120)
    assert report.render_f1 == 1.0
    assert report.total_score == 86.0


def test_global_assignment_leaves_the_only_compatible_reference_for_second_line():
    pred = _line(20, 42, 140, 42) + _line(20, 38, 140, 38)
    ref = _line(20, 40, 140, 40) + _line(20, 45, 140, 45)
    report = _score(pred, ref)
    assert report.vector_f1 == report.semantic_macro_f1 == 1.0
    assert report.total_score == 100.0


@pytest.mark.parametrize(("degrees", "expected"), [(14.99, 1.0), (15.01, 0.0)])
def test_short_line_angle_gate_inside_endpoint_tolerance(degrees, expected):
    angle = math.radians(degrees)
    pred = _line(40, 60, 40 + 10 * math.cos(angle), 60 + 10 * math.sin(angle))
    report = _score(pred, _line(40, 60, 50, 60))
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.render_f1 == 1.0


@pytest.mark.parametrize(("dx", "dy", "expected"), [(0, 4, 1.0), (4, 0, 1.0), (3, 3, 0.0)])
def test_endpoint_limit_is_an_inclusive_four_pixel_disk_not_a_square(dx, dy, expected):
    pred = _line(20, 60, 140 + dx, 60 + dy)
    report = _score(pred, _line(20, 60, 140, 60))
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.per_class_f1 == {"wall": expected}


@pytest.mark.parametrize("moving_end", ["start", "end"])
@pytest.mark.parametrize(("degrees", "expected"), [(14.99, 1.0), (15.01, 0.0)])
def test_arc_tangent_gate_at_each_endpoint_with_fixed_center_and_radius(moving_end, degrees, expected):
    start = _point(degrees if moving_end == "start" else 0)
    end = _point(90 + degrees if moving_end == "end" else 90)
    report = _score(_arc(start, end), _arc(_point(0), _point(90)))
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.render_f1 == 1.0


@pytest.mark.parametrize(("sweep", "expected"), [(0, 1.0), (1, 0.0)])
def test_short_arc_with_swapped_endpoints_requires_reversed_sweep(sweep, expected):
    # Both endpoints are within 4 px. Only toggling sweep as well preserves
    # the center and both tangents after aligning the traversal direction.
    start, end = _point(0), _point(10)
    report = _score(_arc(end, start, sweep=sweep), _arc(start, end))
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.per_class_f1 == {"pile": expected}
    assert report.render_f1 == 1.0


@pytest.mark.parametrize(("gap_radians", "expected"), [(0.049, 1.0), (0.051, 0.0)])
def test_circle_group_crossing_zero_respects_angular_gap_limit(gap_radians, expected):
    arcs = (
        _arc(_point(300), _point(60))
        + _arc(_point(60), _point(180))
        + _arc(_point(180), _point(300 - math.degrees(gap_radians)))
    )
    report = _score(arcs, _CIRCLE)
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.render_f1 == 1.0


def test_repeated_semicircle_cannot_replace_the_missing_half():
    first = _arc((70, 60), (90, 60))
    second = _arc((90, 60), (70, 60))
    incomplete = _score(first + first, _CIRCLE)
    assert incomplete.vector_f1 == incomplete.semantic_macro_f1 == 0.0
    redundant = _score(first + first + second, _CIRCLE)
    assert redundant.vector_f1 == redundant.semantic_macro_f1 == 0.8
    assert redundant.render_f1 == 1.0


def test_semicircles_of_different_classes_only_group_for_vector_score():
    arcs = _arc((70, 60), (90, 60)) + _arc((90, 60), (70, 60), semantic="wall")
    report = _score(arcs, _CIRCLE)
    assert report.vector_f1 == 1.0
    assert report.per_class_f1 == {"pile": 0.0, "wall": 0.0}
    assert report.semantic_macro_f1 == 0.0


def test_semicircles_with_different_strokes_do_not_form_one_circle():
    arcs = _arc((70, 60), (90, 60)) + _arc((90, 60), (70, 60), width=2)
    report = _score(arcs, _CIRCLE)
    assert report.vector_f1 == report.semantic_macro_f1 == 0.0
    assert report.render_f1 == 1.0


@pytest.mark.parametrize(("ref_radius", "expected"), [(9, 1.0), (5, 1.0), (4.99, 0.0)])
def test_impossible_arcs_share_a_chord_but_keep_the_original_radius(ref_radius, expected):
    pred = _arc((70, 60), (90, 60), radius=9)
    ref = _arc((70, 60), (90, 60), radius=ref_radius)
    report = _score(pred, ref)
    assert report.vector_f1 == report.semantic_macro_f1 == expected
    assert report.render_f1 == 1.0


def test_impossible_arc_is_neither_an_enlarged_semicircle_nor_a_line():
    pred = _arc((70, 60), (90, 60), radius=9.99)
    semicircle = _score(pred, _arc((70, 60), (90, 60)))
    assert semicircle.vector_f1 == semicircle.semantic_macro_f1 == 0.0
    assert semicircle.render_f1 < 1.0
    chord = _score(pred, _line(70, 60, 90, 60, semantic="pile"))
    assert chord.vector_f1 == chord.semantic_macro_f1 == 0.0
    assert chord.render_f1 == 1.0


def test_coincident_arc_endpoints_are_invalid_but_do_not_disqualify_valid_siblings():
    pred = _svg(_arc((70, 60), (70, 60)) + _CIRCLE)
    report = evaluate_svg_pair_strict(pred, _svg(_CIRCLE), 160, 120)
    assert not report.valid
    assert report.zero_score_reason is None
    assert report.per_class_f1 == {"pile": 1.0}
    assert report.vector_f1 == report.render_f1 == 1.0
    assert report.total_score == 100.0


def _text(content: str) -> str:
    return f'<text x="60" y="60" font-size="12" stroke="none" fill="black">{content}</text>'


def test_text_mismatch_does_not_penalize_empty_geometry_or_create_classes():
    report = _score(_text("7"), _text("8"))
    assert report.text_f1 == 0.0
    assert report.per_class_f1 == {}
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == 1.0
    assert report.total_score == 90.0


@pytest.mark.parametrize("empty_prediction", [True, False])
def test_one_empty_drawing_only_receives_the_empty_text_score(empty_prediction):
    line = _line(20, 60, 140, 60)
    report = _score("", line) if empty_prediction else _score(line, "")
    assert report.per_class_f1 == {"wall": 0.0}
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == 0.0
    assert report.text_f1 == 1.0
    assert report.total_score == 10.0


def test_valid_zero_score_retains_the_unmatched_class():
    pred = _line(20, 20, 140, 20) + _text("7")
    ref = _line(20, 100, 140, 100) + _text("8")
    report = _score(pred, ref)
    assert report.per_class_f1 == {"wall": 0.0}
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == report.text_f1 == 0.0
    assert report.total_score == 0.0


def test_fatal_viewbox_error_zeros_even_identical_content_and_preserves_problem_id():
    ref = _svg(_CIRCLE + _text("7"))
    pred = ref.replace('viewBox="0 0 160 120"', 'viewBox="1 0 160 120"')
    report = evaluate_svg_pair_strict(pred, ref, 160, 120, problem_id="B01")
    assert report.problem_id == "B01"
    assert not report.valid
    assert "viewBox" in report.zero_score_reason
    assert report.per_class_f1 == {}
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == report.text_f1 == 0.0
    assert report.total_score == 0.0
