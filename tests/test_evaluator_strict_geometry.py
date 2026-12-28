"""Geometric invariants for the strict ruler."""

import math

import pytest

from png2svg.evaluator import (
    LOOSE_RULER_VERSION,
    STRICT_RULER_VERSION,
    _ParsedLine,
    _strict_merge_collinear,
    _strict_merge_lines,
    evaluate_svg_pair_official,
    evaluate_svg_pair_strict,
)


def _svg(body):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="180" '
        f'viewBox="0 0 240 180" fill="none" stroke="black">{body}</svg>'
    )


def _score(pred, ref, evaluator=evaluate_svg_pair_strict):
    report = evaluator(_svg(pred), _svg(ref), 240, 180)
    assert report.valid
    return report


def _arc(start, end, sweep, large=0):
    return f'<path d="M {start} A 30 30 0 {large} {sweep} {end}" data-semantic-name="pile"/>'


@pytest.mark.parametrize("large", [0, 1])
@pytest.mark.parametrize("end", ["100 130", "129.98 101"])
def test_reversing_traversal_preserves_short_and_long_arcs(large, end):
    ref = _arc("130 100", end, 1, large)
    reverse = _arc(end, "130 100", 0, large)
    report = _score(reverse, ref)
    assert report.vector_f1 == report.semantic_macro_f1 == 1
    assert _score(_arc(end, "130 100", 1, large), ref).vector_f1 == 0
    assert _score(_arc(end, "130 100", 0, 1 - large), ref).vector_f1 == 0


def test_reversed_half_does_not_turn_a_duplicate_into_a_circle():
    half = _arc("70 100", "130 100", 1)
    reverse = _arc("130 100", "70 100", 0)
    other = _arc("70 100", "130 100", 0)
    circle = '<circle cx="100" cy="100" r="30" data-semantic-name="pile"/>'
    assert _score(half + reverse, circle).vector_f1 == 0
    assert _score(half + other, circle).vector_f1 == 1


def _line(x1, y1, x2, y2, name="wall"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" data-semantic-name="{name}"/>'


def test_near_vertical_endpoints_match_across_canonical_order_boundary():
    pred = _line(50, 10, 49.98, 160)
    ref = _line(50, 160, 50, 10)
    assert _score(pred, ref).vector_f1 == _score(ref, pred).vector_f1 == 1


@pytest.mark.parametrize(
    "gap, shift, angle, expected",
    [
        (4, 0, 0, 1),
        (4.01, 0, 0, 0),
        (-0.01, 0, 0, 0),
        (1, 0.5, 0.01, 0),
        (2, 0.49, 0, 0),
        (1, 0.51, 0, 0),
        (1, 0, 0.5, 0),
    ],
)
def test_subpixel_join_tolerances(gap, shift, angle, expected):
    a = _line(10, 50, 120, 50)
    y = 50 + shift
    b = _line(210, y + (90 - gap) * math.tan(math.radians(angle)), 120 + gap, y)
    ref = _line(10, 50, 210, 50)
    for body in [a + b, b + a]:
        report = _score(body, ref)
        assert report.vector_f1 == report.semantic_macro_f1 == expected


@pytest.mark.parametrize("tilt", [-0.02, 0.02])
@pytest.mark.parametrize("gap", [0, 4])
def test_tilt_on_longer_segment_at_both_gap_limits(tilt, gap):
    pred = _line(10, 10, 10, 70) + _line(10.5, 70 + gap, 10.5 + tilt, 160)
    report = _both(pred, _line(10, 10, 10, 160))
    assert report.vector_f1 == report.loose.vector_f1 == 0


def test_parallel_tracks_prefer_exact_cad_continuations_over_nearer_endpoints():
    def segment(x, end, y):
        return _ParsedLine(x, y, end, y, 1, "wall")

    parts = [
        segment(0, 70, 0),
        segment(74, 120, 0),
        segment(0, 71, 0.4),
        segment(71, 120, 0.4),
    ]
    expected = [segment(0, 120, 0.4), segment(0, 120, 0)]
    assert _strict_merge_lines(parts) == _strict_merge_lines(parts[::-1]) == expected
    assert len(_strict_merge_lines([segment(0, 90, 0), segment(0, 90, 0.5)])) == 2
    assert len(_strict_merge_lines([segment(0, 90, 0), segment(90, 120, 1)])) == 2
    steps = [segment(0, 60, 0), segment(60, 100, 0.5), segment(100, 120, 1)]
    assert len(_strict_merge_lines(steps)) == 3
    small_steps = [segment(0, 60, 0), segment(60, 100, 0.04), segment(100, 120, 0.08)]
    assert len(_strict_merge_lines(small_steps)) == 2


def test_diagonal_cad_split_and_translated_join():
    ref = _line(10, 10, 150, 150)
    parts = _line(150, 150, 75, 75) + _line(10, 10, 75, 75)
    assert _score(parts, ref).total_score == 100
    far = 1_000_000
    tilted = [
        _ParsedLine(far, far, far + 100, far, 1, "wall"),
        _ParsedLine(far + 101, far + 0.5, far + 180, far + 0.51, 1, "wall"),
    ]
    assert len(_strict_merge_lines(tilted)) == 2
    tilted[1] = _ParsedLine(far + 101, far + 0.04, far + 180, far + 0.05, 1, "wall")
    assert len(_strict_merge_lines(tilted)) == 1
    assert len(_strict_merge_collinear(tilted)) == 2


def _both(pred, ref, *, grid_exemption=True):
    result = evaluate_svg_pair_strict(
        _svg(pred), _svg(ref), 240, 180, include_loose=True, grid_exemption=grid_exemption
    )
    assert result.valid and result.loose.valid
    return result


@pytest.mark.parametrize(
    "gap, shift, angle, expected",
    [
        (2, 0.49, 0, 0),  # A1 parallel tracks
        (1, 0, 0, 1),  # exact collinearity is accepted by both
        (1, 0.05, 0.01, 1),  # inclusive normal and angle limits
        (1, 0.0501, 0, 0),
        (1, 0, 0.0101, 0),
        (3, 0.0502, 0.009, 0),  # first baseline fails, neighbour normal passes
        (3, 0.0498, -0.009, 0),  # neighbour normal fails, baseline passes
        (4, 0, 0, 1),
        (4.01, 0, 0, 0),
        (-0.01, 0, 0, 0),
    ],
)
def test_loose_join_checks_both_sides_of_first_seam(gap, shift, angle, expected):
    a = _line(10, 50, 120, 50)
    y = 50 + shift
    b = _line(210, y + (90 - gap) * math.tan(math.radians(angle)), 120 + gap, y)
    ref = _line(10, 50, 210, 50)
    for pred in (a + b, b + a):
        report = _both(pred, ref)
        assert report.loose.vector_f1 == report.loose.semantic_macro_f1 == expected
        exact = shift == angle == 0 and 0 <= gap <= 4
        assert report.vector_f1 == report.semantic_macro_f1 == int(exact)
        assert report.loose.render_f1 == report.render_f1
        assert report.loose.text_f1 == report.text_f1
        assert report.split_sensitivity == round(report.loose.total_score - report.total_score, 2)


def test_loose_drift_is_measured_to_the_original_support():
    base = _ParsedLine(0, 0, 1000, 0, 1, "wall")
    for end, expected in [(0.1, 1), (0.1001, 2)]:
        other = _ParsedLine(1001, 0.04, 1601, end, 1, "wall")
        assert len(_strict_merge_lines([base, other])) == expected


def test_later_seam_checks_the_actual_tip_axis_as_well_as_the_baseline():
    base = _ParsedLine(0, 0, 300, 0, 1, "wall")
    tilted = _ParsedLine(301, 0.01, 501, -0.02, 1, "wall")
    # Horizontal normal step = 0.0498, tilted tip normal step = 0.05025.
    outside = _ParsedLine(504, 0.0298, 604, 0.0298, 1, "wall")
    inside = _ParsedLine(504, 0.029, 604, 0.029, 1, "wall")
    assert len(_strict_merge_lines([base, tilted, outside])) == 2
    assert len(_strict_merge_lines([base, tilted, inside])) == 1


def test_dense_short_parts_keep_separate_tracks_and_multiplicity():
    # Six staggered short segments are all within the 4 px endpoint search.
    parts = [_ParsedLine(i, i * 0.06, i + 1, i * 0.06, 1, "wall") for i in range(6)]
    for merge in (_strict_merge_collinear, _strict_merge_lines):
        assert len(merge(parts)) == len(merge(parts[::-1])) == 6
        assert len(merge(parts * 2)) == 12


def test_cross_semantic_lines_do_not_fuse_in_vector_or_class_matching():
    a = _line(10, 50, 120, 50)
    b = _line(120, 50, 210, 50, "concrete_beam")
    ref = _line(10, 50, 210, 50)
    for pred, target in ((a + b, ref), (ref, a + b)):
        result = _both(pred, target)
        assert result.vector_f1 == result.loose.vector_f1 == 0
        assert result.semantic_macro_f1 == result.loose.semantic_macro_f1 == 0
    # Labels still do not affect matching across drawings.
    assert _score(_line(10, 50, 210, 50, "grid"), ref).vector_f1 == 1


def test_diagnostics_do_not_replace_conservative_report_or_mask_fatal_errors():
    pred = _line(10, 50, 120, 50) + _line(122, 50.04, 210, 50.04)
    ref = _line(10, 50, 210, 50)
    default = _score(pred, ref)
    result = _both(pred, ref)
    assert default.loose is default.split_sensitivity is None
    assert default.ruler_version == result.ruler_version == STRICT_RULER_VERSION
    assert result.loose.ruler_version == LOOSE_RULER_VERSION
    assert default.total_score == result.total_score == 30
    assert result.loose.total_score == 100 and result.split_sensitivity == 70
    # Joining reference pieces can also break a previously valid assignment.
    shorter = _both(_line(10, 50, 120, 50), pred)
    assert shorter.split_sensitivity == round(shorter.loose.total_score - shorter.total_score, 2)
    assert shorter.split_sensitivity < 0
    fatal = evaluate_svg_pair_strict("<svg", _svg(ref), 240, 180, include_loose=True)
    assert fatal.zero_score_reason == fatal.loose.zero_score_reason
    assert fatal.total_score == fatal.loose.total_score == fatal.split_sensitivity == 0


def _bubble(name="grid", end=50):
    return f'<circle cx="20" cy="30" r="10" data-semantic-name="{name}"/>' + _line(
        30, 30, end, 30, name
    )


@pytest.mark.parametrize(
    "pred, ref, expected",
    [
        (_bubble(), _bubble("annotation"), {}),
        (_bubble("annotation"), _bubble(), {}),
        ("", _bubble(end=150), {}),
        ("", _bubble(end=151), {"grid": 0}),
        (_bubble(), "", {"grid": 0}),
        (_bubble("wall"), _bubble(), {"wall": 0}),
    ],
)
def test_grid_exclusion_is_reference_only_like_official(pred, ref, expected):
    strict = _score(pred, ref)
    official = _score(pred, ref, evaluate_svg_pair_official)
    assert strict.per_class_f1 == official.per_class_f1 == expected
    if not pred:
        assert strict.vector_f1 == strict.render_f1 == 0


def test_grid_exclusion_is_local_and_does_not_dilute_other_classes():
    axis = _line(100, 140, 120, 140, "grid")
    pred = axis + _bubble(end=64)
    ref = axis + _bubble("annotation")
    assert _score(pred, ref).per_class_f1 == {"grid": 0.8}
    wall = _line(10, 100, 130, 100)
    report = _score(wall, _bubble())
    assert report.per_class_f1 == {"wall": 0}
    assert report.semantic_macro_f1 == 0


def test_mandatory_axis_can_share_a_stroke_with_the_leader():
    ref = _bubble("annotation") + _line(50, 30, 200, 30, "grid")
    pred = _bubble(end=200)
    strict = _score(pred, ref)
    assert strict.per_class_f1 == _score(pred, ref, evaluate_svg_pair_official).per_class_f1
    assert strict.per_class_f1 == {"grid": 1}
    assert _score(pred + _line(90, 90, 180, 90, "grid"), ref).per_class_f1["grid"] < 1


def test_grid_exemption_can_be_disabled_independently_for_both_scores():
    on = _both("", _bubble())
    off = _both("", _bubble(), grid_exemption=False)
    for masked, raw in ((on, off), (on.loose, off.loose)):
        assert masked.per_class_f1 == {}
        assert raw.per_class_f1 == {"grid": 0}
        assert masked.total_score - raw.total_score == 30
        assert masked.vector_f1 == raw.vector_f1
        assert masked.ruler_version != raw.ruler_version
