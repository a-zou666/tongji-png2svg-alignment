"""Independent SVG layout and scoring examples for the local Tianchi evaluator."""

from __future__ import annotations

import math

import pytest

from png2svg.evaluator import (
    _parse_svg,
    arc_endpoint_to_center,
    evaluate_svg,
    evaluate_svg_pair,
)
from png2svg.validator import validate_svg


def _svg(body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200" '
        'viewBox="0 0 300 200" stroke="black" stroke-width="1.50">' + body + "</svg>"
    )


def _text(content: str, attrs: str = "") -> str:
    return f'<text x="30" y="60" font-size="20" fill="black" {attrs}>{content}</text>'


def _line(x1: float, y1: float, x2: float, y2: float, label: str = "wall") -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" data-semantic-name="{label}"/>'


def _score(pred: str, ref: str):
    return evaluate_svg_pair(_svg(pred), _svg(ref), 300, 200)


def test_chained_affine_text_equals_flattened_glyphs() -> None:
    # World mapping is (120 - 2*(y-20), 80 + 1.5*(x-10)).
    chain = (
        '<g transform="matrix(1 0 0 1 10 15)"><g transform="translate(9e1,5) scale(2,3)">'
        '<text x="10" y="20" font-size="10" transform="rotate(90 10 20) '
        'translate(10 20) scale(.5 1) translate(-10,-20)">1中Φ</text></g></g>'
    )
    flat = "".join(
        f'<text transform="rotate(90)" x="{x}" y="-120" font-size="20">{ch}</text>'
        for x, ch in [(78.625, "1"), (85.75, "中"), (101.7, "Φ")]
    )
    glyphs = _parse_svg(_svg(chain)).texts[0]
    assert [g.x for g in glyphs] == pytest.approx([127] * 3)
    assert [g.y for g in glyphs] == pytest.approx([84.125, 95.75, 107.9])
    assert [(g.height, g.angle) for g in glyphs] == [(20, 90)] * 3
    for pred, ref in [(chain, flat), (flat, chain)]:
        report = evaluate_svg(_svg(pred), _svg(ref), 300, 200, problem_id="ctm")
        assert report.valid and report.problem_id == "ctm"
        assert report.text_f1 == 1.0


def test_anchor_baseline_and_sheared_character_centers() -> None:
    body = _text("A中Ø", 'text-anchor="middle" dominant-baseline="middle"')
    glyphs = _parse_svg(_svg(body)).texts[0]
    assert [g.x for g in glyphs] == pytest.approx([13.8, 29.3, 45.5])
    assert [g.y for g in glyphs] == pytest.approx([58.62, 60.82, 58.62])
    end = _text(
        "A", 'transform="matrix(1,0,0.75,1,0,0)" text-anchor="end" dominant-baseline="central"'
    )
    glyph = _parse_svg(_svg(end)).texts[0][0]
    assert (glyph.x, glyph.y, glyph.height) == pytest.approx((69.5, 60, 25))


def test_tspan_whitespace_layout_inheritance_and_tail() -> None:
    ref = _text("""
        6
        <tspan style="font-family: SJQY">
          <tspan>C</tspan>
        </tspan>
        <tspan>25</tspan> B
    """)
    glyphs = _parse_svg(_svg(ref)).texts[0]
    assert "".join(g.char for g in glyphs) == "6C25B"
    # Collapsed spaces advance once each but never add scored characters.
    assert [g.x for g in glyphs] == pytest.approx([35.5, 57.5, 79.5, 90.5, 112.5])
    assert [g.grade for g in glyphs] == [False, True, False, False, False]
    assert _score(_text("6 Φ 25 B"), ref).text_f1 == 1
    assert _score(_text("6 Φ 25 Φ"), ref).text_f1 == 0.8
    assert validate_svg(_svg(ref), 300, 200).counts["total"] == 1


def test_position_lists_follow_collapsed_characters_and_child_overrides() -> None:
    text = (
        '<text font-size="20" x="10 20 30 40" y="30" dx="1 2 3 4">'
        ' 1<tspan x="80,100" y="70" dx="5" dy="-2 4" font-size="10">23</tspan>4 </text>'
    )
    glyphs = _parse_svg(_svg(text)).texts[0]
    assert [g.x for g in glyphs] == pytest.approx([16.5, 87.75, 105.75, 49.5])
    assert [g.y for g in glyphs] == pytest.approx([23, 64.5, 68.5, 65])
    assert [g.height for g in glyphs] == [20, 10, 10, 20]


@pytest.mark.parametrize("grade", ["A", "B", "C", "%%130", "%%131", "%%132"])
def test_only_reference_grade_positions_accept_all_aliases(grade: str) -> None:
    ref = _text(f'6<tspan font-family="SJQY">{grade}</tspan>25')
    for symbol in ("Φ", "φ", "Ø", "ø", "⌀", "A", "B", "C", "%%131"):
        assert _score(_text(f"6{symbol}25"), ref).text_f1 == 1
    assert _score(_text("6D25"), ref).text_f1 == 0.75


@pytest.mark.parametrize("letter", "ABC")
def test_plain_letters_never_become_diameter_wildcards(letter: str) -> None:
    assert _score(_text("Φ"), _text(letter)).text_f1 == 0
    assert _score(_text(letter), _text("Φ")).text_f1 == 0
    assert _score(_text(letter, 'font-family="SJQY"'), _text("Φ")).text_f1 == 0
    assert _score(_text("%%131"), _text("⌀")).text_f1 == 1
    assert _score(_text("6Φ25"), _text("6" + letter + "25")).text_f1 == 0.75


def test_character_matching_uses_each_candidate_at_most_once() -> None:
    # Only the first reference glyph can use the candidate at x=21.
    ref = _text("X") + _text("X").replace('x="30"', 'x="39"')
    pred = _text("X").replace('x="30"', 'x="31"') + _text("X").replace('x="30"', 'x="21"')
    assert _score(pred, ref).text_f1 == 1
    assert _score(_text("X"), ref).text_f1 == pytest.approx(2 / 3, abs=1e-6)


def _bubble(label: str, end: float = 150) -> str:
    return f'<circle cx="20" cy="80" r="10" fill="none" data-semantic-name="{label}"/>' + _line(
        30, 80, end, 80, label
    )


@pytest.mark.parametrize(("ref", "pred"), [("annotation", "grid"), ("grid", "annotation")])
def test_peripheral_bubble_and_radial_leader_allow_either_label(ref: str, pred: str) -> None:
    wall = _line(80, 150, 220, 150)
    for grid in ("", _line(150, 80, 299, 80, "grid")):
        report = _score(_bubble(pred) + wall + grid, _bubble(ref) + wall + grid)
        assert report.vector_f1 == report.semantic_macro_f1 == 1
        assert ("grid" in report.per_class_f1) == bool(grid)


def test_axis_exception_is_reference_local_and_keeps_main_grid_mandatory() -> None:
    # A long through-axis, a tangential line, and a central callout are not leaders.
    assert _score(_bubble("annotation", 270), _bubble("grid", 270)).per_class_f1["grid"] == 0
    extra = _line(30, 80, 30, 160, "annotation")
    report = _score(
        _bubble("grid") + extra.replace("annotation", "grid"), _bubble("annotation") + extra
    )
    assert report.semantic_macro_f1 == 0
    callout = '<circle cx="150" cy="100" r="10" data-semantic-name="annotation"/>'
    assert _score(callout.replace("annotation", "grid"), callout).semantic_macro_f1 == 0
    assert _score(_bubble("grid"), "").semantic_macro_f1 == 0


def test_split_grid_geometry_uses_continuous_optional_mask() -> None:
    ref = _bubble("annotation") + _line(150, 80, 296, 80, "grid")
    pred = _bubble("grid", 296)
    assert _score(pred, ref).per_class_f1["grid"] == 1
    assert _score(pred + _line(80, 120, 150, 120, "grid"), ref).per_class_f1["grid"] < 1


@pytest.mark.parametrize(("dy", "expected"), [(1.0, 1), (4.0, 79 / 80), (4.001, 0)])
def test_longitudinal_one_pixel_shift_uses_continuous_distance(dy: float, expected: float) -> None:
    report = _score(_line(11, 60 + dy, 91, 60 + dy), _line(10, 60, 90, 60))
    assert report.vector_f1 == pytest.approx(expected)
    assert report.semantic_macro_f1 == pytest.approx(expected)


def test_circles_and_directed_arcs_at_four_pixel_boundary() -> None:
    def arc(radius: int, sweep: int) -> str:
        return (
            f'<path d="M {100 - radius} 100 A {radius} {radius} 0 0 {sweep} {100 + radius} 100" '
            'fill="none" data-semantic-name="pile"/>'
        )

    circle = '<circle cx="100" cy="100" r="20" fill="none" data-semantic-name="pile"/>'
    report = _score(arc(24, 1) + arc(24, 0), circle)
    assert report.vector_f1 == report.semantic_macro_f1 == 1
    assert _score(arc(20, 1), arc(20, 0)).vector_f1 < 0.15
    assert _score(arc(25, 1), circle).vector_f1 == 0


def test_comments_are_not_resources_or_drawing_elements() -> None:
    drawing = _svg("<!-- base64 data:image/png <image/> <rect/> -->" + _line(1, 2, 3, 4))
    result = validate_svg(drawing, 300, 200)
    assert result.valid and not result.zero_score_fatal
    assert result.counts["total"] == 1


@pytest.mark.parametrize(
    "local",
    [
        '<g transform="translate(5,10)">' + _line(20, 100, 120, 100) + "</g>",
        '<line transform="scale(2)" x1="20" y1="100" x2="120" y2="100"/>',
        _text("BAD", 'style="transform: rotate(30deg)"'),
        "<style>.moved { transform: rotate(90deg) }</style>" + _text("BAD", 'class="moved"'),
        _text("BAD", 'transform="rotate(30 10)"'),
    ],
)
def test_local_transform_warnings_keep_siblings_scorable(local: str) -> None:
    valid = _line(10, 10, 200, 10) + _text("OK")
    result = validate_svg(_svg(local + valid), 300, 200)
    assert result.valid and result.warnings and not result.zero_score_fatal
    assert _score(local + valid, valid).total_score == 100


@pytest.mark.parametrize(
    "bad",
    [
        "<image/>",
        "<polygon/>",
        "<polyline/>",
        "<rect/>",
        "<ellipse/>",
        _text("data:image/png;base64,AAA"),
        '<g href="other.svg"/>',
    ],
)
def test_real_disqualifiers_remain_fatal(bad: str) -> None:
    assert validate_svg(_svg(bad), 300, 200).zero_score_fatal
    assert _score(bad, "").total_score == 0


def test_malformed_xml_and_wrong_canvas_are_fatal() -> None:
    svg = _svg("")
    for bad in (
        svg[:-2],
        svg.replace('width="300"', 'width="320"'),
        svg.replace('height="200"', 'height="201"'),
        svg.replace("0 0 300", "1 0 300"),
    ):
        assert validate_svg(bad, 300, 200).zero_score_fatal


def test_atomic_diameter_code_can_span_multiple_text_nodes() -> None:
    ref = _text('6<tspan font-family="SJQY">%%1<tspan>30</tspan></tspan>25')
    assert _score(_text("6C25"), ref).text_f1 == 1
    assert _score(_text("6⌀25"), ref).text_f1 == 1


def test_axis_circle_can_touch_a_mandatory_through_grid() -> None:
    ref = _bubble("grid", 270)
    pred = ref.replace("grid", "annotation", 1)
    assert _score(pred, ref).per_class_f1 == {"grid": 1}
    assert _score(_bubble("annotation", 270), ref).per_class_f1 == {"grid": 0}


def test_duplicate_segments_do_not_inflate_precision() -> None:
    ref = _line(10, 10, 110, 10)
    pred = ref + 4 * _line(110, 10, 10, 10) + _line(10, 40, 110, 40)
    report = _score(pred, ref)
    assert report.vector_f1 == report.semantic_macro_f1 == pytest.approx(2 / 3, abs=1e-6)


@pytest.mark.parametrize(("large", "sweep"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_arc_direction_and_span(large: int, sweep: int) -> None:
    cx, cy, radius, _, angle = arc_endpoint_to_center(20, 0, 20, large, sweep, 0, 20)
    center = 20 if large == sweep else 0
    assert (cx, cy, radius) == pytest.approx((center, center, 20))
    assert angle == pytest.approx((1 if sweep else -1) * (3 if large else 1) * math.pi / 2)


def test_invalid_local_geometry_does_not_remove_a_valid_sibling() -> None:
    line = _line(20, 20, 140, 20)
    malformed = _line(0, 160, 200, 160).replace('x1="0"', 'x1="0px"')
    report = _score(line + malformed, line)
    assert not report.valid and report.zero_score_reason is None
    assert report.total_score == 100


def test_invisible_elements_do_not_add_geometry_or_text() -> None:
    hidden = (
        '<g style="opacity:0">' + _text("missing") + "</g>"
        '<g stroke-width="0">' + _line(10, 30, 70, 30) + "</g>"
        '<g stroke="white">' + _line(10, 60, 70, 60) + "</g>"
        '<g visibility="hidden">' + _line(10, 120, 70, 120) + "</g>"
    )
    assert _score(hidden, "").total_score == 100


def test_stylesheet_resources_are_rejected_but_plain_base64_text_is_allowed() -> None:
    assert validate_svg(_svg(_text("base64")), 300, 200).valid
    assert validate_svg(
        _svg("<style>text {fill:url(other.svg)}</style>"), 300, 200
    ).zero_score_fatal
