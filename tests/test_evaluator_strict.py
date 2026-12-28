"""Strict primitive-preserving evaluator contract tests."""

from __future__ import annotations

import pytest

from png2svg.evaluator import evaluate_svg_pair_strict


def _svg(body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200" '
        'viewBox="0 0 300 200" stroke="black" fill="none">'
        + body
        + "</svg>"
    )


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    semantic: str = "wall",
    stroke_width: float = 1.5,
) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" stroke-width="{stroke_width}" '
        f'y2="{y2}" data-semantic-name="{semantic}"/>'
    )


def _arc(
    x1: float,
    y1: float,
    radius: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
    semantic: str = "pile",
) -> str:
    return (
        f'<path d="M {x1} {y1} A {radius} {radius} 0 {large_arc} {sweep} {x2} {y2}" '
        f'data-semantic-name="{semantic}"/>'
    )


def _circle(cx: float, cy: float, radius: float, semantic: str = "pile", sw: float = 1.5) -> str:
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" stroke-width="{sw}" '
        f'data-semantic-name="{semantic}"/>'
    )


def _score(pred: str, ref: str):
    return evaluate_svg_pair_strict(_svg(pred), _svg(ref), 300, 200)


def test_strict_self_score_is_100() -> None:
    drawing = _line(20, 40, 260, 40) + _circle(150, 100, 30) + _arc(110, 100, 30, 0, 1, 190, 100)
    report = _score(drawing, drawing)
    assert report.valid
    assert report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == report.text_f1 == 1.0
    assert report.total_score == 100.0


def test_line_and_arc_never_match() -> None:
    report = _score(_line(60, 100, 140, 100, "wall"), _arc(60, 100, 40, 0, 1, 140, 100, "wall"))
    assert report.vector_f1 == 0.0
    assert report.semantic_macro_f1 == 0.0


def test_reverse_line_and_reasonable_collinear_split_are_equivalent() -> None:
    reverse = _score(_line(260, 50, 20, 50), _line(20, 50, 260, 50))
    split = _score(_line(20, 50, 140, 50) + _line(142, 50, 260, 50), _line(20, 50, 260, 50))
    assert reverse.vector_f1 == reverse.semantic_macro_f1 == 1.0
    assert split.vector_f1 == split.semantic_macro_f1 == 1.0


def test_duplicate_lines_only_match_once_and_reduce_precision() -> None:
    report = _score(_line(20, 50, 260, 50) * 2, _line(20, 50, 260, 50))
    assert report.vector_f1 == pytest.approx(2 / 3, abs=1e-6)
    assert report.semantic_macro_f1 == pytest.approx(2 / 3, abs=1e-6)


def test_endpoint_and_tangent_offsets_are_rejected() -> None:
    endpoint = _score(_line(20, 50, 264.01, 50), _line(20, 50, 260, 50))
    assert endpoint.vector_f1 == 0.0
    good_arc = _arc(60, 100, 40, 0, 1, 140, 100)
    tangent = _arc(60, 100, 40, 0, 0, 140, 100)
    assert _score(tangent, good_arc).vector_f1 == 0.0


def test_wrong_circle_center_radius_and_arc_endpoint_reduce_score() -> None:
    ref_circle = _circle(150, 100, 30)
    assert _score(_circle(155, 100, 30), ref_circle).vector_f1 == 0.0
    assert _score(_circle(150, 100, 35), ref_circle).vector_f1 == 0.0
    ref_arc = _arc(110, 100, 40, 0, 1, 190, 100)
    assert _score(_arc(110, 100, 40, 0, 1, 191, 100), ref_arc).vector_f1 == 0.0


def test_circle_and_complementary_arcs_are_equivalent() -> None:
    arcs = _arc(110, 100, 40, 0, 1, 190, 100) + _arc(190, 100, 40, 0, 1, 110, 100)
    report = _score(arcs, _circle(150, 100, 40))
    assert report.vector_f1 == report.semantic_macro_f1 == 1.0


def test_float_stroke_width_is_used_for_rendering() -> None:
    report = _score(_line(10, 100, 290, 100, stroke_width=25), _line(10, 100, 290, 100, stroke_width=1.5))
    assert report.render_f1 < 1.50


def test_semantic_macro_includes_false_positive_target_classes_but_not_annotation() -> None:
    ref = _line(20, 50, 260, 50, "wall")
    pred = ref + _line(20, 80, 260, 80, "concrete_beam") + _line(20, 100, 260, 100, "annotation")
    report = _score(pred, ref)
    assert report.per_class_f1["wall"] == 1.0
    assert report.per_class_f1["concrete_beam"] == 0.0
    assert "annotation" not in report.per_class_f1
    assert report.semantic_macro_f1 == pytest.approx(0.5, abs=1e-6)


def test_fatal_validation_returns_an_all_zero_report() -> None:
    bad = _svg("<rect/>")
    report = evaluate_svg_pair_strict(bad, _svg(""), 300, 200)
    assert not report.valid
    assert report.total_score == report.vector_f1 == report.semantic_macro_f1 == report.render_f1 == report.text_f1 == 0.0
    assert report.zero_score_reason
