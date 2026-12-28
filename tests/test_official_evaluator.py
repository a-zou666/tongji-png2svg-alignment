"""Contract tests for the Tianchi 532537 official evaluator."""

from __future__ import annotations

import pytest

from png2svg.evaluator import evaluate_svg_pair_official


WIDTH, HEIGHT = 300, 200


def _svg(body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" stroke="black" fill="none">{body}</svg>'
    )


def _score(pred: str, ref: str):
    return evaluate_svg_pair_official(_svg(pred), _svg(ref), WIDTH, HEIGHT)


def test_official_collinear_subpixel_split_matches() -> None:
    report = _score(
        '<line x1="10" y1="20.3" x2="60" y2="20.3"/>'
        '<line x1="60" y1="20.3" x2="110" y2="20.3"/>',
        '<line x1="10" y1="20" x2="110" y2="20"/>',
    )
    assert report.vector_f1 >= 0.98


def test_official_duplicate_prediction_is_capacity_limited() -> None:
    report = _score(
        '<line x1="10" y1="20" x2="110" y2="20"/>'
        '<line x1="10" y1="20" x2="110" y2="20"/>',
        '<line x1="10" y1="20" x2="110" y2="20"/>',
    )
    assert report.vector_f1 == pytest.approx(2.0 / 3.0, abs=0.01)


def test_official_line_and_circle_are_disjoint_families() -> None:
    report = _score(
        '<line x1="50" y1="10" x2="50" y2="110"/>',
        '<circle cx="50" cy="60" r="50"/>',
    )
    assert report.vector_f1 == 0.0


def test_official_circle_and_complementary_arcs_are_equivalent() -> None:
    report = _score(
        '<path d="M 100 50 A 50 50 0 0 1 0 50"/>'
        '<path d="M 0 50 A 50 50 0 0 1 100 50"/>',
        '<circle cx="50" cy="50" r="50"/>',
    )
    assert report.vector_f1 >= 0.98


def test_official_small_radius_arc_does_not_match_legal_arc() -> None:
    report = _score(
        '<path d="M 0 50 A 10 10 0 0 1 100 50"/>',
        '<path d="M 100 50 A 50 50 0 0 1 0 50"/>',
    )
    assert report.vector_f1 == 0.0


def test_official_axis_bubble_and_leader_are_optional_for_grid() -> None:
    annotation = (
        '<circle cx="20" cy="20" r="10" data-semantic-name="annotation"/>'
        '<line x1="30" y1="20" x2="35" y2="20" data-semantic-name="annotation"/>'
    )
    grid = (
        '<circle cx="20" cy="20" r="10" data-semantic-name="grid"/>'
        '<line x1="30" y1="20" x2="35" y2="20" data-semantic-name="grid"/>'
    )
    assert _score(grid, annotation).semantic_macro_f1 == 1.0
    assert _score(annotation, grid).semantic_macro_f1 == 1.0


def test_official_false_positive_target_class_lowers_semantic_macro() -> None:
    report = _score(
        '<line x1="10" y1="20" x2="110" y2="20" data-semantic-name="wall"/>'
        '<line x1="120" y1="20" x2="130" y2="20" data-semantic-name="toilet"/>',
        '<line x1="10" y1="20" x2="110" y2="20" data-semantic-name="wall"/>',
    )
    assert report.per_class_f1["wall"] == pytest.approx(1.0)
    assert report.per_class_f1["toilet"] == 0.0
    assert report.semantic_macro_f1 < 1.0
