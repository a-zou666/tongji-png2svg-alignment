"""Wave 9.2 regressions for architectural rails, grid heads and dining sets."""

from types import SimpleNamespace

import pytest

from png2svg import semantics as sem
from png2svg.contracts import CirclePrimitive, DrawingContext, LinePrimitive, TextPrimitive
from png2svg.semantics_walls_glass import detect_walls_and_glass


@pytest.mark.parametrize("sashes", [(86,), (84, 88)])
@pytest.mark.parametrize("continuous", [True, False])
def test_window_face_ownership(sashes, continuous):
    walls = [LinePrimitive(20, 80, 520, 80), LinePrimitive(520, 92, 20, 92)]
    a, b = (20, 520) if continuous else (120, 280)
    lines = walls + [LinePrimitive(a, y, b, y) for y in sashes]
    result = detect_walls_and_glass(lines, [], [], [], None, analysis_mode="architectural")
    assert result.index_map == list(range(len(lines)))
    assert result.wall_line_indices == (set() if continuous else {0, 1})
    assert result.glass_line_indices == set(range(0 if continuous else 2, len(lines)))
    assert [(p.x1, p.x2) for p in result.lines[:2]] == [(20, 520), (520, 20)]


def _axis(a, b):
    return LinePrimitive(a, 200, b, 200, semantic="grid")


def test_grid_leader_gap_beats_dimension_and_keeps_real_endpoints():
    lines = [_axis(140, 60), _axis(143, 240), _axis(240, 650),
             LinePrimitive(160, 0, 160, 500, semantic="annotation")]
    out = sem._merge_collinear_grid_lines(lines, 800, 500, [(50, 200, 10)])
    assert [(p.semantic, p.x1, p.x2) for p in out[:-1]] == [
        ("annotation", 140, 60), ("grid", 143, 650),
    ]
    assert lines[0].semantic == "grid"


@pytest.mark.parametrize("distance, factor", [(12, 10), (8, 5)])
@pytest.mark.parametrize("radius", [10, 21])
def test_grid_block_uses_rim_and_building_envelope(distance, factor, radius):
    lo, hi = 50 + radius, 950 - radius
    lines = [_axis(hi, lo)]
    for x in (lo + distance * radius, hi - distance * radius):
        lines.append(LinePrimitive(x, 100, x, 350, semantic="wall"))
    out = sem._merge_collinear_grid_lines(lines, 1000, 500, [(50, 200, radius), (950, 200, radius)])
    assert [line.semantic for line in out[:3]] == ["annotation", "grid", "annotation"]
    assert out[1].x1 == pytest.approx(hi - factor * radius)
    assert out[1].x2 == pytest.approx(lo + factor * radius)
    assert out[0].x2 == out[1].x1 and out[1].x2 == out[2].x1


def test_dimension_precedes_block_and_already_trimmed_axis_stays_put():
    dim = LinePrimitive(135, 0, 135, 400, semantic="annotation")
    wall = LinePrimitive(220, 0, 220, 400, semantic="wall")
    out = sem._merge_collinear_grid_lines([_axis(60, 700), dim, wall], 800, 500, [(50, 200, 10)])
    assert out[1].semantic == "grid" and out[1].x1 == pytest.approx(135)
    assert sem._merge_collinear_grid_lines(out, 800, 500, [(50, 200, 10)]) == out


def test_noncoaxial_solid_grid_released_before_walls(monkeypatch):
    lines = [LinePrimitive(100, y, 700, y, is_dashed=y == 300) for y in (200, 212, 300, 400)]
    bubbles = [(50, y, 10) for y in (400, 450, 500, 550)]
    monkeypatch.setattr(sem, "detect_grid_and_annotations", lambda *args, **kw: SimpleNamespace(
        grid_line_indices=set(range(4)), axis_bubble_regions=bubbles,
    ))
    out, _, _ = sem.classify_semantics(
        lines, [], [], [], DrawingContext(problem_id="axis", width=800, height=800),
        enable_primitive_ml=False,
    )
    assert [p.semantic for p in out] == ["wall", "wall", "grid", "grid"]


@pytest.mark.parametrize("count, label, expected", [
    (3, "", "table"), (2, "", "concrete_column"), (3, "KZ-3", "concrete_column"),
    (3, "GZ2", "concrete_column"), (3, "Z1", "concrete_column"), (3, "AZ8", "concrete_column"),
])
def test_table_override_requires_local_chairs_and_no_column_number(monkeypatch, count, label, expected):
    structural = sem.detect_structural_and_openings

    def column(*args, **kwargs):
        result = structural(*args, **kwargs)
        result.circle_labels[0] = "concrete_column"
        return result

    def furniture(lines, arcs, circles, *args, **kwargs):
        active = 0 not in kwargs["blocked_circle_indices"] and circles[0].semantic is None
        return SimpleNamespace(
            line_labels=dict.fromkeys(range(len(lines)), "chair"), arc_labels={},
            circle_labels={0: "table"} if active else {}, recovered_lines=[], recovered_arcs=[],
        )

    monkeypatch.setattr(sem, "detect_structural_and_openings", column)
    monkeypatch.setattr(sem, "detect_furniture", furniture)
    seats = [(140, 200), (260, 200), (200, 260)][:count] + [(340, 340)]
    lines = [LinePrimitive(x - 3, y, x + 3, y) for x, y in seats]
    texts = [TextPrimitive(210, 220, label, 12)] if label else []
    _, _, circles = sem.classify_semantics(
        lines, [], [CirclePrimitive(200, 200, 30)], texts,
        DrawingContext(problem_id="chairs", width=500, height=500), enable_primitive_ml=False,
    )
    assert circles[0].semantic == expected
