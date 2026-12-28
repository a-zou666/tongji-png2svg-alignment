from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import png2svg.semantics as semantics
from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
)


def _fake_orchestration(monkeypatch, *, structural: bool, mode=None, full_sheet=False, parking_regions=()):
    profile = SimpleNamespace(
        structural_mode=structural,
        mode=mode or ("structural" if structural else "architectural"),
        is_full_sheet=full_sheet,
        domain_type="colorful_or_thick_cad",
        beam_label_count=0,
        foundation_label_count=0,
        rebar_spec_count=0,
        arch_evidence=0.0,
    )
    frameset = SimpleNamespace(scale=SimpleNamespace(scale_confidence=1.0))
    monkeypatch.setattr(semantics, "profile_drawing", lambda *args, **kwargs: profile)
    monkeypatch.setattr(semantics, "detect_grid_and_annotations", lambda *args, **kwargs: SimpleNamespace(
        line_splits=(), grid_line_indices=(), annotation_line_indices=(), beam_overlap_candidates=(),
        grid_line_confidence={}, protected_arc_indices=(), protected_circle_indices=(),
        axis_bubble_regions=(), annotation_arc_indices=(), annotation_circle_indices=(),
        grid_circle_indices=(),
    ))
    monkeypatch.setattr(semantics, "detect_doors", lambda *args, **kwargs: SimpleNamespace(
        line_labels={}, arc_labels={}, verified_door_count=0,
    ))
    monkeypatch.setattr(semantics, "detect_circulation_and_misc", lambda *args, **kwargs: SimpleNamespace(
        line_labels={}, arc_labels={}, circle_labels={}, elevator_boxes=(), stair_boxes=(),
        parking_regions=tuple(parking_regions), parking_evidence=(),
    ))
    monkeypatch.setattr(semantics, "detect_plumbing_fixtures", lambda *args, **kwargs: SimpleNamespace(
        line_labels={}, arc_labels={}, circle_labels={}, recovered_lines=(), recovered_circles=(),
    ))
    monkeypatch.setattr(semantics, "detect_structural_and_openings", lambda lines, *args, **kwargs: SimpleNamespace(
        lines=list(lines), line_labels={}, arc_labels={}, circle_labels={}, index_map=list(range(len(lines))),
        column_nodes=[], recovered_circles=(), suppressed_line_indices=(),
    ))
    seen = {}

    def fake_walls(lines, *args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            lines=list(lines), wall_line_indices=set(range(len(lines))), glass_line_indices=set(), glass_arc_indices=set(),
            index_map=list(range(len(lines))),
        )

    monkeypatch.setattr(semantics, "detect_walls_and_glass", fake_walls)
    monkeypatch.setattr(semantics, "detect_furniture", lambda *args, **kwargs: SimpleNamespace(
        line_labels={}, arc_labels={}, circle_labels={}, recovered_lines=(), recovered_arcs=(),
    ))
    return frameset, seen


@pytest.mark.parametrize("structural, mode", [(True, "structural"), (True, "architectural"), (False, "structural")])
def test_structural_colorful_disables_neural_and_excludes_architectural_classes(monkeypatch, structural, mode):
    frameset, seen = _fake_orchestration(monkeypatch, structural=structural, mode=mode)

    def fail_neural(*args, **kwargs):
        pytest.fail("structural orchestration must not invoke neural inference")

    def inject_architectural_labels(lines, arcs, circles, *args, eligible_classes, **kwargs):
        assert "wall" in eligible_classes
        assert ARCHITECTURAL_ONLY_CLASSES.isdisjoint(eligible_classes)
        lines[1].semantic = "glass"
        arcs[0].semantic = "single_leaf_door"
        circles[0].semantic = "sink"

    monkeypatch.setattr(semantics, "_apply_neural_semantics", fail_neural)
    monkeypatch.setattr(semantics, "refine_unassigned_primitives", inject_architectural_labels)
    context = DrawingContext(problem_id="w9-struct", width=400, height=400, discipline="auto")
    out_lines, out_arcs, out_circles = semantics.classify_semantics(
        [LinePrimitive(10, y, 90, y) for y in (50, 90)],
        [ArcPrimitive(110, 100, 10, 10, 0, 1, 100, 110)], [CirclePrimitive(180, 180, 10)],
        [], context, frameset=frameset,
    )
    assert "wall" in seen["allowed_semantics"]
    assert ARCHITECTURAL_ONLY_CLASSES.isdisjoint(seen["allowed_semantics"])
    assert out_lines[0].semantic == "wall"
    assert all(p.semantic is None for p in (out_lines[1], *out_arcs, *out_circles))


@pytest.mark.parametrize("structural, mode, count, expected", [
    (True, "structural", 1, None),
    (False, "structural", 2, None),
    (True, "architectural", 3, None),
    (True, "structural", 4, None),
    (True, "structural", 5, "wall"),
    (True, "structural", 21, "wall"),
    (False, "architectural", 1, "wall"),
])
def test_full_sheet_wall_threshold(monkeypatch, structural, mode, count, expected):
    frameset, _ = _fake_orchestration(monkeypatch, structural=structural, mode=mode, full_sheet=True)
    context = DrawingContext(problem_id="w9-sheet", width=400, height=400, discipline=mode)
    lines = [LinePrimitive(60, 50 + 12 * i, 200, 50 + 12 * i) for i in range(count)]
    out_lines, _, _ = semantics.classify_semantics(
        lines, [], [], [], context, frameset=frameset, enable_primitive_ml=False
    )
    assert [line.semantic for line in out_lines] == [expected] * count


def test_full_sheet_counts_only_final_wall_segments_among_beams(monkeypatch):
    frameset, _ = _fake_orchestration(monkeypatch, structural=True, full_sheet=True)

    def refine_beams(lines, *args, **kwargs):
        for line in lines[1:]:
            line.semantic = "concrete_beam"

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", refine_beams)
    context = DrawingContext(problem_id="w9-beams", width=400, height=400, discipline="structural")
    lines = [LinePrimitive(60, y, 200, y) for y in range(50, 170, 20)]
    out, _, _ = semantics.classify_semantics(lines, [], [], [], context, frameset=frameset)
    assert [line.semantic for line in out] == [None] + ["concrete_beam"] * 5


@pytest.mark.parametrize("structural", [False, True])
def test_parking_region_line_is_never_wall_and_is_transmitted(monkeypatch, structural) -> None:
    parking = ((0.0, 0.0, 100.0, 100.0),)
    frameset, seen = _fake_orchestration(monkeypatch, structural=structural, parking_regions=parking)

    def retry_parking_wall(lines, *args, **kwargs):
        assert lines[0].semantic is None
        lines[0].semantic = "wall"

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", retry_parking_wall)
    context = DrawingContext(problem_id="w9-parking", width=400, height=400, discipline="auto")
    out_lines, _out_arcs, _out_circles = semantics.classify_semantics(
        [LinePrimitive(10, 50, 90, 50), LinePrimitive(10, 150, 90, 150)], [], [], [], context, frameset=frameset
    )
    assert tuple(seen.get("parking_regions", ())) == parking
    assert out_lines[0].semantic != "wall"
    assert out_lines[1].semantic == "wall"


@pytest.mark.parametrize("label, peak, confidence, candidates, assign", [
    ("parking_space", 0.99, 0.99, 3, False),
    ("stairs", 0.99, 0.99, 2, False),
    ("stairs", 0.39, 0.39, 3, False),
    ("stairs", 0.40, 0.37, 3, False),
    ("stairs", 0.40, 0.38, 3, True),
    ("other_door", 0.34, 0.34, 1, False),
    ("other_door", 0.35, 0.31, 1, False),
    ("other_door", 0.35, 0.32, 1, True),
    ("double_leaf_door", 0.35, 0.32, 1, True),
    ("glass", 0.35, 0.32, 1, True),
    ("sink", 0.40, 0.35, 1, False),
    ("sink", 0.40, 0.36, 1, True),
])
def test_neural_box_assignment(monkeypatch, label, peak, confidence, candidates, assign) -> None:
    # The first two lines are locked and already assigned, respectively.
    lines = [LinePrimitive(10, y, 90, y) for y in range(10, 30 + 10 * candidates, 10)]
    lines.extend(LinePrimitive(10, y, 90, y) for y in range(200, 260, 5))
    line_infos = [semantics._build_line_info(i, line) for i, line in enumerate(lines)]
    arc_infos = [semantics._build_arc_info(0, ArcPrimitive(60, 60, 10, 10, 0, 1, 50, 70))]
    circles = [CirclePrimitive(70, 70, 5)]
    mask = np.zeros((400, 400), dtype=np.float32)
    mask[28:33, :100] = 1.0
    # A separate box away from the primitives sets the drawing-level peak.
    detections = [
        SimpleNamespace(
            tianchi_class=label, is_negative=False, confidence=score,
            x0=x, y0=0.0, x1=x + 100.0, y1=100.0,
            tier="direct" if label in {"other_door", "parking_space"} else "soft",
            mask_probability=mask if label in semantics.OPENING_CLASSES else None,
        )
        for x, score in [(0.0, confidence), (200.0, peak)]
    ]
    monkeypatch.setattr(
        semantics,
        "predict_floorcad_seg",
        lambda *args, **kwargs: SimpleNamespace(detections=detections, wall_mask=None),
    )
    line_sem = {1: "grid"}
    arc_sem, circle_sem = {}, {}
    semantics._apply_neural_semantics(
        line_infos, arc_infos, circles, {label}, {0}, line_sem, arc_sem, circle_sem,
        SimpleNamespace(rgb=np.zeros((400, 400, 3), dtype=np.uint8)), 400, 400,
        domain_type="colorful_or_thick_cad",
    )
    expected = {1: "grid"}
    if assign:
        expected.update({i: label for i in range(2, 2 + candidates)})
    assert line_sem == expected
    assert arc_sem == circle_sem == ({0: label} if assign else {})


def test_classify_semantics_signature_remains_compatible() -> None:
    signature = inspect.signature(semantics.classify_semantics)
    assert list(signature.parameters) == [
        "lines", "arcs", "circles", "texts", "context", "artifacts", "vlm_config",
        "frameset", "oof_exclude_id", "enable_primitive_ml",
    ]

