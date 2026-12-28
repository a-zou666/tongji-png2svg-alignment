"""Focused regressions for discipline routing and semantic safeguards."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from png2svg import semantics
from png2svg.contracts import ArcPrimitive, CirclePrimitive, DrawingContext, LinePrimitive, TextPrimitive
from png2svg.discipline_router import profile_drawing
from png2svg.semantics_circulation import CirculationResult
from png2svg.semantics_doors import DoorResult
from png2svg.semantics_furniture import FurnitureResult
from png2svg.semantics_grid_annot import GridAnnotResult
from png2svg.semantics_plumbing import PlumbingResult
from png2svg.semantics_structural import StructuralResult
from png2svg.semantics_walls_glass import WallGlassResult


def _profile(tokens: list[str], *, verified_door_count: int = 0, width: int = 3000):
    context = DrawingContext("focused", width, 1800, discipline="mixed")
    texts = [TextPrimitive(100, 100 + 20 * i, token, 12) for i, token in enumerate(tokens)]
    return profile_drawing([], [], [], texts, context, verified_door_count=verified_door_count)


def test_spaced_slab_rebar_callouts_are_counted():
    profile = _profile(["B 12@150", "C10@200"])

    assert profile.rebar_spec_count == 2


def test_dense_beam_pingfa_survives_three_stray_door_matches():
    profile = _profile([f"KL{i}" for i in range(1, 13)], verified_door_count=3)

    assert profile.beam_label_count == 12
    assert profile.structural_mode


def test_structural_title_survives_two_stray_doors_but_architectural_title_blocks_it():
    signals = ["JKZ1", "KZL2", "6B20", "J1", "地下三层改造平面图"]

    assert _profile(signals, verified_door_count=2).structural_mode
    assert not _profile([*signals, "建筑平面图"], verified_door_count=2).structural_mode


def test_rooms_block_the_new_structural_mode_branches():
    profile = _profile([*(f"KL{i}" for i in range(1, 13)), "卧室"], verified_door_count=1)

    assert not profile.structural_mode


def _patch_empty_semantic_detectors(monkeypatch):
    monkeypatch.setattr(semantics, "detect_grid_and_annotations", Mock(return_value=GridAnnotResult()))
    monkeypatch.setattr(semantics, "detect_circulation_and_misc", Mock(return_value=CirculationResult()))
    monkeypatch.setattr(semantics, "detect_plumbing_fixtures", Mock(return_value=PlumbingResult()))
    monkeypatch.setattr(
        semantics,
        "detect_structural_and_openings",
        Mock(side_effect=lambda lines, *args, **kwargs: StructuralResult(
            lines=list(lines), index_map=list(range(len(lines)))))
    )
    monkeypatch.setattr(
        semantics,
        "detect_walls_and_glass",
        Mock(side_effect=lambda lines, *args, **kwargs: WallGlassResult(
            lines=list(lines),
            wall_line_indices=set(),
            glass_line_indices=set(),
            glass_arc_indices=set(),
            index_map=list(range(len(lines))),
        )),
    )
    monkeypatch.setattr(semantics, "detect_furniture", Mock(return_value=FurnitureResult()))
    monkeypatch.setattr(semantics, "_apply_neural_semantics", lambda *args, **kwargs: None)


def test_structural_mode_revokes_three_stray_doors_before_downstream_detectors(monkeypatch):
    _patch_empty_semantic_detectors(monkeypatch)
    doors = Mock(
        return_value=DoorResult(
            line_labels={0: "single_leaf_door"},
            arc_labels={0: "double_leaf_door"},
            verified_door_count=2,
        )
    )
    monkeypatch.setattr(semantics, "detect_doors", doors)
    structural = semantics.detect_structural_and_openings
    lines = [LinePrimitive(100, 100, 500, 100)]
    arcs = [ArcPrimitive(200, 100, 40, 40, 0, 0, 200, 60)]
    texts = [TextPrimitive(700, 100 + i * 20, f"KL{i}", 12) for i in range(1, 13)]
    context = DrawingContext("focused", 3000, 1800, discipline="mixed")

    out_lines, out_arcs, _ = semantics.classify_semantics(
        lines, arcs, [], texts, context, enable_primitive_ml=False
    )

    assert out_lines[0].semantic is None
    assert out_arcs[0].semantic is None
    assert structural.call_args.kwargs["structural_mode"] is True
    assert structural.call_args.kwargs["verified_door_count"] == 0


def test_architectural_full_sheet_guard_clears_ml_orphan_structural_fragments(monkeypatch):
    _patch_empty_semantic_detectors(monkeypatch)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=DoorResult(verified_door_count=5)))

    def add_orphans(lines, arcs, circles, *args, **kwargs):
        lines[0].semantic = "concrete_column"
        lines[1].semantic = "concrete_beam"

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", add_orphans)
    lines = [LinePrimitive(100, 100, 500, 100), LinePrimitive(100, 120, 500, 120)]
    context = DrawingContext("focused", 3000, 1800, discipline="mixed")

    out_lines, _, _ = semantics.classify_semantics(lines, [], [], [], context)

    assert not any(line.semantic in {"concrete_column", "concrete_beam"} for line in out_lines)


def test_architectural_full_sheet_guard_keeps_two_circular_columns(monkeypatch):
    _patch_empty_semantic_detectors(monkeypatch)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=DoorResult(verified_door_count=5)))

    def add_circular_columns(lines, arcs, circles, *args, **kwargs):
        circles[0].semantic = "concrete_column"
        circles[1].semantic = "concrete_column"

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", add_circular_columns)
    circles = [CirclePrimitive(320, 320, 18), CirclePrimitive(720, 320, 18)]
    context = DrawingContext("focused", 3000, 1800, discipline="mixed")

    _, _, out_circles = semantics.classify_semantics([], [], circles, [], context)

    assert [circle.semantic for circle in out_circles] == ["concrete_column", "concrete_column"]


def test_framing_decision_keeps_glass_with_stairs_and_drain_but_suppresses_pure_framing():
    pure = semantics.FramingDecision.evaluate(
        beam_count=40,
        verified_door_count=0,
        profile_arch_evidence=0.0,
        structural_mode=False,
        labels=["concrete_beam"] * 40,
        texts=[],
    )
    architectural = semantics.FramingDecision.evaluate(
        beam_count=40,
        verified_door_count=0,
        profile_arch_evidence=0.0,
        structural_mode=False,
        labels=["concrete_beam"] * 40 + ["stairs", "drain"],
        texts=[],
    )

    assert pure.suppress_glass
    assert not architectural.suppress_glass
    assert architectural.has_arch_context


def test_framing_glass_candidate_does_not_self_clear_suppression(monkeypatch):
    _patch_empty_semantic_detectors(monkeypatch)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=DoorResult()))
    lines = [LinePrimitive(100, 100 + 10 * i, 500, 100 + 10 * i) for i in range(40)]
    structural = StructuralResult(
        lines=list(lines),
        line_labels={i: "concrete_beam" for i in range(len(lines))},
        index_map=list(range(len(lines))),
    )
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=structural))
    monkeypatch.setattr(
        semantics,
        "detect_walls_and_glass",
        Mock(return_value=WallGlassResult(
            lines=list(lines),
            wall_line_indices=set(),
            glass_line_indices={0},
            glass_arc_indices=set(),
            index_map=list(range(len(lines))),
        )),
    )
    captured = {}
    original_evaluate = semantics.FramingDecision.evaluate

    def capture_evaluate(**kwargs):
        captured["labels"] = list(kwargs["labels"])
        return original_evaluate(**kwargs)

    monkeypatch.setattr(semantics.FramingDecision, "evaluate", capture_evaluate)
    context = DrawingContext("focused", 3000, 1800, discipline="mixed")

    semantics.classify_semantics(lines, [], [], [], context, enable_primitive_ml=False)

    assert "glass" not in captured["labels"]
    assert "wall" not in captured["labels"]


def test_structural_recovery_and_suppression_keep_claimed_lines(monkeypatch):
    _patch_empty_semantic_detectors(monkeypatch)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=DoorResult()))
    lines = [
        LinePrimitive(100, 100, 500, 100),
        LinePrimitive(100, 120, 140, 120),
        LinePrimitive(100, 140, 500, 140),
    ]
    recovered = CirclePrimitive(300, 300, 10)
    structural = StructuralResult(
        lines=list(lines),
        line_labels={0: "opening"},
        index_map=list(range(len(lines))),
    )
    structural.recovered_circles = [(recovered, "concrete_column")]
    structural.suppressed_line_indices = {0, 1}
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=structural))
    context = DrawingContext("focused", 3000, 1800, discipline="mixed")

    out_lines, _, out_circles = semantics.classify_semantics(
        lines, [], [], [], context, enable_primitive_ml=False
    )

    assert len(out_lines) == 2
    assert out_lines[0].semantic == "opening"
    assert all((line.x1, line.y1) != (100, 120) for line in out_lines)
    assert any(circle.semantic == "concrete_column" for circle in out_circles)


def test_coincident_grid_glass_requires_architectural_glass_without_beams():
    frameset = SimpleNamespace(scale=SimpleNamespace(geometry_factor=1.0))

    lines = [LinePrimitive(100, 100, 500, 100), LinePrimitive(100, 104, 500, 104)]
    labels = {0: "grid", 1: "glass"}
    semantics._append_coincident_grid_glass(
        lines,
        labels,
        frameset,
        {"grid", "glass"},
        structural_mode=False,
        suppress_framing_glass=False,
    )
    assert labels[0] == "grid"
    assert len(lines) == 3
    assert lines[2].semantic == "glass"
    assert labels[2] == "glass"
    assert (lines[0].x1, lines[0].y1, lines[0].x2, lines[0].y2) == (100, 100, 500, 100)

    beam_lines = [
        LinePrimitive(100, 100, 500, 100),
        LinePrimitive(100, 104, 500, 104),
        LinePrimitive(100, 300, 500, 300),
    ]
    beam_labels = {0: "grid", 1: "glass", 2: "concrete_beam"}
    semantics._append_coincident_grid_glass(
        beam_lines,
        beam_labels,
        frameset,
        {"grid", "glass", "concrete_beam"},
        structural_mode=False,
        suppress_framing_glass=False,
    )
    assert len(beam_lines) == 3

    no_glass_lines = [LinePrimitive(100, 100, 500, 100), LinePrimitive(100, 104, 500, 104)]
    no_glass_labels = {0: "grid"}
    semantics._append_coincident_grid_glass(
        no_glass_lines,
        no_glass_labels,
        frameset,
        {"grid", "glass"},
        structural_mode=False,
        suppress_framing_glass=False,
    )
    assert len(no_glass_lines) == 2


def test_thin_mono_cad_guard_bypasses_neural_semantics(monkeypatch):
    detections = [
        SimpleNamespace(
            is_negative=False,
            tianchi_class="other_door",
            confidence=0.95,
            x0=90.0,
            y0=90.0,
            x1=210.0,
            y1=110.0,
            mask_probability=None,
        )
    ]
    predict = Mock(return_value=SimpleNamespace(detections=detections, wall_mask=None))
    monkeypatch.setattr(semantics, "predict_floorcad_seg", predict)
    lines = [LinePrimitive(100, 100, 200, 100) for _ in range(15)]
    infos = [semantics._build_line_info(i, line) for i, line in enumerate(lines)]
    line_sem = {0: "wall"}
    artifacts = SimpleNamespace(rgb=np.zeros((400, 400, 3), dtype=np.uint8))

    semantics._apply_neural_semantics(
        infos,
        [],
        [],
        {"wall", "other_door"},
        set(),
        line_sem,
        {},
        {},
        artifacts,
        400,
        400,
        domain_type="thin_mono_cad",
    )

    assert line_sem[0] == "wall"
    predict.assert_not_called()


def test_negative_cabinet_box_removes_existing_wall_on_colorful_cad(monkeypatch):
    negative = SimpleNamespace(
        is_negative=True,
        tianchi_class="cabinet",
        confidence=0.95,
        x0=90.0,
        y0=90.0,
        x1=210.0,
        y1=110.0,
    )
    monkeypatch.setattr(
        semantics,
        "predict_floorcad_seg",
        Mock(return_value=SimpleNamespace(detections=[negative], wall_mask=None)),
    )
    lines = [LinePrimitive(100, 100, 200, 100) for _ in range(15)]
    infos = [semantics._build_line_info(i, line) for i, line in enumerate(lines)]
    line_sem = {0: "wall"}
    artifacts = SimpleNamespace(rgb=np.zeros((400, 400, 3), dtype=np.uint8))

    semantics._apply_neural_semantics(
        infos,
        [],
        [],
        {"wall"},
        set(),
        line_sem,
        {},
        {},
        artifacts,
        400,
        400,
        domain_type="colorful_or_thick_cad",
    )

    assert 0 not in line_sem

