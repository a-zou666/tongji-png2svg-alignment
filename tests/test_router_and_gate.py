"""Regression tests for drawing-specific instructions, domain and class gates."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from png2svg import neural_semantics as neural
from png2svg import semantics
from png2svg.class_gate import (
    apply_class_gate,
    expected_delta_macro,
    gate_semantic_classes,
)
from png2svg.contracts import (
    TARGET_SEMANTIC_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from png2svg.discipline_router import profile_drawing
from png2svg.instruction_parser import parse_instruction
from png2svg.semantics_grid_annot import GridAnnotResult
from png2svg.semantics_structural import StructuralResult

_TABLE = "| 图中对象 | 填写的类别 |\n|---|---|\n" + "\n".join(
    f"| {i} | `{name}` |" for i, name in enumerate(TARGET_SEMANTIC_CLASSES)
)
_GUIDE = """# 工程图纸矢量重建
## 输出要求
配筋格式说明
结构配筋中图面显示的钢筋级别符号可替换为直径符号。
```svg
<text>结构梁平法配筋图，仅包含 rebar</text>
```
## 构件类别
### Table of target classes
例如，单开门填写 `data-semantic-name="single_leaf_door"`。
轴线使用 grid。请仅标注图中实际存在的目标类别，它们见下表。
"""


@pytest.mark.parametrize(
    "catalog",
    [_TABLE, "~~~text\n" + "\n".join(TARGET_SEMANTIC_CLASSES) + "\n~~~"],
)
def test_vocabulary_and_formatting_are_not_drawing_evidence(catalog):
    raw = _GUIDE + catalog
    ctx = parse_instruction(raw)
    assert ctx.raw_instruction == raw
    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == TARGET_SEMANTIC_CLASSES
    assert len(ctx.allowed_semantics) == 30
    assert "arch_score=0, struct_score=0" in ctx.notes
    assert "explicit_classes" not in ctx.notes


@pytest.mark.parametrize("prefix", ["", _GUIDE + _TABLE + "\n"])
def test_preserve_custom_discipline_and_restrictions(prefix):
    structural = parse_instruction(prefix + "结构梁平法配筋图，不含门窗洁具")
    assert structural.discipline == "structural"
    assert "rebar" in structural.allowed_semantics
    assert "single_leaf_door" not in structural.allowed_semantics
    arch = parse_instruction(prefix + "建筑户型平面图，仅包含 wall, single_leaf_door")
    assert arch.discipline == "architectural"
    assert set(arch.allowed_semantics) == {"wall", "single_leaf_door"}
    restricted = parse_instruction(prefix + "- 仅包含 wall | single_leaf_door")
    assert restricted.allowed_semantics == arch.allowed_semantics


def test_mixed_profile_preserves_hybrid_classes_and_counts_strong_tokens_once():
    ctx = DrawingContext("mixed", 2500, 900, discipline="mixed")
    lines = [
        LinePrimitive(100, 100, 330, 100),
        LinePrimitive(330, 100, 330, 300),
        LinePrimitive(330, 300, 100, 300),
        LinePrimitive(100, 300, 100, 100),
    ]
    tokens = [
        "ＷＫＬ－２",
        "KL1(3)",
        "CT-2",
        "独立基础",
        "12 C 8@200",
        "6Φ25",
        "L",
        "LEVEL",
        "@",
        "3600",
    ]
    texts = [TextPrimitive(x * 50, 10, token, 12) for x, token in enumerate(tokens)]
    profile = profile_drawing(lines, [], [], texts, ctx, verified_door_count=4)
    assert profile.is_full_sheet and profile.has_room_enclosure
    assert profile.domain_type == "thin_mono_cad"
    assert (
        profile.beam_label_count == profile.foundation_label_count == profile.rebar_spec_count == 2
    )
    assert 0 < profile.arch_evidence <= 1
    assert 0 < profile.struct_evidence <= 1
    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == TARGET_SEMANTIC_CLASSES
    assert all(line.semantic is None for line in lines)
    open_profile = profile_drawing(lines[:-1], [], [], [], ctx)
    assert not open_profile.has_room_enclosure
    assert open_profile.struct_evidence == open_profile.arch_evidence == 0


@pytest.mark.parametrize(
    "tokens, beams, rebar, expected",
    [
        (["XZGL4", "XZGKL2", "AGXL−3", "Ｇ Ｌ－５"], 4, 0, True),
        (["N6C12", "10C25", "6Φ20", "A8@200(2)"], 0, 4, True),
        (["K L 1", "GL2", "4B20", "2C16"], 2, 2, True),
        (["KL1 4C25", "GL2 6Φ20", "KL3"], 3, 2, False),
        (["LEVEL2", "MODEL3", "L", "G", "3600", "LH:5080"], 0, 0, False),
    ],
)
def test_framing_requires_independent_callouts_on_a_doorless_sheet(tokens, beams, rebar, expected):
    ctx = DrawingContext("framing", 3200, 1800, discipline="mixed")
    texts = [TextPrimitive(100, 200 + 40 * i, word, 12) for i, word in enumerate(tokens)]
    profile = profile_drawing([], [], [], texts, ctx)
    assert (profile.beam_label_count, profile.rebar_spec_count) == (beams, rebar)
    assert profile.structural_mode is expected
    assert not profile_drawing([], [], [], texts, ctx, verified_door_count=1).structural_mode
    ctx.width = 1800
    assert not profile_drawing([], [], [], texts, ctx).structural_mode


def test_framing_excludes_glass_before_rail_splitting_and_after_refinement(monkeypatch):
    ctx = DrawingContext("rails", 3000, 1800, discipline="mixed")
    lines = [LinePrimitive(300, y, 460, y) for y in (100, 105, 110, 115)]
    texts = [TextPrimitive(700, y, "XZGL4", 12) for y in (100, 200, 300, 400)]
    walls = Mock(wraps=semantics.detect_walls_and_glass)
    monkeypatch.setattr(semantics, "detect_walls_and_glass", walls)

    def refine(lines, *args, **kwargs):
        for line in lines:
            if line.semantic is None:
                line.semantic = "glass"

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", refine)
    out, _, _ = semantics.classify_semantics(lines, [], [], texts, ctx)
    assert walls.call_args.kwargs["structural_mode"]
    assert "glass" not in walls.call_args.kwargs["allowed_semantics"]
    assert all(line.semantic != "glass" for line in out)
    assert "glass" in ctx.allowed_semantics


def test_drain_at_column_corner_survives_but_node_and_claimed_rings_do_not(monkeypatch):
    ctx = DrawingContext("drain", 900, 700, discipline="mixed")
    rings = [
        CirclePrimitive(123, 124, 5.4),  # Near the corner of a large rectangular support.
        CirclePrimitive(200, 200, 5),
        CirclePrimitive(306, 300, 4),
        CirclePrimitive(400, 400, 5),
    ]
    structural = StructuralResult(
        column_nodes=[(100, 100, 34), (200, 200, 24), (300, 300, 2)],
        circle_labels={3: "concrete_column"},
    )
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=structural))
    _, _, out = semantics.classify_semantics([], [], rings, [], ctx, enable_primitive_ml=False)
    assert [circle.semantic for circle in out] == ["drain", None, None, "concrete_column"]


def test_only_grid_owned_candidates_can_yield_spans_to_beams(monkeypatch):
    ctx = DrawingContext("overlap", 3000, 1800, discipline="structural")
    lines = [LinePrimitive(300, y, 500, y) for y in (100, 200, 300)]
    lines.extend(LinePrimitive(300, y, 1500, y) for y in (400, 500))
    grid = GridAnnotResult(
        grid_line_indices={0, 1, 2, 3, 4},
        grid_line_confidence={0: 0.96, 3: 0.96, 4: 0.72},
        annotation_line_indices={2},
        beam_overlap_candidates={0, 2, 3, 4},
    )
    monkeypatch.setattr(semantics, "detect_grid_and_annotations", Mock(return_value=grid))
    split = StructuralResult(
        lines=[
            LinePrimitive(300, 100, 400, 100), LinePrimitive(400, 100, 500, 100),
            replace(lines[1]), replace(lines[2]),
            LinePrimitive(300, 400, 500, 400), LinePrimitive(500, 400, 1500, 400),
            replace(lines[4]),
        ],
        index_map=[0, 0, 1, 2, 3, 3, 4],
        line_labels={
            0: "steel_beam", 1: "opening", 2: "concrete_beam", 3: "steel_beam",
            4: "concrete_beam", 6: "concrete_beam",
        },
    )
    detect = Mock(return_value=split)
    monkeypatch.setattr(semantics, "detect_structural_and_openings", detect)
    out, _, _ = semantics.classify_semantics(lines, [], [], [], ctx, enable_primitive_ml=False)
    assert detect.call_args.kwargs["structural_mode"]
    assert detect.call_args.kwargs["blocked_line_indices"] == {1, 2}
    assert detect.call_args.kwargs["beam_overlap_candidates"] == {0, 3, 4}
    assert all(line.semantic is None for line in lines)
    assert out == [
        LinePrimitive(300, 100, 400, 100, semantic="steel_beam"),
        LinePrimitive(400, 100, 500, 100, semantic="grid"),
        LinePrimitive(300, 200, 500, 200, semantic="grid"),
        LinePrimitive(300, 300, 500, 300, semantic="annotation"),
        # The confident through-axis survives in full. Its adjacent pieces merge.
        LinePrimitive(300, 400, 1500, 400, semantic="grid", is_dashed=True),
        LinePrimitive(300, 500, 1500, 500, semantic="concrete_beam"),
    ]


@pytest.mark.parametrize("confidence, through_axis", [(0.89, False), (0.90, True)])
def test_interior_beam_span_depends_on_through_axis_confidence(monkeypatch, confidence, through_axis):
    ctx = DrawingContext("overlap", 3000, 1800, discipline="structural")
    source = LinePrimitive(300, 400, 1500, 400)
    grid = GridAnnotResult(
        grid_line_indices={0}, grid_line_confidence={0: confidence}, beam_overlap_candidates={0}
    )
    monkeypatch.setattr(semantics, "detect_grid_and_annotations", Mock(return_value=grid))
    # This span is short enough to bridge if its beam ownership is ignored.
    split = StructuralResult(
        lines=[replace(source, x1=a, x2=b) for a, b in ((300, 800), (800, 900), (900, 1500))],
        index_map=[0, 0, 0],
        line_labels={1: "concrete_beam"},
    )
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=split))
    out, _, _ = semantics.classify_semantics([source], [], [], [], ctx, enable_primitive_ml=False)
    if through_axis:
        assert out == [replace(source, semantic="grid", is_dashed=True)]
    else:
        assert out == [
            replace(source, x2=800, semantic="grid"),
            replace(source, x1=800, x2=900, semantic="concrete_beam"),
            replace(source, x1=900, semantic="grid"),
        ]


def _artifacts(rgb):
    ink = rgb[..., 0] < 128
    return PreprocessArtifacts(
        width=rgb.shape[1],
        height=rgb.shape[0],
        rgb=rgb,
        gray=rgb[..., 0],
        ink_mask=ink,
        graphic_mask=ink,
        text_mask=np.zeros_like(ink),
        glyph_components=[],
        color_layer_masks={"red": np.zeros_like(ink), "gray_dark": ink},
    )


def test_profile_uses_measured_width_and_active_color_layers():
    rgb = np.full((64, 2500, 3), 255, dtype=np.uint8)
    rgb[10:12] = 0
    art = _artifacts(rgb)
    ctx = DrawingContext("width", 2500, 64)
    line = LinePrimitive(0, 10, 2450, 10, stroke_width=5.0, ink_width=2.5)
    assert profile_drawing([line], [], [], [], ctx, art).domain_type == "thin_mono_cad"
    line.ink_width = None
    assert profile_drawing([line], [], [], [], ctx, art).domain_type == "colorful_or_thick_cad"
    assert profile_drawing([], [], [], [], ctx, art).domain_type == "thin_mono_cad"
    art.color_layer_masks["red"][10, :] = True
    assert profile_drawing([], [], [], [], ctx, art).domain_type == "colorful_or_thick_cad"
    ctx.width = 2499
    small = profile_drawing([], [], [], [], ctx)
    assert not small.is_full_sheet and small.domain_type == "colorful_or_thick_cad"


@pytest.fixture
def session_loader(monkeypatch):
    monkeypatch.delenv("PNG2SVG_FORCE_NEURAL", raising=False)
    session = Mock()
    session.run.return_value = [np.zeros((1, 37, 1)), np.zeros((1, 32, 1, 1))]
    info = {"names": {0: "wall"}, "num_classes": 1, "inputs": [{"name": "images"}]}
    load = Mock(return_value=(session, info))
    monkeypatch.setattr(neural, "_get_session", load)
    return load


@pytest.mark.parametrize(
    "width, stroke, color, should_run",
    [
        (2500, 2, (0, 0, 0), False),
        (2499, 2, (0, 0, 0), True),
        (2500, 3, (0, 0, 0), True),
        (2500, 1, (255, 0, 0), True),
    ],
)
def test_floorcad_infers_domain_from_rgb(session_loader, width, stroke, color, should_run):
    rgb = np.full((64, width, 3), 255, dtype=np.uint8)
    rgb[20 : 20 + stroke] = color
    result = neural.predict_floorcad_seg(rgb)
    assert result == neural.NeuralPredictions([], None)
    assert session_loader.call_count == int(should_run)
    # The stripe crosses all three windows starting at 0, 768 and width - 1024.
    assert session_loader.return_value[0].run.call_count == (3 if should_run else 0)


@pytest.mark.parametrize("width, color", [(1, (255, 0, 0)), (4, (0, 0, 0))])
def test_floorcad_skips_color_or_thick_structural_framing(session_loader, width, color):
    ctx = DrawingContext("domain", 2600, 400, discipline="mixed")
    rgb = np.full((400, 2600, 3), 255, dtype=np.uint8)
    rgb[100 : 100 + width, 200:400] = color
    lines = [LinePrimitive(x, 100, x + 20, 110, ink_width=width) for x in range(100, 1700, 100)]
    texts = [TextPrimitive(50, y, "KL2", 12) for y in (100, 150, 200, 250)]
    art = _artifacts(rgb)
    profile = profile_drawing(lines, [], [], texts, ctx, art)
    assert profile.domain_type == "colorful_or_thick_cad"
    assert profile.structural_mode
    semantics.classify_semantics(lines, [], [], texts, ctx, art, enable_primitive_ml=False)
    session_loader.assert_not_called()
    session_loader.return_value[0].run.assert_not_called()


def test_explicit_domain_artifacts_and_force_override(session_loader, monkeypatch):
    rgb = np.zeros((2500, 64, 3), dtype=np.uint8)
    rgb[:, 10:12] = 255
    assert neural.predict_floorcad_seg(rgb) == neural.NeuralPredictions([], None)
    neural.predict_floorcad_seg(rgb[:64], domain_type="thin_mono_cad")
    session_loader.assert_not_called()
    art = _artifacts(rgb)
    art.color_layer_masks["red"][:, 10] = True
    # The 2500-pixel height gives three nonblank windows per prediction.
    run = session_loader.return_value[0].run
    neural.predict_floorcad_seg(rgb, artifacts=art)
    assert run.call_count == 3
    neural.predict_floorcad_seg(rgb, domain_type="colorful_or_thick_cad")
    assert run.call_count == 6
    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    neural.predict_floorcad_seg(rgb, domain_type="thin_mono_cad")
    assert run.call_count == 9


def test_inference_failure_is_distinct_from_a_domain_skip(session_loader, caplog):
    session_loader.return_value[0].run.side_effect = RuntimeError("inference unavailable")
    assert neural.predict_floorcad_seg(np.zeros((64, 64, 3), dtype=np.uint8)) is None
    assert "FloorCAD ONNX inference failed" in caplog.text


@pytest.mark.parametrize(
    "p, q, baseline, delta, keep",
    [
        (0.45, 0.60, 0.30, 0.105, True),
        (0.20, 0.40, 0.35, -0.20, False),
        (1.0, 0.015, 0.35, 0.015, False),
        (0.0, 1.0, 0.35, -0.35, False),
    ],
)
def test_marginal_utility_and_strict_safety_margin(p, q, baseline, delta, keep):
    assert expected_delta_macro(p, q, baseline) == pytest.approx(delta)
    evidence = {"wall": {"p_present": p, "q_expected_f1": q}}
    kept, diagnostics = gate_semantic_classes(
        [LinePrimitive(0, 0, 100, 0, "wall")], [], [], evidence, baseline
    )
    assert kept == (["wall"] if keep else [])
    assert diagnostics["wall"]["keep"] is keep
    assert diagnostics["wall"]["expected_delta_macro"] == pytest.approx(delta)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_invalid_probabilities_do_not_fall_through_to_keep(value):
    with pytest.raises(ValueError):
        expected_delta_macro(value, 0.35, 0.35)


def test_sheet_floors_count_independent_instances_only_on_full_sheets():
    lines = [LinePrimitive(0, i, 20, i, "rebar") for i in range(20)]
    evidence = {"rebar": {"p_present": 0.9, "q_expected_f1": 0.7, "instance_count": 1}}
    kept, diag = gate_semantic_classes(lines, [], [], evidence, is_full_sheet=True)
    assert kept == []
    assert diag["rebar"]["reason"] == "insufficient_support"
    assert gate_semantic_classes(lines, [], [], evidence, is_full_sheet=False)[0] == ["rebar"]
    assert gate_semantic_classes(lines[:1], [], [], is_full_sheet=False)[0] == ["rebar"]
    assert gate_semantic_classes(lines[:1], [], [])[0] == []


def test_gate_application_preserves_geometry_annotations_and_mixed_classes():
    shared = {"wall", "concrete_column", "opening", "stairs", "glass", "drain", "grid"}
    lines = [LinePrimitive(0, i, 50, i, name) for i, name in enumerate(sorted(shared))]
    lines.extend([LinePrimitive(0, 8, 50, 8, "annotation"), LinePrimitive(0, 9, 50, 9, "sink")])
    arcs = [ArcPrimitive(10, 0, 10, 10, 0, 1, 0, 10, semantic="single_leaf_door")]
    circles = [CirclePrimitive(60, 60, 5, "pile")]
    evidence = {name: (0.20, 0.40) for name in ("sink", "single_leaf_door", "pile")}
    kept, _ = gate_semantic_classes(lines, arcs, circles, evidence)
    assert set(kept) == shared
    assert lines[-1].semantic == "sink"
    apply_class_gate(lines, arcs, circles, kept)
    assert {p.semantic for p in lines} == shared | {"annotation", None}
    assert lines[-1] == LinePrimitive(0, 9, 50, 9)
    assert arcs == [ArcPrimitive(10, 0, 10, 10, 0, 1, 0, 10)]
    assert circles == [CirclePrimitive(60, 60, 5)]
