"""Drawing routing and FloorCAD tiling with synthetic RGB and ONNX outputs."""

from unittest.mock import Mock

import numpy as np
import pytest

from png2svg import neural_semantics as neural
from png2svg import semantics
from png2svg.contracts import DrawingContext, LinePrimitive, PreprocessArtifacts, TextPrimitive
from png2svg.discipline_router import infer_domain_type, profile_drawing


def _texts(labels):
    return [TextPrimitive(50, 30 + 20 * i, label, 12) for i, label in enumerate(labels)]


@pytest.mark.parametrize(
    "width, ink_width, expected",
    [
        (2499, 2.5, "colorful_or_thick_cad"),
        (2500, 2.5, "thin_mono_cad"),
        (2500, 2.51, "colorful_or_thick_cad"),
    ],
)
def test_sheet_edge_and_measured_stroke_boundaries(width, ink_width, expected):
    line = LinePrimitive(0, 10, 500, 10, ink_width=ink_width, stroke_width=6)
    assert infer_domain_type(width, 64, primitives=[line]) == expected


@pytest.mark.parametrize("chroma, expected", [(30, "thin_mono_cad"), (31, "colorful_or_thick_cad")])
def test_rgb_chroma_boundary_on_portrait_sheet(chroma, expected):
    rgb = np.full((2500, 64, 3), 255, dtype=np.uint8)
    rgb[:, 10:12] = (chroma, 0, 0)
    assert infer_domain_type(64, 2500, rgb=rgb) == expected


def test_member_and_rebar_on_one_line_count_as_one_structural_callout():
    ctx = DrawingContext("members", 2560, 384, discipline="mixed")
    labels = ["KL1 4C25", "KL2 6C20", "KL3"]
    profile = profile_drawing([], [], [], _texts(labels), ctx)
    assert (profile.beam_label_count, profile.rebar_spec_count) == (3, 2)
    assert not profile.structural_mode
    with_foundation = profile_drawing([], [], [], _texts(labels + ["CT-1"]), ctx)
    assert with_foundation.foundation_label_count == 1
    assert with_foundation.structural_mode


@pytest.mark.parametrize(
    "beams, doors, expected",
    [(11, 5, "hybrid"), (12, 5, "structural"), (12, 6, "hybrid")],
)
def test_dense_framing_tolerance_for_stray_doors(beams, doors, expected):
    ctx = DrawingContext("doors", 2560, 384, discipline="mixed")
    texts = _texts([f"KL{i + 1}" for i in range(beams)])
    profile = profile_drawing([], [], [], texts, ctx, verified_door_count=doors)
    assert profile.mode == expected
    assert profile.structural_mode == (expected == "structural")
    assert {"beam_labels", "door_count"} <= set(profile.evidence_flags)


def test_detector_aliases_and_ocr_do_not_duplicate_beam_counts():
    ctx = DrawingContext("evidence", 2560, 384, discipline="mixed")
    texts = _texts(["KL1", "KL2"])
    evidence = {"Beam Count": 2, "beam-labels": 3}
    profile = profile_drawing([], [], [], texts, ctx, evidence=evidence)
    assert profile.beam_label_count == 3
    assert not profile.structural_mode


@pytest.mark.parametrize(
    "length, starts",
    [
        (64, [0]),
        (1024, [0]),
        (1025, [0, 1]),
        (1792, [0, 768]),
        (2499, [0, 768, 1475]),
        (2500, [0, 768, 1476]),
        (2560, [0, 768, 1536]),
    ],
)
def test_window_origins_align_the_last_tile_without_duplicates(length, starts):
    assert neural._window_origins(length) == starts


# The 128-pixel model input scales a 1024-pixel tile by 1/8.
_NAMES = ("wall", "chair", "table")


def _outputs(*rows):
    """Build YOLO rows (label, score, cx, cy, width, height) and one active prototype."""
    head = np.zeros((1, 4 + len(_NAMES) + 32, max(1, len(rows))), dtype=np.float32)
    for i, (label, score, *box) in enumerate(rows):
        head[0, :4, i] = box
        head[0, 4 + _NAMES.index(label), i] = score
        head[0, 4 + len(_NAMES), i] = 4
    prototypes = np.zeros((1, 32, 2, 2), dtype=np.float32)
    prototypes[0, 0] = 1
    return [head, prototypes]


@pytest.fixture
def session_loader(monkeypatch):
    monkeypatch.delenv("PNG2SVG_FORCE_NEURAL", raising=False)
    monkeypatch.delenv("PNG2SVG_DISABLE_NEURAL", raising=False)
    session = Mock()
    session.run.return_value = _outputs()
    info = {
        "names": dict(enumerate(_NAMES)),
        "num_classes": len(_NAMES),
        "inputs": [{"name": "images"}],
        "imgsz": 128,
    }
    loader = Mock(return_value=(session, info))
    monkeypatch.setattr(neural, "_get_session", loader)
    return loader


@pytest.mark.parametrize("portrait", [False, True])
def test_three_inked_windows_share_one_session(session_loader, portrait):
    rgb = np.full((64, 2500, 3), 255, dtype=np.uint8)
    rgb[20] = (0, 0, 255)
    if portrait:
        rgb = rgb.transpose(1, 0, 2)
    assert neural.predict_floorcad_seg(rgb) == neural.NeuralPredictions([], None)
    session_loader.assert_called_once_with("floorcad_yolov8n_seg")
    assert session_loader.return_value[0].run.call_count == 3


def test_two_dimensional_grid_translates_boxes_to_edge_aligned_origins(session_loader):
    rgb = np.zeros((1216, 1280, 3), dtype=np.uint8)
    run = session_loader.return_value[0].run
    run.return_value = _outputs(("chair", 0.9, 64, 64, 8, 4))
    result = neural.predict_floorcad_seg(rgb)
    assert run.call_count == 4
    assert sorted((d.x0, d.y0, d.x1, d.y1) for d in result.detections) == [
        (480, 496, 544, 528),
        (480, 688, 544, 720),
        (736, 496, 800, 528),
        (736, 688, 800, 720),
    ]


def test_wall_masks_are_unpadded_translated_and_unioned(session_loader):
    rgb = np.zeros((1792, 128, 3), dtype=np.uint8)
    session_loader.return_value[0].run.return_value = _outputs(("wall", 0.9, 64, 64, 8, 4))
    result = neural.predict_floorcad_seg(rgb)
    top, bottom = sorted(result.detections, key=lambda d: d.y0)
    assert (top.x0, top.y0, bottom.x0, bottom.y0) == (32, 496, 32, 1264)
    assert bottom.mask_probability.shape == rgb.shape[:2]
    assert bottom.mask_probability.dtype == np.float32
    assert bottom.mask_probability[1280, 64] > 0.9
    assert bottom.mask_probability[512, 64] == 0
    assert top.mask[512, 64] and not top.mask[1280, 64]
    assert result.wall_mask.dtype == np.bool_
    np.testing.assert_array_equal(result.wall_mask, top.mask | bottom.mask)


def test_late_window_failure_does_not_return_partial_detections(session_loader):
    rgb = np.zeros((128, 1792, 3), dtype=np.uint8)
    run = session_loader.return_value[0].run
    run.side_effect = [_outputs(("chair", 0.9, 64, 64, 8, 4)), RuntimeError("second window")]
    assert neural.predict_floorcad_seg(rgb) is None
    assert run.call_count == 2


_BEAMS = ("KL1", "KL2", "KL3", "KL4")
_ROOMS = ("BEDROOM", "KITCHEN")


@pytest.mark.parametrize(
    "labels, mode, force",
    [
        (_BEAMS, "structural", False),
        (_BEAMS, "structural", True),
        (_ROOMS, "architectural", False),
        (_BEAMS + _ROOMS, "hybrid", False),
    ],
)
def test_color_sheet_blocks_floorcad_only_in_structural_mode(
    session_loader, monkeypatch, labels, mode, force
):
    if force:
        monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    predict = Mock(wraps=neural.predict_floorcad_seg)
    monkeypatch.setattr(semantics, "predict_floorcad_seg", predict)
    ctx = DrawingContext("color", 2560, 384, discipline="mixed")
    rgb = np.full((ctx.height, ctx.width, 3), 255, dtype=np.uint8)
    rgb[100] = (0, 0, 255)
    ink = rgb[..., 0] == 0
    art = PreprocessArtifacts(
        width=ctx.width,
        height=ctx.height,
        rgb=rgb,
        gray=rgb[..., 0],
        ink_mask=ink,
        graphic_mask=ink,
        text_mask=np.zeros_like(ink),
        glyph_components=[],
        color_layer_masks={"blue": ink},
    )
    lines = [LinePrimitive(x, 100, x + 20, 100) for x in range(100, 2500, 150)]
    texts = _texts(labels)
    profile = profile_drawing(lines, [], [], texts, ctx, art)
    assert profile.domain_type == "colorful_or_thick_cad"
    assert profile.mode == mode
    assert profile.structural_mode == (mode == "structural")
    semantics.classify_semantics(lines, [], [], texts, ctx, art, enable_primitive_ml=False)
    if mode == "structural":
        predict.assert_not_called()
        session_loader.assert_not_called()
    else:
        predict.assert_called_once()
        session_loader.assert_called_once()
        assert session_loader.return_value[0].run.call_count == 3


@pytest.mark.parametrize("value", [250, 255])
def test_forcing_inference_still_skips_an_entirely_blank_sheet(session_loader, monkeypatch, value):
    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    rgb = np.full((64, 2500, 3), value, dtype=np.uint8)
    assert neural.predict_floorcad_seg(rgb) == neural.NeuralPredictions([], None)
    session_loader.assert_not_called()


def test_skipping_blank_middle_tile_preserves_the_final_offset(session_loader):
    rgb = np.full((128, 2500, 3), 255, dtype=np.uint8)
    rgb[64, 512] = (0, 0, 255)
    rgb[64, 1280] = (255, 250, 255)
    rgb[64, 1988] = (255, 249, 255)
    run = session_loader.return_value[0].run
    run.return_value = _outputs(("chair", 0.9, 64, 64, 8, 4))
    result = neural.predict_floorcad_seg(rgb)
    assert run.call_count == 2
    assert sorted((d.x0, d.x1) for d in result.detections) == [(480, 544), (1956, 2020)]


def test_cross_window_nms_keeps_stronger_box_and_overlapping_other_class(session_loader):
    rgb = np.zeros((128, 1792, 3), dtype=np.uint8)
    run = session_loader.return_value[0].run
    # Centers at 112 and 17 on the model canvas map to x=896 and x=904.
    run.side_effect = [
        _outputs(("chair", 0.7, 112, 64, 8, 6), ("table", 0.8, 112, 64, 8, 6)),
        _outputs(("chair", 0.9, 17, 64, 8, 6)),
    ]
    result = neural.predict_floorcad_seg(rgb)
    assert run.call_count == 2
    assert [(d.tianchi_class, d.x0, d.x1) for d in result.detections] == [
        ("chair", 872, 936),
        ("table", 864, 928),
    ]
    assert [d.confidence for d in result.detections] == pytest.approx([0.9, 0.8])


def test_suppressed_wall_pixels_do_not_leak_into_the_union(session_loader):
    rgb = np.zeros((128, 1792, 3), dtype=np.uint8)
    session_loader.return_value[0].run.side_effect = [
        _outputs(("wall", 0.7, 112, 64, 8, 6)),
        _outputs(("wall", 0.9, 17, 64, 8, 6)),
    ]
    result = neural.predict_floorcad_seg(rgb)
    (winner,) = result.detections
    assert (winner.x0, winner.x1) == (872, 936)
    assert not result.wall_mask[64, 864]
    assert result.wall_mask[64, 932]
    np.testing.assert_array_equal(result.wall_mask, winner.mask)


@pytest.mark.parametrize("shift, scores", [(10, [0.9]), (11, [0.9]), (12, [0.9, 0.6])])
def test_global_nms_suppresses_at_or_above_iou_threshold(shift, scores):
    # At shift 11, intersection / union is exactly 18 / 40 = 0.45.
    boxes = [
        neural.NeuralDetection("chair", "chair", False, 0.6, 0, 0, 29, 10),
        neural.NeuralDetection("chair", "chair", False, 0.9, shift, 0, shift + 29, 10),
    ]
    kept = neural._global_class_aware_nms(boxes)
    assert [d.confidence for d in kept] == scores


@pytest.mark.parametrize(
    "value, expected_runs", [("0", 0), ("true", 0), ("01", 0), ("1", 3), (" 1 ", 3)]
)
def test_force_accepts_only_trimmed_one_on_thin_mono(
    session_loader, monkeypatch, value, expected_runs
):
    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", value)
    rgb = np.full((64, 2500, 3), 255, dtype=np.uint8)
    rgb[20:22] = 0
    assert infer_domain_type(2500, 64, rgb=rgb) == "thin_mono_cad"
    assert neural.predict_floorcad_seg(rgb) == neural.NeuralPredictions([], None)
    assert session_loader.call_count == int(expected_runs > 0)
    assert session_loader.return_value[0].run.call_count == expected_runs


def test_disable_takes_precedence_over_force_before_model_loading(monkeypatch):
    # Exercise the real session gate even on machines without ONNX Runtime.
    monkeypatch.setattr(neural, "ort", object())
    metadata = Mock(return_value=None)
    monkeypatch.setattr(neural, "_load_metadata", metadata)
    monkeypatch.setenv("PNG2SVG_DISABLE_NEURAL", " 1 ")
    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    assert neural.predict_floorcad_seg(rgb, domain_type="thin_mono_cad") is None
    metadata.assert_not_called()
