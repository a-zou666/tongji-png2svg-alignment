"""Integration coverage for frame estimation, semantic ownership and SVG retries."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg import neural_semantics, pipeline, semantics
from png2svg.contracts import (
    TARGET_SEMANTIC_SET,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    TextPrimitive,
    ValidationResult,
)
from png2svg.pipeline import PNG2SVGPipeline, _sanitize_primitives
from png2svg.semantics_circulation import CirculationResult
from png2svg.semantics_doors import DoorResult
from png2svg.semantics_furniture import FurnitureResult
from png2svg.semantics_grid_annot import GridAnnotResult
from png2svg.semantics_plumbing import PlumbingResult
from png2svg.semantics_structural import StructuralResult
from png2svg.semantics_walls_glass import WallGlassResult
from png2svg.validator import validate_svg


def test_sanitize_preserves_ink_and_clean_glyphs():
    line = LinePrimitive(1, 2, 55, 2, is_dashed=True, ink_width=0.75)
    arc = ArcPrimitive(10, 0, 10, 10, 0, 1, 0, 10, ink_width=1.25)
    circle = CirclePrimitive(15, 15, 7, ink_width=2.5)
    text = TextPrimitive(
        -5,
        10,
        "A\x01B",
        12,
        glyph_placements=(
            ("A\x01", -5, 87, 12, 15),
            ("\uffff", 10, 10, 12, 0),
            ("X", math.inf, 10, 12, 0),
            ("Y", 10, math.nan, 12, 0),
            ("Z", 10, 10, math.inf, 0),
            ("\ud800B", 101, -4, 0, math.nan),
        ),
    )
    lines, arcs, circles, texts = _sanitize_primitives([line], [arc], [circle], [text], 100, 80)
    assert (lines[0].ink_width, arcs[0].ink_width, circles[0].ink_width) == (0.75, 1.25, 2.5)
    assert lines[0].is_dashed
    assert texts[0].content == "AB"
    assert texts[0].glyph_placements == (("A", 0, 80, 12, 15), ("B", 100, 0, 1, 0))
    assert text.x == -5


def _rotated_plan(path: Path) -> None:
    image = Image.new("RGB", (960, 820), "white")
    draw = ImageDraw.Draw(image)
    for x in (245, 452, 659):
        draw.line((x, 120, x, 715), "black", width=1)
        draw.ellipse((x - 15, 90, x + 15, 120), outline="black")
        draw.text((x - 4, 97), str((x - 245) // 207 + 1), "black", font_size=15)
    for y in (240, 410, 640):
        draw.line((155, y, 813, y), "black", width=1)
        draw.ellipse((125, y - 15, 155, y + 15), outline="black")
    for offset in (0, 14):
        draw.line(
            [
                (330, 570 - offset),
                (205 + offset, 570 - offset),
                (205 + offset, 195 + offset),
                (755 - offset, 195 + offset),
                (755 - offset, 570 - offset),
                (400, 570 - offset),
            ],
            "black",
            width=3,
        )
    draw.line((330, 570, 330, 486), "black", width=2)
    draw.line((400, 556, 400, 570), "black", width=2)
    draw.arc((260, 486, 400, 626), 270, 360, "black", width=2)
    for y in (345, 359):
        draw.line((265, y, 435, y), "black", width=2)
    draw.text((300, 300), "3600", "black", font_size=26)
    # PIL rotates counterclockwise. In image coordinates positive y is down.
    image.rotate(-15, resample=Image.Resampling.BICUBIC, fillcolor="white").save(path)


def test_rotated_plan_uses_refreshed_frames(tmp_path, monkeypatch):
    path = tmp_path / "plan.png"
    _rotated_plan(path)
    estimates = []
    estimate = pipeline.estimate_drawing_frames

    def capture(*args, **kwargs):
        frames = estimate(*args, **kwargs)
        estimates.append(frames)
        return frames

    monkeypatch.setattr(pipeline, "estimate_drawing_frames", capture)
    for name in ("refine_topology", "recognize_texts", "classify_semantics"):
        monkeypatch.setattr(pipeline, name, Mock(wraps=getattr(pipeline, name)))

    result = PNG2SVGPipeline().reconstruct_image(path, problem_id="rotated")
    first, refreshed = estimates
    assert pipeline.refine_topology.call_args.kwargs["snap_angles_rad"] == tuple(
        f.theta_rad for f in first.frames
    )
    angles = pipeline.recognize_texts.call_args.kwargs["extra_angles_deg"]
    assert angles == refreshed.non_cardinal_angles_deg(min_weight=0.05)
    assert any(abs(angle - 15) < 1 for angle in angles)
    assert pipeline.classify_semantics.call_args.kwargs["frameset"] is refreshed
    assert result.context.discipline == "mixed"
    check = validate_svg(result.svg_text, 960, 820)
    assert check.valid and not check.zero_score_fatal, check.errors
    assert check.counts["text"] > 0
    assert {"grid", "wall"} <= {p.semantic for p in result.lines}
    assert any(arc.semantic == "single_leaf_door" for arc in result.arcs)


def test_real_detectors_split_both_stages_and_keep_later_owners():
    # Bent opening symbol, with an overshooting top edge.
    opening = [
        LinePrimitive(270, 120, 100, 120, ink_width=2.3),
        LinePrimitive(240, 120, 240, 180),
        LinePrimitive(240, 180, 120, 180),
        LinePrimitive(120, 180, 120, 120),
        LinePrimitive(120, 180, 205, 160),
        LinePrimitive(205, 160, 240, 120),
    ]
    # An inset sash between two continuous wall faces.
    walls = [LinePrimitive(400, y, 700, y) for y in (300, 314)]
    sash = LinePrimitive(490, 307, 600, 307)
    # A separate four-rail window with jambs replaces both wall faces.
    faces = [LinePrimitive(400, y, 700, y) for y in (610, 625)]
    panes = [LinePrimitive(490, y, 600, y) for y in (615, 620)]
    jambs = [LinePrimitive(x, 610, x, 625) for x in (490, 600)]
    border = LinePrimitive(10, 10, 4110, 10)
    leaf = LinePrimitive(800, 440, 800, 390)
    lines = [*opening, *walls, sash, *faces, *panes, *jambs, border, leaf]
    arc = ArcPrimitive(850, 440, 50, 50, 0, 0, 800, 390, cx=800, cy=440)
    context = DrawingContext("intervals", 4120, 2913)
    out, curves, _ = semantics.classify_semantics(lines, [arc], [], [], context, enable_primitive_ml=False)
    split_faces = [
        replace(face, x1=a, x2=b, semantic=label)
        for face in faces
        for a, b, label in ((400, 490, "wall"), (490, 600, "glass"), (600, 700, "wall"))
    ]
    assert out == [
        replace(opening[0], x2=240),
        replace(opening[0], x1=240, x2=120, semantic="opening"),
        replace(opening[0], x1=120),
        *(replace(p, semantic="opening") for p in opening[1:]),
        *(replace(p, semantic="wall") for p in walls),
        replace(sash, semantic="glass"),
        *split_faces,
        *(replace(p, semantic="glass") for p in panes),
        *(replace(p, semantic="wall") for p in jambs),
        border,
        replace(leaf, semantic="single_leaf_door"),
    ]
    assert all(p.ink_width == 2.3 for p in out[:3])
    assert curves == [replace(arc, semantic="single_leaf_door")]


def _split(lines, *indices):
    pieces, sources = [], []
    for i, line in enumerate(lines):
        if i in indices:
            mid = (line.x1 + line.x2) / 2
            pieces.extend((replace(line, x2=mid, semantic=None), replace(line, x1=mid, semantic=None)))
            sources.extend((i, i))
        else:
            pieces.append(replace(line, semantic=None))
            sources.append(i)
    return pieces, sources


def test_split_priority_recovered_ink_and_pending_drains(monkeypatch):
    context = DrawingContext("splits", 3200, 2600, discipline="mixed")
    lines = [LinePrimitive(100, y, 500, y) for y in range(300, 1100, 100)]
    lines[1] = LinePrimitive(5, 5, 3195, 5)  # Locked after both maps change its index.
    arcs = [ArcPrimitive(90, y, 10, 10, 0, 1, 100, y + 10) for y in (90, 130, 170)]
    circles = [CirclePrimitive(x, 500, 4) for x in (100, 200, 315, 316, 506)]
    grid = GridAnnotResult(
        grid_line_indices={1, 2, 6},
        beam_overlap_candidates={6},
        grid_circle_indices={0},
        annotation_line_indices={5},
        annotation_circle_indices={1},
        annotation_arc_indices={1},
    )
    monkeypatch.setattr(semantics, "detect_grid_and_annotations", Mock(return_value=grid))
    doors = DoorResult({3: "single_leaf_door"}, {0: "single_leaf_door"}, verified_door_count=1)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=doors))
    circulation = CirculationResult(
        line_labels={7: "elevator"},
        circle_labels={2: "drain", 3: "drain", 4: "drain"},
        elevator_boxes=[(800, 500, 900, 600)],
    )
    monkeypatch.setattr(semantics, "detect_circulation_and_misc", Mock(return_value=circulation))
    plumbing = PlumbingResult(
        line_labels={4: "sink"},
        arc_labels={2: "sink"},
        circle_labels={1: "sink"},
        recovered_lines=[LinePrimitive(100, 1200, 260, 1200, semantic="urinal")],
        recovered_circles=[CirclePrimitive(650, 420, 4, semantic="sink")],
    )
    monkeypatch.setattr(semantics, "detect_plumbing_fixtures", Mock(return_value=plumbing))

    def structural(lines, arcs, circles, *args, **kwargs):
        assert kwargs["blocked_line_indices"] == {1, 2, 3, 4, 5, 7, 8}
        assert kwargs["blocked_circle_indices"] == {0, 1, 5}
        assert kwargs["verified_door_count"] == 1
        assert kwargs["elevator_boxes"] == circulation.elevator_boxes
        assert kwargs["beam_overlap_candidates"] == {6}
        assert lines[8].semantic == "urinal" and circles[5].semantic == "sink"
        assert arcs[0].semantic == "single_leaf_door"
        pieces, sources = _split(lines, 0, 6)
        pieces.append(LinePrimitive(100, 1300, 300, 1300))
        sources.append(-1)
        return StructuralResult(
            lines=pieces,
            index_map=sources,
            line_labels={0: "opening", 2: "opening", 4: "opening", 7: "concrete_beam", 11: "steel_column"},
            arc_labels={0: "steel_beam", 1: "concrete_column"},
            circle_labels={2: "concrete_column", 5: "pile"},
            column_nodes=[(300, 500, 10), (500, 500, 2)],
        )

    def walls(lines, _arcs, rings, *args, **kwargs):
        assert rings[2].semantic == "concrete_column"
        assert kwargs["blocked_line_indices"] == set(range(12)) - {1}
        assert kwargs["assigned_line_indices"] == set(range(12)) - {1, 2}
        pieces, sources = _split(lines, 1, 10)
        # Conflicting claims must never override a lock or an earlier detector.
        return WallGlassResult(pieces, {1, 3, 4, 5, 11}, {2, 6, 7, 12}, {0, 1, 2}, sources)

    def furniture(lines, _arcs, rings, *args, **kwargs):
        assert kwargs["blocked_line_indices"] == set(range(14))
        # Only the unnumbered column is offered for table verification.
        assert kwargs["blocked_circle_indices"] == {0, 1, 3, 5}
        assert [p.semantic for p in rings] == ["grid", "annotation", None, "drain", None, "sink"]
        assert lines[11].semantic == lines[12].semantic == "urinal"
        return FurnitureResult(
            line_labels={3: "bed", 8: "bed"},
            # No chairs near the column. A table proposal alone cannot win.
            circle_labels={2: "table", 3: "table", 5: "table"},
            recovered_lines=[LinePrimitive(0, 1400, 30, 1400, semantic="sofa")],
            recovered_arcs=[replace(arcs[0], semantic="chair")],
        )

    monkeypatch.setattr(semantics, "detect_structural_and_openings", structural)
    monkeypatch.setattr(semantics, "detect_walls_and_glass", walls)
    monkeypatch.setattr(semantics, "detect_furniture", furniture)
    out, curves, rings = semantics.classify_semantics(
        lines, arcs, circles, [], context, enable_primitive_ml=False
    )
    assert [p.semantic for p in out] == [
        "opening",
        "wall",
        "glass",
        None,
        "grid",
        "single_leaf_door",
        "sink",
        "annotation",
        "concrete_beam",
        "grid",
        "elevator",
        "urinal",
        "urinal",
        "steel_column",
        "sofa",
    ]
    assert [p.semantic for p in curves] == ["single_leaf_door", "annotation", "sink", "chair"]
    assert [p.semantic for p in rings] == ["grid", "annotation", "concrete_column", "drain", None, "sink"]
    assert all(p.semantic is None for p in [*lines, *arcs, *circles])


@pytest.mark.parametrize("allow_table", [True, False])
def test_column_review_respects_callouts_and_allowed_classes(monkeypatch, allow_table):
    allowed = ("concrete_column", "table") if allow_table else ("concrete_column",)
    context = DrawingContext("columns", 600, 450, allowed_semantics=allowed)
    circles = [CirclePrimitive(x, 200, 6) for x in (120, 350)]
    # For small symbols the number still protects the column out to 24 px.
    texts = [TextPrimitive(144, 200, "KZ1", 12)]
    columns = StructuralResult(circle_labels={0: "concrete_column", 1: "concrete_column"})
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=columns))
    furniture = Mock(return_value=FurnitureResult())
    monkeypatch.setattr(semantics, "detect_furniture", furniture)
    _, _, rings = semantics.classify_semantics(
        [], [], circles, texts, context, enable_primitive_ml=False
    )
    assert furniture.call_args.kwargs["blocked_circle_indices"] == ({0} if allow_table else {0, 1})
    view = furniture.call_args.args[2]
    assert view[0].semantic == "concrete_column"
    if allow_table:
        assert view[1] is not rings[1] and view[1].semantic is None
    else:
        assert view[1].semantic == "concrete_column"
    assert rings == [replace(c, semantic="concrete_column") for c in circles]


@pytest.mark.parametrize(
    "seats, callout_x, callout, owner, back_label",
    [
        (2, None, None, "concrete_column", "chair"),
        (3, None, None, "table", "chair"),
        (3, 290, "ＫＺ－３", "concrete_column", None),  # Exactly three radii.
        (3, 291, "ＫＺ－３", "table", "chair"),
        (3, 290, "XZ1", "concrete_column", None),
        (3, 290, "ＹＢＺ－４", "concrete_column", None),
        (3, 290, "AXZ1", "table", "chair"),
        (3, 290, "YBZ", "table", "chair"),
    ],
)
def test_round_column_review_with_curved_chair_backs(monkeypatch, seats, callout_x, callout, owner, back_label):
    # Seed the disputed claim, then use the real furniture detector. Even two
    # opposing backs can suggest a table, but cannot displace an existing column.
    column = StructuralResult(circle_labels={0: "concrete_column"})
    monkeypatch.setattr(semantics, "detect_structural_and_openings", Mock(return_value=column))
    backs = [
        ArcPrimitive(140, 188, 12, 12, 0, 0, 140, 212, cx=140, cy=200),
        ArcPrimitive(260, 188, 12, 12, 0, 1, 260, 212, cx=260, cy=200),
        ArcPrimitive(188, 260, 12, 12, 0, 0, 212, 260, cx=200, cy=260),
    ]
    ring = CirclePrimitive(200, 200, 30)
    texts = [] if callout_x is None else [TextPrimitive(callout_x, 200, callout, 12)]
    _, curves, rings = semantics.classify_semantics(
        [], backs[:seats], [ring], texts, DrawingContext("dining", 500, 500), enable_primitive_ml=False
    )
    assert [p.semantic for p in curves] == [back_label] * seats
    assert rings == [replace(ring, semantic=owner)]


@pytest.mark.parametrize(("exclude", "enabled"), [(None, True), ("007", True), ("007", False)])
def test_fold_is_explicit_and_ml_is_optional(tmp_path, monkeypatch, exclude, enabled):
    path = tmp_path / "drawing.png"
    Image.new("RGB", (120, 100), "white").save(path)
    border = LinePrimitive(2, 2, 118, 2)
    segment = LinePrimitive(25, 30, 52, 31)
    monkeypatch.setattr(pipeline, "extract_geometric_primitives", lambda _: ([border, segment], [], []))
    monkeypatch.setattr(pipeline, "recognize_texts", lambda *args, **kwargs: [])
    classify = Mock(wraps=semantics.classify_semantics)
    monkeypatch.setattr(pipeline, "classify_semantics", classify)
    refine = Mock(return_value={})
    monkeypatch.setattr(semantics, "refine_unassigned_primitives", refine)
    pipe = PNG2SVGPipeline(oof_exclude_id=exclude, enable_primitive_ml=enabled)
    result = pipe.reconstruct_image(path, problem_id="001")
    assert result.context.problem_id == "001"
    assert classify.call_args.kwargs["oof_exclude_id"] == exclude
    assert classify.call_args.kwargs["enable_primitive_ml"] is enabled
    if enabled:
        refine.assert_called_once()
        assert refine.call_args.kwargs["oof_exclude_id"] == exclude
    else:
        refine.assert_not_called()


@pytest.mark.parametrize(
    ("size", "beam_count", "verified_doors", "expected"),
    [(3000, 4, 0, True), (3000, 3, 0, False), (3000, 4, 1, False), (900, 4, 0, False)],
)
def test_structural_mode_propagates_to_all_detectors(monkeypatch, size, beam_count, verified_doors, expected):
    context = DrawingContext("mode", size, size, discipline="mixed")
    texts = [TextPrimitive(100, 200 + i * 30, f"KL{i}", 12) for i in range(beam_count)]
    texts.append(TextPrimitive(100, 95, "WC", 12))
    doors = DoorResult(verified_door_count=verified_doors)
    monkeypatch.setattr(semantics, "detect_doors", Mock(return_value=doors))
    stages = (
        "detect_plumbing_fixtures",
        "detect_structural_and_openings",
        "detect_walls_and_glass",
        "detect_furniture",
    )
    for stage in stages:
        monkeypatch.setattr(semantics, stage, Mock(wraps=getattr(semantics, stage)))
    out, _, _ = semantics.classify_semantics(
        [LinePrimitive(100, 100, 120, 100)],
        [],
        [],
        texts,
        context,
        enable_primitive_ml=False,
    )
    for stage in stages:
        kwargs = getattr(semantics, stage).call_args.kwargs
        assert kwargs["structural_mode"] is expected
        if stage != "detect_walls_and_glass":
            assert kwargs["verified_door_count"] == verified_doors
    if size >= 2500:
        assert out[0].semantic is None  # No keyword-only WC fallback on full sheets.


@pytest.mark.parametrize("colorful", [False, True])
def test_profile_controls_neural_session(monkeypatch, colorful):
    monkeypatch.delenv("PNG2SVG_FORCE_NEURAL", raising=False)
    context = DrawingContext("domain", 2500, 400, discipline="mixed")
    image = np.full((400, 2500, 3), 255, dtype=np.uint8)
    image[100, 200:400] = (0, 0, 255) if colorful else (0, 0, 0)
    artifacts = pipeline.preprocess_drawing(image)
    lines = [LinePrimitive(150 + 100 * i, 100, 170 + 100 * i, 110, ink_width=1) for i in range(16)]
    session = Mock(return_value=None)
    predict = Mock(wraps=semantics.predict_floorcad_seg)
    monkeypatch.setattr(neural_semantics, "_get_session", session)
    monkeypatch.setattr(semantics, "predict_floorcad_seg", predict)
    semantics.classify_semantics(lines, [], [], [], context, artifacts, enable_primitive_ml=False)
    if colorful:
        assert predict.call_args.kwargs["domain_type"] == "colorful_or_thick_cad"
    else:
        assert predict.call_count == 0
    assert session.call_count == int(colorful)


def test_ml_respects_border_and_discipline(monkeypatch):
    context = DrawingContext("ml", 3000, 2000, allowed_semantics=("wall",))
    lines = [LinePrimitive(0, 2, 3000, 2), LinePrimitive(20, 400, 80, 400)]
    circles = [CirclePrimitive(300, 300, 10)]

    def refine(lines, arcs, circles, *args, **kwargs):
        lines[0].confidence = 0.99
        lines[0].semantic = lines[1].semantic = "wall"
        circles[0].semantic = "rebar"
        return {"wall": 2, "rebar": 1}

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", refine)
    out, _, rings = semantics.classify_semantics(lines, [], circles, [], context)
    assert [p.semantic for p in out] == [None, "wall"]
    assert out[0].confidence == lines[0].confidence
    assert rings[0].semantic is None


def test_calibrated_gate_preserves_unscored_and_single_instances(monkeypatch):
    context = DrawingContext("gate", 3000, 2000, discipline="mixed")
    lines = [LinePrimitive(100, y, 180, y, confidence=0.1) for y in range(200, 800, 100)]
    labels = ["elevator", "sofa", "urinal", "drain", "grid", "annotation"]
    monkeypatch.setattr(
        semantics,
        "detect_grid_and_annotations",
        Mock(
            return_value=GridAnnotResult(
                grid_line_indices={4},
                annotation_line_indices={5},
            )
        ),
    )
    monkeypatch.setattr(
        semantics,
        "detect_circulation_and_misc",
        Mock(
            return_value=CirculationResult(
                line_labels=dict(enumerate(labels[:4])),
            )
        ),
    )
    gate = Mock(wraps=semantics.gate_semantic_classes)
    monkeypatch.setattr(semantics, "gate_semantic_classes", gate)
    out, _, _ = semantics.classify_semantics(lines, [], [], [], context)
    assert [p.semantic for p in out] == labels
    gate.assert_not_called()
    context = semantics.CalibratedDrawingContext(
        "gate",
        3000,
        2000,
        discipline="mixed",
        class_evidence={"grid": (0.05, 0.1), "elevator": (0.98, 0.9)},
    )
    out, _, _ = semantics.classify_semantics(lines, [], [], [], context)
    gate.assert_called_once()
    assert [p.semantic for p in out] == [*labels[:4], None, "annotation"]


@pytest.mark.parametrize("fatal", [True, False])
def test_failed_validation_does_not_discard_primitives_or_overwrite_output(tmp_path, monkeypatch, fatal):
    path = tmp_path / "drawing.png"
    Image.new("RGB", (120, 100), "white").save(path)
    out = tmp_path / "007.svg"
    out.write_text("previous", encoding="utf-8")
    line = LinePrimitive(20, 50, 80, 50, ink_width=1.25)
    check = Mock(return_value=ValidationResult(False, fatal, errors=["bad drawing"]))
    monkeypatch.setattr(pipeline, "validate_svg", check)
    monkeypatch.setattr(pipeline, "extract_geometric_primitives", lambda _: ([line], [], []))
    monkeypatch.setattr(pipeline, "recognize_texts", lambda *args, **kwargs: [TextPrimitive(10, 10, "A", 12)])

    with pytest.raises(ValueError, match="007.*bad drawing"):
        PNG2SVGPipeline().reconstruct_image(path, problem_id="007", out_svg_path=out)
    assert check.call_count == (1 if fatal else 2)
    for call in check.call_args_list:
        assert "<line " in call.args[0] and "<text " in call.args[0]
    assert out.read_text(encoding="utf-8") == "previous"


def test_empty_reconstruction_fails_single_and_batch_cli(tmp_path, monkeypatch, capsys):
    from png2svg.cli import main

    drawing = tmp_path / "007" / "input" / "drawing.png"
    drawing.parent.mkdir(parents=True)
    Image.new("RGB", (120, 100), "white").save(drawing)
    monkeypatch.setattr(pipeline, "extract_geometric_primitives", lambda _: ([], [], []))
    monkeypatch.setattr(pipeline, "recognize_texts", lambda *args, **kwargs: [])
    out = tmp_path / "pred" / "007.svg"
    for argv in [
        ["reconstruct", "--input", str(drawing), "--out", str(out)],
        ["batch", "--dataset", str(tmp_path), "--out-dir", str(out.parent)],
    ]:
        assert main(argv) == 1
        error = capsys.readouterr().err
        assert "007" in error and "no scorable primitives" in error
        assert not out.exists()


@pytest.mark.parametrize("name", ["001", "002"])
def test_official_sample_smoke(name):
    folder = Path(__file__).resolve().parents[1] / "data" / "official_sample" / name
    if not (folder / "input" / "drawing.png").is_file():
        pytest.skip("Official sample data unavailable")
    pipe = PNG2SVGPipeline()
    start = time.perf_counter()
    result = pipe.reconstruct_problem(folder)
    seconds = time.perf_counter() - start
    validation = validate_svg(result.svg_text, result.context.width, result.context.height)
    assert validation.valid and not validation.zero_score_fatal, validation.errors
    labels = {p.semantic for p in [*result.lines, *result.arcs, *result.circles] if p.semantic}
    targets = labels & TARGET_SEMANTIC_SET
    assert targets
    print(
        f"{name} {seconds:.3f}s valid={validation.valid} targets={len(targets)} with_annotation={len(labels)}"
    )
