"""Tests for svg_writer, validator, evaluator, and synthetic_dataset."""

from __future__ import annotations

import math
from pathlib import Path

from lxml import etree
from PIL import Image

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    ReconstructionResult,
    TextPrimitive,
)
from png2svg.evaluator import evaluate_svg_pair
from png2svg.svg_writer import write_canonical_svg
from png2svg.synthetic_dataset import generate_benchmark_dataset, render_svg_to_png
from png2svg.validator import validate_svg


def _make_sample_result(width: int = 400, height: int = 300) -> ReconstructionResult:
    ctx = DrawingContext(problem_id="001", width=width, height=height, discipline="architectural")
    lines = [
        LinePrimitive(20, 20, 380, 20, semantic="wall", stroke_width=2.0),
        LinePrimitive(20, 20, 20, 280, semantic="wall", stroke_width=2.0),
        LinePrimitive(100, 100, 100, 60, semantic="single_leaf_door", stroke_width=1.5),
        LinePrimitive(50, 200, 350, 200, semantic="grid", stroke_width=1.0, is_dashed=True),
        LinePrimitive(20, 260, 120, 260, semantic=None, stroke_width=1.0),
        LinePrimitive(20, 270, 120, 270, semantic="not_a_real_class", stroke_width=1.0),
        LinePrimitive(float("nan"), 10, 50, 10, semantic="wall"),
    ]
    arcs = [
        ArcPrimitive(100, 60, 40, 42, 0, 1, 140, 100, cx=100, cy=100, semantic="single_leaf_door"),
    ]
    circles = [
        CirclePrimitive(250, 150, 25, semantic="pile", stroke_width=1.5),
    ]
    texts = [
        TextPrimitive(180, 120, "6Φ25", font_size=14.0, rotate_deg=0.0),
        TextPrimitive(320, 180, "3600", font_size=14.0, rotate_deg=-90.0, rotate_cx=320, rotate_cy=180),
        TextPrimitive(50, 50, "flat", font_size=12.0, rotate_deg=0.2),
    ]
    return ReconstructionResult(context=ctx, lines=lines, arcs=arcs, circles=circles, texts=texts)


def test_write_canonical_svg_and_validate() -> None:
    svg_text = write_canonical_svg(_make_sample_result(400, 300))
    res = validate_svg(svg_text, 400, 300)
    assert res.valid is True
    assert res.zero_score_fatal is False
    assert res.errors == []
    assert res.counts == {"line": 6, "path": 1, "circle": 1, "text": 3, "total": 11}

    root = etree.fromstring(svg_text.encode("utf-8"))
    # No <g> wrappers allowed; all children are flat primitives.
    tags = {el.tag.split("}", 1)[-1] for el in root}
    assert tags == {"line", "path", "circle", "text"}
    assert "not_a_real_class" not in svg_text
    assert "stroke-dasharray" not in svg_text

    # Only the -90 deg text should carry a transform attribute.
    text_els = [el for el in root if el.tag.endswith("text")]
    assert "transform" not in text_els[0].attrib
    assert text_els[1].attrib["transform"].startswith("rotate(-90.00 ")
    assert "transform" not in text_els[2].attrib

    # Arc must enforce rx == ry.
    path_el = next(el for el in root if el.tag.endswith("path"))
    parts = path_el.attrib["d"].split()
    assert parts[0] == "M" and parts[3] == "A"
    assert parts[4] == parts[5]


def test_validator_zero_score_disqualifiers() -> None:
    # 1. XML parse error
    r1 = validate_svg("<svg><line></svg>", 400, 300)
    assert r1.zero_score_fatal is True and r1.valid is False

    # 2. Missing xmlns / wrong root tag
    r2a = validate_svg('<svg width="400" height="300" viewBox="0 0 400 300"/>', 400, 300)
    assert r2a.zero_score_fatal is True and r2a.valid is False
    r2b = validate_svg('<html xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300"/>', 400, 300)
    assert r2b.zero_score_fatal is True and r2b.valid is False

    # 3. Dimension / viewBox mismatch
    r3a = validate_svg('<svg xmlns="http://www.w3.org/2000/svg" width="500" height="300" viewBox="0 0 400 300"/>', 400, 300)
    assert r3a.zero_score_fatal is True and r3a.valid is False
    r3b = validate_svg('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="10 0 400 300"/>', 400, 300)
    assert r3b.zero_score_fatal is True and r3b.valid is False

    # 4. Embedded image / base64 / external href
    for bad in (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300"><image x="0" y="0" width="10" height="10"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300"><text x="1" y="1" font-size="10">data:image/png;base64,AAA</text></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="400" height="300" viewBox="0 0 400 300"><line x1="0" y1="0" x2="10" y2="10" xlink:href="https://example.com/a.svg"/></svg>',
    ):
        r4 = validate_svg(bad, 400, 300)
        assert r4.zero_score_fatal is True and r4.valid is False

    # 5. Ignored transforms leave these submissions without any scorable content.
    r5a = validate_svg(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
        '<g transform="translate(10,10)"><line x1="0" y1="0" x2="10" y2="10" stroke-width="1.50"/></g></svg>',
        400,
        300,
    )
    assert r5a.zero_score_fatal and not r5a.valid and r5a.warnings

    r5b = validate_svg(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">'
        '<text x="10" y="10" font-size="12" style="transform: rotate(90deg);">A</text></svg>',
        400,
        300,
    )
    assert r5b.zero_score_fatal and not r5b.valid and r5b.warnings


def test_validator_non_fatal_schema_errors() -> None:
    for tag in ("rect", "polygon", "polyline", "ellipse"):
        disallowed = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
            f"<{tag}/>"
            "</svg>"
        )
        result = validate_svg(disallowed, 200, 200)
        assert result.zero_score_fatal is True
        assert result.valid is False

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
        '<path d="M 10 10 A 20 30 0 0 1 30 30" stroke-width="1.50" fill="none" stroke="black"/>'
        '<line x1="0" y1="0" x2="50" y2="0" stroke-width="1.50" data-semantic-name="bogus"/>'
        "</svg>"
    )
    res = validate_svg(svg, 200, 200)
    assert res.zero_score_fatal is False
    assert res.valid is False
    assert len(res.errors) == 2


def test_evaluator_self_score_100() -> None:
    svg = write_canonical_svg(_make_sample_result(400, 300))
    rep = evaluate_svg_pair(svg, svg, 400, 300, problem_id="self")
    assert rep.valid is True
    assert rep.zero_score_reason is None
    assert rep.vector_f1 == 1.0
    assert rep.semantic_macro_f1 == 1.0
    assert rep.render_f1 == 1.0
    assert rep.text_f1 == 1.0
    assert rep.total_score == 100.0


def test_evaluator_collinear_split_and_circle_arcs() -> None:
    # Single line vs two collinear split lines covering exact same geometry.
    ref = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("split", 300, 200),
            lines=[LinePrimitive(20, 100, 280, 100, semantic="wall")],
            arcs=[],
            circles=[CirclePrimitive(150, 100, 40, semantic="pile")],
            texts=[],
        )
    )
    pred = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("split", 300, 200),
            lines=[
                LinePrimitive(20, 100, 140, 100, semantic="wall"),
                LinePrimitive(140, 100, 280, 100, semantic="wall"),
            ],
            arcs=[
                ArcPrimitive(110, 100, 40, 40, 0, 1, 190, 100, semantic="pile"),
                ArcPrimitive(190, 100, 40, 40, 0, 1, 110, 100, semantic="pile"),
            ],
            circles=[],
            texts=[],
        )
    )
    rep = evaluate_svg_pair(pred, ref, 300, 200, problem_id="split")
    assert rep.total_score >= 99.0
    assert rep.vector_f1 >= 0.99
    assert rep.semantic_macro_f1 >= 0.99
    assert rep.render_f1 >= 0.99


def test_evaluator_false_positive_semantic_drops_macro_f1() -> None:
    ref = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("fp", 300, 200),
            lines=[LinePrimitive(20, 100, 220, 100, semantic="wall")],
            arcs=[],
            circles=[],
            texts=[],
        )
    )
    pred = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("fp", 300, 200),
            lines=[
                LinePrimitive(20, 100, 220, 100, semantic="wall"),
                LinePrimitive(20, 140, 120, 140, semantic="concrete_beam"),
            ],
            arcs=[],
            circles=[],
            texts=[],
        )
    )
    rep = evaluate_svg_pair(pred, ref, 300, 200, problem_id="fp")
    assert math.isclose(rep.per_class_f1["wall"], 1.0, abs_tol=1e-6)
    assert rep.per_class_f1["concrete_beam"] == 0.0
    assert math.isclose(rep.semantic_macro_f1, 0.5, abs_tol=1e-6)


def test_evaluator_rebar_equivalence_and_rotation() -> None:
    ref = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("txt", 300, 200),
            lines=[],
            arcs=[],
            circles=[],
            texts=[
                    TextPrimitive(40, 60, "6A25", font_size=16.0),
                    TextPrimitive(140, 60, "4B20", font_size=16.0),
                    TextPrimitive(200, 120, "4C18", font_size=16.0),
                TextPrimitive(260, 120, "A", font_size=14.0, rotate_deg=-90.0, rotate_cx=264.06, rotate_cy=115.1),
            ],
        )
    )
    ref = (
        ref.replace(">6A25<", '>6<tspan font-family="SJQY">A</tspan>25<')
        .replace(">4B20<", '>4<tspan font-family="SJQY">B</tspan>20<')
        .replace(">4C18<", '>4<tspan font-family="SJQY">C</tspan>18<')
    )
    pred_ok = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("txt", 300, 200),
            lines=[],
            arcs=[],
            circles=[],
            texts=[
                TextPrimitive(40, 60, "6B25", font_size=16.0),
                TextPrimitive(140, 60, "4B20", font_size=16.0),
                TextPrimitive(200, 120, "4B18", font_size=16.0),
                    # Match the reference rotation around the same center.
                    TextPrimitive(260, 120, "A", font_size=14.0, rotate_deg=-90.0, rotate_cx=264.06, rotate_cy=115.1),
            ],
        )
    )
    rep_ok = evaluate_svg_pair(pred_ok, ref, 300, 200, problem_id="txt_ok")
    assert rep_ok.text_f1 == 1.0

    pred_wrong_rot = write_canonical_svg(
        ReconstructionResult(
            context=DrawingContext("txt", 300, 200),
            lines=[],
            arcs=[],
            circles=[],
            texts=[
                TextPrimitive(40, 60, "6B25", font_size=16.0),
                TextPrimitive(140, 60, "4B20", font_size=16.0),
                TextPrimitive(200, 120, "4B18", font_size=16.0),
                TextPrimitive(260, 120, "A", font_size=14.0, rotate_deg=0.0),
            ],
        )
    )
    rep_bad = evaluate_svg_pair(pred_wrong_rot, ref, 300, 200, problem_id="txt_bad")
    assert rep_bad.text_f1 < 1.0


def test_evaluator_zero_score_fatal_returns_zero() -> None:
    ref = write_canonical_svg(_make_sample_result(400, 300))
    bad_pred = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"/>'
    rep = evaluate_svg_pair(bad_pred, ref, 400, 300, problem_id="bad")
    assert rep.valid is False
    assert rep.total_score == 0.0
    assert rep.zero_score_reason is not None and len(rep.zero_score_reason) > 0


def test_generate_benchmark_dataset_and_noise_render(tmp_path: Path) -> None:
    dirs = generate_benchmark_dataset(tmp_path / "bench", count=4, include_reference=True, seed=42)
    assert len(dirs) == 4

    for idx, prob_dir in enumerate(dirs, start=1):
        png_path = prob_dir / "input" / "drawing.png"
        inst_path = prob_dir / "instruction.md"
        ref_path = prob_dir / "reference.svg"
        assert png_path.exists()
        assert inst_path.exists()
        assert ref_path.exists()

        with Image.open(png_path) as im:
            w, h = im.size
        val = validate_svg(ref_path, w, h)
        assert val.valid is True, f"{prob_dir.name} errors: {val.errors}"
        assert val.zero_score_fatal is False

        rep = evaluate_svg_pair(ref_path, ref_path, w, h, problem_id=f"{idx:03d}")
        assert rep.total_score == 100.0

    # Verify add_realistic_noise path produces a valid PNG
    noisy_png = tmp_path / "noisy.png"
    render_svg_to_png((dirs[0] / "reference.svg").read_text(encoding="utf-8"), noisy_png, add_realistic_noise=True)
    assert noisy_png.exists()
    with Image.open(noisy_png) as im:
        assert im.size == (1200, 900)
