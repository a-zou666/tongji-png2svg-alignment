"""Out-of-distribution generalization & real-CAD tests for tongji-png2svg.

Covers non-Arial CJK fonts, JPEG compression, rectangular structural boxes,
graphical table/chair & split-arc door detection without text labels, and
real FloorPlanCAD drawing SVG schema validity.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.ocr_engine import recognize_texts
from png2svg.pipeline import PNG2SVGPipeline
from png2svg.preprocess import preprocess_drawing
from png2svg.semantics import classify_semantics
from png2svg.validator import validate_svg

ROOT = Path(__file__).resolve().parents[1]


def _rect_lines(x0: float, y0: float, x1: float, y1: float) -> list[LinePrimitive]:
    return [
        LinePrimitive(x0, y0, x1, y0),
        LinePrimitive(x1, y0, x1, y1),
        LinePrimitive(x1, y1, x0, y1),
        LinePrimitive(x0, y1, x0, y0),
    ]


def test_ood_cjk_non_arial_jpeg_ocr() -> None:
    """Offline OCR should recover Chinese & English CAD labels on msyh.ttc + JPEG q=75."""
    if os.name != "nt" or os.environ.get("PNG2SVG_DISABLE_WINRT_OCR") == "1":
        pytest.skip("Windows WinRT offline zh-Hans-CN OCR not enabled in this environment")

    font_path = r"C:\Windows\Fonts\msyh.ttc"
    if not os.path.isfile(font_path):
        pytest.skip("msyh.ttc not installed")

    img = Image.new("RGB", (520, 200), (248, 246, 240))  # slight cream tint
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 24)
    draw.text((28, 30), "卫生间", fill=(20, 20, 20), font=font)
    draw.text((220, 30), "卧室", fill=(20, 20, 20), font=font)
    draw.text((28, 110), "KL7", fill=(20, 20, 20), font=font)
    draw.text((220, 110), "3600", fill=(20, 20, 20), font=font)

    # Round-trip through lossy JPEG compression (breaks exact pixel-equality matchers).
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    jpeg_rgb = np.asarray(Image.open(buf).convert("RGB"))

    artifacts = preprocess_drawing(jpeg_rgb)
    texts = recognize_texts(artifacts)
    joined = " ".join(t.content for t in texts)

    for expected in ("卫生间", "卧室", "KL7", "3600"):
        assert expected in joined, f"Missing {expected!r} in OCR output: {[t.content for t in texts]}"


def test_rectangular_nested_column_and_foundation_recovery() -> None:
    """_recover_nested_boxes must handle non-square rectangular columns & foundations."""
    w, h = 420, 420
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    axes = [LinePrimitive(40, 200, 360, 200), LinePrimitive(200, 40, 200, 360)]
    for ln in axes:
        draw.line((ln.x1, ln.y1, ln.x2, ln.y2), fill="black")

    # Rectangular column: rx=14, ry=24 (28x48); foundation: rx=36, ry=52 (72x104)
    draw.rectangle((200 - 14, 200 - 24, 200 + 14, 200 + 24), outline="black", width=2)
    draw.rectangle((200 - 36, 200 - 52, 200 + 36, 200 + 52), outline="black", width=1)

    circles = [CirclePrimitive(26, 200, 14), CirclePrimitive(200, 374, 14)]
    labels = [TextPrimitive(22, 205, "A", 14), TextPrimitive(196, 379, "1", 14)]
    out_lines, _, _ = classify_semantics(
        axes,
        [],
        circles,
        labels,
        DrawingContext("rect_col", w, h, "structural"),
        artifacts=preprocess_drawing(np.asarray(img)),
    )
    assert sum(1 for l in out_lines if l.semantic == "concrete_column") >= 4
    assert sum(1 for l in out_lines if l.semantic == "foundation") >= 4


def test_graphical_table_chair_and_split_door_arc_no_text() -> None:
    """Detect dining table + 2 box chairs and a grid-split 42-deg door arc purely from geometry."""
    ctx = DrawingContext("geom_blocks", 600, 500, "architectural")
    lines: list[LinePrimitive] = []
    arcs: list[ArcPrimitive] = []

    # Table 80x120 at (200, 150)
    table_start = len(lines)
    lines.extend(_rect_lines(200, 150, 280, 270))
    table_end = len(lines)

    # 2 box chairs flanking left & right sides (24x28 each, 12px outside table)
    ch1_start = len(lines)
    lines.extend(_rect_lines(164, 195, 188, 223))
    ch1_end = len(lines)
    ch2_start = len(lines)
    lines.extend(_rect_lines(292, 195, 316, 223))
    ch2_end = len(lines)

    # Split 42-deg door swing arc (r=70 centered at (440, 360)) + hinged leaf
    # From (510, 360) swept ~42 deg up -> (492.0, 313.2)
    arcs.append(ArcPrimitive(510.0, 360.0, 70.0, 70.0, large_arc=0, sweep=0, x2=492.0, y2=313.2, cx=440.0, cy=360.0))
    leaf_idx = len(lines)
    lines.append(LinePrimitive(440.0, 360.0, 492.0, 313.2))

    out_lines, out_arcs, _ = classify_semantics(lines, arcs, [], [], ctx)

    assert all(out_lines[i].semantic == "table" for i in range(table_start, table_end))
    assert all(out_lines[i].semantic == "chair" for i in range(ch1_start, ch1_end))
    assert all(out_lines[i].semantic == "chair" for i in range(ch2_start, ch2_end))
    assert out_arcs[0].semantic == "single_leaf_door"
    assert out_lines[leaf_idx].semantic == "single_leaf_door"


def test_real_floorplancad_smoke_valid_svg() -> None:
    """Reconstructing a real ICCV 2021 FloorPlanCAD PNG must yield a zero-error canonical SVG."""
    sample_png = ROOT / "data" / "floorplancad_dev_20" / "images" / "0014-0042.png"
    if not sample_png.is_file():
        pytest.skip("FloorPlanCAD dev image not downloaded")

    pipe = PNG2SVGPipeline()
    recon = pipe.reconstruct_image(sample_png, problem_id="fpcad_smoke")
    val = validate_svg(recon.svg_text, recon.context.width, recon.context.height)
    assert val.valid, f"Invalid SVG: {val.errors}"
    assert not val.zero_score_fatal
    assert len(recon.lines) >= 200
    detected_sems = {p.semantic for p in (*recon.lines, *recon.arcs, *recon.circles) if p.semantic}
    assert {"wall", "single_leaf_door", "table", "chair"}.issubset(detected_sems)
    # When offline ONNX model is present, verify neuro-symbolic multi-class recovery.
    if (ROOT / "models" / "floorcad_yolov8n_seg.onnx").is_file() and os.environ.get("PNG2SVG_DISABLE_NEURAL") != "1":
        assert {"bed", "sofa", "toilet", "sink", "double_leaf_door"}.issubset(detected_sems)
