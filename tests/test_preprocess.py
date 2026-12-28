"""Unit tests for instruction_parser and preprocess modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_CLASSES,
)
from png2svg.instruction_parser import parse_instruction
from png2svg.preprocess import preprocess_drawing


def _load_test_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _make_synthetic_cad_image() -> np.ndarray:
    width, height = 640, 420
    img = Image.new("RGB", (width, height), (248, 246, 240))
    draw = ImageDraw.Draw(img)

    # Outer frame lines (black).
    draw.rectangle([20, 20, width - 20, height - 20], outline=(15, 15, 15), width=2)

    # Long horizontal dashed grid line.
    for x in range(60, 560, 28):
        draw.line([(x, 120), (x + 16, 120)], fill=(40, 40, 40), width=2)

    # Colored red beam line.
    draw.line([(80, 280), (540, 280)], fill=(220, 20, 20), width=3)

    # Axis bubble circle with "A" strictly inside.
    bubble_cx, bubble_cy, bubble_r = 120, 200, 24
    draw.ellipse(
        [
            bubble_cx - bubble_r,
            bubble_cy - bubble_r,
            bubble_cx + bubble_r,
            bubble_cy + bubble_r,
        ],
        outline=(15, 15, 15),
        width=2,
    )
    font = _load_test_font(22)
    draw.text((bubble_cx, bubble_cy), "A", fill=(10, 10, 10), font=font, anchor="mm")

    # Standalone text label "3600".
    draw.text((310, 200), "3600", fill=(10, 10, 10), font=font, anchor="mm")

    # Add slight Gaussian noise.
    rng = np.random.default_rng(42)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0.0, 5.0, size=arr.shape)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def test_parse_instruction_architectural_from_file(tmp_path: Path) -> None:
    md = tmp_path / "instruction.md"
    md.write_text(
        "# 建筑平面图矢量化任务\n\n"
        "请识别图中的墙体、门窗、洁具、家具以及 single_leaf_door、toilet 等构件。\n",
        encoding="utf-8",
    )
    ctx = parse_instruction(md, problem_id="arch_01", width=1600, height=1200)
    assert ctx.problem_id == "arch_01"
    assert ctx.width == 1600
    assert ctx.height == 1200
    assert ctx.discipline == "architectural"
    expected = tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in STRUCTURAL_ONLY_CLASSES)
    assert ctx.allowed_semantics == expected
    assert "single_leaf_door" in ctx.notes
    assert "toilet" in ctx.notes


def test_parse_instruction_structural_from_literal() -> None:
    text = (
        "本图为结构梁平法施工图，包含混凝土梁、钢筋、配筋标注以及 foundation 和 pile。\n"
        "请输出完整 SVG。"
    )
    ctx = parse_instruction(text, problem_id="struct_01")
    assert ctx.discipline == "structural"
    expected = tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in ARCHITECTURAL_ONLY_CLASSES)
    assert ctx.allowed_semantics == expected
    assert "foundation" in ctx.notes
    assert "pile" in ctx.notes
    assert "concrete_beam" in ctx.notes


def test_parse_instruction_mixed_and_negation() -> None:
    mixed = parse_instruction("This drawing contains both architectural floor plan and structural framing details.")
    assert mixed.discipline == "mixed"
    assert mixed.allowed_semantics == TARGET_SEMANTIC_CLASSES

    arch_only = parse_instruction("建筑平面图，包含墙体、门窗、洁具，不包含结构配筋。")
    assert arch_only.discipline == "architectural"
    for cls in STRUCTURAL_ONLY_CLASSES:
        assert cls not in arch_only.allowed_semantics


def test_preprocess_drawing_separates_layers_and_glyphs(tmp_path: Path) -> None:
    arr = _make_synthetic_cad_image()
    img_path = tmp_path / "synthetic_cad.png"
    Image.fromarray(arr).save(img_path)

    art = preprocess_drawing(img_path)

    assert art.width == 640
    assert art.height == 420
    assert art.ink_mask.dtype == bool
    assert art.graphic_mask.dtype == bool
    assert art.text_mask.dtype == bool
    assert set(art.color_layer_masks.keys()) == {"red", "cyan", "green", "blue", "gray_dark"}

    # Clean disjoint partition.
    assert not np.any(art.graphic_mask & art.text_mask)
    assert np.array_equal(art.graphic_mask | art.text_mask, art.ink_mask)

    # Outer frame line stays in graphic_mask.
    frame_region = art.graphic_mask[18:23, 100:500]
    assert int(frame_region.sum()) > 300
    assert int(art.text_mask[18:23, 100:500].sum()) == 0

    # Long dashed grid line stays in graphic_mask, not stolen by text_mask.
    dash_graphic = int(art.graphic_mask[116:125, 60:560].sum())
    dash_text = int(art.text_mask[116:125, 60:560].sum())
    assert dash_graphic > 400
    assert dash_text == 0

    # Red beam line detected in color_layer_masks["red"] and graphic_mask.
    red_region = art.color_layer_masks["red"][276:285, 80:540]
    assert int(red_region.sum()) > 800
    assert int(art.graphic_mask[276:285, 80:540].sum()) > 800

    # Axis bubble outer ring stays in graphic_mask.
    ring_top = art.graphic_mask[174:180, 112:128]
    ring_bottom = art.graphic_mask[220:227, 112:128]
    assert int(ring_top.sum()) > 10
    assert int(ring_bottom.sum()) > 10
    assert int(art.text_mask[174:180, 112:128].sum()) == 0

    # Letter "A" inside bubble extracted to text_mask and glyph_components.
    inner_a_text = int(art.text_mask[188:213, 108:133].sum())
    assert inner_a_text > 30
    assert any(
        102 <= g.centroid[0] <= 138 and 182 <= g.centroid[1] <= 218
        for g in art.glyph_components
    )

    # Text label "3600" extracted to text_mask and glyph_components.
    label_region_text = int(art.text_mask[185:216, 270:355].sum())
    assert label_region_text > 100
    label_glyphs = [
        g for g in art.glyph_components if 265 <= g.centroid[0] <= 360 and 182 <= g.centroid[1] <= 218
    ]
    assert len(label_glyphs) >= 2


def test_preprocess_drawing_accepts_grayscale_and_rgba_arrays() -> None:
    gray = np.full((120, 160), 255, dtype=np.uint8)
    gray[40:43, 20:140] = 20
    art_gray = preprocess_drawing(gray)
    assert art_gray.rgb.shape == (120, 160, 3)
    assert int(art_gray.graphic_mask[39:44, 20:140].sum()) > 200

    rgba = np.zeros((120, 160, 4), dtype=np.uint8)
    rgba[60:63, 20:140, 2] = 220
    rgba[60:63, 20:140, 3] = 255
    art_rgba = preprocess_drawing(rgba)
    assert int(art_rgba.color_layer_masks["blue"][59:64, 20:140].sum()) > 200
