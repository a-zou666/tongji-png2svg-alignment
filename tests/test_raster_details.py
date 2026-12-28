"""Regression tests for raster-supported CAD reconstruction."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from png2svg.contracts import CirclePrimitive, DrawingContext, LinePrimitive, TextPrimitive
from png2svg.ocr_engine import recognize_texts
from png2svg.preprocess import preprocess_drawing
from png2svg.semantics import classify_semantics


def test_small_native_labels_and_rotated_baselines():
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(name, 13)
            break
        except OSError:
            continue
    else:
        pytest.skip("No small outline font installed")
    image = Image.new("L", (310, 180), 255)
    draw = ImageDraw.Draw(image)
    for x, label in [(19, "3750"), (98, "R-047"), (177, "1:250")]:
        draw.text((x, 51), label, font=font, anchor="ls", fill=0)
    patch = Image.new("L", (80, 40), 255)
    ImageDraw.Draw(patch).text((9, 28), "KL7", font=font, anchor="ls", fill=0)
    image.paste(patch.transpose(Image.Transpose.ROTATE_90), (220, 70))
    texts = recognize_texts(preprocess_drawing(np.asarray(image.convert("RGB"))))
    labels = {t.content: (t.x, t.y, t.rotate_deg) for t in texts}
    assert labels == {"3750": (19, 51, 0), "R-047": (98, 51, 0), "1:250": (177, 51, 0), "KL7": (248, 141, -90)}


@pytest.mark.parametrize("opening", [True, False])
def test_wall_requires_local_thinning_for_glass(opening):
    image = Image.new("RGB", (430, 240), "white")
    draw = ImageDraw.Draw(image)
    lines = []
    for y in (91, 105):
        draw.line((45, y, 371, y), fill="black", width=2)
        if opening:
            draw.line((127, y + 1, 217, y + 1), fill="white")
        lines.append(LinePrimitive(45, y, 371, y))
    draw.line((122, 98, 217, 98), fill="black")
    lines.append(LinePrimitive(122, 98, 217, 98))
    # A second centerline on the same wall has no local thinning.
    draw.line((253, 98, 348, 98), fill="black")
    lines.append(LinePrimitive(253, 98, 348, 98))
    out, _, _ = classify_semantics(
        lines, [], [], [], DrawingContext("test", 430, 240), artifacts=preprocess_drawing(np.asarray(image))
    )
    # Thinning supports the inset sash. Its vector starts before the thin run.
    assert out == [
        replace(lines[0], semantic="wall"),
        replace(lines[1], semantic="wall"),
        replace(lines[2], semantic="glass" if opening else None),
        lines[3],
    ]


def test_crossing_grid_dashes_are_not_text():
    image = Image.new("RGB", (120, 120), "white")
    draw = ImageDraw.Draw(image)
    for i in (30, 50, 70):
        draw.line((i, 56, i + 14, 56), fill="black")
        draw.line((58, i, 58, i + 14), fill="black")
    artifacts = preprocess_drawing(np.asarray(image))
    assert artifacts.graphic_mask[56, 58]
    assert not artifacts.text_mask[56, 58]


def test_nested_outlines_do_not_invent_symmetric_piles():
    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    axes = [LinePrimitive(46, 173, 330, 173), LinePrimitive(186, 41, 186, 336)]
    for line in axes:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill="black")
    for r in (11, 35):
        draw.rectangle((186 - r, 173 - r, 186 + r, 173 + r), outline="black")
    for x in (165, 207):
        draw.ellipse((x - 6, 146, x + 6, 158), outline="black")
    circles = [CirclePrimitive(32, 173, 14), CirclePrimitive(186, 350, 14), CirclePrimitive(165, 152, 6)]
    labels = [TextPrimitive(28, 178, "A", 14), TextPrimitive(182, 355, "2", 14)]
    out, _, rings = classify_semantics(
        axes,
        [],
        circles,
        labels,
        DrawingContext("test", 400, 400, "structural"),
        artifacts=preprocess_drawing(np.asarray(image)),
    )
    assert sum(l.semantic == "concrete_column" for l in out) == 4
    assert sum(l.semantic == "foundation" for l in out) == 4
    assert {(c.cx, c.cy) for c in rings if c.semantic == "pile"} == {(165, 152), (207, 152)}
