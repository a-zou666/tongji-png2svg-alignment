"""Tests for offline multi-font template-matching CAD OCR engine."""

from __future__ import annotations

import os
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from png2svg.contracts import ConnectedGlyph, DrawingContext, PreprocessArtifacts
from png2svg.ocr_engine import _normalize_token, recognize_texts


def _load_test_font(filename: str = "arial.ttf", size: int = 28) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    path = os.path.join(r"C:\Windows\Fonts", filename)
    if os.path.isfile(path):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _extract_components(ink_mask: np.ndarray) -> list[ConnectedGlyph]:
    """Extract ConnectedGlyph entries with 8-connectivity directly via scipy."""
    struct = np.ones((3, 3), dtype=bool)
    labeled, num_features = ndimage.label(ink_mask, structure=struct)
    glyphs: list[ConnectedGlyph] = []
    slices = ndimage.find_objects(labeled)
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        local_mask = labeled[ys, xs] == idx
        area = int(local_mask.sum())
        if area < 2:
            continue
        ly, lx = np.nonzero(local_mask)
        cy = float(ys.start + ly.mean())
        cx = float(xs.start + lx.mean())
        glyphs.append(
            ConnectedGlyph(
                bbox=(int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)),
                mask=local_mask,
                centroid=(cx, cy),
                area=area,
            )
        )
    return glyphs


def _render_cad_canvas(
    width: int,
    height: int,
    items: list[tuple[str, int, int, int, float, str]],
) -> tuple[PreprocessArtifacts, list[dict[str, object]]]:
    """Render synthetic CAD labels onto a white canvas.

    Each item: (text, x, y, font_size, rotate_deg, font_name).
    rotate_deg == -90.0 renders bottom-to-top vertical text via PIL rotate(90).
    """
    canvas = Image.new("L", (width, height), 255)
    expected: list[dict[str, object]] = []

    for text, x, y, font_size, rotate_deg, font_name in items:
        font = _load_test_font(font_name, size=font_size)
        if rotate_deg == 0.0:
            draw = ImageDraw.Draw(canvas)
            bbox = draw.textbbox((x, y), text, font=font)
            draw.text((x, y), text, fill=0, font=font)
            cx = (bbox[0] + bbox[2]) * 0.5
            cy = (bbox[1] + bbox[3]) * 0.5
            expected.append(
                {
                    "text": text,
                    "cx": cx,
                    "cy": cy,
                    "font_size": font_size,
                    "rotate_deg": 0.0,
                    "bbox": bbox,
                }
            )
        else:
            # Render horizontally onto a temp image, rotate CCW 90 deg (SVG rotate(-90)).
            tmp = Image.new("L", (280, 120), 255)
            td = ImageDraw.Draw(tmp)
            tb = td.textbbox((20, 20), text, font=font)
            td.text((20, 20), text, fill=0, font=font)
            crop = tmp.crop((max(0, tb[0] - 2), max(0, tb[1] - 2), tb[2] + 2, tb[3] + 2))
            rot = crop.rotate(90, expand=True)
            rw, rh = rot.size
            # Paste centered near (x, y) using dark-pixel composite.
            px = x - rw // 2
            py = y - rh // 2
            base_arr = np.asarray(canvas, dtype=np.uint8).copy()
            rot_arr = np.asarray(rot, dtype=np.uint8)
            base_arr[py : py + rh, px : px + rw] = np.minimum(
                base_arr[py : py + rh, px : px + rw], rot_arr
            )
            canvas = Image.fromarray(base_arr, mode="L")
            expected.append(
                {
                    "text": text,
                    "cx": float(x),
                    "cy": float(y),
                    "font_size": font_size,
                    "rotate_deg": -90.0,
                    "bbox": (px, py, px + rw, py + rh),
                }
            )

    gray = np.asarray(canvas, dtype=np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    ink_mask = gray < 160
    glyphs = _extract_components(ink_mask)
    artifacts = PreprocessArtifacts(
        width=width,
        height=height,
        rgb=rgb,
        gray=gray,
        ink_mask=ink_mask,
        graphic_mask=np.zeros_like(ink_mask),
        text_mask=ink_mask,
        glyph_components=glyphs,
    )
    return artifacts, expected


def _pred_center(pred) -> tuple[float, float]:
    if abs(pred.rotate_deg) >= 60.0 and pred.rotate_cx is not None and pred.rotate_cy is not None:
        return (float(pred.rotate_cx), float(pred.rotate_cy))
    # Approximate horizontal center from anchor x, baseline y, font_size, content len.
    approx_w = max(pred.font_size * 0.55 * len(pred.content), pred.font_size * 0.5)
    return (pred.x + approx_w * 0.5, pred.y - pred.font_size * 0.35)


def test_recognize_cad_labels_arial():
    items = [
        ("3600", 60, 40, 28, 0.0, "arial.ttf"),
        ("A", 300, 40, 28, 0.0, "arial.ttf"),
        ("1", 430, 40, 28, 0.0, "arial.ttf"),
        ("KL1", 60, 140, 28, 0.0, "arial.ttf"),
        ("6B25", 260, 140, 28, 0.0, "arial.ttf"),
        ("200x400", 60, 240, 28, 0.0, "arial.ttf"),
        ("±0.000", 290, 240, 28, 0.0, "arial.ttf"),
        ("4200", 540, 180, 28, -90.0, "arial.ttf"),
    ]
    artifacts, expected = _render_cad_canvas(640, 360, items)
    ctx = DrawingContext(problem_id="synth-arial", width=640, height=360)
    preds = recognize_texts(artifacts, ctx)

    assert len(preds) >= len(expected) - 1, f"Too few detections: {preds}"

    # Match each expected label to nearest prediction.
    matched = []
    for exp in expected:
        best = min(
            preds,
            key=lambda p: math.hypot(_pred_center(p)[0] - exp["cx"], _pred_center(p)[1] - exp["cy"]),
        )
        dist = math.hypot(_pred_center(best)[0] - exp["cx"], _pred_center(best)[1] - exp["cy"])
        matched.append((exp, best, dist))

    for exp, best, dist in matched:
        assert dist < 45.0, f"{exp['text']} matched too far ({dist:.1f}px): {best}"
        ratio = best.font_size / float(exp["font_size"])
        assert 0.5 <= ratio <= 2.0, f"{exp['text']} font_size ratio {ratio:.2f} out of range: {best}"
        if exp["rotate_deg"] == -90.0:
            assert abs(best.rotate_deg) >= 60.0, f"Expected rotated vertical text for {exp['text']}, got {best}"
        else:
            assert abs(best.rotate_deg) < 15.0, f"Expected upright text for {exp['text']}, got {best}"
        assert best.content == exp["text"], (
            f"Expected {exp['text']!r}, got {best.content!r} (conf={best.confidence:.3f})"
        )


def test_recognize_rebar_phi_and_other_fonts():
    items = [
        ("6Φ25", 50, 40, 28, 0.0, "arial.ttf"),
        ("3600", 50, 130, 26, 0.0, "consola.ttf"),
        ("KL1", 260, 130, 26, 0.0, "calibri.ttf"),
    ]
    artifacts, expected = _render_cad_canvas(480, 240, items)
    preds = recognize_texts(artifacts)
    contents = {p.content for p in preds}
    for exp in expected:
        assert exp["text"] in contents, f"Missing {exp['text']!r} in {contents} (all={preds})"


def test_noise_specks_filtered():
    gray = np.full((120, 200), 255, dtype=np.uint8)
    # Tiny 2x2 speck and small 3x2 dash speck.
    gray[20:22, 30:32] = 0
    gray[60:62, 100:103] = 0
    ink = gray < 128
    artifacts = PreprocessArtifacts(
        width=200,
        height=120,
        rgb=np.stack([gray, gray, gray], axis=-1),
        gray=gray,
        ink_mask=ink,
        graphic_mask=np.zeros_like(ink),
        text_mask=ink,
        glyph_components=_extract_components(ink),
    )
    assert recognize_texts(artifacts) == []


def test_normalize_token_cad_disambiguation():
    assert _normalize_token(list("360O"), [0.9] * 4, 0.0) == "3600"
    assert _normalize_token(list("36l0"), [0.9] * 4, 0.0) == "3610"
    assert _normalize_token(list("I200"), [0.9] * 4, 0.0) == "1200"
    assert _normalize_token(list("36S0"), [0.9] * 4, 0.0) == "3650"
    # Preserve rebar notation and beam labels.
    assert _normalize_token(list("6B25"), [0.9] * 4, 0.0) == "6B25"
    assert _normalize_token(list("6Φ25"), [0.9] * 4, 0.0) == "6Φ25"
    assert _normalize_token(list("KL1"), [0.9] * 3, 0.0) == "KL1"
    assert _normalize_token(list("200x400"), [0.9] * 7, 0.0) == "200x400"
    assert _normalize_token(list("±O.000"), [0.9] * 6, 0.0) == "±0.000"
