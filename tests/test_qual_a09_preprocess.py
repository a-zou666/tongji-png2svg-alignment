"""Synthetic pixel-level regressions for engineering drawing preprocessing."""

import numpy as np
import pytest

from png2svg.contracts import PreprocessArtifacts
from png2svg.preprocess import preprocess_drawing


def _preprocess_checked(page: np.ndarray) -> PreprocessArtifacts:
    art = preprocess_drawing(page)
    assert isinstance(art, PreprocessArtifacts)
    shape = page.shape[:2]
    assert (art.height, art.width) == shape
    assert art.rgb.shape == (*shape, 3)
    assert art.gray.shape == shape
    assert art.rgb.dtype == art.gray.dtype == np.uint8
    assert set(art.color_layer_masks) == {"red", "green", "cyan", "blue", "gray_dark"}
    for mask in (art.ink_mask, art.graphic_mask, art.text_mask, *art.color_layer_masks.values()):
        assert mask.shape == shape
        assert mask.dtype == np.bool_

    # Rescued curves can also belong to text. The union must still cover exactly the ink.
    np.testing.assert_array_equal(art.graphic_mask | art.text_mask, art.ink_mask)
    for name, layer in art.color_layer_masks.items():
        assert not (layer & ~art.ink_mask).any(), name
    return art


@pytest.mark.parametrize("level", [255, 0], ids=["white", "black"])
def test_uniform_page_preserves_polarity(level: int) -> None:
    page = np.full((64, 97), level, dtype=np.uint8)
    expected = np.full(page.shape, level == 0, dtype=bool)

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.gray, page)
    np.testing.assert_array_equal(art.ink_mask, expected)
    np.testing.assert_array_equal(art.graphic_mask, expected)
    np.testing.assert_array_equal(art.color_layer_masks["gray_dark"], expected)
    for name in ("red", "green", "cyan", "blue"):
        assert not art.color_layer_masks[name].any()
    assert not art.text_mask.any()
    assert not art.glyph_components
    assert not art.small_rings


@pytest.mark.parametrize("paper, stroke", [(255, 210), (235, 190)])
def test_one_pixel_gray_line_survives_background_normalization(paper: int, stroke: int) -> None:
    page = np.full((160, 256), paper, dtype=np.uint8)
    page[73, 12:234] = stroke
    line = page == stroke

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.ink_mask, line)
    np.testing.assert_array_equal(art.graphic_mask, line)
    assert np.all(art.gray[~line] == 255)
    assert np.all((art.gray[line] > 140) & (art.gray[line] < 255))
    assert not any(layer.any() for layer in art.color_layer_masks.values())


def test_weak_edges_need_adjacent_ink_and_faint_specks_are_removed() -> None:
    page = np.full((160, 256), 255, dtype=np.uint8)
    page[40, 16:240] = 210
    page[41, 80:160] = 225
    page[80, 80:160] = 225  # Same contrast, away from the stroke.
    page[100, 20] = 210
    page[100, 30:32] = 210
    page[100, 40] = 0  # A dark dot is meaningful even in isolation.
    expected = np.zeros(page.shape, dtype=bool)
    expected[40, 16:240] = True
    expected[41, 80:160] = True
    expected[100, 40] = True

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.ink_mask, expected)
    np.testing.assert_array_equal(art.color_layer_masks["gray_dark"], page == 0)


def test_cad_layers_distinguish_equal_gray_values_and_keep_unmapped_ink() -> None:
    page = np.full((96, 172, 3), 255, dtype=np.uint8)
    # Each row gives the stroke position, RGB, normalized gray and named layer.
    strokes = [
        (12, (255, 0, 0), 76, "red"),
        (23, (0, 255, 0), 150, "green"),
        (34, (160, 255, 255), 227, "cyan"),
        (45, (0, 0, 255), 29, "blue"),
        (56, (64, 64, 64), 64, "gray_dark"),
        (67, (255, 255, 0), 226, None),  # Yellow is ink without a dedicated layer.
    ]
    span = slice(14, 158)
    expected = np.zeros(page.shape[:2], dtype=bool)
    for y, rgb, _, _ in strokes:
        page[y, span] = rgb
        expected[y, span] = True
    page[78, span] = 227  # Same gray as cyan, too faint to be ink on its own.

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.rgb, page)
    np.testing.assert_array_equal(art.ink_mask, expected)
    np.testing.assert_array_equal(art.graphic_mask, expected)
    assert np.all(art.gray[78, span] == 227)
    for y, _, gray, layer in strokes:
        assert np.all(art.gray[y, span] == gray)
        if layer is not None:
            mask = np.zeros_like(expected)
            mask[y, span] = True
            np.testing.assert_array_equal(art.color_layer_masks[layer], mask, err_msg=layer)


@pytest.mark.parametrize("short_side", [1, 9])
@pytest.mark.parametrize("vertical", [False, True], ids=["wide", "tall"])
def test_extreme_aspect_ratio_keeps_both_border_strokes(short_side: int, vertical: bool) -> None:
    strip = np.full((short_side, 4097), 255, dtype=np.uint8)
    strip[short_side // 2, :1300] = 32
    strip[short_side // 2, 3071:] = 32
    page = strip.T if vertical else strip
    expected = page == 32

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.ink_mask, expected)
    np.testing.assert_array_equal(art.graphic_mask, expected)
    np.testing.assert_array_equal(art.color_layer_masks["gray_dark"], expected)


def test_glyph_and_ring_metadata_match_their_source_pixels() -> None:
    # A compact HLT row keeps the curved-looking corner of L in text only.
    text = np.zeros((96, 176), dtype=bool)
    text[14:27, 20:22] = text[14:27, 28:30] = True
    text[20, 22:28] = True
    text[14:27, 36:38] = text[25:27, 38:45] = True
    text[14:16, 50:60] = text[16:27, 54:56] = True
    y, x = np.ogrid[:96, :176]
    ring = np.abs(np.hypot(x - 121, y - 53) - 7) <= 0.75
    line = np.zeros_like(text)
    line[82, 8:168] = True
    page = np.full((*text.shape, 3), 255, dtype=np.uint8)
    page[text | ring] = 0
    page[line] = (255, 0, 0)

    art = _preprocess_checked(page)

    np.testing.assert_array_equal(art.text_mask, text)
    np.testing.assert_array_equal(art.graphic_mask, ring | line)
    np.testing.assert_array_equal(art.color_layer_masks["gray_dark"], text | ring)
    np.testing.assert_array_equal(art.color_layer_masks["red"], line)
    assert len(art.small_rings) == 1
    assert art.small_rings[0] == pytest.approx((121, 53, 7), abs=0.3)
    assert [g.bbox for g in art.glyph_components] == [
        (20, 14, 30, 27),
        (36, 14, 45, 27),
        (50, 14, 60, 27),
    ]
    for glyph in art.glyph_components:
        x0, y0, x1, y1 = glyph.bbox
        expected = text[y0:y1, x0:x1]
        assert glyph.mask.dtype == np.bool_
        np.testing.assert_array_equal(glyph.mask, expected)
        rows, cols = np.nonzero(expected)
        assert glyph.area == len(rows)
        assert glyph.centroid == pytest.approx((x0 + cols.mean(), y0 + rows.mean()))
