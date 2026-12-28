"""Regression tests for small CAD rings, OCR ownership and color separation."""

import numpy as np
import pytest
from scipy import ndimage

from png2svg import preprocess


def _ring(shape: tuple[int, int], cx: float, cy: float, radius: float) -> np.ndarray:
    y, x = np.ogrid[: shape[0], : shape[1]]
    return np.abs(np.hypot(x - cx, y - cy) - radius) <= 0.75


def _drawing(ink: np.ndarray) -> np.ndarray:
    return np.where(ink, 0, 255).astype(np.uint8)


def test_isolated_drain_preserves_full_ink_and_cavities() -> None:
    ring = _ring((96, 156), 40.25, 32.5, 5.4)
    fixture = np.zeros_like(ring)
    fixture[10:80, 70:145] = True
    fixture[12:78, 72:143] = False
    text = np.zeros_like(ring)
    text[60:73, 12:15] = True
    ink = ring | fixture | text
    art = preprocess.preprocess_drawing(_drawing(ink))

    assert len(art.small_rings) == 1
    assert art.small_rings[0] == pytest.approx((40.25, 32.5, 5.4), abs=0.3)
    np.testing.assert_array_equal(art.ink_mask, ink)
    np.testing.assert_array_equal(art.graphic_mask, ring | fixture)
    np.testing.assert_array_equal(art.text_mask, text)
    assert len(art.glyph_components) == 1
    assert ndimage.label(~art.ink_mask)[1] == 3  # Exterior, drain and fixture.


def test_ring_order_and_radius_limits() -> None:
    ink = np.zeros((160, 220), dtype=bool)
    expected = [(28, 110, 3.4), (69, 38, 2.6), (112, 75, 7.33), (191, 20, 12.5)]
    for cx, cy, radius in [*expected, (30, 25, 2.0), (185, 120, 14.0)]:
        ink |= _ring(ink.shape, cx, cy, radius)
    art = preprocess.preprocess_drawing(_drawing(ink))
    np.testing.assert_allclose(art.small_rings, expected, atol=0.3)
    assert all(2.6 <= radius <= 12.5 for _, _, radius in art.small_rings)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("radius", [5.4, 9.0])
def test_1080_keeps_both_zeros_and_eight_in_ocr(radius: float, vertical: bool) -> None:
    # Deliberately use perfectly round zeros, including one size that also
    # passes the older axis-bubble detector. The eight has two enclosed holes.
    ink = np.zeros((48, 128), dtype=bool)
    extent = int(radius + 0.75)
    ink[24 - extent : 25 + extent, 10:13] = True
    for cx in (40, 72, 104):
        ink |= _ring(ink.shape, cx, 24, radius)
    ink[24, 72 - extent : 73 + extent] = True
    if vertical:
        ink = ink.T
    art = preprocess.preprocess_drawing(_drawing(ink))
    assert art.small_rings == []
    assert len(art.glyph_components) == 4
    np.testing.assert_array_equal(art.text_mask, ink)
    np.testing.assert_array_equal(art.ink_mask, ink)
    assert not art.graphic_mask.any()


def test_six_nine_and_phi_stay_in_text_despite_large_holes() -> None:
    ink = np.zeros((72, 136), dtype=bool)
    for cx in (24, 64, 104):
        ink |= _ring(ink.shape, cx, 36, 9.0)
    ink[18:37, 15] = True  # Ascender on the left of the six.
    ink[36:55, 73] = True  # Descender on the right of the nine.
    ink[22:51, 104] = True  # Phi.
    art = preprocess.preprocess_drawing(_drawing(ink))
    assert art.small_rings == []
    assert len(art.glyph_components) == 3
    np.testing.assert_array_equal(art.text_mask, ink)


@pytest.mark.parametrize(
    ("height", "gap", "protected"),
    [(11, 40, True), (36, 40, True), (10, 40, False), (20, 41, False)],
)
def test_single_neighbor_at_baseline_limits(
    height: int, gap: int, protected: bool
) -> None:
    ring = _ring((64, 128), 24.5, 30.5, 9.4)
    ys, xs = np.nonzero(ring)
    assert np.ptp(ys) + 1 == 20
    start = xs.max() + 1 + gap
    ink = ring.copy()
    ink[31 - height // 2 : 31 - height // 2 + height, start : start + 4] = True
    art = preprocess.preprocess_drawing(_drawing(ink))
    assert len(art.small_rings) == (0 if protected else 1)
    assert np.all(art.text_mask[ring] == protected)


def test_axis_bubble_rescues_enclosed_zero() -> None:
    zero = _ring((80, 80), 40, 40, 5.4)
    bubble = _ring(zero.shape, 40, 40, 24)
    art = preprocess.preprocess_drawing(_drawing(zero | bubble))
    assert art.small_rings == []
    np.testing.assert_array_equal(art.text_mask, zero)
    np.testing.assert_array_equal(art.graphic_mask, bubble)


def test_open_crossed_filled_and_square_shapes_are_not_rings() -> None:
    ink = np.zeros((64, 240), dtype=bool)
    for cx in (24, 84, 144):
        ink |= _ring(ink.shape, cx, 32, 5.4)
    ink[30:35, 24:32] = False
    ink[22:43, 84] = True  # Phi
    ink[27:38, 139:150] = True
    ink[26:39, 198:211] = True
    ink[28:37, 200:209] = False
    art = preprocess.preprocess_drawing(_drawing(ink))
    assert art.small_rings == []
    np.testing.assert_array_equal(art.text_mask, ink)


@pytest.mark.parametrize("tinted", [False, True])
def test_large_monochrome_matches_full_hsv(
    monkeypatch: pytest.MonkeyPatch, tinted: bool
) -> None:
    rgb = np.full((80, 2000, 3), 255, dtype=np.uint8)
    if tinted:
        rgb[:] = (230, 236, 242)
    rgb[12:15, 27:1850] = 30
    rgb[15, 27:1850] = 225  # Weak connected ink.
    rgb[50, 100] = 170  # Faint noise.
    rgb[52, 120] = 50  # Dark dot.
    if tinted:
        rgb[30:32, 30:132] = (114, 120, 126)
        rgb[38:42, 450:980] = (126, 120, 114)
        rgb = rgb.transpose(1, 0, 2)

    with monkeypatch.context() as reference:
        reference.setattr(preprocess, "_is_large_monochrome", lambda *_: False)
        full = preprocess.preprocess_drawing(rgb)
    monkeypatch.setattr(
        preprocess,
        "_compute_hsv_components",
        lambda _: pytest.fail("Unexpected HSV conversion"),
    )
    fast = preprocess.preprocess_drawing(rgb)
    np.testing.assert_array_equal(fast.ink_mask, full.ink_mask)
    np.testing.assert_array_equal(fast.gray, full.gray)
    assert fast.color_layer_masks.keys() == full.color_layer_masks.keys()
    for name, expected in full.color_layer_masks.items():
        np.testing.assert_array_equal(fast.color_layer_masks[name], expected)


def test_dark_tinted_paper_preserves_color_after_white_balance() -> None:
    rgb = np.full((64, 2000, 3), (110, 116, 122), dtype=np.uint8)
    rgb[20:24, 40:100] = (59, 53, 47)
    # The shorter page always uses full HSV. Its constant margins ensure that
    # the one extra background column does not change the local ink threshold.
    full = preprocess.preprocess_drawing(rgb[:, :-1])
    art = preprocess.preprocess_drawing(rgb)
    np.testing.assert_array_equal(art.ink_mask[:, :-1], full.ink_mask)
    for name, expected in full.color_layer_masks.items():
        np.testing.assert_array_equal(art.color_layer_masks[name][:, :-1], expected)


def test_large_color_drawing_preserves_every_layer() -> None:
    rgb = np.full((85, 2111, 3), 255, dtype=np.uint8)
    palette = {
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "cyan": (0, 255, 255),
        "blue": (0, 0, 255),
        "gray_dark": (20, 20, 20),
    }
    layers = {}
    for i, (name, color) in enumerate(palette.items()):
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[11 + 12 * i, 1897:2091] = True
        rgb[mask] = color
        layers[name] = mask
    art = preprocess.preprocess_drawing(rgb)
    assert art.color_layer_masks.keys() == layers.keys()
    for name, mask in layers.items():
        np.testing.assert_array_equal(art.color_layer_masks[name], mask)
    np.testing.assert_array_equal(
        art.ink_mask, np.logical_or.reduce(list(layers.values()))
    )


def test_single_colored_pixel_is_not_missed_on_a_large_page() -> None:
    rgb = np.full((2003, 82, 3), 255, dtype=np.uint8)
    rgb[1999, 79] = (0, 255, 255)
    art = preprocess.preprocess_drawing(rgb)
    assert art.ink_mask[1999, 79]
    assert art.color_layer_masks["cyan"].sum() == 1
