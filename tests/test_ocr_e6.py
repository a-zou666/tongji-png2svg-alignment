"""Synthetic OCR collisions between text, hatches and frame rules."""

import numpy as np
import pytest

from png2svg import ocr_engine as ocr
from png2svg.contracts import TextPrimitive


@pytest.mark.parametrize("token", ["0", "口", "11", "I", "H", "田"])
def test_frame_cell_needs_independent_ink(token):
    ink = np.zeros((48, 48), bool)
    ink[16:33:8, :] = True
    ink[:, 16:33:8] = True
    candidate = ((14, 14, 35, 35), TextPrimitive(14, 32, token, 18))
    assert not ocr._gate_single_character_candidates([candidate], ink)
    ink[18:23, 20] = True
    assert not ocr._through_grid_noise(candidate, ink)


def test_frame_stem_rejection_preserves_a_real_digit():
    ink = np.zeros((48, 48), bool)
    ink[:, 24] = True
    candidate = ((21, 14, 28, 34), TextPrimitive(21, 31, "1", 16))
    assert ocr._through_grid_noise(candidate, ink)
    ink[15:17, 22:24] = True
    assert not ocr._through_grid_noise(candidate, ink)


@pytest.mark.parametrize("cap", [6.4, 7.4, 8.4])
def test_vectorized_interference_bound_matches_individual_patches(cap):
    rng = np.random.default_rng(91)
    gray = np.where(rng.random((165, 199)) > .07, 255, 10).astype(np.uint8)
    gray[12::21, :] = 0
    gray[:, 17::29] = 0
    x, y = rng.uniform(0, 160, (2, 400))
    rows, cols = round(cap)+2, round(.7*cap)
    expected = [ocr._small_print_independent_peak(gray, i, j, cap, rows, cols) for i, j in zip(x, y)]
    assert np.array_equal(ocr._small_print_peak_mask(gray, x, y, cap, rows, cols), expected)


@pytest.mark.parametrize("opacity", [.45, .55])
def test_low_contrast_cad_run_does_not_lose_thin_digits(opacity):
    from PIL import Image

    if ocr._cad_font() is None:
        pytest.skip("Needs an outline font")
    gray = np.full((80, 96), 255, np.uint8)
    for i, ch in enumerate("K2468"):
        glyph = ocr._cad_outline(ch).resize((4, 8), Image.Resampling.LANCZOS)
        gray[32:40, 20+i*5:24+i*5] = 255 - (np.asarray(glyph)*opacity).astype(np.uint8)
    readings = ocr._small_print_runs(gray, gray < 220, 0, 8.4, "0123456789KL")
    assert [text.content for _, text in readings] == ["K2468"]


def test_frame_corner_partial_stems_preserve_detached_digits():
    ink = np.zeros((64, 64), bool)
    ink[26, :31] = True
    ink[:31, 26] = True
    candidate = ((20, 20, 40, 40), TextPrimitive(20, 37, "711", 14))
    assert ocr._through_grid_noise(candidate, ink)
    ink[23:34, 35] = True
    assert not ocr._through_grid_noise(candidate, ink)


def test_cross_direction_recovery_uses_smaller_supported_cap(monkeypatch):
    from types import SimpleNamespace

    gray = np.full((70, 75), 255, np.uint8)
    art = SimpleNamespace(gray=gray, text_mask=None, ink_mask=gray < 210)
    directions = {0: (7.4, "0123456789")}
    monkeypatch.setattr(ocr, "_dense_directions", lambda _: directions)
    assert not ocr._cross_direction_runs(art, [])
    directions[-90] = (8.4, "0123456789A")

    def runs(view, ink, angle, cap, alphabet):
        assert angle == -90 and cap == 7.4 and "A" in alphabet
        return [((15, 15, 22, 40), TextPrimitive(21, 39, word, 10, -90))
                for word in ("A351", "111", "1 11")]

    monkeypatch.setattr(ocr, "_small_print_runs", runs)
    assert [t.content for _, t in ocr._cross_direction_runs(art, [])] == ["A351"]
