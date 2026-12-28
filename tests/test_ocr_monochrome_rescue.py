"""Regression tests for monochrome OCR rescue and beam-grid filtering."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from png2svg import ocr_engine as ocr
from png2svg.contracts import PreprocessArtifacts, TextPrimitive
from png2svg.ocr_engine import (
    _enhance_light_text,
    _small_print_peaks,
    _small_print_runs,
)


def test_dense_parallel_grid_does_not_create_small_print_runs():
    gray = np.full((180, 240), 255, dtype=np.uint8)
    gray[20::12, :] = 0
    gray[:, 30::14] = 0
    ink = gray < 160

    peaks = _small_print_peaks(gray, 8.0, "0123456789KL")
    runs = _small_print_runs(gray, ink, 0, 8.0, "0123456789KL")

    assert len(peaks[0]) <= 2
    assert len(runs) <= 2


@pytest.mark.parametrize("beam_y", [28, 42])
def test_small_print_survives_two_pixel_gap_to_beam(beam_y):
    if ocr._cad_font() is None:
        pytest.skip("Requires an outline font")
    gray = np.full((80, 96), 255, dtype=np.uint8)
    for i, ch in enumerate("K2468"):
        glyph = ocr._cad_outline(ch).resize((4, 8), Image.Resampling.LANCZOS)
        x = 20 + 5 * i
        gray[32:40, x:x + 4] = 255 - np.asarray(glyph)
    gray[beam_y:beam_y + 2, :] = 0

    runs = _small_print_runs(gray, gray < 160, 0, 8.4, "0123456789KL")

    assert [text.content for _, text in runs] == ["K2468"]


@pytest.mark.parametrize("transpose", [False, True])
def test_small_print_interference_requires_center_line_and_oversized_component(transpose):
    gray = np.full((25, 25), 255, dtype=np.uint8)
    view = gray.T if transpose else gray

    def interferes():
        return ocr._small_print_line_interference(view, 12, 12, 10, 6, 8.0)

    gray[13, :] = 0
    gray[9:16, 12] = 0
    assert not interferes()  # Only the width exceeds the glyph bounds.
    gray[:, 16] = 0
    assert interferes()  # A connected branch now exceeds the height too.
    gray[13, 10] = 255
    assert not interferes()  # High coverage but no contiguous center line.


def test_small_print_interference_ignores_offset_crossing():
    gray = np.full((25, 25), 255, dtype=np.uint8)
    gray[14, :] = 0
    gray[:, 14] = 0
    assert not ocr._small_print_line_interference(gray, 12, 12, 10, 6, 8.0)
    assert ocr._small_print_line_interference(gray, 14, 14, 10, 6, 8.0)


def test_light_gray_strokes_are_blackened_without_touching_white_or_black():
    gray = np.full((48, 96), 255, dtype=np.uint8)
    gray[14:28, 18:26] = 170
    gray[14:28, 48:56] = 0

    enhanced = _enhance_light_text(gray)

    assert int(enhanced[20, 20]) < 80
    assert int(enhanced[20, 50]) == 0
    assert int(enhanced[0, 0]) == 255
    assert np.all(enhanced[gray == 255] == 255)


@pytest.fixture
def faint_drawing(monkeypatch):
    monkeypatch.setattr(ocr, "os", SimpleNamespace(name="nt", environ={}))
    gray = np.full((50, 100), 255, dtype=np.uint8)
    gray[12:24, 20:23] = 170
    ink = gray < 255
    return PreprocessArtifacts(
        gray.shape[1], gray.shape[0], None, gray, ink, np.zeros_like(ink), ink.copy(), [],
    )


def test_winrt_skips_retry_after_three_readings(monkeypatch, faint_drawing):
    assert ocr._light_text_mask(faint_drawing.gray).sum() > 24
    primary = [
        ((x, 12, x + 10, 24), TextPrimitive(x, 24, str(x), 12))
        for x in (20, 40, 60)
    ]
    winrt_pass = Mock(return_value=primary)
    monkeypatch.setattr(ocr, "_winrt_pass", winrt_pass)

    assert ocr._winrt_runs(faint_drawing) == primary
    winrt_pass.assert_called_once()


def test_winrt_skips_retry_at_dark_ink_limit(monkeypatch, faint_drawing):
    faint_drawing.gray[0, :10] = 0  # Exactly 0.2% dark ink.
    winrt_pass = Mock(return_value=[])
    monkeypatch.setattr(ocr, "_winrt_pass", winrt_pass)

    assert ocr._winrt_runs(faint_drawing) == []
    winrt_pass.assert_called_once()


def test_winrt_retries_faint_strokes_and_merges_readings(monkeypatch, faint_drawing):
    reading = ((20, 12, 23, 24), TextPrimitive(20, 24, "1", 12))
    winrt_pass = Mock(side_effect=[[], [reading, reading]])
    monkeypatch.setattr(ocr, "_winrt_pass", winrt_pass)

    assert ocr._winrt_runs(faint_drawing) == [reading]
    assert winrt_pass.call_count == 2
    first, second = winrt_pass.call_args_list
    assert first.args[1][12, 20] == 170
    assert second.args[1][12, 20] < 80
