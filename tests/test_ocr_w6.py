"""Round-2 CAD OCR regressions for WinRT normalization and stroke noise."""

from __future__ import annotations

import numpy as np

from png2svg.contracts import TextPrimitive
from png2svg.ocr_engine import (
    _Word,
    _make_candidate,
    _normalize_final_punctuation,
    _normalize_token,
    _normalize_winrt_word,
)


def test_winrt_uses_context_aware_cad_normalization_without_word_corruption():
    assert _normalize_winrt_word("360O") == "3600"
    assert _normalize_winrt_word("I200") == "1200"
    assert _normalize_winrt_word("36S0") == "3650"
    assert _normalize_winrt_word("1B00") == "1800"
    assert _normalize_winrt_word("6b2S") == "6B25"
    assert _normalize_winrt_word("4Ø2O") == "4Φ20"
    assert _normalize_winrt_word("6φ25") == "6Φ25"

    for word in ("OFFICE", "WC", "ISO", "KL", "KZ", "卧室", "A", "B", "C"):
        assert _normalize_winrt_word(word) == word

    assert _normalize_token(list("1:100"), [1.0] * 5, 0.0) == "1:100"
    assert _normalize_token(list("±O.000"), [1.0] * 6, 0.0) == "±0.000"


def _candidate(token: str):
    ink = np.zeros((80, 180), dtype=bool)
    word = _Word(token, 10, 20, 10 + max(8, 10 * len(token)), 40)
    return _make_candidate([word], 0.0, ink)


def test_standalone_stroke_punctuation_is_rejected_but_valid_runs_survive():
    for punctuation in (":", ";", ".", ","):
        assert _candidate(punctuation) is None

    assert _candidate("1:100")[1].content == "1:100"
    assert _candidate("±0.500")[1].content == "±0.500"
    assert _candidate("A-1")[1].content == "A-1"
    assert _candidate("KL36(10)")[1].content == "KL36(10)"


def test_split_winrt_words_keep_ratio_punctuation_inside_one_candidate():
    ink = np.zeros((80, 180), dtype=bool)
    words = [
        _Word("1", 10, 20, 20, 40),
        _Word(":", 20, 20, 30, 40),
        _Word("100", 30, 20, 60, 40),
    ]
    candidate = _make_candidate(words, 0.0, ink)
    assert candidate is not None
    assert candidate[1].content == "1:100"


def _final_text(content: str, rotate_deg: float = 0.0) -> TextPrimitive:
    placements = tuple((char, float(i), 20.0, 10.0, rotate_deg) for i, char in enumerate(content))
    return TextPrimitive(10.0, 20.0, content, 10.0, rotate_deg, glyph_placements=placements)


def test_final_punctuation_cleanup_strips_commas_and_keeps_placements_synced():
    cleaned = _normalize_final_punctuation([_final_text("12,34"), _final_text("A,B")])

    assert [text.content for text in cleaned] == ["1234", "AB"]
    assert [tuple(placement[0] for placement in text.glyph_placements) for text in cleaned] == [
        tuple(text.content) for text in cleaned
    ]


def test_final_punctuation_cleanup_preserves_only_digit_ratios():
    cleaned = _normalize_final_punctuation(
        [_final_text("1:100"), _final_text("A:"), _final_text(":")]
    )

    assert [text.content for text in cleaned] == ["1:100", "A"]
    assert tuple(placement[0] for placement in cleaned[0].glyph_placements) == tuple("1:100")


def test_final_punctuation_cleanup_repairs_leading_decimal_points_horizontally():
    cleaned = _normalize_final_punctuation(
        [_final_text("3.14"), _final_text(".50"), _final_text("0.5")]
    )

    assert [text.content for text in cleaned] == ["3.14", "-50", "0.5"]
    assert tuple(placement[0] for placement in cleaned[1].glyph_placements) == tuple("-50")
