"""Regression tests for calibrated CAD OCR. No installed OCR language required."""

from __future__ import annotations

import json
import math
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from lxml import etree
from PIL import Image, ImageDraw

from png2svg import ocr_engine as ocr
from png2svg.contracts import (
    ConnectedGlyph,
    DrawingContext,
    PreprocessArtifacts,
    ReconstructionResult,
    TextPrimitive,
)
from png2svg.svg_writer import write_canonical_svg
from png2svg.validator import validate_svg


def _artifacts(gray):
    ink = gray < 160
    return PreprocessArtifacts(
        gray.shape[1], gray.shape[0], np.repeat(gray[..., None], 3, axis=2),
        gray, ink, np.zeros_like(ink), ink.copy(), [],
    )


def test_flat_placements_are_clean_and_tianchi_valid():
    run = TextPrimitive(
        88, 99, "KL36(10)", 18,
        glyph_placements=(
            ("K\x00L", 10, 20, 13, 0.5),
            ("36", 22, 20, 13, -90),
            ("(10)\uffff", 34, 20, 13, 15),
            ("\x01 \t", 0, 0, 2, 0),
            ("bad", float("nan"), 10, 10, 0),
            ("bad", 10, float("inf"), 10, 0),
            ("bad", 10, 10, float("inf"), 0),
            ("bad", 10, 10, 10, float("nan")),
        ),
    )
    legacy = TextPrimitive(80, 90, "A&B", 12, 12, 95, 82)
    drawing = ReconstructionResult(DrawingContext("drawing", 200, 150), [], [], [], [run, legacy])
    xml = write_canonical_svg(drawing)
    validation = validate_svg(xml, 200, 150)
    assert validation.valid and not validation.zero_score_fatal, validation.errors
    root = etree.fromstring(xml.encode())
    assert [el.text for el in root] == ["KL", "36", "(10)", "A&B"]
    assert all(el.tag == "{http://www.w3.org/2000/svg}text" for el in root)
    assert root[0].get("x") == "10.00" and root[0].get("font-size") == "13.00"
    assert [el.get("transform") for el in root] == [
        None, "rotate(-90.00 22.00 20.00)", "rotate(15.00 34.00 20.00)",
        "rotate(12.00 95.00 82.00)",
    ]
    assert run.content == "KL36(10)"


def test_template_negative_space_keeps_dot_gap_and_rejects_cad_bars():
    # These are the same coverage values on both sides of the dot gap.
    bar = np.tile(np.array([219, 0], dtype=np.uint8), (10, 1))
    dotted = bar.copy()
    dotted[2] = 255
    for actual, template in ((bar, dotted), (bar.T, dotted.T)):
        assert ocr.violates_template_negative_space(actual, template)
        assert not ocr.violates_template_negative_space(template, template)
    assert ocr.violates_template_negative_space(bar, bar)
    canvas = np.full((96, 100), 255, np.uint8)
    canvas[4:84, 10:12] = np.tile(bar, (8, 1))
    canvas[87:89, 8:88] = np.tile(bar.T, (1, 8))
    assert not ocr._native_runs(canvas)


@pytest.mark.parametrize("ch", ["l", "1", "i"])
@pytest.mark.parametrize("horizontal", [False, True])
def test_native_stem_ends_at_junction_only_if_ink_stops(monkeypatch, ch, horizontal):
    # Fixed hinted coverage makes this independent of the installed fonts.
    glyph = np.tile(np.array([145, 0], np.uint8), (10, 1))
    if ch == "i":
        glyph[2] = 255
    if ch == "1":
        glyph = np.pad(glyph, ((0, 0), (1, 0)), constant_values=255)
        glyph[1:3, 0] = 125
    y, x = np.where(glyph < 255)
    template = ("test", 14, ch, 5, y-10, x, glyph[y, x], np.pad(glyph, 1, constant_values=255))
    monkeypatch.setattr(ocr, "_native_templates", lambda: [template])

    canvas = np.full((112, 128), 255, np.uint8)
    for left, side in [(20, -1), (60, 1), (100, 0)]:
        cols = slice(left, left+glyph.shape[1])
        canvas[50:60, cols] = glyph
        if side:
            rows = slice(5, 50) if side < 0 else slice(60, 105)
            canvas[rows, cols] = glyph[-1]
        # At a junction the very first margin row has ink on both sides.
        canvas[49 if side < 0 else 60, left-3:left+6] = 0
    if horizontal:
        canvas = np.rot90(canvas)
    (_, text), = ocr._native_runs(canvas)
    assert text.content == ch
    assert (text.x, text.y) == ((60, 28) if horizontal else (100, 60))


def test_tight_component_checks_unsplit_source_for_a_digit_tail(monkeypatch):
    mask = np.zeros((12, 4), bool)
    mask[:, 2:] = True
    mask[1:3, :2] = True
    gray = np.full((100, 60), 255, np.uint8)
    gray[10:22, 30:34][mask] = 0
    item = ocr._GlyphItem(30, 10, 34, 22, mask, int(mask.sum()))
    item.matches[0] = ("1", 0.95, [("1", 0.95)])
    assert [t.content for _, t in ocr._template_runs([item], _artifacts(gray))] == ["1"]
    word = ocr._Word("1", 30, 10, 34, 22)
    assert ocr._make_candidate([word], 0, gray < 160) is not None
    gray[22:95, 32:34] = 0
    assert not ocr._template_runs([item], _artifacts(gray))
    assert ocr._make_candidate([word], 0, gray < 160) is None

    # A discarded tip must not move the anchor or baseline of its neighbor.
    neighbor = ocr._GlyphItem(36, 12, 44, 22, np.ones((10, 8), bool), 80)
    neighbor.matches[0] = ("A", 0.95, [("A", 0.95)])
    gray[12:22, 36:44] = 0
    monkeypatch.setattr(ocr, "_cluster_runs", lambda items, bank: [(list(range(len(items))), 0)])
    expected = ocr._template_runs([neighbor], _artifacts(gray))
    assert expected and ocr._template_runs([item, neighbor], _artifacts(gray)) == expected


def test_ascii_cjk_and_nonempty_template_fallback_are_all_retained(monkeypatch):
    gray = np.full((240, 520), 255, np.uint8)
    gray[120:136, 80:90] = 0
    artifacts = _artifacts(gray)
    artifacts.glyph_components.append(
        ConnectedGlyph((80, 120, 90, 136), np.ones((16, 10), bool), (85, 128), 160)
    )
    labels = ["KL36(10)", "300x700", "C8@100/200(2)", "J-1", "6B25", "±0.000", "卧室"]
    detections = []
    for i, label in enumerate(labels):
        x = i * 70 + 5
        detections.append(ocr._make_candidate([ocr._Word(label, x, 20, x+len(label)*5, 30)],
                                               0, artifacts.ink_mask))
    assert all(detections)
    monkeypatch.setattr(ocr, "_winrt_runs", lambda a: detections)
    monkeypatch.setattr(ocr, "_native_runs", lambda gray: [])

    def template(items, source):
        assert source is artifacts and len(items) == 1 and items[0].x0 == 80
        return [((80, 120, 90, 136), TextPrimitive(80, 136, "A", 16))]

    monkeypatch.setattr(ocr, "_template_runs", template)
    texts = ocr.recognize_texts(artifacts)
    assert sorted(t.content for t in texts) == sorted([*labels, "A"])
    for text in texts:
        if text.content in labels:
            assert "".join(p[0] for p in text.glyph_placements) == text.content


@pytest.mark.parametrize("label", ["M-1", "C-2", "J-3", "2-U"])
@pytest.mark.parametrize("split", [True, False])
def test_hyphen_requires_a_short_ink_bridge(label, split):
    ink = np.zeros((64, 100), bool)
    words = ([ocr._Word(label[0], 20, 20, 28, 36), ocr._Word(label[-1], 36, 20, 44, 36)]
             if split else [ocr._Word(label.replace("-", ""), 20, 20, 44, 36)])
    assert "-" not in ocr._make_candidate(words, 0, ink)[1].content
    ink[28, :] = True
    assert "-" not in ocr._make_candidate(words, 0, ink)[1].content
    ink[28, :] = False
    ink[28, 29:35] = True
    token = ocr._make_candidate(words, 0, ink)[1]
    assert token.content == label
    assert "".join(p[0] for p in token.glyph_placements) == label


def test_mixed_word_fits_its_measured_width_without_accumulated_drift():
    label = "梁KL36(10)300x700"
    weights = np.array([1] + [0.55] * (len(label) - 1))
    ink = np.zeros((90, 300), bool)
    word = ocr._Word(label, 40, 30, 40 + weights.sum()*16, 50)
    token = ocr._make_candidate([word], 0, ink)[1]
    assert token.content == label
    centers = [x + w * size / 2 for w, (_, x, _, size, _) in zip(weights, token.glyph_placements)]
    assert centers == pytest.approx(40 + (weights.cumsum() - weights/2) * 16)
    # A nearby valley adjusts a cut without propagating the offset to later glyphs.
    ink[30:50, 40:150] = True
    ink[30:50, 54] = False
    moved = ocr._make_candidate([word], 0, ink)[1]
    assert moved.glyph_placements[0][1] < token.glyph_placements[0][1]
    assert moved.glyph_placements[-1] == token.glyph_placements[-1]


@pytest.mark.parametrize("angle", [0, -90, 90, 15, -34])
def test_mosaic_round_trip_including_residual_angle(angle):
    # Independently construct a deskewed OCR word away from the page center.
    page = np.full((400, 720), 255, np.uint8)
    ink = np.zeros((800, 800), bool)
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    u, v = 230*c + 317*s, 317*c - 230*s
    strip = ocr._Strip(angle, u-30, v-10, 60, 20, 2.5, 1)
    slot = ocr._Slot(strip, 28, 40, 150, 50)
    delta = math.radians(1.5)
    dx, dy = 103 - 360, 65 - 200
    x = 360 + math.cos(delta)*dx + math.sin(delta)*dy
    y = 200 - math.sin(delta)*dx + math.cos(delta)*dy
    result = {"TextAngle": 1.5, "words": [[0, "KL36", x-35, y-16, 70, 32],
                                         [0, "999", 400, 280, 40, 18]]}
    (box, text), = ocr._backproject_words(page, [slot], result, ink)
    assert (box[0]+box[2])/2 == pytest.approx(230, abs=0.01)
    assert (box[1]+box[3])/2 == pytest.approx(317, abs=0.01)
    assert text.content == "KL36"
    assert text.rotate_deg == pytest.approx(angle+1.5)
    centers = []
    for _, x, y, size, rotation in text.glyph_placements:
        theta = math.radians(rotation)
        centers.append((x + size*(0.275*math.cos(theta) + 0.35*math.sin(theta)),
                        y + size*(0.275*math.sin(theta) - 0.35*math.cos(theta))))
    assert np.mean(centers, axis=0) == pytest.approx([230, 317], abs=0.01)


@pytest.mark.parametrize("angle", [0, -90, 90, 15])
@pytest.mark.parametrize("reverse", [False, True])
def test_same_label_across_mosaics_uses_source_orientation_once(monkeypatch, angle, reverse):
    # Four pages with identical OCR responses. Only one baseline covers the ink.
    y, x = np.indices((240, 320)) + 0.5
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    # Put ideal cuts on pixel edges in the reading frame. Subpixel valley
    # adjustments are tested separately from SVG serialization.
    u0, v0 = round(160*c + 120*s), round(120*c - 160*s)
    cx, cy = u0*c - v0*s, u0*s + v0*c
    u, v = c*(x-cx) + s*(y-cy), c*(y-cy) - s*(x-cx)
    ink = (abs(u) < 40) & (abs(v) < 4) & (abs((u+40) % 10 - 5) < 3)
    artifacts = _artifacts(np.where(ink, 0, 255).astype(np.uint8))
    page = np.full((64, 200), 255, np.uint8)
    layouts = []
    for view in (90, 15, -90, 0):
        uc, vc = ocr._rotate(cx, cy, -view)
        # Opposite views have identical support. Exercise both a measured
        # baseline advantage and the conventional bottom-to-top tie break.
        error = 0.4 if angle == 90 and view == -90 else 0
        strip = ocr._Strip(view, uc-42, vc-7, 84, 14, 2, 1, error)
        layouts.append([ocr._Slot(strip, 8, 8, 168, 28)])
    if reverse:
        layouts.reverse()
    result = {"TextAngle": 0, "words": [[0, "300x", 12, 12, 80, 20], [0, "7000", 92, 12, 80, 20]]}
    monkeypatch.setattr(ocr, "os", SimpleNamespace(name="nt", environ={}))
    monkeypatch.setattr(ocr, "_native_runs", lambda gray: [])
    monkeypatch.setattr(ocr, "_pack_mosaics", lambda clean, strips: ([page]*4, layouts))
    monkeypatch.setattr(ocr, "_run_winrt_batch", lambda pages: [result]*len(pages))

    text, = ocr.recognize_texts(artifacts, extra_angles_deg=(15,))
    assert text.rotate_deg == pytest.approx(angle)
    assert text.content == "300x7000"
    assert text.confidence == pytest.approx(0.84)
    drawing = ReconstructionResult(DrawingContext("drawing", 320, 240), [], [], [], [text])
    xml = write_canonical_svg(drawing)
    assert validate_svg(xml, 320, 240).valid
    nodes = etree.fromstring(xml.encode())
    assert "".join(node.text for node in nodes) == text.content == "300x7000"
    assert len(nodes) == len(text.glyph_placements) == 8
    for i, node in enumerate(nodes):
        assert node.tag == "{http://www.w3.org/2000/svg}text"
        px, py, size = (float(node.get(k)) for k in ("x", "y", "font-size"))
        expected = f"rotate({angle:.2f} {px:.2f} {py:.2f})" if angle else None
        assert node.get("transform") == expected
        # Reconstruct every center from serialized glyph origins, including the last.
        center = px+size*(0.275*c+0.35*s), py+size*(0.275*s-0.35*c)
        assert center == pytest.approx((cx+(10*i-35)*c, cy+(10*i-35)*s), abs=0.01)


def test_identical_source_rectangle_prefers_plausible_character_pitch(monkeypatch):
    gray = np.full((120, 160), 255, np.uint8)
    gray[30:38, 70:80] = gray[40:48, 70:80] = 0
    artifacts = _artifacts(gray)
    views = [
        ocr._make_candidate([ocr._Word("42", 70, 30, 80, 48)], 0, artifacts.ink_mask),
        ocr._make_candidate([ocr._Word("42", -48, 70, -30, 80)], -90, artifacts.ink_mask),
    ]
    monkeypatch.setattr(ocr, "_winrt_runs", lambda a: views)
    monkeypatch.setattr(ocr, "_native_runs", lambda gray: [])
    text, = ocr.recognize_texts(artifacts)
    assert (text.content, text.rotate_deg) == ("42", -90)


def test_separate_oblique_labels_survive_overlapping_axis_aligned_boxes(monkeypatch):
    artifacts = _artifacts(np.full((240, 320), 255, np.uint8))
    views = [
        ocr._make_candidate([ocr._Word("300x7000", 120, v, 200, v+10)], 30, artifacts.ink_mask)
        for v in (20, 34)
    ]
    monkeypatch.setattr(ocr, "_winrt_runs", lambda a: views)
    monkeypatch.setattr(ocr, "_native_runs", lambda gray: [])
    texts = ocr.recognize_texts(artifacts)
    assert [t.content for t in texts] == ["300x7000", "300x7000"]
    coverage = ocr._Coverage()
    coverage.add(views[0])
    assert coverage.contains(*ocr._rotate(160, 25, 30))
    assert not coverage.contains(*ocr._rotate(160, 39, 30))


def test_extra_angles_reach_one_batch_and_leave_source_intact(monkeypatch):
    gray = np.full((160, 400), 255, np.uint8)
    for i in range(6):
        x, y = 55 + i*10, 60 + round(i*10*math.tan(math.radians(15)))
        gray[y-4:y+4, x-2:x+2] = 0
    gray[135, :] = 0
    artifacts = _artifacts(gray.copy())
    artifacts.text_mask[135, :] = False
    monkeypatch.setattr(ocr, "os", SimpleNamespace(name="nt", environ={}))
    monkeypatch.setattr(ocr, "_native_runs", lambda gray: [])
    original = ocr._pack_mosaics
    calls = []
    layouts = []

    def pack(clean, strips):
        assert (clean[135] == 255).all()
        pages, packed = original(clean, strips)
        layouts.extend(packed)
        return pages, packed

    def batch(pages):
        calls.append(len(pages))
        assert 1 <= len(pages) <= 4
        results = []
        for page, slots in zip(pages, layouts):
            assert max(page.shape) <= 2048 and page.dtype == np.uint8 and page.ndim == 2
            words = []
            for slot in slots:
                if slot.strip.angle == 15:
                    assert 2.5 <= slot.strip.scale <= 3.2
                    words.append([0, "300x700", slot.left+5, slot.top+5, slot.width-10, slot.height-10])
            results.append({"TextAngle": 0, "words": words})
        return results

    monkeypatch.setattr(ocr, "_pack_mosaics", pack)
    monkeypatch.setattr(ocr, "_run_winrt_batch", batch)
    text, = ocr.recognize_texts(artifacts, extra_angles_deg=(15.0,))
    assert text.content == "300x700" and text.rotate_deg == pytest.approx(15)
    assert len(calls) == 1
    np.testing.assert_array_equal(artifacts.gray, gray)


@pytest.mark.parametrize("count", [2, 16])
def test_gray8_stdin_protocol_one_process(monkeypatch, count):
    pages = [np.arange(42, dtype=np.uint8).reshape(6, 7), np.full((35, 42), 255, np.uint8)] * (count // 2)
    calls = []

    def run(cmd, *, input, **kwargs):
        calls.append(cmd)
        assert "-BatchStdin" in cmd and "-HPath" not in cmd
        assert struct.unpack_from("<I", input) == (count,)
        offset = 4
        for page in pages:
            assert struct.unpack_from("<III", input, offset) == (*page.shape[::-1], page.size)
            offset += 12
            assert input[offset:offset+page.size] == page.tobytes()
            offset += page.size
        assert offset == len(input)
        data = "\n".join(json.dumps({"i": i, "TextAngle": None, "words": []}) for i in range(count))
        return subprocess.CompletedProcess(cmd, 0, data.encode(), b"")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    assert len(ocr._run_winrt_batch(pages)) == count
    with pytest.raises(ValueError, match="frame count"):
        ocr._run_winrt_batch([pages[0]] * 17)
    assert len(calls) == 1


def test_dense_shelves_expand_on_demand(monkeypatch):
    monkeypatch.setattr(ocr, "_PAGE_SIDE", 128)
    gray = np.full((128, 128), 255, np.uint8)
    strips = [ocr._Strip(0, 0, 0, 100, 100, 1, 1) for _ in range(18)]
    for count in (1, 6, 18):
        pages, layouts = ocr._pack_mosaics(gray, strips[:count])
        assert len(pages) == len(layouts) == min(count, 16)
        assert all(len(slots) == 1 for slots in layouts)


@pytest.mark.parametrize("transpose", [False, True])
def test_recover_contrast_and_bridge_only_supported_crossings(transpose):
    gray = np.full((60, 80), 255, np.uint8)
    gray[15:27, 20:22] = 102
    gray[20, :] = 0
    gray[21, :] = 100
    gray[21, 20:22] = 40
    if transpose:
        gray = gray.T
    before = gray.copy()
    clean = ocr._suppress_long_lines(gray)
    restored = ocr._restore_crossings(gray, clean)
    np.testing.assert_array_equal(gray, before)
    view = restored.T if transpose else restored
    assert (view[20:22, 20:22] == 102).all()
    assert (view[20:22, 28:56] == 255).all()


@pytest.mark.parametrize("vertical", [False, True])
def test_dense_bands_keep_neighboring_rows_out_of_the_margin(vertical):
    gray = np.full((80, 100), 255, np.uint8)
    for top in (20, 29):
        for x in range(20, 44, 5):
            gray[top:top+8, x:x+2] = 100
            gray[top, x:x+3] = 100
    if vertical:
        gray = np.rot90(gray)
    angle = -90 if vertical else 0
    strips = [s for s in ocr._band_strips(gray) if s.angle == angle and s.stretch > 1.5]
    assert len(strips) == 2
    (page,), (layout,) = ocr._pack_mosaics(gray, strips)
    for slot in layout:
        assert 2.5 <= slot.strip.scale <= 3.2
        crop = page[slot.top:slot.top+slot.height, slot.left:slot.left+slot.width]
        assert crop.min() < 130 and (crop[:5] == 255).all() and (crop[-5:] == 255).all()
        x, y = slot.to_source(slot.left+slot.width/2, slot.top+slot.height/2)
        assert (gray.shape[0]-y if vertical else x) == pytest.approx(31.5)


def test_weak_graphic_views_do_not_suppress_real_rotated_dimensions():
    gray = np.full((400, 400), 255, np.uint8)
    def reading(label, u, v, angle=0):
        return ocr._make_candidate([ocr._Word(label, u, v, u+len(label)*6, v+10)],
                                   angle, gray < 160)

    labels = [reading("2400", 10, top) for top in (10, 30, 50, 70)]
    rotated = reading("3150", -100, 40, -90)
    junk = reading("丿", 60, -100, 90)
    assert ocr._supported_readings([*labels, rotated, junk], gray) == [*labels, rotated]
    assert not ocr._reliable_template(((0, 0, 10, 10), TextPrimitive(0, 0, ".b./g", 12, confidence=0.7)))


def test_band_recovery_requires_two_distinct_whole_readings_and_matching_ink():
    gray = np.full((120, 100), 255, np.uint8)
    strips, labels = [], []
    for y in (10, 30, 50, 70):
        gray[y:y+8, 10:30:4] = 60
        gray[y+1, 10:30] = 80
        strips.append(ocr._Strip(0, 8, y-2, 24, 12, 3, 5, stretch=1.8, margin=2))
        labels.append(ocr._make_candidate([ocr._Word("K245", 10, y, 30, y+8)], 0, gray < 160))
    gray[70:78, 10:30] = 255
    gray[72:75, 10:30] = 0
    assert not ocr._match_repeated_bands(gray, strips, [labels[0]]*2, gray < 160)
    recovered, = ocr._match_repeated_bands(gray, strips, labels[:2], gray < 160)
    assert recovered[0] == (10, 50, 30, 58) and recovered[1].content == "K245"


@pytest.mark.parametrize("angle", [0, -90, 90])
def test_small_print_matches_subpixel_digits_in_source_frame(angle):
    if ocr._cad_font() is None:
        pytest.skip("Requires an outline font")
    canvas = Image.new("L", (96, 80))
    for i, ch in enumerate("24685"):
        glyph = ocr._cad_outline(ch).resize((4, 8), Image.Resampling.LANCZOS)
        canvas.paste(glyph, (20 + 5*i, 32))
    gray = np.rot90(255 - np.asarray(canvas), -angle//90)
    before = gray.copy()
    (box, text), = ocr._small_print_runs(gray, gray < 160, angle, 8.4, "0123456789KL")
    assert text.content == "24685"
    assert "".join(p[0] for p in text.glyph_placements) == text.content
    assert all(p[-1] == angle for p in text.glyph_placements)
    l, t, r, b = box
    expected = {0: (32, 36), -90: (36, 64), 90: (44, 32)}
    assert ((l+r)/2, (t+b)/2) == pytest.approx(expected[angle], abs=0.6)
    np.testing.assert_array_equal(gray, before)


def test_dense_direction_requires_distinct_small_labels_on_one_axis():
    ink = np.zeros((650, 220), bool)
    def label(i, height):
        return ocr._make_candidate([ocr._Word("R52", -120, i*16, -106, i*16+height)], -90, ink)

    assert not ocr._dense_directions([label(0, 8)]*50)
    assert not ocr._dense_directions([label(i, 14) for i in range(30)])
    directions = ocr._dense_directions([label(i, 8) for i in range(30)])
    assert set(directions) == {-90}
    cap, alphabet = directions[-90]
    assert 7 <= cap < 8 and "R" in alphabet


def test_small_print_rejects_isolated_digits_and_hatching():
    if ocr._cad_font() is None:
        pytest.skip("Requires an outline font")
    canvas = Image.new("L", (180, 90))
    canvas.paste(ocr._cad_outline("5").resize((4, 8)), (25, 22))
    gray = 255 - np.asarray(canvas)
    gray[40:60, 40:140:5] = 0
    assert not ocr._small_print_runs(gray, gray < 160, 0, 8.4, "0123456789KL")


def test_axis_label_clipped_by_ring_and_rejection_of_square_frame():
    if ocr._cad_font() is None:
        pytest.skip("Requires an outline font")
    canvas = Image.new("L", (128, 100))
    canvas.paste(ocr._cad_outline("2").resize((8, 17)), (62, 42))
    canvas.paste(ocr._cad_outline("6").resize((8, 17)), (72, 42))
    square = canvas.copy()
    for page, shape in ((canvas, "ellipse"), (square, "rectangle")):
        draw = ImageDraw.Draw(page)
        getattr(draw, shape)((38, 25, 82, 69), outline=255, width=2)
    gray = 255 - np.asarray(canvas)
    before = gray.copy()
    (box, text), = ocr._ring_runs(gray, gray < 160)
    assert text.content == "26" and text.rotate_deg == 0
    assert box == pytest.approx((62, 42, 80, 59), abs=1)
    np.testing.assert_array_equal(gray, before)
    square_gray = 255 - np.asarray(square)
    assert not ocr._ring_runs(square_gray, square_gray < 160)
