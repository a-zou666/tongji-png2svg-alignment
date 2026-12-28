"""Column ownership on synthetic beam grids, marked sections and footing plans."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    CirclePrimitive as Circle,
    LinePrimitive as Line,
    PreprocessArtifacts,
    TextPrimitive as Text,
)
from png2svg.semantics_structural import detect_structural_and_openings


def _box(cx, cy, width, height):
    left, right = cx - width / 2, cx + width / 2
    top, bottom = cy - height / 2, cy + height / 2
    return [
        Line(left, top, right, top), Line(right, top, right, bottom),
        Line(right, bottom, left, bottom), Line(left, bottom, left, top),
    ]


def _ink(lines, size=(256, 256), *, rings=(), disks=()):
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill=255)
    mask = np.asarray(image) > 0
    y, x = np.ogrid[:image.height, :image.width]
    for c in rings:
        mask |= np.abs(np.hypot(x - c.cx, y - c.cy) - c.r) <= .5
    for c in disks:
        mask |= (x - c.cx)**2 + (y - c.cy)**2 <= c.r**2
    return mask


def _detect(lines=(), *, circles=(), texts=(), ink=None, frameset=None, **options):
    artifacts = None
    if ink is not None:
        height, width = ink.shape
        artifacts = PreprocessArtifacts(width, height, None, None, ink, None, None, [])
    return detect_structural_and_openings(
        list(lines), [], list(circles), list(texts), frameset, artifacts,
        analysis_mode="structural", **options,
    )


def _sources(result, kind):
    return {result.index_map[i] for i, label in result.line_labels.items() if label == kind}


def _assert_no_columns(result):
    assert not result.column_nodes
    assert not result.recovered_circles
    assert not result.circle_labels
    assert not {"concrete_column", "steel_column"}.intersection(result.line_labels.values())


def _crossed_bay(offsets):
    # Block the two grid axes from ownership while retaining their crossing as evidence.
    axes = [Line(120, 10, 120, 230, "grid"), Line(10, 120, 230, 120, "grid")]
    rails = [s for p in offsets for s in (Line(p, 10, p, 230), Line(10, p, 230, p))]
    return axes + rails


@pytest.mark.parametrize("with_ink", [False, True])
@pytest.mark.parametrize("column_range", [(6, 10), (40, 60)])
def test_empty_bay_between_four_paired_beams_keeps_all_rails(with_ink, column_range):
    # Even the larger section prior must yield to narrow through beams on every side.
    lines = _crossed_bay((72, 80, 160, 168))
    frames = SimpleNamespace(scale=SimpleNamespace(col_size_range=column_range))
    out = _detect(lines, frameset=frames, ink=_ink(lines) if with_ink else None,
                  blocked_line_indices={0, 1})
    _assert_no_columns(out)
    assert _sources(out, "concrete_beam") == set(range(2, 10))


def test_raster_continuations_distinguish_a_bay_from_a_terminating_section():
    through = _crossed_bay((80, 160))
    # Vectorization stopped at the corners. Only the image shows the extensions.
    lines = through[:2] + _box(120, 120, 80, 80)
    section = _detect(lines, ink=_ink(lines), blocked_line_indices={0, 1})
    assert section.column_nodes == [(120, 120, 40)]
    assert _sources(section, "concrete_column") == {2, 3, 4, 5}

    mask = _ink(through)
    _assert_no_columns(_detect(lines, ink=mask, blocked_line_indices={0, 1}))
    mask[84:157:3, 84:157] = True  # Dense section hatching visible only in the image.
    hatched = _detect(lines, ink=mask, blocked_line_indices={0, 1})
    assert hatched.column_nodes == [(120, 120, 40)]
    assert _sources(hatched, "concrete_column") == {2, 3, 4, 5}


@pytest.mark.parametrize("evidence", ["column-tag", "hatching"])
def test_section_evidence_reserves_only_the_middle_of_each_through_line(evidence):
    lines = _crossed_bay((80, 160))
    texts = []
    if evidence == "hatching":
        lines.append(Line(90, 110, 120, 140))
    empty = _detect(lines, ink=_ink(lines), blocked_line_indices={0, 1})
    _assert_no_columns(empty)
    if evidence == "hatching":
        lines.append(Line(110, 110, 140, 140))
    else:
        texts.append(Text(120, 120, "KZ-3", 10))
    out = _detect(lines, ink=_ink(lines), texts=texts, blocked_line_indices={0, 1})
    assert out.column_nodes == [(120, 120, 40)]
    for source in range(2, 6):
        pieces = [out.line_labels.get(i) for i, idx in enumerate(out.index_map) if idx == source]
        assert pieces == ["concrete_beam", "concrete_column", "concrete_beam"]


def test_column_number_cannot_override_a_visibly_hollow_long_span():
    lines = _box(100, 100, 60, 20)
    texts = [Text(100, 100, "KZ-1", 10)]
    mask = _ink(lines)
    hollow = _detect(lines, texts=texts, ink=mask)
    _assert_no_columns(hollow)
    assert _sources(hollow, "concrete_beam") == {0, 2}

    mask[90:111, 70:131] = True
    solid = _detect(lines, texts=texts, ink=mask)
    assert solid.column_nodes == [(100, 100, 30)]
    assert _sources(solid, "concrete_column") == {0, 1, 2, 3}


@pytest.mark.parametrize("number, kind", [
    ("ＫＺ − １２", "concrete_column"),
    ("YBZ4", "concrete_column"),
    ("GKZ-2", "steel_column"),
    ("XZGKZ1", "steel_column"),
])
def test_column_number_identifies_only_the_nearby_section(number, kind):
    lines = _box(100, 100, 24, 18) + _box(200, 100, 24, 18)
    out = _detect(lines, texts=[Text(115, 100, number, 10)])
    assert out.column_nodes == [(100, 100, 12)]
    assert out.line_labels == dict.fromkeys(range(4), kind)


@pytest.mark.parametrize("text", ["KZ", "GZ", "KZL1"])
def test_incomplete_number_or_beam_number_cannot_promote_an_isolated_box(text):
    out = _detect(_box(100, 100, 24, 18), texts=[Text(115, 100, text, 10)])
    _assert_no_columns(out)


def test_steel_column_ocr_correction_requires_confirming_glyphs():
    lines = _box(100, 100, 24, 18)
    mask = _ink(lines, (2600, 160))

    def read_word(glyphs):
        placements = tuple((c, 115 + 6*i, 100, 6, 10) for i, c in enumerate(glyphs))
        tag = Text(115, 100, "XZGK21", 10, glyph_placements=placements)
        return _detect(lines, texts=[tag], ink=mask)

    _assert_no_columns(read_word("XZGK21"))
    confirmed = read_word("XZGKZ1")
    assert confirmed.column_nodes == [(100, 100, 12)]
    assert _sources(confirmed, "steel_column") == {0, 1, 2, 3}


def test_split_steel_rim_requires_a_tag_and_four_visible_sides():
    axes = [Line(10, 80, 150, 80, "grid"), Line(80, 10, 80, 150, "grid")]
    lines = axes + [Line(70, 70, 80, 70), Line(90, 80, 90, 90)]
    rim = _box(80, 80, 20, 20)
    tag = Text(104, 80, "XZGKZ-2", 10)

    def detect_rim(sides, texts):
        return _detect(lines, ink=_ink(axes + sides, (2600, 160)), texts=texts,
                       blocked_line_indices={0, 1})

    _assert_no_columns(detect_rim(rim, []))
    _assert_no_columns(detect_rim(rim[:-1], [tag]))
    out = detect_rim(rim, [tag])
    assert out.column_nodes == [(80, 80, 10)]
    assert _sources(out, "steel_column") == {-1, 2, 3}
    assert out.index_map.count(-1) == 2


def test_tagged_steel_web_must_reach_both_flanges():
    flanges = [Line(80, 80, 104, 80), Line(80, 104, 104, 104)]
    texts = [Text(108, 92, "GZ-9", 10)]
    _assert_no_columns(_detect(flanges + [Line(92, 83, 92, 104)], texts=texts))
    joined = _detect(flanges + [Line(92, 80, 92, 104)], texts=texts)
    assert joined.column_nodes == [(92, 92, 12)]
    assert _sources(joined, "steel_column") == {0, 1, 2}


@pytest.mark.parametrize("start", [24, 26, 29], ids=["inside-rim", "on-rim", "trimmed"])
def test_one_sided_leaders_exclude_edge_rings_but_preserve_filled_row(start):
    circles = [Circle(16, y, 10) for y in (40, 120, 200)]
    lines = [Line(start, c.cy, 115, c.cy) for c in circles]
    _assert_no_columns(_detect(lines, circles=circles, ink=_ink(lines, rings=circles)))
    filled = _detect(lines, circles=circles, ink=_ink(lines, disks=circles))
    assert filled.circle_labels == dict.fromkeys(range(3), "concrete_column")
    assert filled.column_nodes == [(c.cx, c.cy, c.r) for c in circles]
    assert not filled.recovered_circles


@pytest.mark.parametrize("strokes", [
    [Line(40, 30, 40, 110)],
    [Line(40, 10, 40, 20), Line(40, 20, 40, 30)],
], ids=["leader", "split-diameter"])
def test_one_axis_bubble_cannot_supply_row_evidence_for_two_other_rings(strokes):
    circles = [Circle(x, 20, 10) for x in (40, 120, 200)]
    _assert_no_columns(_detect(strokes, circles=circles))
    distinct = _detect(circles=circles)
    assert distinct.circle_labels == dict.fromkeys(range(3), "concrete_column")


@pytest.mark.parametrize("last_x", [120, 122], ids=["duplicate", "jitter"])
def test_repeated_center_does_not_supply_a_third_column_in_a_row(last_x):
    circles = [Circle(x, 60, 10) for x in (60, 120, last_x)]
    _assert_no_columns(_detect(circles=circles))


def test_overlapping_peers_do_not_establish_grid_spacing_at_a_crossing():
    axes = [Line(15, 60, 95, 60), Line(60, 15, 60, 105)]
    # The smaller peers can establish spacing but are too small for the same-size row.
    def at_spacing(last_x):
        circles = [Circle(60, 60, 10), Circle(120, 60, 8.75), Circle(last_x, 60, 8.75)]
        return _detect(axes, ink=_ink(axes, (2600, 120), rings=circles), circles=circles)

    _assert_no_columns(at_spacing(122))
    distinct = at_spacing(180)
    assert distinct.circle_labels == {0: "concrete_column"}
    assert distinct.column_nodes == [(60, 60, 10)]


def test_single_radial_support_is_insufficient_for_an_isolated_filled_disk():
    circle = Circle(60, 60, 12)
    spans = [Line(72, 60, 115, 60), Line(60, 72, 60, 115)]

    def with_supports(lines):
        return _detect(lines, circles=[circle], ink=_ink(lines, disks=[circle]))

    _assert_no_columns(with_supports(spans[:1]))
    supported = with_supports(spans)
    assert supported.circle_labels == {0: "concrete_column"}
    assert supported.column_nodes == [(60, 60, 12)]


def test_filled_disk_recovery_respects_vector_ownership_and_exclusions():
    axes = [Line(10, 60, 115, 60), Line(60, 10, 60, 115)]
    circle = Circle(60, 60, 12)
    mask = _ink(axes, (2600, 130), disks=[circle])
    recovered = _detect(axes, ink=mask)
    (disk, kind), = recovered.recovered_circles
    assert kind == disk.semantic == "concrete_column"
    assert (disk.cx, disk.cy) == (60, 60)
    assert disk.r == pytest.approx(12, abs=2)
    assert recovered.column_nodes == [(60, 60, disk.r)]

    vector = _detect(axes, ink=mask, circles=[circle])
    assert vector.circle_labels == {0: "concrete_column"}
    assert vector.column_nodes == [(60, 60, 12)]
    assert not vector.recovered_circles
    _assert_no_columns(_detect(axes, ink=mask, circles=[Circle(60, 60, 12, "drain")]))
    _assert_no_columns(_detect(axes, ink=mask, axis_bubble_regions=((60, 60, 12),)))


@pytest.mark.parametrize("count", [9, 10])
def test_independent_footings_gate_isolated_boxes_and_preserve_piles(count):
    # Keep ten outlines and ten DJ labels in both drawings. The last core is decisive.
    centers = [150 + 305*i for i in range(10)]
    lines = []
    tags = [Text(155, 110, "XZGKZ-2", 9)]
    for i, x in enumerate(centers):
        lines += _box(x, 108, 160, 144)
        if i < count:
            lines += _box(x, 108, 24, 18)
        tags.append(Text(x - 60, 44, "DJ-1", 10))
    isolated = set(range(len(lines), len(lines) + 4))
    lines += _box(150, 300, 10, 10)
    piles = [Circle(x, 60, 8) for x in (98, 150, 202)]
    out = _detect(lines, texts=tags, circles=piles)
    assert out.circle_labels == dict.fromkeys(range(3), "pile")
    assert _sources(out, "foundation") == {8*i + j for i in range(count) for j in range(4)}
    cores = {8*i + j for i in range(count) for j in range(4, 8)}
    if count == 9:
        assert _sources(out, "steel_column") == {4, 5, 6, 7}
        assert _sources(out, "concrete_column") == (cores - {4, 5, 6, 7}) | isolated
    else:
        assert not _sources(out, "steel_column")
        assert _sources(out, "concrete_column") == cores
        assert sorted(out.column_nodes) == [(x, 108, 12) for x in centers]
