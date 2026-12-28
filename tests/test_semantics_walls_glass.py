"""Local ribbon detection and source-index preservation."""

import math
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import LinePrimitive, TextPrimitive
from png2svg.drawing_frame import DrawingFrame, DrawingScale, FrameSet
from png2svg.semantics_walls_glass import WallGlassResult, detect_walls_and_glass


def _rails(offsets, start=32, end=192, angle=0):
    u = complex(math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    lines = []
    for t in offsets:
        a = complex(50, 60) + u * complex(start, t)
        b = complex(50, 60) + u * complex(end, t)
        lines.append(LinePrimitive(a.real, a.imag, b.real, b.imag))
    return lines


def _render(lines):
    # Independent subpixel rasterization. The detector only receives the gray
    # image, which can contain ridges missing from the vector list.
    factor = 8
    im = Image.new("L", (320 * factor, 300 * factor), 255)
    draw = ImageDraw.Draw(im)
    for line in lines:
        xy = [round((p + 0.5) * factor) for p in (line.x1, line.y1, line.x2, line.y2)]
        draw.line(xy, fill=0, width=round(line.stroke_width * factor))
    return SimpleNamespace(gray=np.asarray(im.resize((320, 300), Image.Resampling.BOX)))


def _detect(lines, **kwargs):
    return detect_walls_and_glass(lines, [], [], kwargs.pop("texts", []),
                                  kwargs.pop("frameset", None), **kwargs)


def _merged_window():
    return [
        LinePrimitive(20, 80, 280, 80, confidence=0.87, ink_width=2.1),
        LinePrimitive(280, 95, 20, 95),
        LinePrimitive(81, 85, 219, 85),
        LinePrimitive(80, 90, 220, 90),
        LinePrimitive(80, 80, 80, 95),
        LinePrimitive(220, 95, 220, 80),
    ]


def test_merged_wall_window_jamb_split_preserves_direction_metadata_and_masks():
    lines = _merged_window() + [LinePrimitive(20, 110, 280, 110), LinePrimitive(20, 125, 280, 125)]
    before = [replace(line) for line in lines]
    out = _detect(lines, artifacts=_render(lines), blocked_line_indices={6}, assigned_line_indices={7})
    assert isinstance(out, WallGlassResult)
    assert lines == before and out.lines is not lines
    assert out.index_map == [0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7]
    assert out.wall_line_indices == {0, 2, 3, 5, 8, 9}
    assert out.glass_line_indices == {1, 4, 6, 7}
    assert out.glass_arc_indices == set()
    assert [(p.x1, p.x2) for p in out.lines[:6]] == [
        (20, 80), (80, 220), (220, 280), (280, 220), (220, 80), (80, 20)
    ]
    for i, p in enumerate(out.lines):
        src = lines[out.index_map[i]]
        assert (p.confidence, p.ink_width, p.stroke_width) == (src.confidence, src.ink_width, src.stroke_width)
        assert (p.semantic == "wall") == (i in out.wall_line_indices)
        assert (p.semantic == "glass") == (i in out.glass_line_indices)
    assert out.lines[-2:] == lines[-2:]


@pytest.mark.parametrize("gap", [0.7, 1.5, 1.6])
def test_nearby_jamb_cuts_preserve_source_length_and_real_gaps(gap):
    # A wall ends at 140, but the higher-priority glass jamb puts the cut at 141.
    lines = [
        LinePrimitive(20, 80, 280, 80),
        LinePrimitive(20, 92, 141, 92),
        LinePrimitive(20, 86, 141, 86),
        LinePrimitive(20, 68, 140, 68),
        LinePrimitive(141 + gap, 68, 280, 68),
        LinePrimitive(141, 80, 141, 92),
        LinePrimitive(141 + gap, 68, 141 + gap, 80),
    ]
    out = _detect(lines)
    pieces = [p for i, p in zip(out.index_map, out.lines) if i == 0]
    expected = ["glass", "wall"] if gap <= 1.5 else ["glass", None, "wall"]
    assert [p.semantic for p in pieces] == expected
    assert pieces[0].x2 == pytest.approx(141)
    assert all(a.x2 == b.x1 for a, b in pairwise(pieces))
    assert sum(math.hypot(p.x2 - p.x1, p.y2 - p.y1) for p in pieces) == pytest.approx(260)


def test_inner_endpoints_split_without_caps_and_limit_allowed_classes():
    lines = _merged_window()[:4]
    lines[2] = replace(lines[2], x1=80, x2=220)
    out = _detect(lines, allowed_semantics={"glass"})
    assert out.index_map == [0, 0, 0, 1, 1, 1, 2, 3]
    assert out.glass_line_indices == {1, 4, 6, 7}
    assert not out.wall_line_indices
    walls = _detect(lines, allowed_semantics={"wall"})
    assert not walls.glass_line_indices
    assert walls.wall_line_indices == {0, 2, 3, 5}


def test_embedded_window_keeps_continuous_thicker_walls_and_owns_caps():
    lines = [
        LinePrimitive(20, y, 280, y) for y in (60, 71)
    ] + [
        LinePrimitive(80, y, 220, y) for y in (63.3, 67.7)
    ] + [
        LinePrimitive(x, 60, x, 71) for x in (80, 220)
    ]
    out = _detect(lines, artifacts=_render(lines))
    assert out.index_map == list(range(6))
    assert out.wall_line_indices == {0, 1}
    assert out.glass_line_indices == {2, 3, 4, 5}


def test_narrow_two_rail_window_between_interrupted_wall_jaws():
    lines = [LinePrimitive(a, y, b, y) for a, b in ((20, 80), (220, 280)) for y in (60, 80)]
    lines += [LinePrimitive(80, y, 220, y) for y in (66, 74)]
    lines += [LinePrimitive(x, 60, x, 80) for x in (80, 220)]
    out = _detect(lines, artifacts=_render(lines))
    assert out.wall_line_indices == {0, 1, 2, 3, 6, 7}
    assert out.glass_line_indices == {4, 5}


def _frames():
    scale = DrawingScale(55, 45, (20, 65), 12, (5, 42), 12, (8, 20), (10, 36), 1, 8, 10)
    return FrameSet((DrawingFrame(), DrawingFrame(math.radians(15), 0.3)), scale)


@pytest.mark.parametrize("angle", [15, 105, 37])
def test_rotated_three_rail_window_and_narrow_wall(angle):
    lines = _rails((0, 5.362, 10.724), angle=angle)
    # Place a narrow wall well away from the glazing in another orientation.
    lines += [LinePrimitive(45, 270, 250, 270), LinePrimitive(45, 275.36, 250, 275.36)]
    out = _detect(lines, frameset=_frames(), artifacts=_render(lines))
    assert out.glass_line_indices == {0, 1, 2}
    assert out.wall_line_indices == {3, 4}


@pytest.mark.parametrize("gap", [3.02, 4.625, 7.5])
def test_equal_third_four_rail_window(gap):
    lines = _rails([0, gap, 2 * gap, 3 * gap])
    for artifacts in (None, _render(lines)):
        out = _detect(lines, artifacts=artifacts)
        assert out.glass_line_indices == set(range(4))
        assert not out.wall_line_indices


@pytest.mark.parametrize("angle", [0, 34.77])
@pytest.mark.parametrize("separation", [1.17, 2.5])
def test_fused_center_uses_original_gray_and_never_invents_rails(angle, separation):
    vectors = _rails((0, 14, 28), angle=angle)
    raster = _rails((0, 14 - separation / 2, 14 + separation / 2, 28), angle=angle)
    assert not _detect(vectors, artifacts=_render(vectors)).glass_line_indices
    for lines in (vectors, vectors[::2]):
        out = _detect(lines, artifacts=_render(raster))
        assert out.glass_line_indices == set(range(len(lines)))
        assert out.index_map == list(range(len(lines)))
        assert not out.wall_line_indices


def test_grayscale_recovers_local_glazing_between_column_faces_without_inner_vectors():
    vectors = _merged_window()[:2] + [LinePrimitive(x, 73, x, 102) for x in (80, 220)]
    out = _detect(vectors, artifacts=_render(vectors + _merged_window()[2:4]))
    assert out.glass_line_indices == {1, 4}
    assert out.wall_line_indices == {0, 2, 3, 5}
    assert out.index_map == [0, 0, 0, 1, 1, 1, 2, 3]


@pytest.mark.parametrize("label", ["KL", "WKL", "KL7", "WKL-A12", "L3", "Ｌ１２"])
def test_beam_label_suppresses_its_pair_but_bare_l_does_not(label):
    lines = _rails((0, 14))
    assert _detect(lines, texts=[TextPrimitive(120, 65, "L", 12)]).wall_line_indices == {0, 1}
    out = _detect(lines, texts=[TextPrimitive(120, 65, label, 12)])
    assert not out.wall_line_indices and not out.glass_line_indices


def test_blocked_and_assigned_strokes_cannot_seed_pairs_or_leak_to_outputs():
    lines = _rails((0, 12, 24))
    for kwargs in ({"blocked_line_indices": {0, 1}}, {"assigned_line_indices": {1, 2}},
                   {"allowed_semantics": set()}):
        out = _detect(lines, **kwargs)
        assert out.lines == lines
        assert not out.wall_line_indices and not out.glass_line_indices
    assert not _detect(lines[:2], structural_mode=True).wall_line_indices


def test_reject_border_dimension_treads_and_through_center_grid():
    border = [LinePrimitive(5, y, 315, y) for y in (6, 16)]
    assert not _detect(border, artifacts=_render(border)).wall_line_indices
    dim = _rails((0, 14)) + [LinePrimitive(x - 4, 56, x + 4, 64) for x in (82, 242)]
    assert not _detect(dim, texts=[TextPrimitive(130, 55, "3500", 11)]).wall_line_indices
    treads = _rails(range(0, 60, 10))
    assert _detect(treads).lines == treads
    grid = _rails((0, 12)) + _rails((6,), start=-40, end=255)
    assert not _detect(grid, artifacts=_render(grid)).glass_line_indices


@pytest.mark.parametrize("heavy_pen", [True, False])
def test_one_sided_center_rejects_uniform_pens_and_off_center_ink(heavy_pen):
    lines = [LinePrimitive(60, y, 250, y) for y in (80, 92)]
    lines += [LinePrimitive(60, 86, 295, 86), LinePrimitive(60, 80, 60, 92)]
    if heavy_pen:
        raster = [replace(p, stroke_width=2) for p in lines]
    else:
        raster = lines + [LinePrimitive(60, 83, 250, 83, stroke_width=0.5)]
    out = _detect(lines, artifacts=_render(raster))
    assert not out.glass_line_indices
    assert {0, 1} <= out.wall_line_indices


@pytest.mark.parametrize("start,end,jamb", [(60, 295, 60), (15, 250, 250)])
def test_one_sided_overprint_must_end_at_the_observed_jamb(start, end, jamb):
    lines = [LinePrimitive(60, y, 250, y) for y in (80, 92)]
    lines.append(LinePrimitive(start, 86, end, 86, stroke_width=2))
    for x in (60, 250):
        vectors = lines + [LinePrimitive(x, 80, x, 92)]
        out = _detect(vectors, artifacts=_render(vectors))
        glass_sources = {out.index_map[i] for i in out.glass_line_indices}
        assert glass_sources == ({0, 1, 2} if x == jamb else set())


def test_drawing_scale_controls_local_oblique_wall_gap():
    lines = _rails([0, 48], angle=39)
    assert not _detect(lines).wall_line_indices
    frames = _frames()
    scaled = replace(frames, scale=replace(frames.scale, wall_gap_range=(8, 56)))
    assert _detect(lines, frameset=scaled).wall_line_indices == {0, 1}


def _framing_members(n_beams, n_columns):
    return [
        LinePrimitive(10, 300 + i * 8, 150, 300 + i * 8, semantic=label)
        for i, label in enumerate(["concrete_beam"] * n_beams + ["concrete_column"] * n_columns)
    ]


@pytest.mark.parametrize("offsets", [(0, 5, 10), (0, 4, 8, 12), (0, 12)])
def test_structural_mode_never_splits_or_claims_an_architectural_pack(offsets):
    lines = _rails(offsets, angle=15) + _framing_members(1, 1)
    out = _detect(lines, structural_mode=True, artifacts=_render(lines))
    assert out.lines == lines
    assert out.index_map == list(range(len(lines)))
    assert not out.glass_line_indices and not out.wall_line_indices


def test_upstream_framing_evidence_without_ocr_and_with_verified_door():
    lines = _rails((0, 4, 8, 12)) + _framing_members(20, 8)
    grid = [replace(p, semantic="grid") for p in _rails((50, 90, 130, 170))]
    lines.extend(grid)
    assert _detect(lines).lines == lines
    door = LinePrimitive(10, 40, 25, 40, semantic="single_leaf_door")
    assert _detect([*lines, door]).glass_line_indices == set(range(4))


def test_doorless_mixed_sheet_preserves_mitres_and_wide_fused_glazing():
    # The repeated beam section is also the width of the mitred wall.
    beams = [LinePrimitive(50, y, 260, y) for y in (10, 32, 90, 112)]
    wall = [LinePrimitive(50, 160, 260, 160), LinePrimitive(72, 182, 238, 182)]
    glazing = [LinePrimitive(50, y, 260, y) for y in (225, 247, 269)]
    # Beam density alone cannot turn a gridless roof into a framing plan.
    lines = beams + wall + glazing + _framing_members(20, 8)
    panes = [LinePrimitive(50, y, 260, y) for y in (225, 246, 248, 269)]
    frames = _frames()
    frames = replace(frames, scale=replace(frames.scale, wall_gap_median=22))
    out = _detect(lines, frameset=frames, artifacts=_render(beams + wall + panes))
    assert {out.index_map[i] for i in out.wall_line_indices} == {4, 5}
    assert {(out.lines[i].x1, out.lines[i].x2) for i in out.wall_line_indices} == {(72, 238)}
    assert {out.index_map[i] for i in out.glass_line_indices} == {6, 7, 8}


def _joined_faces(angle):
    outer, axis, opposite = _rails((0, 5.5, 11), angle=angle)
    return [
        outer, replace(axis, semantic="grid"), opposite,
        LinePrimitive(12, 15, 42, 15, semantic="single_leaf_door"),
    ]


@pytest.mark.parametrize("angle", [15, 34])
def test_local_overprint_splits_only_the_free_face_along_a_grid(angle):
    lines = _joined_faces(angle)
    # The grid continues through both wall flanks. Only the opening has an
    # additional central stroke. Neither assigned stroke can be relabeled.
    extra = _rails((5.5,), start=75, end=145, angle=angle)
    art = _render(lines + [replace(extra[0], stroke_width=1.9)])
    out = _detect(lines, artifacts=art, assigned_line_indices={1}, blocked_line_indices={2})
    pieces = [p for p, src in zip(out.lines, out.index_map) if src == 0]
    assert [p.semantic for p in pieces] == ["wall", "glass", "wall"]
    start = complex(lines[0].x1, lines[0].y1)
    assert abs(complex(pieces[1].x1, pieces[1].y1) - start) == pytest.approx(43, abs=7)
    assert abs(complex(pieces[1].x2, pieces[1].y2) - start) == pytest.approx(113, abs=7)
    assert out.lines[-3:] == lines[1:]


def test_through_grid_never_becomes_glass_between_false_jambs():
    lines = _joined_faces(0)
    lines += [LinePrimitive(x, 60, x, 71) for x in (82, 242)]
    out = _detect(lines, artifacts=_render(lines))
    assert not out.glass_line_indices
    assert {0, 2} <= out.wall_line_indices
    assert out.lines[1] == lines[1]


def test_dense_window_band_with_lost_inner_vectors_respects_allowed_classes():
    lines = _joined_faces(0)
    raster = lines + _rails((3.5, 7.5), start=75, end=145)
    out = _detect(lines, artifacts=_render(raster), allowed_semantics={"glass"})
    assert not out.wall_line_indices
    assert {out.index_map[i] for i in out.glass_line_indices} == {0, 2}
    assert all(118 <= out.lines[i].x1 < out.lines[i].x2 <= 202 for i in out.glass_line_indices)


def test_raster_cuts_snap_to_jambs_but_ignore_crossing_extensions():
    lines = _joined_faces(0)
    lines += [LinePrimitive(x, 60, x, 71) for x in (127, 194)]
    lines.append(LinePrimitive(125, 18, 125, 130))
    raster = lines + _rails((3.5, 7.5), start=77, end=144)
    out = _detect(lines, artifacts=_render(raster))
    assert [(p.x1, p.x2) for i, p in enumerate(out.lines) if i in out.glass_line_indices] == [
        (127, 194), (127, 194)
    ]


@pytest.mark.parametrize("angle", [0, 36])
def test_mixed_curtain_recovers_only_the_extra_fused_pen(angle):
    face, mid, back = _rails((0, 14, 28), angle=angle)
    lines = [face, replace(mid, semantic="concrete_beam"), replace(back, semantic="concrete_beam")]
    lines += _framing_members(6, 4)
    art = _render(_rails((0, 13.35, 14.65, 28), angle=angle))
    out = _detect(lines, artifacts=art, assigned_line_indices={1, 2})
    assert out.index_map == [*range(len(lines)), -1]
    assert out.glass_line_indices == {0, len(lines)}
    assert out.lines[1:-1] == lines[1:]
    extra = out.lines[-1]
    assert math.hypot(extra.x1 - mid.x1, extra.y1 - mid.y1) == pytest.approx(0.65, abs=0.3)
    assert not _detect(lines, artifacts=_render(lines)).glass_line_indices
    assert not _detect(lines, artifacts=art, allowed_semantics={"wall"}).glass_line_indices
    assert _detect(lines, artifacts=art, blocked_line_indices={0}).lines == lines


def test_two_local_grid_overprints_recover_one_pen_per_opening():
    lines = _joined_faces(15)
    extra = [replace(_rails((5.5,), start=a, end=a + 48, angle=15)[0], stroke_width=1.9)
             for a in (49, 125)]
    out = _detect(lines, artifacts=_render(lines + extra), assigned_line_indices={1})
    assert out.index_map.count(-1) == 2
    assert out.lines[out.index_map.index(1)] == lines[1]
    for i, source in enumerate(out.index_map):
        if source == -1:
            assert i in out.glass_line_indices
            p = out.lines[i]
            assert math.hypot(p.x2 - p.x1, p.y2 - p.y1) == pytest.approx(48, abs=7)


def _returns(faces):
    a, b = faces[0], faces[-1]
    return [LinePrimitive(a.x1, a.y1, b.x1, b.y1), LinePrimitive(a.x2, a.y2, b.x2, b.y2)]


@pytest.mark.parametrize("angle", [0, 22])
def test_closed_footing_on_a_setting_out_axis(angle):
    faces = _rails((0, 14), angle=angle)
    guide = replace(_rails((7,), start=5, end=225, angle=angle)[0], semantic="grid")
    foundation = LinePrimitive(10, 250, 210, 250, semantic="foundation")
    lines = [*faces, guide, foundation, *_returns(faces)]
    out = _detect(lines, structural_mode=True, artifacts=_render(lines))
    assert out.wall_line_indices == {0, 1}
    assert not out.glass_line_indices
    assert out.lines[2:] == lines[2:]
    assert _detect(lines, structural_mode=True, artifacts=_render(lines[:-1])).lines == lines
    assert _detect(lines, structural_mode=True, artifacts=_render(lines),
                   allowed_semantics={"glass"}).lines == lines


def test_core_requires_reinforced_ink_and_actual_returns():
    first, second = _rails((0, 12))
    first = replace(first, stroke_width=2)
    second = replace(second, semantic="grid", stroke_width=3.5)
    lines = [first, second, *_returns([first, second])]
    out = _detect(lines, structural_mode=True, artifacts=_render(lines))
    assert out.wall_line_indices == {0}
    assert not out.glass_line_indices
    assert out.lines[1:] == lines[1:]
    through = [LinePrimitive(x, 15, x, 130) for x in (82, 242)]
    for raster in (lines[:2], lines[:-1], lines[:2] + through,
                   [first, replace(second, stroke_width=2), *lines[2:]]):
        assert _detect(lines, structural_mode=True, artifacts=_render(raster)).lines == lines
    assert _detect(lines, structural_mode=True, artifacts=_render(lines),
                   blocked_line_indices={0}).lines == lines


def test_assigned_bays_confirm_beam_section_without_seeding_new_claims():
    # Only one unclaimed beam pair remains. The assigned bays still carry
    # the section evidence needed to distinguish it from mitred walls.
    free = _rails((0, 22))
    beams = [replace(line, semantic="concrete_beam")
             for line in _rails((55, 77, 105, 127, 155, 177))]
    lines = free + beams + _framing_members(0, 4)
    frames = _frames()
    frames = replace(frames, scale=replace(frames.scale, wall_gap_median=22))
    out = _detect(lines, frameset=frames, artifacts=_render(lines),
                  assigned_line_indices=set(range(2, len(lines))))
    assert out.lines == lines
    assert not out.wall_line_indices and not out.glass_line_indices
