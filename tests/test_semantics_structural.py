"""Structural geometry, ownership and negative controls."""

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    PreprocessArtifacts,
)
from png2svg.contracts import LinePrimitive as Line
from png2svg.contracts import TextPrimitive as Text
from png2svg.drawing_frame import estimate_drawing_frames
from png2svg.semantics_structural import (
    _PATTERNS,
    StructuralResult,
    detect_structural_and_openings,
)


def chain(*points):
    return [Line(*p, *q) for p, q in pairwise(points)]


def box(x, y, w, h):
    return chain((x,y), (x+w,y), (x+w,y+h), (x,y+h), (x,y))


def rotate(lines, degrees):
    a = math.radians(degrees)
    def point(x, y):
        return (80 + x*math.cos(a) - y*math.sin(a), 35 + x*math.sin(a) + y*math.cos(a))
    return [Line(*point(t.x1,t.y1), *point(t.x2,t.y2)) for t in lines]


def raster(lines=(), fill=None):
    image = Image.new("L", (480, 360))
    draw = ImageDraw.Draw(image)
    for s in lines:
        draw.line((s.x1,s.y1,s.x2,s.y2), fill=255, width=2)
    if fill:
        draw.rectangle(fill, fill=255)
    ink = np.asarray(image) != 0
    return PreprocessArtifacts(image.width, image.height, None, None, ink, None, None, [])


def detect(lines, *, texts=(), circles=(), arcs=(), **kwargs):
    return detect_structural_and_openings(lines, arcs, circles, texts, None, **kwargs)


def labels(result, kind):
    return {result.index_map[i] for i, label in result.line_labels.items() if label == kind}


@pytest.mark.parametrize("angle", [0, 15, 37])
@pytest.mark.parametrize("pixels", [False, True])
def test_bent_opening_local_frame_and_interval_ownership(angle, pixels):
    lines = box(20,20,120,60) + chain((20,80), (105,60), (140,20))
    lines[0] = Line(170,20,0,20)
    lines = rotate(lines, angle)
    lines[0] = replace(lines[0], confidence=.77, ink_width=2.3)
    frames = estimate_drawing_frames(lines)
    out = detect_structural_and_openings(lines, [], [], [], frames, raster(lines) if pixels else None)
    assert isinstance(out, StructuralResult)
    assert out.index_map == [0,0,0,1,2,3,4,5]
    assert out.line_labels == dict.fromkeys((1,3,4,5,6,7), "opening")
    assert all(s.ink_width == 2.3 and s.confidence == .77 for s in out.lines[:3])
    assert math.hypot(out.lines[1].x2-out.lines[1].x1, out.lines[1].y2-out.lines[1].y1) == pytest.approx(120)
    assert all(s.semantic is None for s in lines)


def test_bent_opening_needs_four_sides_and_independent_bend_ink():
    lines = box(20,20,120,60) + chain((20,80), (105,60), (140,20))
    assert not labels(detect(lines[1:]), "opening")
    for ink in (lines[1:], lines[:-1], lines + [Line(20,80,140,20)]):
        assert not labels(detect(lines, artifacts=raster(ink)), "opening")
    out = detect(lines[1:], artifacts=raster(lines))
    assert len(out.line_labels) == 6
    assert out.index_map[-1] == -1


@pytest.mark.parametrize("width", [80, 150])
def test_x_crossing_split_diagonal_and_elevator_priority(width):
    lines = box(0,0,width,80) + chain((0,0), (width/2,40), (width,80)) + [Line(width,0,0,80)]
    assert labels(detect(lines, structural_mode=True), "opening") == set(range(7))
    assert bool(labels(detect(lines), "opening")) == (width == 150)
    out = detect(lines, structural_mode=True, elevator_boxes=[(0,0,width,80)])
    assert not out.line_labels
    if width == 80:
        assert not labels(detect(lines, structural_mode=True, verified_door_count=1), "opening")


def test_single_diagonal_requires_framing():
    lines = box(30,40,130,60) + [Line(30,40,160,100)]
    assert not labels(detect(lines), "opening")
    assert labels(detect(lines, structural_mode=True), "opening") == set(range(5))


@pytest.mark.parametrize("offsets", [(150,), (70,230)])
def test_footings_use_combined_centroid_and_distance_to_outline(offsets):
    lines = box(0,0,300,160)
    for x in offsets:
        lines += box(x-15,65,30,30)
    out = detect(lines, texts=[Text(400,80,"J-23",12)])
    assert labels(out,"foundation") == set(range(4))
    assert labels(out,"concrete_column") == set(range(4,len(lines)))
    assert len(out.column_nodes) == len(offsets)
    assert not labels(detect(lines, texts=[Text(425,80,"JC2",12)]), "foundation")


@pytest.mark.parametrize("word", ["JCa", "Ct", "JC.", "J", "DJ-"])
def test_digitless_foundation_tags_do_not_activate(word):
    lines = box(0,0,200,180) + box(85,75,30,30)
    assert not labels(detect(lines, texts=[Text(0,0,word,12)]), "foundation")


def test_foundation_trailing_letter_requires_digits():
    lines = box(0,0,300,160) + box(135,65,30,30)
    assert _PATTERNS["foundation"].fullmatch("J-7a")
    assert not _PATTERNS["foundation"].fullmatch("JCa")
    assert not _PATTERNS["foundation"].fullmatch("Ct")
    assert labels(detect(lines, texts=[Text(400,80,"J-7a",12)]), "foundation") == set(range(4))
    for word in ("JCa", "Ct"):
        assert not labels(detect(lines, texts=[Text(400,80,word,12)]), "foundation")


def test_footing_rejects_grid_extensions_and_off_center_column():
    outer = box(40,40,200,160)
    txt = [Text(40,32,"CT1",10)]
    assert not labels(detect(outer+box(50,50,20,20), texts=txt), "foundation")
    outer[:3] = [Line(10,40,240,40),Line(240,20,240,200),Line(260,200,40,200)]
    assert not labels(detect(outer+box(125,105,30,30), texts=txt), "foundation")


def test_footing_piles_equal_radius_only_and_square_cluster():
    lines = box(0,0,200,180) + box(85,75,30,30) + box(30,30,12,12) + box(155,140,12,12)
    circles = [CirclePrimitive(45,135,9),CirclePrimitive(155,45,9),CirclePrimitive(120,145,14)]
    out = detect(lines, circles=circles, texts=[Text(0,0,"CT-2",12)])
    assert labels(out,"pile") == set(range(8,16))
    assert labels(out,"foundation") == set(range(4))
    assert out.circle_labels == {0:"pile",1:"pile"}
    assert detect([], circles=circles, texts=[Text(125,145,"ZH-1",10)]).circle_labels == {2:"pile"}


def test_partial_column_from_ink_at_crossing_and_blocked_axes():
    boundary = box(80,80,36,28)
    lines = [Line(30,80,200,80), boundary[1], Line(98,0,98,180), Line(20,94,190,94)]
    out = detect(lines, blocked_line_indices={2,3}, artifacts=raster(boundary+lines))
    assert out.column_nodes == [(98,94,18)]
    assert out.index_map == [0,0,0,1,2,3,-1,-1]
    assert out.line_labels == dict.fromkeys([1,3,6,7],"concrete_column")
    missing = detect(lines, blocked_line_indices={2,3}, artifacts=raster(lines))
    assert not missing.line_labels


def test_filled_column_survives_empty_vector_extraction():
    out = detect([], artifacts=raster(fill=(40,60,68,80)))
    assert out.column_nodes == [(54,70,14)]
    assert out.index_map == [-1]*4
    assert out.line_labels == dict.fromkeys(range(4),"concrete_column")


def test_circular_column_and_paired_half_arcs():
    lines = [Line(0,60,160,60), Line(60,5,60,150), Line(140,0,140,130)]
    circles = [CirclePrimitive(60,60,10), CirclePrimitive(40,110,9)]
    arcs = [ArcPrimitive(130,60,10,10,0,1,150,60), ArcPrimitive(150,60,10,10,0,1,130,60)]
    out = detect(lines, circles=circles, arcs=arcs, blocked_line_indices=set(range(3)))
    assert out.arc_labels == dict.fromkeys((0,1),"concrete_column")
    assert out.circle_labels == {0:"concrete_column"}
    assert sorted(out.column_nodes) == [(60,60,10),(140,60,10)]
    assert not detect(lines, circles=circles, blocked_circle_indices={0}).circle_labels


def test_steel_section_and_labeled_box():
    lines = [Line(0,0,24,0),Line(12,24,12,0),Line(24,24,0,24)] + box(140,0,16,16)
    out = detect(lines, texts=[Text(30,18,"GZ-1",12),Text(160,14,"GZ2",12)])
    assert out.line_labels == dict.fromkeys(range(7),"steel_column")
    assert len(out.column_nodes) == 2


def test_rebar_a_ticks_preserve_leader_and_both_rails():
    lines = [Line(0,50,240,50),Line(0,74,240,74),Line(10,62,138,62)]
    lines += [Line(x,74,x,50) for x in (22,31,63,72)]
    out = detect(lines, texts=[Text(85,56,"6B25",11)], structural_mode=True)
    assert labels(out,"rebar") == {3,4,5,6}
    assert labels(out,"concrete_beam") == {0,1}
    assert 2 not in out.line_labels
    assert not labels(detect(lines, texts=[Text(85,56,"0B0",11)]),"rebar")


@pytest.mark.parametrize("angle", [12, 18.8, 45])
def test_rebar_b_inward_shallow_hooks(angle):
    dy = 12*math.tan(math.radians(angle))
    lines = chain((32,50-dy),(20,50),(160,50),(148,50+dy))
    assert labels(detect(rotate(lines, 37)), "rebar") == {0,1,2}
    lines[0] = Line(8,50-dy,20,50)
    assert not labels(detect(lines),"rebar")


def test_rebar_c_symmetric_five_segment_bar():
    lines = chain((0,0),(2,0),(4,6),(11,6),(13,0),(15,0))
    assert labels(detect(rotate(lines, 15)),"rebar") == set(range(5))
    assert not labels(detect(lines[:-1]),"rebar")


def test_rebar_d_single_callout_hook_and_parallel_pair_exclusion():
    lines = [Line(0,40,120,40), Line(120,40,120,30)]
    assert labels(detect(lines, texts=[Text(45,32,"4φ16",11)]),"rebar") == {0,1}
    lines[1] = Line(0,60,120,60)
    assert not labels(detect(lines, texts=[Text(45,32,"4φ16",11)]),"rebar")


def test_concrete_beam_and_concentric_arcs_across_zero():
    lines = [Line(30,40,220,40),Line(220,60,30,60)]
    def arc(r, start, end):
        a, b = map(math.radians, (start,end))
        return ArcPrimitive(320+r*math.cos(a),180+r*math.sin(a),r,r,0,1,
                            320+r*math.cos(b),180+r*math.sin(b),320,180)
    arcs = [arc(99,-15,18),arc(107,-12,19),arc(115,45,75)]
    out = detect(lines, arcs=arcs, structural_mode=True)
    assert out.line_labels == out.arc_labels == {0:"concrete_beam",1:"concrete_beam"}
    assert not detect(lines, arcs=arcs, texts=[Text(50,28,"L",11)]).line_labels
    assert labels(detect(lines, texts=[Text(50,28,"WKL-8",11)]),"concrete_beam") == {0,1}


def test_unpaired_steel_beam_between_box_supports():
    lines = box(20,20,16,16) + box(200,20,16,16) + [Line(36,28,200,28),Line(5,200,230,200)]
    out = detect(lines, structural_mode=True)
    assert labels(out,"steel_beam") == {8}
    assert labels(out,"steel_column") == set(range(8))
    assert labels(detect(lines, texts=[Text(60,190,"GXL-22",11)]),"steel_beam") == {9}


def test_allowlist_and_blocked_geometry():
    lines = box(40,40,150,120) + box(100,85,30,30)
    kwargs = {"texts": [Text(30,35,"FD3",12)], "allowed_semantics": {"foundation"}}
    out = detect(lines, **kwargs)
    assert out.line_labels == dict.fromkeys(range(4),"foundation")
    assert not detect(lines, allowed_semantics=set(), structural_mode=True).line_labels
    out = detect([Line(0,20,160,20)], texts=[Text(50,15,"GL1",12)],
                 blocked_line_indices={0}, beam_overlap_candidates={0})
    assert out.index_map == [0] and not out.line_labels


def sheet(lines, *, texts=(), ink=None, circles=(), arcs=(), **kwargs):
    frames = estimate_drawing_frames(lines, width=4120, height=600)
    return detect_structural_and_openings(lines, arcs, circles, texts, frames, ink, **kwargs)


def sheet_ink(lines, width=2):
    image = Image.new("L", (4120, 200))
    draw = ImageDraw.Draw(image)
    for s in lines:
        draw.line((s.x1, s.y1, s.x2, s.y2), fill=255, width=width)
    ink = np.asarray(image) != 0
    return PreprocessArtifacts(image.width, image.height, None, None, ink, None, None, [])


def test_floor_plan_full_sheet_gates_generic_structure_but_keeps_named_pair():
    lines = box(10, 10, 24, 24) + box(210, 10, 24, 24)
    lines += [Line(34, 22, 210, 22), Line(10, 60, 210, 60), Line(10, 80, 210, 80)]
    lines += chain((42, 125), (30, 120), (180, 120), (168, 115))
    lines += [Line(300, 20, 324, 20), Line(312, 20, 312, 42), Line(300, 42, 324, 42)]
    lines += box(350, 10, 8, 8)
    options = {"structural_mode": True, "verified_door_count": 2}
    out = sheet(lines, **options)
    assert set(out.line_labels.values()) == {"concrete_column"}
    assert labels(out, "concrete_column") == set(range(8))
    out = sheet(lines, texts=[Text(100, 70, "KL-12", 12)], **options)
    assert labels(out, "concrete_beam") == {9, 10}
    assert labels(detect(lines, **options), "rebar") == {11, 12, 13}


def test_footing_gate_counts_caps_not_edges_or_texts():
    lines = box(40, 300, 120, 70) + chain((40, 370), (65, 320), (160, 300))
    lines += [Line(10, 410, 230, 410), Line(10, 430, 230, 430)]
    tags = [Text(20+300*i, 20, "CT-1", 12) for i in range(10)]
    for i in range(10):
        if i == 9:
            out = sheet(lines, texts=tags, structural_mode=True)
            assert labels(out, "opening") == set(range(6))
        lines += box(20+300*i, 20, 180, 160) + box(95+300*i, 85, 30, 30)
    out = sheet(lines, texts=tags, structural_mode=True)
    assert len(labels(out, "foundation")) == 40
    assert len(labels(out, "concrete_column")) == 40
    assert set(out.line_labels.values()) == {"foundation", "concrete_column"}


@pytest.mark.parametrize("doors", [0, 3])
def test_full_sheet_openings_exclude_micro_boxes_and_single_diagonals(doors):
    lines = box(10, 10, 12, 8) + [Line(10, 10, 22, 18), Line(22, 10, 10, 18)]
    lines += box(60, 10, 110, 50) + [Line(60, 10, 170, 60)]
    lines += box(210, 10, 110, 50) + [Line(210, 10, 320, 60), Line(320, 10, 210, 60)]
    out = sheet(lines, verified_door_count=doors, structural_mode=True)
    assert labels(out, "opening") == set(range(11, 17))


def test_bent_opening_truncated_by_rim_requires_ink_across_gap():
    rim = box(30, 20, 160, 80)
    original = rim + chain((30, 100), (55, 44), (190, 20))
    truncated = rim + chain((35, 89), (55, 44), (163, 25))
    out = sheet(truncated, ink=sheet_ink(original), verified_door_count=3)
    assert set(range(6)) <= labels(out, "opening")
    assert not labels(sheet(truncated, ink=sheet_ink(rim)), "opening")


def test_steel_requires_structural_mode_and_real_span_between_two_supports():
    lines = box(10, 10, 20, 20) + box(180, 10, 20, 20) + [Line(30, 20, 180, 20)]
    assert labels(sheet(lines, structural_mode=True), "steel_beam") == {8}
    assert not labels(sheet(lines), "steel_beam")
    short = lines[:4] + box(63, 10, 20, 20) + [Line(30, 20, 63, 20)]
    assert not labels(sheet(short, structural_mode=True), "steel_beam")


@pytest.mark.parametrize("angle", [0, 15])
def test_thin_beam_accepts_two_disjoint_mates_on_one_rail(angle):
    lines = rotate([Line(0, 30, 240, 30), Line(0, 36, 110, 36), Line(240, 36, 130, 36)], angle)
    out = sheet(lines, structural_mode=True)
    assert labels(out, "concrete_beam") == {0, 1, 2}
    assert not labels(out, "steel_beam")
    assert out.index_map == [0, 0, 0, 1, 2]
    assert 1 not in out.line_labels


def test_repeated_tick_groups_survive_interrupted_rails_without_local_ocr():
    lines, expected = [], set()
    for y in (50, 140, 230):
        lines.append(Line(30, y, 105, y))
        expected.update(range(len(lines), len(lines)+4))
        lines += [Line(x, y-12, x, y+12) for x in (40, 49, 81, 90)]
        for side in (y-12, y+12):
            lines += [Line(10, side, 49, side), Line(81, side, 140, side)]
    out = sheet(lines, structural_mode=True)
    assert labels(out, "rebar") == expected
    assert not labels(out, "steel_beam")
    assert not labels(sheet(lines[:9], structural_mode=True), "rebar")


def test_shallow_returns_recovered_from_ink_with_shortened_stem():
    lines = [Line(54, 80, 163, 80)]
    ink = chain((52, 84), (40, 80), (180, 80), (168, 76))
    out = sheet(lines, ink=sheet_ink(ink), structural_mode=True)
    assert labels(out, "rebar") == {-1, 0}
    assert not labels(sheet(lines, ink=sheet_ink(ink[:-1]), structural_mode=True), "rebar")


def test_bent_up_bar_at_intersection_requires_two_tapered_flanks():
    rails = [Line(20, 60, 180, 60), Line(20, 68, 180, 68), Line(100, 20, 100, 110)]
    bends = chain((92, 60), (94, 60), (96, 68), (104, 68), (106, 60), (108, 60))
    out = sheet(rails, ink=sheet_ink(rails+bends, 1), structural_mode=True)
    assert -1 in labels(out, "rebar")
    assert 2 not in labels(out, "rebar")
    vertical = rails + [Line(96, 60, 96, 68), Line(104, 60, 104, 68)]
    assert not labels(sheet(rails, ink=sheet_ink(vertical, 1), structural_mode=True), "rebar")


def test_repeated_column_rims_at_protected_grid_intersections():
    axes = [Line(10, 90, 470, 90)] + [Line(x, 20, x, 160) for x in (80, 180, 280, 380)]
    rims = [s for x in (80, 180, 280, 380) for s in box(x-8, 82, 16, 16)]
    out = sheet(axes, ink=sheet_ink(axes+rims, 1), structural_mode=True,
                blocked_line_indices=set(range(5)))
    assert len(out.column_nodes) == 4
    assert labels(out, "concrete_column") == {-1}


def test_provisional_grid_pair_requires_direct_beam_evidence():
    lines = [Line(20, y, 1320, y, semantic="grid") for y in (50, 80)]
    out = sheet(lines, structural_mode=True, beam_overlap_candidates={0, 1})
    assert not out.line_labels
    named = sheet(lines, texts=[Text(500, 65, "KL2", 12)],
                  structural_mode=True, beam_overlap_candidates={0, 1})
    assert labels(named, "concrete_beam") == {0, 1}


def test_floor_plan_isolated_outlines_and_ring_at_wall_ends_are_not_columns():
    lines = box(40, 40, 24, 44) + [Line(5, 40, 40, 40), Line(5, 84, 40, 84)]
    lines += [Line(200, 35, 270, 35), Line(200, 45, 270, 45)]
    out = sheet(lines, verified_door_count=4, circles=[CirclePrimitive(192, 40, 10)])
    assert not out.column_nodes
    assert not out.circle_labels
    named = sheet(lines, texts=[Text(55, 55, "KZ2", 10)], verified_door_count=4)
    assert labels(named, "concrete_column") == set(range(4))


def test_repeated_floor_columns_use_outer_edges_across_offset_axes():
    xs = range(40, 600, 90)
    axes = [Line(5, 85, 680, 85)] + [Line(x+19, 10, x+19, 180) for x in xs]
    rims = [s for x in xs for s in box(x, 66, 24, 24)]
    ink = sheet_ink(axes + rims + box(730, 30, 34, 34), 1)
    out = sheet(axes, ink=ink, verified_door_count=6, blocked_line_indices=set(range(len(axes))))
    assert len(out.column_nodes) == len(xs)
    assert labels(out, "concrete_column") == {-1}
    assert all(abs(y-78) <= 1 and abs(r-12) <= 1 for _, y, r in out.column_nodes)


def test_steel_web_must_contact_both_flanges():
    flanges = [Line(10, 20, 70, 20), Line(10, 52, 70, 52)]
    miss = sheet(flanges + [Line(37, 24, 37, 56)], structural_mode=True)
    assert not labels(miss, "steel_column")
    section = sheet(flanges + [Line(40, 20, 40, 52)], structural_mode=True)
    assert labels(section, "steel_column") == {0, 1, 2}


def test_partial_diagonal_verifies_entire_chord_and_respects_elevator():
    rim = [Line(10, y, 350, y) for y in (30, 150)] + [Line(x, 30, x, 150) for x in (50, 290)]
    seed = [Line(80, 45, 150, 80)]
    ink = sheet_ink(rim + [Line(50, 30, 290, 150)], 1)
    out = sheet(rim + seed, ink=ink, structural_mode=True)
    assert set(range(5)) <= labels(out, "opening")
    broken = sheet(rim + seed, ink=sheet_ink(rim + seed, 1), structural_mode=True)
    assert not labels(broken, "opening")
    shaft = sheet(rim + seed, ink=ink, structural_mode=True, elevator_boxes=[(50, 30, 290, 150)])
    assert not labels(shaft, "opening")
    crossed = sheet_ink(rim + [Line(50, 30, 290, 150), Line(290, 30, 50, 150)], 1)
    assert -1 in labels(sheet(rim + seed, ink=crossed, structural_mode=True), "opening")


def test_secondary_joists_need_transverse_supports_and_no_close_companion():
    rails = [Line(x, 15, x, 180) for start in range(600, 2400, 120)
             for x in (start, start+8)]
    supports = [Line(5, y, 350, y) for y in (30, 160)]
    spans = [Line(x, 30, x, 160) for x in (45, 90, 135, 210, 218, 405, 450)]
    lines = spans + supports + rails
    out = sheet(lines, ink=sheet_ink(lines, 1), structural_mode=True)
    assert labels(out, "steel_beam") == {0, 1, 2}
    assert {3, 4} <= labels(out, "concrete_beam")
    assert not labels(sheet(lines, ink=sheet_ink(lines, 1)), "steel_beam")


def test_hollow_section_at_merged_beam_ends_needs_closed_ink():
    rails = [Line(x, 20, x, 180) for start in range(600, 2400, 120)
             for x in (start, start+22)]
    ends = [Line(10, y, 150, y) for y in (60, 82)] + [Line(x, 105, x, 185) for x in (168, 190)]
    outline = box(150, 45, 60, 60)
    lines = rails+ends
    full = sheet(lines, ink=sheet_ink(lines+outline, 1))
    assert -1 in labels(full, "concrete_column")
    broken = sheet(lines, ink=sheet_ink(lines+outline[1:], 1))
    assert not labels(broken, "concrete_column")


def test_arc_can_have_only_one_vector_rail_on_a_framing_sheet():
    rails = [Line(x, 15, x, 180) for start in range(600, 2400, 120)
             for x in (start, start+8)]
    arc = ArcPrimitive(180, 60, 60, 60, 0, 1, 120, 120, 120, 60)
    def quarter(r):
        return chain(*[(120+r*math.cos(t), 60+r*math.sin(t)) for t in np.linspace(0, math.pi/2, 40)])
    ink = sheet_ink(rails + quarter(60) + quarter(68))
    out = sheet(rails, ink=ink, arcs=[arc], structural_mode=True)
    assert out.arc_labels == {0: "concrete_beam"}
    empty = sheet(rails, ink=sheet_ink(rails+quarter(60)), arcs=[arc], structural_mode=True)
    assert not empty.arc_labels
