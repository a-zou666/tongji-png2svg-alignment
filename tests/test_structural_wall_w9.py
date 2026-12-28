"""Structural wall evidence and exclusions on synthetic drawings."""

from itertools import pairwise
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg import semantics
from png2svg import semantics_structural as structural
from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from png2svg.semantics_walls_glass import detect_walls_and_glass


def _pier(x, y, length=90):
    return [
        LinePrimitive(x, y, x + length, y),
        LinePrimitive(x, y + 12, x + length, y + 12),
        LinePrimitive(x, y, x, y + 12),
        LinePrimitive(x + length, y, x + length, y + 12),
    ]


def _render(lines):
    image = Image.new("L", (400, 400), 255)
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill=0, width=round(line.stroke_width))
    gray = np.asarray(image)
    ink = gray == 0
    return PreprocessArtifacts(
        width=400, height=400, gray=gray, rgb=np.asarray(image.convert("RGB")),
        ink_mask=ink, graphic_mask=ink, text_mask=np.zeros_like(ink), glyph_components=[],
    )


def test_full_structural_sheet_keeps_closed_piers_and_reinforced_core_faces(monkeypatch):
    profile = SimpleNamespace(
        structural_mode=True, mode="structural", is_full_sheet=True, domain_type="colorful_or_thick_cad",
        beam_label_count=0, foundation_label_count=0, rebar_spec_count=0, arch_evidence=0.0,
    )
    monkeypatch.setattr(semantics, "profile_drawing", lambda *args, **kwargs: profile)
    context = DrawingContext(problem_id="structural-walls", width=400, height=400, discipline="structural")
    piers = [edge for y in (40, 180, 320) for edge in _pier(255, y)]
    cores = []
    for y in (40, 110, 180, 250, 320):
        edges = _pier(50, y, length=160)
        edges[0].stroke_width = 2
        edges[1].stroke_width = 4
        cores.extend(edges)
    # Only the free face survives vectorization. The raster supplies the
    # reinforced opposite face and both returns.
    lines = cores[::4] + piers
    out, _, _ = semantics.classify_semantics(
        lines, [], [], [], context, artifacts=_render(cores + piers), enable_primitive_ml=False,
    )
    assert [line.semantic for line in out] == ["wall"] * len(lines)


@pytest.mark.parametrize("with_raster", [False, True])
@pytest.mark.parametrize("parking, expected", [
    ((200, 200, 320, 240), set(range(12))),
    ((20, 200, 320, 240), set()),
])
def test_parking_outlines_cannot_supply_evidence_for_three_closed_piers(parking, expected, with_raster):
    lines = _pier(50, 70) + _pier(220, 70) + _pier(50, 210) + _pier(220, 210)
    result = detect_walls_and_glass(
        lines, [], [], [], None, _render(lines) if with_raster else None,
        structural_mode=True, parking_regions=(parking,),
    )
    assert result.wall_line_indices == expected
    assert {i for i, line in enumerate(result.lines) if line.semantic == "wall"} == expected


def test_explicit_structural_glazing_does_not_claim_an_open_beam_pair_as_wall():
    rails = [LinePrimitive(50, y, 220, y) for y in (50, 54, 58, 62, 220, 232)]
    result = detect_walls_and_glass(
        rails, [], [], [TextPrimitive(55, 80, "GLAZING", 12)], None, _render(rails),
        analysis_mode="structural",
    )
    assert result.glass_line_indices == {0, 1, 2, 3}
    assert not result.wall_line_indices


def test_closed_caps_keep_first_match_and_exclude_open_continued_and_solid_rails():
    lines = _pier(61, 60) + [LinePrimitive(64, 60, 64, 72)]
    lines += _pier(61, 140)[:2]
    lines += _pier(61, 220) + [LinePrimitive(30, 220, 80, 220)]
    lines += _pier(61, 300)
    artifacts = _render(lines)
    artifacts.ink_mask[300:313, 61:152] = True
    d = structural._Drawing(lines, [], None, artifacts, None, None, True, 0)
    # Both left caps qualify, in different grid cells and reverse ID order.
    segments = d.segs.copy()
    segments[2], segments[4] = segments[4], segments[2]
    assert structural._closed_cap_wall_edges(segments, d.mask) == {0, 1, 4, 3}
    assert structural._closed_cap_wall_edges(segments, d.mask, blocked={4}) == {0, 1, 2, 3}


def test_long_tilted_continuation_can_cross_the_cap_in_another_grid_cell():
    # The line midpoint is on the first rail, but its height at x=128
    # differs by almost 90 pixels. The original midpoint test rejects the wall.
    lines = _pier(128, 112) + [LinePrimitive(120, 202, 2520, 22)]
    assert not structural.find_closed_cap_wall_edges(lines)
    assert structural.find_closed_cap_wall_edges(lines, blocked_line_indices={4}) == set(range(4))


def test_closed_cap_wall_edges_on_1600_segments(capsys):
    lines = [line for row in range(20) for col in range(20)
             for line in _pier(192 * col, 128 * row)]
    start = perf_counter()
    edges = structural.find_closed_cap_wall_edges(lines)
    elapsed = perf_counter() - start
    with capsys.disabled():
        print(f"\nClosed caps, {len(lines)} segments: {elapsed:.4f}s")
    assert edges == set(range(1600))
    assert elapsed < 1.0


def test_filled_disk_radii_match_clipped_fractional_disks():
    center = complex(5.75, 23.5)
    yy, xx = np.indices((32, 36))
    distance = np.hypot(xx - center.real, yy - center.imag)
    d = SimpleNamespace(mask=distance <= 10, k=.85)
    radii = np.arange(8 * d.k, 24 * d.k + .25 * d.k, .5 * d.k)
    expected = [r for r in radii if d.mask[distance <= r].mean() >= .70]
    assert 0 < len(expected) < len(radii)
    assert list(structural._filled_disk_radii(d, center, radii)) == expected


def test_filled_column_among_576_grid_and_hollow_intersections(monkeypatch, capsys):
    size = 24 * 64
    coords = range(32, size, 64)
    lines = [LinePrimitive(0, y, size - 1, y) for y in coords]
    lines += [LinePrimitive(x, 0, x, size - 1) for x in coords]
    # This spur adds a duplicate exactly 3 pixels away in the next bucket.
    lines.append(LinePrimitive(35, 32, 35, 38))
    y, x = np.ogrid[-32:32, -32:32]
    r2 = x*x + y*y
    # All crossings pass the initial 9x9 ink check, including the hollow ones.
    cross = (abs(x) <= 1) | (abs(y) <= 1)
    ring = (9**2 <= r2) & (r2 <= 11**2)
    mask = np.tile(np.hstack((cross, cross | ring)), (24, 12))
    mask[:64, :64] |= r2 <= 10**2
    artifacts = PreprocessArtifacts(size, size, None, None, mask, None, None, [])
    d = structural._Drawing(lines, [], None, artifacts, None, None, True, 0)
    measured = []
    disk_metrics = structural._disk_metrics

    def record_metrics(drawing, center, radius):
        measured.append((center, radius))
        return disk_metrics(drawing, center, radius)

    monkeypatch.setattr(structural, "_disk_metrics", record_metrics)
    start = perf_counter()
    accepted = structural._recover_filled_columns(d, [], [], set())
    elapsed = perf_counter() - start
    with capsys.disabled():
        print(f"\nFilled columns, {len(coords)**2} intersections: {elapsed:.4f}s")
    center = complex(32, 32)
    assert measured == [(center, r) for r in np.arange(8, 24.25, .5)
                        if mask[:64, :64][r2 <= r*r].mean() >= .70]
    assert accepted == [(center, 8.5)]
    assert d.result.suppressed_line_indices == {len(lines) - 1}
    assert elapsed < 1.0


def test_foundation_tag_blocks_only_inferred_steel_singles():
    lines = [LinePrimitive(50, 80, 200, 80)]
    supports = [(50+80j, 8), (200+80j, 8)]

    def classify(texts, footing=False):
        d = structural._Drawing(lines, texts, None, None, None, None, True, 0)
        d.footing_plan = footing
        structural._beams(d, [], set(), supports, set(), {})
        return d.materialize().line_labels

    foundation = TextPrimitive(50, 140, "JC1", 10)
    beam = TextPrimitive(100, 75, "GL1", 10)
    assert classify([]) == {0: "steel_beam"}
    assert classify([foundation]) == {}
    assert classify([foundation], footing=True) == {}
    assert classify([foundation, beam], footing=True) == {0: "steel_beam"}


@pytest.mark.parametrize("confidence, expected", [(1., {}), (.65, {0: "steel_beam"})])
def test_framing_needs_no_confirmed_foundation_context(monkeypatch, confidence, expected):
    lines = [LinePrimitive(50, 80, 200, 80)]
    texts = [TextPrimitive(50, 140, "JC1", 10, confidence=confidence)]
    d = structural._Drawing(lines, texts, None, _render(lines), None, None, True, 0)
    d.full = True
    structural._footings(d, [], [], set())

    def framing(*args):
        assert expected, "A foundation sheet must skip the joist pass"
        return set(), {0}, ()

    monkeypatch.setattr(structural, "_framing_spans", framing)
    structural._beams(d, [], set(), [], set(), {})
    assert d.materialize().line_labels == expected


@pytest.mark.parametrize("with_raster", [False, True])
def test_rectangular_grid_columns_survive_but_long_hollow_bays_do_not(monkeypatch, with_raster):
    artifacts = _render([]) if with_raster else None
    d = structural._Drawing([], [], None, artifacts, None, None, True, 0)
    grid = [structural._Box(complex(100, y), 1+0j, width, 20, [])
            for y, width in ((40, 27), (100, 44), (160, 50), (220, 60))]
    solid = structural._Box(100+280j, 1+0j, 60, 20, [], solid=True)
    monkeypatch.setattr(structural, "_grid_columns", lambda drawing: grid + [solid])
    expected = [*grid[:2], solid]
    if with_raster:
        artifacts.ink_mask[210:231, 70:131] = True
        expected.append(grid[3])
    assert structural._columns(d, [], set(), []) == dict.fromkeys(expected, "concrete_column")


@pytest.mark.parametrize("last_x, expected", [(200, []), (205, []), (300, [100, 200, 300])])
def test_round_column_row_requires_three_distinct_centers(last_x, expected):
    circles = [CirclePrimitive(x, 100, 10) for x in (100, 200, last_x)]
    d = structural._Drawing([], [], None, None, None, None, False, 0)
    nodes, _ = structural._round_columns(d, [], circles, set())
    assert nodes == [(complex(x, 100), 10) for x in expected]
    assert d.result.circle_labels == dict.fromkeys(range(len(expected)), "concrete_column")


def test_near_duplicate_round_peers_cannot_supply_grid_spacing():
    lines = [LinePrimitive(20, 100, 180, 100), LinePrimitive(100, 20, 100, 180)]
    d = structural._Drawing(lines, [], None, None, None, None, False, 0)
    shapes = [(complex(x, 100), 10, (), i) for i, x in enumerate((100, 200, 205))]
    assert not structural._round_grid_support(d, 100+100j, 10, shapes)


@pytest.mark.parametrize("full", [False, True])
def test_single_round_column_crossing_needs_measured_spacing_only_on_full_sheets(full):
    lines = [LinePrimitive(20, 100, 180, 100), LinePrimitive(100, 20, 100, 180)]
    circles = [CirclePrimitive(100, 100, 10), CirclePrimitive(220, 220, 10)]
    d = structural._Drawing(lines, [], None, None, {0, 1}, None, False, 0)
    d.full = full
    structural._round_columns(d, [], circles, set())
    assert d.result.circle_labels == ({} if full else {0: "concrete_column"})


def test_crop_round_column_requires_real_contacts_and_respects_protection():
    walls = [LinePrimitive(10, 100, 90, 100), LinePrimitive(110, 100, 190, 100),
             LinePrimitive(100, 110, 100, 190)]
    tangents = [LinePrimitive(75, y, 125, y) for y in (90, 110)]
    tangents += [LinePrimitive(x, 75, x, 125) for x in (90, 110)]

    def labels(lines, semantic=None, **kwargs):
        circle = CirclePrimitive(100, 100, 10, semantic=semantic)
        return structural.detect_structural_and_openings(
            lines, [], [circle], [], None, **kwargs,
        ).circle_labels

    assert labels(walls) == {0: "concrete_column"}
    assert not labels(walls[:2])
    assert not labels(tangents)
    assert not labels([])
    assert not labels(walls, semantic="drain")
    assert not labels(walls, protected_regions=((85, 85, 115, 115, "table"),))


def test_short_interior_arc_allows_disk_recovery_only_on_measured_grid():
    y, x = np.ogrid[:160, :160]
    mask = (x-80)**2 + (y-80)**2 <= 10**2
    mask |= (abs(x-80) <= 1) | (abs(y-80) <= 1)
    artifacts = PreprocessArtifacts(160, 160, None, None, mask, None, None, [])
    axes = [LinePrimitive(0, 80, 160, 80), LinePrimitive(80, 0, 80, 160)]
    grid = axes + [LinePrimitive(120, 0, 120, 160)]

    def recover(lines, span):
        d = structural._Drawing(lines, [], None, artifacts, None, None, True, 0)
        d.full = True
        arc = structural._Arc(0, 81+80j, 6, 0, span)
        return structural._recover_filled_columns(d, [arc], [], set())

    assert len(recover(grid, np.pi/3)) == 1
    assert not recover(axes, np.pi/3)
    assert not recover(grid, np.pi)


def _quarter_disk(solid=True):
    y, x = np.ogrid[:160, :160]
    distance = (x-80)**2 + (y-80)**2
    mask = (distance <= 10**2) & (solid | (distance >= 8**2))
    mask |= (abs(x-80) <= 1) | (abs(y-80) <= 1)
    artifacts = PreprocessArtifacts(160, 160, None, None, mask, None, None, [])
    axes = [LinePrimitive(0, 80, 160, 80), LinePrimitive(80, 0, 80, 160)]
    rim = [(90, 80), (80, 90), (70, 80), (80, 70)]
    arcs = [ArcPrimitive(*a, 10, 10, 0, 1, *b, 80, 80)
            for a, b in zip(rim, rim[1:] + rim[:1])]
    return axes, arcs, artifacts


def test_filled_column_ignores_only_its_own_free_quarter_arcs():
    axes, arcs, artifacts = _quarter_disk()

    def recover(circles=(), **kwargs):
        return structural.detect_structural_and_openings(
            axes, arcs, circles, [], None, artifacts=artifacts, **kwargs,
        ).recovered_circles

    [(circle, label)] = recover()
    assert (circle.cx, circle.cy, circle.r, label) == (80, 80, 8.5, "concrete_column")
    assert not recover([CirclePrimitive(80, 80, 3, semantic="drain")])
    assert not recover([CirclePrimitive(94, 80, 8)])
    assert not recover(protected_regions=((70, 70, 90, 90, "table"),))
    arcs[0].semantic = "drain"
    assert not recover()


def test_hollow_quarter_ring_needs_a_closed_rim_on_two_grid_axes():
    axes, arcs, artifacts = _quarter_disk(solid=False)

    def classify():
        return structural.detect_structural_and_openings(
            axes, arcs, [], [], None, artifacts=artifacts, blocked_line_indices={0, 1},
        )

    assert not classify().arc_labels
    for line in axes:
        line.semantic = "grid"
    result = classify()
    assert result.arc_labels == dict.fromkeys(range(4), "concrete_column")
    assert not result.recovered_circles
    arcs.pop()
    assert not classify().arc_labels


@pytest.mark.parametrize("word", ["XZGKZ1", "XZGK21"])
def test_adjacent_steel_tag_wins_over_single_letter_box_glyphs(word):
    box = [LinePrimitive(80, y, 93, y) for y in (80, 93)]
    box += [LinePrimitive(x, 80, x, 93) for x in (80, 93)]
    glyphs = tuple((c, 97+6*i, 71, 12, 0) for i, c in enumerate("XZGKZ1"))
    texts = [TextPrimitive(97, 71, word, 12, glyph_placements=glyphs),
             TextPrimitive(82, 85, "L", 8), TextPrimitive(89, 92, "J", 8)]
    result = structural.detect_structural_and_openings(
        box, [], [], texts, None, artifacts=_render(box), structural_mode=True,
    )
    assert result.line_labels == dict.fromkeys(range(4), "steel_column")


def test_steel_beam_on_grid_does_not_change_distant_column_material():
    lines = [LinePrimitive(20, 80, 320, 80, semantic="grid")]
    d = structural._Drawing(lines, [TextPrimitive(45, 75, "GL1", 10)], None, None, None, None, True, 0)
    column = structural._Box(328+80j, 1+0j, 16, 16, [])
    columns = {column: "concrete_column"}
    structural._beams(d, [], set(), [], {0}, columns)
    assert d.materialize().line_labels == {0: "steel_beam"}
    assert columns[column] == "concrete_column"


@pytest.mark.parametrize("with_raster", [True, False])
def test_unlabelled_mixed_plan_leaves_glazing_free_and_keeps_interior_beam(with_raster):
    rails = [LinePrimitive(50, y, 250, y) for y in (50, 60, 70, 180, 192)]
    result = structural.detect_structural_and_openings(
        rails, [], [], [], None, artifacts=_render(rails) if with_raster else None,
        analysis_mode="hybrid", structural_mode=False,
    )
    assert result.line_labels == {3: "concrete_beam", 4: "concrete_beam"}


def test_mixed_plan_keeps_exterior_pair_free_unless_named():
    rails = [LinePrimitive(50, y, 250, y) for y in (50, 62, 180, 192)]
    nodes = [(complex(x, y), 12) for x in (50, 250) for y in (75, 186)]

    def labels(texts):
        d = structural._Drawing(rails, texts, None, None, None, None, False, 0, analysis_mode="hybrid")
        structural._beams(d, list(structural._beam_pairs(d)), set(), nodes, set(), {})
        return d.materialize().line_labels

    assert labels([]) == {3: "concrete_beam", 2: "concrete_beam"}
    assert labels([TextPrimitive(120, 56, "KL2", 12)]) == dict.fromkeys(range(4), "concrete_beam")


@pytest.mark.parametrize("material", ["concrete_beam", "steel_beam"])
@pytest.mark.parametrize("fragmented", [False, True])
def test_outer_beam_owns_continuous_flush_column_face(material, fragmented):
    outside = ([LinePrimitive(30, 40, 192, 40), LinePrimitive(360, 40, 192, 40)]
               if fragmented else [LinePrimitive(30, 40, 360, 40)])
    inner = [LinePrimitive(42, 52, 180, 52), LinePrimitive(348, 52, 204, 52)]
    if material == "steel_beam":
        for line in inner:
            line.semantic = material
    returns = [LinePrimitive(x, 40, x, 200) for x in (30, 360)]
    pier = [LinePrimitive(x, 40, x, 64) for x in (180, 204)] + [LinePrimitive(180, 64, 204, 64)]
    lines = outside + inner + returns + pier
    result = structural.detect_structural_and_openings(lines, [], [], [], None, structural_mode=True)
    outer = [(s.x1, s.y1, s.x2, s.y2, result.line_labels.get(i))
             for i, s in enumerate(result.lines) if result.index_map[i] < len(outside)]
    assert len(outer) == 1
    x1, y1, x2, y2, label = outer[0]
    assert sorted((x1, x2)) == [30, 360] and y1 == y2 == 40 and label == material
    assert result.column_nodes == [(192, 52, 12)]
    assert all(result.line_labels[i] == material for i in (1, 2))
    assert all(result.line_labels[i].endswith("_column") for i in range(len(result.lines)-3, len(result.lines)))


@pytest.mark.parametrize("paired_return, gap, ink, joined", [
    (False, 0, False, False), (True, 0, False, True),
    (True, 3, False, False), (True, 3, True, True),
])
def test_inner_frame_face_crosses_outer_seam_but_needs_a_return_to_absorb_tip(
        paired_return, gap, ink, joined):
    lines = [LinePrimitive(20, 30, 162, 30), LinePrimitive(162, 30, 380, 30),
             LinePrimitive(32, 42, 175, 42), LinePrimitive(192, 42, 368, 42),
             LinePrimitive(20, 30, 20, 230), LinePrimitive(380, 30, 380, 230),
             LinePrimitive(175+gap, 42, 182, 43)]
    if paired_return:
        lines += [LinePrimitive(x, 43, x, 230) for x in (182, 194)]
    raster = _render(lines + ([LinePrimitive(175, 42, 175+gap, 42)] if ink else []))
    d = structural._Drawing(lines, [], None, raster, None, None, True, 0)
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    assert [(s.x1, s.x2, result.line_labels.get(i)) for i, s in enumerate(result.lines)
            if result.index_map[i] == 2] == [(32, 182 if joined else 175, "concrete_beam")]
    assert (6 in result.index_map) == (not joined)


@pytest.mark.parametrize("split_outer", [False, True])
@pytest.mark.parametrize("gap, raster, blocked, joined", [
    (3, True, False, True), (3, False, False, False),
    (3, True, True, False), (5, True, False, False),
])
def test_reversed_vertical_frame_tip_preserves_source_ownership(split_outer, gap, raster, blocked, joined):
    lines = [LinePrimitive(50, 158 if split_outer else 380, 50, 20),
             LinePrimitive(50, 20, 250, 20),
             LinePrimitive(62, 173, 62, 32), LinePrimitive(62, 368, 62, 193),
             LinePrimitive(50, 380, 250, 380)]
    if split_outer:
        lines.append(LinePrimitive(50, 380, 50, 158))
    tip = len(lines)
    lines.append(LinePrimitive(63, 181, 62, 173+gap))
    lines += [LinePrimitive(250, y, 63, y) for y in (181, 193)]
    image = _render(lines + [LinePrimitive(62, 173, 62, 173+gap)]) if raster else None
    d = structural._Drawing(lines, [], None, image, {tip} if blocked else set(), None, True, 0)
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    assert result.index_map.count(2) == 1
    i = result.index_map.index(2)
    face = result.lines[i]
    assert (face.x1, face.y1, face.x2, face.y2) == ((63, 181, 62, 32) if joined else (62, 173, 62, 32))
    assert result.line_labels[i] == "concrete_beam"
    assert result.index_map.count(tip) == int(not joined)
    assert (lines[2].x1, lines[2].y1) == (62, 173)


@pytest.mark.parametrize("tip_start, tip_end", [
    ((178, 40.5), (182, 43.5)),  # a diagonal tick crossing the rail
    ((178, 42), (190, 42)),      # total extension exceeds the beam width
])
def test_inked_frame_seam_does_not_swallow_a_tick_or_overshoot(tip_start, tip_end):
    lines = [LinePrimitive(32, 42, 175, 42), LinePrimitive(*tip_start, *tip_end),
             LinePrimitive(*tip_end, tip_end[0], 230)]
    image = _render(lines + [LinePrimitive(175, 42, *tip_start)])
    d = structural._Drawing(lines, [], None, image, None, None, True, 0)
    structural._finish_frame_mate(d, d.segs[0], 12, {2}, lambda s: True, set())
    result = d.materialize()
    assert result.index_map == [0, 1, 2]
    assert result.lines == lines


@pytest.mark.parametrize("return_kind, joined", [
    ("paired", True), ("single", False), ("column", False), ("blocked", False),
])
def test_internal_beam_tip_stops_at_the_verified_return(return_kind, joined):
    lines = [LinePrimitive(30, 160, 200, 160), LinePrimitive(30, 176, 200, 176),
             LinePrimitive(212, 177, 200, 176), LinePrimitive(212, 177, 212, 325)]
    if return_kind != "single":
        lines.append(LinePrimitive(228, 177, 228, 325))
    blocked = {2} if return_kind == "blocked" else set()
    d = structural._Drawing(lines, [], None, _render(lines), blocked, None, True, 0)
    if return_kind == "column":
        d.claim(d.segs[2], "concrete_column")
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    out = d.materialize()
    assert out.index_map.count(2) == int(not joined)
    face = out.lines[out.index_map.index(1)]
    assert (face.x2, face.y2) == ((212, 177) if joined else (200, 176))
    assert out.line_labels[out.index_map.index(1)] == "concrete_beam"
    if return_kind == "column":
        assert out.line_labels[out.index_map.index(2)] == "concrete_column"


@pytest.mark.parametrize("backwards", [True, False])
def test_inked_tip_cannot_cross_a_nearer_beam_face(backwards):
    tip = (186, 42, 178, 42) if backwards else (178, 42, 186, 42)
    lines = [LinePrimitive(32, 42, 175, 42), LinePrimitive(*tip),
             LinePrimitive(186, 42, 186, 230), LinePrimitive(181, 20, 181, 230)]
    image = _render(lines + [LinePrimitive(175, 42, 178, 42)])
    d = structural._Drawing(lines, [], None, image, None, None, True, 0)
    structural._finish_frame_mate(d, d.segs[0], 12, {2, 3}, lambda s: True, set())
    result = d.materialize()
    assert result.index_map == [0, 1, 2, 3]
    assert result.lines == lines


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("support, expected", [
    ("column", 230), ("parallel_ink", 230), ("bare", 206), ("crossing", 206),
])
def test_truncated_pair_finishes_only_to_a_supported_end(backwards, support, expected):
    end = (230, 100, 30, 100) if backwards else (30, 100, 230, 100)
    lines = [LinePrimitive(*end), LinePrimitive(30, 112, 206, 112)]
    if support == "column":
        lines.append(LinePrimitive(230, 90, 230, 130))
    if support == "crossing":
        lines.extend(LinePrimitive(x, 40, x, 240) for x in (206, 218))
    extra = [] if support in ("column", "bare") else [LinePrimitive(206, 112, 230, 112)]
    d = structural._Drawing(lines, [], None, _render(lines + extra), None, None, True, 0)
    if support == "column":
        d.claim(d.segs[2], "concrete_column")
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    assert [sorted((s.x1, s.x2)) for i, s in enumerate(result.lines)
            if result.index_map[i] == 0 and result.line_labels.get(i) == "concrete_beam"] == [[30, expected]]
    if support == "column":
        assert result.line_labels[result.index_map.index(2)] == "concrete_column"


@pytest.mark.parametrize("junction", ["through", "termination", "absent"])
def test_dense_beam_ink_cannot_override_the_near_face_of_a_crossing(monkeypatch, junction):
    rails = [LinePrimitive(20, 70, 260, 70), LinePrimitive(20, 82, 244, 82),
             LinePrimitive(20, 150, 260, 150), LinePrimitive(20, 162, 110, 162),
             LinePrimitive(130, 162, 260, 162)]
    crossing = junction == "through"
    if junction != "absent":
        rails += [LinePrimitive(x, 30 if crossing else 70, x, 120) for x in (244, 256)]
    mask = _render(rails + [LinePrimitive(110, 162, 130, 162)])
    d = structural._Drawing(rails, [], None, mask, None, None, True, 0)
    d.full = True
    monkeypatch.setattr(structural, "_framing_spans", lambda *args: ({0, 2}, set(), ()))
    supports, _, _ = structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    assert {width for _, width in supports} == {12}
    out = d.materialize()
    spans = [(out.index_map[i], l.x1, l.x2) for i, l in enumerate(out.lines)
             if out.index_map[i] in (0, 2) and out.line_labels.get(i) == "concrete_beam"]
    assert spans == [(0, 20, 244 if crossing else 260), (2, 20, 260)]
    if crossing:
        assert [(l.x1, l.x2) for i, l in enumerate(out.lines)
                if out.index_map[i] == 0 and i not in out.line_labels] == [(244, 260)]


@pytest.mark.parametrize("gap, ink", [(0, True), (6, True), (6, False)])
def test_split_column_face_joins_only_over_verified_ink(gap, ink):
    top = [LinePrimitive(80, 80, 100, 81), LinePrimitive(120, 80, 100+gap, 81)]
    sides = [LinePrimitive(120, 80, 120, 120), LinePrimitive(80, 120, 120, 120),
             LinePrimitive(80, 80, 80, 120)]
    image = _render(top + sides + ([LinePrimitive(80, 80, 120, 80)] if ink else []))
    out = structural.detect_structural_and_openings(
        top + sides, [], [], [TextPrimitive(95, 100, "KZ-3", 10)], None, image,
        analysis_mode="structural",
    )
    assert out.column_nodes == [(100, 100, 20)]
    assert out.index_map == ([0, 2, 3, 4] if ink else [0, 1, 2, 3, 4])
    assert out.line_labels == dict.fromkeys(range(len(out.lines)), "concrete_column")
    if ink:
        assert out.lines[0] == LinePrimitive(80, 80, 120, 80)
    else:
        assert out.lines[:2] == top


@pytest.mark.parametrize("supported", [True, False])
def test_outer_rail_keeps_repeated_column_faces_only_at_supported_beam_ends(supported):
    lines = [LinePrimitive(40, 20, 40, 380), LinePrimitive(52, 32, 52, 200),
             LinePrimitive(52, 214, 52, 368)]
    lines += [LinePrimitive(40, y, 180, y) for y in (20, 380)]
    levels = (70, 150, 280)
    lines += [LinePrimitive(40, y+dy, 180, y+dy) for y in levels for dy in (0, 12)]
    d = structural._Drawing(lines, [], None, _render(lines), None, None, True, 0)
    columns = {structural._Box(complex(190, y+6), 1+0j, 20, 20, []): "concrete_column"
               for y in levels} if supported else {}
    nodes = [(b.center, b.long/2) for b in columns]
    structural._beams(d, list(structural._beam_pairs(d)), set(), nodes, set(), columns)
    result = d.materialize()
    faces = [(s.y1, s.y2) for i, s in enumerate(result.lines)
             if result.index_map[i] == 0 and result.line_labels.get(i) == "concrete_column"]
    assert faces == ([(y, y+12) for y in levels] if supported else [])
    assert all(i in result.line_labels for i, j in enumerate(result.index_map) if j == 0)
    assert len(nodes) == (6 if supported else 0)


@pytest.mark.parametrize("with_ink", [False, True])
def test_repeated_frame_columns_keep_their_faces_and_complete_corner_spans(with_ink):
    lines = [LinePrimitive(40, 20, 40, 380), LinePrimitive(52, 32, 52, 140),
             LinePrimitive(52, 152, 52, 302), LinePrimitive(52, 314, 52, 368)]
    lines += [LinePrimitive(40, y, 180, y) for y in (20, 380)]
    raster = _render(lines if with_ink else lines[:3] + lines[4:])
    d = structural._Drawing(lines, [], None, raster, {3}, None, True, 0)
    for y in (140, 302):
        d.claim(d.segs[0], "concrete_column", complex(40, y), complex(40, y+12))
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    outer = [(s.y1, s.y2, result.line_labels.get(i)) for i, s in enumerate(result.lines)
             if result.index_map[i] == 0]
    assert [(a, b) for a, b, k in outer if k == "concrete_column"] == [(140, 152), (302, 314)]
    if with_ink:
        assert outer == [
            (20, 140, "concrete_beam"), (140, 152, "concrete_column"),
            (152, 302, "concrete_beam"), (302, 314, "concrete_column"),
            (314, 380, "concrete_beam"),
        ]
    else:
        assert outer[-1] == (314, 380, None)
    assert all(i not in result.line_labels for i, j in enumerate(result.index_map) if j == 3)


@pytest.mark.parametrize("modulus", [8, 70])
@pytest.mark.parametrize("with_raster", [True, False])
def test_empty_square_bay_at_grid_crossing_leaves_four_through_sides_to_beams(with_raster, modulus):
    offsets = (50, 62, 116, 128, 182, 194)
    rails = [LinePrimitive(10, y, 240, y) for y in offsets]
    rails += [LinePrimitive(x, 10, x, 240) for x in offsets]
    axes = [LinePrimitive(10, 89, 240, 89, semantic="grid"),
            LinePrimitive(89, 10, 89, 240, semantic="grid")]
    lines = rails + axes
    frames = SimpleNamespace(scale=SimpleNamespace(geometry_factor=1., col_size_range=(modulus, modulus)))
    result = structural.detect_structural_and_openings(
        lines, [], [], [], frames, _render(lines) if with_raster else None,
        structural_mode=True, blocked_line_indices={12, 13},
    )
    assert result.column_nodes == []
    assert result.index_map == list(range(len(lines)))
    assert result.line_labels == dict.fromkeys(range(len(rails)), "concrete_beam")


@pytest.mark.parametrize("start", [5, 10, 13])
@pytest.mark.parametrize("vertical", [True, False])
def test_edge_axis_rings_with_radial_leaders_cannot_vote_as_round_columns(vertical, start):
    circles = []
    leaders = []
    for pos in (75, 175, 275):
        x, y = (pos, 15) if vertical else (385, pos)
        dx, dy = (0, 1) if vertical else (-1, 0)
        circles.append(CirclePrimitive(x, y, 10))
        leaders.append(LinePrimitive(x+start*dx, y+start*dy, x+180*dx, y+180*dy, semantic="grid"))
    result = structural.detect_structural_and_openings(
        leaders, [], circles, [], None, _render(leaders),
        structural_mode=True, blocked_line_indices=set(range(3)),
    )
    assert not result.circle_labels
    assert not result.column_nodes
    assert not result.recovered_circles


@pytest.mark.parametrize("semantic, blocked", [("table", set()), ("drain", set()), (None, {0})])
def test_reserved_ring_cannot_vote_through_an_overlapping_pair_of_arcs(semantic, blocked):
    circles = [CirclePrimitive(60, 80, 10, semantic=semantic),
               CirclePrimitive(160, 80, 10), CirclePrimitive(260, 80, 10)]
    arcs = [ArcPrimitive(x1, 80, 10, 10, 0, 1, x2, 80) for x1, x2 in [(50, 70), (70, 50)]]
    result = structural.detect_structural_and_openings(
        [], arcs, circles, [], None, blocked_circle_indices=blocked, analysis_mode="structural",
    )
    assert not result.arc_labels
    assert not result.circle_labels
    assert not result.column_nodes


def test_unsplit_bubble_diameter_does_not_establish_a_column_row():
    circles = [CirclePrimitive(14, y, 10) for y in (60, 160, 260)]
    lines = [LinePrimitive(14, 50, 14, 70, semantic="grid")]
    result = structural.detect_structural_and_openings(
        lines, [], circles, [], None, blocked_line_indices={0}, analysis_mode="structural",
    )
    assert not result.circle_labels
    assert not result.column_nodes


@pytest.mark.parametrize("mode", ["architectural", "hybrid", "structural"])
@pytest.mark.parametrize("seats", ["backs", "arcs"])
def test_unlabelled_seated_circle_cannot_seed_a_column_row(mode, seats):
    circles = [CirclePrimitive(x, 130, 24) for x in (90, 200, 310)]
    lines, arcs = [], []
    for direction in (1, -1, 1j, -1j):
        center = 200+130j + 36*direction
        a, b = center-6j*direction, center+6j*direction
        if seats == "backs":
            lines.append(LinePrimitive(a.real, a.imag, b.real, b.imag))
        else:
            arcs.append(ArcPrimitive(a.real, a.imag, 6, 6, 0, 1, b.real, b.imag))
    result = structural.detect_structural_and_openings(
        lines, arcs, circles, [], None, analysis_mode=mode,
    )
    assert not result.circle_labels
    assert not result.column_nodes
    assert not result.arc_labels


def test_parallel_strokes_through_a_crop_cannot_supply_three_independent_contacts():
    lines = [LinePrimitive(20, y, 200, y) for y in (96, 100, 104)]
    result = structural.detect_structural_and_openings(
        lines, [], [CirclePrimitive(100, 100, 12)], [], None, analysis_mode="hybrid",
    )
    assert not result.circle_labels
    assert not result.column_nodes


@pytest.mark.parametrize("evidence", ["number", "filled", "two_backs"])
def test_short_tangents_keep_numbered_and_filled_columns(evidence):
    circles = [CirclePrimitive(x, 130, 24) for x in (90, 200, 310)]
    strokes = [LinePrimitive(x, 124, x, 136) for x in (164, 236)]
    if evidence != "two_backs":
        strokes.extend(LinePrimitive(194, y, 206, y) for y in (94, 166))
    texts = [TextPrimitive(217, 155, "KZ4", 10)] if evidence == "number" else []
    image = _render(strokes)
    if evidence == "filled":
        y, x = np.ogrid[:400, :400]
        image.ink_mask[(x-200)**2 + (y-130)**2 <= 24**2] = True
    result = structural.detect_structural_and_openings(
        strokes, [], circles, texts, None, image, analysis_mode="structural",
    )
    assert result.circle_labels == dict.fromkeys(range(3), "concrete_column")
    assert result.column_nodes == [(c.cx, c.cy, c.r) for c in circles]


def test_round_column_with_opposed_contacts_survives_leader_filter():
    lines = [LinePrimitive(95, 100, 20, 100), LinePrimitive(105, 100, 180, 100)]
    d = structural._Drawing(lines, [], None, None, None, None, True, 0)
    assert not structural._axis_ring(d, 100+100j, 10)


@pytest.mark.parametrize("bearing", [False, True])
def test_mixed_curtain_pier_needs_transverse_support_and_preserves_glazing(bearing):
    lines = [LinePrimitive(100, 20, 100, 380)]
    lines += [LinePrimitive(x, y, x, y+120) for y in (50, 225) for x in (110, 120)]
    lines += [LinePrimitive(100, y, 150, y) for y in (170, 225)]
    if bearing:
        lines += [LinePrimitive(20, y, 100, y) for y in (188, 205)]
    d = structural._Drawing(lines, [], None, _render(lines), None, None, False, 0, analysis_mode="hybrid")
    d.claim(d.segs[0], "concrete_column", 100+20j, 100+50j)
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    faces = [(line.y1, line.y2) for i, line in enumerate(result.lines)
             if result.index_map[i] == 0 and result.line_labels.get(i) == "concrete_column"]
    assert faces == ([(20, 50), (170, 225)] if bearing else [(20, 50)])
    assert not any(result.line_labels.get(i) for i, j in enumerate(result.index_map) if 1 <= j <= 4)


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("evidence", ["ink", "missing", "blocked", "column", "single"])
def test_clipped_inner_corner_needs_two_clear_inked_returns(backwards, evidence):
    faces = [(25, 80, 175, 80), (25, 100, 175, 100),
             (180, 105, 180, 300), (200, 105, 200, 300)]
    if evidence == "single":
        faces.pop()
    lines = [LinePrimitive(c, e, a, b) if backwards else LinePrimitive(a, b, c, e)
             for a, b, c, e in faces]
    if evidence == "column":
        lines.append(LinePrimitive(177, 90, 177, 115))
    extra = [LinePrimitive(175, 100, 180, 100)]
    if evidence != "missing":
        extra.append(LinePrimitive(180, 100, 180, 105))
    blocked = {2} if evidence == "blocked" else set()
    d = structural._Drawing(lines, [], None, _render(lines + extra), blocked, None, True, 0)
    if evidence == "column":
        d.claim(d.segs[-1], "concrete_column")
    structural._beams(d, list(structural._beam_pairs(d)), set(), [], set(), {})
    result = d.materialize()
    assert result.index_map == list(range(len(lines)))
    assert result.line_labels[1] == "concrete_beam"
    first, second = result.lines[1:3]
    if evidence == "ink":
        assert result.line_labels[2] == "concrete_beam"
        assert max(first.x1, first.x2) == min(second.x1, second.x2) == 180
        assert min(second.y1, second.y2) == max(first.y1, first.y2) == 100
        assert first != lines[1] and second != lines[2]
    else:
        assert [first, second] == lines[1:3]


@pytest.mark.parametrize("tip, stop", [
    ((176.2, 42, 188, 42), None),  # touching, but total extension exceeds the width
    ((176, 41, 179, 43.5), None),  # touching diagonal tick
    ((178, 42, 186, 42), 176),    # column in the seam
    ((178, 42, 186, 42), 181),    # column inside the tip
])
def test_frame_tip_checks_whole_extension_including_touching_seam(tip, stop):
    lines = [LinePrimitive(32, 42, 175, 42), LinePrimitive(*tip),
             LinePrimitive(*tip[2:], tip[2], 230)]
    if stop is not None:
        lines.append(LinePrimitive(stop, 20, stop, 230))
    image = _render(lines + [LinePrimitive(175, 42, *tip[:2])])
    d = structural._Drawing(lines, [], None, image, None, None, True, 0)
    if stop is not None:
        d.claim(d.segs[3], "concrete_column")
    structural._finish_frame_mate(d, d.segs[0], 12, {2}, lambda s: True, set())
    result = d.materialize()
    assert result.lines == lines
    assert result.index_map == list(range(len(lines)))


@pytest.mark.parametrize("gap", [1e-12, 2.])
def test_roundoff_at_shared_projection_does_not_split_one_beam(gap):
    line = LinePrimitive(10, 20, 100, 140)
    d = structural._Drawing([line], [], None, None, None, None, True, 0)
    s = d.segs[0]
    d.claim(s, "concrete_beam", s.a, s.a + 70*s.u)
    d.claim(s, "concrete_beam", s.a + (70+gap)*s.u, s.b)
    result = d.materialize()
    if gap < 1e-7:
        assert result.lines == [line]
        assert result.line_labels == {0: "concrete_beam"}
    else:
        assert result.index_map == [0, 0, 0]
        assert result.line_labels == {0: "concrete_beam", 2: "concrete_beam"}


def test_segmented_grid_yields_only_individual_cells_and_one_marked_opening():
    # Through-beams are split at every junction. A walk that doubles back
    # or circles several cells would also swallow unrelated rails.
    offsets = [50, 62, 116, 128, 182, 194]
    stops = [10, *offsets, 240]
    spans = list(pairwise(stops))
    rails = [LinePrimitive(a, y, b, y) for y in offsets for a, b in spans]
    rails += [LinePrimitive(x, b, x, a) for x in offsets for a, b in spans]
    axes = [LinePrimitive(10, y, 240, y, semantic="grid") for y in (89, 155)]
    axes += [LinePrimitive(x, 10, x, 240, semantic="grid") for x in (89, 155)]
    lines = rails + axes
    blocked = set(range(len(rails), len(lines)))
    d = structural._Drawing(lines, [], None, None, blocked, None, True, 0)
    cells = list(structural._polygon_cycles(d))
    assert len(cells) == 25
    assert all(len(ids) == len(set(points)) == 4 and not ids & blocked for ids, points in cells)
    result = structural.detect_structural_and_openings(
        lines, [], [], [], None, structural_mode=True, blocked_line_indices=blocked,
    )
    assert "opening" not in result.line_labels.values()
    assert len(result.column_nodes) == 9

    tag = TextPrimitive(89, 89, "洞口", 10)
    result = structural.detect_structural_and_openings(
        lines, [], [], [tag], None, structural_mode=True, blocked_line_indices=blocked,
    )
    claimed = {result.index_map[i] for i, kind in result.line_labels.items() if kind == "opening"}
    assert {(lines[i].x1, lines[i].y1, lines[i].x2, lines[i].y2) for i in claimed} == {
        (62, 62, 116, 62), (62, 116, 116, 116),
        (62, 116, 62, 62), (116, 116, 116, 62),
    }


def test_adjacent_rooms_do_not_form_a_single_opening_around_a_callout():
    lines = [LinePrimitive(x, y, x+60, y) for y in (20, 70) for x in (10, 70)]
    lines += [LinePrimitive(x, 20, x, 70) for x in (10, 70, 130)]
    d = structural._Drawing(lines, [TextPrimitive(40, 45, "洞口", 10)], None, None, set(), None, True, 0)
    structural._polygonal_openings(d, ())
    assert set(d.claims) == {0, 2, 4, 5}


@pytest.mark.parametrize("crossed", [True, False])
def test_skew_opening_requires_independent_rim_to_rim_crossing(crossed):
    corners = [(10, 10), (74, 10), (80, 50), (10, 50)]
    rim = [LinePrimitive(*a, *b) for a, b in pairwise([*corners, corners[0]])]
    # Even a long interior stroke must touch the perimeter at both ends.
    other = LinePrimitive(74, 10, 10, 50) if crossed else LinePrimitive(68, 14, 16, 46)
    strokes = [LinePrimitive(80, 50, 10, 10), other]
    d = structural._Drawing(rim + strokes, [], None, None, set(), None, True, 0)
    structural._polygonal_openings(d, ())
    assert set(d.claims) == (set(range(6)) if crossed else set())


@pytest.mark.parametrize("with_ink", [False, True])
@pytest.mark.parametrize("support", ["through", "terminated", "numbered"])
def test_hollow_grid_bay_split_at_each_corner(with_ink, support):
    offsets = (50, 62, 116, 128)
    spans = [(10, 62), (62, 116), (116, 240)]
    rails = [LinePrimitive(a, y, b, y) for y in offsets for a, b in spans]
    rails += [LinePrimitive(x, a, x, b) for x in offsets for a, b in spans]
    if support == "terminated":
        rails.remove(LinePrimitive(10, 62, 62, 62))
    axes = [LinePrimitive(10, 89, 240, 89, semantic="grid"),
            LinePrimitive(89, 10, 89, 240, semantic="grid")]
    lines = rails + axes
    texts = [TextPrimitive(89, 90, "KZ1", 10)] if support == "numbered" else []
    frames = SimpleNamespace(scale=SimpleNamespace(geometry_factor=1., col_size_range=(70, 70)))
    d = structural._Drawing(lines, texts, frames, _render(lines) if with_ink else None,
                            {len(rails), len(rails)+1}, None, True, 0)
    box = d.box(62+62j, 116+116j, 1+0j, .9)
    columns = structural._columns(d, [box], set(), list(structural._beam_pairs(d)))
    assert columns == ({} if support == "through" else {box: "concrete_column"})


@pytest.mark.parametrize("evidence", ["bare", "trimmed", "filled", "numbered", "opposed"])
def test_border_ring_row_needs_independent_evidence_when_leaders_are_lost(evidence):
    circles = [CirclePrimitive(14, y, 10) for y in (70, 170, 270)]
    lines, texts = [], []
    for c in circles:
        if evidence == "trimmed":
            lines.append(LinePrimitive(34, c.cy, 180, c.cy, semantic="grid"))
        if evidence == "numbered":
            texts.append(TextPrimitive(26, c.cy, "XZ1", 10))
        if evidence == "opposed":
            lines += [LinePrimitive(14, c.cy+sign*10, 14, c.cy+sign*40) for sign in (-1, 1)]
    image = _render(lines)
    if evidence == "filled":
        y, x = np.ogrid[:400, :400]
        for c in circles:
            image.ink_mask[(x-c.cx)**2 + (y-c.cy)**2 <= c.r**2] = True
    result = structural.detect_structural_and_openings(
        lines, [], circles, texts, None, image, analysis_mode="structural",
    )
    expected = [] if evidence in ("bare", "trimmed") else [(c.cx, c.cy, c.r) for c in circles]
    assert result.column_nodes == expected
    assert result.circle_labels == dict.fromkeys(range(len(expected)), "concrete_column")


def test_same_column_as_circle_and_two_halves_has_one_owner():
    arcs = [ArcPrimitive(a, 80, 10, 10, 0, 1, b, 80) for a, b in ((50, 70), (70, 50))]
    circles = [CirclePrimitive(x, 80, 10) for x in (60, 160, 260)]
    result = structural.detect_structural_and_openings([], arcs, circles, [], None, analysis_mode="structural")
    assert result.column_nodes == [(c.cx, c.cy, c.r) for c in circles]
    assert result.circle_labels == dict.fromkeys(range(3), "concrete_column")
    assert not result.arc_labels


@pytest.mark.parametrize("support", ["continuous", "short", "column", "absent"])
def test_wide_pair_cannot_trim_a_narrow_dense_rail_across_a_bay(support):
    lines = [LinePrimitive(30, 100, 330, 100), LinePrimitive(90, 148, 330, 148),
             LinePrimitive(70, 20, 70, 210)]
    extra = [] if support == "absent" else [
        LinePrimitive(90 if support == "short" else 30, 108, 330, 108)
    ]
    d = structural._Drawing(lines, [], None, _render(lines + extra), None, None, True, 0)
    wide = structural._Segment.make(90+124j, 330+124j)
    crossing = structural._Segment.make(75+20j, 75+210j)
    d.claim(d.segs[0], "concrete_beam", wide.a, wide.b)
    if support == "column":
        d.claim(d.segs[2], "concrete_column")
    structural._finish_beam_intervals(d, {0: [wide], 2: [crossing]}, {0}, set(), range(4, 14))
    result = d.materialize()
    expected = 30 if support == "continuous" else 70
    assert [(line.x1, line.x2) for i, line in enumerate(result.lines)
            if result.index_map[i] == 0 and result.line_labels.get(i) == "concrete_beam"] == [(expected, 330)]
