"""Regression cases for frame-local circulation and miscellaneous symbols."""

from dataclasses import replace
from math import radians

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    ConnectedGlyph,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from png2svg.drawing_frame import DrawingFrame, FrameSet, estimate_drawing_frames
from png2svg.semantics_circulation import CirculationResult, detect_circulation_and_misc


def _frames(angle=0, ppm=40):
    primary = DrawingFrame()
    frames = (primary, DrawingFrame(radians(angle), origin=(160, 130))) if angle else (primary,)
    scale = replace(estimate_drawing_frames([]).scale, px_per_m=ppm, scale_confidence=1)
    return FrameSet(frames, scale)


def _rotate(lines, frame):
    def transform(line):
        endpoints = frame.unproject_points([(line.x1, line.y1), (line.x2, line.y2)])
        return LinePrimitive(*endpoints.ravel())

    return [transform(line) for line in lines]


def _artifacts(lines, size=480):
    page = Image.new("L", (size, size))
    draw = ImageDraw.Draw(page)
    for s in lines:
        draw.line(tuple(round(a) for a in (s.x1, s.y1, s.x2, s.y2)), fill=255, width=1)
    ink = np.asarray(page) != 0
    return PreprocessArtifacts(size, size, None, None, ink, ink, np.zeros_like(ink), [])


def _box(x, y, u, v):
    return [
        LinePrimitive(x, y, u, y),
        LinePrimitive(u, y, u, v),
        LinePrimitive(u, v, x, v),
        LinePrimitive(x, v, x, y),
    ]


def _detect(lines, *, frames=None, artifacts=None, circles=(), texts=(), **kwargs):
    return detect_circulation_and_misc(lines, [], circles, texts, frames or _frames(), artifacts, **kwargs)


@pytest.mark.parametrize("angle", [15, -12, 45])
def test_missing_tread_and_attachments_in_secondary_frame(angle):
    frames = _frames(angle)
    # One gap of 32 is exactly twice the pitch. One more tread is split.
    lines = [LinePrimitive(10, y, 90, y) for y in (10, 26, 58, 90, 106)]
    lines.extend([
        LinePrimitive(10, 74, 48, 74),
        LinePrimitive(52, 74, 90, 74),
        LinePrimitive(10, 10, 10, 106),
        LinePrimitive(90, 106, 90, 10),
        LinePrimitive(50, 10, 50, 100),
        LinePrimitive(50, 100, 44, 87),
        LinePrimitive(56, 87, 50, 100),
        LinePrimitive(10, 32, 90, 52),
        LinePrimitive(120, 80, 140, 100),
    ])
    rotated = _rotate(lines, frames.frames[1])
    result = _detect(rotated, frames=frames, artifacts=_artifacts(rotated))
    assert result.line_labels == dict.fromkeys(range(len(lines) - 1), "stairs")
    assert len(result.stair_boxes) == 1
    corners = frames.frames[1].unproject_points([(x, y) for x in (10, 90) for y in (10, 106)])
    assert result.stair_boxes[0] == pytest.approx((*corners.min(axis=0), *corners.max(axis=0)))
    assert not any(s.semantic for s in rotated)


def test_stair_requires_both_clear_gaps_and_tread_ink_and_context():
    bars = [LinePrimitive(25, y, 85, y) for y in range(20, 91, 10)]
    rails = [LinePrimitive(x, 20, x, 90) for x in (25, 85)]
    assert not _detect(bars, artifacts=_artifacts(bars)).stair_boxes
    lines = bars + rails
    assert _detect(lines, artifacts=_artifacts(lines)).stair_boxes
    dense = _artifacts(lines)
    dense.ink_mask[20:91, 25:86] = True
    assert not _detect(lines, artifacts=dense).stair_boxes
    assert not _detect(lines, artifacts=_artifacts(rails)).stair_boxes
    assert not _detect(lines, blocked_line_indices={len(bars)}).stair_boxes


def test_twin_flights_without_rails_and_duplicate_positions():
    flight = [LinePrimitive(10, t, 74, t) for t in range(10, 71, 12)]
    twin = [replace(s, x1=85, x2=149) for s in flight]
    assert len(_detect(flight + twin).stair_boxes) == 2
    assert not _detect(flight[:4] * 3 + twin[:4] * 3).stair_boxes


@pytest.mark.parametrize("with_ink", [False, True])
def test_010_beam_grid_continues_across_adjacent_bays(with_ink):
    # Two near-square bays from 010. The five transverse members look like
    # paired flights even with the grid axes removed and clear white gaps.
    lines = []
    for x in (100, 279):
        for t in (0, 41, 87, 130, 169):
            inset = 2 if t in (0, 169) else 0
            lines.append(LinePrimitive(x + inset, 50 + t, x + 169 - inset, 50 + t))
        lines.extend(LinePrimitive(a, 52, a, 217) for a in (x - 5, x + 174))
    for t in (41, 87, 130):
        lines.extend([LinePrimitive(19, 50 + t, 90, 50 + t),
                      LinePrimitive(458, 50 + t, 531, 50 + t)])
    artifacts = _artifacts(lines, size=560) if with_ink else None
    result = _detect(lines, frames=_frames(ppm=121), artifacts=artifacts)
    assert not result.stair_boxes
    assert not result.line_labels


def test_stair_checks_every_gap_including_the_edges():
    lines = [LinePrimitive(20, y, 120, y) for y in range(20, 133, 16)]
    lines.extend(LinePrimitive(x, 20, x, 132) for x in (20, 120))
    art = _artifacts(lines)
    assert _detect(lines, artifacts=art).stair_boxes
    # Only one gap is occluded. Trimming either side hides part of the ink.
    art.ink_mask[76, 20:34] = True
    art.ink_mask[76, 108:121] = True
    assert not _detect(lines, artifacts=art).stair_boxes


def test_paired_beam_edges_are_not_duplicate_treads():
    bars = [LinePrimitive(25, y, 85, y) for y in range(20, 91, 10)]
    rails = [LinePrimitive(x, 20, x, 90) for x in (25, 85)]
    assert _detect(bars + bars + rails).stair_boxes
    parallel = [replace(s, y1=s.y1 + 2, y2=s.y2 + 2) for s in bars]
    assert not _detect(bars + parallel + rails).stair_boxes


def test_stair_requires_physical_pitch_and_width_when_scale_is_known():
    for width, pitch in ((80, 21), (120, 16), (40, 5), (24, 8)):
        lines = [LinePrimitive(20, y, 20 + width, y) for y in range(20, 21 + 6 * pitch, pitch)]
        lines += [LinePrimitive(x, 20, x, 20 + 6 * pitch) for x in (20, 20 + width)]
        assert not _detect(lines, frames=_frames(ppm=40)).stair_boxes


def test_stem_needs_arrowhead_and_landing_needs_returns():
    bars = [LinePrimitive(25, y, 85, y) for y in range(20, 91, 10)]
    stem = LinePrimitive(55, 20, 55, 86)
    wings = [LinePrimitive(55, 86, x, 76) for x in (49, 61)]
    assert not _detect(bars + [stem]).stair_boxes
    assert not _detect(bars + [LinePrimitive(25, 35, 85, 65)]).stair_boxes
    assert _detect(bars + [stem] + wings).stair_boxes
    cap = LinePrimitive(25, 130, 85, 130)
    returns = [LinePrimitive(x, 90, x, 130) for x in (25, 85)]
    assert not _detect(bars + [cap] + returns[:1]).stair_boxes
    assert _detect(bars + [cap] + returns).stair_boxes


def test_clipped_run_needs_a_coherent_cut_and_direction_line():
    bars = [LinePrimitive(30, t, 90, t) for t in range(40, 89, 12)]
    side = LinePrimitive(90, 40, 90, 90)
    stem = LinePrimitive(60, 28, 60, 92)
    cut = [LinePrimitive(30, 108, 58, 101), LinePrimitive(63, 100, 90, 93)]
    clipped = LinePrimitive(30, 100, 60, 100)
    lines = [*bars, side, stem, *cut, clipped]
    wall = LinePrimitive(30, 2, 30, 140)
    result = _detect([*lines, wall], artifacts=_artifacts([*lines, wall]))
    assert result.line_labels == dict.fromkeys(range(len(lines)), "stairs")
    assert not _detect([*bars, side, *cut]).line_labels
    assert not _detect([*bars, side, stem, cut[0], replace(cut[1], y2=109)]).line_labels


@pytest.mark.parametrize("angle", [0, 17])
def test_interrupted_return_run_and_landing_direction_line(angle):
    frames = _frames(angle)
    treads = [LinePrimitive(40, t, 100, t) for t in range(80, 177, 12)]
    # Neither side of the interruption has five positions on its own.
    back = [LinePrimitive(112, t, 172, t) for t in (80, 92, 104, 140, 152, 164, 176)]
    turn = [
        LinePrimitive(70, 48, 70, 80), LinePrimitive(70, 80, 70, 190),
        LinePrimitive(142, 48, 142, 116),
        LinePrimitive(70, 48, 142, 48), LinePrimitive(40, 20, 172, 20),
        LinePrimitive(40, 20, 40, 80), LinePrimitive(172, 20, 172, 80),
        LinePrimitive(40, 188, 172, 188),
    ]
    lines = _rotate(treads + back + turn, frames.frames[-1])
    result = _detect(lines, frames=frames, artifacts=_artifacts(lines))
    assert len(result.stair_boxes) == 2
    assert result.line_labels == dict.fromkeys(range(len(lines)), "stairs")
    assert not _detect(treads + back[:4] * 3).line_labels


def test_landing_does_not_claim_continuous_enclosure_walls():
    treads = [LinePrimitive(x, t, x + 60, t) for x in (40, 112) for t in range(80, 177, 12)]
    turn = [LinePrimitive(70, 48, 70, 190), LinePrimitive(142, 48, 142, 116),
            LinePrimitive(70, 48, 142, 48)]
    walls = [LinePrimitive(40, 20, 172, 20), LinePrimitive(40, 20, 40, 226),
             LinePrimitive(172, 20, 172, 280)]
    result = _detect(treads + turn + walls)
    assert result.line_labels == dict.fromkeys(range(len(treads + turn)), "stairs")


def test_return_run_extends_short_fit_with_a_split_tread():
    run = [LinePrimitive(40, t, 100, t) for t in range(80, 225, 12)]
    back = [LinePrimitive(112, t, 172, t) for t in (92, 104, 116, 128, 188, 200, 212, 224)]
    back.extend([LinePrimitive(112, 176, 161, 176), LinePrimitive(161, 176, 172, 176)])
    result = _detect(run + back)
    assert len(result.stair_boxes) == 2
    assert result.line_labels == dict.fromkeys(range(len(run + back)), "stairs")


def test_paired_thick_stringers_do_not_excuse_an_obscured_gap():
    lines = [LinePrimitive(x, t, x + 60, t) for x in (40, 112) for t in range(80, 177, 12)]
    lines.extend(LinePrimitive(x, 80, x, 176) for x in (112, 172))
    art = _artifacts(lines)
    art.ink_mask[80:177, 112:120] = True
    art.ink_mask[80:177, 165:173] = True
    assert len(_detect(lines, artifacts=art).stair_boxes) == 2
    art.ink_mask[110, 120:145] = True
    assert not _detect(lines, artifacts=art).line_labels


def _shaft():
    return _box(50, 50, 130, 130) + [
        LinePrimitive(50, 50, 88, 88),
        LinePrimitive(130, 130, 92, 92),
        LinePrimitive(50, 130, 88, 92),
        LinePrimitive(92, 88, 130, 50),
    ]


def test_rotated_elevator_with_broken_cross_counterweight_and_sill():
    frames = _frames(15)
    lines = _shaft() + _box(54, 65, 68, 115) + [
        LinePrimitive(137, 70, 137, 108),
        LinePrimitive(141, 75, 141, 113),
    ]
    rotated = _rotate(lines, frames.frames[1])
    result = _detect(rotated, frames=frames, artifacts=_artifacts(rotated))
    assert len(result.elevator_boxes) == 1
    assert result.line_labels == dict.fromkeys(range(len(lines)), "elevator")
    assert not _detect(rotated, frames=frames, artifacts=_artifacts(rotated[:4])).elevator_boxes
    assert not _detect(lines[1:]).elevator_boxes


def test_structural_opening_rejected_but_counterweight_or_sill_suffices():
    shaft = _shaft()
    assert not _detect(shaft, artifacts=_artifacts(shaft), verified_door_count=0).elevator_boxes
    assert not _detect(shaft, verified_door_count=2).elevator_boxes
    counter = _box(55, 66, 67, 114)
    sill = [LinePrimitive(65, y, 115, y) for y in (135, 139)]
    for extra in (counter, sill):
        result = _detect(shaft + extra)
        assert result.elevator_boxes == [(50, 50, 130, 130)]
        assert result.line_labels == dict.fromkeys(range(len(shaft + extra)), "elevator")
    assert not _detect(shaft + counter, blocked_line_indices={0}).line_labels


def test_verified_local_door_needed_for_bare_cross():
    shaft = _shaft()
    door = LinePrimitive(150, 50, 150, 90, semantic="single_leaf_door")
    assert not _detect([*shaft, door]).elevator_boxes
    assert _detect([*shaft, door], verified_door_count=1).elevator_boxes
    assert not _detect([*shaft, replace(door, x1=400, x2=400)], verified_door_count=1).elevator_boxes


def test_counterweight_from_separated_ink_and_shallow_shaft_face():
    shaft = _shaft()
    weight = _box(23, 65, 44, 115)
    art = _artifacts(shaft + weight)
    mask = art.ink_mask[65:116, 23:45]
    art.glyph_components.append(ConnectedGlyph((23, 65, 45, 116), mask, (33.5, 90), int(mask.sum())))
    # A shallow fitted arc replaces the top edge. The sill merges into
    # one long, slightly tilted stroke, which cannot validate a lift alone.
    face = ArcPrimitive(51, 53, 175, 175, 0, 1, 129, 53)
    lines = shaft[1:] + [LinePrimitive(144, 48, 147, 133)]

    def detect(verified=1):
        return detect_circulation_and_misc(lines, [face], [], [], _frames(), art,
                                           verified_door_count=verified)

    result = detect()
    assert result.line_labels == dict.fromkeys(range(len(lines)), "elevator")
    assert result.arc_labels == {0: "elevator"}
    assert face.semantic is None
    assert not detect(0).elevator_boxes
    art.ink_mask[65:116, 23:45] = True
    assert not detect().elevator_boxes
    art.ink_mask[66:115, 24:44] = False
    art.ink_mask[50, 51:130] = False
    assert not detect().elevator_boxes


def test_drain_node_text_axis_fixture_and_lock_exclusions():
    circles = [CirclePrimitive(x, 45, 5.38) for x in (30, 65, 90, 115, 150, 200, 245)]
    lines = [LinePrimitive(10, 25, 260, 25, semantic="wall"),
             LinePrimitive(150, 50, 150, 140, is_dashed=True)]
    lines.extend(replace(s, semantic="sink") for s in _box(185, 32, 215, 58))
    result = _detect(lines, circles=circles, texts=[TextPrimitive(111, 49, "8", 12)],
                     structural_nodes=[(65, 45), (91, 44)], blocked_circle_indices={6})
    assert result.circle_labels == {0: "drain"}
    assert result.arc_labels == {}
    assert all(c.semantic is None for c in circles)


def test_drain_ink_isolation_and_local_label():
    rings = [CirclePrimitive(40, 40, 5), CirclePrimitive(110, 40, 5), CirclePrimitive(180, 40, 12)]
    artifacts = _artifacts([])
    y, x = np.indices(artifacts.ink_mask.shape)
    for c in rings:
        artifacts.ink_mask[np.abs(np.hypot(x - c.cx, y - c.cy) - c.r) < 1] = True
    artifacts.ink_mask[36:45, 106:115] = True
    texts = [TextPrimitive(200, 42, "PVC落水管", 10)]
    assert _detect([], circles=rings, artifacts=artifacts, texts=texts).circle_labels == {0: "drain", 2: "drain"}


@pytest.mark.parametrize("glyph", ["0", "回"])
def test_ocr_ring_needs_a_measured_cavity_and_nearby_edge(glyph):
    ring = CirclePrimitive(80, 80, 5)
    edge = LinePrimitive(70, 40, 70, 120)
    text = TextPrimitive(76, 86, glyph, 14)
    art = _artifacts([edge])
    y, x = np.indices(art.ink_mask.shape)
    art.ink_mask[np.abs(np.hypot(x - 80, y - 80) - 5) < 1] = True

    def detect(lines, token=text, **kwargs):
        return _detect(lines, circles=[ring], texts=[token], artifacts=art, **kwargs).circle_labels

    assert not detect([edge])
    art.small_rings.append((80, 80, 5))
    assert detect([edge]) == {0: "drain"}
    assert not detect([])
    assert not detect([edge], replace(text, content="10"))
    assert not detect([edge], structural_nodes=[(80, 81)])
    assert not detect([edge], blocked_circle_indices={0})
    art.ink_mask[76:85, 76:85] = True
    assert not detect([edge])


def test_006_drain_in_channel_and_ring_at_structural_junction():
    rings = [CirclePrimitive(x, 50, 5) for x in (60, 160, 260, 360)]
    lines = _box(41, 43, 79, 57) + [
        LinePrimitive(125, 42, 185, 42),
        LinePrimitive(152, 42, 152, 100),
        # A corner and an outward-facing T leave the drain unobstructed.
        LinePrimitive(252, 42, 310, 42),
        LinePrimitive(252, 42, 252, 100),
        LinePrimitive(330, 42, 390, 42),
        LinePrimitive(362, 42, 362, 5),
    ]
    artifacts = _artifacts(lines)
    y, x = np.indices(artifacts.ink_mask.shape)
    for c in rings:
        artifacts.ink_mask[np.abs(np.hypot(x - c.cx, y - c.cy) - c.r) < 1] = True
    # Both sides of the channel touch the outer sampling circle.
    artifacts.ink_mask[[44, 56], 41:80] = True
    result = _detect(lines, circles=rings, artifacts=artifacts)
    assert result.circle_labels == {0: "drain", 2: "drain", 3: "drain"}


def test_scaled_pair_of_stalls_with_stops_and_corner_ticks():
    lines = [LinePrimitive(x, 30, x, 136) for x in (30, 78, 126)]
    lines += [LinePrimitive(x - 6, 136, x + 6, 136) for x in (30, 78, 126)]
    lines += [LinePrimitive(x, 47, x + 24, 47) for x in (42, 90)]
    frames = _frames(ppm=20)
    assert _detect(lines, frames=frames).line_labels == dict.fromkeys(range(len(lines)), "parking_space")
    assert not _detect(lines, frames=_frames(ppm=60)).line_labels
    assert not _detect(lines[:2], frames=frames).line_labels
    text = [TextPrimitive(43, 90, "停车位", 10)]
    assert _detect(lines[:2], frames=frames, texts=text).line_labels == {0: "parking_space", 1: "parking_space"}


def test_hydrant_needs_recess_symbol_and_strict_label():
    wall = LinePrimitive(15, 100, 200, 100)
    cabinet = _box(80, 100, 112, 114)
    symbol = LinePrimitive(80, 100, 112, 114)
    lines = cabinet + [symbol, wall]
    label = TextPrimitive(90, 87, "消火栓", 10)
    assert _detect(lines, texts=[label]).line_labels == dict.fromkeys(range(5), "fire_hydrant")
    assert not _detect(lines[:-1], texts=[label]).line_labels
    assert not _detect(cabinet + [wall], texts=[label]).line_labels
    assert not _detect(lines, texts=[replace(label, content="XXHSO")]).line_labels
    assert not _detect(lines, texts=[replace(label, confidence=0.3)]).line_labels
    assert not _detect([], texts=[label]).line_labels


def test_empty_allowlist_preserves_all_inputs():
    lines = _shaft() + _box(54, 65, 68, 115)
    assert _detect(lines, circles=[CirclePrimitive(20, 30, 5)], allowed_semantics=set()) == CirculationResult()
