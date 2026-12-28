"""Focused Round-2 structural ownership controls."""

import numpy as np

from png2svg.contracts import CirclePrimitive, LinePrimitive, PreprocessArtifacts, TextPrimitive
from png2svg.semantics_structural import (
    _Drawing,
    _attached_cap_edges,
    detect_structural_and_openings,
    find_closed_cap_wall_edges,
)


Line = LinePrimitive


def labels(result, kind):
    return {result.index_map[i] for i, label in result.line_labels.items() if label == kind}


def disk_artifact(cx=60, cy=60, radius=12, size=120):
    y, x = np.ogrid[:size, :size]
    mask = (x-cx)**2 + (y-cy)**2 <= radius**2
    return PreprocessArtifacts(size, size, None, None, mask, None, None, [])


def test_closed_cap_wall_pier_is_reserved_but_open_span_beam_is_not():
    wall = [Line(0, 0, 120, 0), Line(0, 10, 120, 10),
            Line(0, 0, 0, 10), Line(120, 0, 120, 10)]
    beam = [Line(0, 30, 120, 30), Line(0, 40, 120, 40)]
    assert find_closed_cap_wall_edges(wall + beam) == frozenset(range(4))
    result = detect_structural_and_openings(
        wall + beam, [], [], [TextPrimitive(60, 5, "Q1", 10)], None,
        structural_mode=True,
    )
    assert labels(result, "concrete_beam") == {4, 5}
    assert not labels(result, "opening")


def test_true_corner_to_corner_x_diagonals_opening_but_room_box_is_not():
    room = [Line(0, 0, 60, 0), Line(60, 0, 60, 40),
            Line(60, 40, 0, 40), Line(0, 40, 0, 0)]
    opening = room + [Line(0, 0, 60, 40), Line(60, 0, 0, 40)]
    assert not labels(detect_structural_and_openings(room, [], [], [], None,
                                                     structural_mode=True), "opening")
    result = detect_structural_and_openings(opening, [], [], [], None, structural_mode=True)
    assert labels(result, "opening") == set(range(6))


def test_interior_ticks_do_not_trigger_polygonal_opening():
    room = [Line(0, 0, 60, 0), Line(60, 0, 60, 40),
            Line(60, 40, 0, 40), Line(0, 40, 0, 0)]
    ticks = [Line(8, 12, 52, 28), Line(8, 28, 52, 12)]
    result = detect_structural_and_openings(room + ticks, [], [], [], None,
                                            structural_mode=True)
    assert not labels(result, "opening")


def test_ink_mask_none_is_safe_for_detector_and_wall_helper():
    artifacts = PreprocessArtifacts(120, 120, None, None, None, None, None, [])
    lines = [Line(0, 0, 120, 0), Line(0, 10, 120, 10),
             Line(0, 0, 0, 10), Line(120, 0, 120, 10)]
    assert find_closed_cap_wall_edges(lines, artifacts=artifacts) == frozenset(range(4))
    detect_structural_and_openings(lines, [], [], [], None, artifacts,
                                   structural_mode=True)


def test_seeded_steel_propagates_collinear_fragments_only():
    lines = [Line(0, 80, 50, 80), Line(50, 80, 100, 80),
             Line(0, 90, 100, 90)]
    result = detect_structural_and_openings(
        lines, [], [], [TextPrimitive(24, 74, "GXL-1", 10)], None,
        structural_mode=True,
    )
    assert labels(result, "steel_beam") == {0, 1}
    assert 2 not in labels(result, "steel_beam")


def test_dark_filled_column_requires_structural_support_and_rejects_drain_bubble():
    artifacts = disk_artifact()
    supported = [Line(0, 60, 120, 60), Line(60, 0, 60, 120)]
    result = detect_structural_and_openings(
        supported, [], [CirclePrimitive(60, 60, 10)], [], None, artifacts,
        structural_mode=True,
    )
    assert result.circle_labels == {0: "concrete_column"}

    drain = detect_structural_and_openings(
        [Line(0, 60, 120, 60)], [], [CirclePrimitive(60, 60, 10)], [], None,
        artifacts, structural_mode=True,
    )
    assert not drain.circle_labels


def test_beam_tag_releases_only_its_closed_cap_wall_pair():
    lines = [
        Line(0, 0, 120, 0), Line(0, 10, 120, 10), Line(0, 0, 0, 10), Line(120, 0, 120, 10),
        Line(0, 40, 120, 40), Line(0, 50, 120, 50), Line(0, 40, 0, 50), Line(120, 40, 120, 50),
    ]
    d = _Drawing(lines, [TextPrimitive(60, 0, "KL1", 10)], None, None, None, None, False, 0)
    cap_edges = find_closed_cap_wall_edges(d)
    beam_tag = d.tags["concrete_beam"][0]
    released = _attached_cap_edges(d, d.segs[0], d.segs[1], cap_edges)
    assert abs(beam_tag.point - d.segs[0].mid) <= max(6 * d.k, 2 * beam_tag.height)
    assert released == {0, 1, 2, 3}
    assert cap_edges - released == {4, 5, 6, 7}


def test_recovered_filled_disk_suppresses_only_interior_spurs():
    size = 160
    y, x = np.ogrid[:size, :size]
    filled = (x - 80) ** 2 + (y - 80) ** 2 <= 10 ** 2
    filled |= (abs(x - 80) <= 1) | (abs(y - 80) <= 1)
    artifacts = PreprocessArtifacts(size, size, None, None, filled, None, None, [])
    lines = [Line(0, 80, 160, 80), Line(80, 0, 80, 160), Line(80, 80, 86, 80)]
    result = detect_structural_and_openings(lines, [], [], [], None, artifacts, structural_mode=True)
    assert len(result.recovered_circles) == 1
    circle, kind = result.recovered_circles[0]
    assert kind == "concrete_column"
    assert abs(circle.cx - 80) < 2 and abs(circle.cy - 80) < 2
    assert 8 <= circle.r <= 12
    assert 2 in result.suppressed_line_indices

    ring = ((x - 80) ** 2 + (y - 80) ** 2 <= 11 ** 2) & ((x - 80) ** 2 + (y - 80) ** 2 >= 9 ** 2)
    hollow = PreprocessArtifacts(size, size, None, None, ring | ((abs(x - 80) <= 1) | (abs(y - 80) <= 1)), None, None, [])
    assert not detect_structural_and_openings(lines[:2], [], [], [], None, hollow, structural_mode=True).recovered_circles
    isolated = PreprocessArtifacts(size, size, None, None, filled, None, None, [])
    assert not detect_structural_and_openings([], [], [], [], None, isolated, structural_mode=True).recovered_circles


def test_recovered_filled_disk_succeeds_when_crossing_grid_axis_is_blocked():
    size = 160
    y, x = np.ogrid[:size, :size]
    filled = (x - 80) ** 2 + (y - 80) ** 2 <= 10 ** 2
    filled |= (abs(x - 80) <= 1) | (abs(y - 80) <= 1)
    artifacts = PreprocessArtifacts(size, size, None, None, filled, None, None, [])
    lines = [Line(0, 80, 160, 80), Line(80, 0, 80, 160), Line(80, 80, 86, 80)]
    result = detect_structural_and_openings(
        lines, [], [], [], None, artifacts,
        blocked_line_indices={0}, structural_mode=True,
    )
    assert len(result.recovered_circles) == 1
    circle, kind = result.recovered_circles[0]
    assert kind == "concrete_column"
    assert abs(circle.cx - 80) < 2 and abs(circle.cy - 80) < 2
    assert 2 in result.suppressed_line_indices
    assert 0 not in result.suppressed_line_indices

