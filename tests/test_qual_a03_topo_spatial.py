"""Spatial topology regressions using synthetic segments with known intersections."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from png2svg import topology
from png2svg.contracts import LinePrimitive, TopologyContext


def _candidates(
    lines: list[LinePrimitive], min_arm_length: float = 3.0
) -> list[tuple[float, float, int, int, float]]:
    return topology._junction_candidates(
        lines, cluster_radius=2.5, min_arm_length=min_arm_length, min_angle=math.radians(15)
    )


def test_orthogonal_arms_use_weighted_median_on_negative_cell_boundary() -> None:
    lines = [
        LinePrimitive(-65.5, 32, -33.5, 32, semantic="wall"),
        LinePrimitive(-30, 33, 2, 33, confidence=0.25),
        LinePrimitive(-32, 34, -32, 66, ink_width=2.0),
        LinePrimitive(-31, -1.5, -31, 30.5, confidence=0.25),
    ]
    # Two intersections require extension by exactly 2.5 px. The first pair
    # has more weight than all the others combined.
    assert _candidates(lines) == [
        (-32, 32, 0, 2, 1.0),
        (-31, 32, 0, 3, 0.25),
        (-32, 33, 1, 2, 0.25),
        (-31, 33, 1, 3, 0.0625),
    ]
    expected = [
        replace(lines[0], x2=-32, y2=32),
        replace(lines[1], x1=-32, y1=32),
        replace(lines[2], x1=-32, y1=32),
        replace(lines[3], x2=-32, y2=32),
    ]
    topology._consolidate_high_degree_junctions(lines)
    assert lines == expected


def test_long_oblique_crossing_moves_only_the_branch_endpoint() -> None:
    lines = [
        LinePrimitive(-1088, -480, 960, 544),
        LinePrimitive(960, -480, -1088, 544),
        LinePrimitive(-64, 34, -64, 100),
    ]
    # The diagonals share several cells, but each pair contributes only once.
    assert _candidates(lines) == [
        (-64, 32, 0, 1, 1.0),
        (-64, 32, 0, 2, 1.0),
        (-64, 32, 1, 2, 1.0),
    ]
    expected = [replace(lines[0]), replace(lines[1]), replace(lines[2], y1=32)]
    topology._consolidate_high_degree_junctions(lines)
    assert lines == expected


@pytest.mark.parametrize("length", [0.0, 1e-10, 0.5, 2.999, 3.0])
def test_third_arm_must_reach_minimum_length(length: float) -> None:
    lines = [
        LinePrimitive(-17, 0, -1, 0),
        LinePrimitive(1, 0, 17, 0),
        LinePrimitive(0, 1, 0, 1 + length),
    ]
    expected = [replace(ln) for ln in lines]
    if length == 3.0:
        expected[0].x2 = expected[1].x1 = expected[2].y1 = 0
        assert _candidates(lines) == [(0, 0, 0, 2, 1.0), (0, 0, 1, 2, 1.0)]
    else:
        assert _candidates(lines) == []
    topology._consolidate_high_degree_junctions(lines)
    assert lines == expected


@pytest.mark.parametrize(("length", "limit"), [(16.0, 2.5), (0.5, 1.25)])
def test_projection_rejects_points_inside_grid_padding_beyond_limit(
    length: float, limit: float
) -> None:
    # Grid padding includes an extra 1e-6 px. It must not relax projection limits.
    stem = LinePrimitive(0, -16, 0, 16)
    at_limit = LinePrimitive(-limit - length, 0, -limit, 0)
    outside = LinePrimitive(-limit - length - 5e-7, 0, -limit - 5e-7, 0)
    assert _candidates([at_limit, stem, outside], min_arm_length=0.25) == [
        (0, 0, 0, 1, 1.0)
    ]


@pytest.mark.parametrize("tiny_first", [True, False])
def test_projection_floor_allows_a_tiny_arm_in_a_different_cell(tiny_first: bool) -> None:
    tiny = LinePrimitive(-8, 0, -8 + 2**-34, 0)
    near = LinePrimitive(8, -512, 8, 512)
    far = LinePrimitive(64, -512, 64, 512)
    lines = [tiny, near, far] if tiny_first else [near, tiny, far]
    # With the 1e-9 denominator floor, t is about 0.93 at x=8 and 4.19
    # at x=64. Only the former is inside the allowed interval [-2.5, 3.5].
    assert _candidates(lines) == []
    assert _candidates(lines, min_arm_length=1e-12) == [(8, 0, 0, 1, 1.0)]


def test_refinement_filters_short_lines_after_clipping() -> None:
    lines = [
        LinePrimitive(-4, 8, 3, 8),
        LinePrimitive(-4, 20, 2.999, 20),
        LinePrimitive(61, 32, 68, 32),
        LinePrimitive(62, 44, 68, 44),
        LinePrimitive(15, 56, 15, 56),
    ]
    original = [replace(ln) for ln in lines]
    result, _, _ = topology.refine_topology(lines, [], [], 64, 64, context=TopologyContext())
    assert lines == original
    assert sorted(result, key=lambda ln: ln.y1) == [
        LinePrimitive(0, 8, 3, 8),
        LinePrimitive(61, 32, 64, 32),
    ]


@pytest.mark.parametrize(("start", "duplicate"), [(4.0, True), (4.001, False)])
def test_reversed_overlap_near_one_end_of_a_long_line(start: float, duplicate: bool) -> None:
    # The long line's midpoint is several cells away. At x=4, exactly 17
    # of the short line's 20 pixels overlap the lower-confidence segment.
    short = LinePrimitive(1, -0.5, 21, -0.5, semantic="wall", ink_width=1.0)
    long = LinePrimitive(196, 0.5, start, 0.5, confidence=0.6, ink_width=2.5)
    expected = [replace(short, ink_width=2.5)] if duplicate else [replace(short), replace(long)]
    assert topology._dedupe_overlapping_lines([long, short]) == expected


@pytest.mark.parametrize(("offset", "duplicate"), [(1.25, True), (1.251, False)])
def test_context_distinguishes_duplicate_from_parallel_border(
    offset: float, duplicate: bool
) -> None:
    wall = LinePrimitive(16, 31.5, 116, 31.5, semantic="wall", ink_width=1.0)
    y = 31.5 + offset
    border = LinePrimitive(112, y, 20, y, confidence=0.7, ink_width=2.0)
    result, _, _ = topology.refine_topology(
        [border, wall], [], [], 128, 64, context=TopologyContext()
    )
    assert result == ([replace(wall, ink_width=2.0)] if duplicate else [wall, border])
    assert wall.ink_width == 1.0


@pytest.mark.parametrize("side", [8, 24, 40])
def test_dense_grid_with_shared_edges(side: int) -> None:
    # Each edge starts 1 px short at both ends. Interior vertices have four
    # arms, border vertices have three, and the four corners have only two.
    axis = [12 * (i - side // 2) for i in range(side)]
    lines = []
    expected = []
    for fixed in axis:
        on_border = fixed in (axis[0], axis[-1])
        for lo, hi in zip(axis, axis[1:]):
            lines.append(LinePrimitive(lo + 1, fixed, hi - 1, fixed))
            lines.append(LinePrimitive(fixed, lo + 1, fixed, hi - 1))
            start = lo + 1 if on_border and lo == axis[0] else lo
            end = hi - 1 if on_border and hi == axis[-1] else hi
            expected.append(LinePrimitive(start, fixed, end, fixed))
            expected.append(LinePrimitive(fixed, start, fixed, end))
    assert len(lines) == 2 * side * (side - 1)

    # Each square contributes one perpendicular pair at each of its corners.
    pairs = [(i, j) for _, _, i, j, _ in _candidates(lines)]
    assert len(pairs) == 4 * (side - 1) ** 2
    assert pairs == sorted(set(pairs))
    topology._consolidate_high_degree_junctions(lines)
    assert lines == expected
