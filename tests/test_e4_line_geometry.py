"""Local, raster-backed regression cases for the final line geometry pass."""

from dataclasses import replace

import numpy as np
import pytest

from png2svg.contracts import LinePrimitive
from png2svg.geometry import supported_tip_lengths
from png2svg.semantics_walls_glass import restore_glass_panes, snap_glass_jambs
from png2svg.topology import (
    align_drafting_runs,
    extend_supported_tips,
    restore_straight_runs,
    straighten_junction_tips,
)


def test_drafting_chain_preserves_direction_and_class_boundaries():
    ink = np.zeros((50, 310), bool)
    ink[18:23, 10:300] = True
    grid = LinePrimitive(150, 20, 10, 20, semantic="grid", is_dashed=True)
    dim = LinePrimitive(213, 21, 156, 21, semantic="annotation")
    last = LinePrimitive(213, 19, 295, 20)
    result = align_drafting_runs([grid, dim, last], ink)
    assert result == [grid, replace(dim, x2=150, y1=20, y2=20), replace(last, y1=20)]
    assert dim.x2 == 156 and last.y1 == 19
    ink[:, 153] = False
    assert align_drafting_runs([grid, dim], ink) == [grid, dim]


def test_drafting_alignment_does_not_chain_drift_or_consume_ticks():
    seed = LinePrimitive(10, 18, 120, 18)
    tick = LinePrimitive(120, 19, 127, 20)
    section = LinePrimitive(121, 20, 175, 20)
    drift = LinePrimitive(175, 21, 240, 21)
    wall = LinePrimitive(120, 18, 150, 18, semantic="wall")
    ink = np.ones((40, 250), bool)
    got = align_drafting_runs([seed, tick, section, drift, wall], ink)
    assert got == [seed, tick, replace(section, x1=120, y1=18, y2=18), drift, wall]


def test_axis_projection_on_rotated_and_reversed_strokes():
    grid = LinePrimitive(30, 30, 130, 130, semantic="grid")
    dim = LinePrimitive(162, 160, 132, 130, semantic="annotation")
    result = align_drafting_runs([grid, dim], np.ones((200, 200), bool))
    assert (result[1].x1, result[1].y1, result[1].x2, result[1].y2) == pytest.approx(
        (161, 161, 130, 130)
    )


def test_same_material_merge_respects_a_blank_seam_and_a_door():
    ink = np.zeros((50, 150), bool)
    ink[20, 10:130] = True
    a = LinePrimitive(10, 20, 64, 20, semantic="wall")
    b = LinePrimitive(124, 20, 70, 20, semantic="wall")
    door = LinePrimitive(67, 20, 67, 40, semantic="single_leaf_door")
    assert restore_straight_runs([a, b], ink) == [replace(a, x2=124)]
    assert restore_straight_runs([a, b, door], ink) == [a, b, door]
    glass = replace(b, semantic="glass")
    assert restore_straight_runs([a, glass], ink) == [a, glass]
    ink[20, 67] = False
    assert restore_straight_runs([a, b], ink) == [a, b]


def test_covered_jog_is_not_a_parallel_pen_or_jamb():
    rail = LinePrimitive(5, 20, 130, 20, semantic="wall")
    jog = LinePrimitive(45, 21, 53, 22)
    parallel = LinePrimitive(45, 22, 53, 22)
    jamb = LinePrimitive(45, 20, 45, 27)
    lines = [rail, jog, parallel, jamb]
    assert restore_straight_runs(lines, np.ones((50, 140), bool)) == [rail, parallel, jamb]


@pytest.mark.parametrize("bottom", [20, 40])
def test_bevel_meets_finite_l_or_t_and_preserves_opening(bottom):
    ink = np.zeros((50, 120), bool)
    ink[20, 5:84] = True
    wall = LinePrimitive(5, 20, 76, 20, semantic="wall")
    bevel = LinePrimitive(83, 22, 76, 20)
    cross = LinePrimitive(84, 3, 84, bottom, semantic="wall")
    lines = [wall, bevel, cross]
    assert straighten_junction_tips(lines, ink) == [replace(wall, x2=84), cross]
    opened = [*lines, LinePrimitive(76, 25, 95, 25, semantic="opening")]
    assert straighten_junction_tips(opened, ink) == opened
    ink[20, 79] = False
    assert straighten_junction_tips(lines, ink) == lines


def test_free_cap_compensates_for_width_and_stops_at_the_first_white_pixel():
    ink = np.zeros((40, 90), bool)
    ink[20, 10:68] = True
    ink[20, 70:80] = True
    a = LinePrimitive(10, 20, 60, 20, semantic="wall", ink_width=4)
    assert extend_supported_tips([a], ink) == [replace(a, x2=65)]
    b = LinePrimitive(60, 20, 79, 20, semantic="glass")
    assert extend_supported_tips([a, b], ink) == [a, b]
    ink[20, -3:] = True
    lengths = supported_tip_lengths(ink, np.array([60+20j, 87+20j]), np.array([1+0j, 1+0j]))
    assert lengths.tolist() == [7, 2]


def test_jamb_moves_a_shared_cut_without_moving_the_other_end():
    gray = np.full((60, 140), 255, np.uint8)
    gray[20:31, 34] = 0
    inner = LinePrimitive(29, 20, 100, 20, semantic="glass")
    outer = replace(inner, y1=30, y2=30)
    wall = LinePrimitive(5, 20, 29, 20, semantic="wall")
    assert snap_glass_jambs([inner, outer, wall], gray) == [
        replace(inner, x1=34), replace(outer, x1=34), replace(wall, x2=34)
    ]


def test_four_rail_recovery_needs_two_peers_and_local_overprint():
    gray = np.full((60, 150), 255, np.uint8)
    gray[[20, 29], 25:116] = 0
    a = LinePrimitive(25, 20, 115, 20, semantic="glass")
    b = replace(a, y1=29, y2=29)
    assert restore_glass_panes([a, b], gray) == [a, b]
    gray[23:27, 25:116] = 0
    assert restore_glass_panes([a], gray) == [a]
    result = restore_glass_panes([a, b], gray)
    assert sorted(l.y1 for l in result) == [20, 23, 26, 29]
    assert restore_glass_panes(result, gray) == result
    gray[:, :25] = gray[:, 25:26]
    assert restore_glass_panes([a, b], gray) == [a, b]
