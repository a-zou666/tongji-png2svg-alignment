"""Finite crossing grids and annotation ownership, independent of the pipeline."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.drawing_frame import DrawingFrame, estimate_drawing_frames
from png2svg.semantics_grid_annot import GridAnnotResult, detect_grid_and_annotations


def _context(size):
    return DrawingContext("geometry",size,size)


def _frame_set(lines, size, *degrees, circles=()):
    base = estimate_drawing_frames(lines,circles=circles,width=size,height=size)
    frames = tuple(DrawingFrame(math.radians(d)) for d in degrees)
    return replace(base, frames=frames) if frames else base


def _transform(degrees, center):
    c,s = math.cos(math.radians(degrees)),math.sin(math.radians(degrees))
    def xy(x,y):
        return center[0]+c*x-s*y,center[1]+s*x+c*y
    return xy


def _wing(xy, offsets, radius, *, dashed=False):
    lines = []
    for p in offsets:
        lines.append(LinePrimitive(*xy(-radius,p),*xy(radius,p),is_dashed=dashed))
        lines.append(LinePrimitive(*xy(p,radius),*xy(p,-radius),is_dashed=dashed))
    return lines


def _ink(lines, size):
    mask = np.zeros((size,size),bool)
    for line in lines:
        n = math.ceil(2*math.hypot(line.x2-line.x1,line.y2-line.y1))+1
        x,y = np.rint(np.linspace((line.x1,line.y1),(line.x2,line.y2),n)).astype(int).T
        mask[y,x] = True
    return SimpleNamespace(width=size,height=size,ink_mask=mask)


def test_continuous_rotated_full_sheet_bubbles_leaders_and_beam():
    xy = _transform(15,(1600,1600))
    offsets = (-660,-220,220,660)
    lines = _wing(xy,offsets,1100)
    circles = []
    for d in offsets:
        circles.extend([CirclePrimitive(*xy(-1120,d),20),CirclePrimitive(*xy(d,1120),20)])
    # A short exterior stroke connects the through-axis to its opposite bubble.
    circles.append(CirclePrimitive(*xy(1280,220),20))
    lines.append(LinePrimitive(*xy(1100,220),*xy(1260,220)))
    lines.extend(LinePrimitive(*xy(-850,d),*xy(850,d)) for d in (-230,-210))
    # A column circle and an outlier at a plausible endpoint are not bubbles.
    circles.extend([CirclePrimitive(*xy(220,220),20),CirclePrimitive(*xy(1180,-660),80)])
    frames = _frame_set(lines,3200,15,circles=circles)
    out = detect_grid_and_annotations(lines,[],circles,[],frames,_ink(lines,3200))
    assert isinstance(out,GridAnnotResult)
    assert out.grid_line_indices == set(range(8))
    assert out.grid_line_confidence.keys() == out.grid_line_indices
    assert all(0 < value <= 1 for value in out.grid_line_confidence.values())
    assert out.axis_orientations_rad == pytest.approx(np.radians([15,105]))
    assert out.grid_circle_indices == set()
    assert out.annotation_circle_indices == set(range(9))
    assert out.axis_bubbles == [(c.cx,c.cy,c.r,i) for i,c in enumerate(circles[:9])]
    assert out.annotation_line_indices == {8}
    assert out.beam_overlap_candidates == {2}
    assert all(l.semantic is None for l in lines)


def test_small_dashed_lattice_keeps_labelled_circles():
    xy = _transform(0,(500,500))
    lines = _wing(xy,(-240,0,240),380,dashed=True)
    circles = [CirclePrimitive(l.x1-14,l.y1,14) if i%2==0
               else CirclePrimitive(l.x1,l.y1+14,14) for i,l in enumerate(lines)]
    texts = [TextPrimitive(c.cx,c.cy,t,12) for c,t in zip(circles,"A1B2C3")]
    out = detect_grid_and_annotations(lines,[],circles,texts,_frame_set(lines,1000),context=_context(1000))
    assert out.grid_line_indices == out.grid_circle_indices == set(range(6))
    assert not out.annotation_circle_indices


@pytest.mark.parametrize("size,degrees", [(1000, 0), (3200, 15)])
def test_outer_bubble_bands_complete_short_axes_without_extending_the_core(size, degrees):
    xy = _transform(degrees, (size / 2, size / 2))
    bay, end = .2 * size, .36 * size
    radius = .012 * size
    edge = end + 7 * radius
    lines = _wing(xy, (-bay, 0, bay), end)
    circles = []
    for d in (-bay, bay):
        circles.extend([CirclePrimitive(*xy(-edge, d), radius),
                        CirclePrimitive(*xy(d, edge), radius)])

    # Two secondary axes cross only one main axis each. Their exterior
    # leaders and bubbles belong to the same bands as the four anchors.
    d = .5 * bay
    circles.extend([CirclePrimitive(*xy(-edge, d), radius),
                    CirclePrimitive(*xy(d + radius, edge), radius)])
    diagonal = radius / math.sqrt(2)
    lines.extend([LinePrimitive(*xy(-edge + radius, d), *xy(-end, d)),
                  LinePrimitive(*xy(-end, d), *xy(-d, d)),
                  LinePrimitive(*xy(d, end), *xy(d, edge - radius)),
                  LinePrimitive(*xy(d, d), *xy(d, end)),
                  LinePrimitive(*xy(d + radius - diagonal, edge - diagonal), *xy(d, edge - radius))])
    # Interior symbols, an outlier radius, and a lone opposite-side
    # bubble cannot supply the two anchors needed to complete a band.
    circles.extend([CirclePrimitive(*xy(0, d), radius),
                    CirclePrimitive(*xy(-edge, -d), 2 * radius),
                    CirclePrimitive(*xy(edge, bay), radius),
                    CirclePrimitive(*xy(edge, d), radius)])
    frames = _frame_set(lines, size, degrees, circles=circles)
    out = detect_grid_and_annotations(lines, [], circles, [], frames, context=_context(size))
    assert out.annotation_circle_indices == set(range(6)) | {8}
    assert {i for *_, i in out.axis_bubbles} == out.annotation_circle_indices
    assert out.annotation_line_indices == {6, 8, 10}
    assert out.grid_line_indices == set(range(6)) | {7, 9}
    assert out.grid_line_confidence.keys() == out.grid_line_indices


def test_legacy_small_labelled_pair_inside_frame():
    lines = [LinePrimitive(200,94,200,620,is_dashed=True),
             LinePrimitive(94,200,760,200,is_dashed=True),
             LinePrimitive(20,20,980,20),LinePrimitive(980,20,980,780),
             LinePrimitive(980,780,20,780),LinePrimitive(20,780,20,20),
             LinePrimitive(460,200,540,200)]
    circles = [CirclePrimitive(200,80,14),CirclePrimitive(80,200,14)]
    texts = [TextPrimitive(200,80,"1",12),TextPrimitive(80,200,"A",12)]
    out = detect_grid_and_annotations(lines,[],circles,texts,None,context=DrawingContext("arch",1000,800))
    assert out.grid_line_indices == out.grid_circle_indices == {0,1}
    no_ocr = detect_grid_and_annotations(lines,[],circles,[],None,context=_context(1000))
    assert not no_ocr.grid_line_indices


@pytest.mark.parametrize("case",["stairs","mesh","table","short","uncrossed","peeling"])
def test_reject_dense_and_non_lattice_geometry(case):
    xy = _transform(0,(500,500))
    if case=="stairs":
        lines = [LinePrimitive(100,y,900,y) for y in range(100,901,14)]
        lines.extend(LinePrimitive(x,100,x,900) for x in (100,900))
    elif case=="mesh":
        lines = _wing(xy,range(-300,301,40),400)
    elif case=="table":
        lines = _wing(xy,range(-300,301,100),300)
    elif case=="short":
        lines = _wing(xy,(-100,0,100),145)
    elif case=="uncrossed":
        lines = [LinePrimitive(20,y,480,y) for y in (100,200,300)]
        lines += [LinePrimitive(x,500,x,960) for x in (600,700,800)]
    else:
        # Initially four nodes have degree three. Deleting the two incomplete
        # axes makes every other node fall below the threshold.
        lines = _wing(xy,(-200,0,200),400)
        lines[-2].x2 = 590
    out = detect_grid_and_annotations(lines,[],[],[],None,context=_context(1000))
    assert not out.grid_line_indices
    assert not out.axis_orientations_rad


def test_all_active_frames_and_door_scale():
    left = _wing(_transform(0,(920,1750)),(-300,0,300),690)
    right = _wing(_transform(21.7,(2600,1750)),(-300,0,300),690)
    lines = left+right
    frames = _frame_set(lines,3500,0,21.7)
    out = detect_grid_and_annotations(lines,[],[],[],frames,context=_context(3500))
    assert out.grid_line_indices == set(range(12))
    assert sorted(out.axis_orientations_rad) == pytest.approx(np.radians([0,21.7,90,111.7]))
    tighter = replace(frames,scale=replace(frames.scale,door_r_median=180))
    assert not detect_grid_and_annotations(lines,[],[],[],tighter,context=_context(3500)).grid_line_indices


@pytest.mark.parametrize("dot",[False,True])
def test_dashes_are_grouped_without_flags(dot):
    lines = []
    for offset in (200,400,600):
        for i,start in enumerate(range(80,720,20)):
            end = start + (3 if dot and i%2 else 12)
            lines.extend([LinePrimitive(start,offset,end,offset),LinePrimitive(offset,end,offset,start)])
    out = detect_grid_and_annotations(lines,[],[],[],None,context=_context(800))
    assert out.grid_line_indices == set(range(len(lines)))


def test_mask_supplies_missing_geometry_and_vetoes_unsupported_grid():
    xy = _transform(0,(500,500))
    axes = _wing(xy,(-200,0,200),400)
    fragments = _wing(xy,(-200,0,200),95)
    frames = _frame_set(axes,1000,0)
    raster = _ink(axes,1000)
    out = detect_grid_and_annotations(fragments,[],[],[],frames,raster)
    assert out.grid_line_indices == set(range(6))
    raster.ink_mask[:]=False
    assert not detect_grid_and_annotations(axes,[],[],[],frames,raster).grid_line_indices
    gated = detect_grid_and_annotations(axes,[],[],[],frames,context=_context(1000),allowed_semantics={"wall"})
    assert not (gated.grid_line_indices or gated.grid_line_confidence or gated.beam_overlap_candidates)


@pytest.mark.parametrize("degrees",[0,15])
def test_dimension_rail_parallel_ticks_and_witnesses(degrees):
    xy = _transform(degrees,(500,500))
    lines = [LinePrimitive(*xy(-220,0),*xy(220,0))]
    for d in (-220,0,220):
        lines.extend([LinePrimitive(*xy(d-4,4),*xy(d+4,-4)),LinePrimitive(*xy(d,-8),*xy(d,65))])
    lines.append(LinePrimitive(*xy(-220,16),*xy(220,16)))
    texts = [TextPrimitive(*xy(-120,-7),"3600",11,rotate_deg=degrees)]
    out = detect_grid_and_annotations(lines,[],[],texts,None,context=_context(1000))
    assert out.annotation_line_indices == set(range(7))
    assert not out.grid_line_indices


def test_numeric_pair_requires_compatible_tick_direction():
    lines = [LinePrimitive(220,145,440,145),LinePrimitive(216,149,224,141),
             LinePrimitive(436,149,444,141)]
    texts = [TextPrimitive(320,138,"3600",11)]
    out = detect_grid_and_annotations(lines,[],[],texts,None,context=_context(1000))
    assert out.annotation_line_indices == {0,1,2}
    raster = detect_grid_and_annotations(lines[:1],[],[],texts,None,_ink(lines,1000))
    assert raster.annotation_line_indices == {0}
    lines[-1] = LinePrimitive(436,141,444,149)
    assert not detect_grid_and_annotations(lines,[],[],texts,None,context=_context(1000)).annotation_line_indices


@pytest.mark.parametrize("vertical, duplicate_mark", [(False, False), (True, False), (False, True)])
def test_raster_ticks_protect_only_the_through_axis(vertical, duplicate_mark):
    xy = _transform(90 if vertical else 0, (500, 500))
    lines = _wing(xy, (-220, 0, 220), 400)
    # This shorter dimension rail occupies the very same pixels as the axis.
    lines.append(LinePrimitive(*xy(-140, 0), *xy(140, 0)))
    ticks = []
    for d in (-100, 40, 100):
        lines.append(LinePrimitive(*xy(d, -8), *xy(d, 65)))
        ticks.append(LinePrimitive(*xy(d - 4, 4), *xy(d + 4, -4)))
    if duplicate_mark:
        # Two exports of the same slash do not make a vector dimension chain.
        lines.extend([ticks[0], replace(ticks[0])])
    raster = _ink(lines + ticks, 1000)
    out = detect_grid_and_annotations(lines, [], [], [], _frame_set(lines, 1000, 0), raster)
    assert out.grid_line_indices == set(range(6))
    assert out.annotation_line_indices == set(range(6, len(lines)))
    assert out.grid_line_confidence.keys() == out.grid_line_indices


def test_perpendicular_dimension_ticks_do_not_remove_a_through_axis():
    xy = _transform(0, (500, 500))
    lines = _wing(xy, (-220, 0, 220), 400)
    for d in (-100, 40, 100):
        lines.append(LinePrimitive(*xy(d, 0), *xy(d, 65)))
        for y in (0, 65):
            lines.append(LinePrimitive(*xy(d - 4, y - 4), *xy(d + 4, y + 4)))
    texts = [TextPrimitive(*xy(d - 6, 30), "1200", 10, rotate_deg=90) for d in (-100, 40, 100)]
    out = detect_grid_and_annotations(lines, [], [], texts, _frame_set(lines, 1000, 0), _ink(lines, 1000))
    assert out.grid_line_indices == set(range(6))
    assert out.annotation_line_indices == set(range(6, len(lines)))


def test_raster_ticks_on_full_span_outer_axis_near_ends_of_crossing_lines():
    xy = _transform(0, (500, 500))
    lines = _wing(xy, (-220, 0, 220), 400)
    # The outer row has the same ends as all three core rows, but lies
    # only 50 pixels from the ends of the columns (inside the 8% margin).
    lines.append(LinePrimitive(*xy(-400, -350), *xy(400, -350)))
    ticks = []
    for d in (-100, 40, 100):
        lines.append(LinePrimitive(*xy(d, -358), *xy(d, -300)))
        ticks.append(LinePrimitive(*xy(d - 4, -346), *xy(d + 4, -354)))
    out = detect_grid_and_annotations(lines, [], [], [], _frame_set(lines, 1000, 0),
                                      _ink(lines + ticks, 1000))
    assert out.grid_line_indices == set(range(7))
    assert out.annotation_line_indices == {7, 8, 9}


@pytest.mark.parametrize("numeric", [False, True])
def test_confirmed_dimension_across_lattice_stays_annotation(numeric):
    xy = _transform(0, (500, 500))
    lines = _wing(xy, (-220, 0, 220), 400)
    lines.append(LinePrimitive(*xy(-400, 120), *xy(400, 120)))
    ticks = []
    for d in (-400, 40, 400):
        lines.append(LinePrimitive(*xy(d, 112), *xy(d, 185)))
        ticks.append(LinePrimitive(*xy(d - 4, 124), *xy(d + 4, 116)))
    texts = [TextPrimitive(*xy(-150, 112), "3600", 12)] if numeric else []
    if not numeric:
        lines.extend(ticks)
    out = detect_grid_and_annotations(lines, [], [], texts, _frame_set(lines, 1000, 0),
                                      _ink(lines + ticks, 1000))
    assert out.grid_line_indices == set(range(6))
    assert out.annotation_line_indices == set(range(6, len(lines)))


def test_elevation_title_section_and_repeated_arc_markers():
    lines = [LinePrimitive(90,200,100,210),LinePrimitive(100,210,110,200),
             LinePrimitive(90,200,170,200),LinePrimitive(90,450,330,450),
             LinePrimitive(90,458,330,458),LinePrimitive(400,300,414,307),
             LinePrimitive(400,300,414,293),LinePrimitive(400,300,490,300),
             LinePrimitive(100,600,600,600)]
    texts = [TextPrimitive(122,195,"±0.000",12), TextPrimitive(100,440,"一层平面图 1:100",26),
             TextPrimitive(493,305,"A",12)]
    arcs = [ArcPrimitive(x-3,600,3,3,0,0,x+3,600) for x in (100,250,600)]
    arcs.append(ArcPrimitive(300,700,50,50,0,1,350,750))
    out = detect_grid_and_annotations(lines,arcs,[],texts,None,context=_context(1000))
    assert out.annotation_line_indices == set(range(len(lines)))
    assert out.annotation_arc_indices == {0,1,2}

