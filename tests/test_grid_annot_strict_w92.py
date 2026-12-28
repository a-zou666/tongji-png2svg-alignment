"""Regression tests for axis ownership using only the public grid detector."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import CirclePrimitive, DrawingContext, LinePrimitive, TextPrimitive
from png2svg.semantics_grid_annot import detect_grid_and_annotations


def _detect(lines, circles=(), texts=(), mask=None):
    return detect_grid_and_annotations(
        lines, [], circles, texts, frameset=None,
        artifacts=SimpleNamespace(ink_mask=mask) if mask is not None else None,
        context=DrawingContext("synthetic", 800, 800),
    )


def _grid(intervals=((100, 700),), *, dashed=False):
    lines = []
    for offset in (220, 400, 580):
        for lo, hi in intervals:
            lines.append(LinePrimitive(lo, offset, hi, offset, is_dashed=dashed))
            lines.append(LinePrimitive(offset, hi, offset, lo, is_dashed=dashed))
    return lines


def _axis_mask(circles):
    mask = np.zeros((800, 800), dtype=bool)
    for offset in (220, 400, 580):
        mask[offset, 100:701] = True
        mask[100:701, offset] = True
    y, x = np.ogrid[:800, :800]
    for c in circles:
        mask[np.abs(np.hypot(x - c.cx, y - c.cy) - c.r) <= 0.6] = True
    return mask


def test_inclusive_fill_threshold_and_one_pixel_below():
    # Half-pixel centers give exactly 40 samples inside each 0.65 r disk.
    circles = [CirclePrimitive(75.5, y, 5.5) for y in (220, 400, 580)]
    texts = [TextPrimitive(c.cx, c.cy, label, 7) for c, label in zip(circles, "ABC")]
    mask = _axis_mask(circles)
    y, x = np.ogrid[:800, :800]
    for c, count in zip(circles, (22, 21, 0)):
        rows, cols = np.nonzero(np.hypot(x - c.cx, y - c.cy) <= 0.65 * c.r)
        assert len(rows) == 40
        mask[rows[:count], cols[:count]] = True

    out = _detect(_grid(), circles, texts, mask)
    assert out.annotation_circle_indices == {1, 2}
    assert not out.grid_circle_indices
    assert {i for *_, i in out.axis_bubbles} == {1, 2}
    assert out.protected_circle_indices == (1, 2)
    assert out.axis_bubble_regions == tuple((c.cx, c.cy, c.r) for c in circles[1:])


def test_minimum_radius_filled_disk_cannot_claim_a_radial_leader():
    circle = CirclePrimitive(750, 400, 5)
    lines = _grid() + [LinePrimitive(700, 400, 745, 400)]
    mask = _axis_mask([circle])
    mask[400, 700:746] = True
    hollow = _detect(lines, [circle], mask=mask)
    assert hollow.protected_circle_indices == (0,)
    assert hollow.annotation_line_indices == {6}

    y, x = np.ogrid[:800, :800]
    mask[(x - circle.cx)**2 + (y - circle.cy)**2 <= circle.r**2] = True

    out = _detect(lines, [circle], mask=mask)
    assert set(range(6)) <= out.grid_line_indices
    assert not out.axis_bubbles
    assert not out.protected_circle_indices
    assert not out.axis_bubble_regions
    assert not out.annotation_circle_indices
    assert not out.grid_circle_indices
    assert not out.annotation_line_indices


def test_hollow_numeric_and_letter_bubbles_on_dashed_axes_are_protected():
    circles = [CirclePrimitive(70, 220, 12), CirclePrimitive(400, 70, 12)]
    texts = [TextPrimitive(70, 220, "1", 11), TextPrimitive(400, 70, "A", 11)]
    mask = _axis_mask(circles)
    mask[215:226, 70] = True
    rows = np.arange(65, 76)
    spread = (rows - 65) // 2
    mask[rows, 400 - spread] = mask[rows, 400 + spread] = True
    mask[71, 397:404] = True

    out = _detect(_grid(dashed=True), circles, texts, mask)
    assert out.grid_circle_indices == {0, 1}
    assert not out.annotation_circle_indices
    assert out.axis_bubbles == [(c.cx, c.cy, c.r, i) for i, c in enumerate(circles)]
    assert out.protected_circle_indices == (0, 1)


def test_lone_unlabelled_bubble_is_protected_by_its_radial_leader():
    lines = _grid() + [LinePrimitive(700, 400, 736, 400)]
    out = _detect(lines, [CirclePrimitive(748, 400, 12)])
    assert out.annotation_circle_indices == {0}
    assert out.protected_circle_indices == (0,)
    assert out.axis_bubbles == [(748, 400, 12, 0)]
    assert out.annotation_line_indices == {6}
    assert out.grid_line_indices == set(range(6))


def test_section_diameter_and_leader_are_owned_together():
    lines = _grid() + [LinePrimitive(54, 400, 86, 400), LinePrimitive(70, 416, 70, 460)]
    out = _detect(lines, [CirclePrimitive(70, 400, 16)])
    assert out.annotation_circle_indices == {0}
    assert out.annotation_line_indices == {6, 7}
    assert out.grid_line_indices == set(range(6))
    assert not out.axis_bubbles
    assert not out.protected_circle_indices


def test_section_diameter_without_leader_requires_both_labels():
    circle = CirclePrimitive(400, 400, 16)
    divider = LinePrimitive(384, 400, 416, 400)
    texts = [TextPrimitive(400, 393, "B", 9), TextPrimitive(400, 407, "3", 9)]
    out = _detect([divider], [circle], texts)
    assert out.annotation_circle_indices == out.annotation_line_indices == {0}
    incomplete = _detect([divider], [circle], texts[:1])
    assert not incomplete.annotation_circle_indices
    assert not incomplete.annotation_line_indices


def _fragments(lengths):
    intervals = []
    lo = 100
    for length in lengths:
        intervals.append((lo, lo + length))
        lo += length + 8
    return _grid(intervals)


@pytest.mark.parametrize("lengths", [(17,) * 24, (24, 3) * 14], ids=["dash", "dash-dot"])
def test_unflagged_periodic_strokes_recover_every_grid_segment(lengths):
    lines = _fragments(lengths)
    out = _detect(lines)
    assert out.grid_line_indices == set(range(len(lines)))
    assert out.grid_line_confidence.keys() == out.grid_line_indices
    assert not out.annotation_line_indices


def test_grouped_long_and_short_strokes_are_not_alternating_dash_dots():
    # Same lengths, gaps and coverage as the dash-dot lattice, in a different order.
    out = _detect(_fragments((24, 24, 3, 3) * 7))
    assert not out.grid_line_indices
    assert not out.axis_orientations_rad


def test_fractional_rotation_is_fitted_from_fragments_without_a_frame():
    theta = math.radians(17.375)
    cosine, sine = math.cos(theta), math.sin(theta)

    def rotate(x, y):
        dx, dy = x - 400, y - 400
        return 400 + cosine * dx - sine * dy, 400 + sine * dx + cosine * dy

    lines = [
        LinePrimitive(*rotate(line.x1, line.y1), *rotate(line.x2, line.y2))
        for line in _fragments((24, 3) * 14)
    ]
    out = _detect(lines)
    assert out.axis_orientations_rad == pytest.approx([theta, theta + math.pi / 2], abs=1e-7)
    assert out.grid_line_indices == set(range(len(lines)))
    assert not out.annotation_line_indices
