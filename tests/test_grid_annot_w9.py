"""Ink-filled column dots must remain available to structural detection."""

from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import CirclePrimitive, LinePrimitive, TextPrimitive
from png2svg.semantics_grid_annot import detect_grid_and_annotations


@pytest.fixture
def axis_scene():
    mask = np.zeros((800, 800), dtype=bool)
    lines = []
    for offset in (160, 280, 400):
        lines.append(LinePrimitive(90, offset, 470, offset, is_dashed=True))
        lines.append(LinePrimitive(offset, 90, offset, 470, is_dashed=True))
        mask[offset, 90:471] = True
        mask[90:471, offset] = True

    # Two hollow bubbles, then a solid dot with a spurious OCR label.
    circles = [CirclePrimitive(60, y, 8.5) for y in (160, 280, 400)]
    texts = [TextPrimitive(c.cx, c.cy, str(i), 10) for i, c in enumerate(circles, 1)]
    mask[156:165, 60] = True
    mask[276:285, 60] = True

    # A nearby stroke resembles a leader. Alignment with the second bubble
    # would protect this unlabelled dot beyond the end of the short grid.
    circles.append(CirclePrimitive(620, 280, 8.5))
    lines.append(LinePrimitive(620, 289, 620, 340))
    mask[289:341, 620] = True
    y, x = np.ogrid[:800, :800]
    for i, c in enumerate(circles):
        distance = np.hypot(x - c.cx, y - c.cy)
        mask[np.abs(distance - c.r) <= 0.75] = True
        if i >= 2:
            # 69 of the 97 pixels in the inner disk are ink.
            mask[distance <= 4.75] = True
    return detect_grid_and_annotations(
        lines, [], circles, texts, None, artifacts=SimpleNamespace(ink_mask=mask)
    )


def test_solid_disks_cannot_be_claimed_by_axes_or_leader_protection(axis_scene):
    assert {2, 3}.isdisjoint(axis_scene.protected_circle_indices)
    assert {2, 3}.isdisjoint(axis_scene.annotation_circle_indices)
    assert {2, 3}.isdisjoint(axis_scene.grid_circle_indices)
    assert {i for *_, i in axis_scene.axis_bubbles}.isdisjoint({2, 3})
    assert len(axis_scene.axis_bubble_regions) == 2


def test_hollow_labelled_axis_bubbles_are_preserved(axis_scene):
    assert axis_scene.grid_line_indices == set(range(6))
    assert axis_scene.grid_circle_indices == {0, 1}
    assert axis_scene.protected_circle_indices == (0, 1)


def test_filled_dot_with_divider_and_leader_is_not_a_section_marker():
    mask = np.zeros((200, 200), dtype=bool)
    y, x = np.ogrid[:200, :200]
    mask[(x - 100)**2 + (y - 100)**2 <= 8.5**2] = True
    mask[100, 108:151] = True
    lines = [LinePrimitive(91.5, 100, 108.5, 100), LinePrimitive(108.5, 100, 150, 100)]
    out = detect_grid_and_annotations(
        lines, [], [CirclePrimitive(100, 100, 8.5)], [], None,
        artifacts=SimpleNamespace(ink_mask=mask),
    )
    assert not out.annotation_circle_indices
    assert not out.annotation_line_indices
