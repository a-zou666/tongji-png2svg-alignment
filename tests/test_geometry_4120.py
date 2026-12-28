"""Pixel parity, physical thickness and geometric recovery on CAD rasters."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import CirclePrimitive, LinePrimitive, PreprocessArtifacts
from png2svg.geometry import (
    _remove_duplicate_micro_fragments,
    _try_fit_arc,
    extract_geometric_primitives,
    skeletonize_zhang_suen,
    svg_arc_midpoint,
)


def _artifacts(ink: np.ndarray, graphic: np.ndarray | None = None) -> PreprocessArtifacts:
    gray = np.where(ink, np.uint8(0), np.uint8(255))
    if graphic is None:
        graphic = ink.copy()
    return PreprocessArtifacts(
        width=ink.shape[1],
        height=ink.shape[0],
        rgb=np.broadcast_to(gray[..., None], (*gray.shape, 3)),
        gray=gray,
        ink_mask=ink,
        graphic_mask=graphic,
        text_mask=ink & ~graphic,
        glyph_components=[],
    )


def _dense_reference(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Independent dense Zhang-Suen predicates with live clockwise corner cleanup."""
    buf = np.pad(mask, 1)
    center = buf[1:-1, 1:-1]
    p = (
        buf[:-2, 1:-1], buf[:-2, 2:], buf[1:-1, 2:], buf[2:, 2:],
        buf[2:, 1:-1], buf[2:, :-2], buf[1:-1, :-2], buf[:-2, :-2],
    )
    n, e, s, w = p[::2]
    for _ in range(iterations):
        changed = False
        for step in (0, 1):
            count = np.sum(p, axis=0)
            transitions = sum(~p[i] & p[(i + 1) % 8] for i in range(8))
            if step == 0:
                blocked = (n & e & s) | (e & s & w)
            else:
                blocked = (n & e & w) | (n & s & w)
            remove = center & (count >= 2) & (count <= 6) & (transitions == 1) & ~blocked
            changed |= bool(remove.any())
            center[remove] = False
        if not changed:
            break

    for _ in range(2):
        center[n & e & ~(s | w | p[5])] = False
        center[e & s & ~(n | w | p[7])] = False
        center[s & w & ~(n | e | p[1])] = False
        center[w & n & ~(s | e | p[3])] = False
    return center


@pytest.mark.parametrize("iterations", [0, 1, 2, 60])
def test_sparse_thinning_matches_every_reference_pixel(iterations: int) -> None:
    rng = np.random.default_rng(4120)
    mask = rng.random((157, 209)) < 0.33
    mask[0:18, :97] = True
    mask[71:79, :] = True
    mask[20:, 136:148] = True
    mask[-13:, -13:] = True
    for view in (mask, mask.T, mask[::2, ::-1]):
        before = view.copy()
        expected = _dense_reference(view, iterations)
        actual = skeletonize_zhang_suen(view, max_iters=iterations)
        assert actual.dtype == bool
        assert np.count_nonzero(actual ^ expected) == 0
        np.testing.assert_array_equal(view, before)


def test_sparse_thinning_4120_runtime() -> None:
    mask = np.zeros((2913, 4120), dtype=bool)
    for shift in range(3):
        mask[14 + shift::72, :] = True
        mask[:, 12 + shift::78] = True
    mask[420:443, 100:2500] = True
    start = time.perf_counter()
    skeleton = skeletonize_zhang_suen(mask)
    elapsed = time.perf_counter() - start
    assert 250_000 < np.count_nonzero(skeleton) < 350_000
    assert elapsed < 1.0, f"Thinning took {elapsed:.4f}s"


def test_fragmented_15_degree_line_recovers_one_supported_segment() -> None:
    y, x = np.ogrid[:575, :2100]
    slope = math.tan(math.radians(15))
    ink = (abs(y - 25.5 - (x - 60) * slope) < 1.15) & (x >= 60) & (x <= 1900)
    # No graphic chain can span more than eight columns, but the ink is intact.
    graphic = ink & ((x - 60) % 9 != 8)
    lines, arcs, circles = extract_geometric_primitives(_artifacts(ink, graphic))
    assert not arcs and not circles
    (line,) = lines
    assert (line.x1, line.x2) == pytest.approx((60, 1900), abs=1)
    assert (line.y1, line.y2) == pytest.approx((25.5, 25.5 + 1840 * slope), abs=0.5)
    assert line.ink_width == pytest.approx(2.0, abs=0.25)
    assert line.stroke_width == 1.5


def test_projection_keeps_true_gaps_and_parallel_boundaries() -> None:
    y, x = np.ogrid[:320, :900]
    offset = y - 34 - (x - 35) * math.tan(math.radians(15))
    region = (x >= 35) & (x <= 835)
    ink = region & ((abs(offset) < 1.1) | ((abs(offset - 7) < 1.1) & (abs(x - 400) > 12)))
    graphic = ink & ((x - 35) % 11 != 10)
    lines, arcs, circles = extract_geometric_primitives(_artifacts(ink, graphic))
    assert not arcs and not circles
    assert len(lines) == 3
    spans = sorted((min(p.x1, p.x2), max(p.x1, p.x2)) for p in lines)
    np.testing.assert_allclose(spans, [(35, 387), (35, 835), (413, 835)], atol=2)


def test_short_duplicate_fragments_are_removed_without_erasing_long_parallel_lines() -> None:
    lines = [
        LinePrimitive(20, 20, 20, 25),
        LinePrimitive(21, 20, 21, 25),
        LinePrimitive(40, 20, 40, 30),
        LinePrimitive(42, 20, 42, 30),
    ]
    _remove_duplicate_micro_fragments(lines)
    assert len(lines) == 3
    assert any((line.x1, line.x2) == (20, 20) for line in lines)
    assert any((line.x1, line.x2) == (40, 40) for line in lines)
    assert any((line.x1, line.x2) == (42, 42) for line in lines)


def test_giant_arc_and_straight_line_have_distinct_models() -> None:
    img = Image.new("L", (2400, 920))
    draw = ImageDraw.Draw(img)
    draw.arc((-300, 100, 2700, 3100), 235, 305, fill=255, width=1)
    draw.line((70, 700, 2300, 840), fill=255, width=1)
    lines, arcs, circles = extract_geometric_primitives(_artifacts(np.asarray(img) > 0))
    assert not circles
    (arc,) = arcs
    (line,) = lines
    assert (arc.cx, arc.cy, arc.rx, arc.ry) == pytest.approx((1200, 1600, 1500, 1500), abs=2)
    midpoint = svg_arc_midpoint(arc.x1, arc.y1, arc.rx, arc.large_arc, arc.sweep, arc.x2, arc.y2)
    assert midpoint is not None
    assert midpoint[:2] == pytest.approx((1200, 100), abs=1)
    assert abs(line.x2 - line.x1) >= 2228
    assert arc.ink_width == pytest.approx(1.0, abs=0.2)
    assert arc.stroke_width == line.stroke_width == 1.5


def test_large_radius_support_and_absolute_residual_limits() -> None:
    # A nonuniform angular sampling across the branch cut places the middle
    # chain index far from the true angular midpoint.
    t = np.linspace(0, 1, 2001)
    phi = np.radians(154 + 48 * t**2)
    unit = np.column_stack((np.cos(phi), np.sin(phi)))
    points = 2525.0 * unit
    limit = 2.0 * math.hypot(4120, 2913)
    result = _try_fit_arc(points[::-1], max_r=limit)
    assert result is not None
    assert result[0].sweep == 0
    assert result[3] == pytest.approx(2525, abs=0.01)
    assert _try_fit_arc(points, max_r=2000) is None

    # Independently exercise the RMS and worst-pixel limits.
    noisy = points + (1.2 * (-1.0) ** np.arange(len(t)))[:, None] * unit
    assert _try_fit_arc(noisy, max_r=limit) is None
    outlier = points.copy()
    outlier[743] += 2.4 * unit[743]
    assert _try_fit_arc(outlier, max_r=limit) is None
    shallow = np.radians(6 * t)
    assert _try_fit_arc(1500 * np.column_stack((np.cos(shallow), np.sin(shallow)))) is None


@pytest.mark.parametrize("width", [500, 2000, 4120])
def test_physical_thickness_and_canonical_stroke(width: int) -> None:
    ink = np.zeros((150, width), dtype=bool)
    for i, thickness in enumerate((1, 2, 2, 3, 5)):
        y = 12 + i * 27
        ink[y:y + thickness, 16:width - 16] = True
    lines, arcs, circles = extract_geometric_primitives(_artifacts(ink))
    assert not arcs and not circles
    lines.sort(key=lambda p: p.y1)
    assert [p.ink_width for p in lines] == [1, 2, 2, 3, 5]
    expected = [1.5, 1.5, 1.5, 1.5, 5] if width >= 2000 else [1, 2, 2, 3, 5]
    assert [p.stroke_width for p in lines] == expected


def test_small_rings_survive_empty_graphics_and_deduplicate() -> None:
    img = Image.new("L", (2100, 110))
    draw = ImageDraw.Draw(img)
    draw.ellipse((36, 36, 44, 44), outline=255, width=1)
    ink = np.asarray(img) > 0
    art = _artifacts(ink, np.zeros_like(ink))
    art.small_rings = [(40, 40, 4), (43, 40, 6.5)]
    lines, arcs, circles = extract_geometric_primitives(art)
    assert not lines and not arcs
    (ring,) = circles
    assert isinstance(ring, CirclePrimitive)
    assert (ring.cx, ring.cy, ring.r) == (40, 40, 4)
    assert ring.ink_width is not None and ring.stroke_width == 1.5

    draw.ellipse((100, 30, 120, 50), outline=255, width=1)
    draw.arc((160, 20, 200, 60), 0, 120, fill=255, width=1)
    draw.ellipse((248, 38, 252, 42), fill=255)
    art = _artifacts(np.asarray(img) > 0)
    art.small_rings = [(40, 40, 4), (110, 40, 10), (180, 40, 20)]
    _, arcs, circles = extract_geometric_primitives(art)
    assert sorted(p.cx for p in circles) == pytest.approx([40, 110], abs=1)
    assert len(arcs) == 1 and arcs[0].rx == pytest.approx(20, abs=2)
