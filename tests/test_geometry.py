"""Synthetic unit tests and runtime benchmark for geometry extraction and topology."""

from __future__ import annotations

import math
import time

import numpy as np
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
)
from png2svg.geometry import extract_geometric_primitives, svg_arc_midpoint
from png2svg.topology import refine_topology


def _make_artifacts(img: Image.Image) -> PreprocessArtifacts:
    """Build PreprocessArtifacts directly from a binary/RGB PIL canvas."""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    ink = gray < 128
    h, w = gray.shape
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return PreprocessArtifacts(
        width=w,
        height=h,
        rgb=rgb,
        gray=gray,
        ink_mask=ink,
        graphic_mask=ink.copy(),
        text_mask=np.zeros_like(ink, dtype=bool),
        glyph_components=[],
    )


def _line_angle_deg(ln: LinePrimitive) -> float:
    ang = math.degrees(math.atan2(ln.y2 - ln.y1, ln.x2 - ln.x1)) % 180.0
    return ang


def test_synthetic_mixed_cad_scene() -> None:
    """Recover rectangle, diagonal, dashed grid, standalone circle, quarter-arc, and T-junction."""
    w, h = 640, 480
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    # 1. Rectangle frame (40, 40) -> (200, 140)
    draw.rectangle((40, 40, 200, 140), outline="black", width=2)

    # 2. Standalone diagonal line
    draw.line((250, 40, 350, 140), fill="black", width=2)

    # 3. Dashed grid line (horizontal at y=220, dash=18, gap=12)
    x = 40
    while x < 340:
        draw.line((x, 220, x + 18, 220), fill="black", width=2)
        x += 30

    # 4. Standalone circle (cx=460, cy=100, r=25)
    draw.ellipse((460 - 25, 100 - 25, 460 + 25, 100 + 25), outline="black", width=2)

    # 5. Standalone 90 deg quarter-arc (door swing, center=(420, 340), r=60, 270..360 deg)
    arc_cx, arc_cy, arc_r = 420.0, 340.0, 60.0
    draw.arc(
        (arc_cx - arc_r, arc_cy - arc_r, arc_cx + arc_r, arc_cy + arc_r),
        start=270,
        end=360,
        fill="black",
        width=2,
    )
    # Expected midpoint at 315 deg
    exp_mid_x = arc_cx + arc_r * math.cos(math.radians(315.0))
    exp_mid_y = arc_cy + arc_r * math.sin(math.radians(315.0))

    # 6. L-corner + T-junction
    draw.line((60, 300, 220, 300), fill="black", width=2)
    draw.line((60, 300, 60, 420), fill="black", width=2)
    draw.line((140, 300, 140, 400), fill="black", width=2)

    artifacts = _make_artifacts(img)
    raw_lines, raw_arcs, raw_circles = extract_geometric_primitives(artifacts)
    lines, arcs, circles = refine_topology(raw_lines, raw_arcs, raw_circles, w, h)

    # --- Circle check ---
    assert len(circles) >= 1, f"Expected circle, got {circles}"
    best_c = min(circles, key=lambda c: math.hypot(c.cx - 460.0, c.cy - 100.0))
    assert math.hypot(best_c.cx - 460.0, best_c.cy - 100.0) <= 3.0, f"Circle center off: {best_c}"
    assert abs(best_c.r - 25.0) <= 3.0, f"Circle radius off: {best_c}"

    # --- Quarter-arc check ---
    assert len(arcs) >= 1, f"Expected quarter-arc, got {arcs}"
    arc = arcs[0]
    assert math.isclose(arc.rx, arc.ry, abs_tol=1e-6), f"Arc rx != ry: {arc}"
    assert abs(arc.rx - arc_r) <= 4.0, f"Arc radius off: {arc}"
    mid_res = svg_arc_midpoint(arc.x1, arc.y1, arc.rx, arc.large_arc, arc.sweep, arc.x2, arc.y2)
    assert mid_res is not None
    mx, my, _, _ = mid_res
    mid_err = math.hypot(mx - exp_mid_x, my - exp_mid_y)
    assert mid_err <= 3.5, f"Arc midpoint error too high ({mid_err:.2f}px): {arc}"

    # --- Dashed grid line check ---
    dashed_at_220 = [
        ln
        for ln in lines
        if ln.is_dashed and abs(0.5 * (ln.y1 + ln.y2) - 220.0) <= 3.0
    ]
    assert len(dashed_at_220) >= 6, f"Expected dashed grid segments at y=220, got {len(dashed_at_220)}"

    # --- Orthogonal snapping check on rectangle top edge ---
    rect_top = [
        ln
        for ln in lines
        if abs(0.5 * (ln.y1 + ln.y2) - 40.0) <= 3.0 and abs(ln.x2 - ln.x1) >= 140.0
    ]
    assert rect_top, f"Missing rectangle top edge in {lines}"
    assert rect_top[0].y1 == rect_top[0].y2, f"Expected snapped horizontal edge: {rect_top[0]}"

    # --- Diagonal line check ---
    diag = [
        ln
        for ln in lines
        if abs(_line_angle_deg(ln) - 45.0) <= 2.0 and 240.0 <= 0.5 * (ln.x1 + ln.x2) <= 360.0
    ]
    assert diag, f"Missing 45-deg diagonal line in {lines}"

    # --- T-junction stem snapped cleanly to horizontal bar at y=300 ---
    stem = [
        ln
        for ln in lines
        if abs(0.5 * (ln.x1 + ln.x2) - 140.0) <= 3.0 and abs(ln.y2 - ln.y1) >= 80.0
    ]
    assert stem, f"Missing T-junction vertical stem in {lines}"
    top_y = min(stem[0].y1, stem[0].y2)
    assert abs(top_y - 300.0) <= 2.5, f"T-junction top_y off: {top_y}"


def test_circle_with_crossing_lines() -> None:
    """Recover full circle even when crossed by horizontal/vertical grid lines."""
    w, h = 240, 240
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    cx, cy, r = 120.0, 120.0, 32.0
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline="black", width=2)
    draw.line((40, cy, 200, cy), fill="black", width=2)
    draw.line((cx, 40, cx, 200), fill="black", width=2)

    lines, arcs, circles = extract_geometric_primitives(_make_artifacts(img))
    lines, arcs, circles = refine_topology(lines, arcs, circles, w, h)

    assert len(circles) == 1, f"Expected merged circle, got circles={circles}, arcs={arcs}"
    assert math.hypot(circles[0].cx - cx, circles[0].cy - cy) <= 3.0
    assert abs(circles[0].r - r) <= 3.0
    assert len(arcs) == 0, f"Circle sub-arcs should have merged away, got {arcs}"


def test_refine_topology_dedupe_merge_and_snap() -> None:
    """Verify deduplication, collinear micro-gap merge, angle snap, corner closure, and clamping."""
    lines = [
        # Duplicate slightly offset horizontal lines (one slightly tilted < 2.2 deg)
        LinePrimitive(10.0, 50.0, 100.0, 51.5, confidence=0.9),
        LinePrimitive(12.0, 50.8, 98.0, 51.0, confidence=0.6),
        # Micro-gap collinear dashed pair (gap = 2.5px <= 3.5px)
        LinePrimitive(20.0, 100.0, 40.0, 100.0, is_dashed=True),
        LinePrimitive(42.5, 100.0, 62.5, 100.0, is_dashed=True),
        # Intentional dashed pair (gap = 10px > 3.5px) must NOT merge
        LinePrimitive(20.0, 130.0, 40.0, 130.0, is_dashed=True),
        LinePrimitive(50.0, 130.0, 70.0, 130.0, is_dashed=True),
        # Slightly open L-corner within 3.5px
        LinePrimitive(150.0, 150.0, 220.0, 150.0),
        LinePrimitive(222.0, 152.0, 222.0, 210.0),
        # Degenerate tiny line and out-of-bounds line
        LinePrimitive(10.0, 10.0, 11.5, 10.0),
        LinePrimitive(-10.0, 180.0, 40.0, 180.0),
    ]
    circles = [
        CirclePrimitive(80.0, 80.0, 20.0, confidence=0.95),
        CirclePrimitive(81.0, 80.5, 20.8, confidence=0.5),
        CirclePrimitive(30.0, 30.0, 1.5),  # degenerate
    ]
    arcs = [
        ArcPrimitive(100.0, 80.0, 20.0, 20.0, 0, 1, 80.0, 100.0, cx=80.0, cy=80.0),  # covered by circle
        ArcPrimitive(300.0, 100.0, 40.0, 40.0, 0, 1, 340.0, 140.0, cx=300.0, cy=140.0, confidence=0.9),
        ArcPrimitive(300.5, 100.3, 40.4, 40.4, 0, 1, 340.2, 140.1, cx=300.5, cy=140.2, confidence=0.4),
    ]

    out_lines, out_arcs, out_circles = refine_topology(lines, arcs, circles, 400, 300)

    # Circle deduplicated and degenerate removed
    assert len(out_circles) == 1
    assert math.isclose(out_circles[0].r, 20.0, abs_tol=0.1)

    # Arc covered by circle dropped; duplicate standalone arc deduplicated
    assert len(out_arcs) == 1

    # Duplicate horizontal line at y~51 collapsed to 1 snapped horizontal line
    near_51 = [ln for ln in out_lines if abs(0.5 * (ln.y1 + ln.y2) - 50.75) <= 2.0]
    assert len(near_51) == 1
    assert near_51[0].y1 == near_51[0].y2

    # Micro-gap dashed pair merged preserving is_dashed=True
    near_100 = [ln for ln in out_lines if abs(0.5 * (ln.y1 + ln.y2) - 100.0) <= 1.0]
    assert len(near_100) == 1
    assert near_100[0].is_dashed is True
    assert abs(near_100[0].x1 - 20.0) <= 0.1 and abs(near_100[0].x2 - 62.5) <= 0.1

    # Wide-gap dashed pair NOT merged
    near_130 = [ln for ln in out_lines if abs(0.5 * (ln.y1 + ln.y2) - 130.0) <= 1.0]
    assert len(near_130) == 2

    # L-corner snapped cleanly at (222, 150)
    horiz_150 = [ln for ln in out_lines if abs(ln.y1 - 150.0) <= 1.0 and abs(ln.x1 - 150.0) <= 1.0]
    vert_222 = [ln for ln in out_lines if abs(ln.x1 - 222.0) <= 1.0 and abs(ln.y2 - 210.0) <= 1.0]
    assert horiz_150 and vert_222
    assert math.hypot(horiz_150[0].x2 - vert_222[0].x1, horiz_150[0].y2 - vert_222[0].y1) <= 1e-6

    # Out-of-bounds clamped to >= 0, degenerate removed
    for ln in out_lines:
        assert 0.0 <= ln.x1 <= 400.0 and 0.0 <= ln.x2 <= 400.0
        assert 0.0 <= ln.y1 <= 300.0 and 0.0 <= ln.y2 <= 300.0
        assert math.hypot(ln.x2 - ln.x1, ln.y2 - ln.y1) >= 3.0


def test_runtime_benchmark_1200x900() -> None:
    """Benchmark full extraction + topology refinement on a busy 1200x900 drawing."""
    w, h = 1200, 900
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    # Outer walls and internal partitions
    draw.rectangle((40, 40, 1160, 860), outline="black", width=3)
    for gx in range(200, 1100, 200):
        y = 60
        while y < 840:
            draw.line((gx, y, gx, y + 20), fill="black", width=2)
            y += 34
        draw.ellipse((gx - 22, 40 - 22, gx + 22, 40 + 22), outline="black", width=2)
    for gy in range(220, 800, 180):
        draw.line((40, gy, 1160, gy), fill="black", width=2)
    # Several door arcs
    for dx in (240, 480, 720, 960):
        draw.arc((dx - 55, 220 - 55, dx + 55, 220 + 55), start=0, end=90, fill="black", width=2)

    artifacts = _make_artifacts(img)
    t0 = time.perf_counter()
    raw_lines, raw_arcs, raw_circles = extract_geometric_primitives(artifacts)
    lines, arcs, circles = refine_topology(raw_lines, raw_arcs, raw_circles, w, h)
    elapsed = time.perf_counter() - t0

    assert len(lines) > 20
    assert len(circles) >= 4
    assert len(arcs) >= 4
    assert elapsed < 1.5, f"Pipeline too slow on 1200x900: {elapsed:.3f}s"
