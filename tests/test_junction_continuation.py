"""Wave-9 geometry and context-topology continuation checks."""

from __future__ import annotations

import math
import random
import time
from dataclasses import replace

import numpy as np
import pytest

from png2svg import topology
from png2svg.contracts import LinePrimitive, PreprocessArtifacts, TopologyContext
from png2svg.geometry import _fit_arc_model, _try_fit_arc, extract_geometric_primitives
from png2svg.topology import refine_topology


def _arc_points(radius: float, start: float, end: float, count: int) -> np.ndarray:
    theta = np.linspace(math.radians(start), math.radians(end), count)
    return np.column_stack((40.0 + radius * np.cos(theta), 40.0 + radius * np.sin(theta)))


def test_small_radius_arc_fit_and_svg_chord_guard() -> None:
    points = _arc_points(3.0, 0.0, 95.0, 14)
    model = _fit_arc_model(points, 1.5, 20.0, 10.0, 310.0)
    assert model is not None
    fitted = _try_fit_arc(points, min_r=1.5, max_r=20.0)
    assert fitted is not None
    arc = fitted[0]
    assert arc.rx >= 0.5 * math.hypot(arc.x2 - arc.x1, arc.y2 - arc.y1) - 1e-7


def test_right_angle_is_not_a_small_arc() -> None:
    points = np.array(
        [(30, 30), (31, 30), (32, 30), (32, 31), (32, 32), (32, 33), (32, 34)],
        dtype=float,
    )
    assert _fit_arc_model(points, 1.5, 20.0, 10.0, 310.0) is None


def test_context_cleanup_keeps_parallel_double_line_boundary() -> None:
    lines = [LinePrimitive(20, 50, 100, 50), LinePrimitive(20, 52, 100, 52)]
    out, _, _ = refine_topology(lines, [], [], 120, 120, context=TopologyContext())
    assert len(out) == 2
    assert sorted({round(line.y1, 3) for line in out}) == [50.0, 52.0]


def test_extraction_and_topology_preserve_one_pixel_gap_between_lines() -> None:
    ink = np.zeros((24, 40), dtype=bool)
    ink[[10, 12], 4:35] = True
    gray = np.where(ink, 0, 255).astype(np.uint8)
    artifacts = PreprocessArtifacts(
        width=ink.shape[1],
        height=ink.shape[0],
        rgb=np.repeat(gray[..., None], 3, axis=2),
        gray=gray,
        ink_mask=ink,
        graphic_mask=ink.copy(),
        text_mask=np.zeros_like(ink),
        glyph_components=[],
    )
    lines, arcs, circles = extract_geometric_primitives(artifacts)
    out, _, _ = refine_topology(
        lines, arcs, circles, artifacts.width, artifacts.height, context=TopologyContext(ink_mask=ink)
    )
    assert sorted((line.y1, line.y2) for line in out) == [(10, 10), (12, 12)]


def test_three_and_four_arm_junctions_converge_in_context_path() -> None:
    y_lines = [
        LinePrimitive(15, 60, 59.2, 60.8),
        LinePrimitive(60.7, 60.4, 92, 92),
        LinePrimitive(60.5, 59.1, 92, 28),
    ]
    y_out, _, _ = refine_topology(y_lines, [], [], 120, 120, context=TopologyContext())
    y_points = [
        point
        for line in y_out
        for point in ((line.x1, line.y1), (line.x2, line.y2))
        if math.hypot(point[0] - 60.0, point[1] - 60.0) < 3.0
    ]
    assert len(y_points) >= 3
    assert max(math.hypot(x - y_points[0][0], y - y_points[0][1]) for x, y in y_points) < 0.2

    cross_lines = [
        LinePrimitive(20, 80, 79.1, 80.8),
        LinePrimitive(80.7, 80.3, 80, 20),
        LinePrimitive(80.5, 79.2, 40, 40),
        LinePrimitive(79.0, 80.9, 120, 120),
    ]
    cross_out, _, _ = refine_topology(cross_lines, [], [], 140, 140, context=TopologyContext())
    near = []
    for line in cross_out:
        for point in ((line.x1, line.y1), (line.x2, line.y2)):
            if math.hypot(point[0] - 80.0, point[1] - 80.0) < 3.0:
                near.append(point)
    assert len(near) >= 4
    assert max(math.hypot(x - near[0][0], y - near[0][1]) for x, y in near) < 0.3


def _brute_junction_candidates(
    lines: list[LinePrimitive], cluster_radius: float, min_arm_length: float, min_angle: float
) -> list[tuple[float, float, int, int, float]]:
    """Reference the original all-pairs scan without any spatial filtering."""

    def supported(ln: LinePrimitive, x: float, y: float) -> bool:
        dx, dy = ln.x2 - ln.x1, ln.y2 - ln.y1
        t = ((x - ln.x1) * dx + (y - ln.y1) * dy) / max(dx * dx + dy * dy, 1e-9)
        margin = cluster_radius / max(math.hypot(dx, dy), 1.0)
        return -margin <= t <= 1.0 + margin

    candidates = []
    for i, a in enumerate(lines):
        if topology._line_len(a) < min_arm_length:
            continue
        for j in range(i + 1, len(lines)):
            b = lines[j]
            if topology._line_len(b) < min_arm_length:
                continue
            if topology._angle_diff_mod_pi(
                topology._line_angle_mod_pi(a), topology._line_angle_mod_pi(b)
            ) < min_angle:
                continue
            point = topology._intersect_infinite_lines(a, b)
            if point is not None and supported(a, *point) and supported(b, *point):
                candidates.append((*point, i, j, max(1e-3, a.confidence * b.confidence)))
    return candidates


@pytest.mark.parametrize(("seed", "min_arm_length"), [(17, 3.0), (35, 0.25), (91, 1e-12)])
def test_junction_grid_matches_brute_force(monkeypatch, seed, min_arm_length) -> None:
    rng = random.Random(seed)
    lines = [
        # A long diagonal and two arms at the projection limit on a cell boundary.
        LinePrimitive(-2048, -2048, 0, 0),
        LinePrimitive(-1024, -1056, -1024, -1026.5),
        LinePrimitive(-1021.5, -1024, -992, -1024),
        # Subpixel length, including the projection denominator floor.
        LinePrimitive(1985.25, 0, 1985.75, 0),
        LinePrimitive(1984, -1, 1984, -24),
        LinePrimitive(1983, 1, 1960, 24),
        LinePrimitive(2994, 0, 2994 + 1e-10, 0),
        LinePrimitive(3008, 1, 3008, 201),
        LinePrimitive(3007, -1, 2808, -200),
    ]
    for _ in range(30):
        x, y = rng.uniform(-128, 384), rng.uniform(-128, 384)
        for _ in range(rng.randint(3, 6)):
            angle, length = rng.uniform(0, math.tau), rng.uniform(0.5, 120)
            start = (x + rng.uniform(-2, 2), y + rng.uniform(-2, 2))
            end = (x + length * math.cos(angle), y + length * math.sin(angle))
            if rng.random() < 0.5:
                start, end = end, start
            lines.append(LinePrimitive(*start, *end, confidence=rng.random()))
    rng.shuffle(lines)

    args = (lines, 2.5, min_arm_length, math.radians(15))
    assert topology._junction_candidates(*args) == _brute_junction_candidates(*args)
    actual = [replace(ln) for ln in lines]
    expected = [replace(ln) for ln in lines]
    topology._consolidate_high_degree_junctions(actual, min_arm_length=min_arm_length)
    monkeypatch.setattr(topology, "_junction_candidates", _brute_junction_candidates)
    topology._consolidate_high_degree_junctions(expected, min_arm_length=min_arm_length)
    assert expected != lines
    assert actual == expected


def test_junction_grid_runtime() -> None:
    lines = [
        LinePrimitive(x + dx, y + dy, x + 16 * dx, y + 16 * dy)
        for x in range(0, 30 * 32, 32)
        for y in range(0, 25 * 32, 32)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
    ]
    assert len(lines) == 3000
    start = time.perf_counter()
    topology._consolidate_high_degree_junctions(lines)
    elapsed = time.perf_counter() - start
    assert all(ln.x1 % 32 == 0 and ln.y1 % 32 == 0 for ln in lines)
    assert elapsed < 0.5, f"3000 lines took {elapsed:.3f} s"


def test_emitted_arc_never_violates_half_chord_radius() -> None:
    for radius, span in ((1.8, 130.0), (2.5, 100.0), (5.5, 70.0)):
        fitted = _try_fit_arc(_arc_points(radius, 0.0, span, 16), min_r=1.5, max_r=20.0)
        if fitted is None:
            continue
        arc = fitted[0]
        assert arc.rx + 1e-7 >= 0.5 * math.hypot(arc.x2 - arc.x1, arc.y2 - arc.y1)
