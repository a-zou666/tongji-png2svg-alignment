"""Regression checks for indexed topology and displacement-limited snapping."""

from __future__ import annotations

import math
import random
import time
from dataclasses import replace

import pytest

from png2svg.contracts import ArcPrimitive, CirclePrimitive, LinePrimitive
from png2svg.topology import (
    _dedupe_overlapping_lines,
    _merge_collinear_lines,
    refine_topology,
)


def _segment(x: float, y: float, length: float, deg: float) -> LinePrimitive:
    angle = math.radians(deg)
    return LinePrimitive(
        x, y, x + length * math.cos(angle), y + length * math.sin(angle)
    )


def _length(line: LinePrimitive) -> float:
    return math.hypot(line.x2 - line.x1, line.y2 - line.y1)


def _angle(line: LinePrimitive) -> float:
    return math.atan2(line.y2 - line.y1, line.x2 - line.x1) % math.pi


@pytest.mark.parametrize(
    ("length", "deg", "extra", "expected"),
    [
        (460, 1.5, (), 1.5),
        (30, 1.0, (), 0.0),
        (460, 0.22, (), 0.0),
        (460, 0.23, (), 0.23),
        (460, 46.0, (), 46.0),
        (30, 16.0, (15,), 15.0),
        (460, 16.0, (15,), 16.0),
        (30, 196.0, (15,), 15.0),
        (30, 179.0, (-1.5,), 178.5),
    ],
)
def test_angle_snap_displacement(length, deg, extra, expected):
    line = _segment(500, 500, length, deg)
    before = replace(line)
    (result,), _, _ = refine_topology(
        [line], [], [], 1024, 1024, snap_angles_rad=tuple(map(math.radians, extra))
    )
    assert line == before
    assert math.degrees(_angle(result)) == pytest.approx(expected)
    assert _length(result) == pytest.approx(length)
    assert math.hypot(result.x1 - line.x1, result.y1 - line.y1) <= 0.90
    assert math.hypot(result.x2 - line.x2, result.y2 - line.y2) <= 0.90


def test_small_ring_distance_and_radius_limits():
    rings = [
        CirclePrimitive(50, 50, 5, ink_width=1.0),
        CirclePrimitive(50.5, 50, 5, ink_width=2.5),
        CirclePrimitive(53.5, 50, 5),
        CirclePrimitive(50, 50, 5),
        # Both 2 px differences exceed 0.35 * 5 but pass the old 2.5 px test.
        CirclePrimitive(80, 50, 5),
        CirclePrimitive(82, 50, 5),
        CirclePrimitive(110, 50, 5),
        CirclePrimitive(110, 50, 7),
    ]
    _, _, kept = refine_topology([], [], rings, 200, 200)
    assert kept == [rings[7], replace(rings[0], ink_width=2.5), rings[2], *rings[4:7]]
    assert rings[0].ink_width == 1.0

    # The adaptive threshold continues through the upper small-ring range.
    upper_small = [
        CirclePrimitive(150, 50, 9),
        CirclePrimitive(153.1, 50, 9),
    ]
    _, _, upper_kept = refine_topology([], [], upper_small, 200, 200)
    assert upper_kept == [upper_small[0]]


def test_ink_width_survives_merging_and_duplicate_removal():
    lines = [
        LinePrimitive(0, 10, 20, 10, ink_width=1.0),
        LinePrimitive(22, 10, 82, 10, ink_width=3.0),
        LinePrimitive(0, 30, 35, 30),
        LinePrimitive(36, 30, 60, 30, ink_width=1.2),
        LinePrimitive(0, 60, 100, 60, ink_width=1.0),
        LinePrimitive(30, 61.9, 70, 61.9, ink_width=4.0),
    ]
    arc = ArcPrimitive(120, 100, 20, 20, 0, 1, 100, 120)
    covered = ArcPrimitive(220, 100, 20, 20, 0, 1, 200, 120, ink_width=2.2)
    arcs = [arc, replace(arc, confidence=0.6, ink_width=3.0), covered]
    circles = [CirclePrimitive(200, 100, 20, ink_width=1.1)]
    out, (kept_arc,), (circle,) = refine_topology(lines, arcs, circles, 300, 200)
    assert {ln.y1: ln.ink_width for ln in out} == {10: 2.5, 30: 1.2, 60: 4.0}
    assert kept_arc.ink_width == 3.0
    assert circle.ink_width == 2.2
    assert (
        lines[4].ink_width == 1.0
        and arc.ink_width is None
        and circles[0].ink_width == 1.1
    )


def _join(a: LinePrimitive, b: LinePrimitive) -> LinePrimitive | None:
    """Reference merge on the base's tangent/normal axes without a spatial filter."""
    la, lb = _length(a), _length(b)
    tx, ty = (a.x2 - a.x1) / la, (a.y2 - a.y1) / la
    if ty < 0 or (ty == 0 and tx < 0):
        tx, ty = -tx, -ty
    mx, my = (a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2

    def interval(line):
        return sorted(
            (
                (line.x1 - mx) * tx + (line.y1 - my) * ty,
                (line.x2 - mx) * tx + (line.y2 - my) * ty,
            )
        )

    d1 = (b.y1 - my) * tx - (b.x1 - mx) * ty
    d2 = (b.y2 - my) * tx - (b.x2 - mx) * ty
    if max(abs(d1), abs(d2)) > 1.8:
        return None
    a0, a1 = interval(a)
    b0, b1 = interval(b)
    gap = max(a0 - b1, b0 - a1)
    if gap > 3.5 or (gap > 0.5 and a.is_dashed != b.is_dashed):
        return None
    lo, hi = min(a0, b0), max(a1, b1)
    shift = lb * 0.5 * (d1 + d2) / (la + lb)
    ink = a.ink_width if a.ink_width is not None else b.ink_width
    if a.ink_width is not None and b.ink_width is not None:
        ink = (la * a.ink_width + lb * b.ink_width) / (la + lb)
    return LinePrimitive(
        mx + tx * lo - ty * shift,
        my + ty * lo + tx * shift,
        mx + tx * hi - ty * shift,
        my + ty * hi + tx * shift,
        semantic=a.semantic or b.semantic,
        confidence=max(a.confidence, b.confidence),
        stroke_width=round((la * a.stroke_width + lb * b.stroke_width) / (la + lb), 2),
        is_dashed=a.is_dashed or b.is_dashed,
        ink_width=ink,
    )


def _brute_merge(lines: list[LinePrimitive]) -> list[LinePrimitive]:
    tol = math.radians(2.2)
    remaining = sorted((ln for ln in lines if _length(ln) >= 1e-6), key=_angle)
    result = []
    while remaining:
        base = remaining.pop(0)
        while True:
            angle = _angle(base)
            forward = [j for j, ln in enumerate(remaining) if _angle(ln) - angle <= tol]
            wrapped = [
                j
                for j, ln in enumerate(remaining)
                if math.pi - (_angle(ln) - angle) <= tol
            ]
            for j in forward + wrapped[::-1]:
                delta = abs(angle - _angle(remaining[j]))
                if min(delta, math.pi - delta) > tol:
                    continue
                merged = _join(base, remaining[j])
                if merged is not None:
                    base = merged
                    remaining.pop(j)
                    break
            else:
                break
        result.append(base)
    return result


def _brute_dedupe(lines: list[LinePrimitive]) -> list[LinePrimitive]:
    kept = []
    for ln in sorted(lines, key=lambda line: (-line.confidence, -_length(line))):
        if _length(ln) < 1e-6:
            continue
        for k in kept:
            delta = abs(_angle(ln) - _angle(k))
            if min(delta, math.pi - delta) > math.radians(2.2):
                continue
            if any(
                max(a, b) < min(c, d) - 2 or min(a, b) > max(c, d) + 2
                for a, b, c, d in (
                    (ln.x1, ln.x2, k.x1, k.x2),
                    (ln.y1, ln.y2, k.y1, k.y2),
                )
            ):
                continue
            length = _length(k)
            tx, ty = (k.x2 - k.x1) / length, (k.y2 - k.y1) / length
            dx, dy = (ln.x1 + ln.x2) / 2 - k.x1, (ln.y1 + ln.y2) / 2 - k.y1
            if abs(dx * ty - dy * tx) > 2:
                continue
            t1 = (ln.x1 - k.x1) * tx + (ln.y1 - k.y1) * ty
            t2 = (ln.x2 - k.x1) * tx + (ln.y2 - k.y1) * ty
            if min(length, max(t1, t2)) - max(0, min(t1, t2)) >= 0.85 * min(
                length, _length(ln)
            ):
                if ln.ink_width is not None:
                    k.ink_width = max(k.ink_width or 0, ln.ink_width)
                break
        else:
            kept.append(replace(ln))
    return kept


@pytest.mark.parametrize("seed", [10, 45, 179])
def test_index_matches_brute_force(seed):
    rng = random.Random(seed)
    lines = [LinePrimitive(5, 5, 5, 5)]
    for _ in range(40):
        x, y = rng.uniform(-100, 400), rng.uniform(-100, 400)
        deg = rng.choice([0, 90, 179.6, 2.3, 15, 45, rng.uniform(0, 180)])
        for _ in range(6):
            ln = _segment(
                x + rng.uniform(-2, 2),
                y + rng.uniform(-2, 2),
                rng.uniform(8, 65),
                deg + rng.uniform(-1.3, 1.3),
            )
            if rng.choice([True, False]):
                ln = LinePrimitive(ln.x2, ln.y2, ln.x1, ln.y1)
            ln.ink_width = rng.choice([None, 1.0, 2.5])
            ln.stroke_width = rng.uniform(1, 3)
            ln.confidence = rng.choice([0.5, 0.9])
            ln.semantic = rng.choice([None, "wall", "grid"])
            ln.is_dashed = rng.random() < 0.2
            lines.append(ln)
    rng.shuffle(lines)
    expected = _brute_merge(lines)
    assert len(expected) < len(lines) - 1
    actual = _merge_collinear_lines(lines)
    assert actual == expected
    assert _merge_collinear_lines(lines) == actual
    for batch in (lines, expected):
        assert _dedupe_overlapping_lines(
            [replace(ln) for ln in batch]
        ) == _brute_dedupe(batch)


def test_wrapped_angle_tail_retains_greedy_priority():
    base = LinePrimitive(0, 32, 50, 32)
    near_pi = replace(_segment(10, 32, 20, -0.5), semantic="wall")
    farther = replace(_segment(10, 32, 20, -1.5), semantic="grid")
    lines = [base, farther, near_pi]
    (merged,) = _merge_collinear_lines(lines)
    assert merged.semantic == "wall"
    assert [merged] == _brute_merge(lines)


def test_cell_boundaries_containment_and_long_junction():
    run = [LinePrimitive(x, 32, x + 29, 32) for x in range(-64, 320, 32)]
    assert _merge_collinear_lines(run) == [LinePrimitive(-64, 32, 317, 32)]
    diagonal = LinePrimitive(0, 0, 2000, 2000)
    interior = LinePrimitive(990, 990, 1020, 1020, ink_width=2.1)
    assert _dedupe_overlapping_lines([diagonal, interior]) == [
        replace(diagonal, ink_width=2.1)
    ]
    # A long lower-confidence candidate can pass the midpoint test even if
    # the short kept segment is far from its supporting line near one end.
    short = LinePrimitive(160, 160, 190, 190)
    tilted = LinePrimitive(72, -72, 3928, 4072, confidence=0.5)
    assert _brute_dedupe([short, tilted]) == [short]
    assert _dedupe_overlapping_lines([short, tilted]) == [short]
    stem = LinePrimitive(1000, 1100, 1000, 1002)
    lines, _, _ = refine_topology([diagonal, stem], [], [], 2048, 2048)
    assert next(ln for ln in lines if ln.x1 == ln.x2).y2 == pytest.approx(1000)


@pytest.mark.parametrize(("count", "seconds"), [(10_000, 2.0), (25_000, 1.5)])
def test_topology_runtime(count, seconds):
    rng = random.Random(405)
    lines = [
        _segment(
            rng.uniform(65, 4055),
            rng.uniform(65, 4055),
            rng.uniform(5, 60),
            rng.choice([0, 0, 15, 45, 90, 105]),
        )
        for _ in range(count)
    ]
    start = time.perf_counter()
    result, _, _ = refine_topology(lines, [], [], 4120, 4120)
    elapsed = time.perf_counter() - start
    assert count * 0.8 < len(result) < count
    assert elapsed < seconds, f"{count:,} lines took {elapsed:.3f} s"
