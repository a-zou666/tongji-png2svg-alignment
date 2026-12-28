"""Synthetic plans use no external files, model weights or OCR."""

from collections import Counter
from dataclasses import replace
from math import cos, radians, sin

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
)
from png2svg.drawing_frame import DrawingFrame, FrameSet, estimate_drawing_frames
from png2svg.semantics_furniture import FurnitureResult, detect_furniture


def frames(*angles, door=None):
    scale = estimate_drawing_frames([], width=500, height=500).scale
    if door:
        scale = replace(scale, scale_confidence=0.95, door_r_median=door, px_per_m=door / 0.9)
    return FrameSet(tuple(DrawingFrame(radians(angle)) for angle in angles), scale)


def rect(x, y, w, h):
    return [
        LinePrimitive(x, y, x + w, y),
        LinePrimitive(x + w, y, x + w, y + h),
        LinePrimitive(x + w, y + h, x, y + h),
        LinePrimitive(x, y + h, x, y),
    ]


def transform(lines, angle, x, y, scale=1):
    a = radians(angle)

    def move(u, v):
        return x + scale * (u * cos(a) - v * sin(a)), y + scale * (u * sin(a) + v * cos(a))

    return [LinePrimitive(*move(l.x1, l.y1), *move(l.x2, l.y2)) for l in lines]


def bed(fold=True):
    lines = rect(0, 0, 100, 164) + rect(7, 6, 39, 25) + rect(54, 6, 39, 25)
    if fold:
        lines.append(LinePrimitive(0, 43, 100, 51))
    return lines


def sofa(n=3):
    return [
        *rect(0, 0, 150, 62),
        LinePrimitive(0, 12, 150, 12),
        *(LinePrimitive(x, 12, x, 62) for x in np.linspace(15, 135, n + 1)),
    ]


def counts(result):
    return Counter(b[-1] for b in result.furniture_boxes)


def artifacts(mask, text=None):
    h, w = mask.shape
    if text is None:
        text = np.zeros_like(mask)
    return PreprocessArtifacts(w, h, None, None, mask, mask & ~text, text, [])


@pytest.mark.parametrize("fold", [True, False])
def test_rotated_double_bed_pillows_and_diagonal_fold(fold):
    lines = transform(bed(fold), 15, 97, 60)
    r = detect_furniture(lines, [], [], [], frames(0, 15))
    assert counts(r) == {"bed": 1}
    assert r.line_labels == dict.fromkeys(range(len(lines)), "bed")
    assert all(l.semantic is None for l in lines)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_sofa_cushions_and_armrests(n):
    lines = transform(sofa(n), 15, 60, 100)
    r = detect_furniture(lines, [], [], [], frames(15))
    assert counts(r) == {"sofa": 1}
    assert r.line_labels == dict.fromkeys(range(len(lines)), "sofa")


def test_continuous_u_rail_and_cushions():
    lines = rect(0, 0, 150, 60) + [LinePrimitive(15, 12, 135, 12)]
    lines.extend(LinePrimitive(x, 12, x, 60) for x in (15, 55, 95, 135))
    r = detect_furniture(lines, [], [], [], None)
    assert counts(r) == {"sofa": 1}
    assert len(r.line_labels) == len(lines)


def test_chair_filter_keeps_sofa_cushions_and_bed_pillows_unclaimed():
    single = rect(0, 0, 57, 39) + rect(69, 4, 15, 31) + rect(59, 0, 6, 30)
    lines = sofa() + transform(single, 0, 250, 10)
    result = detect_furniture(lines, [], [], [], frames(0))
    assert counts(result) == {"sofa": 1, "bed": 1}
    chairs = detect_furniture(lines, [], [], [], frames(0), allowed_semantics={"chair"})
    assert chairs == FurnitureResult()


@pytest.mark.parametrize("angle,scale", [(0, 1), (15, 2), (-33, 1.6)])
def test_three_cavity_single_bed_and_two_wings(angle, scale):
    # Asymmetric narrow fold between the pillow and the mattress.
    lines = rect(0, 0, 57, 39) + rect(69, 4, 15, 31) + rect(59, 0, 6, 30)
    rotated = transform(lines, angle, 320, 200, scale)
    second = transform(lines, 68, 100, 160, scale)
    r = detect_furniture(rotated + second, [], [], [], frames(angle, 68, door=34 * scale))
    assert counts(r) == {"bed": 2}
    assert len(r.line_labels) == 24


def office_chair(x, y):
    return rect(x, y, 26, 22) + rect(x + 1, y + 22, 24, 6)


def test_three_bay_office_desk_and_chair():
    desk = rect(0, 0, 156, 36) + [LinePrimitive(x, 0, x, 36) for x in (48, 108)]
    lines = transform(desk + office_chair(65, 42), 15, 120, 70)
    r = detect_furniture(lines, [], [], [], frames(15))
    assert counts(r) == {"table": 1, "chair": 1}
    assert r.line_labels == {i: "table" if i < len(desk) else "chair" for i in range(len(lines))}
    only = detect_furniture(
        lines, [], [], [], frames(15), allowed_semantics={"table"}, blocked_line_indices={1}
    )
    assert counts(only) == {"table": 1}
    assert only.line_labels == dict.fromkeys({0, 2, 3, 4, 5}, "table")


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("tucked", [False, True])
def test_desk_and_chair_keep_distinct_owners_across_class_filters(angle, tucked):
    if tucked:
        # The chair crosses the desk. The segment between the two
        # intersections is part of the continuous desk edge.
        desk = rect(0, 0, 136, 27) + [LinePrimitive(x, 0, x, 27) for x in (44, 98)]
        desk[2] = LinePrimitive(136, 27, 80, 27)
        desk.extend([LinePrimitive(80, 27, 62, 27), LinePrimitive(62, 27, 0, 27)])
        seat = rect(62, 14, 18, 19)
        arcs = []
        expected_arcs = {}
    else:
        # One trim arc touches the desk, the other ends on the chair.
        # Both fall within the padding of both objects.
        desk = rect(0, 0, 156, 36) + [LinePrimitive(x, 0, x, 36) for x in (48, 108)]
        seat = office_chair(65, 38)
        chords = transform(
            [LinePrimitive(70, 37, 72, 37), LinePrimitive(77, 38, 79, 38)], angle, 110, 90
        )
        arcs = [ArcPrimitive(c.x1, c.y1, 1, 1, 0, 1, c.x2, c.y2) for c in chords]
        expected_arcs = {0: "table", 1: "chair"}
    lines = transform(desk + seat, angle, 110, 90)
    expected = {i: "table" if i < len(desk) else "chair" for i in range(len(lines))}
    for allowed in ({"table", "chair"}, {"table"}, {"chair"}):
        result = detect_furniture(lines, arcs, [], [], frames(angle), allowed_semantics=allowed)
        assert counts(result) == dict.fromkeys(allowed, 1)
        assert result.line_labels == {i: k for i, k in expected.items() if k in allowed}
        assert result.arc_labels == {i: k for i, k in expected_arcs.items() if k in allowed}

    blocked = {0, 6, len(lines) - 1}
    result = detect_furniture(
        lines, arcs, [], [], frames(angle), blocked_line_indices=np.array(sorted(blocked))
    )
    assert result.line_labels == {i: k for i, k in expected.items() if i not in blocked}
    assert result.arc_labels == expected_arcs


def test_meeting_table_requires_chairs_on_opposite_sides():
    table = rect(60, 80, 130, 56)
    top = transform(office_chair(-13, 0), 180, 125, 74)
    bottom = office_chair(112, 142)
    r = detect_furniture(table + top + bottom, [], [], [], None)
    assert counts(r) == {"table": 1, "chair": 2}
    assert r.line_labels == {i: "table" if i < 4 else "chair" for i in range(20)}
    single = detect_furniture(table + top, [], [], [], None)
    assert counts(single) == {"chair": 1}


def half_circle(x, y, r, right):
    return ArcPrimitive(x, y - r, r, r, 0, int(right), x, y + r, x, y)


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("right", [False, True])
def test_single_curved_back_closes_lounge_chair(angle, right):
    x = -20 if right else 20
    lines = transform(
        [LinePrimitive(0, -20, x, -20), LinePrimitive(0, 20, x, 20), LinePrimitive(x, -20, x, 20)],
        angle,
        90,
        90,
    )
    arc = replace(
        half_circle(90, 90, 20, right),
        x1=lines[0].x1,
        y1=lines[0].y1,
        x2=lines[1].x1,
        y2=lines[1].y1,
    )
    r = detect_furniture(lines, [arc], [], [], frames(angle))
    assert counts(r) == {"chair": 1}
    assert r.arc_labels == {0: "chair"}
    assert r.line_labels == dict.fromkeys(range(3), "chair")
    for open_seat in ([], lines[:2]):
        assert detect_furniture(open_seat, [arc], [], [], frames(angle)) == FurnitureResult()


def test_single_arc_chair_respects_blocked_and_preassigned_primitives():
    lines = [
        LinePrimitive(70, 70, 90, 70, semantic="grid"),
        LinePrimitive(70, 110, 90, 110, semantic="table"),
        LinePrimitive(70, 70, 70, 110),
    ]
    arc = replace(half_circle(90, 90, 20, True), semantic="sink")
    result = detect_furniture(lines, [arc], [], [], frames(0), blocked_line_indices={2})
    assert not result.line_labels
    assert not result.arc_labels
    assert [line.semantic for line in lines] == ["grid", "table", None]
    assert arc.semantic == "sink"


@pytest.mark.parametrize("split", [False, True])
def test_round_table_with_two_curved_chairs(split):
    circles = [] if split else [CirclePrimitive(150, 140, 30)]
    top = [half_circle(150, 140, 30, side) for side in (False, True)] if split else []
    arcs = top + [half_circle(x, 140, r, x > 150) for x in (97, 203) for r in (16, 12)]
    lines = rect(89, 128, 16, 24) + rect(195, 128, 16, 24)
    r = detect_furniture(lines, arcs, circles, [], frames(0))
    assert counts(r) == {"table": 1, "chair": 2}
    assert r.circle_labels == ({} if split else {0: "table"})
    assert r.arc_labels == {i: "table" if i < len(top) else "chair" for i in range(len(arcs))}
    assert r.line_labels == dict.fromkeys(range(len(lines)), "chair")
    if not split:
        blocked = detect_furniture(lines, arcs, circles, [], None, blocked_circle_indices={0})
        assert not blocked.circle_labels and "table" not in counts(blocked)
        assigned = [replace(circles[0], semantic="drain")]
        reserved = detect_furniture(lines, arcs, assigned, [], None)
        assert not reserved.circle_labels and "table" not in counts(reserved)
        one = detect_furniture(lines[:4], arcs[:2], circles, [], None)
        assert "table" not in counts(one)


def test_missing_chair_traces_from_original_ink():
    # Rounded seats have an approximately 90% filled white interior.
    image = Image.new("L", (220, 190))
    draw = ImageDraw.Draw(image)
    draw.ellipse((80, 70, 120, 110), outline=1)
    for x in (64, 136):
        draw.rounded_rectangle((x - 10, 78, x + 10, 102), radius=8, outline=1)
    mask = np.asarray(image, bool)
    text = mask.copy()
    text[:, 78:123] = False
    art = artifacts(mask, text)
    r = detect_furniture([], [], [CirclePrimitive(100, 90, 20)], [], frames(0), art)
    assert counts(r) == {"chair": 2, "table": 1}
    assert len(r.recovered_lines) >= 8
    assert all(
        l.semantic == "chair" and (max(l.x1, l.x2) < 80 or min(l.x1, l.x2) > 120)
        for l in r.recovered_lines
    )
    assert np.array_equal(art.ink_mask, mask)


@pytest.mark.parametrize("reserved", [True, False])
def test_round_group_from_ink_requires_both_seats_and_respects_ownership(reserved):
    image = Image.new("L", (250, 230))
    draw = ImageDraw.Draw(image)
    draw.ellipse((101, 91, 149, 139), outline=1, width=2)
    circles = [CirclePrimitive(125, 115, 24, semantic="concrete_column")] if reserved else []

    def detect(allowed=None):
        return detect_furniture(
            [], [], circles, [], frames(0, door=40), artifacts(np.asarray(image, bool)),
            blocked_circle_indices={0} if reserved else set(), allowed_semantics=allowed,
        )

    # Neither chair is in the text mask. One seat by a column is ambiguous.
    draw.rounded_rectangle((111, 59, 139, 83), radius=10, outline=1, width=2)
    assert detect() == FurnitureResult()
    draw.rounded_rectangle((111, 147, 139, 171), radius=10, outline=1, width=2)
    group = detect()
    assert counts(group) == {"table": 1, "chair": 2}
    assert not group.circle_labels
    if reserved:
        assert circles[0].semantic == "concrete_column"
    assert len(group.recovered_arcs) == 2
    for arc in group.recovered_arcs:
        assert arc.semantic == "table"
        assert (float(arc.cx), float(arc.cy), arc.rx) == pytest.approx((125, 115, 23.5), abs=1)
    assert len(group.recovered_lines) >= 8
    assert all(l.semantic == "chair" for l in group.recovered_lines)
    assert detect({"chair"}).recovered_lines == group.recovered_lines
    assert not detect({"chair"}).recovered_arcs
    table = detect({"table"})
    assert table.recovered_arcs == group.recovered_arcs and not table.recovered_lines


def test_three_bay_desk_recovers_only_missing_finite_spans():
    desk = rect(40, 50, 136, 27) + [LinePrimitive(x, 50, x, 77) for x in (84, 138)]
    seat = rect(102, 64, 18, 19)
    image = Image.new("L", (250, 140))
    draw = ImageDraw.Draw(image)
    for l in desk + seat:
        draw.line((l.x1, l.y1, l.x2, l.y2), fill=1)
    art = artifacts(np.asarray(image, bool))
    # A long wall absorbs the back edge. The front edge survives, but
    # the chair outline and a divider are unavailable to the detector.
    lines = [LinePrimitive(5, 50, 212, 50, semantic="wall"), *desk[1:], *seat]
    blocked = {0, 4, *range(6, len(lines))}
    group = detect_furniture(
        lines, [], [], [], frames(0, door=34), art, blocked_line_indices=blocked,
    )
    assert counts(group) == {"table": 1, "chair": 1}
    assert group.line_labels == dict.fromkeys({1, 2, 3, 5}, "table")
    assert lines[0].semantic == "wall"
    tables = [l for l in group.recovered_lines if l.semantic == "table"]
    assert max(abs(l.x2 - l.x1) for l in tables) > 90
    assert any(abs(l.x1 - 84) < 1 and abs(l.y1 - l.y2) > 20 for l in tables)
    assert all(39 <= l.x1 <= 177 and 39 <= l.x2 <= 177 for l in tables)
    assert not any(l.y1 == l.y2 == 77 for l in tables)
    chairs = [l for l in group.recovered_lines if l.semantic == "chair"]
    assert len(chairs) >= 3
    assert not any(l.y1 == l.y2 == 77 for l in chairs)


def test_counter_return_from_ink_and_matching_alcove():
    image = Image.new("L", (410, 300))
    draw = ImageDraw.Draw(image)
    # Only the two long sides survive vectorization. The short arm
    # intersects a wall, but both arcs and the cap are present in ink.
    lines = [LinePrimitive(35, y, 270, y) for y in (110, 134)]
    for line in lines:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill=1, width=2)
    draw.line((35, 110, 35, 134), fill=1, width=2)
    for r in (8, 32):
        draw.arc((270 - r, 102 - r, 270 + r, 102 + r), 0, 90, fill=1, width=2)
        draw.line((270 + r, 42, 270 + r, 102), fill=1, width=2)
    draw.line((278, 42, 302, 42), fill=1, width=2)
    # Two rectangles of equal depth. Only one fits between side walls.
    for y in (190, 260):
        draw.rectangle((55, y, 230, y + 24), outline=1)
        lines.extend(LinePrimitive(55, row, 230, row) for row in (y, y + 24))
    for x in (55, 230):
        draw.line((x, 160, x, 190), fill=1)
    art = artifacts(np.asarray(image, bool))
    result = detect_furniture(lines, [], [], [], frames(0, door=36), art)
    assert counts(result) == {"table": 2}
    assert result.line_labels == dict.fromkeys(range(4), "table")
    assert result.recovered_arcs
    assert all(np.isscalar(arc.cx) and np.isscalar(arc.cy) for arc in result.recovered_arcs)
    assert any(abs(l.y2 - l.y1) > 45 for l in result.recovered_lines)
    # Removing the curved return leaves plain rectangles, which are
    # intentionally ambiguous and must not become tables.
    assert detect_furniture(lines[2:], [], [], [], frames(0, door=36), art) == FurnitureResult()


def corner_table():
    lines = [LinePrimitive(30, y, 170, y) for y in (130, 152)]
    lines.extend(LinePrimitive(x, 40, x, 120) for x in (180, 202))
    lines.extend(
        [
            LinePrimitive(30, 130, 30, 152),
            LinePrimitive(180, 40, 202, 40),
            LinePrimitive(65, 74, 136, 74),
        ]
    )
    arcs = [ArcPrimitive(170, 120 + r, r, r, 0, 0, 170 + r, 120, 170, 120) for r in (10, 32)]
    return lines, arcs


def test_concentric_corner_table_only_claims_its_outline():
    lines, arcs = corner_table()
    r = detect_furniture(lines, arcs, [], [], frames(0, door=34))
    assert counts(r) == {"table": 1}
    assert r.line_labels == dict.fromkeys(range(6), "table")
    assert r.arc_labels == {0: "table", 1: "table"}
    assert not detect_furniture(lines, arcs[:1], [], [], frames(0, door=34)).furniture_boxes


def test_corner_table_keeps_vector_bends_without_retracing_ink():
    lines, arcs = corner_table()
    image = Image.new("L", (240, 180))
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill=1)
    for arc in arcs:
        x, y, r = arc.cx, arc.cy, arc.rx
        draw.arc((x - r, y - r, x + r, y + r), 0, 90, fill=1)

    # Reverse one bend. A diagonal chord and an unrelated quarter arc
    # near a straight rail are both within the outline tolerance.
    arcs[0] = replace(arcs[0], x1=180, y1=120, x2=170, y2=130, sweep=1)
    lines.append(LinePrimitive(175, 129, 179, 125))
    arcs.append(ArcPrimitive(68, 128, 4, 4, 0, 1, 72, 132, 68, 132))
    result = detect_furniture(lines, arcs, [], [], frames(0, door=34), artifacts(np.asarray(image, bool)))
    assert result.line_labels == dict.fromkeys(range(6), "table")
    assert result.arc_labels == {0: "table", 1: "table"}
    assert not result.recovered_arcs


@pytest.mark.parametrize(
    "width,doors,structural,expected",
    [
        (2499, 0, False, True),
        (2500, 0, False, False),
        (3000, 2, False, False),
        (3000, 3, False, True),
        (500, 8, True, False),
        (3000, 8, True, False),
    ],
)
def test_full_sheet_gate_and_structural_override(width, doors, structural, expected):
    # Include genuine furniture geometry to make early rejection observable.
    lines = transform(sofa(), 0, 80, 40, 0.6)
    art = artifacts(np.zeros((200, width), bool))
    r = detect_furniture(
        lines, [], [], [], frames(0), art, verified_door_count=doors, structural_mode=structural
    )
    if expected:
        assert counts(r) == {"sofa": 1}
    else:
        assert r == FurnitureResult()


def test_unpaired_symbols_and_empty_allowlist():
    lines = rect(25, 25, 120, 60)
    assert detect_furniture(lines, [], [CirclePrimitive(200, 180, 24)], [], None) == FurnitureResult()
    assert detect_furniture(sofa(), [], [], [], None, allowed_semantics=set()) == FurnitureResult()


def test_straight_corner_and_crossing_wall_are_not_furniture():
    corner = [
        LinePrimitive(0, 0, 110, 0),
        LinePrimitive(110, 0, 110, 130),
        LinePrimitive(110, 130, 88, 130),
        LinePrimitive(88, 130, 88, 22),
        LinePrimitive(88, 22, 0, 22),
        LinePrimitive(0, 22, 0, 0),
    ]
    assert detect_furniture(corner, [], [], [], frames(0, door=34)) == FurnitureResult()
    original = transform(sofa(), 0, 60, 80)
    ink = Image.new("L", (300, 210))
    for l in original:
        ImageDraw.Draw(ink).line((l.x1, l.y1, l.x2, l.y2), fill=1)
    wall = LinePrimitive(0, 80, 280, 80)
    r = detect_furniture([wall, *original], [], [], [], frames(0), artifacts(np.asarray(ink, bool)))
    assert counts(r) == {"sofa": 1}
    assert r.line_labels == dict.fromkeys(range(1, len(original) + 1), "sofa")


def _upholstery(kind):
    image = Image.new("L", (210, 130))
    draw = ImageDraw.Draw(image)
    if kind == "sofa":
        draw.rounded_rectangle((20, 20, 170, 82), 4, outline=1, width=2)
        draw.line((20, 32, 170, 32), fill=1, width=2)
        for x in (35, 75, 115, 155):
            draw.line((x, 32, x, 82), fill=1, width=2)
    else:
        draw.rounded_rectangle((20, 20, 110, 60), 4, outline=1, width=2)
        draw.line((50, 20, 50, 60), fill=1, width=2)
        draw.rectangle((42, 20, 50, 52), outline=1, width=2)
        draw.rectangle((23, 23, 40, 57), outline=1, width=2)
    return np.asarray(image, dtype=bool)


@pytest.mark.parametrize("kind", ["sofa", "bed"])
@pytest.mark.parametrize("turns", [0, 1, 2])
def test_rounded_upholstery_is_ink_backed_and_not_retraced(kind, turns):
    art = artifacts(np.rot90(_upholstery(kind), turns))

    def detect(arcs=(), **kw):
        return detect_furniture([], arcs, [], [], frames(0), art, **kw)

    result = detect(allowed_semantics={kind})
    assert counts(result) == {kind: 1}
    assert len(result.recovered_arcs) >= 4
    assert all(p.semantic == kind and p.rx == p.ry > 0 for p in result.recovered_arcs)
    assert not detect(result.recovered_arcs, allowed_semantics={kind}).recovered_arcs
    assert not detect(probe=True).recovered_arcs
    assert not detect(allowed_semantics={"chair"}).recovered_arcs
    assert detect(structural_mode=True) == FurnitureResult()


@pytest.mark.parametrize("angle,scale", [(0, 1), (90, 1.4)])
def test_opposed_seat_rows_supply_table_scale_and_finite_ink_edges(angle, scale):
    table = rect(-60, -36, 120, 72)
    seats = [line for x in (-30, 30) for y in (-56, 56)
             for line in rect(x - 17, y - 17, 34, 34)]
    lines = transform(table + seats, angle, 165, 165, scale)
    image = Image.new("L", (330, 330))
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line((line.x1, line.y1, line.x2, line.y2), fill=1)
    art = artifacts(np.asarray(image, bool))
    # A short-scale prior and one locked wall must not suppress the entire top.
    frame = frames(angle, door=16)
    group = detect_furniture(lines, [], [], [], frame, art, blocked_line_indices={1})
    assert counts(group) == {"table": 1, "chair": 4}
    assert group.line_labels[0] == "table" and 1 not in group.line_labels
    assert sum(l.semantic == "table" for l in group.recovered_lines) == 1
    assert not detect_furniture(lines, [], [], [], frame, art, probe=True).line_labels
    intact = detect_furniture(lines, [], [], [], frame, art, allowed_semantics={"table"})
    assert intact.line_labels == dict.fromkeys(range(4), "table")
    assert not intact.recovered_lines


def test_matching_seats_on_one_side_are_insufficient():
    lines = rect(40, 90, 120, 72) + rect(54, 52, 34, 34) + rect(114, 52, 34, 34)
    group = detect_furniture(lines, [], [], [], frames(0), allowed_semantics={"table"})
    assert not group.line_labels and not group.furniture_regions
