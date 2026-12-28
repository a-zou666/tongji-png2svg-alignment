"""Geometry and scoring regressions for unlabeled plumbing and stair symbols."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
    ReconstructionResult,
)
from png2svg.evaluator import evaluate_svg_pair_official, evaluate_svg_pair_strict
from png2svg.semantics_circulation import detect_circulation_and_misc
from png2svg.semantics_plumbing import PlumbingResult, detect_plumbing_fixtures
from png2svg.svg_writer import write_canonical_svg


@pytest.fixture
def canvas():
    image = Image.new("L", (200, 144))
    return image, ImageDraw.Draw(image)


def _plumbing(image, *, lines=(), arcs=(), circles=()):
    ink = np.asarray(image, dtype=bool)
    art = PreprocessArtifacts(*image.size, None, None, ink, ink, np.zeros_like(ink), [])
    return detect_plumbing_fixtures(lines, arcs, circles, [], None, art)


def _circulation(lines, circles=(), **kwargs):
    return detect_circulation_and_misc(lines, [], circles, [], None, **kwargs)


def test_squat_pan_requires_a_tapered_trap_beyond_the_crossbar(canvas):
    image, draw = canvas
    draw.rectangle((52, 44, 82, 98), fill=1)
    draw.rectangle((60, 50, 74, 82), fill=0)
    draw.rectangle((57, 88, 77, 94), fill=0)
    bar = LinePrimitive(57, 85, 77, 85)
    assert _plumbing(image, lines=[bar]) == PlumbingResult()

    draw.rectangle((57, 88, 77, 94), fill=1)
    draw.polygon([(57, 88), (77, 88), (73, 94), (61, 94)], fill=0)
    result = _plumbing(image, lines=[bar])
    assert result.line_labels == {0: "squat_toilet"}
    assert [box[-1] for box in result.fixture_boxes] == ["squat_toilet"]
    assert {line.semantic for line in result.recovered_lines} == {"squat_toilet"}


@pytest.mark.parametrize("offset, aligned", [(3, True), (4, False)])
def test_toilet_tank_alignment_controls_bowl_arc_ownership(canvas, offset, aligned):
    image, draw = canvas
    draw.ellipse((42, 52, 80, 80), outline=1, width=2)
    draw.rectangle((83, 43 + offset, 101, 89 + offset), outline=1, width=2)
    tank = LinePrimitive(84, 44 + offset, 100, 44 + offset)
    crossing = LinePrimitive(15, 66, 116, 66)
    nose = ArcPrimitive(55, 79, 13, 13, 0, 1, 55, 53)
    result = _plumbing(image, lines=[tank, crossing], arcs=[nose])
    # The clear bowl width is 25 px, so a 4 px lateral shift exceeds 15%.
    if aligned:
        assert result.line_labels == {0: "toilet"}
        assert result.arc_labels == {0: "toilet"}
    else:
        assert result == PlumbingResult()


def test_sink_owns_contained_arc_and_drain_once(canvas):
    image, draw = canvas
    draw.ellipse((44, 42, 100, 86), outline=1, width=2)
    draw.ellipse((51, 49, 93, 79), outline=1, width=2)
    assert _plumbing(image) == PlumbingResult()
    draw.ellipse((69, 61, 75, 67), fill=1)
    rim = ArcPrimitive(66, 79, 15, 15, 0, 1, 66, 49)
    # Both endpoints fit the box, but the middle of the second arc leaves it.
    outside = ArcPrimitive(51, 79, 15, 15, 0, 1, 51, 49)
    drain = CirclePrimitive(72, 64, 3)
    result = _plumbing(image, arcs=[rim, outside], circles=[drain])
    assert result.arc_labels == {0: "sink"}
    assert result.circle_labels == {0: "sink"}
    assert not result.recovered_circles
    assert rim == ArcPrimitive(66, 79, 15, 15, 0, 1, 66, 49)


def test_bathtub_requires_double_sides_and_an_asymmetric_end(canvas):
    image, draw = canvas
    draw.rounded_rectangle((30, 38, 164, 98), radius=14, outline=1, width=2)
    draw.ellipse((140, 64, 148, 72), fill=1)
    assert _plumbing(image) == PlumbingResult()
    draw.rectangle((20, 32, 174, 104), outline=1, width=2)
    result = _plumbing(
        image,
        lines=[LinePrimitive(20, 32, 174, 32)],
        arcs=[ArcPrimitive(30, 52, 14, 14, 0, 1, 44, 38)],
        circles=[CirclePrimitive(144, 68, 4)],
    )
    assert result.line_labels == result.arc_labels == result.circle_labels == {0: "bathtub"}
    draw.ellipse((46, 64, 54, 72), fill=1)
    assert _plumbing(image) == PlumbingResult()


def test_urinal_requires_both_mounting_slots(canvas):
    image, draw = canvas
    draw.polygon([(53, 42), (87, 42), (87, 58), (76, 75), (64, 75), (53, 58)], fill=1)
    draw.polygon([(62, 56), (78, 56), (72, 68), (68, 68)], fill=0)
    draw.rectangle((57, 49, 65, 53), fill=0)
    edge = LinePrimitive(54, 43, 86, 43)
    assert _plumbing(image, lines=[edge]) == PlumbingResult()
    draw.rectangle((75, 49, 83, 53), fill=0)
    result = _plumbing(image, lines=[edge])
    assert result.line_labels == {0: "urinal"}
    assert [box[-1] for box in result.fixture_boxes] == ["urinal"]


@pytest.mark.parametrize("radius, accepted", [(2.59, False), (2.6, True), (10.5, True), (10.51, False)])
def test_unlabeled_channel_drain_radius_limits(radius, accepted):
    channel = [LinePrimitive(10, y, 150, y) for y in (60 - 1.5 * radius, 60 + 1.5 * radius)]
    result = _circulation(channel, [CirclePrimitive(80, 60, radius)])
    assert result.circle_labels == ({0: "drain"} if accepted else {})


def test_single_wall_or_structural_node_cannot_establish_a_drain():
    ring = CirclePrimitive(80, 60, 5)
    channel = [LinePrimitive(10, y, 150, y) for y in (53, 67)]
    assert not _circulation([], [ring]).circle_labels
    assert not _circulation(channel[:1], [ring]).circle_labels
    assert _circulation(channel, [ring]).circle_labels == {0: "drain"}
    assert not _circulation(channel, [ring], structural_nodes=[(80, 60)]).circle_labels


def _flight(count, right=89):
    ys = [32 + 11 * i for i in range(count)]
    treads = [LinePrimitive(29, y, right, y) for y in ys]
    return treads + [LinePrimitive(x, ys[0], x, ys[-1]) for x in (29, right)]


@pytest.mark.parametrize("count", [4, 7, 12])
def test_disjoint_parallel_edges_preserve_entire_supported_flight(count):
    lines = _flight(count)
    edges = [LinePrimitive(121, y, 181, y) for y in (21, lines[count - 1].y1 + 11)]
    result = _circulation(lines + edges)
    assert len(result.stair_boxes) == 1
    assert result.line_labels == dict.fromkeys(range(len(lines)), "stairs")


def test_short_ladder_and_unsupported_rows_are_not_stairs():
    for lines in (_flight(3), _flight(8)[:-2]):
        result = _circulation(lines)
        assert not result.stair_boxes
        assert not result.line_labels


def test_reversed_split_tread_preserves_both_pieces_and_flight_bounds():
    lines = _flight(9)
    expected = _circulation(lines)
    assert len(expected.stair_boxes) == 1
    tread = lines[4]
    middle = (tread.x1 + tread.x2) / 2
    lines[4:5] = [
        LinePrimitive(tread.x2, tread.y2, middle + 1, tread.y2),
        LinePrimitive(middle - 1, tread.y1, tread.x1, tread.y1),
    ]
    result = _circulation(lines)
    assert result.stair_boxes == expected.stair_boxes
    assert result.line_labels == dict.fromkeys(range(len(lines)), "stairs")


def test_return_flights_only_claim_a_landing_closed_on_both_sides():
    runs = [LinePrimitive(x, y, x + 60, y) for x in (30, 102) for y in range(60, 138, 11)]
    turn = [
        LinePrimitive(60, 38, 132, 38),
        LinePrimitive(60, 38, 60, 137),
        LinePrimitive(132, 38, 132, 100),
    ]
    landing = [
        LinePrimitive(30, 17, 162, 17),
        LinePrimitive(30, 17, 30, 60),
        LinePrimitive(162, 17, 162, 60),
    ]
    for sides in (1, 2):
        lines = runs + turn + landing[:1 + sides]
        result = _circulation(lines)
        assert len(result.stair_boxes) == 2
        claimed = len(lines) if sides == 2 else len(runs + turn)
        assert result.line_labels == dict.fromkeys(range(claimed), "stairs")


def test_stair_endpoints_cross_strict_tolerance_while_step_count_stays_fixed():
    context = DrawingContext("synthetic", 160, 128)

    def svg(right):
        lines = _flight(6, right)
        labels = _circulation(lines).line_labels
        assert labels == dict.fromkeys(range(len(lines)), "stairs")
        labeled = [replace(line, semantic=labels[i]) for i, line in enumerate(lines)]
        return write_canonical_svg(ReconstructionResult(context, labeled, [], [], []))

    reference = svg(89)
    inside, outside = svg(93), svg(93.25)
    size = context.width, context.height
    assert evaluate_svg_pair_strict(inside, reference, *size).per_class_f1["stairs"] == 1.0
    strict = evaluate_svg_pair_strict(outside, reference, *size)
    official = evaluate_svg_pair_official(outside, reference, *size)
    assert strict.valid and official.valid
    # Only the left stringer has both endpoints in tolerance.
    assert 0 < strict.per_class_f1["stairs"] < 0.2
    assert official.per_class_f1["stairs"] > 0.8
