"""Plumbing detection and primitive ownership in a mixed synthetic bathroom plan."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
)
from png2svg.semantics_plumbing import PlumbingResult, detect_plumbing_fixtures


def _detect(image, *, lines=(), arcs=(), circles=(), **options):
    ink = np.asarray(image, dtype=bool)
    artifacts = PreprocessArtifacts(*image.size, None, None, ink, ink, np.zeros_like(ink), [])
    return detect_plumbing_fixtures(lines, arcs, circles, [], None, artifacts, **options)


@pytest.fixture
def room():
    image = Image.new("L", (320, 216))
    draw = ImageDraw.Draw(image)

    # The tank sits above the oval bowl.
    draw.rectangle((28, 26, 76, 44), outline=1, width=2)
    draw.ellipse((37, 48, 67, 88), outline=1, width=2)

    # The pan has a tread between its long opening and tapered trap.
    draw.rectangle((119, 29, 151, 85), fill=1)
    draw.rectangle((127, 36, 143, 70), fill=0)
    draw.polygon([(124, 76), (146, 76), (142, 82), (128, 82)], fill=0)

    # The urinal faces up, with two mounting slots below the opening.
    draw.polygon([(194, 78), (232, 78), (232, 58), (219, 41), (207, 41), (194, 58)], fill=1)
    draw.polygon([(204, 63), (222, 63), (215, 49), (211, 49)], fill=0)
    draw.rectangle((198, 66, 207, 71), fill=0)
    draw.rectangle((219, 66, 228, 71), fill=0)

    # Vertical basin and horizontal tub, each with a drain.
    draw.ellipse((30, 127, 76, 185), outline=1, width=2)
    draw.ellipse((37, 134, 69, 178), outline=1, width=2)
    draw.ellipse((50, 153, 56, 159), fill=1)
    draw.rectangle((124, 118, 284, 194), outline=1, width=2)
    draw.rounded_rectangle((133, 125, 275, 187), radius=16, outline=1, width=2)
    draw.ellipse((150, 152, 158, 160), fill=1)

    draw.ellipse((272, 44, 296, 68), outline=1, width=2)
    return image


@pytest.fixture
def vectors():
    lines = [
        LinePrimitive(124, 118, 284, 118, semantic="wall"),
        LinePrimitive(28, 27, 76, 27),
        LinePrimitive(195, 77, 231, 77),
        LinePrimitive(125, 73, 145, 73),
        LinePrimitive(8, 68, 105, 68),  # Crosses the bowl but extends outside it.
        LinePrimitive(28, 43, 76, 43),  # Second tank edge, sometimes locked by another pass.
    ]
    arcs = [
        ArcPrimitive(39, 74, 13, 13, 0, 0, 65, 74),
        ArcPrimitive(133, 141, 16, 16, 0, 1, 149, 125),
    ]
    circles = [
        CirclePrimitive(284, 56, 12),  # Isolated ring beside the urinal.
        CirclePrimitive(154, 156, 4),
        CirclePrimitive(53, 156, 3),
    ]
    return {"lines": lines, "arcs": arcs, "circles": circles}


# One interior point per symbol, independent of the detector's fitted box margins.
CENTERS = {
    "toilet": (52, 68),
    "squat_toilet": (135, 53),
    "urinal": (213, 56),
    "sink": (53, 156),
    "bathtub": (204, 156),
}


def _assert_regions(result, expected, *, centers=CENTERS):
    assert result.fixture_regions == tuple(result.fixture_boxes)
    assert sorted(box[-1] for box in result.fixture_regions) == sorted(expected)
    for x0, y0, x1, y1, kind in result.fixture_regions:
        inside = {name for name, (x, y) in centers.items() if x0 < x < x1 and y0 < y < y1}
        assert inside == {kind}


def test_mixed_room_claims_contained_vectors_by_original_index(room, vectors):
    result = _detect(room, **vectors, blocked_line_indices={5})
    _assert_regions(result, CENTERS)
    assert result.line_labels == {0: "bathtub", 1: "toilet", 2: "urinal", 3: "squat_toilet"}
    assert result.arc_labels == {0: "toilet", 1: "bathtub"}
    assert result.circle_labels == {1: "bathtub", 2: "sink"}
    assert {line.semantic for line in result.recovered_lines} == {"squat_toilet", "urinal", "sink"}
    assert not result.recovered_circles  # The basin drain already has a vector.


def test_probe_and_assignment_agree_on_allowed_regions(room, vectors):
    allowed = {"sink", "toilet", "urinal"}
    result = _detect(room, **vectors, probe=True, allowed_semantics=allowed)
    _assert_regions(result, allowed)
    assert not result.line_labels
    assert not result.arc_labels
    assert not result.circle_labels
    assert not result.recovered_lines
    assert not result.recovered_circles

    # With the tank edge unlocked, both edges are eligible for assignment.
    assigned = _detect(room, **vectors, allowed_semantics=allowed)
    assert sorted(assigned.fixture_regions) == sorted(result.fixture_regions)
    assert assigned.line_labels == {1: "toilet", 2: "urinal", 5: "toilet"}
    assert assigned.arc_labels == {0: "toilet"}
    assert assigned.circle_labels == {2: "sink"}
    assert {line.semantic for line in assigned.recovered_lines} == {"sink", "urinal"}


def test_quarter_turn_recovers_the_missing_basin_drain_only_once(room):
    rotated = room.transpose(Image.Transpose.ROTATE_90)
    centers = {kind: (y, room.width - 1 - x) for kind, (x, y) in CENTERS.items()}
    result = _detect(rotated)
    _assert_regions(result, CENTERS, centers=centers)
    (drain,) = result.recovered_circles
    assert drain.semantic == "sink"
    assert drain.r > 0
    assert (drain.cx, drain.cy) == pytest.approx(centers["sink"], abs=0.5)

    reused = _detect(rotated, circles=[drain])
    assert reused.circle_labels == {0: "sink"}
    assert not reused.recovered_circles


@pytest.mark.parametrize(("kind", "patch", "fill"), [
    ("toilet", (46, 26, 58, 27), 0),         # Open the tank.
    ("squat_toilet", (132, 71, 138, 75), 0),  # Join the two openings.
    ("urinal", (219, 66, 228, 71), 1),       # Seal just one mounting slot.
    ("sink", (50, 153, 56, 159), 0),         # Remove the central drain.
    ("bathtub", (163, 118, 245, 119), 0),    # Interrupt one outer rail.
])
def test_damaged_symbol_leaves_other_fixtures_intact(room, kind, patch, fill):
    ImageDraw.Draw(room).rectangle(patch, fill=fill)
    result = _detect(room)
    _assert_regions(result, CENTERS.keys() - {kind})
    assert all(line.semantic != kind for line in result.recovered_lines)
    assert all(circle.semantic != kind for circle in result.recovered_circles)


@pytest.mark.parametrize("radius", [3, 12, 27])
def test_isolated_circle_has_no_plumbing_claim(radius):
    image = Image.new("L", (96, 96))
    bounds = (48 - radius, 48 - radius, 48 + radius, 48 + radius)
    ImageDraw.Draw(image).ellipse(bounds, outline=1, width=2)
    ring = CirclePrimitive(48, 48, radius)
    assert _detect(image, circles=[ring]) == PlumbingResult()
