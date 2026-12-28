"""Wave-9 furniture and circulation geometry contract fixtures."""

import numpy as np
from PIL import Image, ImageDraw

from png2svg.contracts import CirclePrimitive, LinePrimitive, PreprocessArtifacts, TextPrimitive
from png2svg.drawing_frame import DrawingFrame, FrameSet
from png2svg.semantics_circulation import detect_circulation_and_misc
from png2svg.semantics_furniture import detect_furniture


def _rect(x, y, w, h):
    return [
        LinePrimitive(x, y, x + w, y),
        LinePrimitive(x + w, y, x + w, y + h),
        LinePrimitive(x + w, y + h, x, y + h),
        LinePrimitive(x, y + h, x, y),
    ]


def _frames():
    return FrameSet((DrawingFrame(),), None)


def _artifacts(mask):
    return PreprocessArtifacts(mask.shape[1], mask.shape[0], None, None, mask, mask, np.zeros_like(mask), [])


def test_round_dining_table_with_radial_seats_and_ocr_bonus():
    image = Image.new("L", (250, 230))
    draw = ImageDraw.Draw(image)
    draw.ellipse((101, 91, 149, 139), outline=1, width=2)
    for y in (59, 147):
        draw.rounded_rectangle((111, y, 139, y + 24), radius=10, outline=1, width=2)
    mask = np.asarray(image, dtype=bool)
    result = detect_furniture(
        [], [], [CirclePrimitive(125, 115, 24)], [TextPrimitive(125, 105, "餐桌", 10)], _frames(), _artifacts(mask)
    )
    names = [box[-1] for box in result.furniture_boxes]
    assert names.count("table") == 1
    assert names.count("chair") == 2
    assert result.circle_labels == {0: "table"}


def test_isolated_circle_is_not_a_dining_table():
    result = detect_furniture([], [], [CirclePrimitive(125, 115, 24)], [], _frames())
    assert not result.furniture_boxes
    assert not result.circle_labels


def test_periodic_parking_array_without_ocr_protects_car_contours():
    separators = [LinePrimitive(10, y, 110, y) for y in (10, 35, 60, 85)]
    cars = []
    for y in (14, 39, 64):
        cars.extend(_rect(35, y, 40, 17))
    result = detect_circulation_and_misc(separators + cars, [], [], [], _frames())
    assert all(result.line_labels.get(i) == "parking_space" for i in range(4))
    assert any(x0 <= 35 and y0 <= 14 and x1 >= 75 and y1 >= 31 for x0, y0, x1, y1 in result.parking_regions)
    assert any(kind == "vehicle" for kind, _ in result.parking_evidence)


def test_four_parallel_treads_with_side_support_are_stairs_without_ocr():
    lines = [LinePrimitive(20, y, 100, y) for y in (20, 32, 44, 56)]
    lines += [LinePrimitive(20, 20, 20, 56), LinePrimitive(100, 20, 100, 56)]
    result = detect_circulation_and_misc(lines, [], [], [], _frames())
    assert len(result.stair_boxes) == 1
    assert all(result.line_labels.get(i) == "stairs" for i in range(4))

    # A disjoint parallel edge one pitch beyond the last tread must not veto the flight.
    edge = LinePrimitive(140, 68, 220, 68)
    adjacent = detect_circulation_and_misc(lines + [edge], [], [], [], _frames())
    assert adjacent.stair_boxes == result.stair_boxes
    assert adjacent.line_labels == result.line_labels


def test_square_x_elevator_shaft_has_centered_cross():
    lines = _rect(50, 50, 80, 80)
    lines += [LinePrimitive(50, 50, 130, 130), LinePrimitive(50, 130, 130, 50)]
    result = detect_circulation_and_misc(lines, [], [], [], _frames())
    assert len(result.elevator_boxes) == 1
    assert all(result.line_labels.get(i) == "elevator" for i in range(len(lines)))
