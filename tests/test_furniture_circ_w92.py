"""Wave 9.2 geometry and OCR checks, using synthetic monochrome drawings."""

import math
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from png2svg import ocr_engine as ocr
from png2svg.contracts import ArcPrimitive, CirclePrimitive, LinePrimitive, PreprocessArtifacts, TextPrimitive
from png2svg.drawing_frame import DrawingFrame, FrameSet, estimate_drawing_frames
from png2svg.semantics_circulation import detect_circulation_and_misc
from png2svg.semantics_furniture import detect_furniture


def _polygon(points):
    return [LinePrimitive(a.real, a.imag, b.real, b.imag) for a, b in zip(points, points[1:] + points[:1])]


def _rectangle(c, w, h, axis=1):
    return _polygon([c + axis * complex(x * w, y * h) / 2 for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _frames(door=32):
    scale = replace(estimate_drawing_frames([]).scale, door_r_median=door, scale_confidence=1, px_per_m=door / 0.9)
    return FrameSet((DrawingFrame(),), scale)


def _artifacts(image):
    ink = np.asarray(image, dtype=bool)
    return PreprocessArtifacts(image.width, image.height, None, None, ink, ink, np.zeros_like(ink), [])


@pytest.mark.parametrize("count,radius", [(3, 32), (4, 48), (6, 32 * 2.25)])
def test_radial_rectangles_without_text(count, radius):
    center = 150 + 150j
    lines = []
    for angle in np.arange(count) * math.tau / count:
        axis = np.exp(1j * angle)
        lines.extend(_rectangle(center + 1.45 * radius * axis, 12, 16, axis))
    args = lines, [], [CirclePrimitive(150, 150, radius)], [], _frames()
    result = detect_furniture(*args)
    assert result.circle_labels == {0: "table"}
    assert result.line_labels == dict.fromkeys(range(len(lines)), "chair")
    assert result.furniture_regions == tuple(result.furniture_boxes)
    table, = [b for b in result.furniture_regions if b[-1] == "table"]
    x, y, u, v, _ = table
    assert all(x <= s.x1 <= u and y <= s.y1 <= v for s in lines)
    probe = detect_furniture(*args, probe=True)
    assert probe.furniture_regions == result.furniture_regions and not probe.circle_labels
    assert not detect_furniture(*args, blocked_circle_indices={0}).circle_labels
    assert not detect_furniture(*args, structural_mode=True).furniture_regions


def test_radial_open_backs_and_weak_door_evidence():
    arcs = []
    for angle in np.arange(3) * math.tau / 3:
        axis = np.exp(1j * angle)
        c = 150 + 150j + 36 * axis
        a, b = c - 4j * axis, c + 4j * axis
        arcs.append(ArcPrimitive(a.real, a.imag, 4, 4, 0, 1, b.real, b.imag))
    mask = np.zeros((300, 2600), bool)
    artifacts = PreprocessArtifacts(2600, 300, None, None, mask, mask, mask, [])
    result = detect_furniture([], arcs, [CirclePrimitive(150, 150, 30)], [], _frames(), artifacts)
    assert result.circle_labels == {0: "table"}
    assert result.arc_labels == dict.fromkeys(range(3), "chair")


def test_three_small_rotated_seats_survive_pixel_rounding():
    lines = []
    for i in range(3):
        axis = np.exp(1j * (math.pi / 4 + i * math.tau / 3))
        lines.extend(_rectangle(150 + 150j + 1.45 * 32 * axis, 10, 12, axis))
    result = detect_furniture(lines, [], [CirclePrimitive(150, 150, 32)], [], _frames())
    assert result.circle_labels == {0: "table"}
    assert result.line_labels == dict.fromkeys(range(12), "chair")


@pytest.mark.parametrize("count,pen", [(3, 1), (4, 2), (6, 1)])
def test_round_table_and_seats_from_monochrome_ink_alone(count, pen):
    image = Image.new("L", (2600, 300))
    draw = ImageDraw.Draw(image)
    draw.ellipse((118, 118, 182, 182), outline=1, width=pen)
    for i in range(count):
        axis = np.exp(1j * i * math.tau / count)
        seat = _rectangle(150 + 150j + 44.8 * axis, 12.8, 16, axis)
        draw.polygon([(round(s.x1), round(s.y1)) for s in seat], outline=1, width=pen)
        if i == 1:
            assert not detect_furniture([], [], [], [], _frames(), _artifacts(image)).furniture_regions
    args = [], [], [], [], _frames(), _artifacts(image)
    result = detect_furniture(*args)
    labels = [box[-1] for box in result.furniture_regions]
    assert labels.count("table") == 1 and labels.count("chair") == count
    assert len(result.recovered_arcs) == 2
    assert all(a.semantic == "table" and abs(a.rx - 32) < 1 for a in result.recovered_arcs)
    assert result.recovered_lines and all(s.semantic == "chair" for s in result.recovered_lines)
    probe = detect_furniture(*args, probe=True)
    assert probe.furniture_regions == result.furniture_regions
    assert not probe.recovered_lines and not probe.recovered_arcs
    blocked = detect_furniture([], [], [CirclePrimitive(150, 150, 32)], [], _frames(),
                               _artifacts(image), blocked_circle_indices={0})
    assert not blocked.furniture_regions and not blocked.recovered_arcs


@pytest.mark.parametrize("paired", [True, False])
def test_indoor_table_array_with_and_without_chairs(paired):
    room = _rectangle(180 + 110j, 340, 200)
    desks, chairs = [], []
    for x in (70, 165 if paired else 180, 290):
        desks.extend(_rectangle(x + 110j, 44, 32))
        if paired:
            for y in (78, 142):
                chairs.extend(_rectangle(x + y * 1j, 14, 14))
    result = detect_furniture(room + desks + chairs, [], [], [], _frames())
    assert result.line_labels == {**dict.fromkeys(range(4, 16), "table"),
                                  **dict.fromkeys(range(16, 16 + len(chairs)), "chair")}
    assert not detect_furniture(desks + chairs, [], [], [], _frames()).line_labels
    assert not detect_furniture(room + desks[:8], [], [], [], _frames()).line_labels


def test_wall_attached_and_irregular_rows_are_not_tables():
    room = _rectangle(180 + 110j, 340, 200)
    for xs, y in [((70, 180, 290), 26), ((70, 150, 290), 110)]:
        row = [s for x in xs for s in _rectangle(x + y * 1j, 44, 32)]
        assert not detect_furniture(room + row, [], [], [], _frames()).line_labels


def test_two_by_two_square_layout_in_rotated_room():
    axis = np.exp(1j * math.pi / 4)
    room = _rectangle(200 + 200j, 240, 240, axis)
    row = [s for x in (-40, 40) for y in (-40, 40)
           for s in _rectangle(200 + 200j + axis * complex(x, y), 32, 32, axis)]
    result = detect_furniture(room + row, [], [], [], _frames())
    assert result.line_labels == dict.fromkeys(range(4, 20), "table")


@pytest.mark.parametrize("angle,side,pen", [(30, 20, 1), (45, 20, 3), (60, 32, 3)])
def test_small_or_thick_square_tops_in_rotated_room(angle, side, pen):
    axis = np.exp(1j * math.radians(angle))
    center = 240 + 240j
    lines = _rectangle(center, 310, 260, axis)
    for offset in (-80, 0, 80):
        lines.extend(_rectangle(center + offset * axis, side, side, axis))
    image = Image.new("L", (480, 480))
    draw = ImageDraw.Draw(image)
    for s in lines:
        draw.line((round(s.x1), round(s.y1), round(s.x2), round(s.y2)), fill=1, width=pen)
    result = detect_furniture(lines, [], [], [], _frames(), _artifacts(image))
    assert result.line_labels == dict.fromkeys(range(4, 16), "table")


@pytest.mark.parametrize("angle", [0, 30, 45, 60, 90])
@pytest.mark.parametrize("matching_frame", [False, True])
def test_complete_parking_cells_exclude_chamfered_bumpers(angle, matching_frame):
    axis = np.exp(1j * math.radians(angle))

    def point(x, y):
        return 200 + 70j + axis * complex(x, y)

    frame = DrawingFrame(math.radians(angle) if matching_frame else 0, origin=(57, 48))
    separators, cars = [], []
    for i in range(5):
        a, b = point(-2 * (i % 2), 46 * i), point(100 + (i % 2), 46 * i)
        separators.append(LinePrimitive(a.real, a.imag, b.real, b.imag))
        if i < 4:
            cars.extend(_polygon([point(x, 46 * i + y) for x, y in (
                (9, 10), (13, 6), (86, 6), (91, 10), (91, 36), (86, 40), (13, 40), (9, 36),
            )]))
    args = separators + cars, [], [], [], FrameSet((frame,), None)
    result = detect_circulation_and_misc(*args)
    assert result.line_labels == dict.fromkeys(range(5), "parking_space")
    assert any(kind == "vehicle" for kind, _ in result.parking_evidence)
    assert len(result.parking_regions) == 4
    for a, b in zip(separators, separators[1:]):
        assert any(all(x - 1e-6 <= px <= u + 1e-6 and y - 1e-6 <= py <= v + 1e-6
                       for s in (a, b) for px, py in ((s.x1, s.y1), (s.x2, s.y2)))
                   for x, y, u, v in result.parking_regions)
    probe = detect_circulation_and_misc(*args, probe=True)
    assert not probe.line_labels and probe.parking_regions == result.parking_regions


def test_one_car_supports_empty_neighbors_only_in_same_run():
    separators = [LinePrimitive(10, y, 110, y) for y in (10, 35, 60, 85, 110, 135, 250, 275, 300)]
    car = _rectangle(60 + 72j, 80, 18)
    result = detect_circulation_and_misc(separators + car, [], [], [], None)
    assert result.line_labels == dict.fromkeys(range(6), "parking_space")
    assert sorted(result.parking_regions) == [(10, y, 110, y + 25) for y in (10, 35, 60, 85, 110)]


@pytest.mark.parametrize("angle", [0, 30, 45, 60, 90])
@pytest.mark.parametrize("gap,frame_error", [(1, 0), (4, 7)])
def test_long_car_sides_do_not_break_parking_pitch(angle, gap, frame_error):
    axis = np.exp(1j * math.radians(angle))
    origin = 250 + 150j
    dividers, cars, expected = [], [], []
    for i in range(5):
        a = origin + 46j * i * axis
        b = a + 100 * axis
        dividers.append(LinePrimitive(a.real, a.imag, b.real, b.imag))
        if i < 4:
            cars.extend(_rectangle(a + (50 + 23j) * axis, 100 - 2 * gap, 46 - 2 * gap, axis))
            corners = np.array([a, b, a + 46j * axis, b + 46j * axis])
            expected.append((corners.real.min(), corners.imag.min(), corners.real.max(), corners.imag.max()))
    frame = DrawingFrame(math.radians(angle - frame_error), origin=(58, 75))
    args = dividers + cars, [], [], [], FrameSet((frame,), None)
    result = detect_circulation_and_misc(*args)
    assert result.line_labels == dict.fromkeys(range(5), "parking_space")
    assert len(result.parking_regions) == len(expected)
    for box in expected:
        assert any(np.allclose(region, box, atol=1e-6, rtol=0) for region in result.parking_regions)
    assert detect_circulation_and_misc(*args, probe=True).parking_regions == result.parking_regions


def test_grid_noise_cannot_borrow_support_from_neighbors():
    ink = np.zeros((80, 200), bool)
    ink[::6, :] = True
    ink[:, ::6] = True
    candidates = [((x, 20, x + 16, 36), TextPrimitive(x, 33, token, 12))
                  for x, token in zip(range(10, 180, 22), ("井", "十", "||", "KL", "WKL", "Φ", "300×600", "井"))]
    # Independent ink in the final glyph must survive even on top of a grid.
    ink[22:32, 167] = True
    kept = ocr._gate_single_character_candidates(candidates, ink)
    assert [text.content for _, text in kept] == ["KL", "WKL", "Φ", "300×600", "井"]


@pytest.mark.parametrize("token", ["KL", "WKL", "Φ", "4Φ20", "250×500"])
def test_beam_marks_beside_long_strokes(token):
    ink = np.zeros((60, 120), bool)
    ink[32:34, :] = True
    ink[20:30, 20:20 + 6 * len(token):3] = True
    candidate = ocr._make_candidate([ocr._Word(token, 20, 20, 20 + 6 * len(token), 30)], 0, ink)
    assert candidate is not None
    assert ocr._gate_single_character_candidates([candidate], ink) == [candidate]
    assert candidate[1].content == token.replace("×", "x")


@pytest.mark.parametrize("cap,angle", [(7.4, -90), (8.4, 0)])
def test_batched_small_print_matches_scalar_at_grid_and_page_edges(cap, angle):
    gray = np.full((72, 88), 255, np.uint8)
    gray[10::18] = 0
    gray[:, 14::20] = 0
    gray[22:36, 24:50:3] = 100
    view = np.rot90(gray, angle // 90)
    rows, cols = round(cap) + 2, round(0.70 * cap)
    y, x = np.indices(view.shape)
    x, y = x.ravel() + cols % 2 / 2, y.ravel() + rows % 2 / 2
    expected = [ocr._small_print_independent_peak(view, u, v, cap, rows, cols) for u, v in zip(x, y)]
    assert any(expected) and not all(expected)
    np.testing.assert_array_equal(ocr._small_print_peak_mask(view, x, y, cap, rows, cols), expected)


def test_vertical_readings_compete_across_cells_but_not_at_distant_labels():
    ink = np.zeros((240, 120), bool)
    whole = ((60, 8, 70, 158), TextPrimitive(60, 158, "KL123456", 10, -90))
    end = ((62, 135, 72, 158), TextPrimitive(62, 135, "456", 10, 90))
    other = ((62, 180, 72, 203), TextPrimitive(62, 180, "456", 10, 90))
    assert ocr._select_orientations([end, whole, other], ink) == [whole, other]
