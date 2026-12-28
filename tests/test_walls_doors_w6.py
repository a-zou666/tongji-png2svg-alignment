"""W6 wall/door regressions for scale-normalized closed-pier recovery."""

import inspect
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from png2svg.contracts import LinePrimitive, TextPrimitive
from png2svg.semantics_walls_glass import detect_walls_and_glass


def _render(lines):
    factor = 8
    image = Image.new("L", (360 * factor, 260 * factor), 255)
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.line(
            [round((value + 0.5) * factor) for value in
             (line.x1, line.y1, line.x2, line.y2)],
            fill=0,
            width=round(line.stroke_width * factor),
        )
    return SimpleNamespace(gray=np.asarray(image.resize((360, 260), Image.Resampling.BOX)))


def _pier(x0, x1, y=90, width=12):
    return [
        LinePrimitive(x0, y, x1, y),
        LinePrimitive(x0, y + width, x1, y + width),
        LinePrimitive(x0, y, x0, y + width),
        LinePrimitive(x1, y, x1, y + width),
    ]


def _detect(lines, *, texts=None, **kwargs):
    return detect_walls_and_glass(
        lines, [], [], texts or [], None, artifacts=_render(lines), structural_mode=True, **kwargs
    )


def test_three_closed_cap_piers_or_explicit_callout_are_walls_but_single_box_is_not():
    one = _pier(40, 150)
    out = _detect(one)
    assert not out.wall_line_indices

    two = _pier(40, 120) + _pier(190, 270)
    out = _detect(two)
    assert not out.wall_line_indices

    three = two + _pier(40, 120, y=170)
    out = _detect(three)
    assert set(range(12)) <= out.wall_line_indices

    explicit = _detect(one, texts=[TextPrimitive(100, 40, "剪力墙", 12)])
    assert {0, 1, 2, 3} <= explicit.wall_line_indices

    open_span = [
        LinePrimitive(30, 90, 300, 90),
        LinePrimitive(30, 102, 300, 102),
        LinePrimitive(110, 90, 110, 102),
        LinePrimitive(220, 90, 220, 102),
    ]
    assert not _detect(open_span).wall_line_indices


def test_thin_domain_isolation_and_backwards_compatible_signature():
    lines = _pier(40, 150) + _pier(190, 270) + _pier(40, 120, y=170)
    baseline = _detect(lines)
    explicit_thin = _detect(lines, domain_type="thin_mono_cad")
    assert explicit_thin.lines == baseline.lines
    assert explicit_thin.wall_line_indices == baseline.wall_line_indices
    assert inspect.signature(detect_walls_and_glass).parameters["domain_type"].kind is inspect.Parameter.KEYWORD_ONLY
    assert inspect.signature(detect_walls_and_glass).parameters["domain_type"].default == "thin_mono_cad"

