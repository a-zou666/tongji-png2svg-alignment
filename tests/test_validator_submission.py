"""Formal submission checks use scorable content and canonical geometry."""

import pytest

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    ReconstructionResult,
)
from png2svg.svg_writer import write_canonical_svg
from png2svg.validator import SVG_NS, validate_svg


def _validate(body: str):
    return validate_svg(
        f'<svg xmlns="{SVG_NS}" width="120" height="80" viewBox="0 0 120 80">{body}</svg>',
        120,
        80,
    )


_LINE = '<line x1="1" y1="10" x2="60" y2="10" stroke="black" stroke-width="1.50"/>'
_ARC = '<path d="M 10 10 A 10 10 0 1 0 20 20" stroke="black" stroke-width="1.50"/>'
_CIRCLE = '<circle cx="60" cy="40" r="8" stroke="black" stroke-width="1.50"/>'


@pytest.mark.parametrize(
    "body",
    [
        "",
        "<!-- comment --><g/>",
        "<text/>",
        "<text>  <tspan>  </tspan> </text>",
        '<text><tspan display="none">A</tspan></text>',
        '<text fill="white">A</text>',
        '<text transform="scale(0)">A</text>',
        '<g opacity="0">' + _LINE + "<text>A</text></g>",
        '<g visibility="hidden">' + _CIRCLE + "</g>",
        '<g style="display:none">' + _ARC + "</g>",
        '<style>.off { display:none }</style><g class="off">' + _LINE + "</g>",
        '<g transform="translate(1 0)">' + _LINE + "</g>",
        _LINE.replace('x2="60"', 'x2="1"'),
        _LINE.replace('stroke="black"', 'stroke="none"'),
        _CIRCLE.replace('r="8"', 'r="0"'),
        _ARC.replace("20 20", "10 10"),
        _LINE.replace("/>", ' stroke-opacity="0"/>') + "<text/>",
    ],
)
def test_zero_scorable_content_is_fatal(body):
    result = _validate(body)
    assert not result.valid and result.zero_score_fatal
    assert result.counts["total"] == 0
    assert any("no scorable primitives" in error for error in result.errors)


@pytest.mark.parametrize("width", [0, -1, True, 120.0, float("nan")])
def test_invalid_png_dimensions_cannot_validate_their_own_canvas(width):
    svg = f'<svg xmlns="{SVG_NS}" width="{width}" height="80" viewBox="0 0 {width} 80">{_LINE}</svg>'
    result = validate_svg(svg, width, 80)
    assert not result.valid and result.zero_score_fatal
    assert any("positive integer PNG dimensions" in error for error in result.errors)


def test_valid_rotated_text_and_visible_siblings_count_once():
    text = '<text transform="rotate(90 20 20)"><tspan>A</tspan>1</text>'
    assert _validate(text).valid
    result = _validate('<g display="none">' + _LINE + "</g><text/>" + text + _CIRCLE)
    assert result.valid and not result.zero_score_fatal
    assert result.counts == {"line": 0, "path": 0, "circle": 1, "text": 1, "total": 2}


@pytest.mark.parametrize("primitive", [_LINE, _ARC, _CIRCLE])
@pytest.mark.parametrize("width", ["", "1.49", "1.51", "NaN", "0", "2px"])
def test_each_geometry_requires_canonical_width_even_with_valid_siblings(primitive, width):
    replacement = f' stroke-width="{width}"' if width else ""
    body = primitive.replace(' stroke-width="1.50"', replacement)
    result = _validate(_LINE + body)
    assert not result.valid
    assert any("stroke-width" in error and "1.50" in error for error in result.errors)


@pytest.mark.parametrize(
    "body",
    [
        _LINE.replace("/>", ' style="stroke-width:3"/>'),
        _LINE.replace("/>", ' style="display:none;stroke-width:3"/>'),
        "<style>line {display:none;stroke-width:2}</style>" + _LINE,
        "<style>line {stroke-width:2}</style>" + _LINE,
        '<g stroke-width="2">' + _LINE.replace(' stroke-width="1.50"', "") + "</g>",
        '<g display="none">' + _CIRCLE.replace("1.50", "2") + "</g>",
    ],
)
def test_overrides_and_hidden_widths_are_checked(body):
    result = _validate(_ARC + body)
    assert not result.valid and any("stroke-width" in error for error in result.errors)


@pytest.mark.parametrize("command", ["A 10 10 0 1 1", "a10 10 0 01"])
def test_every_arc_requires_zero_sweep(command):
    bad = _ARC.replace("A 10 10 0 1 0", command)
    result = _validate(_ARC + '<g display="none">' + bad + "</g>")
    assert not result.valid and any("sweep=0" in error for error in result.errors)


def test_numeric_width_and_writer_output_are_accepted():
    assert _validate(_LINE.replace("1.50", "1.5")).valid
    assert _validate('<g stroke-width="1.50">' + _LINE.replace(' stroke-width="1.50"', "") + "</g>").valid
    drawing = ReconstructionResult(
        context=DrawingContext("001", 120, 80),
        lines=[LinePrimitive(1, 2, 40, 20, stroke_width=7)],
        arcs=[ArcPrimitive(10, 10, 10, 10, 1, 1, 20, 20)],
        circles=[CirclePrimitive(60, 40, 8)],
        texts=[],
    )
    result = validate_svg(write_canonical_svg(drawing), 120, 80)
    assert result.valid and not result.zero_score_fatal
    assert result.counts["total"] == 3
