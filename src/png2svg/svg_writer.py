"""Canonical flat SVG writer for tongji-png2svg (Tianchi 532537 compliant)."""

from __future__ import annotations

import math
import re

from lxml import etree

from .contracts import (
    VALID_SEMANTIC_NAMES,
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    ReconstructionResult,
    TextPrimitive,
)

SVG_NS = "http://www.w3.org/2000/svg"
_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_SVG_STROKE_WIDTH = "1.50"


def _sanitize_float(value: float, default: float = 0.0, min_val: float | None = None) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = default
    if not math.isfinite(v):
        v = default
    if min_val is not None and v < min_val:
        v = min_val
    return v


def _fmt_num(value: float, default: float = 0.0, min_val: float | None = None) -> str:
    v = _sanitize_float(value, default=default, min_val=min_val)
    if abs(v) < 0.005:
        v = 0.0
    return f"{v:.2f}"


def _clean_semantic(name: str | None) -> str | None:
    if isinstance(name, str) and name in VALID_SEMANTIC_NAMES:
        return name
    return None


def _clean_text(content: str) -> str:
    if not isinstance(content, str):
        return ""
    return _XML_ILLEGAL_RE.sub("", content)


def _append_line(root: etree._Element, line: LinePrimitive, seen: set[tuple[object, ...]]) -> None:
    if not all(
        isinstance(c, (int, float)) and math.isfinite(float(c))
        for c in (line.x1, line.y1, line.x2, line.y2)
    ):
        return
    x1, y1 = float(line.x1), float(line.y1)
    x2, y2 = float(line.x2), float(line.y2)
    if math.hypot(x2 - x1, y2 - y1) < 1e-3:
        return

    x1_str, y1_str = _fmt_num(x1), _fmt_num(y1)
    x2_str, y2_str = _fmt_num(x2), _fmt_num(y2)
    sem = _clean_semantic(line.semantic)
    endpoints = sorted(((x1_str, y1_str), (x2_str, y2_str)))
    key = ("line", endpoints[0], endpoints[1], sem)
    if key in seen:
        return
    seen.add(key)

    attrib = {
        "x1": x1_str,
        "y1": y1_str,
        "x2": x2_str,
        "y2": y2_str,
        "fill": "none",
        "stroke": "black",
        "stroke-width": _SVG_STROKE_WIDTH,
    }
    if sem is not None:
        attrib["data-semantic-name"] = sem
    etree.SubElement(root, f"{{{SVG_NS}}}line", attrib=attrib)


def _append_arc(root: etree._Element, arc: ArcPrimitive, seen: set[tuple[object, ...]]) -> None:
    if not all(
        isinstance(c, (int, float)) and math.isfinite(float(c))
        for c in (arc.x1, arc.y1, arc.x2, arc.y2, arc.rx, arc.ry)
    ):
        return
    x1, y1 = float(arc.x1), float(arc.y1)
    x2, y2 = float(arc.x2), float(arc.y2)
    x1_str, y1_str = _fmt_num(x1), _fmt_num(y1)
    x2_str, y2_str = _fmt_num(x2), _fmt_num(y2)
    formatted_x1, formatted_y1 = float(x1_str), float(y1_str)
    formatted_x2, formatted_y2 = float(x2_str), float(y2_str)
    chord = math.hypot(formatted_x2 - formatted_x1, formatted_y2 - formatted_y1)
    if chord < 1e-3:
        return

    r = (abs(float(arc.rx)) + abs(float(arc.ry))) * 0.5
    if r <= 1e-3:
        return
    # Guarantee constant-radius circular arc can span the chord.
    min_radius = 0.5 * chord + 0.02
    r = max(r, min_radius)

    large_arc = 1 if int(arc.large_arc) else 0
    # Reverse traversal before deduplication to match DXF's sweep-zero convention.
    if int(arc.sweep):
        x1_str, y1_str, x2_str, y2_str = x2_str, y2_str, x1_str, y1_str
    r_str = _fmt_num(r, min_val=0.01)
    # The radius is serialized to two decimals too.  Round it upward once more
    # when ordinary formatting would otherwise erase the safety margin.
    if float(r_str) < min_radius:
        r_str = _fmt_num(min_radius + 0.01, min_val=0.01)
    d = f"M {x1_str} {y1_str} A {r_str} {r_str} 0 {large_arc} 0 {x2_str} {y2_str}"

    sem = _clean_semantic(arc.semantic)
    key = ("path", d, sem)
    if key in seen:
        return
    seen.add(key)

    attrib = {
        "d": d,
        "fill": "none",
        "stroke": "black",
        "stroke-width": _SVG_STROKE_WIDTH,
    }
    if sem is not None:
        attrib["data-semantic-name"] = sem
    etree.SubElement(root, f"{{{SVG_NS}}}path", attrib=attrib)


def _append_circle(root: etree._Element, circle: CirclePrimitive, seen: set[tuple[object, ...]]) -> None:
    if not all(
        isinstance(c, (int, float)) and math.isfinite(float(c))
        for c in (circle.cx, circle.cy, circle.r)
    ):
        return
    r = float(circle.r)
    if r <= 1e-3:
        return

    cx_str, cy_str = _fmt_num(circle.cx), _fmt_num(circle.cy)
    r_str = _fmt_num(r, min_val=0.01)
    sem = _clean_semantic(circle.semantic)
    key = ("circle", cx_str, cy_str, r_str, sem)
    if key in seen:
        return
    seen.add(key)

    attrib = {
        "cx": cx_str,
        "cy": cy_str,
        "r": r_str,
        "fill": "none",
        "stroke": "black",
        "stroke-width": _SVG_STROKE_WIDTH,
    }
    if sem is not None:
        attrib["data-semantic-name"] = sem
    etree.SubElement(root, f"{{{SVG_NS}}}circle", attrib=attrib)


def _append_text_chunk(
    root: etree._Element, content: str, x: float, y: float, size: float,
    rotation: float, cx: float | None = None, cy: float | None = None,
) -> None:
    content = _clean_text(content)
    if not content.strip() or not all(
        isinstance(c, (int, float)) and math.isfinite(c) for c in (x, y, size, rotation)
    ):
        return
    attrib = {
        "x": _fmt_num(x),
        "y": _fmt_num(y),
        "font-size": _fmt_num(size, default=12.0, min_val=1.0),
        "fill": "black",
        "stroke": "none",
    }
    if abs(rotation) > 0.5:
        rcx = _sanitize_float(cx, default=x) if cx is not None else x
        rcy = _sanitize_float(cy, default=y) if cy is not None else y
        attrib["transform"] = f"rotate({_fmt_num(rotation)} {_fmt_num(rcx)} {_fmt_num(rcy)})"
    etree.SubElement(root, f"{{{SVG_NS}}}text", attrib=attrib).text = content


def _append_text(root: etree._Element, text: TextPrimitive) -> None:
    if text.glyph_placements:
        for placement in text.glyph_placements:
            _append_text_chunk(root, *placement)
    else:
        _append_text_chunk(
            root, text.content, text.x, text.y, text.font_size,
            _sanitize_float(text.rotate_deg), text.rotate_cx, text.rotate_cy,
        )


def write_canonical_svg(result: ReconstructionResult) -> str:
    """Serialize a ReconstructionResult to a flat, Tianchi-compliant canonical SVG string."""
    width = max(1, round(_sanitize_float(result.context.width, default=1)))
    height = max(1, round(_sanitize_float(result.context.height, default=1)))

    root = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap={None: SVG_NS},
        attrib={
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )

    seen: set[tuple[object, ...]] = set()
    for line in result.lines:
        _append_line(root, line, seen)
    for arc in result.arcs:
        _append_arc(root, arc, seen)
    for circle in result.circles:
        _append_circle(root, circle, seen)
    for text in result.texts:
        _append_text(root, text)

    xml_bytes = etree.tostring(
        root,
        xml_declaration=True,
        encoding="UTF-8",
        pretty_print=True,
    )
    return xml_bytes.decode("utf-8")
