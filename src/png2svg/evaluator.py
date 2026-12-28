"""Local Tianchi 532537 scoring with affine text and continuous geometry matching."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment, nnls
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from .contracts import TARGET_SEMANTIC_SET, EvaluationReport
from .validator import (
    SVG_NS,
    geometry_coordinates,
    parse_constant_radius_arc,
    parse_number_list,
    parse_svg_root,
    parse_transform_list,
    validate_document,
)

GEOM_TOLERANCE_PX = 4.0
SAMPLE_STEP_PX = 2.0
TEXT_BASELINE_OFFSET = 0.35
_DIAMETERS = frozenset("ΦφØø⌀")
_GRADE_LETTERS = frozenset("ABC")
_TEXT_TOKEN = re.compile(r"%%13[012]|\s+|\S")
_LOG = logging.getLogger(__name__)


@dataclass
class _ParsedLine:
    x1: float
    y1: float
    x2: float
    y2: float
    stroke_width: float
    semantic: str | None


@dataclass
class _ParsedArc:
    x1: float
    y1: float
    r: float
    large_arc: int
    sweep: int
    x2: float
    y2: float
    stroke_width: float
    semantic: str | None


@dataclass
class _ParsedCircle:
    cx: float
    cy: float
    r: float
    stroke_width: float
    semantic: str | None


@dataclass(frozen=True)
class _Glyph:
    char: str
    x: float
    y: float
    height: float
    angle: float
    grade: bool


@dataclass
class _ParsedSVG:
    lines: list[_ParsedLine]
    arcs: list[_ParsedArc]
    circles: list[_ParsedCircle]
    texts: list[list[_Glyph]]


def sample_line_points(
    x1: float, y1: float, x2: float, y2: float, step: float = SAMPLE_STEP_PX
) -> np.ndarray:
    """Sample points along a line segment at ~1 point per `step` pixels."""
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(2, math.ceil(length / max(step, 0.5)) + 1)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    xs = x1 + (x2 - x1) * t
    ys = y1 + (y2 - y1) * t
    return np.column_stack((xs, ys))


def arc_endpoint_to_center(
    x1: float,
    y1: float,
    r: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> tuple[float, float, float, float, float]:
    """Convert circular SVG arc endpoint form to (cx, cy, r_eff, theta1, dtheta)."""
    dx = (x1 - x2) * 0.5
    dy = (y1 - y2) * 0.5
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return (x1, y1, max(r, 0.0), 0.0, 0.0)

    r_eff = max(float(r), d)
    sq = (r_eff - d) * (r_eff + d)
    factor = math.sqrt(sq) / d
    if bool(large_arc) == bool(sweep):
        factor = -factor

    cx = factor * dy + (x1 + x2) * 0.5
    cy = -factor * dx + (y1 + y2) * 0.5

    theta1 = math.atan2(y1 - cy, x1 - cx)
    theta2 = math.atan2(y2 - cy, x2 - cx)
    dtheta = theta2 - theta1
    if sweep and dtheta < 0.0:
        dtheta += 2.0 * math.pi
    elif (not sweep) and dtheta > 0.0:
        dtheta -= 2.0 * math.pi

    return (cx, cy, r_eff, theta1, dtheta)


def sample_arc_points(
    x1: float,
    y1: float,
    r: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
    step: float = SAMPLE_STEP_PX,
) -> np.ndarray:
    """Sample points along a constant-radius circular SVG arc."""
    cx, cy, r_eff, theta1, dtheta = arc_endpoint_to_center(x1, y1, r, large_arc, sweep, x2, y2)
    arc_len = abs(r_eff * dtheta)
    if arc_len < 1e-6:
        return np.array([[x1, y1], [x2, y2]], dtype=np.float64)
    n = max(3, math.ceil(arc_len / max(step, 0.5)) + 1)
    thetas = np.linspace(theta1, theta1 + dtheta, n, dtype=np.float64)
    xs = cx + r_eff * np.cos(thetas)
    ys = cy + r_eff * np.sin(thetas)
    return np.column_stack((xs, ys))


def sample_circle_points(
    cx: float, cy: float, r: float, step: float = SAMPLE_STEP_PX
) -> np.ndarray:
    """Sample points uniformly around a circle."""
    circumference = 2.0 * math.pi * max(r, 0.0)
    n = max(12, math.ceil(circumference / max(step, 0.5)))
    thetas = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    xs = cx + r * np.cos(thetas)
    ys = cy + r * np.sin(thetas)
    return np.column_stack((xs, ys))


_INHERITED = {
    "font-size",
    "font-family",
    "text-anchor",
    "dominant-baseline",
    "visibility",
    "fill",
    "fill-opacity",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "color",
}
_TRANSFORM_PROPERTIES = {"transform", "rotate", "translate", "scale"}


def _declarations(css: str) -> dict[str, str]:
    return {
        key.strip().lower(): value.strip()
        for declaration in css.split(";")
        for key, sep, value in [declaration.partition(":")]
        if sep
    }


def _style_rules(root: etree._Element) -> dict[str, dict[str, str]]:
    """Read the simple element, class and ID rules used in drawing exports."""
    rules: dict[str, dict[str, str]] = {}
    for node in root.iter(f"{{{SVG_NS}}}style"):
        css = re.sub(r"/\*.*?\*/", "", node.text or "", flags=re.DOTALL)
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]+)\}", css):
            for selector in selectors.split(","):
                rules.setdefault(selector.strip(), {}).update(_declarations(body))
    return rules


def _style_for(
    el: etree._Element, parent: dict[str, str], rules: dict[str, dict[str, str]]
) -> dict[str, str] | None:
    """Suppress non-rendering subtrees and locally disallowed CSS transforms."""
    style = parent.copy()
    local = {k: v for k, v in el.items() if k in _INHERITED or k in ("display", "opacity")}
    if rules:
        tag = etree.QName(el).localname
        selectors = ["*", tag]
        for name in el.get("class", "").split():
            selectors.extend(("." + name, tag + "." + name))
        if el.get("id"):
            selectors.extend(("#" + el.get("id"), tag + "#" + el.get("id")))
        for selector in selectors:
            local.update(rules.get(selector, {}))
    if "style" in el.attrib:
        local.update(_declarations(el.attrib["style"]))
    if local.keys() & _TRANSFORM_PROPERTIES or local.get("display") == "none":
        return None
    if float(local.get("opacity", "1").rstrip("%")) <= 0:
        return None
    style.update((k, v) for k, v in local.items() if k in _INHERITED and v != "inherit")
    return style


def _visible(style: dict[str, str], channel: str) -> bool:
    if style.get("visibility") in ("hidden", "collapse"):
        return False
    paint = style.get(channel, "black").lower()
    if paint == "currentcolor":
        paint = style.get("color", "black").lower()
    paint = re.sub(r"\s+", "", paint)
    if paint in {
        "none",
        "transparent",
        "white",
        "#fff",
        "#ffffff",
        "rgb(255,255,255)",
        "rgb(100%,100%,100%)",
    }:
        return False
    if re.fullmatch(r"rgba\((?:255,255,255,[^)]*|[^)]*,0(?:\.0*)?)\)", paint):
        return False
    return float(style.get(channel + "-opacity", "1").rstrip("%")) > 0


@dataclass
class _Span:
    style: dict[str, str]
    positions: dict[str, tuple[float, ...]]
    index: int = 0


@dataclass
class _Character:
    char: str
    style: dict[str, str]
    position: dict[str, float]
    size: float
    advance: float
    grade: bool


def _png_calibrated_advance(char: str) -> float:
    if char.isascii():
        return 0.55
    return 1.0 if unicodedata.east_asian_width(char) in ("W", "F") else 0.62


def _characters(
    el: etree._Element, style: dict[str, str], rules: dict[str, dict[str, str]]
) -> list[_Character]:
    # Keep the whole span ancestry so parent position lists also count child text.
    # Only consume list entries after trimming and collapsing the entire stream.
    stream: list[tuple[str, tuple[_Span, ...]]] = []

    def visit(node: etree._Element, current: dict[str, str], parents: tuple[_Span, ...]) -> None:
        positions = {
            key: parse_number_list(node.attrib[key])
            for key in ("x", "y", "dx", "dy")
            if key in node.attrib
        }
        stack = parents + (_Span(current, positions),)
        if node.text:
            stream.append((node.text, stack))
        for child in node:
            if child.tag == f"{{{SVG_NS}}}tspan":
                nested = _style_for(child, current, rules)
                if nested is not None:
                    visit(child, nested, stack)
            if child.tail:
                stream.append((child.tail, stack))

    visit(el, style, ())
    chars: list[_Character] = []

    # Tokenize the joined stream, including codes split across adjacent spans.
    # A collapsed space keeps the style of the first whitespace character.
    raw = "".join(text for text, _ in stream)
    origins = [stack for text, stack in stream for _ in text]
    for match in _TEXT_TOKEN.finditer(raw):
        token = match[0]
        if token.isspace():
            if not chars or match.end() == len(raw):
                continue
            token = " "
        is_code = len(token) > 1
        char = "Φ" if is_code else token
        stack = origins[match.start()]
        position = {}
        for span in stack:
            for key, values in span.positions.items():
                if span.index < len(values):
                    position[key] = values[span.index]
            span.index += 1
        current = stack[-1].style
        size = float(current.get("font-size", "12").removesuffix("px"))
        if not math.isfinite(size) or size <= 0:
            raise ValueError("invalid text size")
        family = current.get("font-family", "").split(",")[0].strip(" '\"").upper()
        grade = family == "SJQY" and (is_code or char in _GRADE_LETTERS)
        advance = _png_calibrated_advance(char) * size
        chars.append(_Character(char, current, position, size, advance, grade))

    return chars


def _baseline_offset(char: _Character) -> float:
    wide = unicodedata.east_asian_width(char.char) in ("W", "F")
    # Measured alphabetic baseline shifts from the sample PNGs, in em.
    return {
        "middle": 0.391 if wide else 0.281,
        "central": TEXT_BASELINE_OFFSET,
        "text-after-edge": -0.344 if wide else -0.219,
        "text-before-edge": 0.8,
        "hanging": 0.64,
    }.get(char.style.get("dominant-baseline", "auto"), 0.0)


def _layout_text(chars: list[_Character], ctm: np.ndarray) -> list[_Glyph]:
    a, c, e = ctm[0].tolist()
    b, d, f = ctm[1].tolist()
    angle = math.degrees(math.atan2(b, a))
    vertical_scale = math.hypot(c, d)
    glyphs = []
    x = y = 0.0
    start = 0
    while start < len(chars):
        # An absolute x or y starts a new independently anchored text chunk.
        end = start + 1
        while end < len(chars) and not ("x" in chars[end].position or "y" in chars[end].position):
            end += 1
        first = chars[start]
        width = sum(item.advance for item in chars[start:end])
        width += sum(item.position.get("dx", 0) for item in chars[start + 1 : end])
        anchor = {"middle": 0.5, "end": 1.0}.get(first.style.get("text-anchor"), 0.0)
        x = first.position.get("x", x) - anchor * width
        y = first.position.get("y", y)
        for item in chars[start:end]:
            x += item.position.get("dx", 0)
            y += item.position.get("dy", 0)
            if item.char != " " and _visible(item.style, "fill"):
                lx = x + item.advance * 0.5
                ly = y + (_baseline_offset(item) - TEXT_BASELINE_OFFSET) * item.size
                gx, gy = a * lx + c * ly + e, b * lx + d * ly + f
                height = vertical_scale * item.size
                if not all(map(math.isfinite, (gx, gy, height))) or height <= 0:
                    raise ValueError("invalid transformed glyph")
                glyphs.append(_Glyph(item.char, gx, gy, height, angle, item.grade))
            x += item.advance
        start = end
    return glyphs


def _parse_root(root: etree._Element) -> _ParsedSVG:
    result = _ParsedSVG([], [], [], [])
    rules = _style_rules(root)

    def visit(
        el: etree._Element, parent: dict[str, str], ctm: np.ndarray, transformed: bool
    ) -> None:
        if not isinstance(el.tag, str) or etree.QName(el).namespace != SVG_NS:
            return
        tag = etree.QName(el).localname
        if tag not in ("svg", "g", "text", "line", "path", "circle"):
            return
        try:
            style = _style_for(el, parent, rules)
            if style is None:
                return
            if "transform" in el.attrib:
                transformed = True
                ctm = ctm @ parse_transform_list(el.attrib["transform"])
            if tag in ("svg", "g"):
                for child in el:
                    visit(child, style, ctm, transformed)
            elif tag == "text":
                glyphs = _layout_text(_characters(el, style, rules), ctm)
                if glyphs:
                    result.texts.append(glyphs)
            elif not transformed and _visible(style, "stroke"):
                sw = float(style.get("stroke-width", "1.5").removesuffix("px"))
                if sw <= 0 or not math.isfinite(sw):
                    return
                sem = el.get("data-semantic-name")
                if tag == "path":
                    arc = parse_constant_radius_arc(el.get("d", ""))
                    if arc is not None:
                        result.arcs.append(_ParsedArc(*arc, sw, sem))
                    return
                coords = geometry_coordinates(el)
                if tag == "line":
                    if coords[:2] != coords[2:]:
                        result.lines.append(_ParsedLine(*coords, sw, sem))
                else:
                    result.circles.append(_ParsedCircle(*coords, sw, sem))
        except ValueError as exc:
            # A bad local attribute must not remove the valid siblings of this node.
            _LOG.warning("Ignoring <%s> at SVG line %s: %s", tag, el.sourceline, exc)

    visit(root, {}, np.eye(3), False)
    return result


def _parse_svg(svg_path_or_text: str | Path) -> _ParsedSVG:
    return _parse_root(parse_svg_root(svg_path_or_text))


def _compatible(pred: _Glyph, ref: _Glyph) -> bool:
    if pred.char == ref.char:
        return True
    if ref.grade:
        return pred.char in _GRADE_LETTERS or pred.char in _DIAMETERS
    return pred.char in _DIAMETERS and ref.char in _DIAMETERS


def _compute_text_f1(pred_texts: list[list[_Glyph]], ref_texts: list[list[_Glyph]]) -> float:
    pred = [g for line in pred_texts for g in line]
    ref = [g for line in ref_texts for g in line]
    if not pred or not ref:
        return float(not pred and not ref)

    # Match one-to-one. Nearest-first can consume the only candidate of a neighbour.
    tree = cKDTree([(g.x, g.y) for g in pred])
    nearby = tree.query_ball_point([(g.x, g.y) for g in ref], [0.5 * g.height for g in ref])
    indices, offsets = [], [0]
    for glyph, neighbours in zip(ref, nearby):
        for i in neighbours:
            candidate = pred[i]
            if not (0.5 * glyph.height <= candidate.height <= 2 * glyph.height):
                continue
            if abs((candidate.angle - glyph.angle + 180) % 360 - 180) > 30:
                continue
            if _compatible(candidate, glyph):
                indices.append(i)
        offsets.append(len(indices))
    graph = csr_matrix(
        (np.ones(len(indices), dtype=bool), indices, offsets), shape=(len(ref), len(pred))
    )
    matched = maximum_bipartite_matching(graph, perm_type="column")
    return 2.0 * int(np.count_nonzero(matched >= 0)) / (len(ref) + len(pred))


def _f1(precision: float, recall: float) -> float:
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / denom)


class _Curve(NamedTuple):
    """A segment (origin + t * delta) or a polar interval (center, radius, angles)."""

    x: float
    y: float
    dx: float
    dy: float
    radius: float = 0.0
    start: float = 0.0
    sweep: float = 0.0


def _line_curve(line: _ParsedLine) -> _Curve:
    # Canonical orientation deduplicates reversed copies within each class.
    a, b = sorted(((line.x1, line.y1), (line.x2, line.y2)))
    return _Curve(*a, b[0] - a[0], b[1] - a[1])


def _circle_curve(circle: _ParsedCircle) -> _Curve:
    return _Curve(circle.cx, circle.cy, 0, 0, circle.r, 0, math.tau)


def _geometry(parsed: _ParsedSVG) -> tuple[set[_Curve], dict[str, set[_Curve]]]:
    all_curves: set[_Curve] = set()
    by_class: dict[str, set[_Curve]] = {}

    def add(curve: _Curve, semantic: str | None) -> None:
        all_curves.add(curve)
        if semantic in TARGET_SEMANTIC_SET:
            by_class.setdefault(semantic, set()).add(curve)

    for line in parsed.lines:
        add(_line_curve(line), line.semantic)
    for arc in parsed.arcs:
        x, y, r, start, sweep = arc_endpoint_to_center(
            arc.x1, arc.y1, arc.r, arc.large_arc, arc.sweep, arc.x2, arc.y2
        )
        if sweep:
            add(_Curve(x, y, 0, 0, r, start, sweep), arc.semantic)
    for circle in parsed.circles:
        add(_circle_curve(circle), circle.semantic)
    return all_curves, by_class


def _midpoints(curves: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return interval midpoints, owning primitive indices and represented lengths."""
    x, y, dx, dy, r, start, sweep = curves.T
    lengths = np.hypot(dx, dy) + r * np.abs(sweep)
    counts = np.maximum(1, np.ceil(lengths / step).astype(np.intp))
    owners = np.repeat(np.arange(len(curves)), counts)
    offsets = np.cumsum(counts) - counts
    t = (np.arange(len(owners)) - offsets[owners] + 0.5) / counts[owners]
    points = np.column_stack((x[owners] + t * dx[owners], y[owners] + t * dy[owners]))
    polar = r[owners] > 0
    ids = owners[polar]
    angle = start[ids] + t[polar] * sweep[ids]
    points[polar, 0] += r[ids] * np.cos(angle)
    points[polar, 1] += r[ids] * np.sin(angle)
    return points, owners, (lengths / counts)[owners]


def _within_tolerance(points: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Exact point-to-segment, circle or directed circular arc distance."""
    x, y, dx, dy, r, start, sweep = curves.T
    px, py = points[:, 0] - x, points[:, 1] - y
    straight = r == 0
    distance = np.empty(len(points))
    u, v = dx[straight], dy[straight]
    sx, sy = px[straight], py[straight]
    t = np.clip((sx * u + sy * v) / (u * u + v * v), 0, 1)
    distance[straight] = np.hypot(sx - t * u, sy - t * v)

    polar = ~straight
    if np.any(polar):
        ax, ay, radius = px[polar], py[polar], r[polar]
        begin, delta = start[polar], sweep[polar]
        travel = ((np.arctan2(ay, ax) - begin) * np.sign(delta)) % math.tau
        radial = np.abs(np.hypot(ax, ay) - radius)
        outside = travel > np.abs(delta)
        if np.any(outside):

            def endpoint_distance(angle: np.ndarray) -> np.ndarray:
                return np.hypot(
                    ax[outside] - radius[outside] * np.cos(angle[outside]),
                    ay[outside] - radius[outside] * np.sin(angle[outside]),
                )

            radial[outside] = np.minimum(endpoint_distance(begin), endpoint_distance(begin + delta))
        distance[polar] = radial
    return distance <= GEOM_TOLERANCE_PX + 1e-9


class _SpatialIndex:
    # Every point of a target interval lies within half its length of its
    # midpoint. The tree is only a broad phase; it never decides a match.
    STEP = 8.0

    def __init__(self, curves: set[_Curve]):
        self.curves = np.asarray(list(curves), dtype=float).reshape(-1, 7)
        centers, self.owners, _ = _midpoints(self.curves, self.STEP)
        self.tree = cKDTree(centers)

    def covers(self, points: np.ndarray) -> np.ndarray:
        covered = np.zeros(len(points), dtype=bool)
        if not len(self.curves) or not len(points):
            return covered
        radius = GEOM_TOLERANCE_PX + self.STEP / 2 + 1e-9
        pairs = cKDTree(points).sparse_distance_matrix(self.tree, radius, output_type="ndarray")
        rows = pairs["i"]
        targets = self.owners[pairs["j"]]
        hits = _within_tolerance(points[rows], self.curves[targets])
        covered[rows[hits]] = True
        return covered


def _coverage(
    source: set[_Curve], target: set[_Curve], optional: set[_Curve] | None = None
) -> tuple[float, float]:
    """Matched length and scored length. Optional portions only affect grid precision."""
    if not source:
        return 0.0, 0.0
    index = _SpatialIndex(target)
    optional_index = _SpatialIndex(optional) if optional else None
    curves = np.asarray(list(source), dtype=float)
    matched = total = 0.0
    # Limit temporary point-pair arrays on full engineering drawings.
    for first in range(0, len(curves), 256):
        points, _, weights = _midpoints(curves[first : first + 256], 1.0)
        for offset in range(0, len(points), 16384):
            block = points[offset : offset + 16384]
            w = weights[offset : offset + 16384]
            hits = index.covers(block)
            if optional_index is not None:
                ignore = ~hits & optional_index.covers(block)
                w[ignore] = 0
            matched += w[hits].sum()
            total += w.sum()
    return float(matched), float(total)


def _geometry_f1(
    pred: set[_Curve], ref: set[_Curve], optional: set[_Curve] | None = None
) -> float | None:
    """None means the class has no mandatory reference or scored prediction."""
    if optional:
        ref = ref - optional
        pred = pred - optional
    if not pred and not ref:
        return None
    if not pred or (not ref and not optional):
        return 0.0
    if pred == ref:
        return 1.0
    hits, total = _coverage(pred, ref, optional)
    if not ref:
        return None if total == 0 else 0.0
    if not hits:
        return 0.0
    recalled, ref_total = _coverage(ref, pred)
    return _f1(hits / total, recalled / ref_total)


def _radial_connection(line: _ParsedLine, circle: _ParsedCircle) -> bool:
    r = circle.r
    dx, dy = line.x2 - line.x1, line.y2 - line.y1
    length = math.hypot(dx, dy)
    if length == 0:
        return False
    ax, ay = line.x1 - circle.cx, line.y1 - circle.cy
    bx, by = line.x2 - circle.cx, line.y2 - circle.cy
    if abs(ax * dy - ay * dx) > 0.35 * r * length:
        return False
    near, far = sorted((math.hypot(ax, ay), math.hypot(bx, by)))
    # Leaders normally begin on the rim. CAD exports can extend them to the center.
    tolerance = max(1.0, 0.08 * r)
    if far <= r or min(near, abs(near - r)) > tolerance:
        return False
    return ax * bx + ay * by >= -tolerance * far


def _axis_annotations(ref: _ParsedSVG, width: int, height: int) -> set[_Curve]:
    """Identify optional grid geometry from the reference only."""
    labels = [
        (
            sum(g.x for g in run) / len(run),
            sum(g.y for g in run) / len(run),
            sum(g.height for g in run) / len(run),
        )
        for run in ref.texts
        if 1 <= len(run) <= 5
    ]
    eligible = {"grid", "annotation"}
    lines = [line for line in ref.lines if line.semantic in eligible]
    optional = set()
    for circle in ref.circles:
        if circle.semantic not in eligible:
            continue
        x, y, r = circle.cx, circle.cy, circle.r
        label_count = sum(
            0.75 * r <= h <= 1.4 * r and math.hypot(x - lx, y - ly) <= 0.70 * r
            for lx, ly, h in labels
        )
        edge = min(x / width, y / height, 1 - x / width, 1 - y / height)
        # Split labels identify detail callouts. Inset, rotated grids also
        # need a radial leader; unlabeled circles need an edge and a leader.
        if label_count > 1 or edge > 0.30 or (edge > 0.20 and label_count == 0):
            continue
        connected = [line for line in lines if _radial_connection(line, circle)]
        if (label_count and edge <= 0.20) or connected:
            optional.add(_circle_curve(circle))
            # A through-axis can establish the bubble's role but remains mandatory.
            optional.update(
                _line_curve(line)
                for line in connected
                if math.hypot(line.x2 - line.x1, line.y2 - line.y1) <= 12 * r
            )
    return optional


def _make_disk_structure(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= (radius * radius)


_DISK_1PX = _make_disk_structure(1)
_DISK_4PX = _make_disk_structure(int(GEOM_TOLERANCE_PX))


def _rasterize_geometry(parsed: _ParsedSVG, width: int, height: int) -> np.ndarray:
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    for ln in parsed.lines:
        sw = max(1, round(ln.stroke_width))
        draw.line([(ln.x1, ln.y1), (ln.x2, ln.y2)], fill=255, width=sw)

    for arc in parsed.arcs:
        sw = max(1, round(arc.stroke_width))
        pts = sample_arc_points(
            arc.x1, arc.y1, arc.r, arc.large_arc, arc.sweep, arc.x2, arc.y2, step=1.5
        )
        if pts.shape[0] >= 2:
            draw.line([tuple(p) for p in pts], fill=255, width=sw)

    for cir in parsed.circles:
        sw = max(1, round(cir.stroke_width))
        pts = sample_circle_points(cir.cx, cir.cy, cir.r, step=1.5)
        if pts.shape[0] >= 3:
            closed = [tuple(p) for p in pts] + [tuple(pts[0])]
            draw.line(closed, fill=255, width=sw)

    return np.asarray(img) > 0


def _compute_render_f1(pred: _ParsedSVG, ref: _ParsedSVG, width: int, height: int) -> float:
    pred_mask = _rasterize_geometry(pred, width, height)
    ref_mask = _rasterize_geometry(ref, width, height)
    return _render_f1_from_masks(pred_mask, ref_mask, _DISK_4PX)


def _render_f1_from_masks(pred_mask: np.ndarray, ref_mask: np.ndarray, disk: np.ndarray) -> float:
    pred_sum = int(pred_mask.sum())
    ref_sum = int(ref_mask.sum())
    if pred_sum == 0 and ref_sum == 0:
        return 1.0
    if pred_sum == 0 or ref_sum == 0:
        return 0.0

    dil_ref = binary_dilation(ref_mask, structure=disk)
    dil_pred = binary_dilation(pred_mask, structure=disk)

    precision = float(np.logical_and(pred_mask, dil_ref).sum()) / pred_sum
    recall = float(np.logical_and(ref_mask, dil_pred).sum()) / ref_sum
    return _f1(precision, recall)


def evaluate_svg_pair(
    pred_svg: str | Path,
    ref_svg: str | Path,
    width: int,
    height: int,
    problem_id: str = "001",
) -> EvaluationReport:
    """Evaluate a predicted SVG against a reference SVG using the Tianchi 532537 formula."""
    validation, root = validate_document(pred_svg, width, height)
    if validation.zero_score_fatal:
        reason = (
            "; ".join(validation.errors)
            if validation.errors
            else "Zero-score disqualifier triggered."
        )
        return EvaluationReport(
            problem_id=problem_id,
            valid=False,
            zero_score_reason=reason,
            vector_f1=0.0,
            semantic_macro_f1=0.0,
            render_f1=0.0,
            text_f1=0.0,
            total_score=0.0,
            per_class_f1={},
        )

    assert root is not None
    pred = _parse_root(root)
    ref = _parse_svg(ref_svg)
    pred_curves, pred_classes = _geometry(pred)
    ref_curves, ref_classes = _geometry(ref)
    optional = _axis_annotations(ref, width, height)

    vector_f1 = _geometry_f1(pred_curves, ref_curves)
    if vector_f1 is None:
        vector_f1 = 1.0

    per_class_f1 = {}
    for name in sorted(pred_classes.keys() | ref_classes.keys()):
        score = _geometry_f1(
            pred_classes.get(name, set()),
            ref_classes.get(name, set()),
            optional if name == "grid" else None,
        )
        if score is not None:
            per_class_f1[name] = score
    semantic_macro_f1 = float(np.mean(list(per_class_f1.values()))) if per_class_f1 else 1.0

    # 3. Render Consistency F1 (20%)
    render_f1 = _compute_render_f1(pred, ref, width, height)

    # 4. Text F1 (10%)
    text_f1 = _compute_text_f1(pred.texts, ref.texts)

    total_score = round(
        (0.40 * vector_f1 + 0.30 * semantic_macro_f1 + 0.20 * render_f1 + 0.10 * text_f1) * 100.0,
        2,
    )

    return EvaluationReport(
        problem_id=problem_id,
        valid=validation.valid,
        zero_score_reason=None,
        vector_f1=round(vector_f1, 6),
        semantic_macro_f1=round(semantic_macro_f1, 6),
        render_f1=round(render_f1, 6),
        text_f1=round(text_f1, 6),
        total_score=total_score,
        per_class_f1={k: round(v, 6) for k, v in per_class_f1.items()},
    )


# Keep both public spellings for callers of the pair evaluator.
evaluate_svg = evaluate_svg_pair


# ---------------------------------------------------------------------------
# Strict calibrated evaluator
# ---------------------------------------------------------------------------
#
# Strict matching preserves primitive identity, multiplicity and the original
# SVG parameters. Only the reference-derived grid exemption is shared.


@dataclass
class _StrictEntity:
    kind: str
    semantic: str | None
    stroke_width: float
    parts: tuple[object, ...]
    signature: object
    length: float
    scored_samples: tuple[np.ndarray, np.ndarray] | None = None


def _strict_arc_geometry(
    arc: _ParsedArc,
) -> tuple[float, float, float, float, float] | None:
    """Return the center, original radius, start angle and signed sweep.

    SVG's endpoint syntax is only geometrically realizable when the supplied
    radius is at least half the chord.  The legacy helper silently enlarges a
    too-small radius.  Strict scoring retains the supplied radius and marks
    such an arc as degenerate instead of hiding the error.
    """
    dx = (arc.x1 - arc.x2) * 0.5
    dy = (arc.y1 - arc.y2) * 0.5
    half_chord = math.hypot(dx, dy)
    radius = float(arc.r)
    if half_chord < 1e-12:
        return (arc.x1, arc.y1, radius, 0.0, 0.0)
    if radius < half_chord:
        return None
    root = math.sqrt(max(0.0, radius * radius - half_chord * half_chord))
    factor = root / half_chord
    if bool(arc.large_arc) == bool(arc.sweep):
        factor = -factor
    cx = factor * dy + (arc.x1 + arc.x2) * 0.5
    cy = -factor * dx + (arc.y1 + arc.y2) * 0.5
    theta1 = math.atan2(arc.y1 - cy, arc.x1 - cx)
    theta2 = math.atan2(arc.y2 - cy, arc.x2 - cx)
    dtheta = theta2 - theta1
    if arc.sweep and dtheta < 0.0:
        dtheta += math.tau
    elif not arc.sweep and dtheta > 0.0:
        dtheta -= math.tau
    return (cx, cy, radius, theta1, dtheta)


def _strict_line_canonical(line: _ParsedLine) -> _ParsedLine:
    first = (line.x1, line.y1)
    second = (line.x2, line.y2)
    if second < first:
        first, second = second, first
    return _ParsedLine(*first, *second, line.stroke_width, line.semantic)


def _strict_merge_collinear(lines: list[_ParsedLine]) -> list[_ParsedLine]:
    """Use the pre-E1 support-line key and interval sweep, preserving semantics."""
    groups: dict[tuple, list[_ParsedLine]] = {}
    for raw in lines:
        line = _strict_line_canonical(raw)
        dx, dy = line.x2 - line.x1, line.y2 - line.y1
        length = math.hypot(dx, dy)
        if not length:
            continue
        ux, uy = dx / length, dy / length
        if abs(ux) <= 1e-12 and uy < 0:
            ux, uy = -ux, -uy
        normal = ux * line.y1 - uy * line.x1
        key = (
            line.semantic,
            round(ux, 10),
            round(uy, 10),
            round(normal, 6),
            round(line.stroke_width, 6),
        )
        groups.setdefault(key, []).append(line)

    merged = []
    for group in groups.values():
        base = group[0]
        dx, dy = base.x2 - base.x1, base.y2 - base.y1
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        group.sort(
            key=lambda line, x=ux, y=uy: (line.x1 * x + line.y1 * y, line.x2 * x + line.y2 * y)
        )
        current = group[0]
        for item in group[1:]:
            gap = (item.x1 - current.x2) * ux + (item.y1 - current.y2) * uy
            if -1e-9 <= gap <= GEOM_TOLERANCE_PX + 1e-9:
                current = replace(current, x2=item.x2, y2=item.y2)
            else:
                merged.append(current)  # preserve overlapping primitives
                current = item
        merged.append(current)
    return merged


# Diagnostic joins only. The along-line gap stays at the original CAD limit.
_JOIN_NORMAL_PX = 0.05
_JOIN_DRIFT_PX = 0.1
_JOIN_SIN = math.sin(math.radians(0.01))
_JOIN_RADIUS = math.hypot(GEOM_TOLERANCE_PX, _JOIN_NORMAL_PX) + 1e-9


def _strict_merge_lines(lines: list[_ParsedLine]) -> list[_ParsedLine]:
    """Extend the longest remaining segment in both directions.

    An endpoint tree finds neighbours without angle/offset bucket boundaries.
    Always measure against the original support line, never a moving fit.
    Prefer the closest track before the smallest gap. Each input is used once.
    """
    if not lines:
        return []

    def order(line: _ParsedLine) -> tuple:
        length = math.hypot(line.x2 - line.x1, line.y2 - line.y1)
        return (
            -length,
            line.x1,
            line.y1,
            line.x2,
            line.y2,
            line.stroke_width,
            line.semantic or "",
        )

    ordered = sorted(map(_strict_line_canonical, lines), key=order)
    points = [p for line in ordered for p in ((line.x1, line.y1), (line.x2, line.y2))]
    tree = cKDTree(points)
    used: set[int] = set()
    merged = []
    for i, base in enumerate(ordered):
        if i in used:
            continue
        used.add(i)
        dx, dy = base.x2 - base.x1, base.y2 - base.y1
        length = math.hypot(dx, dy)
        if not length:
            continue
        ends = []
        for side, sign in enumerate((-1, 1)):
            ux, uy = sign * dx / length, sign * dy / length
            tip = 2 * i + side
            while True:
                x, y = points[tip]
                start_x, start_y = points[tip ^ 1]
                tip_span = math.hypot(x - start_x, y - start_y)
                tx, ty = (x - start_x) / tip_span, (y - start_y) / tip_span
                choices = []
                for near in tree.query_ball_point((x, y), _JOIN_RADIUS):
                    j = near // 2
                    if j in used:
                        continue
                    other = ordered[j]
                    if (
                        other.semantic != base.semantic
                        or abs(other.stroke_width - base.stroke_width) > 1e-6
                    ):
                        continue
                    a, b = points[near]
                    c, d = points[near ^ 1]  # opposite endpoint of this segment
                    vx, vy = c - a, d - b
                    span = math.hypot(vx, vy)
                    if not span or ux * vx + uy * vy <= 0:
                        continue
                    # Cross products stay well conditioned at the 0.01° limit.
                    if (
                        max(abs(ux * vy - uy * vx), abs(tx * vy - ty * vx))
                        > (_JOIN_SIN + 1e-12) * span
                    ):
                        continue
                    # Both axes must see an admissible gap and normal step.
                    gap = (a - x) * tx + (b - y) * ty
                    other_gap = ((a - x) * vx + (b - y) * vy) / span
                    if (
                        min(gap, other_gap) < -1e-9
                        or max(gap, other_gap) > GEOM_TOLERANCE_PX + 1e-9
                    ):
                        continue
                    seam = max(
                        abs((b - y) * tx - (a - x) * ty),
                        abs((b - y) * vx - (a - x) * vy) / span,
                    )
                    offset = abs((b - base.y1) * ux - (a - base.x1) * uy)
                    drift = abs((d - base.y1) * ux - (c - base.x1) * uy)
                    if max(seam, offset) > _JOIN_NORMAL_PX + 1e-9 or drift > _JOIN_DRIFT_PX + 1e-9:
                        continue
                    choices.append((offset, seam, gap, near))
                if not choices:
                    break
                near = min(choices)[-1]
                used.add(near // 2)
                tip = near ^ 1
            ends.append(points[tip])
        merged.append(
            _strict_line_canonical(
                _ParsedLine(*ends[0], *ends[1], base.stroke_width, base.semantic)
            )
        )
    return merged


def _strict_arc_group(
    arcs: list[_ParsedArc], ignore_semantic: bool = False
) -> list[tuple[_ParsedArc, ...]]:
    """Find disjoint arc sets that cover a complete circle."""
    groups: list[list[_ParsedArc]] = []
    unused = set(range(len(arcs)))
    while unused:
        seed_index = min(unused)
        seed = arcs[seed_index]
        seed_geometry = _strict_arc_geometry(seed)
        if seed_geometry is None:
            unused.remove(seed_index)
            continue
        cx, cy, radius, _, _ = seed_geometry
        cluster = []
        for index in sorted(unused):
            geometry = _strict_arc_geometry(arcs[index])
            if geometry is not None and (
                (ignore_semantic or arcs[index].semantic == seed.semantic)
                and
                math.hypot(geometry[0] - cx, geometry[1] - cy) <= GEOM_TOLERANCE_PX
                and abs(geometry[2] - radius) <= GEOM_TOLERANCE_PX
                and abs(arcs[index].stroke_width - seed.stroke_width) <= 1e-6
            ):
                cluster.append(index)
        if len(cluster) < 2:
            unused.remove(seed_index)
            continue

        intervals: list[tuple[float, float, int]] = []
        for index in cluster:
            geometry = _strict_arc_geometry(arcs[index])
            assert geometry is not None
            start, sweep = geometry[3], geometry[4]
            if abs(sweep) <= 1e-9 or abs(sweep) > math.tau + 1e-6:
                continue
            # The increasing polar interval starts at the end of a negative sweep.
            begin = (start + min(0.0, sweep)) % math.tau
            end = begin + abs(sweep)
            if end <= math.tau:
                intervals.append((begin, end, index))
            else:
                intervals.append((begin, math.tau, index))
                intervals.append((0.0, end - math.tau, index))
        intervals.sort()
        covered = 0.0
        cursor = 0.0
        selected: set[int] = set()
        for start, end, index in intervals:
            if start > cursor + 0.05:
                break
            if end > cursor:
                covered += end - max(cursor, start)
                cursor = end
                selected.add(index)
        # A wrap-around interval can leave cursor at tau while still having a
        # tiny numerical seam.  The 0.05 rad tolerance is far below the 4px
        # geometric tolerance for all ordinary drawing circles.
        if covered >= math.tau - 0.05 and selected:
            groups.append([arcs[i] for i in sorted(selected)])
            unused.difference_update(selected)
        else:
            unused.remove(seed_index)
    return [tuple(group) for group in groups]


def _strict_entities(
    parsed: _ParsedSVG, *, loose: bool
) -> tuple[list[_StrictEntity], list[_StrictEntity]]:
    """Share the same label-preserving line partition across both F1 metrics."""
    entities: list[_StrictEntity] = []
    merge = _strict_merge_lines if loose else _strict_merge_collinear
    for line in merge(parsed.lines):
        length = math.hypot(line.x2 - line.x1, line.y2 - line.y1)
        entities.append(
            _StrictEntity("line", line.semantic, line.stroke_width, (line,), line, length)
        )

    semantic = entities + _strict_round_entities(parsed, ignore_arc_semantic=False)
    if len({arc.semantic for arc in parsed.arcs}) <= 1:
        return semantic, semantic
    # The existing arc-to-circle equivalence is label-free for vector F1.
    return semantic, entities + _strict_round_entities(parsed, ignore_arc_semantic=True)


def _strict_round_entities(
    parsed: _ParsedSVG, *, ignore_arc_semantic: bool
) -> list[_StrictEntity]:
    entities: list[_StrictEntity] = []
    grouped_arc_ids: set[int] = set()
    for group in _strict_arc_group(parsed.arcs, ignore_arc_semantic):
        grouped_arc_ids.update(id(arc) for arc in group)
        geometry = _strict_arc_geometry(group[0])
        if geometry is None:
            continue
        cx, cy, radius, _, _ = geometry
        synthetic = _ParsedCircle(
            cx, cy, radius, sum(arc.stroke_width for arc in group) / len(group), group[0].semantic
        )
        length = sum(
            abs((_strict_arc_geometry(arc) or (0, 0, 0, 0, 0))[2]
                * (_strict_arc_geometry(arc) or (0, 0, 0, 0, 0))[4])
            for arc in group
        )
        entities.append(
            _StrictEntity("circle", synthetic.semantic, synthetic.stroke_width, tuple(group), synthetic, length)
        )

    for arc in parsed.arcs:
        if id(arc) in grouped_arc_ids:
            continue
        geometry = _strict_arc_geometry(arc)
        length = abs(geometry[2] * geometry[4]) if geometry is not None else math.hypot(arc.x2 - arc.x1, arc.y2 - arc.y1)
        entities.append(_StrictEntity("arc", arc.semantic, arc.stroke_width, (arc,), arc, length))

    for circle in parsed.circles:
        entities.append(
            _StrictEntity("circle", circle.semantic, circle.stroke_width, (circle,), circle, math.tau * circle.r)
        )
    return entities


def _strict_entity_curves(entity: _StrictEntity) -> list[_Curve]:
    curves: list[_Curve] = []
    for primitive in entity.parts:
        if isinstance(primitive, _ParsedLine):
            line = _strict_line_canonical(primitive)
            curves.append(_Curve(line.x1, line.y1, line.x2 - line.x1, line.y2 - line.y1))
        elif isinstance(primitive, _ParsedCircle):
            curves.append(_Curve(primitive.cx, primitive.cy, 0.0, 0.0, primitive.r, 0.0, math.tau))
        else:
            arc = primitive
            geometry = _strict_arc_geometry(arc)
            if geometry is None:
                curves.append(_Curve(arc.x1, arc.y1, arc.x2 - arc.x1, arc.y2 - arc.y1))
            else:
                cx, cy, radius, start, sweep = geometry
                curves.append(_Curve(cx, cy, 0.0, 0.0, radius, start, sweep))
    return curves


def _strict_grid_entities(
    entities: list[_StrictEntity], mask: _SpatialIndex
) -> list[_StrictEntity]:
    """Apply the official 1 px midpoint exclusion to grid semantics alone."""
    scored = []
    for entity in entities:
        curves = np.asarray(_strict_entity_curves(entity), dtype=np.float64)
        points, _, weights = _midpoints(curves, 1.0)
        keep = ~mask.covers(points)
        if keep.all():
            scored.append(entity)
        elif keep.any() and entity.kind == "line":
            # A leader may be drawn in one stroke with a mandatory axis.
            # Match each unmasked run by its own endpoints, not the leader's.
            line = entity.signature
            assert isinstance(line, _ParsedLine)
            dx = (line.x2 - line.x1) / len(keep)
            dy = (line.y2 - line.y1) / len(keep)
            edges = np.flatnonzero(np.diff(keep, prepend=False, append=False))
            for start, end in edges.reshape(-1, 2).tolist():
                part = replace(
                    line,
                    x1=line.x1 + start * dx,
                    y1=line.y1 + start * dy,
                    x2=line.x1 + end * dx,
                    y2=line.y1 + end * dy,
                )
                scored.append(
                    replace(
                        entity,
                        parts=(part,),
                        signature=part,
                        length=float(weights[start:end].sum()),
                        scored_samples=(points[start:end], weights[start:end]),
                    )
                )
        elif keep.any():
            scored.append(
                replace(
                    entity,
                    length=float(weights[keep].sum()),
                    scored_samples=(points[keep], weights[keep]),
                )
            )
    return scored


def _strict_entity_samples(entity: _StrictEntity) -> tuple[np.ndarray, np.ndarray]:
    if entity.scored_samples is not None:
        return entity.scored_samples
    points: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for primitive in entity.parts:
        if isinstance(primitive, _ParsedLine):
            sample = sample_line_points(primitive.x1, primitive.y1, primitive.x2, primitive.y2, 1.0)
            length = math.hypot(primitive.x2 - primitive.x1, primitive.y2 - primitive.y1)
        elif isinstance(primitive, _ParsedCircle):
            sample = sample_circle_points(primitive.cx, primitive.cy, primitive.r, 1.0)
            length = math.tau * primitive.r
        else:
            arc = primitive
            geometry = _strict_arc_geometry(arc)
            if geometry is None:
                sample = sample_line_points(arc.x1, arc.y1, arc.x2, arc.y2, 1.0)
                length = math.hypot(arc.x2 - arc.x1, arc.y2 - arc.y1)
            else:
                cx, cy, radius, theta1, dtheta = geometry
                length = abs(radius * dtheta)
                if length < 1e-9:
                    sample = np.array([[arc.x1, arc.y1], [arc.x2, arc.y2]], dtype=np.float64)
                else:
                    count = max(2, math.ceil(length) + 1)
                    theta = np.linspace(theta1, theta1 + dtheta, count, dtype=np.float64)
                    sample = np.column_stack((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
        points.append(sample)
        weights.append(np.full(len(sample), length / max(len(sample), 1), dtype=np.float64))
    if not points:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.vstack(points), np.concatenate(weights)


def _strict_angle_error(a: float, b: float, unoriented: bool = False) -> float:
    period = math.pi if unoriented else math.tau
    delta = (a - b + period * 0.5) % period - period * 0.5
    return abs(delta)


def _strict_arc_tangent(arc: _ParsedArc, at_end: bool) -> tuple[float, float] | None:
    geometry = _strict_arc_geometry(arc)
    if geometry is None:
        dx, dy = arc.x2 - arc.x1, arc.y2 - arc.y1
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            return None
        sign = -1.0 if not arc.sweep else 1.0
        return (sign * dx / length, sign * dy / length)
    _, _, _, theta, sweep = geometry
    theta += sweep if at_end else 0.0
    sign = 1.0 if sweep >= 0.0 else -1.0
    return (-sign * math.sin(theta), sign * math.cos(theta))


def _strict_pair_compatible(
    pred: _StrictEntity, ref: _StrictEntity, check_semantic: bool = True
) -> bool:
    if check_semantic and pred.semantic != ref.semantic:
        return False
    if pred.kind != ref.kind:
        return False
    if pred.kind == "line":
        p, r = pred.signature, ref.signature
        assert isinstance(p, _ParsedLine) and isinstance(r, _ParsedLine)
        pdx, pdy = p.x2 - p.x1, p.y2 - p.y1
        rdx, rdy = r.x2 - r.x1, r.y2 - r.y1
        if _strict_angle_error(math.atan2(pdy, pdx), math.atan2(rdy, rdx), True) > math.radians(15):
            return False
        # A tiny tilt across vertical flips lexicographic endpoint order.
        if pdx * rdx + pdy * rdy < 0:
            return max(
                math.hypot(p.x1 - r.x2, p.y1 - r.y2), math.hypot(p.x2 - r.x1, p.y2 - r.y1)
            ) <= GEOM_TOLERANCE_PX + 1e-9
        return max(
            math.hypot(p.x1 - r.x1, p.y1 - r.y1), math.hypot(p.x2 - r.x2, p.y2 - r.y2)
        ) <= GEOM_TOLERANCE_PX + 1e-9
    if pred.kind == "circle":
        p, r = pred.signature, ref.signature
        assert isinstance(p, _ParsedCircle) and isinstance(r, _ParsedCircle)
        return (
            math.hypot(p.cx - r.cx, p.cy - r.cy) <= GEOM_TOLERANCE_PX + 1e-9
            and abs(p.r - r.r) <= GEOM_TOLERANCE_PX + 1e-9
        )
    p, r = pred.signature, ref.signature
    assert isinstance(p, _ParsedArc) and isinstance(r, _ParsedArc)
    # Reversing an SVG circular arc swaps endpoints and toggles sweep.
    # Align traversal before checking *both* tangents, even for chords < 4 px.
    if p.sweep != r.sweep:
        p = replace(p, x1=p.x2, y1=p.y2, x2=p.x1, y2=p.y1, sweep=r.sweep)
    if max(
        math.hypot(p.x1 - r.x1, p.y1 - r.y1), math.hypot(p.x2 - r.x2, p.y2 - r.y2)
    ) > GEOM_TOLERANCE_PX + 1e-9:
        return False
    pg, rg = _strict_arc_geometry(p), _strict_arc_geometry(r)
    if pg is None or rg is None:
        # A malformed small-radius arc may still be compared to an identical
        # malformed primitive, but it cannot match a valid circular arc.
        return pg is None and rg is None and abs(p.r - r.r) <= GEOM_TOLERANCE_PX + 1e-9
    if math.hypot(pg[0] - rg[0], pg[1] - rg[1]) > GEOM_TOLERANCE_PX + 1e-9:
        return False
    if abs(p.r - r.r) > GEOM_TOLERANCE_PX + 1e-9:
        return False
    for at_end in (False, True):
        pt, rt = _strict_arc_tangent(p, at_end), _strict_arc_tangent(r, at_end)
        if pt is None or rt is None:
            return False
        if _strict_angle_error(math.atan2(pt[1], pt[0]), math.atan2(rt[1], rt[0])) > math.radians(15):
            return False
    return True


def _strict_entity_bbox(entity: _StrictEntity) -> tuple[float, float, float, float]:
    """Return a conservative expanded bbox for an entity's centerline geometry."""
    xs: list[float] = []
    ys: list[float] = []

    def add_point(x: float, y: float) -> None:
        xs.append(float(x))
        ys.append(float(y))

    def add_arc(arc: _ParsedArc) -> None:
        geometry = _strict_arc_geometry(arc)
        if geometry is None:
            add_point(arc.x1, arc.y1)
            add_point(arc.x2, arc.y2)
            return
        cx, cy, radius, start, sweep = geometry
        add_point(arc.x1, arc.y1)
        add_point(arc.x2, arc.y2)
        radius = abs(radius)

        def on_sweep(angle: float) -> bool:
            if abs(sweep) >= math.tau - 1e-9:
                return True
            if sweep >= 0.0:
                delta = (angle - start) % math.tau
            else:
                delta = (start - angle) % math.tau
            return delta <= abs(sweep) + 1e-9

        for angle in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
            if on_sweep(angle):
                add_point(cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    for primitive in entity.parts:
        if isinstance(primitive, _ParsedLine):
            add_point(primitive.x1, primitive.y1)
            add_point(primitive.x2, primitive.y2)
        elif isinstance(primitive, _ParsedCircle):
            radius = abs(float(primitive.r))
            add_point(primitive.cx - radius, primitive.cy - radius)
            add_point(primitive.cx + radius, primitive.cy + radius)
        else:
            add_arc(primitive)

    if not xs:
        return (math.inf, math.inf, -math.inf, -math.inf)
    margin = GEOM_TOLERANCE_PX + 1.0
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def _strict_coverage_pair(pred: _StrictEntity, ref: _StrictEntity) -> tuple[float, float, float]:
    pred_points, pred_weights = _strict_entity_samples(pred)
    ref_points, ref_weights = _strict_entity_samples(ref)
    ref_curves = np.asarray(_strict_entity_curves(ref), dtype=np.float64).reshape(-1, 7)
    pred_curves = np.asarray(_strict_entity_curves(pred), dtype=np.float64).reshape(-1, 7)
    pred_hit = np.zeros(len(pred_points), dtype=bool)
    ref_hit = np.zeros(len(ref_points), dtype=bool)
    for first in range(0, len(pred_points), 16384):
        block = pred_points[first : first + 16384]
        distances = np.full(len(block), np.inf)
        for curve in ref_curves:
            curve_block = np.broadcast_to(curve, (len(block), 7))
            distances = np.minimum(distances, np.where(_within_tolerance(block, curve_block), 0.0, np.inf))
        pred_hit[first : first + len(block)] = distances <= GEOM_TOLERANCE_PX + 1e-9
    for first in range(0, len(ref_points), 16384):
        block = ref_points[first : first + 16384]
        distances = np.full(len(block), np.inf)
        for curve in pred_curves:
            curve_block = np.broadcast_to(curve, (len(block), 7))
            distances = np.minimum(distances, np.where(_within_tolerance(block, curve_block), 0.0, np.inf))
        ref_hit[first : first + len(block)] = distances <= GEOM_TOLERANCE_PX + 1e-9
    pred_covered = float(pred_weights[pred_hit].sum())
    ref_covered = float(ref_weights[ref_hit].sum())
    return pred_covered, ref_covered, min(pred_covered, ref_covered)


def _strict_match_f1(
    pred: list[_StrictEntity], ref: list[_StrictEntity], check_semantic: bool = True
) -> float:
    pred_total = sum(entity.length for entity in pred)
    ref_total = sum(entity.length for entity in ref)
    if pred_total <= 0.0 and ref_total <= 0.0:
        return 1.0
    if pred_total <= 0.0 or ref_total <= 0.0:
        return 0.0
    weights = np.zeros((len(pred), len(ref)), dtype=np.float64)
    coverage: dict[tuple[int, int], tuple[float, float]] = {}
    pred_bboxes = [_strict_entity_bbox(entity) for entity in pred]
    ref_bboxes = [_strict_entity_bbox(entity) for entity in ref]
    for i, p in enumerate(pred):
        p_minx, p_miny, p_maxx, p_maxy = pred_bboxes[i]
        for j, r in enumerate(ref):
            r_minx, r_miny, r_maxx, r_maxy = ref_bboxes[j]
            if p_maxx < r_minx or r_maxx < p_minx or p_maxy < r_miny or r_maxy < p_miny:
                continue
            if not _strict_pair_compatible(p, r, check_semantic=check_semantic):
                continue
            pc, rc, weight = _strict_coverage_pair(p, r)
            if weight > 0.0:
                weights[i, j] = weight
                coverage[(i, j)] = (pc, rc)
    matched_pred = matched_ref = 0.0
    if weights.size:
        rows, cols = linear_sum_assignment(-weights)
        for i, j in zip(rows.tolist(), cols.tolist()):
            if weights[i, j] <= 0.0:
                continue
            pc, rc = coverage[(i, j)]
            matched_pred += pc
            matched_ref += rc
    return _f1(matched_pred / pred_total, matched_ref / ref_total)


def _rasterize_geometry_strict(parsed: _ParsedSVG, width: int, height: int) -> np.ndarray:
    """Render geometry with subpixel-scaled float stroke widths.

    A 2x canvas keeps peak memory below roughly 100 MB at 4120x4120 while
    retaining half-pixel precision.  Text is absent because _ParsedSVG.texts
    is deliberately ignored here.
    """
    scale = 2
    hi_width, hi_height = width * scale, height * scale
    image = Image.new("L", (hi_width, hi_height), 0)
    draw = ImageDraw.Draw(image)

    def stroke(sw: float) -> int:
        return max(1, math.ceil(float(sw) * scale - 1e-9))

    def arc_points(arc: _ParsedArc) -> np.ndarray:
        geometry = _strict_arc_geometry(arc)
        if geometry is None:
            # Keep an impossible small-radius arc visibly tied to its original
            # endpoints.  In particular, never enlarge its radius to fit the
            # chord as the legacy sampler does.
            return sample_line_points(arc.x1, arc.y1, arc.x2, arc.y2, 0.5)
        cx, cy, radius, theta1, dtheta = geometry
        length = abs(radius * dtheta)
        count = max(2, math.ceil(length / 0.5) + 1)
        theta = np.linspace(theta1, theta1 + dtheta, count, dtype=np.float64)
        return np.column_stack((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))

    for line in parsed.lines:
        draw.line(
            [(line.x1 * scale, line.y1 * scale), (line.x2 * scale, line.y2 * scale)],
            fill=255,
            width=stroke(line.stroke_width),
        )
    for arc in parsed.arcs:
        points = arc_points(arc)
        if len(points) >= 2:
            draw.line([(float(x) * scale, float(y) * scale) for x, y in points], fill=255, width=stroke(arc.stroke_width))
    for circle in parsed.circles:
        points = sample_circle_points(circle.cx, circle.cy, circle.r, 0.5)
        if len(points) >= 3:
            closed = [(float(x) * scale, float(y) * scale) for x, y in points]
            closed.append(closed[0])
            draw.line(closed, fill=255, width=stroke(circle.stroke_width))
    high = np.asarray(image, dtype=np.uint8) > 0
    return high.reshape(height, scale, width, scale).any(axis=(1, 3))


def _strict_render_scores(
    pred: _ParsedSVG, ref: _ParsedSVG, width: int, height: int, *, include_1px: bool = False
) -> tuple[float, float | None]:
    """Score the same strict masks at 4 px and, for diagnostics only, at 1 px."""
    pred_mask = _rasterize_geometry_strict(pred, width, height)
    ref_mask = _rasterize_geometry_strict(ref, width, height)
    render_f1 = _render_f1_from_masks(pred_mask, ref_mask, _DISK_4PX)
    fine = _render_f1_from_masks(pred_mask, ref_mask, _DISK_1PX) if include_1px else None
    return render_f1, fine


def _strict_zero_report(problem_id: str, validation) -> EvaluationReport:
    reason = "; ".join(validation.errors) if validation.errors else "Zero-score disqualifier triggered."
    return EvaluationReport(
        problem_id=problem_id,
        valid=False,
        zero_score_reason=reason,
        vector_f1=0.0,
        semantic_macro_f1=0.0,
        render_f1=0.0,
        text_f1=0.0,
        total_score=0.0,
        per_class_f1={},
    )


STRICT_RULER_VERSION = "strict-e1b-conservative-v1"
LOOSE_RULER_VERSION = "strict-e1b-loose-v1"


@dataclass(kw_only=True)
class StrictEvaluationReport(EvaluationReport):
    ruler_version: str
    loose: StrictEvaluationReport | None = None
    render_f1_1px: float | None = None

    @property
    def split_sensitivity(self) -> float | None:
        if self.loose is None:
            return None
        return round(self.loose.total_score - self.total_score, 2)


def _strict_geometry_scores(
    pred: _ParsedSVG,
    ref: _ParsedSVG,
    width: int,
    height: int,
    *,
    loose: bool,
    grid_exemption: bool,
) -> tuple[float, dict[str, float]]:
    pred_entities, pred_vector = _strict_entities(pred, loose=loose)
    ref_entities, ref_vector = _strict_entities(ref, loose=loose)
    vector_f1 = _strict_match_f1(pred_vector, ref_vector, check_semantic=False)

    classes = sorted(
        {
            entity.semantic
            for entity in pred_entities + ref_entities
            if entity.semantic in TARGET_SEMANTIC_SET
        }
    )
    per_class_f1 = {}
    for name in classes:
        pred_class = [entity for entity in pred_entities if entity.semantic == name]
        ref_class = [entity for entity in ref_entities if entity.semantic == name]
        if grid_exemption and name == "grid":
            optional = _axis_annotations(ref, width, height)
            if optional:
                mask = _SpatialIndex(optional)
                pred_class = _strict_grid_entities(pred_class, mask)
                ref_class = _strict_grid_entities(ref_class, mask)
                if not pred_class and not ref_class:
                    continue  # no scored grid on either side, omit it from the macro
        per_class_f1[name] = _strict_match_f1(pred_class, ref_class)
    return vector_f1, per_class_f1


def evaluate_svg_pair_strict(
    pred_svg: str | Path,
    ref_svg: str | Path,
    width: int,
    height: int,
    problem_id: str = "001",
    *,
    grid_exemption: bool = True,
    include_loose: bool = False,
    include_render_1px: bool = False,
) -> StrictEvaluationReport:
    """Return conservative scores. Loose joins and 1 px render F1 are diagnostic only."""
    validation, root = validate_document(pred_svg, width, height)
    if not validation.zero_score_fatal:
        assert root is not None
        pred = _parse_root(root)
        ref = _parse_svg(ref_svg)
        render_f1, fine = _strict_render_scores(
            pred, ref, width, height, include_1px=include_render_1px
        )
        text_f1 = _compute_text_f1(pred.texts, ref.texts)

    def score(*, loose: bool) -> StrictEvaluationReport:
        version = LOOSE_RULER_VERSION if loose else STRICT_RULER_VERSION
        if not grid_exemption:
            version += "-no-grid-exemption"
        if validation.zero_score_fatal:
            zero = _strict_zero_report(problem_id, validation)
            return StrictEvaluationReport(
                **vars(zero),
                ruler_version=version,
                render_f1_1px=0.0 if include_render_1px else None,
            )
        vector_f1, per_class = _strict_geometry_scores(
            pred, ref, width, height, loose=loose, grid_exemption=grid_exemption
        )
        semantic = float(np.mean(list(per_class.values()))) if per_class else 1.0
        total = (0.40 * vector_f1 + 0.30 * semantic + 0.20 * render_f1 + 0.10 * text_f1) * 100
        return StrictEvaluationReport(
            problem_id=problem_id,
            valid=validation.valid,
            zero_score_reason=None,
            vector_f1=round(vector_f1, 6),
            semantic_macro_f1=round(semantic, 6),
            render_f1=round(render_f1, 6),
            text_f1=round(text_f1, 6),
            total_score=round(total, 2),
            per_class_f1={key: round(value, 6) for key, value in per_class.items()},
            ruler_version=version,
            render_f1_1px=round(fine, 6) if fine is not None else None,
        )

    report = score(loose=False)
    if include_loose:
        report.loose = score(loose=True)
    return report


# ---------------------------------------------------------------------------
# Platform proxy. Each observation is (public strict mean, live submission score).
# These are corpus measurements, independent of drawing names and canvas sizes.
# ---------------------------------------------------------------------------
PLATFORM_WEIGHTS = {
    "vector_f1": 40,
    "semantic_macro_f1": 30,
    "render_f1": 20,
    "text_f1": 10,
}


class PlatformAnchor(NamedTuple):
    strict: float
    live: float
    vector_f1: float
    semantic_macro_f1: float
    render_f1: float
    text_f1: float
    official_vector_f1: float
    ruler_version: str


# The historical rulers are frozen at W7C, W8E and W9.1, in that order.
# Each strict mean uses the same ten public drawings per submission.
ARCHIVE_RULER_VERSION = "strict-pre-e1"
E1_RULER_VERSION = "strict-e1"
ARCHIVE_ANCHORS = (
    PlatformAnchor(56.276, 54.22, 0.3976, 0.3999, 0.9940, 0.8497, 0.8991, ARCHIVE_RULER_VERSION),
    PlatformAnchor(57.856, 54.39, 0.4350, 0.4024, 0.9898, 0.8589, 0.8949, ARCHIVE_RULER_VERSION),
    PlatformAnchor(58.780, 54.94, 0.4318, 0.4376, 0.9896, 0.8589, 0.8956, ARCHIVE_RULER_VERSION),
)
E1_ANCHORS = (
    PlatformAnchor(60.050, 54.22, 0.4519, 0.4531, 0.9940, 0.8497, 0.8991, E1_RULER_VERSION),
    PlatformAnchor(63.332, 54.39, 0.5264, 0.4631, 0.9898, 0.8589, 0.8949, E1_RULER_VERSION),
    PlatformAnchor(64.783, 54.94, 0.5282, 0.5092, 0.9896, 0.8589, 0.8956, E1_RULER_VERSION),
)
# Only E1b adds W9.2 after W7C, W8E and W9.1. Keep the measured ruler
# independent of the running evaluator version, including for future replays.
CURRENT_ANCHORS = (
    PlatformAnchor(57.011, 54.22, 0.3849, 0.4412, 0.9940, 0.8497, 0.8991, "strict-e1b-conservative-v1"),
    PlatformAnchor(58.897, 54.39, 0.4194, 0.4578, 0.9898, 0.8589, 0.8949, "strict-e1b-conservative-v1"),
    PlatformAnchor(60.033, 54.94, 0.4186, 0.4969, 0.9896, 0.8589, 0.8956, "strict-e1b-conservative-v1"),
    PlatformAnchor(69.377, 56.16, 0.5682, 0.6089, 0.9894, 0.8592, 0.9014, "strict-e1b-conservative-v1"),
)
PLATFORM_ANCHOR_SETS: Mapping[str, tuple[PlatformAnchor, ...]] = MappingProxyType(
    {
        ARCHIVE_RULER_VERSION: ARCHIVE_ANCHORS,
        E1_RULER_VERSION: E1_ANCHORS,
        "strict-e1b-conservative-v1": CURRENT_ANCHORS,
    }
)
PLATFORM_ANCHORS = tuple((a.strict, a.live) for a in CURRENT_ANCHORS)


def _platform_features(
    strict: Mapping[str, float | str], official_vector: float | None
) -> np.ndarray:
    """Use score points, so near-constant render/text do not get huge z-scores."""
    values = np.array([strict[k] for k in PLATFORM_WEIGHTS], dtype=float)
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Strict component F1 must be in [0, 1]")
    if official_vector is not None:
        if not 0 <= official_vector <= 1:
            raise ValueError("Official vector F1 must be in [0, 1]")
        # A neutral midpoint between primitive and capacity matching halves
        # sensitivity to changes confined to splitting. Keep strict class F1
        # separate because the few transitions cannot identify extra weights.
        values[0] = (values[0] + official_vector) / 2
    return values * list(PLATFORM_WEIGHTS.values())


def _platform_ridge(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> float:
    """Centered, nonnegative ridge with an unpenalized intercept.

    Set lambda = trace(Xc.T Xc), so even the best supported direction
    retains at most half the unconstrained deviation from the prior. Use a
    common positive slope per score point, with prior vector norm equal
    to the observed RMS ratio ||yc|| / ||Xc||_F. Recompute within each fold.
    This is a shrinkage convention, not an inferred platform formula.
    """
    center = x.mean(axis=0)
    xc, yc = x - center, y - y.mean()
    scale = float(np.linalg.norm(xc))
    if scale <= 1e-12:
        return float(y.mean())
    p = x.shape[1]
    prior = np.full(p, np.linalg.norm(yc) / (scale * math.sqrt(p)))
    slopes, _ = nnls(
        np.vstack((xc, scale * np.eye(p))),
        np.concatenate((yc, scale * prior)),
    )
    return float(np.clip(y.mean() + (query - center) @ slopes, 0, 100))


def calibrate_platform_interval(
    strict: Mapping[str, float | str],
    official: Mapping[str, float] | None = None,
    *,
    anchors: tuple[PlatformAnchor, ...] = CURRENT_ANCHORS,
    domain_radius: float = 0.0,
) -> dict:
    """Predict from aggregate components. The band is a sensitivity range.

    Four current submissions (three per historical ruler) cannot identify
    four slopes and an intercept. Refit each leave-one-out fold and take
    the largest of one point, the live range and the worst absolute miss
    as the base radius. Add the domain allowance and, for extrapolation,
    five points plus the distance beyond the observed range. These choices
    provide no nominal coverage guarantee.
    """
    version = strict.get("ruler_version")
    if not isinstance(version, str) or version not in PLATFORM_ANCHOR_SETS:
        raise ValueError(f"Missing or uncalibrated strict ruler_version: {version!r}")
    registered = PLATFORM_ANCHOR_SETS[version]
    # External leave-one-out checks use a subset of the same registered set.
    # Check the entire observation, since a different ruler can be relabelled.
    if (
        any(a.ruler_version != version or a not in registered for a in anchors)
        or len(set(anchors)) != len(anchors)
    ):
        raise ValueError(f"Strict ruler_version {version!r} does not match registered anchors")
    score = float(strict["total_score"])
    if not 0 <= score <= 100 or not 0 <= domain_radius <= 100:
        raise ValueError("Invalid strict score or domain radius")
    if len(anchors) < 2:
        raise ValueError("At least two calibration observations are required")
    vector = float(official["vector_f1"]) if official is not None else None
    query = _platform_features(strict, vector)
    x = np.stack(
        [
            _platform_features(a._asdict(), a.official_vector_f1 if vector is not None else None)
            for a in anchors
        ]
    )
    y = np.array([a.live for a in anchors])
    if not np.all((0 <= y) & (y <= 100)) or not all(0 <= a.strict <= 100 for a in anchors):
        raise ValueError("Invalid calibration anchor")
    point = _platform_ridge(x, y, query)
    misses = []
    mean_misses = []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        misses.append(abs(_platform_ridge(x[train], y[train], x[i]) - y[i]))
        # The held-out live score must not enter the baseline either.
        mean_misses.append(abs(y[train].mean() - y[i]))
    loo_max_abs_err = float(max(misses))
    baseline = max(1.0, float(np.ptp(y)), loo_max_abs_err)

    # Check the unblended F1s as well. Opposing changes can hide in a total.
    totals = [a.strict for a in anchors]
    outside = max(min(totals) - score, score - max(totals), 0.0)
    over = {}
    for name, weight in PLATFORM_WEIGHTS.items():
        values = [getattr(a, name) for a in anchors]
        value = float(strict[name])
        over[name] = weight * max(min(values) - value, value - max(values), 0.0)
    if vector is not None:
        vectors = [a.official_vector_f1 for a in anchors]
        over["official_vector_f1"] = PLATFORM_WEIGHTS["vector_f1"] * max(
            min(vectors) - vector, vector - max(vectors), 0.0
        )
    distance = max(outside, sum(over.values()))
    extrapolated = distance > 1e-9
    extra = 5.0 + distance if extrapolated else 0.0
    radius = baseline + domain_radius + extra
    low = max(0.0, math.floor(10 * (point - radius)) / 10)
    high = min(100.0, math.ceil(10 * (point + radius)) / 10)
    warning = f"仅 {len(anchors)} 个真实锚点，区间无名义覆盖率"
    return {
        "ruler_version": version,
        "point": round(point, 1),
        "low": low,
        "high": high,
        "interval_width": round(high - low, 1),
        "loo_errors": [round(float(e), 6) for e in misses],
        "loo_mae": round(float(np.mean(misses)), 6),
        "loo_max_abs_err": round(loo_max_abs_err, 6),
        "mean_baseline_errors": [round(float(e), 6) for e in mean_misses],
        "mean_baseline_mae": round(float(np.mean(mean_misses)), 6),
        "extrapolated": extrapolated,
        "outside_anchor_range": [
            key for key, amount in {"total_score": outside, **over}.items() if amount > 1e-9
        ],
        "vector_input": "strict" if vector is None else "mean(strict, official)",
        "reliability": ("不可靠（超出锚点范围）。" if extrapolated else "") + warning,
        "strict_anchor_range": [min(totals), max(totals)],
        "anchor_count": len(anchors),
        "calibration_radius": round(baseline, 3),
        "extrapolation_radius": round(extra, 3),
        "domain_radius": round(domain_radius, 3),
        "band_method": "Nonnegative ridge. Empirical sensitivity range, no nominal coverage.",
    }


def calibrate_platform_score(
    strict_score: float, *, anchors: tuple[tuple[float, float], ...] = PLATFORM_ANCHORS
) -> float:
    """Compatibility-only scalar diagnostic for callers without F1 components.

    Fit all current strict/live pairs by default. Shrink the nonnegative
    least-squares slope by half using the centered sum of squares as the
    ridge penalty. Linear tails connect the fitted range to the score
    limits to preserve the bounded API.
    Use calibrate_platform_interval for submission estimates and uncertainty.
    """
    if not 0 <= strict_score <= 100:
        raise ValueError("strict_score must be in [0, 100]")
    if not anchors:
        raise ValueError("At least one anchor is required")
    x, y = np.asarray(anchors, dtype=float).T
    if not (np.all((0 < x) & (x < 100)) and np.all((0 <= y) & (y <= 100))):
        raise ValueError("Invalid scalar calibration anchors")
    dx = x - x.mean()
    penalty = float(dx @ dx)
    slope = max(0.0, float(dx @ (y - y.mean())) / (2 * penalty)) if penalty else 0.0
    limits = np.unique([x.min(), x.max()])
    fitted = np.clip(y.mean() + slope * (limits - x.mean()), 0, 100)
    return float(np.interp(strict_score, np.r_[0, limits, 100], np.r_[0, fitted, 100]))


def evaluate_svg_pair_platform(
    pred_svg: str | Path,
    ref_svg: str | Path,
    width: int,
    height: int,
    problem_id: str = "001",
) -> EvaluationReport:
    """Return strict primitive metrics and a calibrated total in live points.

    Individual pairs are scalar diagnostics only. For a submission pass
    aggregate F1 components to calibrate_platform_interval instead.
    """
    report = evaluate_svg_pair_strict(pred_svg, ref_svg, width, height, problem_id)
    if report.zero_score_reason is not None:
        return report
    diagnostic = calibrate_platform_score(report.total_score)
    return replace(
        report, total_score=round(diagnostic, 4), ruler_version=report.ruler_version + "-scalar"
    )


# ---------------------------------------------------------------------------
# Tianchi 532537 official dual-ruler evaluator
# ---------------------------------------------------------------------------


def _official_primitive_samples(
    parsed: _ParsedSVG, semantic: str | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Sample official line and circular micro-elements without deduplication.

    Each tuple contains points, length weights, unoriented tangent angles,
    local radii, and a validity mask.  Degenerate arcs retain their chord
    weight but are excluded from the compatibility tree by the mask.
    """
    result: dict[str, list[np.ndarray]] = {
        "line": [],
        "arc": [],
    }
    weights: dict[str, list[np.ndarray]] = {"line": [], "arc": []}
    angles: dict[str, list[np.ndarray]] = {"line": [], "arc": []}
    radii: dict[str, list[np.ndarray]] = {"line": [], "arc": []}
    valid: dict[str, list[np.ndarray]] = {"line": [], "arc": []}

    def add_line(x1: float, y1: float, x2: float, y2: float) -> None:
        length = math.hypot(x2 - x1, y2 - y1)
        if length <= 1e-12:
            return
        count = max(1, math.ceil(length / 1.0))
        t = (np.arange(count, dtype=np.float64) + 0.5) / count
        result["line"].append(
            np.column_stack((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
        )
        weights["line"].append(np.full(count, length / count, dtype=np.float64))
        angle = math.atan2(y2 - y1, x2 - x1) % math.pi
        angles["line"].append(np.full(count, angle, dtype=np.float64))
        radii["line"].append(np.zeros(count, dtype=np.float64))
        valid["line"].append(np.ones(count, dtype=bool))

    def add_arc(arc: _ParsedArc) -> None:
        geometry = _strict_arc_geometry(arc)
        if geometry is None:
            # Preserve the actual chord in the denominator, while making the
            # degenerate arc ineligible for matching any circular geometry.
            add_line(arc.x1, arc.y1, arc.x2, arc.y2)
            if result["line"]:
                points = result["line"].pop()
                line_weights = weights["line"].pop()
                line_angles = angles["line"].pop()
                radii["line"].pop()
                valid["line"].pop()
                result["arc"].append(points)
                weights["arc"].append(line_weights)
                angles["arc"].append(line_angles)
                radii["arc"].append(np.full(len(points), -1.0, dtype=np.float64))
                valid["arc"].append(np.zeros(len(points), dtype=bool))
            return
        cx, cy, radius, theta1, dtheta = geometry
        length = abs(radius * dtheta)
        if length <= 1e-12:
            return
        count = max(1, math.ceil(length / 1.0))
        t = (np.arange(count, dtype=np.float64) + 0.5) / count
        theta = theta1 + dtheta * t
        result["arc"].append(
            np.column_stack((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))
        )
        weights["arc"].append(np.full(count, length / count, dtype=np.float64))
        tangent = theta + (math.pi * 0.5 if dtheta >= 0.0 else -math.pi * 0.5)
        angles["arc"].append(np.mod(tangent, math.pi))
        radii["arc"].append(np.full(count, radius, dtype=np.float64))
        valid["arc"].append(np.ones(count, dtype=bool))

    def add_circle(circle: _ParsedCircle) -> None:
        radius = abs(float(circle.r))
        length = math.tau * radius
        if length <= 1e-12:
            return
        count = max(1, math.ceil(length / 1.0))
        theta = math.tau * (np.arange(count, dtype=np.float64) + 0.5) / count
        result["arc"].append(
            np.column_stack((circle.cx + radius * np.cos(theta), circle.cy + radius * np.sin(theta)))
        )
        weights["arc"].append(np.full(count, length / count, dtype=np.float64))
        angles["arc"].append(np.mod(theta + math.pi * 0.5, math.pi))
        radii["arc"].append(np.full(count, radius, dtype=np.float64))
        valid["arc"].append(np.ones(count, dtype=bool))

    for line in parsed.lines:
        if semantic is None or line.semantic == semantic:
            add_line(line.x1, line.y1, line.x2, line.y2)
    for arc in parsed.arcs:
        if semantic is None or arc.semantic == semantic:
            add_arc(arc)
    for circle in parsed.circles:
        if semantic is None or circle.semantic == semantic:
            add_circle(circle)

    packed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for family in ("line", "arc"):
        if result[family]:
            packed[family] = (
                np.vstack(result[family]),
                np.concatenate(weights[family]),
                np.concatenate(angles[family]),
                np.concatenate(radii[family]),
                np.concatenate(valid[family]),
            )
        else:
            packed[family] = (
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
            )
    return packed


def _official_optional_mask(points: np.ndarray, optional: set[_Curve]) -> np.ndarray:
    if not len(points) or not optional:
        return np.zeros(len(points), dtype=bool)
    return _SpatialIndex(optional).covers(points)


def _official_capacity_f1(
    pred: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ref: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Match sampled capacities within each primitive family."""
    pred_total = sum(float(data[1].sum()) for data in pred.values())
    ref_total = sum(float(data[1].sum()) for data in ref.values())
    if pred_total <= 1e-12 and ref_total <= 1e-12:
        return 1.0
    if pred_total <= 1e-12 or ref_total <= 1e-12:
        return 0.0

    matched = 0.0
    angle_tolerance = math.radians(15.0)
    for family in ("line", "arc"):
        pred_points, pred_weights, pred_angles, pred_radii, pred_valid = pred[family]
        ref_points, ref_weights, ref_angles, ref_radii, ref_valid = ref[family]
        if not len(pred_points) or not len(ref_points):
            continue
        valid_ref = np.flatnonzero(ref_valid & (ref_weights > 0.0))
        if not len(valid_ref):
            continue
        tree = cKDTree(ref_points[valid_ref])
        remaining = ref_weights[valid_ref].copy()
        valid_pred = np.flatnonzero(pred_valid & (pred_weights > 0.0))
        for first in range(0, len(valid_pred), 4096):
            pred_indices = valid_pred[first : first + 4096]
            nearby = tree.query_ball_point(pred_points[pred_indices], GEOM_TOLERANCE_PX + 1e-9)
            for p_index, candidates in zip(pred_indices.tolist(), nearby):
                need = float(pred_weights[p_index])
                if not candidates:
                    continue
                px, py = pred_points[p_index]
                if len(candidates) == 1:
                    ordered = candidates
                else:
                    ordered = sorted(
                        candidates,
                        key=lambda index: math.hypot(
                            px - ref_points[valid_ref[index], 0],
                            py - ref_points[valid_ref[index], 1],
                        ),
                    )
                for index in ordered:
                    ref_index = valid_ref[index]
                    if remaining[index] <= 0.0:
                        continue
                    angle_error = _strict_angle_error(pred_angles[p_index], ref_angles[ref_index], True)
                    if angle_error > angle_tolerance:
                        continue
                    if family == "arc" and abs(pred_radii[p_index] - ref_radii[ref_index]) > max(
                        GEOM_TOLERANCE_PX, 0.25 * ref_radii[ref_index]
                    ):
                        continue
                    flow = min(need, float(remaining[index]))
                    matched += flow
                    need -= flow
                    remaining[index] -= flow
                    if need <= 1e-12:
                        break
    return _f1(matched / pred_total, matched / ref_total)


def _official_capacity_for_parsed(
    pred: _ParsedSVG,
    ref: _ParsedSVG,
    semantic: str | None = None,
    optional: set[_Curve] | None = None,
) -> float | None:
    pred_samples = _official_primitive_samples(pred, semantic)
    ref_samples = _official_primitive_samples(ref, semantic)
    if optional:
        for samples in (pred_samples, ref_samples):
            for family, data in samples.items():
                points, weights, angles, radii, valid = data
                ignored = _official_optional_mask(points, optional)
                if ignored.any():
                    weights = weights.copy()
                    weights[ignored] = 0.0
                    samples[family] = (points, weights, angles, radii, valid)
    pred_total = sum(float(data[1].sum()) for data in pred_samples.values())
    ref_total = sum(float(data[1].sum()) for data in ref_samples.values())
    if pred_total <= 1e-12 and ref_total <= 1e-12:
        return None
    return _official_capacity_f1(pred_samples, ref_samples)


def evaluate_svg_pair_official(
    pred_svg: str | Path,
    ref_svg: str | Path,
    width: int,
    height: int,
    problem_id: str = "001",
) -> EvaluationReport:
    """Evaluate an SVG pair with the Tianchi 532537 official micro-element ruler."""
    validation, root = validate_document(pred_svg, width, height)
    if validation.zero_score_fatal:
        return _strict_zero_report(problem_id, validation)
    assert root is not None
    pred = _parse_root(root)
    ref = _parse_svg(ref_svg)

    vector_f1 = _official_capacity_for_parsed(pred, ref)
    if vector_f1 is None:
        vector_f1 = 1.0
    optional = _axis_annotations(ref, width, height)
    classes = sorted(
        {
            semantic
            for item in (pred.lines, pred.arcs, pred.circles, ref.lines, ref.arcs, ref.circles)
            for primitive in item
            for semantic in [primitive.semantic]
            if semantic in TARGET_SEMANTIC_SET
        }
    )
    per_class_f1: dict[str, float] = {}
    for name in classes:
        score = _official_capacity_for_parsed(
            pred, ref, name, optional if name == "grid" else None
        )
        if score is not None:
            per_class_f1[name] = score
    semantic_macro_f1 = float(np.mean(list(per_class_f1.values()))) if per_class_f1 else 1.0
    render_f1, _ = _strict_render_scores(pred, ref, width, height)
    text_f1 = _compute_text_f1(pred.texts, ref.texts)
    total_score = round(
        (0.40 * vector_f1 + 0.30 * semantic_macro_f1 + 0.20 * render_f1 + 0.10 * text_f1)
        * 100.0,
        2,
    )
    return EvaluationReport(
        problem_id=problem_id,
        valid=validation.valid,
        zero_score_reason=None,
        vector_f1=round(vector_f1, 6),
        semantic_macro_f1=round(semantic_macro_f1, 6),
        render_f1=round(render_f1, 6),
        text_f1=round(text_f1, 6),
        total_score=total_score,
        per_class_f1={key: round(value, 6) for key, value in per_class_f1.items()},
    )
