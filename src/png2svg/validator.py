"""SVG validator enforcing all Tianchi 532537 disqualifiers and schema rules."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from lxml import etree

from .contracts import ALLOWED_SVG_TAGS, VALID_SEMANTIC_NAMES, ValidationResult

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

_NUM = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_NUMBER = re.compile(_NUM)
_SEP = r"(?:\s*,\s*|\s+)"
_SEPARATOR = re.compile(_SEP)
ARC_PATH_RE = re.compile(
    rf"^\s*[Mm]\s*({_NUM}){_SEP}({_NUM})\s*(?P<command>[Aa])\s*"
    rf"({_NUM}){_SEP}({_NUM}){_SEP}({_NUM}){_SEP}([01])(?:\s*,\s*|\s*)([01]){_SEP}"
    rf"({_NUM}){_SEP}({_NUM})\s*$"
)
_DIM_RE = re.compile(rf"^\s*({_NUM})\s*(?:px)?\s*$", re.IGNORECASE)
_CSS_ROTATE_RE = re.compile(r"(?:^|[;{])\s*(?:transform|rotate|translate|scale)\s*:", re.IGNORECASE)
_TRANSFORM = re.compile(r"([a-zA-Z]+)\s*\(([^()]*)\)")
_NUMBER_LIST = re.compile(rf"{_NUM}(?:{_SEP}{_NUM})*")
_GEOMETRY_TAGS = {"line", "path", "circle"}
_FORBIDDEN_TAGS = {"image", "feimage", "rect", "polygon", "polyline", "ellipse"}
_EMBEDDED_RESOURCE_RE = re.compile(r"data\s*:\s*(?:image\s*/|[^,]*;\s*base64\b)", re.IGNORECASE)
_EXTERNAL_CSS_RE = re.compile(r"""@import\b|url\(\s*['"]?[^#'"\s)]""", re.IGNORECASE)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag


def _namespace(tag: object) -> str:
    if not isinstance(tag, str) or not tag.startswith("{"):
        return ""
    return tag[1:].split("}", 1)[0]


def load_svg_bytes(svg_path_or_text: str | Path) -> tuple[bytes, str]:
    """Load raw SVG bytes and UTF-8 text from a file path or inline SVG string."""
    if isinstance(svg_path_or_text, Path):
        raw = svg_path_or_text.read_bytes()
        return raw, raw.decode("utf-8", errors="replace")

    if isinstance(svg_path_or_text, str):
        stripped = svg_path_or_text.lstrip()
        if not stripped.startswith("<"):
            candidate = Path(svg_path_or_text)
            if candidate.is_file():
                raw = candidate.read_bytes()
                return raw, raw.decode("utf-8", errors="replace")
        return svg_path_or_text.encode("utf-8"), svg_path_or_text

    raise TypeError(f"Unsupported SVG input type: {type(svg_path_or_text)!r}")


def _parse_dim(value: str | None) -> float | None:
    if value is None:
        return None
    m = _DIM_RE.match(value)
    if not m:
        return None
    v = float(m.group(1))
    return v if math.isfinite(v) else None


def parse_number_list(value: str) -> tuple[float, ...]:
    """Parse a complete comma/whitespace-separated SVG number list."""
    value = value.strip()
    if not _NUMBER_LIST.fullmatch(value):
        raise ValueError(f"invalid SVG numbers {value!r}")
    numbers = tuple(map(float, _SEPARATOR.split(value)))
    if not all(map(math.isfinite, numbers)):
        raise ValueError(f"non-finite SVG numbers {value!r}")
    return numbers


def _parse_viewbox(value: str | None) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        values = parse_number_list(value)
    except ValueError:
        return None
    return values if len(values) == 4 else None


def parse_transform_list(value: str | None) -> np.ndarray:
    """Return the SVG CTM for column vectors, applying the rightmost operation first."""
    result = np.eye(3)
    if value is None:
        return result
    value = value.strip()
    if not value:
        raise ValueError("empty transform")
    offset = 0
    while offset < len(value):
        match = _TRANSFORM.match(value, offset)
        if not match:
            raise ValueError(f"invalid transform at offset {offset}")
        name, args = match.groups()
        nums = parse_number_list(args)
        op = np.eye(3)
        if name == "matrix" and len(nums) == 6:
            a, b, c, d, e, f = nums
            op[:2] = ((a, c, e), (b, d, f))
        elif name == "translate" and len(nums) in (1, 2):
            op[0, 2] = nums[0]
            op[1, 2] = nums[1] if len(nums) == 2 else 0
        elif name == "scale" and len(nums) in (1, 2):
            op[0, 0], op[1, 1] = nums[0], nums[-1]
        elif name == "rotate" and len(nums) in (1, 3):
            angle = math.radians(nums[0])
            c, s = math.cos(angle), math.sin(angle)
            op[:2, :2] = ((c, -s), (s, c))
            if len(nums) == 3:
                pivot = np.asarray(nums[1:])
                op[:2, 2] = pivot - op[:2, :2] @ pivot
        elif name in ("skewX", "skewY") and len(nums) == 1:
            row = 0 if name == "skewX" else 1
            op[row, 1 - row] = math.tan(math.radians(nums[0]))
        else:
            raise ValueError(f"invalid transform {match[0]!r}")
        result = result @ op
        if not np.isfinite(result).all() or np.linalg.det(result[:2, :2]) == 0:
            raise ValueError("singular or non-finite transform")
        offset = match.end()
        separator = _SEPARATOR.match(value, offset)
        if separator:
            offset = separator.end()
            if offset == len(value):
                raise ValueError("trailing transform separator")
    return result


def parse_constant_radius_arc(d: str) -> tuple[float, float, float, int, int, float, float] | None:
    """Parse canonical `M x1 y1 A r r 0 large_arc sweep x2 y2` path; return None if invalid."""
    if not isinstance(d, str):
        return None
    m = ARC_PATH_RE.match(d)
    if not m:
        return None
    x1 = float(m.group(1))
    y1 = float(m.group(2))
    rx, ry, x_rot = map(float, m.group(4, 5, 6))
    large_arc, sweep = map(int, m.group(7, 8))
    x2, y2 = map(float, m.group(9, 10))
    if m["command"] == "a":
        x2 += x1
        y2 += y1
    if not all(math.isfinite(v) for v in (x1, y1, rx, ry, x_rot, x2, y2)):
        return None
    if rx <= 0.0 or ry <= 0.0:
        return None
    if not math.isclose(rx, ry, rel_tol=1e-9, abs_tol=1e-7):
        return None
    if (x1, y1) == (x2, y2):
        return None
    r = rx + (ry - rx) * 0.5
    return (x1, y1, r, large_arc, sweep, x2, y2)


def geometry_coordinates(el: etree._Element) -> tuple[float, ...]:
    """Apply the same unitless, finite coordinate grammar during validation and scoring."""
    names = ("x1", "y1", "x2", "y2") if _local_name(el.tag) == "line" else ("cx", "cy", "r")
    values = []
    for name in names:
        raw = el.get(name)
        if raw is None or not _NUMBER.fullmatch(raw.strip()):
            raise ValueError(f"invalid or missing coordinate {name}={raw!r}")
        value = float(raw)
        if not math.isfinite(value) or (name == "r" and value <= 0):
            raise ValueError(f"invalid coordinate {name}={raw!r}")
        values.append(value)
    return tuple(values)


def _check_text_position(el: etree._Element, errors: list[str]) -> None:
    for attr in ("x", "y", "dx", "dy"):
        if attr in el.attrib:
            try:
                parse_number_list(el.attrib[attr])
            except ValueError as exc:
                errors.append(f"<{_local_name(el.tag)}> invalid {attr}: {exc}.")
    if "font-size" in el.attrib:
        size = _parse_dim(el.get("font-size"))
        if size is None or size <= 0:
            errors.append(f"<{_local_name(el.tag)}> invalid font-size.")


def parse_svg_root(source: str | Path) -> etree._Element:
    """Parse before checking resources so XML comments never become drawing content."""
    raw, _ = load_svg_bytes(source)
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    return etree.fromstring(raw, parser=parser)


def valid_png_dimensions(dims: object) -> bool:
    """Return whether a manifest entry contains two positive integer pixel counts."""
    return (
        isinstance(dims, (tuple, list))
        and len(dims) == 2
        and all(type(value) is int and value > 0 for value in dims)
    )


def validate_svg(
    svg_path_or_text: str | Path,
    expected_width: int,
    expected_height: int,
) -> ValidationResult:
    """Validate a formal submission, including its effective scorable content."""
    return validate_document(svg_path_or_text, expected_width, expected_height, submission=True)[0]


def _submission_counts(root: etree._Element) -> dict[str, int]:
    # The evaluator imports our XML helpers. Defer this import and reuse its exact
    # visibility, transform, degenerate geometry and text layout rules.
    from .evaluator import _parse_root

    drawing = _parse_root(root)
    counts = {
        "line": len(drawing.lines),
        "path": len(drawing.arcs),
        "circle": len(drawing.circles),
        "text": len(drawing.texts),
    }
    counts["total"] = sum(counts.values())
    return counts


def _check_stroke_widths(root: etree._Element, errors: list[str]) -> None:
    """Check every geometry element, including those skipped by the scorer."""
    from .evaluator import _declarations, _style_rules

    rules = _style_rules(root)
    widths: dict[etree._Element, str] = {}
    invalid = 0
    for el in root.iter():
        tag = _local_name(el.tag)
        if tag not in _GEOMETRY_TAGS and tag not in ("svg", "g"):
            continue
        width = el.get("stroke-width")
        if rules:
            # Match the scorer's selector order without its early exit for hidden nodes.
            selectors = ["*", tag]
            for name in el.get("class", "").split():
                selectors.extend(("." + name, tag + "." + name))
            if element_id := el.get("id"):
                selectors.extend(("#" + element_id, tag + "#" + element_id))
            for selector in selectors:
                width = rules.get(selector, {}).get("stroke-width", width)
        if "style" in el.attrib:
            width = _declarations(el.attrib["style"]).get("stroke-width", width)
        if width is None or width == "inherit":
            width = widths.get(el.getparent())
        if tag in ("svg", "g"):
            if width is not None:
                widths[el] = width
            continue
        value = _parse_dim(width)
        if value is None or not math.isclose(value, 1.5, rel_tol=0, abs_tol=1e-7):
            if not invalid:
                first = f"<{tag}> at line {el.sourceline} has {width!r}"
            invalid += 1
    if invalid:
        errors.append(f"Geometry stroke-width must be 1.50 ({invalid} violations, first {first}).")


def validate_document(
    svg_path_or_text: str | Path,
    expected_width: int,
    expected_height: int,
    *,
    submission: bool = False,
) -> tuple[ValidationResult, etree._Element | None]:
    """Parse and check scoring inputs. Use validate_svg for submission checks."""
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {"line": 0, "path": 0, "circle": 0, "text": 0, "total": 0}
    zero_score_fatal = False
    invalid_sweeps = 0

    if submission and not valid_png_dimensions((expected_width, expected_height)):
        errors.append("Expected positive integer PNG dimensions.")
        return ValidationResult(False, True, errors, warnings, counts), None

    try:
        root = parse_svg_root(svg_path_or_text)
    except (OSError, etree.XMLSyntaxError) as exc:
        reason = "Failed to read SVG" if isinstance(exc, OSError) else "XML parse error"
        return ValidationResult(False, True, [f"{reason}: {exc}"], [], counts), None

    # Disqualifier 2: Root tag must be <svg> with xmlns="http://www.w3.org/2000/svg"
    if _local_name(root.tag) != "svg" or _namespace(root.tag) != SVG_NS:
        zero_score_fatal = True
        errors.append(f'Root element must be <svg xmlns="{SVG_NS}">, got tag={root.tag!r}.')

    # Disqualifier 3: width, height, and viewBox must match (0, 0, expected_width, expected_height)
    w_val = _parse_dim(root.get("width"))
    h_val = _parse_dim(root.get("height"))
    vb_val = _parse_viewbox(root.get("viewBox"))

    if w_val is None or abs(w_val - expected_width) > 1e-2:
        zero_score_fatal = True
        errors.append(f"Root width mismatch: expected {expected_width}, got {root.get('width')!r}.")
    if h_val is None or abs(h_val - expected_height) > 1e-2:
        zero_score_fatal = True
        errors.append(
            f"Root height mismatch: expected {expected_height}, got {root.get('height')!r}."
        )
    if vb_val is None or any(
        abs(a - b) > 1e-2
        for a, b in zip(vb_val, (0.0, 0.0, float(expected_width), float(expected_height)))
    ):
        zero_score_fatal = True
        errors.append(
            f"Root viewBox mismatch: expected '0 0 {expected_width} {expected_height}', "
            f"got {root.get('viewBox')!r}."
        )

    # Inspect decoded attributes and text, including CSS and text outside a child.
    if root.getroottree().xpath('//processing-instruction("xml-stylesheet")'):
        zero_score_fatal = True
        errors.append("Forbidden external stylesheet.")
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        lname = _local_name(el.tag)
        if lname.lower() in _FORBIDDEN_TAGS:
            zero_score_fatal = True
            errors.append(f"Forbidden <{lname}> element detected.")
            continue

        if any(_local_name(attr) == "href" for attr in el.attrib):
            zero_score_fatal = True
            errors.append(f"Forbidden external/href resource attribute on <{lname}>.")
        if any(
            _EMBEDDED_RESOURCE_RE.search(v)
            for v in (*el.attrib.values(), el.text or "", el.tail or "")
        ):
            zero_score_fatal = True
            errors.append(f"Forbidden data:image/base64 resource on <{lname}>.")

        style = (el.text or "") if lname == "style" else el.get("style", "")
        if _EXTERNAL_CSS_RE.search(style) or any(
            _EXTERNAL_CSS_RE.search(el.get(key, "")) for key in ("fill", "stroke", "filter")
        ):
            zero_score_fatal = True
            errors.append(f"Forbidden external CSS resource on <{lname}>.")
        if _CSS_ROTATE_RE.search(style):
            warnings.append(f"CSS transform on <{lname}>. Affected drawing elements are ignored.")
        if "transform" in el.attrib:
            if lname in _GEOMETRY_TAGS or lname == "g":
                warnings.append(f"Geometry under transformed <{lname}> is ignored.")
            try:
                parse_transform_list(el.get("transform"))
            except ValueError as exc:
                warnings.append(f"Invalid transform on <{lname}>: {exc}.")

        if el is root:
            continue

        # Validate semantic label if present
        sem = el.get("data-semantic-name")
        if sem is not None and sem not in VALID_SEMANTIC_NAMES:
            errors.append(f"Invalid data-semantic-name={sem!r} on <{lname}>.")

        if _namespace(el.tag) != SVG_NS:
            errors.append(f"Unsupported namespace on <{lname}>.")
            continue
        if lname == "g":
            continue
        if lname == "style":
            warnings.append("Use presentation attributes instead of CSS stylesheets.")
            continue
        if lname == "tspan" and _local_name(el.getparent().tag) in {"text", "tspan"}:
            _check_text_position(el, errors)
            continue

        # Check allowed primitive tags
        if lname not in ALLOWED_SVG_TAGS:
            errors.append(f"Unsupported SVG tag <{lname}> (allowed: {sorted(ALLOWED_SVG_TAGS)}).")
            continue

        counts[lname] += 1

        if lname in ("line", "circle"):
            try:
                geometry_coordinates(el)
            except ValueError as exc:
                errors.append(f"<{lname}> {exc}.")
            if lname == "line" and "stroke-dasharray" in el.attrib:
                warnings.append("Line contains stroke-dasharray attribute.")
        elif lname == "path":
            d = el.get("d", "")
            arc = parse_constant_radius_arc(d)
            if arc is None:
                errors.append(
                    f"<path> d={d!r} does not match single constant-radius arc "
                    "'M x1 y1 A r r 0 [01] [01] x2 y2'."
                )
            elif submission and arc[4] != 0:
                invalid_sweeps += 1
        elif lname == "text":
            _check_text_position(el, errors)
            if "font-size" not in el.attrib and "font-size" not in style:
                warnings.append("<text> missing font-size attribute.")

    if submission:
        if invalid_sweeps:
            errors.append(f"All <path> arcs must use sweep=0 ({invalid_sweeps} violations).")
        _check_stroke_widths(root, errors)
        counts = _submission_counts(root)
        if not counts["total"]:
            zero_score_fatal = True
            errors.append("SVG contains no scorable primitives.")
    else:
        counts["total"] = counts["line"] + counts["path"] + counts["circle"] + counts["text"]
    valid = (not zero_score_fatal) and (len(errors) == 0)

    return ValidationResult(
        valid=valid,
        zero_score_fatal=zero_score_fatal,
        errors=errors,
        warnings=warnings,
        counts=counts,
    ), root
