"""A06 regression tests for SVG disqualification and local validation errors."""

import pytest

from png2svg.evaluator import evaluate_svg_pair_official
from png2svg.validator import validate_svg


_LINE = '<line x1="10" y1="10" x2="30" y2="10" data-semantic-name="wall"/>'


def _svg(body: str, *, viewbox: str | None = "0 0 120 80") -> str:
    attr = "" if viewbox is None else f' viewBox="{viewbox}"'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"{attr} '
        f'stroke-width="1.50">{body}</svg>'
    )


def _assert_invalid(svg: str, reason: str, *, fatal: bool) -> None:
    result = validate_svg(svg, 120, 80)
    assert not result.valid
    assert result.zero_score_fatal is fatal
    assert any(reason in error for error in result.errors), result.errors


def _assert_unscorable_primitive(body: str, reason: str) -> None:
    # A malformed primitive is local only if another primitive survives scoring.
    alone = validate_svg(_svg(body), 120, 80)
    assert not alone.valid and alone.zero_score_fatal
    assert alone.counts["total"] == 0
    assert any(reason in error for error in alone.errors)
    assert "SVG contains no scorable primitives." in alone.errors

    mixed = validate_svg(_svg(_LINE + body), 120, 80)
    assert not mixed.valid and not mixed.zero_score_fatal
    assert mixed.counts == {"line": 1, "path": 0, "circle": 0, "text": 0, "total": 1}
    assert len(mixed.errors) == 1 and reason in mixed.errors[0]


def test_empty_svg_is_fatal():
    _assert_invalid(_svg(""), "no scorable primitives", fatal=True)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('<path d="M 20 30 A 10 10 0 0 1 40 30"/>', "sweep=0"),
        ('<circle cx="60" cy="40" r="8" stroke-width="1.49"/>', "stroke-width must be 1.50"),
    ],
)
def test_visible_geometry_must_obey_submission_rules(body, reason):
    _assert_invalid(_svg(body), reason, fatal=False)


@pytest.mark.parametrize("viewbox", ["0 0 120 80", "0.01,-0.01,120,80"])
def test_valid_svg_counts_primitives_and_allows_annotation(viewbox):
    svg = _svg(
        f"<g>{_LINE}"
        '<path d="M 20 30 A 10 10 0 0 0 40 30"/>'
        '<circle cx="60" cy="40" r="8" data-semantic-name="annotation"/>'
        '<text x="70" y="50" font-size="12">A<tspan dx="2">1</tspan></text></g>',
        viewbox=viewbox,
    )
    result = validate_svg(svg, 120, 80)
    assert result.valid
    assert not result.zero_score_fatal
    assert result.errors == result.warnings == []
    assert result.counts == {"line": 1, "path": 1, "circle": 1, "text": 1, "total": 4}


@pytest.mark.parametrize(
    "viewbox",
    [
        None,
        "0 0 120",
        "0 0 120 80 1",
        "0 0 120 80px",
        "0 0 1e309 80",
        "-0.011 0 120 80",
        "0 1 120 80",
        "0 0 119 80",
        "0 0 120 81",
    ],
)
def test_missing_malformed_or_mismatched_viewbox_is_fatal(viewbox):
    _assert_invalid(_svg(_LINE, viewbox=viewbox), "Root viewBox mismatch", fatal=True)


@pytest.mark.parametrize("tag", ["image", "feImage", "rect", "polygon", "polyline", "ellipse"])
def test_forbidden_tag_is_fatal_even_inside_group(tag):
    _assert_invalid(_svg(f"{_LINE}<g><{tag}/></g>"), f"Forbidden <{tag}>", fatal=True)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('<text x="1" y="2" font-size="10" href="#label">A</text>', "external/href"),
        ('<g style="fill:url(pattern.svg#ink)"/>', "external CSS resource"),
        ('<g data-src="data:image/png;base64,AA=="/>', "data:image/base64"),
    ],
)
def test_forbidden_resources_are_fatal_on_otherwise_allowed_tags(body, reason):
    _assert_invalid(_svg(body), reason, fatal=True)


@pytest.mark.parametrize("label", ["window", "Wall", ""])
def test_unknown_semantic_is_a_local_error(label):
    circle = f'<circle cx="20" cy="30" r="5" data-semantic-name="{label}"/>'
    _assert_invalid(_svg(circle), f"Invalid data-semantic-name={label!r}", fatal=False)


@pytest.mark.parametrize(
    "path",
    [
        "M10 10 A10 12 0 0 1 20 20",  # unequal radii
        "M10 10 A0 0 0 0 1 20 20",
        "M10 10 A-10 -10 0 0 1 20 20",
        "M10 10 A10 10 0 2 1 20 20",
        "M10 10 A10 10 0 0 2 20 20",
        "M10 10 A10 10 0 0 1 10 10",  # coincident endpoints
        "M10 10 a10 10 0 0 1 0 0",
        "M10 10 A10 10 0 0 1 20 20 L30 30",
        "M10 10 A10 10 0 0 1 1e309 20",
    ],
)
def test_invalid_arc_requires_a_scorable_sibling(path):
    _assert_unscorable_primitive(f'<path d="{path}"/>', "single constant-radius arc")


@pytest.mark.parametrize(
    "body",
    [
        '<line x1="-1" y1="0" x2="121" y2="81"/>',
        '<circle cx="119" cy="1" r="5"/>',
        '<path d="M110 40 a15 15 0 0 0 30 0"/>',
        '<text x="121" y="-3" font-size="12">A</text>',
    ],
)
def test_finite_coordinates_can_extend_beyond_the_viewbox(body):
    # The current validator checks numeric syntax and finiteness, not canvas clipping.
    result = validate_svg(_svg(body), 120, 80)
    assert result.valid
    assert not result.zero_score_fatal
    assert result.errors == []
    assert result.counts["total"] == 1


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('<line x1="-1e309" y1="0" x2="120" y2="80"/>', "invalid coordinate x1"),
        ('<circle cx="1e309" cy="40" r="5"/>', "invalid coordinate cx"),
        ('<text x="1" y="1e309" font-size="12">A</text>', "invalid y"),
    ],
)
def test_numeric_overflow_requires_a_scorable_sibling(body, reason):
    _assert_unscorable_primitive(body, reason)


def test_official_scoring_preserves_valid_siblings_until_a_fatal_error():
    reference = _svg(_LINE)
    body = _LINE + '<path d="M10 10 A10 12 0 0 1 20 20"/>'
    local = evaluate_svg_pair_official(_svg(body), reference, 120, 80)
    assert not local.valid
    assert local.zero_score_reason is None
    assert local.vector_f1 == 1.0
    assert local.total_score > 0

    fatal = evaluate_svg_pair_official(_svg(body + "<rect/>"), reference, 120, 80)
    assert not fatal.valid
    assert "Forbidden <rect>" in fatal.zero_score_reason
    assert fatal.total_score == 0
    assert fatal.vector_f1 == fatal.semantic_macro_f1 == fatal.render_f1 == fatal.text_f1 == 0
