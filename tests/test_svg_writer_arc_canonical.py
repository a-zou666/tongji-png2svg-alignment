"""Canonical arc direction must preserve geometry, raster and semantic ownership."""

from dataclasses import replace

import numpy as np
import pytest
from lxml import etree

from png2svg.contracts import ArcPrimitive, DrawingContext, ReconstructionResult
from png2svg.evaluator import _parse_svg, _rasterize_geometry_strict, sample_arc_points
from png2svg.svg_writer import write_canonical_svg


def _svg(*arcs):
    result = ReconstructionResult(DrawingContext("arc", 128, 128), [], list(arcs), [], [])
    return write_canonical_svg(result)


@pytest.mark.parametrize("large", [0, 1])
def test_reverse_sweep_preserves_sector_and_pixels(large):
    arc = ArcPrimitive(48, 40, 24, 24, large, 1, 72, 64)
    svg = _svg(arc)
    root = etree.fromstring(svg.encode())
    path, = root.findall("{*}path")
    assert path.get("d") == f"M 72.00 64.00 A 24.00 24.00 0 {large} 0 48.00 40.00"
    assert (arc.x1, arc.y1, arc.x2, arc.y2, arc.sweep) == (48, 40, 72, 64, 1)

    path.set("d", f"M 48 40 A 24 24 0 {large} 1 72 64")
    before = _parse_svg(etree.tostring(root, encoding="unicode"))
    after = _parse_svg(svg)

    def points(a):
        return sample_arc_points(a.x1, a.y1, a.r, a.large_arc, a.sweep, a.x2, a.y2)

    np.testing.assert_allclose(points(before.arcs[0]), points(after.arcs[0])[::-1], atol=1e-10)
    np.testing.assert_array_equal(
        _rasterize_geometry_strict(before, 128, 128),
        _rasterize_geometry_strict(after, 128, 128),
    )


@pytest.mark.parametrize("reverse_first", [False, True])
def test_deduplicate_only_identical_canonical_paths_and_labels(reverse_first):
    arc = ArcPrimitive(48, 40, 24, 24, 0, 0, 72, 64, semantic="single_leaf_door")
    reverse = replace(arc, x1=72, y1=64, x2=48.001, y2=40, sweep=1)
    pair = (reverse, arc) if reverse_first else (arc, reverse)
    svg = _svg(*pair, replace(arc, large_arc=1), replace(arc, sweep=1), replace(arc, semantic=None))
    paths = etree.fromstring(svg.encode()).findall("{*}path")
    assert len(paths) == 4
    assert len({path.get("d") for path in paths}) == 3
    assert all(path.get("d").split()[8] == "0" for path in paths)
    assert [path.get("data-semantic-name") for path in paths] == ["single_leaf_door"] * 3 + [None]
