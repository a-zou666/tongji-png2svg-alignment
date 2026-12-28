"""Geometry and ownership regressions for the late E5 curve pass."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import CirclePrimitive
from png2svg.semantics_furniture import _Box as FurnitureBox
from png2svg.semantics_furniture import _fold_arcs, detect_furniture
from png2svg.semantics_plumbing import (
    _Box,
    _CurveRecovery,
    _deep_urinal_arcs,
    _Fixture,
    _lip_inset,
    _toilet_arcs,
    recover_fixture_arcs,
)


def _box(angle, w, h):
    return _Box(np.array([96., 96.]), np.array([math.cos(angle), math.sin(angle)]), w, h)


def _check_joins(arcs, joins):
    """Check tangency independently of how SVG traverses the two arcs."""
    ends = []
    for a in arcs:
        for point in (complex(a.x1, a.y1), complex(a.x2, a.y2)):
            ends.append((point, (point - complex(a.cx, a.cy))/a.rx))
    found = 0
    for i, (point, radius) in enumerate(ends):
        for other, normal in ends[:i]:
            if abs(point - other) < 1e-6:
                assert abs((radius/normal).imag) < 1e-6
                found += 1
    assert found == joins


@pytest.mark.parametrize("rotation", [0, .39, math.pi/2])
def test_recessed_urinal_cheeks_lip_and_tip_have_common_tangents(rotation):
    b = _box(rotation, 32., 28.)
    f = _Fixture("urinal", b, (SimpleNamespace(width=13.),))
    # Test the analytic construction independently from raster clipping.
    curves = _CurveRecovery(np.ones((192, 192), bool), [])
    _deep_urinal_arcs(f, curves)
    assert len(curves.arcs) == 11
    assert all(a.semantic == f.kind and a.rx == a.ry > 0 for a in curves.arcs)
    # An open outer chain (3 joins) and a closed inner chain (7).
    _check_joins(curves.arcs, 10)
    second = _CurveRecovery(curves.ink, curves.arcs)
    _deep_urinal_arcs(f, second)
    assert not second.arcs


@pytest.mark.parametrize("rotation", [0, -.37, math.pi])
def test_tank_and_tapered_bowl_are_independent(rotation):
    b = _box(rotation, 64., 42.)
    bowl = SimpleNamespace(center=b.center, width=30., height=21.,
                           points=b.center + np.outer([-10, 10, 11], b.u))
    tank = SimpleNamespace(center=b.center + 24*b.u, w_eq=36., h_eq=12.)
    fixture = _Fixture("toilet", b, (bowl, tank))
    curves = _CurveRecovery(np.ones((192, 192), bool), [])
    _toilet_arcs(fixture, curves)
    assert len(curves.arcs) == 7
    _check_joins(curves.arcs, 2)
    # A symmetric bowl has no evidence of a distinct nose.
    bowl.points = b.center + np.outer([-10, 10], b.u)
    symmetric = _CurveRecovery(curves.ink, [])
    _toilet_arcs(fixture, symmetric)
    assert len(symmetric.arcs) == 4
    blank = _CurveRecovery(np.zeros_like(curves.ink), [])
    _toilet_arcs(fixture, blank)
    assert not blank.arcs


def test_lip_requires_separate_strokes_with_measurable_width_difference():
    b = _box(0, 56., 42.)
    y, x = np.indices((192, 192)) - 96
    outer = abs(np.hypot(x/27, y/20) - 1)
    inner = abs(np.hypot(x/20, y/14) - 1) < .06
    assert not _lip_inset(b, outer < .25)
    assert not _lip_inset(b, (outer < .043) | inner)
    assert _lip_inset(b, (outer < .075) | inner) > 0


@pytest.mark.parametrize("side", [-1, 1])
def test_fold_needs_diagonal_support_and_mirrors_the_outer_turn(side):
    box = FurnitureBox(96+96j, 1+0j, 100, 44)
    pillow = FurnitureBox(130+96j, 1+0j, 15, 34)
    fold = FurnitureBox(114 + (96+side*5)*1j, 1+0j, 7, 32)
    item = SimpleNamespace(box=box, details=(pillow, fold))
    curves = _CurveRecovery(np.ones((192, 192), bool), [])
    _fold_arcs(item, curves)
    assert len(curves.arcs) == 3
    _check_joins(curves.arcs, 1)
    long = max(curves.arcs, key=lambda a: a.rx)
    assert min(side*(long.y1-96), side*(long.y2-96)) == pytest.approx(-box.h/2)
    y, x = np.indices(curves.ink.shape)
    straight = _CurveRecovery((abs(x-118) <= 1) | (abs(y-96) >= 21), [])
    _fold_arcs(item, straight)
    assert not straight.arcs


def test_late_ownership_is_local_and_obeys_probe_and_structural_gates():
    y, x = np.indices((192, 192)) - 96
    ink = ((abs(np.hypot(x/27, y/22)-1) < .052)
           | (abs(np.hypot(x/20, y/15)-1) < .065) | (x*x+y*y <= 9))
    art = SimpleNamespace(ink_mask=ink, width=192, height=192)
    drain = CirclePrimitive(96, 96, 1.5, semantic="sink")
    elsewhere = CirclePrimitive(15, 35, 1.5, semantic="sink")
    assert not recover_fixture_arcs([], [], [elsewhere], ink, None, None)

    def run(**kwargs):
        return detect_furniture([], [], [drain], [], None, art, **kwargs).recovered_arcs

    recovered = run(allowed_semantics={"sink"})
    assert recovered and all(a.semantic == "sink" for a in recovered)
    assert not run(allowed_semantics={"chair"})
    assert not run(probe=True)
    assert not run(structural_mode=True)
    assert not run(allowed_semantics=set())
    assert not recover_fixture_arcs([], recovered, [drain], ink, None, {"sink"})
