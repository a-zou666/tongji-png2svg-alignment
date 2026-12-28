"""Geometric regressions for small rotated symbols and full drawing gates."""

import math
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage as ndi

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    PreprocessArtifacts,
    TextPrimitive,
)
from png2svg.drawing_frame import DrawingFrame, FrameSet, estimate_drawing_frames
from png2svg.semantics_plumbing import (
    PlumbingResult,
    detect_plumbing_fixtures,
    recover_fixture_arcs,
)

OTHER = "other_plumbing_fixture"


def _artifacts(ink):
    h, w = ink.shape
    # Simulate all of the symbol's ink being eaten by the text classifier.
    return PreprocessArtifacts(w, h, None, None, ink, np.zeros_like(ink), ink.copy(), [])


class Scene:
    def __init__(self, angle=0):
        self.frame = DrawingFrame(math.radians(angle))
        self.origin = np.array([160., 150.])
        self.ink = np.zeros((300, 360), bool)
        y, x = np.indices(self.ink.shape)
        self.x, self.y = self.frame.project_points(
            np.stack((x, y), axis=-1) - self.origin
        ).T.reshape(2, *self.ink.shape)
        self.lines, self.arcs, self.circles = [], [], []
        scale = replace(estimate_drawing_frames([]).scale, door_r_median=70., scale_confidence=1.)
        self.frames = FrameSet((DrawingFrame(), self.frame), scale)

    def point(self, x, y):
        return self.origin + x*self.frame.unit_u + y*self.frame.unit_v

    def line(self, x1, y1, x2, y2, semantic=None):
        self.lines.append(LinePrimitive(*self.point(x1, y1), *self.point(x2, y2), semantic=semantic))
        return len(self.lines) - 1

    def detect(self, **kwargs):
        return detect_plumbing_fixtures(
            self.lines, self.arcs, self.circles, [], self.frames, _artifacts(self.ink), **kwargs
        )

    def basin(self, drain=True):
        x, y = self.x, self.y
        self.ink |= abs(np.hypot(x/27, y/22)-1) < .052
        self.ink |= abs(np.hypot(x/20, y/15)-1) < .065
        if drain:
            self.ink |= x*x + y*y <= 3**2

    def tub(self, drain=True, rim=True):
        x, y = abs(self.x), abs(self.y)
        rounded = np.hypot(np.maximum(x-55, 0), np.maximum(y-18, 0))
        self.ink |= abs(rounded - 13) <= 1.35
        if rim:
            self.ink |= (abs(x-76) <= 1.2) & (y <= 36)
            self.ink |= (abs(y-36) <= 1.2) & (x <= 76)
        if drain:
            self.ink |= (self.x-47)**2 + y*y < 4.5**2
        return self.line(-76, 36, 76, 36)

    def toilet(self):
        x, y = self.x, self.y
        self.ink |= (abs(x-34) <= 9) & (abs(y) <= 22) & ((abs(x-34) > 7) | (abs(y) > 20))
        # Flat rear, elliptical nose and near-parallel sides.
        bowl = np.hypot(np.minimum(x-4, 0)/22, y/13)
        self.ink |= (x <= 20) & (bowl <= 1.16) & ((bowl > 1) | (x > 18))
        self.line(25, -22, 43, -22)
        self.line(4, -14, 20, -14)
        self.arcs.append(ArcPrimitive(*self.point(-4, 13), 14, 14, 0, 1, *self.point(-4, -13)))

    def pan(self, offset=0, cap_width=21):
        x, y = self.x, abs(self.y-offset)
        outer = (abs(x-4) <= 27) & (y <= 15)
        body = (abs(x) < 17) & (y < 8)
        cap = (abs(x-25) < 3.1) & (y < cap_width/2 - np.maximum(x-24, 0)*1.25)
        self.ink |= outer & ~body & ~cap

    def urinal(self, both=True):
        x, y = self.x, self.y
        outside = (y >= -20) & (y <= 13) & (abs(x) <= 17 - np.maximum(y+4, 0)*.64)
        front = (abs(y) < 6.1) & (abs(x) <= 8-.49*(y+6))
        mounts = (abs(abs(x)-9) < 5) & (abs(y+11) < 2.8)
        if not both:
            mounts &= x < 0
        self.ink |= outside & ~front & ~mounts

    def shower(self, circle=False):
        x, y = 0, 86
        self.ink |= (abs(self.x) <= 1.6) & (self.y >= 51) & (self.y <= y)
        self.ink |= abs(np.hypot(self.x, self.y-y)-4.5) <= 1.15
        self.line(x, 51, x, y)
        if circle:
            self.circles.append(CirclePrimitive(*self.point(x, y), 4.5))
        else:
            # The missing 60 degrees of the arc face the rod.
            top = y - 4.5*math.cos(math.pi/6)
            self.arcs.append(ArcPrimitive(*self.point(2.25, top), 4.5, 4.5, 1, 1,
                                          *self.point(-2.25, top)))


def _labels(result):
    return Counter(box[-1] for box in result.fixture_boxes)


@pytest.mark.parametrize("angle", [0, 15, 33])
def test_sink_recovers_two_rims_and_detached_drain(angle):
    s = Scene(angle)
    s.basin()
    counter = s.line(-65, 32, 65, 32)
    s.ink |= (abs(s.x) < 65) & (abs(s.y-32) <= 1)
    original = s.ink.copy()
    with patch("png2svg.semantics_plumbing.ndi.label", wraps=ndi.label) as label:
        r = s.detect()
    assert label.call_count == 1
    assert _labels(r) == {"sink": 1}
    assert r.line_labels == {counter: OTHER}
    assert len(r.recovered_lines) >= 12
    assert len(r.recovered_circles) == 1
    assert r.recovered_circles[0].semantic == "sink"
    assert np.array_equal(s.ink, original)
    radii = []
    for line in r.recovered_lines:
        assert line.semantic == "sink"
        x, y = s.frame.project_points(np.array([line.x1, line.y1])-s.origin)[0]
        radii.append(math.hypot(x/27, y/22))
    assert min(radii) < .8 and max(radii) > .95


@pytest.mark.parametrize("angle", [0, 15])
def test_tank_and_tapered_bowl_own_only_contained_geometry(angle):
    s = Scene(angle)
    s.toilet()
    s.line(-110, 0, 120, 0)
    r = s.detect()
    assert _labels(r) == {"toilet": 1}
    assert r.line_labels == {0: "toilet", 1: "toilet"}
    assert r.arc_labels == {0: "toilet"}


@pytest.mark.parametrize("angle", [0, 15])
def test_squat_pan_recovery_and_stall_divider(angle):
    s = Scene(angle)
    for offset in (-40, 40):
        s.pan(offset)
    s.ink |= (abs(s.y) <= 1) & (abs(s.x) <= 52)
    divider = s.line(-52, 0, 52, 0)
    r = s.detect()
    assert _labels(r) == {"squat_toilet": 2}
    assert r.line_labels == {divider: OTHER}
    assert len(r.recovered_lines) >= 16
    assert {l.semantic for l in r.recovered_lines} == {"squat_toilet"}


@pytest.mark.parametrize("angle", [0, 15])
def test_urinal_mounts_and_contour_recovery(angle):
    s = Scene(angle)
    s.urinal()
    s.line(-16, -19, 16, -19)
    r = s.detect()
    assert _labels(r) == {"urinal": 1}
    assert r.line_labels == {0: "urinal"}
    assert len(r.recovered_lines) >= 6
    assert {l.semantic for l in r.recovered_lines} == {"urinal"}


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("circle", [False, True])
def test_shower_never_reassigns_a_bathtub_edge(angle, circle):
    s = Scene(angle)
    edge = s.tub()
    s.shower(circle)
    # A second broad circular arc has its center on the bathtub edge.
    # The rod-like segment inside the tub is protected by primary ownership.
    short = s.line(-10, 36, 25, 36)
    s.circles.append(CirclePrimitive(*s.point(25, 36), 4.5))
    r = s.detect()
    assert _labels(r) == {"bathtub": 1, OTHER: 1}
    assert r.line_labels == {edge: "bathtub", short: "bathtub", 1: OTHER}
    assert r.arc_labels == ({} if circle else {0: OTHER})
    assert OTHER not in r.circle_labels.values()
    assert s.lines[edge].semantic is None


def test_structural_mode_and_sheet_gate_are_independent():
    s = Scene()
    s.basin()
    s.shower()
    s.line(-70, 0, 70, 0, "concrete_beam")
    s.line(-70, 2, 70, 2, "rebar")
    assert s.detect(structural_mode=True) == PlumbingResult()
    s.ink = np.pad(s.ink, ((0, 0), (0, 2500-s.ink.shape[1])))
    assert s.detect() == PlumbingResult()
    assert s.detect(verified_door_count=2) == PlumbingResult()
    assert s.detect(verified_door_count=3, structural_mode=True) == PlumbingResult()
    assert _labels(s.detect(verified_door_count=3)) == {"sink": 1, OTHER: 1}


def test_wc_and_unrelated_linework_never_establish_ownership():
    s = Scene(15)
    s.line(-80, 0, 80, 0)
    s.line(-7, -10, 8, -10)
    r = detect_plumbing_fixtures(s.lines, [], [], [TextPrimitive(160, 150, "WC", 12)],
                                 s.frames, _artifacts(s.ink))
    assert r == PlumbingResult()


@pytest.mark.parametrize("draw", [
    lambda s: s.basin(drain=False), lambda s: s.tub(drain=False),
    lambda s: s.tub(rim=False), lambda s: s.pan(cap_width=15),
    lambda s: s.urinal(both=False),
])
def test_reject_incomplete_signatures(draw):
    s = Scene(15)
    draw(s)
    assert s.detect() == PlumbingResult()


def test_allowlist_and_existing_claims_block_other():
    s = Scene()
    s.tub()
    s.shower()
    assert s.detect(allowed_semantics=set()) == PlumbingResult()
    assert s.detect(allowed_semantics={"bathtub"}).line_labels == {0: "bathtub"}
    assert s.detect(blocked_line_indices={0, 1}).line_labels == {}
    for label in ("bathtub", "toilet", "squat_toilet", "urinal", "sink"):
        s.lines[1].semantic = label
        assert s.detect(allowed_semantics={OTHER}).line_labels == {}


def test_reusing_contained_vectors_prevents_duplicate_recovery():
    s = Scene(15)
    s.basin()
    # Only one rim survives. It cannot suppress recovery of the missing rim.
    for t in np.linspace(0, 2*math.pi, 32, endpoint=False):
        u = t + math.pi/16
        s.line(27*math.cos(t), 22*math.sin(t), 27*math.cos(u), 22*math.sin(u))
    partial = s.detect()
    assert len(partial.line_labels) == 32
    assert len(partial.recovered_lines) >= 6
    for l in partial.recovered_lines:
        x, y = s.frame.project_points(np.array([l.x1, l.y1])-s.origin)[0]
        assert math.hypot(x/27, y/22) < .85
    s.lines.extend(partial.recovered_lines)
    s.circles.extend(partial.recovered_circles)
    full = s.detect()
    assert _labels(full) == {"sink": 1}
    assert full.circle_labels == {0: "sink"}
    assert not full.recovered_lines and not full.recovered_circles


def test_sink_with_attached_tap_does_not_generate_a_drain():
    s = Scene()
    s.basin(drain=False)
    s.ink |= (abs(s.x) < 2) & (s.y >= -15) & (s.y <= -2)
    r = s.detect()
    assert _labels(r) == {"sink": 1}
    assert r.recovered_lines and not r.recovered_circles


def test_full_sheet_doors_do_not_override_structural_or_scale_evidence():
    s = Scene()
    s.tub()
    s.ink = np.pad(s.ink, ((0, 0), (0, 2200)))
    assert s.detect(verified_door_count=4).line_labels == {0: "bathtub"}
    s.frames = replace(s.frames, scale=replace(s.frames.scale, door_r_median=25.))
    assert s.detect(verified_door_count=4) == PlumbingResult()


@pytest.mark.parametrize("count", [3, 4])
def test_lost_shower_heads_require_a_repeated_row(count):
    s = Scene(15)
    s.ink |= abs(s.y-15) < 2
    for offset in (-120, -40, 40, 120)[:count]:
        s.ink |= (abs(s.x-offset) <= 1.65) & (s.y >= 15) & (s.y <= 47)
        s.ink |= np.hypot(s.x-offset, s.y-47) < 5.5
        s.line(offset, 15, offset, 47)
    r = s.detect()
    if count == 3:
        assert r == PlumbingResult()
    else:
        assert r.line_labels == dict.fromkeys(range(count), OTHER)
        assert not r.recovered_circles
        arcs = _arc_pass(s, r)
        assert len(arcs) == count
        assert all(a.semantic == OTHER and a.large_arc and not a.sweep for a in arcs)
        for arc in arcs:
            midpoint = np.array([arc.x1+arc.x2, arc.y1+arc.y2])/2
            assert (midpoint - [arc.cx, arc.cy]) @ s.frame.unit_v < 0


def test_no_artifacts_still_supports_verified_vector_heads():
    s = Scene()
    s.shower()
    r = detect_plumbing_fixtures(s.lines, s.arcs, [], [], None)
    assert r.line_labels == r.arc_labels == {0: OTHER}
    s.arcs[0].sweep = 0
    assert detect_plumbing_fixtures(s.lines, s.arcs, [], [], None) == PlumbingResult()


@pytest.mark.parametrize("angle", [0, 15])
def test_low_resolution_pan_in_an_unscaled_crop(angle):
    s = Scene()
    s.pan()
    small = ndi.rotate(s.ink[::2, ::2].astype(float), -angle, order=1, reshape=False) >= .5
    fs = estimate_drawing_frames([], width=small.shape[1], height=small.shape[0])
    fs = replace(fs, frames=(DrawingFrame(math.radians(angle)),))
    r = detect_plumbing_fixtures([], [], [], [], fs, _artifacts(small))
    assert _labels(r) == {"squat_toilet": 1}
    assert r.recovered_lines


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("kind", ["squat_toilet", "urinal"])
def test_rotating_a_coarse_raster_preserves_small_voids(angle, kind):
    s = Scene()
    if kind == "squat_toilet":
        s.pan()
        # The cap is only two rows deep before resampling.
        crop = s.ink[110:188:3, 121:199:3]
    else:
        s.urinal()
        # A diagonal mount can leave just two connected white pixels.
        crop = s.ink[112:190:3, 122:200:3]
    ink = ndi.rotate(crop.astype(float), -angle, order=1, reshape=False) >= .5
    fs = estimate_drawing_frames([], width=ink.shape[1], height=ink.shape[0])
    fs = replace(fs, frames=(DrawingFrame(math.radians(angle)),))
    r = detect_plumbing_fixtures([], [], [], [], fs, _artifacts(ink))
    assert _labels(r) == {kind: 1}
    assert {line.semantic for line in r.recovered_lines} == {kind}


@pytest.mark.parametrize("angle", [0, 15])
def test_pinholes_are_too_small_for_a_large_urinal(angle):
    s = Scene(angle)
    s.urinal()
    # Fill the mounts, then put two isolated pairs of pixels in their place.
    s.ink |= (abs(s.y+11) <= 3) & (abs(s.x) <= 14)
    for side in (-1, 1):
        x, y = np.rint(s.point(side*9, -11)).astype(int)
        s.ink[y, x:x+2] = False
    assert s.detect() == PlumbingResult()


@pytest.mark.parametrize("kind", ["bathtub", "sink", "toilet", "squat_toilet", "urinal"])
def test_counter_and_stall_respect_primary_line_claims(kind):
    vanity = Scene(15)
    vanity.basin()
    counter = vanity.line(-65, 32, 65, 32, semantic=kind)
    assert vanity.detect().line_labels == {}
    vanity.lines[counter].semantic = None
    assert vanity.detect().line_labels == {counter: OTHER}

    stalls = Scene(15)
    for offset in (-40, 40):
        stalls.pan(offset)
    divider = stalls.line(-52, 0, 52, 0, semantic=kind)
    assert stalls.detect().line_labels == {}
    stalls.lines[divider].semantic = None
    assert stalls.detect().line_labels == {divider: OTHER}


def _arc_pass(scene, result):
    """Pass previously verified ownership to the recovery stage."""
    lines = [replace(p, semantic=result.line_labels.get(i)) for i, p in enumerate(scene.lines)]
    arcs = [replace(p, semantic=result.arc_labels.get(i)) for i, p in enumerate(scene.arcs)]
    circles = [replace(p, semantic=result.circle_labels.get(i)) for i, p in enumerate(scene.circles)]
    return recover_fixture_arcs(lines + result.recovered_lines, arcs, circles + result.recovered_circles,
                                scene.ink, scene.frames, None)


@pytest.mark.parametrize("angle", [0, 17, 90])
def test_smooth_basin_recovery_preserves_existing_arcs(angle):
    s = Scene(angle)
    s.basin()
    arcs = _arc_pass(s, s.detect())
    assert len(arcs) >= 12
    assert {p.semantic for p in arcs} == {"sink"}
    # No secondary approximation on top of an already traced curve.
    assert not recover_fixture_arcs([], arcs, [], s.ink, s.frames, {"sink"})
    assert not recover_fixture_arcs([], arcs, [], s.ink, s.frames, {"bed"})
    assert not recover_fixture_arcs([], [], [], s.ink, s.frames, None)


@pytest.mark.parametrize("angle", [0, 23, 90])
def test_mixer_has_a_central_button_and_two_flanking_handles(angle):
    s = Scene(angle)
    s.basin(drain=False)
    s.ink |= (abs(s.x) <= 8) & (s.y <= -8) & (s.y >= -19)
    s.ink |= (abs(s.x) <= 4) & (s.y <= -2) & (s.y >= -12)
    result = s.detect()
    circles = result.recovered_circles
    assert len(circles) == 3
    xy = np.array([[c.cx, c.cy] for c in circles]) - s.origin
    assert np.all(xy @ s.frame.unit_v < -10)
    assert min(xy @ s.frame.unit_u) < -3 and max(xy @ s.frame.unit_u) > 3
    assert all(p.semantic == "sink" for p in circles)
    s.circles.extend(circles)
    assert not s.detect().recovered_circles


def test_narrow_fitting_between_urinal_slots():
    s = Scene()
    s.urinal()
    s.ink[(abs(s.x) < 9) & (abs(s.x) > 2) & (abs(s.y+11) < 2.8)] = False
    result = s.detect()
    (button,) = result.recovered_circles
    assert button.semantic == "urinal"
    assert math.hypot(button.cx-160, button.cy-139) < 2
    assert _arc_pass(s, result)
    s.circles.append(button)
    assert not s.detect().recovered_circles


def test_tub_requires_occupied_end_deck_for_additional_controls():
    s = Scene()
    s.tub()
    assert not s.detect().recovered_circles
    s.ink |= (s.x >= 66) & (s.x <= 75) & (abs(s.y) < 9)
    result = s.detect()
    assert len(result.recovered_circles) == 4
    assert {p.semantic for p in result.recovered_circles} == {"bathtub"}
    assert {p.semantic for p in _arc_pass(s, result)} == {"bathtub"}
    s.circles.extend(result.recovered_circles)
    assert not s.detect().recovered_circles


@pytest.mark.parametrize("angle", [0, 90])
def test_rectangular_sink_needs_inner_rim_and_compact_drain(angle):
    scene = Scene(angle)
    x, y = scene.x, scene.y
    inner = np.maximum(abs(x) - 30, abs(y) - 18)
    outer = np.maximum(abs(x) - 36, abs(y) - 22)
    scene.ink |= abs(inner) < 0.5
    scene.ink |= (x - 5)**2 + y**2 <= 3**2
    scene.line(-30, -18, 30, -18)
    assert not scene.detect(allowed_semantics={"sink"}).fixture_regions
    scene.ink |= abs(outer) < 0.5
    result = scene.detect(allowed_semantics={"sink"})
    assert result.line_labels == {0: "sink"}
    assert result.recovered_lines
    assert not scene.detect(blocked_line_indices={0}).line_labels
    probe = scene.detect(probe=True, allowed_semantics={"sink"})
    assert probe.fixture_regions and not probe.recovered_lines and not probe.line_labels
    scene.ink &= (x - 5)**2 + y**2 > 3**2
    assert not scene.detect(allowed_semantics={"sink"}).fixture_regions
