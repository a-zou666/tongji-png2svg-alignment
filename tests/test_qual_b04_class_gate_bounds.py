"""Boundary regressions for class activation and full-sheet noise removal."""

import math
from types import SimpleNamespace

import pytest

from png2svg import semantics
from png2svg.class_gate import (
    apply_class_gate,
    compute_minimal_class_evidence,
    expected_delta_macro,
    gate_semantic_classes,
)
from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    TextPrimitive,
)


def _evidence(**overrides):
    return {"p_present": 0.8, "q_expected_f1": 0.6, "independent_support": 0.35, **overrides}


def test_empty_and_non_target_inputs_do_not_propose_classes():
    assert compute_minimal_class_evidence([], [], []) == {}
    assert gate_semantic_classes([], [], [], {}) == ([], {})
    lines = [LinePrimitive(0, 0, 10, 0, "annotation"), LinePrimitive(0, 1, 10, 1)]
    assert gate_semantic_classes(lines, [], [], {"unknown": (1.0, 1.0)}) == ([], {})
    apply_class_gate(lines, [], [], set())
    assert [line.semantic for line in lines] == ["annotation", None]


def test_empty_allowlist_is_not_the_default_and_string_selects_one_class():
    lines = [LinePrimitive(0, 0, 10, 0, "wall"), LinePrimitive(0, 5, 10, 5, "glass")]
    assert compute_minimal_class_evidence(lines, [], [], allowed_semantics=[]) == {}
    evidence = compute_minimal_class_evidence(lines, [], [], "glass", analysis_mode="hybrid")
    assert list(evidence) == ["glass"]
    assert evidence["glass"]["analysis_mode"] == "hybrid"


def test_empty_keep_set_clears_only_target_labels_in_place():
    line = LinePrimitive(0, 0, 20, 0, "wall", confidence=0.4, is_dashed=True)
    arc = ArcPrimitive(10, 0, 10, 10, 0, 1, 0, 10, semantic="glass")
    circle = CirclePrimitive(50, 60, 4, "pile")
    note = CirclePrimitive(60, 70, 5, "annotation")
    apply_class_gate([line], [arc], [circle, note], set())
    assert line == LinePrimitive(0, 0, 20, 0, confidence=0.4, is_dashed=True)
    assert arc == ArcPrimitive(10, 0, 10, 10, 0, 1, 0, 10)
    assert circle == CirclePrimitive(50, 60, 4)
    assert note.semantic == "annotation"


@pytest.mark.parametrize("scores", [
    (-0.01, 0.8, 0.4), (0.8, 1.01, 0.4), (0.8, 0.7, math.nan), (0.8, math.inf, 0.4),
])
def test_invalid_utility_inputs_are_rejected(scores):
    with pytest.raises(ValueError, match="Presence probability and F1"):
        expected_delta_macro(*scores)


@pytest.mark.parametrize("margin", [-0.01, 1.01, math.nan])
def test_invalid_margin_is_rejected_even_without_candidates(margin):
    with pytest.raises(ValueError, match="safety_margin"):
        gate_semantic_classes([], [], [], safety_margin=margin)


@pytest.mark.parametrize("field, value", [
    ("instance_count", -1), ("instance_count", 1.5), ("instance_count", "many"),
    ("independent_support", -0.01), ("independent_support", math.nan),
    ("single_instance_strength", 1.01), ("single_instance_strength", math.inf),
])
def test_invalid_support_is_not_masked_by_high_probability(field, value):
    evidence = _evidence(p_present=1.0, q_expected_f1=1.0)
    evidence[field] = value
    with pytest.raises(ValueError, match=field):
        gate_semantic_classes([], [], [], {"rebar": evidence})


@pytest.mark.parametrize("score, reason", [
    (math.nextafter(0.5, 0.0), "insufficient_utility"),
    (0.5, "insufficient_utility"),
    (math.nextafter(0.5, 1.0), "keep"),
])
def test_custom_margin_requires_strictly_positive_excess(score, reason):
    kept, diagnostics = gate_semantic_classes(
        [], [], [], {"wall": (0.5, score)}, baseline_macro_f1=0.25, safety_margin=0.125,
    )
    assert diagnostics["wall"]["expected_delta_macro"] == 0.5 * score - 0.125
    assert diagnostics["wall"]["reason"] == reason
    assert kept == (["wall"] if reason == "keep" else [])


@pytest.mark.parametrize("name, minimum", [
    ("concrete_beam", 2), ("foundation", 2), ("pile", 2), ("table", 2),
    ("chair", 2), ("parking_space", 3), ("rebar", 3), ("wall", 1),
])
def test_instance_floor_is_inclusive_and_crop_requires_only_one(name, minimum):
    below = {name: _evidence(instance_count=minimum - 1)}
    kept, diagnostics = gate_semantic_classes([], [], [], below)
    assert kept == []
    assert diagnostics[name]["min_instances"] == minimum
    assert diagnostics[name]["reason"] == "insufficient_support"
    at_floor = {name: _evidence(instance_count=minimum)}
    assert gate_semantic_classes([], [], [], at_floor)[0] == [name]
    one = {name: _evidence(instance_count=1)}
    assert gate_semantic_classes([], [], [], one, is_full_sheet=False)[0] == [name]


@pytest.mark.parametrize("support, reason", [
    (math.nextafter(0.35, 0.0), "insufficient_independent_support"),
    (0.35, "keep"),
])
def test_independent_support_floor_even_with_many_instances(support, reason):
    evidence = {"rebar": _evidence(instance_count=20, independent_support=support)}
    kept, diagnostics = gate_semantic_classes([], [], [], evidence)
    assert diagnostics["rebar"]["reason"] == reason
    assert kept == (["rebar"] if reason == "keep" else [])


@pytest.mark.parametrize("presence, score, strength, reason", [
    (0.90, 0.72, 0.0, "keep"),
    (0.89, 0.72, 0.0, "insufficient_independent_support"),
    (0.90, 0.71, 0.0, "insufficient_independent_support"),
    (0.80, 0.60, 0.72, "keep"),
    (0.80, 0.60, 0.71, "insufficient_independent_support"),
    (0.10, 0.60, 0.72, "insufficient_utility"),
])
def test_strong_overrides_bypass_both_support_checks_but_not_utility(presence, score, strength, reason):
    evidence = _evidence(
        p_present=presence, q_expected_f1=score, instance_count=1,
        independent_support=0.1, single_instance_strength=strength,
    )
    kept, diagnostics = gate_semantic_classes([], [], [], {"rebar": evidence})
    assert diagnostics["rebar"]["reason"] == reason
    assert kept == (["rebar"] if reason == "keep" else [])


def test_perfect_primitive_confidence_is_not_calibrated_probability():
    line = LinePrimitive(0, 0, 100, 0, "concrete_beam", confidence=1.0)
    kept, diagnostics = gate_semantic_classes([line], [], [])
    assert kept == []
    assert diagnostics["concrete_beam"]["reason"] == "insufficient_support"
    assert not diagnostics["concrete_beam"]["strong_probability_evidence"]


@pytest.mark.parametrize("gap, start, supported", [
    (1.5, 3, False), (1.6, 3, True), (12, 3, True), (12.1, 3, False), (6, 3.1, False),
])
def test_fragment_fallback_needs_separation_and_seventy_percent_overlap(gap, start, supported):
    lines = [
        LinePrimitive(0, 0, 10, 0, "steel_beam"),
        LinePrimitive(start, gap, start + 10, gap, "steel_beam"),
    ]
    evidence = {"steel_beam": {"p_present": 0.8, "q_expected_f1": 0.6}}
    kept, diagnostics = gate_semantic_classes(lines, [], [], evidence)
    assert diagnostics["steel_beam"]["instance_count"] == 2
    assert diagnostics["steel_beam"]["reason"] == (
        "keep" if supported else "insufficient_independent_support"
    )
    assert kept == (["steel_beam"] if supported else [])


@pytest.mark.parametrize("beams, doors, structural, strong, suppress", [
    (39, 0, False, False, False),
    (40, 0, False, True, True),
    (40, 1, False, False, False),
    (40, 0, True, True, False),
])
def test_framing_decision_distinguishes_strong_frame_from_suppression(
    beams, doors, structural, strong, suppress,
):
    decision = semantics.FramingDecision.evaluate(
        beam_count=beams, verified_door_count=doors, profile_arch_evidence=0.0,
        structural_mode=structural, labels=["steel_beam", "grid"], texts=[],
    )
    assert decision.strong_framing is strong
    assert not decision.has_arch_context
    assert decision.suppress_glass is suppress


@pytest.mark.parametrize("profile_score, labels, caption", [
    (0.001, [], ""),
    (0.0, ["opening"], ""),
    (0.0, [], "幕墙详图"),
    (0.0, [], "GLAZING detail"),
])
def test_each_architectural_signal_independently_vetoes_suppression(profile_score, labels, caption):
    decision = semantics.FramingDecision.evaluate(
        beam_count=50, verified_door_count=0, profile_arch_evidence=profile_score,
        structural_mode=False, labels=iter(labels), texts=[TextPrimitive(0, 0, caption, 12)],
    )
    assert decision.strong_framing
    assert decision.has_arch_context
    assert not decision.suppress_glass


def _clean(lines, *, circles=(), texts=(), full_sheet=True, specs=0, **options):
    options.setdefault("context", DrawingContext("b04", 3000, 2000, discipline="mixed"))
    options.setdefault("analysis_mode", "hybrid")
    options.setdefault("verified_door_count", 0)
    options.setdefault("artifacts", None)
    options.setdefault("column_nodes", ())
    semantics._clear_low_support_full_sheet_noise(
        lines, [], list(circles), texts,
        profile=SimpleNamespace(is_full_sheet=full_sheet, rebar_spec_count=specs),
        **options,
    )


@pytest.mark.parametrize("name, first_safe_count", [
    ("parking_space", 8), ("rebar", 9), ("steel_beam", 5), ("steel_column", 5),
])
def test_full_sheet_cleanup_of_scattered_strokes_stops_at_count_threshold(name, first_safe_count):
    for count in (first_safe_count - 1, first_safe_count):
        lines = [
            LinePrimitive(50 * index, 50 * index, 50 * index + 10, 50 * index, name)
            for index in range(count)
        ]
        _clean(lines)
        expected = name if count == first_safe_count else None
        assert [line.semantic for line in lines] == [expected] * count


def test_crop_and_calibrated_sheet_skip_heuristic_cleanup():
    crop = LinePrimitive(0, 0, 10, 0, "steel_beam")
    _clean([crop], full_sheet=False)
    assert crop.semantic == "steel_beam"
    context = semantics.CalibratedDrawingContext(
        "b04", 3000, 2000, discipline="mixed", class_evidence={"steel_beam": (0.1, 0.1)},
    )
    beam = LinePrimitive(0, 0, 10, 0, "steel_beam")
    unscored = LinePrimitive(0, 30, 10, 30, "rebar")
    _clean([beam, unscored], context=context)
    assert beam.semantic == "steel_beam"
    semantics._apply_calibrated_gate([beam, unscored], [], [], context.class_evidence)
    assert beam.semantic is None
    assert unscored.semantic == "rebar"


def test_explicit_restriction_protects_only_the_requested_class():
    context = DrawingContext("b04", 3000, 2000, discipline="mixed", allowed_semantics=("rebar",))
    lines = [LinePrimitive(0, 0, 10, 0, "rebar"), LinePrimitive(0, 30, 10, 30, "steel_beam")]
    _clean(lines, context=context)
    assert [line.semantic for line in lines] == ["rebar", None]


def test_recovered_geometry_protects_a_column_but_not_an_unsupported_beam():
    column = LinePrimitive(0, 0, 10, 0, "steel_column")
    beam = LinePrimitive(0, 30, 10, 30, "steel_beam")
    _clean([column, beam], preserved_primitives={id(column), id(beam)})
    assert column.semantic == "steel_column"
    assert beam.semantic is None


@pytest.mark.parametrize("separation, expected", [(0, None), (50, "steel_column")])
def test_two_steel_rings_must_be_distinct_closed_components(separation, expected):
    columns = [CirclePrimitive(center, 100, 8, "steel_column") for center in (100, 100 + separation)]
    _clean([], circles=columns)
    assert [column.semantic for column in columns] == [expected, expected]


@pytest.mark.parametrize("pitch, expected", [(9, None), (10, "parking_space")])
def test_sparse_parking_row_needs_twenty_pixel_span(pitch, expected):
    lines = [LinePrimitive(index * pitch, 0, index * pitch, 50, "parking_space") for index in range(3)]
    _clean(lines)
    assert [line.semantic for line in lines] == [expected] * 3


@pytest.mark.parametrize("specs, anchor_offset, expected", [
    (1, -140, "rebar"), (1, -141, None), (0, -140, None), (1, 141, "rebar"),
])
def test_rebar_needs_profile_and_nearby_text_anchor_or_center(specs, anchor_offset, expected):
    line = LinePrimitive(0, 200, 100, 200, "rebar")
    _clean([line], texts=[TextPrimitive(50, 200 + anchor_offset, "Φ16", 12)], specs=specs)
    assert line.semantic == expected


@pytest.mark.parametrize("mode, doors, expected", [
    ("architectural", 4, "concrete_column"),
    ("architectural", 5, None),
    ("hybrid", 5, "concrete_column"),
    ("structural", 5, "concrete_column"),
])
def test_lone_hollow_column_cannot_use_its_own_node_as_support(mode, doors, expected):
    column = CirclePrimitive(100, 100, 10, "concrete_column")
    _clean([], circles=[column], analysis_mode=mode, verified_door_count=doors,
           column_nodes=[(100, 100, 10)])
    assert column.semantic == expected
