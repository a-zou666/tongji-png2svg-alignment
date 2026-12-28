"""Regression coverage for FloorCAD routing and primitive model isolation."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from png2svg import neural_semantics as neural
from png2svg import primitive_ml as ml
from png2svg import semantics
from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    LinePrimitive,
    PreprocessArtifacts,
)
from png2svg.discipline_router import DrawingProfile


@pytest.fixture
def ink(monkeypatch):
    monkeypatch.delenv("PNG2SVG_FORCE_NEURAL", raising=False)
    rgb = np.full((400, 400, 3), 255, dtype=np.uint8)
    rgb[80, 30:370] = 0
    return rgb


@pytest.fixture
def session(monkeypatch):
    # "parking" is the shifted source label for stairs. Inject an independent
    # candidate for parking_space so the block is exercised after mapping.
    monkeypatch.setitem(neural.FLOORCAD_SEG_TO_TIANCHI, "bay", "parking_space")
    names = ["double_door", "sliding_door", "parking", "window", "bath", "stair", "bay", "wardrobe"]
    n = len(names)
    pred = np.zeros((1, 4 + n + 32, n), dtype=np.float32)
    for i in range(n):
        pred[0, :4, i] = (40 + 75 * i, 128, 45, 45)
        pred[0, 4 + i, i] = 0.95
    model = Mock()
    model.run.return_value = [pred, np.zeros((1, 32, 160, 160), dtype=np.float32)]
    info = {"names": dict(enumerate(names)), "num_classes": n, "inputs": [{"name": "images"}]}
    monkeypatch.setattr(neural, "_get_session", Mock(return_value=(model, info)))
    return model


def test_thin_mono_skips_session_unless_forced(monkeypatch, ink, session):
    result = neural.predict_floorcad_seg(ink, domain_type="thin_mono_cad")
    assert result == neural.NeuralPredictions([], None)
    neural._get_session.assert_not_called()
    session.run.assert_not_called()

    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    forced = neural.predict_floorcad_seg(ink, domain_type="thin_mono_cad")
    assert forced is not None and forced.detections
    session.run.assert_called_once()


def test_colorful_cad_decodes_tiers_and_blocks_parking_even_when_allowed(ink, session):
    direct = {"single_leaf_door", "other_door"}
    soft = {"stairs", "double_leaf_door", "sink", "glass"}
    assert direct <= neural.NEURAL_DIRECT_CLASSES
    assert soft <= neural.NEURAL_SOFT_CLASSES
    assert neural.NEURAL_DIRECT_CLASSES.isdisjoint(neural.NEURAL_SOFT_CLASSES)
    assert neural.NEURAL_BLOCKED_CLASSES == {"parking_space"}
    assert "parking_space" not in neural.NEURAL_SOFT_CLASSES | neural.NEURAL_DIRECT_CLASSES
    result = neural.predict_floorcad_seg(
        ink, domain_type="colorful_or_thick_cad", allowed_semantics=direct | soft | {"parking_space"}
    )
    assert result is not None
    assert {(d.raw_label, d.tianchi_class, d.tier) for d in result.detections if not d.is_negative} == {
        ("double_door", "single_leaf_door", "direct"),
        ("window", "other_door", "direct"),
        ("sliding_door", "double_leaf_door", "soft"),
        ("parking", "stairs", "soft"),
        ("bath", "sink", "soft"),
        ("stair", "glass", "soft"),
    }


def test_allowed_classes_filter_preserves_negative_suppression_boxes(ink, session):
    result = neural.predict_floorcad_seg(
        ink, domain_type="colorful_or_thick_cad", allowed_semantics={"stairs"}
    )
    assert result is not None
    assert {(d.raw_label, d.tianchi_class, d.is_negative) for d in result.detections} == {
        ("parking", "stairs", False),
        ("wardrobe", None, True),
    }


def test_neural_runtime_failure_is_distinct_from_domain_skip(ink, session, caplog):
    session.run.side_effect = RuntimeError("synthetic inference failure")
    assert neural.predict_floorcad_seg(ink, domain_type="colorful_or_thick_cad") is None
    session.run.assert_called_once()
    assert "FloorCAD ONNX inference failed" in caplog.text


@pytest.mark.parametrize("structural_mode, mode, blocked", [
    (True, "structural", True),
    (True, "architectural", True),
    (False, "structural", True),
    (False, "architectural", False),
])
def test_structural_gate_precedes_force_and_filters_ml_output(
    monkeypatch, ink, structural_mode, mode, blocked
):
    # Use mixed discipline so the context alone cannot remove architectural classes.
    ctx = DrawingContext("synthetic", 400, 400, discipline="mixed")
    profile = DrawingProfile(
        domain_type="colorful_or_thick_cad", arch_evidence=0.0, struct_evidence=0.0,
        beam_label_count=0, foundation_label_count=0, rebar_spec_count=0,
        has_room_enclosure=False, is_full_sheet=False, structural_mode=structural_mode, mode=mode,
    )
    monkeypatch.setattr(semantics, "profile_drawing", lambda *args, **kwargs: profile)
    monkeypatch.setenv("PNG2SVG_FORCE_NEURAL", "1")
    loader = Mock(return_value=None)
    monkeypatch.setattr(neural, "_get_session", loader)
    assert semantics._STRUCTURAL_DENY_CLASSES == ARCHITECTURAL_ONLY_CLASSES
    denied = {"glass", "single_leaf_door", "sink", "parking_space"}
    assert denied <= semantics._STRUCTURAL_DENY_CLASSES

    def inject_labels(lines, arcs, circles, *args, eligible_classes, oof_exclude_id, **kwargs):
        assert oof_exclude_id == "held-out"
        assert "wall" in eligible_classes
        if blocked:
            assert eligible_classes.isdisjoint(semantics._STRUCTURAL_DENY_CLASSES)
        else:
            assert denied <= eligible_classes
        # Simulate a misbehaving refiner to exercise the final output filter.
        lines[0].semantic, lines[1].semantic = "wall", "glass"
        arcs[0].semantic, circles[0].semantic = "single_leaf_door", "sink"
        return {}

    monkeypatch.setattr(semantics, "refine_unassigned_primitives", inject_labels)
    # Enough geometry and nonblank pixels to reach session setup in the control case.
    lines = [LinePrimitive(x, y, x + 32, y) for x in range(30, 350, 80) for y in range(40, 280, 60)]
    ink[78:82, 30:370] = (255, 0, 0)
    mask = ink[:, :, 1] == 0
    artifacts = PreprocessArtifacts(400, 400, ink, ink[:, :, 1], mask, mask, np.zeros_like(mask), [])
    out, arcs, circles = semantics.classify_semantics(
        lines, [ArcPrimitive(260, 300, 10, 10, 0, 1, 250, 310)], [CirclePrimitive(320, 340, 8)],
        [], ctx, artifacts, oof_exclude_id="held-out",
    )
    assert loader.call_count == (0 if blocked else 1)
    assert out[0].semantic == "wall"
    labels = (out[1].semantic, arcs[0].semantic, circles[0].semantic)
    assert labels == ((None, None, None) if blocked else ("glass", "single_leaf_door", "sink"))


class _MemoryModel(BytesIO):
    """Let the real np.load read an optional model without any disk writes."""

    def exists(self):
        return True


@pytest.fixture
def drawing():
    lines = [
        LinePrimitive(10, 10, 90, 10, "wall", confidence=0.41),
        LinePrimitive(10, 20, 90, 20, confidence=0.42),
        LinePrimitive(10, 30, 90, 30, confidence=0.43),
    ]
    arcs = [ArcPrimitive(x, 50, 10, 10, 0, 1, x - 10, 60, confidence=0.44) for x in (30, 70)]
    circles = [CirclePrimitive(x, 90, 6, confidence=0.45) for x in (20, 80)]
    return lines, arcs, circles, [], None


def _state(drawing):
    return [(p.semantic, p.confidence) for group in drawing[:3] for p in group]


@pytest.fixture
def install_forest(monkeypatch, drawing):
    _, info = ml.extract_primitive_features(*drawing)
    features = info["feature_names"]
    # Split lines from curves. Reverse class order in the held-out fold so
    # accidentally using the full vocabulary or the full model is observable.
    arrays = {"feature_names": features}
    for prefix, classes in [("full", ["wall", "sink"]), ("fold_held-out", ["sink", "wall"])]:
        training = ["train-a", "train-b", "train-c"]
        if prefix == "full":
            training.append("held-out")
        tree = {
            "feature": [features.index("line"), -1, -1],
            "threshold": [0.5, 0.0, 0.0],
            "left": [1, -1, -1],
            "right": [2, -1, -1],
            "value": [[0.0, 0.0], [0.2, 0.8], [0.9, 0.1]],
            "roots": [0],
            "classes": classes,
            "supported_classes": classes,
            "min_prob_per_class": [0.0, 0.0],
            "training_ids": training,
            "class_drawing_counts": [3, 3],
        }
        arrays.update({f"{prefix}_{key}": value for key, value in tree.items()})

    def install(**overrides):
        model = _MemoryModel()
        np.savez(model, **{**arrays, **overrides})
        model.seek(0)
        monkeypatch.setattr(ml, "DEFAULT_MODEL", model)

    return install


def test_protected_indices_span_lines_arcs_and_circles(drawing, install_forest):
    install_forest()
    counts = ml.refine_unassigned_primitives(
        *drawing, only_existing_classes=False, protected_indices={1, 4, 5}
    )
    assert counts == {"wall": 1, "sink": 2}
    assert _state(drawing) == [
        ("wall", 0.41), (None, 0.42), ("wall", 0.9),
        ("sink", 0.8), (None, 0.44), (None, 0.45), ("sink", 0.8),
    ]


@pytest.mark.parametrize("eligible, existing_only, expected", [
    (set(), False, {}),
    ({"wall"}, False, {"wall": 2}),
    ({"sink"}, False, {"sink": 4}),
    ({"sink"}, True, {}),
    ({"wall", "sink"}, True, {"wall": 2}),
])
def test_eligibility_intersection_never_promotes_runner_up(
    drawing, install_forest, eligible, existing_only, expected
):
    install_forest()
    before = _state(drawing)
    # Both runner-up scores exceed this threshold. An ineligible winner
    # still has to leave the primitive completely untouched.
    counts = ml.refine_unassigned_primitives(
        *drawing, eligible_classes=eligible, only_existing_classes=existing_only, prob_threshold=0.05
    )
    assert counts == expected
    after = _state(drawing)
    assert after[0] == before[0]
    assert after[1:3] == ([("wall", 0.9)] * 2 if "wall" in expected else before[1:3])
    assert after[3:] == ([("sink", 0.8)] * 4 if "sink" in expected else before[3:])


@pytest.mark.parametrize("exclude_id, line_result", [
    (None, ("wall", 0.9)),
    ("held-out", ("sink", 0.85)),
])
def test_oof_uses_selected_fold_vocabulary_and_probability_floors(
    drawing, install_forest, exclude_id, line_result
):
    install_forest(**{
        "fold_held-out_value": [[0.0, 0.0], [0.2, 0.8], [0.85, 0.15]],
        "fold_held-out_min_prob_per_class": [0.0, 0.81],
    })
    counts = ml.refine_unassigned_primitives(
        *drawing, oof_exclude_id=exclude_id, only_existing_classes=False
    )
    state = _state(drawing)
    assert state[:3] == [("wall", 0.41), line_result, line_result]
    if exclude_id is None:
        assert counts == {"wall": 2, "sink": 4}
        assert state[3:] == [("sink", 0.8)] * 4
    else:
        assert counts == {"sink": 2}
        assert state[3:] == [(None, 0.44)] * 2 + [(None, 0.45)] * 2


@pytest.mark.parametrize("exclude_id, overrides, error, message", [
    ("absent", {}, KeyError, "Missing primitive model fold_absent"),
    ("held-out", {"fold_held-out_training_ids": ["train-a", "train-b", "held-out"]},
     ValueError, "Excluded drawing appears in training IDs"),
    ("held-out", {"fold_held-out_threshold": [np.nan, 0.0, 0.0]},
     ValueError, "Invalid primitive model probabilities or thresholds"),
    ("held-out", {"feature_names": ["stale_feature"]},
     ValueError, "Incompatible primitive model features"),
])
def test_invalid_fold_fails_before_mutation_without_full_fallback(
    drawing, install_forest, exclude_id, overrides, error, message
):
    install_forest(**overrides)
    before = _state(drawing)
    with pytest.raises(error, match=message):
        ml.refine_unassigned_primitives(*drawing, oof_exclude_id=exclude_id, only_existing_classes=False)
    assert _state(drawing) == before


def test_nonfinite_last_prediction_prevents_partial_assignment(monkeypatch, drawing, install_forest):
    install_forest()
    predict = ml._Forest.predict_proba

    def corrupt_last_row(forest, features):
        probabilities = predict(forest, features)
        probabilities[-1, 0] = np.nan
        return probabilities

    monkeypatch.setattr(ml._Forest, "predict_proba", corrupt_last_row)
    before = _state(drawing)
    with pytest.raises(ValueError, match="Non-finite primitive model probabilities"):
        ml.refine_unassigned_primitives(*drawing, only_existing_classes=False)
    assert _state(drawing) == before


def test_missing_model_skips_feature_extraction_and_preserves_labels(monkeypatch, drawing):
    extract = Mock(side_effect=AssertionError("Missing model must skip feature extraction"))
    monkeypatch.setattr(ml, "extract_primitive_features", extract)
    before = _state(drawing)
    counts = ml.refine_unassigned_primitives(
        *drawing, model_path=Path(__file__).with_suffix(".missing.npz"), oof_exclude_id="held-out"
    )
    assert counts == {}
    assert _state(drawing) == before
    extract.assert_not_called()
