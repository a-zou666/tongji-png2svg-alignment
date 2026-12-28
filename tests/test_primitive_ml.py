"""Runtime contract tests. No training dependencies or official data required."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.primitive_ml import (
    extract_primitive_features,
    refine_unassigned_primitives,
)
from scripts.train_primitive_oof import _calibrate_min_probabilities


def _drawing(angle=0., scale=1., offset=(0., 0.), explicit_frame=True):
    c, s = np.cos(angle), np.sin(angle)

    def point(x, y):
        return (offset[0] + scale * (c * x - s * y), offset[1] + scale * (s * x + c * y))

    lines = [
        LinePrimitive(*point(0, 0), *point(40, 0), "wall", ink_width=2 * scale),
        LinePrimitive(*point(0, 6), *point(40, 6), ink_width=2 * scale),
        LinePrimitive(*point(40, 0), *point(40, 6), ink_width=scale),
        LinePrimitive(*point(42, 0), *point(78, 0), "grid", is_dashed=True, ink_width=scale),
        LinePrimitive(*point(0, 0), *point(12, -8), ink_width=scale),
    ]
    arcs = [ArcPrimitive(*point(0, 0), 20 * scale, 20 * scale, 0, 1, *point(20, 20),
                         semantic="single_leaf_door", ink_width=scale)]
    circles = [CirclePrimitive(*point(78, 0), 5 * scale, "grid", ink_width=scale)]
    texts = [TextPrimitive(*point(x, y), label, 4 * scale) for x, y, label in
             [(78, 0, "A"), (8, 4, "KL3"), (48, 3, "Φ12"), (10, 17, "JC2")]]
    frame = SimpleNamespace(primary=SimpleNamespace(unit_u=(c, s), unit_v=(-s, c)),
                            scale=SimpleNamespace(px_per_m=40 * scale))
    return lines, arcs, circles, texts, frame if explicit_frame else None


@pytest.mark.parametrize("frame", [True, False])
def test_features_rigid_motion_and_uniform_scale(frame):
    expected, info = extract_primitive_features(*_drawing(explicit_frame=frame))
    assert expected.shape == (7, len(info["feature_names"]))
    assert expected.shape[1] >= 80 and np.isfinite(expected).all()
    assert expected.dtype == np.float32
    np.testing.assert_array_equal(expected[:, :3], np.eye(3)[[0, 0, 0, 0, 0, 1, 2]])
    for angle, scale in [(0., 1.), (np.pi / 2, 1.), (.789, 3.6), (-1.72, .35)]:
        args = _drawing(angle, scale, (9876., -4356.), frame)
        matrix, other = extract_primitive_features(*args)
        assert info == other and np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, expected, atol=2e-6, rtol=2e-6)


def test_contacts_partners_rule_overrides_and_frame_scale():
    args = _drawing()
    x, meta = extract_primitive_features(*args)
    col = meta["feature_names"].index
    assert x[0, col("parallel_overlap")] == pytest.approx(1.)
    assert x[0, col("end_degree_max")] > 0
    assert x[1, col("near_wall")] > 0 and x[0, col("near_wall")] == 0
    assert x[0, col("ink_width_ratio")] == pytest.approx(2.)
    assert x[0, col("relative_length")] == pytest.approx(np.log1p(40.))
    assert x[0, col("axis_alignment")] == pytest.approx(1.)
    assert x[0, col("distance_door_arc")] < x[3, col("distance_door_arc")]
    assert x[0, col("distance_axis_bubble")] > x[3, col("distance_axis_bubble")]
    args[-1].scale.px_per_m = 80
    changed, _ = extract_primitive_features(*args, rule_line_labels={0: "glass"},
                                             rule_arc_labels=[None], rule_circle_labels=[None])
    assert changed[1, col("near_glass")] > 0 and changed[1, col("near_wall")] == 0
    assert changed[0, col("relative_length")] == pytest.approx(np.log1p(20.))
    assert args[0][0].semantic == "wall"
    with pytest.raises(ValueError, match="count"):
        extract_primitive_features(*args, rule_line_labels=[])


def test_empty_degenerate_and_reversed_primitives():
    empty, meta = extract_primitive_features([], [], [], [], None)
    assert empty.shape == (0, len(meta["feature_names"]))
    x, _ = extract_primitive_features([LinePrimitive(0, 0, 0, 0)],
                                     [ArcPrimitive(0, 0, 0, 0, 0, 1, 0, 0)],
                                     [CirclePrimitive(0, 0, 0)], [], None)
    assert np.isfinite(x).all()
    args = _drawing(explicit_frame=False)
    normal, _ = extract_primitive_features(*args)
    for line in args[0]:
        line.x1, line.y1, line.x2, line.y2 = line.x2, line.y2, line.x1, line.y1
    args[0].reverse()
    changed, _ = extract_primitive_features(*args)
    np.testing.assert_allclose(changed[:5][::-1], normal[:5], atol=1e-6)
    np.testing.assert_allclose(changed[5:], normal[5:], atol=1e-6)


def _bundle(tmp_path, **overrides):
    """Two trees split on is-line. Only the fold swaps the two winners."""
    _, meta = extract_primitive_features([], [], [], [], None)
    arrays = {"feature_names": np.asarray(meta["feature_names"])}
    for prefix in ("full", "fold_001"):
        values = np.array([[0, 0, 0], [.1, .9, 0], [1, 0, 0],
                           [0, 0, 0], [.3, .7, 0], [.8, .2, 0]], dtype=np.float32)
        if prefix == "fold_001":
            values = values[:, [1, 0, 2]]
        forest = {
            "roots": [0, 3],
            "feature": [0, -2, -2, 0, -2, -2],
            "threshold": [.5, -2, -2, .5, -2, -2],
            "left": [1, -1, -1, 4, -1, -1],
            "right": [2, -1, -1, 5, -1, -1],
            "value": values,
            "classes": ["wall", "grid", "glass"],
            "supported_classes": ["wall", "grid"],
            "min_prob_per_class": [.5, .5, .5],
            "training_ids": ["002", "003", "004"] if prefix == "fold_001" else ["001", "002", "003", "004"],
            "class_drawing_counts": [3, 3, 2],
        }
        arrays.update({f"{prefix}_{key}": value for key, value in forest.items()})
    path = tmp_path / "forest.npz"
    np.savez_compressed(path, **{**arrays, **overrides})
    return path


def _unassigned():
    return ([LinePrimitive(0, 0, 20, 0), LinePrimitive(0, 5, 20, 5, "wall", confidence=.41)],
            [ArcPrimitive(5, 0, 5, 5, 0, 1, 10, 5)],
            [CirclePrimitive(10, 5, 4), CirclePrimitive(10, 0, 2, "grid")], [],
            SimpleNamespace(problem_id="001"))


@pytest.mark.parametrize(("exclude", "line_label", "curve_label"),
                         [(None, "wall", "grid"), ("001", "grid", "wall")])
def test_explicit_fold_and_averaged_probabilities(tmp_path, exclude, line_label, curve_label):
    args = _unassigned()
    counts = refine_unassigned_primitives(*args, model_path=_bundle(tmp_path), oof_exclude_id=exclude)
    lines, arcs, circles = args[:3]
    assert counts == {line_label: 1, curve_label: 2}
    assert lines[0].semantic == line_label and lines[0].confidence == pytest.approx(.9)
    assert arcs[0].semantic == circles[0].semantic == curve_label
    assert arcs[0].confidence == pytest.approx(.8)
    assert lines[1].semantic == "wall" and lines[1].confidence == .41
    assert circles[1].semantic == "grid"


def test_no_unknown_fold_fallback_or_contaminated_partition(tmp_path):
    args = _unassigned()
    with pytest.raises(KeyError, match="fold_999"):
        refine_unassigned_primitives(*args, model_path=_bundle(tmp_path), oof_exclude_id="999")
    with pytest.raises(ValueError, match="Excluded"):
        refine_unassigned_primitives(*args, oof_exclude_id="001",
                                     model_path=_bundle(tmp_path, fold_001_training_ids=["001", "002", "003"]))
    assert args[0][0].semantic is None


def test_eligibility_and_both_thresholds(tmp_path):
    path = _bundle(tmp_path)
    args = _unassigned()
    args[2].pop()  # grid absent from initial rule labels
    assert refine_unassigned_primitives(*args, model_path=path) == {"wall": 1}
    assert args[1][0].semantic is None and args[2][0].semantic is None
    assert refine_unassigned_primitives(*args, model_path=path, only_existing_classes=False) == {"grid": 2}
    path = _bundle(tmp_path, full_supported_classes=["grid"], full_class_drawing_counts=[2, 3, 2])
    assert refine_unassigned_primitives(*_unassigned(), model_path=path) == {"grid": 2}
    path = _bundle(tmp_path, full_min_prob_per_class=[.95, .5, .5])
    assert refine_unassigned_primitives(*_unassigned(), model_path=path, prob_threshold=.85) == {}
    with pytest.raises(ValueError, match="support"):
        refine_unassigned_primitives(*_unassigned(), model_path=_bundle(tmp_path, full_supported_classes=["glass"]))


def test_missing_bundle_is_optional(tmp_path):
    args = _unassigned()
    assert refine_unassigned_primitives(*args, model_path=tmp_path / "missing.npz", oof_exclude_id="001") == {}
    assert args[0][0].semantic is None and args[1][0].semantic is None


def test_inner_probability_floors_are_leak_free_and_applied_per_fold(tmp_path):
    classes = np.asarray(["wall", "grid", "glass"])
    inner_probabilities = np.asarray([
        [.90, .08, .02],  # wall winner, correct
        [.10, .76, .14],  # grid winner, correct
        [.20, .66, .14],  # grid winner, incorrect
        [.55, .35, .10],  # wall winner, correct
    ])
    inner_labels = np.asarray(["wall", "grid", "wall", "wall"])
    floors = _calibrate_min_probabilities(inner_probabilities, inner_labels, classes)
    assert np.isfinite(floors).all()
    assert floors[0] == pytest.approx(.5)
    assert .66 < floors[1] < .67
    assert floors[2] == pytest.approx(.5)

    # This high-confidence false winner belongs to the outer drawing. It must
    # not influence the floor calibrated from the nine inner training drawings.
    outer_probability = np.asarray([[.01, .98, .01]])
    outer_label = np.asarray(["wall"])
    leaked = _calibrate_min_probabilities(
        np.vstack([inner_probabilities, outer_probability]),
        np.concatenate([inner_labels, outer_label]),
        classes,
    )
    assert leaked[1] > floors[1]
    np.testing.assert_array_equal(
        floors,
        _calibrate_min_probabilities(inner_probabilities, inner_labels, classes),
    )

    path = _bundle(
        tmp_path,
        full_min_prob_per_class=[.95, .79, .5],
        fold_001_min_prob_per_class=[.5, .95, .5],
    )
    full_args = _unassigned()
    assert refine_unassigned_primitives(*full_args, model_path=path) == {"grid": 2}
    assert full_args[0][0].semantic is None
    fold_args = _unassigned()
    assert refine_unassigned_primitives(*fold_args, model_path=path,
                                        oof_exclude_id="001") == {"wall": 2}
    assert fold_args[0][0].semantic is None
    with pytest.raises(ValueError, match="probabilities"):
        refine_unassigned_primitives(
            *_unassigned(),
            model_path=_bundle(tmp_path, full_min_prob_per_class=[np.nan, .5, .5]),
        )
