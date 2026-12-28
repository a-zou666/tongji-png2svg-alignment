"""Leakage and scale invariance checks for the Round-2 primitive OOF model."""

from __future__ import annotations

import io
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from png2svg.contracts import CirclePrimitive, LinePrimitive
from png2svg.primitive_ml import extract_primitive_features, refine_unassigned_primitives
from scripts import train_primitive_oof as train


def _dataset():
    ids = np.asarray([f"H{i}" for i in range(10)])
    rows, groups, labels, pending = [], [], [], []
    for drawing, drawing_id in enumerate(ids):
        for row in range(8):
            rows.append([drawing, row, (drawing + row) % 3, row / 8, 1.])
            groups.append(drawing_id)
            labels.append("wall" if row % 2 else "grid")
            pending.append(True)
    return {
        "ids": ids,
        "groups": np.asarray(groups),
        "features": np.asarray(rows, dtype=np.float32),
        "labels": np.asarray(labels),
        "pending": np.asarray(pending),
        "feature_names": np.asarray([f"f{i}" for i in range(5)]),
    }


def _fit_bundle(monkeypatch, dataset=None):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(train, "FIT_PARAMS", {
        "n_estimators": 6, "max_depth": 8, "min_samples_leaf": 1,
        "random_state": 42, "n_jobs": 1,
    })
    raw = train._fit(_dataset() if dataset is None else dataset)
    return raw, np.load(io.BytesIO(raw), allow_pickle=False)


def test_candidates_disable_primitive_ml(monkeypatch, tmp_path):
    # Isolate the lazy imports so checking pipeline construction needs no SVG parser.
    for name in ("evaluator", "drawing_frame", "validator", "pipeline"):
        monkeypatch.setitem(sys.modules, f"png2svg.{name}", Mock())
    pipeline = sys.modules["png2svg.pipeline"].PNG2SVGPipeline
    pipeline.return_value.reconstruct_problem.side_effect = FileNotFoundError("mock drawing")
    with pytest.raises(FileNotFoundError, match="mock drawing"):
        train._candidates(tmp_path, pred_dir=None)
    pipeline.assert_called_once_with(enable_primitive_ml=False)


@pytest.mark.parametrize("name", [
    "official_prelim_test", "floorplancad_blind_10", "prelim_20", "preliminary_20",
])
def test_check_path_rejects_held_out_datasets(tmp_path, name):
    with pytest.raises(ValueError, match="Held-out"):
        train._check_path(tmp_path / name / "drawing" / "reference.svg")


def test_inner_validation_rows_never_enter_fit_mask():
    groups = np.asarray(["a", "a", "b", "b", "c", "c"])
    ids = np.asarray(["a", "b", "c"])
    for first, second, fit, valid_first, valid_second in train._inner_lodo_masks(groups, ids):
        assert not np.any(fit & valid_first)
        assert not np.any(fit & valid_second)
        assert not np.any(valid_first & valid_second)
        assert np.all(fit == ((groups != first) & (groups != second)))


def test_outer_h_never_enters_fold_h_oof_and_none_is_fold_excluded(monkeypatch):
    raw, bundle = _fit_bundle(monkeypatch)
    try:
        h = "H0"
        fold_groups = bundle[f"fold_{h}_calibration_group_ids"].astype(str)
        assert len(fold_groups) > 0
        assert h not in set(fold_groups)
        assert set(fold_groups) == set(_dataset()["ids"]) - {h}
        full_groups = bundle["full_calibration_group_ids"].astype(str)
        assert set(full_groups) == set(_dataset()["ids"])
        for drawing_id in _dataset()["ids"]:
            training_ids = set(bundle[f"fold_{drawing_id}_training_ids"].astype(str))
            assert str(drawing_id) not in training_ids
            assert len(training_ids) == 9
    finally:
        bundle.close()
    assert len(raw) < 15_000_000


def test_changing_only_h_labels_keeps_fold_h_arrays_byte_identical(monkeypatch):
    dataset = _dataset()
    changed = {key: value.copy() if isinstance(value, np.ndarray) else value
               for key, value in dataset.items()}
    changed["labels"][changed["groups"] == "H0"] = "glass"
    first_raw, first = _fit_bundle(monkeypatch, dataset)
    second_raw, second = _fit_bundle(monkeypatch, changed)
    try:
        keys = [key for key in first.files if key.startswith("fold_H0_")]
        assert keys
        for key in keys:
            assert first[key].tobytes() == second[key].tobytes(), key
    finally:
        first.close()
        second.close()
    assert first_raw != b"" and second_raw != b""


def test_drawing_normalized_features_are_stable_under_uniform_scaling():
    def drawing(factor):
        return (
            [LinePrimitive(0, 0, 80 * factor, 0, ink_width=2 * factor),
             LinePrimitive(0, 12 * factor, 80 * factor, 12 * factor, ink_width=2 * factor),
             LinePrimitive(80 * factor, 0, 80 * factor, 12 * factor, ink_width=factor)],
            [], [CirclePrimitive(100 * factor, 6 * factor, 4 * factor,
                                 ink_width=factor)], [], None,
        )

    base, info = extract_primitive_features(*drawing(1.))
    for factor in (.5, 2.):
        scaled, scaled_info = extract_primitive_features(*drawing(factor))
        assert info == scaled_info
        np.testing.assert_allclose(scaled, base, atol=3e-6, rtol=3e-6)


def test_only_existing_classes_blocks_absent_rule_promotions_and_budget(monkeypatch, tmp_path):
    raw, bundle = _fit_bundle(monkeypatch)
    try:
        assert len(raw) < 15_000_000
    finally:
        bundle.close()

    _, info = extract_primitive_features([], [], [], [], None)
    arrays = {"feature_names": np.asarray(info["feature_names"])}
    for prefix in ("full", "fold_001"):
        arrays.update({
            f"{prefix}_roots": np.asarray([0, 3]),
            f"{prefix}_feature": np.asarray([0, 0, 0, 0, 0, 0], dtype=np.int16),
            f"{prefix}_threshold": np.asarray([.5, -.5, -.5, .5, -.5, -.5], dtype=np.float32),
            f"{prefix}_left": np.asarray([1, -1, -1, 4, -1, -1], dtype=np.int32),
            f"{prefix}_right": np.asarray([2, -1, -1, 5, -1, -1], dtype=np.int32),
            f"{prefix}_value": np.asarray([[0, 0], [0, 1], [1, 0], [0, 0], [0, 1], [1, 0]], dtype=np.float32),
            f"{prefix}_classes": np.asarray(["wall", "grid"]),
            f"{prefix}_supported_classes": np.asarray(["wall", "grid"]),
            f"{prefix}_min_prob_per_class": np.asarray([.5, .5], dtype=np.float32),
            f"{prefix}_training_ids": np.asarray(["001", "002", "003"]),
            f"{prefix}_class_drawing_counts": np.asarray([3, 3], dtype=np.int32),
        })
    path = tmp_path / "protocol.npz"
    np.savez_compressed(path, **arrays)
    lines = [LinePrimitive(0, 0, 20, 0), LinePrimitive(0, 5, 20, 5, "wall")]
    circles = [CirclePrimitive(10, 5, 4)]
    counts = refine_unassigned_primitives(lines, [], circles, [], None, model_path=path)
    assert "grid" not in counts
    assert all(p.semantic in (None, "wall") for p in [*lines, *circles])
