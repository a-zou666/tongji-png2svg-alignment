from __future__ import annotations

import inspect

import numpy as np

import png2svg.neural_semantics as neural


def test_default_confidence_threshold_matches_contract() -> None:
    assert inspect.signature(neural.predict_floorcad_seg).parameters["conf_thresh"].default == 0.35


def _fake_info(names: dict[int, str]) -> dict[str, object]:
    return {
        "names": names,
        "num_classes": len(names),
        "inputs": [{"name": "images"}],
        "imgsz": 640,
    }


def _prediction(rows: list[tuple[float, float, float, float, int, float]], nc: int) -> np.ndarray:
    result = np.zeros((4 + nc + 32, len(rows)), dtype=np.float32)
    for index, (cx, cy, bw, bh, class_id, confidence) in enumerate(rows):
        result[:4, index] = (cx, cy, bw, bh)
        result[4 + class_id, index] = confidence
    return result


class _FakeSession:
    def __init__(self, predictions: list[np.ndarray]) -> None:
        self.predictions = predictions
        self.calls = 0

    def run(self, _outputs: object, _inputs: object) -> list[np.ndarray]:
        prediction = self.predictions[min(self.calls, len(self.predictions) - 1)]
        self.calls += 1
        return [prediction[None, ...], np.zeros((1, 32, 160, 160), dtype=np.float32)]


def test_sliding_window_coordinates_are_restored_to_full_image(monkeypatch) -> None:
    # Only the first tile contains ink, so the returned local box should have
    # no offset and the other blank tiles should never invoke the session.
    rgb = np.full((1100, 1100, 3), 255, dtype=np.uint8)
    rgb[10:30, 10:30] = 0
    session = _FakeSession([_prediction([(320, 320, 100, 100, 0, 0.9)], 1)])
    monkeypatch.setattr(neural, "_get_session", lambda _key: (session, _fake_info({0: "chair"})))

    result = neural.predict_floorcad_seg(rgb, domain_type="colorful_or_thick_cad")

    assert result is not None
    assert session.calls == 1
    assert len(result.detections) == 1
    detection = result.detections[0]
    assert 431.0 <= detection.x0 <= 433.0
    assert 591.0 <= detection.x1 <= 593.0


def test_pure_white_windows_are_skipped(monkeypatch) -> None:
    rgb = np.full((1300, 1300, 3), 255, dtype=np.uint8)
    rgb[10:20, 10:20] = 0
    session = _FakeSession([_prediction([(320, 320, 100, 100, 0, 0.9)], 1)])
    monkeypatch.setattr(neural, "_get_session", lambda _key: (session, _fake_info({0: "chair"})))

    result = neural.predict_floorcad_seg(rgb, domain_type="colorful_or_thick_cad")

    assert result is not None
    assert session.calls == 1


def test_cross_window_class_aware_nms_removes_duplicate(monkeypatch) -> None:
    # Four overlapping tiles all see the same chair.  Their local boxes are
    # chosen so that they map to one identical full-image box.
    rgb = np.zeros((1100, 1300, 3), dtype=np.uint8)
    starts = [(0, 0), (276, 0), (0, 76), (276, 76)]
    rows = []
    for x_offset, y_offset in starts:
        rows.append(
            _prediction(
                [((500 - x_offset + 60) * 0.625, (500 - y_offset + 60) * 0.625, 75, 75, 0, 0.9)],
                1,
            )
        )
    session = _FakeSession(rows)
    monkeypatch.setattr(neural, "_get_session", lambda _key: (session, _fake_info({0: "chair"})))

    result = neural.predict_floorcad_seg(rgb, domain_type="colorful_or_thick_cad")

    assert result is not None
    assert session.calls == 4
    assert len(result.detections) == 1


def test_thin_mono_is_hard_blocked_before_session(monkeypatch) -> None:
    monkeypatch.setattr(neural, "_get_session", lambda _key: (_ for _ in ()).throw(AssertionError()))
    rgb = np.zeros((1200, 1200, 3), dtype=np.uint8)
    assert neural.predict_floorcad_seg(rgb, domain_type="thin_mono_cad") == neural.NeuralPredictions([], None)


def test_tiers_and_blocked_classes(monkeypatch) -> None:
    # The audited raw "parking" label maps to stairs. Exercise the parking
    # block separately with a synthetic label that maps to parking_space.
    monkeypatch.setitem(neural.FLOORCAD_SEG_TO_TIANCHI, "test_parking", "parking_space")
    names = {0: "double_door", 1: "sliding_door", 2: "parking", 3: "test_parking"}
    predictions = _prediction(
        [
            (120, 120, 80, 80, 0, 0.9),
            (300, 120, 80, 80, 1, 0.8),
            (480, 120, 80, 80, 2, 0.99),
            (480, 300, 80, 80, 3, 0.99),
        ],
        len(names),
    )
    session = _FakeSession([predictions])
    monkeypatch.setattr(neural, "_get_session", lambda _key: (session, _fake_info(names)))
    result = neural.predict_floorcad_seg(
        np.zeros((640, 640, 3), dtype=np.uint8), domain_type="colorful_or_thick_cad"
    )

    assert result is not None
    by_class = {d.tianchi_class: d for d in result.detections}
    assert by_class["single_leaf_door"].tier == "direct"
    assert by_class["double_leaf_door"].tier == "soft"
    assert by_class["stairs"].tier == "soft"
    assert "parking_space" not in by_class
    assert neural.NEURAL_DIRECT_CLASSES >= {"single_leaf_door", "chair", "table", "other_door"}
    assert neural.NEURAL_SOFT_CLASSES >= {"wall", "bed", "sofa", "stairs"}
    assert neural.NEURAL_BLOCKED_CLASSES == {"parking_space"}
