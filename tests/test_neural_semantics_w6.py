from __future__ import annotations

import numpy as np

import png2svg.neural_semantics as neural


def test_decode_instance_prob_mask_shape_bounds_and_bbox_crop() -> None:
    protos = np.zeros((1, 160, 160), dtype=np.float32)
    probability = neural._decode_instance_prob_mask(
        np.zeros(1, dtype=np.float32),
        protos,
        (0.0, 0.0, 640.0, 640.0),
        40,
        30,
        16.0,
        0,
        80,
        imgsz=640,
        nw=640,
        nh=480,
        box_orig=(10.0, 8.0, 30.0, 22.0),
    )

    assert probability.shape == (30, 40)
    assert probability.dtype == np.float32
    assert float(probability.min()) >= 0.0
    assert float(probability.max()) <= 1.0
    assert np.all(probability[10:20, 12:28] == np.float32(0.5))
    assert np.all(probability[:5] == 0.0)
    assert np.all(probability[:, :7] == 0.0)


def test_decode_instance_prob_mask_unletterboxes_with_bilinear_alignment() -> None:
    # A landscape source gets vertical letterbox padding.  The prototype's
    # left/right split must remain a left/right split after unpadding.
    protos = np.full((1, 160, 160), -8.0, dtype=np.float32)
    protos[:, :, :80] = 8.0
    probability = neural._decode_instance_prob_mask(
        np.ones(1, dtype=np.float32),
        protos,
        (0.0, 0.0, 640.0, 640.0),
        80,
        40,
        8.0,
        0,
        160,
        imgsz=640,
        nw=640,
        nh=320,
        box_orig=(0.0, 0.0, 80.0, 40.0),
    )

    assert probability.shape == (40, 80)
    assert float(probability[:, :30].mean()) > 0.99
    assert float(probability[:, 50:].mean()) < 0.01
    assert np.all((probability >= 0.0) & (probability <= 1.0))


def test_mask_support_and_fill_ratio() -> None:
    probability = np.zeros((5, 5), dtype=np.float32)
    probability[1:3, 1:3] = 0.9
    probability[3, 3] = 0.6

    assert neural.mask_support(probability, [(1, 1), (0, 0), (4, 4)], radius=0) == 1
    assert neural.mask_support(probability, [(0, 0), (4, 0)], radius=1) == 1
    assert neural.mask_fill_ratio(probability, (1, 1, 4, 4)) == 5 / 9


def test_mask_helpers_guard_none() -> None:
    assert neural.mask_support(None, [(1, 1)]) == 0
    assert neural.mask_fill_ratio(None, (0, 0, 2, 2)) == 0.0


def test_predict_decodes_wall_and_opening_masks_and_honors_opening_switch(monkeypatch) -> None:
    class FakeSession:
        def run(self, _outputs, _inputs):
            return [predictions[None, ...], np.zeros((1, 32, 160, 160), dtype=np.float32)]

    # Two independent rows in the ONNX output.  Row 0 is wall and row 1 is the
    # audited double_door -> single_leaf_door mapping.
    predictions = np.zeros((38, 2), dtype=np.float32)
    predictions[0:4, 0] = (160.0, 160.0, 120.0, 120.0)
    predictions[0:4, 1] = (480.0, 480.0, 120.0, 120.0)
    predictions[4, 0] = 0.95
    predictions[5, 1] = 0.95
    info = {
        "names": {0: "wall", 1: "double_door"},
        "num_classes": 2,
        "inputs": [{"name": "images"}],
        "imgsz": 640,
    }
    monkeypatch.setattr(neural, "_get_session", lambda _key: (FakeSession(), info))
    rgb = np.zeros((640, 640, 3), dtype=np.uint8)

    result = neural.predict_floorcad_seg(rgb, domain_type="colorful_or_thick_cad")
    assert result is not None
    assert {d.tianchi_class for d in result.detections} == {"wall", "single_leaf_door"}
    assert all(d.mask is not None and d.mask.dtype == np.bool_ for d in result.detections)
    assert all(d.mask_probability is not None and d.mask_probability.dtype == np.float32 for d in result.detections)
    assert result.wall_mask is not None

    result_without_openings = neural.predict_floorcad_seg(
        rgb,
        domain_type="colorful_or_thick_cad",
        decode_opening_masks=False,
    )
    assert result_without_openings is not None
    wall = next(d for d in result_without_openings.detections if d.tianchi_class == "wall")
    opening = next(d for d in result_without_openings.detections if d.tianchi_class == "single_leaf_door")
    assert wall.mask_probability is not None
    assert opening.mask_probability is None


def test_thin_mono_cad_returns_before_neural_session(monkeypatch) -> None:
    monkeypatch.delenv("PNG2SVG_FORCE_NEURAL", raising=False)

    def fail_if_called(_key):
        raise AssertionError("thin_mono_cad must return before loading a neural session")

    monkeypatch.setattr(neural, "_get_session", fail_if_called)
    rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    assert neural.predict_floorcad_seg(rgb, domain_type="thin_mono_cad") == neural.NeuralPredictions([], None)

