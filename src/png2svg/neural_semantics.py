"""Offline ONNX Runtime CAD symbol detector & segmenter (zero PyTorch dependency).

Uses ``models/floorcad_yolov8n_seg.onnx`` (12.7 MB, ~50ms CPU inference via
``onnxruntime``) exported from ``mudasir13cs/floorcad-yolov8n-seg`` (trained on
3,715 drawings from ``Voxel51/FloorPlanCAD``).

IMPORTANT LABEL-AUDIT NOTE:
  Because ``mudasir13cs/floorcad-yolov8n-seg`` was trained on Voxel51's
  shifted FiftyOne export, its class names carry the exact deterministic
  permutation verified visually in ``deliverables/voxel51_label_verify_3x.png``.
  ``FLOORCAD_SEG_TO_TIANCHI`` maps them cleanly to true Tianchi 532537 classes.
  Set ``PNG2SVG_DISABLE_NEURAL=1`` to disable neural inference cleanly.
  Set ``PNG2SVG_FORCE_NEURAL=1`` to opt thin monochrome sheets into inference.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contracts import PreprocessArtifacts
from .discipline_router import infer_domain_type

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
META_PATH = MODELS_DIR / "model_metadata.json"

# Visually audited mapping from Voxel51/FloorCAD-Seg labels -> true Tianchi 532537 classes.
FLOORCAD_SEG_TO_TIANCHI: dict[str, str] = {
    "wall": "wall",
    "double_door": "single_leaf_door",
    "sliding_door": "double_leaf_door",
    "window": "other_door",
    "stair": "glass",
    "gas_stove": "glass",
    "washing_machine": "glass",
    "parking": "stairs",
    "escalator": "toilet",
    "bath": "sink",
    "bed": "bed",
    "sofa": "sofa",
    "table": "table",
    "chair": "chair",
}

# Non-target cabinet/furniture/appliance classes used to suppress false-positive
# wall/glass/stairs/sink assignments inside those footprints.
FLOORCAD_SEG_NEGATIVE_CLASSES: frozenset[str] = frozenset(
    {
        "bedside_cupboard",
        "tv_cabinet",
        "half_height_cabinet",
        "high_cabinet",
        "wardrobe",
        "refrigerator",
    }
)

# Reliability labels consumed by the orchestration layer.  Keep these as
# explicit sets so downstream code can make a deliberate choice about whether
# a neural box is allowed to assign a primitive or only provide supporting
# evidence.
NEURAL_DIRECT_CLASSES: frozenset[str] = frozenset(
    {"single_leaf_door", "chair", "table", "other_door"}
)
NEURAL_SOFT_CLASSES: frozenset[str] = frozenset(
    {"double_leaf_door", "glass", "sink", "toilet", "sofa", "bed", "wall", "stairs"}
)
NEURAL_BLOCKED_CLASSES: frozenset[str] = frozenset({"parking_space"})

NEURAL_WINDOW_SIZE = 1024
NEURAL_WINDOW_STRIDE = 768
NEURAL_NMS_IOU = 0.45

# Physical max normalized bbox span per class (rejects domain-shift giant bogus boxes).
_MAX_SPAN_RATIO: dict[str, float] = {
    "single_leaf_door": 0.28,
    "double_leaf_door": 0.30,
    "other_door": 0.30,
    "toilet": 0.22,
    "sink": 0.25,
    "chair": 0.20,
    "table": 0.42,
    "bed": 0.48,
    "sofa": 0.48,
    "glass": 0.55,
    "stairs": 0.65,
}

# Wall-embedded opening classes may claim short jamb/sill lines inside their box.
OPENING_CLASSES: frozenset[str] = frozenset(
    {"single_leaf_door", "double_leaf_door", "other_door", "glass"}
)


@dataclass(frozen=True)
class NeuralDetection:
    raw_label: str
    tianchi_class: str | None  # None for negative suppression boxes
    is_negative: bool
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float
    mask: np.ndarray | None = None  # Full (H, W) bool mask when available
    mask_probability: np.ndarray | None = None  # Full (H, W) float32 probability mask
    tier: str = "soft"


@dataclass(frozen=True)
class NeuralPredictions:
    detections: list[NeuralDetection]
    wall_mask: np.ndarray | None  # (H, W) bool union mask for 'wall'


_SESSION_CACHE: dict[str, Any] = {}
_META_CACHE: dict[str, Any] | None = None


def _load_metadata() -> dict[str, Any] | None:
    global _META_CACHE
    if _META_CACHE is not None:
        return _META_CACHE
    if not META_PATH.is_file():
        return None
    try:
        _META_CACHE = json.loads(META_PATH.read_text(encoding="utf-8"))
        return _META_CACHE
    except (OSError, UnicodeError, json.JSONDecodeError):
        logger.exception("Unable to read FloorCAD model metadata")
        return None


def _get_session(model_key: str) -> tuple[Any, dict[str, Any]] | None:
    if ort is None:
        return None
    if os.environ.get("PNG2SVG_DISABLE_NEURAL", "").strip() == "1":
        return None
    meta = _load_metadata()
    if not meta or model_key not in meta:
        return None
    info = meta[model_key]
    onnx_path = MODELS_DIR / info["onnx_file"]
    if not onnx_path.is_file():
        return None
    if model_key not in _SESSION_CACHE:
        try:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _SESSION_CACHE[model_key] = sess
        except Exception:
            logger.exception("Unable to initialize the FloorCAD ONNX session")
            return None
    return _SESSION_CACHE[model_key], info


def _prepare_dark_bg_rgb(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert white-background CAD RGB into dark-background RGB expected by FloorCAD-Seg."""
    # Check median brightness to detect white vs dark background.
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    med = float(np.median(gray))
    if med < 128.0:
        return rgb, 0

    # For white-background CAD drawings, detect if ink is primarily dark grayscale
    # vs colored strokes (FloorPlanCAD RGBA tiles rendered onto black bg keep colors).
    out = rgb.copy()
    is_white = (rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 235) & (rgb[:, :, 2] > 235)
    dark_ink = gray < 100.0
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    color_ink = (~is_white) & (chroma > 30)
    # Set pure white background to black; if almost all strokes are dark gray/black,
    # invert them gently to light gray/white so they stay visible against black bg.
    out[is_white] = 0
    if int(color_ink.sum()) < int(0.35 * max(1, int(dark_ink.sum()))):
        # Mostly monochrome black-on-white drawing -> invert dark ink cleanly.
        inv = 255 - rgb
        return inv, 0
    # Colored CAD drawing (like FloorPlanCAD) -> brighten near-black strokes slightly
    # so black walls don't vanish against the black background!
    black_stroke = (~is_white) & (gray < 40.0) & (chroma <= 25)
    out[black_stroke] = (180, 180, 180)
    return out, 0


def _letterbox(
    rgb: np.ndarray, size: int = 640, pad_val: int = 0
) -> tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    scale = min(size / float(h), size / float(w))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = Image.fromarray(rgb).resize((nw, nh), resample=Image.Resampling.BILINEAR)
    canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = np.asarray(resized, dtype=np.uint8)
    tensor = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    return tensor, scale, ox, oy


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-6)
        order = rest[iou < iou_thresh]
    return keep


def _decode_instance_prob_mask(
    coeff: np.ndarray,
    protos: np.ndarray,
    box_640: tuple[float, float, float, float],
    orig_w: int,
    orig_h: int,
    scale: float,
    ox: int,
    oy: int,
    imgsz: int = 640,
    nw: int | None = None,
    nh: int | None = None,
    box_orig: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Decode one YOLOv8-seg prototype mask into original-space probabilities.

    ``box_640`` is kept in the signature because it is the detector-space box
    produced by the ONNX head.  The final crop is intentionally applied using
    ``box_orig`` after letterbox unpadding so the returned values stay aligned
    with the source image.  The two-pixel allowance preserves thin boundary
    strokes that otherwise disappear from a rounded detector box.
    """
    if imgsz < 1 or orig_w < 1 or orig_h < 1:
        return np.zeros((max(0, orig_h), max(0, orig_w)), dtype=np.float32)

    proto = np.asarray(protos, dtype=np.float32)
    if proto.ndim == 4 and proto.shape[0] == 1:
        proto = proto[0]
    if proto.ndim != 3:
        raise ValueError(f"Expected prototype tensor with shape (C, H, W), got {proto.shape}")
    coeff_arr = np.asarray(coeff, dtype=np.float32).reshape(-1)
    if coeff_arr.size != proto.shape[0]:
        raise ValueError(
            f"Prototype coefficient count {coeff_arr.size} does not match {proto.shape[0]} channels"
        )

    logits = np.tensordot(coeff_arr, proto, axes=(0, 0))
    clipped = np.clip(logits, -20.0, 20.0)
    probs = (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32, copy=False)

    # Resize the prototype probabilities onto the model input canvas before
    # removing letterbox padding.  PIL's F mode performs true bilinear float
    # interpolation without quantizing probabilities to 8-bit values.
    full = np.asarray(
        Image.fromarray(probs, mode="F").resize((int(imgsz), int(imgsz)), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    if nw is None:
        nw = max(1, round(orig_w * scale))
    if nh is None:
        nh = max(1, round(orig_h * scale))
    crop_x0 = max(0, min(int(ox), int(imgsz)))
    crop_y0 = max(0, min(int(oy), int(imgsz)))
    crop_x1 = max(crop_x0 + 1, min(int(imgsz), crop_x0 + int(nw)))
    crop_y1 = max(crop_y0 + 1, min(int(imgsz), crop_y0 + int(nh)))
    cropped = full[crop_y0:crop_y1, crop_x0:crop_x1]
    if cropped.size == 0:
        result = np.zeros((orig_h, orig_w), dtype=np.float32)
    else:
        result = np.asarray(
            Image.fromarray(cropped, mode="F").resize(
                (int(orig_w), int(orig_h)), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    result = np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)

    if box_orig is None:
        bx0, by0, bx1, by1 = box_640
        box_orig = (
            (bx0 - float(ox)) / max(float(scale), 1e-8),
            (by0 - float(oy)) / max(float(scale), 1e-8),
            (bx1 - float(ox)) / max(float(scale), 1e-8),
            (by1 - float(oy)) / max(float(scale), 1e-8),
        )
    dx0, dy0, dx1, dy1 = box_orig
    # Use half-open array bounds with a small, deliberate two-pixel allowance.
    keep_x0 = max(0, int(np.floor(dx0)) - 2)
    keep_y0 = max(0, int(np.floor(dy0)) - 2)
    keep_x1 = min(orig_w, int(np.ceil(dx1)) + 2)
    keep_y1 = min(orig_h, int(np.ceil(dy1)) + 2)
    if keep_x1 <= keep_x0 or keep_y1 <= keep_y0:
        return np.zeros((orig_h, orig_w), dtype=np.float32)
    if keep_x0 > 0:
        result[:, :keep_x0] = 0.0
    if keep_x1 < orig_w:
        result[:, keep_x1:] = 0.0
    if keep_y0 > 0:
        result[:keep_y0, :] = 0.0
    if keep_y1 < orig_h:
        result[keep_y1:, :] = 0.0
    return result


def _decode_instance_mask(
    coeff: np.ndarray,
    protos: np.ndarray,
    box_640: tuple[float, float, float, float],
    orig_w: int,
    orig_h: int,
    scale: float,
    ox: int,
    oy: int,
) -> np.ndarray:
    """Backward-compatible boolean wrapper around the probability decoder."""
    probability = _decode_instance_prob_mask(
        coeff,
        protos,
        box_640,
        orig_w,
        orig_h,
        scale,
        ox,
        oy,
    )
    return probability >= 0.5


def mask_support(
    mask_probability: np.ndarray | None,
    points: Any,
    radius: int = 2,
    threshold: float = 0.5,
) -> int:
    """Count points with thresholded probability support in a local square."""
    if mask_probability is None:
        return 0
    mask = np.asarray(mask_probability)
    if mask.ndim != 2 or mask.size == 0:
        return 0
    try:
        point_array = np.asarray(list(points), dtype=np.float64)
    except TypeError:
        point_array = np.asarray(points, dtype=np.float64)
    if point_array.size == 0:
        return 0
    if point_array.ndim == 1:
        point_array = point_array.reshape(1, -1)
    if point_array.shape[1] < 2:
        return 0
    radius = max(0, int(radius))
    height, width = mask.shape
    supported = 0
    for px, py in point_array[:, :2]:
        if not np.isfinite(px) or not np.isfinite(py):
            continue
        x = int(np.rint(px))
        y = int(np.rint(py))
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        if x0 < x1 and y0 < y1 and np.any(mask[y0:y1, x0:x1] >= threshold):
            supported += 1
    return supported


def mask_fill_ratio(
    mask_probability: np.ndarray | None,
    box: tuple[float, float, float, float],
    threshold: float = 0.5,
) -> float:
    """Return the thresholded mask fill ratio inside an original-space box."""
    if mask_probability is None:
        return 0.0
    mask = np.asarray(mask_probability)
    if mask.ndim != 2 or mask.size == 0:
        return 0.0
    x0, y0, x1, y1 = (float(value) for value in box)
    ix0 = max(0, int(np.floor(x0)))
    iy0 = max(0, int(np.floor(y0)))
    ix1 = min(mask.shape[1], int(np.ceil(x1)))
    iy1 = min(mask.shape[0], int(np.ceil(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    region = mask[iy0:iy1, ix0:ix1]
    return float(np.count_nonzero(region >= threshold) / region.size)


def _window_origins(length: int, window: int = NEURAL_WINDOW_SIZE, stride: int = NEURAL_WINDOW_STRIDE) -> list[int]:
    """Return starts that cover an axis, including the final edge-aligned tile."""
    length = int(length)
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _tile_has_ink(tile: np.ndarray) -> bool:
    """Return whether a tile contains anything visibly different from white."""
    if tile.size == 0:
        return False
    # A tiny tolerance keeps anti-aliased strokes and colored near-white marks,
    # while truly blank white windows are never sent through ONNX Runtime.
    return bool(np.any(np.asarray(tile) < 250))


def _infer_floorcad_window(
    tile_rgb: np.ndarray,
    *,
    sess: Any,
    info: dict[str, Any],
    conf_thresh: float,
    allowed_semantics: set[str] | None,
    decode_wall_mask: bool,
    decode_opening_masks: bool,
) -> list[NeuralDetection] | None:
    """Infer one tile and return detections in that tile's local coordinates."""
    h, w = tile_rgb.shape[:2]
    names: dict[int, str] = {int(k): str(v) for k, v in info["names"].items()}
    nc = int(info["num_classes"])
    in_name = str(info["inputs"][0]["name"])
    imgsz = int(info.get("imgsz", 640))
    prep_rgb, pad_val = _prepare_dark_bg_rgb(tile_rgb)
    x, scale, ox, oy = _letterbox(prep_rgb, size=imgsz, pad_val=pad_val)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    try:
        outs = sess.run(None, {in_name: x})
    except Exception:
        logger.exception("FloorCAD ONNX inference failed")
        return None
    if len(outs) < 2:
        logger.error("FloorCAD ONNX returned %d outputs, expected detections and prototypes", len(outs))
        return None

    pred = np.asarray(outs[0])[0].T  # (8400, 4 + nc + 32)
    protos = np.asarray(outs[1])[0]  # (32, 160, 160)
    cls_scores = pred[:, 4 : 4 + nc]
    cls_ids = cls_scores.argmax(axis=1)
    confs = cls_scores.max(axis=1)
    keep_mask = confs >= float(conf_thresh)
    if not np.any(keep_mask):
        return []

    pred_k = pred[keep_mask]
    cids_k = cls_ids[keep_mask]
    confs_k = confs[keep_mask]
    cx, cy, bw, bh = pred_k[:, 0], pred_k[:, 1], pred_k[:, 2], pred_k[:, 3]
    bx1_640 = cx - 0.5 * bw
    by1_640 = cy - 0.5 * bh
    bx2_640 = cx + 0.5 * bw
    by2_640 = cy + 0.5 * bh
    x1 = np.clip((bx1_640 - ox) / scale, 0.0, float(w))
    y1 = np.clip((by1_640 - oy) / scale, 0.0, float(h))
    x2 = np.clip((bx2_640 - ox) / scale, 0.0, float(w))
    y2 = np.clip((by2_640 - oy) / scale, 0.0, float(h))
    boxes_orig = np.stack([x1, y1, x2, y2], axis=1)
    coeffs = pred_k[:, 4 + nc :]
    max_dim = float(max(h, w))
    detections: list[NeuralDetection] = []

    for cid in np.unique(cids_k):
        raw_lbl = names.get(int(cid), "")
        if not raw_lbl:
            continue
        is_neg = raw_lbl in FLOORCAD_SEG_NEGATIVE_CLASSES
        tianchi_cls = None if is_neg else FLOORCAD_SEG_TO_TIANCHI.get(raw_lbl)
        if not is_neg:
            if tianchi_cls is None or tianchi_cls in NEURAL_BLOCKED_CLASSES:
                continue
            if allowed_semantics is not None and tianchi_cls not in allowed_semantics:
                continue

        sel = np.where(cids_k == cid)[0]
        nms_keep = _nms_indices(boxes_orig[sel], confs_k[sel], iou_thresh=NEURAL_NMS_IOU)
        max_ratio = _MAX_SPAN_RATIO.get(tianchi_cls or "", 1.0)
        tier = "direct" if tianchi_cls in NEURAL_DIRECT_CLASSES else "soft"
        for local_idx in nms_keep:
            gi = sel[local_idx]
            cf = float(confs_k[gi])
            dx0, dy0, dx1, dy1 = (float(v) for v in boxes_orig[gi])
            span_w, span_h = dx1 - dx0, dy1 - dy0
            if span_w < 4.0 or span_h < 4.0:
                continue
            if not is_neg and tianchi_cls != "wall" and max(span_w, span_h) > max_ratio * max_dim:
                continue

            should_decode_mask = (tianchi_cls == "wall" and decode_wall_mask) or (
                tianchi_cls in OPENING_CLASSES and decode_opening_masks
            )
            mask_probability: np.ndarray | None = None
            inst_mask: np.ndarray | None = None
            if should_decode_mask:
                mask_probability = _decode_instance_prob_mask(
                    coeffs[gi],
                    protos,
                    (float(bx1_640[gi]), float(by1_640[gi]), float(bx2_640[gi]), float(by2_640[gi])),
                    w,
                    h,
                    scale,
                    ox,
                    oy,
                    imgsz=imgsz,
                    nw=nw,
                    nh=nh,
                    box_orig=(dx0, dy0, dx1, dy1),
                )
                inst_mask = mask_probability >= 0.5

            detections.append(
                NeuralDetection(
                    raw_label=raw_lbl,
                    tianchi_class=tianchi_cls,
                    is_negative=is_neg,
                    confidence=cf,
                    x0=dx0,
                    y0=dy0,
                    x1=dx1,
                    y1=dy1,
                    mask=inst_mask,
                    mask_probability=mask_probability,
                    tier=tier,
                )
            )
    return detections


def _translate_detection(
    detection: NeuralDetection,
    x_offset: int,
    y_offset: int,
    full_h: int,
    full_w: int,
    tile_h: int,
    tile_w: int,
) -> NeuralDetection:
    """Move a tile detection and its optional masks into full-image coordinates."""
    def place(local: np.ndarray | None, dtype: Any) -> np.ndarray | None:
        if local is None:
            return None
        result = np.zeros((full_h, full_w), dtype=dtype)
        array = np.asarray(local, dtype=dtype)
        hh = min(tile_h, array.shape[0], full_h - y_offset)
        ww = min(tile_w, array.shape[1], full_w - x_offset)
        if hh > 0 and ww > 0:
            result[y_offset : y_offset + hh, x_offset : x_offset + ww] = array[:hh, :ww]
        return result

    return NeuralDetection(
        raw_label=detection.raw_label,
        tianchi_class=detection.tianchi_class,
        is_negative=detection.is_negative,
        confidence=detection.confidence,
        x0=detection.x0 + x_offset,
        y0=detection.y0 + y_offset,
        x1=detection.x1 + x_offset,
        y1=detection.y1 + y_offset,
        mask=place(detection.mask, np.bool_),
        mask_probability=place(detection.mask_probability, np.float32),
        tier=detection.tier,
    )


def _global_class_aware_nms(detections: list[NeuralDetection]) -> list[NeuralDetection]:
    """Apply the contract's cross-window class-aware NMS."""
    groups: dict[str, list[int]] = {}
    for index, detection in enumerate(detections):
        key = detection.tianchi_class or f"negative:{detection.raw_label}"
        groups.setdefault(key, []).append(index)
    keep_indices: list[int] = []
    for indices in groups.values():
        boxes = np.asarray(
            [[detections[i].x0, detections[i].y0, detections[i].x1, detections[i].y1] for i in indices],
            dtype=np.float32,
        )
        scores = np.asarray([detections[i].confidence for i in indices], dtype=np.float32)
        keep_indices.extend(indices[i] for i in _nms_indices(boxes, scores, iou_thresh=NEURAL_NMS_IOU))
    return [detections[i] for i in sorted(keep_indices, key=lambda i: -detections[i].confidence)]


def predict_floorcad_seg(
    rgb: np.ndarray,
    *,
    conf_thresh: float = 0.35,
    allowed_semantics: set[str] | None = None,
    decode_wall_mask: bool = True,
    decode_opening_masks: bool = True,
    domain_type: str | None = None,
    artifacts: PreprocessArtifacts | None = None,
) -> NeuralPredictions | None:
    """Run FloorCAD-Seg on colorful/thick CAD using one or overlapping windows."""
    h, w = rgb.shape[:2]
    forced = os.environ.get("PNG2SVG_FORCE_NEURAL", "").strip() == "1"
    if not forced:
        if domain_type is None:
            domain_type = infer_domain_type(w, h, artifacts=artifacts, rgb=rgb)
        if domain_type != "colorful_or_thick_cad":
            return NeuralPredictions(detections=[], wall_mask=None)

    window = min(max(h, w), NEURAL_WINDOW_SIZE)
    stride = NEURAL_WINDOW_STRIDE if window == NEURAL_WINDOW_SIZE else window
    x_starts = _window_origins(w, window=window, stride=stride)
    y_starts = _window_origins(h, window=window, stride=stride)
    windows = [(x0, y0, min(w, x0 + window), min(h, y0 + window)) for y0 in y_starts for x0 in x_starts]
    # Avoid session setup and inference altogether when every window is blank.
    if not any(_tile_has_ink(rgb[y0:y1, x0:x1]) for x0, y0, x1, y1 in windows):
        return NeuralPredictions(detections=[], wall_mask=None)

    loaded = _get_session("floorcad_yolov8n_seg")
    if loaded is None:
        return None
    sess, info = loaded
    all_detections: list[NeuralDetection] = []
    for x0, y0, x1, y1 in windows:
        tile = np.asarray(rgb[y0:y1, x0:x1])
        if not _tile_has_ink(tile):
            continue
        local = _infer_floorcad_window(
            tile,
            sess=sess,
            info=info,
            conf_thresh=conf_thresh,
            allowed_semantics=allowed_semantics,
            decode_wall_mask=decode_wall_mask,
            decode_opening_masks=decode_opening_masks,
        )
        if local is None:
            return None
        all_detections.extend(
            _translate_detection(det, x0, y0, h, w, y1 - y0, x1 - x0) for det in local
        )

    detections = _global_class_aware_nms(all_detections)
    wall_union: np.ndarray | None = None
    for detection in detections:
        if detection.tianchi_class == "wall" and detection.mask is not None and detection.confidence >= 0.35:
            if wall_union is None:
                wall_union = detection.mask.copy()
            else:
                wall_union |= detection.mask
    return NeuralPredictions(detections=detections, wall_mask=wall_union)


__all__ = [
    "FLOORCAD_SEG_NEGATIVE_CLASSES",
    "FLOORCAD_SEG_TO_TIANCHI",
    "NEURAL_BLOCKED_CLASSES",
    "NEURAL_DIRECT_CLASSES",
    "NEURAL_SOFT_CLASSES",
    "NEURAL_WINDOW_SIZE",
    "NEURAL_WINDOW_STRIDE",
    "OPENING_CLASSES",
    "NeuralDetection",
    "NeuralPredictions",
    "mask_fill_ratio",
    "mask_support",
    "predict_floorcad_seg",
]
