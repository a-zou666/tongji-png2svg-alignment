"""Build a fixed 30-drawing FloorPlanCAD (ICCV 2021) human-GT benchmark.

Splits deterministically into:
  - 20 dev drawings:   data/floorplancad_dev_20
  - 10 blind drawings: data/floorplancad_blind_10  (STRICTLY HELD OUT)

Also saves a visual alignment verification overlay for the first dev drawing
so we can confirm FiftyOne bounding_box + mask placement aligns pixel-accurately
with the 1000x1000 CAD PNG.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
HF_BASE = "https://huggingface.co/datasets/Voxel51/FloorPlanCAD/resolve/main"

# Visually audited mapping from Voxel51/FloorPlanCAD's shifted FiftyOne export labels
# to true Tianchi 532537 classes (verified via deliverables/voxel51_label_verify_3x.png).
# Ambiguous/unmatched labels (cabinet/wardrobe/etc.) are intentionally excluded.
FPCAD_TO_TIANCHI: dict[str, str] = {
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

TARGET_16_CLASSES: tuple[str, ...] = tuple(sorted(set(FPCAD_TO_TIANCHI.values())))

PALETTE: dict[str, tuple[int, int, int]] = {
    "wall": (220, 40, 40),
    "glass": (0, 180, 220),
    "single_leaf_door": (235, 150, 0),
    "double_leaf_door": (190, 90, 0),
    "other_door": (160, 0, 200),
    "stairs": (40, 160, 40),
    "elevator": (255, 0, 140),
    "sink": (0, 120, 200),
    "urinal": (0, 80, 180),
    "toilet": (0, 50, 140),
    "bathtub": (80, 180, 255),
    "table": (150, 100, 50),
    "chair": (190, 140, 70),
    "bed": (120, 60, 160),
    "sofa": (80, 120, 60),
    "parking_space": (80, 80, 80),
}


def _extract_sample_objects(raw_text: str) -> list[dict]:
    """Incrementally decode complete sample objects from truncated samples.json."""
    marker = '{"samples": ['
    start = raw_text.find(marker)
    if start < 0:
        raise RuntimeError("Could not find '{\"samples\": [' header in samples.json chunk")
    idx = start + len(marker)
    decoder = json.JSONDecoder()
    samples: list[dict] = []
    n = len(raw_text)
    while idx < n:
        while idx < n and raw_text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or raw_text[idx] == "]":
            break
        try:
            obj, end_idx = decoder.raw_decode(raw_text, idx)
        except json.JSONDecodeError:
            # Reached truncated tail of Range response.
            break
        if isinstance(obj, dict) and "filepath" in obj and "ground_truth" in obj:
            samples.append(obj)
        idx = end_idx
    return samples


def _decode_detection_mask(det: dict, img_w: int, img_h: int) -> np.ndarray | None:
    """Decode FiftyOne base64-zlib numpy boolean mask into full (H, W) canvas."""
    mask_obj = det.get("mask")
    bbox = det.get("bounding_box")
    if not isinstance(mask_obj, dict) or not isinstance(bbox, list) or len(bbox) != 4:
        return None
    b64 = mask_obj.get("$binary", {}).get("base64")
    if not isinstance(b64, str) or not b64:
        return None
    raw = zlib.decompress(base64.b64decode(b64))
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    # FiftyOne masks can be uint8 > 0 (note: some exported masks use 0/255 or 0/1)
    m = arr > 0
    if m.ndim != 2 or m.size == 0:
        return None

    bx, by, bw, bh = (float(v) for v in bbox)
    x0 = int(round(bx * img_w))
    y0 = int(round(by * img_h))
    x1 = int(round((bx + bw) * img_w))
    y1 = int(round((by + bh) * img_h))
    tw = max(1, x1 - x0)
    th = max(1, y1 - y0)

    # Check whether mask already matches target bbox size; otherwise resize with nearest.
    mh, mw = m.shape
    if (mw, mh) != (tw, th):
        m_img = Image.fromarray((m.astype(np.uint8) * 255), mode="L").resize(
            (tw, th), resample=Image.Resampling.NEAREST
        )
        m = np.asarray(m_img) > 0
        mh, mw = m.shape

    canvas = np.zeros((img_h, img_w), dtype=bool)
    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(img_w, x0 + mw)
    cy1 = min(img_h, y0 + mh)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    canvas[cy0:cy1, cx0:cx1] = m[(cy0 - y0) : (cy1 - y0), (cx0 - x0) : (cx1 - x0)]
    return canvas


def _mapped_classes(sample: dict) -> set[str]:
    dets = sample.get("ground_truth", {}).get("detections", [])
    out: set[str] = set()
    for d in dets:
        lbl = d.get("label", "")
        mapped = FPCAD_TO_TIANCHI.get(lbl)
        if mapped:
            out.add(mapped)
    return out


def _select_diverse_30(samples: list[dict]) -> list[dict]:
    """Deterministically select 30 rich multi-class annotated drawings."""
    rich: list[tuple[int, int, dict]] = []
    for s in samples:
        classes = _mapped_classes(s)
        dets = s.get("ground_truth", {}).get("detections", [])
        mapped_dets = sum(1 for d in dets if d.get("label", "") in FPCAD_TO_TIANCHI)
        # Require at least 3 mapped Tianchi classes so macro-F1 is meaningful.
        if len(classes) >= 3 and mapped_dets >= 4:
            rich.append((len(classes), mapped_dets, s))

    print(f"Found {len(rich)} candidate drawings with >=3 mapped Tianchi classes out of {len(samples)} parsed.")
    if len(rich) < 30:
        # Relax slightly if needed while keeping deterministic order.
        seen = {item[2]["filepath"] for item in rich}
        for s in samples:
            if s["filepath"] in seen:
                continue
            classes = _mapped_classes(s)
            if len(classes) >= 2:
                rich.append((len(classes), len(s.get("ground_truth", {}).get("detections", [])), s))
            if len(rich) >= 30:
                break

    # Deterministic greedy class-diversity coverage followed by richness.
    chosen: list[dict] = []
    remaining = list(rich)
    class_counts: Counter[str] = Counter()

    while len(chosen) < 30 and remaining:
        best_idx = 0
        best_score = -1.0
        for idx, (n_cls, n_det, s) in enumerate(remaining):
            cls_set = _mapped_classes(s)
            # Favor drawings bringing rare/under-covered classes into the 30-drawing benchmark.
            rarity_bonus = sum(1.0 / (1.0 + class_counts[c]) for c in cls_set)
            score = rarity_bonus * 2.0 + n_cls * 0.6 + min(n_det, 40) * 0.03
            if score > best_score:
                best_score = score
                best_idx = idx
        _, _, pick = remaining.pop(best_idx)
        chosen.append(pick)
        for c in _mapped_classes(pick):
            class_counts[c] += 1

    # Interleave evenly by filepath order before splitting 20 dev / 10 blind so both splits
    # have comparable class distributions without peeking at blind_10!
    chosen.sort(key=lambda s: s["filepath"])
    # Stride every 3rd drawing into blind_10 -> 20 dev, 10 blind.
    dev_20 = [s for i, s in enumerate(chosen) if i % 3 != 2][:20]
    blind_10 = [s for i, s in enumerate(chosen) if i % 3 == 2][:10]
    # Guard exact sizes
    leftovers = [s for s in chosen if s not in dev_20 and s not in blind_10]
    while len(dev_20) < 20 and leftovers:
        dev_20.append(leftovers.pop(0))
    while len(blind_10) < 10 and leftovers:
        blind_10.append(leftovers.pop(0))
    return dev_20 + blind_10


def _download_png(filepath: str, dst: Path) -> tuple[int, int]:
    if not dst.is_file():
        url = f"{HF_BASE}/{filepath}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())
    with Image.open(dst) as im:
        return int(im.width), int(im.height)


def _save_alignment_check(png_path: Path, class_masks: dict[str, np.ndarray], out_path: Path) -> None:
    """Save side-by-side original CAD PNG + human-GT mask overlay to verify alignment."""
    with Image.open(png_path) as im:
        if im.mode == "RGBA":
            rgba = np.asarray(im, dtype=np.float32)
            a = rgba[:, :, 3:4] / 255.0
            rgb = np.clip(np.round(rgba[:, :, :3] * a + 255.0 * (1.0 - a)), 0, 255).astype(np.uint8)
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    overlay = (rgb.astype(np.float32) * 0.28 + 255.0 * 0.72).astype(np.uint8)
    for cls, mask in sorted(class_masks.items()):
        color = PALETTE.get(cls, (120, 0, 120))
        overlay[mask] = color

    h, w = rgb.shape[:2]
    canvas = Image.new("RGB", (w * 2 + 6, h + 30), (235, 235, 235))
    canvas.paste(Image.fromarray(rgb), (0, 30))
    canvas.paste(Image.fromarray(overlay), (w + 6, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f"Original: {png_path.name}", fill=(20, 20, 20))
    legend = "  ".join(sorted(class_masks.keys())[:10])
    draw.text((w + 16, 8), f"Human GT masks: {legend}", fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _write_split(samples: list[dict], split_dir: Path, split_name: str, save_check: bool = False) -> dict:
    img_dir = split_dir / "images"
    gt_dir = split_dir / "gt_masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict] = []
    class_presence: Counter[str] = Counter()

    for idx, s in enumerate(samples):
        rel = s["filepath"]
        fname = Path(rel).name
        stem = Path(rel).stem
        png_dst = img_dir / fname
        w, h = _download_png(rel, png_dst)

        class_masks: dict[str, np.ndarray] = {}
        raw_labels: Counter[str] = Counter()
        dets = s.get("ground_truth", {}).get("detections", [])
        for det in dets:
            raw_lbl = str(det.get("label", ""))
            raw_labels[raw_lbl] += 1
            mapped = FPCAD_TO_TIANCHI.get(raw_lbl)
            if not mapped:
                continue
            m = _decode_detection_mask(det, w, h)
            if m is None or not m.any():
                continue
            if mapped in class_masks:
                class_masks[mapped] |= m
            else:
                class_masks[mapped] = m

        all_gt = np.zeros((h, w), dtype=bool)
        for cls, m in class_masks.items():
            all_gt |= m
            class_presence[cls] += 1

        npz_path = gt_dir / f"{stem}.npz"
        save_dict = {f"cls__{cls}": m for cls, m in class_masks.items()}
        save_dict["all_annotated_gt"] = all_gt
        np.savez_compressed(npz_path, **save_dict)

        if save_check and idx == 0:
            _save_alignment_check(
                png_dst,
                class_masks,
                ROOT / "deliverables" / "fpcad_gt_alignment_check.png",
            )

        manifest_items.append(
            {
                "id": stem,
                "filename": fname,
                "filepath": rel,
                "width": w,
                "height": h,
                "mapped_classes": sorted(class_masks.keys()),
                "raw_label_counts": dict(raw_labels),
                "gt_npz": f"gt_masks/{stem}.npz",
                "all_gt_px": int(all_gt.sum()),
            }
        )
        print(f"  [{split_name}] {idx+1:2d}/{len(samples)} {fname}: {w}x{h}, classes={sorted(class_masks.keys())}")

    manifest = {
        "split": split_name,
        "dataset": "Voxel51/FloorPlanCAD (ICCV 2021 human-annotated test split)",
        "mapping": FPCAD_TO_TIANCHI,
        "target_classes": list(TARGET_16_CLASSES),
        "count": len(manifest_items),
        "class_drawing_counts": dict(sorted(class_presence.items())),
        "items": manifest_items,
    }
    (split_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    # Pull first ~10 MB of samples.json to get plenty of diverse multi-class drawings.
    url = f"{HF_BASE}/samples.json"
    print(f"Downloading first 10 MB of {url} ...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-10485759"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw_bytes = resp.read()
    print(f"Fetched {len(raw_bytes):,} bytes.")
    raw_text = raw_bytes.decode("utf-8", errors="ignore")
    samples = _extract_sample_objects(raw_text)
    print(f"Parsed {len(samples)} complete annotated sample records.")

    selected = _select_diverse_30(samples)
    dev_20 = selected[:20]
    blind_10 = selected[20:30]

    dev_dir = ROOT / "data" / "floorplancad_dev_20"
    blind_dir = ROOT / "data" / "floorplancad_blind_10"

    m_dev = _write_split(dev_20, dev_dir, "floorplancad_dev_20", save_check=True)
    m_blind = _write_split(blind_10, blind_dir, "floorplancad_blind_10", save_check=False)

    print("\nDEV-20 class presence:", m_dev["class_drawing_counts"])
    print("BLIND-10 class presence:", m_blind["class_drawing_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
