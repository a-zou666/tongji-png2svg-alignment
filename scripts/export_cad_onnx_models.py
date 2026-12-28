"""Download pretrained FloorPlanCAD models and export to static 640x640 ONNX.

Runs in the `zm` conda environment (which has torch + ultralytics + onnx).
Runtime inference in `tongji-png2svg` uses ONLY onnxruntime + numpy + PIL!
"""

from __future__ import annotations

import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DEV_SAMPLE = ROOT / "data" / "floorplancad_dev_20" / "images" / "0014-0042.png"

SOURCES = {
    "architect_yolov8m": "https://huggingface.co/SamirShabani/Architect/resolve/main/best.pt",
    "floorcad_yolov8n_seg": "https://huggingface.co/mudasir13cs/floorcad-yolov8n-seg/resolve/main/best.pt",
}


def _download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        print(f"Already downloaded: {dst} ({dst.stat().st_size:,} bytes)")
        return
    print(f"Downloading {url} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dst.write_bytes(data)
    print(f"  Saved {len(data):,} bytes")


def _load_white_and_black_bg(png_path: Path) -> tuple[Image.Image, Image.Image]:
    with Image.open(png_path) as im:
        if im.mode == "RGBA":
            rgba = np.asarray(im, dtype=np.float32)
            a = rgba[:, :, 3:4] / 255.0
            white = np.clip(np.round(rgba[:, :, :3] * a + 255.0 * (1.0 - a)), 0, 255).astype(np.uint8)
            black = np.clip(np.round(rgba[:, :, :3] * a), 0, 255).astype(np.uint8)
            return Image.fromarray(white), Image.fromarray(black)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        black = rgb.copy()
        is_bg = (rgb[:, :, 0] > 242) & (rgb[:, :, 1] > 242) & (rgb[:, :, 2] > 242)
        black[is_bg] = 0
        return Image.fromarray(rgb), Image.fromarray(black)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict] = {}

    white_im, black_im = _load_white_and_black_bg(DEV_SAMPLE)

    for key, url in SOURCES.items():
        pt_path = MODELS_DIR / f"{key}.pt"
        onnx_path = MODELS_DIR / f"{key}.onnx"
        _download(url, pt_path)

        model = YOLO(str(pt_path))
        names = {int(k): str(v) for k, v in model.names.items()}
        print(f"\n=== {key} ({len(names)} classes) ===")
        print("  names:", names)

        # Empirically test white vs black background on dev sample 0014-0042.png
        bg_scores: dict[str, dict] = {}
        for bg_name, im in [("white", white_im), ("black", black_im)]:
            res = model.predict(im, imgsz=640, conf=0.25, verbose=False)[0]
            cls_ids = res.boxes.cls.cpu().numpy().astype(int).tolist() if res.boxes is not None and len(res.boxes) else []
            confs = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
            cnt = Counter(names[c] for c in cls_ids)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            bg_scores[bg_name] = {
                "n_detections": len(cls_ids),
                "mean_conf": round(avg_conf, 4),
                "top_classes": dict(cnt.most_common(12)),
            }
            print(f"  [{bg_name} bg] n={len(cls_ids)} mean_conf={avg_conf:.3f} top={dict(cnt.most_common(10))}")

        # Pick background yielding higher detection count * mean_conf
        best_bg = max(
            bg_scores.keys(),
            key=lambda b: bg_scores[b]["n_detections"] * max(0.05, bg_scores[b]["mean_conf"]),
        )
        print(f"  -> Selected optimal background: {best_bg}")

        # Also check FloorCAD-Seg class alignment visually if seg model
        exported_path = Path(
            model.export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=False)
        )
        if exported_path.resolve() != onnx_path.resolve():
            onnx_path.write_bytes(exported_path.read_bytes())
        print(f"  Exported ONNX: {onnx_path} ({onnx_path.stat().st_size:,} bytes)")

        # Probe ONNX tensor shapes with onnxruntime
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_info = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
        out_info = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
        print("  ONNX inputs:", in_info)
        print("  ONNX outputs:", out_info)

        metadata[key] = {
            "onnx_file": onnx_path.name,
            "task": str(model.task),
            "imgsz": 640,
            "optimal_bg": best_bg,
            "bg_probe": bg_scores,
            "num_classes": len(names),
            "names": names,
            "inputs": in_info,
            "outputs": out_info,
        }

    meta_path = MODELS_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved metadata -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
