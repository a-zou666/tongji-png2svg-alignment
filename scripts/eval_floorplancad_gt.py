"""Strict third-party human-GT evaluator against FloorPlanCAD (ICCV 2021).

Measures REAL performance against human-annotated semantic masks — zero self-grading!
  - Exact 4px-tolerance F1 per Tianchi-mapped class (using exact Tianchi Macro-F1 rule:
    predicting a class absent from GT adds 0.0 to the denominator; missing a class
    present in GT adds 0.0).
  - Foreground annotated geometry recall/F1 against union(human GT masks).
  - Side-by-side semantic comparison PNGs (Original | Human GT | Predicted Semantics).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from png2svg.contracts import DrawingContext, ReconstructionResult
from png2svg.evaluator import _DISK_4PX, _parse_svg, _rasterize_geometry, sample_arc_points, sample_circle_points
from png2svg.geometry import extract_geometric_primitives
from png2svg.ocr_engine import recognize_texts
from png2svg.preprocess import preprocess_drawing
from png2svg.semantics import classify_semantics
from png2svg.svg_writer import write_canonical_svg
from png2svg.topology import refine_topology
from png2svg.validator import validate_svg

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


def _rasterize_by_class(parsed, width: int, height: int, allowed_set: set[str]) -> dict[str, np.ndarray]:
    by_cls: dict[str, tuple[Image.Image, ImageDraw.ImageDraw]] = {}

    def _get(sem: str | None):
        if sem is None or sem not in allowed_set:
            return None
        if sem not in by_cls:
            im = Image.new("L", (width, height), 0)
            by_cls[sem] = (im, ImageDraw.Draw(im))
        return by_cls[sem][1]

    for ln in parsed.lines:
        d = _get(ln.semantic)
        if d is not None:
            d.line([(ln.x1, ln.y1), (ln.x2, ln.y2)], fill=255, width=max(1, int(round(ln.stroke_width))))
    for arc in parsed.arcs:
        d = _get(arc.semantic)
        if d is not None:
            pts = sample_arc_points(arc.x1, arc.y1, arc.r, arc.large_arc, arc.sweep, arc.x2, arc.y2, step=1.5)
            if pts.shape[0] >= 2:
                d.line([tuple(p) for p in pts], fill=255, width=max(1, int(round(arc.stroke_width))))
    for cir in parsed.circles:
        d = _get(cir.semantic)
        if d is not None:
            pts = sample_circle_points(cir.cx, cir.cy, cir.r, step=1.5)
            if pts.shape[0] >= 3:
                closed = [tuple(p) for p in pts] + [tuple(pts[0])]
                d.line(closed, fill=255, width=max(1, int(round(cir.stroke_width))))

    return {k: (np.asarray(im) > 0) for k, (im, _) in by_cls.items()}


def _mask_prf(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, int, int, int, int]:
    """Return (prec, rec, f1, tp_pred, pred_sum, tp_gt, gt_sum) with 4px dilation tolerance."""
    p_sum = int(pred.sum())
    g_sum = int(gt.sum())
    if p_sum == 0 and g_sum == 0:
        return 1.0, 1.0, 1.0, 0, 0, 0, 0
    if p_sum == 0 or g_sum == 0:
        return 0.0, 0.0, 0.0, 0, p_sum, 0, g_sum
    dil_gt = binary_dilation(gt, structure=_DISK_4PX)
    dil_pred = binary_dilation(pred, structure=_DISK_4PX)
    tp_pred = int(np.logical_and(pred, dil_gt).sum())
    tp_gt = int(np.logical_and(gt, dil_pred).sum())
    prec = tp_pred / p_sum
    rec = tp_gt / g_sum
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1, tp_pred, p_sum, tp_gt, g_sum


def _save_semantic_compare(
    orig_rgb: np.ndarray,
    gt_masks: dict[str, np.ndarray],
    pred_masks: dict[str, np.ndarray],
    title_left: str,
    out_path: Path,
) -> None:
    h, w = orig_rgb.shape[:2]
    base = (orig_rgb.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
    gt_vis = base.copy()
    pr_vis = base.copy()
    for cls, m in sorted(gt_masks.items()):
        gt_vis[m] = PALETTE.get(cls, (120, 0, 120))
    for cls, m in sorted(pred_masks.items()):
        # Dilate 1px for crisp readability on thin vector lines.
        vis_m = binary_dilation(m, iterations=1)
        pr_vis[vis_m] = PALETTE.get(cls, (120, 0, 120))

    sep = 6
    canvas = Image.new("RGB", (w * 3 + sep * 2, h + 30), (235, 235, 235))
    canvas.paste(Image.fromarray(orig_rgb), (0, 30))
    canvas.paste(Image.fromarray(gt_vis), (w + sep, 30))
    canvas.paste(Image.fromarray(pr_vis), (w * 2 + sep * 2, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title_left, fill=(20, 20, 20))
    draw.text((w + sep + 10, 8), f"Human GT ({','.join(sorted(gt_masks))})", fill=(20, 20, 20))
    draw.text((w * 2 + sep * 2 + 10, 8), f"Pred ({','.join(sorted(pred_masks))})", fill=(20, 20, 20))
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate png2svg against FloorPlanCAD human GT")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--save-images", action="store_true", help="Save GT vs Pred overlay PNGs")
    parser.add_argument("--disable-winrt", action="store_true", help="Disable WinRT OCR for fast geometry/semantic iteration")
    args = parser.parse_args()

    if args.disable_winrt:
        import os

        os.environ["PNG2SVG_DISABLE_WINRT_OCR"] = "1"

    manifest = json.loads((args.split_dir / "manifest.json").read_text(encoding="utf-8"))
    target_classes = tuple(manifest["target_classes"])
    target_set = set(target_classes)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = args.out_dir / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    # Micro aggregates across the entire split
    micro_tp_p: dict[str, int] = defaultdict(int)
    micro_p: dict[str, int] = defaultdict(int)
    micro_tp_g: dict[str, int] = defaultdict(int)
    micro_g: dict[str, int] = defaultdict(int)
    active_f1s: dict[str, list[float]] = defaultdict(list)
    gt_only_f1s: dict[str, list[float]] = defaultdict(list)

    for item in manifest["items"]:
        png_path = args.split_dir / "images" / item["filename"]
        npz_path = args.split_dir / item["gt_npz"]
        data = np.load(npz_path)
        gt_masks: dict[str, np.ndarray] = {}
        for k in data.files:
            if k.startswith("cls__"):
                cls = k[5:]
                m = data[k].astype(bool)
                if m.any():
                    gt_masks[cls] = m
        all_gt = data["all_annotated_gt"].astype(bool)

        t0 = time.perf_counter()
        artifacts = preprocess_drawing(png_path)
        ctx = DrawingContext(
            problem_id=item["id"],
            width=artifacts.width,
            height=artifacts.height,
            discipline="architectural",
            allowed_semantics=target_classes,
        )
        lines, arcs, circles = extract_geometric_primitives(artifacts)
        lines, arcs, circles = refine_topology(lines, arcs, circles, artifacts.width, artifacts.height)
        texts = recognize_texts(artifacts, context=ctx)
        lines, arcs, circles = classify_semantics(lines, arcs, circles, texts, ctx, artifacts=artifacts)
        recon = ReconstructionResult(context=ctx, lines=lines, arcs=arcs, circles=circles, texts=texts)
        svg_text = write_canonical_svg(recon)
        val = validate_svg(svg_text, artifacts.width, artifacts.height)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        (svg_dir / f"{item['id']}.svg").write_text(svg_text, encoding="utf-8")

        parsed = _parse_svg(svg_text)
        pred_all_geom = _rasterize_geometry(parsed, artifacts.width, artifacts.height)
        pred_by_cls = _rasterize_by_class(parsed, artifacts.width, artifacts.height, target_set)

        # Foreground recall against human-annotated GT union
        dil_pred_all = binary_dilation(pred_all_geom, structure=_DISK_4PX)
        gt_sum_all = int(all_gt.sum())
        geom_recall_on_gt = float(np.logical_and(all_gt, dil_pred_all).sum()) / gt_sum_all if gt_sum_all > 0 else 1.0

        # Tianchi-faithful Semantic Macro-F1 across active = GT U Pred
        active = sorted(set(gt_masks.keys()) | set(pred_by_cls.keys()))
        per_cls: dict[str, dict] = {}
        empty = np.zeros((artifacts.height, artifacts.width), dtype=bool)
        for cls in active:
            pm = pred_by_cls.get(cls, empty)
            gm = gt_masks.get(cls, empty)
            p, r, f1, tp_p, p_s, tp_g, g_s = _mask_prf(pm, gm)
            per_cls[cls] = {"prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "gt_px": g_s, "pred_px": p_s}
            micro_tp_p[cls] += tp_p
            micro_p[cls] += p_s
            micro_tp_g[cls] += tp_g
            micro_g[cls] += g_s
            active_f1s[cls].append(f1)
            if cls in gt_masks:
                gt_only_f1s[cls].append(f1)

        macro_f1_active = float(np.mean([v["f1"] for v in per_cls.values()])) if per_cls else 1.0
        macro_f1_gt_only = (
            float(np.mean([per_cls[c]["f1"] for c in gt_masks])) if gt_masks else 1.0
        )

        # Also record FP classes predicted that do NOT exist in human GT
        fp_classes = sorted(set(pred_by_cls.keys()) - set(gt_masks.keys()))
        fn_classes = sorted(set(gt_masks.keys()) - set(pred_by_cls.keys()))

        if args.save_images:
            _save_semantic_compare(
                artifacts.rgb,
                gt_masks,
                pred_by_cls,
                f"{item['filename']} | MacroF1(active)={macro_f1_active:.3f} | GeomRec={geom_recall_on_gt:.3f}",
                args.out_dir / f"{item['id']}_gt_compare.png",
            )

        rows.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "valid_svg": bool(val.valid and not val.zero_score_fatal),
                "elapsed_ms": round(elapsed_ms, 1),
                "geom_recall_on_gt": round(geom_recall_on_gt, 4),
                "semantic_macro_f1_active": round(macro_f1_active, 4),
                "semantic_macro_f1_gt_only": round(macro_f1_gt_only, 4),
                "gt_classes": sorted(gt_masks.keys()),
                "pred_classes": sorted(pred_by_cls.keys()),
                "fp_classes": fp_classes,
                "fn_classes": fn_classes,
                "per_class": per_cls,
            }
        )
        print(
            f"{item['filename']:14s} | MacroF1={macro_f1_active:.4f} (GT-only={macro_f1_gt_only:.4f}) | "
            f"GeomRec={geom_recall_on_gt:.4f} | FP={fp_classes} | FN={fn_classes} | {elapsed_ms:6.0f}ms"
        )

    # Dataset-level per-class summary
    class_summary: dict[str, dict] = {}
    for cls in target_classes:
        p_s = micro_p[cls]
        g_s = micro_g[cls]
        if p_s == 0 and g_s == 0:
            continue
        prec = (micro_tp_p[cls] / p_s) if p_s > 0 else 0.0
        rec = (micro_tp_g[cls] / g_s) if g_s > 0 else 0.0
        micro_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        class_summary[cls] = {
            "gt_drawings": len(gt_only_f1s[cls]),
            "active_drawings": len(active_f1s[cls]),
            "micro_prec": round(prec, 4),
            "micro_rec": round(rec, 4),
            "micro_f1": round(micro_f1, 4),
            "mean_f1_active": round(float(np.mean(active_f1s[cls])), 4),
            "gt_px": g_s,
            "pred_px": p_s,
        }

    mean_macro_active = float(np.mean([r["semantic_macro_f1_active"] for r in rows]))
    mean_macro_gt_only = float(np.mean([r["semantic_macro_f1_gt_only"] for r in rows]))
    mean_geom_rec = float(np.mean([r["geom_recall_on_gt"] for r in rows]))
    mean_ms = float(np.mean([r["elapsed_ms"] for r in rows]))
    valid_cnt = sum(1 for r in rows if r["valid_svg"])
    dataset_micro_macro = float(np.mean([v["micro_f1"] for v in class_summary.values()])) if class_summary else 0.0

    summary = {
        "split": manifest["split"],
        "n_drawings": len(rows),
        "valid_svgs": valid_cnt,
        "total_fp_class_occurrences": sum(len(r["fp_classes"]) for r in rows),
        "total_fn_class_occurrences": sum(len(r["fn_classes"]) for r in rows),
        "mean_semantic_macro_f1_active": round(mean_macro_active, 4),
        "mean_semantic_macro_f1_gt_only": round(mean_macro_gt_only, 4),
        "dataset_16class_macro_of_micro_f1": round(dataset_micro_macro, 4),
        "mean_geom_recall_on_human_gt": round(mean_geom_rec, 4),
        "mean_elapsed_ms": round(mean_ms, 1),
        "per_class_summary": class_summary,
        "rows": rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== HONEST HUMAN-GT SUMMARY ===")
    print(f"Split: {manifest['split']} ({len(rows)} drawings, {valid_cnt}/{len(rows)} valid SVGs)")
    print(f"Total FP class occurrences: {summary['total_fp_class_occurrences']}")
    print(f"Total FN class occurrences: {summary['total_fn_class_occurrences']}")
    print(f"Mean Per-Drawing Semantic Macro-F1 (GT U Pred, Tianchi rule): {mean_macro_active:.4f} ({mean_macro_active*100:.2f}%)")
    print(f"Mean Per-Drawing Semantic Macro-F1 (GT classes only):         {mean_macro_gt_only:.4f} ({mean_macro_gt_only*100:.2f}%)")
    print(f"Dataset-Level Macro of Micro-F1 (active classes):             {dataset_micro_macro:.4f} ({dataset_micro_macro*100:.2f}%)")
    print(f"Mean Vector Geometry Recall on Human-GT Pixels (4px tol):     {mean_geom_rec:.4f} ({mean_geom_rec*100:.2f}%)")
    print(f"Mean Runtime: {mean_ms:.1f} ms/drawing")
    print("\nPer-class breakdown:")
    for cls, cs in class_summary.items():
        print(
            f"  {cls:20s} | GT_n={cs['gt_drawings']:2d} act_n={cs['active_drawings']:2d} | "
            f"micro_P={cs['micro_prec']:.3f} micro_R={cs['micro_rec']:.3f} micro_F1={cs['micro_f1']:.3f} | "
            f"mean_act_F1={cs['mean_f1_active']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
