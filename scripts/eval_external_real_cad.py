"""Honest external benchmark & visual diff generator on real FloorPlanCAD PNGs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from png2svg.contracts import DrawingContext, TARGET_SEMANTIC_CLASSES
from png2svg.evaluator import _DISK_4PX, _parse_svg, _rasterize_geometry
from png2svg.geometry import extract_geometric_primitives
from png2svg.ocr_engine import recognize_texts
from png2svg.pipeline import PNG2SVGPipeline
from png2svg.preprocess import preprocess_drawing
from png2svg.semantics import classify_semantics
from png2svg.svg_writer import write_canonical_svg
from png2svg.topology import refine_topology
from png2svg.validator import validate_svg


def _render_diff_panel(
    orig_rgb: np.ndarray,
    input_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> Image.Image:
    """Create a 3-panel comparison: Original | Reconstructed SVG | Diff overlay."""
    h, w = input_mask.shape
    dil_in = binary_dilation(input_mask, structure=_DISK_4PX)
    dil_pred = binary_dilation(pred_mask, structure=_DISK_4PX)

    # Middle panel: reconstructed binary strokes on white canvas
    recon_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    recon_rgb[pred_mask] = (20, 40, 120)

    # Right panel: pixel diff (green = matched, red = missed input ink, blue = spurious pred ink)
    diff_rgb = np.full((h, w, 3), 250, dtype=np.uint8)
    matched = (input_mask & dil_pred) | (pred_mask & dil_in)
    missed = input_mask & (~dil_pred)
    spurious = pred_mask & (~dil_in)
    diff_rgb[matched] = (46, 160, 67)
    diff_rgb[spurious] = (30, 110, 225)
    diff_rgb[missed] = (220, 40, 40)

    sep = 6
    canvas = Image.new("RGB", (w * 3 + sep * 2, h + 28), (235, 235, 235))
    canvas.paste(Image.fromarray(orig_rgb), (0, 28))
    canvas.paste(Image.fromarray(recon_rgb), (w + sep, 28))
    canvas.paste(Image.fromarray(diff_rgb), (w * 2 + sep * 2, 28))

    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "Original Real CAD PNG", fill=(20, 20, 20))
    draw.text((w + sep + 12, 8), "Reconstructed SVG (geometry only)", fill=(20, 20, 20))
    draw.text(
        (w * 2 + sep * 2 + 12, 8),
        "Diff: Green=match  Red=missed  Blue=extra (4px tol)",
        fill=(20, 20, 20),
    )
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate png2svg on real FloorPlanCAD PNGs")
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=ROOT / "data" / "external_real_cad",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "deliverables" / "external_real_cad_before",
    )
    parser.add_argument("--discipline", default="architectural")
    args = parser.parse_args()

    in_dir: Path = args.in_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = out_dir / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(in_dir.glob("*.png"))
    if not pngs:
        print(f"No PNG files found in {in_dir}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    for png in pngs:
        t0 = time.perf_counter()
        artifacts = preprocess_drawing(png)
        ctx = DrawingContext(
            problem_id=png.stem,
            width=artifacts.width,
            height=artifacts.height,
            discipline=args.discipline,
            allowed_semantics=TARGET_SEMANTIC_CLASSES,
        )
        lines, arcs, circles = extract_geometric_primitives(artifacts)
        lines, arcs, circles = refine_topology(lines, arcs, circles, artifacts.width, artifacts.height)
        texts = recognize_texts(artifacts, context=ctx)
        lines, arcs, circles = classify_semantics(
            lines, arcs, circles, texts, ctx, artifacts=artifacts
        )
        from png2svg.contracts import ReconstructionResult

        recon = ReconstructionResult(
            context=ctx, lines=lines, arcs=arcs, circles=circles, texts=texts
        )
        svg_text = write_canonical_svg(recon)
        val = validate_svg(svg_text, artifacts.width, artifacts.height)
        svg_path = svg_dir / f"{png.stem}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        parsed = _parse_svg(svg_text)
        pred_mask = _rasterize_geometry(parsed, artifacts.width, artifacts.height)
        input_geom_mask = artifacts.graphic_mask
        input_all_ink = artifacts.ink_mask

        def _f1_tol(in_m: np.ndarray, pr_m: np.ndarray) -> tuple[float, float, float]:
            in_sum = int(in_m.sum())
            pr_sum = int(pr_m.sum())
            if in_sum == 0 and pr_sum == 0:
                return 1.0, 1.0, 1.0
            if in_sum == 0 or pr_sum == 0:
                return 0.0, 0.0, 0.0
            dil_in = binary_dilation(in_m, structure=_DISK_4PX)
            dil_pr = binary_dilation(pr_m, structure=_DISK_4PX)
            prec = float(np.logical_and(pr_m, dil_in).sum()) / pr_sum
            rec = float(np.logical_and(in_m, dil_pr).sum()) / in_sum
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            return prec, rec, f1

        prec_g, rec_g, f1_g = _f1_tol(input_geom_mask, pred_mask)
        prec_a, rec_a, f1_a = _f1_tol(input_all_ink, pred_mask)

        sem_counts = Counter(
            p.semantic
            for p in [*lines, *arcs, *circles]
            if p.semantic is not None
        )
        diff_img = _render_diff_panel(artifacts.rgb, input_geom_mask, pred_mask)
        diff_img.save(out_dir / f"{png.stem}_compare.png")

        row = {
            "file": png.name,
            "size": f"{artifacts.width}x{artifacts.height}",
            "valid_svg": bool(val.valid),
            "zero_score_fatal": bool(val.zero_score_fatal),
            "errors": val.errors,
            "elapsed_ms": round(elapsed_ms, 1),
            "n_lines": len(lines),
            "n_arcs": len(arcs),
            "n_circles": len(circles),
            "n_texts": len(texts),
            "n_text_chars_total": sum(len(t.content) for t in texts),
            "sample_texts": [t.content for t in texts[:8]],
            "graphic_ink_px": int(input_geom_mask.sum()),
            "text_ink_px": int(artifacts.text_mask.sum()),
            "pred_ink_px": int(pred_mask.sum()),
            "render_prec_vs_graphic": round(prec_g, 4),
            "render_rec_vs_graphic": round(rec_g, 4),
            "render_f1_vs_graphic": round(f1_g, 4),
            "render_f1_vs_all_ink": round(f1_a, 4),
            "semantic_counts": dict(sem_counts.most_common()),
        }
        rows.append(row)
        print(
            f"{png.name:14s} | valid={str(val.valid):5s} | "
            f"F1(g)={f1_g:.4f} (P={prec_g:.3f} R={rec_g:.3f}) | F1(all)={f1_a:.4f} | "
            f"L={len(lines):4d} A={len(arcs):3d} C={len(circles):3d} T={len(texts):3d} | "
            f"{elapsed_ms:7.1f}ms | sem={dict(sem_counts.most_common(4))}"
        )

    avg_f1_g = sum(r["render_f1_vs_graphic"] for r in rows) / len(rows)
    avg_f1_a = sum(r["render_f1_vs_all_ink"] for r in rows) / len(rows)
    avg_ms = sum(r["elapsed_ms"] for r in rows) / len(rows)
    valid_cnt = sum(1 for r in rows if r["valid_svg"] and not r["zero_score_fatal"])
    summary = {
        "n_drawings": len(rows),
        "valid_svgs": valid_cnt,
        "mean_render_f1_vs_graphic": round(avg_f1_g, 4),
        "mean_render_f1_vs_all_ink": round(avg_f1_a, 4),
        "mean_elapsed_ms": round(avg_ms, 1),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\nSUMMARY: {valid_cnt}/{len(rows)} valid SVGs | "
        f"mean F1(vs graphic)={avg_f1_g:.4f} | mean F1(vs all ink)={avg_f1_a:.4f} | "
        f"mean time={avg_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
