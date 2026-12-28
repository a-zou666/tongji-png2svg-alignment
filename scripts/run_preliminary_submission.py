"""Run preliminary reconstruction, optional evaluation, and flat ZIP packaging."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from png2svg.evaluator import evaluate_svg_pair
from png2svg.packager import build_submission_zip
from png2svg.pipeline import PNG2SVGPipeline, discover_expected_dims


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct a Tianchi 532537 dataset, evaluate if references exist, and optionally package submission.zip."
    )
    parser.add_argument("--dataset", required=True, help="Dataset directory containing <id>/input/drawing.png")
    parser.add_argument("--out-dir", required=True, help="Directory to write reconstructed <id>.svg files")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Optional output submission.zip path")
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Expected SVG count for ZIP verification (default: actual dataset count)",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out_dir)

    pipeline = PNG2SVGPipeline()
    batch_results = pipeline.reconstruct_batch(dataset_dir, out_dir)
    if not batch_results:
        print(f"No valid problem directories found in {dataset_dir}", file=sys.stderr)
        return 1

    valid_count = sum(1 for _, _, val in batch_results if val.valid and not val.zero_score_fatal)
    fatal_count = sum(1 for _, _, val in batch_results if val.zero_score_fatal)
    print(
        f"Reconstructed {len(batch_results)} drawings -> {out_dir} "
        f"(valid={valid_count}/{len(batch_results)}, zero_score_fatal={fatal_count})"
    )

    expected_dims = discover_expected_dims(dataset_dir)
    eval_reports = []
    for pid, svg_path, val in batch_results:
        if not val.valid or val.zero_score_fatal:
            print(f"  [{pid}] VALIDATION ISSUES: {val.errors}", file=sys.stderr)
        ref_svg = dataset_dir / pid / "reference.svg"
        if ref_svg.is_file() and pid in expected_dims:
            w, h = expected_dims[pid]
            rep = evaluate_svg_pair(svg_path, ref_svg, w, h, problem_id=pid)
            eval_reports.append(rep)
            print(
                f"  [{pid}] vec={rep.vector_f1:.4f} sem={rep.semantic_macro_f1:.4f} "
                f"ren={rep.render_f1:.4f} txt={rep.text_f1:.4f} total={rep.total_score:.2f}"
            )

    summary: dict[str, object] = {
        "count": len(batch_results),
        "valid_count": valid_count,
        "zero_score_fatal_count": fatal_count,
    }
    if eval_reports:
        n = len(eval_reports)
        mean_vec = sum(r.vector_f1 for r in eval_reports) / n
        mean_sem = sum(r.semantic_macro_f1 for r in eval_reports) / n
        mean_ren = sum(r.render_f1 for r in eval_reports) / n
        mean_txt = sum(r.text_f1 for r in eval_reports) / n
        mean_tot = sum(r.total_score for r in eval_reports) / n
        print(
            f"MEAN ({n} evaluated, {valid_count}/{len(batch_results)} 0-violation): "
            f"vec={mean_vec:.4f} sem={mean_sem:.4f} ren={mean_ren:.4f} "
            f"txt={mean_txt:.4f} total={mean_tot:.2f}"
        )
        summary.update(
            {
                "evaluated_count": n,
                "mean_vector_f1": round(mean_vec, 6),
                "mean_semantic_macro_f1": round(mean_sem, 6),
                "mean_render_f1": round(mean_ren, 6),
                "mean_text_f1": round(mean_txt, 6),
                "mean_total_score": round(mean_tot, 2),
                "reports": [asdict(r) for r in eval_reports],
            }
        )

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.zip_path:
        exp_count = args.expected_count if args.expected_count is not None else len(batch_results)
        zip_out = build_submission_zip(
            out_dir,
            Path(args.zip_path),
            expected_count=exp_count,
            expected_dims=expected_dims,
        )
        print(f"Packaged flat verified submission ZIP: {zip_out}")

    return 0 if fatal_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
