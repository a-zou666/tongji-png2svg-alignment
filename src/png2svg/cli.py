"""Command-line interface for tongji-png2svg."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluator import evaluate_svg_pair
from .packager import build_submission_zip
from .pipeline import PNG2SVGPipeline, discover_expected_dims, natural_sort_key
from .synthetic_dataset import generate_benchmark_dataset
from .validator import validate_svg


def _resolve_ref_and_dims(ref_dir: Path, pid: str, pred_svg: Path) -> tuple[Path | None, tuple[int, int] | None]:
    """Locate reference SVG and drawing dimensions for a problem ID."""
    nested_ref = ref_dir / pid / "reference.svg"
    flat_ref = ref_dir / f"{pid}.svg"
    ref_svg: Path | None = None
    if nested_ref.is_file():
        ref_svg = nested_ref
    elif flat_ref.is_file():
        ref_svg = flat_ref

    dims: tuple[int, int] | None = None
    png_path = ref_dir / pid / "input" / "drawing.png"
    if png_path.is_file():
        with Image.open(png_path) as img:
            dims = (int(img.width), int(img.height))
    elif ref_svg is not None:
        from lxml import etree

        parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
        root = etree.fromstring(ref_svg.read_bytes(), parser=parser)
        w = root.get("width")
        h = root.get("height")
        if w and h:
            dims = (int(round(float(w))), int(round(float(h))))

    return ref_svg, dims


def _apply_noise_to_dataset(dataset_dir: Path, seed: int) -> None:
    """Apply light realistic Gaussian scan noise to generated drawing PNGs."""
    rng = np.random.default_rng(seed)
    for prob_dir in sorted(dataset_dir.iterdir(), key=lambda p: natural_sort_key(p.name)):
        png_path = prob_dir / "input" / "drawing.png"
        if not png_path.is_file():
            continue
        with Image.open(png_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        noise = rng.normal(0.0, 4.0, size=arr.shape)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(noisy, mode="RGB").save(png_path, format="PNG")


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    pipeline = PNG2SVGPipeline()
    in_path = Path(args.input)
    out_path = Path(args.out) if args.out else in_path.with_suffix(".svg")
    inst_path = Path(args.instruction) if args.instruction else None

    result = pipeline.reconstruct_image(
        image_path=in_path,
        instruction_path_or_text=inst_path,
        problem_id=out_path.stem,
        out_svg_path=out_path,
    )
    val = validate_svg(out_path, result.context.width, result.context.height)
    print(
        f"Reconstructed {in_path} -> {out_path} "
        f"({result.context.width}x{result.context.height}, "
        f"valid={val.valid}, fatal={val.zero_score_fatal}, "
        f"lines={len(result.lines)}, arcs={len(result.arcs)}, "
        f"circles={len(result.circles)}, texts={len(result.texts)}, "
        f"elapsed={result.elapsed_ms:.1f}ms)"
    )
    return 0 if val.valid else 1


def _cmd_batch(args: argparse.Namespace) -> int:
    pipeline = PNG2SVGPipeline()
    results = pipeline.reconstruct_batch(Path(args.dataset), Path(args.out_dir))
    if not results:
        print(f"No valid problems found in {args.dataset}", file=sys.stderr)
        return 1

    all_valid = True
    for pid, svg_path, val in results:
        print(
            f"[{pid}] valid={val.valid} fatal={val.zero_score_fatal} "
            f"primitives={val.counts.get('total', 0)} -> {svg_path}"
        )
        if not val.valid or val.zero_score_fatal:
            all_valid = False
            for err in val.errors:
                print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if all_valid else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pred_dir = Path(args.pred_dir)
    ref_dir = Path(args.ref_dir)
    if not pred_dir.is_dir():
        print(f"Prediction directory not found: {pred_dir}", file=sys.stderr)
        return 1
    if not ref_dir.is_dir():
        print(f"Reference directory not found: {ref_dir}", file=sys.stderr)
        return 1

    pred_files = sorted(
        (p for p in pred_dir.iterdir() if p.is_file() and p.suffix.lower() == ".svg"),
        key=lambda p: natural_sort_key(p.stem),
    )
    if not pred_files:
        print(f"No .svg files found in {pred_dir}", file=sys.stderr)
        return 1

    reports = []
    for pred_svg in pred_files:
        pid = pred_svg.stem
        ref_svg, dims = _resolve_ref_and_dims(ref_dir, pid, pred_svg)
        if ref_svg is None or dims is None:
            print(f"[{pid}] SKIP: missing reference SVG or dimensions", file=sys.stderr)
            continue
        rep = evaluate_svg_pair(pred_svg, ref_svg, dims[0], dims[1], problem_id=pid)
        reports.append(rep)
        print(
            f"[{pid}] valid={rep.valid} vec={rep.vector_f1:.4f} "
            f"sem={rep.semantic_macro_f1:.4f} ren={rep.render_f1:.4f} "
            f"txt={rep.text_f1:.4f} total={rep.total_score:.2f}"
        )

    if not reports:
        print("No problem pairs were evaluated.", file=sys.stderr)
        return 1

    n = len(reports)
    mean_vec = sum(r.vector_f1 for r in reports) / n
    mean_sem = sum(r.semantic_macro_f1 for r in reports) / n
    mean_ren = sum(r.render_f1 for r in reports) / n
    mean_txt = sum(r.text_f1 for r in reports) / n
    mean_tot = sum(r.total_score for r in reports) / n
    valid_count = sum(1 for r in reports if r.valid)

    summary = {
        "count": n,
        "valid_count": valid_count,
        "mean_vector_f1": round(mean_vec, 6),
        "mean_semantic_macro_f1": round(mean_sem, 6),
        "mean_render_f1": round(mean_ren, 6),
        "mean_text_f1": round(mean_txt, 6),
        "mean_total_score": round(mean_tot, 2),
        "reports": [asdict(r) for r in reports],
    }

    print(
        f"MEAN ({n} problems, {valid_count} valid): "
        f"vec={mean_vec:.4f} sem={mean_sem:.4f} ren={mean_ren:.4f} "
        f"txt={mean_txt:.4f} total={mean_tot:.2f}"
    )

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0 if valid_count == n else 1


def _cmd_package(args: argparse.Namespace) -> int:
    svg_dir = Path(args.svg_dir)
    out_zip = Path(args.out_zip)
    if not args.dataset:
        raise ValueError("--dataset is required to verify problem IDs and original PNG dimensions")
    if args.expected_count <= 0:
        raise ValueError("--expected-count must be a positive integer")
    expected_dims = discover_expected_dims(Path(args.dataset))

    built = build_submission_zip(
        svg_dir,
        out_zip,
        expected_count=args.expected_count,
        expected_dims=expected_dims,
    )
    print(f"Packaged and verified flat submission ZIP: {built}")
    return 0


def _cmd_generate_dataset(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    created = generate_benchmark_dataset(
        out_dir=out_dir,
        count=int(args.count),
        include_reference=not bool(args.no_reference),
        seed=int(args.seed),
    )
    if args.noise:
        _apply_noise_to_dataset(out_dir, seed=int(args.seed))
    print(f"Generated {len(created)} benchmark problems in {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="png2svg",
        description="Tongji IAIE / Tianchi 532537 PNG-to-SVG reconstruction CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("reconstruct", help="Reconstruct a single drawing PNG to SVG")
    p_rec.add_argument("--input", required=True, help="Input drawing PNG path")
    p_rec.add_argument("--instruction", default=None, help="Optional instruction.md path")
    p_rec.add_argument("--out", default=None, help="Output SVG path")
    p_rec.set_defaults(func=_cmd_reconstruct)

    p_bat = sub.add_parser("batch", help="Reconstruct all problems in a dataset directory")
    p_bat.add_argument("--dataset", required=True, help="Dataset directory containing <id>/input/drawing.png")
    p_bat.add_argument("--out-dir", required=True, help="Output directory for <id>.svg files")
    p_bat.set_defaults(func=_cmd_batch)

    p_eva = sub.add_parser("evaluate", help="Evaluate predicted SVGs against references")
    p_eva.add_argument("--pred-dir", required=True, help="Directory of predicted <id>.svg files")
    p_eva.add_argument("--ref-dir", required=True, help="Dataset dir (<id>/reference.svg) or flat ref dir")
    p_eva.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    p_eva.set_defaults(func=_cmd_evaluate)

    p_pkg = sub.add_parser("package", help="Package SVGs into a strictly flat submission.zip")
    p_pkg.add_argument("--svg-dir", required=True, help="Directory of reconstructed <id>.svg files")
    p_pkg.add_argument("--out-zip", required=True, help="Output ZIP path")
    p_pkg.add_argument(
        "--expected-count",
        type=int,
        default=20,
        help="Exact positive SVG count (default: 20)",
    )
    p_pkg.add_argument(
        "--dataset",
        default=None,
        help="Required original dataset directory with <id>/input/drawing.png",
    )
    p_pkg.set_defaults(func=_cmd_package)

    p_gen = sub.add_parser("generate-dataset", help="Generate a synthetic CAD benchmark dataset")
    p_gen.add_argument("--out-dir", required=True, help="Output directory for synthetic dataset")
    p_gen.add_argument("--count", type=int, default=10, help="Number of drawings to generate")
    p_gen.add_argument("--no-reference", action="store_true", help="Omit reference.svg files")
    p_gen.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_gen.add_argument("--noise", action="store_true", help="Add light realistic scan noise to PNGs")
    p_gen.set_defaults(func=_cmd_generate_dataset)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
