"""Air-gapped intranet semifinal runner for Tianchi 532537.

Environment variables (no secrets hardcoded; zero internet access required):
  PNG2SVG_VLM_API_BASE    Optional intranet OpenAI-compatible VLM endpoint URL
  PNG2SVG_VLM_API_KEY     Optional API key for the intranet VLM endpoint
  PNG2SVG_VLM_MODEL       Optional VLM model name (default: qwen2.5-vl-72b-instruct)
  PNG2SVG_INPUT_DIR       Input dataset directory containing <id>/input/drawing.png
  PNG2SVG_OUTPUT_DIR      Output directory for reconstructed <id>.svg files
  PNG2SVG_ZIP_PATH        Optional output path for flat verified submission.zip
  PNG2SVG_EXPECTED_COUNT  Optional exact SVG count check when packaging ZIP
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from png2svg.contracts import IntranetVLMConfig
from png2svg.packager import build_submission_zip
from png2svg.pipeline import PNG2SVGPipeline, discover_expected_dims


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return int(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run tongji-png2svg inside an air-gapped intranet semifinal environment."
    )
    parser.add_argument("--input-dir", default=os.environ.get("PNG2SVG_INPUT_DIR", ""))
    parser.add_argument("--output-dir", default=os.environ.get("PNG2SVG_OUTPUT_DIR", ""))
    parser.add_argument("--zip", dest="zip_path", default=os.environ.get("PNG2SVG_ZIP_PATH", ""))
    parser.add_argument("--expected-count", type=int, default=_env_int("PNG2SVG_EXPECTED_COUNT"))
    args = parser.parse_args(argv)

    if not args.input_dir or not args.output_dir:
        print(
            "ERROR: Provide PNG2SVG_INPUT_DIR and PNG2SVG_OUTPUT_DIR (or --input-dir / --output-dir).",
            file=sys.stderr,
        )
        return 1

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    api_base = os.environ.get("PNG2SVG_VLM_API_BASE", "").strip()
    api_key = os.environ.get("PNG2SVG_VLM_API_KEY", "").strip()
    model_name = os.environ.get("PNG2SVG_VLM_MODEL", "qwen2.5-vl-72b-instruct").strip() or "qwen2.5-vl-72b-instruct"

    vlm_config = IntranetVLMConfig(
        enabled=bool(api_base),
        api_base=api_base,
        api_key=api_key,
        model_name=model_name,
    )
    if vlm_config.enabled:
        print(f"Intranet VLM enabled (model={vlm_config.model_name}, endpoint configured).")
    else:
        print("Intranet VLM disabled (PNG2SVG_VLM_API_BASE unset); running deterministic offline pipeline.")

    pipeline = PNG2SVGPipeline(vlm_config=vlm_config)
    results = pipeline.reconstruct_batch(input_dir, output_dir)
    if not results:
        print(f"No valid problem directories found in {input_dir}", file=sys.stderr)
        return 1

    valid_count = sum(1 for _, _, val in results if val.valid and not val.zero_score_fatal)
    fatal_count = sum(1 for _, _, val in results if val.zero_score_fatal)
    print(
        f"Completed {len(results)} drawings -> {output_dir} "
        f"(valid={valid_count}/{len(results)}, zero_score_fatal={fatal_count})"
    )

    for pid, _, val in results:
        if not val.valid or val.zero_score_fatal:
            print(f"  [{pid}] WARNING/ERROR: {val.errors}", file=sys.stderr)

    if args.zip_path:
        expected_dims = discover_expected_dims(input_dir)
        exp_count = args.expected_count if args.expected_count is not None else len(results)
        zip_out = build_submission_zip(
            output_dir,
            Path(args.zip_path),
            expected_count=exp_count,
            expected_dims=expected_dims,
        )
        print(f"Packaged flat verified submission ZIP: {zip_out}")

    return 0 if fatal_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
