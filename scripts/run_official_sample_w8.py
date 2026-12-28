"""Run official_sample reconstruction in rule-only or strict-LODO ML mode."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from png2svg.pipeline import PNG2SVGPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "official_sample")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--enable-ml", action="store_true")
    parser.add_argument("--oof", action="store_true", help="Exclude each drawing id from primitive OOF model")
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids = args.ids if args.ids is not None else sorted(
        path.name for path in args.dataset_dir.iterdir() if path.is_dir()
    )
    t0 = time.perf_counter()
    for pid in ids:
        pdir = args.dataset_dir / pid
        if not pdir.is_dir():
            continue
        out_svg = args.out_dir / f"{pid}.svg"
        oof_id = pid if (args.enable_ml and args.oof) else None
        pipe = PNG2SVGPipeline(oof_exclude_id=oof_id, enable_primitive_ml=args.enable_ml)
        dt0 = time.perf_counter()
        res = pipe.reconstruct_problem(pdir, out_svg_path=out_svg)
        dt = time.perf_counter() - dt0
        print(
            f"[{pid}] {dt:5.1f}s lines={len(res.lines)} arcs={len(res.arcs)} "
            f"circles={len(res.circles)} texts={len(res.texts)}",
            flush=True,
        )
    print(f"DONE {len(ids)} drawings in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
