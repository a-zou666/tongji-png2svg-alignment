"""Render semantic overlay PNGs and strictly audit preliminary 20 SVG submission package."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from png2svg.contracts import VALID_SEMANTIC_NAMES
from png2svg.evaluator import sample_arc_points
from png2svg.packager import build_submission_zip, verify_submission_zip
from png2svg.pipeline import discover_expected_dims

COLORS: dict[str, tuple[int, int, int]] = {
    "wall": (220, 40, 40),
    "glass": (0, 180, 220),
    "single_leaf_door": (235, 140, 0),
    "double_leaf_door": (195, 95, 0),
    "unequal_leaf_double_door": (180, 70, 0),
    "other_door": (160, 0, 200),
    "stairs": (35, 165, 55),
    "elevator": (255, 0, 140),
    "sink": (0, 120, 210),
    "urinal": (0, 80, 180),
    "toilet": (0, 50, 150),
    "bathtub": (70, 175, 255),
    "squat_toilet": (20, 100, 170),
    "other_plumbing_fixture": (50, 140, 200),
    "drain": (0, 160, 120),
    "table": (150, 95, 45),
    "chair": (195, 140, 70),
    "bed": (125, 60, 165),
    "sofa": (80, 130, 60),
    "parking_space": (255, 60, 180),
    "concrete_column": (140, 0, 210),
    "steel_column": (90, 0, 160),
    "concrete_beam": (245, 115, 0),
    "steel_beam": (205, 60, 0),
    "foundation": (110, 70, 30),
    "pile": (80, 45, 20),
    "rebar": (0, 135, 95),
    "opening": (210, 180, 0),
    "grid": (120, 120, 220),
    "annotation": (150, 150, 150),
}

ARC_RE = re.compile(
    r"^\s*M\s*([-\d.eE+]+)[,\s]+([-\d.eE+]+)\s*A\s*([-\d.eE+]+)[,\s]+([-\d.eE+]+)"
    r"[,\s]+([-\d.eE+]+)[,\s]+([01])[,\s]+([01])[,\s]+([-\d.eE+]+)[,\s]+([-\d.eE+]+)\s*$"
)


def _render_overlay(png_path: Path, svg_path: Path, out_png: Path, max_dim: int = 1600) -> dict[str, object]:
    base = Image.open(png_path).convert("RGB")
    w, h = base.size
    scale = min(1.0, max_dim / max(w, h))
    rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    # Fade background PNG slightly so semantic vectors pop cleanly
    bg = Image.blend(Image.new("RGB", (rw, rh), (255, 255, 255)), base.resize((rw, rh), Image.BILINEAR), 0.35)
    draw = ImageDraw.Draw(bg)

    root = etree.parse(str(svg_path)).getroot()
    sw_counts: Counter[str] = Counter()
    sem_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    bad_semantics: list[str] = []
    bad_arcs = 0

    for el in root.iter():
        tag = el.tag.split("}")[-1] if isinstance(el.tag, str) else ""
        if tag not in {"line", "path", "circle"}:
            continue
        tag_counts[tag] += 1
        sw = el.get("stroke-width")
        sw_counts[str(sw)] += 1
        sem = el.get("data-semantic-name")
        if sem:
            if sem not in VALID_SEMANTIC_NAMES:
                bad_semantics.append(sem)
            sem_counts[sem] += 1
        color = COLORS.get(sem, (50, 50, 50)) if sem else (190, 190, 190)
        lw = 2 if sem and sem not in {"annotation", "grid"} else 1
        if tag == "line":
            x1, y1 = float(el.get("x1", 0)) * scale, float(el.get("y1", 0)) * scale
            x2, y2 = float(el.get("x2", 0)) * scale, float(el.get("y2", 0)) * scale
            draw.line([(x1, y1), (x2, y2)], fill=color, width=lw)
        elif tag == "circle":
            cx, cy, r = float(el.get("cx", 0)) * scale, float(el.get("cy", 0)) * scale, float(el.get("r", 0)) * scale
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=lw)
        elif tag == "path":
            d = el.get("d", "")
            m = ARC_RE.match(d)
            if not m:
                bad_arcs += 1
                continue
            x1, y1, rx, ry, rot, la, swf, x2, y2 = (float(g) for g in m.groups())
            chord = math.hypot(x2 - x1, y2 - y1)
            if rx < 0.5 * chord - 1e-6:
                bad_arcs += 1
            pts = sample_arc_points(x1, y1, rx, int(la), int(swf), x2, y2, max(1.0, 2.0 / max(scale, 0.1)))
            if len(pts) >= 2:
                draw.line([(float(px) * scale, float(py) * scale) for px, py in pts], fill=color, width=lw)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    bg.save(out_png)
    return {
        "counts": dict(tag_counts),
        "stroke_widths": dict(sw_counts),
        "semantics": dict(sem_counts),
        "bad_semantics": bad_semantics,
        "bad_arcs": bad_arcs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "official_prelim_test")
    parser.add_argument("--svg-dir", type=Path, required=True)
    parser.add_argument("--overlay-dir", type=Path, required=True)
    parser.add_argument("--zip-out", type=Path, default=REPO_ROOT / "deliverables" / "tianchi_532537_official_submission.zip")
    parser.add_argument("--zip-copy", type=Path, default=REPO_ROOT / "deliverables" / "submission.zip")
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    dims = discover_expected_dims(args.dataset)
    stats = {}
    total_bad_arcs = 0
    total_bad_sems = 0
    non_150 = 0
    for pid in sorted(dims):
        png_path = args.dataset / pid / "input" / "drawing.png"
        svg_path = args.svg_dir / f"{pid}.svg"
        if not svg_path.exists():
            raise FileNotFoundError(f"Missing SVG: {svg_path}")
        info = _render_overlay(png_path, svg_path, args.overlay_dir / f"{pid}.png")
        stats[pid] = info
        total_bad_arcs += info["bad_arcs"]
        total_bad_sems += len(info["bad_semantics"])
        non_150 += sum(v for k, v in info["stroke_widths"].items() if k != "1.50")
        top_sem = ", ".join(f"{k}:{v}" for k, v in sorted(info["semantics"].items(), key=lambda kv: -kv[1])[:8])
        print(f"[{pid}] tags={info['counts']} bad_arc={info['bad_arcs']} sw_non150={sum(v for k,v in info['stroke_widths'].items() if k!='1.50')} | {top_sem}", flush=True)

    build_submission_zip(args.svg_dir, args.zip_out, expected_count=20, expected_dims=dims)
    build_submission_zip(args.svg_dir, args.zip_copy, expected_count=20, expected_dims=dims)
    ids_primary = verify_submission_zip(args.zip_out, expected_count=20, expected_dims=dims)
    zip_bytes = args.zip_out.stat().st_size
    with zipfile.ZipFile(args.zip_out, "r") as zf:
        names = zf.namelist()
    summary = {
        "zip_path": str(args.zip_out),
        "zip_bytes": zip_bytes,
        "zip_mb": round(zip_bytes / (1024 * 1024), 3),
        "flat_entries_count": len(names),
        "verified_ids": ids_primary,
        "total_bad_arcs": total_bad_arcs,
        "total_bad_semantics": total_bad_sems,
        "total_non_150_stroke_widths": non_150,
        "per_drawing": stats,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ZIP OK: {args.zip_out} ({summary['zip_mb']:.2f} MB, {len(names)} flat SVGs, bad_arcs={total_bad_arcs}, bad_sems={total_bad_sems}, non150={non_150})")


if __name__ == "__main__":
    main()
