"""Read-only strict line audit on official_sample. No predictions are saved.

Run with no arguments for a rules-only reconstruction, or supply --pred-dir
to inspect already exported SVGs. Geometry uses the evaluator's cross-class
pre-merge. A merged reference inherits its first segment's class. Glass/wall
scores instead use the evaluator's class-preserving merge (including curves).
The error buckets describe full reference lengths, not independent matches.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from png2svg import evaluator as ev
from png2svg.validator import validate_document

SAMPLES = ROOT / "data" / "official_sample"
CATEGORIES = ("hit", "conflict", "4-8", "8-20", "split", "merge", "partial", "angle", "missing")


def _anchor(e):
    s = e.signature
    return (s.cx, s.cy) if e.kind == "circle" else (s.x1, s.y1)


def match(pred, ref, *, fast=False):
    """Strict maximum-weight assignment with spatial pruning.

    The default keeps the full assignment matrix for identical tie-breaking.
    In fast mode, solve local components for exploratory runs. Both ends within tolerance imply full coverage for straight segments
    (convexity). Curves use the evaluator's sampled coverage directly.
    Caller partitions by semantic first when scoring a class.
    """
    if not pred or not ref:
        return float(not pred and not ref), {}
    anchors = [_anchor(p) for p in pred]
    owners = list(range(len(pred)))
    for i, p in enumerate(pred):
        # E1 also accepts an arc with swapped ends and opposite sweep.
        if p.kind in ("line", "arc"):
            anchors.append((p.signature.x2, p.signature.y2))
            owners.append(i)
    tree = cKDTree(anchors)
    neighbors = tree.query_ball_point([_anchor(r) for r in ref], ev.GEOM_TOLERANCE_PX + 1e-9)
    edges = defaultdict(dict)
    reverse = defaultdict(list)
    for j, indices in enumerate(neighbors):
        for i in sorted({owners[a] for a in indices}):
            p, r = pred[i], ref[j]
            if not ev._strict_pair_compatible(p, r, False):
                continue
            if fast and r.kind == "line":
                pc, rc = p.length, r.length
            else:
                pc, rc, _ = ev._strict_coverage_pair(p, r)
            if min(pc, rc) > 0:
                edges[j][i] = pc, rc
                reverse[i].append(j)

    if fast:
        pairs = _components(edges, reverse)
    else:
        weights = np.zeros((len(pred), len(ref)))
        for j, candidates in edges.items():
            for i, amounts in candidates.items():
                weights[i, j] = -min(amounts)
        ii, jj = linear_sum_assignment(weights)
        pairs = {j: i for i, j in zip(ii.tolist(), jj.tolist()) if weights[i, j] < 0}
    pc = sum(edges[b][a][0] for b, a in pairs.items())
    rc = sum(edges[b][a][1] for b, a in pairs.items())
    return ev._f1(pc / sum(p.length for p in pred), rc / sum(r.length for r in ref)), pairs


def _components(edges, reverse):
    pairs = {}
    seen = set()
    for j in edges:
        if j in seen:
            continue
        rows, cols = set(), [j]
        seen.add(j)
        for col in cols:
            for i in edges[col]:
                if i in rows:
                    continue
                rows.add(i)
                for other in reverse[i]:
                    if other not in seen:
                        seen.add(other)
                        cols.append(other)
        if len(rows) == len(cols) == 1:
            pairs[j] = next(iter(rows))
            continue
        order = sorted(rows)
        cols.sort()
        weights = [[min(edges[b].get(a, (0, 0))) for b in cols] for a in order]
        ii, jj = linear_sum_assignment(weights, maximize=True)
        pairs.update((cols[b], order[a]) for a, b in zip(ii, jj) if weights[a][b])
    return pairs


def endpoints(line):
    return complex(line.x1, line.y1), complex(line.x2, line.y2)


def _blocks(a, b):
    count = max(1, math.ceil(abs(b - a) / 24))
    return {(int(z.real // 32), int(z.imag // 32))
            for z in (a + (b - a) * (k / count) for k in range(count + 1))}


def diagnose(pred, ref, pairs):
    """Look for a close pair, then inspect the projected intervals on each axis.

    For a >20px mismatch with support, distinguish an overlong prediction
    spanning the reference, multiple fragments, and ambiguous partial cover.
    Signed end offsets are positive for overshoot. No reuse in strict hits.
    """
    grid = defaultdict(list)
    points = [endpoints(e.signature) for e in pred]
    for i, (a, b) in enumerate(points):
        for key in _blocks(a, b):
            grid[key].append(i)
    cosine = math.cos(math.radians(15))
    for j, entity in enumerate(ref):
        a, b = endpoints(entity.signature)
        length = entity.length
        if length <= 1e-9:
            continue
        unit = ((b - a) / length).conjugate()
        if j in pairs:
            yield entity, "hit", (pairs[j],), ()
            continue
        possible = set()
        for x, y in _blocks(a, b):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    possible.update(grid[x + dx, y + dy])
        best = (math.inf, -1)
        angle = False
        overlaps = []
        for i in possible:
            p, q = points[i]
            error = max(abs(p - a), abs(q - b))
            if ((q - p) * unit).real < 0:
                error = max(abs(q - a), abs(p - b))
            if abs(((q - p) * unit).real) < cosine * pred[i].length:
                angle |= error <= 4
                continue
            best = min(best, (error, i))
            u, v = (p - a) * unit, (q - a) * unit
            if u.real > v.real:
                u, v = v, u
            left, right = max(0, u.real), min(length, v.real)
            if right <= left:
                continue
            mid = (left + right) / 2
            normal = u.imag + (v.imag - u.imag) * (mid - u.real) / (v.real - u.real)
            if abs(normal) <= 4:
                overlaps.append((left, right, i))
        error, i = best
        if error <= 20:
            kind = "conflict" if error <= 4 + 1e-9 else ("4-8" if error <= 8 else "8-20")
            p, q = points[i]
            if ((q - p) * unit).real < 0:
                p, q = q, p
            yield entity, kind, (i,), (((a - p) * unit).real, ((q - b) * unit).real)
            continue
        if angle:
            kind = "angle"
        elif not overlaps:
            kind = "missing"
        elif any(hi - lo >= 0.85 * length and pred[i].length > length + 4
                 for lo, hi, i in overlaps):
            kind = "merge"
        elif len(overlaps) >= 2:
            kind = "split"
        else:
            kind = "partial"
        yield entity, kind, tuple(i for _, _, i in sorted(overlaps)), ()


def describe(stats, title):
    length = stats["px"]
    pct = " ".join(f"{100 * stats[k] / max(1, length):5.1f}" for k in CATEGORIES)
    print(f"{title:28} {length:9.0f} {pct} {stats['short']:5} {stats['long']:5}")


def audit(pred, ref, title, totals, detail=False):
    p, r = (ev._strict_entities(doc, True) for doc in (pred, ref))
    vector, pairs = match(p, r)
    pl, rl = ([e for e in seq if e.kind == "line"] for seq in (p, r))
    ps, rs = (ev._strict_entities(doc) for doc in (pred, ref))
    scores = {}
    for name in ("glass", "wall"):
        scores[name] = match([e for e in ps if e.semantic == name],
                             [e for e in rs if e.semantic == name])[0]
    print(f"{title} strict={vector:.6f} raw={len(pred.lines)}/{len(ref.lines)} "
          f"lines={len(pl)}/{len(rl)} px={sum(e.length for e in pl):.0f}/{sum(e.length for e in rl):.0f}"
          f" glass={scores['glass']:.5f} wall={scores['wall']:.5f}", flush=True)
    sample = defaultdict(Counter)
    for entity, kind, _, offsets in diagnose(pl, rl, pairs):
        name = entity.semantic or "unlabelled"
        row = sample[name]
        row["px"] += entity.length
        row[kind] += entity.length
        row["short"] += sum(x < -4 for x in offsets)
        row["long"] += sum(x > 4 for x in offsets)
    aggregate = Counter()
    for name, row in sorted(sample.items()):
        if detail:
            describe(row, f"{title}/{name}")
        totals[name].update(row)
        aggregate.update(row)
    describe(aggregate, title)
    totals["ALL"].update(aggregate)
    return vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, help="optional saved predictions named <drawing>.svg")
    parser.add_argument("--detail", action="store_true", help="include per-drawing class breakdown")
    args = parser.parse_args()
    if not args.pred_dir:
        from png2svg.pipeline import PNG2SVGPipeline
        pipeline = PNG2SVGPipeline(enable_primitive_ml=False)
    from PIL import Image
    scores = []
    totals = defaultdict(Counter)
    print("reference lengths in %, short/long count ends outside 4 px on near misses")
    print(f"{'group':28} {'px':>9}", " ".join(f"{c:>5}" for c in CATEGORIES), "short long")
    for path in sorted(SAMPLES.glob("*/reference.svg")):
        folder = path.parent
        with Image.open(next((folder / "input").glob("*.png"))) as image:
            width, height = image.size
        if args.pred_dir:
            svg = args.pred_dir / f"{folder.name}.svg"
        else:
            result = pipeline.reconstruct_problem(folder)
            svg = result.svg_text
        validation, root = validate_document(svg, width, height)
        if validation.zero_score_fatal or root is None:
            raise ValueError(f"Invalid prediction for {folder.name}")
        scores.append(audit(ev._parse_root(root), ev._parse_svg(path), folder.name, totals, args.detail))
    for name, row in sorted(totals.items(), key=lambda pair: -pair[1]["px"]):
        describe(row, name)
    print(f"mean strict vector_f1={np.mean(scores):.6f}")


if __name__ == "__main__":
    main()
