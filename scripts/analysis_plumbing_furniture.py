"""Read-only fixture audit. Run from the repository with Python 3 and scipy.

Distances in drawing pixels. A component joins same-class strokes within one
pixel. Nesting tests the entire inner component against an outer convex hull,
so concave open shapes can overestimate nesting. Distances use the centre of
the outer bounding box, sampled wall ink and transformed text glyph origins.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from png2svg import evaluator as ev

CLASSES = (
    "sink",
    "bathtub",
    "squat_toilet",
    "urinal",
    "toilet",
    "other_plumbing_fixture",
    "bed",
    "sofa",
    "table",
    "chair",
)


def samples(p):
    if hasattr(p, "cx"):
        return ev.sample_circle_points(p.cx, p.cy, p.r, 0.75)
    if hasattr(p, "sweep"):
        return ev.sample_arc_points(
            p.x1, p.y1, p.r, p.large_arc, p.sweep, p.x2, p.y2, 0.75
        )
    return ev.sample_line_points(p.x1, p.y1, p.x2, p.y2, 0.75)


def groups(parts):
    """Join touched strokes first, then assign disjoint details to enclosing rims."""
    paths = [samples(p) for p in parts]
    points = np.vstack(paths)
    idx = np.repeat(np.arange(len(parts)), list(map(len, paths)))
    parent = list(range(len(parts)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = cKDTree(points).query_pairs(1.0, output_type="ndarray")
    for a, b in set(map(tuple, idx[pairs].tolist())):
        parent[root(a)] = root(b)
    components = defaultdict(list)
    for i in range(len(parts)):
        components[root(i)].append(i)
    clouds = {k: np.vstack([paths[i] for i in ids]) for k, ids in components.items()}
    lo = np.array([p.min(0) for p in clouds.values()])
    hi = np.array([p.max(0) for p in clouds.values()])
    keys = list(clouds)
    for n, k in enumerate(keys):
        q = clouds[k]
        enclosed = np.flatnonzero(((lo > lo[n]) & (hi < hi[n])).all(1))
        if not len(enclosed) or np.linalg.matrix_rank(q - q.mean(0)) < 2:
            continue
        planes = ConvexHull(q).equations
        for j in enclosed:
            v = keys[j]
            if (clouds[v] @ planes[:, :2].T + planes[:, 2]).max() < 1e-6:
                parent[root(v)] = root(k)
    for k in keys:
        if root(k) == k:
            ids = [i for j in keys if root(j) == k for i in components[j]]
            p = np.vstack([paths[i] for i in ids])
            yield (
                (p.min(0) + p.max(0)) / 2,
                np.ptp(p, axis=0),
                [parts[i] for i in ids],
                (sum(root(j) == k for j in keys) - 1),
            )


def counts(parts):
    return tuple(sum(hasattr(p, attr) for p in parts) for attr in ("sweep", "cx"))


def quantiles(data):
    return np.round(np.percentile(data, [10, 50, 90]), 2).tolist() if data else []


def analyse(details=False):
    stats = {name: defaultdict(list) for name in CLASSES}
    examples = {}
    for ref in sorted((ROOT / "data/official_sample").glob("*/reference.svg")):
        svg = ev._parse_svg(ref)
        by_class = defaultdict(list)
        for p in (*svg.lines, *svg.arcs, *svg.circles):
            by_class[p.semantic].append(p)
        wall = [samples(p) for p in by_class["wall"]]
        glyphs = [(g.x, g.y) for line in svg.texts for g in line]
        trees = {
            "wall": cKDTree(np.vstack(wall)) if wall else None,
            "text": cKDTree(glyphs) if glyphs else None,
        }
        for name, s in stats.items():
            parts = by_class[name]
            if not parts:
                continue
            s["sheets"].append(counts(parts))
            for p in parts:
                if hasattr(p, "cx"):
                    s["circle"].append(p.r)
                elif hasattr(p, "sweep"):
                    s["arc"].append(p.r)
                    geo = ev._strict_arc_geometry(p)
                    if geo:
                        s["sweep"].append(math.degrees(geo[-1]))
                else:
                    s["line"].append(1)
            for c, dims, group, nested in groups(parts):
                a, o = counts(group)
                s["clusters"].append((len(group) - a - o, a, o, nested))
                if not a + o:
                    continue
                for key, tree in trees.items():
                    if tree is not None:
                        s[key].append(tree.query(c)[0])
                examples.setdefault((name, a, o), (c, dims, group))
    for name, s in stats.items():
        print(
            name,
            "sheets",
            len(s["sheets"]),
            "L/A/C",
            *(len(s[k]) for k in ("line", "arc", "circle")),
        )
        print(
            "  p10/50/90",
            {k: quantiles(s[k]) for k in ("arc", "sweep", "circle", "wall", "text")},
        )
        print(
            "  (lines, arcs, circles, nested) x frequency",
            Counter(s["clusters"]).most_common(8),
        )
        if details:
            for (label, a, o), (c, dims, group) in examples.items():
                if label != name:
                    continue
                print("  extent", dims.round(2), "arcs", a, "circles", o)
                for p in group:
                    xy = samples(p)
                    print(
                        "   ",
                        "C"
                        if hasattr(p, "cx")
                        else "A"
                        if hasattr(p, "sweep")
                        else "L",
                        np.round([p.cx, p.cy] - c, 2)
                        if hasattr(p, "cx")
                        else (xy[[0, -1]] - c).round(2).ravel(),
                        round(getattr(p, "r", 0), 2),
                        getattr(p, "large_arc", ""),
                        getattr(p, "sweep", ""),
                    )


def score_samples():
    """Run the local rules pipeline and E1 strict matching on official_sample only.

    Per-class means exclude sheets on which both sides are absent. Arc and
    circle counts are raw SVG elements, before the strict entity merge.
    """
    from png2svg.pipeline import PNG2SVGPipeline
    from png2svg.validator import validate_document

    pipeline = PNG2SVGPipeline(enable_primitive_ml=False)
    scores = defaultdict(list)
    raw = defaultdict(Counter)
    merged = defaultdict(Counter)
    for i, ref in enumerate(sorted((ROOT / "data/official_sample").glob("*/reference.svg")), 1):
        result = pipeline.reconstruct_problem(ref.parent)
        ctx = result.context
        validation, root = validate_document(result.svg_text, ctx.width, ctx.height)
        if not validation.valid or root is None:
            raise ValueError(f"Invalid drawing at position {i}")
        pred, truth = ev._parse_root(root), ev._parse_svg(ref)
        for key, parsed in (("pred", pred), ("ref", truth)):
            for kind in ("arcs", "circles"):
                for p in getattr(parsed, kind):
                    raw[p.semantic][key, kind] += 1
                    raw["total"][key, kind] += 1
        pg, rg = (ev._strict_entities(s, ignore_semantic=True) for s in (pred, truth))
        vector = ev._strict_match_f1(pg, rg, check_semantic=False)
        scores["vector"].append(vector)
        for kind in ("arc", "circle"):
            a = [e for e in pg if e.kind == kind]
            b = [e for e in rg if e.kind == kind]
            merged[kind].update(pred=len(a), ref=len(b))
            if a or b:
                scores[kind].append(ev._strict_match_f1(a, b, check_semantic=False))
        ps, rs = (ev._strict_entities(s) for s in (pred, truth))
        detail = {}
        for name in CLASSES:
            p = [e for e in ps if e.semantic == name]
            r = [e for e in rs if e.semantic == name]
            if not p and not r:
                continue
            value = ev._strict_match_f1(p, r)
            scores[name].append(value)
            detail[name] = round(value, 6)
            for kind in ("circle", "arc"):
                a = [e for e in p if e.kind == kind]
                b = [e for e in r if e.kind == kind]
                if a or b:
                    scores[name, kind].append(ev._strict_match_f1(a, b))
        print(i, f"vector={vector:.8f}", detail, flush=True)
    if not scores["vector"]:
        raise ValueError("Missing official_sample references")
    print("mean strict vector_f1", round(np.mean(scores["vector"]), 8))
    for kind, row in merged.items():
        mean = np.mean(scores[kind]) if scores[kind] else None
        print(f"strict geometry {kind} {row['pred']}/{row['ref']} F1={mean}")
    print("class  sheets  strict  arc_F1  circle_F1  raw_arcs(pred/ref)  raw_circles(pred/ref)")
    for name in CLASSES:
        row = raw[name]
        means = [f"{np.mean(scores[k]):.6f}" if scores[k] else "-"
                 for k in (name, (name, "arc"), (name, "circle"))]
        pairs = [f"{row['pred', k]}/{row['ref', k]}" for k in ("arcs", "circles")]
        print(name, len(scores[name]), *means, *pairs)
    for key in (None, "total"):
        row = raw[key]
        print(key, "raw SVG", *(f"{k}={row['pred', k]}/{row['ref', k]}" for k in ("arcs", "circles")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="print relative coordinates by shape"
    )
    parser.add_argument("--score", action="store_true", help="run current strict matching on rules output")
    args = parser.parse_args()
    if args.score:
        score_samples()
    else:
        analyse(args.details)
