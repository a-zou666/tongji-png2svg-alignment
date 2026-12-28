"""Out-of-the-box local-vs-platform score alignment workbench for Tianchi 532537.

Computes consistent stratified metrics across archived live anchors, evaluates
low-DOF proxy scales with Leave-One-Out Cross-Validation (LOOCV), enforces an
honest anti-overfitting gate for the 0.10 target, and supports appending new
live anchors or experiment logs.

Usage:
    python scripts/alignment_workbench.py --diagnose
    python scripts/alignment_workbench.py --diagnose --out deliverables/alignment_workbench_report.json
    python scripts/alignment_workbench.py --add-anchor --version W9.3 --live-score 57.10 --triple-eval deliverables/official_sample_w9_3_triple_eval.json
    python scripts/alignment_workbench.py --log-experiment "Tried 1px render + 82/18 blend"
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHORS_PATH = REPO_ROOT / "deliverables" / "live_anchors.json"
DEFAULT_EXPERIMENTS_LOG = REPO_ROOT / "deliverables" / "alignment_experiments.jsonl"

ARCH_IDS = {"001", "002", "003", "004", "005"}
STRUCT_IDS = {"006", "007", "008", "009", "010"}
PRELIM_ARCH_WEIGHT = 0.82
PRELIM_STRUCT_WEIGHT = 0.18

TARGET_MAE = 0.10
TARGET_MAX_ERR = 0.15
MIN_ANCHORS_FOR_CERTIFICATION = 6
UNDERDETERMINED_BLOCKER = "UNDERDETERMINED_N_ANCHORS (<6 real live submissions)"


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    if (base_dir / path).exists():
        return base_dir / path
    return REPO_ROOT / path


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _stratified_mean(rows: list[dict[str, Any]], key: str) -> tuple[float | None, float | None, float | None]:
    arch_vals: list[float] = []
    struct_vals: list[float] = []
    for row in rows:
        rid = str(row.get("id", "")).strip()
        block = row.get(key)
        if not isinstance(block, dict) or "total_score" not in block:
            continue
        score = float(block["total_score"])
        if rid in ARCH_IDS:
            arch_vals.append(score)
        elif rid in STRUCT_IDS:
            struct_vals.append(score)
    arch = float(np.mean(arch_vals)) if arch_vals else None
    struct = float(np.mean(struct_vals)) if struct_vals else None
    weighted = (
        PRELIM_ARCH_WEIGHT * arch + PRELIM_STRUCT_WEIGHT * struct
        if arch is not None and struct is not None
        else None
    )
    return arch, struct, weighted


def _extract_components(block: dict[str, Any] | None) -> dict[str, float | None]:
    if not isinstance(block, dict):
        return {
            "vector_f1": None,
            "semantic_macro_f1": None,
            "render_f1": None,
            "text_f1": None,
        }
    return {
        "vector_f1": float(block["vector_f1"]) if "vector_f1" in block else None,
        "semantic_macro_f1": float(block["semantic_macro_f1"]) if "semantic_macro_f1" in block else None,
        "render_f1": float(block["render_f1"]) if "render_f1" in block else None,
        "text_f1": float(block["text_f1"]) if "text_f1" in block else None,
    }


def extract_anchor_metrics(anchor: dict[str, Any], base_dir: Path, expected_ruler: str) -> dict[str, Any]:
    eval_path = _resolve_path(anchor["triple_eval_json"], base_dir)
    report = _load_json(eval_path)
    rows = list(report.get("rows", []))

    mean_strict = report.get("mean_strict", {})
    mean_official = report.get("mean_official", {})
    reported_ruler = report.get("ruler_version") or mean_strict.get("ruler_version")

    override = anchor.get("verified_e1b_strict")
    if isinstance(override, dict) and override.get("ruler_version") == expected_ruler:
        strict_total = float(override["total_score"])
        arch_strict = float(override["arch_strict"])
        struct_strict = float(override["struct_strict"])
        weighted_strict = float(override["weighted_82_18_strict"])
        strict_components = _extract_components(override)
        strict_ruler = str(override["ruler_version"])
        strict_source = "verified_e1b_strict"
    else:
        strict_total = float(mean_strict["total_score"])
        arch_s, struct_s, weighted_s = _stratified_mean(rows, "strict")
        arch_strict = arch_s
        struct_strict = struct_s
        weighted_strict = weighted_s
        strict_components = _extract_components(mean_strict)
        strict_ruler = str(reported_ruler) if reported_ruler else "untagged-archive"
        strict_source = "triple_eval_json"

    official_total = float(mean_official["total_score"])
    arch_official, struct_official, weighted_official = _stratified_mean(rows, "official")
    official_components = _extract_components(mean_official)

    return {
        "version": str(anchor["version"]),
        "live_score": float(anchor["live_score"]),
        "submitted_at": str(anchor.get("submitted_at", "")),
        "strict_ruler": strict_ruler,
        "strict_source": strict_source,
        "strict_total": round(strict_total, 4),
        "arch_strict": round(arch_strict, 4) if arch_strict is not None else None,
        "struct_strict": round(struct_strict, 4) if struct_strict is not None else None,
        "weighted_82_18_strict": round(weighted_strict, 4) if weighted_strict is not None else None,
        "official_total": round(official_total, 4),
        "arch_official": round(arch_official, 4) if arch_official is not None else None,
        "struct_official": round(struct_official, 4) if struct_official is not None else None,
        "weighted_82_18_official": round(weighted_official, 4) if weighted_official is not None else None,
        "strict_components": strict_components,
        "official_components": official_components,
        "sample_svg_dir": anchor.get("sample_svg_dir"),
        "prelim_svg_dir": anchor.get("prelim_svg_dir"),
        "triple_eval_json": anchor["triple_eval_json"],
        "prelim_health_json": anchor.get("prelim_health_json"),
    }


def _candidate_value(row: dict[str, Any], name: str) -> float | None:
    if name == "strict_total":
        return row["strict_total"]
    if name == "official_total":
        return row["official_total"]
    if name == "weighted_82_18_strict":
        return row["weighted_82_18_strict"]
    if name == "weighted_82_18_official":
        return row["weighted_82_18_official"]
    wo = row["weighted_82_18_official"]
    ws = row["weighted_82_18_strict"]
    if wo is None or ws is None:
        return None
    if name == "blend_85_wo_15_ws":
        return 0.85 * wo + 0.15 * ws
    if name == "blend_75_wo_25_ws":
        return 0.75 * wo + 0.25 * ws
    if name == "blend_50_wo_50_ws":
        return 0.50 * wo + 0.50 * ws
    raise ValueError(f"Unknown candidate scale: {name}")


CANDIDATE_SCALES = (
    "strict_total",
    "official_total",
    "weighted_82_18_strict",
    "weighted_82_18_official",
    "blend_85_wo_15_ws",
    "blend_75_wo_25_ws",
    "blend_50_wo_50_ws",
)


def _loocv_offset(x: np.ndarray, y: np.ndarray, versions: list[str]) -> dict[str, Any]:
    preds = np.zeros_like(y, dtype=np.float64)
    residuals: list[dict[str, Any]] = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        offset = float(np.mean(y[mask] - x[mask]))
        pred = float(x[i] + offset)
        preds[i] = pred
        residuals.append(
            {
                "version": versions[i],
                "live": round(float(y[i]), 4),
                "pred": round(pred, 4),
                "err": round(pred - float(y[i]), 4),
            }
        )
    errs = np.abs(preds - y)
    return {
        "model": "offset_only",
        "dof": 1,
        "loocv_mae": round(float(np.mean(errs)), 4),
        "loocv_max_abs_err": round(float(np.max(errs)), 4),
        "residuals": residuals,
    }


def _loocv_linear(x: np.ndarray, y: np.ndarray, versions: list[str]) -> dict[str, Any] | None:
    if len(y) < 3:
        return None
    preds = np.zeros_like(y, dtype=np.float64)
    residuals: list[dict[str, Any]] = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        xt, yt = x[mask], y[mask]
        x_mean, y_mean = float(np.mean(xt)), float(np.mean(yt))
        dx = xt - x_mean
        denom = float(dx @ dx)
        if denom <= 1e-12:
            pred = y_mean
        else:
            slope = float(dx @ (yt - y_mean)) / denom
            intercept = y_mean - slope * x_mean
            pred = intercept + slope * float(x[i])
        preds[i] = pred
        residuals.append(
            {
                "version": versions[i],
                "live": round(float(y[i]), 4),
                "pred": round(pred, 4),
                "err": round(pred - float(y[i]), 4),
            }
        )
    errs = np.abs(preds - y)
    return {
        "model": "linear_ols",
        "dof": 2,
        "loocv_mae": round(float(np.mean(errs)), 4),
        "loocv_max_abs_err": round(float(np.max(errs)), 4),
        "residuals": residuals,
    }


def _evaluate_scale(name: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ordered = sorted(rows, key=lambda r: (r["live_score"], r["submitted_at"], r["version"]))
    vals: list[float] = []
    ys: list[float] = []
    versions: list[str] = []
    for r in ordered:
        v = _candidate_value(r, name)
        if v is None or not math.isfinite(v):
            return None
        vals.append(float(v))
        ys.append(float(r["live_score"]))
        versions.append(str(r["version"]))

    x = np.asarray(vals, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    monotonic = all(x[i] < x[i + 1] for i in range(len(x) - 1))

    step_conversions: list[dict[str, Any]] = []
    for i in range(len(x) - 1):
        dx = float(x[i + 1] - x[i])
        dy = float(y[i + 1] - y[i])
        step_conversions.append(
            {
                "transition": f"{versions[i]} -> {versions[i + 1]}",
                "delta_local": round(dx, 4),
                "delta_live": round(dy, 4),
                "ratio_live_over_local": round(dy / dx, 4) if abs(dx) > 1e-12 else None,
            }
        )

    offset_res = _loocv_offset(x, y, versions)
    linear_res = _loocv_linear(x, y, versions)
    best_model = offset_res
    if linear_res is not None and linear_res["loocv_mae"] < offset_res["loocv_mae"]:
        best_model = linear_res

    n_anchors = len(y)
    passes_error = (
        monotonic
        and best_model["loocv_mae"] <= TARGET_MAE
        and best_model["loocv_max_abs_err"] <= TARGET_MAX_ERR
    )
    if n_anchors < MIN_ANCHORS_FOR_CERTIFICATION:
        certified = False
        blocker: str | None = UNDERDETERMINED_BLOCKER
    elif not monotonic:
        certified = False
        blocker = "NON_MONOTONIC_ORDERING"
    elif not passes_error:
        certified = False
        blocker = (
            f"ERROR_ABOVE_TARGET (mae={best_model['loocv_mae']:.4f} > {TARGET_MAE:.2f} "
            f"or max={best_model['loocv_max_abs_err']:.4f} > {TARGET_MAX_ERR:.2f})"
        )
    else:
        certified = True
        blocker = None

    return {
        "scale": name,
        "values": [round(float(v), 4) for v in x],
        "monotonic": monotonic,
        "step_conversions": step_conversions,
        "offset_only": offset_res,
        "linear_ols": linear_res,
        "best_model": best_model["model"],
        "best_loocv_mae": best_model["loocv_mae"],
        "best_loocv_max_abs_err": best_model["loocv_max_abs_err"],
        "certified_0_1": certified,
        "certification_blocker": blocker,
    }


def run_diagnosis(anchors_path: Path = DEFAULT_ANCHORS_PATH) -> dict[str, Any]:
    cfg = _load_json(anchors_path)
    expected_ruler = str(cfg.get("ruler_version", "strict-e1b-conservative-v1"))
    base_dir = anchors_path.parent
    raw_anchors = list(cfg.get("anchors", []))
    if not raw_anchors:
        raise ValueError(f"No anchors found in {anchors_path}")

    metrics = [extract_anchor_metrics(a, base_dir, expected_ruler) for a in raw_anchors]
    rulers_seen = sorted({m["strict_ruler"] for m in metrics})
    ruler_consistent = len(rulers_seen) == 1 and rulers_seen[0] == expected_ruler

    candidates: list[dict[str, Any]] = []
    for name in CANDIDATE_SCALES:
        evaluated = _evaluate_scale(name, metrics)
        if evaluated is not None:
            candidates.append(evaluated)
    candidates.sort(key=lambda c: (not c["monotonic"], c["best_loocv_mae"], c["best_loocv_max_abs_err"]))

    best = candidates[0] if candidates else None
    n_anchors = len(metrics)
    certified_any = any(c["certified_0_1"] for c in candidates)
    if n_anchors < MIN_ANCHORS_FOR_CERTIFICATION:
        overall_blocker: str | None = UNDERDETERMINED_BLOCKER
    elif not ruler_consistent:
        overall_blocker = f"MIXED_STRICT_RULER_VERSIONS ({rulers_seen})"
    elif not certified_any:
        overall_blocker = best["certification_blocker"] if best else "NO_VALID_CANDIDATES"
    else:
        overall_blocker = None

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchors_path": str(anchors_path),
        "competition": cfg.get("competition", "Tianchi 532537 PNG2SVG"),
        "expected_ruler_version": expected_ruler,
        "strict_rulers_seen": rulers_seen,
        "ruler_consistent": ruler_consistent,
        "n_anchors": n_anchors,
        "target_mae": TARGET_MAE,
        "target_max_err": TARGET_MAX_ERR,
        "min_anchors_for_certification": MIN_ANCHORS_FOR_CERTIFICATION,
        "certified_0_1": certified_any and ruler_consistent,
        "certification_blocker": overall_blocker,
        "anchors": metrics,
        "candidates": candidates,
        "best_candidate": best["scale"] if best else None,
        "best_loocv_mae": best["best_loocv_mae"] if best else None,
        "best_loocv_max_abs_err": best["best_loocv_max_abs_err"] if best else None,
    }


def _format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"=== Alignment Workbench ({report['competition']}) ===",
        f"Anchors: {report['n_anchors']}  |  Ruler: {report['expected_ruler_version']}  |  Consistent: {report['ruler_consistent']}",
        f"Target: LOOCV MAE <= {report['target_mae']:.2f}, max err <= {report['target_max_err']:.2f}, min anchors >= {report['min_anchors_for_certification']}",
        f"Certified 0.1: {report['certified_0_1']}  |  Blocker: {report['certification_blocker']}",
        "",
        "--- Anchor Metrics ---",
        f"{'Version':<8} {'Live':>7} {'Strict':>8} {'82/18 S':>9} {'Official':>9} {'82/18 O':>9} {'Src':<10}",
    ]
    for a in report["anchors"]:
        ws = f"{a['weighted_82_18_strict']:.3f}" if a["weighted_82_18_strict"] is not None else "n/a"
        wo = f"{a['weighted_82_18_official']:.3f}" if a["weighted_82_18_official"] is not None else "n/a"
        lines.append(
            f"{a['version']:<8} {a['live_score']:>7.2f} {a['strict_total']:>8.3f} {ws:>9} "
            f"{a['official_total']:>9.3f} {wo:>9} {a['strict_source'][:10]:<10}"
        )
    lines.extend(
        [
            "",
            "--- Candidate Proxy Scales (sorted by monotonic, LOOCV MAE) ---",
            f"{'Scale':<24} {'Mono':<5} {'BestModel':<12} {'LOOCV MAE':>10} {'MaxErr':>8} {'Cert0.1':<7}",
        ]
    )
    for c in report["candidates"]:
        lines.append(
            f"{c['scale']:<24} {str(c['monotonic']):<5} {c['best_model']:<12} "
            f"{c['best_loocv_mae']:>10.4f} {c['best_loocv_max_abs_err']:>8.4f} {str(c['certified_0_1']):<7}"
        )
    return "\n".join(lines)


def add_anchor(
    anchors_path: Path,
    *,
    version: str,
    live_score: float,
    triple_eval: str,
    sample_dir: str | None = None,
    prelim_dir: str | None = None,
    prelim_health: str | None = None,
    submitted_at: str | None = None,
) -> dict[str, Any]:
    cfg = _load_json(anchors_path)
    anchors = list(cfg.get("anchors", []))
    if any(str(a.get("version")) == version for a in anchors):
        raise ValueError(f"Anchor version already exists: {version}")
    entry: dict[str, Any] = {
        "version": version,
        "live_score": float(live_score),
        "submitted_at": submitted_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "triple_eval_json": triple_eval,
    }
    if sample_dir:
        entry["sample_svg_dir"] = sample_dir
    if prelim_dir:
        entry["prelim_svg_dir"] = prelim_dir
    if prelim_health:
        entry["prelim_health_json"] = prelim_health
    anchors.append(entry)
    cfg["anchors"] = anchors
    anchors_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def log_experiment(log_path: Path, note: str, report: dict[str, Any]) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "n_anchors": report["n_anchors"],
        "best_candidate": report["best_candidate"],
        "best_loocv_mae": report["best_loocv_mae"],
        "best_loocv_max_abs_err": report["best_loocv_max_abs_err"],
        "certified_0_1": report["certified_0_1"],
        "certification_blocker": report["certification_blocker"],
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tianchi 532537 local-vs-platform score alignment workbench")
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS_PATH)
    parser.add_argument("--diagnose", action="store_true", help="Run LOOCV diagnosis across all anchors")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path for diagnosis report")
    parser.add_argument("--add-anchor", action="store_true", help="Append a new live submission anchor")
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--live-score", type=float, default=None)
    parser.add_argument("--triple-eval", type=str, default=None)
    parser.add_argument("--sample-dir", type=str, default=None)
    parser.add_argument("--prelim-dir", type=str, default=None)
    parser.add_argument("--prelim-health", type=str, default=None)
    parser.add_argument("--submitted-at", type=str, default=None)
    parser.add_argument("--log-experiment", type=str, default=None, help="Append a JSONL experiment log entry")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_EXPERIMENTS_LOG)
    args = parser.parse_args(argv)

    if args.add_anchor:
        if not args.version or args.live_score is None or not args.triple_eval:
            parser.error("--add-anchor requires --version, --live-score, and --triple-eval")
        added = add_anchor(
            args.anchors,
            version=args.version,
            live_score=args.live_score,
            triple_eval=args.triple_eval,
            sample_dir=args.sample_dir,
            prelim_dir=args.prelim_dir,
            prelim_health=args.prelim_health,
            submitted_at=args.submitted_at,
        )
        print(f"Added anchor {added['version']} (live={added['live_score']}) to {args.anchors}")

    report = run_diagnosis(args.anchors)
    if args.log_experiment:
        rec = log_experiment(args.log_path, args.log_experiment, report)
        print(f"Logged experiment to {args.log_path}: best={rec['best_candidate']} mae={rec['best_loocv_mae']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote diagnosis report to {args.out}")

    if args.diagnose or args.add_anchor or (args.out is not None) or not args.log_experiment:
        print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
