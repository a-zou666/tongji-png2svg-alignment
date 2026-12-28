from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import alignment_workbench as aw


def _write_synthetic_triple_eval(
    path: Path,
    *,
    strict_arch: float,
    strict_struct: float,
    official_arch: float,
    official_struct: float,
    ruler_version: str = "strict-e1b-conservative-v1",
) -> None:
    rows = []
    for idx in range(1, 11):
        rid = f"{idx:03d}"
        s_val = strict_arch if idx <= 5 else strict_struct
        o_val = official_arch if idx <= 5 else official_struct
        rows.append(
            {
                "id": rid,
                "strict": {"total_score": s_val, "ruler_version": ruler_version},
                "official": {"total_score": o_val},
            }
        )
    payload = {
        "ruler_version": ruler_version,
        "mean_strict": {
            "total_score": (strict_arch + strict_struct) / 2.0,
            "ruler_version": ruler_version,
        },
        "mean_official": {"total_score": (official_arch + official_struct) / 2.0},
        "rows": rows,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_real_four_anchors_diagnosis_is_finite_and_uncertified() -> None:
    report = aw.run_diagnosis(aw.DEFAULT_ANCHORS_PATH)
    assert report["n_anchors"] == 4
    assert report["ruler_consistent"] is True
    assert report["strict_rulers_seen"] == ["strict-e1b-conservative-v1"]
    assert report["certified_0_1"] is False
    assert report["certification_blocker"] == aw.UNDERDETERMINED_BLOCKER
    assert report["candidates"]
    for c in report["candidates"]:
        assert math.isfinite(c["best_loocv_mae"])
        assert math.isfinite(c["best_loocv_max_abs_err"])
        assert c["certified_0_1"] is False
        assert c["certification_blocker"] == aw.UNDERDETERMINED_BLOCKER


def test_synthetic_four_anchors_exact_linear_still_blocked(tmp_path: Path) -> None:
    anchors = []
    for i in range(4):
        p = tmp_path / f"v{i}.json"
        score = 50.0 + i * 2.0
        _write_synthetic_triple_eval(
            p,
            strict_arch=score + 5.0,
            strict_struct=score + 5.0,
            official_arch=score + 20.0,
            official_struct=score + 20.0,
        )
        anchors.append(
            {
                "version": f"V{i}",
                "live_score": score,
                "submitted_at": f"2026-12-2{i} 10:00:00",
                "triple_eval_json": p.name,
            }
        )
    cfg = tmp_path / "anchors.json"
    cfg.write_text(
        json.dumps({"ruler_version": "strict-e1b-conservative-v1", "anchors": anchors}),
        encoding="utf-8",
    )
    report = aw.run_diagnosis(cfg)
    assert report["best_loocv_mae"] == 0.0
    assert report["certified_0_1"] is False
    assert report["certification_blocker"] == aw.UNDERDETERMINED_BLOCKER


def test_synthetic_six_anchors_exact_linear_passes_gate(tmp_path: Path) -> None:
    anchors = []
    for i in range(6):
        p = tmp_path / f"v{i}.json"
        live = 52.0 + i * 1.5
        _write_synthetic_triple_eval(
            p,
            strict_arch=live + 8.0,
            strict_struct=live + 4.0,
            official_arch=live + 30.0,
            official_struct=live + 28.0,
        )
        anchors.append(
            {
                "version": f"V{i}",
                "live_score": live,
                "submitted_at": f"2026-12-2{i} 10:00:00",
                "triple_eval_json": p.name,
            }
        )
    cfg = tmp_path / "anchors.json"
    cfg.write_text(
        json.dumps({"ruler_version": "strict-e1b-conservative-v1", "anchors": anchors}),
        encoding="utf-8",
    )
    report = aw.run_diagnosis(cfg)
    assert report["n_anchors"] == 6
    assert report["certified_0_1"] is True
    assert report["best_loocv_mae"] <= aw.TARGET_MAE
    assert report["certification_blocker"] is None


def test_add_anchor_cli_round_trip(tmp_path: Path) -> None:
    p1 = tmp_path / "v1.json"
    p2 = tmp_path / "v2.json"
    _write_synthetic_triple_eval(p1, strict_arch=60, strict_struct=58, official_arch=85, official_struct=83)
    _write_synthetic_triple_eval(p2, strict_arch=62, strict_struct=60, official_arch=87, official_struct=85)
    cfg = tmp_path / "anchors.json"
    cfg.write_text(
        json.dumps(
            {
                "ruler_version": "strict-e1b-conservative-v1",
                "anchors": [
                    {
                        "version": "V1",
                        "live_score": 54.0,
                        "submitted_at": "2026-12-27 10:00:00",
                        "triple_eval_json": p1.name,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    rc = aw.main(
        [
            "--anchors",
            str(cfg),
            "--add-anchor",
            "--version",
            "V2",
            "--live-score",
            "55.0",
            "--triple-eval",
            p2.name,
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert [a["version"] for a in saved["anchors"]] == ["V1", "V2"]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_anchors"] == 2
    assert report["certified_0_1"] is False
