"""End-to-end integration tests for pipeline, flat packager, and CLI."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from PIL import Image

from png2svg.cli import main as cli_main
from png2svg.evaluator import evaluate_svg_pair
from png2svg.packager import build_submission_zip
from png2svg.pipeline import PNG2SVGPipeline
from png2svg.synthetic_dataset import generate_benchmark_dataset
from png2svg.validator import validate_svg


def test_pipeline_e2e_reconstruct_eval_and_package(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    pred_dir = tmp_path / "pred"
    zip_path = tmp_path / "submission.zip"

    prob_dirs = generate_benchmark_dataset(bench_dir, count=4, include_reference=True, seed=7)
    assert len(prob_dirs) == 4

    pipeline = PNG2SVGPipeline()
    reports = []
    expected_dims: dict[str, tuple[int, int]] = {}

    for prob_dir in prob_dirs:
        pid = prob_dir.name
        png_path = prob_dir / "input" / "drawing.png"
        ref_svg = prob_dir / "reference.svg"
        out_svg = pred_dir / f"{pid}.svg"

        with Image.open(png_path) as img:
            w, h = int(img.width), int(img.height)
        expected_dims[pid] = (w, h)

        recon = pipeline.reconstruct_problem(prob_dir, out_svg_path=out_svg)
        assert out_svg.is_file()
        assert recon.context.width == w
        assert recon.context.height == h

        val = validate_svg(out_svg, w, h)
        assert val.zero_score_fatal is False, f"{pid} fatal errors: {val.errors}"
        assert val.valid is True, f"{pid} validation errors: {val.errors}"

        rep = evaluate_svg_pair(out_svg, ref_svg, w, h, problem_id=pid)
        reports.append(rep)
        print(
            f"[E2E {pid}] disc={recon.context.discipline} "
            f"vec={rep.vector_f1:.4f} sem={rep.semantic_macro_f1:.4f} "
            f"ren={rep.render_f1:.4f} txt={rep.text_f1:.4f} total={rep.total_score:.2f} "
            f"time={recon.elapsed_ms:.1f}ms"
        )

    n = len(reports)
    mean_vec = sum(r.vector_f1 for r in reports) / n
    mean_sem = sum(r.semantic_macro_f1 for r in reports) / n
    mean_ren = sum(r.render_f1 for r in reports) / n
    mean_txt = sum(r.text_f1 for r in reports) / n
    mean_tot = sum(r.total_score for r in reports) / n
    print(
        f"[E2E MEAN] vec={mean_vec:.4f} sem={mean_sem:.4f} "
        f"ren={mean_ren:.4f} txt={mean_txt:.4f} total={mean_tot:.2f}"
    )

    built_zip = build_submission_zip(
        pred_dir,
        zip_path,
        expected_count=4,
        expected_dims=expected_dims,
    )
    assert built_zip.is_file()
    with zipfile.ZipFile(built_zip, "r") as zf:
        assert zf.namelist() == ["001.svg", "002.svg", "003.svg", "004.svg"]


def test_cli_generate_batch_evaluate_package(tmp_path: Path) -> None:
    bench_dir = tmp_path / "cli_bench"
    pred_dir = tmp_path / "cli_pred"
    zip_path = tmp_path / "cli_sub.zip"
    eval_json = tmp_path / "cli_eval.json"

    assert (
        cli_main(
            [
                "generate-dataset",
                "--out-dir",
                str(bench_dir),
                "--count",
                "2",
                "--seed",
                "11",
                "--noise",
            ]
        )
        == 0
    )
    assert (bench_dir / "001" / "input" / "drawing.png").is_file()
    assert (bench_dir / "002" / "reference.svg").is_file()

    assert cli_main(["batch", "--dataset", str(bench_dir), "--out-dir", str(pred_dir)]) == 0
    assert (pred_dir / "001.svg").is_file()
    assert (pred_dir / "002.svg").is_file()

    assert (
        cli_main(
            [
                "evaluate",
                "--pred-dir",
                str(pred_dir),
                "--ref-dir",
                str(bench_dir),
                "--json-out",
                str(eval_json),
            ]
        )
        == 0
    )
    assert eval_json.is_file()

    assert (
        cli_main(
            [
                "package",
                "--svg-dir",
                str(pred_dir),
                "--out-zip",
                str(zip_path),
                "--expected-count",
                "2",
                "--dataset",
                str(bench_dir),
            ]
        )
        == 0
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["001.svg", "002.svg"]


def test_packager_rejects_bad_count_and_invalid_svg(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_svgs"
    bad_dir.mkdir()
    (bad_dir / "001.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"></svg>',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        build_submission_zip(bad_dir, tmp_path / "wrong_count.zip", expected_count=2)

    (bad_dir / "002.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
        '<image href="data:image/png;base64,abc"/></svg>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        build_submission_zip(bad_dir, tmp_path / "bad_xml.zip", expected_count=2)
