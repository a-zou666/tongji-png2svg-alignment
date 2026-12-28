"""Regression coverage for CLI exit codes and pipeline input sanitization."""

import json
import math
from zipfile import ZipFile

import pytest
from PIL import Image, ImageDraw

from png2svg.cli import main
from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.pipeline import PNG2SVGPipeline, _sanitize_primitives, natural_sort_key
from png2svg.validator import validate_svg

_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="60" viewBox="0 0 80 60">'
    '<line x1="2" y1="5" x2="50" y2="5" stroke="black" stroke-width="1.50"/></svg>'
)


def test_natural_sort_compares_each_number_and_preserves_equivalent_ids():
    names = ["A10", "a2B11", "10", "A02b3", "2", "a2B03", "", "A2"]
    assert sorted(names, key=natural_sort_key) == [
        "",
        "2",
        "10",
        "A2",
        "A02b3",
        "a2B03",
        "a2B11",
        "A10",
    ]
    assert natural_sort_key("a2B03") == natural_sort_key("A02b3")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_geometry_is_dropped_without_losing_valid_neighbors(bad):
    line = LinePrimitive(1, 2, 30, 4)
    arc = ArcPrimitive(0, 5, 5, 5, 0, 1, 5, 0)
    circle = CirclePrimitive(20, 10, 3)
    text = TextPrimitive(8, 9, "A", 12)

    clean = _sanitize_primitives(
        [LinePrimitive(1, 2, bad, 4), line],
        [
            ArcPrimitive(bad, 5, 5, 5, 0, 1, 5, 0),
            arc,
            ArcPrimitive(0, 5, bad, bad, 0, 1, 5, 0),
        ],
        [CirclePrimitive(20, bad, 3), circle, CirclePrimitive(20, 10, bad)],
        [TextPrimitive(bad, 9, "X", 12), text, TextPrimitive(8, 9, "Y", bad)],
        width=80,
        height=60,
    )
    assert clean == ([line], [arc], [circle], [text])


def test_line_clipping_preserves_direction_and_drops_collapsed_segments():
    source = LinePrimitive(
        95, -3, -7, 75, semantic="wall", stroke_width=0.01, is_dashed=True
    )
    inputs = [source, LinePrimitive(-9, 2, -1, 2), LinePrimitive(0, 0, 0.009, 0)]
    lines, _, _, _ = _sanitize_primitives(inputs, [], [], [], 80, 60)
    assert lines == [
        LinePrimitive(80, 0, 0, 60, semantic="wall", stroke_width=0.1, is_dashed=True)
    ]
    assert (source.x1, source.y1, source.x2, source.y2) == (95, -3, -7, 75)


def test_nonpositive_canvas_uses_unit_bounds_and_keeps_minimum_length():
    line = LinePrimitive(0, 0, 0.01, 0, stroke_width=math.inf, confidence=math.nan)
    lines, _, circles, _ = _sanitize_primitives(
        [line], [], [CirclePrimitive(3, 4, 0.5)], [], width=0, height=-2
    )
    assert lines == [LinePrimitive(0, 0, 0.01, 0)]
    assert circles == [CirclePrimitive(1, 1, 0.5)]


def test_arc_radius_uses_clipped_chord_and_rejects_degenerate_arcs():
    arcs = [
        ArcPrimitive(-8, -10, 2, 2, 1, 0, 100, 90, cx=math.nan, cy=math.inf),
        ArcPrimitive(85, 8, 5, 5, 0, 1, 90, 8),
        ArcPrimitive(0, 0, 0, 0, 0, 1, 5, 5),
    ]
    _, clean, _, _ = _sanitize_primitives([], arcs, [], [], 80, 60)
    (arc,) = clean
    assert (arc.x1, arc.y1, arc.x2, arc.y2) == (0, 0, 80, 60)
    assert arc.rx == arc.ry == pytest.approx(50.01)
    assert (arc.large_arc, arc.sweep, arc.cx, arc.cy) == (1, 0, 0, 0)


def test_circle_clamps_center_and_cleans_metadata_without_resizing():
    circles = [
        CirclePrimitive(
            -5,
            66,
            7,
            semantic="unknown-class",
            confidence=math.nan,
            stroke_width=-1,
            ink_width=math.inf,
        ),
        CirclePrimitive(10, 10, -2),
        CirclePrimitive(10, 10, 0.01),
    ]
    _, _, clean, _ = _sanitize_primitives([], [], circles, [], 80, 60)
    assert clean == [CirclePrimitive(0, 60, 7)]


def test_text_clipping_removes_xml_controls_and_repairs_rotation():
    texts = [
        TextPrimitive(
            81,
            -1,
            "A\x00轴",
            0,
            rotate_deg=math.inf,
            rotate_cx=math.nan,
            rotate_cy=12,
            confidence=-math.inf,
            glyph_placements=(("轴", -1, 75, -2, math.nan),),
        ),
        TextPrimitive(0, 0, " \t\uffff", 10),
    ]
    _, _, _, clean = _sanitize_primitives([], [], [], texts, 80, 60)
    assert clean == [
        TextPrimitive(
            80, 0, "A轴", 1, rotate_cy=12, glyph_placements=(("轴", 0, 60, 1, 0),)
        )
    ]


@pytest.mark.parametrize(
    ("argv", "offending_arg"),
    [
        ([], "command"),
        (["reconstruct"], "--input"),
        (["batch", "--dataset", "drawings"], "--out-dir"),
        (["evaluate", "--pred-dir", "pred"], "--ref-dir"),
        (
            [
                "package",
                "--svg-dir",
                "pred",
                "--out-zip",
                "out.zip",
                "--expected-count",
                "1.5",
            ],
            "--expected-count",
        ),
        (["generate-dataset", "--out-dir", "bench", "--count", "many"], "--count"),
        (["generate-dataset", "--out-dir", "bench", "--seed", "1.2"], "--seed"),
    ],
)
def test_cli_rejects_invalid_arguments_before_dispatch(
    argv, offending_arg, capsys, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert offending_arg in captured.err.splitlines()[-1]
    assert not list(tmp_path.iterdir())


def test_missing_image_raises_in_pipeline_but_cli_reports_failure(tmp_path, capsys):
    missing = tmp_path / "absent.png"
    with pytest.raises(FileNotFoundError, match="Input drawing PNG not found"):
        PNG2SVGPipeline().reconstruct_image(missing)

    assert main(["reconstruct", "--input", str(missing)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert f"ERROR: Input drawing PNG not found: {missing}" in captured.err
    assert not missing.with_suffix(".svg").exists()


def test_batch_with_no_drawings_is_not_a_success(tmp_path, capsys):
    dataset = tmp_path / "drawings"
    (dataset / "incomplete" / "input").mkdir(parents=True)
    output = tmp_path / "out"
    assert main(["batch", "--dataset", str(dataset), "--out-dir", str(output)]) == 1
    assert "No valid problems found" in capsys.readouterr().err
    assert not list(output.glob("*.svg"))


def test_batch_reconstructs_only_drawing_pngs_in_natural_order(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("PNG2SVG_DISABLE_WINRT_OCR", "1")
    monkeypatch.setenv("PNG2SVG_DISABLE_NEURAL", "1")
    dataset = tmp_path / "drawings"
    output = tmp_path / "out"
    for name in ("sheet10", "sheet2"):
        folder = dataset / name / "input"
        folder.mkdir(parents=True)
        image = Image.new("RGB", (160, 96), "white")
        ImageDraw.Draw(image).line((16, 48, 144, 48), fill="black", width=2)
        image.save(folder / "drawing.png")
    (dataset / "sheet3").mkdir()

    assert main(["batch", "--dataset", str(dataset), "--out-dir", str(output)]) == 0
    reports = capsys.readouterr().out.splitlines()
    assert [report.split()[0] for report in reports] == ["[sheet2]", "[sheet10]"]
    assert {path.name for path in output.iterdir()} == {"sheet2.svg", "sheet10.svg"}
    for path in output.glob("*.svg"):
        validation = validate_svg(path, 160, 96)
        assert validation.valid, validation.errors
        assert validation.counts["line"] > 0


@pytest.fixture
def evaluation(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    report = tmp_path / "reports" / "summary.json"
    args = [
        "evaluate",
        "--pred-dir",
        str(tmp_path),
        "--ref-dir",
        str(refs),
        "--json-out",
        str(report),
    ]
    return args, refs, report


def test_evaluate_skips_unpaired_predictions_without_writing_empty_report(
    tmp_path, capsys, evaluation
):
    args, _, report = evaluation
    (tmp_path / "7.svg").write_text(_SVG, encoding="utf-8")
    assert main(args) == 1
    stderr = capsys.readouterr().err
    assert "[7] SKIP" in stderr
    assert "No problem pairs were evaluated" in stderr
    assert not report.exists()


def test_evaluate_writes_ordered_partial_report_but_fails_on_invalid_svg(
    tmp_path, evaluation
):
    args, refs, report = evaluation
    for name, prediction in [("10.svg", "<svg>"), ("2.svg", _SVG)]:
        (refs / name).write_text(_SVG, encoding="utf-8")
        (tmp_path / name).write_text(prediction, encoding="utf-8")

    assert main(args) == 1
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert (summary["count"], summary["valid_count"]) == (2, 1)
    good, bad = summary["reports"]
    assert (good["problem_id"], good["valid"]) == ("2", True)
    assert (bad["problem_id"], bad["valid"], bad["total_score"]) == ("10", False, 0)
    assert bad["zero_score_reason"]


def test_pipeline_rejects_empty_output_without_overwriting_svg(tmp_path, monkeypatch):
    monkeypatch.setenv("PNG2SVG_DISABLE_WINRT_OCR", "1")
    monkeypatch.setenv("PNG2SVG_DISABLE_NEURAL", "1")
    png = tmp_path / "drawing.png"
    image = Image.new("RGB", (80, 60), "white")
    ImageDraw.Draw(image).line((2, 5, 50, 5), fill="black", width=2)
    image.save(png)
    output = tmp_path / "1.svg"
    output.write_text(_SVG, encoding="utf-8")
    empty = _SVG.split("<line")[0] + "</svg>"
    monkeypatch.setattr("png2svg.pipeline.write_canonical_svg", lambda result: empty)

    with pytest.raises(ValueError, match="SVG validation failed.*no scorable primitives"):
        PNG2SVGPipeline().reconstruct_image(png, out_svg_path=output)
    assert output.read_text(encoding="utf-8") == _SVG


def test_package_requires_dataset_and_enforces_positive_count(tmp_path, capsys):
    source = tmp_path / "1.svg"
    source.write_text(_SVG, encoding="utf-8")
    archive = tmp_path / "out.zip"
    args = ["package", "--svg-dir", str(tmp_path), "--out-zip", str(archive)]
    assert main(args) == 1
    assert "--dataset is required" in capsys.readouterr().err
    assert not archive.exists()

    folder = tmp_path / "1" / "input"
    folder.mkdir(parents=True)
    Image.new("RGB", (80, 60)).save(folder / "drawing.png")
    args.extend(["--dataset", str(tmp_path)])
    assert main(args) == 1
    assert "Expected 20 SVG files, found 1" in capsys.readouterr().err
    assert not archive.exists()
    assert main([*args, "--expected-count", "0"]) == 1
    assert "--expected-count must be a positive integer" in capsys.readouterr().err
    assert not archive.exists()

    assert main([*args, "--expected-count", "1"]) == 0
    with ZipFile(archive) as submission:
        assert submission.namelist() == ["1.svg"]
        assert submission.read("1.svg") == source.read_bytes()


def test_package_checks_exact_ids_and_original_png_dimensions(tmp_path, capsys):
    folder = tmp_path / "1" / "input"
    folder.mkdir(parents=True)
    Image.new("RGB", (81, 60)).save(folder / "drawing.png")
    source = tmp_path / "01.svg"
    source.write_text(_SVG, encoding="utf-8")
    archive = tmp_path / "out.zip"
    args = [
        "package",
        "--svg-dir",
        str(tmp_path),
        "--out-zip",
        str(archive),
        "--dataset",
        str(tmp_path),
        "--expected-count",
        "1",
    ]
    assert main(args) == 1
    assert "Problem ID mismatch: missing=['1'], extra=['01']" in capsys.readouterr().err
    assert not archive.exists()

    source.rename(tmp_path / "1.svg")
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "Validation failed for 1.svg" in error
    assert "Root width mismatch: expected 81, got '80'" in error
    assert "Root viewBox mismatch" in error
    assert not archive.exists()
