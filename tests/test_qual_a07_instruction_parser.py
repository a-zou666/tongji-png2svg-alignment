"""Public instruction parsing behavior for bilingual text and Markdown files."""

from pathlib import Path

import pytest

from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_CLASSES,
)
from png2svg.instruction_parser import parse_instruction


@pytest.mark.parametrize("text", ["", " \t\n", "# 绘图要求\n请输出 SVG。"])
def test_missing_metadata_and_discipline_use_defaults(text: str) -> None:
    ctx = parse_instruction(text)

    assert (ctx.problem_id, ctx.width, ctx.height) == ("001", 1200, 900)
    assert ctx.raw_instruction == text
    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == TARGET_SEMANTIC_CLASSES
    assert "source=" not in ctx.notes
    assert "explicit_classes=" not in ctx.notes
    assert "restricted_to=" not in ctx.notes


@pytest.mark.parametrize(
    ("text", "discipline", "excluded", "mentions"),
    [
        (
            "建筑 FLOOR PLAN，关注 WALL、单开门和轴线。",
            "architectural",
            STRUCTURAL_ONLY_CLASSES,
            "grid,single_leaf_door,wall",
        ),
        (
            "结构平面图，标出 STEEL_BEAM 和轴线。",
            "structural",
            ARCHITECTURAL_ONLY_CLASSES,
            "grid,steel_beam",
        ),
        ("建筑方案与 STRUCTURAL 叠图，标出 grid、墙体。", "mixed", (), "grid,wall"),
    ],
)
def test_bilingual_mentions_preserve_discipline_whitelist(text, discipline, excluded, mentions):
    ctx = parse_instruction(text, problem_id="A07", width=2048)

    assert (ctx.problem_id, ctx.width, ctx.height) == ("A07", 2048, 900)
    assert ctx.discipline == discipline
    assert ctx.allowed_semantics == tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in excluded)
    assert f"explicit_classes={mentions}" in ctx.notes.split("; ")
    assert "restricted_to=" not in ctx.notes


def test_explicit_whitelist_overrides_discipline_in_canonical_order() -> None:
    text = "建筑户型 FLOOR PLAN。仅标注：钢梁、WALL、轴线、wall、custom_part；另见单扇门。"
    ctx = parse_instruction(text)

    assert ctx.discipline == "architectural"
    assert ctx.allowed_semantics == ("grid", "wall", "steel_beam")
    assert "explicit_classes=grid,single_leaf_door,wall,steel_beam" in ctx.notes.split("; ")
    assert "restricted_to=grid,wall,steel_beam" in ctx.notes.split("; ")


def test_unknown_identifiers_do_not_match_class_substrings() -> None:
    ctx = parse_instruction("仅限：wall_panel, grid2, my_sink, annotation")

    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == TARGET_SEMANTIC_CLASSES
    assert "explicit_classes=" not in ctx.notes
    assert "restricted_to=" not in ctx.notes


def test_negation_excludes_both_discipline_and_class_cues() -> None:
    ctx = parse_instruction("不含结构，WITHOUT REBAR。仅限：无墙体、not SINK、轴线、排水口。")

    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == ("grid", "drain")
    assert "explicit_classes=grid,drain" in ctx.notes.split("; ")


def test_first_recognized_restriction_wins() -> None:
    text = "Only classes: unknown_part; RESTRICTED TO: SINK, 轴线, grid, 台盆。仅包含：wall"
    ctx = parse_instruction(text)

    assert ctx.allowed_semantics == ("grid", "sink")
    assert "restricted_to=grid,sink" in ctx.notes.split("; ")
    assert ctx.notes.count("restricted_to=") == 1


def test_later_positive_mention_stays_outside_restriction() -> None:
    ctx = parse_instruction("建筑户型图。ONLY INCLUDE: grid, not wall\n墙体需另行复核。")

    assert ctx.allowed_semantics == ("grid",)
    assert "explicit_classes=grid,wall" in ctx.notes.split("; ")


def test_empty_file_preserves_source_without_inventing_classes(tmp_path: Path) -> None:
    path = tmp_path / "structural.md"
    path.touch()

    ctx = parse_instruction(path)

    assert ctx.raw_instruction == ""
    assert ctx.discipline == "mixed"
    assert ctx.allowed_semantics == TARGET_SEMANTIC_CLASSES
    assert f"source={path}" in ctx.notes
    assert "explicit_classes=" not in ctx.notes
    assert "restricted_to=" not in ctx.notes


@pytest.mark.parametrize("path_type", [str, Path])
def test_invalid_utf8_keeps_valid_text_on_both_sides(tmp_path: Path, monkeypatch, path_type) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("instruction.md")
    path.write_bytes("结构平面图".encode("utf-8") + b"\xff\nOnly include: REBAR, grid")

    ctx = parse_instruction(path_type(path))

    assert ctx.raw_instruction == "结构平面图\ufffd\nOnly include: REBAR, grid"
    assert ctx.discipline == "structural"
    assert ctx.allowed_semantics == ("grid", "rebar")
    assert f"source={path}" in ctx.notes.split("; ")
