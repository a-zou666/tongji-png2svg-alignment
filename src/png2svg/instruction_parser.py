"""Parse Tianchi 532537 instruction.md files into structured DrawingContext objects."""

from __future__ import annotations

import re
from pathlib import Path

from .contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_CLASSES,
    TARGET_SEMANTIC_SET,
    DrawingContext,
)

# Official 30 semantic classes -> common Chinese aliases found in instructions.
CLASS_CHINESE_ALIASES: dict[str, tuple[str, ...]] = {
    "grid": ("轴网", "轴线", "定位轴线"),
    "single_leaf_door": ("单开门", "单扇门"),
    "double_leaf_door": ("双开门", "双扇门"),
    "unequal_leaf_double_door": ("子母门", "不等双开门"),
    "other_door": ("其他门", "其它门", "推拉门", "卷帘门"),
    "elevator": ("电梯", "升降机"),
    "stairs": ("楼梯", "梯段"),
    "sink": ("洗手池", "洗面盆", "洗手盆", "台盆", "水槽"),
    "urinal": ("小便池", "小便器", "小便斗"),
    "toilet": ("马桶", "坐便器", "座便器"),
    "bathtub": ("浴缸", "浴盆"),
    "squat_toilet": ("蹲便器", "蹲便", "蹲坑"),
    "other_plumbing_fixture": ("其他洁具", "其它洁具", "洁具"),
    "drain": ("地漏", "排水口"),
    "table": ("桌子", "餐桌", "办公桌", "书桌", "茶几"),
    "chair": ("椅子", "座椅", "餐椅", "办公椅"),
    "bed": ("床", "双人床", "单人床"),
    "sofa": ("沙发",),
    "opening": ("洞口", "门洞", "窗洞", "预留洞"),
    "glass": ("玻璃", "窗户", "窗"),
    "wall": ("墙体", "剪力墙", "墙"),
    "concrete_column": ("混凝土柱", "砼柱", "框架柱", "构造柱"),
    "steel_column": ("钢柱", "H型钢柱"),
    "concrete_beam": ("混凝土梁", "砼梁", "框架梁", "次梁", "连梁"),
    "steel_beam": ("钢梁", "H型钢梁"),
    "parking_space": ("停车位", "车位"),
    "foundation": ("独立基础", "条形基础", "承台", "筏板", "基础"),
    "pile": ("灌注桩", "管桩", "桩位", "桩基", "桩"),
    "rebar": ("钢筋", "配筋", "纵筋", "箍筋"),
    "fire_hydrant": ("消火栓", "消防栓"),
}

_ARCH_CORE_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("建筑", 3),
    ("architectural", 3),
    ("architecture", 2),
    ("floor plan", 3),
    ("floorplan", 3),
    ("门窗", 2),
    ("洁具", 2),
    ("家具", 2),
    ("卫生间", 2),
    ("户型", 2),
    ("sanitary", 2),
    ("plumbing", 2),
    ("furniture", 2),
    ("bathroom", 2),
    ("restroom", 2),
)

_ARCH_SECONDARY_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("平面图", 1),
    ("door", 1),
    ("window", 1),
    ("sink", 1),
    ("urinal", 1),
    ("toilet", 1),
    ("bathtub", 1),
    ("squat_toilet", 1),
    ("bed", 1),
    ("sofa", 1),
    ("table", 1),
    ("chair", 1),
    ("glass", 1),
    ("parking", 1),
    ("单开门", 1),
    ("双开门", 1),
    ("子母门", 1),
    ("洗手池", 1),
    ("马桶", 1),
    ("小便池", 1),
    ("浴缸", 1),
    ("蹲便", 1),
    ("桌子", 1),
    ("椅子", 1),
    ("沙发", 1),
    ("停车位", 1),
    ("玻璃", 1),
)

_STRUCT_CORE_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("结构", 3),
    ("structural", 3),
    ("structure", 2),
    ("梁平法", 3),
    ("配筋", 3),
    ("钢筋", 3),
    ("基础", 2),
    ("桩基", 3),
    ("桩位", 3),
    ("framing", 3),
    ("beam", 2),
    ("rebar", 3),
    ("reinforcement", 2),
    ("foundation", 2),
    ("pile", 2),
)

_STRUCT_SECONDARY_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("桩", 1),
    ("混凝土梁", 2),
    ("钢梁", 2),
    ("承台", 2),
    ("筏板", 2),
    ("剪力墙", 1),
    ("纵筋", 2),
    ("箍筋", 2),
    ("concrete_beam", 2),
    ("steel_beam", 2),
    ("steel_column", 1),
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:不包含|不含|不涉及|不包括|排除|没有|无|非|no\s+|without\s+|exclude\s+|excluding\s+|not\s+)$",
    re.IGNORECASE,
)

_EXPLICIT_RESTRICTION_RE = re.compile(
    r"(?:仅包含|只包含|仅标注|只标注|仅限|限定类别|only\s+include|only\s+classes|restricted\s+to)\s*[:：]?\s*([^\n。；;]+)",
    re.IGNORECASE,
)

_IDENTIFIER_RE = re.compile(r"[a-z0-9_]+")
_FENCED_EXAMPLE_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*(?P=fence)[ \t]*\r?$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_FORMAT_GUIDANCE_RE = re.compile(
    r"直径符号|钢筋级别符号|格式|示例|示范|例如|下表|data-semantic-name|<text\b|"
    r"\b(?:examples?|class table|table of|semantic classes|format|notation)\b",
    re.IGNORECASE,
)


def _drawing_instructions(text: str) -> str:
    """Separate drawing-specific prose from a complete reference vocabulary."""
    if not TARGET_SEMANTIC_SET.issubset(_IDENTIFIER_RE.findall(text.lower())):
        return text

    # The official format guide also illustrates rebar notation in prose, outside
    # the SVG fence. Neither those examples nor the class table describe the PNG.
    prose = []
    for line in _FENCED_EXAMPLE_RE.sub("\n", text).splitlines():
        if line.lstrip().startswith("|") or _FORMAT_GUIDANCE_RE.search(line):
            continue
        names = TARGET_SEMANTIC_SET.intersection(_IDENTIFIER_RE.findall(line.lower()))
        if names == TARGET_SEMANTIC_SET:
            continue
        # A restriction may itself use pipes or be a bullet outside the table.
        catalog_row = "|" in line or (names and re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", line))
        if catalog_row and not _EXPLICIT_RESTRICTION_RE.search(line):
            continue
        prose.append(line)
    return "\n".join(prose)


def _load_instruction_text(instruction_path_or_text: str | Path) -> tuple[str, str | None]:
    """Return (text, source_path_str_or_None)."""
    if isinstance(instruction_path_or_text, Path):
        if instruction_path_or_text.is_file():
            return instruction_path_or_text.read_text(encoding="utf-8", errors="replace"), str(
                instruction_path_or_text
            )
        return str(instruction_path_or_text), None

    raw = str(instruction_path_or_text)
    if "\n" not in raw and "\r" not in raw and len(raw) <= 260:
        try:
            candidate = Path(raw)
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8", errors="replace"), str(candidate)
        except OSError:
            pass
    return raw, None


def _is_negated(text: str, start_idx: int) -> bool:
    prefix = text[max(0, start_idx - 12) : start_idx]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _is_ascii_word(keyword: str) -> bool:
    return all(ord(ch) < 128 for ch in keyword)


def _find_keyword_hit(text: str, keyword: str, *, block_struct_plan: bool = False) -> bool:
    """Return True if keyword appears un-negated in text."""
    if _is_ascii_word(keyword):
        pattern = re.compile(rf"(?<![a-z0-9_]){re.escape(keyword)}(?![a-z0-9_])", re.IGNORECASE)
    else:
        pattern = re.compile(re.escape(keyword))

    for match in pattern.finditer(text):
        start = match.start()
        if _is_negated(text, start):
            continue
        if block_struct_plan and keyword == "平面图":
            before = text[max(0, start - 6) : start]
            if any(tok in before for tok in ("结构", "基础", "配筋", "梁", "板", "柱", "桩")):
                continue
        return True
    return False


def _detect_discipline(text: str) -> tuple[str, int, int]:
    """Detect drawing discipline as 'architectural', 'structural', or 'mixed'."""
    arch_core = sum(w for kw, w in _ARCH_CORE_KEYWORDS if _find_keyword_hit(text, kw))
    arch_sec = sum(
        w for kw, w in _ARCH_SECONDARY_KEYWORDS if _find_keyword_hit(text, kw, block_struct_plan=True)
    )
    struct_core = sum(w for kw, w in _STRUCT_CORE_KEYWORDS if _find_keyword_hit(text, kw))
    struct_sec = sum(w for kw, w in _STRUCT_SECONDARY_KEYWORDS if _find_keyword_hit(text, kw))

    arch_score = arch_core + arch_sec
    struct_score = struct_core + struct_sec

    if arch_score == 0 and struct_score == 0:
        return "mixed", 0, 0

    if arch_core > 0 and struct_core > 0:
        ratio = min(arch_score, struct_score) / max(arch_score, struct_score)
        if ratio >= 0.45:
            return "mixed", arch_score, struct_score

    if struct_score > arch_score:
        return "structural", arch_score, struct_score
    if arch_score > struct_score:
        return "architectural", arch_score, struct_score
    return "mixed", arch_score, struct_score


def _detect_explicit_mentions(text: str) -> list[str]:
    """Find explicit mentions of official classes (English snake_case or Chinese alias)."""
    mentions: list[str] = []
    for cls_name in TARGET_SEMANTIC_CLASSES:
        found = _find_keyword_hit(text, cls_name)
        if not found:
            for alias in CLASS_CHINESE_ALIASES.get(cls_name, ()):
                if _find_keyword_hit(text, alias):
                    found = True
                    break
        if found:
            mentions.append(cls_name)
    return mentions


def _filter_allowed_semantics(discipline: str) -> tuple[str, ...]:
    if discipline == "architectural":
        return tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in STRUCTURAL_ONLY_CLASSES)
    if discipline == "structural":
        return tuple(c for c in TARGET_SEMANTIC_CLASSES if c not in ARCHITECTURAL_ONLY_CLASSES)
    return TARGET_SEMANTIC_CLASSES


def parse_instruction(
    instruction_path_or_text: str | Path,
    problem_id: str = "001",
    width: int = 1200,
    height: int = 900,
) -> DrawingContext:
    """Parse an instruction markdown file or raw text into a DrawingContext.

    Args:
        instruction_path_or_text: Path to instruction.md or literal instruction text.
        problem_id: Drawing identifier.
        width: Drawing width in pixels.
        height: Drawing height in pixels.

    Returns:
        DrawingContext with detected discipline, allowed_semantics, notes, and raw_instruction.
    """
    raw_text, source_path = _load_instruction_text(instruction_path_or_text)
    instructions = _drawing_instructions(raw_text)
    discipline, arch_score, struct_score = _detect_discipline(instructions)
    allowed = _filter_allowed_semantics(discipline)
    explicit_mentions = _detect_explicit_mentions(instructions)

    note_parts = [f"discipline={discipline} (arch_score={arch_score}, struct_score={struct_score})"]
    if source_path is not None:
        note_parts.append(f"source={source_path}")
    if explicit_mentions:
        note_parts.append("explicit_classes=" + ",".join(explicit_mentions))

    # Only narrow allowed_semantics further if the text contains an explicit restriction clause.
    for restriction_match in _EXPLICIT_RESTRICTION_RE.finditer(instructions):
        restricted_classes = _detect_explicit_mentions(restriction_match.group(1))
        if restricted_classes:
            restricted_set = set(restricted_classes)
            allowed = tuple(c for c in TARGET_SEMANTIC_CLASSES if c in restricted_set)
            note_parts.append("restricted_to=" + ",".join(allowed))
            break

    return DrawingContext(
        problem_id=str(problem_id),
        width=int(width),
        height=int(height),
        discipline=discipline,
        allowed_semantics=allowed,
        notes="; ".join(note_parts),
        raw_instruction=raw_text,
    )


__all__ = [
    "CLASS_CHINESE_ALIASES",
    "parse_instruction",
]
