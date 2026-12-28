"""Frozen contracts and verbatim Tianchi 532537 constants for tongji-png2svg."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Exact 30 official target engineering semantic classes (data-semantic-name).
TARGET_SEMANTIC_CLASSES: tuple[str, ...] = (
    "grid",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "elevator",
    "stairs",
    "sink",
    "urinal",
    "toilet",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "drain",
    "table",
    "chair",
    "bed",
    "sofa",
    "opening",
    "glass",
    "wall",
    "concrete_column",
    "steel_column",
    "concrete_beam",
    "steel_beam",
    "parking_space",
    "foundation",
    "pile",
    "rebar",
    "fire_hydrant",
)

TARGET_SEMANTIC_SET: frozenset[str] = frozenset(TARGET_SEMANTIC_CLASSES)

GENERAL_ANNOTATION_CLASS: str = "annotation"

VALID_SEMANTIC_NAMES: frozenset[str] = TARGET_SEMANTIC_SET | {GENERAL_ANNOTATION_CLASS}

ARCHITECTURAL_ONLY_CLASSES: frozenset[str] = frozenset(
    {
        "single_leaf_door",
        "double_leaf_door",
        "unequal_leaf_double_door",
        "other_door",
        "sink",
        "urinal",
        "toilet",
        "bathtub",
        "squat_toilet",
        "other_plumbing_fixture",
        "table",
        "chair",
        "bed",
        "sofa",
        "glass",
        "parking_space",
    }
)

STRUCTURAL_ONLY_CLASSES: frozenset[str] = frozenset(
    {
        "concrete_beam",
        "steel_beam",
        "foundation",
        "pile",
        "rebar",
    }
)

ALLOWED_SVG_TAGS: frozenset[str] = frozenset({"line", "path", "circle", "text"})


@dataclass
class LinePrimitive:
    x1: float
    y1: float
    x2: float
    y2: float
    semantic: str | None = None
    confidence: float = 1.0
    stroke_width: float = 1.5
    is_dashed: bool = False
    ink_width: float | None = None


@dataclass
class ArcPrimitive:
    x1: float
    y1: float
    rx: float
    ry: float
    large_arc: int
    sweep: int
    x2: float
    y2: float
    cx: float = 0.0
    cy: float = 0.0
    semantic: str | None = None
    confidence: float = 1.0
    stroke_width: float = 1.5
    ink_width: float | None = None

    def __post_init__(self) -> None:
        r = (float(self.rx) + float(self.ry)) * 0.5
        self.rx = r
        self.ry = r
        self.large_arc = 1 if int(self.large_arc) else 0
        self.sweep = 1 if int(self.sweep) else 0


@dataclass
class CirclePrimitive:
    """A circle with its current semantic owner.

    During furniture detection, a positive-radius concrete column may be
    inspected as an unassigned copy when tables are allowed and no column
    number (KZ, GZ, AZ or Z) is within max(24 px, 3 radii). The original
    claim survives unless furniture proposes a table with at least three
    chair primitives centered within 2.2 radii. Other owners stay blocked.
    """

    cx: float
    cy: float
    r: float
    semantic: str | None = None
    confidence: float = 1.0
    stroke_width: float = 1.5
    ink_width: float | None = None


@dataclass
class TextPrimitive:
    x: float
    y: float
    content: str
    font_size: float
    rotate_deg: float = 0.0
    rotate_cx: float | None = None
    rotate_cy: float | None = None
    confidence: float = 1.0
    glyph_placements: tuple[tuple[str, float, float, float, float], ...] = ()


@dataclass
class DrawingContext:
    problem_id: str
    width: int
    height: int
    discipline: str = "architectural"
    allowed_semantics: tuple[str, ...] = TARGET_SEMANTIC_CLASSES
    notes: str = ""
    raw_instruction: str = ""


@dataclass
class ConnectedGlyph:
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) exclusive x1, y1
    mask: Any
    centroid: tuple[float, float]
    area: int


@dataclass
class PreprocessArtifacts:
    width: int
    height: int
    rgb: Any
    gray: Any
    ink_mask: Any
    graphic_mask: Any
    text_mask: Any
    glyph_components: list[ConnectedGlyph]
    color_layer_masks: dict[str, Any] = field(default_factory=dict)
    small_rings: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TopologyContext:
    """Optional raster evidence passed into topology refinement."""

    ink_mask: Any | None = None
    text_mask: Any | None = None
    hard_stop_mask: Any | None = None


@dataclass
class IntranetVLMConfig:
    enabled: bool = False
    api_base: str = ""
    api_key: str = ""
    model_name: str = "qwen2.5-vl-72b-instruct"
    timeout_sec: float = 15.0
    max_patches: int = 6


@dataclass
class ValidationResult:
    valid: bool
    zero_score_fatal: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    problem_id: str
    valid: bool
    zero_score_reason: str | None
    vector_f1: float
    semantic_macro_f1: float
    render_f1: float
    text_f1: float
    total_score: float
    per_class_f1: dict[str, float] = field(default_factory=dict)


@dataclass
class ReconstructionResult:
    context: DrawingContext
    lines: list[LinePrimitive]
    arcs: list[ArcPrimitive]
    circles: list[CirclePrimitive]
    texts: list[TextPrimitive]
    svg_text: str = ""
    elapsed_ms: float = 0.0
