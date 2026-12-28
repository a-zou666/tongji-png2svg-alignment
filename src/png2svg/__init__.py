"""Tongji IAIE / Tianchi 532537 PNG-to-SVG engineering drawing reconstruction package."""

from png2svg.contracts import (
    ARCHITECTURAL_ONLY_CLASSES,
    GENERAL_ANNOTATION_CLASS,
    STRUCTURAL_ONLY_CLASSES,
    TARGET_SEMANTIC_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    ConnectedGlyph,
    DrawingContext,
    EvaluationReport,
    IntranetVLMConfig,
    LinePrimitive,
    PreprocessArtifacts,
    ReconstructionResult,
    TextPrimitive,
    ValidationResult,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "TARGET_SEMANTIC_CLASSES",
    "GENERAL_ANNOTATION_CLASS",
    "ARCHITECTURAL_ONLY_CLASSES",
    "STRUCTURAL_ONLY_CLASSES",
    "LinePrimitive",
    "ArcPrimitive",
    "CirclePrimitive",
    "TextPrimitive",
    "DrawingContext",
    "ConnectedGlyph",
    "PreprocessArtifacts",
    "IntranetVLMConfig",
    "ValidationResult",
    "EvaluationReport",
    "ReconstructionResult",
]
