"""Air-gapped intranet OpenAI-compatible VLM adapter for semantic refinement.

Designed for Tianchi 532537 semifinal environments where a local/intranet VLM
endpoint (e.g. vLLM serving Qwen2.5-VL) may be configured via
``IntranetVLMConfig``.  When disabled or unreachable, all methods degrade
gracefully to no-op ``{}`` with zero errors.
"""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import httpx
import numpy as np
from PIL import Image

from .contracts import (
    GENERAL_ANNOTATION_CLASS,
    VALID_SEMANTIC_NAMES,
    DrawingContext,
    IntranetVLMConfig,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _encode_patch_data_uri(
    image_rgb: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    pad: int = 12,
    max_side: int = 320,
) -> str | None:
    """Crop a compact RGB region and return an in-memory PNG data URI.

    Note: this data URI is sent strictly inside the intranet ``/chat/completions``
    JSON body and is NEVER embedded into any output SVG file.
    """
    if image_rgb is None or image_rgb.ndim < 2:
        return None
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if h <= 0 or w <= 0:
        return None

    x0 = max(0, int(np.floor(bbox[0])) - pad)
    y0 = max(0, int(np.floor(bbox[1])) - pad)
    x1 = min(w, int(np.ceil(bbox[2])) + pad)
    y1 = min(h, int(np.ceil(bbox[3])) + pad)
    if x1 <= x0 or y1 <= y0:
        return None

    crop = image_rgb[y0:y1, x0:x1]
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    if crop.ndim == 2:
        img = Image.fromarray(crop, mode="L").convert("RGB")
    elif crop.shape[2] >= 3:
        img = Image.fromarray(crop[:, :, :3], mode="RGB")
    else:
        return None

    cw, ch = img.size
    longest = max(cw, ch)
    if longest > max_side:
        scale = max_side / float(longest)
        img = img.resize(
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            Image.Resampling.BILINEAR,
        )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_json_object(raw_content: Any) -> dict[str, Any] | None:
    """Extract a JSON object mapping from an OpenAI chat message payload."""
    if isinstance(raw_content, dict):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        text = "\n".join(parts)
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        return None

    text = text.strip()
    if not text:
        return None

    # Try direct parse first.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, TypeError):
        pass

    # Try fenced code block.
    fence = _FENCE_RE.search(text)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass

    # Try outermost braces.
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass

    return None


class IntranetVLMClient:
    """Client for an air-gapped intranet OpenAI-compatible VLM endpoint."""

    def __init__(
        self,
        config: IntranetVLMConfig,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport

    def is_available(self) -> bool:
        """Return True iff the VLM adapter is enabled and has a non-empty URL."""
        return bool(self.config.enabled and (self.config.api_base or "").strip())

    def _endpoint_url(self) -> str:
        base = self.config.api_base.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def refine_semantics(
        self,
        image_rgb: np.ndarray | None,
        context: DrawingContext,
        candidate_summary: list[dict[str, Any]],
    ) -> dict[int, str]:
        """Query the intranet VLM to classify ambiguous geometric candidates.

        Returns a validated mapping ``{primitive_index: semantic_name}`` where
        every value belongs to ``set(context.allowed_semantics) | {annotation}``.
        Falls back to ``{}`` immediately when disabled or on any error.
        """
        if not self.is_available() or not candidate_summary:
            return {}

        allowed = (set(context.allowed_semantics) | {GENERAL_ANNOTATION_CLASS}) & VALID_SEMANTIC_NAMES
        if not allowed:
            return {}

        valid_indices: set[int] = set()
        compact_items: list[dict[str, Any]] = []
        for item in candidate_summary:
            idx_val = item.get("index")
            try:
                idx = int(idx_val)
            except (TypeError, ValueError):
                continue
            valid_indices.add(idx)
            compact_items.append(item)

        if not compact_items:
            return {}

        user_content: list[dict[str, Any]] = []
        prompt = (
            "You are a precision-first CAD semantic verifier for engineering drawings.\n"
            f"Discipline: {context.discipline}\n"
            f"Drawing size: {context.width}x{context.height}\n"
            f"Allowed semantic classes: {sorted(allowed)}\n"
            "Only assign a class if visual and geometric evidence is unambiguous. "
            "Omit uncertain items (do NOT guess, false positives hurt Macro-F1).\n"
            "Respond strictly with a JSON object mapping primitive integer index "
            'to semantic class name, e.g. {"12": "wall", "15": "toilet"}.\n'
            f"Candidates:\n{json.dumps(compact_items, ensure_ascii=False)}"
        )
        user_content.append({"type": "text", "text": prompt})

        if image_rgb is not None and isinstance(image_rgb, np.ndarray) and self.config.max_patches > 0:
            added = 0
            for item in compact_items:
                if added >= int(self.config.max_patches):
                    break
                bbox = item.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    continue
                try:
                    box_tuple = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                except (TypeError, ValueError):
                    continue
                uri = _encode_patch_data_uri(image_rgb, box_tuple)
                if uri is None:
                    continue
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": uri},
                    }
                )
                added += 1

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if (self.config.api_key or "").strip():
            headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only valid JSON mapping primitive index strings to allowed semantic names.",
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        }

        client_kwargs: dict[str, Any] = {
            "trust_env": False,
            "timeout": float(self.config.timeout_sec),
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            with httpx.Client(**client_kwargs) as client:
                response = client.post(self._endpoint_url(), headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
        except Exception:
            return {}

        try:
            message_content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return {}

        parsed = _extract_json_object(message_content)
        if not parsed:
            return {}

        # Unwrap common nested wrapper keys if present.
        for wrapper_key in ("assignments", "semantics", "predictions", "results"):
            inner = parsed.get(wrapper_key)
            if isinstance(inner, dict) and len(parsed) <= 2:
                parsed = inner
                break

        filtered: dict[int, str] = {}
        for raw_key, raw_val in parsed.items():
            if not isinstance(raw_val, str):
                continue
            semantic_name = raw_val.strip()
            if semantic_name not in allowed:
                continue
            try:
                idx = int(raw_key)
            except (TypeError, ValueError):
                continue
            if idx not in valid_indices:
                continue
            filtered[idx] = semantic_name

        return filtered
