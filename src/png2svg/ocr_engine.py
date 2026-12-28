"""Offline multi-font template-matching OCR engine for CAD engineering drawings."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import struct
import unicodedata
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

from .contracts import (
    DrawingContext,
    PreprocessArtifacts,
    TextPrimitive,
)

# Target character alphabet for CAD engineering drawings.
CAD_ALPHABET: str = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "+-./@()±Φ×:"
)

_WINDOWS_FONT_DIR = r"C:\Windows\Fonts"
_CANDIDATE_FONTS: tuple[str, ...] = (
    "arial.ttf",
    "consola.ttf",
    "calibri.ttf",
    "cour.ttf",
    "segoeui.ttf",
    "msyh.ttc",
    "simhei.ttf",
)

_ASPECT_SIZE = 24
_ASPECT_INNER = 20
_STRETCH_SIZE = 20
_PROJ_BINS = 16
_RENDER_FONT_SIZE = 44

_PUNCTUATION_CHARS: frozenset[str] = frozenset("+-./@():")
_SMALL_PUNCT_CHARS: frozenset[str] = frozenset(".-:")
_X_HEIGHT_CASE_PAIRS: frozenset[str] = frozenset("cosuvwxzCOSUVWXZ")
_SMALL_HEIGHT_SYMBOLS: frozenset[str] = frozenset("×")
_STEM_CHARS = frozenset("ilI1|")

# Rebar pattern like 6B25, 4Φ20, 2B16 (protect B from digit confusion).
# Diameter glyphs are canonicalized to Φ only when they occur in a numeric
# rebar token. A standalone diameter remains untouched for ordinary text.
_REBAR_PATTERN = re.compile(r"^\d+[BΦbφØø⌀]\d+$")
_STANDALONE_STROKE_PUNCT = frozenset(":;.,")

@dataclass(frozen=True)
class _GlyphFeatures:
    aspect_vec: np.ndarray  # (576,) zero-mean L2-normalized float32
    stretch_vec: np.ndarray  # (400,) zero-mean L2-normalized float32
    aspect_raw: np.ndarray  # (576,) raw smoothed [0,1] float32
    hproj_vec: np.ndarray  # (16,) L2-normalized float32
    vproj_vec: np.ndarray  # (16,) L2-normalized float32
    log_ar: float  # log(w / h)
    holes: int  # 0, 1, or 2
    ink_ratio: float  # mean ink on tight crop
    min_dim: int  # min(h, w) of original tight crop


@dataclass
class _TemplateBank:
    chars: list[str]
    font_names: list[str]
    aspect_mat: np.ndarray  # (M, 576)
    stretch_mat: np.ndarray  # (M, 400)
    aspect_raw_mat: np.ndarray  # (M, 576)
    aspect_raw_sum: np.ndarray  # (M,)
    hproj_mat: np.ndarray  # (M, 16)
    vproj_mat: np.ndarray  # (M, 16)
    log_ar: np.ndarray  # (M,)
    holes: np.ndarray  # (M,)
    ink_ratio: np.ndarray  # (M,)
    char_to_indices: dict[str, np.ndarray]


_TEMPLATE_BANK_CACHE: _TemplateBank | None = None


def _count_holes(binary_mask: np.ndarray) -> int:
    """Count enclosed background holes (0, 1, or 2) using 4-connectivity."""
    h, w = binary_mask.shape
    if h < 3 or w < 3:
        return 0
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = binary_mask
    bg = ~padded
    # 4-connectivity ensures thin diagonal strokes enclose holes properly.
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labeled, num_features = ndimage.label(bg, structure=struct)
    if num_features <= 1:
        return 0
    border_label = labeled[0, 0]
    area = max(1, int(binary_mask.sum()))
    min_hole_area = max(1, int(round(0.012 * area)))
    holes = 0
    counts = np.bincount(labeled.ravel())
    for label_id in range(1, num_features + 1):
        if label_id == border_label:
            continue
        if counts[label_id] >= min_hole_area:
            holes += 1
    return min(2, holes)


def _zero_mean_unit(arr: np.ndarray) -> np.ndarray:
    v = arr.astype(np.float32, copy=False).ravel()
    v = v - float(v.mean())
    norm = float(np.linalg.norm(v))
    if norm > 1e-6:
        v = v / norm
    return v


def _unit_vec(arr: np.ndarray) -> np.ndarray:
    v = arr.astype(np.float32, copy=False).ravel()
    norm = float(np.linalg.norm(v))
    if norm > 1e-6:
        v = v / norm
    return v


def _resize_float(mask_f: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize a 2D float32 mask in [0, 1] using PIL bilinear/bicubic."""
    h, w = mask_f.shape
    if h == out_h and w == out_w:
        return mask_f.astype(np.float32, copy=False)
    img = Image.fromarray(np.clip(mask_f * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    resample = Image.Resampling.BILINEAR if (out_h > h or out_w > w) else Image.Resampling.BOX
    if out_h < h and out_w < w and h <= 2 * out_h:
        resample = Image.Resampling.BILINEAR
    resized = img.resize((max(1, out_w), max(1, out_h)), resample=resample)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _projection_profile(img_2d: np.ndarray, axis: int, bins: int = _PROJ_BINS) -> np.ndarray:
    proj = img_2d.mean(axis=axis).astype(np.float32)
    if proj.size != bins:
        x_old = np.linspace(0.0, 1.0, proj.size)
        x_new = np.linspace(0.0, 1.0, bins)
        proj = np.interp(x_new, x_old, proj).astype(np.float32)
    return _unit_vec(proj)


def _crop_tight(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return mask[y0:y1, x0:x1]


def _extract_features(raw_mask: np.ndarray) -> _GlyphFeatures | None:
    """Compute normalized dual-canvas features from a tight or untight 2D mask."""
    if raw_mask.dtype == bool:
        binary = raw_mask
        mask_f = raw_mask.astype(np.float32)
    else:
        max_val = float(raw_mask.max()) if raw_mask.size else 0.0
        if max_val <= 0.0:
            return None
        if max_val > 1.5:
            mask_f = raw_mask.astype(np.float32) / 255.0
        else:
            mask_f = raw_mask.astype(np.float32)
        binary = mask_f > 0.25

    ys, xs = np.nonzero(binary)
    if xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_bin = binary[y0:y1, x0:x1]
    crop_f = mask_f[y0:y1, x0:x1]
    h, w = crop_bin.shape
    if h == 0 or w == 0:
        return None

    # 1. Aspect-preserving 24x24 canvas (inner max side = 20, 2px margin).
    scale = _ASPECT_INNER / float(max(h, w))
    new_h = max(1, min(_ASPECT_INNER, int(round(h * scale))))
    new_w = max(1, min(_ASPECT_INNER, int(round(w * scale))))
    asp_inner = _resize_float(crop_f, new_h, new_w)
    asp_canvas = np.zeros((_ASPECT_SIZE, _ASPECT_SIZE), dtype=np.float32)
    oy = (_ASPECT_SIZE - new_h) // 2
    ox = (_ASPECT_SIZE - new_w) // 2
    asp_canvas[oy : oy + new_h, ox : ox + new_w] = asp_inner
    asp_smooth = ndimage.gaussian_filter(asp_canvas, sigma=0.55)
    max_a = float(asp_smooth.max())
    if max_a > 1e-6:
        asp_smooth = asp_smooth / max_a

    # 2. Stretched 20x20 canvas.
    str_canvas = _resize_float(crop_f, _STRETCH_SIZE, _STRETCH_SIZE)
    str_smooth = ndimage.gaussian_filter(str_canvas, sigma=0.45)
    max_s = float(str_smooth.max())
    if max_s > 1e-6:
        str_smooth = str_smooth / max_s

    # 3. Projection profiles from stretched smoothed canvas.
    hproj = _projection_profile(str_smooth, axis=1, bins=_PROJ_BINS)
    vproj = _projection_profile(str_smooth, axis=0, bins=_PROJ_BINS)

    # 4. Geometric descriptors.
    log_ar = math.log(float(w) / float(h))
    holes = _count_holes(crop_bin)
    ink_ratio = float(crop_bin.mean())

    return _GlyphFeatures(
        aspect_vec=_zero_mean_unit(asp_smooth),
        stretch_vec=_zero_mean_unit(str_smooth),
        aspect_raw=asp_smooth.ravel().astype(np.float32),
        hproj_vec=hproj,
        vproj_vec=vproj,
        log_ar=log_ar,
        holes=holes,
        ink_ratio=ink_ratio,
        min_dim=min(h, w),
    )


def _render_char_mask(ch: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> np.ndarray | None:
    """Render a single character cleanly onto a white canvas and return binary mask."""
    canvas_size = 112
    img = Image.new("L", (canvas_size, canvas_size), 255)
    draw = ImageDraw.Draw(img)
    try:
        bbox = draw.textbbox((0, 0), ch, font=font)
    except Exception:
        return None
    if bbox is None:
        return None
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    if bw <= 0 or bh <= 0:
        return None
    ox = (canvas_size - bw) // 2 - bbox[0]
    oy = (canvas_size - bh) // 2 - bbox[1]
    draw.text((ox, oy), ch, fill=0, font=font)
    arr = np.asarray(img, dtype=np.float32)
    mask = (255.0 - arr) > 96.0
    crop = _crop_tight(mask)
    if crop is None or crop.sum() < 4:
        return None
    return crop


def _load_candidate_fonts() -> list[tuple[str, ImageFont.ImageFont | ImageFont.FreeTypeFont]]:
    fonts: list[tuple[str, ImageFont.ImageFont | ImageFont.FreeTypeFont]] = []
    for fname in _CANDIDATE_FONTS:
        fpath = os.path.join(_WINDOWS_FONT_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            font = ImageFont.truetype(fpath, size=_RENDER_FONT_SIZE)
            fonts.append((fname, font))
        except Exception:
            continue
    # Always include PIL default fallback if no system fonts loaded (or for robustness).
    if not fonts:
        try:
            fonts.append(("pil_default", ImageFont.load_default(size=28)))
        except TypeError:
            fonts.append(("pil_default", ImageFont.load_default()))
    else:
        try:
            fonts.append(("pil_default", ImageFont.load_default(size=28)))
        except TypeError:
            pass
    return fonts


def _get_template_bank() -> _TemplateBank:
    """Build and cache the multi-font template bank at module level."""
    global _TEMPLATE_BANK_CACHE
    if _TEMPLATE_BANK_CACHE is not None:
        return _TEMPLATE_BANK_CACHE

    chars: list[str] = []
    font_names: list[str] = []
    aspect_list: list[np.ndarray] = []
    stretch_list: list[np.ndarray] = []
    aspect_raw_list: list[np.ndarray] = []
    hproj_list: list[np.ndarray] = []
    vproj_list: list[np.ndarray] = []
    log_ar_list: list[float] = []
    holes_list: list[int] = []
    ink_list: list[float] = []

    for fname, font in _load_candidate_fonts():
        # Detect .notdef glyph signature to skip unsupported Unicode symbols per font.
        notdef = _render_char_mask("\uffff", font)
        notdef_sig = None
        if notdef is not None:
            nd_feat = _extract_features(notdef)
            if nd_feat is not None:
                notdef_sig = (notdef.shape, nd_feat.aspect_vec)

        for ch in CAD_ALPHABET:
            mask = _render_char_mask(ch, font)
            if mask is None:
                continue
            feat = _extract_features(mask)
            if feat is None:
                continue
            if notdef_sig is not None and mask.shape == notdef_sig[0]:
                if float(np.dot(feat.aspect_vec, notdef_sig[1])) > 0.995:
                    continue
            chars.append(ch)
            font_names.append(fname)
            aspect_list.append(feat.aspect_vec)
            stretch_list.append(feat.stretch_vec)
            aspect_raw_list.append(feat.aspect_raw)
            hproj_list.append(feat.hproj_vec)
            vproj_list.append(feat.vproj_vec)
            log_ar_list.append(feat.log_ar)
            holes_list.append(feat.holes)
            ink_list.append(feat.ink_ratio)

    aspect_raw_mat = np.vstack(aspect_raw_list).astype(np.float32)
    char_to_indices: dict[str, list[int]] = {}
    for idx, ch in enumerate(chars):
        char_to_indices.setdefault(ch, []).append(idx)

    _TEMPLATE_BANK_CACHE = _TemplateBank(
        chars=chars,
        font_names=font_names,
        aspect_mat=np.vstack(aspect_list).astype(np.float32),
        stretch_mat=np.vstack(stretch_list).astype(np.float32),
        aspect_raw_mat=aspect_raw_mat,
        aspect_raw_sum=aspect_raw_mat.sum(axis=1).astype(np.float32),
        hproj_mat=np.vstack(hproj_list).astype(np.float32),
        vproj_mat=np.vstack(vproj_list).astype(np.float32),
        log_ar=np.asarray(log_ar_list, dtype=np.float32),
        holes=np.asarray(holes_list, dtype=np.int32),
        ink_ratio=np.asarray(ink_list, dtype=np.float32),
        char_to_indices={k: np.asarray(v, dtype=np.int32) for k, v in char_to_indices.items()},
    )
    return _TEMPLATE_BANK_CACHE


def _score_features(feat: _GlyphFeatures, bank: _TemplateBank) -> np.ndarray:
    """Compute similarity score in roughly [-1, 1] against all templates."""
    s_asp = bank.aspect_mat @ feat.aspect_vec
    s_str = bank.stretch_mat @ feat.stretch_vec
    s_hp = bank.hproj_mat @ feat.hproj_vec
    s_vp = bank.vproj_mat @ feat.vproj_vec

    # Soft Dice/IoU on raw smoothed aspect-preserving canvas.
    q_sum = float(feat.aspect_raw.sum())
    inter = bank.aspect_raw_mat @ feat.aspect_raw
    s_dice = (2.0 * inter) / np.maximum(bank.aspect_raw_sum + q_sum, 1e-6)

    # Soft aspect ratio and hole count penalties.
    ar_diff = np.abs(bank.log_ar - feat.log_ar)
    ar_pen = np.minimum(0.35, 0.16 * np.maximum(0.0, ar_diff - 0.12))

    hole_diff = np.minimum(2, np.abs(bank.holes - feat.holes)).astype(np.float32)
    # At very small pixel sizes, 1px anti-aliasing gaps can close or open false holes.
    hole_weight = 0.025 if feat.min_dim < 10 else 0.055
    hole_pen = hole_weight * hole_diff

    scores = (
        0.38 * s_asp
        + 0.24 * s_str
        + 0.18 * s_dice
        + 0.10 * s_hp
        + 0.10 * s_vp
        - ar_pen
        - hole_pen
    )
    return scores


def _match_mask(
    mask: np.ndarray,
    bank: _TemplateBank,
    rot_k: int = 0,
    top_k: int = 5,
) -> tuple[str, float, list[tuple[str, float]]]:
    """Match a 2D glyph mask against the template bank.

    rot_k=0 matches upright; rot_k=-1 rotates CW 90 deg to match CAD -90 deg
    (CCW bottom-to-top) rotated glyphs against upright templates.
    """
    m = np.rot90(mask, k=rot_k) if rot_k != 0 else mask
    feat = _extract_features(m)
    if feat is None:
        return "", 0.0, []
    scores = _score_features(feat, bank)

    # Aggregate best score per unique character.
    char_best: dict[str, float] = {}
    for ch, idxs in bank.char_to_indices.items():
        char_best[ch] = float(scores[idxs].max())
    ranked = sorted(char_best.items(), key=lambda kv: kv[1], reverse=True)
    best_ch, best_score = ranked[0]
    return best_ch, best_score, ranked[:top_k]


@dataclass
class _GlyphItem:
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray  # local tight bool mask matching (y1-y0, x1-x0)
    area: int
    matches: dict[int, tuple[str, float, list[tuple[str, float]]]] = field(default_factory=dict)

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5


def _extract_glyph_items(artifacts: PreprocessArtifacts) -> list[_GlyphItem]:
    items: list[_GlyphItem] = []
    text_mask = artifacts.text_mask
    img_h = artifacts.height
    img_w = artifacts.width

    for g in artifacts.glyph_components:
        x0, y0, x1, y1 = int(g.bbox[0]), int(g.bbox[1]), int(g.bbox[2]), int(g.bbox[3])
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(img_w, x1)
        y1 = min(img_h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        bw, bh = x1 - x0, y1 - y0
        local_mask: np.ndarray | None = None
        if g.mask is not None:
            gm = np.asarray(g.mask)
            if gm.ndim == 2 and gm.shape == (bh, bw):
                local_mask = gm > 0
            elif gm.ndim == 2 and gm.shape == (img_h, img_w):
                local_mask = gm[y0:y1, x0:x1] > 0
        if local_mask is None and text_mask is not None:
            tm = np.asarray(text_mask)
            if tm.ndim == 2 and tm.shape == (img_h, img_w):
                local_mask = tm[y0:y1, x0:x1] > 0
        if local_mask is None:
            continue
        area = int(local_mask.sum())
        if area < 2:
            continue
        # Tighten bbox inside local mask.
        ys, xs = np.nonzero(local_mask)
        if xs.size == 0:
            continue
        ty0, ty1 = int(ys.min()), int(ys.max()) + 1
        tx0, tx1 = int(xs.min()), int(xs.max()) + 1
        items.append(
            _GlyphItem(
                x0=x0 + tx0,
                y0=y0 + ty0,
                x1=x0 + tx1,
                y1=y0 + ty1,
                mask=local_mask[ty0:ty1, tx0:tx1].copy(),
                area=area,
            )
        )
    return items


def _merge_two_items(a: _GlyphItem, b: _GlyphItem) -> _GlyphItem:
    nx0 = min(a.x0, b.x0)
    ny0 = min(a.y0, b.y0)
    nx1 = max(a.x1, b.x1)
    ny1 = max(a.y1, b.y1)
    merged = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
    merged[a.y0 - ny0 : a.y1 - ny0, a.x0 - nx0 : a.x1 - nx0] |= a.mask
    merged[b.y0 - ny0 : b.y1 - ny0, b.x0 - nx0 : b.x1 - nx0] |= b.mask
    return _GlyphItem(x0=nx0, y0=ny0, x1=nx1, y1=ny1, mask=merged, area=int(merged.sum()))


def _split_mask_by_valleys(
    mask: np.ndarray,
    *,
    vertical_text: bool,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Split a wide horizontal (or tall vertical) touching glyph mask at ink projection valleys."""
    h, w = mask.shape
    proj = mask.sum(axis=1 if vertical_text else 0).astype(np.int32)
    major = h if vertical_text else w
    minor = max(1, w if vertical_text else h)
    min_step = max(4, int(0.42 * minor))

    # Candidate split points where ink count drops to <= 2 pixels.
    cuts: list[int] = [0]
    i = min_step
    while i < major - min_step:
        window_end = min(major - min_step, i + max(3, int(0.35 * minor)))
        if int(proj[i]) <= 2:
            # Find deepest local minimum within a short window.
            best = i + int(np.argmin(proj[i : window_end + 1]))
            cuts.append(best)
            i = best + min_step
        else:
            i += 1
    cuts.append(major)
    if len(cuts) <= 2:
        return []

    pieces: list[tuple[int, int, int, int, np.ndarray]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            continue
        sub = mask[a:b, :] if vertical_text else mask[:, a:b]
        ys, xs = np.nonzero(sub)
        if ys.size < 3:
            continue
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1
        crop = sub[sy0:sy1, sx0:sx1].copy()
        if vertical_text:
            pieces.append((sx0, a + sy0, sx1, a + sy1, crop))
        else:
            pieces.append((a + sx0, sy0, a + sx1, sy1, crop))
    return pieces if len(pieces) >= 2 else []


def _split_touching_glyphs(items: list[_GlyphItem], gray: np.ndarray | None) -> list[_GlyphItem]:
    """Split wide horizontal (or tall vertical) multi-character blobs using core thresholding & valleys."""
    if not items:
        return items
    from scipy import ndimage as _ndi

    h_img, w_img = gray.shape[:2] if gray is not None and gray.ndim == 2 else (0, 0)
    out: list[_GlyphItem] = []

    for it in items:
        is_horiz_blob = it.w >= 1.38 * it.h and 6 <= it.h <= 28
        is_vert_blob = it.h >= 2.25 * it.w and 6 <= it.w <= 24
        if not (is_horiz_blob or is_vert_blob):
            out.append(it)
            continue

        # Stage 1: tighter core threshold + 4-connectivity on grayscale crop.
        candidates: list[tuple[int, int, int, int, np.ndarray]] = []
        if gray is not None and gray.ndim == 2 and 0 <= it.y0 < it.y1 <= h_img and 0 <= it.x0 < it.x1 <= w_img:
            crop_gray = gray[it.y0 : it.y1, it.x0 : it.x1]
            # Threshold only strong core strokes to break faint anti-aliased inter-glyph bridges.
            thresh = min(165.0, float(np.percentile(crop_gray, 55)))
            core = (crop_gray < thresh) & it.mask
            if int(core.sum()) >= 6:
                lbl, n = _ndi.label(core)  # 4-connectivity cross structure
                if n >= 2:
                    slices = _ndi.find_objects(lbl)
                    for idx in range(1, n + 1):
                        sl = slices[idx - 1]
                        if sl is None:
                            continue
                        sub_m = (lbl[sl] == idx).copy()
                        area = int(sub_m.sum())
                        if area < 3:
                            continue
                        sy0, sy1 = sl[0].start, sl[0].stop
                        sx0, sx1 = sl[1].start, sl[1].stop
                        candidates.append((it.x0 + sx0, it.y0 + sy0, it.x0 + sx1, it.y0 + sy1, sub_m))

        if len(candidates) < 2:
            # Stage 2: direct projection valley split on original mask.
            raw_pieces = _split_mask_by_valleys(it.mask, vertical_text=is_vert_blob)
            if len(raw_pieces) >= 2:
                candidates = [
                    (it.x0 + sx0, it.y0 + sy0, it.x0 + sx1, it.y0 + sy1, m)
                    for sx0, sy0, sx1, sy1, m in raw_pieces
                ]
            else:
                out.append(it)
                continue
        else:
            # Recursively valley-split any sub-blob that is still wide/tall.
            refined: list[tuple[int, int, int, int, np.ndarray]] = []
            for x0, y0, x1, y1, m in candidates:
                cw, ch = x1 - x0, y1 - y0
                if (is_horiz_blob and cw >= 1.45 * ch) or (is_vert_blob and ch >= 1.55 * cw):
                    sub_pieces = _split_mask_by_valleys(m, vertical_text=is_vert_blob)
                    if len(sub_pieces) >= 2:
                        refined.extend(
                            (x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1, sm)
                            for sx0, sy0, sx1, sy1, sm in sub_pieces
                        )
                        continue
                refined.append((x0, y0, x1, y1, m))
            candidates = refined

        if len(candidates) < 2:
            out.append(it)
            continue

        for x0, y0, x1, y1, m in candidates:
            ys, xs = np.nonzero(m)
            if ys.size < 3:
                continue
            out.append(
                _GlyphItem(
                    x0=int(x0),
                    y0=int(y0),
                    x1=int(x1),
                    y1=int(y1),
                    mask=m,
                    area=int(ys.size),
                )
            )
    return out


def _premerge_split_glyphs(items: list[_GlyphItem], bank: _TemplateBank) -> list[_GlyphItem]:
    """Safely re-combine split multi-component glyphs (±, i, j, :)."""
    if len(items) < 2:
        return items
    used = [False] * len(items)
    merged_out: list[_GlyphItem] = []

    # Sort top-to-bottom so upper parts find lower parts deterministically.
    order = sorted(range(len(items)), key=lambda i: (items[i].y0, items[i].x0))
    # Only the upper part of a split character can own the lower one.
    tree = cKDTree([(it.cx, it.y0) for it in items])
    for i in order:
        if used[i]:
            continue
        a = items[i]
        best_j: int | None = None
        best_item: _GlyphItem | None = None

        near = tree.query_ball_point((a.cx, a.y1), max(12, 2 * a.w, a.h))
        for j in sorted(near, key=lambda k: (items[k].y0, items[k].x0)):
            if i == j or used[j] or items[j].y0 < a.y0:
                continue
            b = items[j]
            vgap = b.y0 - a.y1
            if vgap < -2:
                continue
            max_w = max(a.w, b.w)
            if vgap > max(8.0, 1.8 * max_w):
                continue
            if abs(a.cx - b.cx) > 0.50 * max_w:
                continue

            # Case 1: Split ± (upper '+'-like cross above thin horizontal '-').
            if (
                b.h <= 0.45 * b.w
                and 0.55 <= b.w / max(1.0, a.w) <= 1.65
                and 0.60 <= a.h / max(1.0, a.w) <= 1.45
                and vgap <= 0.70 * max_w
            ):
                comb = _merge_two_items(a, b)
                if comb.h <= 1.75 * comb.w:
                    ch_c, sc_c, ranked_c = _match_mask(comb.mask, bank, rot_k=0)
                    pm_score = next((s for c, s in ranked_c if c == "±"), 0.0)
                    if ch_c == "±" and sc_c >= 0.58:
                        ch_a, sc_a, _ = _match_mask(a.mask, bank, rot_k=0)
                        if ch_a == "+" or pm_score >= max(0.68, sc_a - 0.05):
                            best_j = j
                            best_item = comb
                            break

            # Case 2: Split 'i' or 'j' (tiny square dot above tall narrow stem).
            if (
                a.h <= 0.38 * b.h
                and 0.45 <= a.w / max(1.0, a.h) <= 2.2
                and b.w <= 0.75 * b.h
                and vgap <= 0.55 * b.h
                and a.w <= 1.8 * b.w
            ):
                comb = _merge_two_items(a, b)
                if comb.w <= 0.65 * comb.h:
                    ch_c, sc_c, _ = _match_mask(comb.mask, bank, rot_k=0)
                    if ch_c in ("i", "j") and sc_c >= 0.62:
                        best_j = j
                        best_item = comb
                        break

            # Case 3: Split ':' (two tiny dots stacked vertically).
            if (
                a.area <= 28
                and b.area <= 28
                and max(a.w, a.h) <= 6
                and max(b.w, b.h) <= 6
                and 0.45 <= a.w / max(1.0, a.h) <= 2.2
                and 0.45 <= b.w / max(1.0, b.h) <= 2.2
                and 0.5 <= a.h / max(1.0, b.h) <= 2.0
                and 0.5 <= a.w / max(1.0, b.w) <= 2.0
                and 0.4 * max(a.h, b.h) <= vgap <= 4.5 * max(a.h, b.h)
            ):
                comb = _merge_two_items(a, b)
                ch_c, sc_c, _ = _match_mask(comb.mask, bank, rot_k=0)
                if ch_c == ":" and sc_c >= 0.62:
                    best_j = j
                    best_item = comb
                    break

        if best_j is not None and best_item is not None:
            used[i] = True
            used[best_j] = True
            merged_out.append(best_item)
        else:
            used[i] = True
            merged_out.append(a)

    return merged_out


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> list[list[int]]:
        buckets: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            buckets.setdefault(self.find(i), []).append(i)
        return list(buckets.values())


def _is_horiz_neighbor(a: _GlyphItem, b: _GlyphItem) -> bool:
    max_h = max(a.h, b.h)
    min_h = min(a.h, b.h)
    if max_h <= 0 or min_h <= 0:
        return False
    h_gap = max(b.x0 - a.x1, a.x0 - b.x1)
    if h_gap > 0.90 * max_h or h_gap < -0.55 * min(a.w, b.w):
        return False
    if abs(a.cy - b.cy) > 0.55 * max_h:
        return False
    # Normal height compatibility.
    if max_h <= 2.2 * min_h:
        return True
    # Allow tiny punctuation ('.', '-') to attach to a full-height neighbor.
    small, large = (a, b) if a.h < b.h else (b, a)
    if (
        small.h <= 0.45 * large.h
        and small.w <= 1.25 * large.h
        and small.y0 >= large.y0 - 0.15 * large.h
        and small.y1 <= large.y1 + 0.20 * large.h
        and h_gap <= 0.75 * large.h
    ):
        return True
    return False


def _is_vert_neighbor(a: _GlyphItem, b: _GlyphItem) -> bool:
    max_w = max(a.w, b.w)
    min_w = min(a.w, b.w)
    if max_w <= 0 or min_w <= 0:
        return False
    v_gap = max(b.y0 - a.y1, a.y0 - b.y1)
    if v_gap > 0.95 * max_w or v_gap < -0.55 * min(a.h, b.h):
        return False
    if abs(a.cx - b.cx) > 0.50 * max_w:
        return False
    if max_w <= 2.2 * min_w:
        return True
    # Allow rotated tiny punctuation ('.', '-') to attach vertically.
    small, large = (a, b) if a.w < b.w else (b, a)
    if (
        small.w <= 0.45 * large.w
        and small.h <= 1.25 * large.w
        and small.x0 >= large.x0 - 0.15 * large.w
        and small.x1 <= large.x1 + 0.20 * large.w
        and v_gap <= 0.75 * large.w
    ):
        return True
    return False


def _match_run_orientation(
    items: list[_GlyphItem],
    indices: list[int],
    bank: _TemplateBank,
    rot_k: int,
) -> tuple[float, list[tuple[str, float, list[tuple[str, float]]]]]:
    results: list[tuple[str, float, list[tuple[str, float]]]] = []
    for idx in indices:
        item = items[idx]
        if rot_k not in item.matches:
            item.matches[rot_k] = _match_mask(item.mask, bank, rot_k=rot_k)
        results.append(item.matches[rot_k])
    avg = sum(r[1] for r in results) / max(1, len(results))
    return avg, results


def _cluster_runs(
    items: list[_GlyphItem],
    bank: _TemplateBank,
) -> list[tuple[list[int], float]]:
    """Cluster glyphs into (indices, rotate_deg) runs."""
    n = len(items)
    if n == 0:
        return []

    # 1. Pre-compute candidate horizontal & vertical components.
    uf_v = _UnionFind(n)
    h_deg = [0] * n
    horizontal = []
    tree = cKDTree([(it.cx, it.cy) for it in items])
    for i, item in enumerate(items):
        # The larger glyph owns the search radius, including gaps and punctuation.
        span = max(item.w, item.h)
        for j in tree.query_ball_point((item.cx, item.cy), 2.1 * span):
            if (max(items[j].w, items[j].h), j) >= (span, i):
                continue
            if _is_horiz_neighbor(item, items[j]):
                horizontal.append((i, j))
                h_deg[i] += 1
                h_deg[j] += 1
            if _is_vert_neighbor(item, items[j]):
                uf_v.union(i, j)

    # 2. Detect true vertical (-90 deg rotated) runs.
    assigned_vert: set[int] = set()
    runs: list[tuple[list[int], float]] = []

    for group in uf_v.groups():
        if len(group) < 2:
            continue
        # Order bottom-to-top (descending cy) for SVG rotate(-90).
        g_sorted = sorted(group, key=lambda idx: -items[idx].cy)
        # Measure layout elongation.
        xs0 = min(items[i].x0 for i in g_sorted)
        xs1 = max(items[i].x1 for i in g_sorted)
        ys0 = min(items[i].y0 for i in g_sorted)
        ys1 = max(items[i].y1 for i in g_sorted)
        box_w = max(1, xs1 - xs0)
        box_h = max(1, ys1 - ys0)
        if box_h < 1.15 * box_w:
            continue

        avg_rot, _ = _match_run_orientation(items, g_sorted, bank, rot_k=-1)
        avg_up, _ = _match_run_orientation(items, g_sorted, bank, rot_k=0)

        # Also check if any member belongs to a strong horizontal run.
        in_horiz_run = sum(1 for i in g_sorted if h_deg[i] > 0)
        aspect_bias = 0.0
        avg_ar = sum(items[i].w / max(1.0, items[i].h) for i in g_sorted) / len(g_sorted)
        if avg_ar > 1.12:
            aspect_bias = 0.04

        if in_horiz_run == 0:
            is_vert = (avg_rot + aspect_bias) >= avg_up + 0.015 and avg_rot >= 0.42
        else:
            # Must beat upright decisively when competing with horizontal neighbors.
            is_vert = (avg_rot + aspect_bias) >= avg_up + 0.08 and avg_rot >= 0.55

        if is_vert:
            runs.append((g_sorted, -90.0))
            assigned_vert.update(g_sorted)

    # 3. Cluster remaining glyphs horizontally.
    uf_hr = _UnionFind(n)
    for i, j in horizontal:
        if i not in assigned_vert and j not in assigned_vert:
            uf_hr.union(i, j)

    for g_idx in uf_hr.groups():
        if g_idx[0] in assigned_vert:
            continue
        g_sorted = sorted(g_idx, key=lambda idx: (items[idx].x0, items[idx].cx))
        runs.append((g_sorted, 0.0))

    return runs


def _refine_char_with_run_geometry(
    ch: str,
    ranked: list[tuple[str, float]],
    item: _GlyphItem,
    run_top: float,
    run_bot: float,
    run_h: float,
    rot_deg: float,
) -> str:
    """Resolve size/position-sensitive characters (., -, x, X, ×) using run geometry."""
    if rot_deg != 0.0:
        # In -90° rotated coordinates, height is x-span and baseline is right edge.
        glyph_h = float(item.w)
        glyph_w = float(item.h)
        glyph_bot_rel = (run_bot - item.x0) / max(1.0, run_h)
        glyph_cy_rel = (run_bot - item.cx) / max(1.0, run_h)
    else:
        glyph_h = float(item.h)
        glyph_w = float(item.w)
        glyph_bot_rel = (item.y1 - run_top) / max(1.0, run_h)
        glyph_cy_rel = (item.cy - run_top) / max(1.0, run_h)

    score_map = dict(ranked)
    best_sc = ranked[0][1] if ranked else 0.0

    # Tiny dot/dash disambiguation relative to full run height.
    if run_h >= 8.0 and glyph_h <= 0.36 * run_h:
        ar = glyph_w / max(1.0, glyph_h)
        # Small mark sitting flush on the baseline is a period even if 2x1 px.
        if glyph_h <= 0.25 * run_h and glyph_w <= 0.30 * run_h and glyph_bot_rel >= 0.85:
            return "."
        if ar >= 1.55 and 0.25 <= glyph_cy_rel <= 0.78:
            if "-" in score_map and score_map["-"] >= best_sc - 0.12:
                return "-"
            return "-"
        if 0.45 <= ar <= 1.60 and glyph_bot_rel >= 0.72:
            if "." in score_map and score_map["."] >= best_sc - 0.12:
                return "."
            return "."

    # x / X / × disambiguation based on relative height and baseline offset.
    if ch in ("x", "X", "×") and run_h >= 10.0:
        h_ratio = glyph_h / run_h
        if h_ratio < 0.85:
            # Raised above baseline strongly hints multiplication sign '×'.
            if glyph_bot_rel < 0.86 and "×" in score_map and score_map["×"] >= best_sc - 0.08:
                return "×"
            return "x"
        if h_ratio >= 0.88:
            return "X"

    # Generic case disambiguation for shape-identical pairs when run has full-height chars.
    if ch in ("o", "O", "c", "C", "s", "S", "z", "Z", "u", "U", "v", "V", "w", "W") and run_h >= 10.0:
        h_ratio = glyph_h / run_h
        if h_ratio >= 0.88 and ch.islower():
            return ch.upper()
        if h_ratio < 0.80 and ch.isupper() and ch != "O":
            return ch.lower()

    return ch


def _normalize_token(chars: list[str], confs: list[float], rot_deg: float) -> str:
    """Apply CAD-context disambiguation to a recognized token string."""
    if not chars:
        return ""
    s = "".join(chars)

    # Protect explicit rebar notation (e.g. 6B25, 4Φ20), excluding dimension-like *B00.
    # WinRT may return a lower-case diameter, an O/I/S lookalike, or an Ø glyph.
    # Canonicalize those variants only in this numeric context.
    if _REBAR_PATTERN.match(s) and not re.search(r"[Bb]00$", s):
        return s.replace("b", "B").replace("φ", "Φ").replace("Ø", "Φ").replace("ø", "Φ").replace("⌀", "Φ")

    out = list(chars)
    n = len(out)

    # Handle numeric-like strings with possible sign/prefix and decimal point.
    numeric_allowed = set("0123456789OoQqIl|SsZz.")
    core_start = 1 if (n >= 2 and out[0] in ("±", "+", "-")) else 0
    core = out[core_start:]
    digit_count = sum(1 for c in core if c.isdigit())

    if len(core) >= 2 and digit_count >= 1 and all(c in numeric_allowed for c in core):
        # Replace O/o/Q -> 0, I/l/| -> 1, and S/s/Z/z when supported by digit neighbors.
        for i in range(core_start, n):
            c = out[i]
            if c in ("O", "o", "Q"):
                out[i] = "0"
            elif c in ("I", "l", "|"):
                out[i] = "1"
            elif c in ("S", "s"):
                left_d = i > core_start and out[i - 1].isdigit()
                right_d = i + 1 < n and out[i + 1].isdigit()
                if (left_d and right_d) or (digit_count >= 2 and len(core) >= 3 and i > core_start):
                    out[i] = "5"
            elif c in ("Z", "z"):
                left_d = i > core_start and out[i - 1].isdigit()
                right_d = i + 1 < n and out[i + 1].isdigit()
                if left_d and right_d:
                    out[i] = "2"

    # Disambiguate B -> 8 in purely numeric dimension strings (e.g. 1B00 -> 1800)
    # while keeping valid rebar notation like 6B25 / 4B20 intact.
    if (
        len(core) >= 3
        and digit_count >= 1
        and "B" in core
        and all(c.isdigit() or c == "B" for c in core)
        and (s.endswith("00") or core.count("B") >= 2 or (rot_deg != 0.0 and len(core) >= 4))
    ):
        for i in range(core_start, n):
            if out[i] == "B":
                out[i] = "8"

    # Re-check 6B25-like tokens after minor cleanup (e.g. 6B2S -> 6B25).
    # The same path handles WinRT's lower-case/alternate diameter glyphs.
    if (
        n >= 4 and out[0].isdigit()
        and out[1] in ("B", "b", "Φ", "φ", "Ø", "ø", "⌀")
        and all(c in "0123456789OoIlSs" for c in out[2:])
    ):
        if out[1] in ("b", "φ", "Ø", "ø", "⌀"):
            out[1] = "B" if out[1] == "b" else "Φ"
        for i in range(2, n):
            if out[i] in ("O", "o"):
                out[i] = "0"
            elif out[i] in ("I", "l"):
                out[i] = "1"
            elif out[i] in ("S", "s"):
                out[i] = "5"

    # Extend the same substitutions to an explicitly CAD-scoped suffix. A
    # beam/level prefix or a numeric dimension gives the following characters
    # enough context to repair O/D, I/l, S/5 and Z/2. Plain words and ordinary
    # A/B/C labels deliberately never enter this path.
    token = "".join(out)
    prefix = re.match(
        r"(?i)^(?:LH|LD|XZG(?:KL?|L)|W?KL|KZL|JZL|WL|LL|GL|层高|标高)"
        r"(?=[0-9OoDdIiLl|SsZz.+:：()x×])",
        token,
    )
    dimension = re.search(
        r"[0-9OoDdIiLl|SsZz.]+[x×][0-9OoDdIiLl|SsZz.]+", token,
    )
    numeric_context = prefix is not None or dimension is not None or (
        len(core) >= 2 and digit_count >= 1 and all(c in numeric_allowed for c in core)
    )
    if numeric_context:
        start = prefix.end() if prefix is not None else 0
        suffix_has_digit = any(c.isdigit() for c in out[start:])
        for i in range(start, n):
            c = out[i]
            if c in ("O", "o", "D", "d") and suffix_has_digit:
                out[i] = "0"
            elif c in ("I", "i", "l", "|") and suffix_has_digit:
                out[i] = "1"
            elif c in ("S", "s") and suffix_has_digit:
                out[i] = "5"
            elif c in ("Z", "z") and suffix_has_digit:
                out[i] = "2"
            elif c == "×" and dimension is not None:
                out[i] = "x"

    # Single-glyph numeric / common vertical normalization: no forced rewrite for "A"/"B"/"1".
    # Only fix pure '|' -> '1' for confident single vertical bar if needed.
    if n == 1 and out[0] == "|":
        out[0] = "1"

    return "".join(out)


def _estimate_font_size(items: list[_GlyphItem], indices: list[int], chars: list[str], rot_deg: float) -> float:
    """Estimate SVG font_size from median glyph bounding height."""
    heights: list[float] = []
    ref_heights: list[float] = []
    for idx, ch in zip(indices, chars, strict=True):
        h = float(items[idx].w) if rot_deg != 0.0 else float(items[idx].h)
        heights.append(h)
        if ch not in _SMALL_PUNCT_CHARS and ch not in ("+", "×", "x", "o", "c", "s", "z", "u", "v", "w"):
            ref_heights.append(h)
    use = ref_heights if ref_heights else heights
    if not use:
        return 14.0
    med_h = float(np.median(np.asarray(use, dtype=np.float32)))
    return float(max(8.0, min(96.0, 1.22 * med_h)))


def violates_template_negative_space(
    patch: np.ndarray, template: np.ndarray, *, ink_threshold: int = 240,
) -> bool:
    """Check the gap in a dotted stem and the clear ends of thin strokes.

    Gray8 uses dark ink. Boolean arrays are already foreground masks. A tight
    featureless bar needs evidence of clear ends before it can be a dash.
    """
    if patch.shape != template.shape or patch.ndim != 2:
        raise ValueError("Expected equally sized 2-D glyph patches")
    actual = patch if patch.dtype == bool else patch < ink_threshold
    expected = template if template.dtype == bool else template < ink_threshold
    if actual.shape[1] > actual.shape[0]:
        actual, expected = actual.T, expected.T
    if not expected.any():
        return bool(actual.any())
    rows, cols = np.nonzero(expected)
    first, last = rows.min(), rows.max()
    length = last - first + 1
    if length < 2 * (cols.max() - cols.min() + 1):
        return False
    filled = actual[first:last + 1]
    blank = ~expected[first:last + 1].any(axis=1)
    if blank.any() and filled[blank].any(axis=1).all():
        return True
    # A dimension line continues through the margin. A bounded minus sign
    # or the serif of a real digit has a distinct endpoint or profile.
    continuous = filled.all(axis=0)
    if continuous.any():
        if first == 0 and last + 1 == len(actual):
            return bool(filled.all() or (filled == filled[0]).all())
        ends = actual[[max(0, first - 1), min(len(actual) - 1, last + 1)]]
        continues = ends[:, continuous].any(axis=1)
        # A bounded dash may abut a numeral, which has ink to the sides
        # of the stroke. A line ending inside the patch has no such ink.
        return bool(continues.all() or (continues & ~ends[:, ~continuous].any(axis=1)).any())
    return False


def _stem_continues(source: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> bool:
    """Look beyond a tight stem in the original ink, including past junctions."""
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(source.shape[1], x1), min(source.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return False
    if x1 - x0 > y1 - y0:
        source = source.T
        x0, y0, x1, y1 = y0, x0, y1, x1
    length = y1 - y0
    # A dot gap or a serif can interrupt the stem. Require strong support
    # inside the glyph and several uninterrupted pixels beyond either tip.
    depth = max(4, min(12, (length + 1) // 2))
    top = max(0, y0 - depth)
    patch = source[top:y1 + depth, x0:x1]
    ink = patch if patch.dtype == bool else patch < 240
    start, stop = y0 - top, y1 - top
    stem = np.count_nonzero(ink[start:stop], axis=0) >= 0.6 * length
    for end in (ink[:start + 1], ink[stop - 1:]):
        if len(end) == depth + 1 and (stem & end.all(axis=0)).any():
            return True
    return False


@lru_cache(maxsize=1)
def _native_templates():
    """Keep FreeType hinting, coverage, bearings and advances at small sizes."""
    templates = []
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            face = ImageFont.truetype(name, 12)
        except OSError:
            continue
        for size in range(10, 19):
            font = face.font_variant(size=size)
            for ch in CAD_ALPHABET:
                image = Image.new("L", (size * 3, size * 2), 255)
                ImageDraw.Draw(image).text((size, size), ch, font=font, anchor="ls", fill=0)
                g = np.asarray(image)
                y, x = np.where(g < 255)
                if len(x) < 3:
                    continue
                values = g[y, x]
                if np.count_nonzero(values) < 2:
                    continue
                # Include a white margin so a bar cannot match an arbitrary
                # subsegment of a continuous CAD stroke.
                template = g[y.min()-1:y.max()+2, x.min()-1:x.max()+2].copy()
                templates.append((name, size, ch, font.getlength(ch), y - size, x - size, values, template))
    return templates


def _native_runs(gray):
    """Find clean antialiased glyphs even when thresholding joins adjacent letters."""
    results = []
    for vertical in (False, True):
        g = np.rot90(gray, -1) if vertical else gray
        h, w = g.shape
        ys, xs = np.where((g > 0) & (g < 255))
        if not len(xs) or len(xs) > g.size * 0.15:
            continue
        levels = g[ys, xs].astype(int)
        order = levels.argsort()
        counts = np.bincount(levels, minlength=256)
        ends = counts.cumsum()
        rows = defaultdict(list)
        for name, size, ch, advance, dy, dx, values, template in _native_templates():
            # Try several rare coverage pairs so a crossing line can obscure one pair.
            anchors = np.flatnonzero(values)
            ranked = anchors[counts[values[anchors]].argsort()]
            seen = set()
            for a, b in zip(ranked[:6:2], ranked[1:6:2], strict=False):
                v = values[a]
                idx = order[ends[v] - counts[v] : ends[v]]
                x, y = xs[idx] - dx[a], ys[idx] - dy[a]
                inside = (x + dx.min() >= 0) & (x + dx.max() < w) & (y + dy.min() >= 0) & (y + dy.max() < h)
                x, y = x[inside], y[inside]
                matched = g[y + dy[b], x + dx[b]] == values[b]
                for u, base in zip(x[matched], y[matched], strict=True):
                    if (u, base) in seen:
                        continue
                    seen.add((u, base))
                    actual = g[base + dy, u + dx]
                    # A drawing stroke can darken part of a glyph, never lighten it.
                    if np.mean(actual == values) >= 0.70 and np.all(actual <= values):
                        left, top = u + dx.min() - 1, base + dy.min() - 1
                        th, tw = template.shape
                        if left < 0 or top < 0 or left + tw > w or top + th > h:
                            continue
                        if violates_template_negative_space(g[top:top+th, left:left+tw], template):
                            continue
                        if ch in _STEM_CHARS and _stem_continues(
                            g, left + 1, top + 1, left + tw - 1, top + th - 1,
                        ):
                            continue
                        rows[name, size, int(base)].append((int(u), ch, advance, len(dx)))
        for (_, size, base), hits in rows.items():
            run = []
            end = 0.0
            for hit in sorted(hits) + [None]:
                if run and hit and hit[0] < end - 1.5:
                    continue
                if run and (not hit or hit[0] > end + size * 0.55):
                    start = run[0][0]
                    token = ""
                    for i, (u, ch, _, _) in enumerate(run):
                        if i and u - run[i - 1][0] - run[i - 1][2] > size * 0.18:
                            token += " "
                        token += ch
                    if any(c.isalnum() for c in token):
                        x, y = (base, w - start) if vertical else (start, base)
                        t = TextPrimitive(x, y, token, size, -90 if vertical else 0, x, y)
                        t.glyph_placements = tuple(
                            (ch, float(base if vertical else u), float(w - u if vertical else base),
                             float(size), t.rotate_deg)
                            for u, ch, _, _ in run
                        )
                        box = (
                            (base - size, w - end, base + 2, w - start)
                            if vertical
                            else (start, base - size, end, base + 2)
                        )
                        results.append((sum(r[3] for r in run), box, t))
                    run = []
                if hit:
                    run.append(hit)
                    end = hit[0] + hit[2]
    accepted = []
    for _, box, t in sorted(results, key=lambda r: -r[0]):
        l, top, r, bot = box
        if not any(min(r, b) - max(l, a) > 1 and min(bot, d) - max(top, c) > 1 for (a, c, b, d), _ in accepted):
            accepted.append((box, t))
    return accepted


_WINRT_SCRIPT = Path(__file__).with_name("winrt_ocr.ps1")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCT_MAP = str.maketrans({
    "．": ".",
    "·": ".",
    "。": ".",
    "：": ":",
    "；": ";",
    "＊": "*",
    "－": "-",
    "（": "(",
    "）": ")",
    "，": ",",
    "　": " ",
})
_NOISE_ONLY_RE = re.compile(r"^[\s.,;:!?/\\|'`~^_=\-+\(\)\[\]{}、]+$")


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _normalize_winrt_word(text: str) -> str:
    raw = text.strip()
    mapped = raw.translate(_PUNCT_MAP)
    # Keep the CAD fullwidth colon as authored. It is a semantic glyph in
    # labels such as ``LH：5390`` and is distinct from comma/period noise.
    text = "".join("：" if source == "：" else target for source, target in zip(raw, mapped, strict=True))
    if not text:
        return ""
    # A word without a digit has no numeric CAD context. In particular, a
    # lone vertical stroke between CJK glyphs must not become the digit 1,
    # and labels such as OFFICE, WC, ISO, KL, and KZ must remain literal.
    if not any(ch.isdigit() for ch in text):
        return text
    # Use the same CAD-context rules as the local matcher before WinRT words
    # participate in line grouping. The final candidate pass repeats this on
    # the joined token, which covers OCR words split around punctuation.
    return _normalize_token(list(text), [1.0] * len(text), 0.0)


def _is_standalone_stroke_punctuation(token: str) -> bool:
    """Reject punctuation-only OCR runs produced by long CAD strokes."""
    compact = token.strip()
    return bool(compact) and all(ch in _STANDALONE_STROKE_PUNCT for ch in compact)


def _fix_cjk_hyphen_confusion(token: str) -> str:
    """Convert WinRT's '一' (U+4E00) hyphen confusion back to '-' between ASCII chars."""
    return re.sub(r"(?<=[A-Za-z0-9])一(?=[A-Za-z0-9])", "-", token)



# All coordinates below are continuous pixel edges. Positive angles run
# clockwise on the original canvas. (u, v) are coordinates in the reading frame.
_Box = tuple[float, float, float, float]
_Candidate = tuple[_Box, TextPrimitive]
_PAGE_SIDE = 2048
_MAX_PAGES = 16
_GUTTER = 8


def _rotate(x: float, y: float, angle: float) -> tuple[float, float]:
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    return c * x - s * y, s * x + c * y


@dataclass(frozen=True, slots=True)
class _Strip:
    angle: float
    u: float
    v: float
    width: float
    height: float
    scale: float
    priority: float
    baseline_error: float = 0.0
    stretch: float = 1.0
    margin: int = 0

    def size(self) -> tuple[int, int]:
        width = self.width * self.stretch
        scale = min(self.scale, (_PAGE_SIDE - 2 * _GUTTER) / max(width, self.height))
        return max(1, round(width * scale)), max(1, round(self.height * scale))


@dataclass(frozen=True, slots=True)
class _Slot:
    strip: _Strip
    left: int
    top: int
    width: int
    height: int

    def to_source(self, x: float, y: float) -> tuple[float, float]:
        # Use the actual rounded scales, including the crop margin.
        u = self.strip.u + (x - self.left) * self.strip.width / self.width
        v = self.strip.v + (y - self.top) * self.strip.height / self.height
        return _rotate(u, v, self.strip.angle)


def _suppress_long_lines(gray: np.ndarray, text_mask: np.ndarray | None = None) -> np.ndarray:
    """Remove uninterrupted axis strokes on a private OCR layer."""
    ink = gray < 217
    clean = gray.copy()
    for mask, dest, text in ((ink, clean, text_mask),
                              (ink.T, clean.T, None if text_mask is None else text_mask.T)):
        changes = np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)
        pairs = np.flatnonzero(changes).reshape(-1, 2)
        for start, end in pairs[pairs[:, 1] - pairs[:, 0] >= 37]:
            row, col = divmod(int(start), changes.shape[1])
            # Adjacent CJK characters can share a continuous bottom stroke.
            stop = col + end - start
            if text is not None and stop - col < 96 and text[row, col:stop].mean() >= 0.8:
                continue
            dest[row, col:stop] = 255
    return clean


def _component_boxes(clean: np.ndarray) -> np.ndarray:
    labels, _ = ndimage.label(clean < 205, np.ones((3, 3), bool))
    spans = ndimage.find_objects(labels)
    boxes = np.array([(x.start, y.start, x.stop, y.stop) for y, x in spans],
                     dtype=float).reshape(-1, 4)
    w, h = (boxes[:, 2:] - boxes[:, :2]).T
    short, long = np.minimum(w, h), np.maximum(w, h)
    # Only seeds are filtered. Smaller dots and strokes remain in the crops.
    useful = (short >= 2) & (short < 60) & (long >= 5) & (long <= 120) & (long <= 6 * short)
    return boxes[useful]


def _build_strips(clean: np.ndarray, extra_angles_deg: tuple[float, ...]) -> list[_Strip]:
    boxes = _component_boxes(clean)
    if not len(boxes):
        return []
    x, y = ((boxes[:, :2] + boxes[:, 2:]) / 2).T
    w, h = (boxes[:, 2:] - boxes[:, :2]).T
    pairs = cKDTree(np.column_stack((x, y))).query_pairs(62, output_type="ndarray")
    a, b = pairs.T
    # Each wing contributes its own horizontal and both vertical readings.
    axes = [0.0]
    for angle in extra_angles_deg:
        if not math.isfinite(angle):
            raise ValueError("OCR angles must be finite")
        axis = (angle + 45) % 90 - 45
        if all(abs(math.remainder(axis - other, 90)) > 1 for other in axes):
            axes.append(axis)

    strips: list[_Strip] = []
    grouped = set()
    for axis in axes:
        for vertical in (False, True):
            angle = axis - 90 if vertical else axis
            c, s = _rotate(1, 0, angle)
            u, v = x * c + y * s, y * c - x * s
            du, dv = abs(c) * w + abs(s) * h, abs(s) * w + abs(c) * h
            size = np.maximum(dv[a], dv[b])
            gap = abs(u[a] - u[b]) - (du[a] + du[b]) / 2
            cross = abs(v[a] - v[b])
            valid = (
                (np.minimum(dv[a], dv[b]) >= 0.40 * size)
                & (cross <= 0.34 * size + 1)
                & (gap >= -0.48 * size) & (gap <= 1.1 * size + 1)
                & (abs(u[a] - u[b]) > 1.4 * cross)
            )
            uf = _UnionFind(len(boxes))
            for i, j in pairs[valid].tolist():
                uf.union(i, j)
            for group in uf.groups():
                if len(group) < 2:
                    continue
                # Bound transitive chains (tables and repetitive hatching).
                group.sort(key=u.__getitem__)
                start = 0
                for k in range(1, len(group) + 1):
                    if k < len(group) and u[group[k]] - u[group[start]] < 480 and (
                        abs(v[group[k]] - v[group[start]]) < 0.75 * max(dv[group[k]], dv[group[start]])
                    ):
                        continue
                    ids = group[start:k]
                    start = k
                    if len(ids) < 2:
                        continue
                    heights = dv[ids]
                    typical = float(np.median(heights))
                    l = float((u[ids] - du[ids] / 2).min())
                    r = float((u[ids] + du[ids] / 2).max())
                    t = float((v[ids] - heights / 2).min())
                    bottom = float((v[ids] + heights / 2).max())
                    if r - l < 0.65 * typical or bottom - t > 2.2 * typical:
                        continue
                    grouped.update(ids)
                    error = float(np.ptp(v[ids])) / typical
                    priority = min(8, len(ids)) + 2 / (1 + error)
                    pad = max(2.0, 0.25 * typical)
                    scale = min(3.2, max(2.5 if typical <= 13 else 1.0, 24 / typical))
                    width, height = r - l + 2 * pad, bottom - t + 2 * pad
                    strips.append(_Strip(angle, l - pad, t - pad, width, height, scale, priority, error))
                    if vertical:
                        strips.append(_Strip(angle + 180, -r - pad, -bottom - pad,
                                             width, height, scale, priority - 0.1, error))

    # Single axis labels, joined words and small characters inside rings.
    for i, (l, t, r, bottom) in enumerate(boxes.tolist()):
        if i in grouped:
            continue
        long, short = max(r - l, bottom - t), min(r - l, bottom - t)
        if short < 3 or long < 6:
            continue
        for angle in (0, -90, 90):
            along, across = (r - l, bottom - t) if angle == 0 else (bottom - t, r - l)
            if across < 5 or along < 0.18 * across:
                continue
            uc, vc = _rotate(float(x[i]), float(y[i]), -angle)
            pad = max(2.0, 0.25 * across)
            scale = min(3.2, max(2.5 if across <= 13 else 1.0, 24 / across))
            priority = 1 + min(along / across, 2) + (0.15 if angle == 0 else 0)
            strips.append(_Strip(angle, uc - along/2 - pad, vc - across/2 - pad,
                                 along + 2*pad, across + 2*pad, scale, priority))
    return strips


def _restore_crossings(gray: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Recover thin character strokes where a long CAD line crossed text."""
    restored = clean.copy()
    for source, dest, erased in ((gray, restored, clean), (gray.T, restored.T, clean.T)):
        removed = (source < 217) & (erased == 255)
        # The gray value of a partially opaque line is its local paper
        # level. Normalize the remaining glyph contrast relative to it.
        along = ndimage.minimum_filter1d(removed, 7, axis=1)
        rows, cols = np.nonzero(along)
        if not len(rows):
            continue
        paper = ndimage.maximum_filter1d(source, 13, axis=1)[rows, cols]
        visible = paper >= 32
        y, x = rows[visible], cols[visible]
        dest[y, x] = np.rint(source[y, x].astype(float) * 255 / paper[visible])
        # Bridge one fully opaque row only with ink on both sides.
        y, x = rows[~visible], cols[~visible]
        before = dest[np.maximum(0, y-1), x]
        after = dest[np.minimum(len(dest)-1, y+1), x]
        dest[y, x] = np.maximum(before, after)
    return restored


def _band_strips(clean: np.ndarray) -> list[_Strip]:
    """Find compressed labels without requiring separate connected glyphs.

    Join short gaps only along the baseline. Four-connectivity and a darker
    threshold keep adjacent rows separated even with a one-pixel leading.
    """
    strips = []
    for vertical in (False, True):
        view = np.rot90(clean, -1) if vertical else clean
        ink = view < 185
        labels, _ = ndimage.label(ndimage.maximum_filter1d(ink, 5, axis=1))
        for rows, cols in ndimage.find_objects(labels):
            height = rows.stop - rows.start
            width = cols.stop - cols.start - 4
            if not 6 <= height <= 30 or not 1.08 * height <= width <= 10 * height:
                continue
            left = cols.start + 2
            patch = ink[rows, left:left + width]
            if (not 0.15 <= patch.mean() <= 0.70
                    or patch.sum(axis=0).max() < 0.5 * height
                    or patch.sum(axis=1).max() > 0.85 * width):
                continue
            # CAD strokes can be much narrower than the system OCR font.
            # Undo that compression only in this view. _Slot maps both
            # advances and residual angles back with the actual x/y scales.
            tiny = height <= 13
            scale = min(3.2, max(2.5 if tiny else 1.0, 27 / height))
            stretch = 1.80 if tiny else 1.38
            u = left - clean.shape[0] if vertical else left
            v = rows.start
            views = ((-90, u, v), (90, -u-width, -v-height)) if vertical else ((0, u, v),)
            for angle, x, y in views:
                strips.append(_Strip(angle, x-2, y-2, width+4, height+4, scale,
                                     3 + min(6, width / height), stretch=stretch, margin=2))
                if tiny:
                    # A second sampling phase helps with nearly touching
                    # numerals whose gaps disappear at the first scale.
                    strips.append(_Strip(angle, x-2, y-2, width+4, height+4, 2.5,
                                         2 + min(5, width / height), stretch=1.38, margin=2))
    return strips


def _pack_mosaics(
    clean: np.ndarray, strips: list[_Strip], page_limit: int = _MAX_PAGES,
) -> tuple[list[np.ndarray], list[list[_Slot]]]:
    # Reserve a little slack for shelf ends. Allocate pages on demand only.
    budget = int(0.94 * page_limit * (_PAGE_SIDE - _GUTTER) ** 2)
    selected = []
    for strip in sorted(strips, key=lambda s: -s.priority):
        width, height = strip.size()
        cost = (width + _GUTTER) * (height + _GUTTER)
        if cost <= budget:
            selected.append((height, width, strip))
            budget -= cost
    source = Image.fromarray(clean)
    pages: list[np.ndarray] = []
    layouts: list[list[_Slot]] = []
    left = top = _GUTTER
    row_height = 0
    for height, width, strip in sorted(selected, key=lambda entry: -entry[0]):
        if left + width + _GUTTER > _PAGE_SIDE:
            top += row_height + _GUTTER
            left, row_height = _GUTTER, 0
        if not pages or top + height + _GUTTER > _PAGE_SIDE:
            if len(pages) == page_limit:
                break
            pages.append(np.full((_PAGE_SIDE, _PAGE_SIDE), 255, np.uint8))
            layouts.append([])
            left = top = _GUTTER
            row_height = 0
        slot = _Slot(strip, left, top, width, height)
        c, s = _rotate(1, 0, strip.angle)
        x0, y0 = slot.to_source(left, top)
        dx, dy = strip.width / width, strip.height / height
        patch = source.transform(
            (width, height), Image.Transform.AFFINE,
            (c * dx, -s * dy, x0, s * dx, c * dy, y0),
            Image.Resampling.BICUBIC, fillcolor=255,
        )
        dest = pages[-1][top:top + height, left:left + width]
        # Do not copy the next baseline into an isolated band's margin.
        mx = round(strip.margin / dx)
        my = round(strip.margin / dy)
        dest[my:height-my, mx:width-mx] = np.asarray(patch)[my:height-my, mx:width-mx]
        layouts[-1].append(slot)
        left += width + _GUTTER
        row_height = max(row_height, height)

    for i, slots in enumerate(layouts):
        rows = max(s.top + s.height for s in slots) + _GUTTER
        cols = max(s.left + s.width for s in slots) + _GUTTER
        pages[i] = np.ascontiguousarray(pages[i][:max(64, rows), :max(64, cols)])
    return pages, layouts


def _run_winrt_batch(pages: list[np.ndarray]) -> list[dict]:
    if not 1 <= len(pages) <= _MAX_PAGES:
        raise ValueError("Invalid OCR frame count")
    packet = bytearray(struct.pack("<I", len(pages)))
    for page in pages:
        if page.ndim != 2 or page.dtype != np.uint8 or not 0 < min(page.shape) <= max(page.shape) <= _PAGE_SIDE:
            raise ValueError("Invalid OCR Gray8 page")
        packet.extend(struct.pack("<III", page.shape[1], page.shape[0], page.size))
        packet.extend(page.tobytes())
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(_WINRT_SCRIPT), "-BatchStdin"],
        input=packet, capture_output=True, timeout=max(5, 2 + len(pages)), check=True,
    )
    results = [json.loads(line) for line in proc.stdout.decode("utf-8-sig").splitlines() if line.strip()]
    if len(results) != len(pages):
        raise ValueError("Incomplete WinRT batch")
    for i, page in enumerate(results):
        if (not isinstance(page, dict) or page.get("i") != i or "TextAngle" not in page
                or not isinstance(page.get("words"), list)):
            raise ValueError(f"Invalid WinRT page {i}")
    return results

@dataclass(frozen=True, slots=True)
class _Word:
    """A measured rectangle in the source reading frame, before SVG rotation."""
    text: str
    left: float
    top: float
    right: float
    bottom: float


def _read_ink(mask: np.ndarray, box: _Box, angle: float) -> np.ndarray:
    l, t, r, b = map(round, box)
    if angle == 0 and l >= 0 and t >= 0 and r <= mask.shape[1] and b <= mask.shape[0]:
        return mask[t:b, l:r]
    # Sample pixel centers. This also handles negative u/v in rotated frames.
    v, u = np.ogrid[t:b, l:r]
    x, y = _rotate(u + 0.5, v + 0.5, angle)
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    out = np.zeros(ok.shape, bool)
    out[ok] = mask[y[ok].astype(int), x[ok].astype(int)]
    return out


def _hyphen_bridge(
    mask: np.ndarray, angle: float, center: float, midline: float, size: float,
) -> bool:
    """Require a short, detached stroke at the missing punctuation position."""
    radius = max(4, round(0.5 * size))
    cx, cy = round(center), round(midline)
    patch = _read_ink(mask, (cx - radius, cy - radius, cx + radius, cy + radius), angle)
    band = max(1, round(0.13 * size))
    for row in range(radius - band, min(radius + band + 1, len(patch))):
        spans = np.flatnonzero(np.diff(np.pad(patch[row], 1))).reshape(-1, 2)
        for a, b in spans:
            if a == 0 or b == patch.shape[1] or not max(2, 0.10 * size) <= b - a <= 0.43 * size + 0.5:
                continue
            if abs((a + b) / 2 - radius) > max(1.0, 0.14 * size):
                continue
            # Reject the crossbar of a letter, a vertical edge, or a long axis.
            extent = patch[:, a:b].any(axis=1)
            if not extent[:radius - band - 1].any() and not extent[radius + band + 2:].any():
                return True
    return False


def _recover_hyphen(word: _Word, ink: np.ndarray, angle: float, size: float) -> _Word:
    match = re.fullmatch(r"([MCJZ])\.?(\d+[a-z]?)|(\d+)\.?([A-Z])", word.text)
    if not match:
        return word
    split = len(match[1] or match[3])
    pitch = (word.right - word.left) / (len(word.text.replace(".", "")) + 1)
    if not 0.28 * size <= pitch <= 0.66 * size:
        return word
    center = word.left + (split + 0.5) * pitch
    if not _hyphen_bridge(ink, angle, center, (word.top + word.bottom) / 2, size):
        return word
    text = word.text[:split] + "-" + word.text[split:].lstrip(".")
    return _Word(text, word.left, word.top, word.right, word.bottom)


def _glyph_width(ch: str) -> float:
    if ch.isascii():
        return 0.55
    return 1.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 0.62


def _word_placements(
    word: _Word, angle: float, size: float, ink: np.ndarray,
) -> list[tuple[str, float, float, float, float]]:
    # FangSong horizontal compression is ~0.7: ASCII pitch ~0.385 em, CJK
    # ~0.7 em. Fit the advances to the *measured word*, preserving spaces.
    weights = [_glyph_width(ch) for ch in word.text]
    pitch = (word.right - word.left) / sum(weights)
    cuts = [word.left]
    for weight in weights[:-1]:
        cuts.append(cuts[-1] + pitch * weight)
    cuts.append(word.right)

    if len(weights) > 1:
        patch = _read_ink(ink, (word.left, word.top, word.right, word.bottom), angle)
        projection = np.count_nonzero(patch, axis=0)
        # Snap to a nearby whitespace valley only. Every search is relative
        # to its original cut, so a missed valley never moves the next one.
        for i in range(1, len(weights)):
            radius = min(weights[i - 1], weights[i]) * pitch * 0.23
            expected = cuts[i] - round(word.left)
            lo = max(1, math.ceil(expected - radius))
            hi = min(len(projection) - 1, math.floor(expected + radius))
            if lo > hi:
                continue
            cut = min(range(lo, hi + 1), key=lambda j: (
                min(projection[j - 1], projection[j]), abs(j - expected)
            ))
            if min(projection[cut - 1], projection[cut]) == 0 and projection[lo-1:hi+1].any():
                cuts[i] = round(word.left) + cut

    placements = []
    baseline = (word.top + word.bottom) / 2 + 0.35 * size
    for i, ch in enumerate(word.text):
        if ch.isspace():
            continue
        # SVG has no scale transform. Back out the uncompressed half advance
        # from each target center independently, including on oblique labels.
        u = (cuts[i] + cuts[i + 1]) / 2 - 0.5 * weights[i] * size
        x, y = _rotate(u, baseline, angle)
        placements.append((ch, x, y, size, angle))
    return placements


def _make_candidate(
    words: list[_Word], angle: float, ink: np.ndarray, *, template_size: float | None = None,
) -> _Candidate | None:
    left, right = min(w.left for w in words), max(w.right for w in words)
    top, bottom = min(w.top for w in words), max(w.bottom for w in words)
    height = bottom - top
    cjk = any(_contains_cjk(w.text) for w in words)
    if height < 3 or right - left < 1:
        return None
    size = template_size or min(96.0, height * (1.06 if cjk else 1.23))
    parts = []
    placements = []
    previous = None
    for raw in words:
        word = _recover_hyphen(raw, ink, angle, size)
        if previous:
            gap = word.left - previous.right
            if (0.16 * size <= gap <= 0.85 * size
                    and re.fullmatch(r"[MCJZ]\d+[a-z]?|\d+[A-Z]", previous.text + word.text)
                    and _hyphen_bridge(ink, angle, (word.left + previous.right) / 2, (top + bottom) / 2, size)):
                parts.append("-")
                bridge = _Word("-", previous.right, top, word.left, bottom)
                placements.extend(_word_placements(bridge, angle, size, ink))
            elif (gap > 0.32 * size and not cjk and previous.text[-1].isalnum()
                  and word.text[0].isalnum()):
                parts.append(" ")
        parts.append(word.text)
        # A decimal point or an isolated dash shares the run's baseline.
        aligned = _Word(word.text, word.left, top, word.right, bottom)
        placements.extend(_word_placements(aligned, angle, size, ink))
        previous = word
    token = _fix_cjk_hyphen_confusion("".join(parts))
    # WinRT words do not carry the local template confidences, so use a
    # neutral confidence vector and normalize only after the complete run is
    # assembled. This preserves context across words split at a punctuation
    # boundary, such as ``6B`` + ``25`` or ``1`` + ``:`` + ``100``.
    token = _normalize_token(list(token), [1.0] * len(token), angle).strip()
    if (
        not token
        or _NOISE_ONLY_RE.fullmatch(token)
        or _is_standalone_stroke_punctuation(token)
        or not any(c.isalnum() for c in token)
    ):
        return None
    if "一" in "".join(parts) and "-" in token:
        compact_token = "".join(token.split())
        if len(compact_token) == len(placements):
            placements = [(ch, *pos[1:]) for ch, pos in zip(compact_token, placements)]
        else:
            placements = []
    if template_size is None and not _contains_cjk(token):
        if not re.fullmatch(r"[a-zA-Z0-9+./():：;@=×±ΦφØøϕФ,\s%-]+", token):
            return None
        if not any(c.isdigit() for c in token) and not re.fullmatch(r"[A-Z]{1,6}|[ΦφØøϕФ]", token):
            return None
        if not 0.12 <= (right - left) / (len(token) * size) <= 1.25:
            return None
    corners = [_rotate(u, v, angle) for u in (left, right) for v in (top, bottom)]
    xs, ys = zip(*corners, strict=True)
    box = min(xs), min(ys), max(xs), max(ys)
    if template_size is None and token in _STEM_CHARS and _stem_continues(ink, *map(round, box)):
        return None
    x, y = _rotate(left, (top + bottom) / 2 + 0.35 * size, angle)
    primitive = TextPrimitive(x, y, token, size, angle, x, y, 0.88 if cjk else 0.84, tuple(placements))
    return box, primitive


def _grid_cells(box: _Box):
    l, t, r, b = box
    for j in range(math.floor(t/64), math.floor(b/64) + 1):
        for i in range(math.floor(l/64), math.floor(r/64) + 1):
            yield i, j


def _backproject_words(
    page: np.ndarray, slots: list[_Slot], result: dict, ink: np.ndarray,
) -> list[_Candidate]:
    residual = result["TextAngle"]
    if residual is None:
        residual = 0.0
    if not isinstance(residual, (int, float)) or not math.isfinite(residual) or abs(residual) > 45:
        raise ValueError(f"Invalid WinRT mosaic angle {residual!r}")
    cx, cy = page.shape[1] / 2, page.shape[0] / 2
    c, s = _rotate(1, 0, residual)
    lookup = defaultdict(list)
    for i, slot in enumerate(slots):
        for cell in _grid_cells((slot.left, slot.top, slot.left + slot.width, slot.top + slot.height)):
            lookup[cell].append(i)
    groups = defaultdict(list)
    for record in result["words"]:
        if not isinstance(record, list) or len(record) != 6:
            raise ValueError("Invalid WinRT word record")
        line, text, x, y, w, h = record
        if (not isinstance(line, int) or not isinstance(text, str)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, w, h))
                or min(w, h) <= 0):
            raise ValueError("Invalid WinRT word or rectangle")
        text = _normalize_winrt_word(text)
        if not text:
            continue
        # WinRT reports deskewed boxes. Rotate around the *submitted page*
        # center before choosing the slot, never around an individual crop.
        dx, dy = _rotate(x + w/2 - cx, y + h/2 - cy, residual)
        px, py = cx + dx, cy + dy
        hw, hh = (abs(c)*w + abs(s)*h)/2, (abs(s)*w + abs(c)*h)/2
        for idx in lookup.get((math.floor(px/64), math.floor(py/64)), ()):
            slot = slots[idx]
            l, t = slot.left, slot.top
            r, b = l + slot.width, t + slot.height
            if not l <= px < r or not t <= py < b:
                continue
            inside = (min(r, px+hw) - max(l, px-hw)) * (min(b, py+hh) - max(t, py-hh))
            if inside < 0.85 * 4 * hw * hh:
                continue
            sx, sy = slot.strip.width / slot.width, slot.strip.height / slot.height
            angle = slot.strip.angle + math.degrees(math.atan2(sy*s, sx*c))
            u, v = _rotate(*slot.to_source(px, py), -angle)
            du, dv = w * math.hypot(sx*c, sy*s) / 2, h * math.hypot(sx*s, sy*c) / 2
            groups[idx, line, angle].append(_Word(text, u-du, v-dv, u+du, v+dv))
            break

    candidates = []
    for (idx, _, angle), line_words in groups.items():
        words = sorted(line_words, key=lambda w: w.left)
        start = 0
        for end in range(1, len(words) + 1):
            if end < len(words):
                prev, word = words[end-1], words[end]
                height = max(prev.bottom - prev.top, word.bottom - word.top)
                if word.left - prev.right <= 1.05 * height:
                    continue
            candidate = _make_candidate(words[start:end], angle, ink)
            start = end
            if candidate:
                # When the same label is legible from several wing angles,
                # favor the view whose component centers fit one baseline.
                candidate[1].confidence -= min(0.15, 0.18 * slots[idx].strip.baseline_error)
                candidates.append(candidate)
    return candidates


def _light_text_mask(gray: np.ndarray) -> np.ndarray:
    """Return clustered anti-aliased foreground pixels in the light-gray range."""
    arr = np.asarray(gray)
    light = (arr >= 145) & (arr <= 228)
    if not light.any():
        return np.zeros(arr.shape, bool)
    labels, count = ndimage.label(light, np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = (sizes >= 2) & (sizes <= max(256, round(arr.size * 0.02)))
    keep[0] = False
    mask = keep[labels]
    if not mask.any():
        return mask
    # A washed-out background can form one giant connected component.  Keep
    # sparse stroke clusters and leave that background untouched.
    ratio = float(mask.mean())
    if ratio > 0.18:
        return np.zeros(arr.shape, bool)
    return mask


def _enhance_light_text(gray: np.ndarray) -> np.ndarray:
    """Darken clustered light-gray strokes while preserving white and black."""
    arr = np.asarray(gray, dtype=np.uint8)
    mask = _light_text_mask(arr)
    enhanced = arr.copy()
    if mask.any():
        values = enhanced[mask].astype(np.float32)
        # Map 145..228 to approximately 38..73.  This makes thin 170-gray
        # strokes visible to thresholded OCR without touching deep black ink.
        enhanced[mask] = np.clip(38.0 + (values - 145.0) * (35.0 / 83.0), 0, 79).astype(np.uint8)
    return enhanced


def _merge_winrt_candidates(primary: list[_Candidate], rescue: list[_Candidate]) -> list[_Candidate]:
    """Spatially deduplicate two WinRT passes, preferring complete readings."""
    coverage = _Coverage()
    merged: list[_Candidate] = []
    for candidate in sorted(primary + rescue, key=_winrt_priority, reverse=True):
        if coverage.add(candidate):
            merged.append(candidate)
    return merged


def _winrt_pass(
    artifacts: PreprocessArtifacts, gray: np.ndarray,
    extra_angles_deg: tuple[float, ...] = (),
) -> list[_Candidate]:
    clean = _suppress_long_lines(gray, artifacts.text_mask)
    strips = _build_strips(clean, extra_angles_deg)
    bands: list[_Strip] = []
    restored = clean
    # Keep isolated bands on separate shelves so WinRT line segmentation
    # of the ordinary views is unaffected. All pages share one invocation.
    large = artifacts.width * artifacts.height > 1_000_000
    if large:
        restored = _restore_crossings(gray, clean)
        bands = _band_strips(restored)
    if bands:
        pages, layouts = _pack_mosaics(clean, strips, _MAX_PAGES * 3 // 4)
        extra, slots = _pack_mosaics(restored, bands, _MAX_PAGES - len(pages))
        pages.extend(extra)
        layouts.extend(slots)
    else:
        pages, layouts = _pack_mosaics(clean, strips)
    if not pages:
        return []
    # Larger CJK labels may have disconnected strokes, especially after
    # deskewing a wing. Give them one spare page at a less condensed aspect.
    # Keep the original shelves intact even when the page budget is tight.
    primary_pages = len(pages)
    if large and primary_pages < _MAX_PAGES:
        wide = [replace(s, stretch=1.22, scale=max(1.8, s.scale), margin=1)
                for s in strips if abs(s.angle) <= 45 and 20 <= s.height <= 100
                and s.width >= 0.65*s.height]
        if wide:
            extra, slots = _pack_mosaics(clean, wide, 1)
            pages.extend(extra)
            layouts.extend(slots)
    try:
        results = _run_winrt_batch(pages)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = exc.stderr.decode("utf-8", "replace")[:350] if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else exc
        warnings.warn(f"WinRT OCR failed, using local templates: {detail}", RuntimeWarning, stacklevel=2)
        return []
    candidates = []
    enlarged = []
    for i, (page, slots, result) in enumerate(zip(pages, layouts, results, strict=True)):
        try:
            target = candidates if i < primary_pages else enlarged
            target.extend(_backproject_words(page, slots, result, artifacts.ink_mask))
        except ValueError as exc:
            warnings.warn(f"WinRT OCR page rejected: {exc}", RuntimeWarning, stacklevel=2)
    if large and candidates:
        candidates = _supported_readings(candidates, gray)
        if bands:
            candidates.extend(_match_repeated_bands(restored, bands, candidates, artifacts.ink_mask))
        if enlarged:
            # Only accept complete CJK words along a corroborated baseline.
            # A second, sideways reading of a wing can resemble radicals.
            support = Counter(round(t.rotate_deg/5) for _, t in candidates
                              if re.fullmatch(r"[\u4e00-\u9fff]{2,}", t.content))
            candidates.extend(c for c in _supported_readings(enlarged, gray)
                              if support[round(c[1].rotate_deg/5)] >= 2
                              and re.fullmatch(r"[\u4e00-\u9fff]{2,}", c[1].content))
        if _cad_font() is not None:
            directions = _dense_directions(candidates)
            for angle, (cap, alphabet) in directions.items():
                candidates.extend(_small_print_runs(restored, artifacts.ink_mask, angle, cap, alphabet))
    return candidates


def _winrt_runs(
    artifacts: PreprocessArtifacts, extra_angles_deg: tuple[float, ...] = (),
) -> list[_Candidate]:
    if (os.name != "nt" or os.environ.get("PNG2SVG_DISABLE_WINRT_OCR", "").strip() == "1"
            or min(artifacts.width, artifacts.height) < 32 or artifacts.gray is None):
        return []
    gray_arr = np.asarray(artifacts.gray, dtype=np.uint8)
    primary = _winrt_pass(artifacts, gray_arr, extra_angles_deg)
    # Colored lines and anti-aliased edges can also form light-gray clusters.
    # Check for them only when there are few readings and almost no dark ink.
    dark_ratio = float((gray_arr < 120).mean()) if gray_arr.size else 0.0
    sparse_retry = (
        len(primary) <= 2
        and dark_ratio < 0.002
        and int(_light_text_mask(gray_arr).sum()) >= max(24, round(0.0003 * gray_arr.size))
    )
    if sparse_retry:
        enhanced = _enhance_light_text(gray_arr)
        if np.any(enhanced != gray_arr):
            rescued = _winrt_pass(artifacts, enhanced, extra_angles_deg)
            if rescued:
                return _merge_winrt_candidates(primary, rescued)
    return primary


def _reading_box(candidate: _Candidate) -> _Box:
    """Return a source rectangle in its own reading frame, without mosaic padding."""
    (l, t, r, b), text = candidate
    angle = text.rotate_deg
    if angle == 0:
        return l, t, r, b
    u, v = _rotate((l+r)/2, (t+b)/2, -angle)
    if angle % 90 == 0:
        width, height = (b-t, r-l) if angle % 180 else (r-l, b-t)
    else:
        # Only the mosaic backend emits oblique runs. Its anchor is the
        # measured left edge. The sum of the enclosing spans is
        # (width + height) * (|cos| + |sin|), even for a 45-degree label.
        left, _ = _rotate(text.x, text.y, -angle)
        width = 2 * (u - left)
        c, s = _rotate(1, 0, angle)
        height = (r-l + b-t) / (abs(c) + abs(s)) - width
    return u-width/2, v-height/2, u+width/2, v+height/2


def _same_text_region(a: _Candidate, b: _Candidate) -> bool:
    (l, t, r, bottom), first = a
    (x0, y0, x1, y1), second = b
    width, height = min(r, x1) - max(l, x0), min(bottom, y1) - max(t, y0)
    if width <= 0 or height <= 0:
        return False
    dx, dy = (l + r - x0 - x1) / 2, (t + bottom - y0 - y1) / 2
    # Perpendicular views of a long label share a center but only a tiny
    # fraction of their area. Never deduplicate by token alone.
    if (math.hypot(dx, dy) <= 0.6 * min(first.font_size, second.font_size)
            and first.content.replace(" ", "") == second.content.replace(" ", "")):
        return True
    area = min((r - l) * (bottom - t), (x1 - x0) * (y1 - y0))
    if width * height < 0.35 * area:
        return False
    # Long parallel labels on different oblique baselines can have nearly
    # identical axis-aligned envelopes. Check their perpendicular separation.
    delta = math.remainder(second.rotate_deg - first.rotate_deg, 180)
    if abs(delta) <= 5 and (first.rotate_deg % 90 or second.rotate_deg % 90):
        _, across = _rotate(dx, dy, -first.rotate_deg - delta / 2)
        _, top_a, _, bottom_a = _reading_box(a)
        _, top_b, _, bottom_b = _reading_box(b)
        if 2 * abs(across) >= (bottom_a - top_a) + (bottom_b - top_b):
            return False
    return True


class _Coverage:
    """Index only accepted source boxes, shared by all OCR backends."""

    def __init__(self) -> None:
        self.cells = defaultdict(list)
        self.accepted: list[_Candidate] = []

    def contains(self, x: float, y: float) -> bool:
        for candidate in self.cells.get((math.floor(x/64), math.floor(y/64)), ()):
            (l, t, r, b), text = candidate
            if not (l - 1 <= x <= r + 1 and t - 1 <= y <= b + 1):
                continue
            if text.rotate_deg % 90 == 0:
                return True
            u, v = _rotate(x, y, -text.rotate_deg)
            l, t, r, b = _reading_box(candidate)
            if l - 1 <= u <= r + 1 and t - 1 <= v <= b + 1:
                return True
        return False

    def add(self, candidate: _Candidate) -> bool:
        box, _ = candidate
        l, t, r, b = box
        cells = list(_grid_cells((l-1, t-1, r+1, b+1)))
        for cell in cells:
            for other in self.cells[cell]:
                if _same_text_region(candidate, other):
                    return False
        for cell in cells:
            self.cells[cell].append(candidate)
        self.accepted.append(candidate)
        return True


def _view_priority(candidate: _Candidate, ink: np.ndarray) -> tuple[float, float, float]:
    """Compare the source ink covered by different readings of the same label."""
    _, text = candidate
    box = _reading_box(candidate)
    band = _read_ink(ink, box, text.rotate_deg)
    density = np.count_nonzero(band) / max(1, band.size)
    # A quarter turn can cover exactly the same pixels. Prefer a plausible
    # advance for the recognized characters over a compressed sideways reading.
    l, t, r, b = box
    expected = (b - t) * sum(_glyph_width(ch) for ch in text.content)
    fit = min(r - l, expected) / max(r - l, expected)
    score = text.confidence + 0.1 * density + 0.025 * fit
    # Prefer upright, then bottom-to-top if the opposing views are equivalent.
    return round(score, 8), -abs(text.rotate_deg), -text.rotate_deg


def _select_orientations(candidates: list[_Candidate], ink: np.ndarray) -> list[_Candidate]:
    """Resolve repeated readings across all pages before comparing different tokens.

    WinRT can return both vertical views of the same source strip.  Token-only
    grouping is insufficient here because the two views may contain different
    fragments.  Resolve only the spatially competing ``+90``/``-90`` groups,
    leaving separate labels and all other orientations untouched.
    """
    if len(candidates) < 2:
        return candidates

    def vertical_angle(angle: float) -> int | None:
        if abs(angle - 90.0) <= 1.0:
            return 90
        if abs(angle + 90.0) <= 1.0:
            return -90
        return None

    def overlaps(a: _Candidate, b: _Candidate) -> bool:
        (l, t, r, bottom), first = a
        (x0, y0, x1, y1), second = b
        width = min(r, x1) - max(l, x0)
        height = min(bottom, y1) - max(t, y0)
        if width <= 0 or height <= 0:
            return False
        shared = width * height
        smaller = min((r - l) * (bottom - t), (x1 - x0) * (y1 - y0))
        if shared >= 0.22 * max(1.0, smaller):
            return True
        dx = (l + r - x0 - x1) * 0.5
        dy = (t + bottom - y0 - y1) * 0.5
        return math.hypot(dx, dy) <= 0.65 * min(first.font_size, second.font_size)

    def competition_key(index: int) -> tuple[float, float, float, int, float, int]:
        _, text = candidates[index]
        token = text.content.replace(" ", "")
        cad_count = sum(
            ch.isdigit() or ("A" <= ch <= "Z") or ch in "xX×ΦφØø⌀+-()/@"
            for ch in token
        )
        ratio = cad_count / max(1, len(token))
        angle = vertical_angle(text.rotate_deg)
        # Complete runs win first, then CAD-like character density, and only
        # then the deterministic vertical direction tie-break.
        quality = float(_view_priority(candidates[index], ink)[0])
        return len(token), ratio, quality, int(angle == -90), text.confidence, -index

    # Opposing readings can compete only in shared source cells. Index every
    # cell touched by a long label, including those away from its center.
    views = defaultdict(list)
    uf = _UnionFind(len(candidates))
    for i, (box, text) in enumerate(candidates):
        angle = vertical_angle(text.rotate_deg)
        if angle is None:
            continue
        nearby = set()
        for cell in _grid_cells(box):
            nearby.update(views.get((cell, -angle), ()))
            views[cell, angle].append(i)
        for j in nearby:
            if overlaps(candidates[i], candidates[j]):
                uf.union(i, j)
    suppressed: set[int] = set()
    for vertical_group in uf.groups():
        if len(vertical_group) < 2:
            continue
        winner = max(vertical_group, key=competition_key)
        suppressed.update(i for i in vertical_group if i != winner)

    groups = defaultdict(list)
    for i, (_, text) in enumerate(candidates):
        if i in suppressed:
            continue
        groups[text.content.replace(" ", "")].append(i)
    for indices in groups.values():
        if len(indices) < 2 or len({candidates[i][1].rotate_deg for i in indices}) == 1:
            continue
        coverage = _Coverage()
        for i in sorted(indices, key=lambda i: _view_priority(candidates[i], ink), reverse=True):
            if not coverage.add(candidates[i]):
                suppressed.add(i)
    return [candidate for i, candidate in enumerate(candidates) if i not in suppressed]


def _winrt_priority(candidate: _Candidate) -> tuple[float, float]:
    _, text = candidate
    token = text.content
    cad = any(ch.isdigit() for ch in token) and not _contains_cjk(token)
    # Opposite views compete for the same ink. Prefer a supported complete
    # dimension/label to a short sideways fragment of the same strip.
    return len(token.strip()) + (1.5 if cad and len(token) >= 2 else 0), text.confidence


def _is_single_noise_character(token: str) -> bool:
    compact = token.strip()
    if len(compact) != 1:
        return False
    char = compact[0]
    return bool(_CJK_RE.fullmatch(char) or char == "|" or char in _PUNCTUATION_CHARS
                or char in _STANDALONE_STROKE_PUNCT or char in ";!?\\'`~^_=[]{}；，：")


def _single_character_is_adjacent_to_cad(
    candidate: _Candidate, candidates: list[_Candidate],
) -> bool:
    (l, t, r, bottom), text = candidate
    size = max(3.0, float(text.font_size))
    for other_box, other in candidates:
        if other is text or _is_single_noise_character(other.content):
            continue
        if not (any(ch.isdigit() for ch in other.content)
                or any("A" <= ch <= "Z" for ch in other.content)):
            continue
        x0, y0, x1, y1 = other_box
        horizontal_gap = max(0.0, max(l, x0) - min(r, x1))
        vertical_gap = max(0.0, max(t, y0) - min(bottom, y1))
        horizontal_overlap = min(r, x1) - max(l, x0)
        vertical_overlap = min(bottom, y1) - max(t, y0)
        if ((horizontal_overlap > -0.20 * size and vertical_gap <= 1.35 * size)
                or (vertical_overlap > -0.20 * size and horizontal_gap <= 1.35 * size)):
            return True
    return False


def _single_character_passes_run_projection(candidate: _Candidate, ink: np.ndarray) -> bool:
    """Require a real neighboring glyph interval before accepting a lone fragment."""
    box, text = candidate
    l, t, r, bottom = _reading_box(candidate)
    size = max(3.0, float(text.font_size))
    pad = max(2, round(1.45 * size))
    patch = _read_ink(ink, (l - pad, t - pad, r + pad, bottom + pad), text.rotate_deg)
    if patch.size == 0 or patch.shape[1] < 3:
        return False
    projection = np.count_nonzero(patch, axis=0)
    threshold = max(1, round(0.10 * patch.shape[0]))
    occupied = projection >= threshold
    # Close a one-pixel antialiasing gap, while retaining the valleys between
    # character cells. A complete run has at least two occupied intervals.
    occupied = ndimage.binary_closing(occupied, structure=np.ones(2, dtype=bool))
    labels, count = ndimage.label(occupied)
    if count < 2:
        return False
    spans = ndimage.find_objects(labels)
    widths = [sl[0].stop - sl[0].start for sl in spans if sl is not None]
    if len(widths) < 2 or max(widths) < 2:
        return False
    return max(widths) <= 2.8 * max(1.0, min(widths))


def _through_grid_noise(candidate: _Candidate, ink: np.ndarray) -> bool:
    """Test only ambiguous fragments, in image coordinates even for rotated OCR."""
    box, text = candidate
    token = text.content.strip()
    # Thin frame cells can read as a run of letters or digits as well as
    # punctuation. Only ambiguous shapes need the more expensive ink test.
    bars = bool(re.fullmatch(r"[Iil1|!一丨LＴT十+]+", token))
    cells = bool(re.fullmatch(r"[0O口囗田日目工井HETIil1|]{1,6}", token))
    corner = bool(re.fullmatch(r"[LJ一丿]{1,2}|[147IL ]{3,5}", token))
    if not (bars or cells or corner or _is_single_noise_character(token)) and any(
            ch.isalnum() or ch == "⌀" for ch in token):
        return False
    x0, y0 = map(math.floor, box[:2])
    x1, y1 = map(math.ceil, box[2:])
    pad = max(3, round(0.55 * min(x1 - x0, y1 - y0)))
    if (min(x1 - x0, y1 - y0) < 3 or min(x0, y0) < pad
            or x1 + pad > ink.shape[1] or y1 + pad > ink.shape[0]):
        return False
    # Subtract lines continuing past BOTH ends. A stem needs one such
    # family, a cell needs two. Preserve independent glyph strokes.
    rows = ink[y0:y1, x0-pad:x1+pad].all(axis=1)
    if not bars and not corner and not rows.any():
        return False
    cols = ink[y0-pad:y1+pad, x0:x1].all(axis=0)
    if corner:
        # A corner terminates inside the OCR box. Count a stroke only when
        # it runs out of the box and continues through at least half of it.
        patch = ink[y0:y1, x0:x1]

        def arms(view, x, y, w, h):
            strip = view[y:y+h, x-pad:x+w+pad]
            span = pad + (w+1)//2
            return strip[:, :span].all(1) | strip[:, -span:].all(1)

        across = arms(ink, x0, y0, x1-x0, y1-y0)
        down = arms(ink.T, y0, x0, y1-y0, x1-x0)
        if across.any() and down.any() and max(across.mean(), down.mean()) <= .5:
            residue = patch[~across][:, ~down]
            # Preserve detached letters and serifs. Allow a little edge
            # aliasing for a single L, but require bare rules for digits.
            if token in ("L", "J"):
                if residue.sum() <= .26 * patch.sum() and max(
                        residue.sum(0).max(), residue.sum(1).max()) <= 2:
                    return True
            elif not residue.any():
                return True
    if not (rows.any() or cols.any()) or (not bars and not cols.any()):
        return False
    if rows.mean() > 0.5 or cols.mean() > 0.5:
        return False
    patch = ink[y0:y1, x0:x1]
    residual = np.count_nonzero(patch[~rows][:, ~cols])
    return residual <= min(1, 0.02 * np.count_nonzero(patch))


def _gate_single_character_candidates(
    candidates: list[_Candidate], ink: np.ndarray,
) -> list[_Candidate]:
    if not candidates:
        return candidates
    candidates = [c for c in candidates if not _through_grid_noise(c, ink)]
    retained: list[_Candidate] = []
    for candidate in candidates:
        _, text = candidate
        if not _is_single_noise_character(text.content):
            retained.append(candidate)
            continue
        token = text.content.strip()
        repeated = False
        for other_box, other in candidates:
            if other is text or other.content.strip() != token:
                continue
            box, _ = candidate
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            ox = (other_box[0] + other_box[2]) * 0.5
            oy = (other_box[1] + other_box[3]) * 0.5
            if math.hypot(cx - ox, cy - oy) > 1.5 * max(text.font_size, other.font_size):
                repeated = True
                break
        if (repeated or _single_character_is_adjacent_to_cad(candidate, candidates)
                or _single_character_passes_run_projection(candidate, ink)):
            retained.append(candidate)
    return retained


def _supported_readings(candidates: list[_Candidate], gray: np.ndarray) -> list[_Candidate]:
    """Reject graphic fragments before they can displace actual labels.

    A circle, table edge or door swing can look like an isolated letter in
    several views. Use intact runs to establish which directions have text.
    Never infer a direction from the count of single-character detections.
    """
    ink = gray < 205
    support = defaultdict(int)
    retained = []
    for candidate in candidates:
        _, text = candidate
        token = text.content
        length = len(text.glyph_placements)
        digits = sum(ch.isdigit() for ch in token)
        cjk = len(_CJK_RE.findall(token))
        angle = round(text.rotate_deg / 10)
        left, top, right, bottom = _reading_box(candidate)
        height = bottom - top
        pitch = (right - left) / max(1, length * height)
        if cjk:
            # WinRT emits CJK radicals and punctuation for furniture and
            # hatching. Measure the number of separate strokes per scan
            # line in both directions, normalized for the number of glyphs.
            if digits < 2:
                if (cjk < length and (cjk < 2 or not token.isalnum())
                        or not 0.38 <= pitch <= 1.38
                        or height < 8 or (height < 11 and length < 3)):
                    continue
                patch = _read_ink(ink, (left, top, right, bottom), text.rotate_deg)
                h, w = patch.shape
                if not h or not w:
                    continue
                horizontal = np.count_nonzero(patch[1:] & ~patch[:-1]) + patch[0].sum()
                vertical = np.count_nonzero(patch[:, 1:] & ~patch[:, :-1]) + patch[:, 0].sum()
                strokes = horizontal / w + vertical / (h * length)
                if strokes < 3.6 and token not in ("上", "下"):
                    continue
        elif not token.strip("0O "):
            # Circular symbols have almost square advances, frequently
            # separated by much more white space than a string of zeros.
            if pitch > 0.82:
                continue
        strong = (digits and length >= 3 and not cjk) or (cjk == length and length >= 2)
        if strong and (cjk >= 3 or re.fullmatch(
                r"[A-Z]+-?\d+[a-z]?|\d+-[A-Z]+|\d{3,}|[A-Z0-9]*\d[ABCEΦφ]\d{2,}.*", token)):
            support[angle] += length
        retained.append((candidate, angle, strong))

    peak = max(support.values(), default=0)
    accepted = []
    for candidate, angle, strong in retained:
        _, text = candidate
        # Do not let a large population of upside-down fragments dominate
        # the correct reading. Keep genuine labels in mixed orientations.
        if angle and peak >= 12 and support[angle] < 0.15 * peak:
            if not strong or (support[-angle] > 6 * max(1, support[angle])
                              and not re.fullmatch(r"[A-Z]*\d{3,}|[A-Z]+-\d+", text.content)):
                continue
            if len(text.glyph_placements) < 3:
                continue
        accepted.append(candidate)
    return _gate_single_character_candidates(accepted, ink)


def _match_repeated_bands(
    gray: np.ndarray, strips: list[_Strip], candidates: list[_Candidate], ink: np.ndarray,
) -> list[_Candidate]:
    """Rescue tiny repeated CAD labels from exemplars on the current sheet.

    Learn only from whole-band readings observed at two distinct locations.
    Match normalized gray values, including internal gaps, in reading order.
    Never extend a partial OCR prefix by guessing its remaining characters.
    """
    readings = defaultdict(list)
    for candidate in candidates:
        _, text = candidate
        if (text.rotate_deg in (0, -90, 90)
                and re.fullmatch(r"[0-9A-Z][0-9A-Za-z@/;x()+.-]{2,}", text.content)
                and any(ch.isdigit() for ch in text.content)):
            readings[text.rotate_deg].append((*_reading_box(candidate), text.content))
    if not readings:
        return []
    trees = {a: cKDTree([((l+r)/2, (t+b)/2) for l, t, r, b, _ in group])
             for a, group in readings.items()}
    views = {0: gray, -90: np.rot90(gray, -1), 90: np.rot90(gray)}
    bands = []
    features = []
    tokens = []
    for strip in strips:
        angle = strip.angle
        # Use one view per physical band and direction.
        if strip.stretch < 1.5 or angle not in trees:
            continue
        u, v = int(strip.u + strip.margin), int(strip.v + strip.margin)
        w, h = int(strip.width - 2*strip.margin), int(strip.height - 2*strip.margin)
        if not 1.35 * h <= w <= 9 * h:
            continue
        x = u + (gray.shape[0] if angle == -90 else 0)
        y = v + (gray.shape[1] if angle == 90 else 0)
        patch = views[angle][y:y+h, x:x+w]
        if patch.shape != (h, w):
            continue
        labels = []
        for i in trees[angle].query_ball_point((u+w/2, v+h/2), 0.3*h):
            l, t, r, b, token = readings[angle][i]
            if abs(l-u) + abs(r-u-w) <= 0.4*h and abs(t-v) + abs(b-v-h) <= 0.4*h:
                labels.append(token)
        tokens.append(max(labels, key=len, default=""))
        bands.append((u, v, w, h, angle))
        thumbnail = Image.fromarray(patch).resize((40, 12), Image.Resampling.BILINEAR)
        features.append(_zero_mean_unit(np.asarray(thumbnail)))

    counts = Counter(tokens)
    donors = [i for i, token in enumerate(tokens) if token and counts[token] >= 2]
    if not donors:
        return []
    # Index by measured pixel dimensions and bound both work and memory
    # even on sheets with thousands of identical labels.
    by_size = defaultdict(list)
    for i in donors:
        _, _, w, h, _ = bands[i]
        for dw in range(-2, 3):
            for dh in range(-2, 3):
                by_size[w+dw, h+dh].append(i)
    matches = []
    vectors = np.stack(features)
    for i, (u, v, w, h, angle) in enumerate(bands):
        if tokens[i] or (w, h) not in by_size:
            continue
        indices = by_size[w, h][:512]
        scores = vectors[indices] @ vectors[i]
        best = int(scores.argmax())
        if scores[best] < 0.80:
            continue
        token = tokens[indices[best]]
        if any(tokens[indices[k]] != token for k in np.flatnonzero(scores >= scores[best] - 0.02)):
            continue
        candidate = _make_candidate([_Word(token, u, v, u+w, v+h)], angle, ink)
        if candidate:
            candidate[1].confidence = 0.78
            matches.append(candidate)
    return matches


def _reliable_template(candidate: _Candidate) -> bool:
    """A full-sheet rescue must be more than a loose shape match."""
    _, text = candidate
    token = text.content
    if len(token) == 1:
        if token in "O0":
            l, t, r, b = _reading_box(candidate)
            if r - l > 0.85 * (b - t):
                return False
        return text.confidence >= 0.68 and (token.isupper() or token.isdigit())
    if text.confidence < 0.62 or " " in token:
        return False
    # A split drawing symbol often matches an alternating sequence of
    # lowercase strokes and punctuation with no coherent CAD label.
    return bool(re.search("[A-Z0-9]", token)
                and re.fullmatch(r"[A-Z0-9Φφ×±+./@():-]+[a-z]?|[0-9]+x[0-9]+", token))


def _template_runs(
    items: list[_GlyphItem], artifacts: PreprocessArtifacts,
) -> list[_Candidate]:
    if not items:
        return []
    bank = _get_template_bank()
    items = _split_touching_glyphs(items, artifacts.gray)
    items = _premerge_split_glyphs(items, bank)
    runs = _cluster_runs(items, bank)
    candidates = []
    for indices, rot_deg in runs:
        if not indices:
            continue
        rot_k = -1 if rot_deg != 0.0 else 0

        # Size sanity filter for huge graphic blobs or tiny specks.
        if len(indices) == 1:
            g = items[indices[0]]
            if g.area < 12 or max(g.w, g.h) < 5 or max(g.w, g.h) > 160:
                continue
            if violates_template_negative_space(g.mask, g.mask):
                continue

        # Discard line tips before they can set the baseline, anchor, or
        # character height of a real label beside them.
        _, raw_matches = _match_run_orientation(items, indices, bank, rot_k=rot_k)
        matches = []
        for idx, match in zip(indices, raw_matches, strict=True):
            g = items[idx]
            if match[0] in _STEM_CHARS and _stem_continues(artifacts.ink_mask, g.x0, g.y0, g.x1, g.y1):
                continue
            matches.append((idx, match))
        if not matches:
            continue
        indices = [idx for idx, _ in matches]

        # Compute run bounding box.
        x0 = min(items[i].x0 for i in indices)
        y0 = min(items[i].y0 for i in indices)
        x1 = max(items[i].x1 for i in indices)
        y1 = max(items[i].y1 for i in indices)
        run_w = float(max(1, x1 - x0))
        run_h = float(max(1, y1 - y0))

        # Span coordinates along the reading/perpendicular axis.
        if rot_deg != 0.0:
            perp_top = float(x0)
            perp_bot = float(x1)
            perp_h = run_w
        else:
            perp_top = float(y0)
            perp_bot = float(y1)
            perp_h = run_h

        chars: list[str] = []
        confs: list[float] = []
        for idx, (ch, sc, ranked) in matches:
            refined = _refine_char_with_run_geometry(
                ch, ranked, items[idx], perp_top, perp_bot, perp_h, rot_deg
            )
            chars.append(refined)
            confs.append(float(max(0.0, min(1.0, sc))))

        # Noise filtering.
        if len(indices) == 1:
            c0 = chars[0]
            sc0 = confs[0]
            if sc0 < 0.40:
                continue
            if c0 in _PUNCTUATION_CHARS and sc0 < 0.58:
                continue
        elif sum(confs) / len(confs) < 0.32:
            continue

        for j, idx in enumerate(indices):
            g = items[idx]
            if chars[j] not in "il1I-|" or not violates_template_negative_space(g.mask, g.mask):
                continue
            # Preserve a short dash only when bounded by real white space.
            if not (chars[j] == "-" and 0 < j < len(indices) - 1
                    and _hyphen_bridge(artifacts.ink_mask, rot_deg, -g.cy if rot_deg else g.cx,
                                        (perp_top + perp_bot) / 2, 1.22 * perp_h)):
                chars[j] = ""
        if not any(chars):
            continue
        if not all(chars):
            kept = [(idx, char, score) for idx, char, score in zip(indices, chars, confs, strict=True) if char]
            indices, chars, confs = map(list, zip(*kept, strict=True))
        content = _normalize_token(chars, confs, rot_deg).strip()
        if not any(c.isalnum() for c in content):
            continue

        font_size = _estimate_font_size(items, indices, chars, rot_deg)
        confidence = float(max(0.0, min(1.0, sum(confs) / len(confs))))

        # Use the original masks for each measured character. The semantic
        # primitive keeps the run's anchor even when SVG uses individual origins.
        left = -float(y1) if rot_deg else float(x0)
        top, bottom = perp_top, perp_bot
        words = []
        for idx, ch in zip(indices, content, strict=True):
            glyph = items[idx]
            u0, u1 = (-glyph.y1, -glyph.y0) if rot_deg else (glyph.x0, glyph.x1)
            words.append(_Word(ch, u0, top, u1, bottom))
        run = _make_candidate(words, rot_deg, artifacts.ink_mask, template_size=font_size)
        if run is None:
            continue
        box, text = run
        text.confidence = confidence
        text.x, text.y = _rotate(left, top + 0.88 * (bottom - top), rot_deg)
        if rot_deg:
            text.rotate_cx, text.rotate_cy = (x0 + x1)/2, (y0 + y1)/2
        candidates.append((box, text))
    return candidates


@lru_cache(maxsize=1)
def _cad_font() -> ImageFont.FreeTypeFont | None:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, 110)
        except OSError:
            # Both fonts are optional on minimal installations.
            continue
    return None


@lru_cache(maxsize=96)
def _cad_outline(ch: str) -> Image.Image:
    font = _cad_font()
    if font is None:
        raise RuntimeError("No outline font available for CAD matching")
    canvas = Image.new("L", (200, 200))
    ImageDraw.Draw(canvas).text((20, 140), ch, font=font, fill=255, anchor="ls")
    return canvas.crop(canvas.getbbox())


def _normalized_rows(pixels: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    rows = pixels.astype(np.float32).reshape(len(pixels), -1)
    rows -= rows.mean(axis=1, keepdims=True)
    if weights is not None:
        rows *= weights
    rows /= np.maximum(1, np.linalg.norm(rows, axis=1, keepdims=True))
    return rows


_RING_CHARS = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ/"


@lru_cache(maxsize=1)
def _ring_templates() -> np.ndarray:
    return _normalized_rows(np.stack([
        np.asarray(_cad_outline(ch).resize((12, 20), Image.Resampling.BILINEAR))
        for ch in _RING_CHARS
    ]))


def _ring_interiors(gray: np.ndarray):
    """Find closed white interiors even when a letter or leader touches the ring."""
    labels, _ = ndimage.label(gray >= 205)
    theta = np.arange(64) * math.pi / 32
    for sy, sx in ndimage.find_objects(labels):
        w, h = sx.stop - sx.start, sy.stop - sy.start
        if not (22 <= w <= 128 and 0.92 * w <= h <= 1.08 * w):
            continue
        cx, cy = sx.start + w/2, sy.start + h/2
        radius = (w + h) / 4
        if radius + 4 >= min(cx, cy, gray.shape[0]-cy, gray.shape[1]-cx):
            continue
        radii = radius + np.arange(-2, 4)[:, None]
        ring = gray[(cy + radii*np.sin(theta)).astype(int), (cx + radii*np.cos(theta)).astype(int)]
        if np.mean(ring.min(0) < 165) < 0.90 or np.mean(ring[0] < 165) > 0.36:
            continue
        y, x = np.mgrid[sy, sx] + 0.5
        inside = np.hypot(x-cx, y-cy) < radius - 0.65
        patch = np.where(inside, 255-gray[sy, sx], 0)
        patch[patch < 65] = 0
        rows = np.flatnonzero(patch.any(axis=1))
        if len(rows) < 4 or not 0.25*h < np.ptp(rows)+1 < 0.64*h:
            continue
        top, bottom = rows[0], rows[-1]+1
        yield sx.start, sy.start+int(top), patch[top:bottom], inside[top:bottom]


def _clipped_ring_scores(patch: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Fit just the visible part of a terminal glyph, without stretching a clipped edge."""
    height, width = patch.shape
    templates, indices = [], []
    for i, ch in enumerate(_RING_CHARS):
        outline = _cad_outline(ch)
        for compression in (0.65, 0.74):
            w = max(1, round(height * compression * outline.width / outline.height))
            if w + 3 < width:
                continue
            glyph = np.asarray(outline.resize((w, height), Image.Resampling.BILINEAR))
            # One pixel of uncertainty in the measured left bearing.
            padded = np.zeros((height, max(w, width)+2), np.uint8)
            padded[:, 1:w+1] = glyph
            for dx in range(3):
                templates.append(padded[:, dx:dx+width][visible])
                indices.append(i)
    scores = np.zeros(len(_RING_CHARS), np.float32)
    if templates:
        response = _normalized_rows(np.stack(templates)) @ _normalized_rows(patch[visible][None])[0]
        np.maximum.at(scores, indices, response)
    return scores


def _read_ring(patch: np.ndarray, visible: np.ndarray) -> str | None:
    height, width = patch.shape
    spans = np.flatnonzero(np.diff(np.pad(patch.any(0), 1))).reshape(-1, 2)
    if not 1 <= len(spans) <= 5:
        return None
    token = ""
    for x, end in spans:
        glyph = patch[:, x:end]
        rows = np.flatnonzero(glyph.any(1))
        glyph = glyph[rows[0]:rows[-1]+1]
        aspect = glyph.shape[1] / height
        if (glyph.shape[0] < 0.25*height and 0.18 < aspect < 0.62
                and abs(rows.mean()/height - 0.5) < 0.22):
            token += "-"
            continue
        if not (0.12 <= aspect <= 0.85 and glyph.shape[0] >= 0.61*height):
            return None
        if end >= width-2 and not visible[:, x:].all():
            scores = _clipped_ring_scores(patch[:, x:], visible[:, x:])
        else:
            tile = Image.fromarray(glyph).resize((12, 20), Image.Resampling.BILINEAR)
            scores = _ring_templates() @ _normalized_rows(np.asarray(tile)[None])[0]
        if aspect < 0.32:
            scores[1] += 0.12
        if token.isdigit():
            scores[10:-1] -= 0.19
        if token.endswith("-"):
            scores[-1] -= 0.2
        if scores.max() < 0.53:
            return None
        token += _RING_CHARS[scores.argmax()]
    return token if re.fullmatch(r"[A-Z0-9]+(?:[-/][A-Z0-9]+)?", token) else None


def _ring_runs(gray: np.ndarray, ink: np.ndarray) -> list[_Candidate]:
    if _cad_font() is None:
        return []
    result = []
    for x, y, patch, visible in _ring_interiors(gray):
        token = _read_ring(patch, visible)
        if not token:
            continue
        cols = np.flatnonzero(patch.any(0))
        word = _Word(token, x+int(cols[0]), y, x+int(cols[-1])+1, y+len(patch))
        candidate = _make_candidate([word], 0, ink, template_size=1.38*len(patch))
        if candidate:
            result.append(candidate)
    return result


@lru_cache(maxsize=6)
def _small_print_bank(cap: float, alphabet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a compressed engineering font at several subpixel phases."""
    rows, cols = round(cap)+2, round(0.70*cap)
    weights = np.ones((rows, cols), np.float32)
    # The side columns can contain a stroke from the adjacent glyph.
    weights[:, [0, -1]] = 0.68
    widths = {"1": 0.26, "C": 0.64, "L": 0.45, "/": 0.28, "(": 0.21, ")": 0.21,
              "@": 0.72, "x": 0.44, "a": 0.47, "e": 0.47}
    heights = {"(": 1.3, ")": 1.3, "x": 0.7, "a": 0.72, "e": 0.72, "@": 1.12}
    templates, chars, penalties = [], [], []
    for ch in alphabet:
        glyph = _cad_outline(ch)
        canvas = Image.new("L", (glyph.width+200, glyph.height+200))
        canvas.paste(glyph, (100, 100))
        w = cap * widths.get(ch, 0.46 if ch.isdigit() else 0.56)
        h = cap * heights.get(ch, 1)
        sx, sy = glyph.width / w, glyph.height / h
        for dx in (-1/3, 0, 1/3):
            for dy in (-0.30, 0.25):
                u = 100 + glyph.width/2 - sx * (cols/2 + dx)
                v = 100 + glyph.height/2 - sy * (rows/2 + dy + abs(h-cap)/2)
                tile = canvas.resize((cols, rows), Image.Resampling.LANCZOS,
                                     box=(u, v, u+cols*sx, v+rows*sy))
                templates.append(np.asarray(tile))
                chars.append(ch)
                # Straight strokes and arcs also occur in the geometry.
                penalties.append(0.09 if ch in "()/xI" else 0.04 if ch in "Lea" else 0)
    bank = _normalized_rows(np.stack(templates), weights.ravel())
    return bank, np.array(chars), np.array(penalties, np.float32), weights


def _small_print_window(
    view: np.ndarray, x: float, y: float, cap: float,
) -> tuple[np.ndarray, int, int]:
    """Crop beyond both glyph bounds and keep the rounded center in local coordinates."""
    cx, cy = round(x), round(y)
    radius = round(0.92 * cap)
    left, top = max(0, cx - radius), max(0, cy - radius)
    window = view[top:cy + radius + 1, left:cx + radius + 1]
    return window, cx - left, cy - top


def _small_print_line_interference(
    view: np.ndarray, x: float, y: float, rows: int, cols: int, cap: float,
) -> bool:
    """Reject a grid crossing or an oversized stroke through the glyph center."""
    window, cx, cy = _small_print_window(view, x, y, cap)
    dark = window < 220
    if dark.shape[0] < rows + 2 or dark.shape[1] < cols + 2:
        return False

    def center_line(lines: np.ndarray, center: int) -> int | None:
        # Require contiguous ink, not just a high average across broken strokes.
        run = b"\x01" * math.ceil(0.90 * lines.shape[1])
        for i in range(max(0, center - 1), min(len(lines), center + 2)):
            if run in lines[i].tobytes():
                return i
        return None

    horizontal = center_line(dark, cy)
    vertical = center_line(dark.T, cx)
    if horizontal is None and vertical is None:
        return False
    if horizontal is not None and vertical is not None:
        return True

    # Only the component containing the crossing stroke matters. A nearby
    # beam may span the full width without touching the label at all.
    labels, _ = ndimage.label(dark, np.ones((3, 3), bool))
    label = labels[horizontal, cx] if horizontal is not None else labels[cy, vertical]
    if not label:
        return False
    sy, sx = ndimage.find_objects(labels)[label - 1]
    return sx.stop - sx.start > 1.15 * cap and sy.stop - sy.start > 1.55 * cap


def _small_print_independent_peak(
    view: np.ndarray, x: float, y: float, cap: float, rows: int, cols: int,
) -> bool:
    """Require some glyph ink independent of uninterrupted grid lines."""
    window, cx, cy = _small_print_window(view, x, y, cap)
    x0, y0 = max(0, cx - cols // 2), max(0, cy - rows // 2)
    xs, ys = slice(x0, x0 + cols), slice(y0, y0 + rows)
    core = window[ys, xs]
    if not core.size:
        return False
    # A bare grid intersection can match an off-center L. Ignore only the
    # rows and columns that stay dark across the entire extended window.
    ink = core < 220
    ink[window[ys, :].max(axis=1) < 220, :] = False
    ink[:, window[:, xs].max(axis=0) < 220] = False
    if not ink.any():
        return False
    return not _small_print_line_interference(view, x, y, rows, cols, cap)


def _small_print_peak_mask(view, x, y, cap, rows, cols):
    """Batch full windows, keeping the scalar check for clipped glyphs."""
    radius = round(0.92 * cap)
    side = 2 * radius + 1
    left = np.rint(x).astype(np.intp) - radius
    top = np.rint(y).astype(np.intp) - radius
    full = (left >= 0) & (top >= 0) & (left + side <= view.shape[1]) & (top + side <= view.shape[0])
    keep = np.empty(len(x), dtype=bool)
    for i in np.flatnonzero(~full):
        keep[i] = _small_print_independent_peak(view, x[i], y[i], cap, rows, cols)
    if not full.any():
        return keep

    windows = np.lib.stride_tricks.sliding_window_view(view, (side, side))
    ys = slice(radius - rows // 2, radius - rows // 2 + rows)
    xs = slice(radius - cols // 2, radius - cols // 2 + cols)

    def center_line(ink):
        lines = ink[:, radius - 1:radius + 2]
        runs = np.lib.stride_tricks.sliding_window_view(lines, math.ceil(0.90 * side), axis=2)
        return runs.all(axis=3).any(axis=(1, 2))

    indices = np.flatnonzero(full)
    for start in range(0, len(indices), 2048):
        ids = indices[start:start + 2048]
        ink = windows[top[ids], left[ids]] < 220
        core = ink[:, ys, xs].copy()
        core &= ~ink[:, ys, :].all(axis=2, keepdims=True)
        core &= ~ink[:, :, xs].all(axis=1, keepdims=True)
        keep[ids] = core.any(axis=(1, 2))
        if side < max(rows, cols) + 2:
            continue
        horizontal = center_line(ink)
        vertical = center_line(ink.transpose(0, 2, 1))
        keep[ids[horizontal & vertical]] = False
        # The union bounding box bounds every connected component. Most
        # through strokes cannot exceed both spans, so skip labelling them.
        check = (horizontal ^ vertical) & keep[ids]
        if not check.any():
            continue
        patches = ink[check]
        occupied_x = patches.any(axis=1)
        occupied_y = patches.any(axis=2)
        span_x = side - occupied_x.argmax(1) - occupied_x[:, ::-1].argmax(1)
        span_y = side - occupied_y.argmax(1) - occupied_y[:, ::-1].argmax(1)
        large = (span_x > 1.15*cap) & (span_y > 1.55*cap)
        for i in ids[check][large]:
            keep[i] = not _small_print_line_interference(view, x[i], y[i], rows, cols, cap)
    return keep


def _small_print_peaks(view: np.ndarray, cap: float, alphabet: str):
    bank, chars, penalty, weights = _small_print_bank(cap, alphabet)
    rows, cols = weights.shape
    source = 255 - view
    level = ndimage.uniform_filter(source, (rows, cols))
    # Project the minimum ink coverage into the observed contrast range.
    # Sparse sampling keeps the estimate cheap on large monochrome sheets.
    sample = source[::3, ::3]
    signal = sample[sample >= 32]
    contrast = np.percentile(signal, 95) if signal.size else 255
    minimum = min(29, max(10, round(29 * contrast / 235)))
    y, x = np.where((level >= minimum) & (level <= 113))
    y -= rows//2
    x -= cols//2
    ok = (x >= 0) & (y >= 0) & (x+cols <= view.shape[1]) & (y+rows <= view.shape[0])
    x, y = x[ok], y[ok]
    patches = np.lib.stride_tricks.sliding_window_view(source, (rows, cols))
    # Never materialize all patches or the full page-by-template response matrix.
    scores = np.empty(len(x), np.float32)
    indices = np.empty(len(x), np.int32)
    for start in range(0, len(x), 8192):
        part = slice(start, start+8192)
        vectors = _normalized_rows(patches[y[part], x[part]], weights.ravel())
        response = vectors @ bank.T
        response -= penalty
        best = response.argmax(1)
        scores[part] = response[np.arange(len(best)), best]
        indices[part] = best

    good = scores >= 0.54
    x, y = x[good]+cols/2, y[good]+rows/2
    labels, scores = chars[indices[good]], scores[good]
    if len(x):
        detached = _small_print_peak_mask(view, x, y, cap, rows, cols)
        x, y, labels, scores = x[detached], y[detached], labels[detached], scores[detached]
    if not len(x):
        return x, y, labels, scores
    # Non-maximum suppression in an ellipse smaller than one character cell.
    tree = cKDTree(np.column_stack((x, y*0.53)))
    a, b = tree.query_pairs(0.40*cap, output_type="ndarray").T
    keep = np.ones(len(x), bool)
    keep[np.where(scores[a] > scores[b], b, a)] = False
    return x[keep], y[keep], labels[keep], scores[keep]


def _small_print_runs(gray: np.ndarray, ink: np.ndarray, angle: int, cap: float, alphabet: str) -> list[_Candidate]:
    """Detect aligned runs, including those merged into adjacent baselines by thresholding."""
    view = np.rot90(gray, angle//90)
    x, y, chars, scores = _small_print_peaks(view, cap, alphabet)
    # Both ends of a hatch can look like rows of ones. Check the stroke in
    # the reading frame before it can connect two otherwise separate labels.
    keep = np.ones(len(chars), bool)
    for i in np.flatnonzero(chars == "1"):
        keep[i] = not _stem_continues(
            view, round(x[i]-0.24*cap), round(y[i]-cap/2),
            round(x[i]+0.24*cap), round(y[i]+cap/2),
        )
    x, y, chars, scores = x[keep], y[keep], chars[keep], scores[keep]
    tree = cKDTree(np.column_stack((x, y)))
    a, b = tree.query_pairs(1.43*cap, output_type="ndarray").T
    aligned = (abs(y[a]-y[b]) <= 0.265*cap) & (abs(x[a]-x[b]) >= 0.36*cap)
    uf = _UnionFind(len(x))
    for i, j in zip(a[aligned].tolist(), b[aligned].tolist(), strict=True):
        uf.union(i, j)

    result = []
    u = x - view.shape[1] if angle == -90 else x
    v = y - view.shape[0] if angle == 90 else y
    for group in uf.groups():
        if len(group) < 3:
            continue
        group.sort(key=u.__getitem__)
        token = "".join(chars[group])
        compact = token.replace(" ", "")
        if len(set(compact)) <= 1 and len(compact) <= 5:
            # Repeated ones/Is and short vertical stroke clusters are common
            # hatch endpoints, not useful engineering labels.
            continue
        if (np.ptp(v[group]) > 0.50*cap or scores[group].mean() < 0.69
                or scores[group].max() < 0.78 or not any(ch.isdigit() for ch in token)
                or sum(ch.isalnum() and ch not in "ILx" for ch in token) < 2):
            continue
        center = float(np.median(v[group]))
        words = [_Word(str(chars[i]), u[i]-0.31*cap, center-cap/2, u[i]+0.31*cap, center+cap/2)
                 for i in group]
        candidate = _make_candidate(words, angle, ink, template_size=1.4*cap)
        if candidate:
            candidate[1].confidence = 0.82
            result.append(candidate)
    return result


def _cross_direction_runs(artifacts, candidates: list[_Candidate]) -> list[_Candidate]:
    """Share observed cap heights across perpendicular CAD baselines.

    With thin strokes, rounding either edge of a word box can shift the
    estimated cap by one pixel. Only revisit the larger estimate, and only
    when a perpendicular set of whole labels supports the smaller size.
    """
    directions = _dense_directions(candidates)
    if 0 not in directions:
        return []
    for angle, (cap, _) in directions.items():
        if not angle or not math.isclose(abs(cap - directions[0][0]), 1.):
            continue
        target = angle if cap > directions[0][0] else 0
        size = min(cap, directions[0][0])
        gray = artifacts.gray
        clean = _restore_crossings(gray, _suppress_long_lines(gray, artifacts.text_mask))
        runs = _small_print_runs(clean, artifacts.ink_mask, target, size, directions[target][1])
        return [(box, text) for box, text in runs if len(text.content) >= 4 and " " not in text.content]
    return []


def _dense_directions(readings: list[_Candidate]) -> dict[int, tuple[float, str]]:
    """Measure cap height from independent whole labels, never from graphic fragments."""
    heights = defaultdict(list)
    letters = defaultdict(Counter)
    coverage = _Coverage()
    for candidate in sorted(readings, key=_winrt_priority, reverse=True):
        if not coverage.add(candidate):
            continue
        _, text = candidate
        if (text.rotate_deg in (0, -90, 90) and text.content.isascii()
                and len(text.content) >= 3 and any(c.isdigit() for c in text.content)):
            _, top, _, bottom = _reading_box(candidate)
            heights[int(text.rotate_deg)].append(bottom-top)
            letters[int(text.rotate_deg)].update(text.content)
    result = {}
    for angle, samples in heights.items():
        if len(samples) < 25:
            continue
        height = float(np.median(samples))
        if 7 <= height < 10:
            # Allow for antialiasing on the two edges of the WinRT rectangle.
            cap = math.floor(height) - 0.6
            # Keep basic beam prefixes and dimension symbols. Restrict
            # lookalike letters in numeric runs to avoid O/0, I/1, S/5.
            alphabet = "0123456789/()@xKL" + "".join(
                ch for ch in "ABCDEFGHJMNPQRTUVWXYZae"
                if letters[angle][ch] >= max(2, len(samples)*0.01)
            )
            result[angle] = (cap, alphabet)
    return result


def _normalize_final_punctuation(texts: list[TextPrimitive]) -> list[TextPrimitive]:
    """Remove stroke noise and repair leading decimal points in final OCR runs."""
    normalized: list[TextPrimitive] = []
    digits = "0123456789"

    def cad_colon(original: str, index: int) -> bool:
        if index <= 0 or index + 1 >= len(original) or original[index + 1] not in digits:
            return False
        previous = original[index - 1]
        return (previous in digits or previous.isalpha()
                or bool(_CJK_RE.fullmatch(previous)) or previous in "ΦφØø⌀ABC")

    for text in texts:
        original = text.content
        if not original:
            continue
        angle = float(text.rotate_deg) % 360.0
        horizontal = angle % 180.0 < 20.0 or angle % 180.0 > 160.0
        replacements: dict[int, str] = {}
        kept_indices: list[int] = []
        for index, char in enumerate(original):
            if char == ",":
                continue
            if char in (":", "："):
                if not cad_colon(original, index):
                    continue
            if (
                horizontal
                and char == "."
                and index + 1 < len(original)
                and original[index + 1] in digits
                and (index == 0 or original[index - 1] not in digits)
            ):
                char = "-"
            kept_indices.append(index)
            replacements[index] = char

        content = "".join(replacements[index] for index in kept_indices)
        if not content.strip():
            continue

        placements = text.glyph_placements
        if placements and content != original:
            nonspace_indices = [index for index, char in enumerate(original) if not char.isspace()]
            if len(placements) == len(original):
                source_indices = list(range(len(original)))
            elif len(placements) == len(nonspace_indices):
                source_indices = nonspace_indices
            else:
                # Keep measured coordinates from partially populated legacy
                # tuples and align the surviving glyphs in source order.
                source_indices = nonspace_indices[:len(placements)]
            remapped = [
                    (replacements[index], *placement[1:])
                    for placement, index in zip(placements, source_indices, strict=False)
                    if index in replacements and not original[index].isspace()
                ]
            target = [char for char in content if not char.isspace()]
            if len(remapped) > len(target):
                remapped = remapped[:len(target)]
            if len(remapped) < len(target):
                # This branch is only for malformed legacy tuples. Normal OCR
                # candidates always supply one placement per non-space glyph.
                angle = float(text.rotate_deg)
                step = float(text.font_size) * 0.55
                if remapped:
                    _, px, py, size, _ = remapped[-1]
                else:
                    px, py, size = float(text.x), float(text.y), float(text.font_size)
                for char in target[len(remapped):]:
                    px, py = _rotate(px + step, py, angle)
                    remapped.append((char, px, py, size, angle))
            placements = tuple(remapped)
            text = replace(text, content=content, glyph_placements=placements)
        elif content != original:
            text = replace(text, content=content)
        target_chars = [char for char in content if not char.isspace()]
        if placements and len(placements) != len(target_chars):
            fixed = []
            for index, char in enumerate(target_chars):
                if index < len(placements):
                    placement = placements[index]
                    fixed.append((char, *placement[1:]))
                    continue
                if fixed:
                    _, px, py, size, rotation = fixed[-1]
                else:
                    px, py, size, rotation = text.x, text.y, text.font_size, text.rotate_deg
                px, py = _rotate(px + 0.55 * size, py, rotation)
                fixed.append((char, px, py, size, rotation))
            placements = tuple(fixed)
            text = replace(text, glyph_placements=placements)
        normalized.append(text)
    return normalized


def _template_item_quality(item: _GlyphItem) -> tuple[float, float, float]:
    ratio = item.area / max(1.0, float(item.w * item.h))
    return abs(ratio - 0.42), -float(min(item.w, item.h)), -float(item.area)


def _spatial_template_budget(items: list[_GlyphItem]) -> list[_GlyphItem]:
    """Keep template rescue work distributed over uncovered 64px grid cells."""
    if len(items) <= 2048:
        return items
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        cells[(math.floor(item.cx / 64), math.floor(item.cy / 64))].append(index)
    budget = min(len(items), min(2048, max(1024, 2 * len(cells))))
    ranked = {
        cell: sorted(indices, key=lambda index: _template_item_quality(items[index]))
        for cell, indices in cells.items()
    }
    cell_order = sorted(
        ranked,
        key=lambda cell: _template_item_quality(items[ranked[cell][0]]),
    )
    selected: list[int] = []
    # First give each uncovered grid cell a high-quality representative. Then
    # spend the remaining budget round-robin so dense cells cannot monopolize
    # the rescue pass.
    for rank in range(max(1, math.ceil(budget / max(1, len(cell_order))))):
        for cell in cell_order:
            indices = ranked[cell]
            if rank >= len(indices) or len(selected) >= budget:
                continue
            selected.append(indices[rank])
        if len(selected) >= budget:
            break
    if len(selected) < budget:
        selected_set = set(selected)
        for index in sorted(range(len(items)), key=lambda i: _template_item_quality(items[i])):
            if index not in selected_set:
                selected.append(index)
                selected_set.add(index)
                if len(selected) >= budget:
                    break
    selected.sort()
    return [items[index] for index in selected]


def recognize_texts(
    artifacts: PreprocessArtifacts,
    context: DrawingContext | None = None,
    extra_angles_deg: tuple[float, ...] = (),
) -> list[TextPrimitive]:
    """Fuse offline WinRT and local CAD templates, retaining whole semantic runs."""
    winrt = _winrt_runs(artifacts, extra_angles_deg) if extra_angles_deg else _winrt_runs(artifacts)
    coverage = _Coverage()
    small = artifacts.width * artifacts.height <= 1_000_000
    # Exact hinted outlines have reliable advances even at native 10-18 px.
    # Never perform a full-sheet scan of every template on dense drawings.
    if small and artifacts.gray is not None:
        gray = (np.asarray(Image.fromarray(artifacts.rgb).convert("L"))
                if artifacts.rgb is not None else artifacts.gray)
        for candidate in _native_runs(gray):
            coverage.add(candidate)

    # Competing readings must be resolved before deferring small-image
    # ASCII. Otherwise a sideways fragment such as 00乙 can displace 4200.
    detected = _Coverage()
    readings = _select_orientations(winrt, artifacts.ink_mask)
    for candidate in sorted(readings, key=_winrt_priority, reverse=True):
        detected.add(candidate)
    if not small and artifacts.gray is not None:
        for candidate in _ring_runs(artifacts.gray, artifacts.ink_mask):
            coverage.add(candidate)
    for candidate in detected.accepted:
        if not small or _contains_cjk(candidate[1].content):
            coverage.add(candidate)

    items = [g for g in _extract_glyph_items(artifacts)
             if not coverage.contains(g.cx, g.cy) and 2 <= max(g.w, g.h) <= 160]
    if not small and len(items) > 400:
        # Match only plausible uncovered glyphs. Limit the rescue work even
        # when a sheet contains thousands of detached hatches or broken lines.
        items = [g for g in items if g.area >= 10 and min(g.w, g.h) >= 3
                 and max(g.w, g.h) <= 64 and g.area < 0.87 * g.w * g.h]
        if winrt:
            items = _spatial_template_budget(items)
    remaining = _template_runs(items, artifacts)
    if not small and winrt:
        remaining = [c for c in remaining if _reliable_template(c)]
    if small:
        # Crisp outline matches can resolve ambiguous digits (e.g. KL1/KLI).
        # The same competition always includes every deferred WinRT label.
        remaining.extend(c for c in detected.accepted if not _contains_cjk(c[1].content))
    for candidate in sorted(remaining, key=_winrt_priority, reverse=True):
        coverage.add(candidate)
    # Re-estimate cap heights after orientation arbitration and de-duplication.
    # An additional scale may fill empty regions but never displace a reading.
    if not small and winrt and artifacts.gray is not None and _cad_font() is not None:
        for candidate in _cross_direction_runs(artifacts, coverage.accepted):
            coverage.add(candidate)
    accepted = _gate_single_character_candidates(coverage.accepted, artifacts.ink_mask)
    return _normalize_final_punctuation([text for _, text in accepted])
