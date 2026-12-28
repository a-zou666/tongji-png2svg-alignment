"""Image preprocessing, color-layer separation, and graphic-vs-text splitting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .contracts import ConnectedGlyph, PreprocessArtifacts
from .geometry import (
    _angular_coverage_deg,
    _fit_circle_geometric,
    _line_fit_rms,
    _trace_chains,
    skeletonize_zhang_suen,
)


def _load_rgb_array(image_path_or_array: str | Path | np.ndarray) -> np.ndarray:
    """Load an image path or ndarray into an (H, W, 3) uint8 RGB array."""
    if isinstance(image_path_or_array, (str, Path)):
        with Image.open(image_path_or_array) as img:
            if img.mode == "RGBA":
                rgba = np.asarray(img, dtype=np.float32)
                alpha = rgba[:, :, 3:4] / 255.0
                rgb_f = rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
                return np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(image_path_or_array)
    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if arr_f.size > 0 and float(np.nanmax(arr_f)) <= 1.0:
            arr_f = arr_f * 255.0
        arr = np.clip(np.round(arr_f), 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            return np.repeat(arr, 3, axis=2)
        if channels == 3:
            return arr.copy()
        if channels == 4:
            rgba = arr.astype(np.float32)
            alpha = rgba[:, :, 3:4] / 255.0
            rgb_f = rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
            return np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def _estimate_local_background(gray_f: np.ndarray) -> np.ndarray:
    """Fast local background estimation using downsampled maximum filter."""
    height, width = gray_f.shape
    scale = 4 if min(height, width) >= 120 else 2 if min(height, width) >= 40 else 1

    if scale > 1:
        small_h = max(1, height // scale)
        small_w = max(1, width // scale)
        small_img = Image.fromarray(gray_f.astype(np.float32), mode="F").resize(
            (small_w, small_h), resample=Image.Resampling.BILINEAR
        )
        small = np.asarray(small_img, dtype=np.float32)
        win = max(5, min(15, (min(small_h, small_w) // 8) | 1))
        small_bg = ndimage.maximum_filter(small, size=win)
        local_bg = np.asarray(
            Image.fromarray(small_bg.astype(np.float32), mode="F").resize(
                (width, height), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    else:
        win = max(5, min(15, (min(height, width) // 2) | 1))
        local_bg = ndimage.maximum_filter(gray_f, size=win).astype(np.float32)

    global_bg = float(np.percentile(gray_f, 92))
    bg_floor = max(140.0, global_bg - 25.0)
    return np.clip(np.maximum(local_bg, bg_floor), 100.0, 255.0)


def _white_balance_rgb(
    rgb: np.ndarray, gray_f: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize faint gray/cream scans toward a clean white background."""
    bg_thresh = float(np.percentile(gray_f, 94))
    if bg_thresh >= 255.0:
        # Every selected background pixel is already white. Avoid copying the page.
        return rgb, gray_f
    bg_pixels = rgb[gray_f >= bg_thresh]
    if bg_pixels.size == 0:
        return rgb, gray_f

    bg_rgb = np.median(bg_pixels.astype(np.float32), axis=0)
    if float(np.min(bg_rgb)) >= 246.0:
        return rgb, gray_f

    gains = 255.0 / np.clip(bg_rgb, 110.0, 255.0)
    balanced = np.clip(
        rgb.astype(np.float32) * gains[None, None, :], 0.0, 255.0
    ).astype(np.uint8)
    bal_gray = (
        0.299 * balanced[:, :, 0].astype(np.float32)
        + 0.587 * balanced[:, :, 1].astype(np.float32)
        + 0.114 * balanced[:, :, 2].astype(np.float32)
    )
    return balanced, bal_gray


def _is_large_monochrome(rgb: np.ndarray, balanced: np.ndarray) -> bool:
    """Check every pixel so a sparse colored CAD layer cannot escape sampling."""
    if max(rgb.shape[:2]) < 2000:
        return False
    for start in range(0, len(rgb), 256):
        block = rgb[start : start + 256]
        for channel in (0, 2):
            delta = np.subtract(block[:, :, channel], block[:, :, 1], dtype=np.int16)
            if np.abs(delta).max() > 6:
                return False
        if balanced is not rgb:
            # On dark tinted paper, white balance can amplify even a small
            # channel difference enough to reach the color layer threshold.
            r, g, b = np.moveaxis(balanced[start : start + 256], -1, 0)
            chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            if chroma.max() > 35:
                return False
    return True


def _compute_hsv_components(
    rgb_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute hue [0, 360), saturation [0, 1], chroma delta [0, 255], and max value [0, 255]."""
    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1.0, delta / np.maximum(cmax, 1.0), 0.0)

    hue = np.zeros_like(cmax, dtype=np.float32)
    nz = delta > 1e-3
    safe_delta = np.where(nz, delta, 1.0)

    r_mask = nz & (cmax == r)
    g_mask = nz & (~r_mask) & (cmax == g)
    b_mask = nz & (~r_mask) & (~g_mask)

    hue[r_mask] = (60.0 * ((g[r_mask] - b[r_mask]) / safe_delta[r_mask])) % 360.0
    hue[g_mask] = 60.0 * ((b[g_mask] - r[g_mask]) / safe_delta[g_mask] + 2.0)
    hue[b_mask] = 60.0 * ((r[b_mask] - g[b_mask]) / safe_delta[b_mask] + 4.0)

    return hue, sat, delta, cmax


def _remove_tiny_noise_specks(
    ink_mask: np.ndarray, diff: np.ndarray, strong_sat: np.ndarray | None
) -> np.ndarray:
    """Drop isolated 1-2px faint noise specks while preserving real dark dots and color lines."""
    structure = np.ones((3, 3), dtype=np.int8)
    labeled, num_features = ndimage.label(ink_mask, structure=structure)
    if num_features == 0:
        return ink_mask

    counts = np.bincount(labeled.ravel())
    tiny_labels = np.where((counts > 0) & (counts <= 2))[0]
    tiny_labels = tiny_labels[tiny_labels != 0]
    if tiny_labels.size == 0:
        return ink_mask

    slices = ndimage.find_objects(labeled)
    cleaned = ink_mask.copy()
    for lbl in tiny_labels:
        sl = slices[lbl - 1]
        if sl is None:
            continue
        sub_mask = labeled[sl] == lbl
        if strong_sat is not None and np.any(strong_sat[sl][sub_mask]):
            continue
        min_contrast = 140.0 if counts[lbl] == 1 else 105.0
        if np.max(diff[sl][sub_mask]) < min_contrast:
            cleaned[sl][sub_mask] = False
    return cleaned


def _build_ink_and_color_masks(
    rgb: np.ndarray,
    gray_f: np.ndarray,
    local_bg: np.ndarray,
    *,
    monochrome: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Compute foreground ink mask, normalized uint8 gray, and color layer masks."""
    diff = np.maximum(0.0, local_bg - gray_f)
    norm_gray_f = np.clip(gray_f * (255.0 / np.maximum(local_bg, 1.0)), 0.0, 255.0)
    norm_gray = np.round(norm_gray_f).astype(np.uint8)

    # Estimate background noise solely from near-background pixels (< 48 gray drop).
    bg_diffs = diff[diff < 48.0]
    if bg_diffs.size > 0:
        bg_q99 = float(np.percentile(bg_diffs, 99))
    else:
        bg_q99 = 0.0

    # Adaptive dark threshold: catches anti-aliased thin lines cleanly while suppressing Gaussian noise.
    dark_thresh = max(36.0, min(85.0, bg_q99 * 1.45 + 10.0))
    weak_thresh = max(24.0, dark_thresh * 0.72)

    strong_ink = diff > dark_thresh
    strong_sat = None
    if not monochrome:
        hue, sat, delta, cmax = _compute_hsv_components(rgb.astype(np.float32))
        strong_sat = (delta > 50.0) & (sat > 0.30) & (cmax > 55.0)
        strong_ink |= strong_sat

    # Gentle hysteresis to preserve anti-aliased thin gray strokes connected to ink.
    if np.any(strong_ink):
        near_strong = ndimage.binary_dilation(
            strong_ink, structure=np.ones((3, 3), dtype=bool)
        )
        weak_dark = (diff > weak_thresh) & near_strong
        ink_mask = strong_ink | weak_dark
    else:
        ink_mask = strong_ink

    ink_mask = _remove_tiny_noise_specks(ink_mask, diff, strong_sat)

    if strong_sat is None:
        # Both chroma gates are closed. Keep independent masks for all layers.
        layers = {
            name: np.zeros_like(ink_mask) for name in ("red", "green", "cyan", "blue")
        }
        layers["gray_dark"] = ink_mask & (norm_gray_f < 140.0)
        return ink_mask, layers, norm_gray

    is_color = ink_mask & (delta > 35.0) & (sat > 0.25)
    color_layer_masks: dict[str, np.ndarray] = {
        "red": is_color & ((hue >= 335.0) | (hue < 25.0)),
        "green": is_color & (hue >= 75.0) & (hue < 155.0),
        "cyan": is_color & (hue >= 155.0) & (hue < 205.0),
        "blue": is_color & (hue >= 205.0) & (hue < 265.0),
        "gray_dark": ink_mask & (~is_color) & (norm_gray_f < 140.0),
    }
    return ink_mask, color_layer_masks, norm_gray


_RING_ANGLES = np.arange(48) * (math.tau / 48)
_RING_DIRECTIONS = np.array([np.sin(_RING_ANGLES), np.cos(_RING_ANGLES)])


def _fit_small_ring(
    comp_mask: np.ndarray, ink: np.ndarray
) -> tuple[float, float, float] | None:
    """Measure a closed, empty annulus in local pixel coordinates."""
    h, w = comp_mask.shape
    if not 0.72 <= w / h <= 1.38 or ink[h // 2, w // 2]:
        return None

    # One padded exterior and exactly one 4-connected hole, dual to 8-connected ink.
    background = np.ones((h + 2, w + 2), dtype=bool)
    background[1:-1, 1:-1] = ~comp_mask
    regions, count = ndimage.label(background)
    if count != 2 or regions[1 + h // 2, 1 + w // 2] != 2:
        return None
    hole = regions[1:-1, 1:-1] == 2
    if np.any(ink[hole]):  # A bubble containing another glyph is not an empty ring.
        return None

    hy, hx = np.nonzero(hole)
    ys, xs = np.nonzero(comp_mask)
    outer_area = len(hx) + len(xs)
    if outer_area > 0.96 * w * h:  # A square frame can also have low radial variance.
        return None
    cx, cy = float(hx.mean()), float(hy.mean())
    # Average the equivalent inner and outer radii to account for stroke width.
    radius = (math.sqrt(len(hx) / math.pi) + math.sqrt(outer_area / math.pi)) / 2
    if not 2.6 <= radius <= 12.5:
        # Quantization can bias the area estimate past an endpoint. Accept that
        # endpoint only if one stroke width exactly reproduces the padded raster.
        endpoint = 2.6 if radius < 2.6 else 12.5
        y, x = np.ogrid[-1 : h + 1, -1 : w + 1]
        residual = np.abs(np.hypot(x - cx, y - cy) - endpoint)
        if residual[~background].max() >= residual[background].min():
            return None
        radius = endpoint
    if math.hypot(cx - (w - 1) / 2, cy - (h - 1) / 2) > max(1.0, 0.2 * radius):
        return None
    distances = np.hypot(xs - cx, ys - cy)
    if distances.std() > 0.22 * distances.mean():
        return None

    # Allow half a pixel of radial quantization on either side of the centerline.
    probes = (
        _RING_DIRECTIONS[:, None, :]
        * np.array([radius - 0.5, radius, radius + 0.5])[:, None]
    )
    probes += np.array([cy, cx])[:, None, None]
    hits = ndimage.map_coordinates(comp_mask, probes, order=0, mode="grid-constant")
    if hits.any(axis=0).mean() < 0.78:
        return None
    return cx, cy, radius


def _has_baseline_neighbor(
    label: int, labeled: np.ndarray, slices: list[tuple[slice, ...]]
) -> bool:
    """Protect round glyphs with a similarly tall neighbor in their row or column."""
    y, x = slices[label - 1]
    h, w = y.stop - y.start, x.stop - x.start
    # Include the first pixel of components exactly two heights away.
    pad = 2 * h + 1
    nearby = labeled[
        max(0, y.start - pad) : y.stop + pad, max(0, x.start - pad) : x.stop + pad
    ]
    for other in np.unique(nearby):
        if other == 0 or other == label:
            continue
        oy, ox = slices[other - 1]
        oh, ow = oy.stop - oy.start, ox.stop - ox.start
        if not 0.55 * h <= oh <= 1.8 * h:
            continue
        x_overlap = min(x.stop, ox.stop) - max(x.start, ox.start)
        y_overlap = min(y.stop, oy.stop) - max(y.start, oy.start)
        if -2 * h <= x_overlap <= 0 and y_overlap >= 0.5 * min(h, oh):
            return True
        if -2 * h <= y_overlap <= 0 and x_overlap >= 0.5 * min(w, ow):
            return True
    return False


def _is_hollow_circular_ring(
    comp_mask: np.ndarray, width: int, height: int
) -> np.ndarray | None:
    """Return local hole boolean mask if component contains a closed hollow circular ring.

    Handles both standalone rings and CAD 'lollipop' axis bubbles where a grid
    dash or leader line touches the circle perimeter.
    """
    if min(width, height) < 14 or max(width, height) > 160:
        return None

    filled = ndimage.binary_fill_holes(comp_mask)
    hole_mask = filled & (~comp_mask)
    hole_area = int(hole_mask.sum())
    if hole_area < 120:
        return None

    # Require a single dominant circular central hole.
    hole_labeled, n_holes = ndimage.label(hole_mask)
    if n_holes == 0:
        return None
    hole_counts = np.bincount(hole_labeled.ravel())[1:]
    largest_hole_idx = int(np.argmax(hole_counts)) + 1
    largest_hole_area = int(hole_counts[largest_hole_idx - 1])
    if largest_hole_area < 120:
        return None
    significant_holes = int(np.sum(hole_counts >= max(12, 0.15 * largest_hole_area)))
    if significant_holes != 1:
        return None

    largest_hole = hole_labeled == largest_hole_idx
    hys, hxs = np.nonzero(largest_hole)
    hx0, hx1 = int(hxs.min()), int(hxs.max()) + 1
    hy0, hy1 = int(hys.min()), int(hys.max()) + 1
    hw, hh = hx1 - hx0, hy1 - hy0
    if min(hw, hh) < 11 or max(hw, hh) > 110:
        return None
    if max(hw, hh) / max(1, min(hw, hh)) > 1.38:
        return None

    # Interior area fill ratio of a circle inside its bbox is pi/4 ≈ 0.785.
    hole_bbox_fill = float(largest_hole_area) / float(hw * hh)
    if not (0.62 <= hole_bbox_fill <= 0.90):
        return None

    # Check radial consistency of the hole perimeter to reject squares/rectangles.
    eroded = ndimage.binary_erosion(largest_hole)
    border = largest_hole & (~eroded)
    bys, bxs = np.nonzero(border)
    if bys.size < 12:
        return None
    cy = float(np.mean(hys))
    cx = float(np.mean(hxs))
    radii = np.hypot(bxs.astype(np.float32) - cx, bys.astype(np.float32) - cy)
    mean_r = float(np.mean(radii))
    if mean_r <= 3.0:
        return None
    radial_cv = float(np.std(radii)) / mean_r
    if radial_cv > 0.16:
        return None

    return largest_hole


def _find_collinear_dash_labels(
    candidates: list[dict[str, float | int | tuple[int, int, int, int]]],
) -> set[int]:
    """Identify thin horizontal/vertical segments that belong to collinear dashed lines."""
    dash_labels: set[int] = set()

    horiz = [
        c
        for c in candidates
        if int(c["w"]) >= 6
        and float(c["thickness"]) <= 3.5
        and float(c["aspect"]) >= 2.8
    ]
    vert = [
        c
        for c in candidates
        if int(c["h"]) >= 6
        and int(c["w"]) <= 4
        and float(c["thickness"]) <= 3.0
        and float(c["aspect"]) >= 3.0
    ]

    def _mark_runs(
        items: list[dict[str, float | int | tuple[int, int, int, int]]],
        *,
        horizontal: bool,
    ) -> None:
        if len(items) < 3:
            return
        used: set[int] = set()
        for item in items:
            lbl = int(item["label"])
            if lbl in used:
                continue
            perp = float(item["cy"] if horizontal else item["cx"])
            line_group = [
                other
                for other in items
                if abs(float(other["cy"] if horizontal else other["cx"]) - perp) <= 3.5
            ]
            if len(line_group) < 3:
                continue
            line_group.sort(key=lambda o: float(o["x0"] if horizontal else o["y0"]))

            # Partition into contiguous runs with bounded gaps.
            run: list[dict[str, float | int | tuple[int, int, int, int]]] = [
                line_group[0]
            ]
            for nxt in line_group[1:]:
                prev = run[-1]
                prev_end = float(prev["x1"] if horizontal else prev["y1"])
                nxt_start = float(nxt["x0"] if horizontal else nxt["y0"])
                prev_len = float(prev["w"] if horizontal else prev["h"])
                nxt_len = float(nxt["w"] if horizontal else nxt["h"])
                gap = nxt_start - prev_end
                max_len = max(prev_len, nxt_len)
                if -2.0 <= gap <= max(32.0, 3.2 * max_len):
                    run.append(nxt)
                else:
                    if len(run) >= 3:
                        for member in run:
                            dash_labels.add(int(member["label"]))
                            used.add(int(member["label"]))
                    run = [nxt]
            if len(run) >= 3:
                for member in run:
                    dash_labels.add(int(member["label"]))
                    used.add(int(member["label"]))

    _mark_runs(horiz, horizontal=True)
    _mark_runs(vert, horizontal=False)
    return dash_labels


def _has_neighbor_glyph(
    comp: dict[str, float | int | tuple[int, int, int, int]],
    all_candidates: list[dict[str, float | int | tuple[int, int, int, int]]],
) -> bool:
    """Return True if a narrow vertical stroke sits inside a nearby horizontal text run."""
    lbl = int(comp["label"])
    x0, y0, x1, y1 = comp["bbox"]  # type: ignore[misc]
    h = int(comp["h"])
    max_dx = max(12.0, 1.2 * h)

    for other in all_candidates:
        if int(other["label"]) == lbl:
            continue
        ox0, oy0, ox1, oy1 = other["bbox"]  # type: ignore[misc]
        oh = int(other["h"])
        if oh < 5 or oh > 2.2 * max(h, 1):
            continue
        y_overlap = min(y1, oy1) - max(y0, oy0)
        if y_overlap < 0.4 * min(h, oh):
            continue
        dx = max(0, max(x0 - ox1, ox0 - x1))
        if dx <= max_dx:
            return True
    return False


def _thin_component_mask(mask: np.ndarray) -> np.ndarray:
    """Return a small, dependency-free Zhang-Suen skeleton of a component."""
    work = np.asarray(mask, dtype=bool).copy()
    if not work.any() or min(work.shape) < 2:
        return work

    # P2..P9 in the Zhang-Suen convention, clockwise from north.
    max_iterations = max(8, work.size)
    for _ in range(max_iterations):
        padded = np.pad(work, 1, mode="constant")
        neighbors = np.stack(
            (
                padded[:-2, 1:-1],
                padded[:-2, 2:],
                padded[1:-1, 2:],
                padded[2:, 2:],
                padded[2:, 1:-1],
                padded[2:, :-2],
                padded[1:-1, :-2],
                padded[:-2, :-2],
            ),
            axis=0,
        )
        neighbor_count = neighbors.sum(axis=0)
        transitions = np.zeros(work.shape, dtype=np.int8)
        for index in range(8):
            transitions += (
                (~neighbors[index]) & neighbors[(index + 1) % 8]
            ).astype(np.int8)
        base = work & (neighbor_count >= 2) & (neighbor_count <= 6) & (transitions == 1)

        remove_first = base & (~neighbors[0] | ~neighbors[2] | ~neighbors[4])
        remove_first &= ~neighbors[2] | ~neighbors[4] | ~neighbors[6]
        if remove_first.any():
            work[remove_first] = False

        padded = np.pad(work, 1, mode="constant")
        neighbors = np.stack(
            (
                padded[:-2, 1:-1],
                padded[:-2, 2:],
                padded[1:-1, 2:],
                padded[2:, 2:],
                padded[2:, 1:-1],
                padded[2:, :-2],
                padded[1:-1, :-2],
                padded[:-2, :-2],
            ),
            axis=0,
        )
        neighbor_count = neighbors.sum(axis=0)
        transitions = np.zeros(work.shape, dtype=np.int8)
        for index in range(8):
            transitions += (
                (~neighbors[index]) & neighbors[(index + 1) % 8]
            ).astype(np.int8)
        base = work & (neighbor_count >= 2) & (neighbor_count <= 6) & (transitions == 1)
        remove_second = base & (~neighbors[0] | ~neighbors[2] | ~neighbors[6])
        remove_second &= ~neighbors[0] | ~neighbors[4] | ~neighbors[6]
        if not remove_second.any():
            break
        work[remove_second] = False
    return work


def _order_component_points(points: np.ndarray) -> np.ndarray:
    """Order skeleton points along their 8-connected path when possible."""
    if len(points) <= 2:
        return points
    point_set = {tuple(point) for point in points.tolist()}
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for point in point_set:
        px, py = point
        adjacent = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                candidate = (px + dx, py + dy)
                if candidate in point_set:
                    adjacent.append(candidate)
        neighbors[point] = adjacent

    endpoints = [point for point in point_set if len(neighbors[point]) <= 1]
    if endpoints:
        start = min(endpoints, key=lambda point: (point[1], point[0]))
    else:
        start = min(point_set, key=lambda point: (point[1], point[0]))

    ordered = [start]
    visited = {start}
    previous: tuple[int, int] | None = None
    current = start
    while True:
        choices = [point for point in neighbors[current] if point not in visited]
        if not choices:
            break
        if previous is None or len(choices) == 1:
            nxt = choices[0]
        else:
            incoming = np.asarray(current, dtype=np.float64) - np.asarray(previous, dtype=np.float64)
            incoming_norm = float(np.linalg.norm(incoming)) or 1.0
            incoming /= incoming_norm
            nxt = max(
                choices,
                key=lambda point: float(
                    np.dot(
                        (np.asarray(point, dtype=np.float64) - np.asarray(current, dtype=np.float64)),
                        incoming,
                    )
                ),
            )
        ordered.append(nxt)
        visited.add(nxt)
        previous, current = current, nxt

    if len(ordered) < max(5, int(0.7 * len(point_set))):
        # A branch or a quantization gap should not make a valid arc fail only
        # because traversal stopped early.  PCA gives a deterministic fallback.
        values = np.asarray(sorted(point_set), dtype=np.float64)
        centered = values - values.mean(axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        order = np.argsort(centered @ vectors[0])
        return values[order].astype(np.int32)
    return np.asarray(ordered, dtype=np.int32)


def _fit_curve_component(
    component_mask: np.ndarray,
) -> tuple[bool, float, float, float, float, float]:
    """Check the frozen local circular-arc conditions for one component.

    The returned values are ``(accepted, radius, radial_rms, improvement,
    signed_consistency, angle_span_deg)``.  Skeleton points are preferred,
    with all slender foreground pixels as the quantization fallback.
    """
    ys, xs = np.nonzero(component_mask)
    if len(xs) < 5:
        return False, 0.0, math.inf, -math.inf, 0.0, 0.0

    skeleton = skeletonize_zhang_suen(component_mask, max_iters=60)
    chains = _trace_chains(skeleton)
    skeleton_points = int(skeleton.sum())
    if not chains:
        sy, sx = np.nonzero(_thin_component_mask(component_mask))
        if len(sx) >= 5:
            chains = [(np.column_stack((sx, sy)).astype(np.float64), False)]
        else:
            chains = [(np.column_stack((xs, ys)).astype(np.float64), False)]

    major = float(max(component_mask.shape))
    upper_radius = min(512.0, max(24.0, 8.0 * major))
    best = (False, 0.0, math.inf, -math.inf, 0.0, 0.0)
    for points, _closed in chains:
        if len(points) < 5:
            continue
        chain_support = len(points) / float(max(1, skeleton_points))
        fit = _fit_circle_geometric(points)
        if fit is None:
            continue
        center_x, center_y, radius, radial_rms = fit
        line_rms = _line_fit_rms(points)
        improvement = line_rms - radial_rms
        path_angles = np.unwrap(
            np.arctan2(points[:, 1] - center_y, points[:, 0] - center_x)
        )
        angle_steps = np.diff(path_angles)
        significant_steps = angle_steps[np.abs(angle_steps) >= 0.01]
        if significant_steps.size:
            positive = int(np.count_nonzero(significant_steps > 0.0))
            negative = int(np.count_nonzero(significant_steps < 0.0))
            signed_consistency = max(positive, negative) / float(significant_steps.size)
        else:
            signed_consistency = 0.0
        angle_span = _angular_coverage_deg(points, center_x, center_y)
        accepted = (
            len(points) >= 5
            and radius >= 1.25
            and radius <= upper_radius
            and chain_support >= 0.70
            and radial_rms <= 0.65
            and signed_consistency >= 0.90
            and improvement >= 0.25
            and angle_span >= 25.0
        )
        metrics = (
            accepted,
            float(radius),
            float(radial_rms),
            float(improvement),
            float(signed_consistency),
            float(angle_span),
        )
        if accepted:
            return metrics
        if metrics[2] < best[2] or (
            math.isclose(metrics[2], best[2]) and metrics[3] > best[3]
        ):
            best = metrics
    return best


def _graphic_neighbor_for_component(
    label: int,
    labeled: np.ndarray,
    bbox: tuple[int, int, int, int],
    graphic_mask: np.ndarray,
) -> bool:
    """Check for an intersecting or directly adjacent graphic stroke."""
    x0, y0, x1, y1 = bbox
    padding = 1
    ey0, ey1 = max(0, y0 - padding), min(labeled.shape[0], y1 + padding)
    ex0, ex1 = max(0, x0 - padding), min(labeled.shape[1], x1 + padding)
    local_labels = labeled[ey0:ey1, ex0:ex1]
    own = local_labels == label
    adjacent = ndimage.binary_dilation(own, iterations=padding)
    return bool(np.any(graphic_mask[ey0:ey1, ex0:ex1] & adjacent))


def _curve_text_excluded(
    label: int,
    labeled: np.ndarray,
    slices: list[tuple[slice, ...]],
    records: list[dict[str, int | tuple[int, int, int, int]]],
    component_mask: np.ndarray,
    graphic_mask: np.ndarray,
    typical_height: float,
    typical_area: float,
) -> bool:
    """Return whether a small curved component is convincingly OCR text.

    Curve rescue is deliberately conservative only at the scale of one glyph.
    Larger components are drawing geometry even when several of them happen to
    be arranged on the same baseline.  Keeping this size gate first prevents
    the neighbouring-component heuristics from rejecting fixtures such as
    rows of sinks or urinals.
    """
    record = next(item for item in records if int(item["label"]) == label)
    width = int(record["w"])
    height = int(record["h"])
    area = int(record["area"])
    max_dimension = max(width, height)
    single_dimension_limit = max(20.0, 1.85 * typical_height)
    single_area_limit = max(70.0, 3.2 * typical_area)

    # A component outside the single-glyph envelope is drawing geometry.  This
    # also gives the explicit large-fixture rule precedence over text rows.
    if max_dimension > single_dimension_limit or area > single_area_limit:
        return False

    x0, y0, x1, y1 = record["bbox"]  # type: ignore[misc]
    if _graphic_neighbor_for_component(
        label, labeled, (x0, y0, x1, y1), graphic_mask
    ):
        return False

    # (a) A compact horizontal run of at least three single-glyph-sized,
    # similarly tall components is a text row.  Count only neighbours that are
    # close to this candidate, rather than allowing an unrelated distant row to
    # affect the decision.
    row_neighbors = 0
    for other in records:
        other_label = int(other["label"])
        if other_label == label:
            continue
        ox0, oy0, ox1, oy1 = other["bbox"]  # type: ignore[misc]
        ow = int(other["w"])
        oh = int(other["h"])
        oa = int(other["area"])
        if max(ow, oh) > single_dimension_limit or oa > single_area_limit:
            continue
        if not 0.65 * height <= oh <= 1.5 * height:
            continue
        horizontal_gap = max(0, max(x0 - ox1, ox0 - x1))
        y_overlap = min(y1, oy1) - max(y0, oy0)
        if (
            y_overlap >= 0.4 * min(height, oh)
            and horizontal_gap <= 1.5 * typical_height
        ):
            row_neighbors += 1
    if row_neighbors >= 2:
        return True

    # (b) An isolated small closed loop is the remaining common curved glyph
    # shape (O/0/6/8/9).  Graphic adjacency was checked above, so a loop
    # attached to a wall, door arc, or fixture is rescued instead.
    filled = ndimage.binary_fill_holes(component_mask)
    hole = filled & (~component_mask)
    return int(hole.sum()) >= 2


def _has_obvious_curve_segment(
    fit: tuple[bool, float, float, float, float, float],
) -> bool:
    """Recognize a strong circular sub-arc when a mixed fixture fails strict fit.

    Connected raster fixtures often contain straight edges and a rounded
    corner in one component.  The strict fitter intentionally rejects that
    mixed component, while its best chain still provides a useful curvature
    signal.  This relaxed predicate is used only for components already above
    the single-glyph size gate.
    """
    accepted, radius, radial_rms, improvement, signed_consistency, angle_span = fit
    if accepted:
        return True
    return bool(
        radius >= 1.25
        and signed_consistency >= 0.90
        and angle_span >= 18.0
        and radial_rms <= max(0.75, 0.30 * radius)
        and (improvement >= 0.0 or angle_span >= 90.0)
    )


def _build_curve_rescue_mask(
    ink_mask: np.ndarray,
    text_mask: np.ndarray,
    text_labels: set[int],
    labeled: np.ndarray,
    slices: list[tuple[slice, ...]],
    graphic_mask: np.ndarray,
) -> np.ndarray:
    """Recover curved components while leaving OCR's original text mask intact."""
    curve_rescue_mask = np.zeros_like(ink_mask, dtype=bool)
    records: list[dict[str, int | tuple[int, int, int, int]]] = []
    for label in sorted(text_labels):
        sl = slices[label - 1]
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        component = labeled[sl] == label
        records.append(
            {
                "label": label,
                "bbox": (x0, y0, x1, y1),
                "w": x1 - x0,
                "h": y1 - y0,
                "area": int(component.sum()),
            }
        )
    if not records:
        return curve_rescue_mask

    typical_height = float(np.median([int(record["h"]) for record in records]))
    typical_area = float(np.median([int(record["area"]) for record in records]))
    curve_labels: set[int] = set()
    for record in records:
        label = int(record["label"])
        sl = slices[label - 1]
        if sl is None:
            continue
        component = labeled[sl] == label
        fit = _fit_curve_component(component)
        width = int(record["w"])
        height = int(record["h"])
        area = int(record["area"])
        large_component = (
            max(width, height) >= max(22.0, 2.0 * typical_height)
            or area >= max(75.0, 3.5 * typical_area)
        )
        if _has_obvious_curve_segment(fit) and (fit[0] or large_component):
            curve_labels.add(label)

    for record in records:
        label = int(record["label"])
        if label not in curve_labels:
            continue
        sl = slices[label - 1]
        if sl is None:
            continue
        component = labeled[sl] == label
        if _curve_text_excluded(
            label,
            labeled,
            slices,
            records,
            component,
            graphic_mask,
            typical_height,
            typical_area,
        ):
            continue
        curve_rescue_mask[sl] |= component
    return curve_rescue_mask


def _separate_graphic_and_text(
    ink_mask: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, list[ConnectedGlyph], list[tuple[float, float, float]]
]:
    """Partition ink into graphics and text, retaining isolated ring geometry."""
    height, width = ink_mask.shape
    structure = np.ones((3, 3), dtype=np.int8)
    labeled, num_features = ndimage.label(ink_mask, structure=structure)
    if num_features == 0:
        empty = np.zeros_like(ink_mask, dtype=bool)
        return empty, empty.copy(), [], []

    slices = ndimage.find_objects(labeled)
    counts = np.bincount(labeled.ravel())

    # Pass 1: measure small rings and find bubbles before assigning any text.
    small_candidates: dict[int, tuple[float, float, float]] = {}
    ring_labels: set[int] = set()
    rings: list[tuple[int, int, int, int, int, np.ndarray]] = []
    for lbl in range(1, num_features + 1):
        sl = slices[lbl - 1]
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        small = 5 <= min(bw, bh) and max(bw, bh) <= 32
        if not small and (min(bw, bh) < 14 or max(bw, bh) > 120):
            continue
        comp_mask = labeled[sl] == lbl
        fit = _fit_small_ring(comp_mask, ink_mask[sl]) if small else None
        if fit is not None:
            if not _has_baseline_neighbor(lbl, labeled, slices):
                cx, cy, radius = fit
                small_candidates[lbl] = (x0 + cx, y0 + cy, radius)
            # A zero must not fall through to the overlapping axis-bubble detector.
            continue
        hole_mask = _is_hollow_circular_ring(comp_mask, bw, bh)
        if hole_mask is None:
            continue
        if (
            small
            and not np.any(ink_mask[sl][hole_mask])
            and _has_baseline_neighbor(lbl, labeled, slices)
        ):
            continue
        ring_labels.add(lbl)
        rings.append((lbl, x0, y0, x1, y1, hole_mask))

    # Pass 2: rescue glyphs strictly inside hollow rings and collect general glyph candidates.
    small_rings: list[tuple[float, float, float]] = []
    forced_text_labels: set[int] = set()
    candidates: list[dict[str, float | int | tuple[int, int, int, int]]] = []

    for lbl in range(1, num_features + 1):
        if lbl in ring_labels:
            continue
        sl = slices[lbl - 1]
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        area = int(counts[lbl])
        if area < 4 or area >= 1600 or bh < 3:
            continue

        comp_mask = labeled[sl] == lbl

        # Check whether strictly inside any hollow ring's interior hole.
        inside_ring = False
        for r_lbl, rx0, ry0, rx1, ry1, hole_mask in rings:
            if r_lbl == lbl:
                continue
            if x0 >= rx0 and y0 >= ry0 and x1 <= rx1 and y1 <= ry1:
                sub_hole = hole_mask[(y0 - ry0) : (y1 - ry0), (x0 - rx0) : (x1 - rx0)]
                if np.count_nonzero(comp_mask & sub_hole) >= math.ceil(0.95 * area):
                    inside_ring = True
                    break

        if inside_ring and bw <= 58 and bh <= 58:
            forced_text_labels.add(lbl)
            continue

        if lbl in small_candidates:
            small_rings.append(small_candidates[lbl])
            continue

        if x0 == 0 or y0 == 0 or x1 == width or y1 == height:
            continue
        if not (2 <= bw <= 58 and 3 <= bh <= 58):
            continue

        major = max(bw, bh)
        minor = max(1, min(bw, bh))
        aspect = float(major) / float(minor)
        thickness = float(area) / float(major)

        # A pair of crossing grid dashes may be a single isolated component.
        # Preserve genuine plus signs alongside other glyphs.
        if (
            min(bw, bh) >= 10
            and area == bw + bh - 1
            and comp_mask.all(axis=0).any()
            and comp_mask.all(axis=1).any()
        ):
            row = y0 + int(comp_mask.all(axis=1).argmax())
            col = x0 + int(comp_mask.all(axis=0).argmax())
            if (
                ink_mask[row, max(0, x0 - bw) : x0].any()
                and ink_mask[row, x1 : x1 + bw].any()
                and ink_mask[max(0, y0 - bh) : y0, col].any()
                and ink_mask[y1 : y1 + bh, col].any()
            ):
                continue

        # Hard elongated graphic line filter.
        if aspect > 9.5 and major > 22:
            continue

        ys, xs = np.nonzero(comp_mask)
        candidates.append(
            {
                "label": lbl,
                "bbox": (x0, y0, x1, y1),
                "w": bw,
                "h": bh,
                "area": area,
                "aspect": aspect,
                "thickness": thickness,
                "cx": float(x0) + float(np.mean(xs)),
                "cy": float(y0) + float(np.mean(ys)),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            }
        )

    dash_labels = _find_collinear_dash_labels(candidates)

    text_labels: set[int] = set(forced_text_labels)
    non_dash_candidates = [c for c in candidates if int(c["label"]) not in dash_labels]
    for comp in non_dash_candidates:
        lbl = int(comp["label"])
        aspect = float(comp["aspect"])
        thickness = float(comp["thickness"])
        bw = int(comp["w"])
        bh = int(comp["h"])

        # Protect thin straight ticks unless it's a vertical '1'/'I'/'|' inside a clear text run.
        if aspect > 8.0 and thickness <= 2.5:
            is_text_bar = (
                bh >= 6
                and bw <= 8
                and aspect <= 9.5
                and _has_neighbor_glyph(comp, non_dash_candidates)
            )
            if not is_text_bar:
                continue

        text_labels.add(lbl)

    text_mask = np.zeros_like(ink_mask, dtype=bool)
    glyph_components: list[ConnectedGlyph] = []

    for lbl in text_labels:
        sl = slices[lbl - 1]
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        comp_mask = (labeled[sl] == lbl).copy()
        text_mask[sl] |= comp_mask
        ys, xs = np.nonzero(comp_mask)
        glyph_components.append(
            ConnectedGlyph(
                bbox=(int(x0), int(y0), int(x1), int(y1)),
                mask=comp_mask,
                centroid=(
                    float(x0) + float(np.mean(xs)),
                    float(y0) + float(np.mean(ys)),
                ),
                area=int(comp_mask.sum()),
            )
        )

    glyph_components.sort(key=lambda g: (g.bbox[1], g.bbox[0]))
    graphic_mask = ink_mask & (~text_mask)
    curve_rescue_mask = _build_curve_rescue_mask(
        ink_mask,
        text_mask,
        text_labels,
        labeled,
        slices,
        graphic_mask,
    )
    graphic_mask |= curve_rescue_mask
    return graphic_mask, text_mask, glyph_components, sorted(small_rings)


def preprocess_drawing(
    image_path_or_array: str | Path | np.ndarray,
) -> PreprocessArtifacts:
    """Preprocess an engineering drawing image into normalized layers and glyph components."""
    rgb_raw = _load_rgb_array(image_path_or_array)
    height, width = rgb_raw.shape[:2]

    gray_raw = (
        0.299 * rgb_raw[:, :, 0].astype(np.float32)
        + 0.587 * rgb_raw[:, :, 1].astype(np.float32)
        + 0.114 * rgb_raw[:, :, 2].astype(np.float32)
    )
    rgb, gray_f = _white_balance_rgb(rgb_raw, gray_raw)
    local_bg = _estimate_local_background(gray_f)
    ink_mask, color_layer_masks, norm_gray = _build_ink_and_color_masks(
        rgb, gray_f, local_bg, monochrome=_is_large_monochrome(rgb_raw, rgb)
    )
    graphic_mask, text_mask, glyph_components, small_rings = _separate_graphic_and_text(
        ink_mask
    )

    return PreprocessArtifacts(
        width=int(width),
        height=int(height),
        rgb=rgb,
        gray=norm_gray,
        ink_mask=ink_mask,
        graphic_mask=graphic_mask,
        text_mask=text_mask,
        glyph_components=glyph_components,
        color_layer_masks=color_layer_masks,
        small_rings=small_rings,
    )


__all__ = [
    "preprocess_drawing",
]
