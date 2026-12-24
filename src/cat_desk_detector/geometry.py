"""Spatial geometry helpers: polygon ROI overlap, crop mapping, and privacy masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .config import PointNorm, RectNorm


@dataclass(frozen=True)
class OverlapResult:
    """How much a detection overlaps the desk polygon."""

    in_desk: bool
    bottom_center_inside: bool
    bottom_band_overlap: float
    full_box_overlap: float
    mask_overlap: float | None = None


def norm_points_to_px(points: Sequence[PointNorm], width: int, height: int) -> np.ndarray:
    """Convert normalized (x, y) points to an int32 OpenCV polygon array."""
    pts = [
        (
            int(round(max(0.0, min(1.0, x)) * width)),
            int(round(max(0.0, min(1.0, y)) * height)),
        )
        for x, y in points
    ]
    return np.array(pts, dtype=np.int32)


def rect_norm_to_px(rect: RectNorm, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert normalized rectangle to clamped pixel coordinates (x1, y1, x2, y2)."""
    x1 = max(0, min(width - 1, int(round(rect.x1 * width))))
    y1 = max(0, min(height - 1, int(round(rect.y1 * height))))
    x2 = max(x1 + 1, min(width, int(round(rect.x2 * width))))
    y2 = max(y1 + 1, min(height, int(round(rect.y2 * height))))
    return x1, y1, x2, y2


def crop_frame(frame: np.ndarray, crop: RectNorm) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return a view of the cropped frame and its (x1, y1, x2, y2) pixel box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = rect_norm_to_px(crop, w, h)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def map_crop_box_to_full_norm(
    box_px: tuple[float, float, float, float],
    crop_px: tuple[int, int, int, int],
    full_width: int,
    full_height: int,
) -> tuple[float, float, float, float]:
    """Map a bounding box detected inside a cropped region back to full-frame normalized coords."""
    cx1, cy1, _, _ = crop_px
    bx1, by1, bx2, by2 = box_px
    return (
        max(0.0, min(1.0, (bx1 + cx1) / full_width)),
        max(0.0, min(1.0, (by1 + cy1) / full_height)),
        max(0.0, min(1.0, (bx2 + cx1) / full_width)),
        max(0.0, min(1.0, (by2 + cy1) / full_height)),
    )


def build_polygon_mask(
    polygon: Sequence[PointNorm],
    grid_w: int = 320,
    grid_h: int = 180,
) -> np.ndarray:
    """Rasterize a normalized polygon onto a lightweight binary mask for fast overlap checks."""
    mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
    pts = norm_points_to_px(polygon, grid_w, grid_h)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def build_motion_mask(
    polygon: Sequence[PointNorm],
    privacy_masks: Sequence[RectNorm],
    grid_w: int = 320,
    grid_h: int = 180,
) -> np.ndarray:
    """Desk ROI mask with monitor screen regions subtracted so screen activity does not trigger motion."""
    mask = build_polygon_mask(polygon, grid_w=grid_w, grid_h=grid_h)
    for rect in privacy_masks:
        x1, y1, x2, y2 = rect_norm_to_px(rect, grid_w, grid_h)
        mask[y1:y2, x1:x2] = 0
    return mask


def score_box_desk_overlap(
    bbox_norm: tuple[float, float, float, float],
    polygon: Sequence[PointNorm],
    min_overlap: float = 0.15,
    poly_mask: np.ndarray | None = None,
    seg_mask_full: np.ndarray | None = None,
    crop_bottom_y: float | None = None,
) -> OverlapResult:
    """Determine whether a detected cat is on the desk surface.

    Combines:
    1. Whether the bottom-center (paw/contact point) sits inside the desk polygon.
    2. Fraction of the detection's lower 35% band overlapping the desk polygon
       (critical for partial cats peeking around chair occlusion or jumping onto an edge).
    3. Optional pixel segmentation mask overlap if a `-seg` model produced one.
    4. Guard against crop-truncated floor cats: if a box touches `crop_bottom_y`
       while `crop_bottom_y` is below the desk polygon, its true paws extend further
       down off-crop, so bottom-band overlap is NOT assumed to be paw contact.
    """
    x1, y1, x2, y2 = bbox_norm
    if x2 <= x1 or y2 <= y1:
        return OverlapResult(False, False, 0.0, 0.0, None)

    mask = poly_mask if poly_mask is not None else build_polygon_mask(polygon)
    gh, gw = mask.shape

    # Check if box was truncated at the bottom edge of a crop below the desk polygon
    desk_ys = np.where(mask > 0)[0]
    desk_max_y_norm = float(desk_ys.max() / gh) if desk_ys.size > 0 else 1.0
    bottom_truncated_below_desk = (
        crop_bottom_y is not None
        and crop_bottom_y > desk_max_y_norm + 0.02
        and y2 >= crop_bottom_y - 0.015
    )

    # 1. Bottom-center point (slightly lifted 4% up from bottom edge to tolerate bbox slack)
    bc_x = max(0, min(gw - 1, int(round(((x1 + x2) * 0.5) * gw))))
    bc_y = max(0, min(gh - 1, int(round((y2 - 0.04 * (y2 - y1)) * gh))))
    bottom_center_inside = False if bottom_truncated_below_desk else bool(mask[bc_y, bc_x] > 0)

    # 2. Full box & bottom-35% band overlap against rasterized polygon mask
    px1 = max(0, min(gw - 1, int(np.floor(x1 * gw))))
    px2 = max(px1 + 1, min(gw, int(np.ceil(x2 * gw))))
    py1 = max(0, min(gh - 1, int(np.floor(y1 * gh))))
    py2 = max(py1 + 1, min(gh, int(np.ceil(y2 * gh))))

    full_slice = mask[py1:py2, px1:px2]
    full_area = max(1, full_slice.size)
    full_box_overlap = float(np.count_nonzero(full_slice) / full_area)

    band_y1 = max(py1, min(py2 - 1, int(np.floor((y1 + 0.65 * (y2 - y1)) * gh))))
    band_slice = mask[band_y1:py2, px1:px2]
    band_area = max(1, band_slice.size)
    bottom_band_overlap = float(np.count_nonzero(band_slice) / band_area)

    # 3. Optional instance segmentation mask overlap
    mask_overlap: float | None = None
    if seg_mask_full is not None:
        resized_seg = cv2.resize(
            seg_mask_full.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST
        )
        seg_pixels = int(np.count_nonzero(resized_seg))
        if seg_pixels > 0:
            inter = int(np.count_nonzero((resized_seg > 0) & (mask > 0)))
            mask_overlap = float(inter / seg_pixels)

    if bottom_truncated_below_desk:
        in_desk = False
    elif mask_overlap is not None:
        in_desk = mask_overlap >= min_overlap or (
            bottom_center_inside and mask_overlap >= min_overlap * 0.5
        )
    else:
        in_desk = bottom_center_inside or bottom_band_overlap >= min_overlap

    return OverlapResult(
        in_desk=in_desk,
        bottom_center_inside=bottom_center_inside,
        bottom_band_overlap=round(bottom_band_overlap, 4),
        full_box_overlap=round(full_box_overlap, 4),
        mask_overlap=round(mask_overlap, 4) if mask_overlap is not None else None,
    )


def apply_privacy_masks(frame: np.ndarray, masks: Sequence[RectNorm]) -> np.ndarray:
    """Return a copy of the frame with configured monitor/screen regions solid-blacked out."""
    out = frame.copy()
    h, w = out.shape[:2]
    for rect in masks:
        x1, y1, x2, y2 = rect_norm_to_px(rect, w, h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (12, 12, 16), thickness=-1)
        cv2.putText(
            out,
            f"MASKED: {rect.name}",
            (x1 + 8, min(y2 - 8, y1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (95, 95, 110),
            1,
            cv2.LINE_AA,
        )
    return out


def is_aspect_mismatch(frame: np.ndarray, expected_width: int, expected_height: int, tol: float = 0.08) -> bool:
    """Return True if a frame's actual aspect ratio diverges from configured camera geometry."""
    if frame is None or frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return True
    actual = frame.shape[1] / float(frame.shape[0])
    expected = expected_width / float(expected_height)
    return abs(actual - expected) > tol


def compute_desk_motion_score(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    motion_mask_small: np.ndarray,
) -> float:
    """Compute normalized motion fraction [0, 1] inside the unmasked desk ROI."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 1.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    changed = (diff > 18) & (motion_mask_small > 0)
    desk_pixels = int(np.count_nonzero(motion_mask_small))
    if desk_pixels == 0:
        return 0.0
    return float(np.count_nonzero(changed) / desk_pixels)
