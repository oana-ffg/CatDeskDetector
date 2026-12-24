"""Unit tests for spatial geometry, desk overlap scoring, motion mask, and privacy masking."""

from __future__ import annotations

import numpy as np

from cat_desk_detector.config import RectNorm, default_desk_polygon, default_privacy_masks
from cat_desk_detector.geometry import (
    apply_privacy_masks,
    build_motion_mask,
    build_polygon_mask,
    compute_desk_motion_score,
    crop_frame,
    map_crop_box_to_full_norm,
    score_box_desk_overlap,
)


def test_cat_on_desk_center_is_in_desk() -> None:
    poly = default_desk_polygon()
    mask = build_polygon_mask(poly)
    res = score_box_desk_overlap((0.52, 0.48, 0.72, 0.68), poly, min_overlap=0.15, poly_mask=mask)
    assert res.in_desk is True
    assert res.bottom_center_inside is True
    assert res.bottom_band_overlap > 0.5


def test_cat_at_floor_bowls_is_excluded() -> None:
    poly = default_desk_polygon()
    mask = build_polygon_mask(poly)
    res = score_box_desk_overlap((0.58, 0.80, 0.78, 0.98), poly, min_overlap=0.15, poly_mask=mask)
    assert res.in_desk is False
    assert res.bottom_center_inside is False
    assert res.bottom_band_overlap == 0.0


def test_tall_floor_cat_truncated_at_crop_bottom_is_excluded() -> None:
    """Regression #12: tall floor cat touching crop bottom edge must not count as on desk."""
    poly = default_desk_polygon()
    mask = build_polygon_mask(poly)
    # Cat spanning y=0.54..0.84 when crop ended at 0.84
    res = score_box_desk_overlap(
        (0.55, 0.54, 0.70, 0.84),
        poly,
        min_overlap=0.15,
        poly_mask=mask,
        crop_bottom_y=0.84,
    )
    assert res.in_desk is False


def test_cat_in_background_kitchen_is_excluded() -> None:
    poly = default_desk_polygon()
    mask = build_polygon_mask(poly)
    res = score_box_desk_overlap((0.78, 0.15, 0.94, 0.42), poly, min_overlap=0.15, poly_mask=mask)
    assert res.in_desk is False


def test_partial_cat_peeking_onto_desk_edge_counts() -> None:
    poly = default_desk_polygon()
    mask = build_polygon_mask(poly)
    res = score_box_desk_overlap((0.12, 0.42, 0.25, 0.60), poly, min_overlap=0.15, poly_mask=mask)
    assert res.in_desk is True
    assert res.bottom_band_overlap >= 0.15


def test_crop_coordinate_roundtrip() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    crop_cfg = RectNorm(name="desk", x1=0.1, y1=0.25, x2=0.9, y2=0.75)
    cropped, crop_px = crop_frame(frame, crop_cfg)
    assert cropped.shape[:2] == (540, 1536)
    mapped = map_crop_box_to_full_norm((0.0, 0.0, 768.0, 270.0), crop_px, 1920, 1080)
    assert abs(mapped[0] - 0.1) < 0.002
    assert abs(mapped[1] - 0.25) < 0.002
    assert abs(mapped[2] - 0.5) < 0.002
    assert abs(mapped[3] - 0.5) < 0.002


def test_privacy_masks_black_out_monitors() -> None:
    frame = np.full((100, 200, 3), 240, dtype=np.uint8)
    masked = apply_privacy_masks(frame, [RectNorm(name="mon", x1=0.25, y1=0.2, x2=0.75, y2=0.6)])
    assert masked[50, 100].tolist() == [12, 12, 16]
    assert masked[90, 10].tolist() == [240, 240, 240]


def test_motion_mask_excludes_monitor_screen_activity() -> None:
    """Regression #20: changing pixels inside masked monitor overlap must yield 0 desk motion."""
    poly = default_desk_polygon()
    masks = default_privacy_masks()
    motion_mask = build_motion_mask(poly, masks, grid_w=320, grid_h=180)

    prev = np.zeros((180, 320), dtype=np.uint8)
    curr = np.zeros((180, 320), dtype=np.uint8)
    # Flash the entire right_monitor region (which overlaps top edge of desk polygon)
    rm = [m for m in masks if m.name == "right_monitor"][0]
    curr[int(rm.y1 * 180) : int(rm.y2 * 180), int(rm.x1 * 320) : int(rm.x2 * 320)] = 255

    score = compute_desk_motion_score(prev, curr, motion_mask)
    assert score == 0.0
