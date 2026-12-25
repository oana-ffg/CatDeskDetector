//! Desk masks, detection overlap scoring and motion scoring.
//!
//! All coordinates are normalized to the full camera frame (`0.0..=1.0`, origin at
//! the top left). Masks are row-major with one byte per pixel, `0` or `255`.

use crate::config::{DetectorConfig, PointNorm, RectNorm};
use serde::{Deserialize, Serialize};

/// Largest accepted difference between the actual and configured aspect ratio.
const ASPECT_TOLERANCE: f64 = 0.05;
/// The part of a bounding box, measured from its bottom, that stands for the paws.
const BOTTOM_BAND_FRACTION: f64 = 0.35;
/// How close to the crop edge a box must end to count as cut off by it.
const CROP_EDGE_TOLERANCE: f64 = 0.015;
/// Only boxes reaching at least this far above the crop edge can be a standing cat.
const TALL_BOX_MIN_HEIGHT: f64 = 0.15;
/// A crop edge this far below a zone leaves no room for paws inside the zone.
const CROP_BELOW_ZONE_MARGIN: f64 = 0.02;
const TRUNCATED_OVERLAP_FACTOR: f64 = 1.5;
/// Gray level change that counts as motion, above typical webcam noise.
const MOTION_PIXEL_THRESHOLD: u8 = 18;

/// The configured zones rasterized once per configuration change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeskMasks {
    pub width: u32,
    pub height: u32,
    pub desk_mask: Vec<u8>,
    /// `desk_mask` without the privacy rectangles, so that a changing monitor
    /// picture never counts as motion on the desk.
    pub motion_mask: Vec<u8>,
    /// Name and mask of each configured extra zone.
    pub extra_masks: Vec<(String, Vec<u8>)>,
}

impl DeskMasks {
    pub fn from_config(cfg: &DetectorConfig, width: u32, height: u32) -> Self {
        let desk_mask = rasterize_polygon(&cfg.desk_polygon, width, height);
        let mut motion_mask = desk_mask.clone();
        for rect in &cfg.privacy_masks {
            clear_rect(&mut motion_mask, width, height, rect);
        }
        let extra_masks = cfg
            .extra_zones
            .iter()
            .map(|zone| {
                let mask = rasterize_polygon(&zone.points, width, height);
                (zone.name.clone(), mask)
            })
            .collect();
        Self {
            width,
            height,
            desk_mask,
            motion_mask,
            extra_masks,
        }
    }

    fn grid(&self) -> Grid {
        Grid {
            width: self.width as usize,
            height: self.height as usize,
        }
    }
}

/// Even-odd scanline fill. A pixel is inside when its center is.
fn rasterize_polygon(points: &[PointNorm], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut mask = vec![0; w * h];
    if w == 0 {
        return mask;
    }
    let mut crossings = Vec::new();
    for (row, pixels) in mask.chunks_exact_mut(w).enumerate() {
        let y = (row as f64 + 0.5) / h as f64;
        crossings.clear();
        for (index, &[x1, y1]) in points.iter().enumerate() {
            let [x2, y2] = points[(index + 1) % points.len()];
            if (y1 <= y) != (y2 <= y) {
                crossings.push(x1 + (y - y1) / (y2 - y1) * (x2 - x1));
            }
        }
        crossings.sort_by(f64::total_cmp);
        for &[enter, leave] in crossings.as_chunks::<2>().0 {
            let first_center_from = |x: f64| ((x * w as f64 - 0.5).ceil().max(0.0) as usize).min(w);
            let (start, end) = (first_center_from(enter), first_center_from(leave));
            pixels[start..end].fill(255);
        }
    }
    mask
}

/// Clears every pixel the rectangle touches.
fn clear_rect(mask: &mut [u8], width: u32, height: u32, rect: &RectNorm) {
    let grid = Grid {
        width: width as usize,
        height: height as usize,
    };
    let span = grid.span([rect.x1, rect.y1, rect.x2, rect.y2]);
    for row in span.y1..span.y2 {
        let start = row * grid.width;
        mask[start + span.x1..start + span.x2].fill(0);
    }
}

/// Whether a frame no longer matches the geometry its masks were drawn for.
pub fn is_aspect_mismatch(frame_w: u32, frame_h: u32, expected_w: u32, expected_h: u32) -> bool {
    if frame_w == 0 || frame_h == 0 || expected_w == 0 || expected_h == 0 {
        return true;
    }
    let actual = f64::from(frame_w) / f64::from(frame_h);
    let expected = f64::from(expected_w) / f64::from(expected_h);
    (actual - expected).abs() > ASPECT_TOLERANCE
}

/// An instance segmentation mask **cropped to its bounding box**.
///
/// `data` is row-major, `width * height` bytes, non-zero where the animal is. The
/// grid is stretched over exactly the detection's `xyxy_norm`: column 0 starts at
/// `x1` and the last column ends at `x2`, and likewise for rows, whatever the
/// resolution. It does **not** cover the full frame or the inference crop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegMask {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawDetection {
    /// `[x1, y1, x2, y2]` in the full frame, not in the inference crop.
    pub xyxy_norm: [f64; 4],
    pub confidence: f64,
    pub label: String,
    pub mask_norm: Option<SegMask>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedDetection {
    pub xyxy_norm: [f64; 4],
    pub confidence: f64,
    pub label: String,
    pub on_desk: bool,
    /// Fraction of the measured area that lies on the desk, rounded to 4 decimals.
    pub overlap: f64,
    /// What `overlap` was measured on: `seg_mask`, `bbox_bottom_band`, or
    /// `bbox_crop_truncated` for a box cut off by the bottom of the inference crop.
    pub method: String,
    /// `"desk"` if on the desk, followed by the matching extra zones.
    pub zones: Vec<String>,
}

/// Scores each detection against the desk and the extra zones.
///
/// `crop_bottom_norm` is the bottom edge of the inference crop, if one is used. A
/// tall box ending there without a segmentation mask is probably a cat standing on
/// the floor whose legs were cut off, which would move its bottom band up into the
/// desk. Such a box never counts for a zone that ends clearly above the crop edge,
/// because the paws must be below the zone. If the zone itself reaches the crop
/// edge, the cat may really be there, and 1.5 times the usual overlap is required
/// over the full box.
pub fn evaluate_detections(
    detections: &[RawDetection],
    masks: &DeskMasks,
    min_overlap: f64,
    crop_bottom_norm: Option<f64>,
) -> Vec<EvaluatedDetection> {
    let grid = masks.grid();
    let desk = Zone::new(grid, &masks.desk_mask);
    let extras: Vec<_> = masks
        .extra_masks
        .iter()
        .map(|(name, mask)| (name, Zone::new(grid, mask)))
        .collect();

    detections
        .iter()
        .map(|detection| {
            let area = MeasuredArea::of(detection, crop_bottom_norm);
            let (overlap, on_desk) = area.score(&desk, detection.xyxy_norm, min_overlap);
            let mut zones = Vec::new();
            if on_desk {
                zones.push("desk".to_owned());
            }
            for (name, zone) in &extras {
                if area.score(zone, detection.xyxy_norm, min_overlap).1 {
                    zones.push((*name).clone());
                }
            }
            EvaluatedDetection {
                xyxy_norm: detection.xyxy_norm,
                confidence: detection.confidence,
                label: detection.label.clone(),
                on_desk,
                overlap: (overlap * 10_000.0).round() / 10_000.0,
                method: area.method().to_owned(),
                zones,
            }
        })
        .collect()
}

/// Fraction of the desk pixels in `motion_mask` that changed visibly.
///
/// All three buffers must be `width * height`. If they are not, for example right
/// after a resolution change, the frames cannot be compared and the result is `1.0`
/// so that inference runs rather than being skipped.
pub fn compute_desk_motion_score(
    prev_gray: &[u8],
    curr_gray: &[u8],
    width: u32,
    height: u32,
    motion_mask: &[u8],
) -> f64 {
    let pixels = width as usize * height as usize;
    if [prev_gray, curr_gray, motion_mask]
        .iter()
        .any(|buffer| buffer.len() != pixels)
    {
        return 1.0;
    }
    let (mut watched, mut changed) = (0_usize, 0_usize);
    for ((prev, curr), mask) in prev_gray.iter().zip(curr_gray).zip(motion_mask) {
        if *mask != 0 {
            watched += 1;
            changed += usize::from(prev.abs_diff(*curr) > MOTION_PIXEL_THRESHOLD);
        }
    }
    if watched == 0 {
        return 0.0;
    }
    changed as f64 / watched as f64
}

#[derive(Debug, Clone, Copy)]
struct Grid {
    width: usize,
    height: usize,
}

struct PixelSpan {
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
}

impl Grid {
    /// The pixels touched by a normalized rectangle, clamped to the grid.
    fn span(self, [x1, y1, x2, y2]: [f64; 4]) -> PixelSpan {
        let pixel = |value: f64, size: usize| (value.max(0.0) as usize).min(size);
        let (w, h) = (self.width as f64, self.height as f64);
        let (x1, y1) = (
            pixel((x1 * w).floor(), self.width),
            pixel((y1 * h).floor(), self.height),
        );
        PixelSpan {
            x1,
            y1,
            x2: pixel((x2 * w).ceil(), self.width).max(x1),
            y2: pixel((y2 * h).ceil(), self.height).max(y1),
        }
    }
}

struct Zone<'a> {
    grid: Grid,
    mask: &'a [u8],
    /// Bottom edge of the lowest zone pixel, or `0.0` for an empty zone.
    bottom: f64,
}

impl<'a> Zone<'a> {
    fn new(grid: Grid, mask: &'a [u8]) -> Self {
        let bottom = mask
            .iter()
            .rposition(|pixel| *pixel != 0)
            .map_or(0.0, |index| {
                (index / grid.width + 1) as f64 / grid.height as f64
            });
        Self { grid, mask, bottom }
    }

    fn rect_overlap(&self, rect: [f64; 4]) -> f64 {
        let span = self.grid.span(rect);
        let area = (span.x2 - span.x1) * (span.y2 - span.y1);
        if area == 0 {
            return 0.0;
        }
        let inside: usize = (span.y1..span.y2)
            .map(|row| {
                let start = row * self.grid.width;
                self.mask[start + span.x1..start + span.x2]
                    .iter()
                    .filter(|pixel| **pixel != 0)
                    .count()
            })
            .sum();
        inside as f64 / area as f64
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        if !(0.0..1.0).contains(&x) || !(0.0..1.0).contains(&y) {
            return false;
        }
        let column = (x * self.grid.width as f64) as usize;
        let row = (y * self.grid.height as f64) as usize;
        self.mask
            .get(row * self.grid.width + column)
            .is_some_and(|pixel| *pixel != 0)
    }

    fn seg_overlap(&self, seg: &SegMask, [x1, y1, x2, y2]: [f64; 4]) -> f64 {
        let width = seg.width as usize;
        let (mut foreground, mut inside) = (0_usize, 0_usize);
        for (index, pixel) in seg.data.iter().enumerate() {
            if *pixel == 0 {
                continue;
            }
            foreground += 1;
            let (column, row) = (index % width, index / width);
            let x = x1 + (column as f64 + 0.5) / f64::from(seg.width) * (x2 - x1);
            let y = y1 + (row as f64 + 0.5) / f64::from(seg.height) * (y2 - y1);
            inside += usize::from(self.contains(x, y));
        }
        if foreground == 0 {
            return 0.0;
        }
        inside as f64 / foreground as f64
    }
}

/// Which part of a detection shows where the animal stands.
enum MeasuredArea<'a> {
    Segmentation(&'a SegMask),
    BottomBand,
    CropTruncated { crop_bottom: f64 },
}

impl<'a> MeasuredArea<'a> {
    fn of(detection: &'a RawDetection, crop_bottom: Option<f64>) -> Self {
        if let Some(seg) = usable_segmentation(detection) {
            return Self::Segmentation(seg);
        }
        let [_, y1, _, y2] = detection.xyxy_norm;
        match crop_bottom {
            Some(crop_bottom)
                if y2 >= crop_bottom - CROP_EDGE_TOLERANCE
                    && y1 < crop_bottom - TALL_BOX_MIN_HEIGHT =>
            {
                Self::CropTruncated { crop_bottom }
            }
            _ => Self::BottomBand,
        }
    }

    fn method(&self) -> &'static str {
        match self {
            Self::Segmentation(_) => "seg_mask",
            Self::BottomBand => "bbox_bottom_band",
            Self::CropTruncated { .. } => "bbox_crop_truncated",
        }
    }

    /// The overlap with a zone, and whether it is enough to be in it.
    fn score(&self, zone: &Zone<'_>, bbox: [f64; 4], min_overlap: f64) -> (f64, bool) {
        match self {
            Self::Segmentation(seg) => {
                let overlap = zone.seg_overlap(seg, bbox);
                (overlap, overlap >= min_overlap)
            }
            Self::BottomBand => {
                let [x1, y1, x2, y2] = bbox;
                let band_top = y2 - BOTTOM_BAND_FRACTION * (y2 - y1);
                let overlap = zone.rect_overlap([x1, band_top, x2, y2]);
                (overlap, overlap >= min_overlap)
            }
            Self::CropTruncated { crop_bottom } => {
                let overlap = zone.rect_overlap(bbox);
                let paws_can_be_inside = zone.bottom + CROP_BELOW_ZONE_MARGIN >= *crop_bottom;
                let enough = overlap >= min_overlap * TRUNCATED_OVERLAP_FACTOR;
                (overlap, paws_can_be_inside && enough)
            }
        }
    }
}

fn usable_segmentation(detection: &RawDetection) -> Option<&SegMask> {
    let seg = detection.mask_norm.as_ref()?;
    if seg.data.len() != seg.width as usize * seg.height as usize {
        tracing::error!(
            width = seg.width,
            height = seg.height,
            bytes = seg.data.len(),
            "segmentation mask has the wrong size; using the bounding box instead"
        );
        return None;
    }
    seg.data.iter().any(|pixel| *pixel != 0).then_some(seg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ZoneConfig;

    fn rect_polygon(x1: f64, y1: f64, x2: f64, y2: f64) -> Vec<PointNorm> {
        vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    }

    fn masks(desk: Vec<PointNorm>) -> DeskMasks {
        let cfg = DetectorConfig {
            desk_polygon: desk,
            privacy_masks: Vec::new(),
            ..DetectorConfig::default()
        };
        DeskMasks::from_config(&cfg, 100, 100)
    }

    fn cat(xyxy_norm: [f64; 4], mask_norm: Option<SegMask>) -> RawDetection {
        RawDetection {
            xyxy_norm,
            confidence: 0.9,
            label: "cat".to_owned(),
            mask_norm,
        }
    }

    fn evaluate(
        detection: RawDetection,
        masks: &DeskMasks,
        crop_bottom: Option<f64>,
    ) -> EvaluatedDetection {
        evaluate_detections(&[detection], masks, 0.15, crop_bottom).remove(0)
    }

    fn pixel(mask: &[u8], x: usize, y: usize) -> u8 {
        mask[y * 100 + x]
    }

    #[test]
    fn rasterizes_exact_rectangles_and_concave_polygons() {
        let rect = rasterize_polygon(&rect_polygon(0.2, 0.3, 0.6, 0.5), 100, 100);
        assert_eq!(rect.iter().filter(|p| **p == 255).count(), 40 * 20);
        assert_eq!(rect.iter().filter(|p| **p != 0 && **p != 255).count(), 0);
        assert_eq!(pixel(&rect, 20, 30), 255);
        assert_eq!(pixel(&rect, 59, 49), 255);
        assert_eq!(pixel(&rect, 60, 49), 0);
        assert_eq!(pixel(&rect, 19, 30), 0);

        // A "U": the notch between the arms must stay empty.
        let u = [
            [0.1, 0.1],
            [0.3, 0.1],
            [0.3, 0.6],
            [0.7, 0.6],
            [0.7, 0.1],
            [0.9, 0.1],
            [0.9, 0.9],
            [0.1, 0.9],
        ];
        let mask = rasterize_polygon(&u, 100, 100);
        assert_eq!(pixel(&mask, 20, 30), 255);
        assert_eq!(pixel(&mask, 50, 30), 0);
        assert_eq!(pixel(&mask, 80, 30), 255);
        assert_eq!(pixel(&mask, 50, 80), 255);
    }

    #[test]
    fn full_frame_polygon_and_empty_grid_do_not_panic() {
        let full = rasterize_polygon(&rect_polygon(0.0, 0.0, 1.0, 1.0), 7, 5);
        assert_eq!(full, vec![255; 35]);
        let cfg = DetectorConfig::default();
        assert!(DeskMasks::from_config(&cfg, 0, 0).desk_mask.is_empty());
    }

    #[test]
    fn motion_mask_excludes_monitors_but_desk_mask_keeps_them() {
        let cfg = DetectorConfig {
            desk_polygon: rect_polygon(0.0, 0.5, 1.0, 1.0),
            privacy_masks: vec![RectNorm {
                name: "monitor".into(),
                x1: 0.405,
                y1: 0.2,
                x2: 0.6,
                y2: 0.7,
            }],
            ..DetectorConfig::default()
        };
        let masks = DeskMasks::from_config(&cfg, 100, 100);
        assert_eq!(pixel(&masks.desk_mask, 50, 60), 255);
        assert_eq!(pixel(&masks.motion_mask, 50, 60), 0);
        // Partially covered pixels are cleared too.
        assert_eq!(pixel(&masks.motion_mask, 40, 60), 0);
        assert_eq!(pixel(&masks.motion_mask, 39, 60), 255);
        assert_eq!(pixel(&masks.motion_mask, 50, 70), 255);

        // A flickering monitor scores zero, the same change on the desk does not.
        let before = vec![0; 100 * 100];
        let mut screen = before.clone();
        for row in 50..70 {
            screen[row * 100 + 41..row * 100 + 60].fill(255);
        }
        let score =
            |after: &[u8]| compute_desk_motion_score(&before, after, 100, 100, &masks.motion_mask);
        assert_eq!(score(&screen), 0.0);
        let mut desk = before.clone();
        desk[90 * 100..91 * 100].fill(255);
        assert!(score(&desk) > 0.0);
    }

    #[test]
    fn motion_score_uses_the_threshold_and_handles_bad_input() {
        let mask = [255, 255, 255, 0];
        let prev = [100, 100, 100, 100];
        let score = |curr: &[u8]| compute_desk_motion_score(&prev, curr, 2, 2, &mask);
        assert_eq!(score(&[118, 82, 100, 0]), 0.0);
        assert_eq!(score(&[119, 81, 100, 0]), 2.0 / 3.0);
        assert_eq!(score(&[100; 3]), 1.0);
        assert_eq!(compute_desk_motion_score(&prev, &prev, 2, 2, &[0; 4]), 0.0);
    }

    #[test]
    fn detects_aspect_mismatch() {
        assert!(!is_aspect_mismatch(1280, 720, 1920, 1080));
        assert!(!is_aspect_mismatch(1920, 1088, 1920, 1080));
        assert!(is_aspect_mismatch(640, 480, 1920, 1080));
        assert!(is_aspect_mismatch(1080, 1920, 1920, 1080));
        assert!(is_aspect_mismatch(0, 720, 1920, 1080));
        assert!(is_aspect_mismatch(1920, 1080, 1920, 0));
    }

    #[test]
    fn box_uses_its_bottom_band() {
        let masks = masks(rect_polygon(0.0, 0.5, 1.0, 0.8));
        // Sits on the desk with most of the body above it.
        let sitting = evaluate(cat([0.4, 0.2, 0.6, 0.6], None), &masks, None);
        assert!(sitting.on_desk);
        assert_eq!(sitting.method, "bbox_bottom_band");
        assert_eq!(sitting.zones, ["desk"]);
        // On the floor in front of the desk, with only the head at desk height.
        let floor = evaluate(cat([0.4, 0.7, 0.6, 1.0], None), &masks, None);
        assert!(!floor.on_desk);
        assert_eq!(floor.overlap, 0.0);
        assert!(floor.zones.is_empty());
    }

    #[test]
    fn degenerate_and_out_of_frame_boxes_score_zero() {
        let masks = masks(rect_polygon(0.0, 0.0, 1.0, 1.0));
        for bbox in [
            [0.5, 0.5, 0.5, 0.5],
            [0.6, 0.6, 0.4, 0.4],
            [1.2, 1.2, 1.5, 1.5],
            [f64::NAN; 4],
        ] {
            assert_eq!(evaluate(cat(bbox, None), &masks, None).overlap, 0.0);
        }
    }

    #[test]
    fn segmentation_is_stretched_over_the_box_and_beats_the_band() {
        let masks = masks(rect_polygon(0.0, 0.0, 0.5, 1.0));
        // The box straddles the desk edge, and the cat fills only one side of it.
        let bbox = [0.4, 0.4, 0.6, 0.6];
        let seg = |data: Vec<u8>| {
            Some(SegMask {
                width: 2,
                height: 2,
                data,
            })
        };
        let left = evaluate(cat(bbox, seg(vec![1, 0, 1, 0])), &masks, None);
        assert_eq!((left.overlap, left.on_desk), (1.0, true));
        assert_eq!(left.method, "seg_mask");
        let right = evaluate(cat(bbox, seg(vec![0, 255, 0, 255])), &masks, None);
        assert_eq!((right.overlap, right.on_desk), (0.0, false));
        assert!(right.zones.is_empty());

        for unusable in [vec![0; 4], vec![1; 3]] {
            let fallback = evaluate(cat(bbox, seg(unusable)), &masks, None);
            assert_eq!(fallback.method, "bbox_bottom_band");
            assert_eq!(fallback.overlap, 0.5);
        }
    }

    #[test]
    fn floor_cat_cut_off_by_the_crop_is_not_on_the_desk() {
        // The crop ends at 0.85, below the desk. The cat stands on the floor, its
        // legs are cut off, and its back is in front of the desk.
        let masks = masks(rect_polygon(0.0, 0.5, 1.0, 0.8));
        let truncated = cat([0.4, 0.45, 0.6, 0.85], None);

        // Without the guard the shortened box puts the bottom band on the desk.
        assert!(evaluate(truncated.clone(), &masks, None).on_desk);

        let guarded = evaluate(truncated, &masks, Some(0.85));
        assert!(!guarded.on_desk);
        assert!(guarded.zones.is_empty());
        assert_eq!(guarded.method, "bbox_crop_truncated");
        // Most of the box overlaps the desk, so a stricter threshold alone would
        // not have been enough.
        assert!(guarded.overlap > 0.15 * TRUNCATED_OVERLAP_FACTOR);
    }

    #[test]
    fn crop_guard_ignores_short_boxes_and_boxes_above_the_edge() {
        let masks = masks(rect_polygon(0.0, 0.5, 1.0, 0.8));
        for bbox in [[0.4, 0.45, 0.6, 0.78], [0.4, 0.72, 0.6, 0.85]] {
            let result = evaluate(cat(bbox, None), &masks, Some(0.85));
            assert_eq!(result.method, "bbox_bottom_band", "{bbox:?}");
        }
    }

    #[test]
    fn desk_reaching_the_crop_edge_needs_more_full_box_overlap() {
        // The box is 0.4 high, so the desk height sets the full-box overlap.
        let on_desk = |desk_top: f64| {
            let masks = masks(rect_polygon(0.0, desk_top, 1.0, 1.0));
            evaluate(cat([0.4, 0.6, 0.6, 1.0], None), &masks, Some(1.0)).on_desk
        };
        assert!(on_desk(0.8)); // 50 %
        assert!(on_desk(0.9)); // 25 %
        assert!(!on_desk(0.92)); // 20 %: above the minimum but below 1.5 times it
    }

    #[test]
    fn crop_guard_does_not_apply_to_segmentation() {
        let masks = masks(rect_polygon(0.0, 0.5, 1.0, 0.8));
        let seg = SegMask {
            width: 1,
            height: 4,
            data: vec![0, 1, 1, 0],
        };
        let result = evaluate(cat([0.4, 0.45, 0.6, 0.85], Some(seg)), &masks, Some(0.85));
        assert_eq!(result.method, "seg_mask");
        assert!(result.on_desk);
    }

    #[test]
    fn reports_extra_zones_independently_of_the_desk() {
        let zone = |name: &str, points| ZoneConfig {
            name: name.to_owned(),
            points,
        };
        let cfg = DetectorConfig {
            desk_polygon: rect_polygon(0.0, 0.5, 0.5, 1.0),
            extra_zones: vec![
                zone("keyboard", rect_polygon(0.1, 0.6, 0.3, 0.8)),
                zone("shelf", rect_polygon(0.7, 0.0, 1.0, 0.4)),
            ],
            ..DetectorConfig::default()
        };
        let masks = DeskMasks::from_config(&cfg, 100, 100);
        let detections = [
            cat([0.1, 0.5, 0.3, 0.8], None),
            cat([0.75, 0.1, 0.95, 0.4], None),
        ];
        let results = evaluate_detections(&detections, &masks, 0.15, None);
        assert_eq!(results[0].zones, ["desk", "keyboard"]);
        assert_eq!(results[1].zones, ["shelf"]);
        assert!(!results[1].on_desk);
    }
}
