//! Annotated snapshots and live frames: zones, privacy masks, detections and a status pill.

use crate::camera::RgbFrame;
use crate::detector::VisionDetection;
use crate::error::VisionError;
use crate::resample::{RgbView, resize_bilinear};
use catdesk_core::config::{PointNorm, RectNorm, ZoneConfig};
use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;

type Rgb = [u8; 3];

const BLACK: Rgb = [0, 0, 0];
const WHITE: Rgb = [255, 255, 255];
const DESK_FILL: Rgb = [0, 200, 220];
const DESK_OUTLINE: Rgb = [255, 220, 0];
const ZONE_FILL: Rgb = [170, 90, 255];
const ZONE_OUTLINE: Rgb = [205, 160, 255];
const MASK_FILL: Rgb = [12, 12, 16];
const MASK_BORDER: Rgb = [95, 95, 110];
/// Box colours by model slot: the primary model first, then the shadow models.
const MODEL_COLORS: [Rgb; 3] = [[60, 220, 90], [255, 150, 30], [40, 210, 240]];
/// Opacity of zone fills, out of 256.
const ZONE_ALPHA: u32 = 46;
const PILL_ALPHA: u32 = 190;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayStatus {
    CatOnDesk,
    Clear,
    Paused,
    Unknown,
}

impl OverlayStatus {
    fn label(self) -> &'static str {
        match self {
            Self::CatOnDesk => "CAT ON DESK",
            Self::Clear => "CLEAR",
            Self::Paused => "PAUSED",
            Self::Unknown => "UNKNOWN",
        }
    }

    fn color(self) -> Rgb {
        match self {
            Self::CatOnDesk => [235, 60, 50],
            Self::Clear => [60, 200, 90],
            Self::Paused => [240, 170, 40],
            Self::Unknown => [150, 150, 160],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OverlayDetection<'a> {
    pub detection: &'a VisionDetection,
    pub model_name: &'a str,
    /// 0 for the primary model, 1 and up for shadow models; selects the colour.
    pub model_slot: usize,
    pub on_desk: bool,
}

/// Everything drawn on top of a frame.
#[derive(Debug, Clone, Copy)]
pub struct OverlayScene<'a> {
    pub desk_polygon: &'a [PointNorm],
    pub extra_zones: &'a [ZoneConfig],
    pub privacy_masks: &'a [RectNorm],
    /// Black out `privacy_masks`.
    pub mask_monitors: bool,
    pub detections: &'a [OverlayDetection<'a>],
    pub status: OverlayStatus,
    pub timestamp: &'a str,
}

/// Scale `frame` down to `max_width` if it is wider, then draw `scene` at the output resolution.
pub fn render_overlay(
    frame: &RgbFrame,
    scene: &OverlayScene<'_>,
    max_width: Option<u32>,
) -> Result<RgbFrame, VisionError> {
    frame.validate()?;
    let mut canvas = Canvas::from_frame(frame, max_width);

    if scene.mask_monitors {
        for mask in scene.privacy_masks {
            canvas.draw_privacy_mask(mask);
        }
    }
    for zone in scene.extra_zones {
        canvas.draw_zone(&zone.points, ZONE_FILL, ZONE_OUTLINE);
    }
    canvas.draw_zone(scene.desk_polygon, DESK_FILL, DESK_OUTLINE);
    for detection in scene.detections {
        canvas.draw_detection(detection);
    }
    canvas.draw_status(scene.status, scene.timestamp);

    Ok(RgbFrame {
        width: canvas.width as u32,
        height: canvas.height as u32,
        data: canvas.pixels,
        captured_mono_secs: frame.captured_mono_secs,
        captured_utc: frame.captured_utc.clone(),
    })
}

/// Scale `frame` down to `max_width` if it is wider and apply only privacy masks,
/// with no zones, boxes, or status badge (for clean calibration and CLI snapshots).
pub fn render_clean(
    frame: &RgbFrame,
    privacy_masks: &[RectNorm],
    mask_monitors: bool,
    max_width: Option<u32>,
) -> Result<RgbFrame, VisionError> {
    frame.validate()?;
    let mut canvas = Canvas::from_frame(frame, max_width);
    if mask_monitors {
        for mask in privacy_masks {
            canvas.draw_privacy_mask(mask);
        }
    }
    Ok(RgbFrame {
        width: canvas.width as u32,
        height: canvas.height as u32,
        data: canvas.pixels,
        captured_mono_secs: frame.captured_mono_secs,
        captured_utc: frame.captured_utc.clone(),
    })
}

pub fn encode_jpeg(frame: &RgbFrame, quality: u8) -> Result<Vec<u8>, VisionError> {
    frame.validate()?;
    let mut jpeg = Vec::with_capacity(frame.data.len() / 8);
    JpegEncoder::new_with_quality(&mut jpeg, quality).encode(
        &frame.data,
        frame.width,
        frame.height,
        ExtendedColorType::Rgb8,
    )?;
    Ok(jpeg)
}

/// Pixel rectangle; `x2` and `y2` are exclusive. May extend past the canvas.
#[derive(Clone, Copy)]
struct PixelRect {
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
}

impl PixelRect {
    fn inset(self, by: i64) -> Self {
        Self {
            x1: self.x1 + by,
            y1: self.y1 + by,
            x2: self.x2 - by,
            y2: self.y2 - by,
        }
    }
}

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    /// Size of one font pixel, which also scales strokes and margins.
    unit: i64,
}

impl Canvas {
    fn from_frame(frame: &RgbFrame, max_width: Option<u32>) -> Self {
        let (source_width, source_height) = (frame.width as usize, frame.height as usize);
        let width = max_width.map_or(source_width, |max| source_width.min(max.max(1) as usize));
        let height = ((source_height * width + source_width / 2) / source_width).max(1);
        let source = RgbView {
            data: &frame.data,
            stride: source_width * 3,
            width: source_width,
            height: source_height,
        };
        Self {
            width,
            height,
            pixels: resize_bilinear(source, width, height),
            unit: (width as i64 / 640).max(1),
        }
    }

    /// Blend a horizontal run `[x1, x2)`, clipped to the canvas. `alpha` is out of 256.
    fn blend_span(&mut self, y: i64, x1: i64, x2: i64, color: Rgb, alpha: u32) {
        let (x1, x2) = (x1.max(0), x2.min(self.width as i64));
        if y < 0 || y >= self.height as i64 || x1 >= x2 {
            return;
        }
        let row = y as usize * self.width;
        let span = &mut self.pixels[(row + x1 as usize) * 3..(row + x2 as usize) * 3];
        for pixel in span.as_chunks_mut::<3>().0 {
            for (value, target) in pixel.iter_mut().zip(color) {
                let mixed = u32::from(*value) * (256 - alpha) + u32::from(target) * alpha;
                *value = (mixed >> 8) as u8;
            }
        }
    }

    fn blend_rect(&mut self, rect: PixelRect, color: Rgb, alpha: u32) {
        for y in rect.y1.max(0)..rect.y2.min(self.height as i64) {
            self.blend_span(y, rect.x1, rect.x2, color, alpha);
        }
    }

    fn fill_rect(&mut self, rect: PixelRect, color: Rgb) {
        self.blend_rect(rect, color, 256);
    }

    /// Draw a border inside the edges of `rect`.
    fn stroke_rect(&mut self, rect: PixelRect, color: Rgb, thickness: i64) {
        let PixelRect { x1, y1, x2, y2 } = rect;
        let inner = rect.inset(thickness);
        self.fill_rect(
            PixelRect {
                y2: inner.y1,
                ..rect
            },
            color,
        );
        self.fill_rect(
            PixelRect {
                y1: inner.y2,
                ..rect
            },
            color,
        );
        self.fill_rect(
            PixelRect {
                x1,
                y1,
                x2: inner.x1,
                y2,
            },
            color,
        );
        self.fill_rect(
            PixelRect {
                x1: inner.x2,
                y1,
                x2,
                y2,
            },
            color,
        );
    }

    /// Pixels touched by a normalized box, rounding outwards.
    fn to_pixels(&self, [x1, y1, x2, y2]: [f64; 4]) -> PixelRect {
        let (width, height) = (self.width as f64, self.height as f64);
        PixelRect {
            x1: (x1 * width).floor() as i64,
            y1: (y1 * height).floor() as i64,
            x2: (x2 * width).ceil() as i64,
            y2: (y2 * height).ceil() as i64,
        }
    }

    fn draw_privacy_mask(&mut self, mask: &RectNorm) {
        let rect = self.to_pixels([mask.x1, mask.y1, mask.x2, mask.y2]);
        self.fill_rect(rect, MASK_FILL);
        self.stroke_rect(rect, MASK_BORDER, 1);
    }

    fn draw_zone(&mut self, points: &[PointNorm], fill: Rgb, outline: Rgb) {
        if points.len() < 3 {
            return;
        }
        let vertices: Vec<(f64, f64)> = points
            .iter()
            .map(|[x, y]| (x * self.width as f64, y * self.height as f64))
            .collect();
        self.blend_polygon(&vertices, fill, ZONE_ALPHA);
        let edges = vertices.iter().zip(vertices.iter().cycle().skip(1));
        for (&from, &to) in edges {
            self.draw_line(from, to, outline);
        }
    }

    /// Even-odd scanline fill, sampling at pixel centres.
    fn blend_polygon(&mut self, vertices: &[(f64, f64)], color: Rgb, alpha: u32) {
        let mut crossings = Vec::new();
        for y in 0..self.height as i64 {
            let center = y as f64 + 0.5;
            crossings.clear();
            for (&(x1, y1), &(x2, y2)) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
                if (y1 <= center) != (y2 <= center) {
                    crossings.push(x1 + (center - y1) * (x2 - x1) / (y2 - y1));
                }
            }
            crossings.sort_by(f64::total_cmp);
            for &[enter, leave] in crossings.as_chunks().0 {
                let (x1, x2) = ((enter - 0.5).ceil() as i64, (leave - 0.5).ceil() as i64);
                self.blend_span(y, x1, x2, color, alpha);
            }
        }
    }

    /// Two-pixel-wide line.
    fn draw_line(&mut self, from: (f64, f64), to: (f64, f64), color: Rgb) {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0);
        for step in 0..=steps as i64 {
            let t = step as f64 / steps;
            let x = (from.0 + dx * t).round() as i64;
            let y = (from.1 + dy * t).round() as i64;
            self.fill_rect(
                PixelRect {
                    x1: x - 1,
                    y1: y - 1,
                    x2: x + 1,
                    y2: y + 1,
                },
                color,
            );
        }
    }

    fn draw_detection(&mut self, item: &OverlayDetection<'_>) {
        let color = MODEL_COLORS[item.model_slot % MODEL_COLORS.len()];
        let rect = self.to_pixels(item.detection.xyxy_norm);
        let thickness = self.unit * if item.on_desk { 2 } else { 1 };
        self.stroke_rect(rect, color, thickness);

        let suffix = if item.on_desk { " DESK" } else { "" };
        let label = format!(
            "{} {:.2}{suffix}",
            item.model_name, item.detection.confidence
        );
        let (label_width, label_height) = self.label_size(&label);
        // Above the box if there is room, otherwise just inside its top edge.
        let y = if rect.y1 >= label_height {
            rect.y1 - label_height
        } else {
            rect.y1
        };
        let x = rect.x1.min(self.width as i64 - label_width).max(0);
        self.fill_rect(
            PixelRect {
                x1: x,
                y1: y,
                x2: x + label_width,
                y2: y + label_height,
            },
            color,
        );
        self.draw_text(&label, x + 2 * self.unit, y + 2 * self.unit, BLACK);
    }

    fn draw_status(&mut self, status: OverlayStatus, timestamp: &str) {
        let unit = self.unit;
        let margin = 6 * unit;
        let (status_width, height) = self.label_size(status.label());
        let (timestamp_width, _) = self.label_size(timestamp);
        let split = margin + status_width + 2 * unit;
        let bottom = margin + height + 2 * unit;

        let badge = PixelRect {
            x1: margin,
            y1: margin,
            x2: split,
            y2: bottom,
        };
        self.fill_rect(badge, status.color());
        let end = split + timestamp_width + 2 * unit;
        self.blend_rect(
            PixelRect {
                x1: split,
                x2: end,
                ..badge
            },
            BLACK,
            PILL_ALPHA,
        );
        self.draw_text(status.label(), margin + 3 * unit, margin + 3 * unit, BLACK);
        self.draw_text(timestamp, split + 3 * unit, margin + 3 * unit, WHITE);
    }

    /// Text size including a two-unit margin on every side.
    fn label_size(&self, text: &str) -> (i64, i64) {
        let columns = text.chars().count() as i64 * font::ADVANCE - 1;
        (
            (columns.max(0) + 4) * self.unit,
            (font::HEIGHT + 4) * self.unit,
        )
    }

    fn draw_text(&mut self, text: &str, x: i64, y: i64, color: Rgb) {
        for (index, character) in text.chars().enumerate() {
            let glyph_x = x + index as i64 * font::ADVANCE * self.unit;
            for (column, bits) in font::glyph(character).into_iter().enumerate() {
                for row in (0..font::HEIGHT).filter(|row| bits >> row & 1 == 1) {
                    let x1 = glyph_x + column as i64 * self.unit;
                    let y1 = y + row * self.unit;
                    let dot = PixelRect {
                        x1,
                        y1,
                        x2: x1 + self.unit,
                        y2: y1 + self.unit,
                    };
                    self.fill_rect(dot, color);
                }
            }
        }
    }
}

mod font {
    //! Classic 5x7 bitmap font for printable ASCII.

    pub const HEIGHT: i64 = 7;
    /// Glyph width plus one column of spacing.
    pub const ADVANCE: i64 = 6;

    /// Five columns, left to right, with the top row in bit 0. Anything unprintable is a box.
    pub fn glyph(character: char) -> [u8; 5] {
        u32::from(character)
            .checked_sub(0x20)
            .and_then(|index| GLYPHS.get(index as usize))
            .copied()
            .unwrap_or([0x7F, 0x41, 0x41, 0x41, 0x7F])
    }

    #[rustfmt::skip]
    const GLYPHS: [[u8; 5]; 95] = [
        [0x00, 0x00, 0x00, 0x00, 0x00], [0x00, 0x00, 0x5F, 0x00, 0x00], // space !
        [0x00, 0x07, 0x00, 0x07, 0x00], [0x14, 0x7F, 0x14, 0x7F, 0x14], // " #
        [0x24, 0x2A, 0x7F, 0x2A, 0x12], [0x23, 0x13, 0x08, 0x64, 0x62], // $ %
        [0x36, 0x49, 0x55, 0x22, 0x50], [0x00, 0x05, 0x03, 0x00, 0x00], // & '
        [0x00, 0x1C, 0x22, 0x41, 0x00], [0x00, 0x41, 0x22, 0x1C, 0x00], // ( )
        [0x14, 0x08, 0x3E, 0x08, 0x14], [0x08, 0x08, 0x3E, 0x08, 0x08], // * +
        [0x00, 0x50, 0x30, 0x00, 0x00], [0x08, 0x08, 0x08, 0x08, 0x08], // , -
        [0x00, 0x60, 0x60, 0x00, 0x00], [0x20, 0x10, 0x08, 0x04, 0x02], // . /
        [0x3E, 0x51, 0x49, 0x45, 0x3E], [0x00, 0x42, 0x7F, 0x40, 0x00], // 0 1
        [0x42, 0x61, 0x51, 0x49, 0x46], [0x21, 0x41, 0x45, 0x4B, 0x31], // 2 3
        [0x18, 0x14, 0x12, 0x7F, 0x10], [0x27, 0x45, 0x45, 0x45, 0x39], // 4 5
        [0x3C, 0x4A, 0x49, 0x49, 0x30], [0x01, 0x71, 0x09, 0x05, 0x03], // 6 7
        [0x36, 0x49, 0x49, 0x49, 0x36], [0x06, 0x49, 0x49, 0x29, 0x1E], // 8 9
        [0x00, 0x36, 0x36, 0x00, 0x00], [0x00, 0x56, 0x36, 0x00, 0x00], // : ;
        [0x08, 0x14, 0x22, 0x41, 0x00], [0x14, 0x14, 0x14, 0x14, 0x14], // < =
        [0x00, 0x41, 0x22, 0x14, 0x08], [0x02, 0x01, 0x51, 0x09, 0x06], // > ?
        [0x32, 0x49, 0x79, 0x41, 0x3E], [0x7E, 0x11, 0x11, 0x11, 0x7E], // @ A
        [0x7F, 0x49, 0x49, 0x49, 0x36], [0x3E, 0x41, 0x41, 0x41, 0x22], // B C
        [0x7F, 0x41, 0x41, 0x22, 0x1C], [0x7F, 0x49, 0x49, 0x49, 0x41], // D E
        [0x7F, 0x09, 0x09, 0x09, 0x01], [0x3E, 0x41, 0x49, 0x49, 0x7A], // F G
        [0x7F, 0x08, 0x08, 0x08, 0x7F], [0x00, 0x41, 0x7F, 0x41, 0x00], // H I
        [0x20, 0x40, 0x41, 0x3F, 0x01], [0x7F, 0x08, 0x14, 0x22, 0x41], // J K
        [0x7F, 0x40, 0x40, 0x40, 0x40], [0x7F, 0x02, 0x0C, 0x02, 0x7F], // L M
        [0x7F, 0x04, 0x08, 0x10, 0x7F], [0x3E, 0x41, 0x41, 0x41, 0x3E], // N O
        [0x7F, 0x09, 0x09, 0x09, 0x06], [0x3E, 0x41, 0x51, 0x21, 0x5E], // P Q
        [0x7F, 0x09, 0x19, 0x29, 0x46], [0x46, 0x49, 0x49, 0x49, 0x31], // R S
        [0x01, 0x01, 0x7F, 0x01, 0x01], [0x3F, 0x40, 0x40, 0x40, 0x3F], // T U
        [0x1F, 0x20, 0x40, 0x20, 0x1F], [0x3F, 0x40, 0x38, 0x40, 0x3F], // V W
        [0x63, 0x14, 0x08, 0x14, 0x63], [0x07, 0x08, 0x70, 0x08, 0x07], // X Y
        [0x61, 0x51, 0x49, 0x45, 0x43], [0x00, 0x7F, 0x41, 0x41, 0x00], // Z [
        [0x02, 0x04, 0x08, 0x10, 0x20], [0x00, 0x41, 0x41, 0x7F, 0x00], // \ ]
        [0x04, 0x02, 0x01, 0x02, 0x04], [0x40, 0x40, 0x40, 0x40, 0x40], // ^ _
        [0x00, 0x01, 0x02, 0x04, 0x00], [0x20, 0x54, 0x54, 0x54, 0x78], // ` a
        [0x7F, 0x48, 0x44, 0x44, 0x38], [0x38, 0x44, 0x44, 0x44, 0x20], // b c
        [0x38, 0x44, 0x44, 0x48, 0x7F], [0x38, 0x54, 0x54, 0x54, 0x18], // d e
        [0x08, 0x7E, 0x09, 0x01, 0x02], [0x0C, 0x52, 0x52, 0x52, 0x3E], // f g
        [0x7F, 0x08, 0x04, 0x04, 0x78], [0x00, 0x44, 0x7D, 0x40, 0x00], // h i
        [0x20, 0x40, 0x44, 0x3D, 0x00], [0x7F, 0x10, 0x28, 0x44, 0x00], // j k
        [0x00, 0x41, 0x7F, 0x40, 0x00], [0x7C, 0x04, 0x18, 0x04, 0x78], // l m
        [0x7C, 0x08, 0x04, 0x04, 0x78], [0x38, 0x44, 0x44, 0x44, 0x38], // n o
        [0x7C, 0x14, 0x14, 0x14, 0x08], [0x08, 0x14, 0x14, 0x18, 0x7C], // p q
        [0x7C, 0x08, 0x04, 0x04, 0x08], [0x48, 0x54, 0x54, 0x54, 0x20], // r s
        [0x04, 0x3F, 0x44, 0x40, 0x20], [0x3C, 0x40, 0x40, 0x20, 0x7C], // t u
        [0x1C, 0x20, 0x40, 0x20, 0x1C], [0x3C, 0x40, 0x30, 0x40, 0x3C], // v w
        [0x44, 0x28, 0x10, 0x28, 0x44], [0x0C, 0x50, 0x50, 0x50, 0x3C], // x y
        [0x44, 0x64, 0x54, 0x4C, 0x44], [0x00, 0x08, 0x36, 0x41, 0x00], // z {
        [0x00, 0x00, 0x7F, 0x00, 0x00], [0x00, 0x41, 0x36, 0x08, 0x00], // | }
        [0x08, 0x04, 0x08, 0x10, 0x08],                                 // ~
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    const GREY: Rgb = [100, 100, 100];

    fn grey_frame(width: u32, height: u32) -> RgbFrame {
        RgbFrame::new(width, height, vec![100; (width * height * 3) as usize]).unwrap()
    }

    fn pixel(frame: &RgbFrame, x: u32, y: u32) -> Rgb {
        let start = ((y * frame.width + x) * 3) as usize;
        frame.data[start..start + 3].try_into().unwrap()
    }

    fn empty_scene() -> OverlayScene<'static> {
        OverlayScene {
            desk_polygon: &[],
            extra_zones: &[],
            privacy_masks: &[],
            mask_monitors: false,
            detections: &[],
            status: OverlayStatus::Clear,
            timestamp: "2026-01-01 12:00:00",
        }
    }

    fn detection(xyxy_norm: [f64; 4]) -> VisionDetection {
        VisionDetection {
            xyxy_norm,
            confidence: 0.91,
            class_id: 15,
            label: "cat".into(),
            seg_mask: None,
            person_supported: false,
        }
    }

    #[test]
    fn resizes_down_but_never_up() {
        let render = |max| render_overlay(&grey_frame(1920, 1080), &empty_scene(), max).unwrap();
        let size = |f: RgbFrame| (f.width, f.height);
        assert_eq!(size(render(Some(1280))), (1280, 720));
        assert_eq!(size(render(Some(4000))), (1920, 1080));
        assert_eq!(size(render(None)), (1920, 1080));
    }

    #[test]
    fn desk_polygon_is_tinted_and_outlined() {
        let desk = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        let scene = OverlayScene {
            desk_polygon: &desk,
            ..empty_scene()
        };
        let image = render_overlay(&grey_frame(640, 360), &scene, None).unwrap();
        let inside = pixel(&image, 320, 180);
        assert!(
            inside[0] < 100 && inside[1] > 100 && inside[2] > 100,
            "{inside:?}"
        );
        assert_eq!([159, 160].map(|x| pixel(&image, x, 180)), [DESK_OUTLINE; 2]);
        assert_eq!(pixel(&image, 158, 180), GREY);
        assert_eq!(pixel(&image, 600, 340), GREY);
    }

    #[test]
    fn privacy_masks_hide_every_covered_pixel_only_when_enabled() {
        let masks = [RectNorm {
            name: "screen".into(),
            x1: 0.501,
            y1: 0.501,
            x2: 0.899,
            y2: 0.899,
        }];
        let scene = OverlayScene {
            privacy_masks: &masks,
            ..empty_scene()
        };
        let render = |mask_monitors| {
            let scene = OverlayScene {
                mask_monitors,
                ..scene
            };
            render_overlay(&grey_frame(200, 200), &scene, None).unwrap()
        };
        assert_eq!(pixel(&render(false), 140, 140), GREY);
        let masked = render(true);
        for y in 100..180 {
            for x in 100..180 {
                assert!([MASK_FILL, MASK_BORDER].contains(&pixel(&masked, x, y)));
            }
        }
        assert_eq!(pixel(&masked, 180, 140), GREY);
    }

    #[test]
    fn on_desk_boxes_are_thicker_and_coloured_by_model() {
        let cat = detection([0.5, 0.5, 0.75, 0.75]);
        let stroke = |model_slot, on_desk| {
            let detections = [OverlayDetection {
                detection: &cat,
                model_name: "m",
                model_slot,
                on_desk,
            }];
            let scene = OverlayScene {
                detections: &detections,
                ..empty_scene()
            };
            let image = render_overlay(&grey_frame(640, 360), &scene, None).unwrap();
            let color = pixel(&image, 320, 240);
            (
                color,
                (320..340)
                    .take_while(|&x| pixel(&image, x, 240) == color)
                    .count(),
            )
        };
        assert_eq!(stroke(0, false), (MODEL_COLORS[0], 1));
        assert_eq!(stroke(1, true), (MODEL_COLORS[1], 2));
        assert_eq!(stroke(3, true), (MODEL_COLORS[0], 2));
    }

    #[test]
    fn drawing_is_clipped_at_every_edge() {
        let cats = [
            [0.0, 0.0, 1.0, 1.0],
            [0.95, 0.0, 1.0, 0.01],
            [0.0, 0.99, 0.01, 1.0],
        ]
        .map(detection);
        let detections = cats.each_ref().map(|cat| OverlayDetection {
            detection: cat,
            model_name: "a-model-name-wider-than-the-frame é",
            model_slot: 0,
            on_desk: true,
        });
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let scene = OverlayScene {
            desk_polygon: &corners,
            detections: &detections,
            ..empty_scene()
        };
        for (width, height) in [(1, 1), (40, 30), (1921, 1081)] {
            let image = render_overlay(&grey_frame(width, height), &scene, None).unwrap();
            assert_eq!((image.width, image.height), (width, height));
        }
    }

    #[test]
    fn text_renders_the_expected_glyph() {
        let mut canvas = Canvas::from_frame(&grey_frame(8, 8), None);
        canvas.draw_text("T", 0, 0, WHITE);
        let row = |y: usize| -> String {
            (0..5)
                .map(|x| {
                    if canvas.pixels[(y * 8 + x) * 3] == 255 {
                        '#'
                    } else {
                        '.'
                    }
                })
                .collect()
        };
        assert_eq!(row(0), "#####");
        assert!((1..7).all(|y| row(y) == "..#.."));
    }

    #[test]
    fn jpeg_round_trips() {
        let jpeg = encode_jpeg(&grey_frame(64, 48), 80).unwrap();
        let decoded = image::load_from_memory(&jpeg).unwrap().to_rgb8();
        assert_eq!(decoded.dimensions(), (64, 48));
        assert!(
            decoded
                .pixels()
                .all(|p| p.0.iter().all(|v| v.abs_diff(100) <= 2))
        );
    }

    #[test]
    fn render_clean_applies_privacy_masks_without_status_badge() {
        let masks = [RectNorm {
            name: "screen".into(),
            x1: 0.5,
            y1: 0.5,
            x2: 0.9,
            y2: 0.9,
        }];
        let clean = render_clean(&grey_frame(640, 360), &masks, true, None).unwrap();
        // Privacy mask is applied.
        assert_eq!(pixel(&clean, 450, 250), MASK_FILL);
        // Top-left corner (where render_overlay stamps the green CLEAR pill) stays untouched grey.
        for y in 0..32 {
            for x in 0..120 {
                assert_eq!(pixel(&clean, x, y), GREY, "unexpected pixel at ({x}, {y})");
            }
        }
        // When mask_monitors is false, the whole image stays untouched.
        let unmasked = render_clean(&grey_frame(640, 360), &masks, false, Some(320)).unwrap();
        assert_eq!((unmasked.width, unmasked.height), (320, 180));
        assert_eq!(pixel(&unmasked, 225, 125), GREY);
    }

    #[test]
    fn malformed_frames_are_rejected() {
        let broken = RgbFrame {
            width: 10,
            ..grey_frame(4, 4)
        };
        assert!(render_overlay(&broken, &empty_scene(), None).is_err());
        assert!(encode_jpeg(&broken, 80).is_err());
    }
}
