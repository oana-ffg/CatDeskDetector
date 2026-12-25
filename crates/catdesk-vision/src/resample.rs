//! Bilinear RGB888 resampling shared by model preprocessing and overlay rendering.

/// Fixed-point fraction bits, leaving headroom for two weighted passes in `u32`.
const FRACTION_BITS: u32 = 8;
const ONE: u32 = 1 << FRACTION_BITS;

/// A borrowed RGB888 region inside a larger image (`stride` is in bytes).
#[derive(Clone, Copy)]
pub(crate) struct RgbView<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// Source sample pair and the weight of the second sample, for one output coordinate.
#[derive(Clone, Copy)]
struct Tap {
    low: usize,
    high: usize,
    high_weight: u32,
}

/// Half-pixel-centre sampling without antialiasing: the convention of OpenCV's
/// `INTER_LINEAR`, which the Ultralytics models were calibrated with.
fn taps(source_len: usize, output_len: usize) -> Vec<Tap> {
    let scale = source_len as f64 / output_len as f64;
    let last = source_len - 1;
    (0..output_len)
        .map(|i| {
            let position = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, last as f64);
            let low = position as usize;
            Tap {
                low,
                high: (low + 1).min(last),
                high_weight: ((position - low as f64) * f64::from(ONE)).round() as u32,
            }
        })
        .collect()
}

fn resample_row(source: &[u8], columns: &[Tap], output: &mut [u16]) {
    let source = source.as_chunks::<3>().0;
    for (pixel, tap) in output.as_chunks_mut::<3>().0.iter_mut().zip(columns) {
        let (low, high) = (source[tap.low], source[tap.high]);
        for channel in 0..3 {
            let blended = u32::from(low[channel]) * (ONE - tap.high_weight)
                + u32::from(high[channel]) * tap.high_weight;
            pixel[channel] = blended as u16;
        }
    }
}

/// Resize `source` to tightly packed RGB888 of `width` x `height`. All dimensions must be non-zero.
pub(crate) fn resize_bilinear(source: RgbView<'_>, width: usize, height: usize) -> Vec<u8> {
    let row_bytes = source.width * 3;
    let source_row = |y: usize| &source.data[y * source.stride..y * source.stride + row_bytes];

    if (width, height) == (source.width, source.height) {
        return (0..height)
            .flat_map(|y| source_row(y).iter().copied())
            .collect();
    }

    let columns = taps(source.width, width);
    let mut output = vec![0u8; width * height * 3];
    // Horizontally resampled copies of the two source rows in use, tagged with their row index.
    let mut low_row = (usize::MAX, vec![0u16; width * 3]);
    let mut high_row = (usize::MAX, vec![0u16; width * 3]);

    for (tap, output_row) in taps(source.height, height)
        .into_iter()
        .zip(output.chunks_exact_mut(width * 3))
    {
        if high_row.0 == tap.low {
            std::mem::swap(&mut low_row, &mut high_row);
        }
        for (row, y) in [(&mut low_row, tap.low), (&mut high_row, tap.high)] {
            if row.0 != y {
                resample_row(source_row(y), &columns, &mut row.1);
                row.0 = y;
            }
        }
        let low_weight = ONE - tap.high_weight;
        let rounding = 1 << (2 * FRACTION_BITS - 1);
        for ((out, &low), &high) in output_row.iter_mut().zip(&low_row.1).zip(&high_row.1) {
            let blended = u32::from(low) * low_weight + u32::from(high) * tap.high_weight;
            *out = ((blended + rounding) >> (2 * FRACTION_BITS)) as u8;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(data: &[u8], width: usize, height: usize) -> RgbView<'_> {
        RgbView {
            data,
            stride: width * 3,
            width,
            height,
        }
    }

    #[test]
    fn solid_colour_survives_any_scale() {
        let source: Vec<u8> = [255, 114, 3].repeat(17 * 11);
        for (width, height) in [(5, 3), (17, 11), (40, 64), (1, 1)] {
            let resized = resize_bilinear(view(&source, 17, 11), width, height);
            assert_eq!(resized, [255, 114, 3].repeat(width * height));
        }
    }

    #[test]
    fn matches_opencv_inter_linear_reference() {
        // cv2.resize of the grey row [0, 100, 200, 50] to widths 2 and 8 (INTER_LINEAR).
        let source: Vec<u8> = [0u8, 100, 200, 50].iter().flat_map(|&v| [v; 3]).collect();
        let grey = |width| -> Vec<u8> {
            resize_bilinear(view(&source, 4, 1), width, 1)
                .chunks(3)
                .map(|p| p[0])
                .collect()
        };
        assert_eq!(grey(2), [50, 125]);
        assert_eq!(grey(8), [0, 25, 75, 125, 175, 163, 88, 50]);
    }

    #[test]
    fn respects_stride_of_a_cropped_view() {
        // 4x2 image; the view covers the middle 2x2 only.
        let data: Vec<u8> = [9u8, 1, 2, 9, 9, 3, 4, 9]
            .iter()
            .flat_map(|&v| [v; 3])
            .collect();
        let crop = RgbView {
            data: &data[3..],
            stride: 12,
            width: 2,
            height: 2,
        };
        let copied: Vec<u8> = resize_bilinear(crop, 2, 2)
            .chunks(3)
            .map(|p| p[0])
            .collect();
        assert_eq!(copied, [1, 2, 3, 4]);
    }
}
