//! Cat detection with ONNX Runtime for RT-DETR, YOLO detect and YOLO segment exports.

use crate::camera::{RgbFrame, luma};
use crate::error::VisionError;
use crate::resample::{RgbView, resize_bilinear};
use catdesk_core::config::{ModelSpec, RectNorm};
pub use catdesk_core::geometry::SegMask as VisionSegMask;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::value::{TensorElementType, TensorRef, ValueType};
use std::fmt;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

/// COCO class index of "cat", the only class reported.
const CAT_CLASS: usize = 15;
const CAT_LABEL: &str = "cat";
const PERSON_CLASS: usize = 0;
const MIN_PERSON_CONFIDENCE: f64 = 0.4;
const NMS_IOU: f64 = 0.45;
const LETTERBOX_GREY: u8 = 114;
/// CPU inference shares the machine with whatever else is running, so it never takes every core.
const MAX_CPU_THREADS: usize = 4;
/// Frames at least this bright are left alone by low-light enhancement.
const LOW_LIGHT_LUMA: f64 = 90.0;

/// ONNX Runtime allows one environment per process. It is never dropped, as a static.
static ENVIRONMENT: LazyLock<Result<Environment, String>> = LazyLock::new(|| {
    ort::init()
        .with_name("catdesk")
        .with_telemetry(false)
        .build()
        .map_err(|e| e.to_string())
});

#[derive(Debug, Clone)]
pub struct VisionDetection {
    /// `[x1, y1, x2, y2]` in full-frame coordinates, each in `[0, 1]`.
    pub xyxy_norm: [f64; 4],
    pub confidence: f64,
    pub class_id: i32,
    pub label: String,
    pub seg_mask: Option<VisionSegMask>,
    /// A person appears to be supporting this cat. Person masks stay local to decoding.
    pub person_supported: bool,
}

#[derive(Debug, Clone)]
pub struct InferenceOutput {
    pub model_name: String,
    pub backend: String,
    /// Preprocessing, model execution and postprocessing.
    pub latency_ms: f64,
    /// Sorted by descending confidence.
    pub detections: Vec<VisionDetection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    DirectMl,
    Cpu,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DirectMl => "DirectML",
            Self::Cpu => "CPU",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    /// `[1, queries, 6]`: normalized `cx, cy, w, h`, score, class.
    RtDetr,
    /// `[1, 4 + classes, anchors]`: `cx, cy, w, h` in input pixels, then class scores.
    YoloDetect,
    /// YOLO detect plus mask coefficients per anchor and a second output of mask prototypes.
    YoloSegment,
}

pub struct OnnxCatDetector {
    model_name: String,
    min_confidence: f64,
    backend: Backend,
    session: Session,
    layout: ModelLayout,
}

impl OnnxCatDetector {
    /// Load `spec` from `models_dir` and run it once, so GPU problems surface here rather than on
    /// the first real frame.
    ///
    /// Device `"cuda"` (from configs of the Python version) means the same as `"directml"`: GPU or
    /// an error. Only `"auto"` may fall back to the CPU.
    pub fn load(spec: &ModelSpec, models_dir: &Path) -> Result<Self, VisionError> {
        let path = models_dir.join(spec.onnx_filename());
        if !path.is_file() {
            return Err(VisionError::ModelNotFound(path));
        }
        match spec.device.as_str() {
            "cpu" => Self::load_on(Backend::Cpu, spec, &path),
            "directml" | "cuda" => {
                Self::load_on(Backend::DirectMl, spec, &path).map_err(|e| match e {
                    VisionError::Onnx(error) => VisionError::DirectMlUnavailable {
                        model: spec.name.clone(),
                        reason: error.to_string(),
                    },
                    other => other,
                })
            }
            "auto" => match Self::load_on(Backend::DirectMl, spec, &path) {
                Err(VisionError::Onnx(error)) => {
                    tracing::warn!(model = spec.name, %error, "DirectML unavailable; using CPU");
                    Self::load_on(Backend::Cpu, spec, &path)
                }
                result => result,
            },
            other => Err(unsupported(spec, format!("unknown device '{other}'"))),
        }
    }

    fn load_on(backend: Backend, spec: &ModelSpec, path: &Path) -> Result<Self, VisionError> {
        let session = create_session(backend, path)?;
        let layout = ModelLayout::inspect(&session, spec.imgsz)
            .map_err(|reason| unsupported(spec, reason))?;
        let mut detector = Self {
            model_name: spec.name.clone(),
            min_confidence: spec.min_confidence,
            backend,
            session,
            layout,
        };
        let blank = vec![0.0; 3 * detector.layout.input_width * detector.layout.input_height];
        detector.run_model(&blank)?;
        tracing::info!(
            model = spec.name,
            %backend,
            architecture = ?detector.layout.architecture,
            has_person_masks = detector.layout.has_person_masks,
            "loaded detector"
        );
        Ok(detector)
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn architecture(&self) -> ModelArchitecture {
        self.layout.architecture
    }

    /// Detect cats in `frame`, optionally looking only at `inference_crop`. Results are always in
    /// full-frame coordinates.
    pub fn detect(
        &mut self,
        frame: &RgbFrame,
        inference_crop: Option<&RectNorm>,
        enhance_low_light: bool,
    ) -> Result<InferenceOutput, VisionError> {
        frame.validate()?;
        let started = Instant::now();
        let (input, mapping) = preprocess(frame, inference_crop, enhance_low_light, &self.layout);
        let outputs = self.run_model(&input)?;
        let detections = self.layout.decode(&outputs, &mapping, self.min_confidence);
        Ok(InferenceOutput {
            model_name: self.model_name.clone(),
            backend: self.backend.to_string(),
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            detections,
        })
    }

    fn run_model(&mut self, input: &[f32]) -> Result<Vec<Tensor>, VisionError> {
        let shape = [1, 3, self.layout.input_height, self.layout.input_width];
        let tensor = TensorRef::from_array_view((shape, input))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let tensors: Vec<Tensor> = outputs
            .values()
            .map(|value| {
                let (shape, data) = value.try_extract_tensor::<f32>()?;
                Ok(Tensor {
                    shape: shape.iter().map(|&dim| dim as usize).collect(),
                    data: data.to_vec(),
                })
            })
            .collect::<Result<_, ort::Error>>()?;
        self.layout
            .check_outputs(&tensors)
            .map_err(|reason| VisionError::UnsupportedModel {
                model: self.model_name.clone(),
                reason,
            })?;
        Ok(tensors)
    }
}

fn unsupported(spec: &ModelSpec, reason: String) -> VisionError {
    VisionError::UnsupportedModel {
        model: spec.name.clone(),
        reason,
    }
}

fn create_session(backend: Backend, path: &Path) -> Result<Session, ort::Error> {
    let environment = ENVIRONMENT
        .as_ref()
        .map_err(|e| ort::Error::new(e.as_str()))?;
    // Spinning worker threads would burn CPU between frames.
    let builder = Session::builder(environment)?.with_intra_op_spinning(false)?;
    let mut builder = match backend {
        // DirectML supports neither memory patterns nor parallel execution.
        Backend::DirectMl => builder
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([ep::DirectML::default()
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                .build()
                .error_on_failure()])?,
        Backend::Cpu => {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            builder.with_intra_threads(cores.min(MAX_CPU_THREADS))?
        }
    };
    builder.commit_from_file(path)
}

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// What the model expects and returns, established once at load time.
#[derive(Debug, Clone, PartialEq)]
struct ModelLayout {
    architecture: ModelArchitecture,
    has_person_masks: bool,
    input_width: usize,
    input_height: usize,
}

impl ModelLayout {
    fn inspect(session: &Session, imgsz: u32) -> Result<Self, String> {
        let [input] = session.inputs() else {
            return Err(format!(
                "expected one input, found {}",
                session.inputs().len()
            ));
        };
        let ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } = input.dtype()
        else {
            return Err(format!(
                "input must be a float32 tensor, found {}",
                input.dtype()
            ));
        };
        let (input_width, input_height) = input_size(shape, imgsz)?;

        let outputs: Vec<&[i64]> = session
            .outputs()
            .iter()
            .map(|o| {
                o.dtype()
                    .tensor_shape()
                    .map(|s| &s[..])
                    .ok_or("non-tensor output")
            })
            .collect::<Result<_, _>>()?;
        let metadata = session.metadata().map_err(|e| e.to_string())?;
        let names = metadata.custom("names");
        let has_class = |id: usize, label: &str| {
            let expected = format!("{id}: '{label}'");
            names.as_ref().is_some_and(|names| {
                names
                    .trim_matches(['{', '}'])
                    .split(',')
                    .any(|entry| entry.trim() == expected)
            })
        };
        if names.is_some() && !has_class(CAT_CLASS, CAT_LABEL) {
            return Err(format!(
                "class {CAT_CLASS} is not '{CAT_LABEL}'; a COCO model is required"
            ));
        }
        let architecture = classify(&outputs, metadata.custom("head").as_deref())?;
        Ok(Self {
            architecture,
            has_person_masks: architecture == ModelArchitecture::YoloSegment
                && has_class(PERSON_CLASS, "person"),
            input_width,
            input_height,
        })
    }

    /// Validates run-time shapes, so decoding can index without checks.
    fn check_outputs(&self, outputs: &[Tensor]) -> Result<(), String> {
        let shapes: Vec<&[usize]> = outputs.iter().map(|t| &t.shape[..]).collect();
        let valid = match (self.architecture, shapes.as_slice()) {
            (ModelArchitecture::RtDetr, [[1, _, 6], ..]) => true,
            (ModelArchitecture::YoloDetect, [[1, channels, _]]) => *channels > 4 + CAT_CLASS,
            (ModelArchitecture::YoloSegment, [[1, channels, _], [1, coefficients, h, w]]) => {
                *channels > 4 + CAT_CLASS + coefficients && *h > 0 && *w > 0
            }
            _ => false,
        };
        if valid {
            Ok(())
        } else {
            Err(format!(
                "unexpected output shapes {shapes:?} for {:?}",
                self.architecture
            ))
        }
    }

    fn decode(
        &self,
        outputs: &[Tensor],
        mapping: &InputMapping,
        min_confidence: f64,
    ) -> Vec<VisionDetection> {
        let mut candidates = match self.architecture {
            ModelArchitecture::RtDetr => decode_rtdetr(
                &outputs[0],
                self.input_width,
                self.input_height,
                min_confidence,
            ),
            ModelArchitecture::YoloDetect => {
                suppress_overlaps(decode_yolo(&outputs[0], 0, CAT_CLASS, min_confidence))
            }
            ModelArchitecture::YoloSegment => suppress_overlaps(decode_yolo(
                &outputs[0],
                outputs[1].shape[1],
                CAT_CLASS,
                min_confidence,
            )),
        };
        candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        if candidates.is_empty() {
            return Vec::new();
        }
        let mask = |candidate: &Candidate, visible| {
            let scale = [
                outputs[1].shape[3] as f64 / self.input_width as f64,
                outputs[1].shape[2] as f64 / self.input_height as f64,
            ];
            segment(&candidate.mask_coefficients, &outputs[1], visible, scale)
        };
        // Separate NMS so the person holding a cat cannot suppress the cat itself.
        let mut people = Vec::new();
        if self.has_person_masks {
            for person in suppress_overlaps(decode_yolo(
                &outputs[0],
                outputs[1].shape[1],
                PERSON_CLASS,
                MIN_PERSON_CONFIDENCE,
            )) {
                if let Some(visible) = mapping.clip_to_content(person.xyxy) {
                    people.push(PersonMask {
                        bounds: mapping.to_frame(visible),
                        mask: mask(&person, visible),
                    });
                }
            }
        }
        candidates
            .into_iter()
            .filter_map(|candidate| {
                let visible = mapping.clip_to_content(candidate.xyxy)?;
                let xyxy_norm = mapping.to_frame(visible);
                let seg_mask = (self.architecture == ModelArchitecture::YoloSegment)
                    .then(|| mask(&candidate, visible));
                let person_supported = seg_mask.as_ref().is_some_and(|cat| {
                    !people.is_empty() && supported_by_person(xyxy_norm, cat, &people)
                });
                Some(VisionDetection {
                    xyxy_norm,
                    confidence: candidate.confidence,
                    class_id: CAT_CLASS as i32,
                    label: CAT_LABEL.into(),
                    seg_mask,
                    person_supported,
                })
            })
            .collect()
    }
}

/// Input `(width, height)` from an NCHW shape in which dynamic dimensions are negative.
fn input_size(shape: &[i64], imgsz: u32) -> Result<(usize, usize), String> {
    let &[_, 3, height, width] = shape else {
        return Err(format!("expected an NCHW RGB input, found shape {shape:?}"));
    };
    let resolve = |dim: i64| if dim < 0 { i64::from(imgsz) } else { dim };
    let (width, height) = (resolve(width), resolve(height));
    if (width, height) != (i64::from(imgsz), i64::from(imgsz)) {
        return Err(format!(
            "exported for {width}x{height} input but imgsz is {imgsz}; re-export the model or change imgsz"
        ));
    }
    Ok((width as usize, height as usize))
}

/// `head` is the Ultralytics export metadata naming the detection head, when present.
fn classify(outputs: &[&[i64]], head: Option<&str>) -> Result<ModelArchitecture, String> {
    match outputs {
        // End-to-end YOLO exports share this shape but hold pixel corners, not normalized centres.
        [[_, _, 6], ..] => match head {
            None | Some("RTDETRDecoder") => Ok(ModelArchitecture::RtDetr),
            Some(other) => Err(format!(
                "end-to-end '{other}' exports are not supported; export with end2end=False"
            )),
        },
        [[_, channels, _]] if *channels > 4 + CAT_CLASS as i64 => Ok(ModelArchitecture::YoloDetect),
        [[_, channels, _], [_, coefficients, _, _]]
            if *coefficients > 0 && *channels > 4 + CAT_CLASS as i64 + coefficients =>
        {
            Ok(ModelArchitecture::YoloSegment)
        }
        _ => Err(format!("unrecognized output shapes {outputs:?}")),
    }
}

/// Where the image content sits in the model input, and which part of the frame it shows.
#[derive(Debug, Clone, PartialEq)]
struct InputMapping {
    /// `[x1, y1, x2, y2]` in input pixels, excluding letterbox padding.
    content: [f64; 4],
    /// `[x1, y1, x2, y2]` in normalized frame coordinates.
    crop: [f64; 4],
}

impl InputMapping {
    /// `None` if the box is not finite or nothing of it lies on image content.
    fn clip_to_content(&self, xyxy: [f64; 4]) -> Option<[f64; 4]> {
        if !xyxy.iter().all(|v| v.is_finite()) {
            return None;
        }
        let [x1, y1, x2, y2] = xyxy;
        let [cx1, cy1, cx2, cy2] = self.content;
        let clipped = [x1.max(cx1), y1.max(cy1), x2.min(cx2), y2.min(cy2)];
        (clipped[2] > clipped[0] && clipped[3] > clipped[1]).then_some(clipped)
    }

    fn to_frame(&self, [x1, y1, x2, y2]: [f64; 4]) -> [f64; 4] {
        let project = |value: f64, axis: usize| {
            let (content_start, content_end) = (self.content[axis], self.content[axis + 2]);
            let (crop_start, crop_end) = (self.crop[axis], self.crop[axis + 2]);
            let fraction = (value - content_start) / (content_end - content_start);
            (crop_start + fraction * (crop_end - crop_start)).clamp(0.0, 1.0)
        };
        [
            project(x1, 0),
            project(y1, 1),
            project(x2, 0),
            project(y2, 1),
        ]
    }
}

/// Pixel bounds of `crop`, at least one pixel in each direction.
fn crop_pixels(crop: Option<&RectNorm>, width: usize, height: usize) -> [usize; 4] {
    let Some(crop) = crop else {
        return [0, 0, width, height];
    };
    let span = |start: f64, end: f64, len: usize| {
        let start = ((start * len as f64).round() as usize).min(len - 1);
        let end = ((end * len as f64).round() as usize).clamp(start + 1, len);
        (start, end)
    };
    let (x1, x2) = span(crop.x1, crop.x2, width);
    let (y1, y2) = span(crop.y1, crop.y2, height);
    [x1, y1, x2, y2]
}

/// Build the planar `[0, 1]` RGB model input the way Ultralytics does: RT-DETR stretches the image
/// over the whole input, YOLO keeps the aspect ratio and pads with grey.
fn preprocess(
    frame: &RgbFrame,
    crop: Option<&RectNorm>,
    enhance_low_light: bool,
    layout: &ModelLayout,
) -> (Vec<f32>, InputMapping) {
    let (frame_width, frame_height) = (frame.width as usize, frame.height as usize);
    let [x1, y1, x2, y2] = crop_pixels(crop, frame_width, frame_height);
    let stride = frame_width * 3;
    let source = RgbView {
        data: &frame.data[y1 * stride + x1 * 3..],
        stride,
        width: x2 - x1,
        height: y2 - y1,
    };
    let (input_width, input_height) = (layout.input_width, layout.input_height);
    let (width, height) = match layout.architecture {
        ModelArchitecture::RtDetr => (input_width, input_height),
        ModelArchitecture::YoloDetect | ModelArchitecture::YoloSegment => {
            let scale = (input_width as f64 / source.width as f64)
                .min(input_height as f64 / source.height as f64);
            let scaled = |len: usize| ((len as f64 * scale).round() as usize).max(1);
            (scaled(source.width), scaled(source.height))
        }
    };
    let (left, top) = ((input_width - width) / 2, (input_height - height) / 2);

    let mut content = resize_bilinear(source, width, height);
    if enhance_low_light {
        brighten_dark_image(&mut content);
    }

    let plane = input_width * input_height;
    let mut input = vec![f32::from(LETTERBOX_GREY) / 255.0; 3 * plane];
    for (channel, plane) in input.chunks_exact_mut(plane).enumerate() {
        for (y, row) in content.chunks_exact(width * 3).enumerate() {
            let start = (top + y) * input_width + left;
            for (value, pixel) in plane[start..start + width]
                .iter_mut()
                .zip(row.as_chunks::<3>().0)
            {
                *value = f32::from(pixel[channel]) / 255.0;
            }
        }
    }
    let mapping = InputMapping {
        content: [left, top, left + width, top + height].map(|v| v as f64),
        crop: [
            x1 as f64 / frame_width as f64,
            y1 as f64 / frame_height as f64,
            x2 as f64 / frame_width as f64,
            y2 as f64 / frame_height as f64,
        ],
    };
    (input, mapping)
}

/// Stretch contrast and lift midtones of a dark image; well-lit images are left untouched.
fn brighten_dark_image(rgb: &mut [u8]) {
    const TARGET_MEAN: f64 = 0.42;
    const MIN_GAMMA: f64 = 0.45;
    /// Below this spread there is only sensor noise to amplify.
    const MIN_CONTRAST: usize = 8;

    let mut histogram = [0usize; 256];
    for &pixel in rgb.as_chunks().0 {
        histogram[usize::from(luma(pixel))] += 1;
    }
    let pixels = rgb.len() / 3;
    let total: usize = histogram
        .iter()
        .enumerate()
        .map(|(level, count)| level * count)
        .sum();
    if total as f64 / pixels as f64 >= LOW_LIGHT_LUMA {
        return;
    }
    let percentile = |fraction: f64| {
        let target = (pixels as f64 * fraction) as usize;
        let mut seen = 0;
        histogram
            .iter()
            .position(|count| {
                seen += count;
                seen > target
            })
            .unwrap_or(255)
    };
    let (low, high) = (percentile(0.01), percentile(0.99));
    if high < low + MIN_CONTRAST {
        return;
    }
    let stretch =
        |level: usize| ((level as f64 - low as f64) / (high - low) as f64).clamp(0.0, 1.0);
    let stretched_mean = histogram
        .iter()
        .enumerate()
        .map(|(level, &count)| stretch(level) * count as f64)
        .sum::<f64>()
        / pixels as f64;
    let gamma = (TARGET_MEAN.ln() / stretched_mean.ln()).clamp(MIN_GAMMA, 1.0);
    let curve: [u8; 256] =
        std::array::from_fn(|level| (stretch(level).powf(gamma) * 255.0).round() as u8);
    for value in rgb {
        *value = curve[usize::from(*value)];
    }
}

/// A detection in model input pixels.
#[derive(Debug, Clone)]
struct Candidate {
    xyxy: [f64; 4],
    confidence: f64,
    mask_coefficients: Vec<f32>,
}

fn center_to_corners([cx, cy, w, h]: [f64; 4]) -> [f64; 4] {
    [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
}

fn decode_rtdetr(
    output: &Tensor,
    width: usize,
    height: usize,
    min_confidence: f64,
) -> Vec<Candidate> {
    let (width, height) = (width as f64, height as f64);
    output
        .data
        .as_chunks::<6>()
        .0
        .iter()
        .filter(|q| f64::from(q[4]) >= min_confidence && q[5].round() == CAT_CLASS as f32)
        .map(|q| Candidate {
            xyxy: center_to_corners([
                f64::from(q[0]) * width,
                f64::from(q[1]) * height,
                f64::from(q[2]) * width,
                f64::from(q[3]) * height,
            ]),
            confidence: f64::from(q[4]),
            mask_coefficients: Vec::new(),
        })
        .collect()
}

/// Keep only anchors where the requested class has the highest score.
fn decode_yolo(
    output: &Tensor,
    coefficient_count: usize,
    class: usize,
    min_confidence: f64,
) -> Vec<Candidate> {
    let (channels, anchors) = (output.shape[1], output.shape[2]);
    let coefficients_start = channels - coefficient_count;
    let value = |channel: usize, anchor: usize| output.data[channel * anchors + anchor];
    (0..anchors)
        .filter_map(|anchor| {
            let score = value(4 + class, anchor);
            let matches = f64::from(score) >= min_confidence
                && (4..coefficients_start).all(|channel| value(channel, anchor) <= score);
            matches.then(|| Candidate {
                xyxy: center_to_corners([0, 1, 2, 3].map(|c| f64::from(value(c, anchor)))),
                confidence: f64::from(score),
                mask_coefficients: (coefficients_start..channels)
                    .map(|channel| value(channel, anchor))
                    .collect(),
            })
        })
        .collect()
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let area = |r: &[f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let overlap = area(&[
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    let union = area(a) + area(b) - overlap;
    if union > 0.0 { overlap / union } else { 0.0 }
}

/// Greedy non-maximum suppression.
fn suppress_overlaps(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if kept
            .iter()
            .all(|k| iou(&k.xyxy, &candidate.xyxy) <= NMS_IOU)
        {
            kept.push(candidate);
        }
    }
    kept
}

/// Evaluate the instance mask over `xyxy` (input pixels), at one mask pixel per input pixel.
/// `prototype_scale` converts input pixels to prototype pixels on each axis.
fn segment(
    coefficients: &[f32],
    prototypes: &Tensor,
    [x1, y1, x2, y2]: [f64; 4],
    prototype_scale: [f64; 2],
) -> VisionSegMask {
    let (proto_height, proto_width) = (prototypes.shape[2], prototypes.shape[3]);
    let mut logits = vec![0.0f32; proto_height * proto_width];
    for (coefficient, prototype) in coefficients
        .iter()
        .zip(prototypes.data.chunks_exact(logits.len()))
    {
        for (logit, value) in logits.iter_mut().zip(prototype) {
            *logit += coefficient * value;
        }
    }

    let width = (x2 - x1).ceil() as usize;
    let height = (y2 - y1).ceil() as usize;
    // Bilinear sample positions of each mask pixel centre along one axis: (low, high, high weight).
    let samples = |start: f64, end: f64, count: usize, scale: f64, len: usize| {
        (0..count)
            .map(|i| {
                let pixel = start + (i as f64 + 0.5) * (end - start) / count as f64;
                let position = (pixel * scale - 0.5).clamp(0.0, (len - 1) as f64);
                let low = position as usize;
                (low, (low + 1).min(len - 1), (position - low as f64) as f32)
            })
            .collect::<Vec<_>>()
    };
    let columns = samples(x1, x2, width, prototype_scale[0], proto_width);
    let mut data = Vec::with_capacity(width * height);
    for (top, bottom, down) in samples(y1, y2, height, prototype_scale[1], proto_height) {
        let row = |y: usize| &logits[y * proto_width..(y + 1) * proto_width];
        let (top, bottom) = (row(top), row(bottom));
        data.extend(columns.iter().map(|&(left, right, across)| {
            let blend = |row: &[f32]| row[left] + (row[right] - row[left]) * across;
            let logit = blend(top) + (blend(bottom) - blend(top)) * down;
            // sigmoid(logit) > 0.5
            if logit > 0.0 { 255 } else { 0 }
        }));
    }
    VisionSegMask {
        width: width as u32,
        height: height as u32,
        data,
    }
}

struct PersonMask {
    bounds: [f64; 4],
    mask: VisionSegMask,
}

impl PersonMask {
    /// Allow a small gap for imprecise fur boundaries, then require an
    /// uninterrupted strip of person below it. A wrist alone is too thin.
    fn supports(&self, x: f64, y: f64) -> bool {
        let (near, far) = (y + 0.015, y + 0.06);
        let [left, top, right, bottom] = self.bounds;
        if !(left..right).contains(&x) || near < top || far >= bottom {
            return false;
        }
        let col = ((x - left) / (right - left) * f64::from(self.mask.width)) as usize;
        let row = |y: f64| ((y - top) / (bottom - top) * f64::from(self.mask.height)) as usize;
        (row(near)..=row(far)).all(|r| self.mask.data[r * self.mask.width as usize + col] != 0)
    }
}

/// A lap or arms follow the underside of the visible cat. A person behind a
/// keyboard can overlap its bounding box without touching that silhouette.
fn supported_by_person(
    [left, top, right, bottom]: [f64; 4],
    cat: &VisionSegMask,
    people: &[PersonMask],
) -> bool {
    let width = cat.width as usize;
    let mut edge: Vec<_> = (0..width)
        .filter_map(|x| {
            let y = cat.data.chunks_exact(width).rposition(|row| row[x] != 0)?;
            Some((x, y))
        })
        .collect();
    // Use the lower half of the outline, ignoring shoulders and the top of
    // an arched back. Include ties so a flat edge has no left/right bias.
    if edge.is_empty() {
        return false;
    }
    let middle = edge.len() / 2;
    let (_, &mut (_, median), _) = edge.select_nth_unstable_by_key(middle, |&(_, y)| y);
    edge.retain(|&(_, y)| y >= median);
    people.iter().any(|person| {
        let supported = edge
            .iter()
            .filter(|&&(col, row)| {
                let x = left + (col as f64 + 0.5) * (right - left) / f64::from(cat.width);
                let y = top + (row + 1) as f64 * (bottom - top) / f64::from(cat.height);
                person.supports(x, y)
            })
            .count();
        supported as f64 / edge.len() as f64 >= 0.8
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn layout(architecture: ModelArchitecture) -> ModelLayout {
        ModelLayout {
            architecture,
            has_person_masks: architecture == ModelArchitecture::YoloSegment,
            input_width: 640,
            input_height: 640,
        }
    }

    fn grey_frame(width: u32, height: u32, level: u8) -> RgbFrame {
        RgbFrame::new(width, height, vec![level; (width * height * 3) as usize]).unwrap()
    }

    fn assert_close(actual: [f64; 4], expected: [f64; 4]) {
        let close = actual
            .iter()
            .zip(&expected)
            .all(|(a, e)| (a - e).abs() < 1e-6);
        assert!(close, "{actual:?} != {expected:?}");
    }

    /// `[1, channels, anchors]` tensor from per-anchor columns.
    fn yolo_output(channels: usize, columns: &[Vec<(usize, f32)>]) -> Tensor {
        let anchors = columns.len();
        let mut data = vec![0.0; channels * anchors];
        for (anchor, values) in columns.iter().enumerate() {
            for &(channel, value) in values {
                data[channel * anchors + anchor] = value;
            }
        }
        Tensor {
            shape: vec![1, channels, anchors],
            data,
        }
    }

    fn yolo_box(cx: f32, cy: f32, w: f32, h: f32, scores: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let mut column = vec![(0, cx), (1, cy), (2, w), (3, h)];
        column.extend(scores.iter().map(|&(class, score)| (4 + class, score)));
        column
    }

    #[test]
    fn classifies_known_exports() {
        let classify = |outputs: &[&[i64]], head| classify(outputs, head);
        assert_eq!(
            classify(&[&[-1, -1, 6]], Some("RTDETRDecoder")),
            Ok(ModelArchitecture::RtDetr)
        );
        assert_eq!(
            classify(&[&[1, 300, 6]], None),
            Ok(ModelArchitecture::RtDetr)
        );
        assert_eq!(
            classify(&[&[1, 84, 8400]], Some("Detect")),
            Ok(ModelArchitecture::YoloDetect)
        );
        assert_eq!(
            classify(&[&[1, 116, 8400], &[1, 32, 160, 160]], Some("Segment")),
            Ok(ModelArchitecture::YoloSegment)
        );
    }

    #[test]
    fn rejects_models_it_would_misread() {
        // Same shape as RT-DETR, but the boxes are pixel corners.
        assert!(classify(&[&[1, 300, 6]], Some("Detect")).is_err());
        // A single-class model has no COCO cat.
        assert!(classify(&[&[1, 5, 8400]], None).is_err());
        assert!(classify(&[], None).is_err());
        assert!(input_size(&[1, 3, 640, 640], 960).is_err());
        assert!(input_size(&[1, 1, 640, 640], 640).is_err());
        assert_eq!(input_size(&[-1, 3, -1, -1], 960), Ok((960, 960)));
    }

    #[test]
    fn letterbox_centres_wide_frames_on_grey() {
        let (input, mapping) = preprocess(
            &grey_frame(1920, 1080, 255),
            None,
            false,
            &layout(ModelArchitecture::YoloDetect),
        );
        assert_eq!(mapping.content, [0.0, 140.0, 640.0, 500.0]);
        let grey = 114.0 / 255.0;
        for channel in 0..3 {
            let at = |y: usize| input[(channel * 640 + y) * 640 + 320];
            assert_eq!([at(139), at(140), at(499), at(500)], [grey, 1.0, 1.0, grey]);
        }
    }

    #[test]
    fn rtdetr_input_is_stretched_without_padding() {
        let (input, mapping) = preprocess(
            &grey_frame(1920, 1080, 255),
            None,
            false,
            &layout(ModelArchitecture::RtDetr),
        );
        assert_eq!(mapping.content, [0.0, 0.0, 640.0, 640.0]);
        assert!(input.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn preprocessing_keeps_rgb_channel_order() {
        let frame = RgbFrame::new(2, 2, [255, 0, 51].repeat(4)).unwrap();
        let (input, _) = preprocess(&frame, None, false, &layout(ModelArchitecture::RtDetr));
        let plane = 640 * 640;
        assert_eq!([input[0], input[plane], input[2 * plane]], [1.0, 0.0, 0.2]);
    }

    #[test]
    fn crop_boxes_map_back_to_the_full_frame() {
        let crop = RectNorm {
            name: "crop".into(),
            x1: 0.5,
            y1: 0.25,
            x2: 1.0,
            y2: 0.75,
        };
        // The crop is 960x540: 16:9, letterboxed into rows 140..500.
        for (architecture, box_px) in [
            (ModelArchitecture::YoloDetect, [160.0, 230.0, 320.0, 410.0]),
            (ModelArchitecture::RtDetr, [160.0, 160.0, 320.0, 480.0]),
        ] {
            let (_, mapping) = preprocess(
                &grey_frame(1920, 1080, 9),
                Some(&crop),
                false,
                &layout(architecture),
            );
            assert_close(mapping.to_frame(box_px), [0.625, 0.375, 0.75, 0.625]);
        }
    }

    #[test]
    fn boxes_are_clipped_to_image_content() {
        let mapping = InputMapping {
            content: [0.0, 140.0, 640.0, 500.0],
            crop: [0.0, 0.0, 1.0, 1.0],
        };
        let clipped = mapping.clip_to_content([-5.0, 100.0, 64.0, 176.0]).unwrap();
        assert_close(mapping.to_frame(clipped), [0.0, 0.0, 0.1, 0.1]);
        assert_eq!(mapping.clip_to_content([10.0, 10.0, 50.0, 100.0]), None);
        assert_eq!(mapping.clip_to_content([f64::NAN; 4]), None);
    }

    #[test]
    fn rtdetr_decoding_keeps_confident_cats_only() {
        let output = Tensor {
            shape: vec![1, 4, 6],
            data: [
                [0.5, 0.5, 0.2, 0.4, 0.30, 15.0],
                [0.5, 0.5, 0.2, 0.4, 0.95, 0.0],
                [0.5, 0.5, 0.2, 0.4, 0.10, 15.0],
                [0.2, 0.2, 0.2, 0.2, 0.90, 15.0],
            ]
            .concat(),
        };
        let mapping = InputMapping {
            content: [0.0, 0.0, 640.0, 640.0],
            crop: [0.0, 0.0, 1.0, 1.0],
        };
        let cats = layout(ModelArchitecture::RtDetr).decode(&[output], &mapping, 0.15);
        assert_eq!(cats.len(), 2);
        assert!((cats[0].confidence - 0.9).abs() < 1e-6);
        assert_eq!((cats[0].class_id, cats[0].label.as_str()), (15, "cat"));
        assert!(cats[1].xyxy_norm[0] > 0.39 && cats[1].xyxy_norm[3] < 0.71);
    }

    #[test]
    fn yolo_decoding_requires_cat_to_be_the_best_class_and_suppresses_duplicates() {
        let output = yolo_output(
            84,
            &[
                yolo_box(100.0, 200.0, 50.0, 60.0, &[(15, 0.8)]),
                yolo_box(102.0, 201.0, 50.0, 60.0, &[(15, 0.7)]),
                yolo_box(400.0, 300.0, 50.0, 60.0, &[(15, 0.4), (16, 0.5)]),
                yolo_box(500.0, 300.0, 50.0, 60.0, &[(15, 0.6)]),
                yolo_box(300.0, 300.0, 50.0, 60.0, &[(15, 0.1)]),
            ],
        );
        let kept = suppress_overlaps(decode_yolo(&output, 0, CAT_CLASS, 0.15));
        let confidences: Vec<f32> = kept.iter().map(|c| c.confidence as f32).collect();
        assert_eq!(confidences, [0.8, 0.6]);
        assert_close(kept[0].xyxy, [75.0, 170.0, 125.0, 230.0]);
    }

    #[test]
    fn segmentation_masks_follow_the_prototypes_within_the_box() {
        // One coefficient; the prototype is positive in its left half (input x < 320).
        let coefficients = 1;
        let mut column = yolo_box(320.0, 320.0, 200.0, 100.0, &[(15, 0.9)]);
        column.push((84, 2.0));
        let prototype = (0..160 * 160)
            .map(|i| if i % 160 < 80 { 1.0 } else { -1.0 })
            .collect();
        let outputs = [
            yolo_output(84 + coefficients, &[column]),
            Tensor {
                shape: vec![1, coefficients, 160, 160],
                data: prototype,
            },
        ];
        let layout = layout(ModelArchitecture::YoloSegment);
        layout.check_outputs(&outputs).unwrap();
        let mapping = InputMapping {
            content: [0.0, 140.0, 640.0, 500.0],
            crop: [0.0, 0.0, 1.0, 1.0],
        };
        let cats = layout.decode(&outputs, &mapping, 0.15);
        let mask = cats[0].seg_mask.as_ref().unwrap();
        assert_eq!((mask.width, mask.height), (200, 100));
        assert_eq!(mask.data.len(), 200 * 100);
        for row in mask.data.as_chunks::<200>().0 {
            assert!(row[..100].iter().all(|&v| v == 255));
            assert!(row[100..].iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn person_masks_are_context_only_and_support_is_per_cat() {
        let column = |x, y, w, h, class, score| {
            let mut values = yolo_box(x, y, w, h, &[(class, score)]);
            values.push((84, 1.0));
            values
        };
        let outputs = [
            yolo_output(
                85,
                &[
                    column(150., 320., 120., 160., CAT_CLASS, 0.85),
                    column(440., 320., 120., 160., CAT_CLASS, 0.7),
                    // High IoU with the first cat. Class-agnostic NMS would drop it.
                    column(150., 345., 140., 210., PERSON_CLASS, 0.9),
                    column(440., 345., 140., 210., PERSON_CLASS, 0.25),
                ],
            ),
            Tensor {
                shape: vec![1, 1, 2, 2],
                data: vec![1.; 4],
            },
        ];
        let mapping = InputMapping {
            content: [0., 140., 640., 500.],
            crop: [0.04, 0.24, 1., 0.98],
        };
        let mut layout = layout(ModelArchitecture::YoloSegment);
        let cats = layout.decode(&outputs, &mapping, 0.15);
        assert_eq!(cats.len(), 2);
        assert!(cats[0].person_supported);
        assert!(!cats[1].person_supported);
        layout.has_person_masks = false;
        assert!(!layout.decode(&outputs, &mapping, 0.15)[0].person_supported);
    }

    #[test]
    fn support_requires_a_broad_continuous_person_below_the_actual_fur() {
        let mut cat = VisionSegMask {
            width: 10,
            height: 10,
            data: vec![255; 100],
        };
        // The visible cat ends at y=0.6. Its box extends farther down.
        cat.data[50..].fill(0);
        let bbox = [0.25, 0.5, 0.75, 0.7];
        let person = |bounds| PersonMask {
            bounds,
            mask: VisionSegMask {
                width: 10,
                height: 10,
                data: vec![255; 100],
            },
        };
        let supported = |people: &[PersonMask]| supported_by_person(bbox, &cat, people);
        assert!(supported(&[person([0.25, 0.6, 0.75, 0.9])]));
        assert!(!supported(&[person([0.25, 0.63, 0.75, 0.9])])); // desk gap
        assert!(!supported(&[person([0.25, 0.6, 0.75, 0.64])])); // wrist
        let mut wrist_and_lap = person([0.25, 0.6, 0.75, 0.8]);
        wrist_and_lap.mask.data[10..20].fill(0); // desk between wrist and lap
        assert!(!supported(&[wrist_and_lap]));
        assert!(!supported(&[
            person([0.25, 0.6, 0.5, 0.9]),
            person([0.5, 0.6, 0.75, 0.9])
        ]));
        let mut partial = person([0.25, 0.6, 0.75, 0.9]);
        for row in partial.mask.data.as_chunks_mut::<10>().0 {
            row[..3].fill(0);
        }
        assert!(!supported(&[partial]));
        // A raised shoulder should not count against the supported lower half.
        for row in &mut cat.data.as_chunks_mut::<10>().0[2..5] {
            row[..5].fill(0);
        }
        assert!(supported_by_person(
            bbox,
            &cat,
            &[person([0.5, 0.6, 0.75, 0.9])]
        ));
        cat.data.fill(0);
        assert!(!supported_by_person(
            bbox,
            &cat,
            &[person([0., 0., 1., 1.])]
        ));
    }

    #[test]
    fn low_light_lift_only_touches_dark_images() {
        let ramp = |top: u8| -> Vec<u8> { (0..=top).flat_map(|v| [v; 3]).collect() };
        let mean = |rgb: &[u8]| rgb.iter().map(|&v| f64::from(v)).sum::<f64>() / rgb.len() as f64;

        let mut dark = ramp(60);
        brighten_dark_image(&mut dark);
        assert!(mean(&dark) > 90.0);
        assert!(dark.is_sorted(), "tone order must be preserved");

        let mut bright = ramp(255);
        brighten_dark_image(&mut bright);
        assert_eq!(bright, ramp(255));

        let mut black = vec![0; 300];
        brighten_dark_image(&mut black);
        assert_eq!(black, vec![0; 300]);
    }

    fn models_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
    }

    fn spec(weights: &str, device: &str) -> ModelSpec {
        ModelSpec {
            name: weights.trim_end_matches(".onnx").into(),
            weights: weights.into(),
            device: device.into(),
            imgsz: 640,
            min_confidence: 0.15,
            enabled: true,
        }
    }

    #[test]
    fn detector_can_move_to_an_inference_thread() {
        fn assert_send<T: Send>() {}
        assert_send::<OnnxCatDetector>();
    }

    #[test]
    fn missing_model_is_reported() {
        let result = OnnxCatDetector::load(&spec("absent.onnx", "cpu"), &models_dir());
        assert!(matches!(result, Err(VisionError::ModelNotFound(_))));
    }

    #[test]
    fn explicit_gpu_never_falls_back_to_cpu() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("broken.onnx"), b"not a model").unwrap();
        for device in ["directml", "cuda"] {
            let result = OnnxCatDetector::load(&spec("broken.onnx", device), dir.path());
            assert!(matches!(
                result,
                Err(VisionError::DirectMlUnavailable { .. })
            ));
        }
    }

    /// Run a real export on a synthetic frame; skipped where the (git-ignored) weights are absent.
    fn exercise_real_model(weights: &str, device: &str, architecture: ModelArchitecture) {
        if !models_dir().join(weights).is_file() {
            eprintln!("skipping: {weights} is not present");
            return;
        }
        let loading = Instant::now();
        let mut detector = match OnnxCatDetector::load(&spec(weights, device), &models_dir()) {
            Err(error @ VisionError::DirectMlUnavailable { .. }) => {
                eprintln!("skipping: {error}");
                return;
            }
            result => result.unwrap(),
        };
        let load_ms = loading.elapsed().as_millis();
        assert_eq!(detector.architecture(), architecture);
        let expected = if device == "cpu" {
            Backend::Cpu
        } else {
            Backend::DirectMl
        };
        assert_eq!(detector.backend(), expected);

        let pixels = (0..1920 * 1080).flat_map(|i| [(i % 251) as u8, (i / 1920 % 241) as u8, 90]);
        let frame = RgbFrame::new(1920, 1080, pixels.collect()).unwrap();
        let crop = RectNorm {
            name: "crop".into(),
            x1: 0.04,
            y1: 0.24,
            x2: 1.0,
            y2: 0.98,
        };
        let mut latencies: Vec<f64> = (0..10)
            .map(|i| {
                let output = detector.detect(&frame, Some(&crop), i % 2 == 0).unwrap();
                assert_eq!(output.backend, expected.to_string());
                for cat in &output.detections {
                    assert!(cat.xyxy_norm.iter().all(|v| (0.0..=1.0).contains(v)));
                    assert_eq!(
                        cat.seg_mask.is_some(),
                        architecture == ModelArchitecture::YoloSegment
                    );
                }
                output.latency_ms
            })
            .collect();
        latencies.sort_by(f64::total_cmp);
        println!(
            "{weights} on {expected}: load {load_ms} ms, inference median {:.1} ms, max {:.1} ms",
            latencies[5], latencies[9]
        );
    }

    #[test]
    fn real_rtdetr_runs_on_directml() {
        exercise_real_model("rtdetr-l.onnx", "directml", ModelArchitecture::RtDetr);
    }

    #[test]
    fn real_yolo_segment_runs_on_directml() {
        exercise_real_model(
            "yolo11m-seg.onnx",
            "directml",
            ModelArchitecture::YoloSegment,
        );
    }

    #[test]
    fn real_yolo_segment_runs_on_cpu() {
        exercise_real_model("yolo11m-seg.onnx", "cpu", ModelArchitecture::YoloSegment);
    }
}
