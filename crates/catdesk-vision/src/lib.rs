//! Native camera and ONNX Runtime (DirectML/CPU) detection engine for CatDeskDetector.

pub mod camera;
pub mod detector;
pub mod engine;
pub mod error;
pub mod overlay;
mod resample;

pub use camera::{
    CameraSettings, CameraStatus, FrameSource, MockFrameSource, RgbFrame, WebcamCapture,
    frame_mean_luma, monotonic_secs, to_grayscale,
};
pub use detector::{
    Backend, InferenceOutput, ModelArchitecture, OnnxCatDetector, VisionDetection, VisionSegMask,
};
pub use engine::{DetectorEngine, EngineErrors, EngineStatus};
pub use error::VisionError;
pub use overlay::{
    OverlayDetection, OverlayScene, OverlayStatus, encode_jpeg, render_clean, render_overlay,
};
