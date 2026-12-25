//! Error type shared by the camera, detector and overlay modules.

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("camera error: {0}")]
    Camera(String),
    #[error("invalid frame: {0}")]
    InvalidFrame(String),
    #[error("model file not found: {}", .0.display())]
    ModelNotFound(PathBuf),
    #[error("unsupported model '{model}': {reason}")]
    UnsupportedModel { model: String, reason: String },
    /// The GPU was requested explicitly, so this is never papered over with a CPU fallback.
    #[error(
        "DirectML (GPU) failed to initialize for model '{model}': {reason}. \
         Refusing silent CPU fallback; set device to 'auto' or 'cpu' to allow CPU inference"
    )]
    DirectMlUnavailable { model: String, reason: String },
    #[error("ONNX Runtime error: {0}")]
    Onnx(#[from] ort::Error),
    #[error("JPEG encoding failed: {0}")]
    Jpeg(#[from] image::ImageError),
}
