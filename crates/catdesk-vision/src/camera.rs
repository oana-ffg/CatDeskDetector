//! Webcam capture on a background thread, exposing only the most recent decoded frame.

use crate::error::VisionError;
use catdesk_core::config::DetectorConfig;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
};
use nokhwa::{Buffer, Camera};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Webcams often deliver black frames while auto-exposure settles after opening.
const MAX_WARMUP_DISCARDS: u32 = 8;
const WARMUP_DARK_LUMA: f64 = 2.0;
/// A single corrupt MJPEG frame is routine; this many failures in a row means the device is gone.
const MAX_CONSECUTIVE_FAILURES: u32 = 5;
const READ_RETRY_DELAY: Duration = Duration::from_millis(50);
const INITIAL_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(10);
/// A blocked driver read looks connected, so frame age decides whether the camera is really alive.
const STALE_AFTER_SECS: f64 = 5.0;
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);
/// Normalized zones and privacy masks only line up when the aspect ratio matches the configured one.
const ASPECT_TOLERANCE: f64 = 0.08;
const PREFERRED_MAX_CAMERA_FPS: u32 = 30;

static PROCESS_CLOCK: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Seconds on the process-wide monotonic clock used by [`RgbFrame::captured_mono_secs`].
pub fn monotonic_secs() -> f64 {
    PROCESS_CLOCK.elapsed().as_secs_f64()
}

#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB888, `width * height * 3` bytes.
    pub data: Vec<u8>,
    pub captured_mono_secs: f64,
    /// RFC 3339 UTC timestamp with millisecond precision.
    pub captured_utc: String,
}

impl RgbFrame {
    /// Wrap pixels captured just now.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, VisionError> {
        let frame = Self {
            width,
            height,
            data,
            captured_mono_secs: monotonic_secs(),
            captured_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        };
        frame.validate()?;
        Ok(frame)
    }

    fn pixels(&self) -> &[[u8; 3]] {
        self.data.as_chunks().0
    }

    /// The fields are public, so consumers that index into `data` check the invariant first.
    pub(crate) fn validate(&self) -> Result<(), VisionError> {
        let expected = self.width as usize * self.height as usize * 3;
        if expected == 0 || self.data.len() != expected {
            return Err(VisionError::InvalidFrame(format!(
                "{}x{} RGB frame needs {expected} (non-zero) bytes, got {}",
                self.width,
                self.height,
                self.data.len()
            )));
        }
        Ok(())
    }
}

/// BT.601 luma in 8-bit fixed point (the weights sum to 256).
pub(crate) fn luma([r, g, b]: [u8; 3]) -> u8 {
    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8) as u8
}

/// Mean luminance in `[0, 255]`; an empty frame counts as black.
pub fn frame_mean_luma(frame: &RgbFrame) -> f64 {
    let pixels = frame.pixels();
    if pixels.is_empty() {
        return 0.0;
    }
    let total: u64 = pixels.iter().map(|&p| u64::from(luma(p))).sum();
    total as f64 / pixels.len() as f64
}

pub fn to_grayscale(frame: &RgbFrame) -> Vec<u8> {
    frame.pixels().iter().copied().map(luma).collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraSettings {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    /// Upper bound on decoded frames per second. The device is always drained at its native rate
    /// so frames stay fresh, but skipping 1080p MJPEG decodes saves most of the CPU cost.
    pub max_decode_fps: f64,
}

impl From<&DetectorConfig> for CameraSettings {
    fn from(config: &DetectorConfig) -> Self {
        Self {
            index: config.camera_index,
            width: config.camera_width,
            height: config.camera_height,
            // Twice the consumer rate keeps the newest frame at most half a tick old.
            max_decode_fps: config.target_fps * 2.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CameraStatus {
    /// True only while frames are actually arriving.
    pub connected: bool,
    pub actual_width: u32,
    pub actual_height: u32,
    pub last_frame_age_secs: Option<f64>,
    pub frames_captured: u64,
    pub reconnect_count: u64,
    /// Also set while connected if the delivered aspect ratio does not match the configured one.
    pub last_error: Option<String>,
}

/// Supplies the most recent frame, so the engine can run without camera hardware in tests.
pub trait FrameSource: Send + Sync {
    /// The newest frame, which may be old after a disconnect: check its age or [`Self::status`].
    fn latest_frame(&self) -> Option<Arc<RgbFrame>>;
    fn status(&self) -> CameraStatus;
}

#[derive(Default)]
struct CaptureState {
    latest: Option<Arc<RgbFrame>>,
    /// `last_frame_age_secs` is left empty here and computed when a status is requested.
    status: CameraStatus,
}

#[derive(Default)]
struct Shared {
    state: Mutex<CaptureState>,
    stop: AtomicBool,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, CaptureState> {
        self.state.lock().expect("camera state lock poisoned")
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Sleep on the capture thread, waking early when shutdown unparks it.
    fn pause(&self, duration: Duration) {
        let deadline = Instant::now() + duration;
        while !self.stopping() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return;
            }
            thread::park_timeout(remaining);
        }
    }

    fn publish(&self, frame: RgbFrame, settings: &CameraSettings) {
        let warning = aspect_warning(&frame, settings);
        let mut state = self.state();
        let status = &mut state.status;
        if !status.connected && status.frames_captured > 0 {
            status.reconnect_count += 1;
        }
        status.connected = true;
        status.actual_width = frame.width;
        status.actual_height = frame.height;
        status.frames_captured += 1;
        status.last_error = warning;
        state.latest = Some(Arc::new(frame));
    }

    fn mark_disconnected(&self, error: &VisionError) {
        let message = error.to_string();
        let mut state = self.state();
        // An absent camera is retried every few seconds; log each distinct problem once.
        if state.status.last_error.as_ref() != Some(&message) {
            tracing::warn!(error = message, "webcam unavailable; will retry");
        }
        state.status.connected = false;
        state.status.last_error = Some(message);
    }
}

fn aspect_warning(frame: &RgbFrame, settings: &CameraSettings) -> Option<String> {
    let actual = f64::from(frame.width) / f64::from(frame.height);
    let expected = f64::from(settings.width) / f64::from(settings.height);
    ((actual - expected).abs() > ASPECT_TOLERANCE).then(|| {
        format!(
            "camera aspect ratio mismatch: {}x{} delivered, {}x{} configured; \
             zones and privacy masks may be misaligned",
            frame.width, frame.height, settings.width, settings.height
        )
    })
}

/// Captures from a local webcam until dropped, reconnecting whenever the device goes away.
pub struct WebcamCapture {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl WebcamCapture {
    /// Start capturing. An absent or busy camera is reported through [`FrameSource::status`]
    /// and retried, not returned as an error.
    pub fn start(settings: CameraSettings) -> Result<Self, VisionError> {
        Self::spawn(settings, |settings| {
            // Dropped after the device, so this thread's COM apartment outlives every camera handle.
            let session = media_foundation::ThreadSession::start()?;
            Ok(NokhwaDevice {
                camera: open_camera(settings)?,
                _session: session,
            })
        })
    }

    fn spawn<D: CaptureDevice>(
        settings: CameraSettings,
        open: impl Fn(&CameraSettings) -> Result<D, VisionError> + Send + 'static,
    ) -> Result<Self, VisionError> {
        if settings.width == 0 || settings.height == 0 {
            return Err(VisionError::Camera(
                "requested resolution must be non-zero".into(),
            ));
        }
        if !settings.max_decode_fps.is_finite() || settings.max_decode_fps <= 0.0 {
            return Err(VisionError::Camera(
                "max_decode_fps must be positive".into(),
            ));
        }
        let shared = Arc::new(Shared::default());
        let thread = thread::Builder::new()
            .name("webcam-capture".into())
            .spawn({
                let shared = Arc::clone(&shared);
                move || capture_until_stopped(&shared, &settings, open)
            })
            .map_err(|e| VisionError::Camera(format!("cannot start capture thread: {e}")))?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }
}

impl FrameSource for WebcamCapture {
    fn latest_frame(&self) -> Option<Arc<RgbFrame>> {
        self.shared.state().latest.clone()
    }

    fn status(&self) -> CameraStatus {
        let state = self.shared.state();
        let mut status = state.status.clone();
        status.last_frame_age_secs = state
            .latest
            .as_ref()
            .map(|f| (monotonic_secs() - f.captured_mono_secs).max(0.0));
        drop(state);

        if self.thread.as_ref().is_none_or(JoinHandle::is_finished) {
            status.connected = false;
            status.last_error = Some("webcam capture thread stopped unexpectedly".into());
        } else if status.connected
            && let Some(age) = status
                .last_frame_age_secs
                .filter(|age| *age > STALE_AFTER_SECS)
        {
            status.connected = false;
            status.last_error = Some(format!("webcam stalled: no frame for {age:.1}s"));
        }
        status
    }
}

impl Drop for WebcamCapture {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        let Some(thread) = self.thread.take() else {
            return;
        };
        thread.thread().unpark();
        // A hung driver can block a Media Foundation read forever; don't hang the app with it.
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        while !thread.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        if !thread.is_finished() {
            tracing::error!(
                "webcam driver did not return within {SHUTDOWN_TIMEOUT:?}; abandoning capture thread"
            );
        } else if thread.join().is_err() {
            tracing::error!("webcam capture thread panicked");
        }
    }
}

/// Decoded pixels with their dimensions.
type RgbImage = (u32, u32, Vec<u8>);

/// The hardware boundary of the capture loop.
trait CaptureDevice {
    /// Block for the next frame. `Ok(None)` means it was drained without decoding.
    fn read(&mut self, decode: bool) -> Result<Option<RgbImage>, VisionError>;
}

fn capture_until_stopped<D: CaptureDevice>(
    shared: &Shared,
    settings: &CameraSettings,
    open: impl Fn(&CameraSettings) -> Result<D, VisionError>,
) {
    let mut backoff = INITIAL_BACKOFF;
    while !shared.stopping() {
        let result = open(settings).and_then(|mut device| {
            stream_frames(shared, settings, &mut device, || backoff = INITIAL_BACKOFF)
        });
        if let Err(error) = result {
            shared.mark_disconnected(&error);
            shared.pause(backoff);
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }
}

/// Publish frames until shutdown (`Ok`) or until the device stops delivering (`Err`).
fn stream_frames(
    shared: &Shared,
    settings: &CameraSettings,
    device: &mut impl CaptureDevice,
    mut on_healthy: impl FnMut(),
) -> Result<(), VisionError> {
    let decode_interval = Duration::from_secs_f64(1.0 / settings.max_decode_fps);
    let mut last_published: Option<Instant> = None;
    let mut warmup_discards_left = MAX_WARMUP_DISCARDS;
    let mut consecutive_failures = 0;

    while !shared.stopping() {
        let decode = last_published.is_none_or(|at| at.elapsed() >= decode_interval);
        let frame = match device.read(decode).and_then(|image| {
            image
                .map(|(width, height, data)| RgbFrame::new(width, height, data))
                .transpose()
        }) {
            Ok(Some(frame)) => frame,
            Ok(None) => continue,
            Err(error) => {
                consecutive_failures += 1;
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
                    return Err(error);
                }
                tracing::debug!(%error, "dropped a webcam frame");
                shared.pause(READ_RETRY_DELAY);
                continue;
            }
        };
        consecutive_failures = 0;

        if warmup_discards_left > 0 {
            if frame_mean_luma(&frame) < WARMUP_DARK_LUMA {
                warmup_discards_left -= 1;
                continue;
            }
            warmup_discards_left = 0;
        }
        last_published = Some(Instant::now());
        shared.publish(frame, settings);
        on_healthy();
    }
    Ok(())
}

struct NokhwaDevice {
    // Declared first so it is released while the session is still alive.
    camera: Camera,
    _session: media_foundation::ThreadSession,
}

impl CaptureDevice for NokhwaDevice {
    fn read(&mut self, decode: bool) -> Result<Option<RgbImage>, VisionError> {
        if !decode {
            self.camera.frame_raw().map_err(camera_error)?;
            return Ok(None);
        }
        let buffer = self.camera.frame().map_err(camera_error)?;
        decode_rgb(&buffer).map(Some)
    }
}

fn camera_error(error: impl std::fmt::Display) -> VisionError {
    VisionError::Camera(error.to_string())
}

fn decode_rgb(buffer: &Buffer) -> Result<RgbImage, VisionError> {
    // mozjpeg reports corrupt input by unwinding, which must not take down the capture thread.
    let image = catch_unwind(AssertUnwindSafe(|| buffer.decode_image::<RgbFormat>()))
        .map_err(|_| VisionError::Camera("corrupt MJPEG frame".into()))?
        .map_err(camera_error)?;
    Ok((image.width(), image.height(), image.into_raw()))
}

fn open_camera(settings: &CameraSettings) -> Result<Camera, VisionError> {
    // Formats can only be listed on an open device: accept any first, then pick the best.
    let any_format = RequestedFormat::new::<RgbFormat>(RequestedFormatType::None);
    let mut camera = Camera::with_backend(
        CameraIndex::Index(settings.index),
        any_format,
        ApiBackend::MediaFoundation,
    )
    .map_err(|e| {
        VisionError::Camera(format!(
            "cannot open camera {} (is another app using it?): {e}",
            settings.index
        ))
    })?;
    let formats = camera.compatible_camera_formats().map_err(camera_error)?;
    let format = select_format(&formats, settings.width, settings.height)
        .ok_or_else(|| VisionError::Camera("camera offers no usable colour format".into()))?;
    camera
        .set_camera_requset(RequestedFormat::new::<RgbFormat>(
            RequestedFormatType::Exact(format),
        ))
        .map_err(camera_error)?;
    camera.open_stream().map_err(camera_error)?;
    tracing::info!(%format, "opened webcam {}", settings.index);
    Ok(camera)
}

/// Best format for the requested size: matching aspect ratio, then nearest resolution, then MJPEG
/// (raw formats saturate USB at 1080p), then the highest frame rate up to 30 fps.
fn select_format(formats: &[CameraFormat], width: u32, height: u32) -> Option<CameraFormat> {
    let requested_aspect = f64::from(width) / f64::from(height);
    formats
        .iter()
        .filter(|f| f.width() > 0 && f.height() > 0 && f.format() != FrameFormat::GRAY)
        .min_by_key(|f| {
            let aspect = f64::from(f.width()) / f64::from(f.height());
            let size_error = (i64::from(f.width()) - i64::from(width)).abs()
                + (i64::from(f.height()) - i64::from(height)).abs();
            (
                (aspect - requested_aspect).abs() > ASPECT_TOLERANCE,
                size_error,
                f.format() != FrameFormat::MJPEG,
                f.frame_rate() > PREFERRED_MAX_CAMERA_FPS,
                f.frame_rate().abs_diff(PREFERRED_MAX_CAMERA_FPS),
            )
        })
        .copied()
}

mod media_foundation {
    //! nokhwa initializes COM once per process, on whichever thread opens a camera first, and tears
    //! COM and Media Foundation down before releasing its own source reader. Holding a reference to
    //! both for as long as a device is open makes capture threads independent of each other.

    use crate::error::VisionError;
    use std::ffi::c_void;
    use std::marker::PhantomData;

    // Must be the apartment nokhwa asks for, or its own CoInitializeEx fails.
    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const COINIT_DISABLE_OLE1DDE: u32 = 0x4;
    const MF_VERSION: u32 = 0x0002_0070;
    const MFSTARTUP_NOSOCKET: u32 = 0x1;

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *const c_void, flags: u32) -> i32;
        fn CoUninitialize();
    }

    #[link(name = "mfplat")]
    unsafe extern "system" {
        fn MFStartup(version: u32, flags: u32) -> i32;
        fn MFShutdown() -> i32;
    }

    pub struct ThreadSession {
        /// COM apartments belong to one thread, so the session must not move to another.
        _not_send: PhantomData<*const ()>,
    }

    impl ThreadSession {
        pub fn start() -> Result<Self, VisionError> {
            // SAFETY: plain Win32 calls; each success is balanced exactly once, here or in `drop`.
            unsafe {
                check(
                    "CoInitializeEx",
                    CoInitializeEx(
                        std::ptr::null(),
                        COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE,
                    ),
                )?;
                if let Err(error) = check("MFStartup", MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)) {
                    CoUninitialize();
                    return Err(error);
                }
            }
            Ok(Self {
                _not_send: PhantomData,
            })
        }
    }

    impl Drop for ThreadSession {
        fn drop(&mut self) {
            // SAFETY: balances the successful calls in `start` on the same thread.
            unsafe {
                if let Err(error) = check("MFShutdown", MFShutdown()) {
                    tracing::warn!(%error, "Media Foundation shutdown failed");
                }
                CoUninitialize();
            }
        }
    }

    fn check(call: &str, hresult: i32) -> Result<(), VisionError> {
        if hresult < 0 {
            return Err(VisionError::Camera(format!(
                "{call} failed: HRESULT {hresult:#010x}"
            )));
        }
        Ok(())
    }
}

/// In-memory [`FrameSource`] for deterministic tests.
#[derive(Default)]
pub struct MockFrameSource {
    state: Mutex<CaptureState>,
}

impl MockFrameSource {
    pub fn new() -> Self {
        Self::default()
    }

    fn state(&self) -> MutexGuard<'_, CaptureState> {
        self.state.lock().expect("mock frame source lock poisoned")
    }

    /// Deliver a frame, as if the camera had just captured it.
    pub fn push_frame(&self, frame: RgbFrame) {
        let mut state = self.state();
        state.status.connected = true;
        state.status.actual_width = frame.width;
        state.status.actual_height = frame.height;
        state.status.frames_captured += 1;
        state.latest = Some(Arc::new(frame));
    }

    /// Override the reported status, for example to simulate a disconnect.
    pub fn set_status(&self, status: CameraStatus) {
        self.state().status = status;
    }
}

impl FrameSource for MockFrameSource {
    fn latest_frame(&self) -> Option<Arc<RgbFrame>> {
        self.state().latest.clone()
    }

    /// Exactly what the test set up; ages are not derived from the clock.
    fn status(&self) -> CameraStatus {
        self.state().status.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nokhwa::utils::Resolution;
    use std::collections::VecDeque;

    enum Read {
        Grey(u8),
        Fail,
    }

    /// Plays a script, then either fails forever (unplugged) or keeps repeating a bright frame.
    struct ScriptedDevice {
        script: VecDeque<Read>,
        then_unplugged: bool,
    }

    impl CaptureDevice for ScriptedDevice {
        fn read(&mut self, decode: bool) -> Result<Option<RgbImage>, VisionError> {
            thread::sleep(Duration::from_millis(1));
            let next = self.script.pop_front().unwrap_or(if self.then_unplugged {
                Read::Fail
            } else {
                Read::Grey(200)
            });
            match next {
                Read::Fail => Err(VisionError::Camera("unplugged".into())),
                Read::Grey(_) if !decode => Ok(None),
                Read::Grey(level) => Ok(Some((16, 9, vec![level; 16 * 9 * 3]))),
            }
        }
    }

    fn settings(max_decode_fps: f64) -> CameraSettings {
        CameraSettings {
            index: 0,
            width: 1920,
            height: 1080,
            max_decode_fps,
        }
    }

    /// Each open consumes one script; once they run out, devices stream bright frames.
    fn scripted_capture(scripts: Vec<Vec<Read>>, max_decode_fps: f64) -> WebcamCapture {
        let scripts = Mutex::new(VecDeque::from(scripts));
        WebcamCapture::spawn(settings(max_decode_fps), move |_| {
            let script = scripts.lock().unwrap().pop_front();
            Ok(ScriptedDevice {
                then_unplugged: script.is_some(),
                script: script.unwrap_or_default().into(),
            })
        })
        .unwrap()
    }

    fn wait_until(capture: &WebcamCapture, done: impl Fn(&CameraStatus) -> bool) -> CameraStatus {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let status = capture.status();
            if done(&status) {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "timed out, last status: {status:?}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn luma_and_grayscale() {
        let frame = RgbFrame::new(2, 1, vec![255, 255, 255, 0, 0, 0]).unwrap();
        assert_eq!(to_grayscale(&frame), [255, 0]);
        assert_eq!(frame_mean_luma(&frame), 127.5);
        assert_eq!(luma([0, 255, 0]), 149);
    }

    #[test]
    fn frame_rejects_wrong_buffer_length() {
        assert!(RgbFrame::new(2, 2, vec![0; 11]).is_err());
        assert!(RgbFrame::new(0, 0, Vec::new()).is_err());
    }

    #[test]
    fn dark_warmup_frames_are_discarded() {
        let shared = Shared::default();
        let mut device = ScriptedDevice {
            script: [Read::Grey(0), Read::Grey(1), Read::Grey(90)].into(),
            then_unplugged: true,
        };
        assert!(stream_frames(&shared, &settings(1000.0), &mut device, || ()).is_err());
        assert_eq!(shared.state().status.frames_captured, 1);
        assert_eq!(shared.state().latest.as_ref().unwrap().data[0], 90);
    }

    #[test]
    fn a_genuinely_dark_room_is_accepted_after_warmup() {
        let shared = Shared::default();
        let mut device = ScriptedDevice {
            script: (0..MAX_WARMUP_DISCARDS + 1)
                .map(|_| Read::Grey(0))
                .collect(),
            then_unplugged: true,
        };
        assert!(stream_frames(&shared, &settings(1000.0), &mut device, || ()).is_err());
        assert_eq!(shared.state().status.frames_captured, 1);
    }

    #[test]
    fn reconnects_after_unplug_and_reports_it() {
        let capture = scripted_capture(vec![vec![Read::Grey(100)]], 1000.0);
        let down = wait_until(&capture, |s| s.frames_captured > 0 && !s.connected);
        assert_eq!(down.last_error.as_deref(), Some("camera error: unplugged"));
        let up = wait_until(&capture, |s| s.connected);
        assert_eq!(up.reconnect_count, 1);
        assert_eq!(up.last_error, None);
        assert_eq!((up.actual_width, up.actual_height), (16, 9));
    }

    #[test]
    fn isolated_read_failures_do_not_reconnect() {
        let shared = Shared::default();
        let mut device = ScriptedDevice {
            script: [
                Read::Fail,
                Read::Fail,
                Read::Grey(100),
                Read::Fail,
                Read::Grey(100),
            ]
            .into(),
            then_unplugged: true,
        };
        assert!(stream_frames(&shared, &settings(1000.0), &mut device, || ()).is_err());
        assert_eq!(shared.state().status.frames_captured, 2);
    }

    #[test]
    fn decoding_is_throttled() {
        let capture = scripted_capture(Vec::new(), 1.0);
        wait_until(&capture, |s| s.frames_captured == 1);
        thread::sleep(Duration::from_millis(100));
        assert_eq!(capture.status().frames_captured, 1);
    }

    #[test]
    fn drop_interrupts_backoff_promptly() {
        let capture = WebcamCapture::spawn(settings(4.0), |_| {
            Err::<ScriptedDevice, _>(VisionError::Camera("no device".into()))
        })
        .unwrap();
        let status = wait_until(&capture, |s| s.last_error.is_some());
        assert!(!status.connected);
        let started = Instant::now();
        drop(capture);
        assert!(started.elapsed() < Duration::from_millis(400));
    }

    #[test]
    fn aspect_mismatch_is_surfaced() {
        let frame = RgbFrame::new(640, 480, vec![0; 640 * 480 * 3]).unwrap();
        assert!(aspect_warning(&frame, &settings(4.0)).is_some());
        let frame = RgbFrame::new(1280, 720, vec![0; 1280 * 720 * 3]).unwrap();
        assert!(aspect_warning(&frame, &settings(4.0)).is_none());
    }

    #[test]
    fn format_selection_prefers_size_then_mjpeg_then_30fps() {
        let format = |w, h, kind, fps| CameraFormat::new(Resolution::new(w, h), kind, fps);
        let formats = [
            format(1920, 1080, FrameFormat::YUYV, 30),
            format(1920, 1080, FrameFormat::MJPEG, 60),
            format(1920, 1080, FrameFormat::MJPEG, 30),
            format(1920, 1080, FrameFormat::MJPEG, 15),
            format(1600, 1200, FrameFormat::MJPEG, 30),
            format(1280, 720, FrameFormat::MJPEG, 30),
        ];
        assert_eq!(select_format(&formats, 1920, 1080), Some(formats[2]));
        assert_eq!(select_format(&formats, 1280, 720), Some(formats[5]));
        // Without a 16:9 mode near the request, a smaller 16:9 one still beats a closer 4:3 one.
        assert_eq!(select_format(&formats[4..], 1920, 1080), Some(formats[5]));
        assert_eq!(select_format(&[], 1920, 1080), None);
    }

    #[test]
    fn corrupt_mjpeg_is_an_error_not_a_panic() {
        let truncated = [0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00];
        for data in [&b"not a jpeg at all"[..], &truncated, &[]] {
            let buffer = Buffer::new(Resolution::new(16, 9), data, FrameFormat::MJPEG);
            assert!(decode_rgb(&buffer).is_err());
        }
    }

    #[test]
    fn media_foundation_session_restarts_on_a_new_thread() {
        for _ in 0..2 {
            thread::spawn(|| media_foundation::ThreadSession::start().map(drop))
                .join()
                .unwrap()
                .unwrap();
        }
    }

    #[test]
    fn mock_source_returns_what_was_pushed() {
        let source = MockFrameSource::new();
        assert!(source.latest_frame().is_none());
        source.push_frame(RgbFrame::new(1, 1, vec![1, 2, 3]).unwrap());
        assert_eq!(source.latest_frame().unwrap().data, [1, 2, 3]);
        assert!(source.status().connected);
        source.set_status(CameraStatus::default());
        assert!(!source.status().connected);
    }

    #[test]
    #[ignore = "opens the real webcam, which may be in use by another process"]
    fn live_camera_smoke() {
        let capture = WebcamCapture::start(settings(8.0)).unwrap();
        let status = wait_until(&capture, |s| s.frames_captured >= 3);
        println!("live camera: {status:?}");
        assert!(status.connected);
    }
}
