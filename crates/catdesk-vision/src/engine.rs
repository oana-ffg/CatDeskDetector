//! Real-time detection engine tying together webcam capture, ONNX Runtime primary & shadow
//! models, geometric desk evaluation, asymmetric presence state machine, notification
//! dispatch, CatGuard lease refreshes, and calibration logging.

use crate::camera::{
    CameraSettings, CameraStatus, FrameSource, RgbFrame, WebcamCapture, monotonic_secs,
    to_grayscale,
};
use crate::detector::{InferenceOutput, OnnxCatDetector, VisionDetection};
use crate::error::VisionError;
use crate::overlay::{
    OverlayDetection, OverlayScene, OverlayStatus, encode_jpeg, render_clean, render_overlay,
};
use catdesk_core::config::{DetectorConfig, PointNorm, save_config};
use catdesk_core::geometry::{
    DeskMasks, EvaluatedDetection, RawDetection, SegMask, compute_desk_motion_score,
    evaluate_detections, is_aspect_mismatch,
};
use catdesk_core::issue::{ErrorCounts, StatusSummary};
use catdesk_core::logger_store::{
    LoggerStore, ModelComparison, NewComparison, ReviewLabel, SnapshotImages,
};
use catdesk_core::state_machine::{DeskPresenceStateMachine, PresenceState, StateTransition};
use catdesk_core::webhook::NotificationDispatcher;
use chrono::{DateTime, Local, Utc};
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const CAMERA_STALE_ALERT_SECS: f64 = 15.0;
const MANUAL_CAPTURE_MAX_AGE_SECS: f64 = 10.0;
const PRIMARY_ERROR_ALERT_THRESHOLD: u32 = 5;
const SHADOW_ERROR_ALERT_THRESHOLD: u32 = 3;
const MAX_TRANSITION_SHADOW_QUEUE: usize = 8;
const MAX_ROUTINE_SHADOW_QUEUE: usize = 4;
const PREVIEW_MAX_WIDTH: u32 = 1280;
const SNAPSHOT_MAX_WIDTH: u32 = 1280;
const SNAPSHOT_JPEG_QUALITY: u8 = 82;
const PREVIEW_JPEG_QUALITY: u8 = 78;

type SnapshotPair = (Vec<u8>, Vec<u8>);

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected panic".to_string()
    }
}

fn format_frame_time(captured_utc: &str) -> String {
    DateTime::parse_from_rfc3339(captured_utc)
        .map(|dt| dt.with_timezone(&Local).format("%H:%M:%S").to_string())
        .unwrap_or_else(|_| Utc::now().format("%H:%M:%S").to_string())
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineErrors {
    pub engine: Option<String>,
    pub storage: Option<String>,
    pub pushover: Option<String>,
    pub shadow: BTreeMap<String, String>,
    pub webhooks: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CameraStatusJson {
    pub connected: bool,
    pub actual_width: u32,
    pub actual_height: u32,
    pub last_frame_age_secs: Option<f64>,
    pub frames_captured: u64,
    pub reconnect_count: u64,
    pub last_error: Option<String>,
}

impl From<CameraStatus> for CameraStatusJson {
    fn from(s: CameraStatus) -> Self {
        Self {
            connected: s.connected,
            actual_width: s.actual_width,
            actual_height: s.actual_height,
            last_frame_age_secs: s.last_frame_age_secs.map(|v| (v * 100.0).round() / 100.0),
            frames_captured: s.frames_captured,
            reconnect_count: s.reconnect_count,
            last_error: s.last_error,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatus {
    pub state: PresenceState,
    pub paused: bool,
    pub preview_mask_monitors: bool,
    pub seconds_until_clear: Option<f64>,
    pub primary_model: String,
    pub shadow_models: Vec<String>,
    pub backend: String,
    pub effective_fps: f64,
    pub restart_required: bool,
    pub uptime_seconds: u64,
    pub camera: CameraStatusJson,
    pub errors: EngineErrors,
}

struct ShadowJob {
    frame: Arc<RgbFrame>,
    reason: String,
    motion_score: f64,
    primary_state: PresenceState,
    primary_comp: ModelComparison,
    primary_dets: Vec<(VisionDetection, bool)>,
    force_snapshot: bool,
}

struct ShadowQueues {
    transitions: VecDeque<ShadowJob>,
    routine: VecDeque<ShadowJob>,
    closed: bool,
}

struct SharedState {
    config: DetectorConfig,
    masks: Arc<DeskMasks>,
    state_machine: DeskPresenceStateMachine,
    paused: bool,
    preview_mask_monitors: bool,
    restart_required: bool,
    latest_frame: Option<Arc<RgbFrame>>,
    latest_dets: Vec<(VisionDetection, bool)>,
    latest_model_name: String,
    primary_error: Option<String>,
    storage_errors: BTreeMap<String, String>,
    shadow_errors: BTreeMap<String, String>,
    effective_fps: f64,
    error_counts: ErrorCounts,
}

pub struct DetectorEngine {
    config_path: PathBuf,
    config_write_lock: Mutex<()>,
    camera: Arc<dyn FrameSource>,
    logger: Arc<LoggerStore>,
    dispatcher: Arc<NotificationDispatcher>,
    primary: Option<Arc<Mutex<OnnxCatDetector>>>,
    primary_name: String,
    primary_device: String,
    primary_backend: String,
    shadows: Arc<Vec<(String, String, Mutex<OnnxCatDetector>)>>,
    shared: Arc<RwLock<SharedState>>,
    shadow_queue: Arc<(Mutex<ShadowQueues>, Condvar)>,
    stop_flag: Arc<AtomicBool>,
    started_at: Instant,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl DetectorEngine {
    /// Start the production engine using the real Windows webcam and ONNX models in `models_dir`.
    ///
    /// If the primary ONNX model fails to load (for example, missing file), the engine still
    /// starts in a degraded `Unknown` state with a visible error banner and alert so the user
    /// can inspect/fix configuration rather than having the tray app exit silently.
    pub fn start_live(
        config: DetectorConfig,
        config_path: PathBuf,
        models_dir: &Path,
        logger: Arc<LoggerStore>,
        dispatcher: Arc<NotificationDispatcher>,
    ) -> Result<Arc<Self>, VisionError> {
        let camera = Arc::new(WebcamCapture::start(CameraSettings::from(&config))?);
        Self::start_with_camera(config, config_path, models_dir, camera, logger, dispatcher)
    }

    /// Start the engine with any `FrameSource` (real webcam or `MockFrameSource` for tests).
    pub fn start_with_camera(
        config: DetectorConfig,
        config_path: PathBuf,
        models_dir: &Path,
        camera: Arc<dyn FrameSource>,
        logger: Arc<LoggerStore>,
        dispatcher: Arc<NotificationDispatcher>,
    ) -> Result<Arc<Self>, VisionError> {
        let primary_name = config.primary_model.name.clone();
        let primary_device = config.primary_model.device.clone();

        let (primary, primary_backend, init_primary_error) =
            match OnnxCatDetector::load(&config.primary_model, models_dir) {
                Ok(det) => {
                    let backend = det.backend().to_string();
                    (Some(Arc::new(Mutex::new(det))), backend, None)
                }
                Err(err) => {
                    tracing::error!(model = primary_name, %err, "Primary model failed to load; starting in degraded error state");
                    (None, "Unavailable".to_string(), Some(err.to_string()))
                }
            };

        let mut loaded_shadows = Vec::new();
        let mut init_shadow_errors = BTreeMap::new();
        for spec in &config.shadow_models {
            if !spec.enabled {
                continue;
            }
            match OnnxCatDetector::load(spec, models_dir) {
                Ok(det) => {
                    loaded_shadows.push((spec.name.clone(), spec.device.clone(), Mutex::new(det)));
                }
                Err(err) => {
                    tracing::error!(model = spec.name, %err, "Failed to load shadow model");
                    init_shadow_errors.insert(spec.name.clone(), err.to_string());
                }
            }
        }

        let masks = Arc::new(DeskMasks::from_config(
            &config,
            config.camera_width,
            config.camera_height,
        ));
        let mut state_machine = DeskPresenceStateMachine::new(
            config.enter_confidence,
            config.stay_confidence,
            config.enter_confirm_frames,
            config.exit_clear_seconds,
            config.target_fps,
        );
        if init_primary_error.is_some() {
            let _ = state_machine.mark_unknown(monotonic_secs());
        }

        let shared = Arc::new(RwLock::new(SharedState {
            preview_mask_monitors: config.mask_monitors,
            config,
            masks,
            state_machine,
            paused: false,
            restart_required: false,
            latest_frame: None,
            latest_dets: Vec::new(),
            latest_model_name: primary_name.clone(),
            primary_error: init_primary_error.clone(),
            storage_errors: BTreeMap::new(),
            shadow_errors: init_shadow_errors,
            effective_fps: 0.0,
            error_counts: ErrorCounts::default(),
        }));

        if let Some(msg) = init_primary_error {
            dispatcher.send_system_error_alert(
                "primary_model_load",
                "CatDeskDetector Model Load Error",
                &format!("Primary model '{primary_name}' could not be loaded: {msg}"),
            );
        }

        let engine = Arc::new(Self {
            config_path,
            config_write_lock: Mutex::new(()),
            camera,
            logger,
            dispatcher,
            primary,
            primary_name,
            primary_device,
            primary_backend,
            shadows: Arc::new(loaded_shadows),
            shared,
            shadow_queue: Arc::new((
                Mutex::new(ShadowQueues {
                    transitions: VecDeque::new(),
                    routine: VecDeque::new(),
                    closed: false,
                }),
                Condvar::new(),
            )),
            stop_flag: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
            threads: Mutex::new(Vec::new()),
        });

        let eng_primary = Arc::clone(&engine);
        let t_primary = thread::Builder::new()
            .name("catdesk-primary".into())
            .spawn(move || eng_primary.primary_loop())
            .map_err(|e| VisionError::Camera(format!("spawn primary loop: {e}")))?;

        let eng_shadow = Arc::clone(&engine);
        let t_shadow = thread::Builder::new()
            .name("catdesk-shadow".into())
            .spawn(move || eng_shadow.shadow_loop())
            .map_err(|e| VisionError::Camera(format!("spawn shadow loop: {e}")))?;

        if let Ok(mut threads) = engine.threads.lock() {
            threads.push(t_primary);
            threads.push(t_shadow);
        }

        Ok(engine)
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let (lock, cv) = &*self.shadow_queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
        cv.notify_all();
        drop(q);
        if let Ok(mut threads) = self.threads.lock() {
            for handle in threads.drain(..) {
                let _ = handle.join();
            }
        }
    }

    pub fn config(&self) -> DetectorConfig {
        self.shared
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .config
            .clone()
    }

    pub fn logger(&self) -> &Arc<LoggerStore> {
        &self.logger
    }

    pub fn dispatcher(&self) -> &Arc<NotificationDispatcher> {
        &self.dispatcher
    }

    pub fn record_notification_error(&self) {
        let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
        st.error_counts.notification += 1;
    }

    pub fn set_paused(&self, paused: bool) {
        let transition = {
            let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
            st.paused = paused;
            if paused {
                st.state_machine.mark_unknown(monotonic_secs())
            } else {
                None
            }
        };
        if let Some(tr) = transition {
            self.dispatch_and_log_transition(&tr, &[]);
        }
    }

    pub fn set_preview_mask(&self, enabled: bool) {
        self.shared
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .preview_mask_monitors = enabled;
    }

    pub fn update_zone(&self, points: Vec<PointNorm>) -> Result<DetectorConfig, String> {
        self.update_config(|cfg| {
            cfg.desk_polygon = points;
        })
    }

    pub fn update_config<F>(&self, mutate: F) -> Result<DetectorConfig, String>
    where
        F: FnOnce(&mut DetectorConfig),
    {
        self.try_update_config(|cfg| {
            mutate(cfg);
            Ok(())
        })
    }

    /// Atomically serialize read -> fallible mutate -> validate -> build masks -> save -> swap
    /// so concurrent web/CLI/tray updates can never race or clobber each other.
    pub fn try_update_config<F>(&self, mutate: F) -> Result<DetectorConfig, String>
    where
        F: FnOnce(&mut DetectorConfig) -> Result<(), String>,
    {
        self.update_config_then(mutate, |()| Ok(()))
    }

    /// Keep the writer lock through the external change. A failed save must not
    /// touch credentials, and readers see the new config only after both succeed.
    pub fn update_config_then<T>(
        &self,
        mutate: impl FnOnce(&mut DetectorConfig) -> Result<T, String>,
        after_save: impl FnOnce(T) -> Result<(), String>,
    ) -> Result<DetectorConfig, String> {
        let _write_guard = self
            .config_write_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut next = self.config();
        let pending = mutate(&mut next)?;
        next.validate().map_err(|e| e.to_string())?;

        // Build masks before writing to disk so invalid geometry never persists
        let masks = Arc::new(DeskMasks::from_config(
            &next,
            next.camera_width,
            next.camera_height,
        ));
        save_config(&next, &self.config_path).map_err(|e| e.to_string())?;

        if let Err(error) = after_save(pending) {
            // The previous config is still live. Restore it on disk for restarts too.
            if let Err(rollback) = save_config(&self.config(), &self.config_path) {
                let message = format!(
                    "{error}. Restoring the previous configuration failed: {rollback}. Disk and running configuration differ."
                );
                tracing::error!("{message}");
                return Err(message);
            }
            return Err(error);
        }

        self.dispatcher.update_config(next.clone());

        let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
        let restart_needed = next.primary_model != st.config.primary_model
            || next.shadow_models != st.config.shadow_models
            || next.camera_index != st.config.camera_index
            || next.camera_width != st.config.camera_width
            || next.camera_height != st.config.camera_height
            || next.port != st.config.port;
        st.state_machine.update_thresholds(
            next.enter_confidence,
            next.stay_confidence,
            next.enter_confirm_frames,
            next.exit_clear_seconds,
            next.target_fps,
        );
        st.masks = masks;
        st.config = next.clone();
        if restart_needed {
            st.restart_required = true;
        }
        Ok(next)
    }

    pub fn status(&self) -> EngineStatus {
        let cam = self.camera.status();
        let channel_errs = self.dispatcher.channel_errors();
        let pushover_err = channel_errs.get("pushover").cloned();
        let webhook_errs: BTreeMap<String, String> = channel_errs
            .into_iter()
            .filter_map(|(k, v)| k.strip_prefix("webhook:").map(|n| (n.to_owned(), v)))
            .collect();

        let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
        let storage_err = if st.storage_errors.is_empty() {
            None
        } else {
            Some(
                st.storage_errors
                    .iter()
                    .map(|(k, v)| format!("{k}: {v}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        };
        let now_mono = monotonic_secs();
        EngineStatus {
            state: st.state_machine.state(),
            paused: st.paused,
            preview_mask_monitors: st.preview_mask_monitors,
            seconds_until_clear: st.state_machine.seconds_until_clear(now_mono),
            primary_model: self.primary_name.clone(),
            shadow_models: self.shadows.iter().map(|(n, _, _)| n.clone()).collect(),
            backend: self.primary_backend.clone(),
            effective_fps: (st.effective_fps * 10.0).round() / 10.0,
            restart_required: st.restart_required,
            uptime_seconds: self.started_at.elapsed().as_secs(),
            camera: cam.into(),
            errors: EngineErrors {
                engine: st.primary_error.clone(),
                storage: storage_err,
                pushover: pushover_err,
                shadow: st.shadow_errors.clone(),
                webhooks: webhook_errs,
            },
        }
    }

    pub fn status_summary(&self) -> StatusSummary {
        let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
        let mut model_names = vec![self.primary_name.clone()];
        model_names.extend(self.shadows.iter().map(|(n, _, _)| n.clone()));
        StatusSummary {
            backend: self.primary_backend.clone(),
            model_names,
            fps: st.effective_fps,
            uptime_seconds: self.started_at.elapsed().as_secs(),
            state: st.state_machine.state(),
            errors: st.error_counts,
            webhook_count: st.config.webhooks.len(),
        }
    }

    pub fn is_stopping(&self) -> bool {
        self.stop_flag.load(Ordering::Relaxed)
    }

    /// Render the latest live frame with overlays into JPEG bytes for MJPEG streaming.
    pub fn live_jpeg(&self) -> Option<Vec<u8>> {
        let (frame, dets, model_name, cfg, state, paused, mask_monitors) = {
            let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
            let frame = st
                .latest_frame
                .clone()
                .or_else(|| self.camera.latest_frame())?;
            (
                frame,
                st.latest_dets.clone(),
                st.latest_model_name.clone(),
                st.config.clone(),
                st.state_machine.state(),
                st.paused,
                st.preview_mask_monitors,
            )
        };

        if mask_monitors
            && !cfg.privacy_masks.is_empty()
            && is_aspect_mismatch(frame.width, frame.height, cfg.camera_width, cfg.camera_height)
        {
            return None;
        }

        let overlay_dets: Vec<OverlayDetection<'_>> = dets
            .iter()
            .map(|(det, on_desk)| OverlayDetection {
                detection: det,
                model_name: &model_name,
                model_slot: 0,
                on_desk: *on_desk,
            })
            .collect();

        let status = if paused {
            OverlayStatus::Paused
        } else {
            match state {
                PresenceState::CatOnDesk => OverlayStatus::CatOnDesk,
                PresenceState::Clear => OverlayStatus::Clear,
                PresenceState::Unknown => OverlayStatus::Unknown,
            }
        };

        // Use the frame's real capture timestamp so a stalled camera never shows a ticking clock
        let ts = format_frame_time(&frame.captured_utc);
        let scene = OverlayScene {
            desk_polygon: &cfg.desk_polygon,
            extra_zones: &cfg.extra_zones,
            privacy_masks: &cfg.privacy_masks,
            mask_monitors,
            detections: &overlay_dets,
            status,
            timestamp: &ts,
        };

        let rendered = render_overlay(&frame, &scene, Some(PREVIEW_MAX_WIDTH)).ok()?;
        encode_jpeg(&rendered, PREVIEW_JPEG_QUALITY).ok()
    }

    /// Save a fresh camera snapshot to `out_path` (used by `catdesk snapshot --out ...`).
    ///
    /// Respects `cfg.mask_monitors` on both annotated and clean snapshots, and refuses
    /// saving when monitor masking is enabled on a mismatched aspect-ratio frame.
    pub fn save_direct_snapshot(
        &self,
        out_path: &Path,
        annotated: bool,
    ) -> Result<(u32, u32), String> {
        let frame = self
            .camera
            .latest_frame()
            .ok_or_else(|| "No camera frame available yet".to_string())?;
        let age = monotonic_secs() - frame.captured_mono_secs;
        if age > MANUAL_CAPTURE_MAX_AGE_SECS {
            return Err(format!("Camera frame is stale ({age:.1}s old)"));
        }

        let (cfg, dets, model_name, state, paused) = {
            let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
            (
                st.config.clone(),
                st.latest_dets.clone(),
                st.latest_model_name.clone(),
                st.state_machine.state(),
                st.paused,
            )
        };

        if cfg.mask_monitors
            && !cfg.privacy_masks.is_empty()
            && is_aspect_mismatch(frame.width, frame.height, cfg.camera_width, cfg.camera_height)
        {
            return Err(format!(
                "Refusing snapshot: frame aspect {}x{} mismatches configured {}x{} while monitor masking is enabled",
                frame.width, frame.height, cfg.camera_width, cfg.camera_height
            ));
        }

        let out_frame = if annotated {
            let overlay_dets: Vec<OverlayDetection<'_>> = dets
                .iter()
                .map(|(det, on_desk)| OverlayDetection {
                    detection: det,
                    model_name: &model_name,
                    model_slot: 0,
                    on_desk: *on_desk,
                })
                .collect();
            let status = if paused {
                OverlayStatus::Paused
            } else {
                match state {
                    PresenceState::CatOnDesk => OverlayStatus::CatOnDesk,
                    PresenceState::Clear => OverlayStatus::Clear,
                    PresenceState::Unknown => OverlayStatus::Unknown,
                }
            };
            let ts = format_frame_time(&frame.captured_utc);
            let scene = OverlayScene {
                desk_polygon: &cfg.desk_polygon,
                extra_zones: &cfg.extra_zones,
                privacy_masks: &cfg.privacy_masks,
                mask_monitors: cfg.mask_monitors,
                detections: &overlay_dets,
                status,
                timestamp: &ts,
            };
            render_overlay(&frame, &scene, None).map_err(|e| e.to_string())?
        } else if cfg.mask_monitors && !cfg.privacy_masks.is_empty() {
            render_clean(&frame, &cfg.privacy_masks, true, None).map_err(|e| e.to_string())?
        } else {
            (*frame).clone()
        };

        let jpeg = encode_jpeg(&out_frame, 90).map_err(|e| e.to_string())?;
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(out_path, &jpeg).map_err(|e| e.to_string())?;
        Ok((out_frame.width, out_frame.height))
    }

    /// Manual calibration capture ("Log Missed Cat"): reads a fresh frame directly from
    /// the camera, refuses stale frames, runs primary + shadow models, and stores snapshots.
    pub fn manual_capture(
        &self,
        label: ReviewLabel,
        note: String,
    ) -> Result<serde_json::Value, String> {
        let primary_mtx = self
            .primary
            .as_ref()
            .ok_or_else(|| "Primary ONNX model is not loaded".to_string())?;

        let frame = self
            .camera
            .latest_frame()
            .ok_or_else(|| "No camera frame available yet".to_string())?;
        let age = monotonic_secs() - frame.captured_mono_secs;
        if age > MANUAL_CAPTURE_MAX_AGE_SECS {
            return Err(format!("Camera frame is stale ({age:.1}s old)"));
        }

        let (cfg, cached_masks, primary_state) = {
            let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
            let masks = (st.masks.width == frame.width && st.masks.height == frame.height)
                .then(|| Arc::clone(&st.masks));
            (st.config.clone(), masks, st.state_machine.state())
        };
        let masks = cached_masks
            .unwrap_or_else(|| Arc::new(DeskMasks::from_config(&cfg, frame.width, frame.height)));

        let crop = cfg.active_inference_crop();
        let crop_bottom = cfg.inference_crop_bottom();

        let primary_out = {
            let mut det = primary_mtx.lock().unwrap_or_else(|e| e.into_inner());
            det.detect(&frame, crop, cfg.enhance_low_light)
                .map_err(|e| format!("Primary inference failed: {e}"))?
        };
        let (primary_comp, primary_dets) = self.evaluate_output(
            &primary_out,
            &self.primary_device,
            &masks,
            cfg.min_desk_overlap,
            crop_bottom,
        );

        let mut all_models = vec![primary_comp];
        let mut all_overlay_dets: Vec<(String, usize, VisionDetection, bool)> = primary_dets
            .into_iter()
            .map(|(d, on)| (self.primary_name.clone(), 0, d, on))
            .collect();

        for (idx, (sname, sdev, smtx)) in self.shadows.iter().enumerate() {
            let res = {
                let mut det = smtx.lock().unwrap_or_else(|e| e.into_inner());
                det.detect(&frame, crop, cfg.enhance_low_light)
            };
            if let Ok(out) = res {
                let (comp, dets) =
                    self.evaluate_output(&out, sdev, &masks, cfg.min_desk_overlap, crop_bottom);
                all_models.push(comp);
                for (d, on) in dets {
                    all_overlay_dets.push((sname.clone(), idx + 1, d, on));
                }
            }
        }

        let images = self.render_snapshot_pair(&frame, &cfg, &all_overlay_dets, primary_state)?;

        let logged = self
            .logger
            .log_comparison(
                &NewComparison {
                    reason: "manual_capture",
                    motion_score: 0.0,
                    primary_state,
                    models: &all_models,
                    images: images.as_ref().map(|(a, c)| SnapshotImages {
                        annotated: a.as_slice(),
                        clean: c.as_slice(),
                    }),
                    label: Some((label, note)),
                },
                &cfg,
            )
            .map_err(|e| {
                self.record_storage_error("comparison_log", &e.to_string());
                format!("Failed saving manual capture: {e}")
            })?;

        self.clear_storage_error("comparison_log");
        if let Some(prune_err) = logged.prune_error {
            self.record_storage_error("snapshot_prune", &prune_err.to_string());
        } else {
            self.clear_storage_error("snapshot_prune");
        }
        Ok(logged.record)
    }

    fn render_snapshot_pair(
        &self,
        frame: &RgbFrame,
        cfg: &DetectorConfig,
        dets: &[(String, usize, VisionDetection, bool)],
        state: PresenceState,
    ) -> Result<Option<SnapshotPair>, String> {
        if cfg.mask_monitors
            && !cfg.privacy_masks.is_empty()
            && is_aspect_mismatch(frame.width, frame.height, cfg.camera_width, cfg.camera_height)
        {
            return Ok(None);
        }

        let overlay_dets: Vec<OverlayDetection<'_>> = dets
            .iter()
            .map(|(name, slot, d, on)| OverlayDetection {
                detection: d,
                model_name: name,
                model_slot: *slot,
                on_desk: *on,
            })
            .collect();

        let status = match state {
            PresenceState::CatOnDesk => OverlayStatus::CatOnDesk,
            PresenceState::Clear => OverlayStatus::Clear,
            PresenceState::Unknown => OverlayStatus::Unknown,
        };
        let ts = format_frame_time(&frame.captured_utc);

        let annotated_scene = OverlayScene {
            desk_polygon: &cfg.desk_polygon,
            extra_zones: &cfg.extra_zones,
            privacy_masks: &cfg.privacy_masks,
            mask_monitors: cfg.mask_monitors,
            detections: &overlay_dets,
            status,
            timestamp: &ts,
        };
        let annotated_rgb = render_overlay(frame, &annotated_scene, Some(SNAPSHOT_MAX_WIDTH))
            .map_err(|e| e.to_string())?;
        let annotated_jpg =
            encode_jpeg(&annotated_rgb, SNAPSHOT_JPEG_QUALITY).map_err(|e| e.to_string())?;

        let clean_rgb = render_clean(
            frame,
            &cfg.privacy_masks,
            cfg.mask_monitors,
            Some(SNAPSHOT_MAX_WIDTH),
        )
        .map_err(|e| e.to_string())?;
        let clean_jpg =
            encode_jpeg(&clean_rgb, SNAPSHOT_JPEG_QUALITY).map_err(|e| e.to_string())?;

        Ok(Some((annotated_jpg, clean_jpg)))
    }

    fn evaluate_output(
        &self,
        out: &InferenceOutput,
        device: &str,
        masks: &DeskMasks,
        min_overlap: f64,
        crop_bottom: f64,
    ) -> (ModelComparison, Vec<(VisionDetection, bool)>) {
        let raw: Vec<RawDetection> = out
            .detections
            .iter()
            .map(|d| RawDetection {
                xyxy_norm: d.xyxy_norm,
                confidence: d.confidence,
                label: d.label.clone(),
                mask_norm: d.seg_mask.as_ref().map(|m| SegMask {
                    width: m.width,
                    height: m.height,
                    data: m.data.clone(),
                }),
            })
            .collect();

        let evaluated: Vec<EvaluatedDetection> =
            evaluate_detections(&raw, masks, min_overlap, crop_bottom);

        let mut max_desk = 0.0f64;
        let mut max_any = 0.0f64;
        let mut paired = Vec::with_capacity(out.detections.len());

        for (vdet, edet) in out.detections.iter().zip(evaluated.iter()) {
            max_any = max_any.max(edet.confidence);
            if edet.on_desk {
                max_desk = max_desk.max(edet.confidence);
            }
            paired.push((vdet.clone(), edet.on_desk));
        }

        let comp = ModelComparison {
            model_name: out.model_name.clone(),
            device: device.to_string(),
            latency_ms: (out.latency_ms * 100.0).round() / 100.0,
            max_desk_cat_conf: (max_desk * 10_000.0).round() / 10_000.0,
            max_any_cat_conf: (max_any * 10_000.0).round() / 10_000.0,
            cat_detections: evaluated,
            other_detections: Vec::new(),
        };
        (comp, paired)
    }

    fn dispatch_and_log_transition(&self, tr: &StateTransition, zones: &[String]) {
        let event_id = LoggerStore::new_id();
        // Enqueue notifications FIRST so disk-full never drops a cat alert
        self.dispatcher
            .enqueue_transition(&event_id, tr, &self.primary_name, zones);
        match self
            .logger
            .log_transition_event(&event_id, tr, &self.primary_name, zones)
        {
            Ok(()) => self.clear_storage_error("event_log"),
            Err(err) => {
                tracing::error!(%err, "Failed writing transition event to disk");
                self.record_storage_error("event_log", &err.to_string());
            }
        }
    }

    fn record_storage_error(&self, key: &str, msg: &str) {
        {
            let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
            st.storage_errors.insert(key.to_string(), msg.to_string());
            st.error_counts.storage += 1;
        }
        self.dispatcher.send_system_error_alert(
            &format!("storage:{key}"),
            "CatDeskDetector Storage Error",
            &format!("Storage operation '{key}' failed: {msg}"),
        );
    }

    fn clear_storage_error(&self, key: &str) {
        let had = self
            .shared
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .storage_errors
            .remove(key)
            .is_some();
        if had {
            self.dispatcher.clear_system_error_alert(
                &format!("storage:{key}"),
                "CatDeskDetector Storage Recovered",
                &format!("Storage operation '{key}' succeeded again."),
            );
        }
    }

    fn primary_loop(self: Arc<Self>) {
        let mut prev_gray: Option<(u32, u32, Vec<u8>)> = None;
        let mut last_processed_mono: Option<f64> = None;
        let mut last_shadow_enqueue: Option<f64> = None;
        let mut consecutive_primary_errors: u32 = 0;
        let mut primary_panic_active = false;
        let mut camera_alert_active = false;
        let start_mono = monotonic_secs();
        let mut fps_window_start = Instant::now();
        let mut fps_window_frames: u64 = 0;

        while !self.stop_flag.load(Ordering::Relaxed) {
            let loop_start = Instant::now();
            let cfg = self.config();
            let period = Duration::from_secs_f64((1.0 / cfg.target_fps.max(0.2)).clamp(0.03, 5.0));

            let iteration = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let Some(primary_mtx) = self.primary.as_ref() else {
                    return;
                };

                if self.shared.read().unwrap_or_else(|e| e.into_inner()).paused {
                    let tr = self
                        .shared
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .state_machine
                        .mark_unknown(monotonic_secs());
                    if let Some(tr) = tr {
                        self.dispatch_and_log_transition(&tr, &[]);
                    }
                    return;
                }

                let now_mono = monotonic_secs();
                let maybe_frame = self.camera.latest_frame();
                let cam_age = maybe_frame
                    .as_ref()
                    .map(|f| now_mono - f.captured_mono_secs)
                    .unwrap_or_else(|| now_mono - start_mono);

                if maybe_frame.is_none() || cam_age > CAMERA_STALE_ALERT_SECS {
                    let tr = self
                        .shared
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .state_machine
                        .mark_unknown(now_mono);
                    if let Some(tr) = tr {
                        self.dispatch_and_log_transition(&tr, &[]);
                    }
                    if cam_age > CAMERA_STALE_ALERT_SECS {
                        camera_alert_active = true;
                        self.shared
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .error_counts
                            .camera += 1;
                        self.dispatcher.send_system_error_alert(
                            "camera",
                            "CatDeskDetector Camera Offline",
                            &format!(
                                "No fresh webcam frames for {:.0}s. Detection state is UNKNOWN.",
                                cam_age
                            ),
                        );
                    }
                    return;
                }

                if camera_alert_active {
                    camera_alert_active = false;
                    self.dispatcher.clear_system_error_alert(
                        "camera",
                        "CatDeskDetector Camera Recovered",
                        "Webcam frames resumed normally.",
                    );
                }

                let frame = maybe_frame.unwrap();
                // Never double-count the exact same camera frame across ticks!
                if last_processed_mono.is_some_and(|prev| (frame.captured_mono_secs - prev).abs() < 1e-6)
                {
                    return;
                }
                last_processed_mono = Some(frame.captured_mono_secs);

                let cached_masks = {
                    let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
                    (st.masks.width == frame.width && st.masks.height == frame.height)
                        .then(|| Arc::clone(&st.masks))
                };
                let masks = cached_masks.unwrap_or_else(|| {
                    Arc::new(DeskMasks::from_config(&cfg, frame.width, frame.height))
                });

                let curr_gray = to_grayscale(&frame);
                let motion_score = match &prev_gray {
                    Some((pw, ph, pg)) if *pw == frame.width && *ph == frame.height => {
                        compute_desk_motion_score(
                            pg,
                            &curr_gray,
                            frame.width,
                            frame.height,
                            &masks.motion_mask,
                        )
                    }
                    _ => 1.0,
                };
                prev_gray = Some((frame.width, frame.height, curr_gray));

                let crop = cfg.active_inference_crop();
                let crop_bottom = cfg.inference_crop_bottom();

                let infer_res = {
                    let mut det = primary_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    det.detect(&frame, crop, cfg.enhance_low_light)
                };

                let out = match infer_res {
                    Ok(out) => {
                        if consecutive_primary_errors > 0 || primary_panic_active {
                            consecutive_primary_errors = 0;
                            self.shared
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .primary_error = None;
                            self.dispatcher.clear_system_error_alert(
                                "primary_inference",
                                "CatDeskDetector Inference Recovered",
                                "Primary ONNX model inference resumed normally.",
                            );
                            if primary_panic_active {
                                primary_panic_active = false;
                                self.dispatcher.clear_system_error_alert(
                                    "primary_loop_panic",
                                    "CatDeskDetector Loop Recovered",
                                    "Detection loop resumed normally.",
                                );
                            }
                        }
                        out
                    }
                    Err(err) => {
                        consecutive_primary_errors += 1;
                        let msg = format!("Primary model failed: {err}");
                        tracing::error!(%err, consecutive_primary_errors, "Primary inference error");
                        let tr = {
                            let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
                            st.primary_error = Some(msg.clone());
                            st.error_counts.inference += 1;
                            st.state_machine.mark_unknown(monotonic_secs())
                        };
                        if let Some(tr) = tr {
                            self.dispatch_and_log_transition(&tr, &[]);
                        }
                        if consecutive_primary_errors >= PRIMARY_ERROR_ALERT_THRESHOLD {
                            self.dispatcher.send_system_error_alert(
                                "primary_inference",
                                "CatDeskDetector Inference Error",
                                &msg,
                            );
                        }
                        return;
                    }
                };

                let (primary_comp, primary_dets) = self.evaluate_output(
                    &out,
                    &self.primary_device,
                    &masks,
                    cfg.min_desk_overlap,
                    crop_bottom,
                );

                let active_zones: Vec<String> = {
                    let mut z = Vec::new();
                    for ed in &primary_comp.cat_detections {
                        for zn in &ed.zones {
                            if !z.contains(zn) {
                                z.push(zn.clone());
                            }
                        }
                    }
                    z
                };

                let (transition, current_state, is_paused_now) = {
                    let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
                    if st.paused {
                        (None, st.state_machine.state(), true)
                    } else {
                        let tr = st
                            .state_machine
                            .step(primary_comp.max_desk_cat_conf, monotonic_secs());
                        let cur = st.state_machine.state();
                        st.latest_frame = Some(Arc::clone(&frame));
                        st.latest_dets = primary_dets.clone();
                        (tr, cur, false)
                    }
                };

                if is_paused_now {
                    return;
                }

                if let Some(tr) = &transition {
                    self.dispatch_and_log_transition(tr, &active_zones);
                }

                if current_state == PresenceState::CatOnDesk {
                    self.dispatcher.refresh_catguard_leases();
                }

                let is_transition = transition.is_some();
                let should_shadow = is_transition
                    || (last_shadow_enqueue
                        .is_none_or(|prev| (now_mono - prev) >= cfg.shadow_eval_min_interval_seconds)
                        && (motion_score >= cfg.motion_threshold
                            || primary_comp.max_any_cat_conf >= 0.15
                            || current_state == PresenceState::CatOnDesk));

                if should_shadow {
                    if !is_transition {
                        last_shadow_enqueue = Some(now_mono);
                    }
                    let reason = transition
                        .as_ref()
                        .map(|t| t.event.clone())
                        .unwrap_or_else(|| {
                            if current_state == PresenceState::CatOnDesk {
                                "steady_cat".into()
                            } else if primary_comp.max_any_cat_conf >= 0.15 {
                                "cat_candidate".into()
                            } else {
                                "motion".into()
                            }
                        });
                    self.enqueue_shadow(
                        ShadowJob {
                            frame: Arc::clone(&frame),
                            reason,
                            motion_score,
                            primary_state: current_state,
                            primary_comp,
                            primary_dets,
                            force_snapshot: is_transition,
                        },
                        is_transition,
                    );
                }

                fps_window_frames += 1;
                let elapsed = fps_window_start.elapsed().as_secs_f64();
                if elapsed >= 2.0 {
                    let fps = fps_window_frames as f64 / elapsed;
                    self.shared
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .effective_fps = fps;
                    fps_window_start = Instant::now();
                    fps_window_frames = 0;
                }
            }));

            if let Err(panic_val) = iteration {
                let msg = format!("Detection loop panicked: {}", panic_message(&*panic_val));
                tracing::error!("{msg}");
                primary_panic_active = true;
                let tr = {
                    let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
                    st.primary_error = Some(msg.clone());
                    st.error_counts.inference += 1;
                    st.state_machine.mark_unknown(monotonic_secs())
                };
                if let Some(tr) = tr {
                    self.dispatch_and_log_transition(&tr, &[]);
                }
                self.dispatcher.send_system_error_alert(
                    "primary_loop_panic",
                    "CatDeskDetector Loop Error",
                    &msg,
                );
                thread::sleep(Duration::from_secs(1));
            }

            let spent = loop_start.elapsed();
            if spent < period {
                thread::sleep(period - spent);
            }
        }
    }

    fn enqueue_shadow(&self, job: ShadowJob, is_transition: bool) {
        let (lock, cv) = &*self.shadow_queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return;
        }
        if is_transition {
            if q.transitions.len() >= MAX_TRANSITION_SHADOW_QUEUE {
                q.transitions.pop_front();
            }
            q.transitions.push_back(job);
        } else {
            if q.routine.len() >= MAX_ROUTINE_SHADOW_QUEUE {
                q.routine.pop_front();
            }
            q.routine.push_back(job);
        }
        cv.notify_one();
    }

    fn shadow_loop(self: Arc<Self>) {
        let mut cooldowns = SnapshotCooldowns::default();
        let mut last_verdict_sig: Option<Vec<bool>> = None;
        let mut shadow_err_counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut shadow_panic_active = false;

        loop {
            let job = {
                let (lock, cv) = &*self.shadow_queue;
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                while q.transitions.is_empty() && q.routine.is_empty() && !q.closed {
                    q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                if let Some(j) = q.transitions.pop_front() {
                    j
                } else if let Some(j) = q.routine.pop_front() {
                    j
                } else if q.closed {
                    break;
                } else {
                    continue;
                }
            };

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let (cfg, cached_masks) = {
                    let st = self.shared.read().unwrap_or_else(|e| e.into_inner());
                    let masks = (st.masks.width == job.frame.width
                        && st.masks.height == job.frame.height)
                        .then(|| Arc::clone(&st.masks));
                    (st.config.clone(), masks)
                };
                let masks = cached_masks.unwrap_or_else(|| {
                    Arc::new(DeskMasks::from_config(
                        &cfg,
                        job.frame.width,
                        job.frame.height,
                    ))
                });
                let crop = cfg.active_inference_crop();
                let crop_bottom = cfg.inference_crop_bottom();

                let mut all_models = vec![job.primary_comp.clone()];
                let mut overlay_dets: Vec<(String, usize, VisionDetection, bool)> = job
                    .primary_dets
                    .iter()
                    .map(|(d, on)| (self.primary_name.clone(), 0, d.clone(), *on))
                    .collect();

                for (idx, (sname, sdev, smtx)) in self.shadows.iter().enumerate() {
                    let res = {
                        let mut det = smtx.lock().unwrap_or_else(|e| e.into_inner());
                        det.detect(&job.frame, crop, cfg.enhance_low_light)
                    };
                    match res {
                        Ok(out) => {
                            if shadow_err_counts.remove(sname).is_some() {
                                self.shared
                                    .write()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .shadow_errors
                                    .remove(sname);
                                self.dispatcher.clear_system_error_alert(
                                    &format!("shadow:{sname}"),
                                    "CatDeskDetector Shadow Model Recovered",
                                    &format!("Shadow model '{sname}' recovered."),
                                );
                            }
                            let (comp, dets) = self.evaluate_output(
                                &out,
                                sdev,
                                &masks,
                                cfg.min_desk_overlap,
                                crop_bottom,
                            );
                            all_models.push(comp);
                            for (d, on) in dets {
                                overlay_dets.push((sname.clone(), idx + 1, d, on));
                            }
                        }
                        Err(err) => {
                            let count = shadow_err_counts.entry(sname.clone()).or_insert(0);
                            *count += 1;
                            let msg = err.to_string();
                            {
                                let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
                                st.shadow_errors.insert(sname.clone(), msg.clone());
                                st.error_counts.inference += 1;
                            }
                            if *count >= SHADOW_ERROR_ALERT_THRESHOLD {
                                self.dispatcher.send_system_error_alert(
                                    &format!("shadow:{sname}"),
                                    "CatDeskDetector Shadow Model Error",
                                    &format!("Shadow model '{sname}' failed: {msg}"),
                                );
                            }
                        }
                    }
                }

                let now = monotonic_secs();
                let hits: Vec<bool> = all_models
                    .iter()
                    .map(|m| m.max_desk_cat_conf >= cfg.enter_confidence)
                    .collect();
                let any_hit = hits.iter().any(|&h| h);
                let any_desk_suspect = all_models.iter().any(|m| m.max_desk_cat_conf >= 0.15);
                let disagreement = any_hit && hits.iter().any(|&h| !h);
                let verdict_unchanged = last_verdict_sig.as_ref() == Some(&hits);

                let save_snapshot = cooldowns.should_save(
                    job.force_snapshot,
                    job.primary_state,
                    verdict_unchanged,
                    disagreement,
                    any_desk_suspect,
                    now,
                    &cfg,
                );

                let reason = if job.force_snapshot {
                    job.reason.as_str()
                } else if job.primary_state == PresenceState::CatOnDesk && verdict_unchanged {
                    "steady_heartbeat"
                } else if disagreement {
                    "disagreement"
                } else {
                    job.reason.as_str()
                };

                let images = if save_snapshot {
                    match self.render_snapshot_pair(
                        &job.frame,
                        &cfg,
                        &overlay_dets,
                        job.primary_state,
                    ) {
                        Ok(imgs) => {
                            cooldowns.record(now, disagreement, job.primary_state);
                            imgs
                        }
                        Err(err) => {
                            tracing::error!(%err, "Snapshot encode failed");
                            None
                        }
                    }
                } else {
                    None
                };

                last_verdict_sig = Some(hits);

                if save_snapshot || any_desk_suspect || job.force_snapshot {
                    match self.logger.log_comparison(
                        &NewComparison {
                            reason,
                            motion_score: job.motion_score,
                            primary_state: job.primary_state,
                            models: &all_models,
                            images: images.as_ref().map(|(a, c)| SnapshotImages {
                                annotated: a.as_slice(),
                                clean: c.as_slice(),
                            }),
                            label: None,
                        },
                        &cfg,
                    ) {
                        Ok(logged) => {
                            self.clear_storage_error("comparison_log");
                            if let Some(prune_err) = logged.prune_error {
                                self.record_storage_error("snapshot_prune", &prune_err.to_string());
                            } else {
                                self.clear_storage_error("snapshot_prune");
                            }
                        }
                        Err(err) => {
                            self.record_storage_error("comparison_log", &err.to_string());
                        }
                    }
                }

                if shadow_panic_active {
                    shadow_panic_active = false;
                    self.shared
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .shadow_errors
                        .remove("worker");
                    self.dispatcher.clear_system_error_alert(
                        "shadow_worker_panic",
                        "CatDeskDetector Shadow Worker Recovered",
                        "Shadow comparison worker resumed normally.",
                    );
                }
            }));

            if let Err(panic_val) = res {
                let msg = format!("Shadow worker panicked: {}", panic_message(&*panic_val));
                tracing::error!("{msg}");
                shadow_panic_active = true;
                {
                    let mut st = self.shared.write().unwrap_or_else(|e| e.into_inner());
                    st.shadow_errors.insert("worker".into(), msg.clone());
                    st.error_counts.inference += 1;
                }
                self.dispatcher.send_system_error_alert(
                    "shadow_worker_panic",
                    "CatDeskDetector Shadow Worker Error",
                    &msg,
                );
            }
        }
    }
}

#[derive(Default)]
struct SnapshotCooldowns {
    last_snapshot: Option<f64>,
    last_disagreement: Option<f64>,
    last_steady: Option<f64>,
}

impl SnapshotCooldowns {
    #[allow(clippy::too_many_arguments)]
    fn should_save(
        &self,
        force_snapshot: bool,
        primary_state: PresenceState,
        verdict_unchanged: bool,
        disagreement: bool,
        any_suspect: bool,
        now: f64,
        cfg: &DetectorConfig,
    ) -> bool {
        if force_snapshot {
            true
        } else if primary_state == PresenceState::CatOnDesk && verdict_unchanged {
            self.last_steady
                .is_none_or(|t| now - t >= cfg.steady_cat_heartbeat_seconds)
        } else if disagreement {
            self.last_disagreement
                .is_none_or(|t| now - t >= cfg.disagreement_cooldown_seconds)
        } else if any_suspect {
            self.last_snapshot
                .is_none_or(|t| now - t >= cfg.snapshot_cooldown_seconds)
        } else {
            false
        }
    }

    fn record(&mut self, now: f64, disagreement: bool, primary_state: PresenceState) {
        self.last_snapshot = Some(now);
        if disagreement {
            self.last_disagreement = Some(now);
        }
        if primary_state == PresenceState::CatOnDesk {
            self.last_steady = Some(now);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::MockFrameSource;
    use catdesk_core::config::{RectNorm, save_config};
    use catdesk_core::http_client::{HttpRequest, HttpResponse, HttpTransport, TransportError};
    use catdesk_core::secrets::{MemorySecretStore, SecretStore};
    use catdesk_core::webhook::{DeliveryCallback, RetryPolicy};
    use tempfile::TempDir;

    struct DummyTransport;
    impl HttpTransport for DummyTransport {
        fn send(&self, _request: &HttpRequest) -> Result<HttpResponse, TransportError> {
            Ok(HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: b"{}".to_vec(),
            })
        }
    }

    #[test]
    fn snapshot_cooldowns_allow_first_capture_right_after_startup() {
        let cfg = DetectorConfig::default();
        let mut cooldowns = SnapshotCooldowns::default();

        // Immediately after startup (t = 1.0s < 20s/30s cooldowns), first suspect or disagreement saves.
        assert!(cooldowns.should_save(false, PresenceState::Clear, false, true, true, 1.0, &cfg));
        assert!(cooldowns.should_save(false, PresenceState::Clear, false, false, true, 1.0, &cfg));

        cooldowns.record(1.0, true, PresenceState::Clear);
        // Within cooldown window -> suppressed.
        assert!(!cooldowns.should_save(false, PresenceState::Clear, false, true, true, 10.0, &cfg));
        assert!(!cooldowns.should_save(false, PresenceState::Clear, false, false, true, 20.0, &cfg));
        // Once elapsed -> allowed again.
        assert!(cooldowns.should_save(false, PresenceState::Clear, false, true, true, 21.0, &cfg));
        assert!(cooldowns.should_save(false, PresenceState::Clear, false, false, true, 31.0, &cfg));
    }

    #[test]
    fn clean_snapshots_mask_monitors_without_stamping_status_badge() {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();

        let cfg = DetectorConfig {
            camera_width: 640,
            camera_height: 360,
            mask_monitors: true,
            privacy_masks: vec![RectNorm {
                name: "screen".into(),
                x1: 0.5,
                y1: 0.5,
                x2: 0.9,
                y2: 0.9,
            }],
            ..DetectorConfig::default()
        };
        let cfg_path = data_dir.join("config.json");
        save_config(&cfg, &cfg_path).unwrap();

        let logger = Arc::new(LoggerStore::open(&data_dir).unwrap());
        let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
        let transport: Arc<dyn HttpTransport> = Arc::new(DummyTransport);
        let on_delivery: DeliveryCallback = Arc::new(|_, _| {});
        let dispatcher = Arc::new(NotificationDispatcher::new(
            cfg.clone(),
            secrets,
            transport,
            RetryPolicy::default(),
            on_delivery,
        ));
        let camera = Arc::new(MockFrameSource::new());
        let engine = DetectorEngine::start_with_camera(
            cfg.clone(),
            cfg_path,
            &models_dir,
            camera.clone(),
            logger,
            dispatcher,
        )
        .unwrap();

        let frame = RgbFrame::new(640, 360, vec![100; 640 * 360 * 3]).unwrap();
        camera.push_frame(frame.clone());

        // 1. save_direct_snapshot(annotated = false) must mask monitors without a status badge.
        let out = dir.path().join("clean.jpg");
        engine.save_direct_snapshot(&out, false).unwrap();
        let decoded = image::load_from_memory(&std::fs::read(&out).unwrap())
            .unwrap()
            .to_rgb8();
        let masked_px = decoded.get_pixel(450, 250).0;
        assert!(
            masked_px.iter().all(|&c| c < 40),
            "expected privacy-masked dark pixel, got {masked_px:?}"
        );
        for y in 6..24 {
            for x in 6..60 {
                let px = decoded.get_pixel(x, y).0;
                assert!(
                    px.iter().all(|&c| c.abs_diff(100) <= 8),
                    "unexpected badge pixel {px:?} at ({x}, {y}) in save_direct_snapshot"
                );
            }
        }

        // 2. render_snapshot_pair clean JPEG must also have no badge even during CatOnDesk,
        //    while its annotated pair DOES render the red CAT ON DESK badge.
        let (annot_jpg, clean_jpg) = engine
            .render_snapshot_pair(&frame, &cfg, &[], PresenceState::CatOnDesk)
            .unwrap()
            .unwrap();
        let clean_img = image::load_from_memory(&clean_jpg).unwrap().to_rgb8();
        assert!(clean_img.get_pixel(450, 250).0.iter().all(|&c| c < 40));
        for y in 6..24 {
            for x in 6..60 {
                let px = clean_img.get_pixel(x, y).0;
                assert!(
                    px.iter().all(|&c| c.abs_diff(100) <= 8),
                    "unexpected badge pixel {px:?} at ({x}, {y}) in render_snapshot_pair clean"
                );
            }
        }
        let annot_img = image::load_from_memory(&annot_jpg).unwrap().to_rgb8();
        let badge_px = annot_img.get_pixel(7, 7).0;
        assert!(
            badge_px[0] > 180 && badge_px[1] < 100,
            "expected red CAT ON DESK badge in annotated snapshot, got {badge_px:?}"
        );

        engine.stop();
    }
}
