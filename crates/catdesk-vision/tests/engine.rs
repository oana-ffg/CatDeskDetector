use catdesk_core::config::{DetectorConfig, load_config, save_config};
use catdesk_core::http_client::{HttpRequest, HttpResponse, HttpTransport, TransportError};
use catdesk_core::logger_store::LoggerStore;
use catdesk_core::secrets::{MemorySecretStore, SecretStore};
use catdesk_core::webhook::{DeliveryCallback, NotificationDispatcher, RetryPolicy};
use catdesk_vision::{CameraStatus, DetectorEngine, MockFrameSource, RgbFrame, monotonic_secs};
use std::sync::Arc;
use tempfile::TempDir;

struct NoopTransport;

impl HttpTransport for NoopTransport {
    fn send(&self, _request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        Ok(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: b"{}".to_vec(),
        })
    }
}

struct TestEngine {
    engine: Arc<DetectorEngine>,
    camera: Arc<MockFrameSource>,
    dir: TempDir,
    config_path: std::path::PathBuf,
}

impl TestEngine {
    fn new(mut cfg: DetectorConfig) -> Self {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();

        cfg.camera_width = 640;
        cfg.camera_height = 360;
        let config_path = data_dir.join("config.json");
        save_config(&cfg, &config_path).unwrap();

        let logger = Arc::new(LoggerStore::open(&data_dir).unwrap());
        let secrets: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
        let transport: Arc<dyn HttpTransport> = Arc::new(NoopTransport);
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
            cfg,
            config_path.clone(),
            &models_dir,
            camera.clone(),
            logger,
            dispatcher,
        )
        .unwrap();

        Self {
            engine,
            camera,
            dir,
            config_path,
        }
    }
}

impl Drop for TestEngine {
    fn drop(&mut self) {
        self.engine.stop();
    }
}

#[test]
fn update_zone_and_config_persist_and_track_restart_required() {
    let harness = TestEngine::new(DetectorConfig::default());
    let original_zone = harness.engine.config().desk_polygon;

    // Invalid polygon is rejected and does not modify disk or memory.
    assert!(harness.engine.update_zone(vec![[0.1, 0.1], [0.9, 0.9]]).is_err());
    assert_eq!(harness.engine.config().desk_polygon, original_zone);
    assert_eq!(load_config(&harness.config_path).unwrap().desk_polygon, original_zone);

    // Valid polygon persists without requiring a restart.
    let new_zone = vec![[0.1, 0.4], [0.9, 0.4], [0.9, 0.8], [0.1, 0.8]];
    let saved = harness.engine.update_zone(new_zone.clone()).unwrap();
    assert_eq!(saved.desk_polygon, new_zone);
    assert_eq!(load_config(&harness.config_path).unwrap().desk_polygon, new_zone);
    assert!(!harness.engine.status().restart_required);

    // Changing a camera/model/port field marks restart_required.
    harness
        .engine
        .update_config(|c| c.port = 8788)
        .unwrap();
    assert!(harness.engine.status().restart_required);
    assert_eq!(load_config(&harness.config_path).unwrap().port, 8788);
}

#[test]
fn save_direct_snapshot_enforces_freshness_and_aspect_guard() {
    let cfg = DetectorConfig {
        mask_monitors: true,
        ..Default::default()
    };
    let harness = TestEngine::new(cfg);
    let out = harness.dir.path().join("snap.jpg");

    // No frame yet -> error.
    assert!(harness.engine.save_direct_snapshot(&out, false).is_err());

    // Stale frame (> 10s old) -> refused.
    let mut stale = RgbFrame::new(640, 360, vec![120; 640 * 360 * 3]).unwrap();
    stale.captured_mono_secs = monotonic_secs() - 20.0;
    harness.camera.push_frame(stale);
    let err = harness.engine.save_direct_snapshot(&out, false).unwrap_err();
    assert!(err.contains("stale"), "{err}");
    assert!(!out.exists());

    // Aspect-mismatched frame (4:3 vs configured 16:9) while monitor masking is enabled -> refused.
    let wrong_aspect = RgbFrame::new(640, 480, vec![120; 640 * 480 * 3]).unwrap();
    harness.camera.push_frame(wrong_aspect);
    let err = harness.engine.save_direct_snapshot(&out, true).unwrap_err();
    assert!(err.contains("aspect"), "{err}");
    assert!(!out.exists());

    // Fresh 16:9 frame -> writes a valid JPEG at the frame's dimensions.
    let fresh = RgbFrame::new(640, 360, vec![120; 640 * 360 * 3]).unwrap();
    harness.camera.push_frame(fresh);
    let (w, h) = harness.engine.save_direct_snapshot(&out, true).unwrap();
    assert_eq!((w, h), (640, 360));
    let bytes = std::fs::read(&out).unwrap();
    assert!(bytes.starts_with(&[0xFF, 0xD8]), "expected JPEG SOI header");
}

#[test]
fn live_jpeg_enforces_monitor_mask_aspect_guard() {
    let harness = TestEngine::new(DetectorConfig::default());
    let wrong_aspect = RgbFrame::new(640, 480, vec![80; 640 * 480 * 3]).unwrap();
    harness.camera.push_frame(wrong_aspect);

    // Unmasked preview still renders even on mismatched aspect.
    harness.engine.set_preview_mask(false);
    let jpg = harness.engine.live_jpeg().expect("unmasked JPEG");
    assert!(jpg.starts_with(&[0xFF, 0xD8]));

    // With preview monitor masking enabled, mismatched aspect must not leak unaligned masks.
    harness.engine.set_preview_mask(true);
    assert!(harness.engine.live_jpeg().is_none());

    // Matching 16:9 frame renders normally with masking enabled.
    let matching = RgbFrame::new(640, 360, vec![80; 640 * 360 * 3]).unwrap();
    harness.camera.push_frame(matching);
    let jpg = harness.engine.live_jpeg().expect("masked 16:9 JPEG");
    assert!(jpg.starts_with(&[0xFF, 0xD8]));
}

#[test]
fn pause_and_camera_disconnect_are_reflected_in_status() {
    let harness = TestEngine::new(DetectorConfig::default());
    assert!(!harness.engine.status().paused);

    harness.engine.set_paused(true);
    assert!(harness.engine.status().paused);

    harness.engine.set_paused(false);
    assert!(!harness.engine.status().paused);

    harness.camera.set_status(CameraStatus {
        connected: false,
        last_error: Some("camera unplugged".into()),
        ..CameraStatus::default()
    });
    let st = harness.engine.status();
    assert!(!st.camera.connected);
    assert_eq!(st.camera.last_error.as_deref(), Some("camera unplugged"));
}
