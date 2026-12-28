//! Configuration schema, validation, and atomic JSON persistence for CatDeskDetector.

use serde::{Deserialize, Serialize};
use std::fs;
use std::net::UdpSocket;
use std::path::Path;
use thiserror::Error;

pub type PointNorm = [f64; 2];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config validation failed: {0}")]
    Validation(String),
    #[error("I/O error reading/writing config: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid config JSON: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RectNorm {
    pub name: String,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl RectNorm {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let in_range = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
        if !in_range(self.x1) || !in_range(self.y1) || !in_range(self.x2) || !in_range(self.y2) {
            return Err(ConfigError::Validation(format!(
                "RectNorm '{}' coordinates must be within [0.0, 1.0]",
                self.name
            )));
        }
        if self.x1 >= self.x2 || self.y1 >= self.y2 {
            return Err(ConfigError::Validation(format!(
                "RectNorm '{}' requires x1 < x2 and y1 < y2",
                self.name
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneConfig {
    pub name: String,
    pub points: Vec<PointNorm>,
}

impl ZoneConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_polygon(&self.points, &self.name)
    }
}

pub fn validate_polygon(points: &[PointNorm], label: &str) -> Result<(), ConfigError> {
    if points.len() < 3 {
        return Err(ConfigError::Validation(format!(
            "Polygon '{label}' must have at least 3 vertices"
        )));
    }
    for (i, [x, y]) in points.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(x) || !(0.0..=1.0).contains(y)
        {
            return Err(ConfigError::Validation(format!(
                "Polygon '{label}' vertex {i} ({x}, {y}) must be within [0.0, 1.0]"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WebhookKind {
    #[default]
    Generic,
    Catguard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebhookTarget {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub kind: WebhookKind,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_webhook_timeout")]
    pub timeout_seconds: f64,
    #[serde(default = "default_webhook_events")]
    pub events: Vec<String>,
    /// CatGuard `source` identifier (default: `"cat-desk-detector"`).
    #[serde(default = "default_catguard_source")]
    pub source_id: String,
    /// CatGuard lease TTL in seconds (default: 300; refreshed every 120s while active).
    #[serde(default = "default_catguard_ttl")]
    pub ttl_seconds: u32,
    /// Windows Credential Manager target storing the CatGuard shared HMAC secret.
    #[serde(default)]
    pub secret_target: Option<String>,
}

impl WebhookTarget {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty()
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(ConfigError::Validation(format!(
                "Webhook name '{}' must be non-empty ASCII [A-Za-z0-9._-]",
                self.name
            )));
        }
        let parsed = url::Url::parse(&self.url).map_err(|e| {
            ConfigError::Validation(format!("Webhook '{}' invalid URL: {e}", self.name))
        })?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(ConfigError::Validation(format!(
                "Webhook '{}' URL must use http or https",
                self.name
            )));
        }
        if !(0.1..=30.0).contains(&self.timeout_seconds) {
            return Err(ConfigError::Validation(format!(
                "Webhook '{}' timeout_seconds must be within [0.1, 30.0]",
                self.name
            )));
        }
        if self.kind == WebhookKind::Catguard {
            if self.source_id.is_empty()
                || self.source_id.len() > 64
                || !self.source_id.as_bytes()[0].is_ascii_alphanumeric()
                || !self
                    .source_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                return Err(ConfigError::Validation(format!(
                    "CatGuard webhook '{}' source_id '{}' is invalid",
                    self.name, self.source_id
                )));
            }
            if !(1..=86_400).contains(&self.ttl_seconds) {
                return Err(ConfigError::Validation(format!(
                    "CatGuard webhook '{}' ttl_seconds {} must be within [1, 86400]",
                    self.name, self.ttl_seconds
                )));
            }
        }
        if let Some(ref st) = self.secret_target {
            let expected = format!("CatDeskDetector/webhooks/{}", self.name);
            if st != &expected {
                return Err(ConfigError::Validation(format!(
                    "Webhook '{}' secret_target must be omitted or '{expected}'",
                    self.name
                )));
            }
        }
        Ok(())
    }

    pub fn effective_secret_target(&self) -> String {
        self.secret_target
            .clone()
            .unwrap_or_else(|| format!("CatDeskDetector/webhooks/{}", self.name))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub weights: String,
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default = "default_imgsz")]
    pub imgsz: u32,
    #[serde(default = "default_min_conf")]
    pub min_confidence: f64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl ModelSpec {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let w = &self.weights;
        if w.contains('/') || w.contains('\\') || w.contains("..") {
            return Err(ConfigError::Validation(format!(
                "Model weights '{w}' must be a plain filename inside models/"
            )));
        }
        let valid_ext = w.ends_with(".onnx") || w.ends_with(".pt");
        let valid_chars = w
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if !valid_ext || !valid_chars {
            return Err(ConfigError::Validation(format!(
                "Model weights '{w}' must be a plain .onnx filename inside models/"
            )));
        }
        if !matches!(self.device.as_str(), "directml" | "cuda" | "cpu" | "auto") {
            return Err(ConfigError::Validation(format!(
                "Model '{}' device '{}' must be auto, directml, cuda, or cpu",
                self.name, self.device
            )));
        }
        if !(320..=1280).contains(&self.imgsz) {
            return Err(ConfigError::Validation(format!(
                "Model '{}' imgsz {} must be in [320, 1280]",
                self.name, self.imgsz
            )));
        }
        if !(0.05..=0.95).contains(&self.min_confidence) {
            return Err(ConfigError::Validation(format!(
                "Model '{}' min_confidence must be in [0.05, 0.95]",
                self.name
            )));
        }
        Ok(())
    }

    /// Map legacy `.pt` weight names from Python configs to `.onnx`.
    pub fn onnx_filename(&self) -> String {
        if let Some(stem) = self.weights.strip_suffix(".pt") {
            format!("{stem}.onnx")
        } else {
            self.weights.clone()
        }
    }
}

pub fn default_desk_polygon() -> Vec<PointNorm> {
    vec![
        [0.13, 0.48],
        [0.27, 0.475],
        [0.30, 0.54],
        [0.52, 0.55],
        [0.79, 0.60],
        [0.76, 0.72],
        [0.41, 0.71],
        [0.25, 0.64],
        [0.125, 0.59],
    ]
}

pub fn default_privacy_masks() -> Vec<RectNorm> {
    vec![
        RectNorm {
            name: "laptop_screen".into(),
            x1: 0.10,
            y1: 0.27,
            x2: 0.25,
            y2: 0.45,
        },
        RectNorm {
            name: "left_monitor".into(),
            x1: 0.24,
            y1: 0.12,
            x2: 0.56,
            y2: 0.46,
        },
        RectNorm {
            name: "right_monitor".into(),
            x1: 0.57,
            y1: 0.16,
            x2: 0.88,
            y2: 0.55,
        },
    ]
}

pub fn default_inference_crop() -> RectNorm {
    RectNorm {
        name: "desk_band".into(),
        x1: 0.04,
        y1: 0.24,
        x2: 1.0,
        y2: 0.98,
    }
}

pub fn detect_local_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip().to_string();
    if ip.starts_with("127.") {
        None
    } else {
        Some(ip)
    }
}

pub fn default_allowed_hosts() -> Vec<String> {
    let mut hosts = vec!["127.0.0.1".to_string(), "localhost".to_string()];
    if let Ok(name) = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")) {
        let low = name.trim().to_ascii_lowercase();
        if !low.is_empty() {
            for candidate in [low.clone(), format!("{low}.local")] {
                if !hosts.contains(&candidate) {
                    hosts.push(candidate);
                }
            }
        }
    }
    if let Some(ip) = detect_local_lan_ip()
        && !hosts.contains(&ip)
    {
        hosts.push(ip);
    }
    hosts
}

fn default_true() -> bool {
    true
}
fn default_camera_width() -> u32 {
    1920
}
fn default_camera_height() -> u32 {
    1080
}
fn default_target_fps() -> f64 {
    4.0
}
fn default_device() -> String {
    "directml".into()
}
fn default_imgsz() -> u32 {
    640
}
fn default_min_conf() -> f64 {
    0.15
}
fn default_webhook_timeout() -> f64 {
    3.0
}
fn default_webhook_events() -> Vec<String> {
    vec!["cat_on_desk".into(), "cat_off_desk".into()]
}
fn default_catguard_source() -> String {
    "cat-desk-detector".into()
}
fn default_catguard_ttl() -> u32 {
    300
}
fn default_primary_model() -> ModelSpec {
    ModelSpec {
        name: "rtdetr-l".into(),
        weights: "rtdetr-l.onnx".into(),
        device: "directml".into(),
        imgsz: 640,
        min_confidence: 0.15,
        enabled: true,
    }
}
fn default_shadow_models() -> Vec<ModelSpec> {
    vec![ModelSpec {
        name: "yolo11m-seg".into(),
        weights: "yolo11m-seg.onnx".into(),
        device: "directml".into(),
        imgsz: 640,
        min_confidence: 0.15,
        enabled: true,
    }]
}
fn default_enter_conf() -> f64 {
    0.45
}
fn default_stay_conf() -> f64 {
    0.25
}
fn default_enter_frames() -> u32 {
    2
}
fn default_exit_clear_secs() -> f64 {
    6.0
}
fn default_min_overlap() -> f64 {
    0.15
}
fn default_shadow_interval() -> f64 {
    2.0
}
fn default_motion_threshold() -> f64 {
    0.012
}
fn default_snapshot_cooldown() -> f64 {
    30.0
}
fn default_disagreement_cooldown() -> f64 {
    20.0
}
fn default_steady_heartbeat() -> f64 {
    300.0
}
fn default_max_unlabeled() -> usize {
    1500
}
fn default_pushover_target() -> String {
    "CatDeskDetector.Pushover".into()
}
fn default_priority_off() -> i32 {
    -1
}
fn default_host() -> String {
    "127.0.0.1".into()
}
fn default_port() -> u16 {
    8787
}
fn default_auth_target() -> String {
    "CatDeskDetector.WebAuth".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorConfig {
    #[serde(default)]
    pub camera_index: u32,
    #[serde(default = "default_camera_width")]
    pub camera_width: u32,
    #[serde(default = "default_camera_height")]
    pub camera_height: u32,
    #[serde(default = "default_target_fps")]
    pub target_fps: f64,

    #[serde(default = "default_desk_polygon")]
    pub desk_polygon: Vec<PointNorm>,
    #[serde(default)]
    pub extra_zones: Vec<ZoneConfig>,
    #[serde(default = "default_inference_crop")]
    pub inference_crop: RectNorm,
    #[serde(default = "default_true")]
    pub use_inference_crop: bool,
    #[serde(default = "default_privacy_masks")]
    pub privacy_masks: Vec<RectNorm>,
    #[serde(default)]
    pub mask_monitors: bool,
    #[serde(default)]
    pub enhance_low_light: bool,

    #[serde(default = "default_primary_model")]
    pub primary_model: ModelSpec,
    #[serde(default = "default_shadow_models")]
    pub shadow_models: Vec<ModelSpec>,

    #[serde(default = "default_enter_conf")]
    pub enter_confidence: f64,
    #[serde(default = "default_stay_conf")]
    pub stay_confidence: f64,
    #[serde(default = "default_enter_frames")]
    pub enter_confirm_frames: u32,
    #[serde(default = "default_exit_clear_secs")]
    pub exit_clear_seconds: f64,
    #[serde(default = "default_min_overlap")]
    pub min_desk_overlap: f64,

    #[serde(default = "default_shadow_interval")]
    pub shadow_eval_min_interval_seconds: f64,
    #[serde(default = "default_motion_threshold")]
    pub motion_threshold: f64,
    #[serde(default = "default_snapshot_cooldown")]
    pub snapshot_cooldown_seconds: f64,
    #[serde(default = "default_disagreement_cooldown")]
    pub disagreement_cooldown_seconds: f64,
    #[serde(default = "default_steady_heartbeat")]
    pub steady_cat_heartbeat_seconds: f64,
    #[serde(default = "default_max_unlabeled")]
    pub max_unlabeled_snapshots: usize,

    #[serde(default = "default_true")]
    pub pushover_enabled: bool,
    #[serde(default = "default_pushover_target")]
    pub pushover_credential_target: String,
    #[serde(default)]
    pub pushover_priority_on: i32,
    #[serde(default = "default_priority_off")]
    pub pushover_priority_off: i32,
    #[serde(default)]
    pub webhooks: Vec<WebhookTarget>,

    /// Toggle LAN exposure cleanly (`true` -> bind `0.0.0.0`, `false` -> bind `127.0.0.1`).
    #[serde(default)]
    pub lan_enabled: bool,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_allowed_hosts")]
    pub allowed_hosts: Vec<String>,
    #[serde(default = "default_true")]
    pub auth_enabled: bool,
    #[serde(default = "default_auth_target")]
    pub auth_credential_target: String,

    #[serde(default)]
    pub start_at_login: bool,
    #[serde(default = "default_true")]
    pub automatic_updates: bool,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            camera_index: 0,
            camera_width: default_camera_width(),
            camera_height: default_camera_height(),
            target_fps: default_target_fps(),
            desk_polygon: default_desk_polygon(),
            extra_zones: Vec::new(),
            inference_crop: default_inference_crop(),
            use_inference_crop: true,
            privacy_masks: default_privacy_masks(),
            mask_monitors: false,
            enhance_low_light: false,
            primary_model: default_primary_model(),
            shadow_models: default_shadow_models(),
            enter_confidence: default_enter_conf(),
            stay_confidence: default_stay_conf(),
            enter_confirm_frames: default_enter_frames(),
            exit_clear_seconds: default_exit_clear_secs(),
            min_desk_overlap: default_min_overlap(),
            shadow_eval_min_interval_seconds: default_shadow_interval(),
            motion_threshold: default_motion_threshold(),
            snapshot_cooldown_seconds: default_snapshot_cooldown(),
            disagreement_cooldown_seconds: default_disagreement_cooldown(),
            steady_cat_heartbeat_seconds: default_steady_heartbeat(),
            max_unlabeled_snapshots: default_max_unlabeled(),
            pushover_enabled: true,
            pushover_credential_target: default_pushover_target(),
            pushover_priority_on: 0,
            pushover_priority_off: -1,
            webhooks: Vec::new(),
            lan_enabled: false,
            host: default_host(),
            port: default_port(),
            allowed_hosts: default_allowed_hosts(),
            auth_enabled: true,
            auth_credential_target: default_auth_target(),
            start_at_login: false,
            automatic_updates: true,
        }
    }
}

impl DetectorConfig {
    pub fn effective_bind_host(&self) -> &str {
        if self.lan_enabled || self.host == "0.0.0.0" {
            "0.0.0.0"
        } else {
            "127.0.0.1"
        }
    }

    pub fn active_inference_crop(&self) -> Option<&RectNorm> {
        self.use_inference_crop.then_some(&self.inference_crop)
    }

    /// Bottom edge of the active inference area (`inference_crop.y2`, or `1.0` for the full frame).
    pub fn inference_crop_bottom(&self) -> f64 {
        self.active_inference_crop().map_or(1.0, |c| c.y2)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !(320..=7680).contains(&self.camera_width) || !(240..=4320).contains(&self.camera_height)
        {
            return Err(ConfigError::Validation(
                "camera resolution must be between 320x240 and 7680x4320".into(),
            ));
        }
        if !self.target_fps.is_finite() || !(0.2..=30.0).contains(&self.target_fps) {
            return Err(ConfigError::Validation(
                "target_fps must be in [0.2, 30.0]".into(),
            ));
        }
        validate_polygon(&self.desk_polygon, "desk_polygon")?;
        for z in &self.extra_zones {
            z.validate()?;
        }
        self.inference_crop.validate()?;
        for m in &self.privacy_masks {
            m.validate()?;
        }
        self.primary_model.validate()?;
        for sm in &self.shadow_models {
            sm.validate()?;
        }
        if !self.enter_confidence.is_finite()
            || !self.stay_confidence.is_finite()
            || !(0.05..=0.95).contains(&self.enter_confidence)
            || !(0.05..=0.95).contains(&self.stay_confidence)
        {
            return Err(ConfigError::Validation(
                "confidence thresholds must be in [0.05, 0.95]".into(),
            ));
        }
        if self.enter_confirm_frames < 1 || self.enter_confirm_frames > 20 {
            return Err(ConfigError::Validation(
                "enter_confirm_frames must be in [1, 20]".into(),
            ));
        }
        if !self.exit_clear_seconds.is_finite() || !(0.5..=120.0).contains(&self.exit_clear_seconds)
        {
            return Err(ConfigError::Validation(
                "exit_clear_seconds must be in [0.5, 120.0]".into(),
            ));
        }
        if !self.min_desk_overlap.is_finite() || !(0.01..=1.0).contains(&self.min_desk_overlap) {
            return Err(ConfigError::Validation(
                "min_desk_overlap must be in [0.01, 1.0]".into(),
            ));
        }
        if !self.shadow_eval_min_interval_seconds.is_finite()
            || !(0.2..=3600.0).contains(&self.shadow_eval_min_interval_seconds)
            || !self.snapshot_cooldown_seconds.is_finite()
            || !(1.0..=86400.0).contains(&self.snapshot_cooldown_seconds)
            || !self.disagreement_cooldown_seconds.is_finite()
            || !(1.0..=86400.0).contains(&self.disagreement_cooldown_seconds)
            || !self.steady_cat_heartbeat_seconds.is_finite()
            || !(5.0..=86400.0).contains(&self.steady_cat_heartbeat_seconds)
        {
            return Err(ConfigError::Validation(
                "cooldown and interval settings must be finite and within valid bounds".into(),
            ));
        }
        if !self.motion_threshold.is_finite() || !(0.0001..=1.0).contains(&self.motion_threshold) {
            return Err(ConfigError::Validation(
                "motion_threshold must be in [0.0001, 1.0]".into(),
            ));
        }
        if self.max_unlabeled_snapshots > 50_000 {
            return Err(ConfigError::Validation(
                "max_unlabeled_snapshots must be <= 50000".into(),
            ));
        }
        if !(-2..=1).contains(&self.pushover_priority_on)
            || !(-2..=1).contains(&self.pushover_priority_off)
        {
            return Err(ConfigError::Validation(
                "Pushover priorities must be in [-2, 1]".into(),
            ));
        }
        if self.port < 1024 {
            return Err(ConfigError::Validation("port must be >= 1024".into()));
        }
        if self.allowed_hosts.is_empty() {
            return Err(ConfigError::Validation(
                "allowed_hosts cannot be empty".into(),
            ));
        }
        for hook in &self.webhooks {
            hook.validate()?;
        }
        Ok(())
    }
}

pub fn load_config(path: &Path) -> Result<DetectorConfig, ConfigError> {
    if !path.exists() {
        let cfg = DetectorConfig::default();
        save_config(&cfg, path)?;
        return Ok(cfg);
    }
    let text = fs::read_to_string(path)?;
    let mut cfg: DetectorConfig = serde_json::from_str(&text)?;
    // Keep lan_enabled in sync if loading a legacy config that set host="0.0.0.0"
    if cfg.host == "0.0.0.0" {
        cfg.lan_enabled = true;
    }
    cfg.validate()?;
    Ok(cfg)
}

pub fn save_config(cfg: &DetectorConfig, path: &Path) -> Result<(), ConfigError> {
    cfg.validate()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config.json"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp = path.with_file_name(tmp_name);
    let json = serde_json::to_string_pretty(cfg)?;
    fs::write(&tmp, json)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_webhook(kind: WebhookKind) -> WebhookTarget {
        WebhookTarget {
            name: "mac-guard".into(),
            url: "http://192.0.2.20:38471".into(),
            kind,
            enabled: true,
            timeout_seconds: 3.0,
            events: vec!["cat_on_desk".into(), "cat_off_desk".into()],
            source_id: "cat-desk-detector".into(),
            ttl_seconds: 300,
            secret_target: None,
        }
    }

    #[test]
    fn load_config_creates_default_and_round_trips() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nested").join("config.json");
        assert!(!path.exists());

        let created = load_config(&path).unwrap();
        assert!(path.exists());
        assert_eq!(created.effective_bind_host(), "127.0.0.1");

        let mut updated = created;
        updated.enter_confidence = 0.6;
        updated.webhooks.push(sample_webhook(WebhookKind::Catguard));
        save_config(&updated, &path).unwrap();

        let reloaded = load_config(&path).unwrap();
        assert_eq!(reloaded, updated);
    }

    #[test]
    fn load_config_migrates_legacy_host_and_pt_weights() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.json");
        fs::write(
            &path,
            r#"{
                "host": "0.0.0.0",
                "primary_model": { "name": "yolo11m", "weights": "yolo11m.pt", "device": "cuda" }
            }"#,
        )
        .unwrap();

        let cfg = load_config(&path).unwrap();
        assert!(cfg.lan_enabled);
        assert_eq!(cfg.effective_bind_host(), "0.0.0.0");
        assert_eq!(cfg.primary_model.onnx_filename(), "yolo11m.onnx");
    }

    #[test]
    fn validate_rejects_invalid_geometry_and_thresholds() {
        let cfg = DetectorConfig {
            desk_polygon: vec![[0.1, 0.1], [0.9, 0.9]],
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "polygon needs at least 3 vertices");

        let cfg = DetectorConfig {
            desk_polygon: vec![[0.0, 0.0], [1.1, 0.0], [0.5, 0.5]],
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "out-of-range vertex");

        let cfg = DetectorConfig {
            inference_crop: RectNorm {
                name: "inverted".into(),
                x1: 0.8,
                y1: 0.2,
                x2: 0.2,
                y2: 0.8,
            },
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "inverted rect");

        let cfg = DetectorConfig {
            enter_confidence: f64::NAN,
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "NaN confidence");

        let cfg = DetectorConfig {
            port: 80,
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "privileged port");

        let cfg = DetectorConfig {
            allowed_hosts: Vec::new(),
            ..Default::default()
        };
        assert!(cfg.validate().is_err(), "empty allowed_hosts");
    }

    #[test]
    fn validate_rejects_unsafe_model_specs() {
        for bad_weights in [
            "../evil.onnx",
            "sub/model.onnx",
            r"sub\model.onnx",
            "model.bin",
            "model name.onnx",
        ] {
            let mut spec = default_primary_model();
            spec.weights = bad_weights.into();
            assert!(spec.validate().is_err(), "{bad_weights}");
        }

        let mut spec = default_primary_model();
        spec.device = "tpu".into();
        assert!(spec.validate().is_err());

        let mut spec = default_primary_model();
        spec.imgsz = 160;
        assert!(spec.validate().is_err());
    }

    #[test]
    fn validate_rejects_invalid_webhooks() {
        let mut hook = sample_webhook(WebhookKind::Catguard);
        assert!(hook.validate().is_ok());
        assert_eq!(
            hook.effective_secret_target(),
            "CatDeskDetector/webhooks/mac-guard"
        );

        hook.name = "bad name!".into();
        assert!(hook.validate().is_err());

        let mut hook = sample_webhook(WebhookKind::Generic);
        hook.url = "file:///etc/passwd".into();
        assert!(hook.validate().is_err());

        let mut hook = sample_webhook(WebhookKind::Catguard);
        hook.source_id = "-leading-dash".into();
        assert!(hook.validate().is_err());

        let mut hook = sample_webhook(WebhookKind::Catguard);
        hook.ttl_seconds = 0;
        assert!(hook.validate().is_err());

        let mut hook = sample_webhook(WebhookKind::Catguard);
        hook.secret_target = Some("CatDeskDetector/webhooks/other".into());
        assert!(hook.validate().is_err());
    }

    #[test]
    fn inference_crop_bottom_tracks_crop_toggle() {
        let mut cfg = DetectorConfig::default();
        cfg.inference_crop.y2 = 0.88;
        cfg.use_inference_crop = true;
        assert_eq!(cfg.active_inference_crop(), Some(&cfg.inference_crop));
        assert_eq!(cfg.inference_crop_bottom(), 0.88);

        cfg.use_inference_crop = false;
        assert_eq!(cfg.active_inference_crop(), None);
        assert_eq!(cfg.inference_crop_bottom(), 1.0);
    }
}
