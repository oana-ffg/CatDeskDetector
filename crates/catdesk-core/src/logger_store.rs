//! Append-only logs of transitions, model comparisons and review labels, plus the
//! snapshots that belong to them.
//!
//! The JSONL files stay readable after a crash in the middle of a write: a torn last
//! line is closed off before the next append and skipped when reading.

use crate::config::DetectorConfig;
use crate::geometry::EvaluatedDetection;
use crate::state_machine::{PresenceState, StateTransition};
use crate::webhook::DeliveryResult;
use chrono::{Local, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use thiserror::Error;
use uuid::Uuid;

const RECENT_COMPARISONS: usize = 500;
const RECENT_SNAPSHOTS: usize = 200;
/// Confidence from which a model counts as having at least suspected a cat.
const LOW_CONFIDENCE: f64 = 0.15;
const ID_LENGTH: usize = 10;
const MAX_REASON_LENGTH: usize = 32;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("no comparison with the ID '{0}' exists")]
    NotFound(String),
    #[error("could not access {path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error("could not serialize a log record: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewLabel {
    TruePositive,
    FalsePositive,
    MissedCat,
    Uncertain,
}

impl ReviewLabel {
    fn cat_was_there(self) -> Option<bool> {
        match self {
            Self::TruePositive | Self::MissedCat => Some(true),
            Self::FalsePositive => Some(false),
            Self::Uncertain => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Review {
    pub label: ReviewLabel,
    #[serde(default)]
    pub note: String,
    pub updated_at: String,
}

/// One model's verdict on one frame.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelComparison {
    pub model_name: String,
    pub device: String,
    pub latency_ms: f64,
    pub max_desk_cat_conf: f64,
    pub max_any_cat_conf: f64,
    pub cat_detections: Vec<EvaluatedDetection>,
    pub other_detections: Vec<EvaluatedDetection>,
}

/// File names inside [`LoggerStore::snapshots_dir`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotNames {
    pub annotated: String,
    pub clean: String,
}

/// JPEG bytes. Any privacy masking must already be applied.
#[derive(Debug, Clone, Copy)]
pub struct SnapshotImages<'a> {
    pub annotated: &'a [u8],
    pub clean: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct NewComparison<'a> {
    /// Why the frame was compared, such as `cat_on_desk`, `disagreement` or
    /// `steady_heartbeat`. Decides how long its snapshot is kept.
    pub reason: &'a str,
    pub motion_score: f64,
    pub primary_state: PresenceState,
    pub models: &'a [ModelComparison],
    pub images: Option<SnapshotImages<'a>>,
    pub label: Option<(ReviewLabel, String)>,
}

#[derive(Debug)]
pub struct LoggedComparison {
    pub id: String,
    pub record: Value,
    /// The comparison itself was stored, but old snapshots could not be removed.
    pub prune_error: Option<StoreError>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Scoreboard {
    pub total_comparisons: u64,
    pub disagreements: u64,
    pub labeled_count: u64,
    pub models: BTreeMap<String, ModelScore>,
}

/// `tp`, `fp`, `fn` and `tn` count reviewed comparisons only.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ModelScore {
    pub frames: u64,
    pub avg_latency_ms: f64,
    /// Hits at the enter threshold that applied when the frame was logged.
    pub desk_hits_at_threshold: u64,
    pub desk_hits_low_conf: u64,
    pub tp: u64,
    pub fp: u64,
    #[serde(rename = "fn")]
    pub false_negatives: u64,
    pub tn: u64,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
}

pub struct LoggerStore {
    events_path: PathBuf,
    comparisons_path: PathBuf,
    reviews_path: PathBuf,
    snapshots_dir: PathBuf,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    recent: VecDeque<Value>,
    recent_snapshots: VecDeque<Value>,
    /// For each comparison, which models saw a cat on the desk.
    verdicts: HashMap<String, Vec<(String, bool)>>,
    reviews: HashMap<String, Review>,
    totals: Totals,
}

#[derive(Default)]
struct Totals {
    comparisons: u64,
    disagreements: u64,
    models: BTreeMap<String, ModelTotals>,
}

#[derive(Default)]
struct ModelTotals {
    frames: u64,
    latency_sum_ms: f64,
    hits: u64,
    low_hits: u64,
    /// Reviewed comparisons by (cat was there, model saw it).
    reviewed: HashMap<(bool, bool), u64>,
}

impl LoggerStore {
    /// Creates the folders if needed and loads the comparison history.
    pub fn open(data_dir: &Path) -> Result<Self, StoreError> {
        let store = Self {
            events_path: data_dir.join("events.jsonl"),
            comparisons_path: data_dir.join("comparisons.jsonl"),
            reviews_path: data_dir.join("reviews.jsonl"),
            snapshots_dir: data_dir.join("snapshots"),
            state: Mutex::default(),
        };
        fs::create_dir_all(&store.snapshots_dir).map_err(at(&store.snapshots_dir))?;
        {
            let mut state = store.lock();
            for record in read_jsonl(&store.comparisons_path)? {
                state.add_comparison(record);
            }
            for row in read_jsonl(&store.reviews_path)? {
                let id = row["record_id"].as_str().map(str::to_owned);
                if let (Some(id), Ok(review)) = (id, serde_json::from_value(row)) {
                    state.set_review(id, review);
                }
            }
        }
        Ok(store)
    }

    pub fn snapshots_dir(&self) -> &Path {
        &self.snapshots_dir
    }

    /// A new ID for a transition, to be shared with its deliveries.
    pub fn new_id() -> String {
        let mut id = Uuid::new_v4().simple().to_string();
        id.truncate(ID_LENGTH);
        id
    }

    pub fn log_transition_event(
        &self,
        event_id: &str,
        transition: &StateTransition,
        model_name: &str,
        zones: &[String],
    ) -> Result<(), StoreError> {
        let record = json!({
            "id": event_id,
            "timestamp": transition.timestamp_utc,
            "event": transition.event,
            "state": transition.state,
            "confidence": transition.confidence,
            "duration_seconds": transition.duration_seconds,
            "zones": zones,
            "model": model_name,
        });
        let _guard = self.lock();
        append_jsonl(&self.events_path, &record)
    }

    /// Records a delivery for an event. The event itself may be logged later.
    pub fn append_event_delivery(
        &self,
        event_id: &str,
        delivery: &DeliveryResult,
    ) -> Result<(), StoreError> {
        let record = json!({
            "type": "delivery",
            "event_id": event_id,
            "timestamp": delivery.timestamp_utc,
            "delivery": delivery,
        });
        let _guard = self.lock();
        append_jsonl(&self.events_path, &record)
    }

    /// The latest events, newest first, each with all of its `deliveries`.
    pub fn recent_events(&self, limit: usize) -> Result<Vec<Value>, StoreError> {
        let rows = {
            let _guard = self.lock();
            read_jsonl(&self.events_path)?
        };
        // A delivery can be written before its event, so collect all of them first.
        let mut deliveries: HashMap<String, Vec<Value>> = HashMap::new();
        let mut events = Vec::new();
        for mut row in rows {
            if row["type"] == "delivery" {
                if let Some(id) = row["event_id"].as_str().map(str::to_owned) {
                    deliveries
                        .entry(id)
                        .or_default()
                        .push(row["delivery"].take());
                }
            } else {
                events.push(row);
            }
        }
        Ok(events
            .into_iter()
            .rev()
            .take(limit)
            .map(|mut event| {
                // Older releases also stored deliveries in the event itself.
                let mut all = match event["deliveries"].take() {
                    Value::Array(embedded) => embedded,
                    _ => Vec::new(),
                };
                if let Some(id) = event["id"].as_str() {
                    all.extend(deliveries.remove(id).unwrap_or_default());
                }
                event["deliveries"] = Value::Array(all);
                event
            })
            .collect())
    }

    /// Stores a comparison with its snapshots, then removes snapshots that exceed
    /// the configured maximum.
    pub fn log_comparison(
        &self,
        comparison: &NewComparison<'_>,
        config: &DetectorConfig,
    ) -> Result<LoggedComparison, StoreError> {
        let id = Self::new_id();
        let snapshots = comparison
            .images
            .map(|images| self.save_snapshots(&id, comparison.reason, images))
            .transpose()?;
        let names_with_at_least = |threshold: f64| -> Vec<&str> {
            comparison
                .models
                .iter()
                .filter(|model| model.max_desk_cat_conf >= threshold)
                .map(|model| model.model_name.as_str())
                .collect()
        };
        let desk_hits = names_with_at_least(config.enter_confidence);
        let disagreement = !desk_hits.is_empty() && desk_hits.len() < comparison.models.len();
        let models: BTreeMap<&str, &ModelComparison> = comparison
            .models
            .iter()
            .map(|model| (model.model_name.as_str(), model))
            .collect();
        let record = json!({
            "id": id,
            "timestamp": Utc::now().to_rfc3339(),
            "reason": comparison.reason,
            "motion_score": (comparison.motion_score * 10_000.0).round() / 10_000.0,
            "primary_state": comparison.primary_state,
            "desk_hits": desk_hits,
            "low_conf_hits": names_with_at_least(LOW_CONFIDENCE),
            "disagreement": disagreement,
            "models": models,
            "snapshot_annotated": snapshots.as_ref().map(|names| &names.annotated),
            "snapshot_clean": snapshots.as_ref().map(|names| &names.clean),
        });

        let mut state = self.lock();
        append_jsonl(&self.comparisons_path, &record)?;
        state.add_comparison(record.clone());
        if let Some((label, note)) = &comparison.label {
            self.store_review(&mut state, &id, *label, note.clone())?;
        }
        let prune_error = if snapshots.is_some() {
            self.prune_snapshots(&state, config.max_unlabeled_snapshots, &id)
                .err()
        } else {
            None
        };
        Ok(LoggedComparison {
            id,
            record,
            prune_error,
        })
    }

    /// The latest comparisons, newest first, each with its `review` or `null`. Served
    /// from memory, which holds the last 500.
    pub fn recent_comparisons(&self, limit: usize) -> Vec<Value> {
        let state = self.lock();
        Self::collect_with_reviews(&state.recent, &state.reviews, limit)
    }

    /// The latest comparisons that saved an annotated snapshot, newest first, each
    /// with its `review` or `null`. Served from a dedicated 200-entry ring so
    /// imageless rows cannot push real snapshots out of the gallery.
    pub fn recent_snapshot_comparisons(&self, limit: usize) -> Vec<Value> {
        let state = self.lock();
        Self::collect_with_reviews(&state.recent_snapshots, &state.reviews, limit)
    }

    fn collect_with_reviews(
        source: &VecDeque<Value>,
        reviews: &HashMap<String, Review>,
        limit: usize,
    ) -> Vec<Value> {
        source
            .iter()
            .rev()
            .take(limit)
            .map(|record| {
                let review = record["id"].as_str().and_then(|id| reviews.get(id));
                let mut record = record.clone();
                record["review"] = json!(review);
                record
            })
            .collect()
    }

    /// Labels a comparison. Without a `note`, an existing one is kept.
    pub fn set_review_label(
        &self,
        record_id: &str,
        label: ReviewLabel,
        note: Option<String>,
    ) -> Result<Review, StoreError> {
        let mut state = self.lock();
        if !state.verdicts.contains_key(record_id) {
            return Err(StoreError::NotFound(record_id.to_owned()));
        }
        let note = note
            .or_else(|| Some(state.reviews.get(record_id)?.note.clone()))
            .unwrap_or_default();
        self.store_review(&mut state, record_id, label, note)
    }

    /// Statistics per model, kept up to date as comparisons and labels arrive.
    pub fn scoreboard_summary(&self) -> Scoreboard {
        let state = self.lock();
        let models = state.totals.models.iter().map(|(name, totals)| {
            let reviewed = |key| totals.reviewed.get(&key).copied().unwrap_or(0);
            let (tp, false_negatives) = (reviewed((true, true)), reviewed((true, false)));
            let (fp, tn) = (reviewed((false, true)), reviewed((false, false)));
            let score = ModelScore {
                frames: totals.frames,
                avg_latency_ms: round(totals.latency_sum_ms / totals.frames.max(1) as f64, 100.0),
                desk_hits_at_threshold: totals.hits,
                desk_hits_low_conf: totals.low_hits,
                tp,
                fp,
                false_negatives,
                tn,
                precision: ratio(tp, tp + fp),
                recall: ratio(tp, tp + false_negatives),
            };
            (name.clone(), score)
        });
        Scoreboard {
            total_comparisons: state.totals.comparisons,
            disagreements: state.totals.disagreements,
            labeled_count: state.reviews.len() as u64,
            models: models.collect(),
        }
    }

    fn store_review(
        &self,
        state: &mut State,
        record_id: &str,
        label: ReviewLabel,
        note: String,
    ) -> Result<Review, StoreError> {
        let review = Review {
            label,
            note,
            updated_at: Utc::now().to_rfc3339(),
        };
        let mut row = serde_json::to_value(&review)?;
        row["record_id"] = json!(record_id);
        append_jsonl(&self.reviews_path, &row)?;
        state.set_review(record_id.to_owned(), review.clone());
        Ok(review)
    }

    fn save_snapshots(
        &self,
        id: &str,
        reason: &str,
        images: SnapshotImages<'_>,
    ) -> Result<SnapshotNames, StoreError> {
        let reason: String = reason
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .take(MAX_REASON_LENGTH)
            .collect();
        let stem = format!("{}_{reason}_{id}", Local::now().format("%Y%m%d_%H%M%S"));
        let names = SnapshotNames {
            annotated: format!("{stem}_annot.jpg"),
            clean: format!("{stem}_clean.jpg"),
        };
        for (name, bytes) in [
            (&names.annotated, images.annotated),
            (&names.clean, images.clean),
        ] {
            let path = self.snapshots_dir.join(name);
            fs::write(&path, bytes).map_err(at(&path))?;
        }
        Ok(names)
    }

    /// Keeps at most `max_unlabeled` unlabeled snapshots besides the newest one.
    /// Routine snapshots go first, then disagreements, and transitions last. Files
    /// this store did not name are left alone.
    fn prune_snapshots(
        &self,
        state: &State,
        max_unlabeled: usize,
        newest_id: &str,
    ) -> Result<(), StoreError> {
        let in_dir = || at(&self.snapshots_dir);
        let mut unlabeled: BTreeMap<String, Snapshot> = BTreeMap::new();
        for entry in fs::read_dir(&self.snapshots_dir).map_err(in_dir())? {
            let entry = entry.map_err(in_dir())?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some((id, tier, taken_at)) = parse_snapshot_name(&name) else {
                continue;
            };
            if id == newest_id || state.reviews.contains_key(id) {
                continue;
            }
            let snapshot = unlabeled.entry(id.to_owned()).or_insert(Snapshot {
                tier,
                taken_at: taken_at.to_owned(),
                files: Vec::new(),
            });
            snapshot.files.push(entry.path());
        }

        let mut by_value: Vec<Snapshot> = unlabeled.into_values().collect();
        by_value.sort_by(|a, b| {
            (Reverse(a.tier), Reverse(&a.taken_at)).cmp(&(Reverse(b.tier), Reverse(&b.taken_at)))
        });
        for path in by_value
            .iter()
            .skip(max_unlabeled)
            .flat_map(|snapshot| &snapshot.files)
        {
            match fs::remove_file(path) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => {
                    return Err(at(path)(error));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    fn add_comparison(&mut self, record: Value) {
        self.totals.comparisons += 1;
        self.totals.disagreements += u64::from(record["disagreement"] == true);
        let hits: Vec<&str> = record["desk_hits"]
            .as_array()
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut verdicts = Vec::new();
        for (name, model) in record["models"].as_object().into_iter().flatten() {
            let hit = hits.contains(&name.as_str());
            let confidence = model["max_desk_cat_conf"].as_f64().unwrap_or(0.0);
            let totals = self.totals.models.entry(name.clone()).or_default();
            totals.frames += 1;
            totals.latency_sum_ms += model["latency_ms"].as_f64().unwrap_or(0.0);
            totals.hits += u64::from(hit);
            totals.low_hits += u64::from(confidence >= LOW_CONFIDENCE);
            verdicts.push((name.clone(), hit));
        }
        if let Some(id) = record["id"].as_str() {
            self.verdicts.insert(id.to_owned(), verdicts);
        }
        if record["snapshot_annotated"]
            .as_str()
            .is_some_and(|name| !name.is_empty())
        {
            if self.recent_snapshots.len() == RECENT_SNAPSHOTS {
                self.recent_snapshots.pop_front();
            }
            self.recent_snapshots.push_back(record.clone());
        }
        if self.recent.len() == RECENT_COMPARISONS {
            self.recent.pop_front();
        }
        self.recent.push_back(record);
    }

    fn set_review(&mut self, id: String, review: Review) {
        let Some(verdicts) = self.verdicts.get(&id) else {
            return;
        };
        let previous = self.reviews.get(&id).map(|review| review.label);
        for (name, hit) in verdicts {
            let Some(totals) = self.totals.models.get_mut(name) else {
                continue;
            };
            if let Some(cat) = previous.and_then(ReviewLabel::cat_was_there)
                && let Some(count) = totals.reviewed.get_mut(&(cat, *hit))
            {
                *count -= 1;
            }
            if let Some(cat) = review.label.cat_was_there() {
                *totals.reviewed.entry((cat, *hit)).or_default() += 1;
            }
        }
        self.reviews.insert(id, review);
    }
}

struct Snapshot {
    tier: SnapshotTier,
    taken_at: String,
    files: Vec<PathBuf>,
}

/// Ordered from least to most worth keeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SnapshotTier {
    Routine,
    Disagreement,
    Transition,
}

/// Splits `<date>_<time>_<reason>_<id>_<annot|clean>.jpg` into ID, tier and time.
fn parse_snapshot_name(name: &str) -> Option<(&str, SnapshotTier, &str)> {
    const TIME_LENGTH: usize = "20261225_120000".len();
    let stem = name
        .strip_suffix("_annot.jpg")
        .or_else(|| name.strip_suffix("_clean.jpg"))?;
    let (rest, id) = stem.rsplit_once('_')?;
    let (taken_at, reason) = rest.split_at_checked(TIME_LENGTH)?;
    let is_id = id.len() == ID_LENGTH && id.bytes().all(|b| b.is_ascii_hexdigit());
    let is_time = taken_at.bytes().enumerate().all(|(index, b)| {
        if index == 8 {
            b == b'_'
        } else {
            b.is_ascii_digit()
        }
    });
    if !is_id || !is_time {
        return None;
    }
    let tier = match reason.strip_prefix('_')? {
        "cat_on_desk" | "cat_off_desk" => SnapshotTier::Transition,
        "disagreement" => SnapshotTier::Disagreement,
        _ => SnapshotTier::Routine,
    };
    Some((id, tier, taken_at))
}

fn append_jsonl(path: &Path, record: &Value) -> Result<(), StoreError> {
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    let mut append = || -> io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        if file.seek(SeekFrom::End(0))? > 0 {
            file.seek(SeekFrom::End(-1))?;
            let mut last = [0];
            file.read_exact(&mut last)?;
            if last != *b"\n" {
                line.insert(0, b'\n');
            }
        }
        file.write_all(&line)
    };
    append().map_err(at(path))
}

fn read_jsonl(path: &Path) -> Result<Vec<Value>, StoreError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(at(path)(error)),
    };
    let mut skipped = 0;
    let rows = bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.trim_ascii().is_empty())
        .filter_map(|line| {
            let row = serde_json::from_str::<Value>(&String::from_utf8_lossy(line))
                .ok()
                .filter(Value::is_object);
            skipped += usize::from(row.is_none());
            row
        })
        .collect();
    if skipped > 0 {
        tracing::warn!(path = %path.display(), skipped, "skipped unreadable log lines");
    }
    Ok(rows)
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> StoreError {
    let path = path.to_owned();
    move |source| StoreError::Io { path, source }
}

fn round(value: f64, scale: f64) -> f64 {
    (value * scale).round() / scale
}

fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| round(part as f64 / whole as f64, 1_000.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn store() -> (LoggerStore, TempDir) {
        let dir = TempDir::new().unwrap();
        (LoggerStore::open(dir.path()).unwrap(), dir)
    }

    fn transition(event: &str) -> StateTransition {
        StateTransition {
            event: event.to_owned(),
            state: PresenceState::CatOnDesk,
            confidence: 0.8,
            duration_seconds: None,
            timestamp_utc: "2026-12-25T00:00:00+00:00".to_owned(),
        }
    }

    fn delivery(channel: &str) -> DeliveryResult {
        DeliveryResult {
            channel: channel.to_owned(),
            ok: true,
            status_code: Some(200),
            detail: "sent".to_owned(),
            attempts: 1,
            timestamp_utc: "2026-12-25T00:00:01+00:00".to_owned(),
        }
    }

    fn model(name: &str, confidence: f64) -> ModelComparison {
        ModelComparison {
            model_name: name.to_owned(),
            device: "cpu".to_owned(),
            latency_ms: 10.0,
            max_desk_cat_conf: confidence,
            max_any_cat_conf: confidence,
            cat_detections: Vec::new(),
            other_detections: Vec::new(),
        }
    }

    fn log(store: &LoggerStore, reason: &str, models: &[ModelComparison]) -> LoggedComparison {
        log_with(store, reason, models, false, 1_500)
    }

    fn log_with(
        store: &LoggerStore,
        reason: &str,
        models: &[ModelComparison],
        with_images: bool,
        max_unlabeled_snapshots: usize,
    ) -> LoggedComparison {
        let config = DetectorConfig {
            max_unlabeled_snapshots,
            ..DetectorConfig::default()
        };
        let comparison = NewComparison {
            reason,
            motion_score: 0.123_456,
            primary_state: PresenceState::Clear,
            models,
            images: with_images.then_some(SnapshotImages {
                annotated: b"annotated",
                clean: b"clean",
            }),
            label: None,
        };
        let logged = store.log_comparison(&comparison, &config).unwrap();
        assert!(logged.prune_error.is_none());
        logged
    }

    fn snapshot_exists(store: &LoggerStore, logged: &LoggedComparison) -> bool {
        let exists = |field: &str| {
            let name = logged.record[field].as_str().unwrap();
            store.snapshots_dir().join(name).exists()
        };
        let both = (exists("snapshot_annotated"), exists("snapshot_clean"));
        assert_eq!(both.0, both.1, "a snapshot pair must stay together");
        both.0
    }

    #[test]
    fn events_come_newest_first_with_out_of_order_deliveries() {
        let (store, _dir) = store();
        assert!(store.recent_events(10).unwrap().is_empty());
        store
            .append_event_delivery("e1", &delivery("pushover"))
            .unwrap();
        let zones = ["desk".to_owned()];
        store
            .log_transition_event("e1", &transition("cat_on_desk"), "m", &zones)
            .unwrap();
        store
            .log_transition_event("e2", &transition("cat_off_desk"), "m", &zones)
            .unwrap();
        store
            .append_event_delivery("e1", &delivery("webhook:lamp"))
            .unwrap();

        let events = store.recent_events(10).unwrap();
        assert_eq!(events[0]["id"], "e2");
        assert_eq!(events[0]["deliveries"], json!([]));
        assert_eq!(events[1]["event"], "cat_on_desk");
        assert_eq!(events[1]["deliveries"][0]["channel"], "pushover");
        assert_eq!(events[1]["deliveries"][1]["channel"], "webhook:lamp");
        // Rows outside the limit must not cost an event its deliveries.
        store
            .append_event_delivery("e2", &delivery("pushover"))
            .unwrap();
        let latest = store.recent_events(1).unwrap();
        assert_eq!(latest.len(), 1);
        assert_eq!(latest[0]["deliveries"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn reads_rows_from_the_python_release() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("events.jsonl"),
            concat!(
                r#"{"id": "d29feb0128", "timestamp": "2026-12-24T21:53:30+01:00", "event": "cat_on_desk", "confidence": 0.872, "peak_confidence": 0.9038, "duration_seconds": null, "zones": ["desk"], "model": "yolo11m", "deliveries": [{"channel": "webhook", "ok": true}]}"#,
                "\n",
                r#"{"type": "delivery", "event_id": "d29feb0128", "timestamp": "2026-12-24T21:53:31+01:00", "delivery": {"channel": "pushover", "target": "CatDeskDetector.Pushover", "ok": true, "detail": "sent", "status_code": 200, "attempts": 1}}"#,
                "\n"
            ),
        )
        .unwrap();
        fs::write(
            dir.path().join("comparisons.jsonl"),
            r#"{"id": "9cdb7b18b5", "disagreement": true, "desk_hits": ["a"], "models": {"a": {"latency_ms": 100.0, "max_desk_cat_conf": 0.9}, "b": {"latency_ms": 50.0, "max_desk_cat_conf": 0.2}}}"#,
        )
        .unwrap();
        let store = LoggerStore::open(dir.path()).unwrap();
        let events = store.recent_events(5).unwrap();
        assert_eq!(events[0]["deliveries"].as_array().unwrap().len(), 2);
        store
            .set_review_label("9cdb7b18b5", ReviewLabel::TruePositive, None)
            .unwrap();
        let summary = store.scoreboard_summary();
        assert_eq!((summary.total_comparisons, summary.disagreements), (1, 1));
        assert_eq!(summary.models["a"].tp, 1);
        assert_eq!(summary.models["b"].false_negatives, 1);
        assert_eq!(summary.models["b"].desk_hits_low_conf, 1);
    }

    #[test]
    fn a_torn_line_costs_only_itself() {
        let dir = TempDir::new().unwrap();
        // Cut off in the middle of a multi-byte character.
        fs::write(
            dir.path().join("events.jsonl"),
            b"{\"id\":\"good\",\"event\":\"x\"}\n[1]\n\n{\"id\":\"bad\",\"x\":\"\xe2\x82",
        )
        .unwrap();
        let store = LoggerStore::open(dir.path()).unwrap();
        for id in ["e1", "e2"] {
            store
                .log_transition_event(id, &transition("cat_on_desk"), "m", &[])
                .unwrap();
        }
        let events = store.recent_events(10).unwrap();
        let ids: Vec<_> = events.iter().map(|event| &event["id"]).collect();
        assert_eq!(ids, ["e2", "e1", "good"]);
        let bytes = fs::read(dir.path().join("events.jsonl")).unwrap();
        assert_eq!(bytes.iter().filter(|b| **b == b'\n').count(), 6);
    }

    #[test]
    fn comparisons_record_hits_and_survive_a_restart() {
        let (store, dir) = store();
        let logged = log(
            &store,
            "disagreement",
            &[model("a", 0.9), model("b", 0.2), model("c", 0.1)],
        );
        assert_eq!(logged.record["desk_hits"], json!(["a"]));
        assert_eq!(logged.record["low_conf_hits"], json!(["a", "b"]));
        assert_eq!(logged.record["disagreement"], true);
        assert_eq!(logged.record["motion_score"], 0.1235);
        assert_eq!(logged.record["snapshot_clean"], Value::Null);
        for agreed in [
            [model("a", 0.9), model("b", 0.9)],
            [model("a", 0.0), model("b", 0.0)],
        ] {
            assert_eq!(log(&store, "check", &agreed).record["disagreement"], false);
        }

        let recent = store.recent_comparisons(2);
        assert_eq!(recent.len(), 2);
        let reopened = LoggerStore::open(dir.path()).unwrap();
        assert_eq!(reopened.recent_comparisons(2), recent);
        assert_eq!(reopened.recent_comparisons(9)[2]["id"], logged.id.as_str());
        assert_eq!(reopened.scoreboard_summary(), store.scoreboard_summary());
    }

    #[test]
    fn the_recent_buffer_is_bounded_but_old_records_can_be_labeled() {
        let dir = TempDir::new().unwrap();
        let rows: String = (0..RECENT_COMPARISONS + 5)
            .map(|n| format!("{{\"id\":\"{n}\",\"models\":{{}}}}\n"))
            .collect();
        fs::write(dir.path().join("comparisons.jsonl"), rows).unwrap();
        let store = LoggerStore::open(dir.path()).unwrap();
        let recent = store.recent_comparisons(usize::MAX);
        assert_eq!(recent.len(), RECENT_COMPARISONS);
        assert_eq!(recent[RECENT_COMPARISONS - 1]["id"], "5");
        assert!(
            store
                .set_review_label("0", ReviewLabel::Uncertain, None)
                .is_ok()
        );
    }

    #[test]
    fn recent_snapshot_comparisons_skips_imageless_rows_and_survives_restart() {
        let dir = TempDir::new().unwrap();
        let mut rows = String::new();
        // Seed more than RECENT_SNAPSHOTS snapshot rows, then more than RECENT_COMPARISONS
        // imageless rows so the test proves the dedicated snapshot ring is both bounded
        // and insulated from imageless traffic evicting the main recent buffer.
        for n in 0..(RECENT_SNAPSHOTS + 5) {
            rows.push_str(&format!(
                "{{\"id\":\"snap{n:06}\",\"snapshot_annotated\":\"{n}_annot.jpg\",\"models\":{{}}}}\n"
            ));
        }
        for n in 0..(RECENT_COMPARISONS + 5) {
            rows.push_str(&format!(
                "{{\"id\":\"text{n:06}\",\"snapshot_annotated\":null,\"models\":{{}}}}\n"
            ));
        }
        fs::write(dir.path().join("comparisons.jsonl"), rows).unwrap();

        let store = LoggerStore::open(dir.path()).unwrap();
        let newest_snap_id = format!("snap{:06}", RECENT_SNAPSHOTS + 4);
        store
            .set_review_label(
                &newest_snap_id,
                ReviewLabel::TruePositive,
                Some("on desk".into()),
            )
            .unwrap();

        // Main recent buffer holds only imageless rows now, yet snapshots are preserved.
        assert!(
            store
                .recent_comparisons(RECENT_COMPARISONS)
                .iter()
                .all(|r| r["snapshot_annotated"].is_null())
        );
        let snaps = store.recent_snapshot_comparisons(usize::MAX);
        assert_eq!(snaps.len(), RECENT_SNAPSHOTS);
        assert_eq!(snaps[0]["id"], newest_snap_id);
        assert_eq!(snaps[0]["review"]["label"], "true_positive");
        assert_eq!(snaps[RECENT_SNAPSHOTS - 1]["id"], "snap000005");

        let reopened = LoggerStore::open(dir.path()).unwrap();
        assert_eq!(reopened.recent_snapshot_comparisons(usize::MAX), snaps);
    }

    #[test]
    fn labels_keep_their_note_and_reject_unknown_records() {
        let (store, dir) = store();
        assert!(matches!(
            store.set_review_label("missing", ReviewLabel::TruePositive, None),
            Err(StoreError::NotFound(id)) if id == "missing"
        ));
        assert!(!dir.path().join("reviews.jsonl").exists());

        let id = log(&store, "check", &[model("a", 0.9)]).id;
        let set = |label, note: Option<&str>| {
            store
                .set_review_label(&id, label, note.map(str::to_owned))
                .unwrap()
                .note
        };
        assert_eq!(set(ReviewLabel::MissedCat, None), "");
        assert_eq!(set(ReviewLabel::MissedCat, Some("tail")), "tail");
        assert_eq!(set(ReviewLabel::TruePositive, None), "tail");
        let reopened = LoggerStore::open(dir.path()).unwrap();
        let review = &reopened.recent_comparisons(1)[0]["review"];
        assert_eq!(review["label"], "true_positive");
        assert_eq!(review["note"], "tail");
        assert_eq!(set(ReviewLabel::TruePositive, Some("")), "");
    }

    #[test]
    fn the_scoreboard_follows_label_changes() {
        let (store, dir) = store();
        let id = log(&store, "check", &[model("a", 0.9), model("b", 0.2)]).id;
        log(&store, "check", &[model("a", 0.9), model("b", 0.9)]);
        let counts = |label| {
            store.set_review_label(&id, label, None).unwrap();
            let summary = store.scoreboard_summary();
            assert_eq!(summary.labeled_count, 1);
            let reopened = LoggerStore::open(dir.path()).unwrap();
            assert_eq!(reopened.scoreboard_summary(), summary);
            ["a", "b"].map(|name| {
                let m = &summary.models[name];
                [m.tp, m.fp, m.false_negatives, m.tn]
            })
        };
        assert_eq!(
            counts(ReviewLabel::TruePositive),
            [[1, 0, 0, 0], [0, 0, 1, 0]]
        );
        assert_eq!(
            counts(ReviewLabel::FalsePositive),
            [[0, 1, 0, 0], [0, 0, 0, 1]]
        );
        assert_eq!(counts(ReviewLabel::Uncertain), [[0; 4]; 2]);
        assert_eq!(counts(ReviewLabel::MissedCat), [[1, 0, 0, 0], [0, 0, 1, 0]]);

        let summary = store.scoreboard_summary();
        let b = &summary.models["b"];
        assert_eq!((b.frames, b.avg_latency_ms), (2, 10.0));
        assert_eq!((b.desk_hits_at_threshold, b.desk_hits_low_conf), (1, 2));
        assert_eq!((b.precision, b.recall), (None, Some(0.0)));
        assert_eq!(serde_json::to_value(b).unwrap()["fn"], 1);
    }

    #[test]
    fn pruning_prefers_routine_snapshots_and_spares_labels_and_the_newest() {
        let (store, _dir) = store();
        let models = [model("a", 0.9)];
        let add = |reason| log_with(&store, reason, &models, true, 3);
        let labeled = add("steady_heartbeat");
        store
            .set_review_label(&labeled.id, ReviewLabel::TruePositive, None)
            .unwrap();
        let arrival = add("cat_on_desk");
        let departure = add("cat_off_desk");
        let disagreement = add("disagreement");
        let foreign = store.snapshots_dir().join("holiday.jpg");
        fs::write(&foreign, b"not ours").unwrap();

        // A long nap: many routine snapshots, none of which may displace the rest.
        let mut newest = add("steady_heartbeat");
        for _ in 0..10 {
            let next = add("steady_heartbeat");
            assert!(!snapshot_exists(&store, &newest));
            newest = next;
        }
        for kept in [&labeled, &arrival, &departure, &disagreement, &newest] {
            assert!(snapshot_exists(&store, kept));
        }
        assert!(foreign.exists());

        // Transitions displace disagreements.
        add("cat_on_desk");
        add("steady_heartbeat");
        assert!(!snapshot_exists(&store, &disagreement));
        assert!(snapshot_exists(&store, &arrival));
    }

    #[test]
    fn pruning_removes_the_oldest_of_a_tier_first() {
        let (store, _dir) = store();
        for day in 1..=4 {
            for kind in ["annot", "clean"] {
                let name = format!("2026010{day}_120000_motion_check_000000000{day}_{kind}.jpg");
                fs::write(store.snapshots_dir().join(name), b"").unwrap();
            }
        }
        store.prune_snapshots(&store.lock(), 2, "none").unwrap();
        let mut left: Vec<_> = fs::read_dir(store.snapshots_dir())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap()[..8].to_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["20260103", "20260103", "20260104", "20260104"]);
    }

    #[test]
    fn snapshot_names_are_sanitized_and_parse_back() {
        let (store, _dir) = store();
        let logged = log_with(&store, "../a b\\c:d", &[model("a", 0.9)], true, 5);
        assert!(snapshot_exists(&store, &logged));
        let name = logged.record["snapshot_clean"].as_str().unwrap();
        assert!(name.contains("_abcd_"), "{name}");
        let (id, tier, _) = parse_snapshot_name(name).unwrap();
        assert_eq!((id, tier), (logged.id.as_str(), SnapshotTier::Routine));
        for foreign in [
            "a.jpg",
            "20260101_120000_x_zzzzzzzzzz_annot.jpg",
            "20260101_120000_0000000001_annot.jpg",
            "äääääääääääää_x_0000000001_annot.jpg",
            "20260101_120000_x_0000000001_annot.png",
        ] {
            assert_eq!(parse_snapshot_name(foreign), None, "{foreign}");
        }
    }
}
