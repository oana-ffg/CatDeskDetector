//! Delivers notifications without ever blocking the detector.
//!
//! Every channel has its own worker thread and queue. Messages on one channel stay
//! in order, and a slow or dead receiver delays only itself.

use super::DeliveryResult;
use super::catguard::{self, GuardRequest};
use super::incidents::SystemIncidentTracker;
use super::pushover::{self, PushoverCredentials};
use crate::config::{DetectorConfig, WebhookKind, WebhookTarget};
use crate::http_client::{HttpRequest, HttpResponse, HttpTransport, Method, TransportError};
use crate::secrets::SecretStore;
use crate::state_machine::StateTransition;
use chrono::Utc;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use url::Url;

const PUSHOVER_CHANNEL: &str = "pushover";
const LEASE_REFRESH_SECONDS: f64 = 120.0;
const MAX_WEBHOOK_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_DETAIL_CHARS: usize = 200;
const ERROR_ALERT_PRIORITY: i32 = 0;
const RECOVERY_ALERT_PRIORITY: i32 = -1;

/// Receives every finished delivery on a worker thread. The first argument is the
/// ID passed to [`NotificationDispatcher::enqueue_transition`], or `None` for system
/// alerts and lease refreshes.
pub type DeliveryCallback = Arc<dyn Fn(Option<&str>, &DeliveryResult) + Send + Sync>;

#[derive(Debug, Clone)]
pub struct RetryPolicy {
    /// For network errors and HTTP 5xx. Any other failure is final.
    pub max_attempts: u32,
    /// Doubles after every attempt.
    pub first_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            first_delay: Duration::from_millis(500),
        }
    }
}

/// Dropping it lets the workers finish what is queued. Use [`Self::shutdown`] to
/// wait for them.
pub struct NotificationDispatcher {
    sender: Arc<Sender>,
    config: Mutex<DetectorConfig>,
    channels: Mutex<HashMap<String, Channel>>,
    incidents: Mutex<SystemIncidentTracker>,
    /// When each CatGuard target last got an `on`, by target name.
    leases: Mutex<HashMap<String, f64>>,
    started: Instant,
}

struct Channel {
    jobs: mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
    /// Disconnects when the worker ends.
    finished: mpsc::Receiver<()>,
}

struct Job {
    event_id: Option<String>,
    notification: Notification,
}

#[derive(Clone)]
enum Notification {
    Pushover {
        credential_target: String,
        title: String,
        message: String,
        priority: i32,
    },
    Generic {
        target: WebhookTarget,
        body: Vec<u8>,
    },
    CatGuard {
        target: WebhookTarget,
        request: GuardRequest,
    },
    CatGuardStatus {
        target: WebhookTarget,
    },
}

impl NotificationDispatcher {
    pub fn new(
        config: DetectorConfig,
        secrets: Arc<dyn SecretStore>,
        transport: Arc<dyn HttpTransport>,
        retry: RetryPolicy,
        on_delivery: DeliveryCallback,
    ) -> Self {
        Self {
            sender: Arc::new(Sender {
                secrets,
                transport,
                retry,
                on_delivery,
                errors: Mutex::default(),
            }),
            config: Mutex::new(config),
            channels: Mutex::default(),
            incidents: Mutex::default(),
            leases: Mutex::default(),
            started: Instant::now(),
        }
    }

    /// Applies new settings. Workers of removed or disabled webhooks end after
    /// sending what is already queued.
    pub fn update_config(&self, config: DetectorConfig) {
        let is_enabled = |name: &str| {
            config
                .webhooks
                .iter()
                .any(|hook| hook.enabled && hook.name == name)
        };
        lock(&self.channels)
            .retain(|channel, _| channel.strip_prefix("webhook:").is_none_or(&is_enabled));
        lock(&self.leases).retain(|name, _| is_enabled(name));
        lock(&self.sender.errors)
            .retain(|channel, _| channel.strip_prefix("webhook:").is_none_or(&is_enabled));
        *lock(&self.config) = config;
    }

    /// Queues a transition for Pushover and every subscribed webhook.
    ///
    /// `"unknown"` goes to generic webhooks that subscribed to it. It is not pushed,
    /// because the outage behind it has its own system alert, and not sent to
    /// CatGuard, whose lease simply runs out unless the cat is seen again.
    pub fn enqueue_transition(
        &self,
        event_id: &str,
        transition: &StateTransition,
        model_name: &str,
        zones: &[String],
    ) {
        let config = lock(&self.config).clone();
        if config.pushover_enabled
            && let Some((title, message, priority)) =
                pushover_text(&config, transition, model_name, zones)
        {
            self.enqueue_pushover(&config, Some(event_id), title, &message, priority);
        }

        let payload = json!({
            "event": transition.event,
            "state": transition.state,
            "timestamp": transition.timestamp_utc,
            "confidence": transition.confidence,
            "duration_seconds": transition.duration_seconds,
            "zones": zones,
            "model": model_name,
            "source": "CatDeskDetector",
        });
        for target in config.webhooks {
            if !target.enabled || !target.events.contains(&transition.event) {
                continue;
            }
            let notification = match target.kind {
                WebhookKind::Generic => Notification::Generic {
                    target,
                    body: payload.to_string().into_bytes(),
                },
                WebhookKind::Catguard => {
                    let request = match transition.event.as_str() {
                        "cat_on_desk" => {
                            lock(&self.leases).insert(target.name.clone(), self.now());
                            GuardRequest::Arm
                        }
                        "cat_off_desk" => {
                            lock(&self.leases).remove(&target.name);
                            GuardRequest::Release
                        }
                        _ => continue,
                    };
                    Notification::CatGuard { target, request }
                }
            };
            self.enqueue(Some(event_id), notification);
        }
    }

    /// Extends the CatGuard leases that are due. Call it for every processed frame
    /// while the state is `CatOnDesk`, and not otherwise.
    ///
    /// Refreshing is driven by the detector on purpose: if it hangs or the computer
    /// sleeps, the leases run out and nobody stays locked out of their keyboard.
    pub fn refresh_catguard_leases(&self) {
        self.refresh_catguard_leases_at(self.now());
    }

    fn refresh_catguard_leases_at(&self, now: f64) {
        let targets: Vec<WebhookTarget> = lock(&self.config)
            .webhooks
            .iter()
            .filter(|hook| {
                hook.enabled
                    && hook.kind == WebhookKind::Catguard
                    && hook.events.iter().any(|event| event == "cat_on_desk")
            })
            .cloned()
            .collect();
        for target in targets {
            let is_due = lock(&self.leases)
                .get(&target.name)
                .is_none_or(|sent| now - sent >= refresh_interval(target.ttl_seconds));
            // Refreshes for an unreachable target must not pile up.
            if !is_due || self.has_pending(&webhook_channel(&target)) {
                continue;
            }
            lock(&self.leases).insert(target.name.clone(), now);
            let request = GuardRequest::Refresh;
            self.enqueue(None, Notification::CatGuard { target, request });
        }
    }

    /// Reports an ongoing error, as often as you like. Returns whether an alert was
    /// queued; see [`SystemIncidentTracker`].
    pub fn send_system_error_alert(&self, key: &str, title: &str, message: &str) -> bool {
        let config = lock(&self.config).clone();
        // An outage that could not be announced must not count as announced.
        if !config.pushover_enabled || !lock(&self.incidents).report_error(key, self.now()) {
            return false;
        }
        self.enqueue_pushover(&config, None, title, message, ERROR_ALERT_PRIORITY);
        true
    }

    /// Reports that an error is gone. Safe to call when there was none. Returns
    /// whether a recovery message was queued.
    pub fn clear_system_error_alert(&self, key: &str, title: &str, message: &str) -> bool {
        let announce = lock(&self.incidents).report_recovery(key, self.now());
        let config = lock(&self.config).clone();
        if !announce || !config.pushover_enabled {
            return false;
        }
        self.enqueue_pushover(&config, None, title, message, RECOVERY_ALERT_PRIORITY);
        true
    }

    /// Sends a message right away, blocking for the result, even if Pushover
    /// notifications are turned off. Meant for the "send test" button.
    pub fn send_pushover(&self, title: &str, message: &str, priority: i32) -> DeliveryResult {
        let credential_target = lock(&self.config).pushover_credential_target.clone();
        self.sender.deliver(&Notification::Pushover {
            credential_target,
            title: title.to_owned(),
            message: message.to_owned(),
            priority,
        })
    }

    /// Tests a configured webhook, blocking for the result. CatGuard is only asked
    /// for its status; a generic webhook gets a `"test"` event. Returns `None` if
    /// there is no webhook with this name.
    pub fn test_webhook(&self, name: &str) -> Option<DeliveryResult> {
        let target = lock(&self.config)
            .webhooks
            .iter()
            .find(|hook| hook.name == name)?
            .clone();
        let notification = match target.kind {
            WebhookKind::Catguard => Notification::CatGuardStatus { target },
            WebhookKind::Generic => Notification::Generic {
                target,
                body: json!({
                    "event": "test",
                    "timestamp": Utc::now().to_rfc3339(),
                    "source": "CatDeskDetector",
                })
                .to_string()
                .into_bytes(),
            },
        };
        Some(self.sender.deliver(&notification))
    }

    /// The error of each channel whose latest delivery failed.
    pub fn channel_errors(&self) -> BTreeMap<String, String> {
        lock(&self.sender.errors).clone()
    }

    /// Waits for everything queued so far and ends the workers. Call it once nothing
    /// is enqueued anymore. Returns `false` if some deliveries were still running
    /// when the time was up; they end with the process.
    pub fn shutdown(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let workers: Vec<_> = lock(&self.channels)
            .drain()
            // Dropping `jobs` ends the worker once its queue is empty.
            .map(|(_, channel)| channel.finished)
            .collect();
        workers.iter().all(|finished| {
            let remaining = deadline.saturating_duration_since(Instant::now());
            finished.recv_timeout(remaining) == Err(mpsc::RecvTimeoutError::Disconnected)
        })
    }

    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn has_pending(&self, channel: &str) -> bool {
        lock(&self.channels)
            .get(channel)
            .is_some_and(|channel| channel.pending.load(Ordering::Acquire) > 0)
    }

    fn enqueue_pushover(
        &self,
        config: &DetectorConfig,
        event_id: Option<&str>,
        title: &str,
        message: &str,
        priority: i32,
    ) {
        self.enqueue(
            event_id,
            Notification::Pushover {
                credential_target: config.pushover_credential_target.clone(),
                title: title.to_owned(),
                message: message.to_owned(),
                priority,
            },
        );
    }

    fn enqueue(&self, event_id: Option<&str>, notification: Notification) {
        let name = notification.channel();
        let mut job = Job {
            event_id: event_id.map(str::to_owned),
            notification,
        };
        let mut channels = lock(&self.channels);
        if let Some(channel) = channels.get(&name) {
            channel.pending.fetch_add(1, Ordering::AcqRel);
            match channel.jobs.send(job) {
                Ok(()) => return,
                // The worker died from a panic. Replace it.
                Err(mpsc::SendError(returned)) => job = returned,
            }
        }
        match Channel::start(&name, Arc::clone(&self.sender), job) {
            Ok(channel) => {
                channels.insert(name, channel);
            }
            Err(error) => {
                channels.remove(&name);
                drop(channels);
                let result = failure(name, None, format!("could not start: {error}"), 0);
                self.sender.finish(event_id, &result);
            }
        }
    }
}

impl Channel {
    fn start(name: &str, sender: Arc<Sender>, first: Job) -> std::io::Result<Self> {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (running, finished) = mpsc::channel();
        let pending = Arc::new(AtomicUsize::new(1));
        let unfinished = Arc::clone(&pending);
        thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                struct ResetOnExit(Arc<AtomicUsize>);
                impl Drop for ResetOnExit {
                    fn drop(&mut self) {
                        self.0.store(0, Ordering::Release);
                    }
                }
                let _running = running;
                let _reset = ResetOnExit(Arc::clone(&unfinished));
                for job in std::iter::once(first).chain(queue) {
                    let result = sender.deliver(&job.notification);
                    sender.finish(job.event_id.as_deref(), &result);
                    unfinished.fetch_sub(1, Ordering::AcqRel);
                }
            })?;
        Ok(Self {
            jobs,
            pending,
            finished,
        })
    }
}

/// What the workers share.
struct Sender {
    secrets: Arc<dyn SecretStore>,
    transport: Arc<dyn HttpTransport>,
    retry: RetryPolicy,
    on_delivery: DeliveryCallback,
    errors: Mutex<BTreeMap<String, String>>,
}

impl Sender {
    fn finish(&self, event_id: Option<&str>, result: &DeliveryResult) {
        (self.on_delivery)(event_id, result);
    }

    fn deliver(&self, notification: &Notification) -> DeliveryResult {
        let result = self.attempt_delivery(notification);
        let mut errors = lock(&self.errors);
        if result.ok {
            errors.remove(&result.channel);
        } else {
            tracing::error!(
                channel = %result.channel,
                attempts = result.attempts,
                detail = %result.detail,
                "notification failed"
            );
            errors.insert(result.channel.clone(), result.detail.clone());
        }
        result
    }

    fn attempt_delivery(&self, notification: &Notification) -> DeliveryResult {
        let channel = notification.channel();
        let mut attempts = 0;
        let mut delay = self.retry.first_delay;
        loop {
            // Built anew each time, because CatGuard refuses a repeated signature.
            let request = match self.build(notification) {
                Ok(request) => request,
                Err(detail) => return failure(channel, None, detail, attempts),
            };
            attempts += 1;
            let (status, detail) = match self.transport.send(&request) {
                Ok(response) => match notification.check(&response) {
                    Ok(detail) => {
                        return DeliveryResult {
                            channel,
                            ok: true,
                            status_code: Some(response.status),
                            detail,
                            attempts,
                            timestamp_utc: Utc::now().to_rfc3339(),
                        };
                    }
                    Err(detail) => (Some(response.status), detail),
                },
                Err(TransportError(detail)) => (None, detail),
            };
            let is_transient = status.is_none_or(|status| status >= 500);
            if !is_transient || attempts >= self.retry.max_attempts {
                return failure(channel, status, detail, attempts);
            }
            thread::sleep(delay);
            delay *= 2;
        }
    }

    fn build(&self, notification: &Notification) -> Result<HttpRequest, String> {
        match notification {
            Notification::Pushover {
                credential_target,
                title,
                message,
                priority,
            } => {
                let credentials = PushoverCredentials::load(&*self.secrets, credential_target)
                    .map_err(|error| error.to_string())?;
                Ok(pushover::message_request(
                    &credentials,
                    title,
                    message,
                    *priority,
                ))
            }
            Notification::Generic { target, body } => Ok(HttpRequest {
                method: Method::Post,
                url: Url::parse(&target.url).map_err(|error| format!("invalid URL: {error}"))?,
                headers: vec![("Content-Type", "application/json".to_owned())],
                body: body.clone(),
                timeout: Duration::from_secs_f64(target.timeout_seconds),
                max_response_bytes: MAX_WEBHOOK_RESPONSE_BYTES,
            }),
            Notification::CatGuard { target, request } => {
                catguard::guard_request(target, &self.shared_secret(target)?, *request)
            }
            Notification::CatGuardStatus { target } => {
                catguard::status_request(target, &self.shared_secret(target)?)
            }
        }
    }

    fn shared_secret(&self, target: &WebhookTarget) -> Result<String, String> {
        self.secrets
            .read_plain_utf16(&target.effective_secret_target())
            .map_err(|error| error.to_string())?
            .filter(|secret| !secret.is_empty())
            .ok_or_else(|| "no shared secret is stored for this webhook".to_owned())
    }
}

impl Notification {
    fn channel(&self) -> String {
        match self {
            Self::Pushover { .. } => PUSHOVER_CHANNEL.to_owned(),
            Self::Generic { target, .. }
            | Self::CatGuard { target, .. }
            | Self::CatGuardStatus { target } => webhook_channel(target),
        }
    }

    /// Returns the detail to report, or why the response means failure.
    fn check(&self, response: &HttpResponse) -> Result<String, String> {
        let accepted = (200..300).contains(&response.status);
        match self {
            Self::Pushover { .. } => pushover::check_accepted(response).map(|()| "sent".to_owned()),
            Self::CatGuardStatus { .. } if accepted => Ok(excerpt(&response.body)),
            _ if accepted => Ok("ok".to_owned()),
            _ => Err(format!(
                "HTTP {}: {}",
                response.status,
                excerpt(&response.body)
            )),
        }
    }
}

fn pushover_text(
    config: &DetectorConfig,
    transition: &StateTransition,
    model_name: &str,
    zones: &[String],
) -> Option<(&'static str, String, i32)> {
    let place = if zones.is_empty() {
        "desk".to_owned()
    } else {
        zones.join(", ")
    };
    match transition.event.as_str() {
        "cat_on_desk" => Some((
            "Cat on desk",
            format!(
                "Cat detected on {place} ({model_name}, conf {:.2}).",
                transition.confidence
            ),
            config.pushover_priority_on,
        )),
        "cat_off_desk" => {
            let duration = transition
                .duration_seconds
                .map(|seconds| format!(" after {seconds:.1}s"))
                .unwrap_or_default();
            Some((
                "Desk clear",
                format!("Cat left {place}{duration} ({model_name})."),
                config.pushover_priority_off,
            ))
        }
        _ => None,
    }
}

fn webhook_channel(target: &WebhookTarget) -> String {
    format!("webhook:{}", target.name)
}

/// 120 s, or sooner if the lease would not survive one missed refresh.
fn refresh_interval(ttl_seconds: u32) -> f64 {
    if ttl_seconds == 0 {
        return LEASE_REFRESH_SECONDS;
    }
    LEASE_REFRESH_SECONDS.min(f64::from(ttl_seconds) / 2.0)
}

fn failure(
    channel: String,
    status_code: Option<u16>,
    detail: String,
    attempts: u32,
) -> DeliveryResult {
    DeliveryResult {
        channel,
        ok: false,
        status_code,
        detail,
        attempts,
        timestamp_utc: Utc::now().to_rfc3339(),
    }
}

/// The start of a response body on a single line.
fn excerpt(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let words: Vec<&str> = text.split_whitespace().collect();
    words.join(" ").chars().take(MAX_DETAIL_CHARS).collect()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::testing::{StubTransport, offline, reply};
    use crate::secrets::MemorySecretStore;
    use crate::state_machine::PresenceState;
    use serde_json::Value;

    const WAIT: Duration = Duration::from_secs(20);

    type Delivered = Vec<(Option<String>, DeliveryResult)>;

    struct Fixture {
        dispatcher: NotificationDispatcher,
        transport: Arc<StubTransport>,
        delivered: Arc<Mutex<Delivered>>,
    }

    impl Fixture {
        fn new(
            webhooks: Vec<WebhookTarget>,
            pushover_enabled: bool,
            handler: impl Fn(&HttpRequest) -> Result<HttpResponse, TransportError>
            + Send
            + Sync
            + 'static,
        ) -> Self {
            let config = DetectorConfig {
                pushover_enabled,
                webhooks,
                ..DetectorConfig::default()
            };
            let secrets = MemorySecretStore::new();
            PushoverCredentials::new(&"u".repeat(30), &"a".repeat(30))
                .unwrap()
                .save(&secrets, &config.pushover_credential_target)
                .unwrap();
            secrets
                .write_plain_utf16("CatDeskDetector/webhooks/guard", "", "", "shared secret")
                .unwrap();
            let transport = Arc::new(StubTransport::new(handler));
            let delivered = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&delivered);
            let retry = RetryPolicy {
                first_delay: Duration::from_millis(1),
                ..RetryPolicy::default()
            };
            let dispatcher = NotificationDispatcher::new(
                config,
                Arc::new(secrets),
                transport.clone(),
                retry,
                Arc::new(move |id, result| {
                    lock(&log).push((id.map(str::to_owned), result.clone()));
                }),
            );
            Self {
                dispatcher,
                transport,
                delivered,
            }
        }

        fn send(&self, id: &str, event: &str) {
            let zones = ["desk".to_owned()];
            self.dispatcher
                .enqueue_transition(id, &transition(event), "model", &zones);
        }

        /// Waits for all deliveries and returns the requests and results.
        fn finish(self) -> (Vec<HttpRequest>, Delivered) {
            assert!(self.dispatcher.shutdown(WAIT));
            let delivered = lock(&self.delivered).clone();
            (self.transport.requests(), delivered)
        }
    }

    fn transition(event: &str) -> StateTransition {
        let (state, duration_seconds) = match event {
            "cat_on_desk" => (PresenceState::CatOnDesk, None),
            "cat_off_desk" => (PresenceState::Clear, Some(12.34)),
            _ => (PresenceState::Unknown, Some(5.0)),
        };
        StateTransition {
            event: event.to_owned(),
            state,
            confidence: 0.876,
            duration_seconds,
            timestamp_utc: "2026-12-25T00:00:00+00:00".to_owned(),
        }
    }

    fn webhook(name: &str, kind: WebhookKind) -> WebhookTarget {
        WebhookTarget {
            name: name.to_owned(),
            url: format!("http://{name}.local/hook"),
            kind,
            enabled: true,
            timeout_seconds: 3.0,
            events: vec!["cat_on_desk".to_owned(), "cat_off_desk".to_owned()],
            source_id: "cat-desk-detector".to_owned(),
            ttl_seconds: 300,
            secret_target: None,
        }
    }

    fn accept(request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        let is_pushover = request.url.host_str() == Some("api.pushover.net");
        Ok(reply(200, if is_pushover { r#"{"status":1}"# } else { "" }))
    }

    fn body(request: &HttpRequest) -> Value {
        serde_json::from_slice(&request.body).unwrap()
    }

    #[test]
    fn sends_pushover_text_and_the_webhook_payload() {
        let hook = webhook("lamp", WebhookKind::Generic);
        let fixture = Fixture::new(vec![hook], true, accept);
        fixture.send("e1", "cat_on_desk");
        fixture.send("e2", "cat_off_desk");
        let (requests, delivered) = fixture.finish();

        let (hooks, pushes): (Vec<_>, Vec<_>) = requests
            .iter()
            .partition(|r| r.url.host_str() == Some("lamp.local"));
        assert_eq!(
            body(hooks[0]),
            json!({
                "event": "cat_on_desk",
                "state": "cat_on_desk",
                "timestamp": "2026-12-25T00:00:00+00:00",
                "confidence": 0.876,
                "duration_seconds": null,
                "zones": ["desk"],
                "model": "model",
                "source": "CatDeskDetector",
            })
        );
        assert_eq!(body(hooks[1])["state"], "clear");
        let texts: Vec<_> = pushes
            .iter()
            .map(|r| String::from_utf8(r.body.clone()).unwrap())
            .collect();
        assert!(texts[0].ends_with(
            "&title=Cat+on+desk&message=Cat+detected+on+desk+%28model%2C+conf+0.88%29.&priority=0"
        ));
        assert!(texts[1].ends_with(
            "&title=Desk+clear&message=Cat+left+desk+after+12.3s+%28model%29.&priority=-1"
        ));

        assert_eq!(delivered.len(), 4);
        for channel in ["pushover", "webhook:lamp"] {
            let ids: Vec<_> = delivered
                .iter()
                .filter(|(_, result)| result.channel == channel)
                .map(|(id, result)| {
                    assert!(result.ok && result.attempts == 1);
                    id.as_deref().unwrap()
                })
                .collect();
            assert_eq!(ids, ["e1", "e2"], "{channel}");
        }
    }

    #[test]
    fn a_stuck_webhook_delays_only_itself() {
        let (release, blocked) = mpsc::channel::<()>();
        let blocked = Mutex::new(blocked);
        let hooks = ["stuck", "healthy"].map(|name| webhook(name, WebhookKind::Generic));
        let fixture = Fixture::new(hooks.to_vec(), true, move |request| {
            if request.url.host_str() == Some("stuck.local") {
                // Ends when the sender is dropped.
                let _ = lock(&blocked).recv();
            }
            accept(request)
        });
        fixture.send("e1", "cat_on_desk");
        fixture.send("e2", "cat_off_desk");

        let deadline = Instant::now() + WAIT;
        while lock(&fixture.delivered).len() < 4 {
            assert!(
                Instant::now() < deadline,
                "the stuck webhook blocked others"
            );
            thread::sleep(Duration::from_millis(2));
        }
        let is_stuck = |result: &DeliveryResult| result.channel == "webhook:stuck";
        assert!(!lock(&fixture.delivered).iter().any(|(_, r)| is_stuck(r)));

        drop(release);
        let (_, delivered) = fixture.finish();
        let stuck: Vec<_> = delivered.iter().filter(|(_, r)| is_stuck(r)).collect();
        assert_eq!(stuck[0].0.as_deref(), Some("e1"));
        assert_eq!(stuck[1].0.as_deref(), Some("e2"));
    }

    #[test]
    fn shutdown_gives_up_on_a_stuck_webhook() {
        let (_release, blocked) = mpsc::channel::<()>();
        let blocked = Mutex::new(blocked);
        let hook = webhook("stuck", WebhookKind::Generic);
        let fixture = Fixture::new(vec![hook], false, move |request| {
            let _ = lock(&blocked).recv();
            accept(request)
        });
        fixture.send("e1", "cat_on_desk");
        assert!(!fixture.dispatcher.shutdown(Duration::from_millis(20)));
    }

    #[test]
    fn retries_only_transient_failures_and_counts_attempts() {
        let deliver = |handler: fn(usize) -> Result<HttpResponse, TransportError>| {
            let calls = AtomicUsize::new(0);
            let hook = webhook("lamp", WebhookKind::Generic);
            let fixture = Fixture::new(vec![hook], false, move |_| {
                handler(calls.fetch_add(1, Ordering::Relaxed))
            });
            let result = fixture.dispatcher.test_webhook("lamp").unwrap();
            assert_eq!(fixture.transport.requests().len(), result.attempts as usize);
            assert_eq!(fixture.dispatcher.channel_errors().is_empty(), result.ok);
            (
                result.ok,
                result.status_code,
                result.attempts,
                result.detail,
            )
        };
        assert_eq!(
            deliver(|_| Ok(reply(503, "busy\n now"))),
            (false, Some(503), 3, "HTTP 503: busy now".to_owned())
        );
        assert_eq!(
            deliver(|_| Err(offline())),
            (false, None, 3, "connection refused".to_owned())
        );
        assert_eq!(
            deliver(|_| Ok(reply(404, ""))),
            (false, Some(404), 1, "HTTP 404: ".to_owned())
        );
        assert_eq!(deliver(|_| Ok(reply(302, ""))).2, 1);
        assert_eq!(
            deliver(|call| if call == 0 {
                Err(offline())
            } else {
                Ok(reply(204, ""))
            }),
            (true, Some(204), 2, "ok".to_owned())
        );
    }

    #[test]
    fn pushover_rejections_and_missing_credentials_are_final() {
        let fixture = Fixture::new(Vec::new(), true, |_| {
            Ok(reply(200, r#"{"status":0,"errors":["no devices"]}"#))
        });
        let rejected = fixture.dispatcher.send_pushover("Test", "Hello", 0);
        assert_eq!((rejected.ok, rejected.attempts), (false, 1));
        assert_eq!(rejected.detail, "no devices");
        assert_eq!(
            fixture.dispatcher.channel_errors(),
            BTreeMap::from([("pushover".to_owned(), "no devices".to_owned())])
        );

        fixture.dispatcher.update_config(DetectorConfig {
            pushover_credential_target: "missing".to_owned(),
            ..DetectorConfig::default()
        });
        let missing = fixture.dispatcher.send_pushover("Test", "Hello", 0);
        assert_eq!((missing.ok, missing.attempts), (false, 0));
        assert!(missing.detail.contains("'missing'"));
    }

    #[test]
    fn catguard_is_armed_once_then_refreshed_then_released() {
        let hook = webhook("guard", WebhookKind::Catguard);
        let fixture = Fixture::new(vec![hook], false, accept);
        let wait_until_idle = || {
            let deadline = Instant::now() + WAIT;
            while fixture.dispatcher.has_pending("webhook:guard") {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
        };
        fixture.send("e1", "cat_on_desk");
        wait_until_idle();
        let armed = lock(&fixture.dispatcher.leases)["guard"];
        for second in [1.0, 119.0, 121.0, 122.0, 240.0, 242.0] {
            fixture
                .dispatcher
                .refresh_catguard_leases_at(armed + second);
            wait_until_idle();
        }
        fixture.send("e1", "unknown");
        fixture.send("e2", "cat_off_desk");

        let (requests, delivered) = fixture.finish();
        let sent: Vec<_> = requests
            .iter()
            .map(|request| {
                assert_eq!(request.url.path(), "/hook/v1/guard");
                let body = body(request);
                let action = body["action"].as_str().unwrap().to_owned();
                (action, body["overrideBypass"].as_bool().unwrap())
            })
            .collect();
        let expected = [("on", true), ("on", false), ("on", false), ("off", true)];
        assert_eq!(sent, expected.map(|(action, o)| (action.to_owned(), o)));
        let ids: Vec<_> = delivered.iter().map(|(id, _)| id.as_deref()).collect();
        assert_eq!(ids, [Some("e1"), None, None, Some("e2")]);
    }

    #[test]
    fn refreshes_do_not_pile_up_behind_a_stuck_target() {
        let (release, blocked) = mpsc::channel::<()>();
        let blocked = Mutex::new(blocked);
        let hook = webhook("guard", WebhookKind::Catguard);
        let fixture = Fixture::new(vec![hook], false, move |request| {
            let _ = lock(&blocked).recv();
            accept(request)
        });
        for minutes in 0..60 {
            fixture
                .dispatcher
                .refresh_catguard_leases_at(f64::from(minutes) * 60.0);
        }
        drop(release);
        assert_eq!(fixture.finish().0.len(), 1);
    }

    #[test]
    fn short_leases_are_refreshed_in_time() {
        assert_eq!(refresh_interval(300), 120.0);
        assert_eq!(refresh_interval(60), 30.0);
        assert_eq!(refresh_interval(0), 120.0);
    }

    #[test]
    fn retried_catguard_requests_use_a_new_nonce() {
        let hook = webhook("guard", WebhookKind::Catguard);
        let fixture = Fixture::new(vec![hook], false, |_| Ok(reply(500, "")));
        fixture.send("e1", "cat_on_desk");
        let (requests, _) = fixture.finish();
        let mut nonces: Vec<_> = requests
            .iter()
            .flat_map(|request| &request.headers)
            .filter(|(name, _)| *name == catguard::NONCE_HEADER)
            .map(|(_, nonce)| nonce.clone())
            .collect();
        nonces.sort();
        nonces.dedup();
        assert_eq!(nonces.len(), 3);
    }

    #[test]
    fn testing_catguard_reads_its_status() {
        let hooks = vec![
            webhook("guard", WebhookKind::Catguard),
            webhook("no-secret", WebhookKind::Catguard),
        ];
        let fixture = Fixture::new(hooks, false, |request| {
            assert_eq!(request.method, Method::Get);
            Ok(reply(200, r#"{"ok":true,"protection":"guarded"}"#))
        });
        let ok = fixture.dispatcher.test_webhook("guard").unwrap();
        assert!(ok.ok && ok.detail.contains("guarded"));
        let missing = fixture.dispatcher.test_webhook("no-secret").unwrap();
        assert_eq!((missing.ok, missing.attempts), (false, 0));
        assert!(missing.detail.contains("no shared secret"));
        assert_eq!(fixture.dispatcher.test_webhook("other"), None);
        assert_eq!(
            fixture.transport.requests()[0].url.as_str(),
            "http://guard.local/hook/v1/status"
        );
    }

    #[test]
    fn respects_subscriptions_and_disabled_channels() {
        let subscribed = |name: &str, event: &str| WebhookTarget {
            events: vec![event.to_owned()],
            ..webhook(name, WebhookKind::Generic)
        };
        let disabled = WebhookTarget {
            enabled: false,
            events: vec!["unknown".to_owned()],
            ..webhook("disabled", WebhookKind::Generic)
        };
        let hooks = vec![
            subscribed("arrivals", "cat_on_desk"),
            subscribed("outages", "unknown"),
            disabled,
        ];
        let fixture = Fixture::new(hooks, true, accept);
        fixture.send("e1", "unknown");
        let (requests, _) = fixture.finish();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].url.host_str(), Some("outages.local"));
        assert_eq!(body(&requests[0])["state"], "unknown");
    }

    #[test]
    fn removing_a_webhook_ends_its_worker_after_the_queue() {
        let hook = webhook("lamp", WebhookKind::Generic);
        let fixture = Fixture::new(vec![hook], false, accept);
        fixture.send("e1", "cat_on_desk");
        fixture.dispatcher.update_config(DetectorConfig {
            pushover_enabled: false,
            ..DetectorConfig::default()
        });
        assert!(lock(&fixture.dispatcher.channels).is_empty());
        fixture.send("e2", "cat_off_desk");
        let deadline = Instant::now() + WAIT;
        while lock(&fixture.delivered).is_empty() {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(fixture.finish().1.len(), 1);
    }

    #[test]
    fn a_panicking_callback_does_not_disable_the_channel() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let dispatcher = NotificationDispatcher::new(
            DetectorConfig {
                pushover_enabled: false,
                webhooks: vec![webhook("lamp", WebhookKind::Generic)],
                ..DetectorConfig::default()
            },
            Arc::new(MemorySecretStore::new()),
            Arc::new(StubTransport::new(accept)),
            RetryPolicy::default(),
            Arc::new(move |_, _| {
                assert_ne!(counter.fetch_add(1, Ordering::Relaxed), 0, "first call");
            }),
        );
        let send = || dispatcher.enqueue_transition("e", &transition("cat_on_desk"), "m", &[]);
        send();
        let deadline = Instant::now() + WAIT;
        let worker_is_alive = || {
            let channels = lock(&dispatcher.channels);
            channels["webhook:lamp"].finished.try_recv() == Err(mpsc::TryRecvError::Empty)
        };
        while worker_is_alive() {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        send();
        assert!(dispatcher.shutdown(WAIT));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_panicking_catguard_delivery_clears_pending_so_the_channel_recovers() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let secrets = MemorySecretStore::new();
        secrets
            .write_plain_utf16("CatDeskDetector/webhooks/guard", "", "", "shared secret")
            .unwrap();
        let transport = Arc::new(StubTransport::new(accept));
        let dispatcher = NotificationDispatcher::new(
            DetectorConfig {
                pushover_enabled: false,
                webhooks: vec![webhook("guard", WebhookKind::Catguard)],
                ..DetectorConfig::default()
            },
            Arc::new(secrets),
            transport.clone(),
            RetryPolicy::default(),
            Arc::new(move |_, _| {
                assert_ne!(counter.fetch_add(1, Ordering::Relaxed), 0, "first call");
            }),
        );
        let now = dispatcher.now();
        dispatcher.enqueue_transition("e1", &transition("cat_on_desk"), "m", &[]);
        let deadline = Instant::now() + WAIT;
        while dispatcher.has_pending("webhook:guard") {
            assert!(
                Instant::now() < deadline,
                "pending remained stuck after panic"
            );
            thread::sleep(Duration::from_millis(1));
        }
        // A due CatGuard refresh must not be suppressed by a dead worker's pending count.
        dispatcher.refresh_catguard_leases_at(now + 600.0);
        assert!(dispatcher.shutdown(WAIT));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let requests = transport.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].url.path(), "/hook/v1/guard");
        assert_eq!(body(&requests[0])["action"], "on");
        assert_eq!(body(&requests[0])["overrideBypass"], true);
        assert_eq!(requests[1].url.path(), "/hook/v1/guard");
        assert_eq!(body(&requests[1])["action"], "on");
        assert_eq!(body(&requests[1])["overrideBypass"], false);
    }

    #[test]
    fn system_alerts_are_damped_and_need_pushover() {
        let fixture = Fixture::new(Vec::new(), true, accept);
        let dispatcher = &fixture.dispatcher;
        assert!(dispatcher.send_system_error_alert("camera", "Camera", "Lost"));
        assert!(!dispatcher.send_system_error_alert("camera", "Camera", "Lost"));
        assert!(dispatcher.clear_system_error_alert("camera", "Camera", "Back"));
        assert!(!dispatcher.clear_system_error_alert("camera", "Camera", "Back"));

        dispatcher.update_config(DetectorConfig {
            pushover_enabled: false,
            ..DetectorConfig::default()
        });
        assert!(!dispatcher.send_system_error_alert("storage", "Storage", "Full"));
        // The suppressed alert must not count as announced once Pushover is back.
        dispatcher.update_config(DetectorConfig::default());
        assert!(dispatcher.send_system_error_alert("storage", "Storage", "Full"));

        // A recovery while Pushover is off still ends the incident.
        dispatcher.update_config(DetectorConfig {
            pushover_enabled: false,
            ..DetectorConfig::default()
        });
        assert!(!dispatcher.clear_system_error_alert("storage", "Storage", "Free"));
        dispatcher.update_config(DetectorConfig::default());
        assert!(!dispatcher.clear_system_error_alert("storage", "Storage", "Free"));

        let (requests, delivered) = fixture.finish();
        assert_eq!(requests.len(), 3);
        assert!(
            delivered
                .iter()
                .all(|(id, result)| id.is_none() && result.ok)
        );
    }
}
