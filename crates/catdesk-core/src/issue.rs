//! Sends user-written reports to the FireFun issue intake service.
//!
//! Protocol: fetch a challenge, solve its proof of work, post the report. A report
//! keeps its ID across retries, so the service can recognize one it already has.

use crate::http_client::{HttpRequest, HttpResponse, HttpTransport, Method};
use crate::state_machine::PresenceState;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;
use url::Url;
use uuid::Uuid;

pub const PROJECT: &str = "catdeskdetector";

const BASE_URL: &str = "https://issue-intake.firefungames.workers.dev";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

const MAX_APP_VERSION: usize = 64;
const MAX_OS: usize = 120;
const MAX_SUMMARY: usize = 160;
const MAX_MESSAGE: usize = 4_000;
const MAX_REPLY_TO: usize = 254;
const MAX_LOG_BYTES: usize = 50_000;
const MAX_BODY_BYTES: usize = 65_536;

const MAX_DIFFICULTY: u32 = 24;
/// How many nonces to try between checks for cancellation and expiry.
const CHECK_INTERVAL: u64 = 1_024;
/// Challenges last five minutes.
const CHALLENGE_LIFETIME: Duration = Duration::from_secs(300);
/// Used if the reply does not tell the server's time.
const FALLBACK_CHALLENGE_LIFETIME: Duration = Duration::from_secs(270);

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IssueError {
    #[error("the {0} is missing, too long or contains line breaks")]
    InvalidField(&'static str),
    #[error("the message must be 1 to 4,000 characters long")]
    InvalidMessage,
    #[error("the reply address must be one valid email address or empty")]
    InvalidReplyTo,
    #[error("the diagnostics exceed 50,000 bytes")]
    LogsTooLarge,
    #[error("the report is too large; shorten the message or leave out the diagnostics")]
    BodyTooLarge,
    #[error("the submission was cancelled")]
    Cancelled,
    #[error("the submission challenge expired before it was solved; try again")]
    ChallengeExpired,
    #[error("the reporting service could not be reached: {0}")]
    Network(String),
    /// `code` is the service's error code, such as `rate_limited`.
    #[error("the reporting service refused the report ({code}, HTTP {status})")]
    Refused {
        status: u16,
        code: String,
        retry_after_seconds: Option<u64>,
    },
    #[error("the reporting service sent an unexpected reply")]
    UnexpectedResponse,
}

/// What the user entered, plus the diagnostics if they agreed to send them.
#[derive(Debug, Clone, Default)]
pub struct IssueReportDraft {
    pub app_version: String,
    pub os: String,
    pub summary: String,
    pub message: String,
    pub reply_to: String,
    pub logs: Option<String>,
}

/// A validated report. To retry a failed submission, submit the same value again
/// rather than creating a new one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueReport {
    id: Uuid,
    app_version: String,
    os: Option<String>,
    summary: Option<String>,
    message: String,
    reply_to: Option<String>,
    logs: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueReceipt {
    pub report_id: String,
    /// The service already had this report from an earlier attempt.
    pub duplicate: bool,
}

impl IssueReport {
    pub fn new(draft: &IssueReportDraft) -> Result<Self, IssueError> {
        let app_version = single_line(&draft.app_version, MAX_APP_VERSION)
            .flatten()
            .ok_or(IssueError::InvalidField("app version"))?;
        let os = single_line(&draft.os, MAX_OS).ok_or(IssueError::InvalidField("OS version"))?;
        let summary =
            single_line(&draft.summary, MAX_SUMMARY).ok_or(IssueError::InvalidField("summary"))?;
        let message = trim(&draft.message).to_owned();
        if message.is_empty() || utf16_length(&message) > MAX_MESSAGE {
            return Err(IssueError::InvalidMessage);
        }
        let reply_to = single_line(&draft.reply_to, MAX_REPLY_TO)
            .filter(|reply_to| reply_to.as_deref().is_none_or(is_email))
            .ok_or(IssueError::InvalidReplyTo)?;
        let logs = draft.logs.clone().filter(|logs| !logs.is_empty());
        if logs.as_ref().is_some_and(|logs| logs.len() > MAX_LOG_BYTES) {
            return Err(IssueError::LogsTooLarge);
        }
        let report = Self {
            id: Uuid::new_v4(),
            app_version,
            os,
            summary,
            message,
            reply_to,
            logs,
        };
        // Report a hopeless size now instead of after the proof of work.
        report.body("", "")?;
        Ok(report)
    }

    fn body(&self, token: &str, nonce: &str) -> Result<Vec<u8>, IssueError> {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Payload<'a> {
            report_id: Uuid,
            challenge_token: &'a str,
            challenge_nonce: &'a str,
            project: &'a str,
            app_version: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            os: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            summary: Option<&'a str>,
            message: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            reply_to: Option<&'a str>,
            include_logs: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            logs: Option<&'a str>,
        }

        let body = serde_json::to_vec(&Payload {
            report_id: self.id,
            challenge_token: token,
            challenge_nonce: nonce,
            project: PROJECT,
            app_version: &self.app_version,
            os: self.os.as_deref(),
            summary: self.summary.as_deref(),
            message: &self.message,
            reply_to: self.reply_to.as_deref(),
            include_logs: self.logs.is_some(),
            logs: self.logs.as_deref(),
        })
        .expect("reports always serialize");
        if body.len() > MAX_BODY_BYTES {
            return Err(IssueError::BodyTooLarge);
        }
        Ok(body)
    }
}

struct Challenge {
    token: String,
    difficulty: u32,
    deadline: Instant,
}

pub struct IssueClient {
    transport: Arc<dyn HttpTransport>,
}

impl IssueClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> Self {
        Self { transport }
    }

    /// Submits the report, blocking until the outcome is known. Set `cancelled` from
    /// another thread to stop; a request that is already under way still completes.
    pub fn submit(
        &self,
        report: &IssueReport,
        cancelled: &AtomicBool,
    ) -> Result<IssueReceipt, IssueError> {
        match self.attempt(report, cancelled) {
            // A challenge can expire or be used up. One fresh one is worth a try.
            Err(IssueError::ChallengeExpired) => self.attempt(report, cancelled),
            Err(IssueError::Refused { code, .. }) if code == "invalid_challenge" => {
                self.attempt(report, cancelled)
            }
            result => result,
        }
    }

    fn attempt(
        &self,
        report: &IssueReport,
        cancelled: &AtomicBool,
    ) -> Result<IssueReceipt, IssueError> {
        if cancelled.load(Ordering::Relaxed) {
            return Err(IssueError::Cancelled);
        }
        let challenge = self.fetch_challenge()?;
        let nonce = solve(
            &challenge.token,
            challenge.difficulty,
            challenge.deadline,
            cancelled,
        )?;
        let body = report.body(&challenge.token, &nonce)?;
        self.post(report, body)
    }

    fn fetch_challenge(&self) -> Result<Challenge, IssueError> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            token: String,
            difficulty: u32,
            expires_at: DateTime<Utc>,
        }

        let response = self.send(Method::Get, "/v1/challenge", Vec::new())?;
        let received_at = Instant::now();
        if response.status != 200 {
            return Err(refusal(&response));
        }
        let wire: Wire =
            serde_json::from_slice(&response.body).map_err(|_| IssueError::UnexpectedResponse)?;
        if wire.token.trim().is_empty() || wire.difficulty > MAX_DIFFICULTY {
            return Err(IssueError::UnexpectedResponse);
        }
        // Measure the lifetime on the server's clock, since the local one may be wrong.
        let server_now = response
            .header("date")
            .and_then(|date| DateTime::parse_from_rfc2822(date).ok());
        let lifetime = match server_now {
            Some(server_now) => (wire.expires_at - server_now.to_utc())
                .to_std()
                .unwrap_or_default()
                .min(CHALLENGE_LIFETIME),
            None => FALLBACK_CHALLENGE_LIFETIME,
        };
        Ok(Challenge {
            token: wire.token,
            difficulty: wire.difficulty,
            deadline: received_at + lifetime,
        })
    }

    fn post(&self, report: &IssueReport, body: Vec<u8>) -> Result<IssueReceipt, IssueError> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            ok: bool,
            report_id: Uuid,
            #[serde(default)]
            duplicate: bool,
        }

        let response = self.send(Method::Post, "/v1/reports", body)?;
        if !matches!(response.status, 200 | 201) {
            return Err(refusal(&response));
        }
        serde_json::from_slice::<Wire>(&response.body)
            .ok()
            .filter(|receipt| {
                receipt.ok
                    && receipt.report_id == report.id
                    && (response.status == 201 || receipt.duplicate)
            })
            .map(|receipt| IssueReceipt {
                report_id: receipt.report_id.to_string(),
                duplicate: receipt.duplicate,
            })
            .ok_or(IssueError::UnexpectedResponse)
    }

    fn send(&self, method: Method, path: &str, body: Vec<u8>) -> Result<HttpResponse, IssueError> {
        let mut headers = Vec::new();
        if method == Method::Post {
            headers.push(("Content-Type", "application/json".to_owned()));
        }
        self.transport
            .send(&HttpRequest {
                method,
                url: Url::parse(&format!("{BASE_URL}{path}"))
                    .expect("the service address is valid"),
                headers,
                body,
                timeout: REQUEST_TIMEOUT,
                max_response_bytes: MAX_RESPONSE_BYTES,
            })
            .map_err(|error| IssueError::Network(error.to_string()))
    }
}

fn refusal(response: &HttpResponse) -> IssueError {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Problem {
        error: String,
        retry_after_seconds: Option<u64>,
    }

    let problem: Option<Problem> = serde_json::from_slice(&response.body).ok();
    IssueError::Refused {
        status: response.status,
        retry_after_seconds: problem
            .as_ref()
            .and_then(|problem| problem.retry_after_seconds)
            .or_else(|| response.header("retry-after")?.trim().parse().ok()),
        code: problem.map_or_else(|| "unknown".to_owned(), |problem| problem.error),
    }
}

/// Finds a nonce so that `SHA-256("{token}:{nonce}")` starts with `difficulty` zero bits.
fn solve(
    token: &str,
    difficulty: u32,
    deadline: Instant,
    cancelled: &AtomicBool,
) -> Result<String, IssueError> {
    let prefix = Sha256::new_with_prefix(format!("{token}:"));
    let mut candidate = 0_u64;
    loop {
        if candidate.is_multiple_of(CHECK_INTERVAL) {
            if cancelled.load(Ordering::Relaxed) {
                return Err(IssueError::Cancelled);
            }
            if Instant::now() >= deadline {
                return Err(IssueError::ChallengeExpired);
            }
        }
        let nonce = candidate.to_string();
        if leading_zero_bits(&prefix.clone().chain_update(&nonce).finalize()) >= difficulty {
            return Ok(nonce);
        }
        candidate += 1;
    }
}

fn leading_zero_bits(bytes: &[u8]) -> u32 {
    let zero_bytes = bytes.iter().take_while(|byte| **byte == 0).count();
    let next = bytes.get(zero_bytes).map_or(0, |byte| byte.leading_zeros());
    zero_bytes as u32 * 8 + next
}

/// Trims exactly what ECMAScript `String.trim()` trims on the service, which differs
/// from Rust's `trim` in U+0085 and U+FEFF.
fn trim(text: &str) -> &str {
    text.trim_matches(|c: char| c == '\u{FEFF}' || (c.is_whitespace() && c != '\u{0085}'))
}

fn utf16_length(text: &str) -> usize {
    text.encode_utf16().count()
}

/// The outer `None` means invalid, the inner one blank.
fn single_line(text: &str, max_length: usize) -> Option<Option<String>> {
    let trimmed = trim(text);
    if text.contains(['\n', '\r']) || utf16_length(trimmed) > max_length {
        return None;
    }
    Some((!trimmed.is_empty()).then(|| trimmed.to_owned()))
}

/// The service's rule: an unquoted ASCII local part and a dotted domain name whose
/// last label is alphabetic or punycode.
fn is_email(text: &str) -> bool {
    let Some((local, domain)) = text.split_once('@') else {
        return false;
    };
    let is_atom = |atom: &str| {
        !atom.is_empty()
            && atom
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+/=?^_`{|}~-".contains(&b))
    };
    let is_label = |label: &str| {
        (1..=63).contains(&label.len())
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !label.starts_with('-')
            && !label.ends_with('-')
    };
    let Some((parents, top)) = domain.rsplit_once('.') else {
        return false;
    };
    let is_top = is_label(top)
        && top.len() >= 2
        && (top.bytes().all(|b| b.is_ascii_alphabetic())
            || top.to_ascii_lowercase().starts_with("xn--"));
    local.len() <= 64 && local.split('.').all(is_atom) && parents.split('.').all(is_label) && is_top
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ErrorCounts {
    pub camera: u64,
    pub inference: u64,
    pub storage: u64,
    pub notification: u64,
}

/// The only facts about the running app that may appear in a report.
#[derive(Debug, Clone)]
pub struct StatusSummary {
    pub backend: String,
    pub model_names: Vec<String>,
    pub fps: f64,
    pub uptime_seconds: u64,
    pub state: PresenceState,
    pub errors: ErrorCounts,
    pub webhook_count: usize,
}

/// Builds the diagnostics text to show to the user and, if they agree, to send.
///
/// The text consists of numbers and fixed words. The few values that arrive as text
/// are replaced unless they look exactly like what they are supposed to be, so a
/// custom model name cannot carry a path, an address or a person's name.
pub fn build_allowlisted_diagnostics(version: &str, os: &str, status: &StatusSummary) -> String {
    let models: Vec<&str> = status
        .model_names
        .iter()
        .map(|name| {
            if is_stock_model_name(name) {
                name
            } else {
                "custom"
            }
        })
        .collect();
    let backend = ["directml", "cuda", "cpu", "auto"]
        .into_iter()
        .find(|known| status.backend.eq_ignore_ascii_case(known))
        .unwrap_or("other");
    let state = match status.state {
        PresenceState::Clear => "clear",
        PresenceState::CatOnDesk => "cat on desk",
        PresenceState::Unknown => "unknown",
    };
    let errors = status.errors;
    [
        format!("App version: {}", known_version(version)),
        format!("Windows version: {}", known_os(os)),
        format!("Architecture: {}", std::env::consts::ARCH),
        format!("Backend: {backend}"),
        format!("Models: {}", models.join(", ")),
        format!("FPS: {:.1}", status.fps),
        format!("Uptime: {} s", status.uptime_seconds),
        format!("State: {state}"),
        format!(
            "Errors: camera {}, inference {}, storage {}, notification {}",
            errors.camera, errors.inference, errors.storage, errors.notification
        ),
        format!("Webhooks: {}", status.webhook_count),
    ]
    .join("\n")
}

/// Such as `rtdetr-l` or `yolo11m-seg`: a known family with an official variant.
fn is_stock_model_name(name: &str) -> bool {
    if let Some(size) = name.strip_prefix("rtdetr-") {
        return matches!(size, "l" | "x");
    }
    let Some(variant) = name.strip_prefix("yolo") else {
        return false;
    };
    let variant = variant.strip_prefix('v').unwrap_or(variant);
    let variant = variant.strip_suffix("-seg").unwrap_or(variant);
    let size = variant.trim_start_matches(|c: char| c.is_ascii_digit());
    (1..=2).contains(&(variant.len() - size.len()))
        && matches!(size, "n" | "s" | "m" | "b" | "l" | "x")
}

fn known_version(version: &str) -> &str {
    let is_version = version.split('.').count() == 3
        && version
            .split('.')
            .all(|part| part.parse::<u16>().is_ok_and(|_| !part.starts_with('+')));
    if is_version { version } else { "unknown" }
}

/// Accepts words from a fixed list and numbers, such as `Windows 11 (build 26100)`.
fn known_os(os: &str) -> &str {
    let is_known = os
        .split([' ', '(', ')', ',', '.'])
        .filter(|word| !word.is_empty())
        .all(|word| {
            word.len() <= 6 && word.bytes().all(|b| b.is_ascii_digit())
                || [
                    "Microsoft",
                    "Windows",
                    "Server",
                    "Home",
                    "Pro",
                    "Enterprise",
                    "Education",
                    "Version",
                    "Build",
                ]
                .iter()
                .any(|known| known.eq_ignore_ascii_case(word))
        });
    if is_known && os.to_ascii_lowercase().contains("windows") {
        os
    } else {
        "unknown"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::TransportError;
    use crate::http_client::testing::{StubTransport, offline, reply};
    use serde_json::{Value, json};
    use std::sync::Mutex;

    fn draft() -> IssueReportDraft {
        IssueReportDraft {
            app_version: "0.2.0".to_owned(),
            os: "Windows 11 (build 26100)".to_owned(),
            message: "The camera stopped.".to_owned(),
            ..IssueReportDraft::default()
        }
    }

    fn validate(change: impl FnOnce(&mut IssueReportDraft)) -> Result<IssueReport, IssueError> {
        let mut draft = draft();
        change(&mut draft);
        IssueReport::new(&draft)
    }

    type Reply = Result<HttpResponse, TransportError>;

    fn challenge(token: &str, difficulty: u32) -> Reply {
        let body = json!({
            "token": token,
            "difficulty": difficulty,
            "expiresAt": "2026-12-25T12:05:00.000Z",
        });
        Ok(HttpResponse {
            headers: vec![(
                "date".to_owned(),
                "Fri, 25 Dec 2026 12:00:00 GMT".to_owned(),
            )],
            ..reply(200, &body.to_string())
        })
    }

    fn refused(status: u16, code: &str) -> Reply {
        Ok(reply(
            status,
            &json!({ "ok": false, "error": code }).to_string(),
        ))
    }

    /// Answers requests in order. A `None` accepts the posted report with HTTP 201.
    fn submit(
        report: &IssueReport,
        replies: Vec<Option<Reply>>,
    ) -> (Result<IssueReceipt, IssueError>, Vec<HttpRequest>) {
        let expected = replies.len();
        let replies = Mutex::new(replies.into_iter());
        let transport = Arc::new(StubTransport::new(move |request| {
            let next = replies.lock().unwrap().next().expect("unexpected request");
            next.unwrap_or_else(|| {
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                let receipt = json!({ "ok": true, "reportId": body["reportId"] });
                Ok(reply(201, &receipt.to_string()))
            })
        }));
        let client = IssueClient::new(transport.clone());
        let result = client.submit(report, &AtomicBool::new(false));
        let requests = transport.requests();
        assert_eq!(requests.len(), expected);
        (result, requests)
    }

    #[test]
    fn solves_the_challenge_and_posts_the_report() {
        let report = validate(|d| d.logs = Some("State: clear".to_owned())).unwrap();
        let (result, requests) = submit(&report, vec![Some(challenge("tok/en", 10)), None]);
        assert_eq!(
            result.unwrap(),
            IssueReceipt {
                report_id: report.id.to_string(),
                duplicate: false
            }
        );
        assert_eq!(requests[0].method, Method::Get);
        assert_eq!(requests[0].url.as_str(), format!("{BASE_URL}/v1/challenge"));
        assert_eq!(requests[1].method, Method::Post);
        assert_eq!(requests[1].url.as_str(), format!("{BASE_URL}/v1/reports"));

        let mut body: Value = serde_json::from_slice(&requests[1].body).unwrap();
        let nonce = body["challengeNonce"].take();
        let digest = Sha256::digest(format!("tok/en:{}", nonce.as_str().unwrap()));
        assert!(leading_zero_bits(&digest) >= 10);
        // The service rejects unknown fields, so this must be the complete list.
        assert_eq!(
            body,
            json!({
                "reportId": report.id,
                "challengeToken": "tok/en",
                "challengeNonce": null,
                "project": "catdeskdetector",
                "appVersion": "0.2.0",
                "os": "Windows 11 (build 26100)",
                "message": "The camera stopped.",
                "includeLogs": true,
                "logs": "State: clear",
            })
        );
    }

    #[test]
    fn retries_a_rejected_challenge_once_with_the_same_report() {
        let report = validate(|_| {}).unwrap();
        let rejected = || Some(refused(400, "invalid_challenge"));
        let (result, requests) = submit(
            &report,
            vec![
                Some(challenge("one", 0)),
                rejected(),
                Some(challenge("two", 0)),
                None,
            ],
        );
        assert!(result.is_ok());
        let id = |index: usize| {
            serde_json::from_slice::<Value>(&requests[index].body).unwrap()["reportId"].clone()
        };
        assert_eq!(id(1), id(3));

        let (result, _) = submit(
            &report,
            vec![
                Some(challenge("one", 0)),
                rejected(),
                Some(challenge("two", 0)),
                rejected(),
            ],
        );
        assert!(matches!(
            result,
            Err(IssueError::Refused { status: 400, .. })
        ));
    }

    #[test]
    fn an_expired_challenge_is_replaced_once() {
        let expired = || {
            let mut response = challenge("old", 0).unwrap();
            response.headers[0].1 = "Fri, 25 Dec 2026 12:05:00 GMT".to_owned();
            Some(Ok(response))
        };
        let report = validate(|_| {}).unwrap();
        let (result, _) = submit(&report, vec![expired(), Some(challenge("new", 0)), None]);
        assert!(result.is_ok());
        let (result, _) = submit(&report, vec![expired(), expired()]);
        assert_eq!(result, Err(IssueError::ChallengeExpired));
    }

    #[test]
    fn passes_on_refusals_and_retry_hints() {
        let report = validate(|_| {}).unwrap();
        let post = |response: Reply| {
            submit(&report, vec![Some(challenge("t", 0)), Some(response)])
                .0
                .unwrap_err()
        };
        let refusal = |status, code: &str, retry_after_seconds| IssueError::Refused {
            status,
            code: code.to_owned(),
            retry_after_seconds,
        };
        assert_eq!(
            post(refused(400, "invalid_report")),
            refusal(400, "invalid_report", None)
        );
        assert_eq!(
            post(Ok(reply(
                429,
                r#"{"error":"rate_limited","retryAfterSeconds":60}"#
            ))),
            refusal(429, "rate_limited", Some(60))
        );
        let mut html = reply(503, "<html>");
        html.headers
            .push(("retry-after".to_owned(), "7".to_owned()));
        assert_eq!(post(Ok(html)), refusal(503, "unknown", Some(7)));
        assert!(matches!(post(Err(offline())), IssueError::Network(_)));
    }

    #[test]
    fn accepts_only_receipts_for_this_report() {
        let report = validate(|_| {}).unwrap();
        let post = |status, receipt: Value| {
            let response = Ok(reply(status, &receipt.to_string()));
            submit(&report, vec![Some(challenge("t", 0)), Some(response)]).0
        };
        let id = report.id.to_string().to_uppercase();
        let duplicate = post(
            200,
            json!({ "ok": true, "reportId": id, "duplicate": true }),
        );
        assert!(duplicate.unwrap().duplicate);
        for (status, receipt) in [
            (200, json!({ "ok": true, "reportId": id })),
            (201, json!({ "ok": false, "reportId": id })),
            (201, json!({ "ok": true, "reportId": Uuid::new_v4() })),
            (201, json!({})),
        ] {
            assert_eq!(post(status, receipt), Err(IssueError::UnexpectedResponse));
        }
    }

    #[test]
    fn refuses_unreasonable_challenges() {
        let report = validate(|_| {}).unwrap();
        for bad in [
            challenge("t", 25),
            challenge(" ", 1),
            Ok(reply(200, "<html>")),
        ] {
            let (result, _) = submit(&report, vec![Some(bad)]);
            assert_eq!(result, Err(IssueError::UnexpectedResponse));
        }
    }

    #[test]
    fn solving_is_exact_and_can_be_stopped() {
        let later = Instant::now() + Duration::from_secs(60);
        let running = AtomicBool::new(false);
        assert_eq!(solve("token", 0, later, &running).unwrap(), "0");
        let nonce: u64 = solve("token", 8, later, &running).unwrap().parse().unwrap();
        let bits = |n: u64| leading_zero_bits(&Sha256::digest(format!("token:{n}")));
        assert!(bits(nonce) >= 8);
        assert!((0..nonce).all(|n| bits(n) < 8));

        assert_eq!(leading_zero_bits(&[0xFF]), 0);
        assert_eq!(leading_zero_bits(&[0x00, 0x1F]), 11);
        assert_eq!(leading_zero_bits(&[0x00, 0x00]), 16);

        assert_eq!(
            solve("token", 24, Instant::now(), &running),
            Err(IssueError::ChallengeExpired)
        );
        assert_eq!(
            solve("token", 24, later, &AtomicBool::new(true)),
            Err(IssueError::Cancelled)
        );
        let transport = Arc::new(StubTransport::new(|_| panic!("no request expected")));
        let result =
            IssueClient::new(transport).submit(&validate(|_| {}).unwrap(), &AtomicBool::new(true));
        assert_eq!(result, Err(IssueError::Cancelled));
    }

    #[test]
    fn validates_lengths_in_utf16_units_after_trimming() {
        // The emoji is two UTF-16 units.
        let at_limit = format!("\u{FEFF} {}🐈\n", "a".repeat(3_998));
        assert!(validate(|d| d.message = at_limit).is_ok());
        for invalid in [format!("{}🐈", "a".repeat(3_999)), " \n".to_owned()] {
            assert_eq!(
                validate(|d| d.message = invalid).err(),
                Some(IssueError::InvalidMessage)
            );
        }
        assert_eq!(validate(|d| d.summary = " ".into()).unwrap().summary, None);
        assert!(validate(|d| d.summary = "a".repeat(160)).is_ok());
        for invalid in ["a".repeat(161), "two\nlines".to_owned()] {
            assert_eq!(
                validate(|d| d.summary = invalid).err(),
                Some(IssueError::InvalidField("summary"))
            );
        }
        assert!(validate(|d| d.app_version = " ".into()).is_err());
    }

    #[test]
    fn limits_logs_and_the_escaped_body() {
        assert!(validate(|d| d.logs = Some("a".repeat(50_000))).is_ok());
        assert_eq!(
            validate(|d| d.logs = Some("a".repeat(50_001))).err(),
            Some(IssueError::LogsTooLarge)
        );
        assert_eq!(
            validate(|d| d.logs = Some("\\".repeat(40_000))).err(),
            Some(IssueError::BodyTooLarge)
        );
    }

    #[test]
    fn validates_reply_addresses() {
        for valid in [
            "",
            " a@b.co ",
            "first.last+tag@sub.example.org",
            "a@b.xn--p1ai",
        ] {
            assert!(validate(|d| d.reply_to = valid.into()).is_ok(), "{valid}");
        }
        let long_local = format!("{}@example.org", "a".repeat(65));
        for invalid in [
            "plain",
            "a@b",
            "a@b@c.co",
            ".a@b.co",
            "a..b@c.co",
            "a@-b.co",
            "a@b..co",
            "a@b.c",
            "a@127.0.0.1",
            "a b@c.co",
            "ä@b.co",
            "a@b.co, c@d.co",
            &long_local,
        ] {
            assert_eq!(
                validate(|d| d.reply_to = invalid.into()).err(),
                Some(IssueError::InvalidReplyTo),
                "{invalid}"
            );
        }
    }

    fn status() -> StatusSummary {
        StatusSummary {
            backend: "DirectML".to_owned(),
            model_names: vec!["rtdetr-l".to_owned(), "yolo11m-seg".to_owned()],
            fps: 3.96,
            uptime_seconds: 3_600,
            state: PresenceState::CatOnDesk,
            errors: ErrorCounts {
                camera: 1,
                ..ErrorCounts::default()
            },
            webhook_count: 2,
        }
    }

    #[test]
    fn diagnostics_contain_only_the_allowlisted_lines() {
        assert_eq!(
            build_allowlisted_diagnostics("0.2.0", "Windows 11 (build 26100)", &status()),
            format!(
                "App version: 0.2.0\n\
                 Windows version: Windows 11 (build 26100)\n\
                 Architecture: {}\n\
                 Backend: directml\n\
                 Models: rtdetr-l, yolo11m-seg\n\
                 FPS: 4.0\n\
                 Uptime: 3600 s\n\
                 State: cat on desk\n\
                 Errors: camera 1, inference 0, storage 0, notification 0\n\
                 Webhooks: 2",
                std::env::consts::ARCH
            )
        );
    }

    #[test]
    fn diagnostics_replace_free_text() {
        let leak = "secret";
        let status = StatusSummary {
            backend: leak.to_owned(),
            model_names: [
                "secret",
                "yolo-secret",
                "yolo11m-secret",
                "http://10.0.0.1/secret",
                "rtdetr-secret",
                "yolo1921681",
            ]
            .map(str::to_owned)
            .to_vec(),
            ..status()
        };
        let text = build_allowlisted_diagnostics("0.2.secret", "Windows 11 secret", &status);
        assert!(!text.contains(leak), "{text}");
        assert!(text.contains("Models: custom, custom, custom, custom, custom, custom\n"));
        assert!(text.contains("Backend: other\n"));
        assert!(text.starts_with("App version: unknown\nWindows version: unknown\n"));
        assert_eq!(known_os("Windows 10.0.26300"), "Windows 10.0.26300");
        for stock in ["yolov8n", "yolo26x-seg", "rtdetr-x"] {
            assert!(is_stock_model_name(stock), "{stock}");
        }
    }
}
