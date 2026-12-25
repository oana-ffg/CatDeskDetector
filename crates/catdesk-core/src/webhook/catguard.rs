//! CatGuard's signed webhook protocol, as specified in its `docs/WEBHOOKS.md`.

use crate::config::WebhookTarget;
use crate::http_client::{HttpRequest, Method};
use chrono::Utc;
use hmac::{Hmac, KeyInit, Mac};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::time::Duration;
use url::Url;

pub const TIMESTAMP_HEADER: &str = "X-CatGuard-Timestamp";
pub const NONCE_HEADER: &str = "X-CatGuard-Nonce";
pub const SIGNATURE_HEADER: &str = "X-CatGuard-Signature";

const GUARD_PATH: &str = "/v1/guard";
const STATUS_PATH: &str = "/v1/status";
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardRequest {
    /// A cat arrived. Overrides a manual bypass on the receiver.
    Arm,
    /// The cat is still there. Extends the lease but respects a manual bypass.
    Refresh,
    Release,
}

/// Signs a request. `path` excludes any query string.
pub fn sign(
    secret: &str,
    method: Method,
    path: &str,
    timestamp: i64,
    nonce: &str,
    body: &[u8],
) -> String {
    let canonical = format!(
        "{}\n{path}\n{timestamp}\n{nonce}\n{}",
        method.as_str(),
        hex::encode(Sha256::digest(body)),
    );
    let mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
        .expect("HMAC accepts keys of any length")
        .chain_update(canonical);
    format!("v1={}", hex::encode(mac.finalize().into_bytes()))
}

/// Builds a freshly signed `POST /v1/guard`. The receiver rejects a repeated nonce,
/// so build a new request for every attempt.
pub(super) fn guard_request(
    target: &WebhookTarget,
    secret: &str,
    request: GuardRequest,
) -> Result<HttpRequest, String> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Body<'a> {
        source: &'a str,
        action: &'a str,
        override_bypass: bool,
        force_rearm: bool,
        ttl_seconds: u32,
    }

    let body = serde_json::to_vec(&Body {
        source: &target.source_id,
        action: match request {
            GuardRequest::Arm | GuardRequest::Refresh => "on",
            GuardRequest::Release => "off",
        },
        override_bypass: request != GuardRequest::Refresh,
        force_rearm: false,
        ttl_seconds: target.ttl_seconds,
    })
    .map_err(|error| error.to_string())?;
    signed_request(target, secret, Method::Post, GUARD_PATH, body)
}

/// Builds a signed `GET /v1/status`, which checks address and secret without
/// changing the receiver's state.
pub(super) fn status_request(target: &WebhookTarget, secret: &str) -> Result<HttpRequest, String> {
    signed_request(target, secret, Method::Get, STATUS_PATH, Vec::new())
}

fn signed_request(
    target: &WebhookTarget,
    secret: &str,
    method: Method,
    endpoint: &str,
    body: Vec<u8>,
) -> Result<HttpRequest, String> {
    let url = endpoint_url(&target.url, endpoint)?;
    let timestamp = Utc::now().timestamp();
    let mut nonce = [0; 16];
    getrandom::fill(&mut nonce)
        .map_err(|error| format!("the system random number generator failed: {error}"))?;
    let nonce = hex::encode(nonce);
    let signature = sign(secret, method, url.path(), timestamp, &nonce, &body);
    let mut headers = vec![
        (TIMESTAMP_HEADER, timestamp.to_string()),
        (NONCE_HEADER, nonce),
        (SIGNATURE_HEADER, signature),
    ];
    if method == Method::Post {
        headers.push(("Content-Type", "application/json".to_owned()));
    }
    Ok(HttpRequest {
        method,
        url,
        headers,
        body,
        timeout: Duration::from_secs_f64(target.timeout_seconds),
        max_response_bytes: MAX_RESPONSE_BYTES,
    })
}

/// Appends an endpoint to a base URL, which may end in slashes or, as CatGuard
/// itself allows, already name one of the endpoints.
fn endpoint_url(base: &str, endpoint: &str) -> Result<Url, String> {
    let mut url = Url::parse(base.trim()).map_err(|error| format!("invalid URL: {error}"))?;
    let path = url.path().trim_end_matches('/');
    let base_path = [GUARD_PATH, STATUS_PATH, "/v1/health"]
        .iter()
        .find_map(|known| path.strip_suffix(known))
        .unwrap_or(path);
    let path = format!("{base_path}{endpoint}");
    url.set_path(&path);
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WebhookKind;

    const SECRET: &str = "test-secret-0123456789abcdef";

    fn target(url: &str) -> WebhookTarget {
        WebhookTarget {
            name: "guard".to_owned(),
            url: url.to_owned(),
            kind: WebhookKind::Catguard,
            enabled: true,
            timeout_seconds: 3.0,
            events: Vec::new(),
            source_id: "cat-desk-detector".to_owned(),
            ttl_seconds: 300,
            secret_target: None,
        }
    }

    #[test]
    fn matches_the_documented_test_vectors() {
        assert_eq!(
            sign(
                SECRET,
                Method::Post,
                "/v1/guard",
                1_798_142_400,
                "0123456789abcdef0123456789abcdef",
                br#"{"source":"cat-desk-detector","action":"on"}"#,
            ),
            "v1=dbcdae772e74b647d08014c0c011b668a36c60a0e76660efabd712cbe03d52ef"
        );
        assert_eq!(
            sign(
                SECRET,
                Method::Get,
                "/v1/status",
                1_798_142_400,
                "fedcba9876543210fedcba9876543210",
                b"",
            ),
            "v1=728cb673c226742de49cd3d6581a2941a766ef126b1495002dc7ea4ff5fe8677"
        );
    }

    #[test]
    fn guard_bodies_differ_only_where_the_protocol_needs_it() {
        let body = |request| {
            let request = guard_request(&target("http://desk.local:38471"), SECRET, request);
            String::from_utf8(request.unwrap().body).unwrap()
        };
        assert_eq!(
            body(GuardRequest::Arm),
            r#"{"source":"cat-desk-detector","action":"on","overrideBypass":true,"forceRearm":false,"ttlSeconds":300}"#
        );
        assert_eq!(
            body(GuardRequest::Refresh),
            r#"{"source":"cat-desk-detector","action":"on","overrideBypass":false,"forceRearm":false,"ttlSeconds":300}"#
        );
        assert_eq!(
            body(GuardRequest::Release),
            r#"{"source":"cat-desk-detector","action":"off","overrideBypass":true,"forceRearm":false,"ttlSeconds":300}"#
        );
    }

    #[test]
    fn signs_exactly_what_is_sent_with_a_fresh_nonce() {
        let build = || {
            guard_request(
                &target("http://desk.local:38471/"),
                SECRET,
                GuardRequest::Arm,
            )
            .unwrap()
        };
        let request = build();
        let header = |request: &HttpRequest, name| {
            let found = request.headers.iter().find(|(header, _)| *header == name);
            found.unwrap().1.clone()
        };
        let nonce = header(&request, NONCE_HEADER);
        assert_eq!(nonce.len(), 32);
        assert_ne!(nonce, header(&build(), NONCE_HEADER));
        let timestamp: i64 = header(&request, TIMESTAMP_HEADER).parse().unwrap();
        assert!((Utc::now().timestamp() - timestamp).abs() <= 5);
        assert_eq!(
            header(&request, SIGNATURE_HEADER),
            sign(
                SECRET,
                Method::Post,
                request.url.path(),
                timestamp,
                &nonce,
                &request.body
            )
        );
    }

    #[test]
    fn normalizes_the_base_url() {
        for (base, expected) in [
            (
                "http://desk.local:38471",
                "http://desk.local:38471/v1/status",
            ),
            (
                "http://desk.local:38471//",
                "http://desk.local:38471/v1/status",
            ),
            (
                "http://desk.local:38471/v1/guard",
                "http://desk.local:38471/v1/status",
            ),
            (
                "https://example.org/proxy/?q=1#f",
                "https://example.org/proxy/v1/status",
            ),
        ] {
            let request = status_request(&target(base), SECRET).unwrap();
            assert_eq!(request.url.as_str(), expected);
            assert!(request.body.is_empty());
        }
        assert!(status_request(&target("not a url"), SECRET).is_err());
    }
}
