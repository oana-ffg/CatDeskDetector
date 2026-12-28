//! Axum HTTP/LAN server, live LAN bind supervisor (`127.0.0.1` <-> `0.0.0.0`),
//! TrustedHost + Origin host/port CSRF guards, scrypt cookie auth, loopback-only
//! WebView2 desktop token bypass, partial config PATCH, and async MJPEG live stream.

use crate::autostart;
use crate::ipc_server::{check_updates_blocking, windows_build_number};
use crate::tray::{TrayBadge, TrayState};
use crate::window::{UiCommand, UiHandle};
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, Query, Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, COOKIE, HOST, ORIGIN, SET_COOKIE};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use catdesk_core::auth::{AuthError, SESSION_TTL_SECONDS, WebAuthManager};
use catdesk_core::config::{
    DetectorConfig, PointNorm, WebhookKind, WebhookTarget, detect_local_lan_ip,
};
use catdesk_core::http_client::HttpTransport;
use catdesk_core::issue::{
    IssueClient, IssueReport, IssueReportDraft, build_allowlisted_diagnostics,
};
use catdesk_core::logger_store::ReviewLabel;
use catdesk_core::secrets::SecretStore;
use catdesk_core::state_machine::PresenceState;
use catdesk_core::webhook::pushover::{PushoverCredentials, validate_pushover_credentials};
use catdesk_vision::DetectorEngine;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tokio::sync::{Notify, watch};

const INDEX_HTML: &str = include_str!("assets/index.html");
const LOGIN_HTML: &str = include_str!("assets/login.html");
const SESSION_COOKIE: &str = "catdesk_session";
const DESKTOP_COOKIE: &str = "catdesk_desktop";
const REBIND_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

pub struct AppShared {
    pub engine: Arc<DetectorEngine>,
    pub auth: Arc<WebAuthManager>,
    pub secrets: Arc<dyn SecretStore>,
    pub transport: Arc<dyn HttpTransport>,
    pub ui: UiHandle,
    pub desktop_token: String,
    pub exe_path: PathBuf,
    pub lan_rebind_tx: watch::Sender<(String, u16)>,
    pub bound_addr: std::sync::RwLock<String>,
    pub bind_error: std::sync::RwLock<Option<String>>,
    pub shutdown_notify: Arc<Notify>,
}

pub enum RemoveWebhookError {
    NotFound,
    Other(String),
}

impl AppShared {
    pub fn lan_urls(&self) -> Vec<String> {
        let cfg = self.engine.config();
        let mut urls = Vec::new();
        if cfg.lan_enabled || cfg.host == "0.0.0.0" {
            if let Some(ip) = detect_local_lan_ip() {
                urls.push(format!("http://{ip}:{}", cfg.port));
            }
            if let Ok(name) = std::env::var("COMPUTERNAME") {
                let low = name.trim().to_ascii_lowercase();
                if !low.is_empty() {
                    urls.push(format!("http://{low}.local:{}", cfg.port));
                }
            }
        }
        urls
    }

    pub fn full_status_json(&self) -> Value {
        let eng = self.engine.status();
        let cfg = self.engine.config();
        let pushover_configured =
            PushoverCredentials::load(&*self.secrets, &cfg.pushover_credential_target).is_ok();
        let (auth_configured, auth_error) = match self.auth.is_configured() {
            Ok(v) => (v, None),
            Err(e) => {
                tracing::error!(%e, "Failed reading web login credential status");
                (false, Some(e.to_string()))
            }
        };
        let bound_addr = self
            .bound_addr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let bind_error = self
            .bind_error
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut val = serde_json::to_value(&eng).unwrap_or_else(|_| json!({}));
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "lan_enabled".into(),
                json!(cfg.lan_enabled || cfg.host == "0.0.0.0"),
            );
            obj.insert("bound_addr".into(), json!(bound_addr));
            obj.insert("bind_error".into(), json!(bind_error));
            obj.insert("lan_urls".into(), json!(self.lan_urls()));
            obj.insert("pushover_configured".into(), json!(pushover_configured));
            obj.insert("auth_configured".into(), json!(auth_configured));
            obj.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
            if let Some(err) = auth_error
                && let Some(errors_obj) = obj.get_mut("errors").and_then(Value::as_object_mut)
            {
                errors_obj.insert("auth".into(), json!(err));
            }
        }
        val
    }

    pub fn build_tray_state(&self) -> TrayState {
        let eng = self.engine.status();
        let cfg = self.engine.config();
        let has_err =
            eng.errors.engine.is_some() || eng.errors.storage.is_some() || !eng.camera.connected;
        let (badge, label) = if eng.paused {
            (TrayBadge::Paused, "Paused".to_string())
        } else if eng.state == PresenceState::CatOnDesk {
            (TrayBadge::CatOnDesk, "Cat on Desk!".to_string())
        } else if has_err || eng.state == PresenceState::Unknown {
            (
                TrayBadge::Error,
                if !eng.camera.connected {
                    "Camera Offline".to_string()
                } else {
                    "Attention Needed".to_string()
                },
            )
        } else {
            (TrayBadge::Clear, "Desk Clear".to_string())
        };
        TrayState {
            badge,
            status_label: label,
            paused: eng.paused,
            lan_enabled: cfg.lan_enabled || cfg.host == "0.0.0.0",
            autostart: autostart::is_autostart_enabled().unwrap_or(cfg.start_at_login),
        }
    }

    pub fn sync_tray_now(&self) {
        self.ui.send(UiCommand::UpdateTray(self.build_tray_state()));
    }

    pub fn sync_lan_from_config(&self, cfg: &DetectorConfig) {
        let next = (cfg.effective_bind_host().to_string(), cfg.port);
        let _ = self.lan_rebind_tx.send(next);
    }

    pub fn set_lan_enabled(&self, enabled: bool) -> Result<Vec<String>, String> {
        let saved = self.engine.update_config(|cfg| {
            cfg.lan_enabled = enabled;
            cfg.host = if enabled {
                "0.0.0.0".into()
            } else {
                "127.0.0.1".into()
            };
            if enabled
                && let Some(ip) = detect_local_lan_ip()
                && !cfg.allowed_hosts.contains(&ip)
            {
                cfg.allowed_hosts.push(ip);
            }
        })?;
        self.sync_lan_from_config(&saved);
        self.sync_tray_now();
        Ok(self.lan_urls())
    }

    pub fn set_autostart(&self, enabled: bool) -> Result<(), String> {
        autostart::set_autostart(enabled, &self.exe_path)?;
        let _ = self.engine.update_config(|cfg| {
            cfg.start_at_login = enabled;
        })?;
        self.sync_tray_now();
        Ok(())
    }

    pub fn save_webhook(
        &self,
        target: WebhookTarget,
        secret: Option<&str>,
    ) -> Result<Vec<WebhookTarget>, String> {
        let saved = self.engine.update_config_then(
            |cfg| {
                let key = target.effective_secret_target();
                cfg.webhooks.retain(|h| h.name != target.name);
                cfg.webhooks.push(target);
                Ok(key)
            },
            |key| {
                let clean = secret
                    .unwrap_or_default()
                    .trim_start_matches('\u{feff}')
                    .trim();
                if clean.is_empty() {
                    return Ok(());
                }
                self.secrets
                    .write_plain_utf16(
                        &key,
                        "CatDeskDetector Webhook",
                        "HMAC shared secret for CatDeskDetector webhook",
                        clean,
                    )
                    .map_err(|e| format!("Failed saving webhook secret: {e}"))
            },
        )?;
        Ok(saved.webhooks)
    }

    pub fn remove_webhook(&self, name: &str) -> Result<Vec<WebhookTarget>, RemoveWebhookError> {
        let mut not_found = false;
        let saved = self
            .engine
            .update_config_then(
                |cfg| {
                    let Some(pos) = cfg.webhooks.iter().position(|h| h.name == name) else {
                        not_found = true;
                        return Err("webhook not found".into());
                    };
                    Ok(cfg.webhooks.remove(pos).effective_secret_target())
                },
                |key| {
                    self.secrets
                        .delete(&key)
                        .map_err(|e| format!("Failed deleting stored secret: {e}"))
                },
            )
            .map_err(|e| {
                if not_found {
                    RemoveWebhookError::NotFound
                } else {
                    RemoveWebhookError::Other(e)
                }
            })?;
        Ok(saved.webhooks)
    }
}

pub fn build_router(app: Arc<AppShared>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/login", get(login_handler))
        .route("/api/auth/status", get(auth_status_handler))
        .route("/api/auth/setup", post(auth_setup_handler))
        .route("/api/auth/login", post(auth_login_handler))
        .route("/api/auth/logout", post(auth_logout_handler))
        .route("/api/auth/set-password", post(auth_set_password_handler))
        .route(
            "/api/auth/change-password",
            post(auth_change_password_handler),
        )
        .route(
            "/api/auth/reset-password",
            post(auth_reset_password_handler),
        )
        .route("/api/auth/logout-all", post(auth_logout_all_handler))
        .route("/api/status", get(status_handler))
        .route(
            "/api/config",
            get(get_config_handler)
                .put(put_config_handler)
                .patch(patch_config_handler),
        )
        .route("/api/zone", put(put_zone_handler))
        .route("/api/pause", post(pause_handler))
        .route("/api/preview-mask", post(preview_mask_handler))
        .route("/api/lan", post(lan_toggle_handler))
        .route("/api/autostart", post(autostart_handler))
        .route("/api/pushover/credentials", post(pushover_creds_handler))
        .route("/api/test-pushover", post(test_pushover_handler))
        .route("/api/webhooks", post(add_webhook_handler))
        .route("/api/webhooks/{name}", delete(remove_webhook_handler))
        .route("/api/webhooks/{name}/test", post(test_webhook_handler))
        .route("/api/manual-capture", post(manual_capture_handler))
        .route("/api/summary", get(summary_handler))
        .route("/api/events", get(events_handler))
        .route("/api/comparisons", get(comparisons_handler))
        .route(
            "/api/comparisons/{id}/label",
            post(label_comparison_handler),
        )
        .route("/snapshots/{filename}", get(snapshot_handler))
        .route("/stream.mjpg", get(mjpeg_stream_handler))
        .route("/api/update/check", post(update_check_handler))
        .route("/api/issue/diagnostics", get(issue_diagnostics_handler))
        .route("/api/issue/submit", post(issue_submit_handler))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&app),
            security_and_auth_middleware,
        ))
        .with_state(app)
}

/// Runs the Axum server and dynamically rebinds whenever `lan_rebind_rx` changes
/// (`127.0.0.1:<port>` <-> `0.0.0.0:<port>`). Enforces a 2s graceful drain cap so a
/// stalled or slow-loris TCP client can never block LAN toggling or shutdown.
pub async fn run_server_supervisor(
    app: Arc<AppShared>,
    mut lan_rebind_rx: watch::Receiver<(String, u16)>,
) {
    loop {
        let (host, port) = lan_rebind_rx.borrow_and_update().clone();
        let desired_addr = format!("{host}:{port}");
        let (listener, actual_addr, fell_back) = match tokio::net::TcpListener::bind(&desired_addr)
            .await
        {
            Ok(l) => {
                tracing::info!(%desired_addr, "CatDeskDetector HTTP server listening");
                *app.bind_error.write().unwrap_or_else(|e| e.into_inner()) = None;
                (l, desired_addr, false)
            }
            Err(err) => {
                let err_msg = format!("Failed to bind {desired_addr}: {err}");
                tracing::error!("{err_msg}");
                *app.bind_error.write().unwrap_or_else(|e| e.into_inner()) = Some(err_msg);
                if host != "127.0.0.1" {
                    let fb = format!("127.0.0.1:{port}");
                    match tokio::net::TcpListener::bind(&fb).await {
                        Ok(l) => {
                            tracing::warn!(%fb, "Fell back to loopback; will retry {desired_addr} in 5s");
                            (l, fb, true)
                        }
                        Err(e2) => {
                            tracing::error!(%e2, "Loopback fallback also failed; retrying in 3s");
                            tokio::select! {
                                _ = app.shutdown_notify.notified() => return,
                                _ = tokio::time::sleep(Duration::from_secs(3)) => continue,
                            }
                        }
                    }
                } else {
                    tokio::select! {
                        _ = app.shutdown_notify.notified() => return,
                        _ = tokio::time::sleep(Duration::from_secs(3)) => continue,
                    }
                }
            }
        };

        *app.bound_addr.write().unwrap_or_else(|e| e.into_inner()) = actual_addr;

        let router = build_router(Arc::clone(&app));
        let shutdown_notify = Arc::clone(&app.shutdown_notify);
        let mut rebind_rx = lan_rebind_rx.clone();
        let stop_signal = Arc::new(Notify::new());
        let stop_for_server = Arc::clone(&stop_signal);

        let mut server_task = tokio::spawn(async move {
            axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .with_graceful_shutdown(async move {
                stop_for_server.notified().await;
            })
            .await
        });

        let should_exit = if fell_back {
            tokio::select! {
                _ = shutdown_notify.notified() => true,
                _ = rebind_rx.changed() => false,
                _ = tokio::time::sleep(Duration::from_secs(5)) => false,
                _ = &mut server_task => app.engine.is_stopping(),
            }
        } else {
            tokio::select! {
                _ = shutdown_notify.notified() => true,
                _ = rebind_rx.changed() => false,
                _ = &mut server_task => app.engine.is_stopping(),
            }
        };

        stop_signal.notify_waiters();
        if tokio::time::timeout(REBIND_DRAIN_TIMEOUT, &mut server_task)
            .await
            .is_err()
        {
            tracing::warn!("HTTP server had stalled connections after rebind/shutdown; aborting old listener");
            server_task.abort();
            let _ = server_task.await;
        }

        if should_exit || app.engine.is_stopping() {
            return;
        }
    }
}

fn parse_cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let raw = headers.get(COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        let part = part.trim();
        if let Some((k, v)) = part.split_once('=')
            && k.trim() == name
        {
            return Some(v.trim());
        }
    }
    None
}

fn is_loopback(addr: SocketAddr) -> bool {
    addr.ip().is_loopback()
}

fn constant_time_eq_ascii(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn strip_host_port(host_hdr: &str) -> (&str, Option<u16>) {
    let h = host_hdr.trim();
    if let Some(rest) = h.strip_prefix('[')
        && let Some((ip, after)) = rest.split_once(']')
    {
        let port = after.strip_prefix(':').and_then(|p| p.parse().ok());
        return (ip, port);
    }
    if let Some((name, port_s)) = h.rsplit_once(':')
        && let Ok(port) = port_s.parse::<u16>()
    {
        return (name, Some(port));
    }
    (h, None)
}

fn is_desktop_session(app: &AppShared, headers: &HeaderMap, peer: SocketAddr) -> bool {
    is_loopback(peer)
        && parse_cookie(headers, DESKTOP_COOKIE)
            .is_some_and(|tok| constant_time_eq_ascii(tok, &app.desktop_token))
}

fn is_request_authenticated(app: &AppShared, headers: &HeaderMap, peer: SocketAddr) -> bool {
    if is_desktop_session(app, headers, peer) {
        return true;
    }
    if let Some(cookie) = parse_cookie(headers, SESSION_COOKIE)
        && app.auth.verify_token(cookie)
    {
        return true;
    }
    false
}

async fn security_and_auth_middleware(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    let cfg = app.engine.config();

    // 1. TrustedHost check (DNS rebinding protection + dynamic current LAN IP support)
    let host_raw = match req.headers().get(HOST).and_then(|h| h.to_str().ok()) {
        Some(h) if !h.trim().is_empty() => h.trim(),
        _ => return (StatusCode::BAD_REQUEST, "Missing Host header").into_response(),
    };
    let (host_only, host_port) = strip_host_port(host_raw);
    let host_lower = host_only.to_ascii_lowercase();
    let allowed = host_lower == "127.0.0.1"
        || host_lower == "localhost"
        || host_lower == "::1"
        || cfg
            .allowed_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(&host_lower))
        || detect_local_lan_ip().is_some_and(|ip| ip.eq_ignore_ascii_case(&host_lower));
    if !allowed {
        return (StatusCode::BAD_REQUEST, "Untrusted Host header").into_response();
    }

    // 2. Origin CSRF check on mutating methods (exact host AND port match)
    let method = req.method().clone();
    if matches!(
        method,
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    ) && let Some(origin_val) = req.headers().get(ORIGIN)
    {
        let Ok(origin_str) = origin_val.to_str() else {
            return (StatusCode::FORBIDDEN, "Invalid Origin header").into_response();
        };
        if origin_str.eq_ignore_ascii_case("null") {
            return (StatusCode::FORBIDDEN, "Origin null forbidden").into_response();
        }
        let Ok(parsed) = url::Url::parse(origin_str) else {
            return (StatusCode::FORBIDDEN, "Malformed Origin header").into_response();
        };
        let origin_host = parsed
            .host_str()
            .unwrap_or("")
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_ascii_lowercase();
        let origin_port = parsed.port_or_known_default();
        let expected_port = host_port.or(Some(80));
        if origin_host != host_lower || origin_port != expected_port {
            return (StatusCode::FORBIDDEN, "Cross-origin request rejected").into_response();
        }
    }

    let path = req.uri().path().to_string();

    // 3. Loopback desktop_token bootstrap on GET /
    if path == "/"
        && method == Method::GET
        && is_loopback(peer)
        && let Some(query) = req.uri().query()
    {
        let params: HashMap<String, String> = url::form_urlencoded::parse(query.as_bytes())
            .into_owned()
            .collect();
        if let Some(tok) = params.get("desktop_token")
            && constant_time_eq_ascii(tok, &app.desktop_token)
        {
            let dest = match params.get("tab") {
                Some(t) if t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') => {
                    format!("/?tab={t}")
                }
                _ => "/".to_string(),
            };
            let cookie = format!(
                "{DESKTOP_COOKIE}={}; Path=/; HttpOnly; SameSite=Strict",
                app.desktop_token
            );
            let mut resp = Redirect::to(&dest).into_response();
            if let Ok(val) = HeaderValue::from_str(&cookie) {
                resp.headers_mut().append(SET_COOKIE, val);
            }
            return resp;
        }
    }

    // 4. Auth check
    let exempt = matches!(
        path.as_str(),
        "/login"
            | "/api/auth/status"
            | "/api/auth/login"
            | "/api/auth/setup"
            | "/api/auth/logout"
    );

    if cfg.auth_enabled && !exempt && !is_request_authenticated(&app, req.headers(), peer) {
        if path == "/" && method == Method::GET {
            return Redirect::to("/login").into_response();
        }
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "detail": "Authentication required" })),
        )
            .into_response();
    }

    next.run(req).await
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn login_handler() -> Html<&'static str> {
    Html(LOGIN_HTML)
}

async fn auth_status_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Response {
    let configured = match app.auth.is_configured() {
        Ok(v) => v,
        Err(e) => {
            tracing::error!(%e, "Cannot read web login credential status");
            return map_auth_error(e).into_response();
        }
    };
    let authenticated = is_request_authenticated(&app, &headers, peer);
    let is_desktop = is_desktop_session(&app, &headers, peer);
    // Only advertise unconfigured state on loopback so LAN scanners can't probe setup window
    let visible_configured = if is_loopback(peer) { configured } else { true };
    Json(json!({
        "configured": visible_configured,
        "authenticated": authenticated,
        "is_desktop": is_desktop,
        "auth_enabled": app.engine.config().auth_enabled
    }))
    .into_response()
}

#[derive(Deserialize)]
struct PasswordPayload {
    password: String,
}

fn make_session_cookie(token: &str) -> String {
    format!(
        "{SESSION_COOKIE}={token}; Path=/; Max-Age={SESSION_TTL_SECONDS}; HttpOnly; SameSite=Lax"
    )
}

fn map_auth_error(err: AuthError) -> (StatusCode, Json<Value>) {
    match err {
        AuthError::PasswordLength => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": err.to_string() })),
        ),
        AuthError::AlreadyConfigured => (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": err.to_string() })),
        ),
        AuthError::NotConfigured => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": err.to_string() })),
        ),
        AuthError::InvalidPassword => (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "detail": err.to_string() })),
        ),
        AuthError::RateLimited { .. } => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "detail": err.to_string() })),
        ),
        other => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": other.to_string() })),
        ),
    }
}

async fn auth_setup_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Json(body): Json<PasswordPayload>,
) -> Response {
    if !is_loopback(peer) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "detail": "First-time password setup is only allowed locally (tray window or `catdesk auth set-password`)."
            })),
        )
            .into_response();
    }
    let auth = Arc::clone(&app.auth);
    let res = tokio::task::spawn_blocking(move || auth.setup_password(&body.password)).await;
    match res {
        Ok(Ok(token)) => {
            let mut resp = Json(json!({ "ok": true })).into_response();
            if let Ok(v) = HeaderValue::from_str(&make_session_cookie(&token)) {
                resp.headers_mut().append(SET_COOKIE, v);
            }
            resp
        }
        Ok(Err(e)) => map_auth_error(e).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

/// Allows the local WebView2 tray window (desktop token session) to set or replace
/// the web password directly — including first-time setup or after Reset Password.
async fn auth_set_password_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(body): Json<PasswordPayload>,
) -> Response {
    if !is_desktop_session(&app, &headers, peer) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "detail": "Setting password directly is only allowed from the local tray window or CLI."
            })),
        )
            .into_response();
    }
    let auth = Arc::clone(&app.auth);
    let res = tokio::task::spawn_blocking(move || auth.set_password_admin(&body.password)).await;
    match res {
        Ok(Ok(())) => Json(json!({ "ok": true, "configured": true })).into_response(),
        Ok(Err(e)) => map_auth_error(e).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

async fn auth_login_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Json(body): Json<PasswordPayload>,
) -> Response {
    let auth = Arc::clone(&app.auth);
    let client_ip = peer.ip().to_string();
    let local = is_loopback(peer);
    let res = tokio::task::spawn_blocking(move || auth.login(&body.password, &client_ip)).await;
    match res {
        Ok(Ok(token)) => {
            let mut resp = Json(json!({ "ok": true })).into_response();
            if let Ok(v) = HeaderValue::from_str(&make_session_cookie(&token)) {
                resp.headers_mut().append(SET_COOKIE, v);
            }
            resp
        }
        // Do not leak unconfigured state to remote LAN login attempts
        Ok(Err(AuthError::NotConfigured)) if !local => {
            map_auth_error(AuthError::InvalidPassword).into_response()
        }
        Ok(Err(e)) => map_auth_error(e).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

async fn auth_logout_handler() -> Response {
    let mut resp = Json(json!({ "ok": true })).into_response();
    resp.headers_mut().append(
        SET_COOKIE,
        HeaderValue::from_static("catdesk_session=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"),
    );
    resp
}

#[derive(Deserialize)]
struct ChangePasswordPayload {
    current_password: String,
    new_password: String,
}

async fn auth_change_password_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Json(body): Json<ChangePasswordPayload>,
) -> Response {
    let auth = Arc::clone(&app.auth);
    let client_ip = peer.ip().to_string();
    let res = tokio::task::spawn_blocking(move || {
        auth.change_password(&body.current_password, &body.new_password, &client_ip)
    })
    .await;
    match res {
        Ok(Ok(token)) => {
            let mut resp = Json(json!({ "ok": true })).into_response();
            if let Ok(v) = HeaderValue::from_str(&make_session_cookie(&token)) {
                resp.headers_mut().append(SET_COOKIE, v);
            }
            resp
        }
        Ok(Err(e)) => map_auth_error(e).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

async fn auth_reset_password_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Response {
    if !is_desktop_session(&app, &headers, peer) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "detail": "Password reset is only allowed from the local tray window or CLI."
            })),
        )
            .into_response();
    }
    match app.auth.reset_password() {
        Ok(()) => Json(json!({ "ok": true, "configured": false })).into_response(),
        Err(e) => map_auth_error(e).into_response(),
    }
}

async fn auth_logout_all_handler(State(app): State<Arc<AppShared>>) -> Response {
    match app.auth.revoke_all_sessions() {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => map_auth_error(e).into_response(),
    }
}

async fn status_handler(
    State(app): State<Arc<AppShared>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Json<Value> {
    let mut val = app.full_status_json();
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "is_desktop".into(),
            json!(is_desktop_session(&app, &headers, peer)),
        );
    }
    Json(val)
}

async fn get_config_handler(State(app): State<Arc<AppShared>>) -> Json<DetectorConfig> {
    Json(app.engine.config())
}

#[derive(Deserialize)]
struct ConfigPatch {
    enter_confidence: Option<f64>,
    stay_confidence: Option<f64>,
    enter_confirm_frames: Option<u32>,
    exit_clear_seconds: Option<f64>,
    min_desk_overlap: Option<f64>,
    target_fps: Option<f64>,
    use_inference_crop: Option<bool>,
    enhance_low_light: Option<bool>,
    mask_monitors: Option<bool>,
    pushover_enabled: Option<bool>,
    pushover_priority_on: Option<i32>,
    pushover_priority_off: Option<i32>,
    automatic_updates: Option<bool>,
}

/// Partial config update used by UI forms so saving one tab never overwrites webhooks,
/// keyboard zone, LAN state, or autostart edited from another tab or the CLI.
async fn patch_config_handler(
    State(app): State<Arc<AppShared>>,
    Json(patch): Json<ConfigPatch>,
) -> Response {
    match app.engine.update_config(|cfg| {
        if let Some(v) = patch.enter_confidence {
            cfg.enter_confidence = v;
        }
        if let Some(v) = patch.stay_confidence {
            cfg.stay_confidence = v;
        }
        if let Some(v) = patch.enter_confirm_frames {
            cfg.enter_confirm_frames = v;
        }
        if let Some(v) = patch.exit_clear_seconds {
            cfg.exit_clear_seconds = v;
        }
        if let Some(v) = patch.min_desk_overlap {
            cfg.min_desk_overlap = v;
        }
        if let Some(v) = patch.target_fps {
            cfg.target_fps = v;
        }
        if let Some(v) = patch.use_inference_crop {
            cfg.use_inference_crop = v;
        }
        if let Some(v) = patch.enhance_low_light {
            cfg.enhance_low_light = v;
        }
        if let Some(v) = patch.mask_monitors {
            cfg.mask_monitors = v;
        }
        if let Some(v) = patch.pushover_enabled {
            cfg.pushover_enabled = v;
        }
        if let Some(v) = patch.pushover_priority_on {
            cfg.pushover_priority_on = v;
        }
        if let Some(v) = patch.pushover_priority_off {
            cfg.pushover_priority_off = v;
        }
        if let Some(v) = patch.automatic_updates {
            cfg.automatic_updates = v;
        }
    }) {
        Ok(saved) => {
            app.sync_tray_now();
            Json(json!({
                "config": saved,
                "restart_required": app.engine.status().restart_required
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}

async fn put_config_handler(
    State(app): State<Arc<AppShared>>,
    Json(incoming): Json<DetectorConfig>,
) -> Response {
    // Compare and apply atomically under `config_write_lock` so simultaneous LAN toggles can't race!
    match app.engine.try_update_config(|cfg| {
        if incoming.auth_enabled != cfg.auth_enabled
            || incoming.auth_credential_target != cfg.auth_credential_target
            || incoming.host != cfg.host
            || incoming.allowed_hosts != cfg.allowed_hosts
            || incoming.lan_enabled != cfg.lan_enabled
            || incoming.port != cfg.port
            || incoming.pushover_credential_target != cfg.pushover_credential_target
        {
            return Err("FORBIDDEN: Security and binding fields cannot be modified via PUT /api/config (use dedicated endpoints or local config).".into());
        }
        *cfg = incoming;
        Ok(())
    }) {
        Ok(saved) => {
            app.sync_tray_now();
            Json(json!({
                "config": saved,
                "restart_required": app.engine.status().restart_required
            }))
            .into_response()
        }
        Err(e) if e.starts_with("FORBIDDEN: ") => (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": e.trim_start_matches("FORBIDDEN: ") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ZonePayload {
    points: Vec<PointNorm>,
}

async fn put_zone_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<ZonePayload>,
) -> Response {
    match app.engine.update_zone(body.points) {
        Ok(cfg) => Json(json!({ "desk_polygon": cfg.desk_polygon })).into_response(),
        Err(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct BoolPayload {
    enabled: bool,
}

async fn pause_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<BoolPayload>,
) -> Json<Value> {
    app.engine.set_paused(body.enabled);
    app.sync_tray_now();
    Json(json!({ "paused": body.enabled }))
}

async fn preview_mask_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<BoolPayload>,
) -> Json<Value> {
    app.engine.set_preview_mask(body.enabled);
    Json(json!({ "preview_mask_monitors": body.enabled }))
}

async fn lan_toggle_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<BoolPayload>,
) -> Response {
    match app.set_lan_enabled(body.enabled) {
        Ok(urls) => Json(json!({ "lan_enabled": body.enabled, "lan_urls": urls })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

async fn autostart_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<BoolPayload>,
) -> Response {
    match app.set_autostart(body.enabled) {
        Ok(()) => Json(json!({ "start_at_login": body.enabled })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct PushoverCredsPayload {
    #[serde(default)]
    user_key: String,
    application_token: String,
}

async fn pushover_creds_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<PushoverCredsPayload>,
) -> Response {
    let app_clone = Arc::clone(&app);
    let res = tokio::task::spawn_blocking(move || {
        let cfg = app_clone.engine.config();
        let user = if body.user_key.trim().is_empty() {
            PushoverCredentials::load(&*app_clone.secrets, &cfg.pushover_credential_target)
                .map_err(|_| "Enter your 30-char Pushover User Key.".to_string())?
                .user_key()
                .to_string()
        } else {
            body.user_key
        };
        let creds =
            validate_pushover_credentials(&*app_clone.transport, &user, &body.application_token)
                .map_err(|e| e.to_string())?;
        creds
            .save(&*app_clone.secrets, &cfg.pushover_credential_target)
            .map_err(|e| e.to_string())?;
        Ok::<(), String>(())
    })
    .await;

    match res {
        Ok(Ok(())) => Json(json!({ "ok": true })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

async fn test_pushover_handler(State(app): State<Arc<AppShared>>) -> Response {
    let dispatcher = Arc::clone(app.engine.dispatcher());
    let res = tokio::task::spawn_blocking(move || {
        dispatcher.send_pushover(
            "CatDeskDetector Test",
            "Test notification from CatDeskDetector",
            0,
        )
    })
    .await;
    match res {
        Ok(delivery) => Json(delivery).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "detail": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct AddWebhookPayload {
    name: String,
    url: String,
    #[serde(default)]
    kind: WebhookKind,
    #[serde(default = "default_source_id")]
    source_id: String,
    #[serde(default = "default_ttl")]
    ttl_seconds: u32,
    #[serde(default)]
    secret: Option<String>,
}

fn default_source_id() -> String {
    "cat-desk-detector".into()
}
fn default_ttl() -> u32 {
    300
}

async fn add_webhook_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<AddWebhookPayload>,
) -> Response {
    let target = WebhookTarget {
        name: body.name,
        url: body.url,
        kind: body.kind,
        enabled: true,
        timeout_seconds: 3.0,
        events: vec!["cat_on_desk".into(), "cat_off_desk".into()],
        source_id: body.source_id,
        ttl_seconds: body.ttl_seconds,
        secret_target: None,
    };
    if let Err(e) = target.validate() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response();
    }
    match app.save_webhook(target, body.secret.as_deref()) {
        Ok(webhooks) => Json(json!({ "webhooks": webhooks })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}

async fn remove_webhook_handler(
    State(app): State<Arc<AppShared>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    match app.remove_webhook(&name) {
        Ok(webhooks) => Json(json!({ "webhooks": webhooks })).into_response(),
        Err(RemoveWebhookError::NotFound) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Webhook not found" })),
        )
            .into_response(),
        Err(RemoveWebhookError::Other(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e })),
        )
            .into_response(),
    }
}

async fn test_webhook_handler(
    State(app): State<Arc<AppShared>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let dispatcher = Arc::clone(app.engine.dispatcher());
    let res = tokio::task::spawn_blocking(move || dispatcher.test_webhook(&name)).await;
    match res {
        Ok(Some(delivery)) => Json(delivery).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "detail": "Webhook not found" })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "detail": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ManualCapturePayload {
    label: ReviewLabel,
    #[serde(default)]
    note: String,
}

async fn manual_capture_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<ManualCapturePayload>,
) -> Response {
    let engine = Arc::clone(&app.engine);
    let res =
        tokio::task::spawn_blocking(move || engine.manual_capture(body.label, body.note)).await;
    match res {
        Ok(Ok(record)) => Json(record).into_response(),
        Ok(Err(e)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "detail": e })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

async fn summary_handler(State(app): State<Arc<AppShared>>) -> Json<Value> {
    let s = app.engine.logger().scoreboard_summary();
    Json(serde_json::to_value(s).unwrap_or_else(|_| json!({})))
}

#[derive(Deserialize)]
struct LimitQuery {
    #[serde(default = "default_limit")]
    limit: usize,
}
fn default_limit() -> usize {
    30
}

async fn events_handler(
    State(app): State<Arc<AppShared>>,
    Query(q): Query<LimitQuery>,
) -> Response {
    match app.engine.logger().recent_events(q.limit.clamp(1, 200)) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ComparisonsQuery {
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    with_snapshots: bool,
}

async fn comparisons_handler(
    State(app): State<Arc<AppShared>>,
    Query(q): Query<ComparisonsQuery>,
) -> Json<Vec<Value>> {
    let limit = q.limit.clamp(1, 200);
    let rows = if q.with_snapshots {
        app.engine.logger().recent_snapshot_comparisons(limit)
    } else {
        app.engine.logger().recent_comparisons(limit)
    };
    Json(rows)
}

#[derive(Deserialize)]
struct LabelPayload {
    label: ReviewLabel,
    #[serde(default)]
    note: Option<String>,
}

async fn label_comparison_handler(
    State(app): State<Arc<AppShared>>,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<LabelPayload>,
) -> Response {
    match app
        .engine
        .logger()
        .set_review_label(&id, body.label, body.note)
    {
        Ok(review) => Json(review).into_response(),
        Err(catdesk_core::logger_store::StoreError::NotFound(m)) => {
            (StatusCode::NOT_FOUND, Json(json!({ "detail": m }))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

fn is_safe_snapshot_filename(name: &str) -> bool {
    !name.is_empty()
        && name.ends_with(".jpg")
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

async fn snapshot_handler(
    State(app): State<Arc<AppShared>>,
    AxumPath(filename): AxumPath<String>,
) -> Response {
    if !is_safe_snapshot_filename(&filename) {
        return (StatusCode::BAD_REQUEST, "Invalid snapshot filename").into_response();
    }
    let path = app.engine.logger().snapshots_dir().join(&filename);
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut resp = Response::new(Body::from(bytes));
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
            resp
        }
        Err(_) => (StatusCode::NOT_FOUND, "Snapshot not found").into_response(),
    }
}

async fn mjpeg_stream_handler(State(app): State<Arc<AppShared>>) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(2);
    let mut rebind_rx = app.lan_rebind_tx.subscribe();
    let app_clone = Arc::clone(&app);

    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        loop {
            tokio::select! {
                _ = tx.closed() => break,
                _ = app_clone.shutdown_notify.notified() => break,
                _ = rebind_rx.changed() => break,
                _ = interval.tick() => {
                    if app_clone.engine.is_stopping() {
                        break;
                    }
                    let engine = Arc::clone(&app_clone.engine);
                    let maybe_jpg = tokio::task::spawn_blocking(move || engine.live_jpeg()).await.ok().flatten();
                    if let Some(jpg) = maybe_jpg {
                        let header = format!(
                            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                            jpg.len()
                        );
                        let mut chunk = Vec::with_capacity(header.len() + jpg.len() + 2);
                        chunk.extend_from_slice(header.as_bytes());
                        chunk.extend_from_slice(&jpg);
                        chunk.extend_from_slice(b"\r\n");
                        // Keep send inside select! so a stalled MJPEG reader never blocks rebind/shutdown
                        tokio::select! {
                            _ = app_clone.shutdown_notify.notified() => break,
                            _ = rebind_rx.changed() => break,
                            res = tx.send(Ok(chunk)) => {
                                if res.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut resp = Response::new(Body::from_stream(stream));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("multipart/x-mixed-replace; boundary=frame"),
    );
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn update_check_handler(State(app): State<Arc<AppShared>>) -> Response {
    let app_clone = Arc::clone(&app);
    match tokio::task::spawn_blocking(move || check_updates_blocking(&app_clone)).await {
        Ok((_, val)) => Json(val).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "message": e.to_string() })),
        )
            .into_response(),
    }
}

async fn issue_diagnostics_handler(State(app): State<Arc<AppShared>>) -> Json<Value> {
    let os = format!("Windows {}", windows_build_number());
    let text = build_allowlisted_diagnostics(
        env!("CARGO_PKG_VERSION"),
        &os,
        &app.engine.status_summary(),
    );
    Json(json!({ "diagnostics": text }))
}

#[derive(Deserialize)]
struct IssueSubmitPayload {
    #[serde(default)]
    summary: String,
    message: String,
    #[serde(default)]
    reply_to: String,
    #[serde(default = "default_true")]
    include_logs: bool,
}
fn default_true() -> bool {
    true
}

async fn issue_submit_handler(
    State(app): State<Arc<AppShared>>,
    Json(body): Json<IssueSubmitPayload>,
) -> Response {
    let app_clone = Arc::clone(&app);
    let res = tokio::task::spawn_blocking(move || {
        let os = format!("Windows {}", windows_build_number());
        let logs = if body.include_logs {
            Some(build_allowlisted_diagnostics(
                env!("CARGO_PKG_VERSION"),
                &os,
                &app_clone.engine.status_summary(),
            ))
        } else {
            None
        };
        let draft = IssueReportDraft {
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            os,
            summary: body.summary,
            message: body.message,
            reply_to: body.reply_to,
            logs,
        };
        let report =
            IssueReport::new(&draft).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let client = IssueClient::new(Arc::clone(&app_clone.transport));
        let cancelled = AtomicBool::new(false);
        let receipt = client
            .submit(&report, &cancelled)
            .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
        Ok::<_, (StatusCode, String)>(json!({
            "report_id": receipt.report_id,
            "duplicate": receipt.duplicate
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err((code, msg))) => (code, Json(json!({ "detail": msg }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use axum::http::Request as HttpRequest;
    use catdesk_core::http_client::{HttpRequest as CoreHttpReq, HttpResponse, TransportError};
    use catdesk_core::logger_store::LoggerStore;
    use catdesk_core::secrets::MemorySecretStore;
    use catdesk_core::webhook::{DeliveryCallback, NotificationDispatcher, RetryPolicy};
    use catdesk_vision::MockFrameSource;
    use std::net::{IpAddr, Ipv4Addr};
    use tempfile::TempDir;
    use tower::ServiceExt;

    struct StubTransport;
    impl HttpTransport for StubTransport {
        fn send(&self, _req: &CoreHttpReq) -> Result<HttpResponse, TransportError> {
            Ok(HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: b"{\"status\":1}".to_vec(),
            })
        }
    }

    pub(crate) fn make_test_app() -> (Arc<AppShared>, TempDir) {
        make_test_app_with_secrets(Arc::new(MemorySecretStore::new()))
    }

    fn make_test_app_with_secrets(secrets: Arc<dyn SecretStore>) -> (Arc<AppShared>, TempDir) {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();

        let mut cfg = DetectorConfig::default();
        cfg.allowed_hosts.push("192.0.2.10".into());
        let cfg_path = data_dir.join("config.json");
        catdesk_core::config::save_config(&cfg, &cfg_path).unwrap();

        let logger = Arc::new(LoggerStore::open(&data_dir).unwrap());
        let transport: Arc<dyn HttpTransport> = Arc::new(StubTransport);
        let on_delivery: DeliveryCallback = Arc::new(|_, _| {});
        let dispatcher = Arc::new(NotificationDispatcher::new(
            cfg.clone(),
            Arc::clone(&secrets),
            Arc::clone(&transport),
            RetryPolicy::default(),
            on_delivery,
        ));
        let auth = Arc::new(WebAuthManager::new(
            Arc::clone(&secrets),
            cfg.auth_credential_target.clone(),
        ));
        let cam = Arc::new(MockFrameSource::new());
        let engine = DetectorEngine::start_with_camera(
            cfg.clone(),
            cfg_path,
            &models_dir,
            cam,
            logger,
            dispatcher,
        )
        .unwrap();
        let (tx, _rx) = watch::channel(("127.0.0.1".into(), 8787));
        let app = Arc::new(AppShared {
            engine,
            auth,
            secrets,
            transport,
            ui: UiHandle::new(),
            desktop_token: "test-desktop-token-0123456789abcdef".into(),
            exe_path: dir.path().join("CatDeskDetector.exe"),
            lan_rebind_tx: tx,
            bound_addr: std::sync::RwLock::new("127.0.0.1:8787".into()),
            bind_error: std::sync::RwLock::new(None),
            shutdown_notify: Arc::new(Notify::new()),
        });
        (app, dir)
    }

    fn with_peer(mut req: HttpRequest<Body>, ip: [u8; 4]) -> HttpRequest<Body> {
        req.extensions_mut()
            .insert(ConnectInfo(SocketAddr::new(IpAddr::V4(Ipv4Addr::from(ip)), 55555)));
        req
    }

    #[tokio::test]
    async fn ipv6_loopback_origin_matches_host_and_rejects_wrong_port() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));
        let v6_peer = ConnectInfo(SocketAddr::new(
            IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
            55555,
        ));

        let mut ok_req = HttpRequest::builder()
            .method(Method::POST)
            .uri("/api/auth/logout")
            .header(HOST, "[::1]:8787")
            .header(ORIGIN, "http://[::1]:8787")
            .body(Body::empty())
            .unwrap();
        ok_req.extensions_mut().insert(v6_peer);
        assert_eq!(
            router.clone().oneshot(ok_req).await.unwrap().status(),
            StatusCode::OK
        );

        let mut wrong_port = HttpRequest::builder()
            .method(Method::POST)
            .uri("/api/auth/logout")
            .header(HOST, "[::1]:8787")
            .header(ORIGIN, "http://[::1]:9999")
            .body(Body::empty())
            .unwrap();
        wrong_port.extensions_mut().insert(v6_peer);
        assert_eq!(
            router.oneshot(wrong_port).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
        app.engine.stop();
    }

    #[tokio::test]
    async fn corrupt_auth_credential_errors_instead_of_reopening_setup() {
        let (app, _dir) = make_test_app();
        app.secrets
            .write_plain_utf16(
                &app.engine.config().auth_credential_target,
                "user",
                "comment",
                "corrupted-not-json",
            )
            .unwrap();
        let router = build_router(Arc::clone(&app));

        let auth_st = with_peer(
            HttpRequest::builder()
                .uri("/api/auth/status")
                .header(HOST, "127.0.0.1:8787")
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.oneshot(auth_st).await.unwrap().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );

        let full_status = app.full_status_json();
        assert!(
            full_status["errors"]["auth"].as_str().is_some(),
            "corrupt credential error must surface in full_status_json: {full_status}"
        );
        app.engine.stop();
    }

    #[tokio::test]
    async fn webhook_secret_trimming_and_credential_errors_are_handled_safely() {
        use crate::ipc_server::dispatch_request;
        use catdesk_core::ipc::IpcRequest;
        use catdesk_core::secrets::SecretError;

        struct FailingWebhookStore {
            inner: MemorySecretStore,
        }
        impl SecretStore for FailingWebhookStore {
            fn read_utf16_bytes(&self, target: &str) -> Result<Option<Vec<u8>>, SecretError> {
                self.inner.read_utf16_bytes(target)
            }
            fn write_utf16_bytes(
                &self,
                target: &str,
                username: &str,
                comment: &str,
                bytes: &[u8],
            ) -> Result<(), SecretError> {
                if target == "CatDeskDetector/webhooks/refused" {
                    return Err(SecretError::Backend(
                        target.into(),
                        "simulated write failure".into(),
                    ));
                }
                self.inner
                    .write_utf16_bytes(target, username, comment, bytes)
            }
            fn delete(&self, target: &str) -> Result<(), SecretError> {
                Err(SecretError::Backend(
                    target.to_string(),
                    "simulated delete failure".into(),
                ))
            }
        }

        let (app, dir) = make_test_app_with_secrets(Arc::new(FailingWebhookStore {
            inner: MemorySecretStore::new(),
        }));

        // BOM followed by whitespace around a secret is trimmed properly.
        let add = dispatch_request(
            &app,
            IpcRequest::WebhookAdd {
                name: "guard".into(),
                url: "http://192.0.2.20:38471".into(),
                kind: WebhookKind::Catguard,
                source_id: "cat-desk-detector".into(),
                ttl_seconds: 300,
                secret: Some("\u{FEFF}  my-secret  \n".into()),
            },
        );
        assert!(add.ok, "{:?}", add.error);
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/guard")
                .unwrap()
                .as_deref(),
            Some("my-secret")
        );

        // Updating with a whitespace-only secret must NOT clobber the existing secret.
        let update_blank = dispatch_request(
            &app,
            IpcRequest::WebhookAdd {
                name: "guard".into(),
                url: "http://192.0.2.20:38471".into(),
                kind: WebhookKind::Catguard,
                source_id: "cat-desk-detector".into(),
                ttl_seconds: 300,
                secret: Some("\u{FEFF}   ".into()),
            },
        );
        assert!(update_blank.ok);
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/guard")
                .unwrap()
                .as_deref(),
            Some("my-secret")
        );

        // Secret deletion failure during removal must be surfaced AND keep the webhook
        // in config so the user can retry removal cleanly.
        let remove = dispatch_request(
            &app,
            IpcRequest::WebhookRemove {
                name: "guard".into(),
            },
        );
        assert!(!remove.ok);
        assert!(
            remove
                .error
                .as_deref()
                .is_some_and(|e| e.contains("simulated delete failure")),
            "{:?}",
            remove.error
        );
        assert_eq!(app.engine.config().webhooks.len(), 1);

        let mut refused = app.engine.config().webhooks[0].clone();
        refused.name = "refused".into();
        let err = app.save_webhook(refused, Some("new-secret")).unwrap_err();
        assert!(err.contains("simulated write failure"), "{err}");
        assert_eq!(app.engine.config().webhooks.len(), 1);
        let restored =
            catdesk_core::config::load_config(&dir.path().join("data/config.json")).unwrap();
        assert_eq!(restored.webhooks, app.engine.config().webhooks);
        app.engine.stop();
    }

    #[tokio::test]
    async fn failed_config_replace_preserves_webhook_and_secret_until_retry() {
        use crate::ipc_server::dispatch_request;
        use catdesk_core::ipc::IpcRequest;
        use std::os::windows::fs::OpenOptionsExt;
        use windows::Win32::Storage::FileSystem::FILE_SHARE_READ;

        let (app, dir) = make_test_app();
        let key = "CatDeskDetector/webhooks/guard";
        let save = |secret: &str| {
            dispatch_request(
                &app,
                IpcRequest::WebhookAdd {
                    name: "guard".into(),
                    url: "http://192.0.2.20:38471".into(),
                    kind: WebhookKind::Catguard,
                    source_id: "cat-desk-detector".into(),
                    ttl_seconds: 300,
                    secret: Some(secret.into()),
                },
            )
        };
        assert!(save("original").ok);
        let path = dir.path().join("data/config.json");
        let before = std::fs::read(&path).unwrap();
        // Windows permits reads but denies replacing the file while this handle is open.
        let lock = std::fs::File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ.0)
            .open(&path)
            .unwrap();
        let remove = || {
            dispatch_request(
                &app,
                IpcRequest::WebhookRemove {
                    name: "guard".into(),
                },
            )
        };
        assert!(!remove().ok);
        assert_eq!(
            app.secrets.read_plain_utf16(key).unwrap().as_deref(),
            Some("original")
        );
        assert!(!save("replacement").ok);
        assert_eq!(
            app.secrets.read_plain_utf16(key).unwrap().as_deref(),
            Some("original")
        );
        assert_eq!(app.engine.config().webhooks.len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), before);
        drop(lock);
        assert!(remove().ok);
        assert!(app.secrets.read_plain_utf16(key).unwrap().is_none());
        assert!(app.engine.config().webhooks.is_empty());
        assert!(
            catdesk_core::config::load_config(&path)
                .unwrap()
                .webhooks
                .is_empty()
        );
        app.engine.stop();
    }

    #[tokio::test]
    async fn blocks_untrusted_host_and_cross_port_origin() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));

        let req = with_peer(
            HttpRequest::builder()
                .uri("/api/auth/status")
                .header(HOST, "evil.example:8787")
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        let resp = router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Same host, wrong port in Origin -> 403
        let req2 = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/logout")
                .header(HOST, "127.0.0.1:8787")
                .header(ORIGIN, "http://127.0.0.1:8765")
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        let resp2 = router.oneshot(req2).await.unwrap();
        assert_eq!(resp2.status(), StatusCode::FORBIDDEN);
        app.engine.stop();
    }

    #[tokio::test]
    async fn desktop_token_can_set_and_reset_password_but_lan_cannot() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));

        // LAN cannot call /api/auth/setup or leak unconfigured status on login
        let lan_setup = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/setup")
                .header(HOST, "192.0.2.10:8787")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"password":"supersecret123"}"#))
                .unwrap(),
            [192, 0, 2, 50],
        );
        assert_eq!(
            router.clone().oneshot(lan_setup).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        let lan_login = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/login")
                .header(HOST, "192.0.2.10:8787")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"password":"supersecret123"}"#))
                .unwrap(),
            [192, 0, 2, 50],
        );
        assert_eq!(
            router.clone().oneshot(lan_login).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // Desktop token sets password directly
        let set_pw = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/set-password")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, format!("{DESKTOP_COOKIE}={}", app.desktop_token))
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"password":"supersecret123"}"#))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(set_pw).await.unwrap().status(),
            StatusCode::OK
        );

        // Now LAN can log in and gets a session cookie, but CANNOT reset password!
        let lan_login2 = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/login")
                .header(HOST, "192.0.2.10:8787")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"password":"supersecret123"}"#))
                .unwrap(),
            [192, 0, 2, 50],
        );
        let login_resp = router.clone().oneshot(lan_login2).await.unwrap();
        assert_eq!(login_resp.status(), StatusCode::OK);
        let cookie_hdr = login_resp
            .headers()
            .get(SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_string();

        let lan_reset = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/auth/reset-password")
                .header(HOST, "192.0.2.10:8787")
                .header(COOKIE, &cookie_hdr)
                .body(Body::empty())
                .unwrap(),
            [192, 0, 2, 50],
        );
        assert_eq!(
            router.clone().oneshot(lan_reset).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        // Snapshot drive-relative path traversal rejected
        let bad_snap = with_peer(
            HttpRequest::builder()
                .uri("/snapshots/C:outside.jpg")
                .header(HOST, "192.0.2.10:8787")
                .header(COOKIE, &cookie_hdr)
                .body(Body::empty())
                .unwrap(),
            [192, 0, 2, 50],
        );
        assert_eq!(
            router.clone().oneshot(bad_snap).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );

        // PATCH /api/config preserves webhooks added independently
        app.engine
            .update_config(|c| {
                c.webhooks.push(WebhookTarget {
                    name: "mac-guard".into(),
                    url: "http://192.0.2.20:38471".into(),
                    kind: WebhookKind::Catguard,
                    enabled: true,
                    timeout_seconds: 3.0,
                    events: vec!["cat_on_desk".into(), "cat_off_desk".into()],
                    source_id: "cat-desk-detector".into(),
                    ttl_seconds: 300,
                    secret_target: None,
                });
            })
            .unwrap();
        let patch_req = with_peer(
            HttpRequest::builder()
                .method(Method::PATCH)
                .uri("/api/config")
                .header(HOST, "192.0.2.10:8787")
                .header(COOKIE, &cookie_hdr)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"enter_confidence":0.55}"#))
                .unwrap(),
            [192, 0, 2, 50],
        );
        assert_eq!(
            router.oneshot(patch_req).await.unwrap().status(),
            StatusCode::OK
        );
        let cfg = app.engine.config();
        assert!((cfg.enter_confidence - 0.55).abs() < 1e-6);
        assert_eq!(cfg.webhooks.len(), 1);
        app.engine.stop();
    }

    #[tokio::test]
    async fn desktop_token_bootstraps_loopback_session_only() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));

        // Non-loopback peer presenting the desktop token must NOT receive the desktop cookie.
        let lan_bootstrap = with_peer(
            HttpRequest::builder()
                .uri(format!("/?desktop_token={}&tab=lan", app.desktop_token))
                .header(HOST, "192.0.2.10:8787")
                .body(Body::empty())
                .unwrap(),
            [192, 0, 2, 50],
        );
        let lan_resp = router.clone().oneshot(lan_bootstrap).await.unwrap();
        assert_eq!(lan_resp.status(), StatusCode::SEE_OTHER);
        assert_eq!(lan_resp.headers().get("location").unwrap(), "/login");
        assert!(lan_resp.headers().get(SET_COOKIE).is_none());

        // Loopback peer presenting a wrong desktop token must NOT receive the desktop cookie.
        let wrong_tok = with_peer(
            HttpRequest::builder()
                .uri("/?desktop_token=not-the-real-token&tab=lan")
                .header(HOST, "127.0.0.1:8787")
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        let wrong_resp = router.clone().oneshot(wrong_tok).await.unwrap();
        assert_eq!(wrong_resp.status(), StatusCode::SEE_OTHER);
        assert_eq!(wrong_resp.headers().get("location").unwrap(), "/login");
        assert!(wrong_resp.headers().get(SET_COOKIE).is_none());

        // Loopback peer presenting the desktop token gets the HttpOnly desktop cookie and tab redirect.
        let local_bootstrap = with_peer(
            HttpRequest::builder()
                .uri(format!("/?desktop_token={}&tab=lan", app.desktop_token))
                .header(HOST, "127.0.0.1:8787")
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        let local_resp = router.oneshot(local_bootstrap).await.unwrap();
        assert_eq!(local_resp.status(), StatusCode::SEE_OTHER);
        assert_eq!(local_resp.headers().get("location").unwrap(), "/?tab=lan");
        let set_cookie = local_resp
            .headers()
            .get(SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(set_cookie.contains(DESKTOP_COOKIE));
        assert!(set_cookie.contains("HttpOnly"));
        app.engine.stop();
    }

    #[tokio::test]
    async fn put_config_rejects_security_and_binding_field_changes() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));
        let desktop_cookie = format!("{DESKTOP_COOKIE}={}", app.desktop_token);

        type ConfigMutator = fn(&mut DetectorConfig);
        let mutations: [(&str, ConfigMutator); 7] = [
            ("auth_enabled", |c| c.auth_enabled = false),
            ("auth_credential_target", |c| {
                c.auth_credential_target = "Other.Auth".into();
            }),
            ("host", |c| c.host = "0.0.0.0".into()),
            ("allowed_hosts", |c| c.allowed_hosts.push("evil.test".into())),
            ("lan_enabled", |c| c.lan_enabled = true),
            ("port", |c| c.port = 9999),
            ("pushover_credential_target", |c| {
                c.pushover_credential_target = "Other.Pushover".into();
            }),
        ];
        for (field, mutate) in mutations {
            let mut tampered = app.engine.config();
            mutate(&mut tampered);
            let req = with_peer(
                HttpRequest::builder()
                    .method(Method::PUT)
                    .uri("/api/config")
                    .header(HOST, "127.0.0.1:8787")
                    .header(COOKIE, &desktop_cookie)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(serde_json::to_vec(&tampered).unwrap()))
                    .unwrap(),
                [127, 0, 0, 1],
            );
            assert_eq!(
                router.clone().oneshot(req).await.unwrap().status(),
                StatusCode::FORBIDDEN,
                "PUT /api/config must reject changing {field}"
            );
        }
        assert!(app.engine.config().auth_enabled);

        // Non-security tuning updates through PUT /api/config still succeed.
        let mut tuning = app.engine.config();
        tuning.exit_clear_seconds = 12.0;
        let req2 = with_peer(
            HttpRequest::builder()
                .method(Method::PUT)
                .uri("/api/config")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_vec(&tuning).unwrap()))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.oneshot(req2).await.unwrap().status(),
            StatusCode::OK
        );
        assert!((app.engine.config().exit_clear_seconds - 12.0).abs() < 1e-6);
        app.engine.stop();
    }

    #[tokio::test]
    async fn web_api_updates_zone_webhooks_and_comparison_labels() {
        let (app, _dir) = make_test_app();
        let router = build_router(Arc::clone(&app));
        let desktop_cookie = format!("{DESKTOP_COOKIE}={}", app.desktop_token);

        // PUT /api/zone rejects invalid polygons (422) and accepts valid ones (200).
        let bad_zone_req = with_peer(
            HttpRequest::builder()
                .method(Method::PUT)
                .uri("/api/zone")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"points":[[0.1,0.2],[0.8,0.2]]}"#))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(bad_zone_req).await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );

        let zone_req = with_peer(
            HttpRequest::builder()
                .method(Method::PUT)
                .uri("/api/zone")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"points":[[0.1,0.2],[0.8,0.2],[0.8,0.7],[0.1,0.7]]}"#,
                ))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(zone_req).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(app.engine.config().desk_polygon.len(), 4);

        // POST /api/webhooks stores the webhook and its secret; DELETE removes both.
        let add_wh = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/webhooks")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"name":"mac-guard","url":"http://192.0.2.20:38471","kind":"catguard","secret":"shared-secret-value"}"#,
                ))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(add_wh).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/mac-guard")
                .unwrap()
                .as_deref(),
            Some("shared-secret-value")
        );

        let del_wh = with_peer(
            HttpRequest::builder()
                .method(Method::DELETE)
                .uri("/api/webhooks/mac-guard")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .body(Body::empty())
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(del_wh).await.unwrap().status(),
            StatusCode::OK
        );
        assert!(app.engine.config().webhooks.is_empty());
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/mac-guard")
                .unwrap(),
            None
        );

        // Labeling an unknown comparison returns 404; labeling a real one returns 200.
        let missing_label = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri("/api/comparisons/missing123/label")
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"label":"false_positive"}"#))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.clone().oneshot(missing_label).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );

        let logged = app
            .engine
            .logger()
            .log_comparison(
                &catdesk_core::logger_store::NewComparison {
                    reason: "manual_capture",
                    motion_score: 0.2,
                    primary_state: PresenceState::Clear,
                    models: &[],
                    images: None,
                    label: None,
                },
                &app.engine.config(),
            )
            .unwrap();
        let ok_label = with_peer(
            HttpRequest::builder()
                .method(Method::POST)
                .uri(format!("/api/comparisons/{}/label", logged.id))
                .header(HOST, "127.0.0.1:8787")
                .header(COOKIE, &desktop_cookie)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"label":"true_positive","note":"napping"}"#))
                .unwrap(),
            [127, 0, 0, 1],
        );
        assert_eq!(
            router.oneshot(ok_label).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(app.engine.logger().scoreboard_summary().labeled_count, 1);
        app.engine.stop();
    }
}
