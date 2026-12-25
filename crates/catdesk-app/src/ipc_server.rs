//! Local same-user Windows Named Pipe IPC server (`\\.\pipe\CatDeskDetector`)
//! for the agent-friendly `catdesk` CLI.
//!
//! Security hardening:
//! - `FILE_FLAG_FIRST_PIPE_INSTANCE` on the first pipe creation so another process
//!   cannot co-bind or hijack the pipe name.
//! - Owner-only DACL (`D:(A;;GA;;;OW)`) so only the current Windows user can connect.
//! - `PIPE_REJECT_REMOTE_CLIENTS` so SMB/network peers are rejected.
//! - Bounded concurrent clients (16) and bounded request size (64 KiB).

use crate::server::AppShared;
use crate::window::UiCommand;
use catdesk_core::config::WebhookTarget;
use catdesk_core::ipc::{IpcRequest, IpcResponse, PIPE_NAME};
use catdesk_core::issue::{
    IssueClient, IssueReport, IssueReportDraft, build_allowlisted_diagnostics,
};
use catdesk_core::update::{Release, UpdateCheck, UpdateClient, Version};
use catdesk_core::webhook::pushover::{PushoverCredentials, validate_pushover_credentials};
use serde_json::json;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::FromRawHandle;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use windows::Win32::Foundation::{
    ERROR_PIPE_CONNECTED, GetLastError, HLOCAL, INVALID_HANDLE_VALUE, LocalFree,
};
use windows::Win32::Security::Authorization::{
    ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
use windows::Win32::Storage::FileSystem::{FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
    PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, RRF_RT_REG_SZ, RegCloseKey, RegGetValueW, RegOpenKeyExW,
};
use windows::core::PCWSTR;

const MAX_IPC_CLIENTS: usize = 16;
const MAX_IPC_REQUEST_BYTES: u64 = 64 * 1024;

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

struct OwnedSecurityDescriptor(PSECURITY_DESCRIPTOR);

impl Drop for OwnedSecurityDescriptor {
    fn drop(&mut self) {
        if !self.0.0.is_null() {
            // SAFETY: Allocated by `ConvertStringSecurityDescriptorToSecurityDescriptorW`.
            let _ = unsafe { LocalFree(Some(HLOCAL(self.0.0))) };
        }
    }
}

/// Builds a security descriptor granting generic-all ONLY to the pipe creator/owner (`CO`/`OW`)
/// and SYSTEM (`SY`) — denying all other local users and Everyone.
fn build_owner_only_sd() -> Option<OwnedSecurityDescriptor> {
    let sddl = to_wide_null("D:(A;;GA;;;OW)(A;;GA;;;SY)");
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `sddl` is NUL-terminated; output `sd` is freed in `OwnedSecurityDescriptor::drop`.
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            PCWSTR(sddl.as_ptr()),
            SDDL_REVISION_1,
            &mut sd,
            None,
        )
    };
    if ok.is_ok() && !sd.0.is_null() {
        Some(OwnedSecurityDescriptor(sd))
    } else {
        None
    }
}

pub fn spawn_ipc_server(app: Arc<AppShared>, stop: Arc<AtomicBool>) {
    thread::Builder::new()
        .name("catdesk-ipc".into())
        .spawn(move || run_ipc_loop(app, stop))
        .expect("spawn catdesk-ipc thread");
}

fn run_ipc_loop(app: Arc<AppShared>, stop: Arc<AtomicBool>) {
    let pipe_w = to_wide_null(PIPE_NAME);
    let active_clients = Arc::new(AtomicUsize::new(0));
    let mut first_instance = true;

    let Some(sd_owner) = build_owner_only_sd() else {
        tracing::error!("Failed to build owner-only DACL for IPC pipe; IPC server disabled");
        return;
    };

    while !stop.load(Ordering::Relaxed) {
        let open_mode = if first_instance {
            PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE
        } else {
            PIPE_ACCESS_DUPLEX
        };

        let sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd_owner.0.0,
            bInheritHandle: false.into(),
        };

        // SAFETY: Valid NUL-terminated pipe name and owner-only `SECURITY_ATTRIBUTES`.
        let handle = unsafe {
            CreateNamedPipeW(
                PCWSTR(pipe_w.as_ptr()),
                open_mode,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                64 * 1024,
                64 * 1024,
                0,
                Some(&sa),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            if first_instance {
                tracing::error!(
                    "CreateNamedPipeW(FIRST_PIPE_INSTANCE) failed — pipe may already be owned by another process"
                );
                return;
            }
            tracing::error!("CreateNamedPipeW failed; retrying in 1s");
            thread::sleep(std::time::Duration::from_secs(1));
            continue;
        }
        first_instance = false;

        // SAFETY: `handle` is a valid named pipe handle.
        let connected = unsafe { ConnectNamedPipe(handle, None) };
        let ok = connected.is_ok() || unsafe { GetLastError() } == ERROR_PIPE_CONNECTED;

        if stop.load(Ordering::Relaxed) {
            // SAFETY: Close handle cleanly on shutdown.
            unsafe {
                let _ = DisconnectNamedPipe(handle);
                let _ = File::from_raw_handle(handle.0);
            }
            break;
        }

        if !ok {
            // SAFETY: Take ownership to close handle.
            let _ = unsafe { File::from_raw_handle(handle.0) };
            continue;
        }

        // SAFETY: `handle` is owned exclusively by `File`.
        let file = unsafe { File::from_raw_handle(handle.0) };

        if active_clients.fetch_add(1, Ordering::SeqCst) >= MAX_IPC_CLIENTS {
            active_clients.fetch_sub(1, Ordering::SeqCst);
            let mut f = file;
            let _ = f.write_all(b"{\"ok\":false,\"error\":\"Too many concurrent IPC clients\"}\n");
            continue;
        }

        let app_clone = Arc::clone(&app);
        let clients_clone = Arc::clone(&active_clients);
        thread::spawn(move || {
            handle_client(app_clone, file);
            clients_clone.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

fn handle_client(app: Arc<AppShared>, pipe: File) {
    let Ok(mut writer) = pipe.try_clone() else {
        return;
    };
    let limited = pipe.take(MAX_IPC_REQUEST_BYTES + 1);
    let mut reader = BufReader::new(limited);
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) | Err(_) => return,
        Ok(n) if n as u64 > MAX_IPC_REQUEST_BYTES => {
            let resp = IpcResponse::err("IPC request exceeds 64 KiB limit");
            if let Ok(mut out) = serde_json::to_string(&resp) {
                out.push('\n');
                let _ = writer.write_all(out.as_bytes());
                let _ = writer.flush();
            }
            return;
        }
        Ok(_) => {}
    }

    let trimmed = line.trim().trim_start_matches('\u{FEFF}');
    if trimmed.is_empty() {
        return;
    }

    let resp = match serde_json::from_str::<IpcRequest>(trimmed) {
        Ok(req) => dispatch_request(&app, req),
        Err(e) => IpcResponse::err(format!("Invalid IPC request: {e}")),
    };

    if let Ok(mut out) = serde_json::to_string(&resp) {
        out.push('\n');
        let _ = writer.write_all(out.as_bytes());
        let _ = writer.flush();
    }
}

pub fn dispatch_request(app: &AppShared, req: IpcRequest) -> IpcResponse {
    match req {
        IpcRequest::Status => IpcResponse::ok(app.full_status_json()),
        IpcRequest::GetConfig => match serde_json::to_value(app.engine.config()) {
            Ok(v) => IpcResponse::ok(v),
            Err(e) => IpcResponse::err(e.to_string()),
        },
        IpcRequest::SetZone { points } => match app.engine.update_zone(points) {
            Ok(cfg) => IpcResponse::ok(json!({ "desk_polygon": cfg.desk_polygon })),
            Err(e) => IpcResponse::err(e),
        },
        IpcRequest::Snapshot {
            out_path,
            annotated,
        } => match app
            .engine
            .save_direct_snapshot(&PathBuf::from(&out_path), annotated)
        {
            Ok((w, h)) => IpcResponse::ok(json!({
                "path": out_path,
                "width": w,
                "height": h,
                "annotated": annotated
            })),
            Err(e) => IpcResponse::err(e),
        },
        IpcRequest::Pause { paused } => {
            app.engine.set_paused(paused);
            app.sync_tray_now();
            IpcResponse::ok(json!({ "paused": paused }))
        }
        IpcRequest::SetLan { enabled } => match app.set_lan_enabled(enabled) {
            Ok(urls) => IpcResponse::ok(json!({ "lan_enabled": enabled, "lan_urls": urls })),
            Err(e) => IpcResponse::err(e),
        },
        IpcRequest::PushoverSet {
            user_key,
            application_token,
        } => {
            let cfg = app.engine.config();
            let user_clean = user_key.trim().trim_start_matches('\u{FEFF}');
            let token_clean = application_token.trim().trim_start_matches('\u{FEFF}');
            let resolved_user = if user_clean.is_empty() {
                match PushoverCredentials::load(&*app.secrets, &cfg.pushover_credential_target) {
                    Ok(existing) => existing.user_key().to_string(),
                    Err(_) => {
                        return IpcResponse::err(
                            "user_key is required when no Pushover key is stored yet.",
                        );
                    }
                }
            } else {
                user_clean.to_string()
            };
            match validate_pushover_credentials(&*app.transport, &resolved_user, token_clean) {
                Ok(creds) => match creds.save(&*app.secrets, &cfg.pushover_credential_target) {
                    Ok(()) => IpcResponse::ok(json!({
                        "stored": true,
                        "target": cfg.pushover_credential_target
                    })),
                    Err(e) => IpcResponse::err(e.to_string()),
                },
                Err(e) => IpcResponse::err(e.to_string()),
            }
        }
        IpcRequest::PushoverTest => {
            let res = app.engine.dispatcher().send_pushover(
                "CatDeskDetector Test",
                "Test alert from CatDeskDetector CLI",
                0,
            );
            if res.ok {
                IpcResponse::ok(serde_json::to_value(res).unwrap_or(json!({})))
            } else {
                IpcResponse {
                    ok: false,
                    data: serde_json::to_value(&res).ok(),
                    error: Some(res.detail),
                }
            }
        }
        IpcRequest::WebhookList => {
            let hooks = app.engine.config().webhooks;
            IpcResponse::ok(serde_json::to_value(hooks).unwrap_or(json!([])))
        }
        IpcRequest::WebhookAdd {
            name,
            url,
            kind,
            source_id,
            ttl_seconds,
            secret,
        } => {
            let target = WebhookTarget {
                name: name.clone(),
                url,
                kind,
                enabled: true,
                timeout_seconds: 3.0,
                events: vec!["cat_on_desk".into(), "cat_off_desk".into()],
                source_id,
                ttl_seconds,
                secret_target: None,
            };
            if let Err(e) = target.validate() {
                return IpcResponse::err(e.to_string());
            }
            if let Some(sec) = secret {
                let sec_clean = sec.trim().trim_start_matches('\u{FEFF}');
                if let Err(e) = app.secrets.write_plain_utf16(
                    &target.effective_secret_target(),
                    "CatDeskDetector Webhook",
                    "HMAC shared secret for CatDeskDetector webhook",
                    sec_clean,
                ) {
                    return IpcResponse::err(format!("Failed storing webhook secret: {e}"));
                }
            }
            match app.engine.update_config(|cfg| {
                cfg.webhooks.retain(|h| h.name != name);
                cfg.webhooks.push(target);
            }) {
                Ok(updated) => IpcResponse::ok(json!({ "webhooks": updated.webhooks })),
                Err(e) => IpcResponse::err(e),
            }
        }
        IpcRequest::WebhookRemove { name } => {
            let existing = app
                .engine
                .config()
                .webhooks
                .into_iter()
                .find(|h| h.name == name);
            let Some(hook) = existing else {
                return IpcResponse::err(format!("Webhook '{name}' not found"));
            };
            let _ = app.secrets.delete(&hook.effective_secret_target());
            match app.engine.update_config(|cfg| {
                cfg.webhooks.retain(|h| h.name != name);
            }) {
                Ok(updated) => IpcResponse::ok(json!({ "webhooks": updated.webhooks })),
                Err(e) => IpcResponse::err(e),
            }
        }
        IpcRequest::WebhookTest { name } => match app.engine.dispatcher().test_webhook(&name) {
            Some(res) if res.ok => IpcResponse::ok(serde_json::to_value(res).unwrap_or(json!({}))),
            Some(res) => IpcResponse {
                ok: false,
                data: serde_json::to_value(&res).ok(),
                error: Some(res.detail),
            },
            None => IpcResponse::err(format!("Webhook '{name}' not found")),
        },
        IpcRequest::AuthStatus => match app.auth.is_configured() {
            Ok(configured) => IpcResponse::ok(json!({
                "configured": configured,
                "auth_enabled": app.engine.config().auth_enabled
            })),
            Err(e) => IpcResponse::err(e.to_string()),
        },
        IpcRequest::AuthSetPassword { password } => {
            let clean = password.trim_start_matches('\u{FEFF}');
            match app.auth.set_password_admin(clean) {
                Ok(()) => IpcResponse::ok(json!({ "configured": true })),
                Err(e) => IpcResponse::err(e.to_string()),
            }
        }
        IpcRequest::AuthResetPassword => match app.auth.reset_password() {
            Ok(()) => IpcResponse::ok(json!({ "configured": false })),
            Err(e) => IpcResponse::err(e.to_string()),
        },
        IpcRequest::AuthLogoutAll => match app.auth.revoke_all_sessions() {
            Ok(()) => IpcResponse::ok(json!({ "revoked": true })),
            Err(e) => IpcResponse::err(e.to_string()),
        },
        IpcRequest::SetAutostart { enabled } => match app.set_autostart(enabled) {
            Ok(()) => IpcResponse::ok(json!({ "start_at_login": enabled })),
            Err(e) => IpcResponse::err(e),
        },
        IpcRequest::CheckUpdate => {
            let (ok, val) = check_updates_blocking(app);
            if ok {
                IpcResponse::ok(val)
            } else {
                let err = val
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Update check unavailable")
                    .to_string();
                IpcResponse {
                    ok: false,
                    data: Some(val),
                    error: Some(err),
                }
            }
        }
        IpcRequest::ReportIssue {
            summary,
            message,
            reply_to,
            include_logs,
        } => {
            let os = format!("Windows {}", windows_build_number());
            let logs = if include_logs {
                Some(build_allowlisted_diagnostics(
                    env!("CARGO_PKG_VERSION"),
                    &os,
                    &app.engine.status_summary(),
                ))
            } else {
                None
            };
            let draft = IssueReportDraft {
                app_version: env!("CARGO_PKG_VERSION").to_string(),
                os,
                summary,
                message,
                reply_to,
                logs,
            };
            let report = match IssueReport::new(&draft) {
                Ok(r) => r,
                Err(e) => return IpcResponse::err(e.to_string()),
            };
            let client = IssueClient::new(Arc::clone(&app.transport));
            let cancelled = AtomicBool::new(false);
            match client.submit(&report, &cancelled) {
                Ok(receipt) => IpcResponse::ok(json!({
                    "report_id": receipt.report_id,
                    "duplicate": receipt.duplicate
                })),
                Err(e) => IpcResponse::err(e.to_string()),
            }
        }
        IpcRequest::OpenWindow => {
            app.ui.send(UiCommand::OpenWindow { tab: None });
            IpcResponse::ok(json!({ "opened": true }))
        }
        IpcRequest::Shutdown => {
            app.ui.send(UiCommand::Shutdown);
            IpcResponse::ok(json!({ "shutting_down": true }))
        }
    }
}

pub fn check_updates_blocking(app: &AppShared) -> (bool, serde_json::Value) {
    let client = match UpdateClient::new(Arc::clone(&app.transport)) {
        Ok(c) => c,
        Err(e) => return (false, json!({ "status": "error", "message": e.to_string() })),
    };
    let current = Release {
        build: 2,
        version: Version::parse(env!("CARGO_PKG_VERSION")).unwrap_or(Version([0, 2, 0])),
    };
    match client.check_for_update(current, windows_build_number()) {
        Ok(UpdateCheck::UpToDate) => (
            true,
            json!({
                "status": "up_to_date",
                "message": format!("You are up to date (v{}).", env!("CARGO_PKG_VERSION"))
            }),
        ),
        Ok(UpdateCheck::UnsupportedWindows(ac)) => (
            true,
            json!({
                "status": "unsupported_windows",
                "version": ac.release.version.to_string(),
                "message": format!("Version {} requires Windows build {}.", ac.release.version, ac.minimum_windows_build)
            }),
        ),
        Ok(UpdateCheck::Available(ac)) => (
            true,
            json!({
                "status": "available",
                "version": ac.release.version.to_string(),
                "build": ac.release.build,
                "url": ac.url.to_string(),
                "message": format!("Update v{} (build {}) is available on GitHub Releases.", ac.release.version, ac.release.build)
            }),
        ),
        Err(e) => (
            false,
            json!({ "status": "unavailable", "message": e.to_string() }),
        ),
    }
}

/// Reads Windows CurrentBuildNumber directly from the registry (zero subprocess / console flash).
pub fn windows_build_number() -> u32 {
    let subkey = to_wide_null(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion");
    let value = to_wide_null("CurrentBuildNumber");
    let mut hkey = HKEY::default();
    // SAFETY: Standard read-only registry query closed before return.
    let opened = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
    };
    if opened.is_err() {
        return 19041;
    }
    let mut buf = [0u16; 32];
    let mut cb = (buf.len() * 2) as u32;
    // SAFETY: `hkey` is open; `buf` holds `cb` bytes.
    let res = unsafe {
        RegGetValueW(
            hkey,
            PCWSTR::null(),
            PCWSTR(value.as_ptr()),
            RRF_RT_REG_SZ,
            None,
            Some(buf.as_mut_ptr().cast()),
            Some(&mut cb),
        )
    };
    // SAFETY: Close registry handle.
    let _ = unsafe { RegCloseKey(hkey) };
    if res.is_ok() {
        let len = (cb as usize / 2).saturating_sub(1).min(buf.len());
        String::from_utf16_lossy(&buf[..len])
            .trim()
            .parse()
            .unwrap_or(19041)
    } else {
        19041
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::make_test_app;
    use catdesk_core::config::WebhookKind;

    #[test]
    fn ipc_zone_pause_and_lan_toggle_update_state_and_config() {
        let (app, _dir) = make_test_app();
        let mut rebind_rx = app.lan_rebind_tx.subscribe();

        // Invalid zone is rejected.
        let bad_zone = dispatch_request(
            &app,
            IpcRequest::SetZone {
                points: vec![[0.1, 0.1], [0.5, 0.5]],
            },
        );
        assert!(!bad_zone.ok);

        // Valid zone updates config.
        let pts = vec![[0.1, 0.4], [0.8, 0.4], [0.8, 0.7], [0.1, 0.7]];
        let ok_zone = dispatch_request(&app, IpcRequest::SetZone { points: pts.clone() });
        assert!(ok_zone.ok);
        assert_eq!(app.engine.config().desk_polygon, pts);

        // Pause updates engine state.
        let pause = dispatch_request(&app, IpcRequest::Pause { paused: true });
        assert!(pause.ok);
        assert!(app.engine.status().paused);

        // LAN toggle updates config and notifies bind supervisor channel.
        let lan_on = dispatch_request(&app, IpcRequest::SetLan { enabled: true });
        assert!(lan_on.ok);
        assert!(app.engine.config().lan_enabled);
        assert_eq!(rebind_rx.borrow_and_update().0, "0.0.0.0");

        let lan_off = dispatch_request(&app, IpcRequest::SetLan { enabled: false });
        assert!(lan_off.ok);
        assert!(!app.engine.config().lan_enabled);
        assert_eq!(rebind_rx.borrow_and_update().0, "127.0.0.1");

        app.engine.stop();
    }

    #[test]
    fn ipc_pushover_set_validates_and_preserves_existing_user_key() {
        let (app, _dir) = make_test_app();
        let user = "u".repeat(30);
        let tok1 = "a".repeat(30);
        let tok2 = "b".repeat(30);

        // Blank user_key when nothing is stored yet must fail.
        let missing_user = dispatch_request(
            &app,
            IpcRequest::PushoverSet {
                user_key: "".into(),
                application_token: tok1.clone(),
            },
        );
        assert!(!missing_user.ok);

        // Storing valid keys succeeds (StubTransport returns {"status":1}).
        let saved = dispatch_request(
            &app,
            IpcRequest::PushoverSet {
                user_key: user.clone(),
                application_token: tok1,
            },
        );
        assert!(saved.ok, "{:?}", saved.error);

        // Updating with blank user_key preserves the stored user key and updates only the token.
        let updated = dispatch_request(
            &app,
            IpcRequest::PushoverSet {
                user_key: "".into(),
                application_token: tok2.clone(),
            },
        );
        assert!(updated.ok, "{:?}", updated.error);
        let stored = PushoverCredentials::load(
            &*app.secrets,
            &app.engine.config().pushover_credential_target,
        )
        .unwrap();
        assert_eq!(stored.user_key(), user);
        let raw_json = app
            .secrets
            .read_plain_utf16(&app.engine.config().pushover_credential_target)
            .unwrap()
            .unwrap();
        assert!(raw_json.contains(&tok2), "expected updated token in store");
        app.engine.stop();
    }

    #[test]
    fn ipc_webhook_lifecycle_stores_and_cleans_up_secret() {
        let (app, _dir) = make_test_app();

        let add = dispatch_request(
            &app,
            IpcRequest::WebhookAdd {
                name: "guard".into(),
                url: "http://192.0.2.30:38471".into(),
                kind: WebhookKind::Catguard,
                source_id: "cat-desk-detector".into(),
                ttl_seconds: 300,
                secret: Some("top-secret-hmac".into()),
            },
        );
        assert!(add.ok, "{:?}", add.error);
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/guard")
                .unwrap()
                .as_deref(),
            Some("top-secret-hmac")
        );

        let list = dispatch_request(&app, IpcRequest::WebhookList);
        assert!(list.ok);
        assert_eq!(list.data.unwrap().as_array().unwrap().len(), 1);

        let test = dispatch_request(&app, IpcRequest::WebhookTest { name: "guard".into() });
        assert!(test.ok, "{:?}", test.error);

        let remove = dispatch_request(&app, IpcRequest::WebhookRemove { name: "guard".into() });
        assert!(remove.ok, "{:?}", remove.error);
        assert!(app.engine.config().webhooks.is_empty());
        assert_eq!(
            app.secrets
                .read_plain_utf16("CatDeskDetector/webhooks/guard")
                .unwrap(),
            None
        );

        let remove_missing =
            dispatch_request(&app, IpcRequest::WebhookRemove { name: "guard".into() });
        assert!(!remove_missing.ok);
        app.engine.stop();
    }

    #[test]
    fn ipc_auth_commands_manage_password_and_sessions() {
        let (app, _dir) = make_test_app();

        let st0 = dispatch_request(&app, IpcRequest::AuthStatus);
        assert!(st0.ok);
        assert_eq!(st0.data.unwrap()["configured"], false);

        let set = dispatch_request(
            &app,
            IpcRequest::AuthSetPassword {
                password: "correct horse battery".into(),
            },
        );
        assert!(set.ok, "{:?}", set.error);
        let token = app.auth.login("correct horse battery", "127.0.0.1").unwrap();
        assert!(app.auth.verify_token(&token));

        let logout = dispatch_request(&app, IpcRequest::AuthLogoutAll);
        assert!(logout.ok);
        assert!(!app.auth.verify_token(&token));

        let reset = dispatch_request(&app, IpcRequest::AuthResetPassword);
        assert!(reset.ok);
        assert!(!app.auth.is_configured().unwrap());
        app.engine.stop();
    }
}
