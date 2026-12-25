//! Native Windows system-tray application for CatDeskDetector.
//!
//! Launches a single-instance Win32 tray icon + embedded WebView2 UI + Axum web/LAN
//! server + Windows Named Pipe CLI IPC server + ONNX DirectML cat detector engine.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod autostart;
mod credentials;
mod ipc_server;
mod server;
mod tray;
mod updater;
mod window;

use crate::credentials::WindowsCredentialStore;
use crate::server::{AppShared, run_server_supervisor};
use crate::tray::TrayMenuAction;
use crate::window::{UiCommand, UiHandle, WindowConfig, run_ui_loop, show_fatal_error_dialog};
use catdesk_core::auth::WebAuthManager;
use catdesk_core::config::load_config;
use catdesk_core::http_client::ReqwestTransport;
use catdesk_core::logger_store::LoggerStore;
use catdesk_core::secrets::SecretStore;
use catdesk_core::webhook::{DeliveryCallback, NotificationDispatcher, RetryPolicy};
use catdesk_vision::DetectorEngine;
use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::{Notify, watch};
use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE};
use windows::Win32::System::Threading::CreateMutexW;
use windows::core::PCWSTR;

const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

struct SingleInstanceGuard(HANDLE);

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: Handle created by `CreateMutexW` and owned by this guard.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

enum InstanceOutcome {
    Primary(SingleInstanceGuard),
    AlreadyRunning,
    Error(String),
}

fn acquire_single_instance() -> InstanceOutcome {
    let name: Vec<u16> = OsStr::new(r"Local\CatDeskDetectorSingleInstance")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: NUL-terminated mutex name.
    let handle = match unsafe { CreateMutexW(None, false, PCWSTR(name.as_ptr())) } {
        Ok(h) => h,
        Err(e) => return InstanceOutcome::Error(format!("CreateMutexW failed: {e}")),
    };
    // SAFETY: Check if mutex already existed before our call.
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        let _ = unsafe { CloseHandle(handle) };
        return InstanceOutcome::AlreadyRunning;
    }
    InstanceOutcome::Primary(SingleInstanceGuard(handle))
}

fn resolve_app_dirs(exe_path: &Path) -> (PathBuf, PathBuf) {
    if let Ok(root) = std::env::var("CATDESK_ROOT") {
        let p = PathBuf::from(root);
        return (p.join("data"), p.join("models"));
    }
    if let Some(dir) = exe_path.parent() {
        if dir.join("models").is_dir() {
            return (dir.join("data"), dir.join("models"));
        }
        if let Some(parent2) = dir.parent().and_then(|p| p.parent())
            && parent2.join("models").is_dir()
        {
            return (parent2.join("data"), parent2.join("models"));
        }
    }
    let local_app_data = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let base = local_app_data.join("CatDeskDetector");
    (base.join("data"), base.join("models"))
}

fn generate_desktop_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS CSPRNG failed");
    hex::encode(bytes)
}

/// Simple size-capped rotating log writer in `data/catdesk.log` so release builds
/// (`windows_subsystem = "windows"`) always leave inspectable startup & runtime logs.
struct RotatingFileWriter {
    path: PathBuf,
    lock: Mutex<()>,
}

impl RotatingFileWriter {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            lock: Mutex::new(()),
        }
    }

    fn write_chunk(&self, buf: &[u8]) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(meta) = std::fs::metadata(&self.path)
            && meta.len() >= MAX_LOG_BYTES
        {
            let rotated = self.path.with_extension("log.1");
            let _ = std::fs::remove_file(&rotated);
            let _ = std::fs::rename(&self.path, &rotated);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = f.write_all(buf);
        }
    }
}

struct FileMakeWriter(Arc<RotatingFileWriter>);

struct FileLineWriter(Arc<RotatingFileWriter>);

impl Write for FileLineWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write_chunk(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for FileMakeWriter {
    type Writer = FileLineWriter;
    fn make_writer(&'a self) -> Self::Writer {
        FileLineWriter(Arc::clone(&self.0))
    }
}

fn fail_startup(log_path: &Path, message: &str) -> ! {
    tracing::error!("{message}");
    show_fatal_error_dialog(
        "CatDeskDetector Startup Error",
        &format!("{message}\n\nLog file: {}", log_path.display()),
    );
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("CatDeskDetector {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--apply-update") {
        if let (Some(pid_s), Some(target)) = (args.get(pos + 1), args.get(pos + 2))
            && let Ok(pid) = pid_s.parse::<u32>()
        {
            if let Err(err) = updater::apply_update_and_relaunch(pid, Path::new(target)) {
                show_fatal_error_dialog("CatDeskDetector Update Error", &err);
                std::process::exit(1);
            }
            return;
        }
        eprintln!("Usage: CatDeskDetector.exe --apply-update <old_pid> <target_exe>");
        std::process::exit(2);
    }

    let show_on_start = args.iter().any(|a| a == "--show");

    let exe_path = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("CatDeskDetector.exe"));
    let (data_dir, models_dir) = resolve_app_dirs(&exe_path);
    let _ = std::fs::create_dir_all(&data_dir);
    let log_path = data_dir.join("catdesk.log");

    let _instance_guard = match acquire_single_instance() {
        InstanceOutcome::Primary(g) => g,
        InstanceOutcome::AlreadyRunning => {
            let _ = OpenOptions::new()
                .read(true)
                .write(true)
                .open(catdesk_core::ipc::PIPE_NAME)
                .and_then(|mut f| f.write_all(b"{\"cmd\":\"open_window\"}\n"));
            return;
        }
        InstanceOutcome::Error(err) => {
            show_fatal_error_dialog("CatDeskDetector Startup Error", &err);
            std::process::exit(1);
        }
    };

    let file_writer = Arc::new(RotatingFileWriter::new(log_path.clone()));
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_ansi(false)
        .with_writer(FileMakeWriter(file_writer))
        .init();

    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        data_dir = %data_dir.display(),
        models_dir = %models_dir.display(),
        "Starting CatDeskDetector"
    );

    let config_path = data_dir.join("config.json");
    let cfg = match load_config(&config_path) {
        Ok(c) => c,
        Err(e) => fail_startup(
            &log_path,
            &format!("Failed to load {}: {e}", config_path.display()),
        ),
    };

    let logger = match LoggerStore::open(&data_dir) {
        Ok(l) => Arc::new(l),
        Err(e) => fail_startup(&log_path, &format!("Failed to open data store: {e}")),
    };

    let secrets: Arc<dyn SecretStore> = Arc::new(WindowsCredentialStore);
    let transport: Arc<dyn catdesk_core::http_client::HttpTransport> = match ReqwestTransport::new()
    {
        Ok(t) => Arc::new(t),
        Err(e) => fail_startup(&log_path, &format!("HTTP transport init failed: {e}")),
    };

    let engine_cell: Arc<OnceLock<Arc<DetectorEngine>>> = Arc::new(OnceLock::new());
    let logger_for_cb = Arc::clone(&logger);
    let engine_for_cb = Arc::clone(&engine_cell);
    let on_delivery: DeliveryCallback = Arc::new(move |event_id, result| {
        if !result.ok
            && let Some(eng) = engine_for_cb.get()
        {
            eng.record_notification_error();
        }
        if let Some(eid) = event_id
            && let Err(err) = logger_for_cb.append_event_delivery(eid, result)
        {
            tracing::error!(%err, event_id = eid, "Failed logging delivery result");
        }
    });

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

    let engine = match DetectorEngine::start_live(
        cfg.clone(),
        config_path,
        &models_dir,
        Arc::clone(&logger),
        Arc::clone(&dispatcher),
    ) {
        Ok(e) => e,
        Err(e) => fail_startup(&log_path, &format!("Failed to start DetectorEngine: {e}")),
    };
    let _ = engine_cell.set(Arc::clone(&engine));

    let desktop_token = generate_desktop_token();
    let ui_handle = UiHandle::new();
    let (lan_rebind_tx, lan_rebind_rx) =
        watch::channel((cfg.effective_bind_host().to_string(), cfg.port));
    let shutdown_notify = Arc::new(Notify::new());

    let app_shared = Arc::new(AppShared {
        engine: Arc::clone(&engine),
        auth,
        secrets,
        transport,
        ui: ui_handle.clone(),
        desktop_token: desktop_token.clone(),
        exe_path,
        lan_rebind_tx,
        bound_addr: std::sync::RwLock::new(format!("{}:{}", cfg.effective_bind_host(), cfg.port)),
        bind_error: std::sync::RwLock::new(None),
        shutdown_notify: Arc::clone(&shutdown_notify),
    });

    let stop_ipc = Arc::new(AtomicBool::new(false));
    ipc_server::spawn_ipc_server(Arc::clone(&app_shared), Arc::clone(&stop_ipc));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let app_for_server = Arc::clone(&app_shared);
    rt.spawn(async move {
        run_server_supervisor(app_for_server, lan_rebind_rx).await;
    });

    let app_for_tray_poll = Arc::clone(&app_shared);
    rt.spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(2));
        loop {
            tokio::select! {
                _ = app_for_tray_poll.shutdown_notify.notified() => break,
                _ = tick.tick() => {
                    app_for_tray_poll.sync_tray_now();
                }
            }
        }
    });

    let base_url = format!(
        "http://127.0.0.1:{}/?desktop_token={}",
        cfg.port, desktop_token
    );
    let initial_tray = app_shared.build_tray_state();

    let app_for_menu = Arc::clone(&app_shared);
    let ui_res = run_ui_loop(WindowConfig {
        initial_tray,
        base_url,
        show_on_start,
        handle: ui_handle,
        on_menu_action: Box::new(move |action| match action {
            TrayMenuAction::TogglePause => {
                let paused = !app_for_menu.engine.status().paused;
                app_for_menu.engine.set_paused(paused);
                app_for_menu.sync_tray_now();
            }
            TrayMenuAction::ToggleLan => {
                let next = !app_for_menu.engine.config().lan_enabled;
                if let Err(e) = app_for_menu.set_lan_enabled(next) {
                    tracing::error!(%e, "Tray LAN toggle failed");
                }
            }
            TrayMenuAction::ResetPassword => {
                if let Err(e) = app_for_menu.auth.reset_password() {
                    tracing::error!(%e, "Tray reset password failed");
                }
                app_for_menu.ui.send(UiCommand::OpenWindow {
                    tab: Some("lan".into()),
                });
            }
            TrayMenuAction::ToggleAutostart => {
                let next = !app_for_menu.engine.config().start_at_login;
                if let Err(e) = app_for_menu.set_autostart(next) {
                    tracing::error!(%e, "Tray autostart toggle failed");
                }
            }
            TrayMenuAction::CheckUpdates => {
                app_for_menu.ui.send(UiCommand::OpenWindow {
                    tab: Some("lan".into()),
                });
            }
            TrayMenuAction::Quit => {
                app_for_menu.ui.send(UiCommand::Shutdown);
            }
            TrayMenuAction::Open | TrayMenuAction::ReportIssue => {}
        }),
    });

    if let Err(err) = ui_res {
        tracing::error!(%err, "UI loop exited with error");
    }

    tracing::info!("Shutting down CatDeskDetector...");
    stop_ipc.store(true, Ordering::SeqCst);
    // Poke the named pipe once so ConnectNamedPipe unblocks promptly
    let _ = OpenOptions::new()
        .read(true)
        .write(true)
        .open(catdesk_core::ipc::PIPE_NAME);
    engine.stop();
    shutdown_notify.notify_waiters();
    dispatcher.shutdown(Duration::from_secs(3));
    rt.shutdown_timeout(Duration::from_secs(3));
}
