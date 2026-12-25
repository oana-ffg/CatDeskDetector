//! Agent-friendly CLI (`catdesk`) for CatDeskDetector.
//!
//! Communicates with the running `CatDeskDetector.exe` tray app over a local
//! same-user Windows Named Pipe (`\\.\pipe\CatDeskDetector`) so AI agents and
//! scripts can inspect status, grab snapshots, set the keyboard zone polygon,
//! configure Pushover & webhooks, toggle LAN, manage passwords, check updates,
//! and submit issues with zero GUI or computer-use automation.

use catdesk_core::config::{PointNorm, WebhookKind};
use catdesk_core::ipc::{IpcRequest, IpcResponse, PIPE_NAME};
use clap::{Parser, Subcommand, ValueEnum};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "catdesk",
    version,
    about = "Agent-friendly CLI for CatDeskDetector (local cat-on-desk tray app)"
)]
struct Cli {
    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show live detector status, active model, LAN state, and errors
    Status,
    /// Grab a fresh webcam snapshot (for calibrating the keyboard zone)
    Snapshot {
        /// Destination JPEG file path
        #[arg(long)]
        out: PathBuf,
        /// Draw current detection zone and boxes onto the snapshot
        #[arg(long)]
        annotated: bool,
    },
    /// Inspect or update the keyboard/desk detection polygon
    Zone {
        #[command(subcommand)]
        action: ZoneAction,
    },
    /// Inspect or update detector configuration JSON
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Configure or test Pushover notifications (reads secrets from stdin)
    Pushover {
        #[command(subcommand)]
        action: PushoverAction,
    },
    /// Manage outgoing webhooks (CatGuard HMAC-SHA256 or generic JSON)
    Webhook {
        #[command(subcommand)]
        action: WebhookAction,
    },
    /// Toggle or inspect LAN web server exposure
    Lan {
        #[command(subcommand)]
        action: LanAction,
    },
    /// Manage web login password and active LAN sessions
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },
    /// Pause detection
    Pause,
    /// Resume detection
    Resume,
    /// Configure Start at Windows Login
    Autostart {
        #[arg(value_enum)]
        state: OnOff,
    },
    /// Check GitHub Releases for a signed update
    Update {
        #[command(subcommand)]
        action: UpdateAction,
    },
    /// Submit an issue report via FireFun issue-intake
    ReportIssue {
        #[arg(long, default_value = "")]
        summary: String,
        #[arg(long)]
        message: String,
        #[arg(long, default_value = "")]
        reply_to: String,
        #[arg(long)]
        no_logs: bool,
    },
    /// Open the CatDeskDetector desktop window
    Open,
    /// Start the CatDeskDetector tray app detached
    Start,
    /// Gracefully shut down the running CatDeskDetector tray app
    Stop,
}

#[derive(Clone, Copy, ValueEnum)]
enum OnOff {
    On,
    Off,
}

#[derive(Subcommand)]
enum ZoneAction {
    /// Print current normalized polygon vertices
    Get,
    /// Replace the detection zone polygon from a JSON array of [x, y] normalized pairs
    Set {
        /// JSON string, e.g. "[[0.13,0.48],[0.79,0.60],[0.76,0.72],[0.125,0.59]]"
        #[arg(long)]
        points: String,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Print full current configuration JSON
    Get,
}

#[derive(Subcommand)]
enum PushoverAction {
    /// Validate and store Pushover keys in Windows Credential Manager (reads secrets from stdin)
    Set {
        /// Read JSON `{"user_key":"...","application_token":"..."}` from stdin
        #[arg(long)]
        from_stdin: bool,
    },
    /// Send a test Pushover notification
    Test,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliWebhookKind {
    Catguard,
    Generic,
}

impl From<CliWebhookKind> for WebhookKind {
    fn from(v: CliWebhookKind) -> Self {
        match v {
            CliWebhookKind::Catguard => WebhookKind::Catguard,
            CliWebhookKind::Generic => WebhookKind::Generic,
        }
    }
}

#[derive(Subcommand)]
enum WebhookAction {
    /// List configured webhooks
    List,
    /// Add or update a webhook target
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        url: String,
        #[arg(long, value_enum, default_value = "catguard")]
        kind: CliWebhookKind,
        #[arg(long, default_value = "cat-desk-detector")]
        source_id: String,
        #[arg(long, default_value_t = 300)]
        ttl_seconds: u32,
        /// Read shared HMAC secret from stdin (never pass secrets in CLI args!)
        #[arg(long)]
        secret_stdin: bool,
    },
    /// Remove a webhook by name
    Remove { name: String },
    /// Test a configured webhook (sends signed GET /v1/status for CatGuard)
    Test { name: String },
}

#[derive(Subcommand)]
enum LanAction {
    /// Enable LAN web access (binds 0.0.0.0)
    On,
    /// Restrict web server to localhost only (binds 127.0.0.1)
    Off,
    /// Show current LAN status and URLs
    Status,
}

#[derive(Subcommand)]
enum AuthAction {
    /// Show whether a web login password is configured
    Status,
    /// Set or replace the web login password (reads password line from stdin)
    SetPassword {
        #[arg(long)]
        password_stdin: bool,
    },
    /// Reset (delete) the web login password and sign out all LAN sessions
    ResetPassword,
    /// Rotate session signing key to sign out all LAN browsers
    LogoutAll,
}

#[derive(Subcommand)]
enum UpdateAction {
    /// Check GitHub Releases appcast for a newer signed build
    Check,
}

fn send_ipc(req: &IpcRequest) -> Result<IpcResponse, String> {
    let mut pipe = OpenOptions::new()
        .read(true)
        .write(true)
        .open(PIPE_NAME)
        .map_err(|e| {
            format!(
                "Could not connect to running CatDeskDetector tray app ({PIPE_NAME}): {e}. Start it with `catdesk start`."
            )
        })?;

    let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
    line.push('\n');
    pipe.write_all(line.as_bytes())
        .map_err(|e| format!("Failed writing IPC request: {e}"))?;
    pipe.flush()
        .map_err(|e| format!("Failed flushing IPC request: {e}"))?;

    let mut reader = BufReader::new(pipe);
    let mut resp_line = String::new();
    reader
        .read_line(&mut resp_line)
        .map_err(|e| format!("Failed reading IPC response: {e}"))?;
    if resp_line.trim().is_empty() {
        return Err("CatDeskDetector closed the IPC pipe without responding".into());
    }
    serde_json::from_str(&resp_line).map_err(|e| format!("Invalid IPC response JSON: {e}"))
}

fn read_stdin_trimmed() -> Result<String, String> {
    let mut buf = String::new();
    std::io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| format!("Failed reading stdin: {e}"))?;
    Ok(buf.trim_start_matches('\u{FEFF}').trim().to_string())
}

fn start_tray_app() -> Result<serde_json::Value, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let sibling = exe
        .parent()
        .map(|p| p.join("CatDeskDetector.exe"))
        .ok_or_else(|| "Could not determine CatDeskDetector.exe path".to_string())?;
    if !sibling.exists() {
        return Err(format!(
            "CatDeskDetector.exe not found next to catdesk.exe at {}",
            sibling.display()
        ));
    }
    // Launch detached using CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS
    use std::os::windows::process::CommandExt;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    let child = std::process::Command::new(&sibling)
        .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
        .spawn()
        .map_err(|e| format!("Failed to start {}: {e}", sibling.display()))?;
    Ok(serde_json::json!({
        "started": true,
        "pid": child.id(),
        "exe": sibling.display().to_string()
    }))
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let result: Result<IpcResponse, String> = match cli.command {
        Commands::Start => start_tray_app().map(IpcResponse::ok),
        Commands::Status => send_ipc(&IpcRequest::Status),
        Commands::Snapshot { out, annotated } => {
            let abs = if out.is_absolute() {
                out
            } else {
                std::env::current_dir()
                    .unwrap_or_else(|_| PathBuf::from("."))
                    .join(out)
            };
            send_ipc(&IpcRequest::Snapshot {
                out_path: abs.to_string_lossy().to_string(),
                annotated,
            })
        }
        Commands::Zone { action } => match action {
            ZoneAction::Get => send_ipc(&IpcRequest::GetConfig).map(|mut r| {
                if let Some(val) = r.data.as_mut() {
                    let poly = val.get("desk_polygon").cloned().unwrap_or(serde_json::Value::Null);
                    r.data = Some(serde_json::json!({ "desk_polygon": poly }));
                }
                r
            }),
            ZoneAction::Set { points } => match serde_json::from_str::<Vec<PointNorm>>(&points) {
                Ok(pts) => send_ipc(&IpcRequest::SetZone { points: pts }),
                Err(e) => Err(format!("Invalid --points JSON (expected [[x,y], ...]): {e}")),
            },
        },
        Commands::Config { action } => match action {
            ConfigAction::Get => send_ipc(&IpcRequest::GetConfig),
        },
        Commands::Pushover { action } => match action {
            PushoverAction::Set { from_stdin } => {
                if !from_stdin {
                    Err("Pass --from-stdin and pipe JSON {\"user_key\":\"...\",\"application_token\":\"...\"} on stdin (secrets are never accepted as CLI arguments).".into())
                } else {
                    read_stdin_trimmed().and_then(|raw| {
                        #[derive(serde::Deserialize)]
                        struct Creds {
                            #[serde(default)]
                            user_key: String,
                            application_token: String,
                        }
                        let c: Creds = serde_json::from_str(&raw)
                            .map_err(|e| format!("Invalid stdin JSON: {e}"))?;
                        send_ipc(&IpcRequest::PushoverSet {
                            user_key: c.user_key,
                            application_token: c.application_token,
                        })
                    })
                }
            }
            PushoverAction::Test => send_ipc(&IpcRequest::PushoverTest),
        },
        Commands::Webhook { action } => match action {
            WebhookAction::List => send_ipc(&IpcRequest::WebhookList),
            WebhookAction::Add {
                name,
                url,
                kind,
                source_id,
                ttl_seconds,
                secret_stdin,
            } => {
                let secret = if secret_stdin {
                    match read_stdin_trimmed() {
                        Ok(s) if !s.is_empty() => Some(s),
                        Ok(_) => {
                            eprintln!("Error: --secret-stdin was set but stdin was empty");
                            return ExitCode::FAILURE;
                        }
                        Err(e) => {
                            eprintln!("Error: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                } else {
                    None
                };
                send_ipc(&IpcRequest::WebhookAdd {
                    name,
                    url,
                    kind: kind.into(),
                    source_id,
                    ttl_seconds,
                    secret,
                })
            }
            WebhookAction::Remove { name } => send_ipc(&IpcRequest::WebhookRemove { name }),
            WebhookAction::Test { name } => send_ipc(&IpcRequest::WebhookTest { name }),
        },
        Commands::Lan { action } => match action {
            LanAction::On => send_ipc(&IpcRequest::SetLan { enabled: true }),
            LanAction::Off => send_ipc(&IpcRequest::SetLan { enabled: false }),
            LanAction::Status => send_ipc(&IpcRequest::Status).map(|mut r| {
                if let Some(val) = r.data.as_ref() {
                    r.data = Some(serde_json::json!({
                        "lan_enabled": val.get("lan_enabled"),
                        "lan_urls": val.get("lan_urls"),
                        "auth_configured": val.get("auth_configured"),
                    }));
                }
                r
            }),
        },
        Commands::Auth { action } => match action {
            AuthAction::Status => send_ipc(&IpcRequest::AuthStatus),
            AuthAction::SetPassword { password_stdin } => {
                if !password_stdin {
                    Err("Pass --password-stdin and pipe the new password on stdin (secrets are never accepted as CLI arguments).".into())
                } else {
                    read_stdin_trimmed()
                        .and_then(|password| send_ipc(&IpcRequest::AuthSetPassword { password }))
                }
            }
            AuthAction::ResetPassword => send_ipc(&IpcRequest::AuthResetPassword),
            AuthAction::LogoutAll => send_ipc(&IpcRequest::AuthLogoutAll),
        },
        Commands::Pause => send_ipc(&IpcRequest::Pause { paused: true }),
        Commands::Resume => send_ipc(&IpcRequest::Pause { paused: false }),
        Commands::Autostart { state } => send_ipc(&IpcRequest::SetAutostart {
            enabled: matches!(state, OnOff::On),
        }),
        Commands::Update { action } => match action {
            UpdateAction::Check => send_ipc(&IpcRequest::CheckUpdate),
        },
        Commands::ReportIssue {
            summary,
            message,
            reply_to,
            no_logs,
        } => send_ipc(&IpcRequest::ReportIssue {
            summary,
            message,
            reply_to,
            include_logs: !no_logs,
        }),
        Commands::Open => send_ipc(&IpcRequest::OpenWindow),
        Commands::Stop => send_ipc(&IpcRequest::Shutdown),
    };

    match result {
        Ok(resp) if resp.ok => {
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&resp.data.unwrap_or(serde_json::Value::Null))
                        .unwrap_or_else(|_| "{}".into())
                );
            } else if let Some(data) = resp.data {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&data).unwrap_or_else(|_| "ok".into())
                );
            } else {
                println!("ok");
            }
            ExitCode::SUCCESS
        }
        Ok(resp) => {
            let msg = resp.error.unwrap_or_else(|| "Unknown error".into());
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": false, "error": msg })
                );
            } else {
                eprintln!("Error: {msg}");
            }
            ExitCode::FAILURE
        }
        Err(msg) => {
            if cli.json {
                println!("{}", serde_json::json!({ "ok": false, "error": msg }));
            } else {
                eprintln!("Error: {msg}");
            }
            ExitCode::FAILURE
        }
    }
}
