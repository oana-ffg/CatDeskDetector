//! Local Named Pipe JSON-RPC protocol (`\\.\pipe\CatDeskDetector`) between `catdesk` CLI and tray app.

use crate::config::{PointNorm, WebhookKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PIPE_NAME: &str = r"\\.\pipe\CatDeskDetector";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcRequest {
    Status,
    GetConfig,
    SetZone {
        points: Vec<PointNorm>,
    },
    Snapshot {
        out_path: String,
        #[serde(default)]
        annotated: bool,
    },
    Pause {
        paused: bool,
    },
    SetLan {
        enabled: bool,
    },
    PushoverSet {
        user_key: String,
        application_token: String,
    },
    PushoverTest,
    WebhookList,
    WebhookAdd {
        name: String,
        url: String,
        kind: WebhookKind,
        #[serde(default = "default_source_id")]
        source_id: String,
        #[serde(default = "default_ttl")]
        ttl_seconds: u32,
        secret: Option<String>,
    },
    WebhookRemove {
        name: String,
    },
    WebhookTest {
        name: String,
    },
    AuthStatus,
    AuthSetPassword {
        password: String,
    },
    AuthResetPassword,
    AuthLogoutAll,
    SetAutostart {
        enabled: bool,
    },
    CheckUpdate,
    ReportIssue {
        summary: String,
        message: String,
        #[serde(default)]
        reply_to: String,
        #[serde(default = "default_true")]
        include_logs: bool,
    },
    OpenWindow,
    Shutdown,
}

fn default_source_id() -> String {
    "cat-desk-detector".into()
}
fn default_ttl() -> u32 {
    300
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl IpcResponse {
    pub fn ok(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    pub fn err(msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            error: Some(msg.into()),
        }
    }
}
