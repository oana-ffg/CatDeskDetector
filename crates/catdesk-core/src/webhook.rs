//! Outgoing notifications: Pushover, CatGuard and generic JSON webhooks.

pub mod catguard;
mod dispatcher;
mod incidents;
pub mod pushover;

pub use dispatcher::{DeliveryCallback, NotificationDispatcher, RetryPolicy};
pub use incidents::SystemIncidentTracker;

use serde::{Deserialize, Serialize};

/// The final outcome of one notification on one channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryResult {
    /// `"pushover"` or `"webhook:<name>"`.
    pub channel: String,
    pub ok: bool,
    /// From the last attempt that got a response.
    pub status_code: Option<u16>,
    pub detail: String,
    /// How many requests were sent. `0` if the notification could not be built,
    /// for example because a credential is missing.
    pub attempts: u32,
    /// RFC 3339.
    pub timestamp_utc: String,
}
