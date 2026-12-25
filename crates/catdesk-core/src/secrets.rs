//! Platform-neutral secret storage trait (backed by Windows Credential Manager in `catdesk-app`).

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::HashMap;
use std::sync::Mutex;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SecretError {
    #[error("credential '{0}' not found")]
    NotFound(String),
    #[error("credential '{0}' is invalid: {1}")]
    Invalid(String, String),
    #[error("credential store error for '{0}': {1}")]
    Backend(String, String),
}

/// Abstract secret store for UTF-16LE JSON or raw string credentials.
///
/// Kept free of generic methods so it can be shared as `Arc<dyn SecretStore>`. The
/// typed JSON helpers live in [`SecretStoreExt`], which every store gets for free.
pub trait SecretStore: Send + Sync {
    fn read_utf16_bytes(&self, target: &str) -> Result<Option<Vec<u8>>, SecretError>;
    fn write_utf16_bytes(
        &self,
        target: &str,
        username: &str,
        comment: &str,
        bytes: &[u8],
    ) -> Result<(), SecretError>;
    fn delete(&self, target: &str) -> Result<(), SecretError>;

    fn read_plain_utf16(&self, target: &str) -> Result<Option<String>, SecretError> {
        let Some(raw) = self.read_utf16_bytes(target)? else {
            return Ok(None);
        };
        if raw.len() % 2 != 0 {
            return Err(SecretError::Invalid(
                target.to_string(),
                "odd UTF-16LE byte length".into(),
            ));
        }
        let u16s: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        let text = String::from_utf16(&u16s)
            .map_err(|_| SecretError::Invalid(target.to_string(), "invalid UTF-16LE".into()))?;
        Ok(Some(text))
    }

    fn write_plain_utf16(
        &self,
        target: &str,
        username: &str,
        comment: &str,
        secret: &str,
    ) -> Result<(), SecretError> {
        let bytes: Vec<u8> = secret
            .encode_utf16()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        self.write_utf16_bytes(target, username, comment, &bytes)
    }
}

/// Typed JSON access on top of any [`SecretStore`], including `dyn SecretStore`.
pub trait SecretStoreExt: SecretStore {
    fn read_json<T: DeserializeOwned>(&self, target: &str) -> Result<Option<T>, SecretError> {
        let Some(text) = self.read_plain_utf16(target)? else {
            return Ok(None);
        };
        // serde_json messages can quote the offending value, which here is a secret,
        // so only the position is reported.
        serde_json::from_str(&text).map(Some).map_err(|e| {
            SecretError::Invalid(
                target.to_string(),
                format!(
                    "unexpected JSON content at line {} column {}",
                    e.line(),
                    e.column()
                ),
            )
        })
    }

    fn write_json<T: Serialize>(
        &self,
        target: &str,
        username: &str,
        comment: &str,
        value: &T,
    ) -> Result<(), SecretError> {
        let json = serde_json::to_string(value)
            .map_err(|e| SecretError::Invalid(target.to_string(), e.to_string()))?;
        self.write_plain_utf16(target, username, comment, &json)
    }
}

impl<S: SecretStore + ?Sized> SecretStoreExt for S {}

/// In-memory secret store for deterministic unit & integration tests.
#[derive(Default)]
pub struct MemorySecretStore {
    entries: Mutex<HashMap<String, Vec<u8>>>,
}

impl MemorySecretStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SecretStore for MemorySecretStore {
    fn read_utf16_bytes(&self, target: &str) -> Result<Option<Vec<u8>>, SecretError> {
        let guard = self.entries.lock().unwrap();
        Ok(guard.get(target).cloned())
    }

    fn write_utf16_bytes(
        &self,
        target: &str,
        _username: &str,
        _comment: &str,
        bytes: &[u8],
    ) -> Result<(), SecretError> {
        let mut guard = self.entries.lock().unwrap();
        guard.insert(target.to_string(), bytes.to_vec());
        Ok(())
    }

    fn delete(&self, target: &str) -> Result<(), SecretError> {
        let mut guard = self.entries.lock().unwrap();
        guard.remove(target);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::sync::Arc;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Pin {
        pin: u32,
    }

    #[test]
    fn json_round_trips_through_a_dyn_store_as_utf16() {
        let store: Arc<dyn SecretStore> = Arc::new(MemorySecretStore::new());
        assert_eq!(store.read_json::<Pin>("t").unwrap(), None);
        store
            .write_json("t", "user", "comment", &Pin { pin: 7 })
            .unwrap();
        assert_eq!(
            store.read_plain_utf16("t").unwrap().as_deref(),
            Some(r#"{"pin":7}"#)
        );
        assert_eq!(store.read_json("t").unwrap(), Some(Pin { pin: 7 }));
    }

    #[test]
    fn malformed_json_errors_never_quote_the_secret() {
        let store = MemorySecretStore::new();
        store
            .write_plain_utf16("t", "", "", r#"{"pin":"hunter2-secret"}"#)
            .unwrap();
        let error = store.read_json::<Pin>("t").unwrap_err().to_string();
        assert!(!error.contains("hunter2"), "{error}");

        store.write_utf16_bytes("odd", "", "", &[1]).unwrap();
        assert!(store.read_json::<Pin>("odd").is_err());
    }
}
