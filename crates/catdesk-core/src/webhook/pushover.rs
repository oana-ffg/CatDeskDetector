//! Text-only Pushover messages. Images never leave the computer.

use crate::http_client::{HttpRequest, HttpResponse, HttpTransport, Method};
use crate::secrets::{SecretError, SecretStore, SecretStoreExt};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;
use thiserror::Error;
use url::Url;
use url::form_urlencoded::Serializer;

const MESSAGES_URL: &str = "https://api.pushover.net/1/messages.json";
const VALIDATE_URL: &str = "https://api.pushover.net/1/users/validate.json";
const TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const CREDENTIAL_USERNAME: &str = "CatDeskDetector";
const CREDENTIAL_COMMENT: &str = "Pushover credentials for CatDeskDetector";

#[derive(Debug, Error)]
pub enum PushoverError {
    #[error("no Pushover credentials are stored under '{0}'")]
    NotConfigured(String),
    #[error("the Pushover {0} must be 30 letters and digits")]
    MalformedKey(&'static str),
    #[error("Pushover could not be reached: {0}")]
    Unreachable(String),
    #[error("Pushover rejected the credentials: {0}")]
    Rejected(String),
    #[error(transparent)]
    Store(#[from] SecretError),
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushoverCredentials {
    #[serde(rename = "userKey", alias = "user")]
    user_key: String,
    #[serde(rename = "applicationToken", alias = "token")]
    application_token: String,
}

impl fmt::Debug for PushoverCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PushoverCredentials(redacted)")
    }
}

impl PushoverCredentials {
    pub fn new(user_key: &str, application_token: &str) -> Result<Self, PushoverError> {
        let key = |text: &str, label| {
            let text = text.trim();
            let valid = text.len() == 30 && text.bytes().all(|b| b.is_ascii_alphanumeric());
            valid
                .then(|| text.to_owned())
                .ok_or(PushoverError::MalformedKey(label))
        };
        Ok(Self {
            user_key: key(user_key, "user key")?,
            application_token: key(application_token, "application token")?,
        })
    }

    pub fn user_key(&self) -> &str {
        &self.user_key
    }

    pub fn load(store: &dyn SecretStore, target: &str) -> Result<Self, PushoverError> {
        let stored: Self = store
            .read_json(target)?
            .ok_or_else(|| PushoverError::NotConfigured(target.to_owned()))?;
        Self::new(&stored.user_key, &stored.application_token)
    }

    pub fn save(&self, store: &dyn SecretStore, target: &str) -> Result<(), PushoverError> {
        store.write_json(target, CREDENTIAL_USERNAME, CREDENTIAL_COMMENT, self)?;
        Ok(())
    }
}

/// Asks Pushover whether the pair works. Call this before saving new credentials.
pub fn validate_pushover_credentials(
    transport: &dyn HttpTransport,
    user_key: &str,
    app_token: &str,
) -> Result<PushoverCredentials, PushoverError> {
    let credentials = PushoverCredentials::new(user_key, app_token)?;
    let response = transport
        .send(&form_request(VALIDATE_URL, &credentials, &[]))
        .map_err(|error| PushoverError::Unreachable(error.to_string()))?;
    if response.status >= 500 {
        return Err(PushoverError::Unreachable(format!(
            "HTTP {}",
            response.status
        )));
    }
    check_accepted(&response).map_err(PushoverError::Rejected)?;
    Ok(credentials)
}

pub(super) fn message_request(
    credentials: &PushoverCredentials,
    title: &str,
    message: &str,
    priority: i32,
) -> HttpRequest {
    form_request(
        MESSAGES_URL,
        credentials,
        &[
            ("title", title),
            ("message", message),
            ("priority", &priority.to_string()),
        ],
    )
}

/// Pushover reports some failures with HTTP 200 and `"status": 0`.
pub(super) fn check_accepted(response: &HttpResponse) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Reply {
        status: i64,
        #[serde(default)]
        errors: Vec<String>,
    }

    match serde_json::from_slice::<Reply>(&response.body) {
        Ok(reply) if response.status == 200 && reply.status == 1 => Ok(()),
        Ok(reply) if !reply.errors.is_empty() => Err(reply.errors.join("; ")),
        _ => Err(format!("HTTP {} with no reason given", response.status)),
    }
}

fn form_request(
    url: &str,
    credentials: &PushoverCredentials,
    fields: &[(&str, &str)],
) -> HttpRequest {
    let body = Serializer::new(String::new())
        .append_pair("token", &credentials.application_token)
        .append_pair("user", &credentials.user_key)
        .extend_pairs(fields)
        .finish();
    HttpRequest {
        method: Method::Post,
        url: Url::parse(url).expect("the Pushover address is valid"),
        headers: vec![(
            "Content-Type",
            "application/x-www-form-urlencoded".to_owned(),
        )],
        body: body.into_bytes(),
        timeout: TIMEOUT,
        max_response_bytes: MAX_RESPONSE_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::testing::{StubTransport, offline, reply};
    use crate::secrets::MemorySecretStore;

    const USER: &str = "uuuuuuuuuuuuuuuuuuuuuuuuuuuuu1";
    const TOKEN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaa2";
    const TARGET: &str = "CatDeskDetector.Pushover";

    #[test]
    fn credentials_keep_the_existing_format_and_read_the_aliases() {
        let store = MemorySecretStore::new();
        assert!(matches!(
            PushoverCredentials::load(&store, TARGET),
            Err(PushoverError::NotConfigured(_))
        ));
        let credentials = PushoverCredentials::new(&format!(" {USER}\n"), TOKEN).unwrap();
        credentials.save(&store, TARGET).unwrap();
        assert_eq!(
            store.read_plain_utf16(TARGET).unwrap().unwrap(),
            format!(r#"{{"userKey":"{USER}","applicationToken":"{TOKEN}"}}"#)
        );
        let aliased = format!(r#"{{"user":"{USER}","token":"{TOKEN}"}}"#);
        store
            .write_plain_utf16("aliased", "", "", &aliased)
            .unwrap();
        for target in [TARGET, "aliased"] {
            assert!(PushoverCredentials::load(&store, target).unwrap() == credentials);
        }
        assert!(!format!("{credentials:?}").contains(USER));
    }

    #[test]
    fn malformed_keys_are_refused_without_a_request() {
        let transport = StubTransport::new(|_| panic!("no request expected"));
        for (user, token, label) in [
            ("short", TOKEN, "user key"),
            (USER, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaa-", "application token"),
        ] {
            assert!(matches!(
                validate_pushover_credentials(&transport, user, token),
                Err(PushoverError::MalformedKey(l)) if l == label
            ));
        }
    }

    #[test]
    fn validation_tells_rejection_from_an_outage() {
        let validate = |status, body: &'static str| {
            let transport = StubTransport::new(move |_| Ok(reply(status, body)));
            let result = validate_pushover_credentials(&transport, USER, TOKEN);
            let request = transport.requests().remove(0);
            assert_eq!(request.url.as_str(), VALIDATE_URL);
            assert_eq!(
                request.body,
                format!("token={TOKEN}&user={USER}").as_bytes()
            );
            result
        };
        assert!(validate(200, r#"{"status":1,"devices":["phone"]}"#).is_ok());
        let rejected = validate(400, r#"{"status":0,"errors":["user key is invalid"]}"#);
        assert!(matches!(
            rejected,
            Err(PushoverError::Rejected(reason)) if reason == "user key is invalid"
        ));
        assert!(matches!(
            validate(200, r#"{"status":0}"#),
            Err(PushoverError::Rejected(_))
        ));
        assert!(matches!(
            validate(502, "<html>"),
            Err(PushoverError::Unreachable(_))
        ));
        let transport = StubTransport::new(|_| Err(offline()));
        assert!(matches!(
            validate_pushover_credentials(&transport, USER, TOKEN),
            Err(PushoverError::Unreachable(_))
        ));
    }

    #[test]
    fn messages_are_text_only_forms() {
        let credentials = PushoverCredentials::new(USER, TOKEN).unwrap();
        let request = message_request(&credentials, "Cat & desk", "50% sure", -1);
        assert_eq!(request.url.as_str(), MESSAGES_URL);
        assert_eq!(
            String::from_utf8(request.body).unwrap(),
            format!("token={TOKEN}&user={USER}&title=Cat+%26+desk&message=50%25+sure&priority=-1")
        );
    }
}
