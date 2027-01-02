//! Web UI password login with signed session tokens.
//!
//! The credential format is shared with earlier releases, so an existing password
//! keeps working. The plaintext password is never stored.

use crate::secrets::{SecretError, SecretStore, SecretStoreExt};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use chrono::Utc;
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use thiserror::Error;

pub const SESSION_TTL_SECONDS: u64 = 30 * 86_400;
pub const MIN_PASSWORD_CHARS: usize = 8;
pub const MAX_PASSWORD_CHARS: usize = 256;

const MAX_ATTEMPTS: usize = 10;
const WINDOW: Duration = Duration::from_secs(300);

const CREDENTIAL_VERSION: u32 = 1;
const CREDENTIAL_USERNAME: &str = "CatDeskDetector WebAuth";
const CREDENTIAL_COMMENT: &str = "Salted scrypt web login hash & session key for CatDeskDetector";
const SALT_BYTES: usize = 16;
const HASH_BYTES: usize = 32;
const SIGNING_KEY_BYTES: usize = 32;
const NONCE_BYTES: usize = 16;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("no password has been set up yet")]
    NotConfigured,
    #[error("a password is already configured")]
    AlreadyConfigured,
    #[error("the password must be {MIN_PASSWORD_CHARS} to {MAX_PASSWORD_CHARS} characters long")]
    PasswordLength,
    #[error("the password is incorrect")]
    InvalidPassword,
    #[error("too many failed attempts; try again in {retry_after_seconds} seconds")]
    RateLimited { retry_after_seconds: u64 },
    #[error("the password was changed by someone else at the same time; try again")]
    ChangedConcurrently,
    #[error("the stored web login credential is damaged ({0}); reset the password to repair it")]
    CorruptCredential(&'static str),
    #[error("the system random number generator failed: {0}")]
    Random(getrandom::Error),
    #[error(transparent)]
    Store(#[from] SecretError),
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredCredential {
    version: u32,
    salt: String,
    hash: String,
    signing_key: String,
}

/// Deliberately not `Debug`: it holds the session signing key.
#[derive(Clone)]
struct AuthRecord {
    salt: Vec<u8>,
    hash: Vec<u8>,
    signing_key: Vec<u8>,
}

impl AuthRecord {
    fn create(password: &str) -> Result<Self, AuthError> {
        let salt = random_bytes::<SALT_BYTES>()?.to_vec();
        Ok(Self {
            hash: hash_password(password, &salt).to_vec(),
            salt,
            signing_key: random_bytes::<SIGNING_KEY_BYTES>()?.to_vec(),
        })
    }

    fn decode(stored: &StoredCredential) -> Result<Self, AuthError> {
        let corrupt = AuthError::CorruptCredential;
        if stored.version != CREDENTIAL_VERSION {
            return Err(corrupt("unknown version"));
        }
        let decode = |text: &str| STANDARD.decode(text).ok();
        Ok(Self {
            salt: decode(&stored.salt)
                .filter(|salt| !salt.is_empty())
                .ok_or(corrupt("salt"))?,
            hash: decode(&stored.hash)
                .filter(|hash| hash.len() == HASH_BYTES)
                .ok_or(corrupt("hash"))?,
            // A short key would make session tokens forgeable.
            signing_key: decode(&stored.signing_key)
                .filter(|key| key.len() >= SIGNING_KEY_BYTES)
                .ok_or(corrupt("signingKey"))?,
        })
    }

    fn encode(&self) -> StoredCredential {
        StoredCredential {
            version: CREDENTIAL_VERSION,
            salt: STANDARD.encode(&self.salt),
            hash: STANDARD.encode(&self.hash),
            signing_key: STANDARD.encode(&self.signing_key),
        }
    }

    fn mac(&self, message: &[u8]) -> Hmac<Sha256> {
        Hmac::<Sha256>::new_from_slice(&self.signing_key)
            .expect("HMAC accepts keys of any length")
            .chain_update(message)
    }

    fn password_matches(&self, password: &str) -> bool {
        // Comparing MACs of both hashes borrows the constant-time check from `hmac`.
        let expected = self.mac(&self.hash).finalize().into_bytes();
        self.mac(&hash_password(password, &self.salt))
            .verify_slice(&expected)
            .is_ok()
    }

    fn issue_token(&self) -> Result<String, AuthError> {
        let expires = unix_now() + SESSION_TTL_SECONDS;
        Ok(self.sign_token(expires, &hex::encode(random_bytes::<NONCE_BYTES>()?)))
    }

    fn sign_token(&self, expires: u64, nonce: &str) -> String {
        let payload = format!("{expires}.{nonce}");
        let signature = self.mac(payload.as_bytes()).finalize().into_bytes();
        format!("{payload}.{}", hex::encode(signature))
    }

    fn token_is_valid(&self, token: &str, now: u64) -> bool {
        let Some((payload, signature)) = token.rsplit_once('.') else {
            return false;
        };
        let Some((expires, nonce)) = payload.split_once('.') else {
            return false;
        };
        if nonce.is_empty() {
            return false;
        }
        let Ok(signature) = hex::decode(signature) else {
            return false;
        };
        // The payload is covered by the signature, so beyond checking for a
        // non-empty nonce it only needs expiry verification.
        self.mac(payload.as_bytes())
            .verify_slice(&signature)
            .is_ok()
            && expires.parse::<u64>().is_ok_and(|expires| now < expires)
    }
}

/// Password setup, login and session verification for the web UI.
///
/// Hashing a password takes tens of milliseconds, so call the methods that accept
/// one from a blocking context.
pub struct WebAuthManager {
    store: Arc<dyn SecretStore>,
    credential_target: String,
    /// The stored credential, once one was found. Also serializes all changes to it.
    cached: Mutex<Option<Arc<AuthRecord>>>,
    attempts: Mutex<AttemptLimiter>,
}

impl WebAuthManager {
    pub fn new(store: Arc<dyn SecretStore>, credential_target: impl Into<String>) -> Self {
        Self {
            store,
            credential_target: credential_target.into(),
            cached: Mutex::default(),
            attempts: Mutex::default(),
        }
    }

    /// An unreadable credential is an error, never "not configured", because that
    /// would let anyone on the network set a new password.
    pub fn is_configured(&self) -> Result<bool, AuthError> {
        Ok(self.load(&mut lock(&self.cached))?.is_some())
    }

    /// Sets the first password and returns a session token.
    pub fn setup_password(&self, password: &str) -> Result<String, AuthError> {
        validate_length(password)?;
        // Held while hashing, so only one of several concurrent setups can win.
        let mut cached = lock(&self.cached);
        if self.load(&mut cached)?.is_some() {
            return Err(AuthError::AlreadyConfigured);
        }
        self.replace(&mut cached, AuthRecord::create(password)?)?
            .issue_token()
    }

    /// Returns a session token. `client_ip` is the rate limiting key.
    pub fn login(&self, password: &str, client_ip: &str) -> Result<String, AuthError> {
        self.authenticate(password, client_ip)?.issue_token()
    }

    /// Never fails on malformed input; anything but a valid token is `false`.
    pub fn verify_token(&self, token: &str) -> bool {
        let record = self.load(&mut lock(&self.cached));
        match record {
            Ok(Some(record)) => record.token_is_valid(token, unix_now()),
            Ok(None) => false,
            Err(error) => {
                tracing::error!(%error, "cannot verify web sessions");
                false
            }
        }
    }

    /// Changes the password, ends all sessions and returns a new session token.
    pub fn change_password(
        &self,
        current: &str,
        new_password: &str,
        client_ip: &str,
    ) -> Result<String, AuthError> {
        validate_length(new_password)?;
        let verified = self.authenticate(current, client_ip)?;
        let updated = AuthRecord::create(new_password)?;
        let mut cached = lock(&self.cached);
        // The old password was checked without the lock. Do not undo a reset or
        // another change that happened since.
        if !cached
            .as_ref()
            .is_some_and(|record| Arc::ptr_eq(record, &verified))
        {
            return Err(AuthError::ChangedConcurrently);
        }
        self.replace(&mut cached, updated)?.issue_token()
    }

    /// Sets a password without knowing the old one and ends all sessions. Only for
    /// callers that already control this Windows account, never for the web UI.
    pub fn set_password_admin(&self, new_password: &str) -> Result<(), AuthError> {
        validate_length(new_password)?;
        let record = AuthRecord::create(new_password)?;
        self.replace(&mut lock(&self.cached), record)?;
        Ok(())
    }

    /// Deletes the password, which ends all sessions and reopens the setup page.
    pub fn reset_password(&self) -> Result<(), AuthError> {
        let mut cached = lock(&self.cached);
        self.store.delete(&self.credential_target)?;
        *cached = None;
        Ok(())
    }

    /// Ends all sessions but keeps the password.
    pub fn revoke_all_sessions(&self) -> Result<(), AuthError> {
        let mut cached = lock(&self.cached);
        let record = self.load(&mut cached)?.ok_or(AuthError::NotConfigured)?;
        let rotated = AuthRecord {
            signing_key: random_bytes::<SIGNING_KEY_BYTES>()?.to_vec(),
            ..(*record).clone()
        };
        self.replace(&mut cached, rotated)?;
        Ok(())
    }

    fn authenticate(&self, password: &str, client_ip: &str) -> Result<Arc<AuthRecord>, AuthError> {
        let record = self
            .load(&mut lock(&self.cached))?
            .ok_or(AuthError::NotConfigured)?;
        // Counted before the slow hash, so parallel guesses cannot slip past.
        lock(&self.attempts).reserve(client_ip, Instant::now())?;
        if !record.password_matches(password) {
            return Err(AuthError::InvalidPassword);
        }
        lock(&self.attempts).clear(client_ip);
        Ok(record)
    }

    fn load(
        &self,
        cached: &mut Option<Arc<AuthRecord>>,
    ) -> Result<Option<Arc<AuthRecord>>, AuthError> {
        if cached.is_none() {
            *cached = self
                .store
                .read_json::<StoredCredential>(&self.credential_target)?
                .map(|stored| AuthRecord::decode(&stored).map(Arc::new))
                .transpose()?;
        }
        Ok(cached.clone())
    }

    fn replace(
        &self,
        cached: &mut Option<Arc<AuthRecord>>,
        record: AuthRecord,
    ) -> Result<Arc<AuthRecord>, AuthError> {
        self.store.write_json(
            &self.credential_target,
            CREDENTIAL_USERNAME,
            CREDENTIAL_COMMENT,
            &record.encode(),
        )?;
        let record = Arc::new(record);
        *cached = Some(Arc::clone(&record));
        Ok(record)
    }
}

/// Counts recent attempts per client, successful ones excepted.
#[derive(Default)]
struct AttemptLimiter(HashMap<String, VecDeque<Instant>>);

impl AttemptLimiter {
    fn reserve(&mut self, client: &str, now: Instant) -> Result<(), AuthError> {
        self.0.retain(|_, attempts| {
            attempts.retain(|at| now.saturating_duration_since(*at) < WINDOW);
            !attempts.is_empty()
        });
        let attempts = self.0.entry(client.to_owned()).or_default();
        if attempts.len() >= MAX_ATTEMPTS {
            let oldest_age = now.saturating_duration_since(attempts[0]);
            return Err(AuthError::RateLimited {
                retry_after_seconds: (WINDOW - oldest_age).as_secs() + 1,
            });
        }
        attempts.push_back(now);
        Ok(())
    }

    fn clear(&mut self, client: &str) {
        self.0.remove(client);
    }
}

fn hash_password(password: &str, salt: &[u8]) -> [u8; HASH_BYTES] {
    let params = scrypt::Params::new(14, 8, 1).expect("the scrypt parameters are valid");
    let mut hash = [0; HASH_BYTES];
    scrypt::scrypt(password.as_bytes(), salt, &params, &mut hash)
        .expect("the scrypt output length is valid");
    hash
}

fn validate_length(password: &str) -> Result<(), AuthError> {
    let length = password.chars().count();
    (MIN_PASSWORD_CHARS..=MAX_PASSWORD_CHARS)
        .contains(&length)
        .then_some(())
        .ok_or(AuthError::PasswordLength)
}

fn random_bytes<const N: usize>() -> Result<[u8; N], AuthError> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(AuthError::Random)?;
    Ok(bytes)
}

fn unix_now() -> u64 {
    u64::try_from(Utc::now().timestamp()).unwrap_or(0)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::MemorySecretStore;
    use std::sync::Barrier;
    use std::thread;

    const TARGET: &str = "CatDeskDetector.WebAuth";
    const PASSWORD: &str = "correct horse battery";
    const CLIENT: &str = "client";

    fn manager() -> (WebAuthManager, Arc<MemorySecretStore>) {
        let store = Arc::new(MemorySecretStore::new());
        (WebAuthManager::new(store.clone(), TARGET), store)
    }

    /// Written with Python's `hashlib.scrypt`, as earlier releases did, with the
    /// salt `00 01 .. 0f` and the signing key `00 01 .. 1f`.
    fn python_credential(hash: &str) -> String {
        format!(
            r#"{{"version":1,"salt":"AAECAwQFBgcICQoLDA0ODw==","hash":"{hash}","signingKey":"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8="}}"#
        )
    }

    fn write(store: &MemorySecretStore, credential: &str) {
        store
            .write_plain_utf16(TARGET, "user", "comment", credential)
            .unwrap();
    }

    #[test]
    fn accepts_credentials_written_by_the_python_release() {
        for (password, hash) in [
            (PASSWORD, "6W7GuoxjojaYIg83x/wEKSXUMMf+reyc6wSvA8q7ny8="),
            (
                "pässwörd-🐈-long",
                "jWC3A0vfJ9hb6CKN2oS92ji6W9K+ES2s9GpVtKntVqY=",
            ),
        ] {
            let (auth, store) = manager();
            write(&store, &python_credential(hash));
            assert!(auth.is_configured().unwrap());
            assert!(auth.verify_token(&auth.login(password, CLIENT).unwrap()));
            assert!(matches!(
                auth.login("wrong password", CLIENT),
                Err(AuthError::InvalidPassword)
            ));
            // HMAC-SHA256 computed with Python over "4102444800.0011..aabb".
            assert!(auth.verify_token(
                "4102444800.00112233445566778899aabb.1b69ec20abfbac6bf20edf49740dfbbae106f5999ca558e01907bf174d4ccfc6"
            ));
        }
    }

    #[test]
    fn stores_the_documented_json_and_no_password() {
        let (auth, store) = manager();
        assert!(!auth.is_configured().unwrap());
        auth.setup_password(PASSWORD).unwrap();
        let json = store.read_plain_utf16(TARGET).unwrap().unwrap();
        assert!(!json.contains(PASSWORD));
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        let mut keys: Vec<_> = value.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["hash", "salt", "signingKey", "version"]);
        assert_eq!(value["version"], 1);
        for (field, length) in [("salt", 16), ("hash", 32), ("signingKey", 32)] {
            let bytes = STANDARD.decode(value[field].as_str().unwrap()).unwrap();
            assert_eq!(bytes.len(), length, "{field}");
        }
    }

    #[test]
    fn setup_works_once_and_enforces_the_length_in_characters() {
        let (auth, _) = manager();
        for invalid in ["1234567".to_owned(), "x".repeat(257)] {
            assert!(matches!(
                auth.setup_password(&invalid),
                Err(AuthError::PasswordLength)
            ));
        }
        assert!(auth.verify_token(&auth.setup_password("🐈🐈🐈🐈🐈🐈🐈🐈").unwrap()));
        assert!(matches!(
            auth.setup_password(PASSWORD),
            Err(AuthError::AlreadyConfigured)
        ));
    }

    #[test]
    fn concurrent_setups_have_exactly_one_winner() {
        let (auth, _) = manager();
        let barrier = Barrier::new(4);
        let winners = thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|n| {
                    let (auth, barrier) = (&auth, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        auth.setup_password(&format!("password {n}")).is_ok()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .filter(|won| *won)
                .count()
        });
        assert_eq!(winners, 1);
    }

    #[test]
    fn rejects_malformed_forged_and_expired_tokens() {
        let (auth, _) = manager();
        assert!(!auth.verify_token("1.2.3"));
        let token = auth.setup_password(PASSWORD).unwrap();
        assert!(auth.verify_token(&token));

        let (payload, signature) = token.rsplit_once('.').unwrap();
        let (expires, nonce) = payload.split_once('.').unwrap();
        assert_eq!((nonce.len(), signature.len()), (32, 64));
        let lifetime = expires.parse::<u64>().unwrap() - unix_now();
        assert!((SESSION_TTL_SECONDS - 5..=SESSION_TTL_SECONDS).contains(&lifetime));

        for bad in [
            String::new(),
            ".".to_owned(),
            "..".to_owned(),
            "...".to_owned(),
            "é.ü.ñ🐈".to_owned(),
            "\0\u{ff}".to_owned(),
            payload.to_owned(),
            format!("{payload}."),
            format!("{payload}.{}", &signature[..62]),
            format!("{payload}.{}é", &signature[..62]),
            format!("{payload}.{}", "0".repeat(64)),
            format!("9{payload}.{signature}"),
            format!("{token}.x"),
            format!("v1.{token}"),
            format!("{token} "),
        ] {
            assert!(!auth.verify_token(&bad), "{bad:?}");
        }

        let record = lock(&auth.cached).clone().unwrap();
        let token = record.sign_token(1_000, "aa");
        assert!(record.token_is_valid(&token, 999));
        assert!(!record.token_is_valid(&token, 1_000));
        assert!(!record.token_is_valid(&record.sign_token(1_000, ""), 999));
    }

    #[test]
    fn changing_the_password_ends_other_sessions() {
        let (auth, store) = manager();
        let old_session = auth.setup_password(PASSWORD).unwrap();
        assert!(matches!(
            auth.change_password("wrong password", "new password", CLIENT),
            Err(AuthError::InvalidPassword)
        ));
        assert!(matches!(
            auth.change_password(PASSWORD, "short", CLIENT),
            Err(AuthError::PasswordLength)
        ));
        assert!(auth.verify_token(&old_session));

        let new_session = auth
            .change_password(PASSWORD, "new password", CLIENT)
            .unwrap();
        assert!(!auth.verify_token(&old_session));
        assert!(auth.verify_token(&new_session));
        assert!(auth.login(PASSWORD, CLIENT).is_err());

        // A restarted app sees the same state.
        let restarted = WebAuthManager::new(store, TARGET);
        assert!(restarted.verify_token(&new_session));
        assert!(restarted.login("new password", CLIENT).is_ok());
    }

    #[test]
    fn admin_operations_end_sessions() {
        let (auth, _) = manager();
        assert!(matches!(
            auth.revoke_all_sessions(),
            Err(AuthError::NotConfigured)
        ));
        let session = auth.setup_password(PASSWORD).unwrap();
        auth.revoke_all_sessions().unwrap();
        assert!(!auth.verify_token(&session));

        let session = auth.login(PASSWORD, CLIENT).unwrap();
        auth.set_password_admin("admin password").unwrap();
        assert!(!auth.verify_token(&session));

        let session = auth.login("admin password", CLIENT).unwrap();
        auth.reset_password().unwrap();
        assert!(!auth.verify_token(&session));
        assert!(!auth.is_configured().unwrap());
        assert!(matches!(
            auth.login(PASSWORD, CLIENT),
            Err(AuthError::NotConfigured)
        ));
        auth.setup_password(PASSWORD).unwrap();
        assert!(!auth.verify_token(&session));
    }

    #[test]
    fn a_damaged_credential_never_reopens_setup_but_can_be_replaced() {
        let short_key = python_credential("6W7GuoxjojaYIg83x/wEKSXUMMf+reyc6wSvA8q7ny8=")
            .replace("AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=", "AAEC");
        for damaged in [
            "not json",
            "{}",
            &python_credential("AAAA"),
            &python_credential("%%"),
            &short_key,
        ] {
            let (auth, store) = manager();
            write(&store, damaged);
            assert!(auth.is_configured().is_err(), "{damaged}");
            assert!(auth.setup_password(PASSWORD).is_err());
            assert!(auth.login(PASSWORD, CLIENT).is_err());
            assert!(!auth.verify_token("1.2.3"));
        }

        let (auth, store) = manager();
        write(&store, "not json");
        auth.set_password_admin(PASSWORD).unwrap();
        assert!(auth.login(PASSWORD, CLIENT).is_ok());
    }

    #[test]
    fn parallel_guesses_cannot_exceed_the_limit() {
        let (auth, _) = manager();
        auth.setup_password(PASSWORD).unwrap();
        let threads = 16;
        let barrier = Barrier::new(threads);
        let (hashed, limited) = thread::scope(|scope| {
            let guesses: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        auth.login("wrong password", CLIENT)
                    })
                })
                .collect();
            let results: Vec<_> = guesses.into_iter().map(|g| g.join().unwrap()).collect();
            let count = |matches: fn(&AuthError) -> bool| {
                results
                    .iter()
                    .filter(|result| result.as_ref().is_err_and(matches))
                    .count()
            };
            (
                count(|e| matches!(e, AuthError::InvalidPassword)),
                count(|e| matches!(e, AuthError::RateLimited { .. })),
            )
        });
        assert_eq!((hashed, limited), (MAX_ATTEMPTS, threads - MAX_ATTEMPTS));
        // Even the right password has to wait, but other clients do not.
        assert!(matches!(
            auth.login(PASSWORD, CLIENT),
            Err(AuthError::RateLimited { .. })
        ));
        assert!(auth.login(PASSWORD, "other").is_ok());
    }

    #[test]
    fn success_refunds_attempts() {
        let (auth, _) = manager();
        auth.setup_password(PASSWORD).unwrap();
        let guess_wrong = |times: usize| {
            for _ in 0..times {
                assert!(matches!(
                    auth.login("wrong password", CLIENT),
                    Err(AuthError::InvalidPassword)
                ));
            }
        };
        guess_wrong(MAX_ATTEMPTS - 1);
        assert!(auth.login(PASSWORD, CLIENT).is_ok());
        assert!(lock(&auth.attempts).0.is_empty());
        // Would exceed the limit if the earlier attempts still counted.
        guess_wrong(2);
    }

    #[test]
    fn attempts_expire_one_window_after_they_were_made() {
        let mut limiter = AttemptLimiter::default();
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        for second in 0..10 {
            limiter.reserve(CLIENT, at(second)).unwrap();
        }
        assert!(matches!(
            limiter.reserve(CLIENT, at(100)),
            Err(AuthError::RateLimited {
                retry_after_seconds: 201
            })
        ));
        assert!(limiter.reserve(CLIENT, at(299)).is_err());
        assert!(limiter.reserve(CLIENT, at(300)).is_ok());
        assert!(limiter.reserve(CLIENT, at(300)).is_err());
        // Idle clients are forgotten.
        limiter.reserve("other", at(1_000)).unwrap();
        assert_eq!(limiter.0.len(), 1);
    }
}
