//! Signed updates from GitHub releases.
//!
//! The feed itself is not trusted. An archive is only ever unpacked after its exact
//! length, its SHA-256 and the publisher's Ed25519 signature over its bytes match.
//!
//! The signature does not cover the version in the feed. Before replacing the running
//! program, the installer must check that the unpacked executable reports a newer
//! version than the current one, so that an old signed release cannot be passed off
//! as an update.

use crate::http_client::{HttpRequest, HttpTransport, Method};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use ed25519_dalek::{Signature, VerifyingKey};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use url::Url;
use zip::ZipArchive;

pub const DEFAULT_FEED_URL: &str =
    "https://github.com/oana-ffg/CatDeskDetector/releases/latest/download/windows-appcast.json";

/// The release signing key: the 32-byte Ed25519 **public** key as standard base64.
///
/// `None` until a release keypair exists. Updates are then refused with
/// [`UpdateError::SigningKeyNotConfigured`] before anything is downloaded. To enable
/// them, put the public key here and keep the private key out of the repository.
pub const DEFAULT_UPDATE_PUBLIC_KEY_B64: Option<&str> = None;

pub const MAX_ARCHIVE_BYTES: usize = 512 * 1024 * 1024;
const MAX_UNPACKED_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 1_000;

const ALLOWED_HOSTS: [&str; 3] = [
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];
const MAX_FEED_BYTES: usize = 64 * 1024;
const FEED_TIMEOUT: Duration = Duration::from_secs(30);
const ARCHIVE_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum UpdateError {
    #[error("Update signing key not yet configured for this dev build")]
    SigningKeyNotConfigured,
    #[error("the built-in update key is invalid")]
    MalformedPublicKey,
    #[error("the update feed is invalid ({0})")]
    MalformedFeed(&'static str),
    #[error("the update pointed to an address outside GitHub and was refused")]
    UntrustedUrl,
    #[error("the update server redirected too many times")]
    TooManyRedirects,
    #[error("no update has been published yet")]
    NotPublished,
    #[error("the update server replied with HTTP {0}")]
    Http(u16),
    #[error("the update server could not be reached: {0}")]
    Network(String),
    #[error("the update download has the wrong size ({actual} instead of {expected} bytes)")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("the update download is corrupted")]
    ChecksumMismatch,
    #[error("the update is not signed by the publisher and was refused")]
    InvalidSignature,
    #[error("the update archive was refused: {0}")]
    UnsafeArchive(String),
    #[error("the update could not be unpacked: {0}")]
    Io(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version(pub [u16; 3]);

impl Version {
    /// Exactly three plain numbers, such as `0.2.0`.
    pub fn parse(text: &str) -> Option<Self> {
        let parts: Vec<u16> = text
            .split('.')
            .map(|part| {
                let is_plain = part.bytes().all(|b| b.is_ascii_digit());
                is_plain.then(|| part.parse().ok()).flatten()
            })
            .collect::<Option<_>>()?;
        parts.try_into().ok().map(Self)
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [major, minor, patch] = self.0;
        write!(f, "{major}.{minor}.{patch}")
    }
}

/// Ordered by build number first, then by version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Release {
    pub build: u32,
    pub version: Version,
}

/// A structurally valid feed document. See the module documentation for trust.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Appcast {
    pub release: Release,
    pub minimum_windows_build: u32,
    pub url: Url,
    length: usize,
    sha256: [u8; 32],
    signature: Signature,
}

impl Appcast {
    pub fn parse(json: &[u8]) -> Result<Self, UpdateError> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            version: String,
            build: u32,
            minimum_windows_build: u32,
            url: String,
            length: usize,
            sha256: String,
            ed_signature: String,
        }

        let invalid = UpdateError::MalformedFeed;
        let wire: Wire = serde_json::from_slice(json).map_err(|_| invalid("not a valid feed"))?;
        let version = Version::parse(&wire.version).ok_or(invalid("version"))?;
        let url = Url::parse(&wire.url).map_err(|_| invalid("url"))?;
        require_trusted(&url)?;
        if !(1..=MAX_ARCHIVE_BYTES).contains(&wire.length) {
            return Err(invalid("length"));
        }
        let sha256 = Some(&wire.sha256)
            .filter(|text| !text.bytes().any(|b| b.is_ascii_uppercase()))
            .and_then(|text| hex::decode(text).ok()?.try_into().ok())
            .ok_or(invalid("sha256"))?;
        let signature = STANDARD
            .decode(&wire.ed_signature)
            .ok()
            .and_then(|bytes| Signature::from_slice(&bytes).ok())
            .ok_or(invalid("edSignature"))?;
        Ok(Self {
            release: Release {
                build: wire.build,
                version,
            },
            minimum_windows_build: wire.minimum_windows_build,
            url,
            length: wire.length,
            sha256,
            signature,
        })
    }
}

/// Checks the length, the checksum and the publisher's signature over the exact
/// bytes. This is the only way to obtain a [`VerifiedArchive`].
pub fn verify_archive_bytes(
    appcast: &Appcast,
    bytes: Vec<u8>,
    verifying_key: &VerifyingKey,
) -> Result<VerifiedArchive, UpdateError> {
    if bytes.len() != appcast.length {
        return Err(UpdateError::LengthMismatch {
            expected: appcast.length,
            actual: bytes.len(),
        });
    }
    if Sha256::digest(&bytes)[..] != appcast.sha256 {
        return Err(UpdateError::ChecksumMismatch);
    }
    verifying_key
        .verify_strict(&bytes, &appcast.signature)
        .map_err(|_| UpdateError::InvalidSignature)?;
    Ok(VerifiedArchive(bytes))
}

/// ZIP bytes that carry the publisher's signature.
pub struct VerifiedArchive(Vec<u8>);

impl fmt::Debug for VerifiedArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VerifiedArchive({} bytes)", self.0.len())
    }
}

impl VerifiedArchive {
    /// Unpacks into `destination`, which must not exist yet, and returns the paths of
    /// the files. On failure nothing is left behind.
    pub fn extract_to(&self, destination: &Path) -> Result<Vec<PathBuf>, UpdateError> {
        self.extract_with_limit(destination, MAX_UNPACKED_BYTES)
    }

    fn extract_with_limit(
        &self,
        destination: &Path,
        max_unpacked_bytes: u64,
    ) -> Result<Vec<PathBuf>, UpdateError> {
        let mut archive =
            ZipArchive::new(Cursor::new(self.0.as_slice())).map_err(|e| refuse(e.to_string()))?;
        // Check every entry before writing the first one.
        let files = safe_file_names(&mut archive)?;
        fs::create_dir(destination).map_err(unpack_error)?;
        let unpacked = unpack(&mut archive, &files, destination, max_unpacked_bytes);
        if unpacked.is_err() {
            // This call created the folder, so everything in it is its own.
            fs::remove_dir_all(destination).map_err(unpack_error)?;
        }
        unpacked
    }
}

type Archive<'a> = ZipArchive<Cursor<&'a [u8]>>;

/// The index and relative path of every file, or an error if any entry is unsafe.
fn safe_file_names(archive: &mut Archive<'_>) -> Result<Vec<(usize, PathBuf)>, UpdateError> {
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(refuse(format!("{} entries", archive.len())));
    }
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for index in 0..archive.len() {
        let entry = archive
            .by_index(index)
            .map_err(|error| refuse(error.to_string()))?;
        let name = entry.name().map_err(|error| refuse(error.to_string()))?;
        let unsafe_entry = || refuse(format!("unsafe entry {name:?}"));
        if entry.is_symlink() || entry.encrypted() {
            return Err(unsafe_entry());
        }
        let trimmed = if entry.is_dir() {
            name.strip_suffix('/').unwrap_or(&name)
        } else {
            &name
        };
        if !trimmed.split('/').all(is_safe_component) {
            return Err(unsafe_entry());
        }
        // Windows file names ignore case, so these would overwrite each other.
        if !seen.insert(trimmed.to_lowercase()) {
            return Err(refuse(format!("duplicate entry {name:?}")));
        }
        if entry.is_file() {
            files.push((index, trimmed.split('/').collect()));
        }
    }
    if files.is_empty() {
        return Err(refuse("it contains no files".to_owned()));
    }
    Ok(files)
}

/// Whether a path component means the same thing to every Windows API: no traversal,
/// drive, alternate data stream, device name or silently dropped trailing character.
fn is_safe_component(component: &str) -> bool {
    let stem = component.split('.').next().unwrap_or_default();
    let stem = stem.trim_end().to_ascii_uppercase();
    let is_device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|port| {
            stem.strip_prefix(port)
                .is_some_and(|number| number.chars().count() == 1)
        });
    !component.is_empty()
        && !is_device
        && !component.ends_with(['.', ' '])
        && !component
            .chars()
            .any(|c| c.is_control() || r#"\/:*?"<>|"#.contains(c))
}

fn unpack(
    archive: &mut Archive<'_>,
    files: &[(usize, PathBuf)],
    destination: &Path,
    max_unpacked_bytes: u64,
) -> Result<Vec<PathBuf>, UpdateError> {
    let mut remaining = max_unpacked_bytes;
    let mut paths = Vec::new();
    for (index, relative) in files {
        let path = destination.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(unpack_error)?;
        }
        let entry = archive
            .by_index(*index)
            .map_err(|error| refuse(error.to_string()))?;
        let mut file = File::create_new(&path).map_err(unpack_error)?;
        // Count the real output, since the sizes in the headers can lie.
        let written = io::copy(&mut entry.take(remaining + 1), &mut file).map_err(unpack_error)?;
        remaining = remaining
            .checked_sub(written)
            .ok_or_else(|| refuse("it is too large when unpacked".to_owned()))?;
        paths.push(path);
    }
    Ok(paths)
}

fn refuse(reason: String) -> UpdateError {
    UpdateError::UnsafeArchive(reason)
}

fn unpack_error(error: io::Error) -> UpdateError {
    UpdateError::Io(error.to_string())
}

#[derive(Debug, PartialEq, Eq)]
pub enum UpdateCheck {
    UpToDate,
    /// Newer, but this Windows version is too old for it.
    UnsupportedWindows(Appcast),
    Available(Appcast),
}

/// Finds and downloads updates. All methods block.
pub struct UpdateClient {
    transport: Arc<dyn HttpTransport>,
    publisher_key: Option<VerifyingKey>,
}

impl UpdateClient {
    /// Trusts [`DEFAULT_UPDATE_PUBLIC_KEY_B64`].
    pub fn new(transport: Arc<dyn HttpTransport>) -> Result<Self, UpdateError> {
        Self::with_public_key(transport, DEFAULT_UPDATE_PUBLIC_KEY_B64)
    }

    fn with_public_key(
        transport: Arc<dyn HttpTransport>,
        public_key_b64: Option<&str>,
    ) -> Result<Self, UpdateError> {
        Ok(Self {
            transport,
            publisher_key: public_key_b64.map(parse_public_key).transpose()?,
        })
    }

    pub fn check_for_update(
        &self,
        current: Release,
        windows_build: u32,
    ) -> Result<UpdateCheck, UpdateError> {
        self.require_key()?;
        let feed_url = Url::parse(DEFAULT_FEED_URL).expect("the feed address is valid");
        let appcast = Appcast::parse(&self.fetch(feed_url, FEED_TIMEOUT, MAX_FEED_BYTES)?)?;
        Ok(if appcast.release <= current {
            UpdateCheck::UpToDate
        } else if windows_build < appcast.minimum_windows_build {
            UpdateCheck::UnsupportedWindows(appcast)
        } else {
            UpdateCheck::Available(appcast)
        })
    }

    pub fn download(&self, appcast: &Appcast) -> Result<VerifiedArchive, UpdateError> {
        let key = self.require_key()?;
        let bytes = self.fetch(appcast.url.clone(), ARCHIVE_TIMEOUT, appcast.length)?;
        verify_archive_bytes(appcast, bytes, key)
    }

    fn require_key(&self) -> Result<&VerifyingKey, UpdateError> {
        self.publisher_key
            .as_ref()
            .ok_or(UpdateError::SigningKeyNotConfigured)
    }

    /// GitHub serves release files through redirects. Each hop is checked before it is
    /// contacted, so a redirect cannot leave the allowed hosts.
    fn fetch(
        &self,
        mut url: Url,
        timeout: Duration,
        max_response_bytes: usize,
    ) -> Result<Vec<u8>, UpdateError> {
        for _ in 0..=MAX_REDIRECTS {
            require_trusted(&url)?;
            let request = HttpRequest {
                method: Method::Get,
                url,
                headers: Vec::new(),
                body: Vec::new(),
                timeout,
                max_response_bytes,
            };
            let response = self
                .transport
                .send(&request)
                .map_err(|error| UpdateError::Network(error.to_string()))?;
            match response.status {
                200 => return Ok(response.body),
                301 | 302 | 303 | 307 | 308 => {
                    url = response
                        .header("location")
                        .and_then(|location| Url::parse(location).ok())
                        .ok_or(UpdateError::UntrustedUrl)?;
                }
                404 => return Err(UpdateError::NotPublished),
                status => return Err(UpdateError::Http(status)),
            }
        }
        Err(UpdateError::TooManyRedirects)
    }
}

fn parse_public_key(text: &str) -> Result<VerifyingKey, UpdateError> {
    STANDARD
        .decode(text)
        .ok()
        .and_then(|bytes| VerifyingKey::from_bytes(&bytes.try_into().ok()?).ok())
        .filter(|key| !key.is_weak())
        .ok_or(UpdateError::MalformedPublicKey)
}

/// Every address contacted for an update, redirects included, must pass this.
fn require_trusted(url: &Url) -> Result<(), UpdateError> {
    let is_trusted = url.scheme() == "https"
        && url.port().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && url
            .host_str()
            .is_some_and(|host| ALLOWED_HOSTS.contains(&host));
    is_trusted.then_some(()).ok_or(UpdateError::UntrustedUrl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::HttpResponse;
    use crate::http_client::testing::{StubTransport, reply};
    use ed25519_dalek::{Signer, SigningKey};
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::io::Write;
    use tempfile::TempDir;
    use zip::ZipWriter;
    use zip::write::SimpleFileOptions;

    const ARCHIVE_URL: &str =
        "https://github.com/oana-ffg/CatDeskDetector/releases/download/v0.3.0/windows.zip";
    const CDN_URL: &str = "https://release-assets.githubusercontent.com/file?sig=1";

    fn key(seed: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed; 32])
    }

    fn feed(archive: &[u8], key: &SigningKey) -> Value {
        json!({
            "version": "0.3.0",
            "build": 5,
            "minimumWindowsBuild": 19_041,
            "url": ARCHIVE_URL,
            "length": archive.len(),
            "sha256": hex::encode(Sha256::digest(archive)),
            "edSignature": STANDARD.encode(key.sign(archive).to_bytes()),
        })
    }

    fn parse(feed: &Value) -> Result<Appcast, UpdateError> {
        Appcast::parse(feed.to_string().as_bytes())
    }

    fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, contents) in entries {
            writer
                .start_file(*name, SimpleFileOptions::default())
                .unwrap();
            writer.write_all(contents).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn release(build: u32, version: &str) -> Release {
        Release {
            build,
            version: Version::parse(version).unwrap(),
        }
    }

    #[test]
    fn accepts_only_the_exact_bytes_signed_by_the_publisher() {
        let archive = b"archive bytes".to_vec();
        let appcast = parse(&feed(&archive, &key(1))).unwrap();
        let verify = |bytes: &[u8], seed| {
            verify_archive_bytes(&appcast, bytes.to_vec(), &key(seed).verifying_key()).err()
        };
        assert_eq!(verify(&archive, 1), None);
        assert_eq!(
            verify(b"Archive bytes", 1),
            Some(UpdateError::ChecksumMismatch)
        );
        assert_eq!(
            verify(&archive[1..], 1),
            Some(UpdateError::LengthMismatch {
                expected: 13,
                actual: 12
            })
        );
        assert_eq!(verify(&archive, 2), Some(UpdateError::InvalidSignature));

        // A feed that is consistent with a tampered archive does not help.
        let mut forged = feed(b"tampered data", &key(1));
        forged["edSignature"] = feed(&archive, &key(1))["edSignature"].clone();
        assert_eq!(
            verify_archive_bytes(
                &parse(&forged).unwrap(),
                b"tampered data".to_vec(),
                &key(1).verifying_key()
            )
            .err(),
            Some(UpdateError::InvalidSignature)
        );
    }

    #[test]
    fn rejects_untrusted_addresses() {
        let parse_with_url = |url: &str| {
            let mut feed = feed(b"x", &key(1));
            feed["url"] = json!(url);
            parse(&feed).err()
        };
        for url in [
            "http://github.com/a.zip",
            "https://github.com:8443/a.zip",
            "https://user@github.com/a.zip",
            "https://:pw@github.com/a.zip",
            "https://github.com.evil.example/a.zip",
            "https://gist.github.com/a.zip",
            "https://evil.example/github.com/a.zip",
            "https://evil.example\\@github.com/a.zip",
            "file:///C:/a.zip",
        ] {
            assert_eq!(
                parse_with_url(url),
                Some(UpdateError::UntrustedUrl),
                "{url}"
            );
        }
        assert_eq!(
            parse_with_url("a.zip"),
            Some(UpdateError::MalformedFeed("url"))
        );
        for host in ALLOWED_HOSTS {
            assert_eq!(parse_with_url(&format!("https://{host}/a.zip")), None);
        }
    }

    #[test]
    fn rejects_malformed_fields() {
        for (field, value) in [
            ("version", json!("0.3")),
            ("version", json!("0.3.0-beta")),
            ("version", json!("0.+3.0")),
            ("length", json!(0)),
            ("length", json!(MAX_ARCHIVE_BYTES + 1)),
            ("sha256", json!("abcd")),
            ("sha256", json!("AB".repeat(32))),
            ("edSignature", json!("not base64")),
            ("edSignature", json!("AAAA")),
        ] {
            let mut feed = feed(b"x", &key(1));
            feed[field] = value.clone();
            assert_eq!(
                parse(&feed).err(),
                Some(UpdateError::MalformedFeed(field)),
                "{field}={value}"
            );
        }
        assert!(Appcast::parse(b"<html>").is_err());
    }

    #[test]
    fn orders_releases_by_build_then_version() {
        assert!(release(5, "0.3.0") > release(4, "0.9.0"));
        assert!(release(4, "0.10.0") > release(4, "0.9.0"));
        assert_eq!(Version::parse("1.2.3").unwrap().to_string(), "1.2.3");
    }

    #[test]
    fn a_build_without_a_key_refuses_before_any_request() {
        let transport = Arc::new(StubTransport::new(|_| panic!("no request expected")));
        let client = UpdateClient::with_public_key(transport, None).unwrap();
        let error = client
            .check_for_update(release(1, "0.2.0"), 26_100)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Update signing key not yet configured for this dev build"
        );
        let appcast = parse(&feed(b"x", &key(1))).unwrap();
        assert_eq!(
            client.download(&appcast).err(),
            Some(UpdateError::SigningKeyNotConfigured)
        );
    }

    #[test]
    fn the_built_in_key_is_absent_or_valid() {
        let transport = Arc::new(StubTransport::new(|_| panic!("no request expected")));
        assert!(UpdateClient::new(transport.clone()).is_ok());
        // The all-zero key has a small order and would accept forged signatures.
        for bad in ["", "c2hvcnQ=", &STANDARD.encode([0; 32])] {
            assert_eq!(
                UpdateClient::with_public_key(transport.clone(), Some(bad)).err(),
                Some(UpdateError::MalformedPublicKey)
            );
        }
    }

    /// A client for key 1 whose transport knows only `pages`.
    fn client(pages: Vec<(&str, HttpResponse)>) -> UpdateClient {
        let pages: HashMap<String, HttpResponse> = pages
            .into_iter()
            .map(|(url, response)| (url.to_owned(), response))
            .collect();
        let transport = StubTransport::new(move |request| {
            let page = pages.get(request.url.as_str());
            Ok(page
                .unwrap_or_else(|| panic!("contacted {}", request.url))
                .clone())
        });
        let public_key = STANDARD.encode(key(1).verifying_key().to_bytes());
        UpdateClient::with_public_key(Arc::new(transport), Some(&public_key)).unwrap()
    }

    fn ok(body: Vec<u8>) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: Vec::new(),
            body,
        }
    }

    fn redirect(location: &str) -> HttpResponse {
        HttpResponse {
            status: 302,
            headers: vec![("location".to_owned(), location.to_owned())],
            body: Vec::new(),
        }
    }

    #[test]
    fn finds_downloads_and_unpacks_an_update_through_redirects() {
        let archive = zip(&[("CatDeskDetector.exe", b"MZ new"), ("lib/onnx.dll", b"MZ")]);
        let feed = feed(&archive, &key(1)).to_string().into_bytes();
        let client = client(vec![
            (DEFAULT_FEED_URL, redirect(CDN_URL)),
            (CDN_URL, ok(feed)),
            (
                ARCHIVE_URL,
                redirect("https://objects.githubusercontent.com/zip"),
            ),
            ("https://objects.githubusercontent.com/zip", ok(archive)),
        ]);
        let Ok(UpdateCheck::Available(appcast)) =
            client.check_for_update(release(4, "0.2.0"), 26_100)
        else {
            panic!("expected an update");
        };
        let dir = TempDir::new().unwrap();
        let target = dir.path().join("update");
        let archive = client.download(&appcast).unwrap();
        let files = archive.extract_to(&target).unwrap();
        assert_eq!(
            files,
            [
                target.join("CatDeskDetector.exe"),
                target.join("lib").join("onnx.dll")
            ]
        );
        assert_eq!(fs::read(&files[0]).unwrap(), b"MZ new");
        // It never writes into a folder that is already there.
        assert!(matches!(
            archive.extract_to(&target),
            Err(UpdateError::Io(_))
        ));
        assert!(files[0].exists());
    }

    #[test]
    fn compares_release_and_windows_version() {
        let feed = feed(b"x", &key(1)).to_string().into_bytes();
        let client = client(vec![(DEFAULT_FEED_URL, ok(feed))]);
        for current in [release(5, "0.3.0"), release(6, "0.1.0")] {
            assert_eq!(
                client.check_for_update(current, 26_100),
                Ok(UpdateCheck::UpToDate)
            );
        }
        assert!(matches!(
            client.check_for_update(release(4, "0.2.0"), 19_040),
            Ok(UpdateCheck::UnsupportedWindows(_))
        ));
    }

    #[test]
    fn refuses_bad_redirects_loops_and_http_errors() {
        let check = |response| {
            client(vec![(DEFAULT_FEED_URL, response)])
                .check_for_update(release(4, "0.2.0"), 26_100)
                .unwrap_err()
        };
        for location in ["http://github.com/a", "https://evil.example/", "/a", ""] {
            assert_eq!(check(redirect(location)), UpdateError::UntrustedUrl);
        }
        assert_eq!(
            check(redirect(DEFAULT_FEED_URL)),
            UpdateError::TooManyRedirects
        );
        assert_eq!(check(reply(404, "")), UpdateError::NotPublished);
        assert_eq!(check(reply(500, "")), UpdateError::Http(500));
    }

    /// Extracts and checks that a failure leaves nothing behind.
    fn extract(archive: Vec<u8>, limit: u64) -> Result<Vec<PathBuf>, UpdateError> {
        let dir = TempDir::new().unwrap();
        let result = VerifiedArchive(archive).extract_with_limit(&dir.path().join("update"), limit);
        if result.is_err() {
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
        result
    }

    #[test]
    fn refuses_unsafe_entry_names() {
        for name in [
            "../evil.exe",
            "a/../../evil.exe",
            "a/./b",
            "/evil.exe",
            "\\evil.exe",
            "..\\evil.exe",
            "C:\\evil.exe",
            "C:evil.exe",
            "\\\\server\\share\\evil.exe",
            "a//b",
            "app.exe:stream",
            "app.exe.",
            "app.exe ",
            "NUL",
            "aux.txt",
            "dir/com1.log",
            "what?.exe",
            "bell\u{7}.exe",
        ] {
            let result = extract(zip(&[("app.exe", b"MZ"), (name, b"MZ")]), 1_000);
            assert!(
                matches!(result, Err(UpdateError::UnsafeArchive(_))),
                "{name:?}: {result:?}"
            );
        }
        for name in ["console.exe", "com10.dll", "a b/ü.txt", ".config", "a..b"] {
            assert!(extract(zip(&[(name, b"x")]), 1_000).is_ok(), "{name:?}");
        }
    }

    #[test]
    fn refuses_symlinks_duplicates_and_non_archives() {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        writer
            .add_symlink("link", "C:/Windows", SimpleFileOptions::default())
            .unwrap();
        let symlink = writer.finish().unwrap().into_inner();
        for archive in [
            symlink,
            zip(&[("App.exe", b"1"), ("app.EXE", b"2")]),
            zip(&[]),
            b"junk".to_vec(),
        ] {
            assert!(matches!(
                extract(archive, 1_000),
                Err(UpdateError::UnsafeArchive(_))
            ));
        }
    }

    #[test]
    fn limits_the_total_unpacked_size() {
        let archive = zip(&[("a", &[0; 600]), ("b", &[0; 400])]);
        assert!(extract(archive.clone(), 1_000).is_ok());
        assert_eq!(
            extract(archive, 999).err(),
            Some(refuse("it is too large when unpacked".to_owned()))
        );
    }
}
