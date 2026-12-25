//! Windows Credential Manager implementation of `catdesk_core::secrets::SecretStore`.

use catdesk_core::secrets::{SecretError, SecretStore};
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use windows::Win32::Foundation::{ERROR_NOT_FOUND, GetLastError};
use windows::Win32::Security::Credentials::{
    CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree, CredReadW,
    CredWriteW,
};
use windows::core::{PCWSTR, PWSTR};

/// Windows Credential Manager backed `SecretStore`.
///
/// Stores secrets as `CRED_TYPE_GENERIC` with `CRED_PERSIST_LOCAL_MACHINE` and
/// UTF-16LE `CredentialBlob` bytes so credentials remain 100% interoperable with
/// PowerShell / Python / CatGuard Credential Manager helpers.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsCredentialStore;

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

impl SecretStore for WindowsCredentialStore {
    fn read_utf16_bytes(&self, target: &str) -> Result<Option<Vec<u8>>, SecretError> {
        let target_w = to_wide_null(target);
        let mut cred_ptr: *mut CREDENTIALW = std::ptr::null_mut();

        // SAFETY: `target_w` is NUL-terminated for the duration of the call; `cred_ptr`
        // receives an OS-allocated buffer that we copy and free via `CredFree`.
        let res = unsafe {
            CredReadW(
                PCWSTR(target_w.as_ptr()),
                CRED_TYPE_GENERIC,
                Some(0),
                &mut cred_ptr,
            )
        };

        if let Err(err) = res {
            // SAFETY: `GetLastError` is thread-local and safe to query after a failed Win32 call.
            let win_err = unsafe { GetLastError() };
            if win_err == ERROR_NOT_FOUND || err.code() == ERROR_NOT_FOUND.to_hresult() {
                return Ok(None);
            }
            return Err(SecretError::Backend(
                target.to_string(),
                format!("CredReadW failed: {err}"),
            ));
        }

        if cred_ptr.is_null() {
            return Ok(None);
        }

        // SAFETY: `cred_ptr` was allocated by `CredReadW` and is valid until `CredFree`.
        let bytes = unsafe {
            let cred = &*cred_ptr;
            let out = if cred.CredentialBlob.is_null() || cred.CredentialBlobSize == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(cred.CredentialBlob, cred.CredentialBlobSize as usize)
                    .to_vec()
            };
            CredFree(cred_ptr.cast());
            out
        };

        Ok(Some(bytes))
    }

    fn write_utf16_bytes(
        &self,
        target: &str,
        username: &str,
        comment: &str,
        bytes: &[u8],
    ) -> Result<(), SecretError> {
        if bytes.len() > 2560 {
            return Err(SecretError::Invalid(
                target.to_string(),
                format!(
                    "credential blob {} bytes exceeds Windows Credential Manager 2560-byte limit",
                    bytes.len()
                ),
            ));
        }

        let mut target_w = to_wide_null(target);
        let mut user_w = to_wide_null(username);
        let mut comment_w = to_wide_null(comment);
        let mut blob = bytes.to_vec();

        let cred = CREDENTIALW {
            Flags: windows::Win32::Security::Credentials::CRED_FLAGS(0),
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(target_w.as_mut_ptr()),
            Comment: PWSTR(comment_w.as_mut_ptr()),
            LastWritten: Default::default(),
            CredentialBlobSize: blob.len() as u32,
            CredentialBlob: if blob.is_empty() {
                std::ptr::null_mut()
            } else {
                blob.as_mut_ptr()
            },
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount: 0,
            Attributes: std::ptr::null_mut(),
            TargetAlias: PWSTR::null(),
            UserName: PWSTR(user_w.as_mut_ptr()),
        };

        // SAFETY: All pointers inside `cred` remain valid for the duration of `CredWriteW`.
        let res = unsafe { CredWriteW(&cred, 0) };
        res.map_err(|e| SecretError::Backend(target.to_string(), format!("CredWriteW failed: {e}")))
    }

    fn delete(&self, target: &str) -> Result<(), SecretError> {
        let target_w = to_wide_null(target);
        // SAFETY: `target_w` is NUL-terminated for the duration of `CredDeleteW`.
        let res = unsafe { CredDeleteW(PCWSTR(target_w.as_ptr()), CRED_TYPE_GENERIC, Some(0)) };
        if let Err(err) = res {
            // SAFETY: thread-local last error query.
            let win_err = unsafe { GetLastError() };
            if win_err == ERROR_NOT_FOUND || err.code() == ERROR_NOT_FOUND.to_hresult() {
                return Ok(());
            }
            return Err(SecretError::Backend(
                target.to_string(),
                format!("CredDeleteW failed: {err}"),
            ));
        }
        Ok(())
    }
}
