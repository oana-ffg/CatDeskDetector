//! Start-at-login registration via `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, WIN32_ERROR};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE, REG_SZ, RegCloseKey, RegDeleteValueW,
    RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
};
use windows::core::PCWSTR;

const RUN_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const VALUE_NAME: &str = "CatDeskDetector";

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

pub fn is_autostart_enabled() -> Result<bool, String> {
    let subkey = to_wide_null(RUN_SUBKEY);
    let value_name = to_wide_null(VALUE_NAME);
    let mut hkey = HKEY::default();

    // SAFETY: Valid pointers for duration of `RegOpenKeyExW`; closed before return.
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
    };
    if status != WIN32_ERROR(0) {
        return Err(format!("RegOpenKeyExW failed: {status:?}"));
    }

    let mut size: u32 = 0;
    // SAFETY: `hkey` is open; querying size only.
    let query = unsafe {
        RegQueryValueExW(
            hkey,
            PCWSTR(value_name.as_ptr()),
            None,
            None,
            None,
            Some(&mut size),
        )
    };
    // SAFETY: `hkey` was successfully opened above.
    let _ = unsafe { RegCloseKey(hkey) };

    if query == ERROR_FILE_NOT_FOUND {
        Ok(false)
    } else if query == WIN32_ERROR(0) {
        Ok(size > 2)
    } else {
        Err(format!("RegQueryValueExW failed: {query:?}"))
    }
}

pub fn set_autostart(enabled: bool, exe_path: &Path) -> Result<(), String> {
    let subkey = to_wide_null(RUN_SUBKEY);
    let value_name = to_wide_null(VALUE_NAME);
    let mut hkey = HKEY::default();

    // SAFETY: Valid pointers for `RegOpenKeyExW`; closed before return.
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_WRITE,
            &mut hkey,
        )
    };
    if status != WIN32_ERROR(0) {
        return Err(format!("RegOpenKeyExW(KEY_WRITE) failed: {status:?}"));
    }

    let result = if enabled {
        let quoted = format!("\"{}\"", exe_path.display());
        let data_w = to_wide_null(&quoted);
        let bytes: &[u8] =
            // SAFETY: `data_w` is contiguous `u16` slice; reinterpreting as bytes for `REG_SZ`.
            unsafe { std::slice::from_raw_parts(data_w.as_ptr().cast::<u8>(), data_w.len() * 2) };
        // SAFETY: `hkey` is open for write and `bytes` is a valid NUL-terminated UTF-16 string.
        let s = unsafe {
            RegSetValueExW(
                hkey,
                PCWSTR(value_name.as_ptr()),
                Some(0),
                REG_SZ,
                Some(bytes),
            )
        };
        if s == WIN32_ERROR(0) {
            Ok(())
        } else {
            Err(format!("RegSetValueExW failed: {s:?}"))
        }
    } else {
        // SAFETY: `hkey` is open for write.
        let s = unsafe { RegDeleteValueW(hkey, PCWSTR(value_name.as_ptr())) };
        if s == WIN32_ERROR(0) || s == ERROR_FILE_NOT_FOUND {
            Ok(())
        } else {
            Err(format!("RegDeleteValueW failed: {s:?}"))
        }
    };

    // SAFETY: `hkey` was opened above.
    let _ = unsafe { RegCloseKey(hkey) };
    result
}
