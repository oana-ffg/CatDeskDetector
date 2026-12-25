//! Safe self-update applier (`--apply-update <old_pid> <target_exe>`) matching CatGuard's pattern.
//!
//! Copies the full unpacked release directory (`CatDeskDetector.exe`, `catdesk.exe`,
//! DirectML DLLs, etc.), refuses downgrades by verifying the staged binary's `--version`
//! output is strictly newer than the installed binary, and rolls back & relaunches on failure.

use catdesk_core::update::Version;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject};

/// Parse `CatDeskDetector X.Y.Z` (or bare `X.Y.Z`) from `--version` stdout.
pub fn probe_exe_version(exe: &Path) -> Result<Version, String> {
    let out = Command::new(exe)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to run {} --version: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} --version exited with {}",
            exe.display(),
            out.status
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let token = text
        .split_whitespace()
        .last()
        .ok_or_else(|| "empty --version output".to_string())?;
    Version::parse(token.trim_start_matches('v'))
        .ok_or_else(|| format!("unparseable version '{token}'"))
}

/// Refuses downgrade/replay attacks because the appcast JSON itself is unsigned.
pub fn verify_staged_is_newer(
    staged_exe: &Path,
    current_version: Version,
) -> Result<Version, String> {
    let staged_ver = probe_exe_version(staged_exe)?;
    if staged_ver <= current_version {
        return Err(format!(
            "refusing update: staged version {staged_ver} is not newer than current {current_version}"
        ));
    }
    Ok(staged_ver)
}

fn backup_path_for(path: &Path) -> PathBuf {
    let mut name: OsString = path.as_os_str().to_os_string();
    name.push(".old_update");
    PathBuf::from(name)
}

/// Invoked when a staged `CatDeskDetector.exe` runs with `--apply-update <old_pid> <target_exe>`.
pub fn apply_update_and_relaunch(old_pid: u32, target_exe: &Path) -> Result<(), String> {
    let staged_exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let staged_dir = staged_exe
        .parent()
        .ok_or_else(|| "staged exe has no parent directory".to_string())?;
    let target_dir = target_exe
        .parent()
        .ok_or_else(|| "target exe has no parent directory".to_string())?;

    // Fail closed if the installed binary's version cannot be verified
    if target_exe.exists() {
        let existing_ver = probe_exe_version(target_exe)?;
        verify_staged_is_newer(&staged_exe, existing_ver)?;
    }

    if !wait_for_pid_exit(old_pid, Duration::from_secs(15)) {
        return Err(format!(
            "timed out waiting for previous process {old_pid} to exit"
        ));
    }

    let entries = collect_staged_files(staged_dir)?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();

    'retry: loop {
        backups.clear();
        let mut copy_err: Option<String> = None;

        for rel in &entries {
            let src = staged_dir.join(rel);
            let dst = target_dir.join(rel);
            if let Some(parent) = dst.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                copy_err = Some(format!("create_dir_all {}: {e}", parent.display()));
                break;
            }
            if dst.exists() {
                let bak = backup_path_for(&dst);
                let _ = std::fs::remove_file(&bak);
                if let Err(e) = std::fs::rename(&dst, &bak) {
                    copy_err = Some(format!(
                        "rename {} -> {}: {e}",
                        dst.display(),
                        bak.display()
                    ));
                    break;
                }
                backups.push((dst.clone(), bak));
            }
            if let Err(e) = std::fs::copy(&src, &dst) {
                copy_err = Some(format!("copy {} -> {}: {e}", src.display(), dst.display()));
                break;
            }
        }

        if let Some(err) = copy_err {
            for (dst, bak) in backups.iter().rev() {
                let _ = std::fs::remove_file(dst);
                let _ = std::fs::rename(bak, dst);
            }
            if Instant::now() < deadline {
                thread::sleep(Duration::from_millis(250));
                continue 'retry;
            }
            // Relaunch the rolled-back previous binary so the user isn't left unprotected
            let _ = Command::new(target_exe).spawn();
            return Err(format!("Failed applying update (rolled back): {err}"));
        }

        for (_, bak) in &backups {
            let _ = std::fs::remove_file(bak);
        }
        break;
    }

    Command::new(target_exe)
        .spawn()
        .map_err(|e| format!("Installed update but failed to relaunch: {e}"))?;

    Ok(())
}

fn collect_staged_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    collect_recursive(root, root, &mut out)?;
    Ok(out)
}

fn collect_recursive(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            collect_recursive(root, &path, out)?;
        } else if path.is_file() {
            let rel = path.strip_prefix(root).map_err(|e| e.to_string())?;
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

fn wait_for_pid_exit(pid: u32, timeout: Duration) -> bool {
    // SAFETY: `OpenProcess` with `PROCESS_SYNCHRONIZE` returns a waitable handle or error.
    let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, false, pid) };
    match handle {
        Ok(h) => {
            // SAFETY: `h` is a valid process handle closed immediately after waiting.
            unsafe {
                let res =
                    WaitForSingleObject(h, timeout.as_millis().min(u32::MAX as u128) as u32);
                let _ = CloseHandle(h);
                res == WAIT_OBJECT_0
            }
        }
        // Process already exited before we opened it
        Err(_) => true,
    }
}
