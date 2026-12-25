//! Native Windows notification-area (system tray) icon and popup menu.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS,
    DeleteObject,
};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_SHOWTIP, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NIM_SETVERSION,
    NOTIFYICON_VERSION_4, NOTIFYICONDATAW, NOTIFYICONDATAW_0, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, DestroyIcon, DestroyMenu, GetCursorPos,
    GetSystemMetrics, HICON, HMENU, ICONINFO, MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING,
    SM_MENUDROPALIGNMENT, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_NONOTIFY,
    TPM_RETURNCMD, TPM_RIGHTALIGN, TPM_RIGHTBUTTON, TrackPopupMenuEx,
};
use windows::core::PCWSTR;

pub const WM_TRAY_CALLBACK: u32 = 0x8000 + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayBadge {
    Clear,
    CatOnDesk,
    Paused,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrayState {
    pub badge: TrayBadge,
    pub status_label: String,
    pub paused: bool,
    pub lan_enabled: bool,
    pub autostart: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayMenuAction {
    Open,
    TogglePause,
    ToggleLan,
    ResetPassword,
    ToggleAutostart,
    CheckUpdates,
    ReportIssue,
    Quit,
}

const CMD_OPEN: usize = 1001;
const CMD_PAUSE: usize = 1002;
const CMD_LAN: usize = 1003;
const CMD_RESET_PW: usize = 1004;
const CMD_AUTOSTART: usize = 1005;
const CMD_UPDATES: usize = 1006;
const CMD_REPORT_ISSUE: usize = 1007;
const CMD_QUIT: usize = 1008;

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

struct OwnedIcon(HICON);

impl Drop for OwnedIcon {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `self.0` was created by `CreateIconIndirect` and is owned exclusively here.
            let _ = unsafe { DestroyIcon(self.0) };
        }
    }
}

/// Programmatically draws a crisp 32x32 cat-head silhouette inside a colored status badge.
fn create_cat_icon(badge: TrayBadge) -> Option<OwnedIcon> {
    const SIZE: i32 = 32;
    let (bg_r, bg_g, bg_b) = match badge {
        TrayBadge::Clear => (34u8, 197u8, 94u8),
        TrayBadge::CatOnDesk => (239u8, 68u8, 68u8),
        TrayBadge::Paused => (245u8, 158u8, 11u8),
        TrayBadge::Error => (185u8, 28u8, 28u8),
    };

    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SIZE,
            biHeight: -SIZE,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: Valid `BITMAPINFO` and output pointer; bitmap is freed before return.
    let color_bmp =
        unsafe { CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) }.ok()?;
    if bits_ptr.is_null() {
        // SAFETY: `color_bmp` was created above.
        let _ = unsafe { DeleteObject(color_bmp.into()) };
        return None;
    }

    // SAFETY: `CreateDIBSection` allocated `SIZE * SIZE * 4` bytes of BGRA pixels.
    let pixels =
        unsafe { std::slice::from_raw_parts_mut(bits_ptr.cast::<u8>(), (SIZE * SIZE * 4) as usize) };

    let cx = 15.5f32;
    let cy = 15.5f32;
    let outer_r = 14.8f32;

    for y in 0..SIZE {
        for x in 0..SIZE {
            let fx = x as f32;
            let fy = y as f32;
            let dist = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();

            let mut r = 0u8;
            let mut g = 0u8;
            let mut b = 0u8;
            let mut a = 0u8;

            if dist <= outer_r {
                let edge_alpha = ((outer_r - dist).clamp(0.0, 1.0) * 255.0) as u8;
                r = bg_r;
                g = bg_g;
                b = bg_b;
                a = edge_alpha;

                if dist >= outer_r - 1.5 {
                    r = (r as u16 * 6 / 10) as u8;
                    g = (g as u16 * 6 / 10) as u8;
                    b = (b as u16 * 6 / 10) as u8;
                }

                let head_d = (((fx - 15.5) / 7.2).powi(2) + ((fy - 18.2) / 6.0).powi(2)).sqrt();
                let left_ear = (7.5..=15.5).contains(&fy)
                    && fx >= 8.5 + (15.5 - fy) * 0.25
                    && fx <= 14.5 - (15.5 - fy) * 0.5;
                let right_ear = (7.5..=15.5).contains(&fy)
                    && fx <= 22.5 - (15.5 - fy) * 0.25
                    && fx >= 16.5 + (15.5 - fy) * 0.5;

                if head_d <= 1.0 || left_ear || right_ear {
                    r = 250;
                    g = 250;
                    b = 252;
                }

                let eye_l = ((fx - 12.8).powi(2) + (fy - 17.5).powi(2)).sqrt();
                let eye_r = ((fx - 18.2).powi(2) + (fy - 17.5).powi(2)).sqrt();
                if eye_l <= 1.35 || eye_r <= 1.35 {
                    r = 24;
                    g = 28;
                    b = 36;
                }
            }

            let idx = ((y * SIZE + x) * 4) as usize;
            let alpha_f = a as f32 / 255.0;
            pixels[idx] = (b as f32 * alpha_f) as u8;
            pixels[idx + 1] = (g as f32 * alpha_f) as u8;
            pixels[idx + 2] = (r as f32 * alpha_f) as u8;
            pixels[idx + 3] = a;
        }
    }

    let mask_bytes = vec![0u8; ((SIZE * SIZE) / 8) as usize];
    // SAFETY: `mask_bytes` matches 1-bpp 32x32 dimensions.
    let mask_bmp = unsafe { CreateBitmap(SIZE, SIZE, 1, 1, Some(mask_bytes.as_ptr().cast())) };

    let icon_info = ICONINFO {
        fIcon: true.into(),
        xHotspot: 0,
        yHotspot: 0,
        hbmMask: mask_bmp,
        hbmColor: color_bmp,
    };

    // SAFETY: Both bitmaps are valid; `CreateIconIndirect` copies them.
    let hicon = unsafe { CreateIconIndirect(&icon_info) }.ok();

    // SAFETY: Free temporary GDI bitmaps now that the icon owns copies.
    unsafe {
        let _ = DeleteObject(color_bmp.into());
        let _ = DeleteObject(mask_bmp.into());
    }

    hicon.map(OwnedIcon)
}

pub struct TrayIcon {
    hwnd: HWND,
    state: Option<TrayState>,
    icon: Option<OwnedIcon>,
    added: bool,
}

impl TrayIcon {
    pub fn new(hwnd: HWND) -> Self {
        Self {
            hwnd,
            state: None,
            icon: None,
            added: false,
        }
    }

    pub fn current_state(&self) -> Option<TrayState> {
        self.state.clone()
    }

    pub fn update(&mut self, next: TrayState) {
        let badge_changed = self.state.as_ref().map(|s| s.badge) != Some(next.badge);
        let label_changed =
            self.state.as_ref().map(|s| &s.status_label) != Some(&next.status_label);

        if badge_changed || self.icon.is_none() {
            self.icon = create_cat_icon(next.badge);
        }
        self.state = Some(next);

        if !self.added {
            self.add();
        } else if badge_changed || label_changed {
            self.notify(NIM_MODIFY);
        }
    }

    pub fn add(&mut self) {
        if self.icon.is_none() {
            let badge = self
                .state
                .as_ref()
                .map(|s| s.badge)
                .unwrap_or(TrayBadge::Clear);
            self.icon = create_cat_icon(badge);
        }
        if self.notify(NIM_ADD) {
            self.added = true;
            let _ = self.notify(NIM_SETVERSION);
        }
    }

    pub fn remove(&mut self) {
        if self.added {
            let _ = self.notify(NIM_DELETE);
            self.added = false;
        }
    }

    fn notify(&self, msg: windows::Win32::UI::Shell::NOTIFY_ICON_MESSAGE) -> bool {
        let hicon = self.icon.as_ref().map(|i| i.0).unwrap_or_default();
        let tip = match &self.state {
            Some(st) => format!("CatDeskDetector — {}", st.status_label),
            None => "CatDeskDetector".to_string(),
        };

        let mut data = NOTIFYICONDATAW {
            cbSize: size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: self.hwnd,
            uID: 1,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP | NIF_SHOWTIP,
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: hicon,
            Anonymous: NOTIFYICONDATAW_0 {
                uVersion: NOTIFYICON_VERSION_4,
            },
            ..Default::default()
        };

        let cap = data.szTip.len() - 1;
        for (dst, u) in data.szTip[..cap].iter_mut().zip(tip.encode_utf16()) {
            *dst = u;
        }

        // SAFETY: `data` has exact `cbSize` and valid `hWnd`/`hIcon`.
        unsafe { Shell_NotifyIconW(msg, &data) }.as_bool()
    }
}

/// Displays the Win32 popup menu without borrowing any `RefCell` state, because
/// `TrackPopupMenuEx` runs a nested modal Win32 message loop that can re-enter `wnd_proc`.
pub fn show_context_menu(hwnd: HWND, st: &TrayState) -> Option<TrayMenuAction> {
    // SAFETY: Popup menu is created and destroyed within this function.
    let menu: HMENU = unsafe { CreatePopupMenu() }.ok()?;

    let append = |flags, id: usize, text: &str| {
        let w = to_wide_null(text);
        // SAFETY: `menu` is valid and `w` is NUL-terminated.
        let _ = unsafe { AppendMenuW(menu, flags, id, PCWSTR(w.as_ptr())) };
    };

    append(
        MF_STRING | MF_GRAYED,
        0,
        &format!("Status: {}", st.status_label),
    );
    // SAFETY: `menu` is valid.
    let _ = unsafe { AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null()) };

    append(MF_STRING, CMD_OPEN, "Open CatDeskDetector");
    append(
        MF_STRING,
        CMD_PAUSE,
        if st.paused {
            "Resume Detection"
        } else {
            "Pause Detection"
        },
    );
    append(
        MF_STRING | if st.lan_enabled { MF_CHECKED } else { MF_STRING },
        CMD_LAN,
        if st.lan_enabled {
            "LAN Server: On"
        } else {
            "LAN Server: Off"
        },
    );
    append(MF_STRING, CMD_RESET_PW, "Reset Web Password");

    // SAFETY: `menu` is valid.
    let _ = unsafe { AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null()) };

    append(
        MF_STRING | if st.autostart { MF_CHECKED } else { MF_STRING },
        CMD_AUTOSTART,
        "Start at Login",
    );
    append(MF_STRING, CMD_UPDATES, "Check for Updates…");
    append(MF_STRING, CMD_REPORT_ISSUE, "Report Issue…");

    // SAFETY: `menu` is valid.
    let _ = unsafe { AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null()) };
    append(MF_STRING, CMD_QUIT, "Quit CatDeskDetector");

    let mut pt = POINT::default();
    // SAFETY: `pt` is valid stack memory.
    let _ = unsafe { GetCursorPos(&mut pt) };
    // SAFETY: Setting foreground window ensures menu dismisses cleanly on outside click.
    let _ = unsafe { SetForegroundWindow(hwnd) };

    // SAFETY: `SM_MENUDROPALIGNMENT` is a standard system metric.
    let align = if unsafe { GetSystemMetrics(SM_MENUDROPALIGNMENT) } != 0 {
        TPM_RIGHTALIGN
    } else {
        TPM_LEFTALIGN
    };
    let flags = align | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_NONOTIFY | TPM_RETURNCMD;
    // SAFETY: `menu` and `hwnd` are valid; returns selected command id or 0.
    let cmd = unsafe { TrackPopupMenuEx(menu, flags.0, pt.x, pt.y, hwnd, None) }.0 as usize;
    // SAFETY: Always free menu handle.
    let _ = unsafe { DestroyMenu(menu) };

    match cmd {
        CMD_OPEN => Some(TrayMenuAction::Open),
        CMD_PAUSE => Some(TrayMenuAction::TogglePause),
        CMD_LAN => Some(TrayMenuAction::ToggleLan),
        CMD_RESET_PW => Some(TrayMenuAction::ResetPassword),
        CMD_AUTOSTART => Some(TrayMenuAction::ToggleAutostart),
        CMD_UPDATES => Some(TrayMenuAction::CheckUpdates),
        CMD_REPORT_ISSUE => Some(TrayMenuAction::ReportIssue),
        CMD_QUIT => Some(TrayMenuAction::Quit),
        _ => None,
    }
}

impl Drop for TrayIcon {
    fn drop(&mut self) {
        self.remove();
    }
}
