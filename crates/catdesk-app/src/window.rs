//! Native Win32 host window + embedded `wry` WebView2 + tray message loop.
//!
//! Runs on a dedicated STA UI thread. Closing the window hides it to the system
//! tray (`SW_HIDE`) and navigates WebView2 to `about:blank` so the MJPEG stream
//! stops consuming bandwidth/CPU while hidden.
//!
//! **Re-entrancy invariant:** `RUNTIME` is NEVER held borrowed across any Win32
//! API call, `wry` call, or user callback that could re-enter `wnd_proc`.

use crate::tray::{TrayIcon, TrayMenuAction, TrayState, WM_TRAY_CALLBACK, show_context_menu};
use raw_window_handle::{
    HandleError, HasWindowHandle, RawWindowHandle, Win32WindowHandle, WindowHandle,
};
use std::cell::RefCell;
use std::ffi::OsStr;
use std::num::NonZeroIsize;
use std::os::windows::ffi::OsStrExt;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{COLOR_WINDOW, HBRUSH};
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx, CoUninitialize};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::{
    CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect,
    GetMessageW, IDC_ARROW, LoadCursorW, MB_ICONERROR, MB_OK, MSG, MessageBoxW, PostMessageW,
    PostQuitMessage, RegisterClassW, RegisterWindowMessageW, SW_HIDE, SW_RESTORE, SW_SHOW,
    SWP_NOACTIVATE, SWP_NOZORDER, SetForegroundWindow, SetWindowPos, ShowWindow, TranslateMessage,
    WM_CLOSE, WM_CONTEXTMENU, WM_DESTROY, WM_DPICHANGED, WM_LBUTTONDBLCLK, WM_LBUTTONUP,
    WM_RBUTTONUP, WM_SIZE, WNDCLASSW, WS_OVERLAPPEDWINDOW,
};
use windows::core::PCWSTR;
use wry::Rect as WryRect;
use wry::dpi::{PhysicalPosition, PhysicalSize};
use wry::{WebView, WebViewBuilder};

const WM_APP_COMMAND: u32 = 0x8000 + 20;

#[derive(Debug, Clone)]
pub enum UiCommand {
    UpdateTray(TrayState),
    OpenWindow { tab: Option<String> },
    Shutdown,
}

#[derive(Clone)]
pub struct UiHandle {
    hwnd_raw: Arc<Mutex<Option<isize>>>,
    pending: Arc<Mutex<Vec<UiCommand>>>,
}

impl UiHandle {
    pub fn new() -> Self {
        Self {
            hwnd_raw: Arc::new(Mutex::new(None)),
            pending: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn send(&self, cmd: UiCommand) {
        if let Ok(mut q) = self.pending.lock() {
            q.push(cmd);
        }
        if let Ok(guard) = self.hwnd_raw.lock()
            && let Some(raw) = *guard
        {
            // SAFETY: `PostMessageW` is thread-safe for posting custom `WM_APP_COMMAND`.
            let _ = unsafe {
                PostMessageW(
                    Some(HWND(raw as *mut _)),
                    WM_APP_COMMAND,
                    WPARAM(0),
                    LPARAM(0),
                )
            };
        }
    }
}

struct Win32HandleWrapper(HWND);

impl HasWindowHandle for Win32HandleWrapper {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let non_zero = NonZeroIsize::new(self.0.0 as isize).ok_or(HandleError::Unavailable)?;
        let handle = Win32WindowHandle::new(non_zero);
        // SAFETY: `self.0` lives for at least the duration of the borrow.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(handle)) })
    }
}

struct WindowRuntime {
    hwnd: HWND,
    tray: TrayIcon,
    webview: Option<Rc<WebView>>,
    taskbar_created_msg: u32,
    base_url: String,
    pending: Arc<Mutex<Vec<UiCommand>>>,
    on_menu_action: Rc<dyn Fn(TrayMenuAction)>,
}

thread_local! {
    static RUNTIME: RefCell<Option<WindowRuntime>> = const { RefCell::new(None) };
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

/// Displays a native Win32 error dialog (used when startup fails in release subsystem=windows builds).
pub fn show_fatal_error_dialog(title: &str, message: &str) {
    let title_w = to_wide_null(title);
    let msg_w = to_wide_null(message);
    // SAFETY: Both strings are valid NUL-terminated UTF-16 buffers.
    unsafe {
        let _ = MessageBoxW(
            None,
            PCWSTR(msg_w.as_ptr()),
            PCWSTR(title_w.as_ptr()),
            MB_OK | MB_ICONERROR,
        );
    }
}

pub struct WindowConfig {
    pub initial_tray: TrayState,
    pub base_url: String,
    pub show_on_start: bool,
    pub handle: UiHandle,
    pub on_menu_action: Box<dyn Fn(TrayMenuAction)>,
}

/// Runs the native Windows tray + WebView2 UI loop on the calling thread until Quit.
pub fn run_ui_loop(cfg: WindowConfig) -> Result<(), String> {
    // SAFETY: Process-level DPI awareness and STA COM init for WebView2 on this UI thread.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
    }

    let class_name = to_wide_null("CatDeskDetectorMainWindow");
    let title = to_wide_null("CatDeskDetector");
    let taskbar_msg_name = to_wide_null("TaskbarCreated");

    // SAFETY: Standard Win32 class registration and window creation.
    let (hwnd, taskbar_created_msg) = unsafe {
        let hinstance = GetModuleHandleW(None).map_err(|e| format!("GetModuleHandleW: {e}"))?;
        let cursor = LoadCursorW(None, IDC_ARROW).unwrap_or_default();
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinstance.into(),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            hCursor: cursor,
            hbrBackground: HBRUSH((COLOR_WINDOW.0 + 1) as *mut _),
            ..Default::default()
        };
        RegisterClassW(&wc);
        let taskbar_msg = RegisterWindowMessageW(PCWSTR(taskbar_msg_name.as_ptr()));

        let hwnd = CreateWindowExW(
            Default::default(),
            PCWSTR(class_name.as_ptr()),
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            1260,
            840,
            None,
            None,
            Some(hinstance.into()),
            None,
        )
        .map_err(|e| format!("CreateWindowExW failed: {e}"))?;
        (hwnd, taskbar_msg)
    };

    if let Ok(mut guard) = cfg.handle.hwnd_raw.lock() {
        *guard = Some(hwnd.0 as isize);
    }

    let mut tray = TrayIcon::new(hwnd);
    tray.update(cfg.initial_tray);

    // Start WebView2 on `about:blank` while hidden so it doesn't stream MJPEG until opened
    let webview = build_webview(hwnd, "about:blank").map(Rc::new);
    if webview.is_none() {
        tracing::warn!(
            "WebView2 could not be initialized; tray Open will fall back to default browser"
        );
    }

    RUNTIME.with(|cell| {
        *cell.borrow_mut() = Some(WindowRuntime {
            hwnd,
            tray,
            webview,
            taskbar_created_msg,
            base_url: cfg.base_url.clone(),
            pending: cfg.handle.pending.clone(),
            on_menu_action: Rc::from(cfg.on_menu_action),
        });
    });

    if cfg.show_on_start {
        show_window(None);
    }

    let mut msg = MSG::default();
    // SAFETY: Standard Win32 message pump until `WM_QUIT`.
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    if let Ok(mut guard) = cfg.handle.hwnd_raw.lock() {
        *guard = None;
    }
    // Take runtime OUT before dropping it so Drop (TrayIcon / WebView) cannot collide with RefCell
    let owned_rt = RUNTIME.with(|cell| cell.borrow_mut().take());
    drop(owned_rt);

    // SAFETY: Balances `CoInitializeEx` on this thread.
    unsafe {
        CoUninitialize();
    }
    Ok(())
}

fn build_webview(hwnd: HWND, url: &str) -> Option<WebView> {
    let mut rect = RECT::default();
    // SAFETY: `hwnd` is a valid window handle.
    let _ = unsafe { GetClientRect(hwnd, &mut rect) };
    let w = (rect.right - rect.left).max(1) as u32;
    let h = (rect.bottom - rect.top).max(1) as u32;

    let wrapper = Win32HandleWrapper(hwnd);
    WebViewBuilder::new()
        .with_bounds(WryRect {
            position: PhysicalPosition::new(0, 0).into(),
            size: PhysicalSize::new(w, h).into(),
        })
        .with_url(url)
        .build_as_child(&wrapper)
        .ok()
}

fn show_window(tab: Option<&str>) {
    let extracted = RUNTIME.with(|cell| {
        let borrow = cell.borrow();
        let rt = borrow.as_ref()?;
        let target_url = match tab {
            Some(t) => {
                if rt.base_url.contains('?') {
                    format!("{}&tab={t}", rt.base_url)
                } else {
                    format!("{}?tab={t}", rt.base_url)
                }
            }
            None => rt.base_url.clone(),
        };
        Some((rt.hwnd, rt.webview.clone(), target_url))
    });

    let Some((hwnd, webview, target_url)) = extracted else {
        return;
    };

    if let Some(wv) = webview {
        let _ = wv.load_url(&target_url);
        // SAFETY: `hwnd` is valid on this UI thread; `RUNTIME` is NOT borrowed here!
        unsafe {
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = ShowWindow(hwnd, SW_RESTORE);
            let _ = SetForegroundWindow(hwnd);
        }
        resize_webview();
    } else {
        // Fallback if WebView2 runtime isn't present: use ShellExecuteW (no cmd.exe quoting bugs)
        let verb = to_wide_null("open");
        let url_w = to_wide_null(&target_url);
        // SAFETY: Valid NUL-terminated UTF-16 buffers.
        unsafe {
            let _ = ShellExecuteW(
                None,
                PCWSTR(verb.as_ptr()),
                PCWSTR(url_w.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                SW_SHOW,
            );
        }
    }
}

fn hide_window() {
    let extracted = RUNTIME.with(|cell| {
        let borrow = cell.borrow();
        let rt = borrow.as_ref()?;
        Some((rt.hwnd, rt.webview.clone()))
    });
    let Some((hwnd, webview)) = extracted else {
        return;
    };
    // Stop live MJPEG streaming while hidden to tray
    if let Some(wv) = webview {
        let _ = wv.load_url("about:blank");
    }
    // SAFETY: `hwnd` is our own top-level window; `RUNTIME` is not borrowed.
    let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
}

fn resize_webview() {
    let extracted = RUNTIME.with(|cell| {
        let borrow = cell.borrow();
        let rt = borrow.as_ref()?;
        Some((rt.hwnd, rt.webview.clone()))
    });
    let Some((hwnd, Some(wv))) = extracted else {
        return;
    };
    let mut rect = RECT::default();
    // SAFETY: `hwnd` is valid.
    if unsafe { GetClientRect(hwnd, &mut rect) }.is_ok() {
        let w = (rect.right - rect.left).max(1) as u32;
        let h = (rect.bottom - rect.top).max(1) as u32;
        let _ = wv.set_bounds(WryRect {
            position: PhysicalPosition::new(0, 0).into(),
            size: PhysicalSize::new(w, h).into(),
        });
    }
}

fn drain_commands() {
    let cmds: Vec<UiCommand> = RUNTIME.with(|cell| {
        let borrow = cell.borrow();
        let Some(rt) = borrow.as_ref() else {
            return Vec::new();
        };
        rt.pending
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default()
    });

    for cmd in cmds {
        match cmd {
            UiCommand::UpdateTray(st) => {
                RUNTIME.with(|cell| {
                    if let Some(rt) = cell.borrow_mut().as_mut() {
                        rt.tray.update(st);
                    }
                });
            }
            UiCommand::OpenWindow { tab } => {
                show_window(tab.as_deref());
            }
            UiCommand::Shutdown => {
                // Remove tray icon, release RefCell borrow FIRST, then call DestroyWindow!
                let hwnd = RUNTIME.with(|cell| {
                    let mut borrow = cell.borrow_mut();
                    let rt = borrow.as_mut()?;
                    rt.tray.remove();
                    Some(rt.hwnd)
                });
                if let Some(hwnd) = hwnd {
                    // SAFETY: Triggers `WM_DESTROY` -> `PostQuitMessage`; `RUNTIME` is NOT borrowed.
                    let _ = unsafe { DestroyWindow(hwnd) };
                }
            }
        }
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle_wnd_msg(hwnd, msg, wparam, lparam)
    }));
    match res {
        Ok(lresult) => lresult,
        Err(_) => {
            tracing::error!(msg, "Panic caught inside wnd_proc");
            // SAFETY: Fallback to default procedure.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }
}

fn handle_wnd_msg(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_APP_COMMAND {
        drain_commands();
        return LRESULT(0);
    }

    if msg == WM_TRAY_CALLBACK {
        let event = (lparam.0 & 0xFFFF) as u32;
        if event == WM_LBUTTONUP || event == WM_LBUTTONDBLCLK {
            show_window(None);
            return LRESULT(0);
        }
        if event == WM_RBUTTONUP || event == WM_CONTEXTMENU {
            // Clone tray state and callback OUT of `RUNTIME` before calling `TrackPopupMenuEx`!
            let menu_ctx = RUNTIME.with(|cell| {
                let borrow = cell.borrow();
                let rt = borrow.as_ref()?;
                let st = rt.tray.current_state()?;
                Some((rt.hwnd, st, Rc::clone(&rt.on_menu_action)))
            });
            if let Some((menu_hwnd, st, on_menu_action)) = menu_ctx
                && let Some(act) = show_context_menu(menu_hwnd, &st)
            {
                match act {
                    TrayMenuAction::Open => show_window(None),
                    TrayMenuAction::ReportIssue => show_window(Some("issue")),
                    other => (on_menu_action)(other),
                }
            }
            return LRESULT(0);
        }
        return LRESULT(0);
    }

    if msg == WM_DPICHANGED && lparam.0 != 0 {
        // SAFETY: Windows passes a pointer to the suggested `RECT` in `lparam` for `WM_DPICHANGED`.
        let suggested = unsafe { *(lparam.0 as *const RECT) };
        // SAFETY: Resize window to suggested DPI rect.
        let _ = unsafe {
            SetWindowPos(
                hwnd,
                None,
                suggested.left,
                suggested.top,
                suggested.right - suggested.left,
                suggested.bottom - suggested.top,
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        };
        resize_webview();
        return LRESULT(0);
    }

    if msg == WM_SIZE {
        resize_webview();
        return LRESULT(0);
    }

    if msg == WM_CLOSE {
        hide_window();
        return LRESULT(0);
    }

    if msg == WM_DESTROY {
        RUNTIME.with(|cell| {
            if let Some(rt) = cell.borrow_mut().as_mut() {
                rt.tray.remove();
            }
        });
        // SAFETY: Standard Win32 quit signal on destroy.
        unsafe { PostQuitMessage(0) };
        return LRESULT(0);
    }

    let is_taskbar_created = RUNTIME.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|rt| rt.taskbar_created_msg != 0 && msg == rt.taskbar_created_msg)
    });
    if is_taskbar_created {
        RUNTIME.with(|cell| {
            if let Some(rt) = cell.borrow_mut().as_mut() {
                rt.tray.add();
            }
        });
        return LRESULT(0);
    }

    // SAFETY: Standard default window procedure forwarding.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}
