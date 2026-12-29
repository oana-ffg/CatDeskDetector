# CatDeskDetector

Local, GPU-accelerated **cat-on-keyboard / cat-on-desk detector** for Windows, built in **Rust** with **ONNX Runtime (DirectML / CPU)**, a native Windows system-tray UI (`WebView2`), optional password-protected LAN access, **CatGuard HMAC-SHA256 webhooks**, **Pushover** alerts, and a zero-GUI CLI (`catdesk`) for AI agents and scripts.

All inference runs 100% locally — no webcam frames ever leave your machine.

## Features

- **Native Windows System Tray App (`CatDeskDetector.exe`)**
  - Live status badge in the tray (Green = Clear, Red = Cat on Desk, Amber = Paused/Attention) with right-click quick controls (Open, Pause/Resume, LAN Server On/Off, Reset Web Password, Start at Login, Check for Updates, Report Issue, Quit).
  - Embedded `WebView2` desktop window with live MJPEG webcam view and interactive drag-and-drop polygon editor to outline your keyboards/desk area.
- **100% Local ONNX Runtime (DirectML + CPU)**
  - Runs on any DirectX 12 GPU via DirectML (NVIDIA, AMD, Intel) with a tiny GPU footprint so you can keep gaming while it watches the desk.
  - Supports **RT-DETR** (`rtdetr-l.onnx`), **YOLO Detect** (`yolo11m.onnx`), and **YOLO Instance Segmentation** (`yolo11m-seg.onnx`) with shadow-model side-by-side calibration scoreboard.
  - Asymmetric Schmitt trigger (fast-on, debounced-off) so curled-up or partially occluded cats don't flicker.
  - When a COCO YOLO segmentation model is primary, the detector checks for a person directly beneath each cat's visible outline. Cats that appear to be held or sitting on a lap remain visible but don't trigger keyboard locks. A second cat on the desk can still trigger a lock. This uses the same inference pass and discards person masks after each frame. A person hiding a cat's paws can make a desk cat look like a lap cat.
- **Notifications & Webhooks**
  - **Pushover** text-only alerts (images are never sent) with credentials stored in Windows Credential Manager.
  - **CatGuard HMAC-SHA256 webhooks** (`POST /v1/guard` with 300 s leases refreshed every 120 s while active, plus signed `GET /v1/status` test) to automatically lock keyboards on macOS or Windows.
  - **Generic JSON webhooks** with independent per-target ordered retry queues.
- **Optional LAN Web Dashboard**
  - Off by default (`127.0.0.1:8787`); toggle live between localhost-only and LAN (`0.0.0.0:8787`) from the tray menu, web UI, or CLI.
  - Protected by salted `scrypt` password login (stored in Windows Credential Manager), signed `HttpOnly` cookies, TrustedHost DNS-rebinding guard, and strict Origin host+port CSRF protection.
- **AI-Agent Friendly CLI (`catdesk.exe`)**
  - Full control over a local owner-only Windows Named Pipe (`\\.\pipe\CatDeskDetector`, rejecting remote clients) — grab snapshots, calibrate the polygon, configure Pushover/webhooks, toggle LAN, and manage passwords with zero GUI automation. See [docs/agent-skill.md](docs/agent-skill.md).
- **Signed Auto-Updates & Built-In Issue Reporting**
  - Ed25519 + SHA-256 verified GitHub Releases appcast support (`windows-appcast.json`) with safe atomic executable/DLL swap and downgrade refusal.
  - Built-in Report Issue tab submitting to FireFun issue-intake with allowlisted, non-sensitive diagnostics preview.

## Workspace Layout

| Crate | Purpose |
|---|---|
| `crates/catdesk-core` | Platform-neutral config, geometry/masks, Schmitt state machine, scrypt auth, CatGuard HMAC & Pushover dispatcher, JSONL store, issue intake, Ed25519 update verifier, IPC protocol |
| `crates/catdesk-vision` | Native Windows MSMF webcam capture (`nokhwa`), ONNX Runtime DirectML/CPU detector (`ort`), pure-Rust overlay renderer, detection & shadow engine |
| `crates/catdesk-app` | `CatDeskDetector.exe` — Win32 tray icon, `wry` WebView2 window, Axum web/LAN server, Named Pipe IPC server, Windows Credential Manager, autostart, self-updater |
| `crates/catdesk-cli` | `catdesk.exe` — zero-GUI CLI for AI agents and automation |

## Building from Source (Windows)

Requirements:
- Rust toolchain (edition 2024)
- Visual Studio 2022 Build Tools with the **Desktop development with C++** workload (needed to link prebuilt ONNX Runtime)
- WebView2 Runtime (built into Windows 11 and modern Windows 10)
- One or more exported COCO ONNX models in `models/` (e.g. `rtdetr-l.onnx`, `yolo11m-seg.onnx`, `yolo11m.onnx`)

```powershell
cargo test --workspace
cargo build --release
```

Run `target\release\CatDeskDetector.exe` (keep `DirectML.dll` beside it; `catdesk.exe` can be placed in the same folder and added to `PATH`).

## Quick CLI Examples

```powershell
catdesk status --json
catdesk snapshot --out desk.jpg --annotated --json
catdesk zone set --points "[[0.13,0.48],[0.79,0.60],[0.76,0.72],[0.125,0.59]]" --json
catdesk lan on --json
catdesk pushover test --json
```

See [docs/agent-skill.md](docs/agent-skill.md) for the complete CLI reference.

## License

MIT — see [LICENSE](LICENSE).
