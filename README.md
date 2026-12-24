# CatDeskDetector

Local GPU-accelerated cat-on-desk / cat-on-keyboard vision detector with multi-model shadow comparison logging, password-protected LAN dashboard, text-only Pushover alerts, and webhook dispatch (ready for keyboard lockers like CatGuard or Zigbee USB switches).

## Features

- **100% local vision** on NVIDIA CUDA (low VRAM footprint so it keeps running while gaming; Ultralytics telemetry disabled).
- **Multi-model calibration mode:** runs one primary detector continuously while evaluating shadow models (e.g., `yolo11m-seg`, `rtdetr-l`) on desk motion / candidate frames and logging side-by-side confidences, disagreements, and latency to `data/comparisons.jsonl`.
- **Password-protected LAN UI:** first-visit password setup stores a salted `scrypt` hash + random HMAC signing key in Windows Credential Manager (`CatDeskDetector.WebAuth`) and protects all dashboard, stream, and snapshot routes behind a 30-day `HttpOnly` session cookie. Pushover notifications stay strictly **text-only**.
- **Keyboard-focused ROI:** editable polygon zone in the web UI lets you target just your keyboards and exclude floor bowls, cat trees, or background rooms; monitor rectangles can stay excluded from desk motion detection without visually obscuring the feed.
- **Asymmetric Schmitt-trigger state machine:** fast ON confirmation (`enter_confirm_frames`, `enter_confidence`), patient debounced OFF (`exit_clear_seconds`, lower `stay_confidence`), and outage/pause protection.
- **Webhook-first emitter:** sends ordered JSON transitions (`cat_on_desk` / `cat_off_desk`) via isolated per-target queues with retries.

## Setup

### 1. Install dependencies
```powershell
uv sync --extra dev
```

### 2. Configure Pushover credentials (stored in Windows Credential Manager)
Create a Pushover application at https://pushover.net/apps/build, then run:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\store-pushover-token.ps1
```
Enter your Pushover user key and 30-character application API token at the hidden prompts. It validates over HTTPS and stores them under `CatDeskDetector.Pushover`.

### 3. Run the detector & web UI
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-background.ps1
```
Open `http://127.0.0.1:8787` (or `http://<your-lan-ip>:8787` / `http://<hostname>.local:8787`) to:
- Create your password on first visit (stored hashed in Windows Credential Manager)
- View the live annotated feed and drag/edit the **Desk Polygon ROI**
- Click **Log Missed Cat** if a cat hops onto the keyboards undetected
- Review saved multi-model snapshots with 1-click **Real Cat / False Positive / Missed Cat** labels
- Send a test Pushover alert and configure webhooks

## Webhook Payload Contract

```json
{
  "event": "cat_on_desk",
  "state": "cat_on_desk",
  "timestamp": "2026-01-01T12:00:00+00:00",
  "confidence": 0.87,
  "peak_confidence": 0.91,
  "duration_seconds": null,
  "zones": ["desk"],
  "model": "yolo11m",
  "source": "CatDeskDetector"
}
```
(`cat_off_desk` sets `"state": "clear"` and populates `"duration_seconds"`.)

## Tests

```powershell
uv run pytest
```

## Licensing note

This project currently uses the `ultralytics` package (`YOLO` / `RT-DETR`), which is distributed under **AGPL-3.0**. Keep that in mind if redistributing builds or switching to an MIT/Apache-2.0 inference runtime (such as ONNX Runtime with Apache-2.0 weights) later.
