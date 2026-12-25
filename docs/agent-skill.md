# CatDeskDetector — AI Agent Setup & Control Guide

`catdesk` is a zero-GUI, machine-readable CLI designed so AI agents can install, calibrate, configure, and troubleshoot **CatDeskDetector** without computer-use, screen capture, or browser automation.

It talks to the running `CatDeskDetector.exe` tray app over a local owner-only Windows Named Pipe (`\\.\pipe\CatDeskDetector`, rejecting remote clients).

## 1. Check live status

```powershell
catdesk status --json
```

Returns JSON with `state` (`clear`, `cat_on_desk`, `unknown`), `paused`, `primary_model`, `shadow_models`, `backend` (`DirectML` or `CPU`), `effective_fps`, `lan_enabled`, `lan_urls`, `bound_addr`, `pushover_configured`, `auth_configured`, `camera`, and `errors`.

## 2. Calibrate the keyboard detection zone (zero GUI)

1. Capture a fresh full-resolution webcam frame to inspect:
   ```powershell
   catdesk snapshot --out .\desk.jpg --json
   ```
   (Add `--annotated` to render the current polygon and detections on top.)
2. Read the image, determine the normalized `[x, y]` polygon vertices (`0.0..=1.0`) outlining the keyboards/desk area, and set it:
   ```powershell
   catdesk zone set --points "[[0.13,0.48],[0.27,0.475],[0.30,0.54],[0.52,0.55],[0.79,0.60],[0.76,0.72],[0.41,0.71],[0.25,0.64],[0.125,0.59]]" --json
   ```
3. Verify the updated polygon visually:
   ```powershell
   catdesk snapshot --out .\desk-annotated.jpg --annotated --json
   ```

## 3. Configure Pushover alerts (secrets via stdin only)

Never pass tokens or passwords as CLI arguments. Pipe JSON on stdin:

```powershell
'{"user_key":"<30-char-user-key>","application_token":"<30-char-app-token>"}' | catdesk pushover set --from-stdin --json
catdesk pushover test --json
```

If a user key is already stored in Windows Credential Manager, `"user_key":""` keeps the existing user key and updates only `application_token`.

## 4. Configure webhooks (CatGuard HMAC-SHA256 or generic JSON)

```powershell
# CatGuard (HMAC-SHA256 with 300s lease refreshed every 120s while cat is on desk)
"<shared-secret>" | catdesk webhook add --name mac-catguard --url http://<host>:38471 --kind catguard --source-id cat-desk-detector --ttl-seconds 300 --secret-stdin --json
catdesk webhook test mac-catguard --json

# Generic JSON POST webhook
catdesk webhook add --name my-hook --url http://<host>:9000/cat --kind generic --json

# List or remove
catdesk webhook list --json
catdesk webhook remove mac-catguard --json
```

## 5. LAN server & web login password

```powershell
# Toggle LAN server live (binds 0.0.0.0 when on, 127.0.0.1 when off)
catdesk lan on --json
catdesk lan off --json
catdesk lan status --json

# Manage web login password (stored salted scrypt in Windows Credential Manager)
catdesk auth status --json
"<new-password>" | catdesk auth set-password --password-stdin --json
catdesk auth logout-all --json
catdesk auth reset-password --json
```

## 6. Pause, autostart, updates, issue reports & lifecycle

```powershell
catdesk pause --json
catdesk resume --json
catdesk autostart on --json
catdesk autostart off --json
catdesk update check --json
catdesk report-issue --summary "Short title" --message "Steps to reproduce..." --json
# Add --no-logs to omit allowlisted diagnostics

catdesk open --json     # Show the desktop tray window
catdesk start --json    # Launch CatDeskDetector.exe detached
catdesk stop --json     # Gracefully shut down the running tray app
```

> **Windows agent note:** When launching `CatDeskDetector.exe` from an ephemeral agent shell inside a Windows Job Object, spawn it via WMI `Win32_Process.Create` so it outlives the shell session.
