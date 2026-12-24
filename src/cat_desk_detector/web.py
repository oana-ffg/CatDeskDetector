"""FastAPI server exposing password-protected live MJPEG preview, ROI/config editor, and logs."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .auth import SESSION_COOKIE_NAME, SESSION_TTL_SECONDS, WebAuthManager
from .config import DetectorConfig
from .engine import CatDeskEngine
from .logger_store import ReviewLabel


STATIC_DIR = Path(__file__).resolve().parent / "static"

_PUBLIC_PATHS = {
    "/login",
    "/api/auth/status",
    "/api/auth/setup",
    "/api/auth/login",
    "/api/auth/logout",
}


class LabelRequest(BaseModel):
    label: ReviewLabel
    note: str | None = None


class ManualCaptureRequest(BaseModel):
    label: ReviewLabel = "missed_cat"
    note: str = ""


class ToggleRequest(BaseModel):
    enabled: bool


class PasswordRequest(BaseModel):
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


def _origin_matches_host(origin: str, host_header: str) -> bool:
    """Verify Origin's host AND effective port match the request's Host header."""
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    origin_host = parsed.hostname.lower()
    origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    raw_host = host_header.strip().lower()
    if ":" in raw_host and not raw_host.endswith("]"):
        req_host, port_s = raw_host.rsplit(":", 1)
        try:
            req_port = int(port_s)
        except ValueError:
            return False
    else:
        req_host = raw_host
        req_port = 443 if parsed.scheme == "https" else 80

    return origin_host == req_host and origin_port == req_port


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def create_app(
    engine: CatDeskEngine,
    autostart: bool = True,
    auth_manager: WebAuthManager | None = None,
) -> FastAPI:
    cfg_boot = engine.get_config()
    auth_enabled = cfg_boot.auth_enabled
    auth = auth_manager
    if auth_enabled and auth is None:
        auth = WebAuthManager(credential_target=cfg_boot.auth_credential_target)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if autostart:
            engine.start()
        try:
            yield
        finally:
            if autostart:
                engine.stop()

    app = FastAPI(title="CatDeskDetector", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(cfg_boot.allowed_hosts),
    )

    @app.middleware("http")
    async def auth_and_origin_guard(request: Request, call_next):
        # Reject cross-origin or cross-port mutating requests (defense-in-depth with SameSite=Lax)
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                host_header = request.headers.get("host", "")
                if not _origin_matches_host(origin, host_header):
                    return JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403)

        if not auth_enabled or auth is None:
            return await call_next(request)

        path = request.scope.get("path", "")
        if path in _PUBLIC_PATHS:
            return await call_next(request)

        token = request.cookies.get(SESSION_COOKIE_NAME)
        if auth.verify_session_token(token):
            return await call_next(request)

        if path == "/":
            return RedirectResponse(url="/login", status_code=302)
        return JSONResponse({"detail": "Authentication required"}, status_code=401)

    @app.get("/login", response_class=HTMLResponse)
    def login_page() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "login.html").read_text(encoding="utf-8"))

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        if not auth_enabled or auth is None:
            return {"auth_enabled": False, "configured": True, "authenticated": True}
        token = request.cookies.get(SESSION_COOKIE_NAME)
        return {
            "auth_enabled": True,
            "configured": auth.is_configured,
            "authenticated": auth.verify_session_token(token),
        }

    @app.post("/api/auth/setup")
    def auth_setup(req: PasswordRequest, response: Response) -> dict[str, Any]:
        if not auth_enabled or auth is None:
            raise HTTPException(status_code=400, detail="Auth is disabled")
        try:
            token = auth.setup_password(req.password)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        _set_session_cookie(response, token)
        return {"ok": True}

    @app.post("/api/auth/login")
    def auth_login(req: PasswordRequest, request: Request, response: Response) -> dict[str, Any]:
        if not auth_enabled or auth is None:
            return {"ok": True}
        if not auth.is_configured:
            raise HTTPException(status_code=400, detail="Password not set yet; complete first-time setup.")
        try:
            token = auth.authenticate(req.password, _client_ip(request))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if token is None:
            raise HTTPException(status_code=401, detail="Invalid password")
        _set_session_cookie(response, token)
        return {"ok": True}

    @app.post("/api/auth/logout")
    def auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.post("/api/auth/logout-all")
    def auth_logout_all(response: Response) -> dict[str, Any]:
        if auth is not None:
            auth.revoke_all_sessions()
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.post("/api/auth/change-password")
    def auth_change_password(
        req: ChangePasswordRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        if not auth_enabled or auth is None:
            raise HTTPException(status_code=400, detail="Auth is disabled")
        try:
            token = auth.change_password(req.current_password, req.new_password, _client_ip(request))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        _set_session_cookie(response, token)
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return engine.get_status()

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return engine.get_config().model_dump()

    @app.put("/api/config")
    def put_config(cfg: DetectorConfig) -> dict[str, Any]:
        current = engine.get_config()
        # Security-sensitive server/auth fields must be edited locally in data/config.json, not via web UI
        if (
            cfg.auth_enabled != current.auth_enabled
            or cfg.auth_credential_target != current.auth_credential_target
            or cfg.host != current.host
            or cfg.allowed_hosts != current.allowed_hosts
        ):
            raise HTTPException(
                status_code=403,
                detail="Auth, host, and allowed_hosts settings are file-only and cannot be changed over HTTP.",
            )
        saved, restart_required = engine.update_config(cfg)
        out = saved.model_dump()
        out["restart_required"] = restart_required
        return out

    @app.post("/api/pause")
    def set_pause(req: ToggleRequest) -> dict[str, Any]:
        engine.paused = req.enabled
        return {"paused": engine.paused}

    @app.post("/api/preview-mask")
    def set_preview_mask(req: ToggleRequest) -> dict[str, Any]:
        engine.preview_mask_monitors = req.enabled
        return {"preview_mask_monitors": engine.preview_mask_monitors}

    @app.post("/api/test-pushover")
    def test_pushover() -> dict[str, Any]:
        return engine.send_test_pushover()

    @app.post("/api/manual-capture")
    def manual_capture(req: ManualCaptureRequest) -> dict[str, Any]:
        try:
            return engine.capture_manual_sample(label=req.label, note=req.note)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/events")
    def list_events(limit: int = 50) -> list[dict[str, Any]]:
        return engine.store.recent_events(limit=max(1, min(limit, 500)))

    @app.get("/api/comparisons")
    def list_comparisons(limit: int = 60) -> list[dict[str, Any]]:
        return engine.store.recent_comparisons(limit=max(1, min(limit, 500)))

    @app.get("/api/summary")
    def get_summary() -> dict[str, Any]:
        cfg = engine.get_config()
        return engine.store.compute_model_summary(enter_threshold=cfg.enter_confidence)

    @app.post("/api/comparisons/{record_id}/label")
    def label_comparison(record_id: str, req: LabelRequest) -> dict[str, Any]:
        try:
            return engine.store.set_label(record_id=record_id, label=req.label, note=req.note)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/snapshots/{filename}")
    def get_snapshot(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".jpg"):
            raise HTTPException(status_code=400, detail="Invalid snapshot filename")
        path = engine.store.snapshots_dir / safe_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/stream.mjpg")
    async def stream_mjpeg(request: Request) -> StreamingResponse:
        async def _gen():
            try:
                while not engine.is_stopping:
                    if await request.is_disconnected():
                        break
                    jpg = engine.get_annotated_jpeg()
                    if jpg is not None:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
                    await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app
