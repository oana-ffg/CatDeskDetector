"""Tests for LAN Host allowlist, first-visit password setup, signed cookie auth, revocation, rate limiting, and CSRF."""

from __future__ import annotations

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from cat_desk_detector.auth import SESSION_COOKIE_NAME, WebAuthManager
from cat_desk_detector.engine import CatDeskEngine
from cat_desk_detector.web import create_app


class _InMemoryCredStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def read(self, target: str) -> bytes | None:
        return self.blobs.get(target)

    def write(self, target: str, _username: str, payload: dict[str, object], _comment: str) -> None:
        self.blobs[target] = json.dumps(payload).encode("utf-16-le")


def _make_engine(tmp_path: Path) -> CatDeskEngine:
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.allowed_hosts.extend(["testserver", "192.0.2.10", "desk.local"])
    engine._startup_config = engine.config.model_copy(deep=True)
    return engine


def test_full_auth_lifecycle_setup_login_change_password_revoke_and_lockout(tmp_path: Path) -> None:
    cred_store = _InMemoryCredStore()
    auth = WebAuthManager(
        credential_target="Test.WebAuth",
        reader=cred_store.read,
        writer=cred_store.write,
        max_failures_per_window=3,
        window_seconds=300.0,
    )
    engine = _make_engine(tmp_path)
    (engine.store.snapshots_dir / "sample.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    app = create_app(engine, autostart=False, auth_manager=auth)
    client = TestClient(app)

    # Unauthenticated root redirects to /login; API, stream, and snapshots return 401
    assert client.get("/", follow_redirects=False).status_code == 302
    assert client.get("/api/status").status_code == 401
    assert client.get("/stream.mjpg").status_code == 401
    assert client.get("/snapshots/sample.jpg").status_code == 401
    assert client.get("/api/auth/status").json() == {
        "auth_enabled": True,
        "configured": False,
        "authenticated": False,
    }

    # Short password rejected on setup
    assert client.post("/api/auth/setup", json={"password": "short"}).status_code == 422

    # First-time setup succeeds and sets signed HttpOnly session cookie
    r_setup = client.post("/api/auth/setup", json={"password": "correct-horse-battery"})
    assert r_setup.status_code == 200
    old_token = r_setup.cookies[SESSION_COOKIE_NAME]
    assert client.get("/api/status").status_code == 200
    assert client.get("/snapshots/sample.jpg").status_code == 200

    # Reloading WebAuthManager from stored credential preserves verification
    auth_reloaded = WebAuthManager(
        credential_target="Test.WebAuth",
        reader=cred_store.read,
        writer=cred_store.write,
    )
    assert auth_reloaded.is_configured is True
    assert auth_reloaded.verify_session_token(old_token) is True

    # Second setup attempt permanently blocked (403)
    assert client.post("/api/auth/setup", json={"password": "another-password"}).status_code == 403

    # Password change rotates signing key -> old token is immediately revoked!
    r_ch = client.post(
        "/api/auth/change-password",
        json={"current_password": "correct-horse-battery", "new_password": "brand-new-password"},
    )
    assert r_ch.status_code == 200
    assert auth.verify_session_token(old_token) is False

    # Logout-all revokes current session too
    cur_token = r_ch.cookies[SESSION_COOKIE_NAME]
    assert client.post("/api/auth/logout-all").status_code == 200
    assert auth.verify_session_token(cur_token) is False
    assert client.get("/api/status").status_code == 401

    # Tampered, expired, and non-ASCII cookies return False / 401 cleanly (no 500)
    assert auth.verify_session_token(f"v1.{int(time.time()) - 10}.abc.deadbeef") is False
    assert auth.verify_session_token("v1.9999999999.héllo.deadbeef") is False
    assert auth.verify_session_token("v1.9999999999.abc.héllo") is False

    # Lone-surrogate password returns 422 cleanly (no 500)
    try:
        auth.authenticate("\ud800aaaaaaaa", "127.0.0.1")
        assert False, "Expected ValueError on lone surrogate"
    except ValueError:
        pass

    # Wrong password hits rate limit -> 429 on 4th attempt
    for _ in range(3):
        assert client.post("/api/auth/login", json={"password": "wrong-password"}).status_code == 401
    assert client.post("/api/auth/login", json={"password": "brand-new-password"}).status_code == 429


def test_security_boundaries_lan_hosts_port_origin_and_file_only_config(tmp_path: Path) -> None:
    cred_store = _InMemoryCredStore()
    auth = WebAuthManager(reader=cred_store.read, writer=cred_store.write)
    engine = _make_engine(tmp_path)
    app = create_app(engine, autostart=False, auth_manager=auth)
    client = TestClient(app)

    # LAN Host headers accepted by TrustedHostMiddleware; untrusted rejected
    assert client.get("/api/auth/status", headers={"Host": "192.0.2.10:8787"}).status_code == 200
    assert client.get("/api/auth/status", headers={"Host": "desk.local:8787"}).status_code == 200
    assert client.get("/api/auth/status", headers={"Host": "evil.example.com"}).status_code == 400

    # Cross-origin AND same-host different-port POSTs rejected with 403
    assert (
        client.post(
            "/api/auth/setup",
            json={"password": "correct-horse-battery"},
            headers={"Host": "192.0.2.10:8787", "Origin": "http://evil.example.com"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/auth/setup",
            json={"password": "correct-horse-battery"},
            headers={"Host": "192.0.2.10:8787", "Origin": "http://192.0.2.10:8765"},
        ).status_code
        == 403
    )

    # Set password and verify security-sensitive config edits are blocked over HTTP
    assert client.post("/api/auth/setup", json={"password": "correct-horse-battery"}).status_code == 200
    cfg = client.get("/api/config").json()

    assert client.put("/api/config", json=dict(cfg, auth_enabled=False)).status_code == 403
    assert client.put("/api/config", json=dict(cfg, host="127.0.0.1")).status_code == 403
    assert client.put("/api/config", json=dict(cfg, allowed_hosts=["*"])).status_code == 403

    # Path traversal / UNC weights rejected by Pydantic validation (422)
    bad_model = dict(cfg["primary_model"], weights=r"\\evil\share\pwn.pt")
    assert client.put("/api/config", json=dict(cfg, primary_model=bad_model)).status_code == 422
    bad_model2 = dict(cfg["primary_model"], weights="../evil.pt")
    assert client.put("/api/config", json=dict(cfg, primary_model=bad_model2)).status_code == 422
