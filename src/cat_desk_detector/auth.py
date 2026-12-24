"""Password login & signed session cookie auth backed by Windows Credential Manager."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import secrets
import threading
import time
from typing import Callable

from .credentials import (
    CredentialError,
    read_generic_secret_bytes,
    write_generic_secret_json,
)


SESSION_COOKIE_NAME = "catdesk_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days
MIN_PASSWORD_LENGTH = 8


@dataclass(frozen=True)
class StoredAuthRecord:
    """Salted scrypt password hash + HMAC session signing key (never plaintext password)."""

    salt_b64: str
    hash_b64: str
    signing_key_b64: str


def _encode_password_utf8(password: str) -> bytes:
    try:
        return password.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Password contains invalid Unicode characters.") from exc


def hash_password(password: str, salt: bytes) -> bytes:
    raw = _encode_password_utf8(password)
    return hashlib.scrypt(
        raw,
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )


class WebAuthManager:
    """Handles first-visit password setup, scrypt verification, session revocation, and rate limiting."""

    def __init__(
        self,
        credential_target: str = "CatDeskDetector.WebAuth",
        reader: Callable[[str], bytes | None] = read_generic_secret_bytes,
        writer: Callable[[str, str, dict[str, object], str], None] = write_generic_secret_json,
        max_failures_per_window: int = 10,
        window_seconds: float = 300.0,
    ) -> None:
        self._target = credential_target
        self._reader = reader
        self._writer = writer
        self._max_failures = max_failures_per_window
        self._window_seconds = window_seconds

        self._lock = threading.Lock()
        self._record: StoredAuthRecord | None = self._load_record()
        self._failures_by_ip: dict[str, deque[float]] = {}

    def _load_record(self) -> StoredAuthRecord | None:
        raw = self._reader(self._target)
        if raw is None:
            return None
        try:
            parsed = json.loads(raw.decode("utf-16-le"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CredentialError(f"Stored WebAuth credential '{self._target}' is corrupt.") from exc
        if not isinstance(parsed, dict):
            raise CredentialError(f"Stored WebAuth credential '{self._target}' must be a JSON object.")
        salt_b64 = str(parsed.get("salt", ""))
        hash_b64 = str(parsed.get("hash", ""))
        key_b64 = str(parsed.get("signingKey", ""))
        if not salt_b64 or not hash_b64 or not key_b64:
            raise CredentialError(f"Stored WebAuth credential '{self._target}' is missing required fields.")
        return StoredAuthRecord(salt_b64=salt_b64, hash_b64=hash_b64, signing_key_b64=key_b64)

    def _persist_record_unlocked(self, record: StoredAuthRecord) -> None:
        self._writer(
            self._target,
            "CatDeskDetector WebAuth",
            {
                "version": 1,
                "salt": record.salt_b64,
                "hash": record.hash_b64,
                "signingKey": record.signing_key_b64,
            },
            "Salted scrypt web login hash & session key for CatDeskDetector",
        )
        self._record = record

    @property
    def is_configured(self) -> bool:
        with self._lock:
            return self._record is not None

    def setup_password(self, password: str) -> str:
        """One-time password creation on first visit; returns a signed session token."""
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
        _encode_password_utf8(password)
        with self._lock:
            if self._record is not None:
                raise PermissionError("Password is already configured.")
            salt = secrets.token_bytes(16)
            digest = hash_password(password, salt)
            signing_key = secrets.token_bytes(32)
            record = StoredAuthRecord(
                salt_b64=base64.b64encode(salt).decode("ascii"),
                hash_b64=base64.b64encode(digest).decode("ascii"),
                signing_key_b64=base64.b64encode(signing_key).decode("ascii"),
            )
            self._persist_record_unlocked(record)
            return self._issue_token_unlocked(record)

    def change_password(self, current_password: str, new_password: str, client_ip: str) -> str:
        """Verify current password, store new scrypt hash, and rotate signing key (revokes old sessions)."""
        if len(new_password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"New password must be at least {MIN_PASSWORD_LENGTH} characters.")
        _encode_password_utf8(new_password)
        if self.authenticate(current_password, client_ip) is None:
            raise PermissionError("Current password is incorrect.")
        with self._lock:
            salt = secrets.token_bytes(16)
            digest = hash_password(new_password, salt)
            signing_key = secrets.token_bytes(32)
            record = StoredAuthRecord(
                salt_b64=base64.b64encode(salt).decode("ascii"),
                hash_b64=base64.b64encode(digest).decode("ascii"),
                signing_key_b64=base64.b64encode(signing_key).decode("ascii"),
            )
            self._persist_record_unlocked(record)
            return self._issue_token_unlocked(record)

    def revoke_all_sessions(self) -> None:
        """Rotate signing key so every existing session cookie is immediately invalidated."""
        with self._lock:
            if self._record is None:
                return
            new_key = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
            updated = StoredAuthRecord(
                salt_b64=self._record.salt_b64,
                hash_b64=self._record.hash_b64,
                signing_key_b64=new_key,
            )
            self._persist_record_unlocked(updated)

    def _prune_failures(self, client_ip: str, now: float) -> deque[float]:
        q = self._failures_by_ip.setdefault(client_ip, deque())
        cutoff = now - self._window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def authenticate(self, password: str, client_ip: str) -> str | None:
        """Verify password with constant-time compare & atomic pre-hash rate limiting."""
        _encode_password_utf8(password)
        now = time.monotonic()
        with self._lock:
            q = self._prune_failures(client_ip, now)
            if len(q) >= self._max_failures:
                raise PermissionError("Too many failed login attempts. Try again in a few minutes.")
            record = self._record
            if record is None:
                return None
            # Reserve attempt BEFORE hashing so concurrent threads cannot bypass the limit
            q.append(now)

        salt = base64.b64decode(record.salt_b64)
        expected = base64.b64decode(record.hash_b64)
        actual = hash_password(password, salt)

        if hmac.compare_digest(actual, expected):
            with self._lock:
                self._failures_by_ip.pop(client_ip, None)
                return self._issue_token_unlocked(record)

        return None

    def _issue_token_unlocked(self, record: StoredAuthRecord) -> str:
        exp = int(time.time()) + SESSION_TTL_SECONDS
        nonce = secrets.token_hex(12)
        payload = f"v1.{exp}.{nonce}"
        key = base64.b64decode(record.signing_key_b64)
        sig = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_token(self, token: str | None) -> bool:
        if not token or not token.isascii():
            return False
        with self._lock:
            record = self._record
        if record is None:
            return False
        parts = token.split(".")
        if len(parts) != 4 or parts[0] != "v1":
            return False
        try:
            exp = int(parts[1])
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        payload = f"{parts[0]}.{parts[1]}.{parts[2]}"
        key = base64.b64decode(record.signing_key_b64)
        expected_sig = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(parts[3], expected_sig)
