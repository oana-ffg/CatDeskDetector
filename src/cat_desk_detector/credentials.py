"""Windows Credential Manager read/write helpers for Pushover & WebAuth secrets."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import re


_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168
_PUSHOVER_ID_RE = re.compile(r"^[A-Za-z0-9]{30}$")


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


@dataclass(frozen=True)
class PushoverCredentials:
    """In-memory Pushover credentials (never repr/log secret values)."""

    user_key: str
    application_token: str

    def __repr__(self) -> str:
        return "PushoverCredentials(user_key=***, application_token=***)"


class CredentialError(RuntimeError):
    """Raised when required Windows Credential Manager entries are missing or invalid."""


def _get_advapi32():
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.CredReadW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
    ]
    advapi32.CredReadW.restype = wintypes.BOOL
    advapi32.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
    advapi32.CredWriteW.restype = wintypes.BOOL
    advapi32.CredFree.argtypes = [ctypes.c_void_p]
    advapi32.CredFree.restype = None
    return advapi32


def read_generic_secret_bytes(target_name: str) -> bytes | None:
    """Read raw UTF-16LE bytes from a Windows Generic Credential, or None if not found."""
    advapi32 = _get_advapi32()
    cred_ptr = ctypes.POINTER(_CREDENTIALW)()
    ok = advapi32.CredReadW(target_name, _CRED_TYPE_GENERIC, 0, ctypes.byref(cred_ptr))
    if not ok:
        err = ctypes.get_last_error()
        if err == _ERROR_NOT_FOUND:
            return None
        raise CredentialError(f"CredReadW failed for '{target_name}' with Win32 error {err}.")
    try:
        cred = cred_ptr.contents
        size = int(cred.CredentialBlobSize)
        return bytes(cred.CredentialBlob[:size])
    finally:
        advapi32.CredFree(cred_ptr)


def write_generic_secret_json(
    target_name: str,
    username: str,
    payload: dict[str, object],
    comment: str = "CatDeskDetector secret",
) -> None:
    """Persist a JSON dict as a Windows Generic Credential (UTF-16LE)."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-16-le")
    if len(raw) > 2560:
        raise CredentialError("Credential payload exceeds Windows generic credential limit (2560 bytes).")
    buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    cred = _CREDENTIALW(
        Flags=0,
        Type=_CRED_TYPE_GENERIC,
        TargetName=target_name,
        Comment=comment,
        CredentialBlobSize=len(raw),
        CredentialBlob=buf,
        Persist=_CRED_PERSIST_LOCAL_MACHINE,
        AttributeCount=0,
        Attributes=None,
        TargetAlias=None,
        UserName=username,
    )
    advapi32 = _get_advapi32()
    if not advapi32.CredWriteW(ctypes.byref(cred), 0):
        err = ctypes.get_last_error()
        raise CredentialError(f"CredWriteW failed for '{target_name}' with Win32 error {err}.")


def parse_pushover_blob(raw_bytes: bytes, target_name: str) -> PushoverCredentials:
    """Decode and validate raw UTF-16LE credential bytes into PushoverCredentials."""
    try:
        text = raw_bytes.decode("utf-16-le")
    except UnicodeDecodeError as exc:
        raise CredentialError(
            f"Stored credential '{target_name}' is not valid UTF-16LE text."
        ) from exc

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CredentialError(
            f"Stored credential '{target_name}' is not valid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise CredentialError(
            f"Stored credential '{target_name}' must be a JSON object."
        )

    user_key = str(parsed.get("userKey", ""))
    app_token = str(parsed.get("applicationToken", ""))
    if not _PUSHOVER_ID_RE.match(user_key) or not _PUSHOVER_ID_RE.match(app_token):
        raise CredentialError(
            f"Stored credential '{target_name}' does not contain valid 30-char Pushover keys."
        )

    return PushoverCredentials(user_key=user_key, application_token=app_token)


def read_pushover_credentials(target_name: str = "CatDeskDetector.Pushover") -> PushoverCredentials:
    """Read a JSON Pushover credential blob from Windows Credential Manager."""
    raw_bytes = read_generic_secret_bytes(target_name)
    if raw_bytes is None:
        raise CredentialError(
            f"Windows Credential Manager target '{target_name}' was not found."
        )
    return parse_pushover_blob(raw_bytes, target_name)
