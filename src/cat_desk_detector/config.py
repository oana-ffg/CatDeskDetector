"""Configuration schema and persistence for CatDeskDetector."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


PointNorm = tuple[float, float]
_SAFE_WEIGHTS_RE = re.compile(r"^[A-Za-z0-9._-]+\.(?:pt|onnx)$")


def _validate_polygon_points(points: list[PointNorm]) -> list[PointNorm]:
    if len(points) < 3:
        raise ValueError("Polygon must have at least 3 vertices.")
    for idx, (x, y) in enumerate(points):
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Polygon vertex {idx} ({x}, {y}) must be normalized within [0.0, 1.0]."
            )
    return points


class RectNorm(BaseModel):
    """Normalized rectangle [0.0, 1.0] in full-frame coordinates with x1 < x2 and y1 < y2."""

    name: str
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "RectNorm":
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError(
                f"RectNorm '{self.name}' requires x1 < x2 and y1 < y2 "
                f"(got ({self.x1}, {self.y1})..({self.x2}, {self.y2}))."
            )
        return self


class ZoneConfig(BaseModel):
    """Named normalized polygon zone in full-frame coordinates."""

    name: str
    points: list[PointNorm] = Field(min_length=3)

    @field_validator("points")
    @classmethod
    def _check_points(cls, v: list[PointNorm]) -> list[PointNorm]:
        return _validate_polygon_points(v)


class WebhookTarget(BaseModel):
    """HTTP webhook destination for future integrations (CatGuard, Windows locker, Zigbee)."""

    name: str
    url: str
    enabled: bool = True
    timeout_seconds: float = Field(default=3.0, gt=0.1, le=30.0)
    events: list[Literal["cat_on_desk", "cat_off_desk"]] = Field(
        default_factory=lambda: ["cat_on_desk", "cat_off_desk"]
    )


class ModelSpec(BaseModel):
    """Configuration for a single local vision model."""

    name: str
    weights: str
    device: Literal["cuda", "cpu"] = "cuda"
    imgsz: int = Field(default=640, ge=320, le=1280)
    min_confidence: float = Field(default=0.15, ge=0.05, le=0.95)

    @field_validator("weights")
    @classmethod
    def _validate_weights_filename(cls, v: str) -> str:
        if "/" in v or "\\" in v or ".." in v or not _SAFE_WEIGHTS_RE.match(v):
            raise ValueError(
                f"Model weights '{v}' must be a plain .pt or .onnx filename inside models/."
            )
        return v


class ShadowModelSpec(ModelSpec):
    """Shadow model configuration (may be individually enabled/disabled)."""

    enabled: bool = True


def default_desk_polygon() -> list[PointNorm]:
    """Default keyboard-area polygon ROI (customize via the web UI polygon editor)."""
    return [
        (0.13, 0.48),
        (0.27, 0.475),
        (0.30, 0.54),
        (0.52, 0.55),
        (0.79, 0.60),
        (0.76, 0.72),
        (0.41, 0.71),
        (0.25, 0.64),
        (0.125, 0.59),
    ]


def default_privacy_masks() -> list[RectNorm]:
    """Monitor regions excluded from desk motion detection (and optionally masked visually)."""
    return [
        RectNorm(name="laptop_screen", x1=0.10, y1=0.27, x2=0.25, y2=0.45),
        RectNorm(name="left_monitor", x1=0.24, y1=0.12, x2=0.56, y2=0.46),
        RectNorm(name="right_monitor", x1=0.57, y1=0.16, x2=0.88, y2=0.55),
    ]


def default_inference_crop() -> RectNorm:
    """Desk + floor-context crop fed into local models."""
    return RectNorm(name="desk_band", x1=0.04, y1=0.24, x2=1.0, y2=0.98)


def _detect_local_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        return None
    return None


def default_allowed_hosts() -> list[str]:
    """Build TrustedHost allowlist dynamically from localhost, machine hostname, and primary LAN IP."""
    hosts = ["127.0.0.1", "localhost"]
    try:
        host = socket.gethostname().strip().lower()
        if host:
            for candidate in (host, f"{host}.local"):
                if candidate not in hosts:
                    hosts.append(candidate)
    except OSError:
        pass
    lan_ip = _detect_local_lan_ip()
    if lan_ip and lan_ip not in hosts:
        hosts.append(lan_ip)
    return hosts


class DetectorConfig(BaseModel):
    """Top-level application configuration."""

    # Camera settings
    camera_index: int = Field(default=0, ge=0)
    camera_width: int = Field(default=1920, ge=320)
    camera_height: int = Field(default=1080, ge=240)
    target_fps: float = Field(default=4.0, gt=0.2, le=30.0)

    # Spatial regions
    desk_polygon: list[PointNorm] = Field(default_factory=default_desk_polygon, min_length=3)
    extra_zones: list[ZoneConfig] = Field(default_factory=list)
    inference_crop: RectNorm = Field(default_factory=default_inference_crop)
    use_inference_crop: bool = True
    # Monitor rects exclude screen changes from desk motion; visual black-out is optional (off by default)
    privacy_masks: list[RectNorm] = Field(default_factory=default_privacy_masks)
    mask_monitors: bool = False

    # Low-light contrast enhancement (optional A/B tuning)
    enhance_low_light: bool = False

    # Models: primary drives live alerts; shadow models run on motion/candidate frames for comparison
    primary_model: ModelSpec = Field(
        default_factory=lambda: ModelSpec(
            name="yolo11m",
            weights="yolo11m.pt",
            device="cuda",
            imgsz=640,
            min_confidence=0.15,
        )
    )
    shadow_models: list[ShadowModelSpec] = Field(
        default_factory=lambda: [
            ShadowModelSpec(
                name="yolo11m-seg",
                weights="yolo11m-seg.pt",
                device="cuda",
                imgsz=640,
                min_confidence=0.15,
                enabled=True,
            ),
            ShadowModelSpec(
                name="rtdetr-l",
                weights="rtdetr-l.pt",
                device="cuda",
                imgsz=640,
                min_confidence=0.15,
                enabled=True,
            ),
        ]
    )

    # Desk overlap & state machine (asymmetric Schmitt trigger: fast ON, debounced OFF)
    enter_confidence: float = Field(default=0.40, ge=0.05, le=0.95)
    stay_confidence: float = Field(default=0.22, ge=0.05, le=0.95)
    enter_confirm_frames: int = Field(default=2, ge=1, le=20)
    exit_clear_seconds: float = Field(default=6.0, ge=0.5, le=120.0)
    min_desk_overlap: float = Field(default=0.15, ge=0.01, le=1.0)

    # Shadow evaluation & snapshot retention tuning
    shadow_eval_min_interval_seconds: float = Field(default=2.0, ge=0.5, le=60.0)
    motion_threshold: float = Field(default=0.012, ge=0.001, le=0.5)
    snapshot_cooldown_seconds: float = Field(default=30.0, ge=1.0, le=600.0)
    disagreement_cooldown_seconds: float = Field(default=20.0, ge=1.0, le=600.0)
    steady_cat_heartbeat_seconds: float = Field(default=300.0, ge=30.0, le=3600.0)
    max_unlabeled_snapshots: int = Field(default=1500, ge=50, le=20000)

    # Notifications
    pushover_enabled: bool = True
    pushover_credential_target: str = "CatDeskDetector.Pushover"
    pushover_priority_on: int = Field(default=0, ge=-2, le=1)
    pushover_priority_off: int = Field(default=-1, ge=-2, le=1)
    webhooks: list[WebhookTarget] = Field(default_factory=list)

    # Server & LAN web login
    host: str = "0.0.0.0"
    port: int = Field(default=8787, ge=1024, le=65535)
    allowed_hosts: list[str] = Field(default_factory=default_allowed_hosts, min_length=1)
    auth_enabled: bool = True
    auth_credential_target: str = "CatDeskDetector.WebAuth"

    @field_validator("desk_polygon")
    @classmethod
    def _check_desk_polygon(cls, v: list[PointNorm]) -> list[PointNorm]:
        return _validate_polygon_points(v)


def load_config(path: Path) -> DetectorConfig:
    """Load config from JSON file, creating defaults if it does not exist yet."""
    if not path.exists():
        cfg = DetectorConfig()
        save_config(cfg, path)
        return cfg
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DetectorConfig.model_validate(raw)


def save_config(cfg: DetectorConfig, path: Path) -> None:
    """Atomically persist config JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
