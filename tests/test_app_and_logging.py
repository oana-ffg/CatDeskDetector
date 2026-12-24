"""Unit tests for notification dispatch, logger store, and FastAPI routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from cat_desk_detector.config import DetectorConfig, WebhookTarget, load_config, save_config
from cat_desk_detector.detector import Detection, ModelInferenceResult
from cat_desk_detector.engine import CatDeskEngine
from cat_desk_detector.logger_store import DetectionLoggerStore
from cat_desk_detector.notifiers import build_webhook_payload, format_pushover_message
from cat_desk_detector.state_machine import StateTransition
from cat_desk_detector.web import create_app


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = load_config(cfg_path)
    assert cfg_path.exists()
    assert cfg.port == 8787
    cfg.enter_confidence = 0.52
    cfg.webhooks.append(WebhookTarget(name="catguard", url="http://catguard.local:9000/hook"))
    save_config(cfg, cfg_path)

    reloaded = load_config(cfg_path)
    assert reloaded.enter_confidence == 0.52
    assert len(reloaded.webhooks) == 1
    assert reloaded.webhooks[0].name == "catguard"


def test_webhook_and_pushover_formatting() -> None:
    tr = StateTransition(
        event="cat_on_desk",
        timestamp_wall=1798142400.0,
        confidence=0.81,
        peak_confidence=0.81,
        duration_seconds=None,
        zones=("desk",),
    )
    payload = build_webhook_payload(tr, "yolo11m")
    assert payload["event"] == "cat_on_desk"
    assert payload["state"] == "cat_on_desk"
    assert payload["model"] == "yolo11m"
    assert payload["source"] == "CatDeskDetector"

    title, msg = format_pushover_message(tr, "yolo11m")
    assert title == "Cat on desk"
    assert "0.81" in msg


def test_logger_store_comparisons_and_scoreboard(tmp_path: Path) -> None:
    store = DetectionLoggerStore(tmp_path)
    cfg = DetectorConfig()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    det_hit = Detection(
        label="cat",
        confidence=0.75,
        bbox_norm=(0.4, 0.5, 0.6, 0.7),
        in_desk=True,
        bottom_center_inside=True,
        bottom_band_overlap=0.9,
        full_box_overlap=0.8,
        zones=("desk",),
    )
    res_a = ModelInferenceResult("yolo11m", "cuda", 15.0, (det_hit,), (), 0.75, 0.75, ("desk",))
    res_b = ModelInferenceResult("rtdetr-l", "cuda", 22.0, (), (), 0.0, 0.0, ())

    rec = store.log_comparison(
        reason="disagreement",
        motion_score=0.05,
        primary_state="cat_on_desk",
        model_results=[res_a, res_b],
        frame_bgr=frame,
        cfg=cfg,
    )
    assert rec["disagreement"] is True
    assert (store.snapshots_dir / rec["snapshot_annotated"]).exists()
    assert (store.snapshots_dir / rec["snapshot_clean"]).exists()

    store.set_label(rec["id"], "true_positive", "Cat on right keyboard")
    summary = store.compute_model_summary(enter_threshold=0.40)
    assert summary["total_comparisons"] == 1
    assert summary["labeled_count"] == 1
    assert summary["models"]["yolo11m"]["tp"] == 1
    assert summary["models"]["yolo11m"]["recall"] == 1.0
    assert summary["models"]["rtdetr-l"]["fn"] == 1
    assert summary["models"]["rtdetr-l"]["recall"] == 0.0


def test_web_api_endpoints_without_camera(tmp_path: Path) -> None:
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.auth_enabled = False
    engine.config.allowed_hosts.append("testserver")
    engine._startup_config = engine.config.model_copy(deep=True)
    app = create_app(engine, autostart=False)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CatDeskDetector" in r_home.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["state"] == "clear"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    cfg_data["exit_clear_seconds"] = 9.5
    r_put = client.put("/api/config", json=cfg_data)
    assert r_put.status_code == 200
    assert r_put.json()["exit_clear_seconds"] == 9.5
    assert r_put.json()["restart_required"] is False

    r_pause = client.post("/api/pause", json={"enabled": True})
    assert r_pause.status_code == 200
    assert r_pause.json()["paused"] is True
    assert client.get("/api/status").json()["state"] == "unknown"
