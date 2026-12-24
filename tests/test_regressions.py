"""Regression tests verifying all findings from the cross-provider code review & re-review."""

from __future__ import annotations

from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
from ultralytics import settings as ultralytics_settings

from cat_desk_detector.config import DetectorConfig, WebhookTarget
from cat_desk_detector.credentials import CredentialError, parse_pushover_blob
from cat_desk_detector.detector import ModelInferenceResult, disable_ultralytics_analytics
from cat_desk_detector.engine import CatDeskEngine, _compute_max_frame_gap
from cat_desk_detector.logger_store import DetectionLoggerStore
from cat_desk_detector.notifiers import DeliveryResult, NotificationDispatcher
from cat_desk_detector.state_machine import DeskPresenceStateMachine, StateTransition
from cat_desk_detector.web import create_app


class _FakeCamera:
    """Deterministic fake camera for testing outage, staleness, and engine recovery."""

    def __init__(self, frame: np.ndarray | None = None, stale_s: float = 0.0):
        self._frame = frame
        self._mono = time.monotonic() if frame is not None else None
        self._stale_s = stale_s
        self.status = {
            "connected": frame is not None and stale_s < 5.0,
            "thread_alive": True,
            "last_error": None if stale_s < 5.0 else "stalled",
            "stale_seconds": stale_s,
            "aspect_mismatch": False,
        }

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_latest(self):
        return self._frame, self._mono

    def frame_stale_seconds(self, _now_mono=None) -> float:
        return self._stale_s


class _FakeModel:
    def __init__(self, name: str, conf: float = 0.0, raise_exc: Exception | None = None):
        self.spec = type("Spec", (), {"name": name})()
        self.conf = conf
        self.raise_exc = raise_exc

    def predict(self, _frame, _cfg, _desk_mask=None, _extra_masks=None) -> ModelInferenceResult:
        if self.raise_exc is not None:
            raise self.raise_exc
        return ModelInferenceResult(
            model_name=self.spec.name,
            device="cpu",
            latency_ms=1.0,
            cat_detections=(),
            other_detections=(),
            max_desk_cat_conf=self.conf,
            max_any_cat_conf=self.conf,
            active_zones=("desk",) if self.conf > 0 else (),
        )


def test_reg1_detection_thread_survives_unexpected_exception(tmp_path: Path) -> None:
    """Regression #1: non-predict exception inside detection loop must not silently kill thread."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = False
    engine.config.target_fps = 20.0
    bad_cam = _FakeCamera(frame=np.array([]), stale_s=0.0)
    engine.camera = bad_cam  # type: ignore[assignment]
    engine.primary_model = _FakeModel("fake_primary", 0.0)  # type: ignore[assignment]
    engine._models_loaded = True

    engine.start()
    try:
        time.sleep(0.3)
        st = engine.get_status()
        assert st["threads"]["main_alive"] is True
        assert st["errors"]["engine"] is not None
        assert st["state"] == "unknown"
    finally:
        engine.stop()


def test_reg2_hung_camera_alerts_on_frame_staleness(tmp_path: Path) -> None:
    """Regression #2: hung camera with stale frame age triggers alert and unknown state."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = True
    engine.camera = _FakeCamera(frame=None, stale_s=45.0)  # type: ignore[assignment]
    engine.primary_model = _FakeModel("fake_primary", 0.0)  # type: ignore[assignment]
    engine._models_loaded = True

    alerts: list[str] = []
    engine.notifier.send_system_error_alert = lambda cfg, error_key, message: alerts.append(error_key) or True  # type: ignore[method-assign]

    engine.start()
    try:
        time.sleep(0.25)
        assert "camera_stale" in alerts
        assert engine.get_status()["state"] == "unknown"
    finally:
        engine.stop()


def test_reg3_disk_full_still_enqueues_alert_and_keeps_storage_error(tmp_path: Path) -> None:
    """Regression #3: log_transition failure must NEVER drop notification delivery or hide error."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = True
    engine.primary_model = _FakeModel("primary", conf=0.85)  # type: ignore[assignment]
    engine._models_loaded = True

    enqueued: list[str] = []
    alerts: list[str] = []
    engine.notifier.enqueue_transition = lambda event_id, cfg, transition, model_name: enqueued.append(transition.event)  # type: ignore[method-assign]
    engine.notifier.send_system_error_alert = lambda cfg, error_key, message: alerts.append(error_key) or True  # type: ignore[method-assign]
    engine.store.log_transition = lambda **kwargs: (_ for _ in ()).throw(OSError("disk full"))  # type: ignore[method-assign]

    tr = StateTransition("cat_on_desk", time.time(), 0.85, 0.85, None, ("desk",))
    primary_res = engine.primary_model.predict(None, engine.config)  # type: ignore[union-attr]
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    engine._handle_transition(engine.config, tr, primary_res, frame, 0.1)

    assert enqueued == ["cat_on_desk"]
    assert "storage_transition_log" in alerts
    assert "disk full" in (engine.get_status()["errors"]["storage"] or "")
    # Delivery log success must NOT clear the transition_log storage error
    engine._record_delivery_safe("e1", DeliveryResult("webhook", "h", True, "ok", 200))
    assert "disk full" in (engine.get_status()["errors"]["storage"] or "")


def test_reg3_shadow_failure_preserves_transition_and_recovers(tmp_path: Path) -> None:
    """Regression #3 & #19: shadow failure isolates from transition and clears with recovery alert."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = True
    engine.primary_model = _FakeModel("primary", conf=0.85)  # type: ignore[assignment]
    shadow = _FakeModel("flaky_shadow", raise_exc=RuntimeError("CUDA OOM"))
    engine.shadow_models = [shadow]  # type: ignore[assignment]
    engine._models_loaded = True

    alerts: list[str] = []
    recoveries: list[str] = []
    engine.notifier.enqueue_transition = lambda *a, **kw: None  # type: ignore[method-assign]
    engine.notifier.send_system_error_alert = lambda cfg, error_key, message: alerts.append(error_key) or True  # type: ignore[method-assign]
    engine.notifier.clear_system_error_alert = lambda cfg, error_key, recovery_message: recoveries.append(error_key) or True  # type: ignore[method-assign]

    engine._shadow_thread = threading.Thread(target=engine._shadow_worker_loop, daemon=True)
    engine._shadow_thread.start()
    try:
        tr = StateTransition("cat_on_desk", time.time(), 0.85, 0.85, None, ("desk",))
        primary_res = engine.primary_model.predict(None, engine.config)  # type: ignore[union-attr]
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        engine._handle_transition(engine.config, tr, primary_res, frame, 0.1)
        time.sleep(0.25)

        assert len(engine.store.recent_events()) == 1
        assert "flaky_shadow" in engine.get_status()["errors"]["shadow"]
        assert "shadow_flaky_shadow" in alerts

        # Now shadow recovers on next job
        shadow.raise_exc = None
        engine._handle_transition(engine.config, tr, primary_res, frame, 0.1)
        time.sleep(0.25)
        assert "flaky_shadow" not in engine.get_status()["errors"]["shadow"]
        assert "shadow_flaky_shadow" in recoveries
    finally:
        engine.stop()


def test_reg4_tiered_pruning_protects_transitions_and_newest_snapshot(tmp_path: Path) -> None:
    """Regression #4: transitions & disagreements survive routine flood, and newest snapshot is never self-deleted."""
    store = DetectionLoggerStore(tmp_path)
    cfg = DetectorConfig(max_unlabeled_snapshots=50)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    res = ModelInferenceResult("yolo11m", "cpu", 10.0, (), (), 0.5, 0.5, ("desk",))

    tr_rec = store.log_comparison("cat_on_desk", 0.2, "cat_on_desk", [res], frame, cfg)
    dis_rec = store.log_comparison("disagreement", 0.2, "cat_on_desk", [res], frame, cfg)
    last_routine = None
    for _ in range(60):
        last_routine = store.log_comparison("steady_heartbeat", 0.1, "cat_on_desk", [res], frame, cfg)

    assert (store.snapshots_dir / tr_rec["snapshot_annotated"]).exists()
    assert (store.snapshots_dir / dis_rec["snapshot_annotated"]).exists()
    assert last_routine is not None and (store.snapshots_dir / last_routine["snapshot_annotated"]).exists()


def test_reg6_per_target_webhook_isolation_and_accurate_attempt_count(monkeypatch) -> None:
    """Regression #6: dead webhook never blocks healthy webhook; 4xx reports attempts=1."""
    healthy_times: list[tuple[str, float]] = []
    dispatcher = NotificationDispatcher(max_attempts=3, retry_delays=(0.01, 0.01))

    def fake_send_webhook(target, payload):
        if target.name == "dead_hook":
            time.sleep(0.4)
            return DeliveryResult("webhook", target.name, False, "timeout", attempts=3)
        healthy_times.append((payload["event"], time.monotonic()))
        return DeliveryResult("webhook", target.name, True, "ok", 200, attempts=1)

    dispatcher.send_webhook = fake_send_webhook  # type: ignore[method-assign]
    cfg = DetectorConfig(
        pushover_enabled=False,
        webhooks=[
            WebhookTarget(name="dead_hook", url="http://127.0.0.1:1/dead"),
            WebhookTarget(name="healthy_hook", url="http://127.0.0.1:1/ok"),
        ],
    )
    t0 = time.monotonic()
    t1 = StateTransition("cat_on_desk", time.time(), 0.8, 0.8, None, ("desk",))
    t2 = StateTransition("cat_off_desk", time.time() + 1, 0.0, 0.8, 1.0, ("desk",))
    try:
        dispatcher.enqueue_transition("e1", cfg, t1, "yolo11m")
        dispatcher.enqueue_transition("e2", cfg, t2, "yolo11m")
        deadline = time.monotonic() + 2.0
        while len(healthy_times) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [ev for ev, _ in healthy_times] == ["cat_on_desk", "cat_off_desk"]
        # Healthy hook must finish well before dead_hook's 0.4s stall
        assert (healthy_times[1][1] - t0) < 0.25
    finally:
        dispatcher.stop()

    # Check exact attempts=1 on HTTP 400
    d2 = NotificationDispatcher(max_attempts=3, retry_delays=(0.01, 0.01))

    class _FakeResp:
        status_code = 400
        text = "bad request"

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    res400 = d2.send_webhook(WebhookTarget(name="h", url="http://127.0.0.1/h"), {"event": "cat_on_desk"})
    assert res400.ok is False
    assert res400.attempts == 1


def test_reg8_mjpeg_stream_exits_cleanly_on_engine_stop(tmp_path: Path) -> None:
    """Regression #8: MJPEG async stream terminates immediately when engine stops."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.auth_enabled = False
    engine.config.allowed_hosts.append("testserver")
    app = create_app(engine, autostart=False)
    client = TestClient(app)

    engine._stop_event.set()
    with client.stream("GET", "/stream.mjpg") as resp:
        assert resp.status_code == 200
        assert list(resp.iter_bytes()) == []


def test_reg9_aspect_mismatch_blocked_in_snapshot_and_preview(tmp_path: Path) -> None:
    """Regression #9: a 4:3 frame is refused in save_snapshot AND blocked in live preview."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    frame_4_3 = np.full((480, 640, 3), 200, dtype=np.uint8)
    engine._latest_frame = frame_4_3

    with pytest.raises(RuntimeError, match="aspect ratio"):
        engine.store.save_snapshot("abcdef1234", frame_4_3, engine.config, [])

    # Preview returns a dark blocked-warning JPEG (not the bright 200-intensity unaligned frame)
    jpg = engine.get_annotated_jpeg()
    assert jpg is not None
    import cv2

    decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert float(decoded.mean()) < 40.0


def test_reg10_ultralytics_analytics_disabled() -> None:
    """Regression #10: Ultralytics telemetry sync is disabled."""
    disable_ultralytics_analytics()
    assert ultralytics_settings["sync"] is False


def test_reg13_low_fps_and_outage_duration_exclusion() -> None:
    """Regression #13: low FPS adapts max_frame_gap_seconds; outage duration excluded from cat_off_desk."""
    gap = _compute_max_frame_gap(0.3)
    assert gap > 4.0

    sm = DeskPresenceStateMachine(
        enter_confidence=0.40,
        stay_confidence=0.22,
        enter_confirm_frames=2,
        exit_clear_seconds=6.0,
        max_frame_gap_seconds=gap,
    )
    # 0.3 FPS -> 3.33s between frames -> must still trigger cat_on_desk!
    assert sm.step(now_mono=0.0, max_desk_cat_conf=0.80) is None
    tr_on = sm.step(now_mono=3.33, max_desk_cat_conf=0.80)
    assert tr_on is not None and tr_on.event == "cat_on_desk"

    # Simulate 10-hour outage (36,000s)
    sm.mark_unknown()
    assert sm.step(now_mono=36003.33, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=36006.66, max_desk_cat_conf=0.0) is None
    tr_off = sm.step(now_mono=36009.99, max_desk_cat_conf=0.0)
    assert tr_off is not None and tr_off.event == "cat_off_desk"
    # Duration excludes the 36,000s unmonitored outage!
    assert tr_off.duration_seconds is not None and tr_off.duration_seconds < 20.0


def test_reg9_11_15_16_23_config_privacy_trusted_host_notes_and_404(tmp_path: Path) -> None:
    """Regressions #9, #11, #15, #16, #23 + relabeling note preservation + stale manual capture."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.auth_enabled = False
    engine.config.allowed_hosts.append("testserver")
    engine._startup_config = engine.config.model_copy(deep=True)
    engine._loaded_primary_name = "yolo11m"
    app = create_app(engine, autostart=False)
    client = TestClient(app)

    assert client.get("/api/status", headers={"Host": "evil.example.com"}).status_code == 400

    cfg = client.get("/api/config").json()

    # Reversed privacy mask rejected
    bad_mask_cfg = dict(cfg, privacy_masks=[{"name": "rev", "x1": 0.8, "y1": 0.2, "x2": 0.2, "y2": 0.6}])
    assert client.put("/api/config", json=bad_mask_cfg).status_code == 422

    # Empty desk polygon rejected without corrupting saved config
    assert client.put("/api/config", json=dict(cfg, desk_polygon=[])).status_code == 422
    assert len(engine.get_config().desk_polygon) >= 3

    # Port change sets restart_required=True; reverting clears restart_required=False
    r_port = client.put("/api/config", json=dict(cfg, port=8790))
    assert r_port.status_code == 200 and r_port.json()["restart_required"] is True
    r_revert = client.put("/api/config", json=cfg)
    assert r_revert.status_code == 200 and r_revert.json()["restart_required"] is False

    # Unknown comparison ID returns 404
    assert client.post("/api/comparisons/doesnotexist/label", json={"label": "true_positive"}).status_code == 404

    # Relabeling without note preserves existing note
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    rec = engine.store.log_comparison(
        "manual_missed_cat", 0.1, "clear", [], frame, engine.config, initial_label="missed_cat", note="Cat tail"
    )
    r_relabel = client.post(f"/api/comparisons/{rec['id']}/label", json={"label": "true_positive"})
    assert r_relabel.status_code == 200
    assert r_relabel.json()["note"] == "Cat tail"

    # Stale camera blocks manual capture
    engine.camera = _FakeCamera(frame=frame, stale_s=60.0)  # type: ignore[assignment]
    engine._latest_frame = frame
    assert client.post("/api/manual-capture", json={"label": "missed_cat"}).status_code == 503


def test_reg17_malformed_credential_blobs_raise_credential_error() -> None:
    """Regression #17: malformed UTF-16 or non-object JSON raises CredentialError."""
    with pytest.raises(CredentialError):
        parse_pushover_blob(b"\xff", "test")
    with pytest.raises(CredentialError):
        parse_pushover_blob("[1, 2, 3]".encode("utf-16-le"), "test")


def test_reg19_camera_flap_damping_prevents_pushover_spam() -> None:
    """Regression #19: rapid camera flaps do not fire repeated alert+recovery spam."""
    d = NotificationDispatcher(flap_cooldown_seconds=120.0)
    sent: list[str] = []
    d.send_pushover_text = lambda cfg, title, message, priority=0: (sent.append(title), DeliveryResult("pushover", "t", True, "sent", 200))[1]  # type: ignore[method-assign]
    cfg = DetectorConfig(pushover_enabled=True)
    try:
        for _ in range(5):
            d.send_system_error_alert(cfg, "camera_stale", "stalled")
            d.clear_system_error_alert(cfg, "camera_stale", "recovered")
        d.wait_until_idle(timeout=2.0)
        # Only 1 error + 1 recovery sent within the 120s flap window, not 10!
        assert len(sent) == 2
    finally:
        d.stop()


def test_reg22_torn_jsonl_trailing_line_and_utf8_recovery(tmp_path: Path) -> None:
    """Regression #22: torn trailing line without newline does not glue onto next appended record."""
    store = DetectionLoggerStore(tmp_path)
    # Write a torn UTF-8 / truncated line WITHOUT trailing newline
    store.events_path.write_bytes(b'{"id":"bad","x":"\xe2\x82')
    tr = StateTransition("cat_on_desk", time.time(), 0.8, 0.8, None, ("desk",))
    res = ModelInferenceResult("yolo11m", "cpu", 10.0)
    store.log_transition(tr, res)
    events = store.recent_events()
    assert len(events) == 1
    assert events[0]["event"] == "cat_on_desk"


def test_delivery_row_before_event_row_still_attaches(tmp_path: Path) -> None:
    """Delivery written before transition event row must still attach in recent_events."""
    store = DetectionLoggerStore(tmp_path)
    eid = "abc1234567"
    store.append_event_delivery(eid, DeliveryResult("pushover", "t", True, "sent", 200))
    tr = StateTransition("cat_on_desk", time.time(), 0.9, 0.9, None, ("desk",))
    store.log_transition(tr, ModelInferenceResult("yolo11m", "cpu", 10.0), event_id=eid)
    events = store.recent_events()
    assert len(events) == 1
    assert len(events[0]["deliveries"]) == 1
    assert events[0]["deliveries"][0]["ok"] is True


def test_flap_sequence_0_60_125_170_and_quiet_backoff_reset(monkeypatch) -> None:
    """Every sent error alert receives a matching recovery; quiet period resets backoff count."""
    clock = [0.0]
    monkeypatch.setattr("cat_desk_detector.notifiers.time.monotonic", lambda: clock[0])

    d = NotificationDispatcher(flap_cooldown_seconds=120.0, backoff_schedule=(300.0, 1800.0, 7200.0))
    sent: list[tuple[float, str]] = []
    d.send_pushover_text = lambda cfg, title, message, priority=0: (sent.append((clock[0], title)), DeliveryResult("pushover", "t", True, "sent", 200))[1]  # type: ignore[method-assign]
    cfg = DetectorConfig(pushover_enabled=True)
    try:
        # 0s error -> sent; 60s recovery -> sent
        clock[0] = 0.0
        assert d.send_system_error_alert(cfg, "cam", "err1") is True
        clock[0] = 60.0
        assert d.clear_system_error_alert(cfg, "cam", "rec1") is True
        # 125s error -> >120s since last_sent (0s), so sent; 170s recovery -> MUST ALSO be sent!
        clock[0] = 125.0
        assert d.send_system_error_alert(cfg, "cam", "err2") is True
        clock[0] = 170.0
        assert d.clear_system_error_alert(cfg, "cam", "rec2") is True
        d.wait_until_idle(timeout=2.0)

        assert [t for _, t in sent] == [
            "CatDeskDetector error",
            "CatDeskDetector recovered",
            "CatDeskDetector error",
            "CatDeskDetector recovered",
        ]
        # Next day (24h later): quiet period elapsed -> sent_count resets to 1, next retry backoff is 300s (not 1800s/7200s)
        clock[0] = 170.0 + 86400.0
        assert d.send_system_error_alert(cfg, "cam", "err_next_day") is True
        clock[0] += 301.0
        assert d.send_system_error_alert(cfg, "cam", "err_next_day_2") is True
    finally:
        d.stop()


def test_sustained_outage_after_flaps_alerts_after_flap_cooldown_not_2_hours(monkeypatch) -> None:
    """An unannounced outage starting inside a flap window must alert after flap_cooldown, not 2h backoff."""
    clock = [0.0]
    monkeypatch.setattr("cat_desk_detector.notifiers.time.monotonic", lambda: clock[0])

    d = NotificationDispatcher(flap_cooldown_seconds=120.0, backoff_schedule=(300.0, 1800.0, 7200.0))
    d.send_pushover_text = lambda cfg, title, message, priority=0: DeliveryResult("pushover", "t", True, "sent", 200)  # type: ignore[method-assign]
    cfg = DetectorConfig(pushover_enabled=True)
    try:
        # 3 flaps spaced just over 120s apart so sent_count reaches 3
        for base in (0.0, 125.0, 250.0):
            clock[0] = base
            assert d.send_system_error_alert(cfg, "cam", "flap") is True
            clock[0] = base + 10.0
            assert d.clear_system_error_alert(cfg, "cam", "rec") is True

        # Permanent outage starts at 270s (inside 120s flap window from 250s -> initially damped)
        clock[0] = 270.0
        assert d.send_system_error_alert(cfg, "cam", "dead") is False
        # Must alert right after flap_cooldown (250 + 120 = 370s), NOT wait 7200s!
        clock[0] = 371.0
        assert d.send_system_error_alert(cfg, "cam", "dead") is True
    finally:
        d.stop()


def test_comparison_log_storage_error_persists_until_real_save_recovers(tmp_path: Path) -> None:
    """A comparison_log storage failure stays active across non-saving jobs and recovers on next save."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = True
    sent: list[str] = []
    engine.notifier.send_pushover_text = lambda cfg, title, message, priority=0: (sent.append(title), DeliveryResult("pushover", "t", True, "sent", 200))[1]  # type: ignore[method-assign]

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    engine.camera = _FakeCamera(frame=frame, stale_s=0.1)  # type: ignore[assignment]
    engine.primary_model = _FakeModel("primary", conf=0.0)  # type: ignore[assignment]
    engine._models_loaded = True

    orig_log = engine.store.log_comparison
    engine.store.log_comparison = lambda **kw: (_ for _ in ()).throw(OSError("disk full"))  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="disk full"):
            engine.capture_manual_sample(label="missed_cat")
        engine.notifier.wait_until_idle(timeout=2.0)
        assert "comparison_log" in (engine.get_status()["errors"]["storage"] or "")
        assert engine.notifier._incidents["storage_comparison_log"].active is True

        # Restore log_comparison -> next real save clears dashboard error + sends 1 recovery push
        engine.store.log_comparison = orig_log  # type: ignore[method-assign]
        engine.capture_manual_sample(label="missed_cat")
        engine.notifier.wait_until_idle(timeout=2.0)
        assert engine.get_status()["errors"]["storage"] is None
        assert engine.notifier._incidents["storage_comparison_log"].active is False
        assert sent == ["CatDeskDetector error", "CatDeskDetector recovered"]
    finally:
        engine.stop()


def test_manual_capture_uses_fresh_camera_frame_and_fails_if_primary_errors(tmp_path: Path) -> None:
    """Manual capture grabs fresh frame from camera directly and raises if primary predict fails."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    old_frame = np.full((360, 640, 3), 10, dtype=np.uint8)
    fresh_frame = np.full((360, 640, 3), 180, dtype=np.uint8)
    engine._latest_frame = old_frame
    engine.camera = _FakeCamera(frame=fresh_frame, stale_s=0.1)  # type: ignore[assignment]
    engine.primary_model = _FakeModel("primary", raise_exc=RuntimeError("CUDA failure"))  # type: ignore[assignment]
    engine._models_loaded = True

    with pytest.raises(RuntimeError, match="Primary model failed"):
        engine.capture_manual_sample(label="missed_cat")

    # When primary works, capture uses fresh_frame (not stale old_frame)
    seen_means: list[float] = []

    class _RecordingModel(_FakeModel):
        def predict(self, frame, cfg, desk_mask=None, extra_masks=None):
            seen_means.append(float(frame.mean()))
            return super().predict(frame, cfg, desk_mask, extra_masks)

    engine.primary_model = _RecordingModel("primary", conf=0.0)  # type: ignore[assignment]
    rec = engine.capture_manual_sample(label="missed_cat")
    assert seen_means == [180.0]
    assert "primary" in rec["models"]


def test_shadow_error_and_incident_stay_in_sync_through_manual_capture_recovery(tmp_path: Path) -> None:
    """Clearing a shadow error during manual capture also closes its alert incident and sends 1 recovery."""
    engine = CatDeskEngine(project_root=tmp_path, enable_camera=False)
    engine.config.pushover_enabled = True
    sent: list[str] = []
    engine.notifier.send_pushover_text = lambda cfg, title, message, priority=0: (sent.append(title), DeliveryResult("pushover", "t", True, "sent", 200))[1]  # type: ignore[method-assign]

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    engine.camera = _FakeCamera(frame=frame, stale_s=0.1)  # type: ignore[assignment]
    engine.primary_model = _FakeModel("primary", conf=0.0)  # type: ignore[assignment]
    shadow = _FakeModel("s1", raise_exc=RuntimeError("boom"))
    engine.shadow_models = [shadow]  # type: ignore[assignment]
    engine._models_loaded = True

    try:
        engine.capture_manual_sample(label="missed_cat")
        engine.notifier.wait_until_idle(timeout=2.0)
        assert "s1" in engine.get_status()["errors"]["shadow"]
        assert engine.notifier._incidents["shadow_s1"].active is True

        # Now shadow succeeds on next manual capture -> clears both dashboard error AND incident
        shadow.raise_exc = None
        engine.capture_manual_sample(label="missed_cat")
        engine.notifier.wait_until_idle(timeout=2.0)
        assert "s1" not in engine.get_status()["errors"]["shadow"]
        assert engine.notifier._incidents["shadow_s1"].active is False
        assert sent == ["CatDeskDetector error", "CatDeskDetector recovered"]
    finally:
        engine.stop()
