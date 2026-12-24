"""Core detection engine coordinating webcam capture, primary GPU inference,
shadow multi-model comparison logging, state machine, and notification dispatch."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import socket
import threading
import time
import uuid
from typing import Any

import cv2
import numpy as np

from .camera import WebcamCapture
from .config import DetectorConfig, load_config, save_config
from .detector import (
    LocalVisionModel,
    ModelInferenceResult,
    build_desk_mask,
    build_zone_masks,
    get_cuda_vram_stats,
)
from .geometry import build_motion_mask, compute_desk_motion_score, is_aspect_mismatch
from .logger_store import DetectionLoggerStore, ReviewLabel, draw_comparison_overlay
from .notifiers import NotificationDispatcher
from .state_machine import DeskPresenceStateMachine, StateTransition


logger = logging.getLogger(__name__)


def _compute_max_frame_gap(target_fps: float) -> float:
    return max(3.0, (2.5 / max(0.2, target_fps)) + 1.0)


@dataclass
class _ShadowJob:
    frame_bgr: np.ndarray
    primary_result: ModelInferenceResult
    reason: str
    motion_score: float
    primary_state: str
    force_save: bool = False


class CatDeskEngine:
    """Runs live cat-on-desk detection with async multi-model comparison logging."""

    def __init__(self, project_root: Path, enable_camera: bool = True) -> None:
        self.project_root = project_root
        self.data_dir = project_root / "data"
        self.models_dir = project_root / "models"
        self.config_path = self.data_dir / "config.json"

        self.config: DetectorConfig = load_config(self.config_path)
        self._startup_config: DetectorConfig = self.config.model_copy(deep=True)
        self.store = DetectionLoggerStore(self.data_dir)
        self.notifier = NotificationDispatcher(
            on_delivery_recorded=self._record_delivery_safe
        )
        self.state_machine = DeskPresenceStateMachine(
            enter_confidence=self.config.enter_confidence,
            stay_confidence=self.config.stay_confidence,
            enter_confirm_frames=self.config.enter_confirm_frames,
            exit_clear_seconds=self.config.exit_clear_seconds,
            max_frame_gap_seconds=_compute_max_frame_gap(self.config.target_fps),
        )

        self._cfg_lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._preview_lock = threading.Lock()

        self._desk_mask = build_desk_mask(self.config.desk_polygon)
        self._motion_mask = build_motion_mask(self.config.desk_polygon, self.config.privacy_masks)
        self._extra_zone_masks = build_zone_masks(self.config.extra_zones)

        self.camera: WebcamCapture | None = (
            WebcamCapture(
                index=self.config.camera_index,
                width=self.config.camera_width,
                height=self.config.camera_height,
            )
            if enable_camera
            else None
        )

        self.primary_model: LocalVisionModel | None = None
        self.shadow_models: list[LocalVisionModel] = []
        self._loaded_primary_name: str | None = None
        self._loaded_shadow_names: list[str] = []
        self._models_loaded = False
        self._model_load_error: str | None = None
        self._restart_required = False

        self._paused: bool = False
        self.preview_mask_monitors: bool = self.config.mask_monitors

        self._latest_frame: np.ndarray | None = None
        self._latest_primary: ModelInferenceResult | None = None
        self._latest_shadow_results: dict[str, dict[str, Any]] = {}
        self._latest_motion: float = 0.0
        self._effective_fps: float = 0.0

        self._primary_error: str | None = None
        self._storage_errors: dict[str, str] = {}
        self._shadow_errors: dict[str, str] = {}
        self._last_shadow_enqueue: float = 0.0
        self._last_auto_snapshot: float = 0.0
        self._last_disagreement_snapshot: float = 0.0
        self._last_disagreement_sig: tuple[str, ...] | None = None
        self._last_steady_heartbeat: float = 0.0

        self._transition_shadow_queue: queue.Queue[_ShadowJob] = queue.Queue(maxsize=32)
        self._routine_shadow_queue: queue.Queue[_ShadowJob] = queue.Queue(maxsize=2)
        self._shadow_wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._main_thread: threading.Thread | None = None
        self._shadow_thread: threading.Thread | None = None

    def _set_storage_error(self, cfg: DetectorConfig, kind: str, message: str) -> None:
        with self._preview_lock:
            self._storage_errors[kind] = message
        self.notifier.send_system_error_alert(cfg, error_key=f"storage_{kind}", message=message)

    def _clear_storage_error(self, cfg: DetectorConfig, kind: str, recovery_message: str) -> None:
        with self._preview_lock:
            self._storage_errors.pop(kind, None)
        self.notifier.clear_system_error_alert(
            cfg, error_key=f"storage_{kind}", recovery_message=recovery_message
        )

    def _set_shadow_error(self, cfg: DetectorConfig, name: str, message: str) -> None:
        with self._preview_lock:
            self._shadow_errors[name] = message
        self.notifier.send_system_error_alert(cfg, error_key=f"shadow_{name}", message=message)

    def _clear_shadow_error(self, cfg: DetectorConfig, name: str, recovery_message: str) -> None:
        with self._preview_lock:
            self._shadow_errors.pop(name, None)
        self.notifier.clear_system_error_alert(
            cfg, error_key=f"shadow_{name}", recovery_message=recovery_message
        )

    def _record_delivery_safe(self, event_id: str, delivery: Any) -> None:
        cfg = self.get_config()
        try:
            self.store.append_event_delivery(event_id, delivery)
            self._clear_storage_error(cfg, "delivery_log", "Delivery log storage recovered.")
        except Exception as exc:
            err = f"Failed to log delivery outcome: {exc}"
            logger.exception(err)
            self._set_storage_error(cfg, "delivery_log", err)

    @property
    def is_stopping(self) -> bool:
        return self._stop_event.is_set()

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self._paused = bool(value)
        if self._paused:
            self.state_machine.mark_unknown()

    def load_models(self) -> None:
        with self._infer_lock:
            try:
                cfg = self.get_config()
                logger.info("Loading primary model %s (%s)", cfg.primary_model.name, cfg.primary_model.weights)
                self.primary_model = LocalVisionModel(cfg.primary_model, self.models_dir)
                self._loaded_primary_name = cfg.primary_model.name
                shadows: list[LocalVisionModel] = []
                for spec in cfg.shadow_models:
                    if not spec.enabled:
                        continue
                    logger.info("Loading shadow model %s (%s)", spec.name, spec.weights)
                    shadows.append(LocalVisionModel(spec, self.models_dir))
                self.shadow_models = shadows
                self._loaded_shadow_names = [m.spec.name for m in shadows]
                self._models_loaded = True
                self._model_load_error = None
                self._startup_config = cfg.model_copy(deep=True)
                self._restart_required = False
            except Exception as exc:
                self._model_load_error = f"Failed to load vision models: {exc}"
                logger.exception("Model loading failed")
                raise

    def start(self) -> None:
        self._stop_event.clear()
        if not self._models_loaded:
            self.load_models()
        self.notifier.start()
        if self.camera is not None:
            self.camera.start()

        self._shadow_thread = threading.Thread(
            target=self._shadow_worker_loop, name="shadow-evaluator", daemon=True
        )
        self._shadow_thread.start()

        self._main_thread = threading.Thread(
            target=self._detection_loop, name="detector-main", daemon=True
        )
        self._main_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._shadow_wakeup.set()
        if self._main_thread is not None:
            self._main_thread.join(timeout=4.0)
            self._main_thread = None
        if self._shadow_thread is not None:
            self._shadow_thread.join(timeout=4.0)
            self._shadow_thread = None
        if self.camera is not None:
            self.camera.stop()
        self.notifier.stop(timeout=3.0)

    def get_config(self) -> DetectorConfig:
        with self._cfg_lock:
            return self.config.model_copy(deep=True)

    def update_config(self, new_cfg: DetectorConfig) -> tuple[DetectorConfig, bool]:
        """Validate & prebuild masks BEFORE persisting config; compare against startup for restart flag."""
        new_desk_mask = build_desk_mask(new_cfg.desk_polygon)
        new_motion_mask = build_motion_mask(new_cfg.desk_polygon, new_cfg.privacy_masks)
        new_extra_masks = build_zone_masks(new_cfg.extra_zones)

        with self._cfg_lock:
            base = self._startup_config
            needs_restart = (
                base.primary_model != new_cfg.primary_model
                or base.shadow_models != new_cfg.shadow_models
                or base.camera_index != new_cfg.camera_index
                or base.camera_width != new_cfg.camera_width
                or base.camera_height != new_cfg.camera_height
                or base.host != new_cfg.host
                or base.port != new_cfg.port
                or base.allowed_hosts != new_cfg.allowed_hosts
                or base.auth_enabled != new_cfg.auth_enabled
                or base.auth_credential_target != new_cfg.auth_credential_target
            )
            save_config(new_cfg, self.config_path)
            self.config = new_cfg
            self._desk_mask = new_desk_mask
            self._motion_mask = new_motion_mask
            self._extra_zone_masks = new_extra_masks
            self._restart_required = needs_restart
            self.state_machine.update_thresholds(
                enter_confidence=new_cfg.enter_confidence,
                stay_confidence=new_cfg.stay_confidence,
                enter_confirm_frames=new_cfg.enter_confirm_frames,
                exit_clear_seconds=new_cfg.exit_clear_seconds,
                max_frame_gap_seconds=_compute_max_frame_gap(new_cfg.target_fps),
            )
            return self.config.model_copy(deep=True), self._restart_required

    def get_status(self) -> dict[str, Any]:
        cfg = self.get_config()
        now_mono = time.monotonic()
        cam_status = (
            self.camera.status
            if self.camera is not None
            else {"connected": False, "thread_alive": False, "last_error": "Camera disabled", "aspect_mismatch": False}
        )
        with self._preview_lock:
            primary_summary = self._latest_primary.to_summary_dict() if self._latest_primary else None
            shadow_summary = dict(self._latest_shadow_results)
            motion = self._latest_motion
            fps = self._effective_fps
            primary_err = self._primary_error
            storage_errs = dict(self._storage_errors)
            shadow_errs = dict(self._shadow_errors)

        main_alive = self._main_thread is not None and self._main_thread.is_alive()
        shadow_alive = self._shadow_thread is not None and self._shadow_thread.is_alive()

        return {
            "state": self.state_machine.state,
            "seconds_until_clear": self.state_machine.seconds_until_clear(now_mono),
            "paused": self._paused,
            "preview_mask_monitors": self.preview_mask_monitors,
            "models_loaded": self._models_loaded,
            "model_load_error": self._model_load_error,
            "restart_required": self._restart_required,
            "primary_model": self._loaded_primary_name or cfg.primary_model.name,
            "shadow_models": list(self._loaded_shadow_names),
            "effective_fps": round(fps, 2),
            "motion_score": round(motion, 4),
            "latest_primary": primary_summary,
            "latest_shadow": shadow_summary,
            "camera": cam_status,
            "threads": {
                "main_alive": main_alive,
                "shadow_alive": shadow_alive,
            },
            "gpu": get_cuda_vram_stats(),
            "errors": {
                "engine": primary_err,
                "storage": "; ".join(f"{k}: {v}" for k, v in storage_errs.items()) if storage_errs else None,
                "shadow": shadow_errs,
                "model_load": self._model_load_error,
                "pushover": self.notifier.last_pushover_error,
                "webhooks": dict(self.notifier.last_webhook_errors),
            },
        }

    def get_annotated_jpeg(self) -> bytes | None:
        """Render the latest webcam frame + boxes + desk polygon as JPEG for MJPEG live stream."""
        with self._preview_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            primary = self._latest_primary

        if frame is None:
            return None

        cfg = self.get_config()
        # Fail closed on aspect mismatch so misaligned privacy masks never expose monitors
        if is_aspect_mismatch(frame, cfg.camera_width, cfg.camera_height):
            warn = np.full((360, 640, 3), 18, dtype=np.uint8)
            cv2.putText(
                warn,
                "PREVIEW BLOCKED: CAMERA ASPECT MISMATCH",
                (36, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (80, 80, 240),
                2,
                cv2.LINE_AA,
            )
            ok, buf = cv2.imencode(".jpg", warn, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            return buf.tobytes() if ok else None

        h, w = frame.shape[:2]
        if w > 1280:
            scale = 1280.0 / w
            frame = cv2.resize(frame, (1280, int(round(h * scale))), interpolation=cv2.INTER_AREA)

        models_to_draw = [primary] if primary is not None else []
        rendered = draw_comparison_overlay(
            frame, cfg, models_to_draw, mask_monitors=self.preview_mask_monitors
        )

        state_upper = self.state_machine.state.upper()
        state_text = f"STATE: {state_upper}" + (" [PAUSED]" if self._paused else "")
        if self.state_machine.state == "cat_on_desk":
            badge_color = (40, 60, 235)
        elif self.state_machine.state == "unknown":
            badge_color = (30, 150, 230)
        else:
            badge_color = (45, 160, 65)
        cv2.rectangle(rendered, (12, 12), (360, 46), badge_color, thickness=-1)
        cv2.putText(
            rendered,
            state_text,
            (22, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        ok, buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else None

    def capture_manual_sample(
        self,
        label: ReviewLabel = "missed_cat",
        note: str = "",
    ) -> dict[str, Any]:
        """Immediately snapshot a fresh live frame directly from the camera and run all models."""
        with self._preview_lock:
            motion = self._latest_motion
            fallback_frame = self._latest_frame.copy() if self._latest_frame is not None else None

        if self.camera is not None:
            if self.camera.frame_stale_seconds() > 10.0:
                raise RuntimeError("Webcam frame is stale (>10s old); refusing to log stale capture.")
            frame, _ = self.camera.get_latest()
        else:
            frame = fallback_frame

        if frame is None:
            raise RuntimeError("No live webcam frame is available yet.")

        cfg = self.get_config()
        if is_aspect_mismatch(frame, cfg.camera_width, cfg.camera_height):
            raise RuntimeError("Camera aspect ratio mismatch; refusing to save misaligned masked snapshot.")

        results = self._run_all_models(frame, cfg)
        try:
            rec = self.store.log_comparison(
                reason=f"manual_{label}",
                motion_score=motion,
                primary_state=self.state_machine.state,
                model_results=results,
                frame_bgr=frame,
                cfg=cfg,
                initial_label=label,
                note=note,
            )
            self._clear_storage_error(cfg, "comparison_log", "Comparison snapshot storage recovered.")
            return rec
        except Exception as exc:
            err_msg = f"Failed to write manual capture: {exc}"
            logger.exception(err_msg)
            self._set_storage_error(cfg, "comparison_log", err_msg)
            raise RuntimeError(err_msg) from exc

    def send_test_pushover(self) -> dict[str, Any]:
        cfg = self.get_config()
        host_label = socket.gethostname()
        res = self.notifier.send_pushover_text(
            cfg,
            title="CatDeskDetector test",
            message=f"Test alert from CatDeskDetector on {host_label} ({self._loaded_primary_name or cfg.primary_model.name}).",
            priority=0,
        )
        return res.to_dict()

    def _run_all_models(self, frame_bgr: np.ndarray, cfg: DetectorConfig) -> list[ModelInferenceResult]:
        with self._cfg_lock:
            desk_mask = self._desk_mask
            extra_masks = self._extra_zone_masks

        results: list[ModelInferenceResult] = []
        if self.primary_model is not None:
            try:
                with self._infer_lock:
                    res = self.primary_model.predict(frame_bgr, cfg, desk_mask, extra_masks)
                results.append(res)
            except Exception as exc:
                logger.exception("Primary model failed during manual capture")
                with self._preview_lock:
                    self._primary_error = f"Manual capture primary error: {exc}"
                raise RuntimeError(f"Primary model failed during capture: {exc}") from exc

        for sm in self.shadow_models:
            try:
                with self._infer_lock:
                    res = sm.predict(frame_bgr, cfg, desk_mask, extra_masks)
                results.append(res)
                self._clear_shadow_error(cfg, sm.spec.name, f"Shadow model '{sm.spec.name}' recovered.")
            except Exception as exc:
                err_msg = f"{sm.spec.name} failed: {exc}"
                logger.exception("Shadow model %s failed during manual capture", sm.spec.name)
                self._set_shadow_error(cfg, sm.spec.name, err_msg)
        return results

    def _enqueue_shadow(self, job: _ShadowJob) -> None:
        if job.force_save:
            try:
                self._transition_shadow_queue.put_nowait(job)
                self._shadow_wakeup.set()
            except queue.Full:
                logger.error("Transition shadow queue full; dropping shadow comparison for %s", job.reason)
            return

        try:
            self._routine_shadow_queue.put_nowait(job)
            self._shadow_wakeup.set()
        except queue.Full:
            try:
                self._routine_shadow_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._routine_shadow_queue.put_nowait(job)
                self._shadow_wakeup.set()
            except queue.Full:
                pass

    def _next_shadow_job(self) -> _ShadowJob | None:
        while not self._stop_event.is_set():
            try:
                return self._transition_shadow_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                return self._routine_shadow_queue.get_nowait()
            except queue.Empty:
                pass
            self._shadow_wakeup.clear()
            # Re-check after clearing wakeup to avoid lost notifications
            if not self._transition_shadow_queue.empty() or not self._routine_shadow_queue.empty():
                continue
            self._shadow_wakeup.wait(timeout=0.5)
        return None

    def _handle_transition(
        self,
        cfg: DetectorConfig,
        transition: StateTransition,
        primary_res: ModelInferenceResult,
        frame_bgr: np.ndarray,
        motion_score: float,
    ) -> None:
        """Enqueue deliveries FIRST so disk/storage errors never lose alerts, then persist event."""
        event_id = uuid.uuid4().hex[:10]
        # Always dispatch Pushover + webhooks first so a logging failure can never drop an alert
        self.notifier.enqueue_transition(
            event_id=event_id,
            cfg=cfg,
            transition=transition,
            model_name=primary_res.model_name,
        )
        try:
            self.store.log_transition(
                transition=transition,
                primary_result=primary_res,
                deliveries=[],
                event_id=event_id,
            )
            self._clear_storage_error(cfg, "transition_log", "Transition event log storage recovered.")
        except Exception as exc:
            err_msg = f"Failed to write transition event to disk: {exc}"
            logger.exception(err_msg)
            self._set_storage_error(cfg, "transition_log", err_msg)

        self._enqueue_shadow(
            _ShadowJob(
                frame_bgr=frame_bgr,
                primary_result=primary_res,
                reason=transition.event,
                motion_score=motion_score,
                primary_state=self.state_machine.state,
                force_save=True,
            )
        )

    def _shadow_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._next_shadow_job()
            if job is None:
                continue

            try:
                cfg = self.get_config()
                with self._cfg_lock:
                    desk_mask = self._desk_mask
                    extra_masks = self._extra_zone_masks

                all_results: list[ModelInferenceResult] = [job.primary_result]
                for sm in self.shadow_models:
                    try:
                        with self._infer_lock:
                            s_res = sm.predict(job.frame_bgr, cfg, desk_mask, extra_masks)
                        all_results.append(s_res)
                        self._clear_shadow_error(cfg, sm.spec.name, f"Shadow model '{sm.spec.name}' recovered.")
                    except Exception as exc:
                        err_msg = f"{sm.spec.name} failed: {exc}"
                        logger.exception("Shadow model %s failed", sm.spec.name)
                        self._set_shadow_error(cfg, sm.spec.name, err_msg)

                with self._preview_lock:
                    self._latest_shadow_results = {
                        r.model_name: r.to_summary_dict() for r in all_results
                    }

                any_desk_cat = any(r.max_desk_cat_conf >= 0.15 for r in all_results)
                hits_at_thresh = tuple(
                    sorted(r.model_name for r in all_results if r.max_desk_cat_conf >= cfg.enter_confidence)
                )
                is_disagreement = 0 < len(hits_at_thresh) < len(all_results)

                now_mono = time.monotonic()
                should_save = False
                save_reason = job.reason

                if job.force_save:
                    should_save = True
                    self._last_steady_heartbeat = now_mono
                    self._last_disagreement_sig = hits_at_thresh if is_disagreement else None
                elif job.primary_state == "cat_on_desk":
                    # During a steady nap, only fast-log if the set of agreeing/disagreeing models changed
                    if (
                        is_disagreement
                        and hits_at_thresh != self._last_disagreement_sig
                        and (now_mono - self._last_disagreement_snapshot) >= cfg.disagreement_cooldown_seconds
                    ):
                        should_save = True
                        save_reason = "disagreement"
                        self._last_disagreement_snapshot = now_mono
                        self._last_disagreement_sig = hits_at_thresh
                    elif any_desk_cat and (now_mono - self._last_steady_heartbeat) >= cfg.steady_cat_heartbeat_seconds:
                        should_save = True
                        save_reason = "disagreement" if is_disagreement else "steady_heartbeat"
                        self._last_steady_heartbeat = now_mono
                        self._last_disagreement_sig = hits_at_thresh if is_disagreement else None
                elif is_disagreement and (now_mono - self._last_disagreement_snapshot) >= cfg.disagreement_cooldown_seconds:
                    should_save = True
                    save_reason = "disagreement"
                    self._last_disagreement_snapshot = now_mono
                    self._last_disagreement_sig = hits_at_thresh
                elif any_desk_cat and (now_mono - self._last_auto_snapshot) >= cfg.snapshot_cooldown_seconds:
                    should_save = True
                    self._last_auto_snapshot = now_mono

                if should_save:
                    try:
                        self.store.log_comparison(
                            reason=save_reason,
                            motion_score=job.motion_score,
                            primary_state=job.primary_state,
                            model_results=all_results,
                            frame_bgr=job.frame_bgr,
                            cfg=cfg,
                            save_images=not is_aspect_mismatch(
                                job.frame_bgr, cfg.camera_width, cfg.camera_height
                            ),
                        )
                        self._clear_storage_error(cfg, "comparison_log", "Comparison snapshot storage recovered.")
                    except Exception as exc:
                        err_msg = f"Failed to write comparison/snapshot: {exc}"
                        logger.exception(err_msg)
                        self._set_storage_error(cfg, "comparison_log", err_msg)
                self._clear_shadow_error(cfg, "worker", "Shadow evaluator loop recovered.")
            except Exception as exc:
                err_msg = f"Shadow worker loop error: {exc}"
                logger.exception(err_msg)
                self._set_shadow_error(self.get_config(), "worker", err_msg)

    def _detection_loop(self) -> None:
        prev_gray: np.ndarray | None = None
        last_frame_mono: float | None = None
        loop_times: list[float] = []
        consecutive_errors = 0
        camera_outage_active = False

        while not self._stop_event.is_set():
            tick_start = time.monotonic()
            cfg = self.get_config()
            interval = 1.0 / max(0.2, cfg.target_fps)

            try:
                if self.camera is None:
                    self._stop_event.wait(0.5)
                    continue

                frame, frame_mono = self.camera.get_latest()
                stale_s = self.camera.frame_stale_seconds(tick_start)
                if frame is None or frame_mono is None or frame_mono == last_frame_mono:
                    if stale_s >= 30.0:
                        camera_outage_active = True
                        self.state_machine.mark_unknown()
                        cam_st = self.camera.status
                        self.notifier.send_system_error_alert(
                            cfg,
                            error_key="camera_stale",
                            message=(
                                f"Webcam has produced no new frames for {stale_s:.0f}s "
                                f"({cam_st.get('last_error') or 'capture stalled'})."
                            ),
                        )
                    self._stop_event.wait(0.05)
                    continue

                if camera_outage_active:
                    camera_outage_active = False
                    self.notifier.clear_system_error_alert(
                        cfg,
                        error_key="camera_stale",
                        recovery_message="Webcam stream recovered and is delivering frames again.",
                    )

                last_frame_mono = frame_mono

                with self._cfg_lock:
                    desk_mask = self._desk_mask
                    motion_mask = self._motion_mask
                    extra_masks = self._extra_zone_masks

                gh, gw = desk_mask.shape
                curr_gray = cv2.cvtColor(
                    cv2.resize(frame, (gw, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                )
                motion_score = compute_desk_motion_score(prev_gray, curr_gray, motion_mask)
                prev_gray = curr_gray

                if self._paused or self.primary_model is None:
                    if self._paused:
                        self.state_machine.mark_unknown()
                    with self._preview_lock:
                        self._latest_frame = frame
                        self._latest_motion = motion_score
                    self._stop_event.wait(min(0.25, interval))
                    continue

                with self._infer_lock:
                    primary_res = self.primary_model.predict(frame, cfg, desk_mask, extra_masks)

                # Re-check pause after predict() so pausing mid-inference cannot overwrite unknown state
                if self._paused:
                    self.state_machine.mark_unknown()
                    with self._preview_lock:
                        self._latest_frame = frame
                        self._latest_motion = motion_score
                    self._stop_event.wait(min(0.25, interval))
                    continue

                now_mono = time.monotonic()
                now_wall = time.time()
                transition = self.state_machine.step(
                    now_mono=now_mono,
                    max_desk_cat_conf=primary_res.max_desk_cat_conf,
                    zones=primary_res.active_zones or ("desk",),
                    now_wall=now_wall,
                )

                loop_times.append(now_mono)
                loop_times = [t for t in loop_times if (now_mono - t) <= 5.0]
                eff_fps = (
                    (len(loop_times) - 1) / max(0.1, loop_times[-1] - loop_times[0])
                    if len(loop_times) > 1
                    else 0.0
                )

                with self._preview_lock:
                    self._latest_frame = frame
                    self._latest_primary = primary_res
                    self._latest_motion = motion_score
                    self._effective_fps = eff_fps

                if transition is not None:
                    logger.info(
                        "Transition %s (conf=%.2f, peak=%.2f, dur=%s, zones=%s)",
                        transition.event,
                        transition.confidence,
                        transition.peak_confidence,
                        transition.duration_seconds,
                        transition.zones,
                    )
                    self._handle_transition(
                        cfg=cfg,
                        transition=transition,
                        primary_res=primary_res,
                        frame_bgr=frame.copy(),
                        motion_score=motion_score,
                    )
                elif (
                    self.shadow_models
                    and (now_mono - self._last_shadow_enqueue) >= cfg.shadow_eval_min_interval_seconds
                    and (motion_score >= cfg.motion_threshold or primary_res.max_desk_cat_conf >= 0.15)
                ):
                    self._last_shadow_enqueue = now_mono
                    reason = "low_conf_candidate" if primary_res.max_desk_cat_conf >= 0.15 else "motion_check"
                    self._enqueue_shadow(
                        _ShadowJob(
                            frame_bgr=frame.copy(),
                            primary_result=primary_res,
                            reason=reason,
                            motion_score=motion_score,
                            primary_state=self.state_machine.state,
                            force_save=False,
                        )
                    )

                # Clear primary error counters only after the entire loop iteration succeeds
                if consecutive_errors >= 5:
                    self.notifier.clear_system_error_alert(
                        cfg,
                        error_key="primary_loop_failure",
                        recovery_message="Primary detector loop recovered and is running normally.",
                    )
                consecutive_errors = 0
                with self._preview_lock:
                    self._primary_error = None
            except Exception as exc:
                consecutive_errors += 1
                err_msg = f"Primary detection loop error ({consecutive_errors}x): {exc}"
                logger.exception(err_msg)
                self.state_machine.mark_unknown()
                with self._preview_lock:
                    self._primary_error = err_msg
                if consecutive_errors >= 5:
                    self.notifier.send_system_error_alert(
                        cfg, error_key="primary_loop_failure", message=err_msg
                    )
                self._stop_event.wait(1.0)
                continue

            elapsed = time.monotonic() - tick_start
            sleep_for = max(0.01, interval - elapsed)
            self._stop_event.wait(sleep_for)
