"""Notification dispatchers: isolated per-target ordered FIFO queues with retries & flap damping."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import queue
import threading
import time
from typing import Any, Callable

import httpx

from .config import DetectorConfig, WebhookTarget
from .credentials import CredentialError, read_pushover_credentials
from .state_machine import StateTransition


logger = logging.getLogger(__name__)
PUSHOVER_API_URL = "https://api.pushover.net/1/messages.json"
_BACKOFF_SCHEDULE_S = (300.0, 1800.0, 7200.0)


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of a single Pushover or webhook delivery attempt."""

    channel: str
    target: str
    ok: bool
    detail: str
    status_code: int | None = None
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "target": self.target,
            "ok": self.ok,
            "detail": self.detail,
            "status_code": self.status_code,
            "attempts": self.attempts,
        }


def build_webhook_payload(
    transition: StateTransition,
    model_name: str,
) -> dict[str, Any]:
    """Canonical JSON payload sent to downstream hooks (CatGuard, Windows locker, Zigbee)."""
    iso_ts = datetime.fromtimestamp(transition.timestamp_wall, tz=timezone.utc).astimezone().isoformat()
    return {
        "event": transition.event,
        "state": "cat_on_desk" if transition.event == "cat_on_desk" else "clear",
        "timestamp": iso_ts,
        "confidence": transition.confidence,
        "peak_confidence": transition.peak_confidence,
        "duration_seconds": transition.duration_seconds,
        "zones": list(transition.zones),
        "model": model_name,
        "source": "CatDeskDetector",
    }


def format_pushover_message(transition: StateTransition, model_name: str) -> tuple[str, str]:
    """Build concise, text-only Pushover title & message (no images ever leave the PC)."""
    zones_str = ", ".join(transition.zones) if transition.zones else "desk"
    if transition.event == "cat_on_desk":
        title = "Cat on desk"
        msg = f"Cat detected on {zones_str} ({model_name}, conf {transition.confidence:.2f})."
        return title, msg

    title = "Desk clear"
    dur = f"{transition.duration_seconds:.1f}s" if transition.duration_seconds is not None else "?"
    msg = (
        f"Cat left {zones_str} after {dur} "
        f"(peak conf {transition.peak_confidence:.2f}, {model_name})."
    )
    return title, msg


@dataclass
class _IncidentState:
    sent_count: int = 0
    last_sent_mono: float = 0.0
    last_recovery_mono: float = 0.0
    active: bool = False
    notified_for_active: bool = False


class NotificationDispatcher:
    """Dispatches state transitions via isolated ordered FIFO queues:
    one queue for Pushover and one independent queue per webhook target.

    - A slow Pushover call never blocks webhooks.
    - One dead/timing-out webhook never delays other healthy webhooks.
    - Each target preserves strict FIFO ON/OFF ordering.
    - System error alerts back off exponentially and damp rapid flap/recovery spam.
    """

    def __init__(
        self,
        max_attempts: int = 3,
        retry_delays: tuple[float, ...] = (0.4, 1.2),
        backoff_schedule: tuple[float, ...] = _BACKOFF_SCHEDULE_S,
        flap_cooldown_seconds: float = 120.0,
        on_delivery_recorded: Callable[[str, DeliveryResult], None] | None = None,
    ) -> None:
        self._max_attempts = max(1, max_attempts)
        self._retry_delays = retry_delays
        self._backoff_schedule = backoff_schedule
        self._flap_cooldown_seconds = flap_cooldown_seconds
        self._on_delivery_recorded = on_delivery_recorded

        self._lock = threading.Lock()
        self._incidents: dict[str, _IncidentState] = {}
        self.last_pushover_error: str | None = None
        self.last_webhook_errors: dict[str, str] = {}

        self._stop_event = threading.Event()
        self._pushover_queue: queue.Queue[tuple[str, DetectorConfig, str, str, int]] = queue.Queue()
        self._pushover_thread: threading.Thread | None = None
        self._webhook_queues: dict[str, queue.Queue[tuple[str, WebhookTarget, dict[str, Any]]]] = {}
        self._webhook_threads: dict[str, threading.Thread] = {}

    def start(self) -> None:
        self._stop_event.clear()
        with self._lock:
            if self._pushover_thread is None or not self._pushover_thread.is_alive():
                self._pushover_thread = threading.Thread(
                    target=self._pushover_loop, name="pushover-worker", daemon=True
                )
                self._pushover_thread.start()

    def _ensure_webhook_worker(self, target_name: str) -> queue.Queue[tuple[str, WebhookTarget, dict[str, Any]]]:
        with self._lock:
            q = self._webhook_queues.get(target_name)
            if q is None:
                q = queue.Queue()
                self._webhook_queues[target_name] = q
            t = self._webhook_threads.get(target_name)
            if t is None or not t.is_alive():
                t = threading.Thread(
                    target=self._webhook_loop,
                    args=(target_name, q),
                    name=f"webhook-{target_name}",
                    daemon=True,
                )
                self._webhook_threads[target_name] = t
                t.start()
            return q

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        with self._lock:
            threads: list[threading.Thread] = []
            if self._pushover_thread is not None:
                threads.append(self._pushover_thread)
            threads.extend(self._webhook_threads.values())
        for t in threads:
            if t.is_alive():
                t.join(timeout=timeout)
        with self._lock:
            self._pushover_thread = None
            self._webhook_threads.clear()

    def _record(self, event_id: str, res: DeliveryResult) -> None:
        if self._on_delivery_recorded is not None and event_id:
            try:
                self._on_delivery_recorded(event_id, res)
            except Exception:
                logger.exception("Delivery callback failed for event %s", event_id)

    def _pushover_loop(self) -> None:
        while not self._stop_event.is_set() or not self._pushover_queue.empty():
            try:
                event_id, cfg, title, message, priority = self._pushover_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                res = self.send_pushover_text(cfg, title=title, message=message, priority=priority)
                self._record(event_id, res)
            except Exception as exc:
                logger.exception("Unexpected error in Pushover worker")
                with self._lock:
                    self.last_pushover_error = f"Pushover worker error: {exc}"
            finally:
                self._pushover_queue.task_done()

    def _webhook_loop(
        self,
        target_name: str,
        q: queue.Queue[tuple[str, WebhookTarget, dict[str, Any]]],
    ) -> None:
        while not self._stop_event.is_set() or not q.empty():
            try:
                event_id, target, payload = q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                res = self.send_webhook(target, payload)
                self._record(event_id, res)
            except Exception as exc:
                logger.exception("Unexpected error in webhook worker for %s", target_name)
                with self._lock:
                    self.last_webhook_errors[target_name] = f"Webhook worker error: {exc}"
            finally:
                q.task_done()

    def send_pushover_text(
        self,
        cfg: DetectorConfig,
        title: str,
        message: str,
        priority: int = 0,
    ) -> DeliveryResult:
        """Send a single text-only Pushover notification with bounded retries on transient errors."""
        target = cfg.pushover_credential_target
        try:
            creds = read_pushover_credentials(target)
        except CredentialError as exc:
            err = str(exc)
            with self._lock:
                self.last_pushover_error = err
            logger.error("Pushover credential error: %s", err)
            return DeliveryResult("pushover", target, False, err, attempts=1)

        form = {
            "token": creds.application_token,
            "user": creds.user_key,
            "title": title,
            "message": message,
            "priority": str(priority),
        }

        last_detail = "unknown error"
        last_status: int | None = None
        attempts_used = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts_used = attempt
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(PUSHOVER_API_URL, data=form)
                last_status = resp.status_code
                if resp.status_code == 200:
                    body = resp.json()
                    if int(body.get("status", 0)) == 1:
                        with self._lock:
                            self.last_pushover_error = None
                        return DeliveryResult("pushover", target, True, "sent", 200, attempts=attempt)
                    last_detail = f"Pushover API rejected request: {body}"
                    break
                last_detail = f"Pushover HTTP {resp.status_code}: {resp.text[:200]}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break
            except Exception as exc:
                last_detail = f"Pushover request failed: {exc}"

            if attempt < self._max_attempts:
                delay = self._retry_delays[min(attempt - 1, len(self._retry_delays) - 1)]
                time.sleep(delay)

        with self._lock:
            self.last_pushover_error = last_detail
        logger.error("Pushover delivery failed after %d attempt(s): %s", attempts_used, last_detail)
        return DeliveryResult(
            "pushover", target, False, last_detail, status_code=last_status, attempts=attempts_used
        )

    def send_webhook(
        self,
        target: WebhookTarget,
        payload: dict[str, Any],
    ) -> DeliveryResult:
        """POST transition JSON to one configured webhook endpoint with bounded retries."""
        last_detail = "unknown error"
        last_status: int | None = None
        attempts_used = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts_used = attempt
            try:
                with httpx.Client(timeout=target.timeout_seconds) as client:
                    resp = client.post(target.url, json=payload)
                last_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    with self._lock:
                        self.last_webhook_errors.pop(target.name, None)
                    return DeliveryResult("webhook", target.name, True, "ok", resp.status_code, attempts=attempt)
                last_detail = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break
            except Exception as exc:
                last_detail = f"Request failed: {exc}"

            if attempt < self._max_attempts:
                delay = self._retry_delays[min(attempt - 1, len(self._retry_delays) - 1)]
                time.sleep(delay)

        with self._lock:
            self.last_webhook_errors[target.name] = last_detail
        logger.error("Webhook '%s' failed after %d attempt(s): %s", target.name, attempts_used, last_detail)
        return DeliveryResult(
            "webhook", target.name, False, last_detail, status_code=last_status, attempts=attempts_used
        )

    def enqueue_transition(
        self,
        event_id: str,
        cfg: DetectorConfig,
        transition: StateTransition,
        model_name: str,
    ) -> None:
        """Queue transition independently for Pushover and each webhook target in strict FIFO order."""
        self.start()
        if cfg.pushover_enabled:
            title, msg = format_pushover_message(transition, model_name)
            priority = (
                cfg.pushover_priority_on
                if transition.event == "cat_on_desk"
                else cfg.pushover_priority_off
            )
            self._pushover_queue.put((event_id, cfg, title, msg, priority))

        payload = build_webhook_payload(transition, model_name)
        for hook in cfg.webhooks:
            if not hook.enabled:
                continue
            if transition.event not in hook.events:
                continue
            wq = self._ensure_webhook_worker(hook.name)
            wq.put((event_id, hook, payload))

    def wait_until_idle(self, timeout: float = 5.0) -> None:
        """Wait for all Pushover and per-webhook queues to finish (useful in tests)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                queues = list(self._webhook_queues.values())
            if self._pushover_queue.unfinished_tasks == 0 and all(q.unfinished_tasks == 0 for q in queues):
                return
            time.sleep(0.02)

    def send_system_error_alert(
        self,
        cfg: DetectorConfig,
        error_key: str,
        message: str,
    ) -> bool:
        """Queue a backoff- and flap-damped Pushover error alert for an active incident."""
        if not cfg.pushover_enabled:
            return False
        now = time.monotonic()
        with self._lock:
            inc = self._incidents.setdefault(error_key, _IncidentState())
            # Reset backoff counter once a full quiet period has passed since the last recovery
            if not inc.active and inc.last_recovery_mono > 0.0 and (now - inc.last_recovery_mono) >= self._flap_cooldown_seconds:
                inc.sent_count = 0
            if inc.sent_count > 0:
                if inc.active and inc.notified_for_active:
                    wait_s = self._backoff_schedule[min(inc.sent_count - 1, len(self._backoff_schedule) - 1)]
                else:
                    wait_s = self._flap_cooldown_seconds
                if (now - inc.last_sent_mono) < wait_s:
                    inc.active = True
                    return False
            inc.active = True
            inc.notified_for_active = True
            inc.sent_count += 1
            inc.last_sent_mono = now

        self.start()
        self._pushover_queue.put(("", cfg, "CatDeskDetector error", message, 0))
        return True

    def clear_system_error_alert(
        self,
        cfg: DetectorConfig,
        error_key: str,
        recovery_message: str,
    ) -> bool:
        """Always send a matching recovery push whenever an active incident had an error push sent."""
        now = time.monotonic()
        with self._lock:
            inc = self._incidents.get(error_key)
            if inc is None or not inc.active:
                return False
            inc.active = False
            inc.last_recovery_mono = now
            should_notify = inc.notified_for_active
            inc.notified_for_active = False

        if not should_notify or not cfg.pushover_enabled:
            return False
        self.start()
        self._pushover_queue.put(("", cfg, "CatDeskDetector recovered", recovery_message, -1))
        return True
