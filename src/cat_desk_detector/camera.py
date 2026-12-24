"""DirectShow webcam capture thread with buffer draining, resolution check, and reconnect."""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np


from .geometry import is_aspect_mismatch

logger = logging.getLogger(__name__)


class WebcamCapture:
    """Continuously reads the latest webcam frame in a background thread.

    Tracks frame monotonicity and resolution aspect ratio so hung `cap.read()` calls,
    startup failures, or unexpected 4:3 resolution fallbacks are surfaced loudly.
    """

    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080) -> None:
        self.index = index
        self.width = width
        self.height = height

        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_mono: float | None = None
        self._started_mono: float | None = None
        self._actual_width: int | None = None
        self._actual_height: int | None = None
        self._aspect_mismatch: bool = False
        self._connected: bool = False
        self._last_error: str | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        with self._lock:
            self._started_mono = time.monotonic()
        self._thread = threading.Thread(target=self._run_loop, name="webcam-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def get_latest(self) -> tuple[np.ndarray | None, float | None]:
        """Return (frame_copy, monotonic_timestamp) or (None, None) if no frame yet."""
        with self._lock:
            if self._latest_frame is None:
                return None, None
            return self._latest_frame.copy(), self._latest_mono

    def frame_stale_seconds(self, now_mono: float | None = None) -> float:
        """Seconds since last frame arrived (or since startup if no first frame has arrived)."""
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            ref = self._latest_mono if self._latest_mono is not None else self._started_mono
            if ref is None:
                return 0.0
            return max(0.0, now - ref)

    @property
    def status(self) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            ref = self._latest_mono if self._latest_mono is not None else self._started_mono
            stale_s = max(0.0, now - ref) if ref is not None else 0.0
            thread_alive = self._thread is not None and self._thread.is_alive()
            return {
                "connected": self._connected and stale_s < 5.0,
                "thread_alive": thread_alive,
                "last_error": self._last_error,
                "last_frame_age_s": round(now - self._latest_mono, 2) if self._latest_mono is not None else None,
                "stale_seconds": round(stale_s, 1),
                "actual_resolution": (
                    f"{self._actual_width}x{self._actual_height}"
                    if self._actual_width and self._actual_height
                    else None
                ),
                "aspect_mismatch": self._aspect_mismatch,
            }

    def _open_capture(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _mark_disconnected(self, err: str) -> None:
        with self._lock:
            self._connected = False
            self._last_error = err

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set():
                if cap is None:
                    cap = self._open_capture()
                    if cap is None:
                        self._mark_disconnected(
                            f"Cannot open camera index {self.index} (is Windows Camera or another app using it?)"
                        )
                        self._stop_event.wait(2.0)
                        continue
                    logger.info("Opened camera index %d (requested %dx%d)", self.index, self.width, self.height)
                    # Discard initial black/auto-exposure warmup frames emitted by DirectShow webcams
                    for _ in range(8):
                        if self._stop_event.is_set():
                            break
                        w_ok, w_frame = cap.read()
                        if w_ok and w_frame is not None and float(w_frame.mean()) > 2.0:
                            break
                        time.sleep(0.05)

                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        self._mark_disconnected("Webcam stopped returning frames; attempting reconnect.")
                        cap.release()
                        cap = None
                        consecutive_failures = 0
                        self._stop_event.wait(1.5)
                    else:
                        time.sleep(0.05)
                    continue

                consecutive_failures = 0
                h, w = frame.shape[:2]
                mismatch = is_aspect_mismatch(frame, self.width, self.height)
                now_mono = time.monotonic()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_mono = now_mono
                    self._actual_width = w
                    self._actual_height = h
                    self._aspect_mismatch = mismatch
                    self._connected = True
                    self._last_error = (
                        f"Camera aspect ratio mismatch ({w}x{h} vs expected {self.width}x{self.height}); "
                        "snapshots paused to keep privacy masks aligned."
                        if mismatch
                        else None
                    )
        except Exception as exc:
            logger.exception("Webcam capture thread crashed")
            self._mark_disconnected(f"Webcam capture thread crashed: {exc}")
        finally:
            if cap is not None:
                cap.release()
