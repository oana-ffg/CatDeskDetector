"""Asymmetric Schmitt-trigger state machine for cat-on-desk presence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PresenceState = Literal["clear", "cat_on_desk", "unknown"]
TransitionEventType = Literal["cat_on_desk", "cat_off_desk"]


@dataclass(frozen=True)
class StateTransition:
    """Emitted when desk presence changes between clear and cat_on_desk."""

    event: TransitionEventType
    timestamp_wall: float
    confidence: float
    peak_confidence: float
    duration_seconds: float | None
    zones: tuple[str, ...]


class DeskPresenceStateMachine:
    """Fast-ON, debounced-OFF state machine using monotonic time with outage/gap protection.

    - Entering `cat_on_desk` requires `enter_confirm_frames` consecutive frames
      with a desk cat confidence >= `enter_confidence`.
    - Staying in `cat_on_desk` refreshes the clear timer whenever confidence
      >= `stay_confidence` (lower threshold so curled-up/occluded cats don't flicker).
    - Returning to `clear` requires `exit_clear_seconds` of *observed* clear time
      continuously below `stay_confidence`. Missing frames (camera outage, pause,
      system sleep) never count as "clear" and are excluded from reported visit duration.
    """

    def __init__(
        self,
        enter_confidence: float = 0.40,
        stay_confidence: float = 0.22,
        enter_confirm_frames: int = 2,
        exit_clear_seconds: float = 6.0,
        max_frame_gap_seconds: float = 3.0,
    ) -> None:
        self.enter_confidence = enter_confidence
        self.stay_confidence = min(stay_confidence, enter_confidence)
        self.enter_confirm_frames = max(1, enter_confirm_frames)
        self.exit_clear_seconds = max(0.1, exit_clear_seconds)
        self.max_frame_gap_seconds = max(0.5, max_frame_gap_seconds)

        self.state: PresenceState = "clear"
        self._pre_unknown_state: Literal["clear", "cat_on_desk"] = "clear"
        self._consecutive_enter_hits: int = 0
        self._entered_mono: float | None = None
        self._excluded_gap_seconds: float = 0.0
        self._last_obs_mono: float | None = None
        self._clear_since_mono: float | None = None
        self._peak_confidence: float = 0.0
        self._active_zones: set[str] = set()

    def update_thresholds(
        self,
        enter_confidence: float,
        stay_confidence: float,
        enter_confirm_frames: int,
        exit_clear_seconds: float,
        max_frame_gap_seconds: float | None = None,
    ) -> None:
        self.enter_confidence = enter_confidence
        self.stay_confidence = min(stay_confidence, enter_confidence)
        self.enter_confirm_frames = max(1, enter_confirm_frames)
        self.exit_clear_seconds = max(0.1, exit_clear_seconds)
        if max_frame_gap_seconds is not None:
            self.max_frame_gap_seconds = max(0.5, max_frame_gap_seconds)

    def reset(self) -> None:
        self.state = "clear"
        self._pre_unknown_state = "clear"
        self._consecutive_enter_hits = 0
        self._entered_mono = None
        self._excluded_gap_seconds = 0.0
        self._last_obs_mono = None
        self._clear_since_mono = None
        self._peak_confidence = 0.0
        self._active_zones.clear()

    def mark_unknown(self) -> None:
        """Mark state unknown during pause/camera outage without emitting bogus transitions."""
        if self.state != "unknown":
            self._pre_unknown_state = self.state
            self.state = "unknown"
        self._clear_since_mono = None
        self._consecutive_enter_hits = 0

    def step(
        self,
        now_mono: float,
        max_desk_cat_conf: float,
        zones: tuple[str, ...] = ("desk",),
        now_wall: float | None = None,
    ) -> StateTransition | None:
        """Advance state machine by one live frame observation (using monotonic clock)."""
        wall_ts = now_mono if now_wall is None else now_wall

        gap_delta = (now_mono - self._last_obs_mono) if self._last_obs_mono is not None else 0.0
        had_gap = self._last_obs_mono is not None and gap_delta > self.max_frame_gap_seconds
        was_unknown = self.state == "unknown"
        self._last_obs_mono = now_mono

        if was_unknown:
            self.state = self._pre_unknown_state
            self._clear_since_mono = None
            had_gap = True

        if had_gap:
            if self.state == "cat_on_desk" and gap_delta > 0.0:
                self._excluded_gap_seconds += gap_delta
            self._clear_since_mono = None
            if self.state == "clear":
                self._consecutive_enter_hits = 0

        if self.state == "clear":
            if max_desk_cat_conf >= self.enter_confidence:
                self._consecutive_enter_hits += 1
                self._peak_confidence = max(self._peak_confidence, max_desk_cat_conf)
                self._active_zones.update(zones)
                if self._consecutive_enter_hits >= self.enter_confirm_frames:
                    self.state = "cat_on_desk"
                    self._entered_mono = now_mono
                    self._excluded_gap_seconds = 0.0
                    self._clear_since_mono = None
                    return StateTransition(
                        event="cat_on_desk",
                        timestamp_wall=wall_ts,
                        confidence=round(max_desk_cat_conf, 4),
                        peak_confidence=round(self._peak_confidence, 4),
                        duration_seconds=None,
                        zones=tuple(sorted(self._active_zones)) or ("desk",),
                    )
            else:
                self._consecutive_enter_hits = 0
                self._peak_confidence = 0.0
                self._active_zones.clear()
            return None

        # Currently in cat_on_desk
        if max_desk_cat_conf >= self.stay_confidence:
            self._clear_since_mono = None
            self._peak_confidence = max(self._peak_confidence, max_desk_cat_conf)
            self._active_zones.update(zones)
            return None

        if self._clear_since_mono is None:
            self._clear_since_mono = now_mono
            return None

        if (now_mono - self._clear_since_mono) >= self.exit_clear_seconds:
            assert self._entered_mono is not None
            observed_duration = max(0.0, (now_mono - self._entered_mono) - self._excluded_gap_seconds)
            peak = self._peak_confidence
            zones_out = tuple(sorted(self._active_zones)) or ("desk",)
            self.reset()
            self._last_obs_mono = now_mono
            return StateTransition(
                event="cat_off_desk",
                timestamp_wall=wall_ts,
                confidence=round(max_desk_cat_conf, 4),
                peak_confidence=round(peak, 4),
                duration_seconds=round(observed_duration, 2),
                zones=zones_out,
            )

        return None

    def seconds_until_clear(self, now_mono: float) -> float | None:
        if self.state != "cat_on_desk":
            return None
        if self._clear_since_mono is None:
            return self.exit_clear_seconds
        return max(0.0, self.exit_clear_seconds - (now_mono - self._clear_since_mono))
