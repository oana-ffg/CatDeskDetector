"""Unit tests for asymmetric Schmitt-trigger DeskPresenceStateMachine and gap handling."""

from __future__ import annotations

from cat_desk_detector.state_machine import DeskPresenceStateMachine


def test_fast_enter_requires_consecutive_frames() -> None:
    sm = DeskPresenceStateMachine(
        enter_confidence=0.40,
        stay_confidence=0.22,
        enter_confirm_frames=2,
        exit_clear_seconds=5.0,
    )
    assert sm.step(now_mono=1.0, max_desk_cat_conf=0.60) is None
    assert sm.state == "clear"

    # Single miss resets enter counter
    assert sm.step(now_mono=1.25, max_desk_cat_conf=0.10) is None
    assert sm.step(now_mono=1.50, max_desk_cat_conf=0.55) is None
    tr = sm.step(now_mono=1.75, max_desk_cat_conf=0.72, zones=("desk",), now_wall=1700000001.75)
    assert tr is not None
    assert tr.event == "cat_on_desk"
    assert tr.confidence == 0.72
    assert tr.peak_confidence == 0.72
    assert sm.state == "cat_on_desk"


def test_stay_hysteresis_prevents_flicker_and_debounces_exit() -> None:
    sm = DeskPresenceStateMachine(
        enter_confidence=0.40,
        stay_confidence=0.22,
        enter_confirm_frames=1,
        exit_clear_seconds=6.0,
    )
    tr_on = sm.step(now_mono=10.0, max_desk_cat_conf=0.80)
    assert tr_on is not None and tr_on.event == "cat_on_desk"

    # Confidence drops below enter (0.40) but stays above stay (0.22): must remain ON
    assert sm.step(now_mono=12.0, max_desk_cat_conf=0.25) is None
    assert sm.state == "cat_on_desk"

    # First miss starts observed clear timer at t=13.0
    assert sm.step(now_mono=13.0, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=15.0, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=17.5, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=18.9, max_desk_cat_conf=0.0) is None
    assert sm.state == "cat_on_desk"

    # At 6.0s of observed clear time (13.0 + 6.0 = 19.0): emits cat_off_desk
    tr_off = sm.step(now_mono=19.0, max_desk_cat_conf=0.0)
    assert tr_off is not None
    assert tr_off.event == "cat_off_desk"
    assert tr_off.duration_seconds == 9.0
    assert tr_off.peak_confidence == 0.80
    assert sm.state == "clear"


def test_observation_gap_or_pause_does_not_count_as_clear() -> None:
    """Regression #13: after sleep/outage/pause, one miss must NOT instantly emit cat_off_desk."""
    sm = DeskPresenceStateMachine(
        enter_confidence=0.40,
        stay_confidence=0.22,
        enter_confirm_frames=1,
        exit_clear_seconds=6.0,
        max_frame_gap_seconds=3.0,
    )
    assert sm.step(now_mono=10.0, max_desk_cat_conf=0.80) is not None
    assert sm.state == "cat_on_desk"

    # Simulate a 3600s sleep/outage
    sm.mark_unknown()
    assert sm.state == "unknown"

    # First resumed frame sees no cat -> resumes cat_on_desk and STARTS clear timer fresh
    assert sm.step(now_mono=3610.0, max_desk_cat_conf=0.0) is None
    assert sm.state == "cat_on_desk"
    assert sm.step(now_mono=3612.0, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=3614.0, max_desk_cat_conf=0.0) is None
    assert sm.step(now_mono=3615.9, max_desk_cat_conf=0.0) is None
    tr_off = sm.step(now_mono=3616.0, max_desk_cat_conf=0.0)
    assert tr_off is not None and tr_off.event == "cat_off_desk"
