//! Fast-on, debounced-off presence tracking on a monotonic clock.

use chrono::Utc;
use serde::{Deserialize, Serialize};

/// The longest pause between frames that still counts as continuous observation.
pub fn max_frame_gap_seconds(target_fps: f64) -> f64 {
    (2.5 / target_fps.max(0.2) + 1.0).max(3.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresenceState {
    Clear,
    CatOnDesk,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateTransition {
    /// `"cat_on_desk"`, `"cat_off_desk"` or `"unknown"`.
    pub event: String,
    pub state: PresenceState,
    /// The confidence of the frame that caused the transition.
    pub confidence: f64,
    /// Observed visit time so far. `None` for `"cat_on_desk"`.
    pub duration_seconds: Option<f64>,
    /// RFC 3339.
    pub timestamp_utc: String,
}

impl StateTransition {
    fn now(
        event: &str,
        state: PresenceState,
        confidence: f64,
        duration_seconds: Option<f64>,
    ) -> Self {
        let rounded = |value: f64, scale: f64| (value * scale).round() / scale;
        Self {
            event: event.to_owned(),
            state,
            confidence: rounded(confidence, 10_000.0),
            duration_seconds: duration_seconds.map(|seconds| rounded(seconds, 100.0)),
            timestamp_utc: Utc::now().to_rfc3339(),
        }
    }
}

/// Entering takes `enter_confirm_frames` consecutive frames at `enter_confidence`.
/// Leaving takes `exit_clear_seconds` of *observed* time below the lower
/// `stay_confidence`, so a curled-up or half-hidden cat does not flicker.
///
/// After [`Self::mark_unknown`] the next frame resumes the state from before the
/// outage. A visit that spans an outage therefore yields `cat_on_desk`, `unknown`
/// and one final `cat_off_desk`, whose duration leaves the outage out.
#[derive(Debug)]
pub struct DeskPresenceStateMachine {
    enter_confidence: f64,
    stay_confidence: f64,
    enter_confirm_frames: u32,
    exit_clear_seconds: f64,
    max_frame_gap: f64,

    state: PresenceState,
    /// Whether the cat was on the desk when last observed.
    cat_present: bool,
    enter_hits: u32,
    clear_since_mono: Option<f64>,
    last_step_mono: Option<f64>,
    last_confidence: f64,
    on_desk_active_seconds: f64,
}

impl DeskPresenceStateMachine {
    pub fn new(
        enter_conf: f64,
        stay_conf: f64,
        confirm_frames: u32,
        exit_clear_secs: f64,
        target_fps: f64,
    ) -> Self {
        let mut machine = Self {
            enter_confidence: 0.0,
            stay_confidence: 0.0,
            enter_confirm_frames: 1,
            exit_clear_seconds: 0.0,
            max_frame_gap: 0.0,
            state: PresenceState::Clear,
            cat_present: false,
            enter_hits: 0,
            clear_since_mono: None,
            last_step_mono: None,
            last_confidence: 0.0,
            on_desk_active_seconds: 0.0,
        };
        machine.update_thresholds(
            enter_conf,
            stay_conf,
            confirm_frames,
            exit_clear_secs,
            target_fps,
        );
        machine
    }

    /// Applies new settings without disturbing a visit in progress.
    pub fn update_thresholds(
        &mut self,
        enter_conf: f64,
        stay_conf: f64,
        confirm_frames: u32,
        exit_clear_secs: f64,
        target_fps: f64,
    ) {
        self.enter_confidence = enter_conf;
        self.stay_confidence = stay_conf.min(enter_conf);
        self.enter_confirm_frames = confirm_frames.max(1);
        self.exit_clear_seconds = exit_clear_secs.max(0.1);
        self.max_frame_gap = max_frame_gap_seconds(target_fps);
    }

    pub fn state(&self) -> PresenceState {
        self.state
    }

    /// Processes one frame. `max_desk_cat_conf` is `0.0` when no cat is on the desk.
    pub fn step(&mut self, max_desk_cat_conf: f64, now_mono: f64) -> Option<StateTransition> {
        if self.state == PresenceState::Unknown {
            self.reset_timers();
            self.state = if self.cat_present {
                PresenceState::CatOnDesk
            } else {
                PresenceState::Clear
            };
        } else {
            self.observe_until(now_mono);
        }
        self.last_step_mono = Some(now_mono);
        self.last_confidence = max_desk_cat_conf;

        if self.cat_present {
            self.step_present(max_desk_cat_conf, now_mono)
        } else {
            self.step_absent(max_desk_cat_conf)
        }
    }

    /// Call when frames stop being trustworthy: paused, camera lost, model failed.
    pub fn mark_unknown(&mut self, now_mono: f64) -> Option<StateTransition> {
        if self.state == PresenceState::Unknown {
            return None;
        }
        self.observe_until(now_mono);
        self.reset_timers();
        self.state = PresenceState::Unknown;
        self.cat_present.then(|| {
            StateTransition::now(
                "unknown",
                PresenceState::Unknown,
                self.last_confidence,
                Some(self.on_desk_active_seconds),
            )
        })
    }

    /// How much longer the desk must stay clear, or `None` if no cat is on it.
    pub fn seconds_until_clear(&self, now_mono: f64) -> Option<f64> {
        if self.state != PresenceState::CatOnDesk {
            return None;
        }
        let clear_for = self.clear_since_mono.map_or(0.0, |since| now_mono - since);
        Some((self.exit_clear_seconds - clear_for).clamp(0.0, self.exit_clear_seconds))
    }

    fn step_absent(&mut self, confidence: f64) -> Option<StateTransition> {
        if confidence < self.enter_confidence {
            self.enter_hits = 0;
            return None;
        }
        self.enter_hits += 1;
        if self.enter_hits < self.enter_confirm_frames {
            return None;
        }
        self.reset_timers();
        self.cat_present = true;
        self.on_desk_active_seconds = 0.0;
        self.state = PresenceState::CatOnDesk;
        Some(StateTransition::now(
            "cat_on_desk",
            self.state,
            confidence,
            None,
        ))
    }

    fn step_present(&mut self, confidence: f64, now_mono: f64) -> Option<StateTransition> {
        if confidence >= self.stay_confidence {
            self.clear_since_mono = None;
            return None;
        }
        let clear_since = *self.clear_since_mono.get_or_insert(now_mono);
        if now_mono - clear_since < self.exit_clear_seconds {
            return None;
        }
        self.reset_timers();
        self.cat_present = false;
        self.state = PresenceState::Clear;
        Some(StateTransition::now(
            "cat_off_desk",
            self.state,
            confidence,
            Some(self.on_desk_active_seconds),
        ))
    }

    /// Accounts for the time since the last frame. After a gap nothing is known
    /// about that time, so it counts neither as visit nor towards any timer.
    fn observe_until(&mut self, now_mono: f64) {
        let Some(last) = self.last_step_mono else {
            return;
        };
        let elapsed = now_mono - last;
        if elapsed > self.max_frame_gap {
            self.reset_timers();
        } else if self.cat_present {
            self.on_desk_active_seconds += elapsed.max(0.0);
        }
    }

    fn reset_timers(&mut self) {
        self.enter_hits = 0;
        self.clear_since_mono = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two frames to enter, 6 s to leave, at 1 fps (3.5 s maximum gap).
    fn machine() -> DeskPresenceStateMachine {
        DeskPresenceStateMachine::new(0.45, 0.25, 2, 6.0, 1.0)
    }

    fn enter(machine: &mut DeskPresenceStateMachine, at: f64) {
        assert_eq!(machine.step(0.8, at - 1.0), None);
        let on = machine.step(0.8, at).expect("entered");
        assert_eq!(on.event, "cat_on_desk");
        assert_eq!(on.state, PresenceState::CatOnDesk);
        assert_eq!((on.confidence, on.duration_seconds), (0.8, None));
    }

    #[test]
    fn entering_needs_consecutive_frames_at_the_enter_threshold() {
        let mut m = machine();
        assert_eq!(m.step(0.9, 0.0), None);
        assert_eq!(m.step(0.44, 1.0), None);
        assert_eq!(m.step(0.45, 2.0), None);
        assert_eq!(m.state(), PresenceState::Clear);
        assert!(m.step(0.45, 3.0).is_some());
        assert_eq!(m.state(), PresenceState::CatOnDesk);
    }

    #[test]
    fn staying_uses_the_lower_threshold_and_restarts_the_clear_timer() {
        let mut m = machine();
        enter(&mut m, 1.0);
        assert_eq!(m.seconds_until_clear(1.0), Some(6.0));
        for t in 2..7 {
            assert_eq!(m.step(0.0, f64::from(t)), None);
        }
        assert_eq!(m.seconds_until_clear(6.0), Some(2.0));
        assert_eq!(m.step(0.25, 7.0), None);
        assert_eq!(m.seconds_until_clear(7.0), Some(6.0));
        for t in 8..14 {
            assert_eq!(m.step(0.24, f64::from(t)), None, "{t}");
        }
        let off = m.step(0.1, 14.0).expect("left");
        assert_eq!(off.event, "cat_off_desk");
        assert_eq!(off.state, PresenceState::Clear);
        assert_eq!(off.duration_seconds, Some(13.0));
        assert_eq!(m.seconds_until_clear(14.0), None);
    }

    #[test]
    fn a_gap_restarts_confirmation() {
        let mut m = machine();
        assert_eq!(m.step(0.9, 0.0), None);
        assert_eq!(m.step(0.9, 60.0), None);
        assert!(m.step(0.9, 61.0).is_some());
    }

    #[test]
    fn a_gap_neither_clears_the_desk_nor_counts_as_visit_time() {
        let mut m = machine();
        enter(&mut m, 1.0);
        assert_eq!(m.step(0.0, 2.0), None);
        // Ten hours of sleep. The clear timer must start over afterwards.
        assert_eq!(m.step(0.0, 36_002.0), None);
        assert_eq!(m.seconds_until_clear(36_002.0), Some(6.0));
        let mut off = None;
        for t in 1..=6 {
            assert_eq!(off, None);
            off = m.step(0.0, 36_002.0 + f64::from(t));
        }
        assert_eq!(off.expect("left").duration_seconds, Some(7.0));
    }

    #[test]
    fn unknown_is_announced_only_during_a_visit() {
        let mut m = machine();
        assert_eq!(m.mark_unknown(0.0), None);
        assert_eq!(m.state(), PresenceState::Unknown);
        assert_eq!(m.step(0.0, 1.0), None);
        assert_eq!(m.state(), PresenceState::Clear);

        enter(&mut m, 3.0);
        assert_eq!(m.step(0.7, 5.0), None);
        let unknown = m.mark_unknown(6.0).expect("announced");
        assert_eq!(unknown.event, "unknown");
        assert_eq!(unknown.state, PresenceState::Unknown);
        assert_eq!(unknown.confidence, 0.7);
        assert_eq!(unknown.duration_seconds, Some(3.0));
        assert_eq!(m.mark_unknown(7.0), None);
        assert_eq!(m.seconds_until_clear(7.0), None);
    }

    #[test]
    fn a_visit_resumes_after_unknown_without_the_outage_in_its_duration() {
        let mut m = machine();
        enter(&mut m, 1.0);
        m.mark_unknown(3.0).expect("announced");
        assert_eq!(m.step(0.8, 1_000.0), None);
        assert_eq!(m.state(), PresenceState::CatOnDesk);
        assert_eq!(m.step(0.8, 1_002.0), None);
        let mut off = None;
        for t in 0..=6 {
            off = m.step(0.0, 1_003.0 + f64::from(t));
        }
        // 1..3 before the outage and 1000..1009 after it.
        assert_eq!(off.expect("left").duration_seconds, Some(11.0));
    }

    #[test]
    fn even_a_short_pause_is_excluded_and_restarts_the_timers() {
        let mut m = machine();
        assert_eq!(m.step(0.9, 0.0), None);
        m.mark_unknown(0.5);
        assert_eq!(m.step(0.9, 1.0), None, "confirmation starts over");
        assert!(m.step(0.9, 2.0).is_some());

        assert_eq!(m.step(0.0, 3.0), None);
        m.mark_unknown(3.0);
        assert_eq!(m.step(0.0, 5.0), None);
        assert_eq!(m.seconds_until_clear(5.0), Some(6.0));
        assert_eq!(m.on_desk_active_seconds, 1.0);
    }

    #[test]
    fn the_allowed_gap_follows_the_frame_rate() {
        assert_eq!(max_frame_gap_seconds(30.0), 3.0);
        assert_eq!(max_frame_gap_seconds(0.5), 6.0);
        assert_eq!(max_frame_gap_seconds(0.0), 13.5);

        // One frame every 3.33 s must still be able to confirm a cat.
        let mut slow = DeskPresenceStateMachine::new(0.45, 0.25, 2, 6.0, 0.3);
        assert_eq!(slow.step(0.8, 0.0), None);
        assert!(slow.step(0.8, 3.33).is_some());
    }

    #[test]
    fn thresholds_can_change_during_a_visit() {
        let mut m = machine();
        enter(&mut m, 1.0);
        m.update_thresholds(0.3, 0.9, 0, 1.0, 4.0);
        assert_eq!(m.state(), PresenceState::CatOnDesk);
        // The stay threshold is capped at the enter threshold.
        assert_eq!(m.step(0.3, 2.0), None);
        assert_eq!(m.seconds_until_clear(2.0), Some(1.0));
        assert_eq!(m.step(0.0, 3.0), None);
        assert!(m.step(0.0, 4.0).is_some());
    }
}
