//! Decides which system errors are worth a push, so that a long or flapping outage
//! does not flood the phone.

use std::collections::HashMap;

/// Waiting time before each alert of a continuing outage. The last one repeats.
const BACKOFF_SECONDS: [f64; 4] = [0.0, 300.0, 1_800.0, 7_200.0];
/// After an announced recovery, a new outage must outlast this before it is announced.
const FLAP_COOLDOWN_SECONDS: f64 = 120.0;
/// After this long without an outage, the backoff starts over.
const QUIET_RESET_SECONDS: f64 = 1_800.0;

#[derive(Debug, Default)]
struct Incident {
    active: bool,
    /// Whether the current outage was announced. Only then does it back off, and
    /// only then is its end announced.
    notified_for_active: bool,
    sent_count: usize,
    last_sent: f64,
    last_recovery: Option<f64>,
    last_announced_recovery: Option<f64>,
}

/// Tracks one incident per error key. All times are monotonic seconds.
#[derive(Debug, Default)]
pub struct SystemIncidentTracker {
    incidents: HashMap<String, Incident>,
}

impl SystemIncidentTracker {
    /// Records that the error exists right now and returns whether to announce it.
    /// Call it repeatedly while the error lasts.
    pub fn report_error(&mut self, key: &str, now: f64) -> bool {
        let incident = self.incidents.entry(key.to_owned()).or_default();
        if !incident.active
            && incident
                .last_recovery
                .is_some_and(|at| now - at >= QUIET_RESET_SECONDS)
        {
            incident.sent_count = 0;
        }
        incident.active = true;

        let due = if incident.notified_for_active {
            let step = incident.sent_count.min(BACKOFF_SECONDS.len() - 1);
            now - incident.last_sent >= BACKOFF_SECONDS[step]
        } else {
            // Measured from the last *announced* recovery: counting silent ones too
            // would let a permanently flapping device stay silent forever.
            incident
                .last_announced_recovery
                .is_none_or(|at| now - at >= FLAP_COOLDOWN_SECONDS)
        };
        if due {
            incident.notified_for_active = true;
            incident.sent_count += 1;
            incident.last_sent = now;
        }
        due
    }

    /// Records that the error is gone and returns whether to announce the recovery,
    /// which is whenever the outage itself was announced.
    pub fn report_recovery(&mut self, key: &str, now: f64) -> bool {
        let Some(incident) = self.incidents.get_mut(key).filter(|i| i.active) else {
            return false;
        };
        incident.active = false;
        incident.last_recovery = Some(now);
        let announce = std::mem::take(&mut incident.notified_for_active);
        if announce {
            incident.last_announced_recovery = Some(now);
        }
        announce
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "camera";

    /// Reports the error every second and returns when it was announced.
    fn outage(tracker: &mut SystemIncidentTracker, from: u32, until: u32) -> Vec<u32> {
        (from..until)
            .filter(|t| tracker.report_error(KEY, f64::from(*t)))
            .collect()
    }

    #[test]
    fn a_sustained_outage_backs_off() {
        let mut tracker = SystemIncidentTracker::default();
        assert_eq!(
            outage(&mut tracker, 0, 20_000),
            [0, 300, 2_100, 9_300, 16_500]
        );
        assert!(tracker.report_recovery(KEY, 20_000.0));
        assert!(!tracker.report_recovery(KEY, 20_001.0));
    }

    #[test]
    fn an_outage_starting_in_the_cooldown_waits_it_out() {
        // Down at 0, up at 60, down again from 125 on. The cooldown ends at 180.
        let mut tracker = SystemIncidentTracker::default();
        assert!(tracker.report_error(KEY, 0.0));
        assert!(tracker.report_recovery(KEY, 60.0));
        assert!(!tracker.report_error(KEY, 125.0));
        assert!(!tracker.report_error(KEY, 170.0));
        assert!(tracker.report_error(KEY, 180.0));
    }

    #[test]
    fn a_delayed_announcement_still_gets_its_recovery() {
        // Down at 0, up at 1, down from 60 on, announced at 125, up at 170.
        let mut tracker = SystemIncidentTracker::default();
        assert!(tracker.report_error(KEY, 0.0));
        assert!(tracker.report_recovery(KEY, 1.0));
        assert!(!tracker.report_error(KEY, 60.0));
        assert!(tracker.report_error(KEY, 125.0));
        assert!(tracker.report_recovery(KEY, 170.0));
    }

    #[test]
    fn five_rapid_flaps_send_one_pair() {
        let mut tracker = SystemIncidentTracker::default();
        let mut sent = Vec::new();
        for flap in 0..5 {
            let start = f64::from(flap) * 10.0;
            sent.push((
                tracker.report_error(KEY, start),
                tracker.report_recovery(KEY, start + 5.0),
            ));
        }
        assert_eq!(sent[0], (true, true));
        assert!(sent[1..].iter().all(|pair| *pair == (false, false)));
    }

    #[test]
    fn three_flaps_then_a_sustained_outage_is_announced_after_the_cooldown() {
        let mut tracker = SystemIncidentTracker::default();
        for start in [0.0, 20.0, 40.0] {
            tracker.report_error(KEY, start);
            tracker.report_recovery(KEY, start + 10.0);
        }
        // The announced recovery was at 10, so the cooldown ends at 130. This is
        // the second alert, so the next one follows 1,800 s later, not 7,200 s.
        assert_eq!(outage(&mut tracker, 60, 5_000), [130, 1_930]);
        assert!(tracker.report_recovery(KEY, 5_000.0));
    }

    #[test]
    fn permanent_flapping_is_not_silenced_forever() {
        let mut tracker = SystemIncidentTracker::default();
        let announced = (0..60)
            .filter(|flap| {
                let start = f64::from(*flap) * 10.0;
                let announced = tracker.report_error(KEY, start);
                assert_eq!(tracker.report_recovery(KEY, start + 5.0), announced);
                announced
            })
            .count();
        assert_eq!(announced, 5);
    }

    #[test]
    fn a_quiet_period_resets_the_backoff() {
        let after_recovery_at = |quiet: u32| {
            let mut tracker = SystemIncidentTracker::default();
            assert_eq!(outage(&mut tracker, 0, 2_200), [0, 300, 2_100]);
            tracker.report_recovery(KEY, 2_200.0);
            let start = 2_200 + quiet;
            let sent = outage(&mut tracker, start, start + 1_000);
            sent.iter().map(|t| t - start).collect::<Vec<_>>()
        };
        assert_eq!(after_recovery_at(1_800), [0, 300]);
        assert_eq!(after_recovery_at(1_799), [0]);
    }

    #[test]
    fn keys_are_independent() {
        let mut tracker = SystemIncidentTracker::default();
        assert!(!tracker.report_recovery("camera", 0.0));
        assert!(tracker.report_error("camera", 0.0));
        assert!(tracker.report_error("storage", 1.0));
        assert!(!tracker.report_error("camera", 2.0));
    }
}
