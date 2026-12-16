use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    NoSession,
    Locked,
}

#[derive(Debug, Default)]
struct ActivityState {
    connected_sessions: u32,
    locked: bool,
}

/// Shared activity gate for background work: capture, overlay rendering, UIA
/// refreshes and input hooks stop when no hub session is connected or while
/// the interactive session is locked. Waiters block on a condition variable
/// instead of polling.
#[derive(Debug, Default)]
pub struct ActivityGate {
    state: Mutex<ActivityState>,
    changed: Condvar,
    generation: AtomicU64,
}

impl ActivityGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_session_connected(&self, connected: bool) {
        self.update(|state| {
            let next = u32::from(connected);
            if state.connected_sessions == next {
                false
            } else {
                state.connected_sessions = next;
                true
            }
        });
    }

    /// Marks one hub session connected; overlapping reconnect/mode-switch
    /// sessions keep the gate active until the last one ends.
    pub fn begin_session(&self) {
        self.update(|state| {
            state.connected_sessions = state.connected_sessions.saturating_add(1);
            true
        });
    }

    pub fn end_session(&self) {
        self.update(|state| {
            if state.connected_sessions == 0 {
                false
            } else {
                state.connected_sessions -= 1;
                true
            }
        });
    }

    pub fn set_locked(&self, locked: bool) {
        self.update(|state| {
            if state.locked == locked {
                false
            } else {
                state.locked = locked;
                true
            }
        });
    }

    fn update(&self, change: impl FnOnce(&mut ActivityState) -> bool) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if change(&mut state) {
            self.generation.fetch_add(1, Ordering::Release);
            self.changed.notify_all();
        }
    }

    pub fn is_session_connected(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .connected_sessions
            > 0
    }

    pub fn is_locked(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .locked
    }

    pub fn is_active(&self) -> bool {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.connected_sessions > 0 && !state.locked
    }

    pub fn pause_reason(&self) -> Option<PauseReason> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.locked {
            Some(PauseReason::Locked)
        } else if state.connected_sessions == 0 {
            Some(PauseReason::NoSession)
        } else {
            None
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Wakes every waiter without changing activity, used on shutdown.
    pub fn pulse(&self) {
        let _state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.generation.fetch_add(1, Ordering::Release);
        self.changed.notify_all();
    }

    /// Blocks until the generation differs from `seen_generation`.
    pub fn wait_for_change(&self, seen_generation: u64) -> u64 {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            let current = self.generation.load(Ordering::Acquire);
            if current != seen_generation {
                return current;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Like [`Self::wait_for_change`] with a bounded wait so a shutdown race
    /// can never leave a worker parked forever.
    pub fn wait_for_change_timeout(&self, seen_generation: u64, timeout: Duration) -> u64 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let current = self.generation.load(Ordering::Acquire);
        if current != seen_generation {
            return current;
        }
        let (state, _) = self
            .changed
            .wait_timeout(state, timeout)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(state);
        self.generation.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn pauses_without_a_session_or_when_locked() {
        let gate = ActivityGate::new();
        assert!(!gate.is_active());
        assert_eq!(gate.pause_reason(), Some(PauseReason::NoSession));

        gate.set_session_connected(true);
        assert!(gate.is_active());
        assert_eq!(gate.pause_reason(), None);

        gate.set_locked(true);
        assert!(!gate.is_active());
        assert_eq!(gate.pause_reason(), Some(PauseReason::Locked));

        gate.set_locked(false);
        assert!(gate.is_active());
        gate.set_session_connected(false);
        assert!(!gate.is_active());
        assert_eq!(gate.pause_reason(), Some(PauseReason::NoSession));
    }

    #[test]
    fn unlocked_session_wakes_a_blocked_waiter() {
        let gate = Arc::new(ActivityGate::new());
        gate.set_session_connected(true);
        gate.set_locked(true);
        let seen = gate.generation();
        let waiter_gate = Arc::clone(&gate);
        let waiter = std::thread::spawn(move || {
            let _ = waiter_gate.wait_for_change(seen);
            waiter_gate.is_active()
        });
        std::thread::sleep(Duration::from_millis(20));
        gate.set_locked(false);
        let active = waiter.join().expect("waiter thread");
        assert!(active, "unlock should release the capture gate");
    }

    #[test]
    fn overlapping_sessions_keep_the_gate_active_until_the_last_ends() {
        let gate = ActivityGate::new();
        gate.begin_session();
        gate.begin_session();
        gate.end_session();
        assert!(gate.is_session_connected());
        assert!(gate.is_active());
        gate.end_session();
        assert!(!gate.is_session_connected());
        assert!(!gate.is_active());
    }
}
