use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

pub const EVENT_DRIVEN_WINDOWS_TTL_MS: u64 = 1000;

pub fn effective_windows_ttl(hook_active: bool) -> Duration {
    Duration::from_millis(if hook_active {
        EVENT_DRIVEN_WINDOWS_TTL_MS
    } else {
        crate::window_find::VISIBLE_WINDOWS_TTL_MS
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinEventNotice {
    pub kind: String,
    pub hwnd: u64,
    pub title: String,
    pub exe: String,
}

#[derive(Default)]
struct BusState {
    pending: VecDeque<WinEventNotice>,
    structural_dirty: bool,
}

pub struct WinEventBus {
    generation: AtomicU64,
    active: AtomicBool,
    notify: Notify,
    state: Mutex<BusState>,
}

impl WinEventBus {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            active: AtomicBool::new(false),
            notify: Notify::new(),
            state: Mutex::new(BusState::default()),
        })
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn push(&self, notice: WinEventNotice) -> bool {
        if let Ok(mut st) = self.state.lock() {
            if matches!(
                notice.kind.as_str(),
                "window_focus" | "window_create" | "window_destroy" | "dialog_opened" | "dialog_closed"
            ) {
                st.structural_dirty = true;
            }
            if st.pending.len() >= 128 {
                st.pending.pop_front();
            }
            st.pending.push_back(notice);
        }
        crate::window_find::invalidate_visible_windows_cache();
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
        true
    }

    pub fn drain_pending_with_structural(&self) -> (Vec<WinEventNotice>, bool) {
        self.state
            .lock()
            .map(|mut st| {
                let items = st.pending.drain(..).collect();
                let dirty = std::mem::take(&mut st.structural_dirty);
                (items, dirty)
            })
            .unwrap_or_default()
    }

    pub async fn wait_change(&self, seen_gen: u64, timeout: Duration) -> u64 {
        let now_gen = self.generation.load(Ordering::Acquire);
        if now_gen != seen_gen {
            return now_gen;
        }
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.generation.load(Ordering::Acquire) != seen_gen {
            return self.generation.load(Ordering::Acquire);
        }
        let _ = tokio::time::timeout(timeout, notified).await;
        self.generation.load(Ordering::Acquire)
    }
}

pub struct WinEventMonitor {
    bus: Arc<WinEventBus>,
}

impl WinEventMonitor {
    pub fn start() -> Self {
        Self {
            bus: WinEventBus::new(),
        }
    }

    pub fn bus(&self) -> Arc<WinEventBus> {
        Arc::clone(&self.bus)
    }

    pub fn is_active(&self) -> bool {
        self.bus.is_active()
    }
}
