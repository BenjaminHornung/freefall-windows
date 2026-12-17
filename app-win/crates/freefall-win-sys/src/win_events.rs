//! Out-of-context Win32 `SetWinEventHook` monitor for low-latency window and
//! dialog change push notifications.
//!
//! Instead of waking only on the 250 ms capture tick or polling every 50–60 ms
//! in `wait_ui` / `expect`, this hook invalidates the visible-window cache and
//! notifies waiters the moment a top-level window changes foreground, opens a
//! modal dialog, appears/disappears, or changes its title.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Notify;

const EVENT_SYSTEM_FOREGROUND: u32 = 0x0003;
const EVENT_SYSTEM_MENUPOPUPSTART: u32 = 0x0006;
const EVENT_SYSTEM_MENUPOPUPEND: u32 = 0x0007;
const EVENT_SYSTEM_DIALOGSTART: u32 = 0x0010;
const EVENT_SYSTEM_DIALOGEND: u32 = 0x0011;
const EVENT_OBJECT_CREATE: u32 = 0x8000;
const EVENT_OBJECT_DESTROY: u32 = 0x8001;
const EVENT_OBJECT_SHOW: u32 = 0x8002;
const EVENT_OBJECT_HIDE: u32 = 0x8003;
const EVENT_OBJECT_NAMECHANGE: u32 = 0x800C;

/// Bounded pending queue so an event storm cannot grow memory without bound.
const MAX_PENDING_NOTICES: usize = 32;
/// Bounded HWND -> (title, exe) metadata cache used to classify destroy events
/// whose HWND no longer reports a title or owning process.
const MAX_WINDOW_METADATA: usize = 256;
/// Identical notices inside this window are coalesced into one push.
const NOTICE_COALESCE_WINDOW: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinEventNotice {
    pub kind: String,
    pub hwnd: isize,
    pub title: String,
    pub exe: String,
}

/// Event-driven window-list cache TTL when `SetWinEventHook` is actively
/// invalidating the cache on every top-level window change.
pub const EVENT_DRIVEN_WINDOWS_TTL_MS: u64 = 1000;

/// Returns the effective cache TTL: 1000 ms when event push invalidates the
/// cache on change, otherwise the baseline 100 ms polling TTL.
pub fn effective_windows_ttl(hook_active: bool) -> Duration {
    if hook_active {
        Duration::from_millis(EVENT_DRIVEN_WINDOWS_TTL_MS)
    } else {
        Duration::from_millis(crate::window_find::VISIBLE_WINDOWS_TTL_MS)
    }
}

/// Pure predicate deciding whether a WinEvent belongs to a top-level window
/// transition we care about, filtering out noisy child-control events.
///
/// Kinds match Brain's `UiEpochTracker` structural event vocabulary
/// (`window_focus`, `dialog_opened`, `dialog_closed`, `dialog_end`,
/// `menu_opened`, `menu_closed`, `window_create`, `window_destroy`,
/// `window_show`, `window_hide`) so pushed events advance the UI epoch without
/// translation. Menus keep their own open/close kinds: reusing the dialog kinds
/// corrupted Brain's `modal_active` state.
pub fn classify_win_event(event: u32, id_object: i32, id_child: i32) -> Option<&'static str> {
    const OBJID_WINDOW: i32 = 0;

    match event {
        EVENT_SYSTEM_FOREGROUND => Some("window_focus"),
        EVENT_SYSTEM_MENUPOPUPSTART => Some("menu_opened"),
        EVENT_SYSTEM_MENUPOPUPEND => Some("menu_closed"),
        EVENT_SYSTEM_DIALOGSTART => Some("dialog_opened"),
        EVENT_SYSTEM_DIALOGEND => Some("dialog_end"),
        EVENT_OBJECT_CREATE if id_object == OBJID_WINDOW && id_child == 0 => Some("window_create"),
        EVENT_OBJECT_DESTROY if id_object == OBJID_WINDOW && id_child == 0 => Some("window_destroy"),
        EVENT_OBJECT_SHOW if id_object == OBJID_WINDOW && id_child == 0 => Some("window_show"),
        EVENT_OBJECT_HIDE if id_object == OBJID_WINDOW && id_child == 0 => Some("window_hide"),
        EVENT_OBJECT_NAMECHANGE if id_object == OBJID_WINDOW && id_child == 0 => Some("title"),
        _ => None,
    }
}

/// True for structural window/dialog/menu transitions that advance Brain's UI
/// epoch and make cached UIA snapshots stale.
pub fn is_structural_kind(kind: &str) -> bool {
    matches!(
        kind,
        "window_focus"
            | "dialog_opened"
            | "dialog_closed"
            | "dialog_end"
            | "menu_opened"
            | "menu_closed"
            | "window_create"
            | "window_destroy"
            | "window_show"
            | "window_hide"
    )
}

/// True for OLE helper-window destroy churn that must not wake waiters or
/// advance Brain's UI epoch, matching `epoch_guard.py`.
pub fn is_noisy_ole_window(kind: &str, title: &str) -> bool {
    kind.eq_ignore_ascii_case("window_destroy")
        && matches!(
            title.trim().to_ascii_lowercase().as_str(),
            "olemainthreadwndname" | "olechannelwnd"
        )
}

struct BusState {
    pending: VecDeque<WinEventNotice>,
    last_accepted: Option<(WinEventNotice, Instant)>,
    /// Last-known (title, exe) per HWND for live window events, so destroy
    /// events can still be classified after the HWND stops reporting them.
    window_meta: HashMap<isize, (String, String)>,
    /// Insertion order for FIFO eviction of `window_meta` (stale entries are
    /// skipped when they surface at the front).
    window_meta_order: VecDeque<isize>,
    /// Set whenever any structural notice is accepted; survives queue eviction
    /// until `drain_pending_with_structural` consumes it.
    structural_dirty: bool,
}

/// Shared signal bus fed by `SetWinEventHook` (and tests).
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
            state: Mutex::new(BusState {
                pending: VecDeque::new(),
                last_accepted: None,
                window_meta: HashMap::new(),
                window_meta_order: VecDeque::new(),
                structural_dirty: false,
            }),
        })
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Publishes a notice unless it is OLE noise or a rapid duplicate. Returns
    /// `true` when the notice was accepted and woke subscribers.
    pub fn push(&self, notice: WinEventNotice) -> bool {
        self.push_at(notice, Instant::now())
    }

    fn push_at(&self, mut notice: WinEventNotice, now: Instant) -> bool {
        {
            let Ok(mut state) = self.state.lock() else {
                return false;
            };
            match notice.kind.as_str() {
                "window_create" | "window_show" | "window_focus" | "title" => {
                    if !notice.title.trim().is_empty() || !notice.exe.trim().is_empty() {
                        if !state.window_meta.contains_key(&notice.hwnd) {
                            state.window_meta_order.push_back(notice.hwnd);
                        }
                        state.window_meta.insert(
                            notice.hwnd,
                            (notice.title.clone(), notice.exe.clone()),
                        );
                        while state.window_meta.len() > MAX_WINDOW_METADATA {
                            let Some(oldest) = state.window_meta_order.pop_front() else {
                                break;
                            };
                            state.window_meta.remove(&oldest);
                        }
                    }
                }
                "window_destroy" => {
                    if let Some((title, exe)) = state.window_meta.remove(&notice.hwnd) {
                        if notice.title.trim().is_empty() && !title.trim().is_empty() {
                            notice.title = title;
                        }
                        if notice.exe.trim().is_empty() && !exe.trim().is_empty() {
                            notice.exe = exe;
                        }
                    }
                    state
                        .window_meta_order
                        .retain(|&hwnd| hwnd != notice.hwnd);
                }
                _ => {}
            }
            if is_noisy_ole_window(&notice.kind, &notice.title) {
                return false;
            }
            if notice.kind == "window_destroy"
                && notice.title.trim().is_empty()
                && notice.exe.trim().is_empty()
            {
                return false;
            }
            if let Some((last, last_at)) = state.last_accepted.as_ref() {
                if *last == notice
                    && now.saturating_duration_since(*last_at) < NOTICE_COALESCE_WINDOW
                {
                    return false;
                }
            }
            state.last_accepted = Some((notice.clone(), now));
            if is_structural_kind(&notice.kind) {
                state.structural_dirty = true;
            }
            if state.pending.len() >= MAX_PENDING_NOTICES {
                state.pending.pop_front();
            }
            state.pending.push_back(notice);
        }
        crate::window_find::invalidate_visible_windows_cache();
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
        true
    }

    pub fn take_latest(&self) -> Option<WinEventNotice> {
        self.state
            .lock()
            .ok()
            .and_then(|mut state| state.pending.pop_back())
    }

    /// Removes and returns every pending notice in arrival order.
    pub fn drain_pending(&self) -> Vec<WinEventNotice> {
        self.state
            .lock()
            .map(|mut state| state.pending.drain(..).collect())
            .unwrap_or_default()
    }

    /// Atomically removes all pending notices and returns the latched
    /// structural-dirty flag (cleared by this call). The latch remembers any
    /// structural transition even when a burst evicted it from the bounded queue.
    pub fn drain_pending_with_structural(&self) -> (Vec<WinEventNotice>, bool) {
        self.state
            .lock()
            .map(|mut state| {
                let notices = state.pending.drain(..).collect();
                let structural_dirty = std::mem::take(&mut state.structural_dirty);
                (notices, structural_dirty)
            })
            .unwrap_or_default()
    }

    /// Wait until a new WinEvent arrives after `seen_gen`, or until `timeout`
    /// elapses (polling fallback). Returns the current generation.
    pub async fn wait_change(&self, seen_gen: u64, timeout: Duration) -> u64 {
        let now_gen = self.generation.load(Ordering::Acquire);
        if now_gen != seen_gen {
            return now_gen;
        }
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Register the waiter BEFORE rechecking generation so a concurrent
        // `notify_waiters()` can never be lost before the first poll.
        notified.as_mut().enable();
        let recheck = self.generation.load(Ordering::Acquire);
        if recheck != seen_gen {
            return recheck;
        }
        let _ = tokio::time::timeout(timeout, notified).await;
        self.generation.load(Ordering::Acquire)
    }
}

pub struct WinEventMonitor {
    bus: Arc<WinEventBus>,
    #[cfg(windows)]
    stopping: Arc<AtomicBool>,
    #[cfg(windows)]
    thread_id: Arc<AtomicU64>,
    #[cfg(windows)]
    join: Option<std::thread::JoinHandle<()>>,
}

impl WinEventMonitor {
    pub fn start() -> Self {
        let bus = WinEventBus::new();
        #[cfg(windows)]
        {
            let stopping = Arc::new(AtomicBool::new(false));
            let (thread_id, join) =
                win_impl::spawn_hook_thread(Arc::clone(&bus), Arc::clone(&stopping));
            Self {
                bus,
                stopping,
                thread_id,
                join: Some(join),
            }
        }
        #[cfg(not(windows))]
        {
            Self { bus }
        }
    }

    pub fn bus(&self) -> Arc<WinEventBus> {
        Arc::clone(&self.bus)
    }

    pub fn is_active(&self) -> bool {
        self.bus.is_active()
    }
}

#[cfg(windows)]
impl Drop for WinEventMonitor {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        let tid = self.thread_id.load(Ordering::Acquire) as u32;
        if tid != 0 {
            for _ in 0..10 {
                let posted = unsafe {
                    windows::Win32::UI::WindowsAndMessaging::PostThreadMessageW(
                        tid,
                        windows::Win32::UI::WindowsAndMessaging::WM_QUIT,
                        windows::Win32::Foundation::WPARAM(0),
                        windows::Win32::Foundation::LPARAM(0),
                    )
                    .is_ok()
                };
                if posted {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
        self.bus.active.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
mod win_impl {
    use super::{
        classify_win_event, is_noisy_ole_window, WinEventBus, WinEventNotice,
        EVENT_SYSTEM_DIALOGEND, EVENT_SYSTEM_DIALOGSTART, EVENT_SYSTEM_FOREGROUND,
        EVENT_SYSTEM_MENUPOPUPEND, EVENT_SYSTEM_MENUPOPUPSTART, EVENT_OBJECT_CREATE,
        EVENT_OBJECT_HIDE, EVENT_OBJECT_NAMECHANGE,
    };
    use std::cell::RefCell;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows::core::PWSTR;
    use windows::Win32::Foundation::{CloseHandle, HWND};
    use windows::Win32::System::Threading::{
        GetCurrentThreadId, OpenProcess, QueryFullProcessImageNameW,
        PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetAncestor, GetMessageW, GetWindowTextW, GetWindowThreadProcessId,
        IsWindowVisible, PeekMessageW, TranslateMessage, GA_ROOT, MSG, PM_NOREMOVE,
        WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS,
    };

    thread_local! {
        static HOOK_BUS: RefCell<Option<Arc<WinEventBus>>> = const { RefCell::new(None) };
    }

    unsafe fn read_window_title_exe(hwnd: HWND) -> (String, String) {
        let mut buf = [0u16; 256];
        let n = GetWindowTextW(hwnd, &mut buf);
        let title = if n > 0 {
            OsString::from_wide(&buf[..n as usize])
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            String::new()
        };
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let mut exe = String::new();
        if pid != 0 {
            if let Ok(proc_handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                let mut path_buf = [0u16; 512];
                let mut len = path_buf.len() as u32;
                if QueryFullProcessImageNameW(
                    proc_handle,
                    PROCESS_NAME_WIN32,
                    PWSTR(path_buf.as_mut_ptr()),
                    &mut len,
                )
                .is_ok()
                {
                    let full = OsString::from_wide(&path_buf[..len as usize])
                        .to_string_lossy()
                        .into_owned();
                    exe = Path::new(&full)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&full)
                        .to_string();
                }
                let _ = CloseHandle(proc_handle);
            }
        }
        (title, exe)
    }

    unsafe extern "system" fn win_event_proc(
        _hook: HWINEVENTHOOK,
        event: u32,
        hwnd: HWND,
        id_object: i32,
        id_child: i32,
        _event_thread: u32,
        _event_time: u32,
    ) {
        let Some(kind) = classify_win_event(event, id_object, id_child) else {
            return;
        };
        if hwnd.0.is_null() {
            return;
        }
        // Only track top-level windows (or modal dialogs); ignore child HWNDs.
        // Popup menu windows are top-level surfaces too, but keep a bypass in
        // case a shell menu reports its owner as the root.
        let is_menu_popup =
            event == EVENT_SYSTEM_MENUPOPUPSTART || event == EVENT_SYSTEM_MENUPOPUPEND;
        if !is_menu_popup {
            let root = GetAncestor(hwnd, GA_ROOT);
            if !root.0.is_null() && root != hwnd {
                return;
            }
        }
        // Filter invisible noise on show/create/title events, but always let
        // hide/destroy/dialog_end through so closings invalidate immediately.
        if matches!(kind, "window_create" | "window_show" | "title")
            && !IsWindowVisible(hwnd).as_bool()
        {
            return;
        }
        let (title, exe) = read_window_title_exe(hwnd);
        if is_noisy_ole_window(kind, &title) {
            return;
        }
        if matches!(kind, "title" | "window_create" | "window_show")
            && title.is_empty()
            && exe.is_empty()
        {
            return;
        }
        HOOK_BUS.with(|slot| {
            if let Ok(guard) = slot.try_borrow() {
                if let Some(bus) = guard.as_ref() {
                    bus.push(WinEventNotice {
                        kind: kind.to_string(),
                        hwnd: hwnd.0 as isize,
                        title,
                        exe,
                    });
                }
            }
        });
    }

    pub fn spawn_hook_thread(
        bus: Arc<WinEventBus>,
        stopping: Arc<std::sync::atomic::AtomicBool>,
    ) -> (Arc<AtomicU64>, std::thread::JoinHandle<()>) {
        let thread_id = Arc::new(AtomicU64::new(0));
        let tid_clone = Arc::clone(&thread_id);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<u32>(1);
        let handle = std::thread::Builder::new()
            .name("freefall-win-events".into())
            .spawn(move || unsafe {
                let tid = GetCurrentThreadId();
                // Force creation of the Win32 thread message queue BEFORE
                // advertising `tid` so `PostThreadMessageW(WM_QUIT)` in Drop
                // can never fail with ERROR_INVALID_THREAD_ID.
                let mut msg = MSG::default();
                let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                tid_clone.store(tid as u64, Ordering::Release);
                let _ = ready_tx.send(tid);

                if stopping.load(Ordering::Acquire) {
                    return;
                }

                HOOK_BUS.with(|slot| {
                    *slot.borrow_mut() = Some(Arc::clone(&bus));
                });

                let flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS;
                let h1 = SetWinEventHook(
                    EVENT_SYSTEM_FOREGROUND,
                    EVENT_SYSTEM_FOREGROUND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    flags,
                );
                let h2 = SetWinEventHook(
                    EVENT_SYSTEM_DIALOGSTART,
                    EVENT_SYSTEM_DIALOGEND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    flags,
                );
                let h3 = SetWinEventHook(
                    EVENT_OBJECT_CREATE,
                    EVENT_OBJECT_HIDE,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    flags,
                );
                let h4 = SetWinEventHook(
                    EVENT_OBJECT_NAMECHANGE,
                    EVENT_OBJECT_NAMECHANGE,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    flags,
                );
                let h5 = SetWinEventHook(
                    EVENT_SYSTEM_MENUPOPUPSTART,
                    EVENT_SYSTEM_MENUPOPUPEND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    flags,
                );

                let any_ok = !h1.is_invalid()
                    || !h2.is_invalid()
                    || !h3.is_invalid()
                    || !h4.is_invalid()
                    || !h5.is_invalid();
                bus.active.store(any_ok, Ordering::Release);

                if any_ok && !stopping.load(Ordering::Acquire) {
                    loop {
                        let res = GetMessageW(&mut msg, None, 0, 0);
                        if res.0 <= 0 {
                            break;
                        }
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                }

                for h in [h1, h2, h3, h4, h5] {
                    if !h.is_invalid() {
                        let _ = UnhookWinEvent(h);
                    }
                }
                bus.active.store(false, Ordering::Release);
                HOOK_BUS.with(|slot| {
                    let _ = slot.borrow_mut().take();
                });
            })
            .expect("spawn freefall-win-events thread");
        let _ = ready_rx.recv_timeout(std::time::Duration::from_secs(2));
        (thread_id, handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_maps_menu_and_focus_events_to_brain_epoch_kinds() {
        assert_eq!(classify_win_event(0x0003, 0, 0), Some("window_focus"));
        assert_eq!(
            classify_win_event(EVENT_SYSTEM_MENUPOPUPSTART, 0, 0),
            Some("menu_opened")
        );
        assert_eq!(
            classify_win_event(EVENT_SYSTEM_MENUPOPUPEND, 0, 0),
            Some("menu_closed")
        );
        assert_eq!(classify_win_event(0x0010, 0, 0), Some("dialog_opened"));
        assert_eq!(classify_win_event(0x0011, 0, 0), Some("dialog_end"));
        assert_eq!(classify_win_event(0x8002, 0, 0), Some("window_show"));
        assert_eq!(classify_win_event(0x800C, 0, 0), Some("title"));
        // Menu kinds must never alias dialog kinds (Brain's modal_active state).
        assert_ne!(
            classify_win_event(EVENT_SYSTEM_MENUPOPUPSTART, 0, 0),
            Some("dialog_opened")
        );
        assert_ne!(
            classify_win_event(EVENT_SYSTEM_MENUPOPUPEND, 0, 0),
            Some("dialog_closed")
        );
        // Child object / non-window idObject must be ignored.
        assert_eq!(classify_win_event(0x8002, -4, 0), None);
        assert_eq!(classify_win_event(0x800C, 0, 1), None);
        assert_eq!(classify_win_event(0x800B, 0, 0), None);
    }

    #[test]
    fn ole_helper_window_destroy_noise_is_filtered_out() {
        assert!(is_noisy_ole_window(
            "window_destroy",
            "OleMainThreadWndName"
        ));
        assert!(is_noisy_ole_window("window_destroy", " OLEChannelWnd "));
        assert!(!is_noisy_ole_window(
            "window_destroy",
            "Zellen formatieren"
        ));
        assert!(!is_noisy_ole_window(
            "window_create",
            "OleMainThreadWndName"
        ));

        let bus = WinEventBus::new();
        let accepted = bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 7,
            title: "OLEChannelWnd".into(),
            exe: "explorer.exe".into(),
        });
        assert!(!accepted);
        assert_eq!(bus.generation(), 0);
        assert!(bus.drain_pending().is_empty());
    }

    #[test]
    fn destroy_notice_uses_hwnd_metadata_cache_for_ole_filtering_and_drops_untracked() {
        let bus = WinEventBus::new();
        // Live create populates the metadata cache.
        assert!(bus.push(WinEventNotice {
            kind: "window_create".into(),
            hwnd: 7,
            title: "OleMainThreadWndName".into(),
            exe: "EXCEL.EXE".into(),
        }));
        // Destroy with empty title/exe resolves from cache -> OLE noise dropped.
        assert!(!bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 7,
            title: String::new(),
            exe: String::new(),
        }));

        // Untracked destroy with both title and exe empty is dropped.
        assert!(!bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 99,
            title: String::new(),
            exe: String::new(),
        }));

        // A normal tracked window destroy inherits its last-known metadata.
        assert!(bus.push(WinEventNotice {
            kind: "window_show".into(),
            hwnd: 12,
            title: "Zellen formatieren".into(),
            exe: "EXCEL.EXE".into(),
        }));
        assert!(bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 12,
            title: String::new(),
            exe: String::new(),
        }));
        let drained = bus.drain_pending();
        let destroy = drained
            .iter()
            .find(|n| n.kind == "window_destroy")
            .expect("tracked destroy accepted");
        assert_eq!(destroy.title, "Zellen formatieren");
        assert_eq!(destroy.exe, "EXCEL.EXE");

        // Cache is bounded: early entries are evicted after 256 distinct HWNDs.
        for i in 0..300isize {
            assert!(bus.push(WinEventNotice {
                kind: "title".into(),
                hwnd: 1000 + i,
                title: format!("Window {i}"),
                exe: "app.exe".into(),
            }));
        }
        assert!(!bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 1000,
            title: String::new(),
            exe: String::new(),
        }));
        assert!(bus.push(WinEventNotice {
            kind: "window_destroy".into(),
            hwnd: 1299,
            title: String::new(),
            exe: String::new(),
        }));
    }

    #[test]
    fn structural_latch_survives_queue_overflow_burst_and_is_cleared_on_drain() {
        let bus = WinEventBus::new();
        // Non-structural notices alone must not set the latch.
        assert!(bus.push(WinEventNotice {
            kind: "title".into(),
            hwnd: 1,
            title: "Editor".into(),
            exe: "app.exe".into(),
        }));
        let (notices, structural) = bus.drain_pending_with_structural();
        assert_eq!(notices.len(), 1);
        assert!(!structural);

        // 40 structural events overflow the 32-entry queue; the latch must
        // still report that a structural transition was evicted.
        for i in 0..40isize {
            assert!(bus.push(WinEventNotice {
                kind: if i % 2 == 0 {
                    "menu_opened".into()
                } else {
                    "window_focus".into()
                },
                hwnd: 100 + i,
                title: format!("W{i}"),
                exe: "app.exe".into(),
            }));
        }
        let (notices, structural) = bus.drain_pending_with_structural();
        assert_eq!(notices.len(), MAX_PENDING_NOTICES);
        assert!(notices.iter().any(|n| n.hwnd == 139));
        assert!(!notices.iter().any(|n| n.hwnd == 100));
        assert!(structural, "structural latch must survive queue eviction");
        let (notices, structural) = bus.drain_pending_with_structural();
        assert!(notices.is_empty());
        assert!(!structural, "latch must clear once drained");
    }

    #[test]
    fn bus_coalesces_rapid_duplicates_without_dropping_distinct_events() {
        let bus = WinEventBus::new();
        let t0 = Instant::now();
        let notice = |kind: &str, hwnd: isize| WinEventNotice {
            kind: kind.into(),
            hwnd,
            title: "Format".into(),
            exe: "EXCEL.EXE".into(),
        };

        assert!(bus.push_at(notice("dialog_opened", 42), t0));
        assert!(!bus.push_at(notice("dialog_opened", 42), t0 + Duration::from_millis(10)));
        assert!(!bus.push_at(notice("dialog_opened", 42), t0 + Duration::from_millis(20)));
        assert_eq!(bus.generation(), 1);
        // Once the coalesce window elapsed, the same notice is accepted again.
        assert!(bus.push_at(
            notice("dialog_opened", 42),
            t0 + NOTICE_COALESCE_WINDOW + Duration::from_millis(1)
        ));
        // Different kinds are never coalesced against each other.
        assert!(bus.push_at(
            notice("dialog_closed", 42),
            t0 + NOTICE_COALESCE_WINDOW + Duration::from_millis(2)
        ));
        assert_eq!(bus.generation(), 3);
        let drained = bus.drain_pending();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].kind, "dialog_opened");
        assert_eq!(drained[1].kind, "dialog_opened");
        assert_eq!(drained[2].kind, "dialog_closed");
        assert!(bus.drain_pending().is_empty());
    }

    #[test]
    fn effective_ttl_extends_when_hook_is_active() {
        assert_eq!(effective_windows_ttl(false), Duration::from_millis(100));
        assert_eq!(effective_windows_ttl(true), Duration::from_millis(1000));
    }

    #[tokio::test]
    async fn bus_wakes_waiter_immediately_on_push() {
        let bus = WinEventBus::new();
        let gen0 = bus.generation();
        let bus2 = Arc::clone(&bus);
        let started = std::time::Instant::now();
        let pusher = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            bus2.push(WinEventNotice {
                kind: "dialog_start".into(),
                hwnd: 42,
                title: "Zellen formatieren".into(),
                exe: "EXCEL.EXE".into(),
            });
        });
        let gen1 = bus.wait_change(gen0, Duration::from_secs(2)).await;
        pusher.await.unwrap();
        assert_eq!(gen1, gen0 + 1);
        assert!(started.elapsed() < Duration::from_millis(400));
        let notice = bus.take_latest().expect("latest notice");
        assert_eq!(notice.kind, "dialog_start");
        assert_eq!(notice.title, "Zellen formatieren");
    }

    #[test]
    fn monitor_immediate_start_and_drop_never_deadlocks() {
        let started = std::time::Instant::now();
        let monitor = WinEventMonitor::start();
        drop(monitor);
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
