//! Out-of-context Win32 `SetWinEventHook` monitor for low-latency window and
//! dialog change push notifications.
//!
//! Instead of waking only on the 250 ms capture tick or polling every 50–60 ms
//! in `wait_ui` / `expect`, this hook invalidates the visible-window cache and
//! notifies waiters the moment a top-level window changes foreground, opens a
//! modal dialog, appears/disappears, or changes its title.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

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
pub fn classify_win_event(event: u32, id_object: i32, id_child: i32) -> Option<&'static str> {
    const EVENT_SYSTEM_FOREGROUND: u32 = 0x0003;
    const EVENT_SYSTEM_DIALOGSTART: u32 = 0x0010;
    const EVENT_SYSTEM_DIALOGEND: u32 = 0x0011;
    const EVENT_OBJECT_CREATE: u32 = 0x8000;
    const EVENT_OBJECT_DESTROY: u32 = 0x8001;
    const EVENT_OBJECT_SHOW: u32 = 0x8002;
    const EVENT_OBJECT_HIDE: u32 = 0x8003;
    const EVENT_OBJECT_NAMECHANGE: u32 = 0x800C;
    const OBJID_WINDOW: i32 = 0;

    match event {
        EVENT_SYSTEM_FOREGROUND => Some("foreground"),
        EVENT_SYSTEM_DIALOGSTART => Some("dialog_start"),
        EVENT_SYSTEM_DIALOGEND => Some("dialog_end"),
        EVENT_OBJECT_CREATE if id_object == OBJID_WINDOW && id_child == 0 => Some("window_create"),
        EVENT_OBJECT_DESTROY if id_object == OBJID_WINDOW && id_child == 0 => Some("window_destroy"),
        EVENT_OBJECT_SHOW if id_object == OBJID_WINDOW && id_child == 0 => Some("window_show"),
        EVENT_OBJECT_HIDE if id_object == OBJID_WINDOW && id_child == 0 => Some("window_hide"),
        EVENT_OBJECT_NAMECHANGE if id_object == OBJID_WINDOW && id_child == 0 => Some("title"),
        _ => None,
    }
}

/// Shared signal bus fed by `SetWinEventHook` (and tests).
pub struct WinEventBus {
    generation: AtomicU64,
    active: AtomicBool,
    notify: Notify,
    latest: Mutex<Option<WinEventNotice>>,
}

impl WinEventBus {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            active: AtomicBool::new(false),
            notify: Notify::new(),
            latest: Mutex::new(None),
        })
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn push(&self, notice: WinEventNotice) {
        crate::window_find::invalidate_visible_windows_cache();
        if let Ok(mut slot) = self.latest.lock() {
            *slot = Some(notice);
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
    }

    pub fn take_latest(&self) -> Option<WinEventNotice> {
        self.latest.lock().ok().and_then(|mut slot| slot.take())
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
    use super::{classify_win_event, WinEventBus, WinEventNotice};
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
        let root = GetAncestor(hwnd, GA_ROOT);
        if !root.0.is_null() && root != hwnd {
            return;
        }
        // Filter invisible noise on show/create/title events, but always let
        // hide/destroy/dialog_end through so closings invalidate immediately.
        if matches!(kind, "window_create" | "window_show" | "title")
            && !IsWindowVisible(hwnd).as_bool()
        {
            return;
        }
        let (title, exe) = read_window_title_exe(hwnd);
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
                let h1 = SetWinEventHook(0x0003, 0x0003, None, Some(win_event_proc), 0, 0, flags);
                let h2 = SetWinEventHook(0x0010, 0x0011, None, Some(win_event_proc), 0, 0, flags);
                let h3 = SetWinEventHook(0x8000, 0x8003, None, Some(win_event_proc), 0, 0, flags);
                let h4 = SetWinEventHook(0x800C, 0x800C, None, Some(win_event_proc), 0, 0, flags);

                let any_ok = !h1.is_invalid()
                    || !h2.is_invalid()
                    || !h3.is_invalid()
                    || !h4.is_invalid();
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

                for h in [h1, h2, h3, h4] {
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
    fn classify_filters_child_noise_and_keeps_window_events() {
        assert_eq!(classify_win_event(0x0003, 0, 0), Some("foreground"));
        assert_eq!(classify_win_event(0x0010, 0, 0), Some("dialog_start"));
        assert_eq!(classify_win_event(0x0011, 0, 0), Some("dialog_end"));
        assert_eq!(classify_win_event(0x8002, 0, 0), Some("window_show"));
        assert_eq!(classify_win_event(0x800C, 0, 0), Some("title"));
        // Child object / non-window idObject must be ignored.
        assert_eq!(classify_win_event(0x8002, -4, 0), None);
        assert_eq!(classify_win_event(0x800C, 0, 1), None);
        assert_eq!(classify_win_event(0x800B, 0, 0), None);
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
