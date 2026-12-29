//! Event-driven Linux window focus/create/destroy monitor.
//!
//! - On Hyprland Wayland: streams native events from `$XDG_RUNTIME_DIR/hypr/$SIG/.socket2.sock`.
//! - On X11 / Xephyr: listens for `PropertyNotify` (`_NET_ACTIVE_WINDOW`, `_NET_CLIENT_LIST`)
//!   and `SubstructureNotify` on the root window via `x11rb` + `libc::poll`.
//!
//! Pushing real window events enables `EVENT_DRIVEN_WINDOWS_TTL_MS` (1000 ms instead of
//! 250 ms polling) and wakes `wait_change()` immediately for `expect window:` / UIA invalidation.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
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

/// Parse one line from Hyprland's `.socket2.sock` stream into a `WinEventNotice`.
pub fn parse_hypr_event_line(line: &str) -> Option<WinEventNotice> {
    let (event, data) = line.trim().split_once(">>")?;
    match event {
        "activewindow" => {
            let (class, title) = data.split_once(',').unwrap_or((data, ""));
            Some(WinEventNotice {
                kind: "window_focus".to_string(),
                hwnd: 0,
                title: title.to_string(),
                exe: class.to_string(),
            })
        }
        "openwindow" => {
            // Format: WINDOWADDRESS,WORKSPACENAME,WINDOWCLASS,WINDOWTITLE
            let mut parts = data.splitn(4, ',');
            let addr = parts.next().unwrap_or_default();
            let _ws = parts.next();
            let class = parts.next().unwrap_or_default();
            let title = parts.next().unwrap_or_default();
            let hwnd = u64::from_str_radix(addr.trim_start_matches("0x"), 16).unwrap_or(0);
            Some(WinEventNotice {
                kind: "window_create".to_string(),
                hwnd,
                title: title.to_string(),
                exe: class.to_string(),
            })
        }
        "closewindow" => {
            let hwnd = u64::from_str_radix(data.trim().trim_start_matches("0x"), 16).unwrap_or(0);
            Some(WinEventNotice {
                kind: "window_destroy".to_string(),
                hwnd,
                title: String::new(),
                exe: String::new(),
            })
        }
        _ => None,
    }
}

pub struct WinEventMonitor {
    bus: Arc<WinEventBus>,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for WinEventMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl WinEventMonitor {
    pub fn start() -> Self {
        let bus = WinEventBus::new();
        let stop = Arc::new(AtomicBool::new(false));

        #[cfg(target_os = "linux")]
        let join = if let Some(h) =
            linux_monitor::try_spawn_hyprland(Arc::clone(&bus), Arc::clone(&stop))
        {
            bus.active.store(true, Ordering::Release);
            Some(h)
        } else if let Some(h) = linux_monitor::try_spawn_x11(Arc::clone(&bus), Arc::clone(&stop)) {
            bus.active.store(true, Ordering::Release);
            Some(h)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let join = None;

        Self { bus, stop, join }
    }

    pub fn bus(&self) -> Arc<WinEventBus> {
        Arc::clone(&self.bus)
    }

    pub fn is_active(&self) -> bool {
        self.bus.is_active()
    }
}

#[cfg(target_os = "linux")]
mod linux_monitor {
    use super::*;
    use std::collections::HashSet;
    use std::io::{BufRead, BufReader};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;

    pub fn try_spawn_hyprland(
        bus: Arc<WinEventBus>,
        stop: Arc<AtomicBool>,
    ) -> Option<JoinHandle<()>> {
        if !crate::wayland::is_native_wayland_host() {
            return None;
        }
        let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
        let runtime_dir = std::env::var("XDG_RUNTIME_DIR").ok()?;
        let sock_path = PathBuf::from(runtime_dir)
            .join("hypr")
            .join(sig)
            .join(".socket2.sock");
        let stream = UnixStream::connect(&sock_path).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));

        std::thread::Builder::new()
            .name("freefall-hypr-events".into())
            .spawn(move || {
                crate::thread_priority::set_background_priority();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                while !stop.load(Ordering::Acquire) {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => {
                            if let Some(notice) = parse_hypr_event_line(&line) {
                                bus.push(notice);
                            }
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock
                                    | std::io::ErrorKind::TimedOut
                                    | std::io::ErrorKind::Interrupted
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
                bus.active.store(false, Ordering::Release);
            })
            .ok()
    }

    pub fn try_spawn_x11(
        bus: Arc<WinEventBus>,
        stop: Arc<AtomicBool>,
    ) -> Option<JoinHandle<()>> {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{
            AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, EventMask,
        };
        use x11rb::protocol::Event;

        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            return None;
        }
        let (conn, screen_num) = x11rb::connect(display_override.as_deref()).ok()?;
        let root = conn.setup().roots[screen_num].root;
        let c1 = conn.intern_atom(false, b"_NET_ACTIVE_WINDOW").ok()?;
        let c2 = conn.intern_atom(false, b"_NET_CLIENT_LIST").ok()?;
        let net_active = c1.reply().ok()?.atom;
        let net_client_list = c2.reply().ok()?.atom;

        let mask = EventMask::PROPERTY_CHANGE | EventMask::SUBSTRUCTURE_NOTIFY;
        conn.change_window_attributes(root, &ChangeWindowAttributesAux::new().event_mask(mask))
            .ok()?
            .check()
            .ok()?;
        let _ = conn.flush();

        let read_u32_vec = move |conn: &x11rb::rust_connection::RustConnection, atom: u32| -> Vec<u32> {
            conn.get_property(false, root, atom, AtomEnum::ANY, 0, 1024)
                .ok()
                .and_then(|c| c.reply().ok())
                .and_then(|r| r.value32().map(|it| it.collect()))
                .unwrap_or_default()
        };

        let mut known_clients: HashSet<u32> =
            read_u32_vec(&conn, net_client_list).into_iter().collect();
        let mut last_active: u32 = read_u32_vec(&conn, net_active)
            .first()
            .copied()
            .unwrap_or(0);

        std::thread::Builder::new()
            .name("freefall-x11-events".into())
            .spawn(move || {
                crate::thread_priority::set_background_priority();
                let fd = conn.stream().as_raw_fd();
                while !stop.load(Ordering::Acquire) {
                    loop {
                        match conn.poll_for_event() {
                            Ok(Some(Event::PropertyNotify(ev))) => {
                                if ev.atom == net_active {
                                    let cur = read_u32_vec(&conn, net_active)
                                        .first()
                                        .copied()
                                        .unwrap_or(0);
                                    if cur != 0 && cur != last_active {
                                        last_active = cur;
                                        bus.push(WinEventNotice {
                                            kind: "window_focus".to_string(),
                                            hwnd: u64::from(cur),
                                            title: String::new(),
                                            exe: String::new(),
                                        });
                                    }
                                } else if ev.atom == net_client_list {
                                    let now_clients: HashSet<u32> =
                                        read_u32_vec(&conn, net_client_list).into_iter().collect();
                                    for &added in now_clients.difference(&known_clients) {
                                        bus.push(WinEventNotice {
                                            kind: "window_create".to_string(),
                                            hwnd: u64::from(added),
                                            title: String::new(),
                                            exe: String::new(),
                                        });
                                    }
                                    for &removed in known_clients.difference(&now_clients) {
                                        bus.push(WinEventNotice {
                                            kind: "window_destroy".to_string(),
                                            hwnd: u64::from(removed),
                                            title: String::new(),
                                            exe: String::new(),
                                        });
                                    }
                                    known_clients = now_clients;
                                }
                            }
                            Ok(Some(Event::MapNotify(ev))) => {
                                bus.push(WinEventNotice {
                                    kind: "window_create".to_string(),
                                    hwnd: u64::from(ev.window),
                                    title: String::new(),
                                    exe: String::new(),
                                });
                            }
                            Ok(Some(Event::DestroyNotify(ev))) => {
                                bus.push(WinEventNotice {
                                    kind: "window_destroy".to_string(),
                                    hwnd: u64::from(ev.window),
                                    title: String::new(),
                                    exe: String::new(),
                                });
                            }
                            Ok(Some(_)) => {}
                            Ok(None) => break,
                            Err(_) => {
                                bus.active.store(false, Ordering::Release);
                                return;
                            }
                        }
                    }

                    let mut pfd = libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: Standard POSIX poll on valid X11 connection FD.
                    let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        break;
                    }
                    if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                        break;
                    }
                }
                bus.active.store(false, Ordering::Release);
            })
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hyprland_socket2_events() {
        let f = parse_hypr_event_line("activewindow>>firefox,Docs - Mozilla Firefox\n").unwrap();
        assert_eq!(f.kind, "window_focus");
        assert_eq!(f.exe, "firefox");
        assert_eq!(f.title, "Docs - Mozilla Firefox");

        let o = parse_hypr_event_line("openwindow>>55a1b2,1,code,main.rs - VS Code\n").unwrap();
        assert_eq!(o.kind, "window_create");
        assert_eq!(o.hwnd, 0x55a1b2);
        assert_eq!(o.exe, "code");
        assert_eq!(o.title, "main.rs - VS Code");

        let c = parse_hypr_event_line("closewindow>>55a1b2\n").unwrap();
        assert_eq!(c.kind, "window_destroy");
        assert_eq!(c.hwnd, 0x55a1b2);

        assert!(parse_hypr_event_line("workspace>>2").is_none());
    }

    #[test]
    fn monitor_starts_and_drops_cleanly() {
        let mon = WinEventMonitor::start();
        let bus = mon.bus();
        assert_eq!(
            effective_windows_ttl(bus.is_active()),
            Duration::from_millis(if bus.is_active() {
                EVENT_DRIVEN_WINDOWS_TTL_MS
            } else {
                crate::window_find::VISIBLE_WINDOWS_TTL_MS
            })
        );
        drop(mon);
    }
}
