//! Linux XInput2 global user-input & Escape KillSwitch monitor.
//!
//! Listens to raw XInput2 events (`RAW_KEY_PRESS`, `RAW_BUTTON_PRESS`, `RAW_MOTION`)
//! on the X11 root window without grabbing input, filters out events originating from
//! virtual XTest slave devices so Freefall never self-interrupts, respects `ActivityGate`,
//! and fails soft cleanly on pure Wayland or headless systems.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use freefall_core::activity::ActivityGate;
use freefall_core::safety::InputInterrupt;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

pub struct LinuxHookHandle {
    pub active: bool,
    pub note: String,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for LinuxHookHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

/// Identifies X11 virtual XTest slave devices whose injected events must be ignored.
pub fn is_xtest_device_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("xtest")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Xi2RawKind {
    KeyPress(u32),
    ButtonPress,
    Motion,
}

/// Classify a raw XInput2 event into a Freefall `InputInterrupt` while filtering out
/// events sourced from XTest virtual devices.
pub fn classify_xi2_raw_event(
    source_device_id: u16,
    xtest_device_ids: &HashSet<u16>,
    escape_keycode: Option<u8>,
    kind: Xi2RawKind,
) -> Option<InputInterrupt> {
    if xtest_device_ids.contains(&source_device_id) {
        return None;
    }
    match kind {
        Xi2RawKind::KeyPress(kc) => {
            if escape_keycode.is_some_and(|esc| u32::from(esc) == kc) {
                Some(InputInterrupt::Escape)
            } else {
                Some(InputInterrupt::UserInput {
                    kind: "keyboard".into(),
                })
            }
        }
        Xi2RawKind::ButtonPress | Xi2RawKind::Motion => Some(InputInterrupt::UserInput {
            kind: "mouse".into(),
        }),
    }
}

pub fn start_interrupt_hooks() -> Result<(LinuxHookHandle, UnboundedReceiver<InputInterrupt>)> {
    start_interrupt_hooks_with_activity(None)
}

pub fn start_interrupt_hooks_with_activity(
    activity: Option<Arc<ActivityGate>>,
) -> Result<(LinuxHookHandle, UnboundedReceiver<InputInterrupt>)> {
    let (tx, rx) = unbounded_channel::<InputInterrupt>();
    let stop = Arc::new(AtomicBool::new(false));

    #[cfg(target_os = "linux")]
    {
        if crate::wayland::is_native_wayland_host() && std::env::var_os("DISPLAY").is_none() {
            return Ok((
                LinuxHookHandle {
                    active: false,
                    note: "Wayland global input tap not enabled (use Xephyr workspace or UI stop control)".to_string(),
                    stop,
                    join: None,
                },
                rx,
            ));
        }

        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            return Ok((
                LinuxHookHandle {
                    active: false,
                    note: "headless Linux (no DISPLAY)".to_string(),
                    stop,
                    join: None,
                },
                rx,
            ));
        }

        match xi2_monitor::spawn(display_override, tx, activity, Arc::clone(&stop)) {
            Ok((join, xtest_count)) => {
                return Ok((
                    LinuxHookHandle {
                        active: true,
                        note: format!(
                            "XInput2 global interrupt hook active (filtering {xtest_count} XTest device(s))"
                        ),
                        stop,
                        join: Some(join),
                    },
                    rx,
                ));
            }
            Err(err) => {
                return Ok((
                    LinuxHookHandle {
                        active: false,
                        note: format!("XInput2 hook unavailable (fail-soft): {err}"),
                        stop,
                        join: None,
                    },
                    rx,
                ));
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (tx, activity);
        Ok((
            LinuxHookHandle {
                active: false,
                note: "Linux XInput2 hooks only run on Linux".to_string(),
                stop,
                join: None,
            },
            rx,
        ))
    }
}

#[cfg(target_os = "linux")]
mod xi2_monitor {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::time::{Duration, Instant};
    use tokio::sync::mpsc::UnboundedSender;
    use x11rb::connection::Connection;
    use x11rb::protocol::xinput::{ConnectionExt as _, Device, EventMask, XIEventMask};
    use x11rb::protocol::xproto::ConnectionExt as _;
    use x11rb::protocol::Event;
    use x11rb::rust_connection::RustConnection;

    const ESCAPE_KEYSYM: u32 = 0xff1b;
    const MOTION_THROTTLE: Duration = Duration::from_millis(100);

    fn find_escape_keycode(conn: &RustConnection) -> Option<u8> {
        let setup = conn.setup();
        let min_kc = setup.min_keycode;
        let max_kc = setup.max_keycode;
        let count = max_kc.saturating_sub(min_kc).saturating_add(1);
        let reply = conn.get_keyboard_mapping(min_kc, count).ok()?.reply().ok()?;
        let per = usize::from(reply.keysyms_per_keycode);
        if per == 0 {
            return None;
        }
        for (i, chunk) in reply.keysyms.chunks(per).enumerate() {
            if chunk.iter().take(2).any(|&ks| ks == ESCAPE_KEYSYM) {
                return Some(min_kc.saturating_add(i as u8));
            }
        }
        None
    }

    fn query_xtest_device_ids(conn: &RustConnection) -> HashSet<u16> {
        let mut out = HashSet::new();
        let Ok(cookie) = conn.xinput_xi_query_device(u16::from(Device::ALL)) else {
            return out;
        };
        let Ok(reply) = cookie.reply() else {
            return out;
        };
        for info in reply.infos {
            let name = String::from_utf8_lossy(&info.name);
            if is_xtest_device_name(&name) {
                out.insert(info.deviceid);
            }
        }
        out
    }

    pub fn spawn(
        display_override: Option<String>,
        tx: UnboundedSender<InputInterrupt>,
        activity: Option<Arc<ActivityGate>>,
        stop: Arc<AtomicBool>,
    ) -> Result<(JoinHandle<()>, usize)> {
        let (conn, screen_num) = x11rb::connect(display_override.as_deref())?;
        let ver = conn.xinput_xi_query_version(2, 0)?.reply()?;
        anyhow::ensure!(
            ver.major_version >= 2,
            "XInput2 >= 2.0 required, server reported {}.{}",
            ver.major_version,
            ver.minor_version
        );

        let root = conn.setup().roots[screen_num].root;
        let xtest_ids = query_xtest_device_ids(&conn);
        let xtest_count = xtest_ids.len();
        let escape_kc = find_escape_keycode(&conn);

        let mask = EventMask {
            deviceid: u16::from(Device::ALL_MASTER),
            mask: vec![
                XIEventMask::RAW_KEY_PRESS
                    | XIEventMask::RAW_BUTTON_PRESS
                    | XIEventMask::RAW_MOTION,
            ],
        };
        conn.xinput_xi_select_events(root, &[mask])?.check()?;
        conn.flush()?;

        let handle = std::thread::Builder::new()
            .name("freefall-xi2-hook".to_string())
            .spawn(move || {
                let fd = conn.stream().as_raw_fd();
                let mut last_motion: Option<Instant> = None;

                while !stop.load(Ordering::Acquire) {
                    loop {
                        match conn.poll_for_event() {
                            Ok(Some(ev)) => {
                                let gate_active = activity
                                    .as_ref()
                                    .map(|g| !g.is_locked() && g.is_active())
                                    .unwrap_or(true);
                                if !gate_active {
                                    continue;
                                }
                                let classified = match ev {
                                    Event::XinputRawKeyPress(e) => classify_xi2_raw_event(
                                        e.sourceid,
                                        &xtest_ids,
                                        escape_kc,
                                        Xi2RawKind::KeyPress(e.detail),
                                    ),
                                    Event::XinputRawButtonPress(e) => classify_xi2_raw_event(
                                        e.sourceid,
                                        &xtest_ids,
                                        escape_kc,
                                        Xi2RawKind::ButtonPress,
                                    ),
                                    Event::XinputRawMotion(e) => {
                                        let now = Instant::now();
                                        let throttled = last_motion
                                            .is_some_and(|t| now.duration_since(t) < MOTION_THROTTLE);
                                        if throttled {
                                            None
                                        } else {
                                            let res = classify_xi2_raw_event(
                                                e.sourceid,
                                                &xtest_ids,
                                                escape_kc,
                                                Xi2RawKind::Motion,
                                            );
                                            if res.is_some() {
                                                last_motion = Some(now);
                                            }
                                            res
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(interrupt) = classified {
                                    if tx.send(interrupt).is_err() {
                                        return;
                                    }
                                }
                            }
                            Ok(None) => break,
                            Err(_) => return,
                        }
                    }

                    let mut pfd = libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: Standard POSIX poll on a single valid X11 socket FD.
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
            })?;

        Ok((handle, xtest_count))
    }

    /// Spawn an XInput2 raw key press/release listener emitting `(keysym, is_down)`
    /// for physical keyboard devices (XTest slave devices filtered out).
    pub fn spawn_raw_keys(
        display_override: Option<String>,
        tx: std::sync::mpsc::Sender<(u32, bool)>,
        activity: Option<Arc<ActivityGate>>,
        stop: Arc<AtomicBool>,
    ) -> Result<JoinHandle<()>> {
        let (conn, screen_num) = x11rb::connect(display_override.as_deref())?;
        let ver = conn.xinput_xi_query_version(2, 0)?.reply()?;
        anyhow::ensure!(ver.major_version >= 2, "XInput2 >= 2.0 required");

        let root = conn.setup().roots[screen_num].root;
        let xtest_ids = query_xtest_device_ids(&conn);

        // Build keycode -> primary keysym map once.
        let setup = conn.setup();
        let min_kc = setup.min_keycode;
        let max_kc = setup.max_keycode;
        let count = max_kc.saturating_sub(min_kc).saturating_add(1);
        let mut kc_to_sym = std::collections::HashMap::<u32, u32>::new();
        if let Some(reply) = conn
            .get_keyboard_mapping(min_kc, count)
            .ok()
            .and_then(|c| c.reply().ok())
        {
            let per = usize::from(reply.keysyms_per_keycode);
            if per > 0 {
                for (i, chunk) in reply.keysyms.chunks(per).enumerate() {
                    if let Some(&sym) = chunk.first().filter(|&&s| s != 0) {
                        kc_to_sym.insert(u32::from(min_kc.saturating_add(i as u8)), sym);
                    }
                }
            }
        }

        let mask = EventMask {
            deviceid: u16::from(Device::ALL_MASTER),
            mask: vec![XIEventMask::RAW_KEY_PRESS | XIEventMask::RAW_KEY_RELEASE],
        };
        conn.xinput_xi_select_events(root, &[mask])?.check()?;
        conn.flush()?;

        let handle = std::thread::Builder::new()
            .name("freefall-xi2-ptt".into())
            .spawn(move || {
                let _boost = crate::thread_priority::boost_input_thread();
                let fd = conn.stream().as_raw_fd();
                while !stop.load(Ordering::Acquire) {
                    loop {
                        match conn.poll_for_event() {
                            Ok(Some(Event::XinputRawKeyPress(e))) => {
                                if xtest_ids.contains(&e.sourceid) {
                                    continue;
                                }
                                if activity.as_ref().is_some_and(|g| g.is_locked()) {
                                    continue;
                                }
                                if let Some(&sym) = kc_to_sym.get(&e.detail) {
                                    if tx.send((sym, true)).is_err() {
                                        return;
                                    }
                                }
                            }
                            Ok(Some(Event::XinputRawKeyRelease(e))) => {
                                if xtest_ids.contains(&e.sourceid) {
                                    continue;
                                }
                                if let Some(&sym) = kc_to_sym.get(&e.detail) {
                                    if tx.send((sym, false)).is_err() {
                                        return;
                                    }
                                }
                            }
                            Ok(Some(_)) => {}
                            Ok(None) => break,
                            Err(_) => return,
                        }
                    }

                    let mut pfd = libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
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
            })?;
        Ok(handle)
    }
}

pub struct LinuxRawKeyHandle {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for LinuxRawKeyHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Start an XInput2 global raw key press/release stream `(keysym, is_down)` for PTT hotkeys.
pub fn start_raw_keyboard_stream(
    activity: Option<Arc<ActivityGate>>,
) -> Result<(LinuxRawKeyHandle, std::sync::mpsc::Receiver<(u32, bool)>)> {
    let (tx, rx) = std::sync::mpsc::channel::<(u32, bool)>();
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(target_os = "linux")]
    {
        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            anyhow::bail!("Linux global PTT hotkey requires X11/XWayland DISPLAY");
        }
        let join = xi2_monitor::spawn_raw_keys(display_override, tx, activity, Arc::clone(&stop))?;
        return Ok((
            LinuxRawKeyHandle {
                stop,
                join: Some(join),
            },
            rx,
        ));
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (tx, activity, stop, rx);
        anyhow::bail!("Linux raw keyboard stream only runs on Linux")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_xtest_devices_and_classifies_escape_vs_user_input() {
        assert!(is_xtest_device_name("Virtual core XTEST pointer"));
        assert!(is_xtest_device_name("Virtual core XTEST keyboard"));
        assert!(!is_xtest_device_name("AT Translated Set 2 keyboard"));
        assert!(!is_xtest_device_name("Logitech USB Receiver"));

        let mut xtest = HashSet::new();
        xtest.insert(4);
        xtest.insert(5);

        assert_eq!(
            classify_xi2_raw_event(4, &xtest, Some(9), Xi2RawKind::KeyPress(9)),
            None
        );
        assert_eq!(
            classify_xi2_raw_event(5, &xtest, Some(9), Xi2RawKind::ButtonPress),
            None
        );
        assert_eq!(
            classify_xi2_raw_event(10, &xtest, Some(9), Xi2RawKind::KeyPress(9)),
            Some(InputInterrupt::Escape)
        );
        assert_eq!(
            classify_xi2_raw_event(10, &xtest, Some(9), Xi2RawKind::KeyPress(38)),
            Some(InputInterrupt::UserInput {
                kind: "keyboard".into()
            })
        );
        assert_eq!(
            classify_xi2_raw_event(11, &xtest, Some(9), Xi2RawKind::Motion),
            Some(InputInterrupt::UserInput {
                kind: "mouse".into()
            })
        );
    }

    #[test]
    fn hook_starts_and_drops_cleanly() {
        let gate = Arc::new(ActivityGate::new());
        let (handle, _rx) = start_interrupt_hooks_with_activity(Some(gate)).unwrap();
        assert!(!handle.note.is_empty());
        drop(handle);
    }
}
