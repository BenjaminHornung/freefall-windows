use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{anyhow, Result};
use freefall_core::commands::{MouseButton, ParsedCommand};
use freefall_core::mapping::{DisplayMapping, VirtualDesktopBounds};
use freefall_core::traits::InputActuator;

/// Map a Freefall key name to an X11 keysym (core Latin-1 or X11 keysymdef).
pub fn keysym_for_key(name: &str) -> Option<u32> {
    let lower = name.trim().to_ascii_lowercase();
    if lower.chars().count() == 1 {
        let ch = lower.chars().next()?;
        let code = ch as u32;
        if (0x20..=0x7e).contains(&code) {
            return Some(code);
        }
    }
    let sym = match lower.as_str() {
        "enter" | "return" => 0xff0d,
        "tab" => 0xff09,
        "esc" | "escape" => 0xff1b,
        "space" => 0x0020,
        "backspace" | "bs" => 0xff08,
        "delete" | "del" => 0xffff,
        "insert" | "ins" => 0xff63,
        "home" => 0xff50,
        "end" => 0xff57,
        "pageup" | "pgup" | "page_up" => 0xff55,
        "pagedown" | "pgdn" | "page_down" => 0xff56,
        "left" | "arrowleft" => 0xff51,
        "up" | "arrowup" => 0xff52,
        "right" | "arrowright" => 0xff53,
        "down" | "arrowdown" => 0xff54,
        "ctrl" | "control" | "lctrl" => 0xffe3,
        "rctrl" => 0xffe4,
        "shift" | "lshift" => 0xffe1,
        "rshift" => 0xffe2,
        "alt" | "lalt" => 0xffe9,
        "ralt" | "altgr" => 0xffea,
        "super" | "meta" | "win" | "cmd" => 0xffeb,
        "f1" => 0xffbe,
        "f2" => 0xffbf,
        "f3" => 0xffc0,
        "f4" => 0xffc1,
        "f5" => 0xffc2,
        "f6" => 0xffc3,
        "f7" => 0xffc4,
        "f8" => 0xffc5,
        "f9" => 0xffc6,
        "f10" => 0xffc7,
        "f11" => 0xffc8,
        "f12" => 0xffc9,
        _ => return None,
    };
    Some(sym)
}

#[cfg(target_os = "linux")]
mod xtest_impl {
    use super::*;
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::ConnectionExt as _;
    use x11rb::protocol::xtest::ConnectionExt as _;
    use x11rb::rust_connection::RustConnection;

    const X11_KEY_PRESS: u8 = 2;
    const X11_KEY_RELEASE: u8 = 3;
    const X11_BUTTON_PRESS: u8 = 4;
    const X11_BUTTON_RELEASE: u8 = 5;
    const X11_MOTION_NOTIFY: u8 = 6;

    pub fn connect() -> Result<(RustConnection, u32)> {
        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            anyhow::bail!("no DISPLAY set for XTest input");
        }
        let (conn, screen_num) = x11rb::connect(display_override.as_deref())?;
        let root = conn.setup().roots[screen_num].root;
        Ok((conn, root))
    }

    fn button_code(btn: MouseButton) -> u8 {
        match btn {
            MouseButton::Left => 1,
            MouseButton::Middle => 2,
            MouseButton::Right => 3,
        }
    }

    fn find_keycode(conn: &RustConnection, keysym: u32) -> Option<u8> {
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
            if chunk.iter().take(2).any(|&ks| ks == keysym) {
                return Some(min_kc.saturating_add(i as u8));
            }
        }
        None
    }

    pub fn warp(conn: &RustConnection, root: u32, x: i16, y: i16) -> Result<()> {
        conn.xtest_fake_input(X11_MOTION_NOTIFY, 0, 0, root, x, y, 0)?;
        conn.flush()?;
        Ok(())
    }

    pub fn mouse_event(
        conn: &RustConnection,
        root: u32,
        btn: MouseButton,
        down: bool,
        x: i16,
        y: i16,
    ) -> Result<()> {
        let ev = if down {
            X11_BUTTON_PRESS
        } else {
            X11_BUTTON_RELEASE
        };
        conn.xtest_fake_input(ev, button_code(btn), 0, root, x, y, 0)?;
        conn.flush()?;
        Ok(())
    }

    pub fn key_event(conn: &RustConnection, root: u32, key: &str, down: bool) -> Result<()> {
        let sym = keysym_for_key(key).ok_or_else(|| anyhow!("unmapped X11 key: {key:?}"))?;
        let kc = find_keycode(conn, sym)
            .ok_or_else(|| anyhow!("no X11 keycode for keysym 0x{sym:x} ({key:?})"))?;
        let ev = if down { X11_KEY_PRESS } else { X11_KEY_RELEASE };
        conn.xtest_fake_input(ev, kc, 0, root, 0, 0, 0)?;
        conn.flush()?;
        Ok(())
    }

    pub fn scroll(conn: &RustConnection, root: u32, dy: i32, x: i16, y: i16) -> Result<()> {
        let btn = if dy >= 0 { 4u8 } else { 5u8 };
        let steps = dy.unsigned_abs().clamp(1, 20);
        for _ in 0..steps {
            conn.xtest_fake_input(X11_BUTTON_PRESS, btn, 0, root, x, y, 0)?;
            conn.xtest_fake_input(X11_BUTTON_RELEASE, btn, 0, root, x, y, 0)?;
        }
        conn.flush()?;
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct LinuxDriveActuator;

impl LinuxDriveActuator {
    pub fn release_held_inputs(&mut self) -> Result<()> {
        Ok(())
    }
}

impl InputActuator for LinuxDriveActuator {
    fn execute_drive(
        &mut self,
        cmd: &ParsedCommand,
        mapping: &DisplayMapping,
        desktop: VirtualDesktopBounds,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            if crate::wayland::is_native_wayland_host() {
                return crate::wayland::execute_wayland_drive(cmd, mapping, desktop);
            }
            let (conn, root) = xtest_impl::connect()?;
            let map_xy = |x: i32, y: i32| -> (i16, i16) {
                let (px, py) = mapping.to_physical_px(f64::from(x), f64::from(y));
                (
                    px.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    py.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                )
            };
            match cmd {
                ParsedCommand::Move { x, y } => {
                    let (gx, gy) = map_xy(*x, *y);
                    xtest_impl::warp(&conn, root, gx, gy)?;
                }
                ParsedCommand::Click { x, y, button, count } => {
                    let (gx, gy) = map_xy(*x, *y);
                    xtest_impl::warp(&conn, root, gx, gy)?;
                    for _ in 0..(*count).max(1) {
                        xtest_impl::mouse_event(&conn, root, *button, true, gx, gy)?;
                        xtest_impl::mouse_event(&conn, root, *button, false, gx, gy)?;
                    }
                }
                ParsedCommand::Double { x, y } => {
                    let (gx, gy) = map_xy(*x, *y);
                    xtest_impl::warp(&conn, root, gx, gy)?;
                    for _ in 0..2 {
                        xtest_impl::mouse_event(&conn, root, MouseButton::Left, true, gx, gy)?;
                        xtest_impl::mouse_event(&conn, root, MouseButton::Left, false, gx, gy)?;
                    }
                }
                ParsedCommand::HoldMouse { button } => {
                    xtest_impl::mouse_event(&conn, root, *button, true, 0, 0)?;
                }
                ParsedCommand::ReleaseMouse { button } => {
                    xtest_impl::mouse_event(&conn, root, *button, false, 0, 0)?;
                }
                ParsedCommand::HoldKey { key } => {
                    xtest_impl::key_event(&conn, root, key, true)?;
                }
                ParsedCommand::ReleaseKey { key } => {
                    xtest_impl::key_event(&conn, root, key, false)?;
                }
                ParsedCommand::Drag { x1, y1, x2, y2 } => {
                    let (sx, sy) = map_xy(*x1, *y1);
                    let (ex, ey) = map_xy(*x2, *y2);
                    xtest_impl::warp(&conn, root, sx, sy)?;
                    xtest_impl::mouse_event(&conn, root, MouseButton::Left, true, sx, sy)?;
                    xtest_impl::warp(&conn, root, ex, ey)?;
                    xtest_impl::mouse_event(&conn, root, MouseButton::Left, false, ex, ey)?;
                }
                ParsedCommand::Stroke { points } => {
                    if let Some(&(sx, sy)) = points.first() {
                        let (gx, gy) = map_xy(sx, sy);
                        xtest_impl::warp(&conn, root, gx, gy)?;
                        xtest_impl::mouse_event(&conn, root, MouseButton::Left, true, gx, gy)?;
                        for &(px, py) in points.iter().skip(1) {
                            let (nx, ny) = map_xy(px, py);
                            xtest_impl::warp(&conn, root, nx, ny)?;
                        }
                        let (lx, ly) = points.last().map_or((gx, gy), |&(px, py)| map_xy(px, py));
                        xtest_impl::mouse_event(&conn, root, MouseButton::Left, false, lx, ly)?;
                    }
                }
                ParsedCommand::Scroll { x, y, dy, .. } => {
                    let (gx, gy) = map_xy(*x, *y);
                    xtest_impl::warp(&conn, root, gx, gy)?;
                    xtest_impl::scroll(&conn, root, *dy, gx, gy)?;
                }
                ParsedCommand::Press { keys } => {
                    for k in keys {
                        xtest_impl::key_event(&conn, root, k, true)?;
                    }
                    for k in keys.iter().rev() {
                        let _ = xtest_impl::key_event(&conn, root, k, false);
                    }
                }
                ParsedCommand::TypeText { text } => {
                    for ch in text.chars() {
                        let s = ch.to_string();
                        if keysym_for_key(&s).is_some() {
                            let shift = ch.is_ascii_uppercase();
                            if shift {
                                let _ = xtest_impl::key_event(&conn, root, "shift", true);
                            }
                            let _ = xtest_impl::key_event(&conn, root, &s, true);
                            let _ = xtest_impl::key_event(&conn, root, &s, false);
                            if shift {
                                let _ = xtest_impl::key_event(&conn, root, "shift", false);
                            }
                        }
                    }
                }
                other => {
                    anyhow::bail!("unsupported Linux drive command: {other:?}");
                }
            }
            return Ok(());
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (cmd, mapping, desktop);
            anyhow::bail!("Linux XTest input only runs on Linux")
        }
    }

    fn release_all(&mut self, keys: &[String], buttons: &[MouseButton]) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            if crate::wayland::is_native_wayland_host() {
                return crate::wayland::release_wayland_inputs(keys, buttons);
            }
            let Ok((conn, root)) = xtest_impl::connect() else {
                return Ok(());
            };
            for k in keys {
                let _ = xtest_impl::key_event(&conn, root, k, false);
            }
            for b in buttons {
                let _ = xtest_impl::mouse_event(&conn, root, *b, false, 0, 0);
            }
        }
        let _ = (keys, buttons);
        Ok(())
    }
}

pub struct SessionHeldInputGuard;

impl Drop for SessionHeldInputGuard {
    fn drop(&mut self) {
        let _ = LinuxDriveActuator.release_held_inputs();
    }
}

fn has_wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

pub fn read_clipboard_text() -> Result<String> {
    let candidates: Vec<(&str, &[&str])> = if has_wayland() {
        vec![
            ("wl-paste", &["--no-newline"]),
            ("xclip", &["-selection", "clipboard", "-o"]),
            ("xsel", &["--clipboard", "--output"]),
        ]
    } else {
        vec![
            ("xclip", &["-selection", "clipboard", "-o"]),
            ("xsel", &["--clipboard", "--output"]),
            ("wl-paste", &["--no-newline"]),
        ]
    };
    for (bin, args) in candidates {
        match Command::new(bin).args(args).output() {
            Ok(out) if out.status.success() => {
                return Ok(String::from_utf8_lossy(&out.stdout).to_string());
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                if err.contains("nothing is copied")
                    || err.contains("no selection")
                    || err.contains("target string not available")
                    || err.trim().is_empty()
                {
                    return Ok(String::new());
                }
            }
            Err(_) => continue,
        }
    }
    Err(anyhow!(
        "Linux clipboard read requires wl-paste, xclip, or xsel"
    ))
}

pub fn write_clipboard_text(text: &str) -> Result<()> {
    let candidates: Vec<(&str, &[&str])> = if has_wayland() {
        vec![
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    } else {
        vec![
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
            ("wl-copy", &[]),
        ]
    };
    for (bin, args) in candidates {
        let mut child = match Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => continue,
        };
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text.as_bytes())?;
        }
        let out = child.wait_with_output()?;
        if out.status.success() {
            return Ok(());
        }
        return Err(anyhow!(
            "clipboard write via {bin} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Err(anyhow!(
        "Linux clipboard write requires wl-copy, xclip, or xsel"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_common_keysyms() {
        assert_eq!(keysym_for_key("enter"), Some(0xff0d));
        assert_eq!(keysym_for_key("esc"), Some(0xff1b));
        assert_eq!(keysym_for_key("ctrl"), Some(0xffe3));
        assert_eq!(keysym_for_key("a"), Some(b'a' as u32));
        assert_eq!(keysym_for_key("F5"), Some(0xffc2));
    }
}
