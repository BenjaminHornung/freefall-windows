//! Linux Drive input actuator (persistent X11 XTest + cached keymap & Wayland Portal)
//! plus Linux clipboard helpers (`wl-copy`/`wl-paste`, `xclip`, `xsel`).

#[cfg(target_os = "linux")]
use std::collections::{BTreeSet, HashMap};
#[cfg(target_os = "linux")]
use std::sync::{Mutex, OnceLock};
use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{anyhow, Result};
use freefall_core::commands::{MouseButton, ParsedCommand};
use freefall_core::mapping::{DisplayMapping, VirtualDesktopBounds};
use freefall_core::traits::InputActuator;

/// Map any Unicode character to its canonical X11 keysym (ASCII, Latin-1 incl. German
/// umlauts/ß, Euro sign, or `0x0100_0000 | codepoint` Unicode keysym).
pub fn char_to_keysym(ch: char) -> u32 {
    let cp = ch as u32;
    if (0x20..=0x7e).contains(&cp) || (0xa0..=0xff).contains(&cp) {
        return cp;
    }
    match ch {
        '\n' | '\r' => 0xff0d,
        '\t' => 0xff09,
        '€' => 0x20ac,
        _ => 0x0100_0000 | cp,
    }
}

/// Map a Freefall key name to an X11 keysym (core Latin-1, numpad, or X11 keysymdef).
pub fn keysym_for_key(name: &str) -> Option<u32> {
    let trimmed = name.trim();
    if trimmed.chars().count() == 1 {
        let ch = trimmed.chars().next()?;
        return Some(char_to_keysym(ch));
    }
    let lower = trimmed.to_ascii_lowercase();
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
        "ctrl" | "control" | "lctrl" | "leftctrl" => 0xffe3,
        "rctrl" | "rightctrl" => 0xffe4,
        "shift" | "lshift" | "leftshift" => 0xffe1,
        "rshift" | "rightshift" => 0xffe2,
        "alt" | "lalt" | "leftalt" => 0xffe9,
        "ralt" | "rightalt" | "altgr" => 0xffea,
        "super" | "meta" | "win" | "cmd" | "lwin" => 0xffeb,
        "rwin" | "rsuper" => 0xffec,
        "capslock" | "caps_lock" => 0xffe5,
        "numlock" | "num_lock" => 0xff7f,
        "printscreen" | "prtsc" => 0xff61,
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
        // Numpad parity with Windows W3 numpad support.
        "numpad0" | "kp_0" | "kp0" => 0xffb0,
        "numpad1" | "kp_1" | "kp1" => 0xffb1,
        "numpad2" | "kp_2" | "kp2" => 0xffb2,
        "numpad3" | "kp_3" | "kp3" => 0xffb3,
        "numpad4" | "kp_4" | "kp4" => 0xffb4,
        "numpad5" | "kp_5" | "kp5" => 0xffb5,
        "numpad6" | "kp_6" | "kp6" => 0xffb6,
        "numpad7" | "kp_7" | "kp7" => 0xffb7,
        "numpad8" | "kp_8" | "kp8" => 0xffb8,
        "numpad9" | "kp_9" | "kp9" => 0xffb9,
        "numpad_enter" | "kp_enter" => 0xff8d,
        "numpad_add" | "kp_add" | "add" => 0xffab,
        "numpad_subtract" | "kp_subtract" | "subtract" => 0xffad,
        "numpad_multiply" | "kp_multiply" | "multiply" => 0xffaa,
        "numpad_divide" | "kp_divide" | "divide" => 0xffaf,
        "numpad_decimal" | "kp_decimal" | "decimal" => 0xffae,
        _ => return None,
    };
    Some(sym)
}

/// Build a `keysym -> (keycode, needs_shift)` lookup table from an X11 `GetKeyboardMapping`
/// reply, indexing both unshifted (column 0) and shifted (column 1) keysyms so typing
/// shifted punctuation (`! @ : " ?`) and layout-native umlauts (`ä ö ü ß`) needs zero extra
/// X11 round-trips.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn build_keymap_table(
    min_keycode: u8,
    keysyms_per_keycode: usize,
    keysyms: &[u32],
) -> std::collections::HashMap<u32, (u8, bool)> {
    let mut map = std::collections::HashMap::new();
    if keysyms_per_keycode == 0 {
        return map;
    }
    // Pass 1: record unshifted (column 0) bindings first so they always win over shifted ones.
    for (i, chunk) in keysyms.chunks(keysyms_per_keycode).enumerate() {
        let kc = min_keycode.saturating_add(i as u8);
        if let Some(&sym0) = chunk.first() {
            if sym0 != 0 {
                map.entry(sym0).or_insert((kc, false));
            }
        }
    }
    // Pass 2: record shifted (column 1) bindings for keysyms not directly reachable unshifted.
    if keysyms_per_keycode >= 2 {
        for (i, chunk) in keysyms.chunks(keysyms_per_keycode).enumerate() {
            let kc = min_keycode.saturating_add(i as u8);
            if let Some(&sym1) = chunk.get(1) {
                if sym1 != 0 {
                    map.entry(sym1).or_insert((kc, true));
                }
            }
        }
    }
    map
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

    pub struct X11InputConn {
        pub display_key: Option<String>,
        pub conn: RustConnection,
        pub root: u32,
        pub keymap: HashMap<u32, (u8, bool)>,
        pub shift_kc: Option<u8>,
    }

    impl X11InputConn {
        pub fn connect(display_key: Option<String>) -> Result<Self> {
            if display_key.is_none() && std::env::var_os("DISPLAY").is_none() {
                anyhow::bail!("no DISPLAY set for XTest input");
            }
            let (conn, screen_num) = x11rb::connect(display_key.as_deref())?;
            let setup = conn.setup();
            let root = setup.roots[screen_num].root;
            let min_kc = setup.min_keycode;
            let max_kc = setup.max_keycode;
            let count = max_kc.saturating_sub(min_kc).saturating_add(1);
            let keymap = conn
                .get_keyboard_mapping(min_kc, count)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| build_keymap_table(min_kc, usize::from(r.keysyms_per_keycode), &r.keysyms))
                .unwrap_or_default();
            let shift_kc = keymap
                .get(&0xffe1)
                .or_else(|| keymap.get(&0xffe2))
                .map(|&(kc, _)| kc);
            Ok(Self {
                display_key,
                conn,
                root,
                keymap,
                shift_kc,
            })
        }

        pub fn warp(&self, x: i16, y: i16) -> Result<()> {
            self.conn
                .xtest_fake_input(X11_MOTION_NOTIFY, 0, 0, self.root, x, y, 0)?;
            Ok(())
        }

        pub fn mouse_event(&self, btn: MouseButton, down: bool, x: i16, y: i16) -> Result<()> {
            let ev = if down {
                X11_BUTTON_PRESS
            } else {
                X11_BUTTON_RELEASE
            };
            self.conn
                .xtest_fake_input(ev, button_code(btn), 0, self.root, x, y, 0)?;
            Ok(())
        }

        pub fn key_event(&self, key: &str, down: bool) -> Result<()> {
            let sym = keysym_for_key(key).ok_or_else(|| anyhow!("unmapped X11 key: {key:?}"))?;
            let &(kc, _) = self
                .keymap
                .get(&sym)
                .or_else(|| {
                    let lower = key.trim().to_ascii_lowercase();
                    keysym_for_key(&lower).and_then(|ls| self.keymap.get(&ls))
                })
                .ok_or_else(|| anyhow!("no X11 keycode for keysym 0x{sym:x} ({key:?})"))?;
            let ev = if down { X11_KEY_PRESS } else { X11_KEY_RELEASE };
            self.conn
                .xtest_fake_input(ev, kc, 0, self.root, 0, 0, 0)?;
            Ok(())
        }

        pub fn type_char(&self, ch: char) -> Result<()> {
            let sym = char_to_keysym(ch);
            if let Some(&(kc, needs_shift)) = self.keymap.get(&sym) {
                if needs_shift {
                    if let Some(skc) = self.shift_kc {
                        self.conn
                            .xtest_fake_input(X11_KEY_PRESS, skc, 0, self.root, 0, 0, 0)?;
                    }
                }
                self.conn
                    .xtest_fake_input(X11_KEY_PRESS, kc, 0, self.root, 0, 0, 0)?;
                self.conn
                    .xtest_fake_input(X11_KEY_RELEASE, kc, 0, self.root, 0, 0, 0)?;
                if needs_shift {
                    if let Some(skc) = self.shift_kc {
                        self.conn
                            .xtest_fake_input(X11_KEY_RELEASE, skc, 0, self.root, 0, 0, 0)?;
                    }
                }
            }
            Ok(())
        }

        pub fn scroll(&self, dx: i32, dy: i32, x: i16, y: i16) -> Result<()> {
            if dy != 0 {
                let btn = if dy > 0 { 4u8 } else { 5u8 };
                let steps = dy.unsigned_abs().clamp(1, 20);
                for _ in 0..steps {
                    self.conn
                        .xtest_fake_input(X11_BUTTON_PRESS, btn, 0, self.root, x, y, 0)?;
                    self.conn
                        .xtest_fake_input(X11_BUTTON_RELEASE, btn, 0, self.root, x, y, 0)?;
                }
            }
            if dx != 0 {
                let btn = if dx > 0 { 7u8 } else { 6u8 };
                let steps = dx.unsigned_abs().clamp(1, 20);
                for _ in 0..steps {
                    self.conn
                        .xtest_fake_input(X11_BUTTON_PRESS, btn, 0, self.root, x, y, 0)?;
                    self.conn
                        .xtest_fake_input(X11_BUTTON_RELEASE, btn, 0, self.root, x, y, 0)?;
                }
            }
            Ok(())
        }

        pub fn flush(&self) -> Result<()> {
            self.conn.flush()?;
            Ok(())
        }
    }

    fn button_code(btn: MouseButton) -> u8 {
        match btn {
            MouseButton::Left => 1,
            MouseButton::Middle => 2,
            MouseButton::Right => 3,
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct X11InputPool {
    conn: Option<xtest_impl::X11InputConn>,
    held_keys: BTreeSet<String>,
    held_buttons: Vec<MouseButton>,
}

#[cfg(target_os = "linux")]
impl X11InputPool {
    fn ensure_conn(&mut self) -> Result<&xtest_impl::X11InputConn> {
        let want_disp = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        let needs_reconnect = match self.conn.as_ref() {
            Some(c) => c.display_key != want_disp,
            None => true,
        };
        if needs_reconnect {
            self.conn = Some(xtest_impl::X11InputConn::connect(want_disp)?);
        }
        Ok(self.conn.as_ref().unwrap())
    }
}

#[cfg(target_os = "linux")]
static X11_INPUT_POOL: OnceLock<Mutex<X11InputPool>> = OnceLock::new();

#[cfg(target_os = "linux")]
fn input_pool() -> &'static Mutex<X11InputPool> {
    X11_INPUT_POOL.get_or_init(|| Mutex::new(X11InputPool::default()))
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxDriveActuator;

impl LinuxDriveActuator {
    pub fn release_held_inputs(&mut self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let (keys, btns) = {
                let mut pool = input_pool().lock().unwrap_or_else(|e| e.into_inner());
                if pool.held_keys.is_empty() && pool.held_buttons.is_empty() {
                    return Ok(());
                }
                let keys: Vec<String> = pool.held_keys.iter().cloned().collect();
                let btns: Vec<MouseButton> = pool.held_buttons.drain(..).collect();
                pool.held_keys.clear();
                (keys, btns)
            };
            return self.release_all(&keys, &btns);
        }
        #[cfg(not(target_os = "linux"))]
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
            if let ParsedCommand::Wait { ms } = cmd {
                std::thread::sleep(std::time::Duration::from_millis(u64::from(*ms).min(10_000)));
                return Ok(());
            }
            if crate::wayland::is_native_wayland_host() {
                return crate::wayland::execute_wayland_drive(cmd, mapping, desktop);
            }
            let map_xy = |x: i32, y: i32| -> (i16, i16) {
                let (px, py) = mapping.to_physical_px(f64::from(x), f64::from(y));
                (
                    px.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    py.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                )
            };

            let run_once = |pool: &mut X11InputPool| -> Result<()> {
                let conn = pool.ensure_conn()?;
                match cmd {
                    ParsedCommand::Move { x, y } => {
                        let (gx, gy) = map_xy(*x, *y);
                        conn.warp(gx, gy)?;
                    }
                    ParsedCommand::Click {
                        x,
                        y,
                        button,
                        count,
                    } => {
                        let (gx, gy) = map_xy(*x, *y);
                        conn.warp(gx, gy)?;
                        for _ in 0..(*count).max(1) {
                            conn.mouse_event(*button, true, gx, gy)?;
                            conn.mouse_event(*button, false, gx, gy)?;
                        }
                    }
                    ParsedCommand::Double { x, y } => {
                        let (gx, gy) = map_xy(*x, *y);
                        conn.warp(gx, gy)?;
                        for _ in 0..2 {
                            conn.mouse_event(MouseButton::Left, true, gx, gy)?;
                            conn.mouse_event(MouseButton::Left, false, gx, gy)?;
                        }
                    }
                    ParsedCommand::HoldMouse { button } => {
                        conn.mouse_event(*button, true, 0, 0)?;
                        conn.flush()?;
                        if !pool.held_buttons.contains(button) {
                            pool.held_buttons.push(*button);
                        }
                        return Ok(());
                    }
                    ParsedCommand::ReleaseMouse { button } => {
                        conn.mouse_event(*button, false, 0, 0)?;
                        conn.flush()?;
                        pool.held_buttons.retain(|b| b != button);
                        return Ok(());
                    }
                    ParsedCommand::HoldKey { key } => {
                        conn.key_event(key, true)?;
                        conn.flush()?;
                        pool.held_keys.insert(key.clone());
                        return Ok(());
                    }
                    ParsedCommand::ReleaseKey { key } => {
                        conn.key_event(key, false)?;
                        conn.flush()?;
                        pool.held_keys.remove(key);
                        return Ok(());
                    }
                    ParsedCommand::Drag { x1, y1, x2, y2 } => {
                        let (sx, sy) = map_xy(*x1, *y1);
                        let (ex, ey) = map_xy(*x2, *y2);
                        conn.warp(sx, sy)?;
                        conn.mouse_event(MouseButton::Left, true, sx, sy)?;
                        conn.flush()?;
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        conn.warp(ex, ey)?;
                        conn.flush()?;
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        conn.mouse_event(MouseButton::Left, false, ex, ey)?;
                    }
                    ParsedCommand::Stroke { points } => {
                        if let Some(&(sx, sy)) = points.first() {
                            let (gx, gy) = map_xy(sx, sy);
                            conn.warp(gx, gy)?;
                            conn.mouse_event(MouseButton::Left, true, gx, gy)?;
                            for &(px, py) in points.iter().skip(1) {
                                let (nx, ny) = map_xy(px, py);
                                conn.warp(nx, ny)?;
                            }
                            let (lx, ly) =
                                points.last().map_or((gx, gy), |&(px, py)| map_xy(px, py));
                            conn.mouse_event(MouseButton::Left, false, lx, ly)?;
                        }
                    }
                    ParsedCommand::Scroll { x, y, dx, dy } => {
                        let (gx, gy) = map_xy(*x, *y);
                        conn.warp(gx, gy)?;
                        conn.scroll(*dx, *dy, gx, gy)?;
                    }
                    ParsedCommand::Press { keys } => {
                        for k in keys {
                            conn.key_event(k, true)?;
                        }
                        for k in keys.iter().rev() {
                            let _ = conn.key_event(k, false);
                        }
                    }
                    ParsedCommand::TypeText { text } => {
                        for ch in text.chars() {
                            let _ = conn.type_char(ch);
                        }
                    }
                    other => {
                        anyhow::bail!("unsupported Linux drive command: {other:?}");
                    }
                }
                conn.flush()?;
                Ok(())
            };

            let mut pool = input_pool().lock().unwrap_or_else(|e| e.into_inner());
            if let Err(first_err) = run_once(&mut pool) {
                // Retry once after dropping a possibly stale X11 socket.
                pool.conn = None;
                return run_once(&mut pool).map_err(|_| first_err);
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
            let mut pool = input_pool().lock().unwrap_or_else(|e| e.into_inner());
            if let Ok(conn) = pool.ensure_conn() {
                for k in keys {
                    let _ = conn.key_event(k, false);
                }
                for b in buttons {
                    let _ = conn.mouse_event(*b, false, 0, 0);
                }
                let _ = conn.flush();
            }
            pool.held_keys.clear();
            pool.held_buttons.clear();
        }
        let _ = (keys, buttons);
        Ok(())
    }
}

pub struct SessionHeldInputGuard;

impl Drop for SessionHeldInputGuard {
    fn drop(&mut self) {
        let mut act = LinuxDriveActuator;
        let _ = act.release_held_inputs();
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
    fn maps_common_keysyms_numpad_and_unicode() {
        assert_eq!(keysym_for_key("enter"), Some(0xff0d));
        assert_eq!(keysym_for_key("esc"), Some(0xff1b));
        assert_eq!(keysym_for_key("ctrl"), Some(0xffe3));
        assert_eq!(keysym_for_key("a"), Some(b'a' as u32));
        assert_eq!(keysym_for_key("A"), Some(b'A' as u32));
        assert_eq!(keysym_for_key("F5"), Some(0xffc2));
        assert_eq!(keysym_for_key("numpad7"), Some(0xffb7));
        assert_eq!(keysym_for_key("kp_enter"), Some(0xff8d));
        assert_eq!(char_to_keysym('ä'), 0x00e4);
        assert_eq!(char_to_keysym('ß'), 0x00df);
        assert_eq!(char_to_keysym('€'), 0x20ac);
    }

    #[test]
    fn build_keymap_table_indexes_unshifted_and_shifted_columns() {
        // Keycode 10: '1' unshifted, '!' shifted; Keycode 38: 'a' unshifted, 'A' shifted.
        let syms = vec![b'1' as u32, b'!' as u32, b'a' as u32, b'A' as u32];
        let map = build_keymap_table(10, 2, &syms);
        assert_eq!(map.get(&(b'1' as u32)), Some(&(10, false)));
        assert_eq!(map.get(&(b'!' as u32)), Some(&(10, true)));
        assert_eq!(map.get(&(b'a' as u32)), Some(&(11, false)));
        assert_eq!(map.get(&(b'A' as u32)), Some(&(11, true)));
    }
}
