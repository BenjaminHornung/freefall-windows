use anyhow::{anyhow, Result};
use freefall_core::commands::{MouseButton, ParsedCommand};
use freefall_core::mapping::{to_sendinput_abs, DisplayMapping, VirtualDesktopBounds};
use freefall_core::safety::OUR_TAG;
use freefall_core::traits::InputActuator;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Grace period after sending Ctrl+V before restoring the previous clipboard.
/// Win32/Electron/Office apps often process `WM_PASTE` asynchronously, so
/// restoring too early can paste the old clipboard text instead.
const FAST_PASTE_RESTORE_DELAY_MS: u64 = 75;

/// Text of at least this length is pasted even if every character could be typed.
const FAST_PASTE_MIN_CHARS: usize = 32;

/// Pause between consecutive `KEYEVENTF_UNICODE` characters in `type` commands
/// when falling back from fast-paste / hardware VK dispatch.
/// Must comfortably exceed a 60 Hz frame (16.7 ms) because Windows 11 WinUI3
/// apps (Notepad, Paint dialogs) reorder or overwrite `VK_PACKET` characters
/// queued before TSF flushes the previous packet.
const UNICODE_KEY_PACE_MS: u64 = 35;
/// Light pause between consecutive hardware virtual-key characters.
const VK_KEY_PACE_MS: u64 = 2;

// Pacing of `stroke` and `drag`. WinUI3 apps such as Win11 Paint process input
// once per UI frame (16.7 ms at 60 Hz), so every settle around a button
// transition must outlast a whole frame.

/// Pause on the start point before LeftDown, so the app hit-tests it first.
/// Paint grabs a pasted selection only after it switched to the move cursor.
const STROKE_HOVER_SETTLE_MS: u64 = 24;
/// Pause after LeftDown, so Win11 Paint starts the stroke at its first point.
const STROKE_DOWN_SETTLE_MS: u64 = 24;
/// Pause between two interpolated pointer moves of a stroke.
const STROKE_STEP_MS: u64 = 4;
/// Pause on every inner corner, so Win11 Paint samples it before the turn.
const STROKE_VERTEX_DWELL_MS: u64 = 6;
/// Pause on the last point before LeftUp, so DirectInk flushes the final
/// samples instead of cutting off the tail of the stroke.
const STROKE_PRE_UP_SETTLE_MS: u64 = 24;
/// Pause after LeftUp, so Win11 Paint commits the stroke before the next
/// command of the batch, for example a click on another color swatch.
const STROKE_UP_SETTLE_MS: u64 = 24;

fn held_ledger() -> &'static Mutex<HeldInputLedger> {
    static LEDGER: OnceLock<Mutex<HeldInputLedger>> = OnceLock::new();
    LEDGER.get_or_init(|| Mutex::new(HeldInputLedger::new()))
}

fn lock_held_ledger() -> MutexGuard<'static, HeldInputLedger> {
    held_ledger()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn with_held_ledger<R>(f: impl FnOnce(&mut HeldInputLedger) -> R) -> R {
    let mut ledger = lock_held_ledger();
    f(&mut ledger)
}

/// Platform-independent record of virtual keys and mouse buttons that are
/// currently held down by this process.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeldInputLedger {
    held_keys: Vec<(u16, bool)>,
    held_buttons: Vec<MouseButton>,
}

impl HeldInputLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_key_down(&mut self, vk: u16, ext: bool) {
        if !self.held_keys.contains(&(vk, ext)) {
            self.held_keys.push((vk, ext));
        }
    }

    pub fn mark_key_up(&mut self, vk: u16, ext: bool) {
        self.held_keys
            .retain(|&(held_vk, held_ext)| held_vk != vk || held_ext != ext);
    }

    pub fn mark_mouse_down(&mut self, button: MouseButton) {
        if !self.held_buttons.contains(&button) {
            self.held_buttons.push(button);
        }
    }

    pub fn mark_mouse_up(&mut self, button: MouseButton) {
        self.held_buttons.retain(|&held| held != button);
    }

    pub fn is_empty(&self) -> bool {
        self.held_keys.is_empty() && self.held_buttons.is_empty()
    }

    pub fn held_keys(&self) -> &[(u16, bool)] {
        &self.held_keys
    }

    pub fn held_buttons(&self) -> &[MouseButton] {
        &self.held_buttons
    }

    pub fn build_release_plan(
        &self,
        extra_keys: &[(u16, bool)],
        extra_buttons: &[MouseButton],
    ) -> (Vec<(u16, bool)>, Vec<MouseButton>) {
        let mut keys = Vec::with_capacity(self.held_keys.len() + extra_keys.len());
        for &key in self.held_keys.iter().rev() {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for &key in extra_keys {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }

        let mut buttons = Vec::with_capacity(self.held_buttons.len() + extra_buttons.len());
        for &button in self.held_buttons.iter().rev() {
            if !buttons.contains(&button) {
                buttons.push(button);
            }
        }
        for &button in extra_buttons {
            if !buttons.contains(&button) {
                buttons.push(button);
            }
        }
        (keys, buttons)
    }

    pub fn confirm_released(&mut self, keys: &[(u16, bool)], buttons: &[MouseButton]) {
        self.held_keys.retain(|key| !keys.contains(key));
        self.held_buttons.retain(|button| !buttons.contains(button));
    }
}

/// Decides whether `TypeText` should use clipboard `Ctrl+V` fast-paste (with
/// previous clipboard restoration) instead of per-keystroke injection.
///
/// Windows 11 WinUI3 apps (Notepad) corrupt queued `KEYEVENTF_UNICODE`
/// (`VK_PACKET`) keystrokes, while clipboard paste delivers arbitrary Unicode
/// atomically in a single `WM_PASTE`. Short text stays off the clipboard unless
/// `can_type` rejects one of its characters.
fn should_use_fast_paste(
    text: &str,
    fast_paste_disabled: bool,
    can_type: impl Fn(char) -> bool,
) -> bool {
    !fast_paste_disabled
        && !text.contains('\t')
        && (text.chars().count() >= FAST_PASTE_MIN_CHARS || text.chars().any(|ch| !can_type(ch)))
}

/// CapsLock inverts the Shift state that `VkKeyScanExW` reports. German layouts
/// use it as a full shift lock, so `1700` would even arrive as `!/==`.
fn can_use_hardware_vk_typing(caps_lock_on: bool) -> bool {
    !caps_lock_on
}

const CF_TEXT: u32 = 1;
const CF_OEMTEXT: u32 = 7;
const CF_UNICODETEXT: u32 = 13;
const CF_LOCALE: u32 = 16;

/// Whether rewriting the clipboard as plain text keeps everything in `formats`.
/// Excel cells, HTML, RTF, bitmaps and copied files all carry further formats.
fn is_plain_text_clipboard(formats: &[u32]) -> bool {
    formats
        .iter()
        .all(|format| matches!(*format, CF_TEXT | CF_OEMTEXT | CF_UNICODETEXT | CF_LOCALE))
}

/// Safe non-dead BMP characters that can be dispatched via `VkKeyScanExW`
/// hardware virtual keys on the foreground keyboard layout (including layout
/// letters such as German `ÄÖÜäöüß`, while never risking dead-key composition
/// like `^`, `` ` ``, `~`, `´`, `¨`).
fn is_safe_hardware_vk_char(ch: char) -> bool {
    if ch.is_control() || u32::from(ch) > 0xFFFF {
        return false;
    }
    ch.is_alphanumeric()
        || matches!(
            ch,
            ' ' | '.' | ',' | '-' | '_' | '/' | ':' | ';' | '+' | '=' | '(' | ')' | '!' | '?'
        )
}

/// Splits `text` into per-character UTF-16 code-unit groups so BMP characters
/// are sent one at a time and astral characters stay together as one surrogate
/// pair in a single `SendInput` call.
fn unicode_codepoint_units(text: &str) -> Vec<Vec<u16>> {
    let mut buf = [0u16; 2];
    text.chars()
        .map(|ch| ch.encode_utf16(&mut buf).to_vec())
        .collect()
}

/// Compute adaptive interpolation steps for a pointer drag or held-mouse stroke
/// from physical pixel deltas so short micro-drags stay crisp (min 6 steps) and
/// long WinUI3/DirectInk strokes (e.g. Paint) stay continuous (up to 48 steps).
pub(crate) fn drag_step_count_px(dx_px: f64, dy_px: f64) -> i32 {
    if !dx_px.is_finite() || !dy_px.is_finite() {
        return 6;
    }
    let dist = dx_px.hypot(dy_px);
    ((dist / 8.0).ceil() as i32).clamp(6, 48)
}

/// Expand a polyline into evenly spaced pixel samples. Every segment uses the
/// adaptive drag step count (minimum 6, maximum 48) and ends exactly on its
/// endpoint, so consecutive segments join without gaps.
pub(crate) fn interpolate_stroke_points(points: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let Some(&first) = points.first() else {
        return Vec::new();
    };
    let mut out = vec![first];
    for pair in points.windows(2) {
        let from = pair[0];
        let to = pair[1];
        let dx = i64::from(to.0) - i64::from(from.0);
        let dy = i64::from(to.1) - i64::from(from.1);
        let steps = i64::from(drag_step_count_px(dx as f64, dy as f64));
        for step in 1..=steps {
            let x = i64::from(from.0) + (dx * step) / steps;
            let y = i64::from(from.1) + (dy * step) / steps;
            out.push((x as i32, y as i32));
        }
    }
    out
}

/// One pointer move of a held-button stroke and the pause that follows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StrokeMove {
    point: (i32, i32),
    pause_ms: u64,
}

/// Plans the moves between LeftDown and LeftUp: evenly interpolated samples with
/// a longer pause on every inner corner of the polyline and a full settle on its
/// last point.
fn plan_stroke_moves(points: &[(i32, i32)]) -> Vec<StrokeMove> {
    let mut moves = Vec::new();
    for segment in points.windows(2) {
        moves.extend(
            interpolate_stroke_points(segment)
                .into_iter()
                .skip(1)
                .map(|point| StrokeMove {
                    point,
                    pause_ms: STROKE_STEP_MS,
                }),
        );
        if let Some(corner) = moves.last_mut() {
            corner.pause_ms = STROKE_VERTEX_DWELL_MS;
        }
    }
    if let Some(last) = moves.last_mut() {
        last.pause_ms = STROKE_PRE_UP_SETTLE_MS;
    }
    moves
}

/// Pure release-plan builder for a drag that failed after its left-button
/// down transition. The left button is always included so cleanup is not
/// skipped even if the down transition was never recorded in the ledger.
fn drag_abort_release_plan(ledger: &HeldInputLedger) -> (Vec<(u16, bool)>, Vec<MouseButton>) {
    ledger.build_release_plan(&[], &[MouseButton::Left])
}

/// Clears released entries from the ledger only after the release dispatch
/// succeeded, so a failed release can be retried.
fn confirm_release_on_success(
    ledger: &mut HeldInputLedger,
    keys: &[(u16, bool)],
    buttons: &[MouseButton],
    dispatch: &Result<()>,
) {
    if dispatch.is_ok() {
        ledger.confirm_released(keys, buttons);
    }
}

/// Single-key punctuation characters whose Win32 virtual key varies across
/// keyboard layouts (e.g. `/` is `VK_OEM_2` on US-QWERTY, but `Shift+7` on
/// German QWERTZ where `VK_OEM_2` produces `#`).
fn single_layout_press_char(key: &str) -> Option<char> {
    let mut chars = key.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    matches!(
        ch,
        '/' | '=' | '-' | ';' | '\'' | '[' | ']' | '\\' | ',' | '.' | '`' | '+' | '*'
    )
    .then_some(ch)
}

/// Converts a `VkKeyScanExW` return value for a single layout-dependent
/// punctuation press into `(vk, ext)` chord keys (modifiers first, then key).
///
/// Returns `None` when the key is unmapped, a dead key, CapsLock is active
/// (which inverts Shift on German layouts), or requires an unsupported
/// modifier combination; callers then fall back to `KEYEVENTF_UNICODE`.
fn plan_layout_press_vks(
    vk_scan_encoded: i16,
    is_dead_key: bool,
    caps_lock_on: bool,
) -> Option<Vec<(u16, bool)>> {
    if vk_scan_encoded == -1 || is_dead_key || caps_lock_on {
        return None;
    }
    let vk = (vk_scan_encoded & 0xFF) as u16;
    let shift_state = ((vk_scan_encoded >> 8) & 0xFF) as u8;
    if vk == 0 {
        return None;
    }
    match shift_state {
        0 => Some(vec![(vk, false)]),
        1 => Some(vec![(0xA0, false), (vk, false)]), // VK_LSHIFT + vk (e.g. DE `/` = Shift+7)
        6 => Some(vec![(0xA5, true), (vk, false)]),  // AltGr (VK_RMENU) + vk (e.g. DE `[`, `]`, `\`)
        _ => None,
    }
}

pub fn win_vk_for_key(name: &str) -> Option<(u16, bool)> {
    let ext = matches!(
        name,
        "delete"
            | "forwarddelete"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
            | "left"
            | "right"
            | "up"
            | "down"
            | "cmd"
            | "rightcmd"
            | "rightcontrol"
            | "rightoption"
    );
    let vk: u16 = match name {
        "a" => 0x41,
        "b" => 0x42,
        "c" => 0x43,
        "d" => 0x44,
        "e" => 0x45,
        "f" => 0x46,
        "g" => 0x47,
        "h" => 0x48,
        "i" => 0x49,
        "j" => 0x4A,
        "k" => 0x4B,
        "l" => 0x4C,
        "m" => 0x4D,
        "n" => 0x4E,
        "o" => 0x4F,
        "p" => 0x50,
        "q" => 0x51,
        "r" => 0x52,
        "s" => 0x53,
        "t" => 0x54,
        "u" => 0x55,
        "v" => 0x56,
        "w" => 0x57,
        "x" => 0x58,
        "y" => 0x59,
        "z" => 0x5A,
        "0" => 0x30,
        "1" => 0x31,
        "2" => 0x32,
        "3" => 0x33,
        "4" => 0x34,
        "5" => 0x35,
        "6" => 0x36,
        "7" => 0x37,
        "8" => 0x38,
        "9" => 0x39,
        "=" => 0xBB,
        "-" => 0xBD,
        "]" => 0xDD,
        "[" => 0xDB,
        "'" => 0xDE,
        ";" => 0xBA,
        "\\" => 0xDC,
        "," => 0xBC,
        "/" => 0xBF,
        "." => 0xBE,
        "`" => 0xC0,
        "return" => 0x0D,
        "tab" => 0x09,
        "space" => 0x20,
        "backspace" => 0x08,
        "escape" => 0x1B,
        "delete" | "forwarddelete" => 0x2E,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "help" => 0x2F,
        "capslock" => 0x14,
        "f1" => 0x70,
        "f2" => 0x71,
        "f3" => 0x72,
        "f4" => 0x73,
        "f5" => 0x74,
        "f6" => 0x75,
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f11" => 0x7A,
        "f12" => 0x7B,
        "mute" => 0xAD,
        "volumedown" => 0xAE,
        "volumeup" => 0xAF,
        "divide" | "numpad_divide" => 0x6F,
        "multiply" | "numpad_multiply" => 0x6A,
        "add" | "numpad_add" => 0x6B,
        "subtract" | "numpad_subtract" => 0x6D,
        "cmd" => 0x5B,
        "rightcmd" => 0x5C,
        "shift" => 0xA0,
        "rightshift" => 0xA1,
        "control" => 0xA2,
        "rightcontrol" => 0xA3,
        "option" => 0xA4,
        "rightoption" => 0xA5,
        _ => return None,
    };
    Some((vk, ext))
}

#[derive(Default)]
pub struct WinDriveActuator;

impl WinDriveActuator {
    #[cfg(windows)]
    fn dispatch_inputs(inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = Self::send_input(inputs);
        if sent != inputs.len() as u32 {
            return Err(anyhow!("SendInput dispatched {sent}/{} events", inputs.len()));
        }
        Ok(())
    }

    /// Injects `inputs` and returns how many events Windows accepted.
    #[cfg(all(windows, not(test)))]
    fn send_input(inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> u32 {
        use std::mem::size_of;
        use windows::Win32::UI::Input::KeyboardAndMouse::{SendInput, INPUT};
        unsafe { SendInput(inputs, size_of::<INPUT>() as i32) }
    }

    /// Unit tests record the events instead of typing on the desktop they run on.
    #[cfg(all(windows, test))]
    fn send_input(inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> u32 {
        tests::record_sent_inputs(inputs)
    }

    /// Dispatches one key chord: all key-downs, then the matching key-ups. If
    /// SendInput stops partway, the keys are released so a failed chord never
    /// leaves Shift or Ctrl held down.
    #[cfg(windows)]
    fn dispatch_key_chord(
        chord: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT],
    ) -> Result<()> {
        let result = Self::dispatch_inputs(chord);
        if result.is_err() {
            let _ = Self::dispatch_inputs(&chord[chord.len() / 2..]);
        }
        result
    }

    /// Dispatches one atomic click batch. If SendInput stops partway, the
    /// button is released so a failed click never leaves it held down.
    #[cfg(windows)]
    fn dispatch_click(
        inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT],
        up: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS,
    ) -> Result<()> {
        let result = Self::dispatch_inputs(inputs);
        if result.is_err() {
            let _ = Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, up)]);
        }
        result
    }

    #[cfg(windows)]
    fn mouse_event(
        dx: i32,
        dy: i32,
        mouse_data: u32,
        flags: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS,
    ) -> windows::Win32::UI::Input::KeyboardAndMouse::INPUT {
        use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT, INPUT_0, INPUT_MOUSE, MOUSEINPUT};
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: OUR_TAG,
                },
            },
        }
    }

    #[cfg(windows)]
    fn key_vk_event(
        vk: u16,
        ext: bool,
        up: bool,
    ) -> windows::Win32::UI::Input::KeyboardAndMouse::INPUT {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MapVirtualKeyW, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
            KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, VIRTUAL_KEY,
        };
        let mut flags = windows::Win32::UI::Input::KeyboardAndMouse::KEYBD_EVENT_FLAGS(0);
        if ext {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        if up {
            flags |= KEYEVENTF_KEYUP;
        }
        let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) as u16 };
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: OUR_TAG,
                },
            },
        }
    }

    #[cfg(windows)]
    fn foreground_keyboard_layout() -> windows::Win32::UI::Input::KeyboardAndMouse::HKL {
        use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetForegroundWindow, GetWindowThreadProcessId,
        };
        unsafe {
            let fg = GetForegroundWindow();
            let tid = if fg.0.is_null() {
                0
            } else {
                GetWindowThreadProcessId(fg, None)
            };
            GetKeyboardLayout(tid)
        }
    }

    #[cfg(windows)]
    fn is_caps_lock_on() -> bool {
        use windows::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, VK_CAPITAL};
        unsafe { (GetKeyState(i32::from(VK_CAPITAL.0)) & 1) != 0 }
    }

    /// Maps a safe BMP character to hardware virtual-key events (plain or
    /// Shift-only) for `hkl`, avoiding `KEYEVENTF_UNICODE` (`VK_PACKET`).
    #[cfg(windows)]
    fn hardware_vk_events_for_char(
        ch: char,
        hkl: windows::Win32::UI::Input::KeyboardAndMouse::HKL,
        caps_lock_on: bool,
    ) -> Option<Vec<windows::Win32::UI::Input::KeyboardAndMouse::INPUT>> {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MapVirtualKeyExW, VkKeyScanExW, MAPVK_VK_TO_CHAR,
        };
        if !can_use_hardware_vk_typing(caps_lock_on) || !is_safe_hardware_vk_char(ch) {
            return None;
        }
        let encoded = unsafe { VkKeyScanExW(ch as u16, hkl) };
        if encoded == -1 {
            return None;
        }
        let vk = (encoded & 0xFF) as u16;
        let shift_state = ((encoded >> 8) & 0xFF) as u8;
        // Only plain (0) or Shift (1); skip Ctrl/AltGr combos to avoid side effects.
        if shift_state > 1 || vk == 0 {
            return None;
        }
        // Reject any dead key on the active layout (Win32 sets bit 31).
        let mapped = unsafe { MapVirtualKeyExW(vk as u32, MAPVK_VK_TO_CHAR, hkl) };
        if (mapped & 0x8000_0000) != 0 {
            return None;
        }
        let mut seq = Vec::with_capacity(if shift_state == 1 { 4 } else { 2 });
        if shift_state == 1 {
            seq.push(Self::key_vk_event(0xA0, false, false)); // VK_LSHIFT down
        }
        seq.push(Self::key_vk_event(vk, false, false));
        seq.push(Self::key_vk_event(vk, false, true));
        if shift_state == 1 {
            seq.push(Self::key_vk_event(0xA0, false, true)); // VK_LSHIFT up
        }
        Some(seq)
    }

    #[cfg(windows)]
    fn key_unicode_pair(unit: u16) -> [windows::Win32::UI::Input::KeyboardAndMouse::INPUT; 2] {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
            VIRTUAL_KEY,
        };
        [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: OUR_TAG,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: OUR_TAG,
                    },
                },
            },
        ]
    }

    /// Pastes `text` with Ctrl+V and puts the previous clipboard content back.
    /// Returns `false` when the text still has to be typed.
    #[cfg(windows)]
    fn fast_paste(text: &str) -> bool {
        let Some(previous) = RestorableClipboard::capture() else {
            return false;
        };
        if write_fast_paste_text(text).is_err() {
            previous.restore();
            return false;
        }
        let paste_result = Self::dispatch_key_chord(&[
            Self::key_vk_event(0xA2, false, false), // VK_LCONTROL
            Self::key_vk_event(0x56, false, false), // 'V'
            Self::key_vk_event(0x56, false, true),
            Self::key_vk_event(0xA2, false, true),
        ]);
        std::thread::sleep(std::time::Duration::from_millis(
            FAST_PASTE_RESTORE_DELAY_MS,
        ));
        previous.restore();
        paste_result.is_ok()
    }

    #[cfg(windows)]
    fn dispatch_release_plan(keys: &[(u16, bool)], buttons: &[MouseButton]) -> Result<()> {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTUP,
        };
        let mut seq = Vec::with_capacity(keys.len() + buttons.len());
        for &(vk, ext) in keys {
            seq.push(Self::key_vk_event(vk, ext, true));
        }
        for &button in buttons {
            let up = match button {
                MouseButton::Left => MOUSEEVENTF_LEFTUP,
                MouseButton::Right => MOUSEEVENTF_RIGHTUP,
                MouseButton::Middle => MOUSEEVENTF_MIDDLEUP,
            };
            seq.push(Self::mouse_event(0, 0, 0, up));
        }
        Self::dispatch_inputs(&seq)
    }

    #[cfg(windows)]
    fn release_aborted_left_button() -> Result<()> {
        use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_LEFTUP;
        let cleanup_buttons = with_held_ledger(|ledger| drag_abort_release_plan(ledger).1);
        if !cleanup_buttons.contains(&MouseButton::Left) {
            return Ok(());
        }
        Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, MOUSEEVENTF_LEFTUP)])?;
        with_held_ledger(|ledger| ledger.mark_mouse_up(MouseButton::Left));
        Ok(())
    }

    /// Presses the left button on the first point, moves along `points` and
    /// releases it on the last one. A user interrupt stops the gesture before the
    /// next event and releases the button. `gesture` names the command in errors.
    #[cfg(windows)]
    fn drag_left_button_along(
        gesture: &str,
        points: &[(i32, i32)],
        desktop: VirtualDesktopBounds,
    ) -> Result<()> {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE,
            MOUSEEVENTF_VIRTUALDESK,
        };

        let &[start, .., end] = points else {
            return Err(anyhow!("{gesture} needs at least 2 points"));
        };
        let move_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        let event_at = |(px, py): (i32, i32), flags| {
            let (ax, ay) = to_sendinput_abs(px, py, desktop);
            Self::mouse_event(ax, ay, 0, flags)
        };
        let pause = |ms: u64| std::thread::sleep(std::time::Duration::from_millis(ms));
        let start_generation = crate::hooks::interrupt_generation();
        let ensure_not_interrupted = || {
            if crate::hooks::interrupt_generation() == start_generation {
                Ok(())
            } else {
                Err(anyhow!("{gesture} interrupted by user input"))
            }
        };

        Self::dispatch_inputs(&[event_at(start, move_flags)])?;
        pause(STROKE_HOVER_SETTLE_MS);
        ensure_not_interrupted()?;
        Self::dispatch_inputs(&[event_at(start, move_flags | MOUSEEVENTF_LEFTDOWN)])?;
        with_held_ledger(|ledger| ledger.mark_mouse_down(MouseButton::Left));
        pause(STROKE_DOWN_SETTLE_MS);
        let held_result = (|| -> Result<()> {
            for stroke_move in plan_stroke_moves(points) {
                // Checked after every pause, including the settle above.
                ensure_not_interrupted()?;
                Self::dispatch_inputs(&[event_at(stroke_move.point, move_flags)])?;
                pause(stroke_move.pause_ms);
            }
            ensure_not_interrupted()?;
            Self::dispatch_inputs(&[event_at(end, move_flags | MOUSEEVENTF_LEFTUP)])
        })();
        if let Err(err) = held_result {
            let _ = Self::release_aborted_left_button();
            return Err(err);
        }
        with_held_ledger(|ledger| ledger.mark_mouse_up(MouseButton::Left));
        pause(STROKE_UP_SETTLE_MS);
        Ok(())
    }

    /// Releases every key and mouse button this process still holds.
    ///
    /// Dropping an actuator does not do this: the runner builds one per command,
    /// and `hold shift` has to last until `release shift`. The session releases
    /// leftovers through [`SessionHeldInputGuard`].
    pub fn release_held_inputs(&mut self) -> Result<()> {
        #[cfg(windows)]
        {
            let (keys, buttons) = with_held_ledger(|ledger| ledger.build_release_plan(&[], &[]));
            if keys.is_empty() && buttons.is_empty() {
                return Ok(());
            }
            let result = Self::dispatch_release_plan(&keys, &buttons);
            with_held_ledger(|ledger| {
                confirm_release_on_success(ledger, &keys, &buttons, &result);
            });
            result
        }
        #[cfg(not(windows))]
        {
            Ok(())
        }
    }
}

/// Releases all held keys and mouse buttons when the session ends, whether it
/// returns, fails or is cancelled.
pub struct SessionHeldInputGuard;

impl Drop for SessionHeldInputGuard {
    fn drop(&mut self) {
        let _ = WinDriveActuator.release_held_inputs();
    }
}

/// Clipboard opened by this process, closed on drop.
#[cfg(windows)]
struct OpenedClipboard;

#[cfg(windows)]
impl OpenedClipboard {
    /// Another process may hold the clipboard for a moment, for example the app
    /// that handles our paste, so a busy clipboard is retried briefly.
    fn open() -> Result<Self> {
        use windows::Win32::System::DataExchange::OpenClipboard;
        const ATTEMPTS: u32 = 5;
        const RETRY_PAUSE: std::time::Duration = std::time::Duration::from_millis(10);

        for attempt in 1..=ATTEMPTS {
            if unsafe { OpenClipboard(None) }.is_ok() {
                return Ok(Self);
            }
            if attempt < ATTEMPTS {
                std::thread::sleep(RETRY_PAUSE);
            }
        }
        Err(anyhow!("OpenClipboard failed"))
    }

    fn formats(&self) -> Vec<u32> {
        use windows::Win32::System::DataExchange::EnumClipboardFormats;
        let mut formats = Vec::new();
        let mut format = unsafe { EnumClipboardFormats(0) };
        while format != 0 {
            formats.push(format);
            format = unsafe { EnumClipboardFormats(format) };
        }
        formats
    }

    fn text(&self) -> Result<String> {
        use windows::Win32::Foundation::HGLOBAL;
        use windows::Win32::System::DataExchange::GetClipboardData;
        use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};

        unsafe {
            let hmem = HGLOBAL(GetClipboardData(CF_UNICODETEXT)?.0);
            let ptr = GlobalLock(hmem) as *const u16;
            if ptr.is_null() {
                return Ok(String::new());
            }
            let mut len = 0usize;
            while *ptr.add(len) != 0 {
                len += 1;
            }
            let text = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
            let _ = GlobalUnlock(hmem);
            Ok(text)
        }
    }

    fn clear(&self) -> Result<()> {
        use windows::Win32::System::DataExchange::EmptyClipboard;
        unsafe { EmptyClipboard() }?;
        Ok(())
    }

    fn set_text(&self, text: &str) -> Result<()> {
        let bytes: Vec<u8> = text
            .encode_utf16()
            .chain(std::iter::once(0))
            .flat_map(u16::to_ne_bytes)
            .collect();
        self.set_data(CF_UNICODETEXT, &bytes)
    }

    fn set_data(&self, format: u32, bytes: &[u8]) -> Result<()> {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::DataExchange::SetClipboardData;
        use windows::Win32::System::Memory::{
            GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
        };

        unsafe {
            let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes.len())?;
            let dst = GlobalLock(hmem) as *mut u8;
            if dst.is_null() {
                anyhow::bail!("GlobalLock returned null");
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let _ = GlobalUnlock(hmem);
            SetClipboardData(format, HANDLE(hmem.0))?;
        }
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for OpenedClipboard {
    fn drop(&mut self) {
        let _ = unsafe { windows::Win32::System::DataExchange::CloseClipboard() };
    }
}

/// Clipboard content that a fast-paste can put back without any loss.
#[cfg(windows)]
enum RestorableClipboard {
    Empty,
    PlainText(String),
}

#[cfg(windows)]
impl RestorableClipboard {
    /// Returns `None` when the clipboard holds more than plain text or cannot be
    /// read. It must not be overwritten then.
    fn capture() -> Option<Self> {
        let clipboard = OpenedClipboard::open().ok()?;
        let formats = clipboard.formats();
        if formats.is_empty() {
            return Some(Self::Empty);
        }
        if !is_plain_text_clipboard(&formats) {
            return None;
        }
        clipboard.text().ok().map(Self::PlainText)
    }

    /// Replaces the pasted text. An empty clipboard is emptied again, so typed
    /// text such as a password never stays behind.
    fn restore(&self) {
        let _ = match self {
            Self::Empty => OpenedClipboard::open().and_then(|clipboard| clipboard.clear()),
            Self::PlainText(text) => write_clipboard_text(text),
        };
    }
}

/// Puts `text` on the clipboard for one paste and keeps it out of the Windows
/// clipboard history, cloud sync and clipboard monitors.
#[cfg(windows)]
fn write_fast_paste_text(text: &str) -> Result<()> {
    use windows::core::w;
    use windows::Win32::System::DataExchange::RegisterClipboardFormatW;

    let opt_out_formats = unsafe {
        [
            RegisterClipboardFormatW(w!("ExcludeClipboardContentFromMonitorProcessing")),
            RegisterClipboardFormatW(w!("CanIncludeInClipboardHistory")),
        ]
    };
    if opt_out_formats.contains(&0) {
        anyhow::bail!("RegisterClipboardFormatW failed");
    }

    let clipboard = OpenedClipboard::open()?;
    clipboard.clear()?;
    for format in opt_out_formats {
        clipboard.set_data(format, &0u32.to_ne_bytes())?;
    }
    clipboard.set_text(text)
}

pub fn read_clipboard_text() -> Result<String> {
    #[cfg(windows)]
    {
        OpenedClipboard::open()?.text()
    }
    #[cfg(not(windows))]
    {
        anyhow::bail!("Win32 clipboard only runs on Windows")
    }
}

pub fn write_clipboard_text(text: &str) -> Result<()> {
    #[cfg(windows)]
    {
        let clipboard = OpenedClipboard::open()?;
        clipboard.clear()?;
        clipboard.set_text(text)
    }
    #[cfg(not(windows))]
    {
        let _ = text;
        anyhow::bail!("Win32 clipboard only runs on Windows")
    }
}

impl InputActuator for WinDriveActuator {
    fn execute_drive(
        &mut self,
        cmd: &ParsedCommand,
        mapping: &DisplayMapping,
        desktop: VirtualDesktopBounds,
    ) -> Result<()> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE,
                MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK,
                MOUSEEVENTF_WHEEL,
            };
            use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, SetCursorPos};

            let ghost_return = std::env::var("FREEFALL_GHOST_RETURN").as_deref() == Ok("1");
            let saved_cursor = if ghost_return
                && matches!(
                    cmd,
                    ParsedCommand::Click { .. }
                        | ParsedCommand::Double { .. }
                        | ParsedCommand::Scroll { .. }
                ) {
                let mut pt = POINT::default();
                unsafe { GetCursorPos(&mut pt).ok().map(|_| pt) }
            } else {
                None
            };

            let abs_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
            let map_xy = |sx: i32, sy: i32| -> (i32, i32) {
                let (px, py) = mapping.to_physical_px(sx as f64, sy as f64);
                to_sendinput_abs(px, py, desktop)
            };

            let btn_flags = |button: MouseButton| match button {
                MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
            };

            match cmd {
                ParsedCommand::Move { x, y } => {
                    let (px2, py2) = mapping.to_physical_px(*x as f64, *y as f64);
                    let (ax, ay) = to_sendinput_abs(px2, py2, desktop);
                    let left_held = with_held_ledger(|ledger| {
                        ledger.held_buttons().contains(&MouseButton::Left)
                    });
                    if left_held {
                        let mut cur = POINT::default();
                        let cur_pt = unsafe { GetCursorPos(&mut cur).ok().map(|_| cur) };
                        if let Some(pt) = cur_pt {
                            let (a1, b1) = to_sendinput_abs(pt.x, pt.y, desktop);
                            let steps = drag_step_count_px(
                                (px2 - pt.x) as f64,
                                (py2 - pt.y) as f64,
                            );
                            for step in 1..=steps {
                                let ix = a1 + ((ax - a1) * step) / steps;
                                let iy = b1 + ((ay - b1) * step) / steps;
                                Self::dispatch_inputs(&[Self::mouse_event(ix, iy, 0, abs_flags)])?;
                                std::thread::sleep(std::time::Duration::from_millis(2));
                            }
                        } else {
                            Self::dispatch_inputs(&[Self::mouse_event(ax, ay, 0, abs_flags)])?;
                        }
                    } else {
                        Self::dispatch_inputs(&[Self::mouse_event(ax, ay, 0, abs_flags)])?;
                    }
                }
                ParsedCommand::Click { x, y, button, count } => {
                    let (ax, ay) = map_xy(*x, *y);
                    let (down, up) = btn_flags(*button);
                    let mut seq = vec![Self::mouse_event(ax, ay, 0, abs_flags)];
                    for _ in 0..(*count).max(1) {
                        seq.push(Self::mouse_event(ax, ay, 0, abs_flags | down));
                        seq.push(Self::mouse_event(ax, ay, 0, abs_flags | up));
                    }
                    Self::dispatch_click(&seq, up)?;
                }
                ParsedCommand::Double { x, y } => {
                    let (ax, ay) = map_xy(*x, *y);
                    let (down, up) = btn_flags(MouseButton::Left);
                    let seq = [
                        Self::mouse_event(ax, ay, 0, abs_flags),
                        Self::mouse_event(ax, ay, 0, abs_flags | down),
                        Self::mouse_event(ax, ay, 0, abs_flags | up),
                        Self::mouse_event(ax, ay, 0, abs_flags | down),
                        Self::mouse_event(ax, ay, 0, abs_flags | up),
                    ];
                    Self::dispatch_click(&seq, up)?;
                }
                ParsedCommand::Drag { x1, y1, x2, y2 } => {
                    let physical_points = [
                        mapping.to_physical_px(*x1 as f64, *y1 as f64),
                        mapping.to_physical_px(*x2 as f64, *y2 as f64),
                    ];
                    Self::drag_left_button_along("drag", &physical_points, desktop)?;
                }
                ParsedCommand::Stroke { points } => {
                    let physical_points: Vec<(i32, i32)> = points
                        .iter()
                        .map(|&(x, y)| mapping.to_physical_px(x as f64, y as f64))
                        .collect();
                    Self::drag_left_button_along("stroke", &physical_points, desktop)?;
                }
                ParsedCommand::Scroll { x, y, dx, dy } => {
                    let (ax, ay) = map_xy(*x, *y);
                    let mut seq = vec![Self::mouse_event(ax, ay, 0, abs_flags)];
                    if *dy != 0 {
                        let delta = ((-*dy) * 120) as i32 as u32;
                        seq.push(Self::mouse_event(ax, ay, delta, MOUSEEVENTF_WHEEL));
                    }
                    if *dx != 0 {
                        let delta = ((*dx) * 120) as i32 as u32;
                        seq.push(Self::mouse_event(ax, ay, delta, MOUSEEVENTF_HWHEEL));
                    }
                    Self::dispatch_inputs(&seq)?;
                }
                ParsedCommand::TypeText { text } => {
                    let fast_paste_disabled =
                        std::env::var("FREEFALL_FAST_PASTE").as_deref() == Ok("0");
                    let hkl = Self::foreground_keyboard_layout();
                    let caps_lock_on = Self::is_caps_lock_on();
                    // CapsLock rules out hardware keys. Flushed Unicode events still
                    // type ASCII reliably, so only other characters need a paste.
                    let can_type = |ch: char| {
                        (caps_lock_on && ch.is_ascii())
                            || Self::hardware_vk_events_for_char(ch, hkl, caps_lock_on).is_some()
                    };
                    let pasted = should_use_fast_paste(text, fast_paste_disabled, can_type)
                        && Self::fast_paste(text);
                    if !pasted {
                        let start_generation = crate::hooks::interrupt_generation();
                        let groups = unicode_codepoint_units(text);
                        let chars: Vec<char> = text.chars().collect();
                        let mut prev_was_unicode = false;
                        for (index, (&ch, units)) in chars.iter().zip(groups.iter()).enumerate() {
                            if crate::hooks::interrupt_generation() != start_generation {
                                return Err(anyhow!("type interrupted by user input"));
                            }
                            let used_unicode = if let Some(vk_seq) =
                                Self::hardware_vk_events_for_char(ch, hkl, caps_lock_on)
                            {
                                Self::dispatch_key_chord(&vk_seq)?;
                                false
                            } else {
                                // Flush pending hardware VKs before handing a VK_PACKET to WinUI3 TSF.
                                if index > 0 && !prev_was_unicode {
                                    std::thread::sleep(std::time::Duration::from_millis(
                                        UNICODE_KEY_PACE_MS,
                                    ));
                                }
                                let mut downs = Vec::with_capacity(units.len());
                                let mut ups = Vec::with_capacity(units.len());
                                for &unit in units {
                                    let [down, up] = Self::key_unicode_pair(unit);
                                    downs.push(down);
                                    ups.push(up);
                                }
                                Self::dispatch_inputs(&downs)?;
                                std::thread::sleep(std::time::Duration::from_millis(2));
                                Self::dispatch_inputs(&ups)?;
                                true
                            };
                            prev_was_unicode = used_unicode;
                            if index + 1 < chars.len() {
                                let pace_ms = if used_unicode {
                                    UNICODE_KEY_PACE_MS
                                } else {
                                    VK_KEY_PACE_MS
                                };
                                std::thread::sleep(std::time::Duration::from_millis(pace_ms));
                            }
                        }
                    }
                }
                ParsedCommand::Press { keys } => {
                    if keys.len() == 1 {
                        if let Some(ch) = single_layout_press_char(&keys[0]) {
                            use windows::Win32::UI::Input::KeyboardAndMouse::{
                                MapVirtualKeyExW, VkKeyScanExW, MAPVK_VK_TO_CHAR,
                            };
                            let hkl = Self::foreground_keyboard_layout();
                            let caps_lock_on = Self::is_caps_lock_on();
                            let encoded = unsafe { VkKeyScanExW(ch as u16, hkl) };
                            let is_dead = if encoded != -1 {
                                let vk = (encoded & 0xFF) as u32;
                                (unsafe { MapVirtualKeyExW(vk, MAPVK_VK_TO_CHAR, hkl) }
                                    & 0x8000_0000)
                                    != 0
                            } else {
                                false
                            };
                            if let Some(vks) =
                                plan_layout_press_vks(encoded, is_dead, caps_lock_on)
                            {
                                let mut seq = Vec::with_capacity(vks.len() * 2);
                                for &(vk, ext) in &vks {
                                    seq.push(Self::key_vk_event(vk, ext, false));
                                }
                                for &(vk, ext) in vks.iter().rev() {
                                    seq.push(Self::key_vk_event(vk, ext, true));
                                }
                                Self::dispatch_key_chord(&seq)?;
                            } else {
                                let pair = Self::key_unicode_pair(ch as u16);
                                Self::dispatch_inputs(&pair)?;
                            }
                            if let Some(pt) = saved_cursor {
                                unsafe {
                                    let _ = SetCursorPos(pt.x, pt.y);
                                }
                            }
                            return Ok(());
                        }
                    }
                    let mut vks = Vec::with_capacity(keys.len());
                    for k in keys {
                        let pair = win_vk_for_key(k)
                            .ok_or_else(|| anyhow!("unknown Win32 virtual key {k:?}"))?;
                        vks.push(pair);
                    }
                    let mut seq = Vec::with_capacity(vks.len() * 2);
                    for &(vk, ext) in &vks {
                        seq.push(Self::key_vk_event(vk, ext, false));
                    }
                    for &(vk, ext) in vks.iter().rev() {
                        seq.push(Self::key_vk_event(vk, ext, true));
                    }
                    Self::dispatch_key_chord(&seq)?;
                }
                ParsedCommand::HoldKey { key } => {
                    let (vk, ext) = win_vk_for_key(key)
                        .ok_or_else(|| anyhow!("unknown Win32 virtual key {key:?}"))?;
                    Self::dispatch_inputs(&[Self::key_vk_event(vk, ext, false)])?;
                    with_held_ledger(|ledger| ledger.mark_key_down(vk, ext));
                }
                ParsedCommand::ReleaseKey { key } => {
                    let (vk, ext) = win_vk_for_key(key)
                        .ok_or_else(|| anyhow!("unknown Win32 virtual key {key:?}"))?;
                    Self::dispatch_inputs(&[Self::key_vk_event(vk, ext, true)])?;
                    with_held_ledger(|ledger| ledger.mark_key_up(vk, ext));
                }
                ParsedCommand::HoldMouse { button } => {
                    let (down, _) = btn_flags(*button);
                    Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, down)])?;
                    with_held_ledger(|ledger| ledger.mark_mouse_down(*button));
                }
                ParsedCommand::ReleaseMouse { button } => {
                    let (_, up) = btn_flags(*button);
                    Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, up)])?;
                    with_held_ledger(|ledger| ledger.mark_mouse_up(*button));
                }
                ParsedCommand::Wait { ms } => {
                    std::thread::sleep(std::time::Duration::from_millis(*ms as u64));
                }
                ParsedCommand::WaitChange { .. }
                | ParsedCommand::WaitSettle { .. }
                | ParsedCommand::WaitUi { .. }
                | ParsedCommand::ClickSemantic { .. }
                | ParsedCommand::TypeSemantic { .. }
                | ParsedCommand::Expect { .. }
                | ParsedCommand::Inspect { .. }
                | ParsedCommand::NonInput { .. } => {}
            }

            if let Some(pt) = saved_cursor {
                unsafe {
                    let _ = SetCursorPos(pt.x, pt.y);
                }
            }
            Ok(())
        }

        #[cfg(not(windows))]
        {
            let _ = (cmd, mapping, desktop);
            let _ = to_sendinput_abs;
            let _ = OUR_TAG;
            Err(anyhow!("WinDriveActuator only runs on Windows"))
        }
    }

    fn release_all(&mut self, keys: &[String], buttons: &[MouseButton]) -> Result<()> {
        #[cfg(windows)]
        {
            let mut extra_keys = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some((vk, ext)) = win_vk_for_key(k) {
                    extra_keys.push((vk, ext));
                }
            }
            let (plan_keys, plan_buttons) =
                with_held_ledger(|ledger| ledger.build_release_plan(&extra_keys, buttons));
            let result = Self::dispatch_release_plan(&plan_keys, &plan_buttons);
            with_held_ledger(|ledger| {
                confirm_release_on_success(ledger, &plan_keys, &plan_buttons, &result);
            });
            result
        }
        #[cfg(not(windows))]
        {
            let _ = (keys, buttons);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_core::commands::parse_command_line;
    #[cfg(windows)]
    use std::cell::{Cell, RefCell};

    #[cfg(windows)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum SentInput {
        Key { vk: u16, up: bool },
        Mouse { flags: u32 },
    }

    #[cfg(windows)]
    thread_local! {
        static SENT_INPUTS: RefCell<Vec<SentInput>> = const { RefCell::new(Vec::new()) };
        /// How many events of the next batch SendInput accepts; `None` means all.
        static NEXT_ACCEPTED: Cell<Option<u32>> = const { Cell::new(None) };
    }

    /// Stands in for `SendInput` in unit tests.
    #[cfg(windows)]
    pub(super) fn record_sent_inputs(
        inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT],
    ) -> u32 {
        use windows::Win32::UI::Input::KeyboardAndMouse::{INPUT_KEYBOARD, KEYEVENTF_KEYUP};
        let accepted = NEXT_ACCEPTED.take().unwrap_or(inputs.len() as u32);
        SENT_INPUTS.with_borrow_mut(|sent| {
            for input in &inputs[..accepted as usize] {
                sent.push(unsafe {
                    if input.r#type == INPUT_KEYBOARD {
                        let key = input.Anonymous.ki;
                        SentInput::Key {
                            vk: key.wVk.0,
                            up: key.dwFlags.contains(KEYEVENTF_KEYUP),
                        }
                    } else {
                        SentInput::Mouse {
                            flags: input.Anonymous.mi.dwFlags.0,
                        }
                    }
                });
            }
        });
        accepted
    }

    #[test]
    fn maps_common_keys_and_extended_flags() {
        assert_eq!(win_vk_for_key("return"), Some((0x0D, false)));
        assert_eq!(win_vk_for_key("left"), Some((0x25, true)));
        assert_eq!(win_vk_for_key("control"), Some((0xA2, false)));
        assert_eq!(win_vk_for_key("rightcontrol"), Some((0xA3, true)));
        assert!(win_vk_for_key("nonexistent").is_none());
    }

    #[test]
    fn maps_delete_and_backspace_to_windows_virtual_keys() {
        assert_eq!(win_vk_for_key("delete"), Some((0x2E, true)));
        assert_eq!(win_vk_for_key("forwarddelete"), Some((0x2E, true)));
        assert_eq!(win_vk_for_key("backspace"), Some((0x08, false)));

        for (line, expected_key, expected_vk) in [
            ("press delete", "delete", (0x2E, true)),
            ("press del", "delete", (0x2E, true)),
            ("press forwarddelete", "delete", (0x2E, true)),
            ("press entf", "delete", (0x2E, true)),
            ("press backspace", "backspace", (0x08, false)),
            ("press bksp", "backspace", (0x08, false)),
        ] {
            let ParsedCommand::Press { keys } =
                parse_command_line(line).unwrap_or_else(|err| panic!("{line}: {err}"))
            else {
                panic!("expected press for {line}");
            };
            assert_eq!(keys, vec![expected_key.to_string()], "{line}");
            assert_eq!(win_vk_for_key(&keys[0]), Some(expected_vk), "{line}");
        }
    }

    #[test]
    fn interpolate_stroke_points_is_smooth_and_preserves_endpoints() {
        assert!(interpolate_stroke_points(&[]).is_empty());
        assert_eq!(interpolate_stroke_points(&[(7, 9)]), vec![(7, 9)]);

        let polyline = interpolate_stroke_points(&[(0, 0), (40, 0), (40, 30)]);
        assert_eq!(polyline.first(), Some(&(0, 0)));
        assert_eq!(polyline.last(), Some(&(40, 30)));
        assert_eq!(
            polyline.iter().filter(|&&point| point == (40, 0)).count(),
            1,
            "shared corner must be emitted exactly once"
        );
        assert!(polyline.windows(2).all(|pair| {
            let dx = (pair[1].0 - pair[0].0).abs();
            let dy = (pair[1].1 - pair[0].1).abs();
            dx.max(dy) <= 8
        }));

        let capped = interpolate_stroke_points(&[(0, 0), (1200, 0)]);
        assert_eq!(
            capped.len(),
            49,
            "long segments cap at 48 interpolation steps"
        );
        assert_eq!(capped.first(), Some(&(0, 0)));
        assert_eq!(capped.last(), Some(&(1200, 0)));
    }

    #[test]
    fn stroke_dwells_on_inner_corners_only() {
        let points = [(0, 0), (40, 0), (40, 30), (0, 30)];
        let moves = plan_stroke_moves(&points);

        let path: Vec<(i32, i32)> = moves.iter().map(|stroke_move| stroke_move.point).collect();
        assert_eq!(path, interpolate_stroke_points(&points)[1..]);
        let dwells: Vec<(i32, i32)> = moves
            .iter()
            .filter(|stroke_move| stroke_move.pause_ms == STROKE_VERTEX_DWELL_MS)
            .map(|stroke_move| stroke_move.point)
            .collect();
        assert_eq!(dwells, vec![(40, 0), (40, 30)]);

        // A straight line has no corner and keeps the plain step pacing up to
        // its last point.
        let line = plan_stroke_moves(&[(0, 0), (80, 0)]);
        assert!(line[..line.len() - 1]
            .iter()
            .all(|stroke_move| stroke_move.pause_ms == STROKE_STEP_MS));
    }

    /// Win11 Paint cut off stroke tails and missed selections because it had not
    /// processed a pointer position before the button changed on it.
    #[test]
    fn stroke_and_drag_rest_a_full_frame_around_button_transitions() {
        let outlasts_60hz_frame = |pause_ms: u64| pause_ms * 60 >= 1000;
        for (settle, pause_ms) in [
            ("hover", STROKE_HOVER_SETTLE_MS),
            ("down", STROKE_DOWN_SETTLE_MS),
            ("up", STROKE_UP_SETTLE_MS),
        ] {
            assert!(outlasts_60hz_frame(pause_ms), "{settle}: {pause_ms} ms");
        }

        let drag = vec![(200, 150), (90, 40)];
        let chimney = vec![(300, 80), (300, 40), (320, 40), (320, 87)];
        for points in [drag, chimney] {
            let moves = plan_stroke_moves(&points);
            let last = moves.last().expect("a stroke has moves");
            assert_eq!(Some(&last.point), points.last());
            assert!(outlasts_60hz_frame(last.pause_ms), "{points:?}: {last:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn sendinput_events_always_carry_our_tag() {
        use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_MOVE;

        let mouse = WinDriveActuator::mouse_event(10, 20, 0, MOUSEEVENTF_MOVE);
        let key = WinDriveActuator::key_vk_event(0x1B, false, false);
        let unicode = WinDriveActuator::key_unicode_pair(0x41);
        unsafe {
            assert_eq!(mouse.Anonymous.mi.dwExtraInfo, OUR_TAG);
            assert_eq!(key.Anonymous.ki.dwExtraInfo, OUR_TAG);
            assert_eq!(unicode[0].Anonymous.ki.dwExtraInfo, OUR_TAG);
            assert_eq!(unicode[1].Anonymous.ki.dwExtraInfo, OUR_TAG);
        }
    }

    /// The runner builds one actuator per command. Its drop used to release the
    /// key that `hold` had just pressed, so shift-click arrived as a plain click.
    #[cfg(windows)]
    #[test]
    fn held_input_outlasts_each_command_and_ends_with_the_session() {
        use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_RIGHTUP;

        let mapping = DisplayMapping {
            display_id: 1,
            origin_x: 0.0,
            origin_y: 0.0,
            width_pt: 100.0,
            height_pt: 100.0,
            scale: 1.0,
            shot_w: 100,
            shot_h: 100,
        };
        let desktop = VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 100,
            height: 100,
        };
        let run_command = |line: &str| {
            let mut per_command = WinDriveActuator;
            per_command
                .execute_drive(&parse_command_line(line).unwrap(), &mapping, desktop)
                .unwrap();
        };
        let shift = win_vk_for_key("shift").unwrap();
        let shift_up = SentInput::Key { vk: shift.0, up: true };

        {
            let _session = SessionHeldInputGuard;
            run_command("hold shift");
            run_command("hold mouse right");
            run_command("click 50 50");

            let sent = SENT_INPUTS.take();
            assert_eq!(sent.first(), Some(&SentInput::Key { vk: shift.0, up: false }));
            assert!(!sent.contains(&shift_up), "shift released before the click ended: {sent:?}");
            with_held_ledger(|ledger| {
                assert_eq!(ledger.held_keys(), &[shift]);
                assert_eq!(ledger.held_buttons(), &[MouseButton::Right]);
            });
        }

        let right_up = SentInput::Mouse { flags: MOUSEEVENTF_RIGHTUP.0 };
        assert_eq!(SENT_INPUTS.take(), vec![shift_up, right_up]);
        assert!(with_held_ledger(|ledger| ledger.is_empty()));
    }

    #[cfg(windows)]
    #[test]
    fn partly_sent_shift_chord_does_not_leave_shift_down() {
        let (shift, letter) = (0xA0, 0x41);
        NEXT_ACCEPTED.set(Some(2));

        let result = WinDriveActuator::dispatch_key_chord(&[
            WinDriveActuator::key_vk_event(shift, false, false),
            WinDriveActuator::key_vk_event(letter, false, false),
            WinDriveActuator::key_vk_event(letter, false, true),
            WinDriveActuator::key_vk_event(shift, false, true),
        ]);

        assert!(result.is_err());
        assert_eq!(
            SENT_INPUTS.take(),
            vec![
                SentInput::Key { vk: shift, up: false },
                SentInput::Key { vk: letter, up: false },
                SentInput::Key { vk: letter, up: true },
                SentInput::Key { vk: shift, up: true },
            ]
        );
    }

    /// With CapsLock on, `1700` arrived as `!/==` on German layouts.
    #[test]
    fn caps_lock_keeps_typed_digits_off_hardware_keys() {
        assert!(can_use_hardware_vk_typing(false));
        assert!(!can_use_hardware_vk_typing(true));

        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;
            let hkl = unsafe { GetKeyboardLayout(0) };
            let typed_by_hardware_key = |ch: char, caps_lock_on: bool| {
                WinDriveActuator::hardware_vk_events_for_char(ch, hkl, caps_lock_on).is_some()
            };
            assert!("1700".chars().all(|ch| typed_by_hardware_key(ch, false)));
            assert!(!"1700".chars().any(|ch| typed_by_hardware_key(ch, true)));
        }
    }

    /// Fast-paste restores plain text only, so anything richer must survive.
    #[test]
    fn only_a_plain_text_or_empty_clipboard_may_be_replaced() {
        const CF_BITMAP: u32 = 2;
        const CF_HDROP: u32 = 15;
        const REGISTERED_HTML_FORMAT: u32 = 0xC0F2;
        let plain_text = [CF_UNICODETEXT, CF_LOCALE, CF_TEXT, CF_OEMTEXT];

        assert!(is_plain_text_clipboard(&[]));
        assert!(is_plain_text_clipboard(&plain_text));
        for richer_format in [CF_BITMAP, CF_HDROP, REGISTERED_HTML_FORMAT] {
            let mut formats = plain_text.to_vec();
            formats.push(richer_format);
            assert!(!is_plain_text_clipboard(&formats), "format {richer_format}");
        }
    }

    #[test]
    fn release_plan_releases_held_keys_in_lifo_order() {
        let mut ledger = HeldInputLedger::new();
        let control = win_vk_for_key("control").unwrap();
        let shift = win_vk_for_key("shift").unwrap();

        ledger.mark_key_down(control.0, control.1);
        ledger.mark_key_down(shift.0, shift.1);

        let (keys, buttons) = ledger.build_release_plan(&[], &[]);
        assert_eq!(keys, vec![shift, control]);
        assert!(buttons.is_empty());
    }

    #[test]
    fn ledger_dedupes_held_inputs_and_merges_extras() {
        let mut ledger = HeldInputLedger::new();
        let control = win_vk_for_key("control").unwrap();
        let shift = win_vk_for_key("shift").unwrap();
        let option = win_vk_for_key("option").unwrap();
        let space = win_vk_for_key("space").unwrap();

        ledger.mark_key_down(control.0, control.1);
        ledger.mark_key_down(control.0, control.1);
        ledger.mark_key_down(shift.0, shift.1);
        ledger.mark_mouse_down(MouseButton::Left);
        ledger.mark_mouse_down(MouseButton::Left);
        ledger.mark_mouse_down(MouseButton::Right);

        assert_eq!(ledger.held_keys(), &[control, shift]);
        assert_eq!(ledger.held_buttons(), &[MouseButton::Left, MouseButton::Right]);

        let (keys, buttons) = ledger.build_release_plan(
            &[control, option, option, space],
            &[MouseButton::Left, MouseButton::Middle, MouseButton::Left],
        );
        assert_eq!(keys, vec![shift, control, option, space]);
        assert_eq!(
            buttons,
            vec![MouseButton::Right, MouseButton::Left, MouseButton::Middle]
        );

        ledger.mark_key_up(control.0, control.1);
        ledger.mark_mouse_up(MouseButton::Left);
        assert_eq!(ledger.held_keys(), &[shift]);
        assert_eq!(ledger.held_buttons(), &[MouseButton::Right]);
    }

    #[test]
    fn failed_release_keeps_ledger_until_confirmed() {
        let mut ledger = HeldInputLedger::new();
        let control = win_vk_for_key("control").unwrap();
        ledger.mark_key_down(control.0, control.1);
        ledger.mark_mouse_down(MouseButton::Left);

        let first_plan = ledger.build_release_plan(&[], &[]);
        // A failed SendInput does not call confirm_released, so the ledger
        // still knows what is held and a retry produces the same plan.
        let failed: Result<()> = Err(anyhow!("SendInput failed"));
        confirm_release_on_success(&mut ledger, &first_plan.0, &first_plan.1, &failed);
        assert_eq!(ledger.held_keys(), &[control]);
        assert_eq!(ledger.held_buttons(), &[MouseButton::Left]);
        assert!(!ledger.is_empty());
        assert_eq!(ledger.build_release_plan(&[], &[]), first_plan);

        let succeeded: Result<()> = Ok(());
        confirm_release_on_success(&mut ledger, &first_plan.0, &first_plan.1, &succeeded);
        assert!(ledger.is_empty());
    }

    #[test]
    fn drag_abort_plan_always_releases_left_button() {
        let mut ledger = HeldInputLedger::new();
        let control = win_vk_for_key("control").unwrap();
        ledger.mark_key_down(control.0, control.1);
        ledger.mark_mouse_down(MouseButton::Left);

        let (keys, buttons) = drag_abort_release_plan(&ledger);
        assert_eq!(keys, vec![control]);
        assert_eq!(buttons, vec![MouseButton::Left]);

        ledger.confirm_released(&[], &buttons);
        assert_eq!(ledger.held_buttons(), &[]);
        assert_eq!(ledger.held_keys(), &[control]);

        // Even if the down transition was not recorded, cleanup still emits
        // the left-button-up release.
        let missed_down = HeldInputLedger::new();
        let (_, buttons) = drag_abort_release_plan(&missed_down);
        assert_eq!(buttons, vec![MouseButton::Left]);
    }

    #[test]
    fn drag_step_count_px_scales_with_distance_and_clamps_bounds() {
        assert_eq!(drag_step_count_px(0.0, 0.0), 6);
        assert_eq!(drag_step_count_px(20.0, 10.0), 6);
        assert_eq!(drag_step_count_px(160.0, 0.0), 20);
        assert_eq!(drag_step_count_px(-120.0, -160.0), 25);
        assert_eq!(drag_step_count_px(1200.0, 800.0), 48);
        assert_eq!(drag_step_count_px(f64::NAN, 10.0), 6);
    }

    /// Win11 WinUI3 apps (Notepad, Paint) garbled short strings such as
    /// `"abc 12345"` -> `"abc 55555"` when all Unicode code units were sent in
    /// one `SendInput` batch without hardware-VK or frame-paced fallback.
    #[test]
    fn typing_uses_fast_paste_only_for_long_or_unmapped_text() {
        // Fallback Unicode pacing must outlast a 60 Hz frame (16.7 ms).
        assert!(UNICODE_KEY_PACE_MS * 60 >= 1000);
        let on_german_layout = is_safe_hardware_vk_char;
        let on_us_layout = |ch: char| ch.is_ascii() && is_safe_hardware_vk_char(ch);
        // Characters without a key use atomic clipboard paste unless disabled or containing Tab.
        assert!(should_use_fast_paste("Hallo ÄÖÜß € 12345", false, on_german_layout));
        assert!(!should_use_fast_paste("Hallo ÄÖÜß € 12345", true, on_german_layout));
        assert!(!should_use_fast_paste("Hallo ÄÖÜß\t€ 12345", false, on_german_layout));
        // Short umlauts stay off the clipboard only where the layout has keys for them.
        assert!(!should_use_fast_paste("ÄÖÜß", false, on_german_layout));
        assert!(should_use_fast_paste("ÄÖÜß", false, on_us_layout));
        // Short pure ASCII stays off the clipboard (uses hardware VKs instead).
        assert!(!should_use_fast_paste("abc 12345", false, on_us_layout));
        assert!(!should_use_fast_paste("1700", false, on_us_layout));
        // Long pure ASCII (>= 32 chars) still uses fast-paste.
        assert!(should_use_fast_paste(&"a".repeat(32), false, on_us_layout));

        // Dead keys, control chars, and astral emoji must never go through hardware VK mapping.
        for unsafe_ch in ['^', '`', '~', '\'', '´', '¨', '\t', '\n', '😀', '€'] {
            assert!(
                !is_safe_hardware_vk_char(unsafe_ch),
                "unsafe VK char {unsafe_ch:?}"
            );
        }
        for safe in ['a', 'Z', '0', '5', ' ', '.', '-', 'Ä', 'Ö', 'Ü', 'ß'] {
            assert!(
                is_safe_hardware_vk_char(safe),
                "safe layout VK char {safe:?}"
            );
        }

        let groups = unicode_codepoint_units("Ä€5😀");
        assert_eq!(groups.len(), 4);
        assert_eq!(groups[0], vec!['Ä' as u16]);
        assert_eq!(groups[1], vec!['€' as u16]);
        assert_eq!(groups[2], vec!['5' as u16]);
        assert_eq!(groups[3].len(), 2);
    }

    #[test]
    fn single_layout_press_resolves_qwertz_shift_and_altgr_punctuation() {
        assert_eq!(single_layout_press_char("/"), Some('/'));
        assert_eq!(single_layout_press_char("="), Some('='));
        assert_eq!(single_layout_press_char("return"), None);
        assert_eq!(single_layout_press_char("a"), None);

        // DE-QWERTZ `/` -> VkKeyScanExW returns shift=1, vk='7' (0x37).
        assert_eq!(
            plan_layout_press_vks((1 << 8) | 0x37, false, false),
            Some(vec![(0xA0, false), (0x37, false)])
        );
        // US-QWERTY `/` -> VkKeyScanExW returns shift=0, vk=VK_OEM_2 (0xBF).
        assert_eq!(
            plan_layout_press_vks(0xBF, false, false),
            Some(vec![(0xBF, false)])
        );
        // DE-QWERTZ `[` -> AltGr (Ctrl+Alt, shift=6) + '8' (0x38).
        assert_eq!(
            plan_layout_press_vks((6 << 8) | 0x38, false, false),
            Some(vec![(0xA5, true), (0x38, false)])
        );
        // Dead keys and CapsLock active fall back to None (caller uses KEYEVENTF_UNICODE).
        assert_eq!(plan_layout_press_vks(0xDC, true, false), None);
        assert_eq!(plan_layout_press_vks((1 << 8) | 0x37, false, true), None);
        assert_eq!(plan_layout_press_vks(-1, false, false), None);
    }
}
