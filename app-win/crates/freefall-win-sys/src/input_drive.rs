use anyhow::{anyhow, Result};
use freefall_core::commands::{MouseButton, ParsedCommand};
use freefall_core::mapping::{to_sendinput_abs, DisplayMapping, VirtualDesktopBounds};
use freefall_core::safety::OUR_TAG;
use freefall_core::traits::InputActuator;

pub fn win_vk_for_key(name: &str) -> Option<(u16, bool)> {
    let ext = matches!(
        name,
        "forwarddelete"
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
        "delete" => 0x08,
        "escape" => 0x1B,
        "forwarddelete" => 0x2E,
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
        use std::mem::size_of;
        use windows::Win32::UI::Input::KeyboardAndMouse::{SendInput, INPUT};
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
        if sent != inputs.len() as u32 {
            return Err(anyhow!("SendInput dispatched {sent}/{} events", inputs.len()));
        }
        Ok(())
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
}

pub fn read_clipboard_text() -> Result<String> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::DataExchange::{
            CloseClipboard, GetClipboardData, OpenClipboard,
        };
        use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
        const CF_UNICODETEXT_U32: u32 = 13;

        unsafe {
            if OpenClipboard(None).is_err() {
                anyhow::bail!("OpenClipboard failed");
            }
            let res = (|| -> Result<String> {
                let handle = GetClipboardData(CF_UNICODETEXT_U32)?;
                let hmem = windows::Win32::Foundation::HGLOBAL(handle.0);
                let ptr = GlobalLock(hmem) as *const u16;
                if ptr.is_null() {
                    return Ok(String::new());
                }
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(ptr, len);
                let text = String::from_utf16_lossy(slice);
                let _ = GlobalUnlock(hmem);
                Ok(text)
            })();
            let _ = CloseClipboard();
            let _ = HANDLE::default();
            res
        }
    }
    #[cfg(not(windows))]
    {
        anyhow::bail!("Win32 clipboard only runs on Windows")
    }
}

pub fn write_clipboard_text(text: &str) -> Result<()> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::DataExchange::{
            CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
        };
        use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
        const CF_UNICODETEXT_U32: u32 = 13;

        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let byte_len = wide.len() * 2;
        unsafe {
            if OpenClipboard(None).is_err() {
                anyhow::bail!("OpenClipboard failed");
            }
            let res = (|| -> Result<()> {
                let _ = EmptyClipboard();
                let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len)?;
                let dst = GlobalLock(hmem) as *mut u16;
                if dst.is_null() {
                    anyhow::bail!("GlobalLock returned null");
                }
                std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                let _ = GlobalUnlock(hmem);
                SetClipboardData(CF_UNICODETEXT_U32, HANDLE(hmem.0))?;
                Ok(())
            })();
            let _ = CloseClipboard();
            res
        }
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
                    let (ax, ay) = map_xy(*x, *y);
                    Self::dispatch_inputs(&[Self::mouse_event(ax, ay, 0, abs_flags)])?;
                }
                ParsedCommand::Click { x, y, button, count } => {
                    let (ax, ay) = map_xy(*x, *y);
                    let (down, up) = btn_flags(*button);
                    let mut seq = vec![Self::mouse_event(ax, ay, 0, abs_flags)];
                    for _ in 0..(*count).max(1) {
                        seq.push(Self::mouse_event(ax, ay, 0, abs_flags | down));
                        seq.push(Self::mouse_event(ax, ay, 0, abs_flags | up));
                    }
                    Self::dispatch_inputs(&seq)?;
                }
                ParsedCommand::Double { x, y } => {
                    let (ax, ay) = map_xy(*x, *y);
                    let (down, up) = btn_flags(MouseButton::Left);
                    Self::dispatch_inputs(&[
                        Self::mouse_event(ax, ay, 0, abs_flags),
                        Self::mouse_event(ax, ay, 0, abs_flags | down),
                        Self::mouse_event(ax, ay, 0, abs_flags | up),
                        Self::mouse_event(ax, ay, 0, abs_flags | down),
                        Self::mouse_event(ax, ay, 0, abs_flags | up),
                    ])?;
                }
                ParsedCommand::Drag { x1, y1, x2, y2 } => {
                    let (a1, b1) = map_xy(*x1, *y1);
                    let (a2, b2) = map_xy(*x2, *y2);
                    // Settle cursor at the start point for one UI frame (~16 ms)
                    // before pressing down so WinUI3 / XAML canvases (e.g. Paint)
                    // process pointer-enter at (x1, y1) instead of latching on
                    // the first interpolated step.
                    Self::dispatch_inputs(&[Self::mouse_event(a1, b1, 0, abs_flags)])?;
                    std::thread::sleep(std::time::Duration::from_millis(16));
                    Self::dispatch_inputs(&[Self::mouse_event(
                        a1,
                        b1,
                        0,
                        abs_flags | MOUSEEVENTF_LEFTDOWN,
                    )])?;
                    std::thread::sleep(std::time::Duration::from_millis(16));
                    for step in 1..=6 {
                        let ix = a1 + ((a2 - a1) * step) / 6;
                        let iy = b1 + ((b2 - b1) * step) / 6;
                        Self::dispatch_inputs(&[Self::mouse_event(ix, iy, 0, abs_flags)])?;
                        std::thread::sleep(std::time::Duration::from_millis(4));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(8));
                    Self::dispatch_inputs(&[Self::mouse_event(
                        a2,
                        b2,
                        0,
                        abs_flags | MOUSEEVENTF_LEFTUP,
                    )])?;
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
                    let use_fast_paste = text.chars().count() >= 32
                        && !text.contains('\t')
                        && std::env::var("FREEFALL_FAST_PASTE").as_deref() != Ok("0");
                    let pasted = if use_fast_paste {
                        let prev = read_clipboard_text().ok();
                        if write_clipboard_text(text).is_ok() {
                            let paste_res = Self::dispatch_inputs(&[
                                Self::key_vk_event(0xA2, false, false), // VK_LCONTROL
                                Self::key_vk_event(0x56, false, false), // 'V'
                                Self::key_vk_event(0x56, false, true),
                                Self::key_vk_event(0xA2, false, true),
                            ]);
                            std::thread::sleep(std::time::Duration::from_millis(15));
                            if let Some(old_clip) = prev {
                                let _ = write_clipboard_text(&old_clip);
                            }
                            paste_res.is_ok()
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !pasted {
                        let mut seq = Vec::with_capacity(text.len() * 2);
                        for unit in text.encode_utf16() {
                            seq.extend_from_slice(&Self::key_unicode_pair(unit));
                        }
                        Self::dispatch_inputs(&seq)?;
                    }
                }
                ParsedCommand::Press { keys } => {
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
                    Self::dispatch_inputs(&seq)?;
                }
                ParsedCommand::HoldKey { key } => {
                    let (vk, ext) = win_vk_for_key(key)
                        .ok_or_else(|| anyhow!("unknown Win32 virtual key {key:?}"))?;
                    Self::dispatch_inputs(&[Self::key_vk_event(vk, ext, false)])?;
                }
                ParsedCommand::ReleaseKey { key } => {
                    let (vk, ext) = win_vk_for_key(key)
                        .ok_or_else(|| anyhow!("unknown Win32 virtual key {key:?}"))?;
                    Self::dispatch_inputs(&[Self::key_vk_event(vk, ext, true)])?;
                }
                ParsedCommand::HoldMouse { button } => {
                    let (down, _) = btn_flags(*button);
                    Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, down)])?;
                }
                ParsedCommand::ReleaseMouse { button } => {
                    let (_, up) = btn_flags(*button);
                    Self::dispatch_inputs(&[Self::mouse_event(0, 0, 0, up)])?;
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
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTUP,
            };
            let mut seq = Vec::new();
            for k in keys {
                if let Some((vk, ext)) = win_vk_for_key(k) {
                    seq.push(Self::key_vk_event(vk, ext, true));
                }
            }
            for &b in buttons {
                let up = match b {
                    MouseButton::Left => MOUSEEVENTF_LEFTUP,
                    MouseButton::Right => MOUSEEVENTF_RIGHTUP,
                    MouseButton::Middle => MOUSEEVENTF_MIDDLEUP,
                };
                seq.push(Self::mouse_event(0, 0, 0, up));
            }
            Self::dispatch_inputs(&seq)?;
        }
        #[cfg(not(windows))]
        {
            let _ = (keys, buttons);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_common_keys_and_extended_flags() {
        assert_eq!(win_vk_for_key("return"), Some((0x0D, false)));
        assert_eq!(win_vk_for_key("left"), Some((0x25, true)));
        assert_eq!(win_vk_for_key("control"), Some((0xA2, false)));
        assert_eq!(win_vk_for_key("rightcontrol"), Some((0xA3, true)));
        assert!(win_vk_for_key("nonexistent").is_none());
    }
}
