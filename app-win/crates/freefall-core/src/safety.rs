use std::collections::BTreeSet;

use crate::commands::{MouseButton, ParsedCommand};

pub const OUR_TAG: usize = 0x05C7_D1FE;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputInterrupt {
    Escape,
    UserInput { kind: String },
}

impl InputInterrupt {
    pub fn scope(&self) -> &'static str {
        match self {
            Self::Escape => "escape",
            Self::UserInput { .. } => "user-input",
        }
    }
}

#[inline]
pub fn is_our_injected_event(extra_info: usize) -> bool {
    extra_info == OUR_TAG
}

/// Synthetic F13-F24 hotkey pulses injected by third-party macro tools (e.g.
/// Stream Deck software uses F15 as an internal virtual hotkey). They arrive
/// without a scan code and are not a human taking over the desktop.
pub fn is_synthetic_hotkey_pulse(vk: u32, scan_code: u32, flags: u32) -> bool {
    const LLKHF_INJECTED: u32 = 0x10;
    (flags & LLKHF_INJECTED) != 0 && scan_code == 0 && (0x7C..=0x87).contains(&vk)
}

const VK_ESCAPE: u32 = 0x1B;

/// Decides whether a low-level keyboard hook event should produce an interrupt.
/// Our own SendInput events (tagged with OUR_TAG) and synthetic macro hotkey
/// pulses must never interrupt active drive input.
pub fn should_emit_keyboard_interrupt(
    vk: u32,
    scan_code: u32,
    flags: u32,
    extra_info: usize,
) -> Option<InputInterrupt> {
    if is_our_injected_event(extra_info) || is_synthetic_hotkey_pulse(vk, scan_code, flags) {
        return None;
    }
    if vk == VK_ESCAPE {
        Some(InputInterrupt::Escape)
    } else {
        Some(InputInterrupt::UserInput {
            kind: "keyboard".into(),
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct HeldTracker {
    keys: BTreeSet<String>,
    buttons: BTreeSet<&'static str>,
}

impl HeldTracker {
    pub fn observe(&mut self, cmd: &ParsedCommand) {
        match cmd {
            ParsedCommand::HoldKey { key } => {
                self.keys.insert(key.clone());
            }
            ParsedCommand::ReleaseKey { key } => {
                self.keys.remove(key);
            }
            ParsedCommand::HoldMouse { button } => {
                self.buttons.insert(button_label(*button));
            }
            ParsedCommand::ReleaseMouse { button } => {
                self.buttons.remove(button_label(*button));
            }
            _ => {}
        }
    }

    pub fn snapshot(&self) -> Vec<String> {
        let mut out: Vec<String> = self.keys.iter().cloned().collect();
        for btn in &self.buttons {
            out.push(format!("mouse:{btn}"));
        }
        out
    }

    pub fn drain_all(&mut self) -> (Vec<String>, Vec<MouseButton>) {
        let keys: Vec<String> = self.keys.iter().cloned().collect();
        let mut btns = Vec::new();
        for &b in &self.buttons {
            match b {
                "left" => btns.push(MouseButton::Left),
                "right" => btns.push(MouseButton::Right),
                "middle" => btns.push(MouseButton::Middle),
                _ => {}
            }
        }
        self.keys.clear();
        self.buttons.clear();
        (keys, btns)
    }
}

fn button_label(button: MouseButton) -> &'static str {
    match button {
        MouseButton::Left => "left",
        MouseButton::Right => "right",
        MouseButton::Middle => "middle",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingConfirm {
    pub confirm_id: String,
    pub cmd_id: String,
    pub summary: String,
    pub countdown_s: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_our_tag_and_tracks_held_inputs() {
        assert!(is_our_injected_event(OUR_TAG));
        assert!(!is_our_injected_event(0));
        assert!(!is_our_injected_event(0x1234));
        assert!(is_synthetic_hotkey_pulse(0x7E, 0, 0x10));
        assert!(is_synthetic_hotkey_pulse(0x7C, 0, 0x10));
        assert!(is_synthetic_hotkey_pulse(0x87, 0, 0x10));
        assert!(!is_synthetic_hotkey_pulse(0x7E, 0, 0));
        assert!(!is_synthetic_hotkey_pulse(0x7B, 0, 0x10));
        assert!(!is_synthetic_hotkey_pulse(0x88, 0, 0x10));
        assert!(!is_synthetic_hotkey_pulse(0x41, 0, 0x10));
        assert!(!is_synthetic_hotkey_pulse(0x7E, 0x20, 0x10));

        let mut held = HeldTracker::default();
        held.observe(&ParsedCommand::HoldKey { key: "shift".into() });
        held.observe(&ParsedCommand::HoldMouse { button: MouseButton::Left });
        assert_eq!(held.snapshot(), vec!["shift".to_string(), "mouse:left".to_string()]);
        let (keys, btns) = held.drain_all();
        assert_eq!(keys, vec!["shift".to_string()]);
        assert_eq!(btns, vec![MouseButton::Left]);
        assert!(held.snapshot().is_empty());
    }

    #[test]
    fn keyboard_interrupt_filter_ignores_our_injected_escape() {
        assert_eq!(
            should_emit_keyboard_interrupt(0x1B, 0x01, 0, 0),
            Some(InputInterrupt::Escape)
        );
        assert_eq!(
            should_emit_keyboard_interrupt(0x1B, 0x01, 0, OUR_TAG),
            None
        );
        assert_eq!(
            should_emit_keyboard_interrupt(0x41, 0x1E, 0, 0),
            Some(InputInterrupt::UserInput {
                kind: "keyboard".into()
            })
        );
        assert_eq!(
            should_emit_keyboard_interrupt(0x41, 0x1E, 0, OUR_TAG),
            None
        );
    }
}
