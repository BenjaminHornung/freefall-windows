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

        let mut held = HeldTracker::default();
        held.observe(&ParsedCommand::HoldKey { key: "shift".into() });
        held.observe(&ParsedCommand::HoldMouse { button: MouseButton::Left });
        assert_eq!(held.snapshot(), vec!["shift".to_string(), "mouse:left".to_string()]);
        let (keys, btns) = held.drain_all();
        assert_eq!(keys, vec!["shift".to_string()]);
        assert_eq!(btns, vec![MouseButton::Left]);
        assert!(held.snapshot().is_empty());
    }
}
