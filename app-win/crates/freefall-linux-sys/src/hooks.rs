use std::sync::Arc;

use anyhow::Result;
use freefall_core::activity::ActivityGate;
use freefall_core::safety::InputInterrupt;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

pub struct LinuxHookHandle {
    pub active: bool,
    pub note: String,
}

pub fn start_interrupt_hooks() -> Result<(LinuxHookHandle, UnboundedReceiver<InputInterrupt>)> {
    start_interrupt_hooks_with_activity(None)
}

/// Returns a structured interrupt channel handle. Full global XInput2/evdev
/// event tap support is tracked for Phase L3; headless and Wayland sessions
/// fail soft cleanly without grabbing or blocking user input.
pub fn start_interrupt_hooks_with_activity(
    _activity: Option<Arc<ActivityGate>>,
) -> Result<(LinuxHookHandle, UnboundedReceiver<InputInterrupt>)> {
    let (_tx, rx) = unbounded_channel::<InputInterrupt>();
    let note = if std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("DISPLAY").is_none() {
        "Wayland global input tap not enabled (use Xephyr workspace or UI stop control)".to_string()
    } else if std::env::var_os("DISPLAY").is_none() {
        "headless Linux (no DISPLAY)".to_string()
    } else {
        "X11 global interrupt hook pending Phase L3 (XInput2)".to_string()
    };
    Ok((
        LinuxHookHandle {
            active: false,
            note,
        },
        rx,
    ))
}
