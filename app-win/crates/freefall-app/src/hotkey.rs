//! Native low-level push-to-talk hotkey support.
//!
//! PttHotkeyState is a pure, cross-platform key-state machine that tracks
//! modifier combos and suppresses operating-system key repeat. On Windows,
//! PttHotkeyHook runs a WH_KEYBOARD_LL hook on a dedicated message-pump
//! thread and forwards HotkeyEvent values over a standard mpsc channel.

use std::collections::HashSet;

use anyhow::Result;

/// Default time window for double-tap gestures (live voice and cancel).
pub const DEFAULT_DOUBLE_TAP_MS: u64 = 400;

/// Platform-neutral key identifiers understood by the PTT state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PttKey {
    Ctrl,
    LeftCtrl,
    RightCtrl,
    Shift,
    LeftShift,
    RightShift,
    Alt,
    LeftAlt,
    RightAlt,
    Space,
    Esc,
    F9,
    /// Any other platform virtual-key code (for configurable single keys).
    Other(u32),
}

/// Configuration for the push-to-talk and live-voice global hotkeys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HotkeyConfig {
    /// Keys that must all be held together for hold-to-talk push-to-talk.
    pub ptt_combo: Vec<PttKey>,
    /// Optional dedicated combo that toggles live voice on its initial press.
    pub live_combo: Vec<PttKey>,
    /// Optional key whose double-tap toggles live voice.
    pub live_double_tap: Option<PttKey>,
    /// Maximum interval between the two taps of a double-tap.
    pub double_tap_ms: u64,
    /// Maximum interval between two Escape presses for Cancel.
    pub double_esc_ms: u64,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            ptt_combo: vec![PttKey::Ctrl, PttKey::Shift, PttKey::Space],
            live_combo: Vec::new(),
            live_double_tap: Some(PttKey::RightCtrl),
            double_tap_ms: DEFAULT_DOUBLE_TAP_MS,
            double_esc_ms: DEFAULT_DOUBLE_TAP_MS,
        }
    }
}

impl HotkeyConfig {
    /// Hold-to-talk on a single key such as RightCtrl or F9.
    pub fn single_key(key: PttKey) -> Self {
        Self {
            ptt_combo: vec![key],
            live_combo: Vec::new(),
            live_double_tap: None,
            ..Self::default()
        }
    }
}

/// Events emitted by the PTT hotkey state machine and hook thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    PttDown,
    PttUp,
    ToggleLiveVoice,
    Cancel,
}

/// Result of feeding one key transition into PttHotkeyState.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HotkeyOutcome {
    pub events: Vec<HotkeyEvent>,
    /// Whether the Windows hook should swallow this key event.
    pub suppress: bool,
}

/// Pure cross-platform PTT state machine.
#[derive(Debug, Clone)]
pub struct PttHotkeyState {
    config: HotkeyConfig,
    pressed: HashSet<PttKey>,
    suppressed_keys: HashSet<PttKey>,
    ptt_combo_held: bool,
    ptt_active: bool,
    live_combo_held: bool,
    last_live_tap_ms: Option<u64>,
    last_escape_ms: Option<u64>,
}

impl PttHotkeyState {
    pub fn new(config: HotkeyConfig) -> Self {
        Self {
            config,
            pressed: HashSet::new(),
            suppressed_keys: HashSet::new(),
            ptt_combo_held: false,
            ptt_active: false,
            live_combo_held: false,
            last_live_tap_ms: None,
            last_escape_ms: None,
        }
    }

    pub fn config(&self) -> &HotkeyConfig {
        &self.config
    }

    pub fn is_ptt_active(&self) -> bool {
        self.ptt_active
    }

    /// Feed a key transition. down is true for key-down and false for key-up.
    pub fn on_key_event(&mut self, key: PttKey, down: bool, now_ms: u64) -> HotkeyOutcome {
        if down {
            self.on_key_down(key, now_ms)
        } else {
            self.on_key_up(key)
        }
    }

    pub fn on_key_down(&mut self, key: PttKey, now_ms: u64) -> HotkeyOutcome {
        // OS key repeat: the key is already down. Never emit another PttDown,
        // but keep swallowing repeats of a key we already suppressed.
        if !self.pressed.insert(key) {
            return HotkeyOutcome {
                events: Vec::new(),
                suppress: self.suppressed_keys.contains(&key),
            };
        }

        let mut out = HotkeyOutcome::default();

        let ptt_now = self.combo_held(&self.config.ptt_combo);
        if ptt_now && !self.ptt_combo_held && !self.ptt_active {
            self.ptt_active = true;
            out.suppress = true;
            self.suppressed_keys.insert(key);
            out.events.push(HotkeyEvent::PttDown);
        }
        self.ptt_combo_held = ptt_now;

        let live_now = self.combo_held(&self.config.live_combo);
        if live_now && !self.live_combo_held && !self.ptt_active {
            out.suppress = true;
            self.suppressed_keys.insert(key);
            out.events.push(HotkeyEvent::ToggleLiveVoice);
        }
        self.live_combo_held = live_now;

        if out.events.is_empty() {
            self.check_double_taps(key, now_ms, &mut out);
        }

        out
    }

    pub fn on_key_up(&mut self, key: PttKey) -> HotkeyOutcome {
        if !self.pressed.remove(&key) {
            return HotkeyOutcome::default();
        }

        let mut out = HotkeyOutcome {
            events: Vec::new(),
            suppress: self.suppressed_keys.remove(&key),
        };

        let ptt_now = self.combo_held(&self.config.ptt_combo);
        if self.ptt_combo_held && !ptt_now && self.ptt_active {
            self.ptt_active = false;
            out.events.push(HotkeyEvent::PttUp);
        }
        self.ptt_combo_held = ptt_now;
        self.live_combo_held = self.combo_held(&self.config.live_combo);
        out
    }

    fn combo_held(&self, combo: &[PttKey]) -> bool {
        !combo.is_empty()
            && combo.iter().all(|&required| {
                self.pressed
                    .iter()
                    .any(|&held| key_satisfies(required, held))
            })
    }

    fn check_double_taps(&mut self, key: PttKey, now_ms: u64, out: &mut HotkeyOutcome) {
        if key == PttKey::Esc {
            match self.last_escape_ms {
                Some(last) if now_ms.saturating_sub(last) <= self.config.double_esc_ms => {
                    self.last_escape_ms = None;
                    if self.ptt_active {
                        self.ptt_active = false;
                        out.events.push(HotkeyEvent::PttUp);
                    }
                    out.events.push(HotkeyEvent::Cancel);
                }
                _ => self.last_escape_ms = Some(now_ms),
            }
        }

        if let Some(tap_key) = self.config.live_double_tap {
            if key == tap_key {
                match self.last_live_tap_ms {
                    Some(last) if now_ms.saturating_sub(last) <= self.config.double_tap_ms => {
                        self.last_live_tap_ms = None;
                        out.events.push(HotkeyEvent::ToggleLiveVoice);
                    }
                    _ => self.last_live_tap_ms = Some(now_ms),
                }
            }
        }
    }
}

fn key_satisfies(required: PttKey, held: PttKey) -> bool {
    if required == held {
        return true;
    }
    match required {
        PttKey::Ctrl => matches!(held, PttKey::LeftCtrl | PttKey::RightCtrl),
        PttKey::Shift => matches!(held, PttKey::LeftShift | PttKey::RightShift),
        PttKey::Alt => matches!(held, PttKey::LeftAlt | PttKey::RightAlt),
        _ => false,
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::sync::Arc;
    use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
    use std::sync::{Mutex, OnceLock};
    use std::thread::JoinHandle;
    use std::time::Instant;

    use freefall_core::safety::is_our_injected_event;
    use freefall_core::activity::ActivityGate;
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        VK_CONTROL, VK_ESCAPE, VK_F9, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_MENU, VK_RCONTROL,
        VK_RMENU, VK_RSHIFT, VK_SHIFT, VK_SPACE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW,
        SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT, MSG,
        PM_NOREMOVE, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    struct HookRuntime {
        state: PttHotkeyState,
        tx: Sender<HotkeyEvent>,
        started: Instant,
        activity: Option<Arc<ActivityGate>>,
    }

    static HOTKEY_RUNTIME: OnceLock<Mutex<Option<HookRuntime>>> = OnceLock::new();

    fn runtime_slot() -> &'static Mutex<Option<HookRuntime>> {
        HOTKEY_RUNTIME.get_or_init(|| Mutex::new(None))
    }

    fn clear_runtime() {
        if let Ok(mut slot) = runtime_slot().lock() {
            *slot = None;
        }
    }

    fn map_virtual_key(vk: u32) -> PttKey {
        if vk == VK_LCONTROL.0 as u32 {
            PttKey::LeftCtrl
        } else if vk == VK_RCONTROL.0 as u32 {
            PttKey::RightCtrl
        } else if vk == VK_CONTROL.0 as u32 {
            PttKey::Ctrl
        } else if vk == VK_LSHIFT.0 as u32 {
            PttKey::LeftShift
        } else if vk == VK_RSHIFT.0 as u32 {
            PttKey::RightShift
        } else if vk == VK_SHIFT.0 as u32 {
            PttKey::Shift
        } else if vk == VK_LMENU.0 as u32 {
            PttKey::LeftAlt
        } else if vk == VK_RMENU.0 as u32 {
            PttKey::RightAlt
        } else if vk == VK_MENU.0 as u32 {
            PttKey::Alt
        } else if vk == VK_SPACE.0 as u32 {
            PttKey::Space
        } else if vk == VK_ESCAPE.0 as u32 {
            PttKey::Esc
        } else if vk == VK_F9.0 as u32 {
            PttKey::F9
        } else {
            PttKey::Other(vk)
        }
    }

    unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code < 0 || lparam.0 == 0 {
            return CallNextHookEx(HHOOK::default(), code, wparam, lparam);
        }
        let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        if is_our_injected_event(kb.dwExtraInfo) {
            return CallNextHookEx(HHOOK::default(), code, wparam, lparam);
        }
        let down = match wparam.0 as u32 {
            WM_KEYDOWN | WM_SYSKEYDOWN => true,
            WM_KEYUP | WM_SYSKEYUP => false,
            _ => return CallNextHookEx(HHOOK::default(), code, wparam, lparam),
        };
        let key = map_virtual_key(kb.vkCode);
        let suppress = match runtime_slot().lock() {
            Ok(mut guard) => match guard.as_mut() {
                Some(runtime) => {
                    if runtime.activity.as_ref().is_some_and(|gate| !gate.is_active()) {
                        return CallNextHookEx(HHOOK::default(), code, wparam, lparam);
                    }
                    let now_ms = runtime.started.elapsed().as_millis() as u64;
                    let outcome = runtime.state.on_key_event(key, down, now_ms);
                    for event in outcome.events {
                        let _ = runtime.tx.send(event);
                    }
                    outcome.suppress
                }
                None => false,
            },
            Err(_) => false,
        };
        if suppress {
            LRESULT(1)
        } else {
            CallNextHookEx(HHOOK::default(), code, wparam, lparam)
        }
    }

    fn hook_thread_main(init_tx: SyncSender<Result<u32, String>>) {
        let _boost = crate::platform::thread_priority::boost_input_thread();
        unsafe {
            let thread_id = GetCurrentThreadId();
            let mut msg = MSG::default();
            // Force creation of the thread message queue before advertising
            // the id so stop()'s PostThreadMessageW(WM_QUIT) cannot race it.
            let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
            let hook = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), None, 0) {
                Ok(hook) => hook,
                Err(err) => {
                    let _ =
                        init_tx.send(Err(format!("failed to install WH_KEYBOARD_LL hook: {err}")));
                    return;
                }
            };
            let _ = init_tx.send(Ok(thread_id));
            loop {
                let result = GetMessageW(&mut msg, None, 0, 0);
                if result.0 <= 0 {
                    break;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let _ = UnhookWindowsHookEx(hook);
        }
    }

    /// Handle to a running Windows low-level keyboard hook thread.
    pub struct PttHotkeyHook {
        thread_id: u32,
        join: Option<JoinHandle<()>>,
    }

    impl PttHotkeyHook {
        /// Start the low-level hook and return the handle plus the event channel.
        pub fn start(config: HotkeyConfig) -> Result<(Self, Receiver<HotkeyEvent>)> {
            Self::start_with_activity(config, None)
        }

        pub fn start_with_activity(
            config: HotkeyConfig,
            activity: Option<Arc<ActivityGate>>,
        ) -> Result<(Self, Receiver<HotkeyEvent>)> {
            let (tx, rx) = mpsc::channel::<HotkeyEvent>();
            {
                let mut slot = runtime_slot()
                    .lock()
                    .map_err(|_| anyhow::anyhow!("PTT hotkey runtime lock poisoned"))?;
                if slot.is_some() {
                    return Err(anyhow::anyhow!("PTT hotkey hook is already running"));
                }
                *slot = Some(HookRuntime {
                    state: PttHotkeyState::new(config),
                    tx,
                    started: Instant::now(),
                    activity,
                });
            }

            let (init_tx, init_rx) = mpsc::sync_channel::<Result<u32, String>>(1);
            let join = match std::thread::Builder::new()
                .name("freefall-ptt-hotkey".to_string())
                .spawn(move || hook_thread_main(init_tx))
            {
                Ok(join) => join,
                Err(err) => {
                    clear_runtime();
                    return Err(anyhow::anyhow!("failed to spawn PTT hotkey thread: {err}"));
                }
            };

            match init_rx.recv() {
                Ok(Ok(thread_id)) => Ok((
                    Self {
                        thread_id,
                        join: Some(join),
                    },
                    rx,
                )),
                Ok(Err(message)) => {
                    clear_runtime();
                    let _ = join.join();
                    Err(anyhow::anyhow!("{message}"))
                }
                Err(_) => {
                    clear_runtime();
                    let _ = join.join();
                    Err(anyhow::anyhow!(
                        "PTT hotkey thread exited before installing hook"
                    ))
                }
            }
        }

        pub fn stop(&mut self) {
            clear_runtime();
            if self.thread_id != 0 {
                unsafe {
                    let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
                }
                self.thread_id = 0;
            }
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }

    impl Drop for PttHotkeyHook {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(windows)]
pub use platform::PttHotkeyHook;

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::Arc;
    use std::thread::JoinHandle;
    use std::time::Instant;

    pub(crate) fn keysym_to_ptt_key(sym: u32) -> PttKey {
        match sym {
            0xffe3 => PttKey::LeftCtrl,
            0xffe4 => PttKey::RightCtrl,
            0xffe1 => PttKey::LeftShift,
            0xffe2 => PttKey::RightShift,
            0xffe9 => PttKey::LeftAlt,
            0xffea => PttKey::RightAlt,
            0x0020 => PttKey::Space,
            0xff1b => PttKey::Esc,
            0xffc6 => PttKey::F9,
            other => PttKey::Other(other),
        }
    }

    /// Native Linux global PTT hotkey hook backed by XInput2 raw key press/release events.
    pub struct PttHotkeyHook {
        stop: Arc<AtomicBool>,
        raw_handle: Option<crate::platform::hooks::LinuxRawKeyHandle>,
        join: Option<JoinHandle<()>>,
    }

    impl PttHotkeyHook {
        pub fn start(config: HotkeyConfig) -> Result<(Self, Receiver<HotkeyEvent>)> {
            Self::start_with_activity(config, None)
        }

        pub fn start_with_activity(
            config: HotkeyConfig,
            activity: Option<Arc<freefall_core::activity::ActivityGate>>,
        ) -> Result<(Self, Receiver<HotkeyEvent>)> {
            let (raw_handle, raw_rx) = crate::platform::hooks::start_raw_keyboard_stream(activity)?;
            let (tx, rx) = mpsc::channel::<HotkeyEvent>();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);

            let join = std::thread::Builder::new()
                .name("freefall-linux-ptt".into())
                .spawn(move || {
                    let mut state = PttHotkeyState::new(config);
                    let start = Instant::now();
                    while !stop_bg.load(Ordering::Acquire) {
                        match raw_rx.recv_timeout(std::time::Duration::from_millis(50)) {
                            Ok((sym, down)) => {
                                let now_ms = start.elapsed().as_millis() as u64;
                                let key = keysym_to_ptt_key(sym);
                                let outcome = state.on_key_event(key, down, now_ms);
                                for ev in outcome.events {
                                    if tx.send(ev).is_err() {
                                        return;
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
                })?;

            Ok((
                Self {
                    stop,
                    raw_handle: Some(raw_handle),
                    join: Some(join),
                },
                rx,
            ))
        }

        pub fn stop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = self.raw_handle.take();
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    impl Drop for PttHotkeyHook {
        fn drop(&mut self) {
            self.stop();
        }
    }

    #[cfg(test)]
    mod linux_tests {
        use super::*;

        #[test]
        fn maps_x11_keysyms_to_ptt_keys() {
            assert_eq!(keysym_to_ptt_key(0xffe3), PttKey::LeftCtrl);
            assert_eq!(keysym_to_ptt_key(0xffe4), PttKey::RightCtrl);
            assert_eq!(keysym_to_ptt_key(0xffe1), PttKey::LeftShift);
            assert_eq!(keysym_to_ptt_key(0x0020), PttKey::Space);
            assert_eq!(keysym_to_ptt_key(0xff1b), PttKey::Esc);
            assert_eq!(keysym_to_ptt_key(0xffc6), PttKey::F9);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::*;
    use std::sync::mpsc::Receiver;

    /// Non-Windows/non-Linux stub.
    pub struct PttHotkeyHook;

    impl PttHotkeyHook {
        pub fn start(_config: HotkeyConfig) -> Result<(Self, Receiver<HotkeyEvent>)> {
            Err(anyhow::anyhow!(
                "PTT hotkey hook is not implemented on this platform"
            ))
        }

        pub fn start_with_activity(
            _config: HotkeyConfig,
            _activity: Option<std::sync::Arc<freefall_core::activity::ActivityGate>>,
        ) -> Result<(Self, Receiver<HotkeyEvent>)> {
            Err(anyhow::anyhow!(
                "PTT hotkey hook is not implemented on this platform"
            ))
        }

        pub fn stop(&mut self) {}
    }
}

#[cfg(not(windows))]
pub use platform::PttHotkeyHook;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptt_combo_emits_once_despite_key_repeat_and_on_release() {
        let mut state = PttHotkeyState::new(HotkeyConfig::default());
        assert!(state.on_key_down(PttKey::LeftCtrl, 0).events.is_empty());
        assert!(state.on_key_down(PttKey::LeftShift, 10).events.is_empty());

        let down = state.on_key_down(PttKey::Space, 20);
        assert_eq!(down.events, vec![HotkeyEvent::PttDown]);
        assert!(down.suppress);
        assert!(state.is_ptt_active());

        let repeat = state.on_key_down(PttKey::Space, 40);
        assert!(repeat.events.is_empty());
        assert!(repeat.suppress);
        assert!(state.is_ptt_active());

        let up = state.on_key_up(PttKey::Space);
        assert_eq!(up.events, vec![HotkeyEvent::PttUp]);
        assert!(up.suppress);
        assert!(!state.is_ptt_active());
    }

    #[test]
    fn partial_modifier_release_ends_ptt_immediately() {
        let mut state = PttHotkeyState::new(HotkeyConfig::default());
        state.on_key_down(PttKey::Ctrl, 0);
        state.on_key_down(PttKey::Shift, 5);
        assert_eq!(
            state.on_key_down(PttKey::Space, 10).events,
            vec![HotkeyEvent::PttDown]
        );
        assert!(state.is_ptt_active());

        let ctrl_up = state.on_key_up(PttKey::Ctrl);
        assert_eq!(ctrl_up.events, vec![HotkeyEvent::PttUp]);
        assert!(!ctrl_up.suppress);
        assert!(!state.is_ptt_active());

        assert!(state.on_key_up(PttKey::Space).events.is_empty());
        assert!(state.on_key_up(PttKey::Shift).events.is_empty());
    }

    #[test]
    fn single_key_ptt_supports_right_ctrl_and_f9() {
        for key in [PttKey::RightCtrl, PttKey::F9] {
            let mut state = PttHotkeyState::new(HotkeyConfig::single_key(key));
            let down = state.on_key_down(key, 100);
            assert_eq!(down.events, vec![HotkeyEvent::PttDown]);
            assert!(down.suppress);

            let repeat = state.on_key_down(key, 130);
            assert!(repeat.events.is_empty());
            assert!(repeat.suppress);

            let up = state.on_key_up(key);
            assert_eq!(up.events, vec![HotkeyEvent::PttUp]);
            assert!(up.suppress);
        }
    }

    #[test]
    fn double_tap_toggles_live_voice_without_repeat_trigger() {
        let mut state = PttHotkeyState::new(HotkeyConfig::default());
        assert!(state.on_key_down(PttKey::RightCtrl, 100).events.is_empty());
        assert!(state.on_key_up(PttKey::RightCtrl).events.is_empty());

        // Outside the double-tap window: starts a new first tap.
        assert!(state.on_key_down(PttKey::RightCtrl, 700).events.is_empty());
        assert!(state.on_key_up(PttKey::RightCtrl).events.is_empty());

        let toggle = state.on_key_down(PttKey::RightCtrl, 900);
        assert_eq!(toggle.events, vec![HotkeyEvent::ToggleLiveVoice]);
        assert!(!toggle.suppress);

        // Holding the key emits OS repeats; they must not toggle again.
        assert!(state.on_key_down(PttKey::RightCtrl, 920).events.is_empty());
        assert!(state.on_key_up(PttKey::RightCtrl).events.is_empty());
    }

    #[test]
    fn dedicated_live_combo_toggles_once_and_suppresses_repeat() {
        let config = HotkeyConfig {
            live_combo: vec![PttKey::Ctrl, PttKey::Alt, PttKey::Other(0x4C)],
            live_double_tap: None,
            ..HotkeyConfig::default()
        };
        let mut state = PttHotkeyState::new(config);
        assert!(state.on_key_down(PttKey::Ctrl, 0).events.is_empty());
        assert!(state.on_key_down(PttKey::Alt, 5).events.is_empty());

        let toggle = state.on_key_down(PttKey::Other(0x4C), 10);
        assert_eq!(toggle.events, vec![HotkeyEvent::ToggleLiveVoice]);
        assert!(toggle.suppress);

        let repeat = state.on_key_down(PttKey::Other(0x4C), 20);
        assert!(repeat.events.is_empty());
        assert!(repeat.suppress);

        state.on_key_up(PttKey::Other(0x4C));
        state.on_key_up(PttKey::Alt);
        state.on_key_up(PttKey::Ctrl);

        state.on_key_down(PttKey::Ctrl, 100);
        state.on_key_down(PttKey::Alt, 105);
        assert_eq!(
            state.on_key_down(PttKey::Other(0x4C), 110).events,
            vec![HotkeyEvent::ToggleLiveVoice]
        );
    }

    #[test]
    fn double_escape_emits_cancel_and_ends_active_ptt() {
        let mut state = PttHotkeyState::new(HotkeyConfig::default());
        state.on_key_down(PttKey::Ctrl, 0);
        state.on_key_down(PttKey::Shift, 5);
        state.on_key_down(PttKey::Space, 10);
        assert!(state.is_ptt_active());

        assert!(state.on_key_down(PttKey::Esc, 100).events.is_empty());
        assert!(state.on_key_up(PttKey::Esc).events.is_empty());

        let cancel = state.on_key_down(PttKey::Esc, 250);
        assert_eq!(cancel.events, vec![HotkeyEvent::PttUp, HotkeyEvent::Cancel]);
        assert!(!state.is_ptt_active());
        assert!(state.on_key_up(PttKey::Esc).events.is_empty());

        // Releasing the still-held combo does not emit a duplicate PttUp.
        assert!(state.on_key_up(PttKey::Space).events.is_empty());
        assert!(state.on_key_up(PttKey::Shift).events.is_empty());
        assert!(state.on_key_up(PttKey::Ctrl).events.is_empty());
    }

    #[test]
    fn slow_escape_double_tap_does_not_cancel() {
        let mut state = PttHotkeyState::new(HotkeyConfig::default());
        assert!(state.on_key_down(PttKey::Esc, 0).events.is_empty());
        state.on_key_up(PttKey::Esc);
        assert!(state
            .on_key_down(PttKey::Esc, HotkeyConfig::default().double_esc_ms + 1)
            .events
            .is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn windows_hook_starts_and_stops_cleanly() {
        let (mut hook, _rx) =
            PttHotkeyHook::start(HotkeyConfig::default()).expect("hook should install");
        hook.stop();
    }
}
