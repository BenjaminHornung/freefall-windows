use std::sync::OnceLock;

use anyhow::Result;
use freefall_core::activity::ActivityGate;
#[cfg(any(windows, test))]
use freefall_core::safety::is_our_injected_event;
#[cfg(windows)]
use freefall_core::safety::should_emit_keyboard_interrupt;
use freefall_core::safety::InputInterrupt;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

static INTERRUPT_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn interrupt_generation() -> u64 {
    INTERRUPT_GENERATION.load(Ordering::SeqCst)
}

static HOOK_SENDER: OnceLock<std::sync::Mutex<Option<UnboundedSender<InputInterrupt>>>> =
    OnceLock::new();
static HOOK_ACTIVITY: OnceLock<std::sync::Mutex<Option<std::sync::Arc<ActivityGate>>>> =
    OnceLock::new();

pub struct WinHookHandle {
    #[cfg(windows)]
    thread_id: u32,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Drop for WinHookHandle {
    fn drop(&mut self) {
        if let Ok(mut guard) = HOOK_SENDER
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
        {
            *guard = None;
        }
        if let Ok(mut guard) = HOOK_ACTIVITY
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
        {
            *guard = None;
        }
        #[cfg(windows)]
        if self.thread_id != 0 {
            unsafe {
                use windows::Win32::Foundation::{LPARAM, WPARAM};
                use windows::Win32::UI::WindowsAndMessaging::{PostThreadMessageW, WM_QUIT};
                let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

pub fn start_interrupt_hooks() -> Result<(WinHookHandle, UnboundedReceiver<InputInterrupt>)> {
    start_interrupt_hooks_with_activity(None)
}

pub fn start_interrupt_hooks_with_activity(
    activity: Option<std::sync::Arc<ActivityGate>>,
) -> Result<(WinHookHandle, UnboundedReceiver<InputInterrupt>)> {
    let (tx, rx) = mpsc::unbounded_channel::<InputInterrupt>();
    {
        let mut guard = HOOK_SENDER
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
            .unwrap();
        *guard = Some(tx);
    }
    {
        let mut guard = HOOK_ACTIVITY
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
            .unwrap();
        *guard = activity;
    }

    #[cfg(windows)]
    {
        let (tid_tx, tid_rx) = std::sync::mpsc::sync_channel::<u32>(1);
        let join = std::thread::Builder::new()
            .name("freefall-ll-hooks".to_string())
            .spawn(move || hook_thread_main(tid_tx))?;
        let thread_id = tid_rx.recv().unwrap_or(0);
        Ok((
            WinHookHandle {
                thread_id,
                join: Some(join),
            },
            rx,
        ))
    }

    #[cfg(not(windows))]
    {
        Ok((WinHookHandle { join: None }, rx))
    }
}

#[cfg(windows)]
fn emit_interrupt(ev: InputInterrupt) {
    if let Some(lock) = HOOK_ACTIVITY.get() {
        if let Ok(guard) = lock.lock() {
            if guard.as_ref().is_some_and(|gate| !gate.is_active()) {
                return;
            }
        }
    }
    INTERRUPT_GENERATION.fetch_add(1, Ordering::SeqCst);
    if let Some(lock) = HOOK_SENDER.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(ev);
            }
        }
    }
}

#[cfg(windows)]
fn hook_thread_main(tid_tx: std::sync::mpsc::SyncSender<u32>) {
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, SetWindowsHookExW, TranslateMessage,
        UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT, MSG, MSLLHOOKSTRUCT, WH_KEYBOARD_LL,
        WH_MOUSE_LL, WM_KEYDOWN, WM_LBUTTONDOWN, WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_SYSKEYDOWN,
    };

    unsafe extern "system" fn kb_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && lparam.0 != 0 {
            let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
            let msg = wparam.0 as u32;
            if msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN {
                if let Some(interrupt) = should_emit_keyboard_interrupt(
                    kb.vkCode,
                    kb.scanCode,
                    kb.flags.0,
                    kb.dwExtraInfo,
                ) {
                    emit_interrupt(interrupt);
                }
            }
        }
        CallNextHookEx(HHOOK::default(), code, wparam, lparam)
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && lparam.0 != 0 {
            let ms = &*(lparam.0 as *const MSLLHOOKSTRUCT);
            if !is_our_injected_event(ms.dwExtraInfo) {
                let msg = wparam.0 as u32;
                if msg == WM_LBUTTONDOWN || msg == WM_RBUTTONDOWN || msg == WM_MOUSEWHEEL {
                    emit_interrupt(InputInterrupt::UserInput {
                        kind: "mouse".into(),
                    });
                }
            }
        }
        CallNextHookEx(HHOOK::default(), code, wparam, lparam)
    }

    let _boost = crate::thread_priority::boost_input_thread();
    unsafe {
        let tid = GetCurrentThreadId();
        let _ = tid_tx.send(tid);
        let kb_hook = SetWindowsHookExW(WH_KEYBOARD_LL, Some(kb_proc), None, 0).ok();
        let mouse_hook = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), None, 0).ok();
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if let Some(h) = kb_hook {
            let _ = UnhookWindowsHookEx(h);
        }
        if let Some(h) = mouse_hook {
            let _ = UnhookWindowsHookEx(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use freefall_core::safety::OUR_TAG;

    #[test]
    fn hook_filter_distinguishes_our_tag_from_human_input() {
        assert!(is_our_injected_event(OUR_TAG));
        assert!(!is_our_injected_event(0));
    }

    #[cfg(windows)]
    #[test]
    fn interrupt_emission_pauses_when_locked_and_resumes_on_unlock() {
        let gate = std::sync::Arc::new(ActivityGate::new());
        gate.set_session_connected(true);
        gate.set_locked(true);
        let (tx, mut rx) = mpsc::unbounded_channel();
        *HOOK_SENDER.get_or_init(|| std::sync::Mutex::new(None)).lock().unwrap() = Some(tx);
        *HOOK_ACTIVITY
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
            .unwrap() = Some(std::sync::Arc::clone(&gate));

        emit_interrupt(InputInterrupt::Escape);
        assert!(rx.try_recv().is_err(), "locked session must not emit input interrupts");

        gate.set_locked(false);
        emit_interrupt(InputInterrupt::Escape);
        assert!(matches!(rx.try_recv(), Ok(InputInterrupt::Escape)));

        *HOOK_SENDER.get_or_init(|| std::sync::Mutex::new(None)).lock().unwrap() = None;
        *HOOK_ACTIVITY
            .get_or_init(|| std::sync::Mutex::new(None))
            .lock()
            .unwrap() = None;
    }
}
