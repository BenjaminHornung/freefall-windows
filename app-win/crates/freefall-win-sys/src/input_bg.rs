use std::sync::mpsc::{self, SyncSender};

use anyhow::{anyhow, Result};
#[cfg(windows)]
use freefall_core::commands::MouseButton;
use freefall_core::commands::ParsedCommand;
use freefall_core::mapping::DisplayMapping;
#[cfg(windows)]
use freefall_core::protocol::AxElement;
use freefall_core::traits::{AxProvider, AxSnapshot, BackgroundActuator};

#[cfg(windows)]
use crate::input_drive::win_vk_for_key;
#[cfg(windows)]
use crate::window_find::{list_visible_windows, match_target_window};

#[allow(dead_code)]
enum ComJob {
    Query {
        target_app: Option<String>,
        reply: SyncSender<Result<AxSnapshot>>,
    },
    Act {
        cmd: ParsedCommand,
        target_app: String,
        mapping: DisplayMapping,
        reply: SyncSender<Result<()>>,
    },
}

pub struct WinBackgroundActuator {
    tx: SyncSender<ComJob>,
}

impl Default for WinBackgroundActuator {
    fn default() -> Self {
        Self::new()
    }
}

impl WinBackgroundActuator {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel::<ComJob>(16);
        std::thread::Builder::new()
            .name("freefall-uia-com".to_string())
            .spawn(move || com_worker_loop(rx))
            .expect("spawn COM worker");
        Self { tx }
    }
}

impl AxProvider for WinBackgroundActuator {
    fn query(&self, target_app: Option<&str>) -> Result<AxSnapshot> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(ComJob::Query {
                target_app: target_app.map(ToString::to_string),
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("UIA COM worker stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("UIA COM worker dropped reply"))?
    }
}

impl BackgroundActuator for WinBackgroundActuator {
    fn execute_background(
        &mut self,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
    ) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(ComJob::Act {
                cmd: cmd.clone(),
                target_app: target_app.to_string(),
                mapping: *mapping,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("UIA COM worker stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("UIA COM worker dropped reply"))?
    }
}

fn com_worker_loop(rx: mpsc::Receiver<ComJob>) {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Com::{
            CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
        };
        use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation};

        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let uia: Result<IUIAutomation, _> = CoCreateInstance(&CUIAutomation, None, CLSCTX_ALL);
        while let Ok(job) = rx.recv() {
            match job {
                ComJob::Query { target_app, reply } => {
                    let res = match uia.as_ref() {
                        Ok(auto) => run_uia_query(auto, target_app.as_deref()),
                        Err(e) => Err(anyhow!("CUIAutomation unavailable: {e}")),
                    };
                    let _ = reply.send(res);
                }
                ComJob::Act {
                    cmd,
                    target_app,
                    mapping,
                    reply,
                } => {
                    let res = run_background_action(uia.as_ref().ok(), &cmd, &target_app, &mapping);
                    let _ = reply.send(res);
                }
            }
        }
        CoUninitialize();
    }

    #[cfg(not(windows))]
    {
        while let Ok(job) = rx.recv() {
            match job {
                ComJob::Query { reply, .. } => {
                    let _ = reply.send(Ok(AxSnapshot {
                        windows: Vec::new(),
                        frame: None,
                        elements: Vec::new(),
                    }));
                }
                ComJob::Act { reply, .. } => {
                    let _ = reply.send(Err(anyhow!("Windows UIA only runs on Windows")));
                }
            }
        }
    }
}

#[cfg(windows)]
fn resolve_hwnd(target_app: Option<&str>) -> Option<(windows::Win32::Foundation::HWND, [i32; 4])> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowRect};

    if let Some(target) = target_app {
        if let Ok(wins) = list_visible_windows() {
            if let Some(w) = match_target_window(&wins, target) {
                return Some((HWND(w.id as usize as *mut core::ffi::c_void), w.rect));
            }
        }
        return None;
    }
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return None;
        }
        let mut rc = RECT::default();
        let _ = GetWindowRect(fg, &mut rc);
        Some((fg, [rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top]))
    }
}

#[cfg(windows)]
unsafe fn run_uia_query(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target_app: Option<&str>,
) -> Result<AxSnapshot> {
    use windows::Win32::UI::Accessibility::TreeScope_Descendants;

    let Some((hwnd, rect)) = resolve_hwnd(target_app) else {
        return Ok(AxSnapshot {
            windows: Vec::new(),
            frame: None,
            elements: Vec::new(),
        });
    };
    let root = uia.ElementFromHandle(hwnd)?;
    let cond = uia.CreateTrueCondition()?;
    let array = root.FindAll(TreeScope_Descendants, &cond)?;
    let total = array.Length().unwrap_or(0).min(64);
    let mut elements = Vec::with_capacity(total as usize);

    for idx in 0..total {
        let Ok(el) = array.GetElement(idx) else {
            continue;
        };
        let rect_r = el.CurrentBoundingRectangle().unwrap_or_default();
        let w = (rect_r.right - rect_r.left).max(0);
        let h = (rect_r.bottom - rect_r.top).max(0);
        if w == 0 || h == 0 {
            continue;
        }
        let name = el.CurrentName().map(|b| b.to_string()).unwrap_or_default();
        let ctype = el.CurrentControlType().map(|c| format!("{:?}", c)).unwrap_or_default();
        if name.is_empty() && ctype.is_empty() {
            continue;
        }
        elements.push(AxElement {
            role: ctype,
            title: name,
            description: String::new(),
            value: String::new(),
            x: rect_r.left - rect[0],
            y: rect_r.top - rect[1],
            w,
            h,
        });
    }

    Ok(AxSnapshot {
        windows: vec![rect],
        frame: Some([rect[2].max(1), rect[3].max(1)]),
        elements,
    })
}

#[cfg(windows)]
unsafe fn run_background_action(
    uia: Option<&windows::Win32::UI::Accessibility::IUIAutomation>,
    cmd: &ParsedCommand,
    target_app: &str,
    mapping: &DisplayMapping,
) -> Result<()> {
    use windows::core::BSTR;
    use windows::Win32::Foundation::{LPARAM, POINT, WPARAM};
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::UI::Accessibility::{
        IUIAutomationInvokePattern, IUIAutomationSelectionItemPattern, IUIAutomationValuePattern,
        UIA_InvokePatternId, UIA_SelectionItemPatternId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        PostMessageW, WM_CHAR, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE,
        WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_RBUTTONUP,
    };

    let (hwnd, _rect) = resolve_hwnd(Some(target_app))
        .ok_or_else(|| anyhow!("target window {target_app:?} not found"))?;

    let to_client_lparam = |sx: i32, sy: i32| -> (i32, i32, LPARAM) {
        let (px, py) = mapping.to_physical_px(sx as f64, sy as f64);
        let mut pt = POINT { x: px, y: py };
        let _ = ScreenToClient(hwnd, &mut pt);
        let lp = ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF);
        (px, py, LPARAM(lp as isize))
    };

    match cmd {
        ParsedCommand::Click { x, y, button, count } => {
            let (px, py, lp) = to_client_lparam(*x, *y);
            if *button == MouseButton::Left && *count == 1 {
                if let Some(auto) = uia {
                    if let Ok(el) = auto.ElementFromPoint(POINT { x: px, y: py }) {
                        if let Ok(inv) = el.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId) {
                            if inv.Invoke().is_ok() {
                                return Ok(());
                            }
                        }
                        if let Ok(sel) = el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId) {
                            if sel.Select().is_ok() {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            let (down, up, wparam) = match button {
                MouseButton::Right => (WM_RBUTTONDOWN, WM_RBUTTONUP, WPARAM(0x0002)),
                _ => (WM_LBUTTONDOWN, WM_LBUTTONUP, WPARAM(0x0001)),
            };
            let _ = PostMessageW(hwnd, WM_MOUSEMOVE, WPARAM(0), lp);
            for _ in 0..(*count).max(1) {
                let _ = PostMessageW(hwnd, down, wparam, lp);
                let _ = PostMessageW(hwnd, up, WPARAM(0), lp);
            }
        }
        ParsedCommand::Double { x, y } => {
            let (_, _, lp) = to_client_lparam(*x, *y);
            let _ = PostMessageW(hwnd, WM_MOUSEMOVE, WPARAM(0), lp);
            for _ in 0..2 {
                let _ = PostMessageW(hwnd, WM_LBUTTONDOWN, WPARAM(0x0001), lp);
                let _ = PostMessageW(hwnd, WM_LBUTTONUP, WPARAM(0), lp);
            }
        }
        ParsedCommand::Move { x, y } => {
            let (_, _, lp) = to_client_lparam(*x, *y);
            let _ = PostMessageW(hwnd, WM_MOUSEMOVE, WPARAM(0), lp);
        }
        ParsedCommand::Scroll { x, y, dy, .. } => {
            let (_, _, lp) = to_client_lparam(*x, *y);
            let delta = (((-*dy) * 120) as i16 as u16 as usize) << 16;
            let _ = PostMessageW(hwnd, WM_MOUSEWHEEL, WPARAM(delta), lp);
        }
        ParsedCommand::TypeText { text } => {
            if let Some(auto) = uia {
                if let Ok(focused) = auto.GetFocusedElement() {
                    if let Ok(val) = focused.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
                        if val.SetValue(&BSTR::from(text)).is_ok() {
                            return Ok(());
                        }
                    }
                }
            }
            for unit in text.encode_utf16() {
                let _ = PostMessageW(hwnd, WM_CHAR, WPARAM(unit as usize), LPARAM(0));
            }
        }
        ParsedCommand::Press { keys } => {
            for k in keys {
                if let Some((vk, _)) = win_vk_for_key(k) {
                    let _ = PostMessageW(hwnd, WM_KEYDOWN, WPARAM(vk as usize), LPARAM(0));
                }
            }
            for k in keys.iter().rev() {
                if let Some((vk, _)) = win_vk_for_key(k) {
                    let _ = PostMessageW(hwnd, WM_KEYUP, WPARAM(vk as usize), LPARAM(0));
                }
            }
        }
        ParsedCommand::Wait { ms } => {
            std::thread::sleep(std::time::Duration::from_millis(*ms as u64));
        }
        _ => {}
    }
    Ok(())
}
