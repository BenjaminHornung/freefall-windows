use std::collections::HashSet;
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
    ActElement {
        id: String,
        action: String,
        value: Option<String>,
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

    fn act_element(&self, id: &str, action: &str, value: Option<&str>) -> Result<()> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(ComJob::ActElement {
                id: id.to_string(),
                action: action.to_string(),
                value: value.map(ToString::to_string),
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

/// Lightweight popup / dialog change detector (tracks visible HWNDs without leaky COM event sinks).
#[derive(Debug, Default)]
pub struct WindowEventWatcher {
    #[allow(dead_code)]
    known_hwnds: HashSet<u64>,
    #[allow(dead_code)]
    initialized: bool,
}

impl WindowEventWatcher {
    pub fn poll(&mut self, target_app: Option<&str>) -> Option<(String, String, String)> {
        #[cfg(windows)]
        {
            let Ok(wins) = list_visible_windows() else {
                return None;
            };
            let filtered: Vec<_> = if let Some(target) = target_app {
                let needle = target.trim().to_ascii_lowercase();
                let stem = needle.strip_suffix(".exe").unwrap_or(&needle).to_string();
                wins.into_iter()
                    .filter(|w| {
                        let exe_l = w.exe.to_ascii_lowercase();
                        let exe_s = exe_l.strip_suffix(".exe").unwrap_or(&exe_l);
                        exe_l == needle
                            || exe_s == stem
                            || exe_l.contains(&needle)
                            || w.title.to_ascii_lowercase().contains(&needle)
                    })
                    .collect()
            } else {
                wins
            };
            let current_ids: HashSet<u64> = filtered.iter().map(|w| w.id).collect();
            if !self.initialized {
                self.known_hwnds = current_ids;
                self.initialized = true;
                return None;
            }
            let new_win = filtered
                .iter()
                .find(|w| !self.known_hwnds.contains(&w.id))
                .cloned();
            self.known_hwnds = current_ids;
            if let Some(w) = new_win {
                let kind = if target_app.is_some() {
                    "dialog_opened"
                } else {
                    "window_opened"
                };
                return Some((kind.to_string(), w.title, w.exe));
            }
            None
        }
        #[cfg(not(windows))]
        {
            let _ = target_app;
            None
        }
    }
}

#[cfg(windows)]
mod win_uia {
    use super::*;
    use std::collections::HashMap;
    use std::mem::size_of;
    use windows::core::{BSTR, VARIANT};
    use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationCondition,
        IUIAutomationElement, IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
        IUIAutomationRangeValuePattern, IUIAutomationScrollPattern, IUIAutomationSelectionItemPattern,
        IUIAutomationTogglePattern, IUIAutomationValuePattern, ScrollAmount_LargeDecrement,
        ScrollAmount_LargeIncrement, ScrollAmount_NoAmount, TreeScope_Descendants,
        UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId, UIA_ButtonControlTypeId,
        UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_ControlTypePropertyId,
        UIA_DataItemControlTypeId, UIA_DocumentControlTypeId, UIA_EditControlTypeId,
        UIA_ExpandCollapsePatternId, UIA_HasKeyboardFocusPropertyId, UIA_HyperlinkControlTypeId,
        UIA_InvokePatternId, UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId,
        UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId, UIA_NamePropertyId,
        UIA_RadioButtonControlTypeId, UIA_RangeValuePatternId, UIA_ScrollPatternId,
        UIA_SelectionItemPatternId, UIA_SliderControlTypeId, UIA_SplitButtonControlTypeId,
        UIA_TabItemControlTypeId, UIA_TogglePatternId, UIA_TreeItemControlTypeId,
        UIA_ValuePatternId, UIA_ValueValuePropertyId,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        ChildWindowFromPointEx, GetForegroundWindow, GetWindowRect, IsWindow, PostMessageW,
        CWP_SKIPDISABLED, CWP_SKIPINVISIBLE, WM_CHAR, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN,
        WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_RBUTTONUP,
    };

    struct CachedEl {
        el: IUIAutomationElement,
        screen_rect: [i32; 4],
        control_type: i32,
        has_focus: bool,
    }

    struct WorkerState {
        last_hwnd: Option<(String, HWND)>,
        last_target_element: Option<IUIAutomationElement>,
        cached_target_hwnd: isize,
        elements: HashMap<String, CachedEl>,
        element_order: Vec<String>,
        cache_req: Option<IUIAutomationCacheRequest>,
        interactive_cond: Option<IUIAutomationCondition>,
    }

    impl WorkerState {
        unsafe fn new(uia: Option<&IUIAutomation>) -> Self {
            let (cache_req, interactive_cond) = if let Some(auto) = uia {
                (
                    build_cache_request(auto).ok(),
                    build_interactive_condition(auto).ok(),
                )
            } else {
                (None, None)
            };
            Self {
                last_hwnd: None,
                last_target_element: None,
                cached_target_hwnd: 0,
                elements: HashMap::new(),
                element_order: Vec::new(),
                cache_req,
                interactive_cond,
            }
        }

        unsafe fn resolve_hwnd(&mut self, target_app: Option<&str>) -> Option<(HWND, [i32; 4])> {
            let window_rect = |hwnd: HWND| -> Option<[i32; 4]> {
                let mut rc = RECT::default();
                let ok_dwm = DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&mut rc as *mut RECT).cast(),
                    size_of::<RECT>() as u32,
                )
                .is_ok();
                if !ok_dwm && GetWindowRect(hwnd, &mut rc).is_err() {
                    return None;
                }
                let w = (rc.right - rc.left).max(1);
                let h = (rc.bottom - rc.top).max(1);
                Some([rc.left, rc.top, w, h])
            };

            if let Some(target) = target_app {
                let key = target.trim().to_ascii_lowercase();
                if let Some((cached_key, cached_hwnd)) = &self.last_hwnd {
                    if *cached_key == key && IsWindow(*cached_hwnd).as_bool() {
                        if let Some(rc) = window_rect(*cached_hwnd) {
                            return Some((*cached_hwnd, rc));
                        }
                    }
                }
                if let Ok(wins) = list_visible_windows() {
                    if let Some(w) = match_target_window(&wins, target) {
                        let hwnd = HWND(w.id as usize as *mut core::ffi::c_void);
                        self.last_hwnd = Some((key, hwnd));
                        return Some((hwnd, w.rect));
                    }
                }
                return None;
            }

            let fg = GetForegroundWindow();
            if fg.0.is_null() {
                return None;
            }
            window_rect(fg).map(|rc| (fg, rc))
        }
    }

    unsafe fn build_cache_request(uia: &IUIAutomation) -> Result<IUIAutomationCacheRequest> {
        let req = uia.CreateCacheRequest()?;
        req.SetTreeScope(TreeScope_Descendants)?;
        for prop in [
            UIA_NamePropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_ValueValuePropertyId,
            UIA_IsEnabledPropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_AutomationIdPropertyId,
            UIA_HasKeyboardFocusPropertyId,
        ] {
            req.AddProperty(prop)?;
        }
        for pat in [
            UIA_InvokePatternId,
            UIA_ValuePatternId,
            UIA_TogglePatternId,
            UIA_ExpandCollapsePatternId,
            UIA_SelectionItemPatternId,
            UIA_ScrollPatternId,
            UIA_RangeValuePatternId,
        ] {
            req.AddPattern(pat)?;
        }
        Ok(req)
    }

    unsafe fn build_interactive_condition(uia: &IUIAutomation) -> Result<IUIAutomationCondition> {
        let types = [
            UIA_ButtonControlTypeId,
            UIA_EditControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_TabItemControlTypeId,
            UIA_HyperlinkControlTypeId,
            UIA_ListItemControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_ComboBoxControlTypeId,
            UIA_RadioButtonControlTypeId,
            UIA_SliderControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_DataItemControlTypeId,
            UIA_DocumentControlTypeId,
            UIA_SplitButtonControlTypeId,
        ];
        let mut cond: Option<IUIAutomationCondition> = None;
        for ctype in types {
            let c = uia.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(ctype.0))?;
            cond = Some(match cond {
                None => c,
                Some(prev) => uia.CreateOrCondition(&prev, &c)?,
            });
        }
        Ok(cond.unwrap())
    }

    unsafe fn control_type_label(ctype_id: i32) -> String {
        if ctype_id == UIA_ButtonControlTypeId.0 {
            "Button".into()
        } else if ctype_id == UIA_EditControlTypeId.0 {
            "Edit".into()
        } else if ctype_id == UIA_MenuItemControlTypeId.0 {
            "MenuItem".into()
        } else if ctype_id == UIA_TabItemControlTypeId.0 {
            "TabItem".into()
        } else if ctype_id == UIA_HyperlinkControlTypeId.0 {
            "Hyperlink".into()
        } else if ctype_id == UIA_ListItemControlTypeId.0 {
            "ListItem".into()
        } else if ctype_id == UIA_CheckBoxControlTypeId.0 {
            "CheckBox".into()
        } else if ctype_id == UIA_ComboBoxControlTypeId.0 {
            "ComboBox".into()
        } else if ctype_id == UIA_RadioButtonControlTypeId.0 {
            "RadioButton".into()
        } else if ctype_id == UIA_SliderControlTypeId.0 {
            "Slider".into()
        } else if ctype_id == UIA_TreeItemControlTypeId.0 {
            "TreeItem".into()
        } else if ctype_id == UIA_DataItemControlTypeId.0 {
            "DataItem".into()
        } else if ctype_id == UIA_DocumentControlTypeId.0 {
            "Document".into()
        } else if ctype_id == UIA_SplitButtonControlTypeId.0 {
            "SplitButton".into()
        } else {
            format!("Control({ctype_id})")
        }
    }

    unsafe fn try_invoke_element(
        el: &IUIAutomationElement,
        action: &str,
        value: Option<&str>,
    ) -> Result<()> {
        match action.to_ascii_lowercase().as_str() {
            "set_value" | "type" => {
                let txt = value.unwrap_or("");
                if let Ok(vp) = el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
                    vp.SetValue(&BSTR::from(txt))?;
                    return Ok(());
                }
                if let Ok(rp) = el.GetCurrentPatternAs::<IUIAutomationRangeValuePattern>(UIA_RangeValuePatternId) {
                    if let Ok(v) = txt.trim().parse::<f64>() {
                        rp.SetValue(v)?;
                        return Ok(());
                    }
                }
                anyhow::bail!("element does not expose ValuePattern")
            }
            "toggle" => {
                let tp = el.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)?;
                tp.Toggle()?;
                Ok(())
            }
            "expand" => {
                let ep = el.GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)?;
                ep.Expand()?;
                Ok(())
            }
            "collapse" => {
                let ep = el.GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)?;
                ep.Collapse()?;
                Ok(())
            }
            "select" => {
                let sp = el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId)?;
                sp.Select()?;
                Ok(())
            }
            "scroll" => {
                let sp = el.GetCurrentPatternAs::<IUIAutomationScrollPattern>(UIA_ScrollPatternId)?;
                match value.unwrap_or("down").to_ascii_lowercase().as_str() {
                    "up" => sp.Scroll(ScrollAmount_NoAmount, ScrollAmount_LargeDecrement)?,
                    "left" => sp.Scroll(ScrollAmount_LargeDecrement, ScrollAmount_NoAmount)?,
                    "right" => sp.Scroll(ScrollAmount_LargeIncrement, ScrollAmount_NoAmount)?,
                    _ => sp.Scroll(ScrollAmount_NoAmount, ScrollAmount_LargeIncrement)?,
                }
                Ok(())
            }
            "focus" => {
                el.SetFocus()?;
                Ok(())
            }
            _ => {
                if let Ok(inv) = el.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId) {
                    if inv.Invoke().is_ok() {
                        return Ok(());
                    }
                }
                if let Ok(sp) = el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId) {
                    if sp.Select().is_ok() {
                        return Ok(());
                    }
                }
                if let Ok(tp) = el.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId) {
                    if tp.Toggle().is_ok() {
                        return Ok(());
                    }
                }
                if let Ok(ep) = el.GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId) {
                    if ep.Expand().is_ok() {
                        return Ok(());
                    }
                }
                anyhow::bail!("no invokable UIA pattern on element")
            }
        }
    }

    unsafe fn resolve_deepest_child(root: HWND, screen_pt: POINT) -> (HWND, POINT) {
        let mut cur = root;
        let mut cur_pt = screen_pt;
        let _ = ScreenToClient(cur, &mut cur_pt);
        for _ in 0..8 {
            let child = ChildWindowFromPointEx(cur, cur_pt, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
            if child.0.is_null() || child == cur {
                break;
            }
            cur = child;
            cur_pt = screen_pt;
            let _ = ScreenToClient(cur, &mut cur_pt);
        }
        (cur, cur_pt)
    }

    unsafe fn post_click_child(hwnd: HWND, screen_x: i32, screen_y: i32, button: MouseButton, count: u8) {
        let (target_hwnd, pt) = resolve_deepest_child(hwnd, POINT { x: screen_x, y: screen_y });
        let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
        let (down, up, wparam) = match button {
            MouseButton::Right => (WM_RBUTTONDOWN, WM_RBUTTONUP, WPARAM(0x0002)),
            _ => (WM_LBUTTONDOWN, WM_LBUTTONUP, WPARAM(0x0001)),
        };
        let _ = PostMessageW(target_hwnd, WM_MOUSEMOVE, WPARAM(0), lp);
        for _ in 0..count.max(1) {
            let _ = PostMessageW(target_hwnd, down, wparam, lp);
            let _ = PostMessageW(target_hwnd, up, WPARAM(0), lp);
        }
    }

    unsafe fn run_uia_query(
        uia: &IUIAutomation,
        state: &mut WorkerState,
        target_app: Option<&str>,
    ) -> Result<AxSnapshot> {
        let Some((hwnd, rect)) = state.resolve_hwnd(target_app) else {
            return Ok(AxSnapshot {
                windows: Vec::new(),
                frame: None,
                elements: Vec::new(),
            });
        };
        let root = uia.ElementFromHandle(hwnd)?;
        let cond = match state.interactive_cond.as_ref() {
            Some(c) => c.clone(),
            None => uia.CreateTrueCondition()?,
        };
        let (array, used_cache) = if let Some(req) = state.cache_req.as_ref() {
            (root.FindAllBuildCache(TreeScope_Descendants, &cond, req)?, true)
        } else {
            (root.FindAll(TreeScope_Descendants, &cond)?, false)
        };
        let total = array.Length().unwrap_or(0).min(256);
        let mut elements = Vec::with_capacity(total as usize);

        state.cached_target_hwnd = hwnd.0 as isize;
        state.elements.clear();
        state.element_order.clear();
        let mut next_id = 1usize;

        for idx in 0..total {
            let Ok(el) = array.GetElement(idx) else {
                continue;
            };
            let is_offscreen = if used_cache {
                el.CachedIsOffscreen().map(|b| b.as_bool()).unwrap_or(false)
            } else {
                el.CurrentIsOffscreen().map(|b| b.as_bool()).unwrap_or(false)
            };
            if is_offscreen {
                continue;
            }
            let rect_r = if used_cache {
                el.CachedBoundingRectangle().unwrap_or_default()
            } else {
                el.CurrentBoundingRectangle().unwrap_or_default()
            };
            let w = (rect_r.right - rect_r.left).max(0);
            let h = (rect_r.bottom - rect_r.top).max(0);
            if w == 0 || h == 0 {
                continue;
            }
            let name = if used_cache {
                el.CachedName().map(|b| b.to_string()).unwrap_or_default()
            } else {
                el.CurrentName().map(|b| b.to_string()).unwrap_or_default()
            };
            let ctype_id = if used_cache {
                el.CachedControlType().map(|c| c.0).unwrap_or(0)
            } else {
                el.CurrentControlType().map(|c| c.0).unwrap_or(0)
            };
            let ctype = control_type_label(ctype_id);
            let value = if used_cache {
                el.GetCachedPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .and_then(|vp| vp.CachedValue())
                    .map(|b| b.to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let auto_id = if used_cache {
                el.CachedAutomationId().map(|b| b.to_string()).unwrap_or_default()
            } else {
                String::new()
            };
            let enabled = if used_cache {
                el.CachedIsEnabled().map(|b| b.as_bool()).ok()
            } else {
                el.CurrentIsEnabled().map(|b| b.as_bool()).ok()
            };
            let has_focus = if used_cache {
                el.CachedHasKeyboardFocus().map(|b| b.as_bool()).unwrap_or(false)
            } else {
                false
            };

            if name.is_empty() && auto_id.is_empty() && value.is_empty() {
                continue;
            }

            let mut patterns = Vec::new();
            if used_cache {
                if el.GetCachedPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId).is_ok() {
                    patterns.push("invoke".into());
                }
                if el.GetCachedPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId).is_ok() {
                    patterns.push("value".into());
                }
                if el.GetCachedPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId).is_ok() {
                    patterns.push("toggle".into());
                }
                if el.GetCachedPatternAs::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId).is_ok() {
                    patterns.push("select".into());
                }
                if el.GetCachedPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId).is_ok() {
                    patterns.push("expand".into());
                }
                if el.GetCachedPatternAs::<IUIAutomationScrollPattern>(UIA_ScrollPatternId).is_ok() {
                    patterns.push("scroll".into());
                }
            }

            let id = format!("e{next_id}");
            next_id += 1;
            state.elements.insert(
                id.clone(),
                CachedEl {
                    el,
                    screen_rect: [rect_r.left, rect_r.top, w, h],
                    control_type: ctype_id,
                    has_focus,
                },
            );
            state.element_order.push(id.clone());

            elements.push(AxElement {
                id,
                role: ctype,
                title: name,
                description: auto_id,
                value,
                x: rect_r.left - rect[0],
                y: rect_r.top - rect[1],
                w,
                h,
                patterns,
                enabled,
            });
        }

        Ok(AxSnapshot {
            windows: vec![rect],
            frame: Some([rect[2].max(1), rect[3].max(1)]),
            elements,
        })
    }

    unsafe fn run_act_element(
        state: &mut WorkerState,
        id: &str,
        action: &str,
        value: Option<&str>,
    ) -> Result<()> {
        let Some(cached) = state.elements.get(id) else {
            return Err(anyhow!("unknown cached UIA element {id:?}; refresh freefall_ui(op='tree')"));
        };
        let el = cached.el.clone();
        let rect = cached.screen_rect;
        state.last_target_element = Some(el.clone());

        if try_invoke_element(&el, action, value).is_ok() {
            return Ok(());
        }
        // Fallback to window messages targeted at cached HWND + element center
        if state.cached_target_hwnd != 0 {
            let hwnd = HWND(state.cached_target_hwnd as *mut core::ffi::c_void);
            if IsWindow(hwnd).as_bool() {
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                if action == "set_value" || action == "type" {
                    let (target_child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                    for unit in value.unwrap_or("").encode_utf16() {
                        let _ = PostMessageW(target_child, WM_CHAR, WPARAM(unit as usize), LPARAM(0));
                    }
                    return Ok(());
                } else {
                    post_click_child(hwnd, cx, cy, MouseButton::Left, 1);
                    return Ok(());
                }
            }
        }
        anyhow::bail!("could not perform {action} on element {id}")
    }

    unsafe fn run_background_action(
        uia: Option<&IUIAutomation>,
        state: &mut WorkerState,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
    ) -> Result<()> {
        let (hwnd, rect) = state
            .resolve_hwnd(Some(target_app))
            .ok_or_else(|| anyhow!("target window {target_app:?} not found"))?;

        let map_screen_px = |sx: i32, sy: i32| -> (i32, i32) { mapping.to_physical_px(sx as f64, sy as f64) };

        match cmd {
            ParsedCommand::Click { x, y, button, count } => {
                let (px, py) = map_screen_px(*x, *y);
                if *button == MouseButton::Left && *count == 1 {
                    if let Some(auto) = uia {
                        // Refresh cached tree of target_hwnd instead of global ElementFromPoint (safe when occluded!)
                        if state.cached_target_hwnd != hwnd.0 as isize || state.elements.is_empty() {
                            let _ = run_uia_query(auto, state, Some(target_app));
                        }
                        let mut best_id: Option<String> = None;
                        let mut best_area: i64 = i64::MAX;
                        for id in &state.element_order {
                            if let Some(c) = state.elements.get(id) {
                                let [ex, ey, ew, eh] = c.screen_rect;
                                if px >= ex && px < ex + ew && py >= ey && py < ey + eh {
                                    let area = (ew as i64) * (eh as i64);
                                    if area < best_area {
                                        best_area = area;
                                        best_id = Some(id.clone());
                                    }
                                }
                            }
                        }
                        if let Some(id) = best_id {
                            if let Some(c) = state.elements.get(&id) {
                                let el = c.el.clone();
                                state.last_target_element = Some(el.clone());
                                if try_invoke_element(&el, "invoke", None).is_ok() {
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
                post_click_child(hwnd, px, py, *button, *count);
            }
            ParsedCommand::Double { x, y } => {
                let (px, py) = map_screen_px(*x, *y);
                post_click_child(hwnd, px, py, MouseButton::Left, 2);
            }
            ParsedCommand::Move { x, y } => {
                let (px, py) = map_screen_px(*x, *y);
                let (child, pt) = resolve_deepest_child(hwnd, POINT { x: px, y: py });
                let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
                let _ = PostMessageW(child, WM_MOUSEMOVE, WPARAM(0), lp);
            }
            ParsedCommand::Scroll { x, y, dy, .. } => {
                let (px, py) = map_screen_px(*x, *y);
                let (child, pt) = resolve_deepest_child(hwnd, POINT { x: px, y: py });
                let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
                let delta = (((-*dy) * 120) as i16 as u16 as usize) << 16;
                let _ = PostMessageW(child, WM_MOUSEWHEEL, WPARAM(delta), lp);
            }
            ParsedCommand::TypeText { text } => {
                // 1. Prefer the last interacted element in this target window (never steal foreground focus).
                if let Some(el) = state.last_target_element.as_ref() {
                    if let Ok(vp) = el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
                        if vp.SetValue(&BSTR::from(text)).is_ok() {
                            return Ok(());
                        }
                    }
                }
                // 2. Otherwise search target window's cached tree for focused or Edit/Document control.
                if let Some(auto) = uia {
                    if state.cached_target_hwnd != hwnd.0 as isize || state.elements.is_empty() {
                        let _ = run_uia_query(auto, state, Some(target_app));
                    }
                    let mut chosen: Option<&CachedEl> = state.elements.values().find(|c| c.has_focus);
                    if chosen.is_none() {
                        chosen = state.elements.values().find(|c| {
                            c.control_type == UIA_EditControlTypeId.0
                                || c.control_type == UIA_DocumentControlTypeId.0
                        });
                    }
                    if let Some(c) = chosen {
                        if let Ok(vp) = c.el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
                            if vp.SetValue(&BSTR::from(text)).is_ok() {
                                state.last_target_element = Some(c.el.clone());
                                return Ok(());
                            }
                        }
                    }
                }
                // 3. Fallback: post WM_CHAR to the deepest child control inside target window center.
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                let (child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                for unit in text.encode_utf16() {
                    let _ = PostMessageW(child, WM_CHAR, WPARAM(unit as usize), LPARAM(0));
                }
            }
            ParsedCommand::Press { keys } => {
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                let (child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                for k in keys {
                    if let Some((vk, _)) = win_vk_for_key(k) {
                        let _ = PostMessageW(child, WM_KEYDOWN, WPARAM(vk as usize), LPARAM(0));
                    }
                }
                for k in keys.iter().rev() {
                    if let Some((vk, _)) = win_vk_for_key(k) {
                        let _ = PostMessageW(child, WM_KEYUP, WPARAM(vk as usize), LPARAM(0));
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

    pub unsafe fn worker_loop(rx: mpsc::Receiver<ComJob>) {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let uia: Result<IUIAutomation, _> = CoCreateInstance(&CUIAutomation, None, CLSCTX_ALL);
        let mut state = WorkerState::new(uia.as_ref().ok());

        while let Ok(job) = rx.recv() {
            match job {
                ComJob::Query { target_app, reply } => {
                    let res = match uia.as_ref() {
                        Ok(auto) => run_uia_query(auto, &mut state, target_app.as_deref()),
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
                    let res = run_background_action(
                        uia.as_ref().ok(),
                        &mut state,
                        &cmd,
                        &target_app,
                        &mapping,
                    );
                    let _ = reply.send(res);
                }
                ComJob::ActElement {
                    id,
                    action,
                    value,
                    reply,
                } => {
                    let res = run_act_element(&mut state, &id, &action, value.as_deref());
                    let _ = reply.send(res);
                }
            }
        }
        drop(state);
        CoUninitialize();
    }
}

fn com_worker_loop(rx: mpsc::Receiver<ComJob>) {
    #[cfg(windows)]
    unsafe {
        win_uia::worker_loop(rx);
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
                ComJob::Act { reply, .. } | ComJob::ActElement { reply, .. } => {
                    let _ = reply.send(Err(anyhow!("Windows UIA only runs on Windows")));
                }
            }
        }
    }
}
