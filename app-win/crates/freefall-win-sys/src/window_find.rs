use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use freefall_core::traits::{WindowFinder, WindowSummary};

/// How long a window enumeration is reused. Long enough to share one walk
/// between a capture tick and the UIA query that follows it, short enough that
/// a moved or closed window is noticed within a couple of frames.
pub const VISIBLE_WINDOWS_TTL_MS: u64 = 100;

pub fn is_freefall_pip_window(w: &WindowSummary) -> bool {
    let title_low = w.title.trim().to_ascii_lowercase();
    title_low.starts_with("freefall pip") || title_low.starts_with("freefall rdp")
}

fn is_substantial_app_window(w: &WindowSummary) -> bool {
    w.rect[2] >= 160 && w.rect[3] >= 120
}

fn best_window_match<'a>(candidates: Vec<&'a WindowSummary>) -> Option<&'a WindowSummary> {
    candidates.into_iter().max_by_key(|w| {
        let substantial = is_substantial_app_window(w);
        let has_title = !w.title.trim().is_empty();
        let area = (w.rect[2].max(0) as i64) * (w.rect[3].max(0) as i64);
        (substantial, has_title, area)
    })
}

pub fn match_target_window<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
) -> Option<&'a WindowSummary> {
    let needle = target_app.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    if let Ok(hwnd_id) = needle.parse::<u64>() {
        if let Some(found) = windows.iter().find(|w| w.id == hwnd_id) {
            return Some(found);
        }
    }
    let allow_pip = needle.contains("freefall pip") || needle.contains("freefall rdp");
    let needle_stem = needle.strip_suffix(".exe").unwrap_or(&needle);
    let exact_matches: Vec<&'a WindowSummary> = windows
        .iter()
        .filter(|w| {
            if !allow_pip && is_freefall_pip_window(w) {
                return false;
            }
            let exe_low = w.exe.to_ascii_lowercase();
            let exe_stem = exe_low.strip_suffix(".exe").unwrap_or(&exe_low);
            exe_low == needle || exe_stem == needle_stem
        })
        .collect();
    if let Some(best) = best_window_match(exact_matches) {
        return Some(best);
    }
    let partial_matches: Vec<&'a WindowSummary> = windows
        .iter()
        .filter(|w| {
            if !allow_pip && is_freefall_pip_window(w) {
                return false;
            }
            let exe_low = w.exe.to_ascii_lowercase();
            let title_low = w.title.to_ascii_lowercase();
            exe_low.contains(&needle) || title_low.contains(&needle)
        })
        .collect();
    best_window_match(partial_matches)
}


/// Short-lived cache for `list_visible_windows`. One enumeration walks every
/// top-level window, asks DWM for its frame bounds and opens its process to
/// resolve the PID -> exe mapping, so the capture thread and every UIA query
/// used to pay for it again.
#[derive(Debug, Default)]
pub struct VisibleWindowCache {
    at: Option<Instant>,
    list: Vec<WindowSummary>,
    enumerations: u64,
}

impl VisibleWindowCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuses the cached list while it is younger than `ttl`, otherwise
    /// enumerates once. `enumerate` is only called on a miss.
    pub fn get_or_enumerate<F>(&mut self, ttl: Duration, enumerate: F) -> Result<Vec<WindowSummary>>
    where
        F: FnOnce() -> Result<Vec<WindowSummary>>,
    {
        self.get_or_enumerate_at(Instant::now(), ttl, enumerate)
    }

    pub fn get_or_enumerate_at<F>(
        &mut self,
        now: Instant,
        ttl: Duration,
        enumerate: F,
    ) -> Result<Vec<WindowSummary>>
    where
        F: FnOnce() -> Result<Vec<WindowSummary>>,
    {
        if let Some(at) = self.at {
            if now.saturating_duration_since(at) < ttl {
                return Ok(self.list.clone());
            }
        }
        let list = enumerate()?;
        self.enumerations += 1;
        self.at = Some(now);
        self.list = list.clone();
        Ok(list)
    }

    pub fn invalidate(&mut self) {
        self.at = None;
        self.list.clear();
    }

    /// How often the window list was really enumerated, for tests and metrics.
    pub fn enumerations(&self) -> u64 {
        self.enumerations
    }
}

static VISIBLE_WINDOWS: OnceLock<Mutex<VisibleWindowCache>> = OnceLock::new();

fn visible_window_cache() -> &'static Mutex<VisibleWindowCache> {
    VISIBLE_WINDOWS.get_or_init(|| Mutex::new(VisibleWindowCache::new()))
}

/// Cached window list for the hot paths: capture ticks and UIA queries.
pub fn list_visible_windows_cached(ttl: Duration) -> Result<Vec<WindowSummary>> {
    let mut cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.get_or_enumerate(ttl, list_visible_windows)
}

/// Drops the cached list after the capture target, the display or the input
/// state changed, so the next reader sees the new window geometry.
pub fn invalidate_visible_windows_cache() {
    let mut cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.invalidate();
}

/// Enumerations that really happened, so a caller can prove the cache works.
pub fn visible_window_enumerations() -> u64 {
    let cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.enumerations()
}

pub struct WinWindowFinder;

impl WindowFinder for WinWindowFinder {
    fn list_windows(&self) -> Result<Vec<WindowSummary>> {
        list_visible_windows()
    }
}

pub fn list_visible_windows() -> Result<Vec<WindowSummary>> {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::mem::size_of;
        use std::os::windows::ffi::OsStringExt;
        use std::path::Path;
        use windows::core::PWSTR;
        use windows::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, RECT};
        use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
        use windows::Win32::System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
            PROCESS_QUERY_LIMITED_INFORMATION,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumWindows, GetWindowRect, GetWindowTextW, GetWindowThreadProcessId,
            IsWindowVisible,
        };

        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let list = &mut *(lparam.0 as *mut Vec<WindowSummary>);
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut rc = RECT::default();
            let got_dwm = DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut rc as *mut RECT).cast(),
                size_of::<RECT>() as u32,
            )
            .is_ok();
            if !got_dwm && GetWindowRect(hwnd, &mut rc).is_err() {
                return BOOL(1);
            }
            let w = rc.right - rc.left;
            let h = rc.bottom - rc.top;
            if w <= 1 || h <= 1 {
                return BOOL(1);
            }
            let mut title_buf = [0u16; 256];
            let tlen = GetWindowTextW(hwnd, &mut title_buf);
            let title = if tlen > 0 {
                OsString::from_wide(&title_buf[..tlen as usize])
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::new()
            };

            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let mut exe = String::new();
            if pid != 0 {
                if let Ok(proc_handle) =
                    OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
                {
                    let mut path_buf = [0u16; 512];
                    let mut len = path_buf.len() as u32;
                    if QueryFullProcessImageNameW(
                        proc_handle,
                        PROCESS_NAME_WIN32,
                        PWSTR(path_buf.as_mut_ptr()),
                        &mut len,
                    )
                    .is_ok()
                    {
                        let full = OsString::from_wide(&path_buf[..len as usize])
                            .to_string_lossy()
                            .into_owned();
                        exe = Path::new(&full)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&full)
                            .to_string();
                    }
                    let _ = CloseHandle(proc_handle);
                }
            }
            if !title.is_empty() || !exe.is_empty() {
                list.push(WindowSummary {
                    id: hwnd.0 as usize as u64,
                    pid,
                    exe,
                    title,
                    rect: [rc.left, rc.top, w, h],
                });
            }
            BOOL(1)
        }

        let mut windows = Vec::new();
        unsafe {
            let _ = EnumWindows(Some(enum_proc), LPARAM((&mut windows as *mut _) as isize));
        }
        Ok(windows)
    }

    #[cfg(not(windows))]
    {
        Ok(Vec::new())
    }
}

fn is_chromium_exe(exe: &str) -> bool {
    let low = exe.trim().to_ascii_lowercase();
    let name = low.rsplit(['\\', '/']).next().unwrap_or(&low);
    matches!(
        name,
        "chrome" | "chrome.exe" | "msedge" | "msedge.exe" | "chromium" | "chromium.exe" | "brave" | "brave.exe"
    )
}

fn augment_launch_args_for_position(
    exe: &str,
    args: &[String],
    position: Option<(i32, i32, i32, i32)>,
) -> Vec<String> {
    let mut out = args.to_vec();
    let Some((x, y, w, h)) = position else {
        return out;
    };
    if is_chromium_exe(exe) {
        if !out.iter().any(|a| a.starts_with("--window-position=")) {
            out.push(format!("--window-position={x},{y}"));
        }
        if w > 0 && h > 0 && !out.iter().any(|a| a.starts_with("--window-size=")) {
            out.push(format!("--window-size={w},{h}"));
        }
    }
    out
}

pub fn launch_app(exe: &str, args: &[String], background: bool) -> Result<u32> {
    launch_app_at(exe, args, background, None)
}

pub fn launch_app_at(
    exe: &str,
    args: &[String],
    background: bool,
    position: Option<(i32, i32, i32, i32)>,
) -> Result<u32> {
    let trimmed = exe.trim();
    anyhow::ensure!(!trimmed.is_empty(), "exe must not be empty");
    let effective_args = augment_launch_args_for_position(trimmed, args, position);
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PWSTR;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            CreateProcessW, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION, STARTF_USEPOSITION,
            STARTF_USESHOWWINDOW, STARTF_USESIZE, STARTUPINFOW,
        };
        use windows::Win32::UI::WindowsAndMessaging::{SW_SHOWNOACTIVATE, SW_SHOWNORMAL};

        fn quote_arg(s: &str) -> String {
            if s.is_empty() || s.contains([' ', '\t', '"']) {
                format!("\"{}\"", s.replace('"', "\\\""))
            } else {
                s.to_string()
            }
        }
        let mut cmdline = quote_arg(trimmed);
        for a in &effective_args {
            cmdline.push(' ');
            cmdline.push_str(&quote_arg(a));
        }
        let mut wide: Vec<u16> = std::ffi::OsStr::new(&cmdline)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut si = STARTUPINFOW::default();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = if background {
            SW_SHOWNOACTIVATE.0 as u16
        } else {
            SW_SHOWNORMAL.0 as u16
        };
        if let Some((x, y, w, h)) = position {
            si.dwFlags |= STARTF_USEPOSITION;
            si.dwX = x as u32;
            si.dwY = y as u32;
            if w > 0 && h > 0 {
                si.dwFlags |= STARTF_USESIZE;
                si.dwXSize = w as u32;
                si.dwYSize = h as u32;
            }
        }
        let mut pi = PROCESS_INFORMATION::default();
        unsafe {
            CreateProcessW(
                None,
                PWSTR(wide.as_mut_ptr()),
                None,
                None,
                false,
                PROCESS_CREATION_FLAGS(0),
                None,
                None,
                &si,
                &mut pi,
            )?;
            if !pi.hThread.is_invalid() {
                let _ = CloseHandle(pi.hThread);
            }
            if !pi.hProcess.is_invalid() {
                let _ = CloseHandle(pi.hProcess);
            }
        }
        Ok(pi.dwProcessId)
    }
    #[cfg(not(windows))]
    {
        let _ = (effective_args, background, position);
        anyhow::bail!("launch_app only runs on Windows")
    }
}

#[cfg(windows)]
pub fn bring_hwnd_to_foreground(hwnd_raw: usize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
        KEYEVENTF_KEYUP, VK_MENU,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, BringWindowToTop, GetAncestor, GetForegroundWindow,
        GetWindowThreadProcessId, IsIconic, IsWindow, SetForegroundWindow, SetWindowPos,
        ShowWindow, ASFW_ANY, GA_ROOT, HWND_NOTOPMOST, HWND_TOPMOST, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW, SW_RESTORE,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(hwnd).as_bool() {
            return false;
        }
        let is_fg = |target: HWND| -> bool {
            let fg = GetForegroundWindow();
            fg == target || (!fg.0.is_null() && GetAncestor(fg, GA_ROOT) == target)
        };

        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        }
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        if is_fg(hwnd) {
            return true;
        }

        // Foreground-lock fallback: attach to foreground & target input threads,
        // briefly raise z-order (TOPMOST -> NOTOPMOST), and activate.
        let fg = GetForegroundWindow();
        let cur_tid = GetCurrentThreadId();
        let fg_tid = if !fg.0.is_null() {
            GetWindowThreadProcessId(fg, None)
        } else {
            0
        };
        let tgt_tid = GetWindowThreadProcessId(hwnd, None);
        let attached_fg =
            fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, true).as_bool();
        let attached_tgt = tgt_tid != 0
            && tgt_tid != cur_tid
            && tgt_tid != fg_tid
            && AttachThreadInput(cur_tid, tgt_tid, true).as_bool();

        let _ = SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = SetWindowPos(
            hwnd,
            HWND_NOTOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);

        if attached_tgt {
            let _ = AttachThreadInput(cur_tid, tgt_tid, false);
        }
        if attached_fg {
            let _ = AttachThreadInput(cur_tid, fg_tid, false);
        }
        if is_fg(hwnd) {
            return true;
        }

        // Last resort when UIPI blocks AttachThreadInput: brief Alt pulse satisfies
        // Windows' foreground-lock input check, then focus target immediately.
        let inputs = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        dwFlags: KEYEVENTF_EXTENDEDKEY,
                        ..Default::default()
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        dwFlags: KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP,
                        ..Default::default()
                    },
                },
            },
        ];
        let _ = SendInput(&inputs, core::mem::size_of::<INPUT>() as i32);
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        is_fg(hwnd)
    }
}

#[cfg(not(windows))]
pub fn bring_hwnd_to_foreground(_hwnd_raw: usize) -> bool {
    false
}

pub fn focus_window(target: &str) -> Result<WindowSummary> {
    let wins = list_visible_windows()?;
    let win = match_target_window(&wins, target)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("window {target:?} not found"))?;
    #[cfg(windows)]
    {
        if !bring_hwnd_to_foreground(win.id as usize) {
            anyhow::bail!(
                "failed to bring window {:?} (hwnd={}) to foreground; another window holds foreground lock",
                win.title,
                win.id
            );
        }
    }
    Ok(win)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_exact_exe_stem_before_substring() {
        let wins = vec![
            WindowSummary {
                id: 1,
                pid: 10,
                exe: "firefox.exe".into(),
                title: "Notepad docs - Firefox".into(),
                rect: [0, 0, 800, 600],
            },
            WindowSummary {
                id: 2,
                pid: 20,
                exe: "notepad.exe".into(),
                title: "Untitled".into(),
                rect: [100, 100, 500, 400],
            },
        ];
        assert_eq!(match_target_window(&wins, "notepad").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "notepad.exe").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "docs").unwrap().id, 1);
    }

    #[test]
    fn match_target_window_ignores_freefall_pip_preview_windows() {
        let wins = vec![
            WindowSummary {
                id: 10,
                pid: 100,
                exe: "freefall-client.exe".into(),
                title: "Freefall PiP · Unbenannt - Paint".into(),
                rect: [1200, 700, 640, 400],
            },
            WindowSummary {
                id: 20,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: "Unbenannt - Paint".into(),
                rect: [12000, 0, 1920, 1140],
            },
        ];
        assert_eq!(match_target_window(&wins, "Paint").unwrap().id, 20);
    }

    #[test]
    fn augment_launch_args_adds_window_position_for_chromium_only() {
        let chrome_args = augment_launch_args_for_position(
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            &["https://example.com".into()],
            Some((12_000, 0, 1280, 900)),
        );
        assert!(chrome_args.contains(&"--window-position=12000,0".to_string()));
        assert!(chrome_args.contains(&"--window-size=1280,900".to_string()));

        let paint_args = augment_launch_args_for_position(
            "mspaint.exe",
            &[],
            Some((12_000, 0, 1280, 900)),
        );
        assert!(paint_args.is_empty());
    }

    #[test]
    fn match_target_window_prefers_main_window_over_small_tooltip_popup() {
        let wins = vec![
            WindowSummary {
                id: 1,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: String::new(),
                rect: [12_900, 110, 110, 32],
            },
            WindowSummary {
                id: 2,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: "Unbenannt - Paint".into(),
                rect: [12_000, 0, 1440, 960],
            },
        ];
        assert_eq!(match_target_window(&wins, "Paint").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "mspaint").unwrap().id, 2);
    }
}

#[cfg(test)]
mod window_cache_tests {
    use super::*;

    fn window(id: u64) -> WindowSummary {
        WindowSummary {
            id,
            pid: id as u32,
            exe: "mspaint.exe".into(),
            title: "Unbenannt - Paint".into(),
            rect: [0, 0, 800, 600],
        }
    }

    #[test]
    fn repeated_readers_inside_the_ttl_enumerate_once() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        let mut calls = 0;

        // Ten UIA queries plus one capture tick inside one frame period: the
        // capture used to enumerate once and every query again.
        for step in 0..11 {
            let now = start + Duration::from_millis(step * 9);
            let list = cache
                .get_or_enumerate_at(now, ttl, || {
                    calls += 1;
                    Ok(vec![window(1), window(2)])
                })
                .expect("enumerate");
            assert_eq!(list.len(), 2);
        }
        assert_eq!(calls, 1, "all readers inside the TTL share one enumeration");
        assert_eq!(cache.enumerations(), 1);

        // Past the TTL the next reader refreshes.
        let later = start + Duration::from_millis(VISIBLE_WINDOWS_TTL_MS + 1);
        cache
            .get_or_enumerate_at(later, ttl, || {
                calls += 1;
                Ok(vec![window(3)])
            })
            .expect("enumerate");
        assert_eq!(calls, 2);
    }

    #[test]
    fn invalidation_forces_the_next_enumeration() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        let mut calls = 0;

        cache
            .get_or_enumerate_at(start, ttl, || {
                calls += 1;
                Ok(vec![window(1)])
            })
            .expect("first");
        cache.invalidate();
        let list = cache
            .get_or_enumerate_at(start, ttl, || {
                calls += 1;
                Ok(vec![window(2)])
            })
            .expect("after invalidation");
        assert_eq!(calls, 2);
        assert_eq!(list[0].id, 2);
    }

    #[test]
    fn failed_enumeration_is_not_cached() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        assert!(cache
            .get_or_enumerate_at(start, ttl, || Err(anyhow::anyhow!("enum failed")))
            .is_err());
        let list = cache
            .get_or_enumerate_at(start, ttl, || Ok(vec![window(7)]))
            .expect("retry succeeds");
        assert_eq!(list.len(), 1);
        assert_eq!(cache.enumerations(), 1);
    }
}
