use anyhow::Result;
use freefall_core::traits::{WindowFinder, WindowSummary};

pub fn match_target_window<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
) -> Option<&'a WindowSummary> {
    let needle = target_app.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    let needle_stem = needle.strip_suffix(".exe").unwrap_or(&needle);
    for w in windows {
        let exe_low = w.exe.to_ascii_lowercase();
        let exe_stem = exe_low.strip_suffix(".exe").unwrap_or(&exe_low);
        if exe_low == needle || exe_stem == needle_stem {
            return Some(w);
        }
    }
    for w in windows {
        let exe_low = w.exe.to_ascii_lowercase();
        let title_low = w.title.to_ascii_lowercase();
        if exe_low.contains(&needle) || title_low.contains(&needle) {
            return Some(w);
        }
    }
    None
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

pub fn launch_app(exe: &str, args: &[String], background: bool) -> Result<u32> {
    let trimmed = exe.trim();
    anyhow::ensure!(!trimmed.is_empty(), "exe must not be empty");
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PWSTR;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            CreateProcessW, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION, STARTF_USESHOWWINDOW,
            STARTUPINFOW,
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
        for a in args {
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
        let _ = (args, background);
        anyhow::bail!("launch_app only runs on Windows")
    }
}

pub fn focus_window(target: &str) -> Result<WindowSummary> {
    let wins = list_visible_windows()?;
    let win = match_target_window(&wins, target)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("window {target:?} not found"))?;
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            IsIconic, SetForegroundWindow, ShowWindow, SW_RESTORE,
        };
        let hwnd = HWND(win.id as usize as *mut core::ffi::c_void);
        unsafe {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetForegroundWindow(hwnd);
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
}
