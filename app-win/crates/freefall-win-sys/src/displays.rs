use anyhow::Result;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::protocol::DisplayInfo;

pub fn enumerate_displays() -> Result<Vec<DisplayInfo>> {
    #[cfg(windows)]
    {
        use std::mem::size_of;
        use windows::Win32::Foundation::{BOOL, LPARAM, RECT};
        use windows::Win32::Graphics::Gdi::{
            EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
        };
        use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};

        struct State {
            items: Vec<DisplayInfo>,
            next_id: u32,
        }

        unsafe extern "system" fn callback(
            hmon: HMONITOR,
            _hdc: HDC,
            _rc: *mut RECT,
            lparam: LPARAM,
        ) -> BOOL {
            let state = &mut *(lparam.0 as *mut State);
            let mut info = MONITORINFOEXW::default();
            info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
            if GetMonitorInfoW(hmon, (&mut info.monitorInfo) as *mut MONITORINFO).as_bool() {
                let mut dpi_x: u32 = 96;
                let mut dpi_y: u32 = 96;
                let _ = GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y);
                let scale = (dpi_x.max(96) as f64) / 96.0;
                let r = info.monitorInfo.rcMonitor;
                let width_px = (r.right - r.left).max(1) as f64;
                let height_px = (r.bottom - r.top).max(1) as f64;
                state.items.push(DisplayInfo {
                    id: state.next_id,
                    width_pt: (width_px / scale).round(),
                    height_pt: (height_px / scale).round(),
                    scale,
                    origin: [(r.left as f64) / scale, (r.top as f64) / scale],
                });
                state.next_id += 1;
            }
            BOOL(1)
        }

        let mut state = State {
            items: Vec::new(),
            next_id: 1,
        };
        unsafe {
            let _ = EnumDisplayMonitors(
                HDC::default(),
                None,
                Some(callback),
                LPARAM((&mut state as *mut State) as isize),
            );
        }
        if state.items.is_empty() {
            state.items.push(DisplayInfo {
                id: 1,
                width_pt: 1920.0,
                height_pt: 1080.0,
                scale: 1.0,
                origin: [0.0, 0.0],
            });
        }
        Ok(state.items)
    }

    #[cfg(not(windows))]
    {
        Ok(vec![DisplayInfo {
            id: 1,
            width_pt: 1920.0,
            height_pt: 1080.0,
            scale: 1.0,
            origin: [0.0, 0.0],
        }])
    }
}

pub fn virtual_desktop_bounds() -> VirtualDesktopBounds {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
            SM_YVIRTUALSCREEN,
        };
        let left = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let top = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let width = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1);
        let height = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1);
        VirtualDesktopBounds {
            left,
            top,
            width,
            height,
        }
    }

    #[cfg(not(windows))]
    {
        VirtualDesktopBounds {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        }
    }
}

pub fn cursor_pos() -> Option<(i32, i32)> {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
        let mut pt = POINT::default();
        if GetCursorPos(&mut pt).is_ok() {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}
