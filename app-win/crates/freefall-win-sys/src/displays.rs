use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use freefall_core::mapping::{DisplayMapping, VirtualDesktopBounds};
use freefall_core::protocol::DisplayInfo;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DisplayDetail {
    pub id: u32,
    pub device_name: String,
    pub adapter_name: String,
    pub primary: bool,
    pub is_virtual: bool,
    pub virtual_driver: Option<String>,
    pub left: i32,
    pub top: i32,
    pub width_px: i32,
    pub height_px: i32,
    pub scale: f64,
}

const VIRTUAL_DISPLAY_SIGNATURES: &[(&str, &str)] = &[
    ("parsec virtual", "Parsec Virtual"),
    ("mttvdd", "MttVDD"),
    ("mikethetech", "MikeTheTech"),
    ("iddsample", "IddSample"),
    ("sudomaker", "SudoMaker"),
    ("virtualdisplaydriver", "VirtualDisplayDriver"),
    ("usb mobile monitor", "USB Mobile Monitor"),
    ("spacedesk", "Spacedesk"),
    ("indirect display", "Indirect Display"),
    ("virtual display", "Virtual Display"),
];

struct CachedDisplays {
    generation: u64,
    details: Arc<Vec<DisplayDetail>>,
    displays: Arc<Vec<DisplayInfo>>,
}

struct CachedMapping {
    generation: u64,
    display_id: u32,
    shot_w: u32,
    shot_h: u32,
    mapping: DisplayMapping,
}

static DISPLAY_CACHE: OnceLock<Mutex<Option<CachedDisplays>>> = OnceLock::new();
static MAPPING_CACHE: OnceLock<Mutex<Option<CachedMapping>>> = OnceLock::new();
static DISPLAY_GENERATION: AtomicU64 = AtomicU64::new(1);
static DISPLAY_ENUMERATIONS: AtomicU64 = AtomicU64::new(0);

/// Classify a display adapter and monitor device string as a known IddCx /
/// Virtual Display Driver vendor. Pure and platform-independent so it can be
/// tested on every OS.
pub fn classify_virtual_display(adapter_name: &str, device_string: &str) -> Option<String> {
    let haystack = format!("{adapter_name} {device_string}").to_ascii_lowercase();
    for (needle, label) in VIRTUAL_DISPLAY_SIGNATURES.iter().copied() {
        if haystack.contains(needle) {
            return Some(label.to_string());
        }
    }
    None
}

#[cfg(windows)]
fn wide_to_string(buf: &[u16]) -> String {
    let len = buf.iter().position(|&unit| unit == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}

#[cfg(windows)]
fn wide_null(value: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(value)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn fallback_display_detail() -> DisplayDetail {
    DisplayDetail {
        id: 1,
        device_name: "\\\\.\\DISPLAY1".to_string(),
        adapter_name: "Unknown Display".to_string(),
        primary: true,
        is_virtual: false,
        virtual_driver: None,
        left: 0,
        top: 0,
        width_px: 1920,
        height_px: 1080,
        scale: 1.0,
    }
}

pub fn enumerate_displays() -> Result<Vec<DisplayInfo>> {
    let details = enumerate_display_details()?;
    Ok(display_infos_from_details(&details))
}

fn display_infos_from_details(details: &[DisplayDetail]) -> Vec<DisplayInfo> {
    details
        .iter()
        .map(|detail| {
            let scale = detail.scale.max(0.1);
            let width_px = detail.width_px.max(1) as f64;
            let height_px = detail.height_px.max(1) as f64;
            DisplayInfo {
                id: detail.id,
                width_pt: (width_px / scale).round(),
                height_pt: (height_px / scale).round(),
                scale,
                origin: [(detail.left as f64) / scale, (detail.top as f64) / scale],
            }
        })
        .collect()
}

fn fill_display_cache(
    guard: &mut Option<CachedDisplays>,
) -> Result<(Arc<Vec<DisplayDetail>>, Arc<Vec<DisplayInfo>>)> {
    let details = Arc::new(enumerate_display_details()?);
    let displays = Arc::new(display_infos_from_details(details.as_slice()));
    let generation = DISPLAY_GENERATION.load(Ordering::Acquire);
    *guard = Some(CachedDisplays {
        generation,
        details: Arc::clone(&details),
        displays: Arc::clone(&displays),
    });
    Ok((details, displays))
}

/// Cached monitor details (rects, scale factors). Invalidated by the UI
/// thread on `WM_DISPLAYCHANGE` / `WM_DPICHANGED` so hot paths avoid repeated
/// `EnumDisplayMonitors` + `EnumDisplayDevices` walks.
pub fn cached_display_details() -> Result<Arc<Vec<DisplayDetail>>> {
    let cache = DISPLAY_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let current = DISPLAY_GENERATION.load(Ordering::Acquire);
    if let Some(entry) = guard.as_ref() {
        if entry.generation == current {
            return Ok(Arc::clone(&entry.details));
        }
    }
    fill_display_cache(&mut guard).map(|(details, _)| details)
}

pub fn cached_displays() -> Result<Vec<DisplayInfo>> {
    let cache = DISPLAY_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let current = DISPLAY_GENERATION.load(Ordering::Acquire);
    if let Some(entry) = guard.as_ref() {
        if entry.generation == current {
            return Ok((*entry.displays).clone());
        }
    }
    fill_display_cache(&mut guard).map(|(_, displays)| (*displays).clone())
}

/// Cached frame -> screen transform for one display and shot size. The
/// returned mapping updates when the display cache is invalidated.
pub fn cached_display_mapping(
    display_id: u32,
    shot_w: u32,
    shot_h: u32,
) -> Option<DisplayMapping> {
    let generation = DISPLAY_GENERATION.load(Ordering::Acquire);
    let cache = MAPPING_CACHE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = guard.as_ref() {
            if entry.generation == generation
                && entry.display_id == display_id
                && entry.shot_w == shot_w
                && entry.shot_h == shot_h
            {
                return Some(entry.mapping);
            }
        }
    }
    let details = cached_display_details().ok()?;
    let detail = details
        .iter()
        .find(|detail| detail.id == display_id)
        .or_else(|| details.first())?;
    let scale = detail.scale.max(0.1);
    let width_px = detail.width_px.max(1) as f64;
    let height_px = detail.height_px.max(1) as f64;
    let mapping = DisplayMapping {
        display_id: detail.id,
        origin_x: (detail.left as f64) / scale,
        origin_y: (detail.top as f64) / scale,
        width_pt: (width_px / scale).round(),
        height_pt: (height_px / scale).round(),
        scale,
        shot_w: shot_w.max(1),
        shot_h: shot_h.max(1),
    };
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(CachedMapping {
        generation,
        display_id: mapping.display_id,
        shot_w: mapping.shot_w,
        shot_h: mapping.shot_h,
        mapping,
    });
    Some(mapping)
}

pub fn invalidate_display_cache() {
    DISPLAY_GENERATION.fetch_add(1, Ordering::Release);
    if let Some(cache) = DISPLAY_CACHE.get() {
        *cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
    if let Some(cache) = MAPPING_CACHE.get() {
        *cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
}

pub fn display_cache_generation() -> u64 {
    DISPLAY_GENERATION.load(Ordering::Acquire)
}

pub fn display_enumeration_count() -> u64 {
    DISPLAY_ENUMERATIONS.load(Ordering::Acquire)
}

/// Enumerate active monitors with adapter identity, physical bounds and DPI
/// scale. Uses only read-only monitor enumeration APIs.
pub fn enumerate_display_details() -> Result<Vec<DisplayDetail>> {
    DISPLAY_ENUMERATIONS.fetch_add(1, Ordering::Relaxed);
    #[cfg(windows)]
    {
        use std::mem::size_of;
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::{BOOL, LPARAM, RECT};
        use windows::Win32::Graphics::Gdi::{
            EnumDisplayDevicesW, EnumDisplayMonitors, GetMonitorInfoW, DISPLAY_DEVICEW, HDC,
            HMONITOR, MONITORINFO, MONITORINFOEXW,
        };
        use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
        use windows::Win32::UI::WindowsAndMessaging::MONITORINFOF_PRIMARY;

        struct State {
            items: Vec<DisplayDetail>,
            next_id: u32,
        }

        fn query_adapter_identity(device_name: &str) -> (String, String) {
            let mut adapter_name = String::new();
            let mut adapter_id = String::new();
            let mut index = 0u32;
            while index < 64 {
                let mut dev = DISPLAY_DEVICEW::default();
                dev.cb = size_of::<DISPLAY_DEVICEW>() as u32;
                if !unsafe { EnumDisplayDevicesW(None, index, &mut dev, 0).as_bool() } {
                    break;
                }
                if wide_to_string(&dev.DeviceName).eq_ignore_ascii_case(device_name) {
                    adapter_name = wide_to_string(&dev.DeviceString);
                    adapter_id = wide_to_string(&dev.DeviceID);
                    break;
                }
                index += 1;
            }

            let device_wide = wide_null(device_name);
            let mut monitor = DISPLAY_DEVICEW::default();
            monitor.cb = size_of::<DISPLAY_DEVICEW>() as u32;
            let (monitor_name, monitor_id) = if unsafe {
                EnumDisplayDevicesW(PCWSTR(device_wide.as_ptr()), 0, &mut monitor, 0).as_bool()
            } {
                (
                    wide_to_string(&monitor.DeviceString),
                    wide_to_string(&monitor.DeviceID),
                )
            } else {
                (String::new(), String::new())
            };

            let display_name = if !adapter_name.is_empty() {
                adapter_name.clone()
            } else if !monitor_name.is_empty() {
                monitor_name.clone()
            } else {
                "Unknown Display".to_string()
            };
            let device_string = format!("{monitor_name} {monitor_id} {adapter_id}");
            (display_name, device_string)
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
                let device_name = wide_to_string(&info.szDevice);
                let (adapter_name, device_string) = query_adapter_identity(&device_name);
                let virtual_driver = classify_virtual_display(&adapter_name, &device_string);
                state.items.push(DisplayDetail {
                    id: state.next_id,
                    device_name,
                    adapter_name,
                    primary: (info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0,
                    is_virtual: virtual_driver.is_some(),
                    virtual_driver,
                    left: r.left,
                    top: r.top,
                    width_px: (r.right - r.left).max(1),
                    height_px: (r.bottom - r.top).max(1),
                    scale,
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
            state.items.push(fallback_display_detail());
        }
        Ok(state.items)
    }

    #[cfg(not(windows))]
    {
        Ok(vec![fallback_display_detail()])
    }
}

/// Primary monitor work area in virtual screen coordinates as
/// `(left, top, right, bottom)`.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn primary_work_area() -> (i32, i32, i32, i32) {
    #[cfg(windows)]
    {
        use std::mem::size_of;
        use windows::Win32::Foundation::{BOOL, LPARAM, RECT};
        use windows::Win32::Graphics::Gdi::{
            EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, MONITORINFOF_PRIMARY, SM_CXSCREEN, SM_CYSCREEN,
        };

        struct State {
            found: bool,
            rect: RECT,
        }

        unsafe extern "system" fn callback(
            hmon: HMONITOR,
            _hdc: HDC,
            _rc: *mut RECT,
            lparam: LPARAM,
        ) -> BOOL {
            let state = &mut *(lparam.0 as *mut State);
            if state.found {
                return BOOL(1);
            }
            let mut info = MONITORINFO::default();
            info.cbSize = size_of::<MONITORINFO>() as u32;
            if GetMonitorInfoW(hmon, &mut info).as_bool()
                && (info.dwFlags & MONITORINFOF_PRIMARY) != 0
            {
                state.rect = info.rcWork;
                state.found = true;
            }
            BOOL(1)
        }

        let mut state = State {
            found: false,
            rect: RECT::default(),
        };
        unsafe {
            let _ = EnumDisplayMonitors(
                HDC::default(),
                None,
                Some(callback),
                LPARAM((&mut state as *mut State) as isize),
            );
        }
        if state.found {
            (
                state.rect.left,
                state.rect.top,
                state.rect.right,
                state.rect.bottom,
            )
        } else {
            unsafe {
                (
                    0,
                    0,
                    GetSystemMetrics(SM_CXSCREEN).max(1),
                    GetSystemMetrics(SM_CYSCREEN).max(1),
                )
            }
        }
    }

    #[cfg(not(windows))]
    {
        (0, 0, 1920, 1080)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_known_virtual_display_drivers() {
        let cases = [
            ("Virtual Display Driver", "", Some("Virtual Display")),
            ("MttVDD", "", Some("MttVDD")),
            ("MikeTheTech Virtual Display", "", Some("MikeTheTech")),
            ("Parsec Virtual Display Adapter", "", Some("Parsec Virtual")),
            ("IddSampleDriver", "", Some("IddSample")),
            ("SudoMaker Virtual Display", "", Some("SudoMaker")),
            ("VirtualDisplayDriver", "", Some("VirtualDisplayDriver")),
            (
                "Microsoft Indirect Display Device",
                "",
                Some("Indirect Display"),
            ),
            ("USB Mobile Monitor", "", Some("USB Mobile Monitor")),
            ("Spacedesk Display", "", Some("Spacedesk")),
            (
                "Generic PnP Monitor",
                "Parsec Virtual Display Adapter",
                Some("Parsec Virtual"),
            ),
            ("  spacedesk  ", "", Some("Spacedesk")),
        ];
        for (adapter, device, expected) in cases {
            assert_eq!(
                classify_virtual_display(adapter, device).as_deref(),
                expected,
                "adapter={adapter:?} device={device:?}"
            );
        }
    }

    #[test]
    fn rejects_physical_gpu_adapters() {
        let cases = [
            ("NVIDIA GeForce RTX 4090", "DELL U2723QE"),
            ("AMD Radeon RX 7900 XTX", "Generic PnP Monitor"),
            ("Intel(R) UHD Graphics 770", ""),
            ("Microsoft Basic Display Adapter", ""),
            ("", ""),
        ];
        for (adapter, device) in cases {
            assert_eq!(
                classify_virtual_display(adapter, device),
                None,
                "adapter={adapter:?} device={device:?}"
            );
        }
    }

    #[test]
    fn display_details_fallback_is_valid() {
        let detail = fallback_display_detail();
        assert_eq!(detail.id, 1);
        assert!(detail.primary);
        assert!(!detail.is_virtual);
        assert!(detail.width_px > 0 && detail.height_px > 0);
        assert!(detail.scale > 0.0);
    }

    #[test]
    fn display_cache_serves_repeated_lookups_until_invalidated() {
        invalidate_display_cache();
        let first = cached_display_details().expect("cached display details");
        let after_first = display_enumeration_count();
        let second = cached_display_details().expect("cached display details again");
        assert_eq!(display_enumeration_count(), after_first);
        assert_eq!(first.as_slice(), second.as_slice());

        let mapping = cached_display_mapping(first[0].id, 640, 360).expect("cached mapping");
        let again = cached_display_mapping(first[0].id, 640, 360).expect("cached mapping again");
        assert_eq!(mapping, again);
        assert_eq!(mapping.shot_w, 640);
        assert_eq!(mapping.shot_h, 360);

        let generation = display_cache_generation();
        invalidate_display_cache();
        assert!(display_cache_generation() > generation);
        let _ = cached_display_details().expect("fresh display details");
        assert_eq!(display_enumeration_count(), after_first + 1);
    }
}
