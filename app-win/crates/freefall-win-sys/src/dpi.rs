pub fn ensure_per_monitor_dpi_aware() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::HiDpi::{
            AreDpiAwarenessContextsEqual, GetThreadDpiAwarenessContext,
            SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        if SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).is_ok() {
            return true;
        }
        AreDpiAwarenessContextsEqual(
            GetThreadDpiAwarenessContext(),
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        )
        .as_bool()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn ensure_thread_per_monitor_dpi_aware() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::HiDpi::{
            SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        !SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).is_invalid()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn ensure_per_monitor_dpi_aware_is_idempotent() {
        assert!(ensure_per_monitor_dpi_aware());
        assert!(ensure_per_monitor_dpi_aware());
        assert!(ensure_thread_per_monitor_dpi_aware());
    }
}
