/// X11/Wayland clients use display scale hints instead of Win32 DPI awareness flags.
pub fn ensure_per_monitor_dpi_aware() -> bool {
    true
}

pub fn ensure_thread_per_monitor_dpi_aware() -> bool {
    true
}
