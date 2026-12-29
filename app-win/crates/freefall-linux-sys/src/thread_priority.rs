//! Per-thread Linux scheduling priorities via `setpriority(PRIO_PROCESS, tid, nice)`.
//!
//! Lowering background workers (`nice +10`) always works without root and prevents
//! Tesseract OCR or AT-SPI2 tree walks from jittering capture or audio threads.
//! Boosting capture/input threads (`nice -5`) succeeds when `RLIMIT_NICE` or
//! `CAP_SYS_NICE` permits it and fails soft cleanly otherwise.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeClass {
    Capture,
    Input,
}

#[derive(Debug, Default)]
pub struct RealtimeBoost {
    pub active: bool,
    pub class: Option<RealtimeClass>,
}

#[cfg(target_os = "linux")]
fn set_current_thread_nice(nice: libc::c_int) -> bool {
    // On Linux, `setpriority(PRIO_PROCESS, tid, nice)` targets the calling thread specifically.
    // SAFETY: `SYS_gettid` and `setpriority` are standard Linux syscalls with no pointer aliasing.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) as libc::id_t };
    if tid == 0 {
        return false;
    }
    unsafe { libc::setpriority(libc::PRIO_PROCESS, tid, nice) == 0 }
}

pub fn boost_capture_thread() -> RealtimeBoost {
    #[cfg(target_os = "linux")]
    let active = set_current_thread_nice(-5);
    #[cfg(not(target_os = "linux"))]
    let active = false;
    RealtimeBoost {
        active,
        class: Some(RealtimeClass::Capture),
    }
}

pub fn boost_input_thread() -> RealtimeBoost {
    #[cfg(target_os = "linux")]
    let active = set_current_thread_nice(-5);
    #[cfg(not(target_os = "linux"))]
    let active = false;
    RealtimeBoost {
        active,
        class: Some(RealtimeClass::Input),
    }
}

pub fn set_background_priority() -> bool {
    #[cfg(target_os = "linux")]
    {
        set_current_thread_nice(10)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_priority_lowers_cleanly_on_linux() {
        let handle = std::thread::spawn(set_background_priority);
        let ok = handle.join().unwrap();
        #[cfg(target_os = "linux")]
        assert!(ok, "nice +10 should succeed for non-root Linux threads");
        #[cfg(not(target_os = "linux"))]
        assert!(!ok);
    }
}
