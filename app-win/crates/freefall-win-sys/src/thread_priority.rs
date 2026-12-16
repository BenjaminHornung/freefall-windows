#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeClass {
    Mmcss,
    HighestFallback,
}

/// Held for the lifetime of a real-time worker thread. On MMCSS success the
/// handle is reverted on drop; the `THREAD_PRIORITY_HIGHEST` fallback needs no
/// cleanup beyond thread exit.
pub struct RealtimeBoost {
    class: RealtimeClass,
    #[cfg(windows)]
    mmcss: Option<windows::Win32::Foundation::HANDLE>,
}

impl RealtimeBoost {
    pub fn class(&self) -> RealtimeClass {
        self.class
    }
}

#[cfg(windows)]
impl Drop for RealtimeBoost {
    fn drop(&mut self) {
        if let Some(handle) = self.mmcss.take() {
            unsafe {
                let _ = windows::Win32::System::Threading::AvRevertMmThreadCharacteristics(handle);
            }
        }
    }
}

#[cfg(windows)]
fn boost_current_thread(task_name: &'static str) -> RealtimeBoost {
    use windows::core::PCWSTR;
    use windows::Win32::System::Threading::{
        AvSetMmThreadCharacteristicsW, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };

    let wide: Vec<u16> = task_name.encode_utf16().chain(std::iter::once(0)).collect();
    let mut task_index = 0u32;
    unsafe {
        match AvSetMmThreadCharacteristicsW(PCWSTR(wide.as_ptr()), &mut task_index) {
            Ok(handle) => RealtimeBoost {
                class: RealtimeClass::Mmcss,
                mmcss: Some(handle),
            },
            Err(_) => {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                RealtimeBoost {
                    class: RealtimeClass::HighestFallback,
                    mmcss: None,
                }
            }
        }
    }
}

/// Boosts the capture worker with MMCSS `Capture` (then `Highest` fallback).
pub fn boost_capture_thread() -> RealtimeBoost {
    #[cfg(windows)]
    {
        boost_current_thread("Capture")
    }
    #[cfg(not(windows))]
    {
        RealtimeBoost {
            class: RealtimeClass::HighestFallback,
        }
    }
}

/// Boosts an input hook worker with MMCSS `Games` (then `Highest` fallback).
pub fn boost_input_thread() -> RealtimeBoost {
    #[cfg(windows)]
    {
        boost_current_thread("Games")
    }
    #[cfg(not(windows))]
    {
        RealtimeBoost {
            class: RealtimeClass::HighestFallback,
        }
    }
}

/// Puts a background worker below normal scheduling priority.
pub fn set_background_priority() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL).is_ok()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn capture_and_input_threads_get_a_realtime_class() {
        use windows::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        let capture = std::thread::spawn(|| {
            let boost = boost_capture_thread();
            let priority = unsafe { GetThreadPriority(GetCurrentThread()) };
            (boost.class(), priority)
        })
        .join()
        .expect("capture priority thread");
        assert!(
            capture.0 == RealtimeClass::Mmcss || capture.1 >= THREAD_PRIORITY_HIGHEST.0,
            "capture thread class {:?} priority {}",
            capture.0,
            capture.1
        );

        let input = std::thread::spawn(|| {
            let boost = boost_input_thread();
            let priority = unsafe { GetThreadPriority(GetCurrentThread()) };
            (boost.class(), priority)
        })
        .join()
        .expect("input priority thread");
        assert!(
            input.0 == RealtimeClass::Mmcss || input.1 >= THREAD_PRIORITY_HIGHEST.0,
            "input thread class {:?} priority {}",
            input.0,
            input.1
        );
    }

    #[cfg(windows)]
    #[test]
    fn background_worker_gets_below_normal_priority() {
        use windows::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        let priority = std::thread::spawn(|| {
            let ok = set_background_priority();
            (ok, unsafe { GetThreadPriority(GetCurrentThread()) })
        })
        .join()
        .expect("background priority thread");
        assert!(priority.0);
        assert_eq!(priority.1, THREAD_PRIORITY_BELOW_NORMAL.0);
    }
}
