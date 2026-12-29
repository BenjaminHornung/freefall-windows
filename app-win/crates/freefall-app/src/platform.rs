//! Target OS backend dispatch for `freefall-app`.
//!
//! - Windows uses `freefall-win-sys` (DXGI/WGC, SendInput, UIA, WinRT OCR, DWM PiP, CredMan).
//! - Linux uses `freefall-linux-sys` (X11/RandR/XDamage, XTest, EWMH, Tesseract, AT-SPI2 probe,
//!   systemd-inhibit, secret-tool, Xephyr isolated workspace).
//! - Other targets (e.g. macOS) compile cleanly via fail-soft stubs.

#[cfg(windows)]
pub mod sys {
    pub use freefall_win_sys::capture;
    pub use freefall_win_sys::displays;
    pub use freefall_win_sys::dpi;
    pub use freefall_win_sys::hooks;
    pub use freefall_win_sys::input_bg;
    pub use freefall_win_sys::input_drive;
    pub use freefall_win_sys::ocr;
    pub use freefall_win_sys::session;
    pub use freefall_win_sys::thread_priority;
    pub use freefall_win_sys::win_events;
    pub use freefall_win_sys::window_find;
    pub use freefall_win_sys::workspace;
    pub use freefall_win_sys::{
        capture::WinCapturer as PlatformCapturer,
        input_bg::WinBackgroundActuator as PlatformBackgroundActuator,
        input_drive::WinDriveActuator as PlatformDriveActuator,
        WinCredentialStore as PlatformCredentialStore, WinKeepAwake as PlatformKeepAwake,
    };
}

#[cfg(target_os = "linux")]
pub mod sys {
    pub use freefall_linux_sys::capture;
    pub use freefall_linux_sys::displays;
    pub use freefall_linux_sys::dpi;
    pub use freefall_linux_sys::hooks;
    pub use freefall_linux_sys::input_bg;
    pub use freefall_linux_sys::input_drive;
    pub use freefall_linux_sys::ocr;
    pub use freefall_linux_sys::session;
    pub use freefall_linux_sys::thread_priority;
    pub use freefall_linux_sys::wayland;
    pub use freefall_linux_sys::win_events;
    pub use freefall_linux_sys::window_find;
    pub use freefall_linux_sys::workspace;
    pub use freefall_linux_sys::{
        capture::LinuxCapturer as PlatformCapturer,
        input_bg::LinuxBackgroundActuator as PlatformBackgroundActuator,
        input_drive::LinuxDriveActuator as PlatformDriveActuator,
        LinuxCredentialStore as PlatformCredentialStore, LinuxKeepAwake as PlatformKeepAwake,
    };
}

#[cfg(not(any(windows, target_os = "linux")))]
pub mod sys {
    // Minimal compile-only stub so non-Windows/Linux targets (e.g. macOS) keep compiling.
    use anyhow::Result;
    use freefall_core::traits::{
        CredentialStore, KeepAwakeGuard, KeepAwakeProvider, NoopKeepAwakeGuard,
    };

    #[derive(Debug, Default, Clone, Copy)]
    pub struct PlatformKeepAwake;
    impl KeepAwakeProvider for PlatformKeepAwake {
        fn acquire(&self) -> Box<dyn KeepAwakeGuard> {
            Box::new(NoopKeepAwakeGuard)
        }
    }

    #[derive(Debug, Default, Clone, Copy)]
    pub struct PlatformCredentialStore;
    impl PlatformCredentialStore {
        pub fn new() -> Self {
            Self
        }
    }
    impl CredentialStore for PlatformCredentialStore {
        fn read_secret(&self, _key: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn write_secret(&self, _key: &str, _value: &str) -> Result<()> {
            anyhow::bail!("credential store not implemented on this platform")
        }
        fn delete_secret(&self, _key: &str) -> Result<()> {
            Ok(())
        }
    }
}

pub use sys::*;
