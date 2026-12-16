pub mod capture;
pub mod displays;
pub mod dpi;
pub mod hooks;
pub mod input_bg;
pub mod input_drive;
pub mod keep_awake_and_credman;
pub mod ocr;
pub mod pip_window;
pub mod rdp_child;
pub mod session;
pub mod thread_priority;
pub mod win_events;
pub mod window_find;
pub mod workspace;

pub use keep_awake_and_credman::{WinCredentialStore, WinKeepAwake, WinKeepAwakeGuard};
