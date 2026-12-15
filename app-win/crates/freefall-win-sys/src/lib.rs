pub mod capture;
pub mod displays;
pub mod dpi;
pub mod hooks;
pub mod input_bg;
pub mod input_drive;
pub mod keep_awake_and_credman;
pub mod ocr;
pub mod window_find;

pub use keep_awake_and_credman::{WinCredentialStore, WinKeepAwake, WinKeepAwakeGuard};
