use anyhow::Result;
#[cfg(not(windows))]
use freefall_core::traits::NoopKeepAwakeGuard;
use freefall_core::traits::{CredentialStore, KeepAwakeGuard, KeepAwakeProvider};

pub struct WinKeepAwake;

pub struct WinKeepAwakeGuard {
    #[cfg(windows)]
    active: bool,
}

impl KeepAwakeGuard for WinKeepAwakeGuard {}

impl Drop for WinKeepAwakeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            unsafe {
                use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
                let _ = SetThreadExecutionState(ES_CONTINUOUS);
            }
            self.active = false;
        }
    }
}

impl KeepAwakeProvider for WinKeepAwake {
    fn acquire(&self) -> Box<dyn KeepAwakeGuard> {
        #[cfg(windows)]
        unsafe {
            use windows::Win32::System::Power::{
                SetThreadExecutionState, ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED,
            };
            let prev = SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED,
            );
            Box::new(WinKeepAwakeGuard {
                active: prev.0 != 0,
            })
        }
        #[cfg(not(windows))]
        {
            Box::new(NoopKeepAwakeGuard)
        }
    }
}

pub struct WinCredentialStore {
    prefix: String,
}

impl Default for WinCredentialStore {
    fn default() -> Self {
        Self {
            prefix: "freefall-windows".to_string(),
        }
    }
}

impl WinCredentialStore {
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    fn target_name(&self, key: &str) -> String {
        format!("{}/{}", self.prefix, key)
    }
}

impl CredentialStore for WinCredentialStore {
    fn read_secret(&self, key: &str) -> Result<Option<String>> {
        let target = self.target_name(key);
        #[cfg(windows)]
        unsafe {
            use std::ffi::OsString;
            use std::os::windows::ffi::OsStringExt;
            use windows::core::PCWSTR;
            use windows::Win32::Security::Credentials::{
                CredFree, CredReadW, CREDENTIALW, CRED_TYPE_GENERIC,
            };

            let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
            let mut cred_ptr: *mut CREDENTIALW = std::ptr::null_mut();
            if CredReadW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, 0, &mut cred_ptr).is_err() {
                return Ok(None);
            }
            let result = if cred_ptr.is_null() {
                None
            } else {
                let cred = &*cred_ptr;
                if cred.CredentialBlob.is_null() || cred.CredentialBlobSize == 0 {
                    Some(String::new())
                } else {
                    let bytes = std::slice::from_raw_parts(
                        cred.CredentialBlob,
                        cred.CredentialBlobSize as usize,
                    );
                    let u16s: Vec<u16> = bytes
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Some(OsString::from_wide(&u16s).to_string_lossy().into_owned())
                }
            };
            if !cred_ptr.is_null() {
                CredFree(cred_ptr.cast());
            }
            Ok(result)
        }
        #[cfg(not(windows))]
        {
            let _ = target;
            Ok(std::env::var(key).ok())
        }
    }

    fn write_secret(&self, key: &str, value: &str) -> Result<()> {
        let target = self.target_name(key);
        #[cfg(windows)]
        unsafe {
            use windows::core::PWSTR;
            use windows::Win32::Security::Credentials::{
                CredWriteW, CREDENTIALW, CRED_FLAGS, CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC,
            };
            let mut target_w: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
            let mut user_w: Vec<u16> = "freefall".encode_utf16().chain(std::iter::once(0)).collect();
            let blob: Vec<u8> = value
                .encode_utf16()
                .flat_map(|u| u.to_le_bytes())
                .collect();

            let cred = CREDENTIALW {
                Flags: CRED_FLAGS(0),
                Type: CRED_TYPE_GENERIC,
                TargetName: PWSTR(target_w.as_mut_ptr()),
                Comment: PWSTR::null(),
                LastWritten: Default::default(),
                CredentialBlobSize: blob.len() as u32,
                CredentialBlob: blob.as_ptr() as *mut u8,
                Persist: CRED_PERSIST_LOCAL_MACHINE,
                AttributeCount: 0,
                Attributes: std::ptr::null_mut(),
                TargetAlias: PWSTR::null(),
                UserName: PWSTR(user_w.as_mut_ptr()),
            };
            CredWriteW(&cred, 0)?;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (target, value);
            Ok(())
        }
    }

    fn delete_secret(&self, key: &str) -> Result<()> {
        let target = self.target_name(key);
        #[cfg(windows)]
        unsafe {
            use windows::core::PCWSTR;
            use windows::Win32::Security::Credentials::{CredDeleteW, CRED_TYPE_GENERIC};
            let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
            let _ = CredDeleteW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, 0);
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = target;
            Ok(())
        }
    }
}
