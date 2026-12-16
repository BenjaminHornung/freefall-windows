/// True when the interactive desktop name is the lock/logon secure desktop.
pub fn desktop_name_indicates_locked(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.eq_ignore_ascii_case("Winlogon") || trimmed.eq_ignore_ascii_case("WinlogonDesktop")
}

/// Detects a locked Windows session without attempting to touch the secure
/// desktop. `OpenInputDesktop` fails with access denied while locked; if it
/// succeeds on the Winlogon desktop the name check still reports locked. Any
/// probe failure is treated conservatively as locked so automation never
/// bypasses a lock.
pub fn is_session_locked() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::StationsAndDesktops::{
            CloseDesktop, GetUserObjectInformationW, OpenInputDesktop, DESKTOP_ACCESS_FLAGS,
            DESKTOP_CONTROL_FLAGS, DESKTOP_READOBJECTS, DESKTOP_SWITCHDESKTOP, UOI_NAME,
        };

        let Ok(desktop) = OpenInputDesktop(
            DESKTOP_CONTROL_FLAGS(0),
            false,
            DESKTOP_ACCESS_FLAGS(DESKTOP_READOBJECTS.0 | DESKTOP_SWITCHDESKTOP.0),
        ) else {
            return true;
        };
        let mut buffer = [0u16; 256];
        let mut needed = 0u32;
        let queried = GetUserObjectInformationW(
            HANDLE(desktop.0),
            UOI_NAME,
            Some(buffer.as_mut_ptr().cast()),
            (buffer.len() * std::mem::size_of::<u16>()) as u32,
            Some(&mut needed),
        )
        .is_ok();
        let _ = CloseDesktop(desktop);
        if !queried {
            return true;
        }
        let len = buffer.iter().position(|&unit| unit == 0).unwrap_or(buffer.len());
        let name = String::from_utf16_lossy(&buffer[..len]);
        desktop_name_indicates_locked(&name)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_lock_and_default_desktops() {
        assert!(desktop_name_indicates_locked("Winlogon"));
        assert!(desktop_name_indicates_locked(" winlogon "));
        assert!(!desktop_name_indicates_locked("Default"));
        assert!(!desktop_name_indicates_locked(""));
    }
}
