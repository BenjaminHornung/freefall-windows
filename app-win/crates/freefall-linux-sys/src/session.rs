use std::process::Command;

/// Returns `true` when logind reports `LockedHint=yes` for the active session.
/// Read-only check; never attempts any lock-screen bypass.
pub fn is_session_locked() -> bool {
    let Some(session_id) = std::env::var("XDG_SESSION_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    let Ok(out) = Command::new("loginctl")
        .args(["show-session", &session_id, "-p", "LockedHint", "--value"])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    session_hint_indicates_locked(&text)
}

pub fn session_hint_indicates_locked(val: &str) -> bool {
    matches!(val.trim().to_ascii_lowercase().as_str(), "yes" | "true" | "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_locked_hint() {
        assert!(session_hint_indicates_locked("yes\n"));
        assert!(session_hint_indicates_locked("true"));
        assert!(!session_hint_indicates_locked("no\n"));
        assert!(!session_hint_indicates_locked(""));
    }
}
