use std::io::Write;
use std::process::{Child, Command, Stdio};

use anyhow::{anyhow, Result};
use freefall_core::traits::{CredentialStore, KeepAwakeGuard, KeepAwakeProvider};

/// Acquires a temporary `systemd-inhibit` lock only while a Freefall task runs.
/// Automatically released when dropped (never disables lock screens or auth).
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxKeepAwake;

pub struct LinuxKeepAwakeGuard {
    child: Option<Child>,
}

impl KeepAwakeGuard for LinuxKeepAwakeGuard {}

impl Drop for LinuxKeepAwakeGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl KeepAwakeProvider for LinuxKeepAwake {
    fn acquire(&self) -> Box<dyn KeepAwakeGuard> {
        let child = Command::new("systemd-inhibit")
            .args([
                "--what=idle:sleep",
                "--who=Freefall",
                "--why=Active Freefall task",
                "--mode=block",
                "sleep",
                "infinity",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok();
        Box::new(LinuxKeepAwakeGuard { child })
    }
}

/// Optional libsecret (`secret-tool`) credential store. Never falls back to plaintext files.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxCredentialStore {
    service: &'static str,
}

impl LinuxCredentialStore {
    pub fn new() -> Self {
        Self {
            service: "freefall",
        }
    }
}

impl CredentialStore for LinuxCredentialStore {
    fn read_secret(&self, key: &str) -> Result<Option<String>> {
        let out = match Command::new("secret-tool")
            .args(["lookup", "service", self.service, "account", key])
            .output()
        {
            Ok(out) => out,
            Err(_) => return Ok(None),
        };
        if !out.status.success() {
            return Ok(None);
        }
        let value = String::from_utf8(out.stdout)?.trim_end_matches('\n').to_string();
        if value.is_empty() {
            Ok(None)
        } else {
            Ok(Some(value))
        }
    }

    fn write_secret(&self, key: &str, value: &str) -> Result<()> {
        let mut child = Command::new("secret-tool")
            .args([
                "store",
                "--label",
                &format!("Freefall {key}"),
                "service",
                self.service,
                "account",
                key,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| anyhow!("secret-tool unavailable ({e}); refusing plaintext storage"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(value.as_bytes())?;
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(anyhow!("secret-tool store failed: {}", err.trim()));
        }
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> Result<()> {
        let out = Command::new("secret-tool")
            .args(["clear", "service", self.service, "account", key])
            .output();
        if let Ok(out) = out {
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(anyhow!("secret-tool clear failed: {}", err.trim()));
            }
        }
        Ok(())
    }
}
