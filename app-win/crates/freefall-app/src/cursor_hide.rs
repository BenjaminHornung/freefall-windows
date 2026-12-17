//! Crash-safe Windows OS cursor hiding while the Freefall Drop overlay cursor is active.
//!
//! When Freefall is actively driving the desktop with its own Drop cursor overlay,
//! replacing the standard Windows system cursors with a transparent cursor avoids
//! showing a double cursor. Because `SetSystemCursor` mutates process-external
//! system cursor state, every hide transition first spawns a silent watchdog child
//! (`<current_exe> restore-cursor-on-exit --pid <pid>`) and registers a console
//! control handler (`SetConsoleCtrlHandler`) so even a hard kill (`Stop-Process -Force`,
//! Task Manager, crash, or `Ctrl+C`) restores the real OS mouse cursors within
//! milliseconds.

use anyhow::{bail, Result};

/// Subcommand invoked on the current executable for the crash-safety watchdog child.
pub const RESTORE_CURSOR_SUBCOMMAND: &str = "restore-cursor-on-exit";

/// Standard Windows `OCR_*` system cursor IDs replaced while Freefall Drop cursor
/// is actively driving:
/// - `OCR_NORMAL` (`32512`)
/// - `OCR_IBEAM` (`32513`)
/// - `OCR_HAND` (`32649`)
/// - `OCR_APPSTARTING` (`32650`)
/// - `OCR_WAIT` (`32514`)
pub const HIDDEN_SYSTEM_CURSOR_IDS: &[u32] = &[32512, 32513, 32649, 32650, 32514];

#[cfg(windows)]
static CURSOR_HIDDEN_GLOBAL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Parses arguments for `freefall-client restore-cursor-on-exit --pid <pid>`.
pub fn parse_restore_cursor_args(args: &[String]) -> Result<u32> {
    let mut pid: Option<u32> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing value for --pid"))?;
                let parsed: u32 = raw
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid --pid value {raw:?}"))?;
                if parsed == 0 {
                    bail!("--pid must be greater than 0");
                }
                pid = Some(parsed);
            }
            other => bail!("unknown flag {other} for {RESTORE_CURSOR_SUBCOMMAND}"),
        }
        i += 1;
    }
    pid.ok_or_else(|| anyhow::anyhow!("missing required --pid <pid>"))
}

/// Builds the monochrome AND and XOR bitmasks for a fully transparent cursor of
/// `width x height` pixels. Each scanline is padded to a 16-bit (2-byte) boundary;
/// `AND = 0xFF` and `XOR = 0x00` leaves the underlying screen pixels untouched.
pub(crate) fn transparent_cursor_masks(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let row_bytes = width.div_ceil(16) * 2;
    let total_bytes = row_bytes * height;
    (vec![0xFFu8; total_bytes], vec![0x00u8; total_bytes])
}

/// Restores all Windows system cursors back to the active user scheme via
/// `SystemParametersInfoW(SPI_SETCURSORS, 0, None, 0)`.
///
/// Safe to call repeatedly (idempotent). No-op on non-Windows platforms.
pub fn restore_system_cursors() -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            SystemParametersInfoW, SPI_SETCURSORS, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
        };
        CURSOR_HIDDEN_GLOBAL.store(false, std::sync::atomic::Ordering::SeqCst);
        unsafe {
            SystemParametersInfoW(
                SPI_SETCURSORS,
                0,
                None,
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )
            .is_ok()
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Watchdog entrypoint executed by `<current_exe> restore-cursor-on-exit --pid <pid>`.
///
/// Waits for `pid` to exit via `OpenProcess(SYNCHRONIZE, false, pid)` +
/// `WaitForSingleObject(handle, INFINITE)`, then unconditionally calls
/// [`restore_system_cursors`] and closes the handle. Even if `OpenProcess` fails
/// because the parent already exited before the child started, cursors are still
/// restored unconditionally.
pub fn run_restore_cursor_on_exit(pid: u32) -> Result<()> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            OpenProcess, WaitForSingleObject, INFINITE, PROCESS_SYNCHRONIZE,
        };

        unsafe {
            if let Ok(handle) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
                let _ = WaitForSingleObject(handle, INFINITE);
                let _ = CloseHandle(handle);
            }
        }
        let _ = restore_system_cursors();
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        Ok(())
    }
}

#[cfg(windows)]
fn install_console_ctrl_restore_handler() {
    use std::sync::Once;
    static INSTALL: Once = Once::new();

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> i32 {
        if CURSOR_HIDDEN_GLOBAL.swap(false, std::sync::atomic::Ordering::SeqCst) {
            let _ = restore_system_cursors();
        }
        // Return FALSE (0) so the default console handler still terminates cleanly.
        0
    }

    INSTALL.call_once(|| unsafe {
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), 1);
    });
}

trait CursorHideBackend: Send {
    fn spawn_watchdog(&mut self) -> bool;
    fn hide_cursors(&mut self) -> bool;
    fn restore_cursors(&mut self);
    fn stop_watchdog(&mut self);
}

#[cfg(windows)]
struct WinCursorHideBackend {
    watchdog: Option<std::process::Child>,
}

#[cfg(windows)]
impl WinCursorHideBackend {
    fn new() -> Self {
        Self { watchdog: None }
    }

    fn create_transparent_cursor() -> Option<windows::Win32::UI::WindowsAndMessaging::HCURSOR> {
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateCursor, GetSystemMetrics, SM_CXCURSOR, SM_CYCURSOR,
        };

        let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(3);
        unsafe {
            let cx = GetSystemMetrics(SM_CXCURSOR);
            let cy = GetSystemMetrics(SM_CYCURSOR);
            if (1..=256).contains(&cx) && (1..=256).contains(&cy) {
                candidates.push((cx as usize, cy as usize));
            }
        }
        for fallback in [(32usize, 32usize), (1usize, 1usize)] {
            if !candidates.contains(&fallback) {
                candidates.push(fallback);
            }
        }

        for (w, h) in candidates {
            let (and_mask, xor_mask) = transparent_cursor_masks(w, h);
            let created = unsafe {
                CreateCursor(
                    None,
                    0,
                    0,
                    w as i32,
                    h as i32,
                    and_mask.as_ptr().cast(),
                    xor_mask.as_ptr().cast(),
                )
            };
            if let Ok(hcur) = created {
                if !hcur.0.is_null() {
                    return Some(hcur);
                }
            }
        }
        None
    }
}

#[cfg(windows)]
impl CursorHideBackend for WinCursorHideBackend {
    fn spawn_watchdog(&mut self) -> bool {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};

        // Ensure no stale watchdog remains from an earlier cycle.
        self.stop_watchdog();

        install_console_ctrl_restore_handler();

        let exe = match std::env::current_exe() {
            Ok(path) => path,
            Err(err) => {
                tracing::warn!(%err, "cursor_hide: failed to resolve current_exe for watchdog");
                return false;
            }
        };

        // CREATE_NO_WINDOW (0x0800_0000) keeps the watchdog silent with no console window;
        // CREATE_NEW_PROCESS_GROUP (0x0000_0200) prevents parent Ctrl+C from killing the
        // watchdog before it can observe parent exit and restore the cursor.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

        let pid = std::process::id().to_string();
        match Command::new(exe)
            .arg(RESTORE_CURSOR_SUBCOMMAND)
            .arg("--pid")
            .arg(pid)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
            .spawn()
        {
            Ok(child) => {
                self.watchdog = Some(child);
                true
            }
            Err(err) => {
                tracing::warn!(%err, "cursor_hide: failed to spawn cursor restore watchdog");
                false
            }
        }
    }

    fn hide_cursors(&mut self) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::{
            DestroyCursor, SetSystemCursor, SYSTEM_CURSOR_ID,
        };

        let mut applied_any = false;
        for &cursor_id in HIDDEN_SYSTEM_CURSOR_IDS {
            let Some(hcur) = Self::create_transparent_cursor() else {
                tracing::warn!(cursor_id, "cursor_hide: CreateCursor failed");
                continue;
            };
            // `SetSystemCursor` takes ownership of and destroys `hcur` on success.
            let res = unsafe { SetSystemCursor(hcur, SYSTEM_CURSOR_ID(cursor_id)) };
            if res.is_ok() {
                applied_any = true;
            } else {
                unsafe {
                    let _ = DestroyCursor(hcur);
                }
                tracing::warn!(cursor_id, "cursor_hide: SetSystemCursor failed");
            }
        }

        if applied_any {
            CURSOR_HIDDEN_GLOBAL.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        applied_any
    }

    fn restore_cursors(&mut self) {
        let _ = restore_system_cursors();
    }

    fn stop_watchdog(&mut self) {
        if let Some(mut child) = self.watchdog.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(not(windows))]
struct StubCursorHideBackend;

#[cfg(not(windows))]
impl CursorHideBackend for StubCursorHideBackend {
    fn spawn_watchdog(&mut self) -> bool {
        true
    }

    fn hide_cursors(&mut self) -> bool {
        true
    }

    fn restore_cursors(&mut self) {}

    fn stop_watchdog(&mut self) {}
}

/// Manages hiding and crash-safely restoring the Windows OS mouse cursor while
/// Freefall's Drop cursor overlay is active.
pub struct OsCursorHider {
    hidden: bool,
    backend: Box<dyn CursorHideBackend>,
}

impl Default for OsCursorHider {
    fn default() -> Self {
        Self::new()
    }
}

impl OsCursorHider {
    /// Creates a new `OsCursorHider` in the visible (`hidden == false`) state
    /// without making any Win32 calls.
    pub fn new() -> Self {
        #[cfg(windows)]
        let backend: Box<dyn CursorHideBackend> = Box::new(WinCursorHideBackend::new());
        #[cfg(not(windows))]
        let backend: Box<dyn CursorHideBackend> = Box::new(StubCursorHideBackend);

        Self {
            hidden: false,
            backend,
        }
    }

    #[cfg(test)]
    fn with_backend(backend: Box<dyn CursorHideBackend>) -> Self {
        Self {
            hidden: false,
            backend,
        }
    }

    /// Returns `true` when the OS cursor is currently hidden by this instance.
    pub fn is_hidden(&self) -> bool {
        self.hidden
    }

    /// Restores all Windows system cursors to the user's configured scheme.
    pub fn restore_system_cursors() -> bool {
        restore_system_cursors()
    }

    /// Transitions OS cursor visibility.
    ///
    /// - `false -> true`: spawns the crash-safety watchdog first, then replaces
    ///   the standard system cursors with transparent cursors. If watchdog
    ///   spawning or cursor replacement fails, rolls back cleanly and keeps
    ///   `is_hidden() == false`.
    /// - `true -> false`: restores system cursors immediately and terminates
    ///   the watchdog child so no orphaned watchdogs accumulate across
    ///   pause/resume cycles.
    pub fn set_hidden(&mut self, hidden: bool) {
        if self.hidden == hidden {
            return;
        }
        if hidden {
            if !self.backend.spawn_watchdog() {
                return;
            }
            if !self.backend.hide_cursors() {
                self.backend.restore_cursors();
                self.backend.stop_watchdog();
                return;
            }
            self.hidden = true;
        } else {
            self.backend.restore_cursors();
            self.backend.stop_watchdog();
            self.hidden = false;
        }
    }
}

impl Drop for OsCursorHider {
    fn drop(&mut self) {
        if self.hidden {
            self.set_hidden(false);
        } else {
            self.backend.stop_watchdog();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Op {
        SpawnWatchdog,
        HideCursors,
        RestoreCursors,
        StopWatchdog,
    }

    struct MockBackend {
        ops: Arc<Mutex<Vec<Op>>>,
        spawn_ok: bool,
        hide_ok: bool,
    }

    impl MockBackend {
        fn new(ops: Arc<Mutex<Vec<Op>>>, spawn_ok: bool, hide_ok: bool) -> Self {
            Self {
                ops,
                spawn_ok,
                hide_ok,
            }
        }
    }

    impl CursorHideBackend for MockBackend {
        fn spawn_watchdog(&mut self) -> bool {
            self.ops.lock().unwrap().push(Op::SpawnWatchdog);
            self.spawn_ok
        }

        fn hide_cursors(&mut self) -> bool {
            self.ops.lock().unwrap().push(Op::HideCursors);
            self.hide_ok
        }

        fn restore_cursors(&mut self) {
            self.ops.lock().unwrap().push(Op::RestoreCursors);
        }

        fn stop_watchdog(&mut self) {
            self.ops.lock().unwrap().push(Op::StopWatchdog);
        }
    }

    #[test]
    fn state_transitions_spawn_before_hide_and_restore_before_stop_watchdog() {
        let ops = Arc::new(Mutex::new(Vec::new()));
        let mut hider = OsCursorHider::with_backend(Box::new(MockBackend::new(
            Arc::clone(&ops),
            true,
            true,
        )));
        assert!(!hider.is_hidden());

        // Redundant false is a no-op.
        hider.set_hidden(false);
        assert!(ops.lock().unwrap().is_empty());

        // false -> true: watchdog spawns BEFORE hiding cursors.
        hider.set_hidden(true);
        assert!(hider.is_hidden());
        assert_eq!(
            *ops.lock().unwrap(),
            vec![Op::SpawnWatchdog, Op::HideCursors]
        );

        // Redundant true does not spawn another watchdog or reapply cursors.
        hider.set_hidden(true);
        assert_eq!(ops.lock().unwrap().len(), 2);

        // true -> false: cursors restore BEFORE killing the watchdog.
        hider.set_hidden(false);
        assert!(!hider.is_hidden());
        assert_eq!(
            *ops.lock().unwrap(),
            vec![
                Op::SpawnWatchdog,
                Op::HideCursors,
                Op::RestoreCursors,
                Op::StopWatchdog,
            ]
        );

        // Pause/resume cycle spawns a fresh watchdog and cleans it up on Drop.
        hider.set_hidden(true);
        assert!(hider.is_hidden());
        drop(hider);
        assert_eq!(
            *ops.lock().unwrap(),
            vec![
                Op::SpawnWatchdog,
                Op::HideCursors,
                Op::RestoreCursors,
                Op::StopWatchdog,
                Op::SpawnWatchdog,
                Op::HideCursors,
                Op::RestoreCursors,
                Op::StopWatchdog,
            ]
        );
    }

    #[test]
    fn failed_watchdog_or_hide_rolls_back_without_marking_hidden() {
        let ops = Arc::new(Mutex::new(Vec::new()));
        let mut hider = OsCursorHider::with_backend(Box::new(MockBackend::new(
            Arc::clone(&ops),
            false,
            true,
        )));
        hider.set_hidden(true);
        assert!(!hider.is_hidden());
        assert_eq!(*ops.lock().unwrap(), vec![Op::SpawnWatchdog]);

        let ops2 = Arc::new(Mutex::new(Vec::new()));
        let mut hider2 = OsCursorHider::with_backend(Box::new(MockBackend::new(
            Arc::clone(&ops2),
            true,
            false,
        )));
        hider2.set_hidden(true);
        assert!(!hider2.is_hidden());
        assert_eq!(
            *ops2.lock().unwrap(),
            vec![
                Op::SpawnWatchdog,
                Op::HideCursors,
                Op::RestoreCursors,
                Op::StopWatchdog,
            ]
        );
    }

    #[test]
    fn parse_restore_cursor_args_validates_pid() {
        let to_args = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        assert_eq!(
            parse_restore_cursor_args(&to_args(&["--pid", "4242"])).unwrap(),
            4242
        );
        assert!(parse_restore_cursor_args(&to_args(&[])).is_err());
        assert!(parse_restore_cursor_args(&to_args(&["--pid"])).is_err());
        assert!(parse_restore_cursor_args(&to_args(&["--pid", "0"])).is_err());
        assert!(parse_restore_cursor_args(&to_args(&["--pid", "abc"])).is_err());
        assert!(parse_restore_cursor_args(&to_args(&["--pid", "42", "--bogus"])).is_err());
    }

    #[test]
    fn transparent_cursor_masks_follow_word_aligned_monochrome_layout() {
        let (and_32, xor_32) = transparent_cursor_masks(32, 32);
        assert_eq!(and_32.len(), 128);
        assert_eq!(xor_32.len(), 128);
        assert!(and_32.iter().all(|&b| b == 0xFF));
        assert!(xor_32.iter().all(|&b| b == 0x00));

        let (and_1, xor_1) = transparent_cursor_masks(1, 1);
        assert_eq!(and_1, vec![0xFF, 0xFF]);
        assert_eq!(xor_1, vec![0x00, 0x00]);
    }
}
