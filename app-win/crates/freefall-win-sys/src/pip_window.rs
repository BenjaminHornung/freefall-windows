//! Hardware-composited DWM Thumbnail Picture-in-Picture preview window.
//!
//! On Windows this module owns a single always-on-top, non-activating window
//! (`FreefallPiPClass`) on a dedicated message-pump thread. The target window
//! is shown through `DwmRegisterThumbnail` / `DwmUpdateThumbnailProperties`,
//! so the desktop compositor renders a live preview with no CPU capture or
//! encode work.
//!
//! On other platforms a small in-memory stub tracks open/source state so unit
//! tests and non-Windows CI builds compile and behave predictably.

#[cfg(any(not(windows), test))]
use anyhow::{ensure, Result};

/// Pure in-memory lifecycle model used by the non-Windows stub and tests.
#[cfg(any(not(windows), test))]
#[derive(Debug, Default, Clone)]
pub(crate) struct PipStubState {
    open: bool,
    source_hwnd: Option<isize>,
}

#[cfg(any(not(windows), test))]
impl PipStubState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn open(&mut self, source_hwnd: isize) -> Result<()> {
        ensure!(source_hwnd != 0, "invalid PiP source window handle");
        self.open = true;
        self.source_hwnd = Some(source_hwnd);
        Ok(())
    }

    pub(crate) fn retarget(&mut self, source_hwnd: isize) -> Result<()> {
        ensure!(source_hwnd != 0, "invalid PiP source window handle");
        ensure!(self.open, "PiP window is not open");
        self.source_hwnd = Some(source_hwnd);
        Ok(())
    }

    pub(crate) fn close(&mut self) -> bool {
        let was_open = self.open;
        self.open = false;
        self.source_hwnd = None;
        was_open
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open
    }

    pub(crate) fn active_source_hwnd(&self) -> Option<isize> {
        if self.open {
            self.source_hwnd
        } else {
            None
        }
    }
}

/// Computes the largest centered rectangle with the source aspect ratio that
/// fits inside `client_w` x `client_h`.
///
/// Returns `(left, top, right, bottom)` in client coordinates. Invalid client
/// or source dimensions fall back to the full client rect.
pub fn compute_aspect_fit_rect(
    client_w: i32,
    client_h: i32,
    src_w: i32,
    src_h: i32,
) -> (i32, i32, i32, i32) {
    let client_w = client_w.max(0);
    let client_h = client_h.max(0);
    if client_w == 0 || client_h == 0 || src_w <= 0 || src_h <= 0 {
        return (0, 0, client_w, client_h);
    }

    let cw = client_w as i64;
    let ch = client_h as i64;
    let sw = src_w as i64;
    let sh = src_h as i64;
    let (dest_w, dest_h) = if sw * ch >= cw * sh {
        let dest_w = cw;
        let dest_h = ((cw * sh) / sw).clamp(1, ch);
        (dest_w, dest_h)
    } else {
        let dest_h = ch;
        let dest_w = ((ch * sw) / sh).clamp(1, cw);
        (dest_w, dest_h)
    };
    let left = (cw - dest_w) / 2;
    let top = (ch - dest_h) / 2;
    (
        left as i32,
        top as i32,
        (left + dest_w) as i32,
        (top + dest_h) as i32,
    )
}

#[cfg(not(windows))]
mod stub_impl {
    use super::PipStubState;
    use anyhow::Result;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    static STUB: OnceLock<Mutex<PipStubState>> = OnceLock::new();

    fn stub() -> &'static Mutex<PipStubState> {
        STUB.get_or_init(|| Mutex::new(PipStubState::new()))
    }

    fn lock_stub() -> MutexGuard<'static, PipStubState> {
        stub()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn open_pip(source_hwnd: isize, _title: &str, _width: i32, _height: i32) -> Result<()> {
        lock_stub().open(source_hwnd)
    }

    pub fn retarget_pip(source_hwnd: isize) -> Result<()> {
        lock_stub().retarget(source_hwnd)
    }

    pub fn close_pip() -> Result<()> {
        let _ = lock_stub().close();
        Ok(())
    }

    pub fn is_pip_open() -> bool {
        lock_stub().is_open()
    }

    pub fn active_source_hwnd() -> Option<isize> {
        lock_stub().active_source_hwnd()
    }

    pub fn active_pip_hwnd() -> Option<isize> {
        None
    }

    pub fn query_source_size() -> Option<(i32, i32)> {
        None
    }

    pub fn dwm_pip_supported() -> bool {
        false
    }
}

#[cfg(windows)]
mod win_impl {
    use super::compute_aspect_fit_rect;
    use std::cell::RefCell;
    use std::ffi::OsStr;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::mpsc::{self, SyncSender};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use anyhow::{anyhow, bail, Context, Result};
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        GetLastError, BOOL, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM, LRESULT, RECT,
        WPARAM,
    };
    use windows::Win32::Graphics::Dwm::{
        DwmIsCompositionEnabled, DwmQueryThumbnailSourceSize, DwmRegisterThumbnail,
        DwmUnregisterThumbnail, DwmUpdateThumbnailProperties, DWM_THUMBNAIL_PROPERTIES,
        DWM_TNP_OPACITY, DWM_TNP_RECTDESTINATION, DWM_TNP_SOURCECLIENTAREAONLY,
        DWM_TNP_VISIBLE,
    };
    use windows::Win32::Graphics::Gdi::HBRUSH;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect,
        GetMessageW, GetWindowTextLengthW, GetWindowTextW, IsWindow, LoadCursorW, PostMessageW,
        PostQuitMessage, RegisterClassExW, SendMessageW, SetWindowPos, SetWindowTextW, ShowWindow,
        TranslateMessage, HWND_TOPMOST, IDC_ARROW, MSG, SWP_NOACTIVATE, SWP_SHOWWINDOW,
        SW_SHOWNOACTIVATE, WM_APP, WM_CLOSE, WM_DESTROY, WM_SIZE, WNDCLASSEXW, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_OVERLAPPEDWINDOW,
    };

    const WM_PIP_RETARGET: u32 = WM_APP + 10;

    struct PipWindowContext {
        thumbnail: isize,
        source_hwnd: isize,
    }

    thread_local! {
        static PIP_CTX: RefCell<Option<PipWindowContext>> = RefCell::new(None);
    }

    #[derive(Default)]
    struct PipRuntime {
        open: bool,
        source_hwnd: Option<isize>,
        window_hwnd: Option<isize>,
        thumbnail: Option<isize>,
        thread: Option<JoinHandle<()>>,
    }

    static RUNTIME: OnceLock<Mutex<PipRuntime>> = OnceLock::new();
    static API_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn runtime() -> &'static Mutex<PipRuntime> {
        RUNTIME.get_or_init(|| Mutex::new(PipRuntime::default()))
    }

    fn lock_runtime() -> MutexGuard<'static, PipRuntime> {
        runtime()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn api_lock() -> MutexGuard<'static, ()> {
        API_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn hwnd_from_isize(raw: isize) -> HWND {
        HWND(raw as usize as *mut core::ffi::c_void)
    }

    fn wide_null(value: &str) -> Vec<u16> {
        OsStr::new(value)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn normalized_title(title: &str) -> String {
        let trimmed = title.trim();
        if trimmed.is_empty() {
            "Freefall PiP".to_string()
        } else {
            trimmed.to_string()
        }
    }

    fn compute_pip_rect(width: i32, height: i32) -> (i32, i32, i32, i32) {
        let (left, top, right, bottom) = crate::displays::primary_work_area();
        let work_w = (right - left).max(1);
        let work_h = (bottom - top).max(1);
        let min_w = 160.min(work_w);
        let min_h = 90.min(work_h);
        let w = width.clamp(min_w, work_w);
        let h = height.clamp(min_h, work_h);
        let margin_x = 16.min(work_w.saturating_sub(w) / 2).max(0);
        let margin_y = 16.min(work_h.saturating_sub(h) / 2).max(0);
        let x = right
            .saturating_sub(w)
            .saturating_sub(margin_x)
            .max(left)
            .min(right.saturating_sub(w).max(left));
        let y = bottom
            .saturating_sub(h)
            .saturating_sub(margin_y)
            .max(top)
            .min(bottom.saturating_sub(h).max(top));
        (x, y, w, h)
    }

    unsafe fn update_thumbnail_destination(hwnd: HWND, thumbnail: isize) -> Result<()> {
        let mut client = RECT::default();
        GetClientRect(hwnd, &mut client)?;
        let width = (client.right - client.left).max(1);
        let height = (client.bottom - client.top).max(1);
        let (src_w, src_h) = match DwmQueryThumbnailSourceSize(thumbnail) {
            Ok(size) if size.cx > 0 && size.cy > 0 => (size.cx, size.cy),
            _ => (0, 0),
        };
        let (left, top, right, bottom) = compute_aspect_fit_rect(width, height, src_w, src_h);
        let properties = DWM_THUMBNAIL_PROPERTIES {
            dwFlags: DWM_TNP_RECTDESTINATION
                | DWM_TNP_VISIBLE
                | DWM_TNP_OPACITY
                | DWM_TNP_SOURCECLIENTAREAONLY,
            rcDestination: RECT {
                left,
                top,
                right,
                bottom,
            },
            rcSource: RECT::default(),
            opacity: 255,
            fVisible: BOOL(1),
            fSourceClientAreaOnly: BOOL(1),
        };
        DwmUpdateThumbnailProperties(thumbnail, &properties)?;
        Ok(())
    }

    struct RetargetRequest {
        source_hwnd: isize,
        thumbnail: isize,
        ok: bool,
        error: Option<String>,
    }

    unsafe extern "system" fn pip_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_SIZE => {
                let thumbnail =
                    PIP_CTX.with(|cell| cell.borrow().as_ref().map(|ctx| ctx.thumbnail));
                if let Some(thumbnail) = thumbnail {
                    let _ = update_thumbnail_destination(hwnd, thumbnail);
                }
                LRESULT(0)
            }
            WM_PIP_RETARGET => {
                let request_ptr = lparam.0 as *mut RetargetRequest;
                if request_ptr.is_null() {
                    return LRESULT(1);
                }
                let request = &mut *request_ptr;
                let result = PIP_CTX.with(|cell| -> Result<(), String> {
                    let mut borrowed = cell.borrow_mut();
                    let context = borrowed
                        .as_mut()
                        .ok_or_else(|| "PiP window context is not initialized".to_string())?;
                    let source = hwnd_from_isize(request.source_hwnd);
                    if !IsWindow(source).as_bool() {
                        return Err(format!(
                            "source window handle {:#x} is not a valid window",
                            request.source_hwnd
                        ));
                    }
                    if context.source_hwnd == request.source_hwnd {
                        update_thumbnail_destination(hwnd, context.thumbnail)
                            .map_err(|err| format!("failed to update PiP thumbnail: {err}"))?;
                        request.thumbnail = context.thumbnail;
                        return Ok(());
                    }
                    let thumbnail = DwmRegisterThumbnail(hwnd, source)
                        .map_err(|err| format!("DwmRegisterThumbnail failed: {err}"))?;
                    if let Err(err) = update_thumbnail_destination(hwnd, thumbnail) {
                        let _ = DwmUnregisterThumbnail(thumbnail);
                        return Err(format!("failed to update PiP thumbnail: {err}"));
                    }
                    let previous_thumbnail = context.thumbnail;
                    context.thumbnail = thumbnail;
                    context.source_hwnd = request.source_hwnd;
                    let _ = DwmUnregisterThumbnail(previous_thumbnail);
                    request.thumbnail = context.thumbnail;
                    Ok(())
                });
                match result {
                    Ok(()) => {
                        request.ok = true;
                        request.error = None;
                        LRESULT(0)
                    }
                    Err(err) => {
                        request.ok = false;
                        request.error = Some(err);
                        LRESULT(1)
                    }
                }
            }
            WM_CLOSE => {
                let _ = DestroyWindow(hwnd);
                LRESULT(0)
            }
            WM_DESTROY => {
                PIP_CTX.with(|cell| {
                    if let Some(context) = cell.borrow_mut().take() {
                        let _ = DwmUnregisterThumbnail(context.thumbnail);
                    }
                });
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn set_pip_title(hwnd: HWND, title: &str) -> Result<()> {
        let title_wide = wide_null(title);
        unsafe {
            SetWindowTextW(hwnd, PCWSTR(title_wide.as_ptr()))?;
        }
        Ok(())
    }

    fn read_window_title_text(hwnd: isize) -> Option<String> {
        if hwnd == 0 {
            return None;
        }
        let target = hwnd_from_isize(hwnd);
        unsafe {
            if !IsWindow(target).as_bool() {
                return None;
            }
            let len = GetWindowTextLengthW(target);
            let mut buffer = vec![0u16; len.max(0) as usize + 1];
            let copied = GetWindowTextW(target, &mut buffer);
            if copied <= 0 {
                return None;
            }
            let title = String::from_utf16_lossy(&buffer[..copied as usize]);
            let trimmed = title.trim();
            if trimmed.is_empty() || trimmed.chars().all(|c| c.is_ascii_digit()) {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }

    fn place_pip_window(hwnd: HWND, width: i32, height: i32) {
        let (x, y, w, h) = compute_pip_rect(width, height);
        unsafe {
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
        }
    }

    fn create_pip_window(
        source_hwnd: isize,
        title: &str,
        width: i32,
        height: i32,
    ) -> Result<(HWND, isize)> {
        let source = hwnd_from_isize(source_hwnd);
        unsafe {
            if !IsWindow(source).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
            let hinstance: HINSTANCE = GetModuleHandleW(None)?.into();
            let cursor = LoadCursorW(None, IDC_ARROW)?;
            let window_class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(pip_wnd_proc),
                hInstance: hinstance,
                hCursor: cursor,
                hbrBackground: HBRUSH((5 + 1) as isize as *mut _),
                lpszClassName: w!("FreefallPiPClass"),
                ..Default::default()
            };
            let atom = RegisterClassExW(&window_class);
            if atom == 0 {
                let err = GetLastError();
                if err != ERROR_CLASS_ALREADY_EXISTS {
                    bail!("RegisterClassExW failed: {err:?}");
                }
            }

            let (x, y, w, h) = compute_pip_rect(width, height);
            let title_wide = wide_null(title);
            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("FreefallPiPClass"),
                PCWSTR(title_wide.as_ptr()),
                WS_OVERLAPPEDWINDOW,
                x,
                y,
                w,
                h,
                None,
                None,
                hinstance,
                None,
            )?;

            let thumbnail = match DwmRegisterThumbnail(hwnd, source) {
                Ok(thumbnail) => thumbnail,
                Err(err) => {
                    let _ = DestroyWindow(hwnd);
                    return Err(anyhow!("DwmRegisterThumbnail failed: {err}"));
                }
            };
            PIP_CTX.with(|cell| {
                *cell.borrow_mut() = Some(PipWindowContext {
                    thumbnail,
                    source_hwnd,
                });
            });
            if let Err(err) = update_thumbnail_destination(hwnd, thumbnail) {
                PIP_CTX.with(|cell| {
                    let _ = cell.borrow_mut().take();
                });
                let _ = DwmUnregisterThumbnail(thumbnail);
                let _ = DestroyWindow(hwnd);
                return Err(err);
            }

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            Ok((hwnd, thumbnail))
        }
    }

    fn pip_thread_main(
        source_hwnd: isize,
        title: String,
        width: i32,
        height: i32,
        init_tx: SyncSender<Result<(isize, isize)>>,
    ) {
        match create_pip_window(source_hwnd, &title, width, height) {
            Ok((hwnd, thumbnail)) => {
                if init_tx.send(Ok((hwnd.0 as isize, thumbnail))).is_err() {
                    unsafe {
                        let _ = DestroyWindow(hwnd);
                    }
                    return;
                }
                unsafe {
                    let mut message = MSG::default();
                    while GetMessageW(&mut message, None, 0, 0).as_bool() {
                        let _ = TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                }
                PIP_CTX.with(|cell| {
                    if let Some(context) = cell.borrow_mut().take() {
                        let _ = unsafe { DwmUnregisterThumbnail(context.thumbnail) };
                    }
                });
                let mut runtime = lock_runtime();
                runtime.open = false;
                runtime.window_hwnd = None;
                runtime.source_hwnd = None;
                runtime.thumbnail = None;
            }
            Err(err) => {
                let _ = init_tx.send(Err(err));
            }
        }
    }

    pub fn open_pip(source_hwnd: isize, title: &str, width: i32, height: i32) -> Result<()> {
        if source_hwnd == 0 {
            bail!("invalid PiP source window handle");
        }
        let source = hwnd_from_isize(source_hwnd);
        unsafe {
            if !IsWindow(source).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
        }

        let _api = api_lock();
        let title = normalized_title(title);

        let existing = {
            let runtime = lock_runtime();
            match (runtime.open, runtime.window_hwnd) {
                (true, Some(hwnd)) if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } => {
                    Some((hwnd, runtime.source_hwnd))
                }
                _ => None,
            }
        };
        if let Some((hwnd, current_source)) = existing {
            if current_source != Some(source_hwnd) {
                retarget_pip_impl(source_hwnd)?;
            }
            let target = hwnd_from_isize(hwnd);
            let _ = set_pip_title(target, &title);
            place_pip_window(target, width, height);
            return Ok(());
        }

        let stale_thread = {
            let mut runtime = lock_runtime();
            runtime.open = false;
            runtime.window_hwnd = None;
            runtime.source_hwnd = None;
            runtime.thumbnail = None;
            runtime.thread.take()
        };
        if let Some(handle) = stale_thread {
            let _ = handle.join();
        }

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(isize, isize)>>(1);
        let thread_title = title.clone();
        let handle = thread::Builder::new()
            .name("freefall-pip-window".to_string())
            .spawn(move || {
                pip_thread_main(source_hwnd, thread_title, width, height, init_tx);
            })
            .context("failed to spawn freefall-pip-window thread")?;

        let init = match init_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(result) => result,
            Err(err) => {
                let _ = handle;
                bail!("timed out waiting for PiP window initialization: {err}");
            }
        };
        match init {
            Ok((hwnd, thumbnail)) => {
                let mut runtime = lock_runtime();
                runtime.open = true;
                runtime.source_hwnd = Some(source_hwnd);
                runtime.window_hwnd = Some(hwnd);
                runtime.thumbnail = Some(thumbnail);
                runtime.thread = Some(handle);
                Ok(())
            }
            Err(err) => {
                let _ = handle.join();
                Err(err)
            }
        }
    }

    fn retarget_pip_impl(source_hwnd: isize) -> Result<()> {
        if source_hwnd == 0 {
            bail!("invalid PiP source window handle");
        }
        let hwnd = {
            let runtime = lock_runtime();
            if !runtime.open {
                bail!("PiP window is not open");
            }
            runtime
                .window_hwnd
                .ok_or_else(|| anyhow!("PiP window handle is not available"))?
        };
        let target = hwnd_from_isize(hwnd);
        unsafe {
            if !IsWindow(target).as_bool() {
                bail!("PiP window is no longer valid");
            }
            if !IsWindow(hwnd_from_isize(source_hwnd)).as_bool() {
                bail!("source window handle {source_hwnd:#x} is not a valid window");
            }
        }

        let mut request = RetargetRequest {
            source_hwnd,
            thumbnail: 0,
            ok: false,
            error: None,
        };
        unsafe {
            let _ = SendMessageW(
                target,
                WM_PIP_RETARGET,
                WPARAM(0),
                LPARAM((&mut request as *mut RetargetRequest) as isize),
            );
        }
        if !request.ok {
            if let Some(err) = request.error {
                bail!("{err}");
            }
            bail!("failed to retarget PiP thumbnail");
        }
        let mut runtime = lock_runtime();
        if runtime.open && runtime.window_hwnd == Some(hwnd) {
            runtime.source_hwnd = Some(source_hwnd);
            if request.thumbnail != 0 {
                runtime.thumbnail = Some(request.thumbnail);
            }
        }
        drop(runtime);
        let title = read_window_title_text(source_hwnd)
            .map(|title| format!("Freefall PiP · {title}"))
            .unwrap_or_else(|| "Freefall PiP".to_string());
        let _ = set_pip_title(target, &title);
        Ok(())
    }

    pub fn retarget_pip(source_hwnd: isize) -> Result<()> {
        let _api = api_lock();
        retarget_pip_impl(source_hwnd)
    }

    pub fn close_pip() -> Result<()> {
        let _api = api_lock();
        let (window_hwnd, thread_handle) = {
            let mut runtime = lock_runtime();
            let hwnd = runtime.window_hwnd.take();
            let handle = runtime.thread.take();
            runtime.open = false;
            runtime.source_hwnd = None;
            runtime.thumbnail = None;
            (hwnd, handle)
        };
        if let Some(hwnd) = window_hwnd {
            let target = hwnd_from_isize(hwnd);
            unsafe {
                if IsWindow(target).as_bool()
                    && PostMessageW(target, WM_CLOSE, WPARAM(0), LPARAM(0)).is_err()
                {
                    let _ = SendMessageW(target, WM_CLOSE, WPARAM(0), LPARAM(0));
                }
            }
        }
        if let Some(handle) = thread_handle {
            if handle.join().is_err() {
                bail!("freefall-pip-window thread panicked");
            }
        }
        Ok(())
    }

    pub fn is_pip_open() -> bool {
        let runtime = lock_runtime();
        if !runtime.open {
            return false;
        }
        match runtime.window_hwnd {
            Some(hwnd) => unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() },
            None => false,
        }
    }

    pub fn active_source_hwnd() -> Option<isize> {
        let runtime = lock_runtime();
        if !runtime.open {
            return None;
        }
        let hwnd = runtime.window_hwnd?;
        if !unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } {
            return None;
        }
        runtime.source_hwnd
    }

    pub fn active_pip_hwnd() -> Option<isize> {
        let runtime = lock_runtime();
        if !runtime.open {
            return None;
        }
        let hwnd = runtime.window_hwnd?;
        if unsafe { IsWindow(hwnd_from_isize(hwnd)).as_bool() } {
            Some(hwnd)
        } else {
            None
        }
    }

    pub fn query_source_size() -> Option<(i32, i32)> {
        let thumbnail = {
            let runtime = lock_runtime();
            if !runtime.open {
                return None;
            }
            runtime.thumbnail?
        };
        unsafe {
            DwmQueryThumbnailSourceSize(thumbnail)
                .ok()
                .map(|size| (size.cx, size.cy))
                .filter(|(width, height)| *width > 0 && *height > 0)
        }
    }

    pub fn dwm_pip_supported() -> bool {
        unsafe {
            DwmIsCompositionEnabled()
                .map(|enabled| enabled.as_bool())
                .unwrap_or(false)
        }
    }
}

#[cfg(windows)]
pub use win_impl::{
    active_pip_hwnd, active_source_hwnd, close_pip, dwm_pip_supported, is_pip_open, open_pip,
    query_source_size, retarget_pip,
};

#[cfg(not(windows))]
pub use stub_impl::{
    active_pip_hwnd, active_source_hwnd, close_pip, dwm_pip_supported, is_pip_open, open_pip,
    query_source_size, retarget_pip,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_fit_letterboxes_landscape_source_in_square_client() {
        assert_eq!(
            compute_aspect_fit_rect(100, 100, 200, 100),
            (0, 25, 100, 75)
        );
    }

    #[test]
    fn aspect_fit_pillarboxes_portrait_source_in_landscape_client() {
        assert_eq!(
            compute_aspect_fit_rect(200, 100, 50, 100),
            (75, 0, 125, 100)
        );
    }

    #[test]
    fn aspect_fit_exact_match_uses_full_client() {
        assert_eq!(
            compute_aspect_fit_rect(1920, 1080, 1920, 1080),
            (0, 0, 1920, 1080)
        );
        assert_eq!(
            compute_aspect_fit_rect(480, 270, 1920, 1080),
            (0, 0, 480, 270)
        );
    }

    #[test]
    fn aspect_fit_falls_back_to_full_client_for_invalid_source_size() {
        assert_eq!(
            compute_aspect_fit_rect(640, 480, 0, 0),
            (0, 0, 640, 480)
        );
        assert_eq!(
            compute_aspect_fit_rect(640, 480, 1280, 0),
            (0, 0, 640, 480)
        );
        assert_eq!(
            compute_aspect_fit_rect(640, 480, -1, 720),
            (0, 0, 640, 480)
        );
    }

    #[test]
    fn aspect_fit_keeps_odd_centers_within_client_bounds() {
        let (left, top, right, bottom) = compute_aspect_fit_rect(301, 200, 1000, 500);
        assert!(left >= 0 && top >= 0);
        assert!(right <= 301 && bottom <= 200);
        assert!(right - left > 0 && bottom - top > 0);
        assert!((left - (301 - right)).abs() <= 1);
        assert!((top - (200 - bottom)).abs() <= 1);
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_pip_queries_return_none() {
        assert_eq!(active_pip_hwnd(), None);
        assert_eq!(query_source_size(), None);
    }
}
