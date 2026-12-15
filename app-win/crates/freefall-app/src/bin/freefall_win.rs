#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
mod win_gui {
    use std::cell::RefCell;
    use std::ffi::OsString;
    use std::net::TcpStream;
    use std::os::windows::ffi::OsStringExt;
    use std::process::Child;
    use std::time::{Duration, Instant};

    use freefall_app::{
        read_all_credential_statuses, run_client_session, spawn_brain_process, SessionRunConfig,
        UiBridgeEvent, UiCommand, KNOWN_CREDENTIAL_KEYS,
    };
    use freefall_core::safety::PendingConfirm;
    use freefall_core::traits::CredentialStore;
    use freefall_win_sys::dpi::ensure_per_monitor_dpi_aware;
    use freefall_win_sys::window_find::list_visible_windows;
    use freefall_win_sys::WinCredentialStore;
    use tokio::sync::mpsc;
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, CreatePen, CreateSolidBrush, DeleteObject, DrawTextW, EndPaint, FillRect,
        InvalidateRect, Polygon, SelectObject, SetBkMode, SetTextColor, DT_CENTER, DT_SINGLELINE,
        DT_VCENTER, HBRUSH, HGDIOBJ, PAINTSTRUCT, PS_SOLID, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        RegisterHotKey, UnregisterHotKey, MOD_CONTROL, VK_SPACE,
    };
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow,
        DispatchMessageW, GetCursorPos, GetMessageW, GetSystemMetrics, GetWindowTextLengthW,
        GetWindowTextW, LoadCursorW, LoadIconW, PostQuitMessage, RegisterClassExW, SendMessageW,
        SetForegroundWindow, SetLayeredWindowAttributes, SetTimer, SetWindowPos, SetWindowTextW,
        ShowWindow, TrackPopupMenu, TranslateMessage, BS_AUTOCHECKBOX, CBS_DROPDOWNLIST,
        CREATESTRUCTW, CW_USEDEFAULT, ES_AUTOHSCROLL, ES_AUTOVSCROLL, ES_MULTILINE, ES_PASSWORD,
        ES_READONLY, HMENU, HWND_TOPMOST, IDC_ARROW, IDI_APPLICATION, LWA_ALPHA, LWA_COLORKEY,
        MF_STRING, MSG, SM_CXSCREEN, SWP_NOACTIVATE, SWP_NOSIZE, SWP_SHOWWINDOW, SW_HIDE,
        SW_SHOW, SW_SHOWNOACTIVATE, TPM_BOTTOMALIGN, TPM_LEFTALIGN, WINDOW_STYLE, WM_APP,
        WM_CLOSE, WM_COMMAND, WM_DESTROY, WM_HOTKEY, WM_PAINT, WM_RBUTTONUP, WM_TIMER,
        WNDCLASSEXW, WS_BORDER, WS_CAPTION, WS_CHILD, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX, WS_OVERLAPPED,
        WS_POPUP, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
    };

    const WM_TRAY: u32 = WM_APP + 1;
    const TIMER_UI_POLL: usize = 1;
    const HOTKEY_TOGGLE_PANEL: i32 = 1;
    const EM_SETSEL_MSG: u32 = 0x00B1;

    const ID_MODE_COMBO: usize = 101;
    const ID_DRIVE_CONSENT: usize = 102;
    const ID_KEEP_AWAKE: usize = 103;
    const ID_TARGET_COMBO: usize = 104;
    const ID_REFRESH_APPS: usize = 105;
    const ID_PROVIDER_EDIT: usize = 106;
    const ID_CONNECT_BTN: usize = 107;
    const ID_CREDS_BTN: usize = 108;
    const ID_PROMPT_EDIT: usize = 109;
    const ID_SEND_BTN: usize = 110;
    const ID_STOP_BTN: usize = 111;
    const ID_LOG_EDIT: usize = 112;

    const ID_CONFIRM_APPROVE: usize = 201;
    const ID_CONFIRM_DENY: usize = 202;
    const ID_CONFIRM_TEXT: usize = 203;

    const ID_CRED_SAVE: usize = 301;
    const ID_CRED_CLOSE: usize = 302;
    const ID_CRED_FIRST_EDIT: usize = 320;

    const ID_TRAY_SHOW: usize = 401;
    const ID_TRAY_STOP: usize = 402;
    const ID_TRAY_CREDS: usize = 403;
    const ID_TRAY_EXIT: usize = 404;

    const BM_GETCHECK_MSG: u32 = 0x00F0;
    const BM_SETCHECK_MSG: u32 = 0x00F1;
    const CB_ADDSTRING_MSG: u32 = 0x0143;
    const CB_RESETCONTENT_MSG: u32 = 0x014B;
    const CB_SETCURSEL_MSG: u32 = 0x014E;
    const CB_GETCURSEL_MSG: u32 = 0x0147;
    const BST_CHECKED_VAL: usize = 1;

    struct PanelControls {
        #[allow(dead_code)]
        panel: HWND,
        hud: Option<HWND>,
        ghost: Option<HWND>,
        confirm_win: HWND,
        confirm_label: HWND,
        creds_win: Option<HWND>,
        mode_combo: HWND,
        drive_consent: HWND,
        keep_awake: HWND,
        target_combo: HWND,
        provider_edit: HWND,
        connect_btn: HWND,
        prompt_edit: HWND,
        log_edit: HWND,
    }

    struct GuiRuntime {
        controls: PanelControls,
        rt: tokio::runtime::Runtime,
        ui_rx: mpsc::UnboundedReceiver<UiBridgeEvent>,
        ui_tx: mpsc::UnboundedSender<UiBridgeEvent>,
        cmd_tx: Option<mpsc::UnboundedSender<UiCommand>>,
        brain_child: Option<Child>,
        target_choices: Vec<Option<String>>,
        hud_label: String,
        hud_metrics: String,
        ghost_hide_at: Option<Instant>,
        pending_confirm: Option<PendingConfirm>,
        logs: String,
        cred_edits: Vec<HWND>,
    }

    thread_local! {
        static STATE: RefCell<Option<GuiRuntime>> = const { RefCell::new(None) };
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn get_window_string(hwnd: HWND) -> String {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len + 1) as usize];
        let copied = GetWindowTextW(hwnd, &mut buf);
        OsString::from_wide(&buf[..copied.max(0) as usize])
            .to_string_lossy()
            .into_owned()
    }

    unsafe fn set_window_string(hwnd: HWND, text: &str) {
        let w = to_wide(text);
        let _ = SetWindowTextW(hwnd, PCWSTR(w.as_ptr()));
    }

    unsafe fn append_log(state: &mut GuiRuntime, line: &str) {
        if state.logs.len() > 16_000 {
            let cut = state.logs.len() - 8_000;
            state.logs.drain(..cut);
        }
        if !state.logs.is_empty() {
            state.logs.push_str("\r\n");
        }
        state.logs.push_str(line);
        set_window_string(state.controls.log_edit, &state.logs);
        let n = state.logs.len();
        SendMessageW(state.controls.log_edit, EM_SETSEL_MSG, WPARAM(n), LPARAM(n as isize));
    }

    unsafe fn populate_targets(state: &mut GuiRuntime) {
        SendMessageW(state.controls.target_combo, CB_RESETCONTENT_MSG, WPARAM(0), LPARAM(0));
        state.target_choices.clear();

        let none_w = to_wide("(Full Display - Drive / Dry-Run)");
        SendMessageW(
            state.controls.target_combo,
            CB_ADDSTRING_MSG,
            WPARAM(0),
            LPARAM(none_w.as_ptr() as isize),
        );
        state.target_choices.push(None);

        if let Ok(wins) = list_visible_windows() {
            for w in wins.into_iter().take(40) {
                let label = if w.exe.is_empty() {
                    w.title.clone()
                } else if w.title.is_empty() {
                    w.exe.clone()
                } else {
                    format!("{} — {}", w.exe, w.title)
                };
                let choice = if w.exe.is_empty() { w.title } else { w.exe };
                let lw = to_wide(&label);
                SendMessageW(
                    state.controls.target_combo,
                    CB_ADDSTRING_MSG,
                    WPARAM(0),
                    LPARAM(lw.as_ptr() as isize),
                );
                state.target_choices.push(Some(choice));
            }
        }
        SendMessageW(state.controls.target_combo, CB_SETCURSEL_MSG, WPARAM(0), LPARAM(0));
    }

    unsafe fn start_or_stop_session(state: &mut GuiRuntime) {
        if let Some(tx) = state.cmd_tx.take() {
            let _ = tx.send(UiCommand::Disconnect);
            if let Some(mut child) = state.brain_child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            set_window_string(state.controls.connect_btn, "Start Brain + Connect");
            state.hud_label = "Paused".into();
            state.hud_metrics.clear();
            if let Some(hud) = state.controls.hud {
                let _ = InvalidateRect(hud, None, true);
            }
            if let Some(ghost) = state.controls.ghost {
                let _ = ShowWindow(ghost, SW_HIDE);
            }
            append_log(state, "Disconnected session and stopped Brain.");
            return;
        }

        let mode_idx = SendMessageW(state.controls.mode_combo, CB_GETCURSEL_MSG, WPARAM(0), LPARAM(0)).0;
        let mode = match mode_idx {
            1 => "background",
            2 => "drive",
            _ => "dry-run",
        }
        .to_string();
        let drive_consent =
            SendMessageW(state.controls.drive_consent, BM_GETCHECK_MSG, WPARAM(0), LPARAM(0)).0
                as usize
                == BST_CHECKED_VAL;
        let keep_awake =
            SendMessageW(state.controls.keep_awake, BM_GETCHECK_MSG, WPARAM(0), LPARAM(0)).0
                as usize
                == BST_CHECKED_VAL;
        let target_idx =
            SendMessageW(state.controls.target_combo, CB_GETCURSEL_MSG, WPARAM(0), LPARAM(0)).0
                as usize;
        let target_app = state.target_choices.get(target_idx).cloned().flatten();
        let provider = get_window_string(state.controls.provider_edit);
        let provider = if provider.trim().is_empty() {
            "fake:demo".to_string()
        } else {
            provider.trim().to_string()
        };

        let store = WinCredentialStore::default();
        let brain_running = TcpStream::connect_timeout(
            &"127.0.0.1:8765".parse().unwrap(),
            Duration::from_millis(120),
        )
        .is_ok();
        if !brain_running {
            match spawn_brain_process(8765, &provider, "local", None, None, &store) {
                Ok(child) => {
                    state.brain_child = Some(child);
                    append_log(state, &format!("Started Freefall Brain (provider={provider}) on 127.0.0.1:8765"));
                    std::thread::sleep(Duration::from_millis(650));
                }
                Err(e) => {
                    append_log(state, &format!("Warning: could not auto-launch Brain: {e}"));
                }
            }
        }

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        state.cmd_tx = Some(cmd_tx);
        let ui_tx = state.ui_tx.clone();
        let max_edge = std::env::var("FREEFALL_MAX_EDGE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|v| (v > 0).then_some(v))
            .unwrap_or(Some(1366));
        let cfg = SessionRunConfig {
            url: "ws://127.0.0.1:8765/v1/session".into(),
            mode,
            drive_consent,
            target_app,
            keep_awake,
            fps: 4.0,
            max_edge,
            initial_text: None,
        };
        state.rt.spawn(async move {
            if let Err(e) = run_client_session(cfg, ui_tx.clone(), cmd_rx).await {
                let _ = ui_tx.send(UiBridgeEvent::Error(format!("{e:#}")));
                let _ = ui_tx.send(UiBridgeEvent::Disconnected);
            }
        });
        set_window_string(state.controls.connect_btn, "Disconnect");
    }

    unsafe fn open_credentials_window(hinstance: HINSTANCE) {
        let existing = STATE.with(|cell| cell.borrow().as_ref().and_then(|s| s.controls.creds_win));
        if let Some(hwnd) = existing {
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            return;
        }
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST,
            w!("FreefallCredsClass"),
            w!("Freefall Credentials (Windows Credential Manager)"),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            480,
            340,
            None,
            None,
            hinstance,
            None,
        )
        .expect("create credentials window");
        STATE.with(|cell| {
            if let Some(state) = cell.borrow_mut().as_mut() {
                state.controls.creds_win = Some(hwnd);
                state.cred_edits.clear();
                let statuses = read_all_credential_statuses();
                let mut y = 16;
                for (idx, (key, present)) in statuses.iter().take(6).enumerate() {
                    let lbl = format!("{} [{}]:", key, if *present { "saved" } else { "empty" });
                    let lw = to_wide(&lbl);
                    let _ = CreateWindowExW(
                        Default::default(),
                        w!("STATIC"),
                        PCWSTR(lw.as_ptr()),
                        WS_CHILD | WS_VISIBLE,
                        16,
                        y + 4,
                        215,
                        20,
                        hwnd,
                        None,
                        hinstance,
                        None,
                    );
                    let edit = CreateWindowExW(
                        Default::default(),
                        w!("EDIT"),
                        w!(""),
                        WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | WINDOW_STYLE((ES_PASSWORD | ES_AUTOHSCROLL) as u32),
                        236,
                        y,
                        215,
                        24,
                        hwnd,
                        HMENU((ID_CRED_FIRST_EDIT + idx) as isize as *mut _),
                        hinstance,
                        None,
                    )
                    .unwrap();
                    state.cred_edits.push(edit);
                    y += 34;
                }
                let _ = CreateWindowExW(
                    Default::default(),
                    w!("BUTTON"),
                    w!("Save Non-Empty to CredMan"),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                    16,
                    245,
                    220,
                    30,
                    hwnd,
                    HMENU(ID_CRED_SAVE as isize as *mut _),
                    hinstance,
                    None,
                );
                let _ = CreateWindowExW(
                    Default::default(),
                    w!("BUTTON"),
                    w!("Close"),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                    360,
                    245,
                    90,
                    30,
                    hwnd,
                    HMENU(ID_CRED_CLOSE as isize as *mut _),
                    hinstance,
                    None,
                );
            }
        });
    }

    unsafe extern "system" fn panel_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_HOTKEY => {
                if wparam.0 as i32 == HOTKEY_TOGGLE_PANEL {
                    let _ = ShowWindow(hwnd, SW_SHOW);
                    let _ = SetForegroundWindow(hwnd);
                }
                LRESULT(0)
            }
            WM_TIMER => {
                let mut events = Vec::new();
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            while let Ok(ev) = state.ui_rx.try_recv() {
                                events.push(ev);
                            }
                        }
                    }
                });
                STATE.with(|cell| {
                    if let Ok(mut guard) = cell.try_borrow_mut() {
                        if let Some(state) = guard.as_mut() {
                            if let Some(hide_at) = state.ghost_hide_at {
                                if Instant::now() >= hide_at {
                                    state.ghost_hide_at = None;
                                    if let Some(ghost) = state.controls.ghost {
                                        let _ = ShowWindow(ghost, SW_HIDE);
                                    }
                                }
                            }
                        }
                    }
                });
                if !events.is_empty() {
                    STATE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut() {
                            if let Some(state) = guard.as_mut() {
                                for ev in events {
                                    match ev {
                                        UiBridgeEvent::Connected { session_id, provider } => {
                                            state.hud_label = "Listening".into();
                                            if let Some(hud) = state.controls.hud {
                                                let _ = InvalidateRect(hud, None, true);
                                            }
                                            append_log(state, &format!("Connected ({session_id}, {provider})"));
                                        }
                                        UiBridgeEvent::Label(lbl) => {
                                            if state.hud_label != lbl {
                                                state.hud_label = lbl;
                                                if let Some(hud) = state.controls.hud {
                                                    let _ = InvalidateRect(hud, None, true);
                                                }
                                            }
                                        }
                                        UiBridgeEvent::Metrics(m) => {
                                            if state.hud_metrics != m {
                                                state.hud_metrics = m;
                                                if let Some(hud) = state.controls.hud {
                                                    let _ = InvalidateRect(hud, None, true);
                                                }
                                            }
                                        }
                                        UiBridgeEvent::GhostCursor { x, y, ttl_ms } => {
                                            if let Some(ghost) = state.controls.ghost {
                                                let _ = SetWindowPos(
                                                    ghost,
                                                    HWND_TOPMOST,
                                                    x - 2,
                                                    y - 2,
                                                    32,
                                                    32,
                                                    SWP_NOACTIVATE | SWP_NOSIZE | SWP_SHOWWINDOW,
                                                );
                                                state.ghost_hide_at = Some(
                                                    Instant::now() + Duration::from_millis(ttl_ms.max(150)),
                                                );
                                            }
                                        }
                                        UiBridgeEvent::Say(txt) => append_log(state, &format!("Agent: {txt}")),
                                        UiBridgeEvent::InkRect { rect, ttl_ms } => {
                                            append_log(state, &format!("Inspect box {rect:?} ({ttl_ms}ms)"));
                                        }
                                        UiBridgeEvent::Confirm(pending) => {
                                            let text = format!("{}: {}", pending.cmd_id, pending.summary);
                                            set_window_string(state.controls.confirm_label, &text);
                                            state.pending_confirm = Some(pending);
                                            let _ = ShowWindow(state.controls.confirm_win, SW_SHOW);
                                            let _ = SetForegroundWindow(state.controls.confirm_win);
                                        }
                                        UiBridgeEvent::Log(line) => append_log(state, &line),
                                        UiBridgeEvent::Error(err) => append_log(state, &format!("ERROR: {err}")),
                                        UiBridgeEvent::Disconnected => {
                                            state.cmd_tx = None;
                                            state.hud_label = "Paused".into();
                                            state.hud_metrics.clear();
                                            state.ghost_hide_at = None;
                                            if let Some(hud) = state.controls.hud {
                                                let _ = InvalidateRect(hud, None, true);
                                            }
                                            if let Some(ghost) = state.controls.ghost {
                                                let _ = ShowWindow(ghost, SW_HIDE);
                                            }
                                            set_window_string(state.controls.connect_btn, "Start Brain + Connect");
                                            append_log(state, "Session disconnected.");
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
                LRESULT(0)
            }
            WM_TRAY => {
                if lparam.0 as u32 == WM_RBUTTONUP {
                    let mut pt = POINT::default();
                    let _ = GetCursorPos(&mut pt);
                    if let Ok(menu) = CreatePopupMenu() {
                        let _ = AppendMenuW(menu, MF_STRING, ID_TRAY_SHOW, w!("Show Control Panel"));
                        let _ = AppendMenuW(menu, MF_STRING, ID_TRAY_STOP, w!("Stop Active Task (Esc)"));
                        let _ = AppendMenuW(menu, MF_STRING, ID_TRAY_CREDS, w!("Credentials..."));
                        let _ = AppendMenuW(menu, MF_STRING, ID_TRAY_EXIT, w!("Exit Freefall"));
                        let _ = SetForegroundWindow(hwnd);
                        let _ = TrackPopupMenu(
                            menu,
                            TPM_LEFTALIGN | TPM_BOTTOMALIGN,
                            pt.x,
                            pt.y,
                            0,
                            hwnd,
                            None,
                        );
                        let _ = DestroyMenu(menu);
                    }
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                let id = wparam.0 & 0xFFFF;
                match id {
                    ID_REFRESH_APPS => {
                        STATE.with(|c| {
                            if let Some(s) = c.borrow_mut().as_mut() {
                                populate_targets(s);
                            }
                        });
                    }
                    ID_CONNECT_BTN => {
                        STATE.with(|c| {
                            if let Some(s) = c.borrow_mut().as_mut() {
                                start_or_stop_session(s);
                            }
                        });
                    }
                    ID_CREDS_BTN | ID_TRAY_CREDS => {
                        let hinst: HINSTANCE = GetModuleHandleW(None).unwrap().into();
                        open_credentials_window(hinst);
                    }
                    ID_SEND_BTN => {
                        STATE.with(|c| {
                            if let Some(s) = c.borrow_mut().as_mut() {
                                let prompt = get_window_string(s.controls.prompt_edit);
                                if !prompt.trim().is_empty() {
                                    if let Some(tx) = s.cmd_tx.as_ref() {
                                        let _ = tx.send(UiCommand::SendPrompt(prompt.trim().to_string()));
                                        append_log(s, &format!("You: {}", prompt.trim()));
                                    } else {
                                        append_log(s, "Connect to Brain first before sending tasks.");
                                    }
                                }
                            }
                        });
                    }
                    ID_STOP_BTN | ID_TRAY_STOP => {
                        STATE.with(|c| {
                            if let Some(s) = c.borrow_mut().as_mut() {
                                if let Some(tx) = s.cmd_tx.as_ref() {
                                    let _ = tx.send(UiCommand::StopTask);
                                }
                            }
                        });
                    }
                    ID_TRAY_SHOW => {
                        let _ = ShowWindow(hwnd, SW_SHOW);
                        let _ = SetForegroundWindow(hwnd);
                    }
                    ID_TRAY_EXIT => {
                        let _ = DestroyWindow(hwnd);
                    }
                    _ => {}
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                LRESULT(0)
            }
            WM_DESTROY => {
                let _ = UnregisterHotKey(hwnd, HOTKEY_TOGGLE_PANEL);
                let mut nid = NOTIFYICONDATAW {
                    cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                    hWnd: hwnd,
                    uID: 1,
                    ..Default::default()
                };
                let _ = Shell_NotifyIconW(NIM_DELETE, &mut nid);
                STATE.with(|c| {
                    if let Some(mut s) = c.borrow_mut().take() {
                        if let Some(tx) = s.cmd_tx.take() {
                            let _ = tx.send(UiCommand::Disconnect);
                        }
                        if let Some(mut child) = s.brain_child.take() {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                    }
                });
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn hud_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_PAINT {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let (label, metrics) = STATE.with(|c| {
                c.borrow()
                    .as_ref()
                    .map(|s| (s.hud_label.clone(), s.hud_metrics.clone()))
                    .unwrap_or_else(|| ("Paused".into(), String::new()))
            });
            let bg_color = match label.as_str() {
                "Working" => COLORREF(0x00408816),
                "Thinking" => COLORREF(0x00996614),
                "Waiting for you" => COLORREF(0x001166CC),
                "Listening" => COLORREF(0x00333322),
                _ => COLORREF(0x0024201E),
            };
            let brush: HBRUSH = CreateSolidBrush(bg_color);
            let rect = RECT {
                left: 0,
                top: 0,
                right: 272,
                bottom: 42,
            };
            let _ = FillRect(hdc, &rect, brush);
            let _ = DeleteObject(brush);
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, COLORREF(0x00FFFFFF));
            let text = if metrics.is_empty() {
                format!("Freefall: {label}")
            } else {
                format!("Freefall: {label} | {metrics}")
            };
            let mut wtext = to_wide(&text);
            let mut tr = rect;
            let _ = DrawTextW(hdc, &mut wtext[..text.encode_utf16().count()], &mut tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            let _ = EndPaint(hwnd, &ps);
            return LRESULT(0);
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    unsafe extern "system" fn ghost_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_PAINT {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let bg = CreateSolidBrush(COLORREF(0x00000000));
            let rect = RECT {
                left: 0,
                top: 0,
                right: 32,
                bottom: 32,
            };
            let _ = FillRect(hdc, &rect, bg);
            let _ = DeleteObject(bg);

            // Crisp glowing cyan cursor arrow (RGB(0, 230, 255) -> COLORREF BGR 0x00FFE600)
            let fill = CreateSolidBrush(COLORREF(0x00FFE600));
            let border = CreatePen(PS_SOLID, 2, COLORREF(0x00FFFFFF));
            let old_b = SelectObject(hdc, HGDIOBJ(fill.0));
            let old_p = SelectObject(hdc, HGDIOBJ(border.0));
            let pts = [
                POINT { x: 2, y: 2 },
                POINT { x: 2, y: 24 },
                POINT { x: 8, y: 19 },
                POINT { x: 13, y: 29 },
                POINT { x: 17, y: 27 },
                POINT { x: 12, y: 17 },
                POINT { x: 20, y: 17 },
            ];
            let _ = Polygon(hdc, &pts);
            SelectObject(hdc, old_b);
            SelectObject(hdc, old_p);
            let _ = DeleteObject(fill);
            let _ = DeleteObject(border);
            let _ = EndPaint(hwnd, &ps);
            return LRESULT(0);
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    unsafe extern "system" fn confirm_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = wparam.0 & 0xFFFF;
                if id == ID_CONFIRM_APPROVE || id == ID_CONFIRM_DENY {
                    let approved = id == ID_CONFIRM_APPROVE;
                    STATE.with(|c| {
                        if let Some(s) = c.borrow_mut().as_mut() {
                            if let Some(pending) = s.pending_confirm.take() {
                                if let Some(tx) = s.cmd_tx.as_ref() {
                                    let _ = tx.send(UiCommand::ConfirmReply {
                                        confirm_id: pending.confirm_id,
                                        approved,
                                    });
                                }
                                append_log(s, &format!("Confirm {}: {}", pending.cmd_id, if approved { "APPROVED" } else { "DENIED" }));
                            }
                        }
                    });
                    let _ = ShowWindow(hwnd, SW_HIDE);
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn creds_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_COMMAND => {
                let id = wparam.0 & 0xFFFF;
                if id == ID_CRED_SAVE {
                    STATE.with(|c| {
                        if let Some(s) = c.borrow_mut().as_mut() {
                            let store = WinCredentialStore::default();
                            let mut saved = 0usize;
                            for (idx, edit) in s.cred_edits.iter().enumerate() {
                                if let Some(&key) = KNOWN_CREDENTIAL_KEYS.get(idx) {
                                    let val = get_window_string(*edit);
                                    if !val.trim().is_empty() && store.write_secret(key, val.trim()).is_ok() {
                                        saved += 1;
                                        set_window_string(*edit, "");
                                    }
                                }
                            }
                            append_log(s, &format!("Saved {saved} credential(s) to Windows Credential Manager."));
                        }
                    });
                    let _ = DestroyWindow(hwnd);
                } else if id == ID_CRED_CLOSE {
                    let _ = DestroyWindow(hwnd);
                }
                LRESULT(0)
            }
            WM_DESTROY => {
                STATE.with(|c| {
                    if let Some(s) = c.borrow_mut().as_mut() {
                        s.controls.creds_win = None;
                        s.cred_edits.clear();
                    }
                });
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run() -> anyhow::Result<()> {
        let _ = ensure_per_monitor_dpi_aware();
        unsafe {
            let hinstance: HINSTANCE = GetModuleHandleW(None)?.into();
            let arrow = LoadCursorW(None, IDC_ARROW)?;
            let icon = LoadIconW(None, IDI_APPLICATION)?;

            let register = |name: PCWSTR, proc: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT| {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(proc),
                    hInstance: hinstance,
                    hIcon: icon,
                    hCursor: arrow,
                    hbrBackground: HBRUSH((5 + 1) as isize as *mut _),
                    lpszClassName: name,
                    ..Default::default()
                };
                RegisterClassExW(&wc);
            };
            register(w!("FreefallPanelClass"), panel_wnd_proc);
            register(w!("FreefallHudClass"), hud_wnd_proc);
            register(w!("FreefallGhostClass"), ghost_wnd_proc);
            register(w!("FreefallConfirmClass"), confirm_wnd_proc);
            register(w!("FreefallCredsClass"), creds_wnd_proc);

            let no_hud = std::env::args().any(|a| a == "--no-hud")
                || std::env::var("FREEFALL_NO_HUD").as_deref() == Ok("1");

            let panel = CreateWindowExW(
                Default::default(),
                w!("FreefallPanelClass"),
                w!("Freefall Windows"),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                640,
                520,
                None,
                None,
                hinstance,
                None,
            )?;

            let mode_combo = CreateWindowExW(
                Default::default(),
                w!("COMBOBOX"),
                w!(""),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(CBS_DROPDOWNLIST as u32) | WS_TABSTOP,
                16,
                16,
                160,
                140,
                panel,
                HMENU(ID_MODE_COMBO as isize as *mut _),
                hinstance,
                None,
            )?;
            for m in ["dry-run", "background", "drive"] {
                let mw = to_wide(m);
                SendMessageW(mode_combo, CB_ADDSTRING_MSG, WPARAM(0), LPARAM(mw.as_ptr() as isize));
            }
            SendMessageW(mode_combo, CB_SETCURSEL_MSG, WPARAM(0), LPARAM(0));

            let drive_consent = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Drive Consent"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                190,
                18,
                140,
                24,
                panel,
                HMENU(ID_DRIVE_CONSENT as isize as *mut _),
                hinstance,
                None,
            )?;
            let keep_awake = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Keep Awake"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                340,
                18,
                120,
                24,
                panel,
                HMENU(ID_KEEP_AWAKE as isize as *mut _),
                hinstance,
                None,
            )?;
            SendMessageW(keep_awake, BM_SETCHECK_MSG, WPARAM(BST_CHECKED_VAL), LPARAM(0));

            let target_combo = CreateWindowExW(
                Default::default(),
                w!("COMBOBOX"),
                w!(""),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(CBS_DROPDOWNLIST as u32) | WS_TABSTOP | WS_VSCROLL,
                16,
                52,
                470,
                220,
                panel,
                HMENU(ID_TARGET_COMBO as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Refresh Apps"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                496,
                52,
                114,
                26,
                panel,
                HMENU(ID_REFRESH_APPS as isize as *mut _),
                hinstance,
                None,
            )?;

            let provider_edit = CreateWindowExW(
                Default::default(),
                w!("EDIT"),
                w!("fake:demo"),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                16,
                88,
                320,
                26,
                panel,
                HMENU(ID_PROVIDER_EDIT as isize as *mut _),
                hinstance,
                None,
            )?;
            let connect_btn = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Start Brain + Connect"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                346,
                88,
                156,
                26,
                panel,
                HMENU(ID_CONNECT_BTN as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Credentials..."),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                510,
                88,
                100,
                26,
                panel,
                HMENU(ID_CREDS_BTN as isize as *mut _),
                hinstance,
                None,
            )?;

            let prompt_edit = CreateWindowExW(
                Default::default(),
                w!("EDIT"),
                w!(""),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                16,
                124,
                404,
                28,
                panel,
                HMENU(ID_PROMPT_EDIT as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Send Task"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                428,
                124,
                92,
                28,
                panel,
                HMENU(ID_SEND_BTN as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Stop"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                528,
                124,
                82,
                28,
                panel,
                HMENU(ID_STOP_BTN as isize as *mut _),
                hinstance,
                None,
            )?;

            let log_edit = CreateWindowExW(
                Default::default(),
                w!("EDIT"),
                w!("Freefall Windows ready. Hotkey: Ctrl+Space."),
                WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | WINDOW_STYLE((ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY) as u32),
                16,
                162,
                594,
                305,
                panel,
                HMENU(ID_LOG_EDIT as isize as *mut _),
                hinstance,
                None,
            )?;

            let screen_w = GetSystemMetrics(SM_CXSCREEN).max(640);
            let hud = if no_hud {
                None
            } else {
                let h = CreateWindowExW(
                    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    w!("FreefallHudClass"),
                    w!("Freefall HUD"),
                    WS_POPUP | WS_VISIBLE,
                    screen_w - 290,
                    18,
                    272,
                    42,
                    None,
                    None,
                    hinstance,
                    None,
                )?;
                let _ = SetLayeredWindowAttributes(h, COLORREF(0), 228, LWA_ALPHA);
                let _ = ShowWindow(h, SW_SHOWNOACTIVATE);
                Some(h)
            };
            let ghost = if no_hud {
                None
            } else {
                let g = CreateWindowExW(
                    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    w!("FreefallGhostClass"),
                    w!("Freefall Ghost Cursor"),
                    WS_POPUP,
                    0,
                    0,
                    32,
                    32,
                    None,
                    None,
                    hinstance,
                    None,
                )?;
                let _ = SetLayeredWindowAttributes(g, COLORREF(0), 0, LWA_COLORKEY);
                Some(g)
            };

            let confirm_win = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                w!("FreefallConfirmClass"),
                w!("Freefall Confirmation"),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
                screen_w - 380,
                72,
                360,
                135,
                None,
                None,
                hinstance,
                None,
            )?;
            let confirm_label = CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("Approve action?"),
                WS_CHILD | WS_VISIBLE,
                12,
                10,
                320,
                38,
                confirm_win,
                HMENU(ID_CONFIRM_TEXT as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Approve"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                12,
                58,
                145,
                28,
                confirm_win,
                HMENU(ID_CONFIRM_APPROVE as isize as *mut _),
                hinstance,
                None,
            )?;
            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Deny"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                185,
                58,
                145,
                28,
                confirm_win,
                HMENU(ID_CONFIRM_DENY as isize as *mut _),
                hinstance,
                None,
            )?;

            let mut tip = [0u16; 128];
            let tip_text: Vec<u16> = "Freefall Windows".encode_utf16().collect();
            tip[..tip_text.len()].copy_from_slice(&tip_text);
            let mut nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: panel,
                uID: 1,
                uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
                uCallbackMessage: WM_TRAY,
                hIcon: icon,
                szTip: tip,
                ..Default::default()
            };
            let _ = Shell_NotifyIconW(NIM_ADD, &mut nid);
            let _ = RegisterHotKey(panel, HOTKEY_TOGGLE_PANEL, MOD_CONTROL, VK_SPACE.0 as u32);
            let _ = SetTimer(panel, TIMER_UI_POLL, 60, None);

            let (ui_tx, ui_rx) = mpsc::unbounded_channel();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;

            STATE.with(|c| {
                let mut state = GuiRuntime {
                    controls: PanelControls {
                        panel,
                        hud,
                        ghost,
                        confirm_win,
                        confirm_label,
                        creds_win: None,
                        mode_combo,
                        drive_consent,
                        keep_awake,
                        target_combo,
                        provider_edit,
                        connect_btn,
                        prompt_edit,
                        log_edit,
                    },
                    rt,
                    ui_rx,
                    ui_tx,
                    cmd_tx: None,
                    brain_child: None,
                    target_choices: Vec::new(),
                    hud_label: "Paused".into(),
                    hud_metrics: String::new(),
                    ghost_hide_at: None,
                    pending_confirm: None,
                    logs: "Freefall Windows ready. Hotkey: Ctrl+Space.".into(),
                    cred_edits: Vec::new(),
                };
                populate_targets(&mut state);
                *c.borrow_mut() = Some(state);
            });

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let _ = CREATESTRUCTW::default();
            Ok(())
        }
    }
}

fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        win_gui::run()
    }
    #[cfg(not(windows))]
    {
        println!("freefall-win desktop tray UI is Windows-only; use `freefall-client` on this platform.");
        Ok(())
    }
}
