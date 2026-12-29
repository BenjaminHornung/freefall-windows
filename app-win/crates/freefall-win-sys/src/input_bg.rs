use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use freefall_core::activity::ActivityGate;
#[cfg(windows)]
use freefall_core::commands::MouseButton;
use freefall_core::commands::ParsedCommand;
use freefall_core::mapping::DisplayMapping;
use freefall_core::protocol::AxElement;
use freefall_core::traits::{AxActOutcome, AxProvider, AxSnapshot, BackgroundActuator};

#[cfg(windows)]
use crate::input_drive::win_vk_for_key;
#[cfg(windows)]
use crate::window_find::{
    list_visible_windows, list_visible_windows_cached, match_target_window_preferring_display,
    VISIBLE_WINDOWS_TTL_MS,
};

#[derive(Debug, Clone)]
pub struct CachedUiaSnapshot {
    pub seq: u64,
    pub age_ms: u64,
    pub target_rect: Option<[i32; 4]>,
    pub elements: Vec<AxElement>,
    pub from_cache: bool,
    pub state_id: Option<String>,
    pub root_hwnd: Option<u64>,
}

impl CachedUiaSnapshot {
    fn from_walk(snapshot: AxSnapshot, seq: u64) -> Self {
        Self {
            seq,
            age_ms: 0,
            target_rect: snapshot.windows.first().copied(),
            elements: snapshot.elements,
            from_cache: false,
            state_id: snapshot.state_id,
            root_hwnd: snapshot.root_hwnd,
        }
    }
}

impl From<CachedUiaSnapshot> for AxSnapshot {
    fn from(cached: CachedUiaSnapshot) -> Self {
        Self {
            windows: cached.target_rect.into_iter().collect(),
            frame: cached
                .target_rect
                .map(|rect| [rect[2].max(1), rect[3].max(1)]),
            elements: cached.elements,
            state_id: cached.state_id,
            root_hwnd: cached.root_hwnd,
        }
    }
}

const BACKGROUND_REFRESH_DEBOUNCE: Duration = Duration::from_millis(100);
/// Age up to which an `ax.query` that does not ask for fresh data is answered
/// from the cache instead of an 80-180 ms COM tree walk.
pub const AX_QUERY_MAX_AGE_MS: u64 = 300;
const FIND_CACHE_MAX_AGE_MS: u64 = 2_000;
const FOREGROUND_TARGET_KEY: &str = "__foreground__";
pub const MAX_RETAINED_LOOKS: usize = 8;

/// Bounded UIAutomation2 connection/transaction timeouts (milliseconds) so a
/// hung provider cannot stall the UIA worker indefinitely.
pub const UIA_CONNECTION_TIMEOUT_MS: u32 = 500;
pub const UIA_TRANSACTION_TIMEOUT_MS: u32 = 1_200;
/// Time after which one UIA query starts no further fallback step.
const UIA_WALK_BUDGET: Duration = Duration::from_millis(1_500);
/// How long an unfinished `Invoke()` may run before it is checked for a modal
/// dialog or menu that keeps it open.
const INVOKE_MODAL_GRACE: Duration = Duration::from_millis(650);
/// Maximum number of UI Automation elements collected per query.
pub const MAX_AX_ELEMENTS: usize = 768;

/// Wake-up is limited to the root HWND plus a small number of prioritized
/// renderer child windows inside a bounded time budget.
const MAX_WAKE_CHILDREN: usize = 3;
const WAKE_CHILD_BUDGET_MS: u64 = 180;
const WAKE_CHILD_RETRY_BACKOFF_MS: u64 = 2_000;
const MAX_WAKE_BACKOFF_ENTRIES: usize = 256;

/// UIAutomation action timeout HRESULT (`UIA_E_TIMEOUT`): the action may have
/// already taken effect, so no keyboard/mouse fallback may run afterward.
const UIA_E_TIMEOUT_HR: i32 = 0x8013_1505_u32 as i32;
const UIA_ACTION_TIMEOUT_MESSAGE: &str =
    "UIA action timed out (outcome unknown; skipping fallback to avoid duplicate input)";

/// How long a control may take to report `IsSelected` after `Select()`. Browsers
/// apply the selection asynchronously, so the first read can still be `false`.
const SELECT_CONFIRM_TIMEOUT: Duration = Duration::from_millis(250);
const SELECT_CONFIRM_POLL: Duration = Duration::from_millis(25);
const SELECT_NOT_APPLIED_PREFIX: &str = "select_not_applied:";

fn is_uia_timeout_hr(hr: i32) -> bool {
    hr == UIA_E_TIMEOUT_HR
}

fn uia_action_timeout_error() -> anyhow::Error {
    anyhow!(UIA_ACTION_TIMEOUT_MESSAGE)
}

/// Time budget that all steps of one UIA query share. Every step can block for
/// its own UIA timeout, so without a common deadline a hung app would hold the
/// single UIA worker for the sum of all of them.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy)]
struct UiaWalkBudget {
    deadline: Instant,
    timed_out: bool,
}

#[cfg(any(windows, test))]
impl UiaWalkBudget {
    fn starting_at(start: Instant) -> Self {
        Self {
            deadline: start + UIA_WALK_BUDGET,
            timed_out: false,
        }
    }

    fn record_error(&mut self, hr: i32) {
        self.timed_out |= is_uia_timeout_hr(hr);
    }

    fn is_spent(&self) -> bool {
        Instant::now() >= self.deadline
    }

    /// MSAA calls have no timeout of their own. After a UIA timeout they could
    /// block the worker for as long as the app hangs.
    fn allows_msaa(&self) -> bool {
        !self.timed_out && !self.is_spent()
    }
}

/// Runs `walk_child` for each child window until the budget is spent. `walk_child`
/// fails with the HRESULT of the UIA call. The first timeout ends the walk: child
/// windows normally share one UI thread, so the next one would hang as well.
#[cfg(any(windows, test))]
fn walk_children_within_budget<T>(
    children: impl IntoIterator<Item = T>,
    budget: &mut UiaWalkBudget,
    mut walk_child: impl FnMut(T) -> Result<(), i32>,
) {
    for child in children {
        if budget.is_spent() {
            return;
        }
        if let Err(hr) = walk_child(child) {
            budget.record_error(hr);
            if is_uia_timeout_hr(hr) {
                return;
            }
        }
    }
}

/// Waits for an `Invoke()` that runs on a helper thread.
///
/// An invoke that opens a modal dialog or menu stays open until the user closes
/// it, so it counts as done once `modal_opened` confirms that. Any other invoke
/// without an answer within `timeout` is reported as timed out.
#[cfg(any(windows, test))]
fn await_invoke_outcome(
    rx: &mpsc::Receiver<Result<(), String>>,
    modal_grace: Duration,
    timeout: Duration,
    modal_opened: impl Fn() -> bool,
) -> Result<()> {
    let outcome = match rx.recv_timeout(modal_grace) {
        Err(mpsc::RecvTimeoutError::Timeout) if modal_opened() => return Ok(()),
        // The app may just be slow: only UIA's own timeout makes it a failure.
        Err(mpsc::RecvTimeoutError::Timeout) => {
            rx.recv_timeout(timeout.saturating_sub(modal_grace))
        }
        outcome => outcome,
    };
    match outcome {
        Ok(Ok(())) => Ok(()),
        Ok(Err(msg)) if !uia_action_skips_fallback(&msg) => {
            Err(anyhow!("UIA Invoke failed: {msg}"))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(anyhow!("UIA invoke helper exited unexpectedly"))
        }
        Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Timeout) => {
            if modal_opened() {
                Ok(())
            } else {
                Err(uia_action_timeout_error())
            }
        }
    }
}

fn uia_action_skips_fallback(message: &str) -> bool {
    message.starts_with("UIA action timed out")
}

/// Waits until a control reports itself as selected after `Select()`.
///
/// `read_selected` fails with the HRESULT of the UIA call. A control that cannot
/// be read anymore has usually been replaced by its app, so the caller gets a
/// `stale_state` error and has to query the tree again.
#[cfg(any(windows, test))]
fn confirm_selected(
    timeout: Duration,
    mut read_selected: impl FnMut() -> Result<bool, i32>,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match read_selected() {
            Ok(true) => return Ok(()),
            Ok(false) if Instant::now() < deadline => std::thread::sleep(SELECT_CONFIRM_POLL),
            Ok(false) => {
                return Err(anyhow!(
                    "{SELECT_NOT_APPLIED_PREFIX} control still reports IsSelected=false after Select()"
                ));
            }
            Err(hr) if is_uia_timeout_hr(hr) => return Err(uia_action_timeout_error()),
            Err(hr) => {
                return Err(anyhow!(
                    "stale_state: IsSelected is unreadable after Select() (HRESULT {hr:#010x})"
                ));
            }
        }
    }
}

/// State that a control exposes through its toggle, selection and
/// expand/collapse patterns. `None` means that the control does not report it.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, Default)]
struct ControlState {
    toggle: Option<&'static str>,
    selected: Option<bool>,
    expand_collapse: Option<&'static str>,
}

#[cfg(any(windows, test))]
impl ControlState {
    /// Label for `AxElement::state`.
    fn label(&self) -> Option<&'static str> {
        let selection = self
            .selected
            .map(|selected| if selected { "selected" } else { "unselected" });
        self.toggle.or(selection).or(self.expand_collapse)
    }

    /// Label that fills an empty `AxElement::value`. An unselected control never
    /// did that, and clients match on these values.
    fn value_label(&self) -> Option<&'static str> {
        let selection = (self.selected == Some(true)).then_some("selected");
        self.toggle.or(selection).or(self.expand_collapse)
    }

    /// Fills an empty `value` and returns the label for `AxElement::state`.
    fn apply_to(&self, value: &mut String) -> Option<String> {
        if value.is_empty() {
            if let Some(label) = self.value_label() {
                *value = label.to_string();
            }
        }
        self.label().map(ToString::to_string)
    }
}

#[cfg(any(windows, test))]
fn ax_element_capacity_reached(element_count: usize) -> bool {
    element_count >= MAX_AX_ELEMENTS
}

#[cfg(any(windows, test))]
fn wake_budget_allows(
    woken_children: usize,
    elapsed_ms: u64,
    max_children: usize,
    budget_ms: u64,
) -> bool {
    woken_children < max_children && elapsed_ms < budget_ms
}

/// Tracks child windows whose wake-up timed out so subsequent UIA queries skip
/// them for a short backoff instead of re-probing and starving later children.
#[cfg(any(windows, test))]
#[derive(Debug, Default)]
struct WakeRetryBackoff {
    attempted: HashMap<isize, Instant>,
}

#[cfg(any(windows, test))]
impl WakeRetryBackoff {
    fn is_backed_off(&self, hwnd: isize, now: Instant, backoff: Duration) -> bool {
        self.attempted
            .get(&hwnd)
            .is_some_and(|&at| now.saturating_duration_since(at) < backoff)
    }

    fn record_failure(&mut self, hwnd: isize, now: Instant, backoff: Duration) {
        if self.attempted.len() >= MAX_WAKE_BACKOFF_ENTRIES {
            self.prune(now, backoff);
            if self.attempted.len() >= MAX_WAKE_BACKOFF_ENTRIES && !self.attempted.contains_key(&hwnd) {
                if let Some(&oldest) = self
                    .attempted
                    .iter()
                    .min_by_key(|(_, &at)| at)
                    .map(|(k, _)| k)
                {
                    self.attempted.remove(&oldest);
                }
            }
        }
        self.attempted.insert(hwnd, now);
    }

    fn clear(&mut self, hwnd: isize) {
        self.attempted.remove(&hwnd);
    }

    fn prune(&mut self, now: Instant, backoff: Duration) {
        self.attempted
            .retain(|_, &mut at| now.saturating_duration_since(at) < backoff);
    }
}

/// Wakes `root` and its child windows unless they are in `woken` already or in
/// retry backoff after a timed-out probe.
///
/// WinUI3 and UWP apps mount the child window with their UI after the top-level
/// window, so the children are checked even when `root` has been woken before.
/// `wake` gets the time left for a child, or `None` for `root`, and returns
/// whether the window answered.
#[cfg(any(windows, test))]
fn wake_window_and_new_children(
    root: isize,
    woken: &mut HashSet<isize>,
    backoff: &mut WakeRetryBackoff,
    list_children: impl FnOnce() -> Vec<isize>,
    wake: impl FnMut(isize, Option<Duration>) -> bool,
) {
    wake_window_and_new_children_at(
        root,
        woken,
        backoff,
        Instant::now(),
        list_children,
        wake,
    );
}

#[cfg(any(windows, test))]
fn wake_window_and_new_children_at(
    root: isize,
    woken: &mut HashSet<isize>,
    backoff: &mut WakeRetryBackoff,
    now: Instant,
    list_children: impl FnOnce() -> Vec<isize>,
    mut wake: impl FnMut(isize, Option<Duration>) -> bool,
) {
    if root == 0 {
        return;
    }
    let retry_backoff = Duration::from_millis(WAKE_CHILD_RETRY_BACKOFF_MS);
    backoff.prune(now, retry_backoff);
    if !woken.contains(&root) && wake(root, None) {
        woken.insert(root);
    }
    let started = Instant::now();
    let mut probed_children = 0usize;
    for child in list_children() {
        if child == 0 || woken.contains(&child) || backoff.is_backed_off(child, now, retry_backoff)
        {
            continue;
        }
        let elapsed_ms = started.elapsed().as_millis() as u64;
        if !wake_budget_allows(
            probed_children,
            elapsed_ms,
            MAX_WAKE_CHILDREN,
            WAKE_CHILD_BUDGET_MS,
        ) {
            break;
        }
        let remaining_ms = WAKE_CHILD_BUDGET_MS.saturating_sub(elapsed_ms).max(1);
        probed_children += 1;
        if wake(child, Some(Duration::from_millis(remaining_ms))) {
            woken.insert(child);
            backoff.clear(child);
        } else {
            backoff.record_failure(child, now, retry_backoff);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedLook<T> {
    pub state_id: String,
    pub seq: u64,
    pub root_hwnd: usize,
    pub root_gen: u64,
    pub elements: T,
}

/// Immutable ring of the most recent native UIA/MSAA looks. A look is only
/// addressable by its exact `state_id`; the oldest look is evicted FIFO once
/// the ring reaches `MAX_RETAINED_LOOKS`.
#[derive(Debug, Clone)]
pub struct RetainedLookRing<T> {
    looks: VecDeque<RetainedLook<T>>,
}

impl<T> RetainedLookRing<T> {
    pub fn new() -> Self {
        Self {
            looks: VecDeque::with_capacity(MAX_RETAINED_LOOKS),
        }
    }

    pub fn push(&mut self, look: RetainedLook<T>) {
        if self.looks.len() >= MAX_RETAINED_LOOKS {
            self.looks.pop_front();
        }
        self.looks.push_back(look);
    }

    pub fn get(&self, state_id: &str) -> Option<&RetainedLook<T>> {
        self.looks.iter().rev().find(|look| look.state_id == state_id)
    }

    pub fn latest(&self) -> Option<&RetainedLook<T>> {
        self.looks.back()
    }

    pub fn resolve(&self, state_id: Option<&str>) -> Option<&RetainedLook<T>> {
        match state_id {
            Some(state_id) => self.get(state_id),
            None => self.latest(),
        }
    }

    pub fn len(&self) -> usize {
        self.looks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.looks.is_empty()
    }
}

impl<T> Default for RetainedLookRing<T> {
    fn default() -> Self {
        Self::new()
    }
}

pub fn format_state_id(seq: u64, root_hwnd: usize, root_gen: u64) -> String {
    format!("st_{seq}_{root_hwnd:x}_g{root_gen}")
}

/// Password controls fail closed: an unreadable `IsPassword` is treated as protected.
pub fn resolve_is_password_fail_closed<E>(res: Result<bool, E>) -> bool {
    res.unwrap_or(true)
}

pub fn validate_range_value(target: f64, min: f64, max: f64) -> Result<f64> {
    if !target.is_finite() || !min.is_finite() || !max.is_finite() {
        anyhow::bail!("range_non_finite: target={target} min={min} max={max}");
    }
    if min > max {
        anyhow::bail!("range_bounds_invalid: minimum {min} exceeds maximum {max}");
    }
    if target < min || target > max {
        anyhow::bail!("range_value_out_of_bounds: {target} is outside [{min}, {max}]");
    }
    Ok(target)
}

pub fn compute_range_step(
    current: f64,
    min: f64,
    max: f64,
    step: f64,
    direction: i8,
) -> Result<f64> {
    if !current.is_finite() || !min.is_finite() || !max.is_finite() || !step.is_finite() {
        anyhow::bail!(
            "range_step_non_finite: current={current} min={min} max={max} step={step}"
        );
    }
    if step <= 0.0 {
        anyhow::bail!("range_step_invalid: step must be positive, got {step}");
    }
    let target = match direction {
        1 => current + step,
        -1 => current - step,
        other => anyhow::bail!("range_direction_invalid: direction must be 1 or -1, got {other}"),
    };
    validate_range_value(target, min, max)
}

fn format_range_value(value: f64) -> String {
    if value == 0.0 {
        "0".to_string()
    } else {
        value.to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct UiaCacheKey {
    target_app: Option<String>,
    hwnd: isize,
}

#[derive(Debug, Clone)]
struct UiaCacheEntry {
    seq: u64,
    captured_at: Instant,
    target_rect: Option<[i32; 4]>,
    elements: Vec<AxElement>,
    dirty: bool,
    last_refresh_trigger: Option<Instant>,
    state_id: Option<String>,
    root_hwnd: Option<u64>,
}

#[derive(Debug, Default)]
struct UiaCacheState {
    next_seq: u64,
    invalidation_generation: u64,
    refresh_in_flight_gen: Option<u64>,
    entries: HashMap<UiaCacheKey, UiaCacheEntry>,
    refresh_triggers: HashMap<Option<String>, Instant>,
    last_query_target: Option<Option<String>>,
}

fn is_foreground_target(target_app: Option<&str>) -> bool {
    target_app.map_or(true, |target| {
        let target = target.trim();
        target.is_empty()
            || target.eq_ignore_ascii_case("foreground")
            || target.eq_ignore_ascii_case("active")
            || target.eq_ignore_ascii_case(FOREGROUND_TARGET_KEY)
    })
}

fn normalize_target_app(target_app: Option<&str>) -> Option<String> {
    if is_foreground_target(target_app) {
        Some(FOREGROUND_TARGET_KEY.to_string())
    } else {
        target_app.map(|target| target.trim().to_ascii_lowercase())
    }
}

fn lock_cache(cache: &Mutex<UiaCacheState>) -> MutexGuard<'_, UiaCacheState> {
    cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(any(not(windows), test))]
fn store_fresh_snapshot(
    cache: &Mutex<UiaCacheState>,
    target_app: Option<&str>,
    hwnd: isize,
    snapshot: &AxSnapshot,
) -> u64 {
    let expected_generation = lock_cache(cache).invalidation_generation;
    let seq = reserve_cache_seq(cache);
    store_fresh_snapshot_with_seq(
        cache,
        target_app,
        hwnd,
        seq,
        snapshot,
        expected_generation,
    );
    seq
}

fn reserve_cache_seq(cache: &Mutex<UiaCacheState>) -> u64 {
    let mut state = lock_cache(cache);
    state.next_seq = state.next_seq.saturating_add(1);
    state.next_seq
}

fn store_fresh_snapshot_with_seq(
    cache: &Mutex<UiaCacheState>,
    target_app: Option<&str>,
    hwnd: isize,
    seq: u64,
    snapshot: &AxSnapshot,
    expected_generation: u64,
) -> bool {
    let normalized = normalize_target_app(target_app);
    let captured_at = Instant::now();
    let mut state = lock_cache(cache);
    if state.invalidation_generation != expected_generation {
        // The UIA walk started before a structural invalidation (for example
        // a click that moved focus or opened a dialog). Never overwrite the
        // still-dirty cache with that pre-invalidation tree.
        return false;
    }
    let key = UiaCacheKey {
        target_app: normalized.clone(),
        hwnd,
    };
    let last_refresh_trigger = state
        .refresh_triggers
        .get(&normalized)
        .copied()
        .or_else(|| {
            state
                .entries
                .get(&key)
                .and_then(|entry| entry.last_refresh_trigger)
        });
    state
        .entries
        .retain(|entry_key, _| entry_key.target_app != normalized || entry_key.hwnd == hwnd);
    state.entries.insert(
        key,
        UiaCacheEntry {
            seq,
            captured_at,
            target_rect: snapshot.windows.first().copied(),
            elements: snapshot.elements.clone(),
            // An app that is still starting has an empty tree for a moment, so
            // the next query has to walk again.
            dirty: snapshot.elements.is_empty(),
            last_refresh_trigger,
            state_id: snapshot.state_id.clone(),
            root_hwnd: snapshot.root_hwnd,
        },
    );
    state.last_query_target = Some(normalized);
    true
}

#[cfg(windows)]
fn resolve_foreground_hwnd() -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::{GetAncestor, GetForegroundWindow, GA_ROOT};

    let foreground = unsafe { GetForegroundWindow() };
    if foreground.0.is_null() {
        return None;
    }
    let root = unsafe { GetAncestor(foreground, GA_ROOT) };
    let hwnd = if root.0.is_null() { foreground } else { root };
    Some(hwnd.0 as isize)
}

#[cfg(windows)]
fn resolve_active_popup_hwnd(base: windows::Win32::Foundation::HWND) -> windows::Win32::Foundation::HWND {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetForegroundWindow, GetLastActivePopup, GetWindow, GetWindowThreadProcessId,
        IsWindow, IsWindowVisible, GA_ROOT, GW_OWNER,
    };

    unsafe {
        if base.0.is_null() || !IsWindow(base).as_bool() {
            return base;
        }
        let popup = GetLastActivePopup(base);
        if !popup.0.is_null()
            && popup != base
            && IsWindow(popup).as_bool()
            && IsWindowVisible(popup).as_bool()
        {
            return popup;
        }
        let fg = GetForegroundWindow();
        if !fg.0.is_null() {
            let fg_root = GetAncestor(fg, GA_ROOT);
            let candidate = if fg_root.0.is_null() { fg } else { fg_root };
            if candidate != base
                && IsWindow(candidate).as_bool()
                && IsWindowVisible(candidate).as_bool()
            {
                let owned_by_base = GetWindow(candidate, GW_OWNER)
                    .map(|owner| owner == base)
                    .unwrap_or(false);
                if owned_by_base {
                    return candidate;
                }
                let mut base_pid = 0u32;
                let mut cand_pid = 0u32;
                GetWindowThreadProcessId(base, Some(&mut base_pid));
                GetWindowThreadProcessId(candidate, Some(&mut cand_pid));
                if base_pid != 0 && cand_pid == base_pid {
                    return candidate;
                }
            }
        }
        base
    }
}

#[cfg(windows)]
fn current_hwnd_for_cache(cache: &UiaCacheState, target_app: &Option<String>) -> Option<isize> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{IsWindow, IsWindowVisible};

    if is_foreground_target(target_app.as_deref()) {
        return resolve_foreground_hwnd();
    }
    let hwnd = cache
        .entries
        .iter()
        .filter(|(key, _)| key.target_app == *target_app)
        .max_by_key(|(_, entry)| entry.seq)
        .map(|(key, _)| key.hwnd)?;
    let window = HWND(hwnd as *mut core::ffi::c_void);
    if !window.0.is_null()
        && unsafe { IsWindow(window).as_bool() && IsWindowVisible(window).as_bool() }
    {
        let active = resolve_active_popup_hwnd(window);
        Some(active.0 as isize)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn current_hwnd_for_cache(_cache: &UiaCacheState, _target_app: &Option<String>) -> Option<isize> {
    Some(0)
}

fn is_background_modifier_key(key: &str) -> bool {
    matches!(
        key.trim().to_ascii_lowercase().as_str(),
        "ctrl"
            | "control"
            | "rightcontrol"
            | "shift"
            | "rightshift"
            | "alt"
            | "option"
            | "rightoption"
            | "cmd"
            | "win"
            | "rightcmd"
    )
}

/// Returns a clear error when a multi-key modifier shortcut is sent in Background
/// mode: Win32 `PostMessageW` does not update the target thread's `GetKeyState`,
/// so Office/WinUI3 apps silently drop Ctrl/Shift/Alt and type the plain key.
pub fn background_modifier_combo_error(keys: &[String]) -> Option<String> {
    if keys.len() > 1 && keys.iter().any(|k| is_background_modifier_key(k)) {
        Some(format!(
            "background mode cannot reliably deliver modifier shortcuts ({}) via PostMessageW; switch Freefall to Drive mode or use freefall_ui / freefall_browser instead",
            keys.join("+")
        ))
    } else {
        None
    }
}

/// Builds a proper Win32 `WM_CHAR` lParam with repeat count = 1 (bits 0..15)
/// and hardware scan code (bits 16..23) instead of `LPARAM(0)`.
pub fn wm_char_lparam(scan_code: u32) -> isize {
    (1usize | (((scan_code & 0xFF) as usize) << 16)) as isize
}

/// Returns `true` when `class_name` is a legacy Win32/Office dialog or popup
/// class that exposes controls reliably via MSAA (`oleacc.dll`) rather than UIA.
pub fn is_legacy_msaa_class(class_name: &str) -> bool {
    class_name == "bosa_sdm_XL9"
        || class_name == "MsoCommandBarPopup"
        || class_name.starts_with("bosa_sdm_")
}

/// Returns `true` when `class_name` is a modern WinUI3/Chromium/UWP window class
/// known to silently drop background `PostMessageW` mouse/key messages.
pub fn is_background_postmessage_unreliable(class_name: &str) -> bool {
    matches!(
        class_name,
        "Microsoft.UI.Content.DesktopChildSiteBridge"
            | "Chrome_WidgetWin_1"
            | "Chrome_RenderWidgetHostHWND"
            | "Windows.UI.Core.CoreWindow"
            | "ApplicationFrameWindow"
    )
}

/// Returns an explicit `background_unavailable` error message when `class_name`
/// drops `PostMessageW` and UIA invoke is unsupported for `action`.
pub fn background_unavailable_error(class_name: &str, action: &str) -> Option<String> {
    if is_background_postmessage_unreliable(class_name) {
        Some(format!(
            "background_unavailable: window class {class_name:?} drops background PostMessageW for {action} when UIA invoke is unsupported; switch to Drive mode"
        ))
    } else {
        None
    }
}

/// Strips any captured text for password/protected fields and records the flag.
///
/// Even if a producer accidentally supplies a non-empty raw value while the
/// element is marked protected, the value is wiped before it leaves this module.
pub fn sanitize_ax_value(raw_value: String, is_password: bool) -> (String, Option<bool>) {
    if is_password {
        (String::new(), Some(true))
    } else {
        (raw_value, None)
    }
}

/// Maps an MSAA `ROLE_SYSTEM_*` numeric role ID to a Freefall `AxElement` role label.
pub fn msaa_role_label(role_id: u32) -> String {
    match role_id {
        43 => "Button".into(),        // ROLE_SYSTEM_PUSHBUTTON
        56 | 58 | 62 => "SplitButton".into(), // ROLE_SYSTEM_BUTTONDROPDOWN / BUTTONDROPDOWNGRID / SPLITBUTTON
        44 => "CheckBox".into(),      // ROLE_SYSTEM_CHECKBUTTON
        45 => "RadioButton".into(),   // ROLE_SYSTEM_RADIOBUTTON
        42 => "Edit".into(),          // ROLE_SYSTEM_TEXT
        12 | 57 => "MenuItem".into(), // ROLE_SYSTEM_MENUITEM / BUTTONMENU
        34 => "ListItem".into(),      // ROLE_SYSTEM_LISTITEM
        46 => "ComboBox".into(),      // ROLE_SYSTEM_COMBOBOX
        30 => "Hyperlink".into(),     // ROLE_SYSTEM_LINK
        51 => "Slider".into(),        // ROLE_SYSTEM_SLIDER
        36 => "TreeItem".into(),      // ROLE_SYSTEM_OUTLINEITEM
        37 => "TabItem".into(),       // ROLE_SYSTEM_PAGETAB
        29 => "DataItem".into(),      // ROLE_SYSTEM_CELL
        15 => "Document".into(),      // ROLE_SYSTEM_DOCUMENT
        other => format!("MsaaRole({other})"),
    }
}

#[cfg(any(windows, test))]
fn child_hwnd_priority(class_name: &str) -> u8 {
    match class_name {
        "Chrome_RenderWidgetHostHWND"
        | "MozillaWindowClass"
        | "MozillaContentWindowClass"
        | "Windows.UI.Core.CoreWindow" => 0,
        "Intermediate D3D Window" | "Microsoft.UI.Content.DesktopChildSiteBridge" => 1,
        _ => 2,
    }
}

/// Returns `true` when `run_uia_query` should walk prioritized child HWNDs.
///
/// Chromium 138+ background windows yield 0 elements on the top-level HWND.
/// UWP `ApplicationFrameWindow` hosts (Windows Calculator, Settings) often
/// yield only the 3 title-bar chrome buttons on the host HWND while the actual
/// app UI lives inside its `Windows.UI.Core.CoreWindow` child.
#[cfg(any(windows, test))]
fn should_walk_uia_child_hwnds(hwnd_class: &str, root_element_count: usize) -> bool {
    root_element_count == 0
        || (hwnd_class == "ApplicationFrameWindow" && root_element_count <= 8)
}

fn map_frame_to_window_px(
    sx: i32,
    sy: i32,
    win_rect: [i32; 4],
    shot_w: u32,
    shot_h: u32,
) -> (i32, i32) {
    let sw = shot_w.max(1) as f64;
    let sh = shot_h.max(1) as f64;
    let px = win_rect[0] + ((sx as f64) * (win_rect[2].max(1) as f64) / sw).round() as i32;
    let py = win_rect[1] + ((sy as f64) * (win_rect[3].max(1) as f64) / sh).round() as i32;
    (px, py)
}

fn is_window_rect_offscreen(win_rect: [i32; 4], display_rects: &[[i32; 4]]) -> bool {
    if display_rects.is_empty() {
        return win_rect[0] >= 8_000
            || win_rect[0] + win_rect[2] <= -8_000
            || win_rect[1] >= 8_000
            || win_rect[1] + win_rect[3] <= -8_000;
    }
    let w_left = win_rect[0];
    let w_top = win_rect[1];
    let w_right = win_rect[0].saturating_add(win_rect[2].max(1));
    let w_bottom = win_rect[1].saturating_add(win_rect[3].max(1));
    !display_rects.iter().any(|d| {
        let d_left = d[0];
        let d_top = d[1];
        let d_right = d[0].saturating_add(d[2].max(1));
        let d_bottom = d[1].saturating_add(d[3].max(1));
        w_left < d_right && w_right > d_left && w_top < d_bottom && w_bottom > d_top
    })
}

fn is_rect_inside_window(
    win_rect: [i32; 4],
    el_left: i32,
    el_top: i32,
    el_w: i32,
    el_h: i32,
) -> bool {
    if el_w <= 0 || el_h <= 0 {
        return false;
    }
    const MARGIN: i32 = 12;
    let w_left = win_rect[0].saturating_sub(MARGIN);
    let w_top = win_rect[1].saturating_sub(MARGIN);
    let w_right = win_rect[0]
        .saturating_add(win_rect[2].max(1))
        .saturating_add(MARGIN);
    let w_bottom = win_rect[1]
        .saturating_add(win_rect[3].max(1))
        .saturating_add(MARGIN);
    let el_right = el_left.saturating_add(el_w);
    let el_bottom = el_top.saturating_add(el_h);
    el_left < w_right && el_right > w_left && el_top < w_bottom && el_bottom > w_top
}

fn find_click_hit_id<'a, I>(elements: I, px: i32, py: i32, max_edge_pad: i32) -> Option<String>
where
    I: IntoIterator<Item = (&'a str, [i32; 4])>,
{
    let mut exact_id: Option<&'a str> = None;
    let mut exact_area: i64 = i64::MAX;
    let mut near_id: Option<&'a str> = None;
    let mut near_dist_sq: i64 = i64::MAX;
    let mut near_area: i64 = i64::MAX;
    let pad_sq = (max_edge_pad.max(0) as i64) * (max_edge_pad.max(0) as i64);

    for (id, [ex, ey, ew, eh]) in elements {
        if ew <= 0 || eh <= 0 {
            continue;
        }
        let area = (ew as i64) * (eh as i64);
        let right = ex.saturating_add(ew);
        let bottom = ey.saturating_add(eh);
        if px >= ex && px < right && py >= ey && py < bottom {
            if area < exact_area {
                exact_area = area;
                exact_id = Some(id);
            }
            continue;
        }
        if max_edge_pad > 0 {
            let dx = if px < ex {
                (ex - px) as i64
            } else if px >= right {
                (px - (right - 1)) as i64
            } else {
                0
            };
            let dy = if py < ey {
                (ey - py) as i64
            } else if py >= bottom {
                (py - (bottom - 1)) as i64
            } else {
                0
            };
            let dist_sq = dx * dx + dy * dy;
            if dist_sq <= pad_sq
                && (dist_sq < near_dist_sq || (dist_sq == near_dist_sq && area < near_area))
            {
                near_dist_sq = dist_sq;
                near_area = area;
                near_id = Some(id);
            }
        }
    }

    exact_id.or(near_id).map(ToString::to_string)
}

fn find_element_in_elements(elements: &[AxElement], query: &str, by_id: bool) -> Option<AxElement> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let id_query = lower.strip_prefix("ui#").unwrap_or(&lower);
    if by_id || lower.starts_with("ui#") {
        return elements
            .iter()
            .find(|element| element.id.eq_ignore_ascii_case(id_query))
            .cloned();
    }
    elements
        .iter()
        .find(|element| {
            element.title.to_ascii_lowercase().contains(&lower)
                || element.role.to_ascii_lowercase().contains(&lower)
        })
        .cloned()
}

/// Resolved fuzzy element lookup: enough evidence for a caller to decide
/// whether an instant 0-LLM reflex click is safe (`unique`) or ambiguous.
#[derive(Debug, Clone)]
pub struct ElementMatch {
    pub element: AxElement,
    pub score: f64,
    pub tier: &'static str,
    pub unique: bool,
    pub candidate_count: usize,
}

/// Default edit-distance similarity cutoff for a Tier 2 (`fuzzy`) match.
pub const FUZZY_THRESHOLD_DEFAULT: f64 = 0.85;
/// Shortest query (normalized) that may match as a substring.
const FUZZY_SUBSTRING_MIN_CHARS: usize = 4;
/// Candidate boxes whose origins sit this close describe the same UI slot.
const COINCIDENT_BOX_PX: i32 = 4;

/// Lowercase, trim `...` / `…`, drop punctuation and collapse whitespace so
/// `"Speichern unter..."`, `"speichern  unter"` and `"SPEICHERN UNTER"` all
/// normalize to the same key.
fn normalize_label(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.trim().chars() {
        if ch.is_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            out.extend(ch.to_lowercase());
        } else {
            pending_space = true;
        }
    }
    out
}

fn levenshtein(left: &[char], right: &[char]) -> usize {
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }
    let mut row: Vec<usize> = (0..=right.len()).collect();
    for (i, lc) in left.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, rc) in right.iter().enumerate() {
            let above = row[j + 1];
            let cost = usize::from(lc != rc);
            row[j + 1] = (above + 1).min(row[j] + 1).min(diagonal + cost);
            diagonal = above;
        }
    }
    row[right.len()]
}

/// `0.0..=1.0` edit-distance similarity between two normalized labels.
fn edit_similarity(left: &str, right: &str) -> f64 {
    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();
    let longest = left_chars.len().max(right_chars.len());
    if longest == 0 {
        return 1.0;
    }
    1.0 - levenshtein(&left_chars, &right_chars) as f64 / longest as f64
}

/// Tier 2 score for one normalized label: a 4+ character substring counts as a
/// match at the cutoff, otherwise the edit-distance ratio decides.
fn fuzzy_score(label: &str, needle: &str, threshold: f64) -> f64 {
    let needle_len = needle.chars().count();
    if needle_len >= FUZZY_SUBSTRING_MIN_CHARS && label.contains(needle) {
        let label_len = label.chars().count().max(1);
        return (needle_len as f64 / label_len as f64).max(threshold).min(1.0);
    }
    edit_similarity(label, needle)
}

fn box_area(element: &AxElement) -> i64 {
    i64::from(element.w.max(0)) * i64::from(element.h.max(0))
}

fn is_coincident_box(left: &AxElement, right: &AxElement) -> bool {
    (left.x - right.x).abs() <= COINCIDENT_BOX_PX && (left.y - right.y).abs() <= COINCIDENT_BOX_PX
}

/// Number of distinct UI slots among the candidates: a label and the cell it
/// sits in are one slot, two separate buttons are two.
fn distinct_slot_count(candidates: &[&AxElement]) -> usize {
    let mut slots: Vec<&AxElement> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if !slots.iter().any(|slot| is_coincident_box(slot, candidate)) {
            slots.push(candidate);
        }
    }
    slots.len()
}

/// Fuzzy + ambiguity-aware element lookup over one UIA snapshot.
///
/// Tier 1 (`"exact"`) is a normalized title equality at score `1.0`. Tier 2
/// (`"fuzzy"`) is a 4+ character substring or an edit-distance similarity at or
/// above `threshold` (`FUZZY_THRESHOLD_DEFAULT` when the value is unusable).
/// Coincident boxes collapse to one candidate so a label plus its cell still
/// counts as unique; `unique` is only `true` for a single distinct slot.
pub fn find_element_fuzzy(
    elements: &[AxElement],
    query: &str,
    role_filter: Option<&str>,
    threshold: f64,
) -> Option<ElementMatch> {
    let needle = normalize_label(query);
    if needle.is_empty() {
        return None;
    }
    let threshold = if threshold.is_finite() && threshold > 0.0 {
        threshold.min(1.0)
    } else {
        FUZZY_THRESHOLD_DEFAULT
    };
    let role_needle = role_filter
        .map(|role| role.trim().to_ascii_lowercase())
        .filter(|role| !role.is_empty());

    let mut scored: Vec<(&AxElement, f64, &'static str)> = Vec::new();
    for element in elements {
        if let Some(role) = role_needle.as_deref() {
            if !element.role.to_ascii_lowercase().contains(role) {
                continue;
            }
        }
        let title = normalize_label(&element.title);
        if title.is_empty() {
            continue;
        }
        if title == needle {
            scored.push((element, 1.0, "exact"));
            continue;
        }
        let score = fuzzy_score(&title, &needle, threshold);
        if score >= threshold {
            scored.push((element, score, "fuzzy"));
        }
    }

    let mut best: Option<&(&AxElement, f64, &'static str)> = None;
    for candidate in &scored {
        best = Some(match best {
            None => candidate,
            Some(current) => {
                let better = candidate.1 > current.1
                    || (candidate.1 == current.1 && box_area(candidate.0) < box_area(current.0));
                if better {
                    candidate
                } else {
                    current
                }
            }
        });
    }
    let (element, score, tier) = *best?;
    let matched: Vec<&AxElement> = scored.iter().map(|(element, _, _)| *element).collect();
    let candidate_count = distinct_slot_count(&matched);
    Some(ElementMatch {
        element: element.clone(),
        score,
        tier,
        unique: candidate_count == 1,
        candidate_count,
    })
}

#[allow(dead_code)]
enum ComJob {
    Warm,
    Query {
        target_app: Option<String>,
        /// Oldest cached snapshot that may answer the query instead of a walk;
        /// `None` always walks the tree.
        reuse_max_age_ms: Option<u64>,
        reply: SyncSender<Result<CachedUiaSnapshot>>,
    },
    RefreshCache {
        target_app: Option<String>,
    },
    Act {
        cmd: ParsedCommand,
        target_app: String,
        mapping: DisplayMapping,
        reply: SyncSender<Result<()>>,
    },
    ActElement {
        id: String,
        action: String,
        value: Option<String>,
        expected_state_id: Option<String>,
        reply: SyncSender<Result<Option<String>>>,
    },
}

pub struct WinBackgroundActuator {
    tx: Option<SyncSender<ComJob>>,
    worker: Option<std::thread::JoinHandle<()>>,
    cache: Arc<Mutex<UiaCacheState>>,
    activity: Option<Arc<ActivityGate>>,
    preferred_hwnd: Arc<AtomicIsize>,
}

impl Drop for WinBackgroundActuator {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Default for WinBackgroundActuator {
    fn default() -> Self {
        Self::new()
    }
}

impl WinBackgroundActuator {
    pub fn new() -> Self {
        Self::with_optional_activity(None)
    }

    pub fn with_activity(activity: Arc<ActivityGate>) -> Self {
        Self::with_optional_activity(Some(activity))
    }

    fn with_optional_activity(activity: Option<Arc<ActivityGate>>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<ComJob>(16);
        let cache = Arc::new(Mutex::new(UiaCacheState::default()));
        let worker_cache = Arc::clone(&cache);
        let worker_activity = activity.clone();
        let preferred_hwnd = Arc::new(AtomicIsize::new(0));
        let worker_preferred_hwnd = Arc::clone(&preferred_hwnd);
        let worker = std::thread::Builder::new()
            .name("freefall-uia-com".to_string())
            .spawn(move || {
                com_worker_loop(rx, worker_cache, worker_activity, worker_preferred_hwnd)
            })
            .expect("spawn COM worker");
        Self {
            tx: Some(tx),
            worker: Some(worker),
            cache,
            activity,
            preferred_hwnd,
        }
    }

    fn active(&self) -> bool {
        self.activity
            .as_ref()
            .is_none_or(|gate| gate.is_active())
    }

    /// Starts COM/UIAutomation initialisation on the worker without walking
    /// any window; called in parallel with the hub handshake at cold start.
    pub fn warm_up(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(ComJob::Warm);
        }
    }

    fn sender(&self) -> Result<&SyncSender<ComJob>> {
        self.tx
            .as_ref()
            .ok_or_else(|| anyhow!("UIA COM worker stopped"))
    }

    pub fn query_cached(
        &self,
        target_app: Option<&str>,
        max_age_ms: u64,
        fresh: bool,
    ) -> Result<CachedUiaSnapshot> {
        if !self.active() {
            return Err(anyhow!("UIA paused while no active unlocked session"));
        }
        if !fresh {
            if let Some(snapshot) = warm_snapshot(&self.cache, target_app, max_age_ms) {
                return Ok(snapshot);
            }
        }
        self.query_worker(target_app, (!fresh).then_some(max_age_ms))
    }

    pub fn invalidate_cache(&self) {
        let mut cache = lock_cache(&self.cache);
        cache.invalidation_generation = cache.invalidation_generation.saturating_add(1);
        for entry in cache.entries.values_mut() {
            entry.dirty = true;
        }
    }

    pub fn invalidation_generation(&self) -> u64 {
        lock_cache(&self.cache).invalidation_generation
    }

    /// Prefer the freshly launched/focused HWND when resolving target windows.
    pub fn set_preferred_hwnd(&self, hwnd: isize) {
        let next = hwnd.max(0);
        let previous = self.preferred_hwnd.swap(next, Ordering::AcqRel);
        if previous != next {
            self.invalidate_cache();
        }
    }

    pub fn trigger_background_refresh(&self, target_app: Option<String>) {
        if !self.active() {
            return;
        }
        let normalized = normalize_target_app(target_app.as_deref());
        let now = Instant::now();
        let generation;
        {
            let mut cache = lock_cache(&self.cache);
            generation = cache.invalidation_generation;
            if cache.refresh_in_flight_gen == Some(generation) {
                return;
            }
            let last_trigger = cache
                .refresh_triggers
                .get(&normalized)
                .copied()
                .or_else(|| {
                    cache
                        .entries
                        .iter()
                        .filter(|(key, _)| key.target_app == normalized)
                        .filter_map(|(_, entry)| entry.last_refresh_trigger)
                        .max()
                });
            if let Some(last) = last_trigger {
                if now.saturating_duration_since(last) < BACKGROUND_REFRESH_DEBOUNCE {
                    return;
                }
            }
            cache.refresh_triggers.insert(normalized.clone(), now);
            for (key, entry) in cache.entries.iter_mut() {
                if key.target_app == normalized {
                    entry.last_refresh_trigger = Some(now);
                }
            }
            cache.refresh_in_flight_gen = Some(generation);
        }
        let queued = self
            .tx
            .as_ref()
            .is_some_and(|tx| {
                tx.try_send(ComJob::RefreshCache {
                    target_app: normalized,
                })
                .is_ok()
            });
        if !queued {
            let mut cache = lock_cache(&self.cache);
            if cache.refresh_in_flight_gen == Some(generation) {
                cache.refresh_in_flight_gen = None;
            }
        }
    }

    pub fn find_cached_element(
        &self,
        target_app: Option<&str>,
        query: &str,
        by_id: bool,
    ) -> Result<Option<AxElement>> {
        let snapshot = self.query_cached(target_app, FIND_CACHE_MAX_AGE_MS, false)?;
        if let Some(found) = find_element_in_elements(&snapshot.elements, query, by_id) {
            return Ok(Some(found));
        }
        if snapshot.from_cache {
            let fresh = self.query_cached(target_app, 0, true)?;
            if let Some(found) = find_element_in_elements(&fresh.elements, query, by_id) {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Fuzzy, ambiguity-aware lookup over the warm UIA cache; only a cache miss
    /// costs a fresh COM walk. Callers use `unique` to gate 0-LLM reflex clicks.
    pub fn find_element_fuzzy(
        &self,
        target_app: Option<&str>,
        query: &str,
        role_filter: Option<&str>,
        threshold: f64,
    ) -> Result<Option<ElementMatch>> {
        let snapshot = self.query_cached(target_app, FIND_CACHE_MAX_AGE_MS, false)?;
        if let Some(found) = find_element_fuzzy(&snapshot.elements, query, role_filter, threshold) {
            return Ok(Some(found));
        }
        if snapshot.from_cache {
            let fresh = self.query_cached(target_app, 0, true)?;
            return Ok(find_element_fuzzy(
                &fresh.elements,
                query,
                role_filter,
                threshold,
            ));
        }
        Ok(None)
    }

    fn query_worker(
        &self,
        target_app: Option<&str>,
        reuse_max_age_ms: Option<u64>,
    ) -> Result<CachedUiaSnapshot> {
        if !self.active() {
            return Err(anyhow!("UIA paused while no active unlocked session"));
        }
        let normalized = normalize_target_app(target_app);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.sender()?
            .send(ComJob::Query {
                target_app: normalized,
                reuse_max_age_ms,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("UIA COM worker stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("UIA COM worker dropped reply"))?
    }

    fn last_query_target(&self) -> Option<Option<String>> {
        lock_cache(&self.cache).last_query_target.clone()
    }
}

/// Cached snapshot of the window that `target_app` resolves to right now, unless
/// it was invalidated or is older than `max_age_ms`.
///
/// Every entry holds a complete walk of up to `MAX_AX_ELEMENTS` elements. Name
/// filters and smaller limits are applied by the caller, so a hit never hides
/// elements that a new walk would return.
fn warm_snapshot(
    cache: &Mutex<UiaCacheState>,
    target_app: Option<&str>,
    max_age_ms: u64,
) -> Option<CachedUiaSnapshot> {
    let normalized = normalize_target_app(target_app);
    let now = Instant::now();
    let cache = lock_cache(cache);
    let hwnd = current_hwnd_for_cache(&cache, &normalized)?;
    lookup_cached_snapshot(&cache, normalized, hwnd, now, max_age_ms)
}

fn lookup_cached_snapshot(
    cache: &UiaCacheState,
    normalized: Option<String>,
    hwnd: isize,
    now: Instant,
    max_age_ms: u64,
) -> Option<CachedUiaSnapshot> {
    let entry = cache.entries.get(&UiaCacheKey {
        target_app: normalized,
        hwnd,
    })?;
    if entry.dirty {
        return None;
    }
    let age_ms = now.saturating_duration_since(entry.captured_at).as_millis() as u64;
    if age_ms > max_age_ms {
        return None;
    }
    Some(CachedUiaSnapshot {
        seq: entry.seq,
        age_ms,
        target_rect: entry.target_rect,
        elements: entry.elements.clone(),
        from_cache: true,
        state_id: entry.state_id.clone(),
        root_hwnd: entry.root_hwnd,
    })
}

impl AxProvider for WinBackgroundActuator {
    fn query(&self, target_app: Option<&str>) -> Result<AxSnapshot> {
        self.query_worker(target_app, None).map(AxSnapshot::from)
    }

    fn act_element(&self, id: &str, action: &str, value: Option<&str>) -> Result<()> {
        self.act_element_with_state(id, action, value, None)
            .map(|_| ())
    }

    fn act_element_with_state(
        &self,
        id: &str,
        action: &str,
        value: Option<&str>,
        expected_state_id: Option<&str>,
    ) -> Result<AxActOutcome> {
        if !self.active() {
            return Err(anyhow!("UIA paused while no active unlocked session"));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.sender()?
            .send(ComJob::ActElement {
                id: id.to_string(),
                action: action.to_string(),
                value: value.map(ToString::to_string),
                expected_state_id: expected_state_id.map(ToString::to_string),
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("UIA COM worker stopped"))?;
        let result = reply_rx
            .recv()
            .map_err(|_| anyhow!("UIA COM worker dropped reply"))?;
        match result {
            Ok(readback) => {
                let refresh_target = self.last_query_target().unwrap_or(None);
                self.invalidate_cache();
                self.trigger_background_refresh(refresh_target);
                Ok(AxActOutcome {
                    readback,
                    stale_state: false,
                })
            }
            Err(err) => Err(err),
        }
    }
}

impl WinBackgroundActuator {
    pub fn execute_background(
        &self,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
    ) -> Result<()> {
        if !self.active() {
            return Err(anyhow!("UIA paused while no active unlocked session"));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.sender()?
            .send(ComJob::Act {
                cmd: cmd.clone(),
                target_app: target_app.to_string(),
                mapping: *mapping,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("UIA COM worker stopped"))?;
        let result = reply_rx
            .recv()
            .map_err(|_| anyhow!("UIA COM worker dropped reply"))?;
        if result.is_ok() {
            self.invalidate_cache();
            self.trigger_background_refresh(Some(target_app.to_string()));
        }
        result
    }
}

impl BackgroundActuator for WinBackgroundActuator {
    fn execute_background(
        &mut self,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
    ) -> Result<()> {
        WinBackgroundActuator::execute_background(self, cmd, target_app, mapping)
    }
}

/// Lightweight popup / dialog change detector (tracks visible HWNDs without leaky COM event sinks).
#[derive(Debug, Default)]
pub struct WindowEventWatcher {
    #[allow(dead_code)]
    known_hwnds: HashSet<u64>,
    #[allow(dead_code)]
    initialized: bool,
}

impl WindowEventWatcher {
    pub fn poll(&mut self, target_app: Option<&str>) -> Option<(String, String, String)> {
        #[cfg(windows)]
        {
            // Runs on every capture tick, so share the walk with the UIA path.
            let Ok(wins) =
                list_visible_windows_cached(std::time::Duration::from_millis(VISIBLE_WINDOWS_TTL_MS))
            else {
                return None;
            };
            let filtered: Vec<_> = if let Some(target) = target_app {
                let needle = target.trim().to_ascii_lowercase();
                let stem = needle.strip_suffix(".exe").unwrap_or(&needle).to_string();
                wins.into_iter()
                    .filter(|w| {
                        let exe_l = w.exe.to_ascii_lowercase();
                        let exe_s = exe_l.strip_suffix(".exe").unwrap_or(&exe_l);
                        exe_l == needle
                            || exe_s == stem
                            || exe_l.contains(&needle)
                            || w.title.to_ascii_lowercase().contains(&needle)
                    })
                    .collect()
            } else {
                wins
            };
            let current_ids: HashSet<u64> = filtered.iter().map(|w| w.id).collect();
            if !self.initialized {
                self.known_hwnds = current_ids;
                self.initialized = true;
                return None;
            }
            let new_win = filtered
                .iter()
                .find(|w| !self.known_hwnds.contains(&w.id))
                .cloned();
            self.known_hwnds = current_ids;
            if let Some(w) = new_win {
                let kind = if target_app.is_some() {
                    "dialog_opened"
                } else {
                    "window_opened"
                };
                return Some((kind.to_string(), w.title, w.exe));
            }
            None
        }
        #[cfg(not(windows))]
        {
            let _ = target_app;
            None
        }
    }
}

#[cfg(windows)]
mod win_uia {
    use super::*;
    use crate::window_find::OcclusionSnapshot;
    use std::collections::{HashMap, HashSet};
    use std::mem::size_of;
    use windows::core::{Interface, IUnknown, BSTR, VARIANT};
    use windows::Win32::Foundation::{BOOL, HWND, LPARAM, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Gdi::ScreenToClient;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Accessibility::{
        AccessibleChildren, AccessibleObjectFromWindow, CUIAutomation, CUIAutomation8,
        ExpandCollapseState, ExpandCollapseState_Collapsed, ExpandCollapseState_Expanded,
        ExpandCollapseState_PartiallyExpanded, IAccessible, IUIAutomation, IUIAutomation2,
        IUIAutomationCacheRequest, IUIAutomationCondition, IUIAutomationElement,
        IUIAutomationElementArray, IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
        IUIAutomationRangeValuePattern, IUIAutomationScrollPattern,
        IUIAutomationSelectionItemPattern, IUIAutomationTogglePattern, IUIAutomationValuePattern,
        ScrollAmount_LargeDecrement, ScrollAmount_LargeIncrement, ScrollAmount_NoAmount,
        ToggleState, ToggleState_Indeterminate, ToggleState_Off, ToggleState_On,
        TreeScope_Descendants,
        TreeScope_Element, UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId,
        UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
        UIA_ControlTypePropertyId, UIA_DataItemControlTypeId, UIA_DocumentControlTypeId,
        UIA_EditControlTypeId, UIA_ExpandCollapseExpandCollapseStatePropertyId,
        UIA_ExpandCollapsePatternId, UIA_HasKeyboardFocusPropertyId, UIA_HyperlinkControlTypeId,
        UIA_InvokePatternId, UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId,
        UIA_IsPasswordPropertyId,
        UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId, UIA_NamePropertyId,
        UIA_RadioButtonControlTypeId, UIA_RangeValuePatternId, UIA_ScrollPatternId,
        UIA_SelectionItemIsSelectedPropertyId, UIA_SelectionItemPatternId,
        UIA_SliderControlTypeId, UIA_SplitButtonControlTypeId, UIA_TabItemControlTypeId,
        UIA_TogglePatternId, UIA_ToggleToggleStatePropertyId, UIA_TreeItemControlTypeId,
        UIA_ValueIsReadOnlyPropertyId, UIA_ValuePatternId, UIA_ValueValuePropertyId,
        UIA_RangeValueIsReadOnlyPropertyId, UIA_RangeValueMaximumPropertyId,
        UIA_RangeValueMinimumPropertyId, UIA_RangeValueSmallChangePropertyId,
        UIA_RangeValueValuePropertyId,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
    use windows::Win32::UI::WindowsAndMessaging::{
        ChildWindowFromPointEx, EnumChildWindows, EnumThreadWindows, GetClassNameW, GetWindow,
        GetWindowRect, GetWindowThreadProcessId, IsWindow, IsWindowVisible, PostMessageW,
        SendMessageTimeoutW, CWP_SKIPDISABLED,
        CWP_SKIPINVISIBLE, GW_OWNER, OBJID_CLIENT, SMTO_ABORTIFHUNG, STATE_SYSTEM_CHECKED,
        STATE_SYSTEM_COLLAPSED, STATE_SYSTEM_EXPANDED, STATE_SYSTEM_FOCUSED,
        STATE_SYSTEM_INDETERMINATE, STATE_SYSTEM_SELECTED, WM_CHAR, WM_GETOBJECT, WM_KEYDOWN,
        WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_RBUTTONDOWN,
        WM_RBUTTONUP,
    };

    const UIA_ROOT_OBJECT_ID: isize = -25;
    const STATE_SYSTEM_UNAVAILABLE: u32 = 0x0000_0001;
    const STATE_SYSTEM_INVISIBLE: u32 = 0x0000_8000;
    const STATE_SYSTEM_OFFSCREEN: u32 = 0x0001_0000;
    const STATE_SYSTEM_PROTECTED: u32 = 0x2000_0000;
    const PROTECTED_PASSWORD_MUTATION_ERROR: &str =
        "protected_password_element: refusing value mutation on password control";

    #[derive(Clone)]
    enum CachedTarget {
        Uia(IUIAutomationElement),
        Msaa { acc: IAccessible, child_id: i32 },
    }

    #[derive(Clone)]
    struct CachedEl {
        target: CachedTarget,
        screen_rect: [i32; 4],
        control_type: i32,
        has_focus: bool,
        is_password: bool,
    }

    struct WorkerState {
        last_hwnd: Option<(String, HWND)>,
        preferred_hwnd: isize,
        last_target_element: Option<IUIAutomationElement>,
        cached_target_hwnd: isize,
        cached_target_rect: [i32; 4],
        elements: HashMap<String, CachedEl>,
        element_order: Vec<String>,
        looks: RetainedLookRing<HashMap<String, CachedEl>>,
        root_gen: u64,
        observed_invalidation_gen: u64,
        resolved_root_hwnd: isize,
        woken_hwnds: HashSet<isize>,
        wake_backoff: super::WakeRetryBackoff,
        cache_req: Option<IUIAutomationCacheRequest>,
        interactive_cond: Option<IUIAutomationCondition>,
    }

    impl WorkerState {
        unsafe fn new(uia: Option<&IUIAutomation>) -> Self {
            let (cache_req, interactive_cond) = if let Some(auto) = uia {
                (
                    build_cache_request(auto).ok(),
                    build_interactive_condition(auto).ok(),
                )
            } else {
                (None, None)
            };
            Self {
                last_hwnd: None,
                preferred_hwnd: 0,
                last_target_element: None,
                cached_target_hwnd: 0,
                cached_target_rect: [0; 4],
                elements: HashMap::new(),
                element_order: Vec::new(),
                looks: RetainedLookRing::new(),
                root_gen: 0,
                observed_invalidation_gen: 0,
                resolved_root_hwnd: 0,
                woken_hwnds: HashSet::new(),
                wake_backoff: super::WakeRetryBackoff::default(),
                cache_req,
                interactive_cond,
            }
        }

        unsafe fn sync_root_generation(
            &mut self,
            cache: &Mutex<UiaCacheState>,
            root_hwnd: isize,
        ) -> u64 {
            let invalidations = lock_cache(cache).invalidation_generation;
            if invalidations != self.observed_invalidation_gen {
                self.observed_invalidation_gen = invalidations;
                self.root_gen = self.root_gen.saturating_add(1);
            }
            if root_hwnd != self.resolved_root_hwnd {
                self.resolved_root_hwnd = root_hwnd;
                self.root_gen = self.root_gen.saturating_add(1);
            } else if root_hwnd != 0 {
                let hwnd = HWND(root_hwnd as *mut core::ffi::c_void);
                if !IsWindow(hwnd).as_bool() {
                    self.root_gen = self.root_gen.saturating_add(1);
                }
            }
            self.root_gen
        }

        unsafe fn resolve_hwnd(
            &mut self,
            target_app: Option<&str>,
            preferred_hwnd: isize,
        ) -> Option<(HWND, [i32; 4])> {
            if self.preferred_hwnd != preferred_hwnd {
                self.preferred_hwnd = preferred_hwnd;
                self.last_hwnd = None;
            }
            let window_rect = |hwnd: HWND| -> Option<[i32; 4]> {
                let mut rc = RECT::default();
                let ok_dwm = DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&mut rc as *mut RECT).cast(),
                    size_of::<RECT>() as u32,
                )
                .is_ok();
                if !ok_dwm && GetWindowRect(hwnd, &mut rc).is_err() {
                    return None;
                }
                let w = (rc.right - rc.left).max(1);
                let h = (rc.bottom - rc.top).max(1);
                Some([rc.left, rc.top, w, h])
            };

            if !is_foreground_target(target_app) {
                let Some(target) = target_app else {
                    return None;
                };
                let key = target.trim().to_ascii_lowercase();
                let preferred = (preferred_hwnd > 0).then_some(preferred_hwnd);
                let mut base_hwnd: Option<HWND> = None;
                if let Some((cached_key, cached_hwnd)) = &self.last_hwnd {
                    if *cached_key == key
                        && IsWindow(*cached_hwnd).as_bool()
                        && IsWindowVisible(*cached_hwnd).as_bool()
                    {
                        base_hwnd = Some(*cached_hwnd);
                    }
                }
                if base_hwnd.is_none() {
                    if let Ok(wins) = list_visible_windows() {
                        if let Some(w) = match_target_window_preferring_display(
                            &wins,
                            target,
                            None,
                            preferred,
                        ) {
                            let hwnd = HWND(w.id as usize as *mut core::ffi::c_void);
                            self.last_hwnd = Some((key, hwnd));
                            base_hwnd = Some(hwnd);
                        }
                    }
                }
                if let Some(base) = base_hwnd {
                    let active = super::resolve_active_popup_hwnd(base);
                    if active != base {
                        if let Some(rc) = window_rect(active) {
                            return Some((active, rc));
                        }
                    }
                    if let Some(rc) = window_rect(base) {
                        return Some((base, rc));
                    }
                }
                return None;
            }

            let hwnd_raw = resolve_foreground_hwnd()?;
            let hwnd = HWND(hwnd_raw as usize as *mut core::ffi::c_void);
            window_rect(hwnd).map(|rc| (hwnd, rc))
        }
    }

    unsafe fn build_cache_request(uia: &IUIAutomation) -> Result<IUIAutomationCacheRequest> {
        let req = uia.CreateCacheRequest()?;
        // TreeScope_Element caches properties/patterns on each element matched by
        // FindAllBuildCache(TreeScope_Descendants, ...). TreeScope_Descendants alone
        // omits the matched element itself and causes Cached* reads to fail.
        req.SetTreeScope(TreeScope_Element)?;
        for prop in [
            UIA_NamePropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_ValueValuePropertyId,
            UIA_ValueIsReadOnlyPropertyId,
            UIA_RangeValueValuePropertyId,
            UIA_RangeValueIsReadOnlyPropertyId,
            UIA_RangeValueMinimumPropertyId,
            UIA_RangeValueMaximumPropertyId,
            UIA_RangeValueSmallChangePropertyId,
            UIA_IsEnabledPropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_IsPasswordPropertyId,
            UIA_AutomationIdPropertyId,
            UIA_HasKeyboardFocusPropertyId,
            UIA_ToggleToggleStatePropertyId,
            UIA_SelectionItemIsSelectedPropertyId,
            UIA_ExpandCollapseExpandCollapseStatePropertyId,
        ] {
            req.AddProperty(prop)?;
        }
        for pat in [
            UIA_InvokePatternId,
            UIA_ValuePatternId,
            UIA_TogglePatternId,
            UIA_ExpandCollapsePatternId,
            UIA_SelectionItemPatternId,
            UIA_ScrollPatternId,
            UIA_RangeValuePatternId,
        ] {
            req.AddPattern(pat)?;
        }
        Ok(req)
    }

    unsafe fn build_interactive_condition(uia: &IUIAutomation) -> Result<IUIAutomationCondition> {
        let types = [
            UIA_ButtonControlTypeId,
            UIA_EditControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_TabItemControlTypeId,
            UIA_HyperlinkControlTypeId,
            UIA_ListItemControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_ComboBoxControlTypeId,
            UIA_RadioButtonControlTypeId,
            UIA_SliderControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_DataItemControlTypeId,
            UIA_DocumentControlTypeId,
            UIA_SplitButtonControlTypeId,
        ];
        let mut cond: Option<IUIAutomationCondition> = None;
        for ctype in types {
            let c = uia.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(ctype.0))?;
            cond = Some(match cond {
                None => c,
                Some(prev) => uia.CreateOrCondition(&prev, &c)?,
            });
        }
        Ok(cond.unwrap())
    }

    unsafe fn control_type_label(ctype_id: i32) -> String {
        if ctype_id == UIA_ButtonControlTypeId.0 {
            "Button".into()
        } else if ctype_id == UIA_EditControlTypeId.0 {
            "Edit".into()
        } else if ctype_id == UIA_MenuItemControlTypeId.0 {
            "MenuItem".into()
        } else if ctype_id == UIA_TabItemControlTypeId.0 {
            "TabItem".into()
        } else if ctype_id == UIA_HyperlinkControlTypeId.0 {
            "Hyperlink".into()
        } else if ctype_id == UIA_ListItemControlTypeId.0 {
            "ListItem".into()
        } else if ctype_id == UIA_CheckBoxControlTypeId.0 {
            "CheckBox".into()
        } else if ctype_id == UIA_ComboBoxControlTypeId.0 {
            "ComboBox".into()
        } else if ctype_id == UIA_RadioButtonControlTypeId.0 {
            "RadioButton".into()
        } else if ctype_id == UIA_SliderControlTypeId.0 {
            "Slider".into()
        } else if ctype_id == UIA_TreeItemControlTypeId.0 {
            "TreeItem".into()
        } else if ctype_id == UIA_DataItemControlTypeId.0 {
            "DataItem".into()
        } else if ctype_id == UIA_DocumentControlTypeId.0 {
            "Document".into()
        } else if ctype_id == UIA_SplitButtonControlTypeId.0 {
            "SplitButton".into()
        } else {
            format!("Control({ctype_id})")
        }
    }

    struct SendInvokePattern(IUIAutomationInvokePattern);
    // SAFETY: `worker_loop` initializes `COINIT_MULTITHREADED` (MTA). Every
    // `COINIT_MULTITHREADED` helper thread joins the same process-wide MTA, so
    // an owned (AddRef'd) MTA COM pointer can be invoked on a helper thread
    // without marshaling and released before `CoUninitialize()`.
    unsafe impl Send for SendInvokePattern {}

    /// Windows of an app before an action, to tell afterwards whether the action
    /// opened a modal dialog or menu. Reads window state only, so it never waits
    /// for the app's UI thread.
    struct ModalProbe {
        root: HWND,
        root_was_enabled: bool,
        popups_before: HashSet<isize>,
    }

    impl ModalProbe {
        unsafe fn capture(root: HWND) -> Self {
            Self {
                root,
                root_was_enabled: IsWindowEnabled(root).as_bool(),
                popups_before: usable_popups_beside(root),
            }
        }

        /// A modal dialog disables `root`. A menu does not, but like a dialog it
        /// shows up as a new window on the same UI thread. A `root` that the
        /// action closed also counts, because then the action took effect.
        unsafe fn modal_opened(&self) -> bool {
            (self.root_was_enabled && !IsWindowEnabled(self.root).as_bool())
                || !usable_popups_beside(self.root).is_subset(&self.popups_before)
        }
    }

    /// Visible, enabled top-level windows on the UI thread of `root`, without
    /// `root` itself.
    unsafe fn usable_popups_beside(root: HWND) -> HashSet<isize> {
        unsafe extern "system" fn enum_thread_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            if IsWindowVisible(hwnd).as_bool() && IsWindowEnabled(hwnd).as_bool() {
                let popups = &mut *(lparam.0 as *mut HashSet<isize>);
                popups.insert(hwnd.0 as isize);
            }
            BOOL(1)
        }

        let mut popups: HashSet<isize> = HashSet::new();
        let _ = EnumThreadWindows(
            GetWindowThreadProcessId(root, None),
            Some(enum_thread_proc),
            LPARAM((&mut popups as *mut HashSet<isize>) as isize),
        );
        popups.remove(&(root.0 as isize));
        popups
    }

    /// Run `IUIAutomationInvokePattern::Invoke()` on a detached MTA thread with
    /// a bounded wait so buttons that open a modal dialog (e.g. Excel
    /// "Weitere Farben..." / "Formatieren...") never wedge the shared UIA
    /// query worker thread for the lifetime of the modal dialog.
    unsafe fn invoke_pattern_nonblocking(
        inv: IUIAutomationInvokePattern,
        root: HWND,
    ) -> Result<()> {
        let probe = ModalProbe::capture(root);
        let send_inv = SendInvokePattern(inv);
        let (tx, rx) = mpsc::sync_channel::<Result<(), String>>(1);
        std::thread::Builder::new()
            .name("freefall-uia-invoke".into())
            .spawn(move || {
                let com_ok = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
                let res = match send_inv.0.Invoke() {
                    Ok(()) => Ok(()),
                    Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                        Err(super::UIA_ACTION_TIMEOUT_MESSAGE.to_string())
                    }
                    Err(err) => Err(err.to_string()),
                };
                drop(send_inv);
                if com_ok {
                    CoUninitialize();
                }
                let _ = tx.send(res);
            })
            .map_err(|e| anyhow!("failed to spawn UIA invoke helper: {e}"))?;
        super::await_invoke_outcome(
            &rx,
            super::INVOKE_MODAL_GRACE,
            Duration::from_millis(u64::from(super::UIA_TRANSACTION_TIMEOUT_MS)),
            || probe.modal_opened(),
        )
    }

    fn is_value_mutating_action(action: &str) -> bool {
        matches!(
            action.to_ascii_lowercase().as_str(),
            "set_value" | "set_text" | "type" | "increment" | "decrement"
        )
    }

    fn map_uia_action_error(err: windows::core::Error) -> anyhow::Error {
        if super::is_uia_timeout_hr(err.code().0) {
            super::uia_action_timeout_error()
        } else {
            anyhow::Error::new(err)
        }
    }

    pub(super) fn should_propagate_act_error(message: &str) -> bool {
        message.starts_with("protected_password_element:")
            || message.starts_with("stale_state:")
            || message.starts_with(super::SELECT_NOT_APPLIED_PREFIX)
            || message.starts_with("value_read_only:")
            || message.starts_with("range_")
            || super::uia_action_skips_fallback(message)
    }

    unsafe fn ensure_not_password_element(el: &IUIAutomationElement) -> Result<()> {
        let is_password =
            resolve_is_password_fail_closed(el.CurrentIsPassword().map(|b| b.as_bool()));
        if is_password {
            anyhow::bail!("{PROTECTED_PASSWORD_MUTATION_ERROR}");
        }
        Ok(())
    }

    unsafe fn ensure_value_pattern_writable(vp: &IUIAutomationValuePattern) -> Result<()> {
        let read_only = vp.CurrentIsReadOnly().map(|b| b.as_bool()).unwrap_or(true);
        if read_only {
            anyhow::bail!("value_read_only: ValuePattern reports read-only");
        }
        Ok(())
    }

    unsafe fn ensure_range_pattern_writable(rp: &IUIAutomationRangeValuePattern) -> Result<()> {
        let read_only = rp.CurrentIsReadOnly().map(|b| b.as_bool()).unwrap_or(true);
        if read_only {
            anyhow::bail!("value_read_only: RangeValuePattern reports read-only");
        }
        Ok(())
    }

    unsafe fn value_pattern_readback(vp: &IUIAutomationValuePattern) -> Option<String> {
        vp.CurrentValue().ok().map(|value| value.to_string())
    }

    unsafe fn range_value_readback(rp: &IUIAutomationRangeValuePattern) -> Option<String> {
        rp.CurrentValue()
            .ok()
            .filter(|value| value.is_finite())
            .map(format_range_value)
    }

    fn toggle_state_label(state: ToggleState) -> Option<&'static str> {
        if state == ToggleState_On {
            Some("checked")
        } else if state == ToggleState_Off {
            Some("unchecked")
        } else if state == ToggleState_Indeterminate {
            Some("indeterminate")
        } else {
            None
        }
    }

    fn expand_collapse_state_label(state: ExpandCollapseState) -> Option<&'static str> {
        if state == ExpandCollapseState_Expanded {
            Some("expanded")
        } else if state == ExpandCollapseState_Collapsed {
            Some("collapsed")
        } else if state == ExpandCollapseState_PartiallyExpanded {
            Some("partially_expanded")
        } else {
            None
        }
    }

    unsafe fn toggle_readback(tp: &IUIAutomationTogglePattern) -> Option<String> {
        let state = tp.CurrentToggleState().ok()?;
        toggle_state_label(state).map(ToString::to_string)
    }

    unsafe fn expand_collapse_readback(
        ep: &IUIAutomationExpandCollapsePattern,
    ) -> Option<String> {
        let state = ep.CurrentExpandCollapseState().ok()?;
        expand_collapse_state_label(state).map(ToString::to_string)
    }

    unsafe fn try_invoke_element(
        el: &IUIAutomationElement,
        root: HWND,
        action: &str,
        value: Option<&str>,
    ) -> Result<Option<String>> {
        let normalized = action.to_ascii_lowercase();
        if is_value_mutating_action(&normalized) {
            ensure_not_password_element(el)?;
        }
        match normalized.as_str() {
            "set_value" | "set_text" | "type" => {
                let txt = value.unwrap_or("");
                if let Ok(vp) =
                    el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                {
                    ensure_value_pattern_writable(&vp)?;
                    vp.SetValue(&BSTR::from(txt)).map_err(map_uia_action_error)?;
                    return Ok(value_pattern_readback(&vp));
                }
                if let Ok(rp) = el
                    .GetCurrentPatternAs::<IUIAutomationRangeValuePattern>(UIA_RangeValuePatternId)
                {
                    let parsed = txt
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| anyhow!("range_value_invalid: {txt:?} is not a number"))?;
                    ensure_range_pattern_writable(&rp)?;
                    let min = rp.CurrentMinimum()?;
                    let max = rp.CurrentMaximum()?;
                    let target = validate_range_value(parsed, min, max)?;
                    rp.SetValue(target).map_err(map_uia_action_error)?;
                    return Ok(range_value_readback(&rp));
                }
                anyhow::bail!("element does not expose ValuePattern")
            }
            "increment" | "decrement" => {
                let rp = el
                    .GetCurrentPatternAs::<IUIAutomationRangeValuePattern>(UIA_RangeValuePatternId)
                    .map_err(|_| {
                        anyhow!(
                            "range_value_unavailable: element does not expose RangeValuePattern"
                        )
                    })?;
                ensure_range_pattern_writable(&rp)?;
                let current = rp.CurrentValue()?;
                let min = rp.CurrentMinimum()?;
                let max = rp.CurrentMaximum()?;
                let step = rp.CurrentSmallChange()?;
                let direction = if normalized == "increment" { 1 } else { -1 };
                let target = compute_range_step(current, min, max, step, direction)?;
                rp.SetValue(target).map_err(map_uia_action_error)?;
                Ok(range_value_readback(&rp))
            }
            "toggle" => {
                let tp =
                    el.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)?;
                tp.Toggle().map_err(map_uia_action_error)?;
                Ok(toggle_readback(&tp))
            }
            "expand" => {
                let ep = el
                    .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                        UIA_ExpandCollapsePatternId,
                    )?;
                ep.Expand().map_err(map_uia_action_error)?;
                Ok(expand_collapse_readback(&ep))
            }
            "collapse" => {
                let ep = el
                    .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                        UIA_ExpandCollapsePatternId,
                    )?;
                ep.Collapse().map_err(map_uia_action_error)?;
                Ok(expand_collapse_readback(&ep))
            }
            "select" => {
                let sp = el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                    UIA_SelectionItemPatternId,
                )?;
                sp.Select().map_err(map_uia_action_error)?;
                super::confirm_selected(super::SELECT_CONFIRM_TIMEOUT, || {
                    sp.CurrentIsSelected()
                        .map(|selected| selected.as_bool())
                        .map_err(|err| err.code().0)
                })?;
                Ok(Some("selected".to_string()))
            }
            "scroll" => {
                let sp =
                    el.GetCurrentPatternAs::<IUIAutomationScrollPattern>(UIA_ScrollPatternId)?;
                match value.unwrap_or("down").to_ascii_lowercase().as_str() {
                    "up" => sp
                        .Scroll(ScrollAmount_NoAmount, ScrollAmount_LargeDecrement)
                        .map_err(map_uia_action_error)?,
                    "left" => sp
                        .Scroll(ScrollAmount_LargeDecrement, ScrollAmount_NoAmount)
                        .map_err(map_uia_action_error)?,
                    "right" => sp
                        .Scroll(ScrollAmount_LargeIncrement, ScrollAmount_NoAmount)
                        .map_err(map_uia_action_error)?,
                    _ => sp
                        .Scroll(ScrollAmount_NoAmount, ScrollAmount_LargeIncrement)
                        .map_err(map_uia_action_error)?,
                }
                Ok(None)
            }
            "focus" => {
                el.SetFocus().map_err(map_uia_action_error)?;
                Ok(None)
            }
            _ => {
                if let Ok(inv) =
                    el.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                {
                    match invoke_pattern_nonblocking(inv, root) {
                        Ok(()) => return Ok(None),
                        Err(err) if should_propagate_act_error(&err.to_string()) => return Err(err),
                        Err(_) => {}
                    }
                }
                if let Ok(sp) = el.GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                    UIA_SelectionItemPatternId,
                ) {
                    match sp.Select() {
                        Ok(()) => return Ok(None),
                        Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                            return Err(super::uia_action_timeout_error());
                        }
                        Err(_) => {}
                    }
                }
                if let Ok(tp) =
                    el.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                {
                    match tp.Toggle() {
                        Ok(()) => return Ok(None),
                        Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                            return Err(super::uia_action_timeout_error());
                        }
                        Err(_) => {}
                    }
                }
                if let Ok(ep) = el.GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                    UIA_ExpandCollapsePatternId,
                ) {
                    match ep.Expand() {
                        Ok(()) => return Ok(None),
                        Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                            return Err(super::uia_action_timeout_error());
                        }
                        Err(_) => {}
                    }
                }
                anyhow::bail!("no invokable UIA pattern on element")
            }
        }
    }

    unsafe fn resolve_deepest_child(root: HWND, screen_pt: POINT) -> (HWND, POINT) {
        let mut cur = root;
        let mut cur_pt = screen_pt;
        let _ = ScreenToClient(cur, &mut cur_pt);
        for _ in 0..8 {
            let child = ChildWindowFromPointEx(cur, cur_pt, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
            if child.0.is_null() || child == cur {
                break;
            }
            cur = child;
            cur_pt = screen_pt;
            let _ = ScreenToClient(cur, &mut cur_pt);
        }
        (cur, cur_pt)
    }

    unsafe fn post_click_child(hwnd: HWND, screen_x: i32, screen_y: i32, button: MouseButton, count: u8) {
        let (target_hwnd, pt) = resolve_deepest_child(hwnd, POINT { x: screen_x, y: screen_y });
        let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
        let (down, up, wparam) = match button {
            MouseButton::Right => (WM_RBUTTONDOWN, WM_RBUTTONUP, WPARAM(0x0002)),
            _ => (WM_LBUTTONDOWN, WM_LBUTTONUP, WPARAM(0x0001)),
        };
        let _ = PostMessageW(target_hwnd, WM_MOUSEMOVE, WPARAM(0), lp);
        for _ in 0..count.max(1) {
            let _ = PostMessageW(target_hwnd, down, wparam, lp);
            let _ = PostMessageW(target_hwnd, up, WPARAM(0), lp);
        }
    }

    struct UiaQueryResult {
        snapshot: AxSnapshot,
        /// Window the target resolved to. It keys the cache, because that is
        /// what the next lookup resolves; the walked `root_hwnd` differs when
        /// an empty popup fell back to its owner window.
        requested_hwnd: isize,
        seq: u64,
    }

    unsafe fn hwnd_class_name(hwnd: HWND) -> String {
        let mut buf = [0u16; 128];
        let len = GetClassNameW(hwnd, &mut buf);
        if len > 0 {
            String::from_utf16_lossy(&buf[..len as usize])
        } else {
            String::new()
        }
    }

    unsafe fn send_wm_getobject(target: HWND) -> bool {
        let mut woke = false;
        for object_id in [OBJID_CLIENT.0 as isize, UIA_ROOT_OBJECT_ID] {
            let result = SendMessageTimeoutW(
                target,
                WM_GETOBJECT,
                WPARAM(0),
                LPARAM(object_id),
                SMTO_ABORTIFHUNG,
                150,
                None,
            );
            woke |= result.0 != 0;
        }
        woke
    }

    unsafe fn send_wm_getobject_budget(target: HWND, budget: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + budget;
        let mut woke = false;
        for object_id in [OBJID_CLIENT.0 as isize, UIA_ROOT_OBJECT_ID] {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            let timeout_ms = remaining.as_millis().clamp(1, u128::from(u32::MAX)) as u32;
            let result = SendMessageTimeoutW(
                target,
                WM_GETOBJECT,
                WPARAM(0),
                LPARAM(object_id),
                SMTO_ABORTIFHUNG,
                timeout_ms,
                None,
            );
            woke |= result.0 != 0;
        }
        woke
    }

    unsafe fn wake_accessibility(state: &mut WorkerState, hwnd: HWND) {
        if state.woken_hwnds.len() >= 256 {
            state
                .woken_hwnds
                .retain(|&h| IsWindow(HWND(h as *mut core::ffi::c_void)).as_bool());
        }
        super::wake_window_and_new_children(
            hwnd.0 as isize,
            &mut state.woken_hwnds,
            &mut state.wake_backoff,
            || {
                collect_prioritized_child_hwnds(hwnd)
                    .into_iter()
                    .map(|child| child.0 as isize)
                    .collect()
            },
            |key, budget| {
                let target = HWND(key as *mut core::ffi::c_void);
                match budget {
                    Some(budget) => send_wm_getobject_budget(target, budget),
                    None => send_wm_getobject(target),
                }
            },
        );
    }

    unsafe fn collect_prioritized_child_hwnds(parent: HWND) -> Vec<HWND> {
        struct ChildCandidate {
            hwnd: HWND,
            priority: u8,
            area: i64,
        }

        unsafe extern "system" fn enum_child_proc(child: HWND, lparam: LPARAM) -> BOOL {
            if child.0.is_null() || !IsWindowVisible(child).as_bool() {
                return BOOL(1);
            }
            let mut rc = RECT::default();
            if GetWindowRect(child, &mut rc).is_err() {
                return BOOL(1);
            }
            let w = (rc.right - rc.left) as i64;
            let h = (rc.bottom - rc.top) as i64;
            if w <= 0 || h <= 0 {
                return BOOL(1);
            }
            let cls = hwnd_class_name(child);
            let list = &mut *(lparam.0 as *mut Vec<ChildCandidate>);
            list.push(ChildCandidate {
                hwnd: child,
                priority: super::child_hwnd_priority(&cls),
                area: w * h,
            });
            BOOL(1)
        }

        let mut candidates: Vec<ChildCandidate> = Vec::new();
        let _ = EnumChildWindows(
            parent,
            Some(enum_child_proc),
            LPARAM((&mut candidates as *mut Vec<ChildCandidate>) as isize),
        );
        candidates.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| b.area.cmp(&a.area))
        });

        let mut seen = HashSet::with_capacity(candidates.len());
        let mut out = Vec::with_capacity(candidates.len());
        for c in candidates {
            let raw = c.hwnd.0 as isize;
            if seen.insert(raw) {
                out.push(c.hwnd);
            }
        }
        out
    }

    unsafe fn collect_uia_array_elements(
        array: &IUIAutomationElementArray,
        used_cache: bool,
        rect: [i32; 4],
        occlusion: Option<&OcclusionSnapshot>,
        window_is_offscreen: bool,
        state: &mut WorkerState,
        elements: &mut Vec<AxElement>,
        next_id: &mut usize,
    ) {
        if super::ax_element_capacity_reached(elements.len()) {
            return;
        }
        let total = array.Length().unwrap_or(0).max(0);
        for idx in 0..total {
            if super::ax_element_capacity_reached(elements.len()) {
                break;
            }
            let Ok(el) = array.GetElement(idx) else {
                continue;
            };
            let is_offscreen = if used_cache {
                el.CachedIsOffscreen().map(|b| b.as_bool()).unwrap_or(false)
            } else {
                el.CurrentIsOffscreen().map(|b| b.as_bool()).unwrap_or(false)
            };
            if is_offscreen && !window_is_offscreen {
                continue;
            }
            let is_password = if used_cache {
                resolve_is_password_fail_closed(el.CachedIsPassword().map(|b| b.as_bool()))
            } else {
                resolve_is_password_fail_closed(el.CurrentIsPassword().map(|b| b.as_bool()))
            };
            let rect_r = if used_cache {
                el.CachedBoundingRectangle().unwrap_or_default()
            } else {
                el.CurrentBoundingRectangle().unwrap_or_default()
            };
            let w = (rect_r.right - rect_r.left).max(0);
            let h = (rect_r.bottom - rect_r.top).max(0);
            if w == 0 || h == 0 {
                continue;
            }
            if window_is_offscreen
                && !super::is_rect_inside_window(rect, rect_r.left, rect_r.top, w, h)
            {
                continue;
            }
            let name = if used_cache {
                el.CachedName().map(|b| b.to_string()).unwrap_or_default()
            } else {
                el.CurrentName().map(|b| b.to_string()).unwrap_or_default()
            };
            let ctype_id = if used_cache {
                el.CachedControlType().map(|c| c.0).unwrap_or(0)
            } else {
                el.CurrentControlType().map(|c| c.0).unwrap_or(0)
            };
            let ctype = control_type_label(ctype_id);
            // Never touch ValuePattern/Value for password fields: skip both the
            // cached and current value reads so the secret never enters Rust memory.
            let raw_value = if used_cache && !is_password {
                el.GetCachedPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .and_then(|vp| vp.CachedValue())
                    .map(|b| b.to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let (mut value, is_password_flag) = sanitize_ax_value(raw_value, is_password);
            let auto_id = if used_cache {
                el.CachedAutomationId()
                    .map(|b| b.to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let enabled = if used_cache {
                el.CachedIsEnabled().map(|b| b.as_bool()).ok()
            } else {
                el.CurrentIsEnabled().map(|b| b.as_bool()).ok()
            };
            let has_focus = if used_cache {
                el.CachedHasKeyboardFocus()
                    .map(|b| b.as_bool())
                    .unwrap_or(false)
            } else {
                false
            };

            if name.is_empty() && auto_id.is_empty() && value.is_empty() && !is_password {
                continue;
            }

            let mut patterns = Vec::new();
            let mut control_state = super::ControlState::default();
            if used_cache {
                if el
                    .GetCachedPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                    .is_ok()
                {
                    patterns.push("invoke".into());
                }
                if !is_password {
                    if let Ok(vp) =
                        el.GetCachedPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    {
                        if let Ok(read_only) = vp.CachedIsReadOnly() {
                            if !read_only.as_bool() {
                                patterns.push("value".into());
                            }
                        }
                    }
                    if let Ok(rp) = el.GetCachedPatternAs::<IUIAutomationRangeValuePattern>(
                        UIA_RangeValuePatternId,
                    ) {
                        if let Ok(read_only) = rp.CachedIsReadOnly() {
                            if !read_only.as_bool() {
                                patterns.push("range_value".into());
                            }
                        }
                        if value.is_empty() {
                            if let Ok(range_value) = rp.CachedValue() {
                                if range_value.is_finite() {
                                    value = format_range_value(range_value);
                                }
                            }
                        }
                    }
                }
                if let Ok(tp) =
                    el.GetCachedPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                {
                    patterns.push("toggle".into());
                    control_state.toggle = tp.CachedToggleState().ok().and_then(toggle_state_label);
                }
                if let Ok(sp) = el.GetCachedPatternAs::<IUIAutomationSelectionItemPattern>(
                    UIA_SelectionItemPatternId,
                ) {
                    patterns.push("select".into());
                    control_state.selected = sp.CachedIsSelected().ok().map(|b| b.as_bool());
                }
                if let Ok(ep) = el.GetCachedPatternAs::<IUIAutomationExpandCollapsePattern>(
                    UIA_ExpandCollapsePatternId,
                ) {
                    patterns.push("expand".into());
                    control_state.expand_collapse = ep
                        .CachedExpandCollapseState()
                        .ok()
                        .and_then(expand_collapse_state_label);
                }
                if el
                    .GetCachedPatternAs::<IUIAutomationScrollPattern>(UIA_ScrollPatternId)
                    .is_ok()
                {
                    patterns.push("scroll".into());
                }
            }
            let state_label = if is_password {
                None
            } else {
                control_state.apply_to(&mut value)
            };

            let occluded = occlusion.is_some_and(|snapshot| {
                snapshot.is_occluded(rect_r.left + w / 2, rect_r.top + h / 2)
            });

            let id = format!("e{next_id}");
            *next_id += 1;
            state.elements.insert(
                id.clone(),
                CachedEl {
                    target: CachedTarget::Uia(el),
                    screen_rect: [rect_r.left, rect_r.top, w, h],
                    control_type: ctype_id,
                    has_focus,
                    is_password,
                },
            );
            state.element_order.push(id.clone());

            elements.push(AxElement {
                id,
                role: ctype,
                title: name,
                description: auto_id,
                value,
                state: state_label,
                x: rect_r.left - rect[0],
                y: rect_r.top - rect[1],
                w,
                h,
                patterns,
                enabled,
                is_password: is_password_flag,
                occluded: if occluded { Some(true) } else { None },
            });
            if super::ax_element_capacity_reached(elements.len()) {
                break;
            }
        }
    }

    fn is_interactive_msaa_role(role_id: u32) -> bool {
        matches!(
            role_id,
            43 | 56 | 58 | 62 | 57 | 44 | 45 | 42 | 12 | 34 | 46 | 30 | 51 | 36 | 37 | 29 | 15
        )
    }

    /// MSAA only flags a state that is set. A missing flag does not tell an
    /// unselected control from one that cannot be selected, so it stays unreported.
    fn msaa_control_state(state_flags: u32) -> super::ControlState {
        let has_flag = |flag: u32| (state_flags & flag) != 0;
        super::ControlState {
            toggle: if has_flag(STATE_SYSTEM_CHECKED) {
                Some("checked")
            } else if has_flag(STATE_SYSTEM_INDETERMINATE) {
                Some("indeterminate")
            } else {
                None
            },
            selected: has_flag(STATE_SYSTEM_SELECTED).then_some(true),
            expand_collapse: if has_flag(STATE_SYSTEM_EXPANDED) {
                Some("expanded")
            } else if has_flag(STATE_SYSTEM_COLLAPSED) {
                Some("collapsed")
            } else {
                None
            },
        }
    }

    unsafe fn walk_msaa_node(
        acc: &IAccessible,
        child_id: i32,
        depth: u8,
        rect: [i32; 4],
        occlusion: Option<&OcclusionSnapshot>,
        window_is_offscreen: bool,
        budget: &super::UiaWalkBudget,
        state: &mut WorkerState,
        elements: &mut Vec<AxElement>,
        next_id: &mut usize,
    ) {
        if super::ax_element_capacity_reached(elements.len()) || depth > 12 || budget.is_spent() {
            return;
        }
        let child_var = VARIANT::from(child_id);
        let state_flags = acc
            .get_accState(&child_var)
            .ok()
            .and_then(|v| i32::try_from(&v).ok())
            .map(|s| s as u32)
            .unwrap_or(0);

        if (state_flags & STATE_SYSTEM_INVISIBLE) != 0 {
            return;
        }
        if (state_flags & STATE_SYSTEM_OFFSCREEN) != 0 && !window_is_offscreen {
            return;
        }
        let is_password = (state_flags & STATE_SYSTEM_PROTECTED) != 0;

        let role_id = acc
            .get_accRole(&child_var)
            .ok()
            .and_then(|v| i32::try_from(&v).ok())
            .map(|r| r as u32)
            .unwrap_or(0);

        let mut x = 0i32;
        let mut y = 0i32;
        let mut w = 0i32;
        let mut h = 0i32;
        if acc
            .accLocation(&mut x, &mut y, &mut w, &mut h, &child_var)
            .is_ok()
            && w > 0
            && h > 0
            && (!window_is_offscreen || super::is_rect_inside_window(rect, x, y, w, h))
            && is_interactive_msaa_role(role_id)
        {
            let name = acc
                .get_accName(&child_var)
                .map(|b| b.to_string())
                .unwrap_or_default();
            // Protected MSAA fields must never have their value read at all.
            let raw_value = if is_password {
                String::new()
            } else {
                acc.get_accValue(&child_var)
                    .map(|b| b.to_string())
                    .unwrap_or_default()
            };
            let (mut value, is_password_flag) = sanitize_ax_value(raw_value, is_password);
            let description = acc
                .get_accDescription(&child_var)
                .map(|b| b.to_string())
                .unwrap_or_default();

            if !name.is_empty() || !value.is_empty() || !description.is_empty() || is_password {
                let state_label = if is_password {
                    None
                } else {
                    msaa_control_state(state_flags).apply_to(&mut value)
                };
                let mut patterns = vec!["invoke".to_string()];
                if matches!(role_id, 56 | 58 | 62) {
                    patterns.push("expand".into());
                } else if role_id == 42 && !is_password {
                    patterns.push("value".into());
                } else if matches!(role_id, 44 | 45) {
                    patterns.push("toggle".into());
                }
                let enabled = Some((state_flags & STATE_SYSTEM_UNAVAILABLE) == 0);
                let has_focus = (state_flags & STATE_SYSTEM_FOCUSED) != 0;
                let occluded = occlusion
                    .is_some_and(|snapshot| snapshot.is_occluded(x + w / 2, y + h / 2));
                let id = format!("e{next_id}");
                *next_id += 1;

                state.elements.insert(
                    id.clone(),
                    CachedEl {
                        target: CachedTarget::Msaa {
                            acc: acc.clone(),
                            child_id,
                        },
                        screen_rect: [x, y, w, h],
                        control_type: if role_id == 42 {
                            UIA_EditControlTypeId.0
                        } else {
                            0
                        },
                        has_focus,
                        is_password,
                    },
                );
                state.element_order.push(id.clone());

                elements.push(AxElement {
                    id,
                    role: super::msaa_role_label(role_id),
                    title: name,
                    description,
                    value,
                    state: state_label,
                    x: x - rect[0],
                    y: y - rect[1],
                    w,
                    h,
                    patterns,
                    enabled,
                    is_password: is_password_flag,
                    occluded: if occluded { Some(true) } else { None },
                });
            }
        }

        if child_id == 0 && !super::ax_element_capacity_reached(elements.len()) {
            let count = acc.accChildCount().unwrap_or(0).max(0).min(256) as usize;
            if count > 0 {
                let mut children = vec![VARIANT::default(); count];
                let mut obtained = 0i32;
                if AccessibleChildren(acc, 0, &mut children, &mut obtained).is_ok() {
                    let n = (obtained.max(0) as usize).min(children.len());
                    for var in &children[..n] {
                        if super::ax_element_capacity_reached(elements.len()) {
                            break;
                        }
                        if let Ok(unk) = IUnknown::try_from(var) {
                            if let Ok(child_acc) = unk.cast::<IAccessible>() {
                                walk_msaa_node(
                                    &child_acc,
                                    0,
                                    depth + 1,
                                    rect,
                                    occlusion,
                                    window_is_offscreen,
                                    budget,
                                    state,
                                    elements,
                                    next_id,
                                );
                            }
                        } else if let Ok(cid) = i32::try_from(var) {
                            if cid > 0 {
                                walk_msaa_node(
                                    acc,
                                    cid,
                                    depth + 1,
                                    rect,
                                    occlusion,
                                    window_is_offscreen,
                                    budget,
                                    state,
                                    elements,
                                    next_id,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    unsafe fn collect_msaa_elements(
        hwnd: HWND,
        rect: [i32; 4],
        occlusion: Option<&OcclusionSnapshot>,
        window_is_offscreen: bool,
        budget: &super::UiaWalkBudget,
        state: &mut WorkerState,
        elements: &mut Vec<AxElement>,
        next_id: &mut usize,
    ) {
        if super::ax_element_capacity_reached(elements.len()) {
            return;
        }
        let mut raw_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        if AccessibleObjectFromWindow(
            hwnd,
            OBJID_CLIENT.0 as u32,
            &IAccessible::IID,
            &mut raw_ptr,
        )
        .is_err()
            || raw_ptr.is_null()
        {
            return;
        }
        let root_acc = IAccessible::from_raw(raw_ptr);
        walk_msaa_node(
            &root_acc,
            0,
            0,
            rect,
            occlusion,
            window_is_offscreen,
            budget,
            state,
            elements,
            next_id,
        );
    }

    unsafe fn finish_uia_query(
        state: &mut WorkerState,
        cache: &Mutex<UiaCacheState>,
        requested_hwnd: isize,
        hwnd: isize,
        mut snapshot: AxSnapshot,
    ) -> UiaQueryResult {
        let root_gen = state.sync_root_generation(cache, hwnd);
        let seq = reserve_cache_seq(cache);
        let root_hwnd = hwnd.max(0) as usize;
        let state_id = format_state_id(seq, root_hwnd, root_gen);
        snapshot.state_id = Some(state_id.clone());
        snapshot.root_hwnd = (hwnd != 0).then_some(hwnd as u64);
        state.looks.push(RetainedLook {
            state_id,
            seq,
            root_hwnd,
            root_gen,
            elements: state.elements.clone(),
        });
        UiaQueryResult {
            snapshot,
            requested_hwnd,
            seq,
        }
    }

    unsafe fn run_uia_query(
        uia: &IUIAutomation,
        state: &mut WorkerState,
        cache: &Mutex<UiaCacheState>,
        target_app: Option<&str>,
        preferred_hwnd: isize,
    ) -> Result<UiaQueryResult> {
        let Some((mut hwnd, mut rect)) = state.resolve_hwnd(target_app, preferred_hwnd) else {
            state.cached_target_hwnd = 0;
            state.cached_target_rect = [0; 4];
            state.elements.clear();
            state.element_order.clear();
            let empty = AxSnapshot {
                windows: Vec::new(),
                frame: None,
                elements: Vec::new(),
                state_id: None,
                root_hwnd: None,
            };
            return Ok(finish_uia_query(state, cache, 0, 0, empty));
        };
        let requested_hwnd = hwnd.0 as isize;
        let mut budget = super::UiaWalkBudget::starting_at(Instant::now());
        wake_accessibility(state, hwnd);

        let cond = match state.interactive_cond.as_ref() {
            Some(c) => c.clone(),
            None => uia.CreateTrueCondition()?,
        };
        let mut last_error: Option<anyhow::Error> = None;
        let mut array: Option<IUIAutomationElementArray> = None;
        let mut used_cache = false;
        match uia.ElementFromHandle(hwnd) {
            Ok(root) => {
                let root_res = if let Some(req) = state.cache_req.as_ref() {
                    root.FindAllBuildCache(TreeScope_Descendants, &cond, req)
                        .map(|a| (a, true))
                } else {
                    root.FindAll(TreeScope_Descendants, &cond)
                        .map(|a| (a, false))
                };
                match root_res {
                    Ok((found, cached)) => {
                        array = Some(found);
                        used_cache = cached;
                    }
                    Err(err) => {
                        budget.record_error(err.code().0);
                        last_error = Some(anyhow!("UIA descendant walk failed: {err}"));
                    }
                }
            }
            Err(err) => {
                budget.record_error(err.code().0);
                last_error = Some(anyhow!("UIA ElementFromHandle failed: {err}"));
            }
        }
        // Office ribbon popups / flyouts (e.g. Excel Table Styles gallery) can
        // take focus while exposing 0 interactive UIA children on the popup HWND
        // itself. Fall back to walking the owning top-level window when empty,
        // whether target_app is foreground or pinned to an exe.
        if !budget.is_spent() && array.as_ref().map_or(true, |a| a.Length().unwrap_or(0) == 0) {
            if let Ok(owner) = GetWindow(hwnd, GW_OWNER) {
                if !owner.0.is_null() && IsWindow(owner).as_bool() && owner != hwnd {
                    wake_accessibility(state, owner);
                    match uia.ElementFromHandle(owner) {
                        Ok(owner_root) => {
                            let owner_res = if let Some(req) = state.cache_req.as_ref() {
                                owner_root
                                    .FindAllBuildCache(TreeScope_Descendants, &cond, req)
                                    .map(|a| (a, true))
                            } else {
                                owner_root
                                    .FindAll(TreeScope_Descendants, &cond)
                                    .map(|a| (a, false))
                            };
                            match owner_res {
                                Ok((owner_arr, owner_cached)) => {
                                    if owner_arr.Length().unwrap_or(0) > 0 {
                                        hwnd = owner;
                                        array = Some(owner_arr);
                                        used_cache = owner_cached;
                                        if let Some(owner_rect) = {
                                            let mut rc = RECT::default();
                                            let ok_dwm = DwmGetWindowAttribute(
                                                owner,
                                                DWMWA_EXTENDED_FRAME_BOUNDS,
                                                (&mut rc as *mut RECT).cast(),
                                                std::mem::size_of::<RECT>() as u32,
                                            )
                                            .is_ok();
                                            if (ok_dwm || GetWindowRect(owner, &mut rc).is_ok())
                                                && rc.right > rc.left
                                                && rc.bottom > rc.top
                                            {
                                                Some([
                                                    rc.left,
                                                    rc.top,
                                                    rc.right - rc.left,
                                                    rc.bottom - rc.top,
                                                ])
                                            } else {
                                                None
                                            }
                                        } {
                                            rect = owner_rect;
                                        }
                                    }
                                }
                                Err(err) => {
                                    budget.record_error(err.code().0);
                                    last_error =
                                        Some(anyhow!("UIA owner walk failed: {err}"));
                                }
                            }
                        }
                        Err(err) => {
                            budget.record_error(err.code().0);
                            last_error = Some(anyhow!(
                                "UIA owner ElementFromHandle failed: {err}"
                            ));
                        }
                    }
                }
            }
        }
        let mut elements = Vec::with_capacity(64);

        let display_details = crate::displays::cached_display_details().unwrap_or_default();
        let display_rects: Vec<[i32; 4]> = display_details
            .iter()
            .map(|d| [d.left, d.top, d.width_px, d.height_px])
            .collect();
        let window_is_offscreen = super::is_window_rect_offscreen(rect, &display_rects);

        state.cached_target_hwnd = hwnd.0 as isize;
        state.cached_target_rect = rect;
        state.elements.clear();
        state.element_order.clear();
        let mut next_id = 1usize;
        let mut target_pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut target_pid));
        let occlusion = (!window_is_offscreen)
            .then(|| OcclusionSnapshot::capture(hwnd.0 as usize, target_pid));

        if let Some(array_ref) = array.as_ref() {
            collect_uia_array_elements(
                array_ref,
                used_cache,
                rect,
                occlusion.as_ref(),
                window_is_offscreen,
                state,
                &mut elements,
                &mut next_id,
            );
        }

        let hwnd_cls = hwnd_class_name(hwnd);

        // Chromium 138+ orphaned fragment root bug in background mode and UWP
        // `ApplicationFrameWindow` hosts (Calculator, Settings): when top-down
        // ElementFromHandle(hwnd) yields 0 elements (or only title-bar chrome
        // on a UWP frame), walk prioritized visible child HWNDs.
        if super::should_walk_uia_child_hwnds(&hwnd_cls, elements.len()) {
            let uwp_only = !elements.is_empty() && hwnd_cls == "ApplicationFrameWindow";
            let children: Vec<HWND> = collect_prioritized_child_hwnds(hwnd)
                .into_iter()
                .filter(|&child| {
                    !uwp_only || hwnd_class_name(child) == "Windows.UI.Core.CoreWindow"
                })
                .collect();
            super::walk_children_within_budget(children, &mut budget, |child| {
                if super::ax_element_capacity_reached(elements.len()) {
                    return Ok(());
                }
                let child_root = uia.ElementFromHandle(child).map_err(|err| {
                    last_error = Some(anyhow!("UIA child ElementFromHandle failed: {err}"));
                    err.code().0
                })?;
                let child_res = if let Some(req) = state.cache_req.as_ref() {
                    child_root
                        .FindAllBuildCache(TreeScope_Descendants, &cond, req)
                        .map(|a| (a, true))
                } else {
                    child_root
                        .FindAll(TreeScope_Descendants, &cond)
                        .map(|a| (a, false))
                };
                let (child_arr, child_cached) = child_res.map_err(|err| {
                    last_error = Some(anyhow!("UIA child walk failed: {err}"));
                    err.code().0
                })?;
                collect_uia_array_elements(
                    &child_arr,
                    child_cached,
                    rect,
                    occlusion.as_ref(),
                    window_is_offscreen,
                    state,
                    &mut elements,
                    &mut next_id,
                );
                Ok(())
            });
        }

        // Legacy Win32 / Office dialogs (bosa_sdm_XL9, MsoCommandBarPopup) or
        // empty UIA trees fall back to MSAA (oleacc.dll) IAccessible traversal.
        if budget.allows_msaa()
            && !super::ax_element_capacity_reached(elements.len())
            && (elements.is_empty() || super::is_legacy_msaa_class(&hwnd_cls))
        {
            collect_msaa_elements(
                hwnd,
                rect,
                occlusion.as_ref(),
                window_is_offscreen,
                &budget,
                state,
                &mut elements,
                &mut next_id,
            );
        }

        if elements.is_empty() {
            if let Some(err) = last_error {
                return Err(err);
            }
        }
        let snapshot = AxSnapshot {
            windows: vec![rect],
            frame: Some([rect[2].max(1), rect[3].max(1)]),
            elements,
            state_id: None,
            root_hwnd: None,
        };
        Ok(finish_uia_query(
            state,
            cache,
            requested_hwnd,
            hwnd.0 as isize,
            snapshot,
        ))
    }

    unsafe fn run_act_element(
        state: &mut WorkerState,
        cache: &Mutex<UiaCacheState>,
        id: &str,
        action: &str,
        value: Option<&str>,
        expected_state_id: Option<&str>,
    ) -> Result<Option<String>> {
        let current_root = state.resolved_root_hwnd;
        state.sync_root_generation(cache, current_root);
        let (target, cached_is_password, rect, look_root_hwnd) = {
            let look = match expected_state_id {
                Some(state_id) => {
                    let Some(look) = state.looks.get(state_id) else {
                        anyhow::bail!("stale_state: look not found or expired");
                    };
                    if look.root_gen != state.root_gen || look.root_hwnd == 0 {
                        anyhow::bail!("stale_state: root window changed or closed");
                    }
                    let hwnd = HWND(look.root_hwnd as *mut core::ffi::c_void);
                    if !IsWindow(hwnd).as_bool() {
                        anyhow::bail!("stale_state: root window changed or closed");
                    }
                    look
                }
                None => {
                    let Some(look) = state.looks.latest() else {
                        anyhow::bail!(
                            "unknown cached UIA element {id:?}; refresh freefall_ui(op='tree')"
                        );
                    };
                    look
                }
            };
            let Some(cached) = look.elements.get(id) else {
                anyhow::bail!("unknown cached UIA element {id:?}; refresh freefall_ui(op='tree')");
            };
            (
                cached.target.clone(),
                cached.is_password,
                cached.screen_rect,
                look.root_hwnd as isize,
            )
        };
        if is_value_mutating_action(action) && cached_is_password {
            anyhow::bail!("{PROTECTED_PASSWORD_MUTATION_ERROR}");
        }
        match &target {
            CachedTarget::Uia(el) => {
                state.last_target_element = Some(el.clone());
                let root = HWND(look_root_hwnd as *mut core::ffi::c_void);
                match try_invoke_element(el, root, action, value) {
                    Ok(readback) => return Ok(readback),
                    Err(err) if should_propagate_act_error(&err.to_string()) => return Err(err),
                    Err(_) => {}
                }
            }
            CachedTarget::Msaa { acc, child_id } => {
                match acc.accDoDefaultAction(&VARIANT::from(*child_id)) {
                    Ok(()) => return Ok(None),
                    Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                        return Err(super::uia_action_timeout_error());
                    }
                    Err(_) => {}
                }
            }
        }
        let action_lower = action.to_ascii_lowercase();
        // Fallback to window messages targeted at cached HWND + element center
        if look_root_hwnd != 0 {
            let hwnd = HWND(look_root_hwnd as *mut core::ffi::c_void);
            if IsWindow(hwnd).as_bool() {
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, action) {
                    anyhow::bail!("{err}");
                }
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                if matches!(action_lower.as_str(), "set_value" | "set_text" | "type") {
                    let (target_child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                    let child_cls = hwnd_class_name(target_child);
                    if let Some(err) = super::background_unavailable_error(&child_cls, action) {
                        anyhow::bail!("{err}");
                    }
                    for unit in value.unwrap_or("").encode_utf16() {
                        let _ = PostMessageW(target_child, WM_CHAR, WPARAM(unit as usize), LPARAM(0));
                    }
                    return Ok(None);
                } else {
                    let display_details =
                        crate::displays::cached_display_details().unwrap_or_default();
                    let display_rects: Vec<[i32; 4]> = display_details
                        .iter()
                        .map(|d| [d.left, d.top, d.width_px, d.height_px])
                        .collect();
                    let window_is_offscreen =
                        super::is_window_rect_offscreen(state.cached_target_rect, &display_rects);
                    if !window_is_offscreen {
                        let mut target_pid = 0u32;
                        GetWindowThreadProcessId(hwnd, Some(&mut target_pid));
                        if let crate::window_find::PointOcclusion::Occluded {
                            blocker_exe,
                            blocker_title,
                            ..
                        } = crate::window_find::check_point_occlusion(
                            look_root_hwnd as usize,
                            target_pid,
                            cx,
                            cy,
                        ) {
                            anyhow::bail!("occluded by {blocker_exe} ({blocker_title})");
                        }
                    }
                    post_click_child(hwnd, cx, cy, MouseButton::Left, 1);
                    return Ok(None);
                }
            }
        }
        anyhow::bail!("could not perform {action} on element {id}")
    }

    unsafe fn run_background_action(
        uia: Option<&IUIAutomation>,
        state: &mut WorkerState,
        cache: &Mutex<UiaCacheState>,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
        preferred_hwnd: isize,
    ) -> Result<()> {
        let (hwnd, rect) = state
            .resolve_hwnd(Some(target_app), preferred_hwnd)
            .ok_or_else(|| anyhow!("target window {target_app:?} not found"))?;

        // PrintWindow captures the full GetWindowRect frame (including DWM shadow border),
        // so map frame pixels against GetWindowRect (falling back to extended bounds `rect`).
        let capture_rect = {
            let mut wr = RECT::default();
            if GetWindowRect(hwnd, &mut wr).is_ok() && wr.right > wr.left && wr.bottom > wr.top {
                [wr.left, wr.top, wr.right - wr.left, wr.bottom - wr.top]
            } else {
                rect
            }
        };
        let map_screen_px = |sx: i32, sy: i32| -> (i32, i32) {
            super::map_frame_to_window_px(sx, sy, capture_rect, mapping.shot_w, mapping.shot_h)
        };

        match cmd {
            ParsedCommand::Click { x, y, button, count } => {
                let (px, py) = map_screen_px(*x, *y);
                if *button == MouseButton::Left && *count == 1 {
                    if let Some(auto) = uia {
                        // Refresh cached tree of target_hwnd instead of global ElementFromPoint (safe when occluded or parked off-screen!)
                        if state.cached_target_hwnd != hwnd.0 as isize
                            || state.cached_target_rect != rect
                            || state.elements.is_empty()
                        {
                            let _ = run_uia_query(
                                auto,
                                state,
                                cache,
                                Some(target_app),
                                preferred_hwnd,
                            );
                        }
                        let best_id = super::find_click_hit_id(
                            state.element_order.iter().filter_map(|id| {
                                state.elements.get(id).map(|c| (id.as_str(), c.screen_rect))
                            }),
                            px,
                            py,
                            8,
                        );
                        if let Some(id) = best_id {
                            if let Some(c) = state.elements.get(&id) {
                                match &c.target {
                                    CachedTarget::Uia(el) => {
                                        let el = el.clone();
                                        state.last_target_element = Some(el.clone());
                                        match try_invoke_element(&el, hwnd, "invoke", None) {
                                            Ok(_) => return Ok(()),
                                            Err(err)
                                                if should_propagate_act_error(&err.to_string()) =>
                                            {
                                                return Err(err);
                                            }
                                            Err(_) => {}
                                        }
                                    }
                                    CachedTarget::Msaa { acc, child_id } => {
                                        match acc.accDoDefaultAction(&VARIANT::from(*child_id)) {
                                            Ok(()) => return Ok(()),
                                            Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                                                return Err(super::uia_action_timeout_error());
                                            }
                                            Err(_) => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "click") {
                    anyhow::bail!("{err}");
                }
                post_click_child(hwnd, px, py, *button, *count);
            }
            ParsedCommand::Double { x, y } => {
                let (px, py) = map_screen_px(*x, *y);
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "double_click") {
                    anyhow::bail!("{err}");
                }
                post_click_child(hwnd, px, py, MouseButton::Left, 2);
            }
            ParsedCommand::Move { x, y } => {
                let (px, py) = map_screen_px(*x, *y);
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "move") {
                    anyhow::bail!("{err}");
                }
                let (child, pt) = resolve_deepest_child(hwnd, POINT { x: px, y: py });
                let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
                let _ = PostMessageW(child, WM_MOUSEMOVE, WPARAM(0), lp);
            }
            ParsedCommand::Scroll { x, y, dy, .. } => {
                let (px, py) = map_screen_px(*x, *y);
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "scroll") {
                    anyhow::bail!("{err}");
                }
                let (child, pt) = resolve_deepest_child(hwnd, POINT { x: px, y: py });
                let lp = LPARAM((((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)) as isize);
                let delta = (((-*dy) * 120) as i16 as u16 as usize) << 16;
                let _ = PostMessageW(child, WM_MOUSEWHEEL, WPARAM(delta), lp);
            }
            ParsedCommand::TypeText { text } => {
                // 1. Prefer the last interacted element in this target window (never steal foreground focus).
                if let Some(el) = state.last_target_element.as_ref() {
                    ensure_not_password_element(el)?;
                    if let Ok(vp) =
                        el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    {
                        if ensure_value_pattern_writable(&vp).is_ok() {
                            match vp.SetValue(&BSTR::from(text)) {
                                Ok(()) => return Ok(()),
                                Err(err) if super::is_uia_timeout_hr(err.code().0) => {
                                    return Err(super::uia_action_timeout_error());
                                }
                                Err(_) => {}
                            }
                        }
                    }
                }
                // 2. Otherwise search target window's cached tree for focused or Edit/Document control.
                if let Some(auto) = uia {
                    if state.cached_target_hwnd != hwnd.0 as isize
                        || state.cached_target_rect != rect
                        || state.elements.is_empty()
                    {
                        let _ = run_uia_query(
                            auto,
                            state,
                            cache,
                            Some(target_app),
                            preferred_hwnd,
                        );
                    }
                    let mut chosen: Option<&CachedEl> = state
                        .element_order
                        .iter()
                        .filter_map(|id| state.elements.get(id))
                        .find(|c| c.has_focus);
                    if chosen.is_none() {
                        chosen = state
                            .element_order
                            .iter()
                            .filter_map(|id| state.elements.get(id))
                            .find(|c| {
                                c.control_type == UIA_EditControlTypeId.0
                                    || c.control_type == UIA_DocumentControlTypeId.0
                            });
                    }
                    if let Some(c) = chosen {
                        if c.is_password {
                            anyhow::bail!("{PROTECTED_PASSWORD_MUTATION_ERROR}");
                        }
                        if let CachedTarget::Uia(el) = &c.target {
                            ensure_not_password_element(el)?;
                            if let Ok(vp) = el
                                .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                            {
                                if ensure_value_pattern_writable(&vp).is_ok() {
                                    match vp.SetValue(&BSTR::from(text)) {
                                        Ok(()) => {
                                            state.last_target_element = Some(el.clone());
                                            return Ok(());
                                        }
                                        Err(err)
                                            if super::is_uia_timeout_hr(err.code().0) =>
                                        {
                                            return Err(super::uia_action_timeout_error());
                                        }
                                        Err(_) => {}
                                    }
                                }
                            }
                        }
                    }
                }
                // 3. Fallback: send ordered WM_CHAR with repeat=1 and scan code to deepest child.
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "type") {
                    anyhow::bail!("{err}");
                }
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                let (child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                let child_cls = hwnd_class_name(child);
                if let Some(err) = super::background_unavailable_error(&child_cls, "type") {
                    anyhow::bail!("{err}");
                }
                use windows::Win32::UI::Input::KeyboardAndMouse::{
                    MapVirtualKeyW, VkKeyScanW, MAPVK_VK_TO_VSC,
                };
                use windows::Win32::UI::WindowsAndMessaging::{
                    SendMessageTimeoutW, SMTO_ABORTIFHUNG,
                };
                for unit in text.encode_utf16() {
                    let vk_packed = VkKeyScanW(unit);
                    let scan = if vk_packed != -1 {
                        MapVirtualKeyW((vk_packed & 0xFF) as u32, MAPVK_VK_TO_VSC)
                    } else {
                        0
                    };
                    let lparam = LPARAM(super::wm_char_lparam(scan));
                    let _ = SendMessageTimeoutW(
                        child,
                        WM_CHAR,
                        WPARAM(unit as usize),
                        lparam,
                        SMTO_ABORTIFHUNG,
                        150,
                        None,
                    );
                }
            }
            ParsedCommand::Press { keys } => {
                if let Some(err_msg) = super::background_modifier_combo_error(keys) {
                    anyhow::bail!("{err_msg}");
                }
                let cls = hwnd_class_name(hwnd);
                if let Some(err) = super::background_unavailable_error(&cls, "press") {
                    anyhow::bail!("{err}");
                }
                let cx = rect[0] + rect[2] / 2;
                let cy = rect[1] + rect[3] / 2;
                let (child, _) = resolve_deepest_child(hwnd, POINT { x: cx, y: cy });
                for k in keys {
                    if let Some((vk, _)) = win_vk_for_key(k) {
                        let _ = PostMessageW(child, WM_KEYDOWN, WPARAM(vk as usize), LPARAM(1));
                    }
                }
                for k in keys.iter().rev() {
                    if let Some((vk, _)) = win_vk_for_key(k) {
                        let _ = PostMessageW(
                            child,
                            WM_KEYUP,
                            WPARAM(vk as usize),
                            LPARAM(0xC000_0001u32 as isize),
                        );
                    }
                }
            }
            ParsedCommand::Wait { ms } => {
                std::thread::sleep(std::time::Duration::from_millis(*ms as u64));
            }
            _ => {}
        }
        Ok(())
    }

    unsafe fn configure_uia_timeouts(uia: &IUIAutomation) {
        // CUIAutomation8 / recent CUIAutomation instances expose
        // IUIAutomation2. Missing support is non-fatal: continue with defaults.
        let Ok(uia2) = uia.cast::<IUIAutomation2>() else {
            return;
        };
        let _ = uia2.SetConnectionTimeout(super::UIA_CONNECTION_TIMEOUT_MS);
        let _ = uia2.SetTransactionTimeout(super::UIA_TRANSACTION_TIMEOUT_MS);
    }

    pub unsafe fn worker_loop(
        rx: mpsc::Receiver<ComJob>,
        cache: Arc<Mutex<UiaCacheState>>,
        activity: Option<Arc<ActivityGate>>,
        preferred_hwnd: Arc<AtomicIsize>,
    ) {
        // Initialize COM and CUIAutomation lazily on the first job so pure in-memory
        // cache tests never touch COM/UIAutomationCore, and release every COM interface
        // strictly BEFORE CoUninitialize().
        let mut com_initialized = false;
        let mut uia: Option<Result<IUIAutomation, windows::core::Error>> = None;
        let mut state: Option<WorkerState> = None;

        while let Ok(job) = rx.recv() {
            if uia.is_none() {
                com_initialized = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
                let created: Result<IUIAutomation, windows::core::Error> =
                    CoCreateInstance(&CUIAutomation8, None, CLSCTX_ALL)
                        .or_else(|_| CoCreateInstance(&CUIAutomation, None, CLSCTX_ALL));
                if let Ok(auto) = &created {
                    configure_uia_timeouts(auto);
                }
                state = Some(WorkerState::new(created.as_ref().ok()));
                uia = Some(created);
            }
            let uia_ref = uia.as_ref().expect("uia initialized");
            let state_mut = state.as_mut().expect("state initialized");
            match job {
                ComJob::Warm => {}
                ComJob::Query {
                    target_app,
                    reuse_max_age_ms,
                    reply,
                } => {
                    // A background refresh that ran while this query waited in
                    // the job queue may have walked the same window already.
                    let reusable = reuse_max_age_ms.and_then(|max_age_ms| {
                        warm_snapshot(cache.as_ref(), target_app.as_deref(), max_age_ms)
                    });
                    if let Some(snapshot) = reusable {
                        let _ = reply.send(Ok(snapshot));
                        continue;
                    }
                    let expected_generation = lock_cache(cache.as_ref()).invalidation_generation;
                    let preferred = preferred_hwnd.load(Ordering::Acquire);
                    let res = match uia_ref {
                        Ok(auto) => run_uia_query(
                            auto,
                            state_mut,
                            cache.as_ref(),
                            target_app.as_deref(),
                            preferred,
                        )
                        .map(|result| {
                            store_fresh_snapshot_with_seq(
                                cache.as_ref(),
                                target_app.as_deref(),
                                result.requested_hwnd,
                                result.seq,
                                &result.snapshot,
                                expected_generation,
                            );
                            CachedUiaSnapshot::from_walk(result.snapshot, result.seq)
                        }),
                        Err(e) => Err(anyhow!("CUIAutomation unavailable: {e}")),
                    };
                    let _ = reply.send(res);
                }
                ComJob::RefreshCache { target_app } => {
                    if activity.as_ref().is_some_and(|gate| !gate.is_active()) {
                        let mut state = lock_cache(cache.as_ref());
                        let current = state.invalidation_generation;
                        if state.refresh_in_flight_gen == Some(current) {
                            state.refresh_in_flight_gen = None;
                        }
                        continue;
                    }
                    let expected_generation = {
                        let mut state = lock_cache(cache.as_ref());
                        let current = state.invalidation_generation;
                        state.refresh_in_flight_gen = Some(current);
                        current
                    };
                    let preferred = preferred_hwnd.load(Ordering::Acquire);
                    if let Ok(auto) = uia_ref {
                        if let Ok(result) = run_uia_query(
                            auto,
                            state_mut,
                            cache.as_ref(),
                            target_app.as_deref(),
                            preferred,
                        ) {
                            store_fresh_snapshot_with_seq(
                                cache.as_ref(),
                                target_app.as_deref(),
                                result.requested_hwnd,
                                result.seq,
                                &result.snapshot,
                                expected_generation,
                            );
                        }
                    }
                    let mut state = lock_cache(cache.as_ref());
                    if state.refresh_in_flight_gen == Some(expected_generation) {
                        state.refresh_in_flight_gen = None;
                    }
                }
                ComJob::Act {
                    cmd,
                    target_app,
                    mapping,
                    reply,
                } => {
                    let preferred = preferred_hwnd.load(Ordering::Acquire);
                    let res = run_background_action(
                        uia_ref.as_ref().ok(),
                        state_mut,
                        cache.as_ref(),
                        &cmd,
                        &target_app,
                        &mapping,
                        preferred,
                    );
                    let _ = reply.send(res);
                }
                ComJob::ActElement {
                    id,
                    action,
                    value,
                    expected_state_id,
                    reply,
                } => {
                    let res = run_act_element(
                        state_mut,
                        cache.as_ref(),
                        &id,
                        &action,
                        value.as_deref(),
                        expected_state_id.as_deref(),
                    );
                    let _ = reply.send(res);
                }
            }
        }
        // Release all COM interfaces before uninitializing the apartment.
        drop(state);
        drop(uia);
        if com_initialized {
            CoUninitialize();
        }
    }
}

fn com_worker_loop(
    rx: mpsc::Receiver<ComJob>,
    cache: Arc<Mutex<UiaCacheState>>,
    activity: Option<Arc<ActivityGate>>,
    preferred_hwnd: Arc<AtomicIsize>,
) {
    #[cfg(windows)]
    unsafe {
        win_uia::worker_loop(rx, cache, activity, preferred_hwnd);
    }

    #[cfg(not(windows))]
    {
        let _ = preferred_hwnd;
        while let Ok(job) = rx.recv() {
            match job {
                ComJob::Warm => {}
                ComJob::Query {
                    target_app,
                    reuse_max_age_ms,
                    reply,
                } => {
                    let reusable = reuse_max_age_ms.and_then(|max_age_ms| {
                        warm_snapshot(cache.as_ref(), target_app.as_deref(), max_age_ms)
                    });
                    if let Some(snapshot) = reusable {
                        let _ = reply.send(Ok(snapshot));
                        continue;
                    }
                    let snapshot = AxSnapshot {
                        windows: Vec::new(),
                        frame: None,
                        elements: Vec::new(),
                        state_id: None,
                        root_hwnd: None,
                    };
                    let seq = store_fresh_snapshot(
                        cache.as_ref(),
                        target_app.as_deref(),
                        0,
                        &snapshot,
                    );
                    let _ = reply.send(Ok(CachedUiaSnapshot::from_walk(snapshot, seq)));
                }
                ComJob::RefreshCache { target_app } => {
                    if activity.as_ref().is_some_and(|gate| !gate.is_active()) {
                        let mut state = lock_cache(cache.as_ref());
                        let current = state.invalidation_generation;
                        if state.refresh_in_flight_gen == Some(current) {
                            state.refresh_in_flight_gen = None;
                        }
                        continue;
                    }
                    let snapshot = AxSnapshot {
                        windows: Vec::new(),
                        frame: None,
                        elements: Vec::new(),
                        state_id: None,
                        root_hwnd: None,
                    };
                    let _ = store_fresh_snapshot(
                        cache.as_ref(),
                        target_app.as_deref(),
                        0,
                        &snapshot,
                    );
                    let mut state = lock_cache(cache.as_ref());
                    let current = state.invalidation_generation;
                    if state.refresh_in_flight_gen == Some(current) {
                        state.refresh_in_flight_gen = None;
                    }
                }
                ComJob::Act { reply, .. } => {
                    let _ = reply.send(Err(anyhow!("Windows UIA only runs on Windows")));
                }
                ComJob::ActElement { reply, .. } => {
                    let _ = reply.send(Err(anyhow!("Windows UIA only runs on Windows")));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_element(id: &str, role: &str, title: &str) -> AxElement {
        AxElement {
            id: id.to_string(),
            role: role.to_string(),
            title: title.to_string(),
            description: String::new(),
            value: String::new(),
            state: None,
            x: 10,
            y: 20,
            w: 100,
            h: 30,
            patterns: vec!["invoke".to_string()],
            enabled: Some(true),
            is_password: None,
            occluded: None,
        }
    }

    #[cfg(windows)]
    fn current_test_hwnd() -> isize {
        unsafe { windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow().0 as isize }
    }

    #[cfg(not(windows))]
    fn current_test_hwnd() -> isize {
        0
    }

    fn seed_warm_cache(
        actuator: &WinBackgroundActuator,
        target_app: Option<&str>,
        elements: Vec<AxElement>,
    ) {
        let normalized = normalize_target_app(target_app);
        let hwnd = current_test_hwnd();
        let key = UiaCacheKey {
            target_app: normalized.clone(),
            hwnd,
        };
        let mut cache = lock_cache(&actuator.cache);
        cache.next_seq = 7;
        cache.entries.clear();
        cache.entries.insert(
            key,
            UiaCacheEntry {
                seq: 7,
                captured_at: Instant::now(),
                target_rect: None,
                elements,
                dirty: false,
                last_refresh_trigger: None,
                state_id: None,
                root_hwnd: None,
            },
        );
        cache.last_query_target = Some(normalized);
    }

    #[test]
    fn cache_hit_within_max_age_returns_cached_snapshot_without_com_walk() {
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            Some("  Notepad.EXE "),
            vec![sample_element("e1", "Button", "Save")],
        );

        let cached = actuator
            .query_cached(Some("notepad.exe"), 1_000, false)
            .expect("warm cache query");

        assert!(cached.from_cache);
        assert_eq!(cached.seq, 7);
        assert!(cached.age_ms <= 1_000);
        assert_eq!(cached.elements.len(), 1);
        assert_eq!(cached.elements[0].id, "e1");
        assert_eq!(cached.elements[0].title, "Save");
    }

    #[test]
    fn fresh_and_invalidated_queries_never_return_stale_snapshots() {
        let target = Some("no-such-app-freefall-cache-test");
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            target,
            vec![sample_element("e9", "Button", "Stale")],
        );

        let forced_fresh = actuator
            .query_cached(target, 60_000, true)
            .expect("forced fresh query");
        assert!(!forced_fresh.from_cache);
        assert_eq!(forced_fresh.age_ms, 0);
        assert!(forced_fresh.elements.iter().all(|e| e.title != "Stale"));

        seed_warm_cache(
            &actuator,
            target,
            vec![sample_element("e9", "Button", "Stale")],
        );
        actuator.invalidate_cache();
        let after_invalidate = actuator
            .query_cached(target, 60_000, false)
            .expect("post-invalidation query");
        assert!(!after_invalidate.from_cache);
        assert!(after_invalidate.elements.iter().all(|e| e.title != "Stale"));
    }

    #[test]
    fn ax_query_cache_serves_recent_snapshots_and_expires_older_ones() {
        let target = Some("ax-query-age");
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            target,
            vec![sample_element("e1", "Button", "Save")],
        );
        let hwnd = current_test_hwnd();
        let cache = lock_cache(&actuator.cache);
        let captured_at = cache
            .entries
            .values()
            .next()
            .expect("seeded entry")
            .captured_at;
        let is_served_after = |age_ms: u64| {
            lookup_cached_snapshot(
                &cache,
                normalize_target_app(target),
                hwnd,
                captured_at + Duration::from_millis(age_ms),
                AX_QUERY_MAX_AGE_MS,
            )
            .is_some()
        };

        assert!(is_served_after(0));
        assert!(is_served_after(300));
        assert!(
            !is_served_after(301),
            "an agent must not click elements from an outdated tree"
        );
    }

    #[test]
    fn queued_query_reuses_a_snapshot_stored_while_it_waited() {
        let target = Some("no-such-app-freefall-queued-query");
        let actuator = WinBackgroundActuator::new();
        // The cache is warm by the time the worker takes the job, as after a
        // background refresh that was queued ahead of the query.
        let query_from_queue = |reuse_max_age_ms| {
            seed_warm_cache(
                &actuator,
                target,
                vec![sample_element("e1", "Button", "Refreshed")],
            );
            actuator
                .query_worker(target, reuse_max_age_ms)
                .expect("queued query")
        };

        let reused = query_from_queue(Some(AX_QUERY_MAX_AGE_MS));
        assert!(reused.from_cache, "the tree must not be walked twice");
        assert_eq!(reused.elements[0].title, "Refreshed");

        let forced_fresh = query_from_queue(None);
        assert!(!forced_fresh.from_cache, "fresh queries always walk");
        assert!(forced_fresh.elements.is_empty());
    }

    #[test]
    fn stale_in_flight_uia_walk_cannot_clear_dirty_after_invalidation() {
        let target = Some("stale-walk-race");
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            target,
            vec![sample_element("e1", "Button", "Before click")],
        );

        let hwnd = current_test_hwnd();
        let stale_snapshot = AxSnapshot {
            windows: vec![[0, 0, 800, 600]],
            frame: Some([800, 600]),
            elements: vec![sample_element("e1", "Button", "Before click")],
            state_id: None,
            root_hwnd: None,
        };
        let (gen_before, seq) = {
            let mut cache = lock_cache(&actuator.cache);
            cache.next_seq = cache.next_seq.saturating_add(1);
            (cache.invalidation_generation, cache.next_seq)
        };

        // Click/invalidation happens while the background walk is still running.
        actuator.invalidate_cache();

        let stored = store_fresh_snapshot_with_seq(
            &actuator.cache,
            target,
            hwnd,
            seq,
            &stale_snapshot,
            gen_before,
        );
        assert!(
            !stored,
            "a walk from before invalidation must not be stored as fresh"
        );

        let cache = lock_cache(&actuator.cache);
        let key = UiaCacheKey {
            target_app: normalize_target_app(target),
            hwnd,
        };
        let entry = cache.entries.get(&key).expect("cached target entry remains");
        assert!(
            entry.dirty,
            "invalidation must keep the entry dirty after stale walk finishes"
        );
        assert!(
            lookup_cached_snapshot(
                &cache,
                normalize_target_app(target),
                hwnd,
                Instant::now(),
                60_000,
            )
            .is_none(),
            "dirty entry must not be served as a warm cache hit"
        );
        let current_generation = cache.invalidation_generation;
        assert_ne!(current_generation, gen_before);
        drop(cache);

        // A walk started after invalidation may refresh the cache normally.
        let fresh_snapshot = AxSnapshot {
            windows: vec![[0, 0, 800, 600]],
            frame: Some([800, 600]),
            elements: vec![sample_element("e1", "Button", "After click")],
            state_id: None,
            root_hwnd: None,
        };
        let stored = store_fresh_snapshot_with_seq(
            &actuator.cache,
            target,
            hwnd,
            seq + 1,
            &fresh_snapshot,
            current_generation,
        );
        assert!(stored, "walk from current generation refreshes cache");
        let cache = lock_cache(&actuator.cache);
        let hit = lookup_cached_snapshot(
            &cache,
            normalize_target_app(target),
            hwnd,
            Instant::now(),
            60_000,
        )
        .expect("post-invalidation fresh snapshot is cacheable");
        assert_eq!(hit.elements[0].title, "After click");
    }

    /// The first query of a starting WinUI3 app saw no elements, and the cache
    /// kept answering with that empty tree after the UI had appeared.
    #[test]
    fn empty_tree_of_a_starting_app_is_never_served_from_the_cache() {
        let target = Some("starting-app");
        let hwnd = current_test_hwnd();
        let cache = Mutex::new(UiaCacheState::default());
        let store_and_look_up = |elements: Vec<AxElement>| {
            let snapshot = AxSnapshot {
                windows: vec![[0, 0, 800, 600]],
                frame: Some([800, 600]),
                elements,
                state_id: None,
                root_hwnd: None,
            };
            store_fresh_snapshot(&cache, target, hwnd, &snapshot);
            lookup_cached_snapshot(
                &lock_cache(&cache),
                normalize_target_app(target),
                hwnd,
                Instant::now(),
                AX_QUERY_MAX_AGE_MS,
            )
        };

        assert!(store_and_look_up(Vec::new()).is_none());
        let mounted = store_and_look_up(vec![sample_element("e1", "Button", "Brush")]);
        assert_eq!(mounted.expect("a filled tree is cached").elements.len(), 1);
    }

    #[test]
    fn foreground_target_aliases_cache_by_hwnd_and_miss_after_foreground_switch() {
        let actuator = WinBackgroundActuator::new();
        let expected_key = Some(FOREGROUND_TARGET_KEY.to_string());
        for alias in [None, Some(""), Some("   "), Some("foreground"), Some(" ACTIVE ")] {
            assert_eq!(normalize_target_app(alias), expected_key);
        }

        let first = AxSnapshot {
            windows: vec![[0, 0, 800, 600]],
            frame: Some([800, 600]),
            elements: vec![sample_element("e1", "Button", "First Window")],
            state_id: None,
            root_hwnd: None,
        };
        let second = AxSnapshot {
            windows: vec![[0, 0, 1024, 768]],
            frame: Some([1024, 768]),
            elements: vec![sample_element("e2", "Button", "Second Window")],
            state_id: None,
            root_hwnd: None,
        };

        store_fresh_snapshot(&actuator.cache, None, 0x1001, &first);
        let now = Instant::now();
        {
            let cache = lock_cache(&actuator.cache);
            let hit = lookup_cached_snapshot(
                &cache,
                normalize_target_app(Some("")),
                0x1001,
                now,
                60_000,
            )
            .expect("foreground cache hit for current hwnd");
            assert!(hit.from_cache);
            assert_eq!(hit.elements[0].title, "First Window");
            assert!(
                lookup_cached_snapshot(
                    &cache,
                    normalize_target_app(Some("foreground")),
                    0x2002,
                    now,
                    60_000,
                )
                .is_none(),
                "switching foreground hwnd must miss the stale snapshot"
            );
        }

        store_fresh_snapshot(&actuator.cache, Some("active"), 0x2002, &second);
        let cache = lock_cache(&actuator.cache);
        let switched = lookup_cached_snapshot(
            &cache,
            normalize_target_app(None),
            0x2002,
            now,
            60_000,
        )
        .expect("foreground cache hit for new hwnd");
        assert_eq!(switched.elements[0].title, "Second Window");
        assert!(
            lookup_cached_snapshot(
                &cache,
                normalize_target_app(Some("")),
                0x1001,
                now,
                60_000,
            )
            .is_none(),
            "old foreground hwnd snapshot must be invalidated"
        );
    }

    #[test]
    fn explicit_target_cache_remains_separate_from_foreground_cache() {
        let actuator = WinBackgroundActuator::new();
        assert_eq!(
            normalize_target_app(Some("  Notepad.EXE ")),
            Some("notepad.exe".to_string())
        );

        let explicit = AxSnapshot {
            windows: vec![[10, 20, 300, 200]],
            frame: Some([300, 200]),
            elements: vec![sample_element("e2", "Button", "Notepad Save")],
            state_id: None,
            root_hwnd: None,
        };
        let foreground = AxSnapshot {
            windows: vec![[0, 0, 800, 600]],
            frame: Some([800, 600]),
            elements: vec![sample_element("e1", "Button", "Foreground Save")],
            state_id: None,
            root_hwnd: None,
        };

        store_fresh_snapshot(&actuator.cache, Some(" Notepad.exe "), 0x1234, &explicit);
        store_fresh_snapshot(&actuator.cache, Some(""), 0x5678, &foreground);
        let now = Instant::now();
        let cache = lock_cache(&actuator.cache);

        let explicit_hit = lookup_cached_snapshot(
            &cache,
            normalize_target_app(Some("notepad.exe")),
            0x1234,
            now,
            60_000,
        )
        .expect("explicit target cache hit");
        assert_eq!(explicit_hit.elements[0].title, "Notepad Save");

        let foreground_hit = lookup_cached_snapshot(
            &cache,
            normalize_target_app(Some("foreground")),
            0x5678,
            now,
            60_000,
        )
        .expect("foreground cache hit");
        assert_eq!(foreground_hit.elements[0].title, "Foreground Save");

        assert!(
            lookup_cached_snapshot(
                &cache,
                normalize_target_app(Some("notepad.exe")),
                0x5678,
                now,
                60_000,
            )
            .is_none(),
            "explicit targets must not resolve the foreground hwnd"
        );
        assert!(
            lookup_cached_snapshot(
                &cache,
                normalize_target_app(None),
                0x1234,
                now,
                60_000,
            )
            .is_none(),
            "foreground queries must not reuse an explicit target snapshot"
        );
    }

    #[test]
    fn find_cached_element_resolves_ui_ids_and_case_insensitive_names() {
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            Some("notepad"),
            vec![
                sample_element("e1", "Button", "Save File"),
                sample_element("e2", "Button", "Cancel"),
                sample_element("e3", "Edit", "Search Box"),
            ],
        );

        let by_ui_id = actuator
            .find_cached_element(Some("notepad"), "ui#e2", true)
            .expect("ui# id lookup")
            .expect("element e2");
        assert_eq!(by_ui_id.id, "e2");
        assert_eq!(by_ui_id.title, "Cancel");

        let by_plain_id = actuator
            .find_cached_element(Some("notepad"), "E1", true)
            .expect("plain id lookup")
            .expect("element e1");
        assert_eq!(by_plain_id.id, "e1");

        let by_name = actuator
            .find_cached_element(Some("notepad"), "SAVE f", false)
            .expect("name lookup")
            .expect("Save File element");
        assert_eq!(by_name.id, "e1");

        let by_role = actuator
            .find_cached_element(Some("notepad"), "edit", false)
            .expect("role lookup")
            .expect("Edit element");
        assert_eq!(by_role.id, "e3");
    }

    #[test]
    fn cached_query_latency_is_under_one_millisecond() {
        let actuator = WinBackgroundActuator::new();
        let elements = (0..64)
            .map(|index| {
                sample_element(
                    &format!("e{}", index + 1),
                    "Button",
                    &format!("Button {index}"),
                )
            })
            .collect();
        seed_warm_cache(&actuator, Some("latency-probe"), elements);

        let iterations = 200u32;
        let mut samples_us = Vec::with_capacity(iterations as usize);
        for _ in 0..iterations {
            let start = Instant::now();
            let snapshot = actuator
                .query_cached(Some("latency-probe"), 60_000, false)
                .expect("cached query");
            samples_us.push(start.elapsed().as_nanos() as f64 / 1_000.0);
            assert!(snapshot.from_cache);
            assert_eq!(snapshot.elements.len(), 64);
        }
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let avg_us = samples_us.iter().sum::<f64>() / f64::from(iterations);
        let p95_us = samples_us[(iterations as usize * 95 / 100).min(samples_us.len() - 1)];
        let max_us = *samples_us.last().unwrap_or(&0.0);
        println!(
            "cached query latency: avg={avg_us:.1}us p95={p95_us:.1}us max={max_us:.1}us (n={iterations}, elements=64)"
        );
        assert!(
            avg_us < 1_000.0,
            "cached query average {avg_us:.1}us exceeded 1ms"
        );
    }

    #[test]
    fn map_frame_to_window_px_maps_offscreen_parked_window_coordinates() {
        let win_rect = [12_000, 0, 1938, 1158];
        let (px, py) = map_frame_to_window_px(749, 81, win_rect, 1366, 811);
        assert_eq!(px, 13_063);
        assert_eq!(py, 116);

        let (origin_x, origin_y) = map_frame_to_window_px(0, 0, win_rect, 1366, 811);
        assert_eq!((origin_x, origin_y), (12_000, 0));
    }

    #[test]
    fn offscreen_window_detection_and_bounds_check() {
        let displays = [[0, 0, 1920, 1200], [-2560, -949, 2560, 1440]];
        assert!(!is_window_rect_offscreen([100, 100, 800, 600], &displays));
        assert!(!is_window_rect_offscreen([-2000, -500, 800, 600], &displays));
        assert!(is_window_rect_offscreen([12_000, 0, 1938, 1158], &displays));

        let parked = [12_000, 0, 1938, 1158];
        assert!(is_rect_inside_window(parked, 13_050, 100, 24, 24));
        assert!(!is_rect_inside_window(parked, 100, 100, 24, 24));
        assert!(!is_rect_inside_window(parked, 13_050, 100, 0, 24));
    }

    #[test]
    fn find_click_hit_id_prefers_smallest_exact_match_and_allows_small_edge_padding() {
        let els = [
            ("group", [12_921, 98, 412, 117]),
            ("dark_red", [13_034, 99, 30, 30]),
            ("green", [13_154, 99, 30, 30]),
        ];
        // Exact hit inside nested swatch picks swatch over enclosing group.
        assert_eq!(
            find_click_hit_id(els, 13_050, 110, 8).as_deref(),
            Some("dark_red")
        );
        // 1px past right edge of Green (from DWM border rounding) still resolves Green when no inner box owns it.
        let swatches_only = [
            ("dark_red", [13_034, 99, 30, 30]),
            ("green", [13_154, 99, 30, 30]),
        ];
        assert_eq!(
            find_click_hit_id(swatches_only, 13_185, 115, 8).as_deref(),
            Some("green")
        );
        // Far away click does not match.
        assert_eq!(find_click_hit_id(swatches_only, 13_300, 115, 8), None);
    }

    fn boxed_element(
        id: &str,
        role: &str,
        title: &str,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> AxElement {
        AxElement {
            id: id.to_string(),
            role: role.to_string(),
            title: title.to_string(),
            description: String::new(),
            value: String::new(),
            state: None,
            x,
            y,
            w,
            h,
            patterns: vec!["invoke".to_string()],
            enabled: Some(true),
            is_password: None,
            occluded: None,
        }
    }

    #[test]
    fn fuzzy_find_prefers_the_exact_title_and_reports_uniqueness() {
        let elements = vec![
            boxed_element("e1", "Button", "Speichern", 10, 20, 100, 30),
            boxed_element("e2", "Button", "Abbrechen", 130, 20, 100, 30),
        ];

        let exact = find_element_fuzzy(&elements, "Speichern", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("exact title");
        assert_eq!(exact.tier, "exact");
        assert_eq!(exact.score, 1.0);
        assert!(exact.unique);
        assert_eq!(exact.candidate_count, 1);
        assert_eq!(exact.element.id, "e1");

        // Case, surrounding whitespace and a trailing ellipsis still hit Tier 1.
        for query in ["  SPEICHERN ", "Speichern...", "speichern…"] {
            let found = find_element_fuzzy(&elements, query, None, FUZZY_THRESHOLD_DEFAULT)
                .unwrap_or_else(|| panic!("normalized exact match for {query:?}"));
            assert_eq!(found.tier, "exact");
            assert!(found.unique);
        }

        assert!(find_element_fuzzy(&elements, "", None, FUZZY_THRESHOLD_DEFAULT).is_none());
        assert!(find_element_fuzzy(&elements, "   ", None, FUZZY_THRESHOLD_DEFAULT).is_none());
        assert!(find_element_fuzzy(&elements, "Drucken", None, FUZZY_THRESHOLD_DEFAULT).is_none());

        // Role filter narrows before scoring.
        assert!(find_element_fuzzy(&elements, "Speichern", Some("Edit"), FUZZY_THRESHOLD_DEFAULT).is_none());
        let by_role = find_element_fuzzy(&elements, "speichern", Some("button"), FUZZY_THRESHOLD_DEFAULT)
            .expect("role filtered");
        assert_eq!(by_role.element.id, "e1");
    }

    #[test]
    fn fuzzy_find_accepts_typos_ellipsis_and_short_substrings() {
        let elements = vec![boxed_element("e1", "Button", "Speichern unter...", 10, 20, 160, 30)];

        let typo = find_element_fuzzy(&elements, "Speichern untr", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("one-character typo");
        assert_eq!(typo.tier, "fuzzy");
        assert!(typo.score >= FUZZY_THRESHOLD_DEFAULT, "score {}", typo.score);
        assert!(typo.unique);

        // The trailing ellipsis on the element title is trimmed, not compared.
        let ellipsis = find_element_fuzzy(&elements, "speichern unter", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("ellipsis-normalized exact match");
        assert_eq!(ellipsis.tier, "exact");

        // A 4+ character substring is a Tier 2 match at the cutoff.
        let substring = find_element_fuzzy(&elements, "spei", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("substring match");
        assert_eq!(substring.tier, "fuzzy");
        assert!(substring.score >= FUZZY_THRESHOLD_DEFAULT);

        // Below the cutoff nothing is returned.
        assert!(find_element_fuzzy(&elements, "speichrunter", None, 0.99).is_none());
    }

    #[test]
    fn fuzzy_find_reports_ambiguity_when_two_buttons_look_alike() {
        let elements = vec![
            boxed_element("e1", "Button", "Speichern", 10, 20, 100, 30),
            boxed_element("e2", "Button", "Speichern unter", 10, 60, 100, 30),
        ];

        let found = find_element_fuzzy(&elements, "Speichern", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("similar buttons");
        assert_eq!(found.element.id, "e1", "the exact title wins");
        assert_eq!(found.tier, "exact");
        assert!(
            !found.unique,
            "two distinct buttons must never clear a 0-LLM reflex click"
        );
        assert_eq!(found.candidate_count, 2);
    }

    #[test]
    fn fuzzy_find_deduplicates_coincident_label_and_cell() {
        let elements = vec![
            boxed_element("cell", "ListItem", "Farbe 1: Grün", 100, 50, 220, 32),
            boxed_element("label", "Text", "Farbe 1: Grün", 102, 52, 180, 24),
        ];

        let found = find_element_fuzzy(&elements, "Farbe 1: Grün", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("label plus cell");
        assert!(
            found.unique,
            "a label and the cell it sits in are one UI slot"
        );
        assert_eq!(found.candidate_count, 1);
        assert_eq!(found.element.id, "label", "smaller coincident box is more specific");

        // Pulling the label away makes the same snapshot ambiguous again.
        let mut split = elements.clone();
        split[1].y = 120;
        let ambiguous = find_element_fuzzy(&split, "Farbe 1: Grün", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("two slots");
        assert!(!ambiguous.unique);
        assert_eq!(ambiguous.candidate_count, 2);
    }

    #[test]
    fn fuzzy_find_serves_from_the_warm_cache() {
        let actuator = WinBackgroundActuator::new();
        seed_warm_cache(
            &actuator,
            Some("notepad"),
            vec![
                boxed_element("e1", "Button", "Speichern unter...", 10, 20, 160, 30),
                boxed_element("e2", "Button", "Farbe 1: Grün", 10, 60, 160, 30),
            ],
        );

        let found = actuator
            .find_element_fuzzy(Some("notepad"), "speichern untr", None, FUZZY_THRESHOLD_DEFAULT)
            .expect("warm cache lookup")
            .expect("fuzzy element e1");
        assert_eq!(found.element.id, "e1");
        assert_eq!(found.tier, "fuzzy");
        assert!(found.unique);
        assert!(found.score >= FUZZY_THRESHOLD_DEFAULT);
    }

    #[test]
    fn activity_gate_pauses_uia_refresh_and_queries_until_unlocked() {
        let gate = Arc::new(ActivityGate::new());
        gate.set_session_connected(true);
        gate.set_locked(true);
        let actuator = WinBackgroundActuator::with_activity(Arc::clone(&gate));
        seed_warm_cache(
            &actuator,
            Some("notepad"),
            vec![sample_element("e1", "Button", "Save")],
        );

        assert!(actuator.query_cached(Some("notepad"), 1_000, false).is_err());
        actuator.trigger_background_refresh(Some("notepad".into()));
        assert!(
            lock_cache(&actuator.cache).refresh_triggers.is_empty(),
            "locked session must not queue background UIA refreshes"
        );

        gate.set_locked(false);
        let cached = actuator
            .query_cached(Some("notepad"), 1_000, false)
            .expect("cache query after unlock");
        assert!(cached.from_cache);
    }

    #[test]
    fn background_rejects_modifier_shortcuts_and_sets_wm_char_lparam() {
        let ctrl_v = vec!["ctrl".to_string(), "v".to_string()];
        let err = background_modifier_combo_error(&ctrl_v).expect("ctrl+v must error in background");
        assert!(err.contains("Drive mode"));

        let shift_down = vec!["shift".to_string(), "down".to_string()];
        assert!(background_modifier_combo_error(&shift_down).is_some());

        // Plain non-modifier keys stay allowed.
        assert_eq!(background_modifier_combo_error(&vec!["return".to_string()]), None);
        assert_eq!(background_modifier_combo_error(&vec!["delete".to_string()]), None);
        assert_eq!(background_modifier_combo_error(&vec!["f5".to_string()]), None);

        // WM_CHAR lParam sets repeat count 1 and scan code in bits 16..23.
        assert_eq!(wm_char_lparam(0x1E), 0x001E_0001);
        assert_eq!(wm_char_lparam(0), 1);
    }

    #[test]
    fn legacy_msaa_and_unreliable_background_classes_are_classified_cleanly() {
        assert!(is_legacy_msaa_class("bosa_sdm_XL9"));
        assert!(is_legacy_msaa_class("MsoCommandBarPopup"));
        assert!(!is_legacy_msaa_class("Chrome_WidgetWin_1"));
        assert!(!is_legacy_msaa_class("Notepad"));

        assert!(is_background_postmessage_unreliable(
            "Microsoft.UI.Content.DesktopChildSiteBridge"
        ));
        assert!(is_background_postmessage_unreliable("Chrome_WidgetWin_1"));
        assert!(!is_background_postmessage_unreliable("bosa_sdm_XL9"));
        assert!(!is_background_postmessage_unreliable("Edit"));

        let err = background_unavailable_error("Chrome_WidgetWin_1", "click")
            .expect("Chrome_WidgetWin_1 must return background_unavailable");
        assert!(err.starts_with("background_unavailable:"));
        assert_eq!(background_unavailable_error("Notepad", "click"), None);
    }

    #[test]
    fn msaa_roles_and_child_hwnd_priority_map_cleanly() {
        assert_eq!(msaa_role_label(43), "Button");
        assert_eq!(msaa_role_label(56), "SplitButton");
        assert_eq!(msaa_role_label(58), "SplitButton");
        assert_eq!(msaa_role_label(62), "SplitButton");
        assert_eq!(msaa_role_label(44), "CheckBox");
        assert_eq!(msaa_role_label(42), "Edit");
        assert_eq!(msaa_role_label(12), "MenuItem");
        assert_eq!(msaa_role_label(999), "MsaaRole(999)");

        assert!(child_hwnd_priority("Chrome_RenderWidgetHostHWND") < child_hwnd_priority("Intermediate D3D Window"));
        assert!(child_hwnd_priority("Intermediate D3D Window") < child_hwnd_priority("Button"));
        assert!(child_hwnd_priority("MozillaWindowClass") < child_hwnd_priority("Button"));
        assert!(child_hwnd_priority("MozillaContentWindowClass") < child_hwnd_priority("Button"));
        assert!(
            child_hwnd_priority("Microsoft.UI.Content.DesktopChildSiteBridge")
                < child_hwnd_priority("Button")
        );
    }

    #[test]
    fn uia_timeouts_wake_budget_and_element_cap_are_bounded() {
        assert_eq!(UIA_CONNECTION_TIMEOUT_MS, 500);
        assert_eq!(UIA_TRANSACTION_TIMEOUT_MS, 1_200);
        assert!(UIA_CONNECTION_TIMEOUT_MS < UIA_TRANSACTION_TIMEOUT_MS);

        assert_eq!(MAX_AX_ELEMENTS, 768);
        assert!(!ax_element_capacity_reached(MAX_AX_ELEMENTS - 1));
        assert!(ax_element_capacity_reached(MAX_AX_ELEMENTS));
        assert!(ax_element_capacity_reached(MAX_AX_ELEMENTS + 1));

        assert_eq!(MAX_WAKE_CHILDREN, 3);
        assert_eq!(WAKE_CHILD_BUDGET_MS, 180);
        assert!(wake_budget_allows(
            0,
            0,
            MAX_WAKE_CHILDREN,
            WAKE_CHILD_BUDGET_MS
        ));
        assert!(wake_budget_allows(
            MAX_WAKE_CHILDREN - 1,
            WAKE_CHILD_BUDGET_MS - 1,
            MAX_WAKE_CHILDREN,
            WAKE_CHILD_BUDGET_MS
        ));
        assert!(
            !wake_budget_allows(MAX_WAKE_CHILDREN, 0, MAX_WAKE_CHILDREN, WAKE_CHILD_BUDGET_MS),
            "wake count must cap child messages"
        );
        assert!(
            !wake_budget_allows(0, WAKE_CHILD_BUDGET_MS, MAX_WAKE_CHILDREN, WAKE_CHILD_BUDGET_MS),
            "wake budget must stop child messages at 180 ms"
        );
    }

    #[test]
    fn child_mounted_after_the_first_wake_is_still_woken_once() {
        const ROOT: isize = 1;
        let mut woken = HashSet::new();
        let mut backoff = WakeRetryBackoff::default();
        let mut wake_with_children = |children: &[isize]| {
            let mut messaged = Vec::new();
            wake_window_and_new_children(
                ROOT,
                &mut woken,
                &mut backoff,
                || children.to_vec(),
                |hwnd, _| {
                    messaged.push(hwnd);
                    true
                },
            );
            messaged
        };

        // The app has shown its frame, but not mounted its content yet.
        assert_eq!(wake_with_children(&[]), [ROOT]);
        assert_eq!(wake_with_children(&[10]), [10]);
        assert!(wake_with_children(&[10]).is_empty());
        // The child limit applies to every query, not only to the first one.
        assert_eq!(wake_with_children(&[10, 11, 12, 13, 14]), [11, 12, 13]);
    }

    #[test]
    fn timed_out_child_windows_back_off_without_starving_later_children() {
        const ROOT: isize = 1;
        let t0 = Instant::now();
        let mut woken = HashSet::from([ROOT]);
        let mut backoff = WakeRetryBackoff::default();
        let children = [11, 12, 13, 14];
        let mut run = |now: Instant| {
            let mut messaged = Vec::new();
            wake_window_and_new_children_at(
                ROOT,
                &mut woken,
                &mut backoff,
                now,
                || children.to_vec(),
                |hwnd, _| {
                    messaged.push(hwnd);
                    hwnd == 14
                },
            );
            messaged
        };

        // First query hits MAX_WAKE_CHILDREN with 3 slow/timed-out children.
        assert_eq!(run(t0), [11, 12, 13]);
        // Immediate next query skips backed-off children so child 14 is woken.
        assert_eq!(run(t0 + Duration::from_millis(100)), [14]);
        // Still inside the 2 s backoff window: nothing is re-probed.
        assert!(run(t0 + Duration::from_millis(WAKE_CHILD_RETRY_BACKOFF_MS - 1)).is_empty());
        // Once backoff expires, timed-out children become eligible again.
        assert_eq!(
            run(t0 + Duration::from_millis(WAKE_CHILD_RETRY_BACKOFF_MS)),
            [11, 12, 13]
        );
    }

    #[test]
    fn uia_timeout_is_detected_and_never_falls_back_to_duplicate_input() {
        assert_eq!(UIA_E_TIMEOUT_HR, -2146233083);
        assert!(is_uia_timeout_hr(0x8013_1505_u32 as i32));
        assert!(is_uia_timeout_hr(-2_146_233_083));
        assert!(!is_uia_timeout_hr(0));
        assert!(!is_uia_timeout_hr(0x8000_4005_u32 as i32));

        assert_eq!(uia_action_timeout_error().to_string(), UIA_ACTION_TIMEOUT_MESSAGE);
        assert!(uia_action_skips_fallback(UIA_ACTION_TIMEOUT_MESSAGE));
        assert!(!uia_action_skips_fallback("UIA Invoke failed: other"));
    }

    #[test]
    fn uia_fallback_walk_stops_at_the_first_timeout_and_at_the_shared_deadline() {
        const E_FAIL_HR: i32 = 0x8000_4005_u32 as i32;
        let visited_children = |budget: &mut UiaWalkBudget, results: [Result<(), i32>; 4]| {
            let mut visited = 0;
            walk_children_within_budget(results, budget, |result| {
                visited += 1;
                result
            });
            visited
        };

        // An ordinary failure of one child must not hide the remaining ones.
        let mut budget = UiaWalkBudget::starting_at(Instant::now());
        assert_eq!(
            visited_children(&mut budget, [Ok(()), Err(E_FAIL_HR), Ok(()), Ok(())]),
            4
        );
        assert!(budget.allows_msaa());

        // A hung app: no further child, and no MSAA call that could block forever.
        let mut budget = UiaWalkBudget::starting_at(Instant::now());
        assert_eq!(
            visited_children(&mut budget, [Ok(()), Err(UIA_E_TIMEOUT_HR), Ok(()), Ok(())]),
            2
        );
        assert!(!budget.allows_msaa());

        // The deadline also ends a walk that is under way.
        let mut budget = UiaWalkBudget {
            deadline: Instant::now() + Duration::from_millis(150),
            timed_out: false,
        };
        let mut visited = 0;
        walk_children_within_budget(0..4, &mut budget, |_| {
            visited += 1;
            std::thread::sleep(Duration::from_millis(160));
            Ok(())
        });
        assert_eq!(visited, 1);
        assert!(!budget.allows_msaa());
    }

    #[test]
    fn unanswered_invoke_succeeds_only_when_a_modal_opened() {
        const GRACE: Duration = Duration::from_millis(10);
        const TIMEOUT: Duration = Duration::from_millis(20);
        let (tx, rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let hung = await_invoke_outcome(&rx, GRACE, TIMEOUT, || false)
            .expect_err("a hung provider must not count as a click");
        assert!(uia_action_skips_fallback(&hung.to_string()));
        assert!(await_invoke_outcome(&rx, GRACE, TIMEOUT, || true).is_ok());

        // UIA gave up on its own while the dialog kept the call open.
        tx.send(Err(UIA_ACTION_TIMEOUT_MESSAGE.to_string())).unwrap();
        assert!(await_invoke_outcome(&rx, GRACE, TIMEOUT, || true).is_ok());

        // A slow app that answers after the grace period still succeeds.
        let slow_app = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            tx.send(Ok(())).unwrap();
        });
        assert!(await_invoke_outcome(&rx, GRACE, Duration::from_secs(5), || false).is_ok());
        slow_app.join().unwrap();
    }

    #[test]
    fn control_state_is_reported_next_to_a_real_value() {
        // Paint's brush split button: its own value used to hide the selection.
        let mut value = "Pinsel".to_string();
        let selected_brush = ControlState {
            selected: Some(true),
            expand_collapse: Some("collapsed"),
            ..ControlState::default()
        };
        assert_eq!(selected_brush.apply_to(&mut value).as_deref(), Some("selected"));
        assert_eq!(value, "Pinsel");

        // An unselected item says so in `state`; `value` keeps what clients match on.
        let mut value = String::new();
        let unselected_tree_item = ControlState {
            selected: Some(false),
            expand_collapse: Some("collapsed"),
            ..ControlState::default()
        };
        assert_eq!(unselected_tree_item.apply_to(&mut value).as_deref(), Some("unselected"));
        assert_eq!(value, "collapsed");

        let mut value = String::new();
        assert_eq!(ControlState::default().apply_to(&mut value), None);
        assert_eq!(value, "");
    }

    #[test]
    fn select_succeeds_only_after_the_control_reports_itself_selected() {
        const TIMEOUT: Duration = Duration::from_millis(60);
        let error_of = |result: Result<bool, i32>| {
            confirm_selected(TIMEOUT, || result)
                .expect_err("an unconfirmed selection must not count as success")
                .to_string()
        };

        let not_applied = error_of(Ok(false));
        assert!(not_applied.starts_with(SELECT_NOT_APPLIED_PREFIX), "{not_applied}");
        // Without this the act would continue with a posted click and report success.
        #[cfg(windows)]
        assert!(win_uia::should_propagate_act_error(&not_applied));

        const UIA_E_ELEMENTNOTAVAILABLE_HR: i32 = 0x8004_0201_u32 as i32;
        assert!(error_of(Err(UIA_E_ELEMENTNOTAVAILABLE_HR)).starts_with("stale_state:"));
        assert!(uia_action_skips_fallback(&error_of(Err(UIA_E_TIMEOUT_HR))));

        // Browsers apply the selection shortly after `Select()` returned.
        let mut reads = 0;
        let applied_late = confirm_selected(Duration::from_secs(5), || {
            reads += 1;
            Ok(reads == 3)
        });
        assert!(applied_late.is_ok());
    }

    #[test]
    fn sanitize_ax_value_always_wipes_password_fields_and_preserves_normal_values() {
        assert_eq!(
            sanitize_ax_value("hunter2".to_string(), true),
            (String::new(), Some(true))
        );
        assert_eq!(
            sanitize_ax_value(String::new(), true),
            (String::new(), Some(true))
        );
        assert_eq!(
            sanitize_ax_value("hello".to_string(), false),
            ("hello".to_string(), None)
        );
    }

    #[test]
    fn retained_look_ring_keeps_eight_looks_evicts_fifo_and_rejects_forged_ids() {
        let mut ring: RetainedLookRing<u32> = RetainedLookRing::new();
        assert!(ring.is_empty());
        assert!(ring.resolve(None).is_none());

        for seq in 1..=MAX_RETAINED_LOOKS as u64 {
            ring.push(RetainedLook {
                state_id: format_state_id(seq, 0x100, 1),
                seq,
                root_hwnd: 0x100,
                root_gen: 1,
                elements: seq as u32,
            });
        }
        assert_eq!(ring.len(), MAX_RETAINED_LOOKS);
        assert_eq!(ring.get(&format_state_id(1, 0x100, 1)).unwrap().seq, 1);
        assert_eq!(ring.latest().unwrap().seq, 8);
        assert_eq!(ring.resolve(None).unwrap().seq, 8);
        assert_eq!(
            ring.resolve(Some(&format_state_id(8, 0x100, 1)))
                .unwrap()
                .seq,
            8
        );

        ring.push(RetainedLook {
            state_id: format_state_id(9, 0x100, 1),
            seq: 9,
            root_hwnd: 0x100,
            root_gen: 1,
            elements: 9,
        });
        assert_eq!(ring.len(), MAX_RETAINED_LOOKS);
        assert!(
            ring.get(&format_state_id(1, 0x100, 1)).is_none(),
            "the 9th look must evict the oldest look"
        );
        assert!(ring.get(&format_state_id(2, 0x100, 1)).is_some());
        assert_eq!(ring.latest().unwrap().seq, 9);
        assert!(
            ring.resolve(Some("st_forged_0_g0")).is_none(),
            "a forged state_id must fail closed without fuzzy fallback"
        );
        assert!(ring.get("st_forged_0_g0").is_none());
        assert_eq!(format_state_id(7, 0x1a2b, 3), "st_7_1a2b_g3");
    }

    #[test]
    fn resolve_is_password_fail_closed_treats_errors_as_protected() {
        assert!(!resolve_is_password_fail_closed(Ok::<bool, &str>(false)));
        assert!(resolve_is_password_fail_closed(Ok::<bool, &str>(true)));
        assert!(
            resolve_is_password_fail_closed(Err::<bool, &str>("UIA read failed")),
            "unreadable IsPassword must fail closed as protected"
        );
    }

    #[test]
    fn range_step_and_validation_reject_out_of_bounds_and_non_finite_values() {
        assert_eq!(
            compute_range_step(10.0, 0.0, 20.0, 2.5, 1).unwrap(),
            12.5
        );
        assert_eq!(
            compute_range_step(10.0, 0.0, 20.0, 2.5, -1).unwrap(),
            7.5
        );
        assert!(compute_range_step(20.0, 0.0, 20.0, 1.0, 1).is_err());
        assert!(compute_range_step(0.0, 0.0, 20.0, 1.0, -1).is_err());
        assert!(compute_range_step(10.0, 0.0, 20.0, 0.0, 1).is_err());
        assert!(compute_range_step(10.0, 0.0, 20.0, -1.0, 1).is_err());
        assert!(compute_range_step(10.0, 0.0, 20.0, f64::NAN, 1).is_err());
        assert!(compute_range_step(f64::NAN, 0.0, 20.0, 1.0, 1).is_err());
        assert!(compute_range_step(10.0, 0.0, f64::INFINITY, 1.0, 1).is_err());
        assert!(compute_range_step(10.0, 0.0, 20.0, 1.0, 0).is_err());

        assert_eq!(validate_range_value(5.0, 0.0, 10.0).unwrap(), 5.0);
        assert!(validate_range_value(-0.1, 0.0, 10.0).is_err());
        assert!(validate_range_value(10.1, 0.0, 10.0).is_err());
        assert!(validate_range_value(f64::NAN, 0.0, 10.0).is_err());
        assert!(validate_range_value(f64::INFINITY, 0.0, 10.0).is_err());
        assert!(validate_range_value(5.0, f64::NAN, 10.0).is_err());
        assert!(validate_range_value(5.0, 10.0, 0.0).is_err());

        assert_eq!(format_range_value(40.0), "40");
        assert_eq!(format_range_value(0.5), "0.5");
        assert_eq!(format_range_value(-0.0), "0");
    }

    #[test]
    fn uwp_core_window_gets_top_child_priority_and_walks_past_host_chrome() {
        assert_eq!(child_hwnd_priority("Windows.UI.Core.CoreWindow"), 0);
        assert!(should_walk_uia_child_hwnds("ApplicationFrameWindow", 0));
        assert!(
            should_walk_uia_child_hwnds("ApplicationFrameWindow", 3),
            "UWP host frame with only title-bar buttons must still walk CoreWindow"
        );
        assert!(!should_walk_uia_child_hwnds("ApplicationFrameWindow", 25));
        assert!(should_walk_uia_child_hwnds("Notepad", 0));
        assert!(!should_walk_uia_child_hwnds("Notepad", 3));
    }
}
