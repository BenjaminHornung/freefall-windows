//! Linux AT-SPI2 D-Bus accessibility provider & element action engine.
//!
//! Uses pure-Rust `zbus::blocking` to walk the AT-SPI2 tree (GTK, Qt/KDE, Firefox,
//! Chromium/Electron, LibreOffice on both X11 and Wayland), caches snapshots with
//! window-bound `state_id`s, normalizes AT-SPI2 roles to Freefall's UIA vocabulary,
//! and executes `invoke`/`click`/`toggle`/`set_text`/`set_value`/`focus`/`select`/
//! `expand`/`collapse` actions directly over D-Bus without stealing cursor focus.

use std::collections::{HashMap, HashSet};
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use freefall_core::activity::ActivityGate;
use freefall_core::commands::ParsedCommand;
use freefall_core::mapping::DisplayMapping;
use freefall_core::protocol::AxElement;
use freefall_core::traits::{AxActOutcome, AxProvider, AxSnapshot, BackgroundActuator};

pub const AX_QUERY_MAX_AGE_MS: u64 = 300;
pub const FUZZY_THRESHOLD_DEFAULT: f64 = 0.85;

#[cfg(target_os = "linux")]
const ATSPI_MAX_DEPTH: usize = 12;
#[cfg(target_os = "linux")]
const ATSPI_MAX_ELEMENTS: usize = 250;
#[cfg(target_os = "linux")]
const ATSPI_WALK_BUDGET_MS: u64 = 400;

// Official AT-SPI2 AtspiStateType bit indices.
pub const ATSPI_STATE_ACTIVE: u32 = 1;
pub const ATSPI_STATE_CHECKED: u32 = 4;
pub const ATSPI_STATE_COLLAPSED: u32 = 5;
pub const ATSPI_STATE_DEFUNCT: u32 = 6;
pub const ATSPI_STATE_EDITABLE: u32 = 7;
pub const ATSPI_STATE_ENABLED: u32 = 8;
pub const ATSPI_STATE_EXPANDED: u32 = 10;
pub const ATSPI_STATE_FOCUSED: u32 = 12;
pub const ATSPI_STATE_PRESSED: u32 = 22;
pub const ATSPI_STATE_SELECTED: u32 = 24;
pub const ATSPI_STATE_SENSITIVE: u32 = 25;
pub const ATSPI_STATE_SHOWING: u32 = 26;
pub const ATSPI_STATE_VISIBLE: u32 = 30;

#[derive(Debug, Clone)]
pub struct ElementMatch {
    pub element: AxElement,
    pub score: f64,
    pub tier: &'static str,
    pub unique: bool,
    pub candidate_count: usize,
}

const COINCIDENT_BOX_PX: i32 = 4;

fn normalize_label(s: &str) -> String {
    let trimmed = s.trim().trim_end_matches("...").trim_end_matches('…');
    trimmed
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn similarity(a: &str, b: &str) -> f64 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let max_len = ac.len().max(bc.len());
    if max_len == 0 {
        return 1.0;
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[bc.len()] as f64 / max_len as f64)
}

fn distinct_slot_count(matches: &[&AxElement]) -> usize {
    let mut slots: Vec<(i32, i32)> = Vec::new();
    for e in matches {
        if !slots.iter().any(|&(sx, sy)| {
            (sx - e.x).abs() <= COINCIDENT_BOX_PX && (sy - e.y).abs() <= COINCIDENT_BOX_PX
        }) {
            slots.push((e.x, e.y));
        }
    }
    slots.len()
}

pub fn find_element_fuzzy(
    elements: &[AxElement],
    query: &str,
    role_filter: Option<&str>,
    threshold: f64,
) -> Option<ElementMatch> {
    let q = normalize_label(query);
    if q.is_empty() {
        return None;
    }
    let role_ok = |e: &AxElement| match role_filter {
        Some(role) if !role.trim().is_empty() => e.role.eq_ignore_ascii_case(role.trim()),
        _ => true,
    };
    let exact: Vec<&AxElement> = elements
        .iter()
        .filter(|e| role_ok(e) && normalize_label(&e.title) == q)
        .collect();
    if let Some(first) = exact.first() {
        let count = distinct_slot_count(&exact);
        return Some(ElementMatch {
            element: (*first).clone(),
            score: 1.0,
            tier: "exact",
            unique: count == 1,
            candidate_count: count,
        });
    }
    let mut fuzzy: Vec<(&AxElement, f64)> = elements
        .iter()
        .filter(|e| role_ok(e))
        .filter_map(|e| {
            let label = normalize_label(&e.title);
            if label.is_empty() {
                return None;
            }
            let s = similarity(&q, &label);
            (s >= threshold).then_some((e, s))
        })
        .collect();
    if !fuzzy.is_empty() {
        fuzzy.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_score = fuzzy[0].1;
        let top_els: Vec<&AxElement> = fuzzy
            .iter()
            .filter(|(_, s)| (top_score - *s).abs() < 1e-6)
            .map(|(e, _)| *e)
            .collect();
        let count = distinct_slot_count(&top_els);
        return Some(ElementMatch {
            element: top_els[0].clone(),
            score: top_score,
            tier: "fuzzy",
            unique: count == 1,
            candidate_count: count,
        });
    }
    let contains: Vec<&AxElement> = elements
        .iter()
        .filter(|e| role_ok(e) && q.len() >= 4 && normalize_label(&e.title).contains(&q))
        .collect();
    contains.first().map(|first| {
        let count = distinct_slot_count(&contains);
        ElementMatch {
            element: (*first).clone(),
            score: 0.9,
            tier: "substring",
            unique: count == 1,
            candidate_count: count,
        }
    })
}

/// Test whether an AT-SPI2 state bit is set in the returned `[u32]` state bitset.
pub fn has_atspi_state(words: &[u32], state_bit: u32) -> bool {
    let idx = (state_bit / 32) as usize;
    let bit = state_bit % 32;
    words
        .get(idx)
        .is_some_and(|w| (w & (1u32 << bit)) != 0)
}

/// Normalize AT-SPI2 role names to Freefall's canonical UIA-compatible role vocabulary.
pub fn normalize_atspi_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "push button" | "button" | "toggle button" => "Button".to_string(),
        "text" | "entry" | "password text" | "spin button" => "Edit".to_string(),
        "check box" | "check menu item" => "CheckBox".to_string(),
        "radio button" | "radio menu item" => "RadioButton".to_string(),
        "combo box" => "ComboBox".to_string(),
        "menu item" => "MenuItem".to_string(),
        "menu" | "menu bar" | "popup menu" => "Menu".to_string(),
        "page tab" => "TabItem".to_string(),
        "page tab list" => "Tab".to_string(),
        "link" => "Hyperlink".to_string(),
        "slider" => "Slider".to_string(),
        "list item" => "ListItem".to_string(),
        "list" | "list box" => "List".to_string(),
        "tree item" => "TreeItem".to_string(),
        "tree" | "tree table" => "Tree".to_string(),
        "table cell" => "DataItem".to_string(),
        "label" | "static" | "heading" => "Text".to_string(),
        "frame" | "dialog" | "window" | "alert" => "Window".to_string(),
        "tool bar" => "ToolBar".to_string(),
        "scroll bar" => "ScrollBar".to_string(),
        "panel" | "filler" | "scroll pane" | "document web" | "document frame" => {
            "Pane".to_string()
        }
        other if other.is_empty() => "Custom".to_string(),
        other => other.to_string(),
    }
}

/// Decode AT-SPI2 state bitset into Freefall's optional `state` label.
pub fn decode_atspi_state_label(words: &[u32], role: &str) -> Option<String> {
    if has_atspi_state(words, ATSPI_STATE_CHECKED) {
        return Some("checked".to_string());
    }
    if has_atspi_state(words, ATSPI_STATE_SELECTED) {
        return Some("selected".to_string());
    }
    if has_atspi_state(words, ATSPI_STATE_EXPANDED) {
        return Some("expanded".to_string());
    }
    if has_atspi_state(words, ATSPI_STATE_COLLAPSED) {
        return Some("collapsed".to_string());
    }
    if has_atspi_state(words, ATSPI_STATE_PRESSED) {
        return Some("pressed".to_string());
    }
    if matches!(role, "CheckBox" | "RadioButton") {
        return Some("unchecked".to_string());
    }
    None
}

/// Map AT-SPI2 D-Bus interface names to Freefall's `AxElement.patterns` labels.
pub fn map_atspi_interfaces_to_patterns(interfaces: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for iface in interfaces {
        let short = iface.rsplit('.').next().unwrap_or(iface);
        let mapped = match short {
            "Action" => Some("invoke"),
            "EditableText" => Some("set_value"),
            "Value" => Some("value"),
            "Selection" => Some("select"),
            "Component" => Some("focus"),
            _ => None,
        };
        if let Some(p) = mapped {
            if !out.iter().any(|existing| existing == p) {
                out.push(p.to_string());
            }
        }
    }
    out
}

/// Choose the best AT-SPI2 Action index for a requested Freefall action name.
pub fn select_atspi_action_index(action: &str, actions: &[(String, String, String)]) -> Option<i32> {
    if actions.is_empty() {
        return None;
    }
    let want = action.trim().to_ascii_lowercase();
    let preferred: &[&str] = match want.as_str() {
        "toggle" => &["toggle", "check", "click", "press", "activate"],
        "expand" => &["expand", "open", "toggle", "activate", "press", "click"],
        "collapse" => &["collapse", "close", "toggle", "activate", "press", "click"],
        "select" => &["select", "activate", "click", "press"],
        _ => &["click", "press", "activate", "invoke", "jump", "open"],
    };
    for needle in preferred {
        if let Some((idx, _)) = actions.iter().enumerate().find(|(_, (name, _, _))| {
            name.trim().to_ascii_lowercase().contains(needle)
        }) {
            return Some(idx as i32);
        }
    }
    Some(0)
}

/// Probes whether the Linux AT-SPI2 accessibility bus is reachable (read-only).
pub fn at_spi_available() -> bool {
    if std::env::var_os("AT_SPI_BUS_ADDRESS").is_some() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        return crate::wayland::run_dbus_blocking(atspi_dbus::resolve_bus_address)
            .ok()
            .flatten()
            .is_some();
    }
    #[cfg(not(target_os = "linux"))]
    false
}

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

impl From<CachedUiaSnapshot> for AxSnapshot {
    fn from(cached: CachedUiaSnapshot) -> Self {
        Self {
            windows: cached.target_rect.into_iter().collect(),
            frame: cached.target_rect.map(|r| [r[2].max(1), r[3].max(1)]),
            elements: cached.elements,
            state_id: cached.state_id,
            root_hwnd: cached.root_hwnd,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) struct AtSpiNodeRef {
    pub bus_name: String,
    pub object_path: String,
}

#[derive(Debug, Clone)]
struct AtSpiCacheEntry {
    captured_at: Instant,
    invalidation_gen: u64,
    target_app: Option<String>,
    state_id: Option<String>,
    root_hwnd: Option<u64>,
    windows: Vec<[i32; 4]>,
    elements: Vec<AxElement>,
    nodes: HashMap<String, AtSpiNodeRef>,
}

#[derive(Debug, Default)]
pub struct LinuxBackgroundActuator {
    preferred_hwnd: Arc<AtomicIsize>,
    invalidation_gen: Arc<AtomicU64>,
    at_spi_present: bool,
    cache: Arc<Mutex<Option<AtSpiCacheEntry>>>,
    #[cfg(target_os = "linux")]
    refresh_in_flight: Arc<AtomicBool>,
}

impl LinuxBackgroundActuator {
    pub fn new() -> Self {
        Self::with_optional_activity(None)
    }

    pub fn with_activity(activity: Arc<ActivityGate>) -> Self {
        Self::with_optional_activity(Some(activity))
    }

    fn with_optional_activity(_activity: Option<Arc<ActivityGate>>) -> Self {
        Self {
            preferred_hwnd: Arc::new(AtomicIsize::new(0)),
            invalidation_gen: Arc::new(AtomicU64::new(0)),
            at_spi_present: at_spi_available(),
            cache: Arc::new(Mutex::new(None)),
            #[cfg(target_os = "linux")]
            refresh_in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn warm_up(&self) {
        if self.at_spi_present {
            self.trigger_background_refresh(None);
        }
    }

    pub fn invalidate_cache(&self) {
        self.invalidation_gen.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.cache.lock() {
            *guard = None;
        }
    }

    pub fn invalidation_generation(&self) -> u64 {
        self.invalidation_gen.load(Ordering::Acquire)
    }

    pub fn trigger_background_refresh(&self, target_app: Option<String>) {
        #[cfg(target_os = "linux")]
        {
            if !self.at_spi_present {
                return;
            }
            if self
                .refresh_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            let cache = Arc::clone(&self.cache);
            let inv_gen = Arc::clone(&self.invalidation_gen);
            let pref = Arc::clone(&self.preferred_hwnd);
            let in_flight = Arc::clone(&self.refresh_in_flight);
            let _ = std::thread::Builder::new()
                .name("freefall-atspi-refresh".into())
                .spawn(move || {
                    crate::thread_priority::set_background_priority();
                    let cur_gen = inv_gen.load(Ordering::Acquire);
                    if let Ok(walked) = atspi_dbus::query_tree(target_app.as_deref(), cur_gen) {
                        if inv_gen.load(Ordering::Acquire) == cur_gen {
                            let pref_hwnd = {
                                let id = pref.load(Ordering::Acquire);
                                (id > 0).then_some(id as u64)
                            };
                            let entry = AtSpiCacheEntry {
                                captured_at: Instant::now(),
                                invalidation_gen: cur_gen,
                                target_app,
                                state_id: walked.state_id,
                                root_hwnd: pref_hwnd.or(walked.root_id),
                                windows: walked.windows,
                                elements: walked.elements,
                                nodes: walked.nodes,
                            };
                            if let Ok(mut guard) = cache.lock() {
                                *guard = Some(entry);
                            }
                        }
                    }
                    in_flight.store(false, Ordering::Release);
                });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = target_app;
    }

    pub fn set_preferred_hwnd(&self, hwnd: isize) {
        self.preferred_hwnd.store(hwnd, Ordering::Release);
    }

    pub fn at_spi_present(&self) -> bool {
        self.at_spi_present
    }

    pub fn query_cached(
        &self,
        target_app: Option<&str>,
        max_age_ms: u64,
        fresh: bool,
    ) -> Result<CachedUiaSnapshot> {
        let cur_gen = self.invalidation_generation();
        if !fresh {
            if let Ok(guard) = self.cache.lock() {
                if let Some(entry) = guard.as_ref() {
                    let age_ms = entry.captured_at.elapsed().as_millis() as u64;
                    if entry.invalidation_gen == cur_gen
                        && entry.target_app.as_deref() == target_app
                        && age_ms <= max_age_ms
                    {
                        return Ok(CachedUiaSnapshot {
                            seq: cur_gen,
                            age_ms,
                            target_rect: entry.windows.first().copied(),
                            elements: entry.elements.clone(),
                            from_cache: true,
                            state_id: entry.state_id.clone(),
                            root_hwnd: entry.root_hwnd,
                        });
                    }
                }
            }
        }
        let snap = self.query(target_app)?;
        Ok(CachedUiaSnapshot {
            seq: self.invalidation_generation(),
            age_ms: 0,
            target_rect: snap.windows.first().copied(),
            elements: snap.elements,
            from_cache: false,
            state_id: snap.state_id,
            root_hwnd: snap.root_hwnd,
        })
    }

    pub fn execute_background(
        &self,
        cmd: &ParsedCommand,
        _target_app: &str,
        _mapping: &DisplayMapping,
    ) -> Result<()> {
        Err(anyhow!(
            "Linux background coordinate input requires Xephyr isolated workspace or AT-SPI2 ax.act (cmd={cmd:?})"
        ))
    }

    /// Populate synthetic cache state (used in unit tests to verify state-id & cache checks).
    #[cfg(test)]
    fn seed_test_cache(&self, state_id: &str, elements: Vec<AxElement>, nodes: HashMap<String, AtSpiNodeRef>) {
        let mut guard = self.cache.lock().unwrap();
        *guard = Some(AtSpiCacheEntry {
            captured_at: Instant::now(),
            invalidation_gen: self.invalidation_generation(),
            target_app: None,
            state_id: Some(state_id.to_string()),
            root_hwnd: Some(1),
            windows: vec![[0, 0, 800, 600]],
            elements,
            nodes,
        });
    }
}

impl BackgroundActuator for LinuxBackgroundActuator {
    fn execute_background(
        &mut self,
        cmd: &ParsedCommand,
        target_app: &str,
        mapping: &DisplayMapping,
    ) -> Result<()> {
        LinuxBackgroundActuator::execute_background(self, cmd, target_app, mapping)
    }
}

impl AxProvider for LinuxBackgroundActuator {
    fn query(&self, target_app: Option<&str>) -> Result<AxSnapshot> {
        let windows: Vec<[i32; 4]> = crate::window_find::list_visible_windows_cached(
            Duration::from_millis(crate::window_find::VISIBLE_WINDOWS_TTL_MS),
        )
        .unwrap_or_default()
        .into_iter()
        .map(|w| w.rect)
        .collect();
        let pref_hwnd = {
            let id = self.preferred_hwnd.load(Ordering::Acquire);
            (id > 0).then_some(id as u64)
        };
        let cur_gen = self.invalidation_generation();

        #[cfg(target_os = "linux")]
        {
            let target_owned = target_app.map(str::to_string);
            if let Ok(Ok(walked)) = crate::wayland::run_dbus_blocking(move || {
                atspi_dbus::query_tree(target_owned.as_deref(), cur_gen)
            }) {
                let final_windows = if walked.windows.is_empty() {
                    windows.clone()
                } else {
                    walked.windows
                };
                let frame = final_windows.first().map(|r| [r[2].max(1), r[3].max(1)]);
                let entry = AtSpiCacheEntry {
                    captured_at: Instant::now(),
                    invalidation_gen: cur_gen,
                    target_app: target_app.map(str::to_string),
                    state_id: walked.state_id.clone(),
                    root_hwnd: pref_hwnd.or(walked.root_id),
                    windows: final_windows.clone(),
                    elements: walked.elements.clone(),
                    nodes: walked.nodes,
                };
                if let Ok(mut guard) = self.cache.lock() {
                    *guard = Some(entry);
                }
                return Ok(AxSnapshot {
                    windows: final_windows,
                    frame,
                    elements: walked.elements,
                    state_id: walked.state_id,
                    root_hwnd: pref_hwnd.or(walked.root_id),
                });
            }
        }

        #[cfg(not(target_os = "linux"))]
        let _ = (target_app, cur_gen);

        Ok(AxSnapshot {
            windows,
            frame: None,
            elements: Vec::new(),
            state_id: None,
            root_hwnd: pref_hwnd,
        })
    }

    fn act_element_with_state(
        &self,
        id: &str,
        action: &str,
        value: Option<&str>,
        expected_state_id: Option<&str>,
    ) -> Result<AxActOutcome> {
        let node = {
            let guard = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            let Some(entry) = guard.as_ref() else {
                bail!("no cached AT-SPI2 snapshot for element {id:?} (call freefall_ui tree first)");
            };
            if let Some(expected) = expected_state_id.filter(|s| !s.trim().is_empty()) {
                if entry.state_id.as_deref() != Some(expected) {
                    return Ok(AxActOutcome {
                        readback: None,
                        stale_state: true,
                    });
                }
            }
            entry.nodes.get(id).cloned().ok_or_else(|| {
                anyhow!(
                    "AT-SPI2 element {id:?} not found in cached snapshot (at_spi={})",
                    self.at_spi_present
                )
            })?
        };

        #[cfg(target_os = "linux")]
        {
            let action_owned = action.to_string();
            let value_owned = value.map(str::to_string);
            let outcome = crate::wayland::run_dbus_blocking(move || {
                atspi_dbus::act_on_node(&node, &action_owned, value_owned.as_deref())
            })??;
            self.invalidate_cache();
            return Ok(outcome);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (node, action, value);
            bail!("Linux AT-SPI2 actions only run on Linux")
        }
    }
}

#[cfg(target_os = "linux")]
mod atspi_dbus {
    use super::*;
    use std::collections::VecDeque;
    use zbus::blocking::{connection::Builder, Connection, Proxy};
    use zbus::zvariant::OwnedObjectPath;

    const A11Y_BUS_DEST: &str = "org.a11y.Bus";
    const A11Y_BUS_PATH: &str = "/org/a11y/bus";
    const A11Y_BUS_IFACE: &str = "org.a11y.Bus";

    const REGISTRY_DEST: &str = "org.a11y.atspi.Registry";
    const REGISTRY_ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";

    const IFACE_ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
    const IFACE_COMPONENT: &str = "org.a11y.atspi.Component";
    const IFACE_ACTION: &str = "org.a11y.atspi.Action";
    const IFACE_TEXT: &str = "org.a11y.atspi.Text";
    const IFACE_EDITABLE_TEXT: &str = "org.a11y.atspi.EditableText";
    const IFACE_VALUE: &str = "org.a11y.atspi.Value";

    pub struct WalkResult {
        pub windows: Vec<[i32; 4]>,
        pub elements: Vec<AxElement>,
        pub nodes: HashMap<String, AtSpiNodeRef>,
        pub state_id: Option<String>,
        pub root_id: Option<u64>,
    }

    static A11Y_ADDR: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    static A11Y_CONN: OnceLock<Mutex<Option<Connection>>> = OnceLock::new();

    pub fn resolve_bus_address() -> Option<String> {
        if let Ok(addr) = std::env::var("AT_SPI_BUS_ADDRESS") {
            let trimmed = addr.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let cell = A11Y_ADDR.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cell.lock() {
            if let Some(cached) = guard.as_ref() {
                return Some(cached.clone());
            }
        }
        let session = Connection::session().ok()?;
        let proxy = Proxy::new(&session, A11Y_BUS_DEST, A11Y_BUS_PATH, A11Y_BUS_IFACE).ok()?;
        let addr: String = proxy.call("GetAddress", &()).ok()?;
        let trimmed = addr.trim();
        if trimmed.is_empty() {
            return None;
        }
        let owned = trimmed.to_string();
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(owned.clone());
        }
        Some(owned)
    }

    fn connect_a11y() -> Result<Connection> {
        let cell = A11Y_CONN.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cell.lock() {
            if let Some(existing) = guard.as_ref() {
                return Ok(existing.clone());
            }
        }
        let addr = resolve_bus_address()
            .ok_or_else(|| anyhow!("AT-SPI2 accessibility bus is unavailable"))?;
        let conn = Builder::address(addr.as_str())?
            .build()
            .map_err(|e| anyhow!("failed to connect to AT-SPI2 bus: {e}"))?;
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(conn.clone());
        }
        Ok(conn)
    }

    fn get_children(
        conn: &Connection,
        bus: &str,
        path: &str,
    ) -> Vec<(String, String)> {
        let Ok(proxy) = Proxy::new(conn, bus, path, IFACE_ACCESSIBLE) else {
            return Vec::new();
        };
        if let Ok(children) = proxy.call::<_, _, Vec<(String, OwnedObjectPath)>>("GetChildren", &())
        {
            return children
                .into_iter()
                .map(|(b, p)| (b, p.to_string()))
                .collect();
        }
        let count: i32 = proxy.get_property("ChildCount").unwrap_or(0);
        let mut out = Vec::new();
        for idx in 0..count.clamp(0, 64) {
            if let Ok((b, p)) =
                proxy.call::<_, _, (String, OwnedObjectPath)>("GetChildAtIndex", &(idx,))
            {
                out.push((b, p.to_string()));
            }
        }
        out
    }

    fn read_node_meta(
        conn: &Connection,
        bus: &str,
        path: &str,
    ) -> Option<(String, String, String, Vec<u32>, Vec<String>)> {
        let proxy = Proxy::new(conn, bus, path, IFACE_ACCESSIBLE).ok()?;
        let name: String = proxy.get_property("Name").unwrap_or_default();
        let desc: String = proxy.get_property("Description").unwrap_or_default();
        let role: String = proxy.call("GetRoleName", &()).unwrap_or_default();
        let states: Vec<u32> = proxy.call("GetState", &()).unwrap_or_default();
        let ifaces: Vec<String> = proxy.call("GetInterfaces", &()).unwrap_or_default();
        Some((name, desc, role, states, ifaces))
    }

    fn read_extents(conn: &Connection, bus: &str, path: &str) -> Option<[i32; 4]> {
        let proxy = Proxy::new(conn, bus, path, IFACE_COMPONENT).ok()?;
        let (x, y, w, h): (i32, i32, i32, i32) = proxy.call("GetExtents", &(0u32,)).ok()?;
        (w > 0 && h > 0).then_some([x, y, w, h])
    }

    fn read_text_or_value(
        conn: &Connection,
        bus: &str,
        path: &str,
        ifaces: &[String],
        is_password: bool,
    ) -> String {
        if is_password {
            return String::new();
        }
        if ifaces.iter().any(|i| i.ends_with(".Text")) {
            if let Ok(proxy) = Proxy::new(conn, bus, path, IFACE_TEXT) {
                if let Ok(txt) = proxy.call::<_, _, String>("GetText", &(0i32, 256i32)) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
        if ifaces.iter().any(|i| i.ends_with(".Value")) {
            if let Ok(proxy) = Proxy::new(conn, bus, path, IFACE_VALUE) {
                if let Ok(val) = proxy.get_property::<f64>("CurrentValue") {
                    if val.is_finite() {
                        return format!("{val}");
                    }
                }
            }
        }
        String::new()
    }

    pub fn query_tree(target_app: Option<&str>, generation: u64) -> Result<WalkResult> {
        let conn = connect_a11y()?;
        let deadline = Instant::now() + Duration::from_millis(ATSPI_WALK_BUDGET_MS);
        let apps = get_children(&conn, REGISTRY_DEST, REGISTRY_ROOT_PATH);
        let target_needle = target_app.map(|s| s.trim().to_ascii_lowercase());

        let mut selected_roots: Vec<(String, String, [i32; 4])> = Vec::new();
        let mut fallback_roots: Vec<(String, String, [i32; 4])> = Vec::new();

        for (app_bus, app_path) in apps {
            if Instant::now() >= deadline {
                break;
            }
            if app_bus.is_empty() || app_path.is_empty() {
                continue;
            }
            let app_name = read_node_meta(&conn, &app_bus, &app_path)
                .map(|(n, _, _, _, _)| n)
                .unwrap_or_default();
            let app_match = target_needle.as_ref().is_some_and(|needle| {
                !needle.is_empty() && app_name.to_ascii_lowercase().contains(needle)
            });

            for (win_bus, win_path) in get_children(&conn, &app_bus, &app_path) {
                if Instant::now() >= deadline {
                    break;
                }
                let Some((win_title, _, _, states, _)) = read_node_meta(&conn, &win_bus, &win_path)
                else {
                    continue;
                };
                if has_atspi_state(&states, ATSPI_STATE_DEFUNCT)
                    || !has_atspi_state(&states, ATSPI_STATE_SHOWING)
                {
                    continue;
                }
                let rect = read_extents(&conn, &win_bus, &win_path).unwrap_or([0, 0, 0, 0]);
                let title_match = target_needle.as_ref().is_some_and(|needle| {
                    !needle.is_empty() && win_title.to_ascii_lowercase().contains(needle)
                });
                let is_active = has_atspi_state(&states, ATSPI_STATE_ACTIVE);
                if target_needle.is_some() {
                    if app_match || title_match {
                        selected_roots.push((win_bus, win_path, rect));
                    }
                } else if is_active {
                    selected_roots.push((win_bus, win_path, rect));
                } else if fallback_roots.len() < 2 {
                    fallback_roots.push((win_bus, win_path, rect));
                }
            }
        }

        if selected_roots.is_empty() {
            selected_roots = fallback_roots;
        }

        let mut windows = Vec::new();
        let mut elements = Vec::new();
        let mut nodes = HashMap::new();
        let mut queue: VecDeque<(String, String, usize)> = VecDeque::new();
        let mut visited: HashSet<(String, String)> = HashSet::new();

        for (bus, path, rect) in &selected_roots {
            if rect[2] > 0 && rect[3] > 0 {
                windows.push(*rect);
            }
            queue.push_back((bus.clone(), path.clone(), 0));
            visited.insert((bus.clone(), path.clone()));
        }

        while let Some((bus, path, depth)) = queue.pop_front() {
            if Instant::now() >= deadline || elements.len() >= ATSPI_MAX_ELEMENTS {
                break;
            }
            let Some((name, desc, raw_role, states, ifaces)) = read_node_meta(&conn, &bus, &path)
            else {
                continue;
            };
            if has_atspi_state(&states, ATSPI_STATE_DEFUNCT)
                || (!has_atspi_state(&states, ATSPI_STATE_SHOWING)
                    && !has_atspi_state(&states, ATSPI_STATE_VISIBLE))
            {
                continue;
            }
            let role = normalize_atspi_role(&raw_role);
            let is_password = raw_role.eq_ignore_ascii_case("password text");
            let patterns = map_atspi_interfaces_to_patterns(&ifaces);
            let interactive = patterns.iter().any(|p| p != "focus")
                || matches!(
                    role.as_str(),
                    "Button"
                        | "Edit"
                        | "CheckBox"
                        | "RadioButton"
                        | "ComboBox"
                        | "MenuItem"
                        | "TabItem"
                        | "Hyperlink"
                        | "Slider"
                        | "ListItem"
                        | "TreeItem"
                );
            if interactive || (!name.trim().is_empty() && depth > 0) {
                if let Some([x, y, w, h]) = read_extents(&conn, &bus, &path) {
                    let elem_id = format!("e{}", elements.len() + 1);
                    let value = if matches!(role.as_str(), "Edit" | "ComboBox" | "Slider") {
                        read_text_or_value(&conn, &bus, &path, &ifaces, is_password)
                    } else {
                        String::new()
                    };
                    let enabled = has_atspi_state(&states, ATSPI_STATE_ENABLED)
                        || has_atspi_state(&states, ATSPI_STATE_SENSITIVE);
                    let state = decode_atspi_state_label(&states, &role);
                    elements.push(AxElement {
                        id: elem_id.clone(),
                        role,
                        title: name,
                        description: desc,
                        value,
                        state,
                        x,
                        y,
                        w,
                        h,
                        patterns,
                        enabled: Some(enabled),
                        is_password: is_password.then_some(true),
                        occluded: Some(false),
                    });
                    nodes.insert(
                        elem_id,
                        AtSpiNodeRef {
                            bus_name: bus.clone(),
                            object_path: path.clone(),
                        },
                    );
                }
            }

            if depth < ATSPI_MAX_DEPTH {
                for (cbus, cpath) in get_children(&conn, &bus, &path) {
                    if !cbus.is_empty()
                        && !cpath.is_empty()
                        && visited.insert((cbus.clone(), cpath.clone()))
                    {
                        queue.push_back((cbus, cpath, depth + 1));
                    }
                }
            }
        }

        let state_id = selected_roots
            .first()
            .map(|(bus, path, _)| format!("atspi:{bus}:{path}:{generation}"));

        Ok(WalkResult {
            windows,
            elements,
            nodes,
            state_id,
            root_id: None,
        })
    }

    pub fn act_on_node(
        node: &AtSpiNodeRef,
        action: &str,
        value: Option<&str>,
    ) -> Result<AxActOutcome> {
        let conn = connect_a11y()?;
        let act = action.trim().to_ascii_lowercase();
        match act.as_str() {
            "focus" => {
                let proxy = Proxy::new(&conn, node.bus_name.as_str(), node.object_path.as_str(), IFACE_COMPONENT)?;
                let ok: bool = proxy.call("GrabFocus", &())?;
                if !ok {
                    bail!("AT-SPI2 GrabFocus returned false");
                }
                Ok(AxActOutcome::default())
            }
            "set_text" | "set_value" => {
                let text = value.unwrap_or_default();
                if let Ok(ed) = Proxy::new(
                    &conn,
                    node.bus_name.as_str(),
                    node.object_path.as_str(),
                    IFACE_EDITABLE_TEXT,
                ) {
                    if let Ok(true) = ed.call::<_, _, bool>("SetTextContents", &(text,)) {
                        let readback = Proxy::new(
                            &conn,
                            node.bus_name.as_str(),
                            node.object_path.as_str(),
                            IFACE_TEXT,
                        )
                        .ok()
                        .and_then(|t| t.call::<_, _, String>("GetText", &(0i32, 256i32)).ok());
                        return Ok(AxActOutcome {
                            readback,
                            stale_state: false,
                        });
                    }
                }
                if let Ok(num) = text.trim().parse::<f64>() {
                    let vp = Proxy::new(
                        &conn,
                        node.bus_name.as_str(),
                        node.object_path.as_str(),
                        IFACE_VALUE,
                    )?;
                    vp.set_property("CurrentValue", num)?;
                    let readback = vp
                        .get_property::<f64>("CurrentValue")
                        .ok()
                        .map(|v| format!("{v}"));
                    return Ok(AxActOutcome {
                        readback,
                        stale_state: false,
                    });
                }
                bail!("AT-SPI2 element does not support EditableText or numeric Value")
            }
            "invoke" | "click" | "toggle" | "press" | "expand" | "collapse" | "select" => {
                let proxy = Proxy::new(
                    &conn,
                    node.bus_name.as_str(),
                    node.object_path.as_str(),
                    IFACE_ACTION,
                )?;
                let actions: Vec<(String, String, String)> =
                    proxy.call("GetActions", &()).unwrap_or_default();
                let idx = select_atspi_action_index(&act, &actions).unwrap_or(0);
                let ok: bool = proxy.call("DoAction", &(idx,))?;
                if !ok {
                    bail!("AT-SPI2 DoAction({idx}) returned false for {act}");
                }
                Ok(AxActOutcome::default())
            }
            "increment" | "decrement" => {
                let vp = Proxy::new(
                    &conn,
                    node.bus_name.as_str(),
                    node.object_path.as_str(),
                    IFACE_VALUE,
                )?;
                let cur: f64 = vp.get_property("CurrentValue")?;
                let step: f64 = vp.get_property("MinimumIncrement").unwrap_or(1.0).max(1.0);
                let next = if act == "increment" {
                    cur + step
                } else {
                    cur - step
                };
                vp.set_property("CurrentValue", next)?;
                Ok(AxActOutcome {
                    readback: Some(format!("{next}")),
                    stale_state: false,
                })
            }
            other => bail!("unsupported AT-SPI2 action {other:?}"),
        }
    }
}

#[derive(Debug, Default)]
pub struct WindowEventWatcher {
    known_ids: HashSet<u64>,
    initialized: bool,
}

impl WindowEventWatcher {
    pub fn poll(&mut self, target_app: Option<&str>) -> Option<(String, String, String)> {
        let wins = crate::window_find::list_visible_windows_cached(Duration::from_millis(
            crate::window_find::VISIBLE_WINDOWS_TTL_MS,
        ))
        .ok()?;
        let filtered: Vec<_> = if let Some(target) = target_app {
            wins.into_iter()
                .filter(|w| crate::window_find::window_matches_target(w, target))
                .collect()
        } else {
            wins
        };
        let current: HashSet<u64> = filtered.iter().map(|w| w.id).collect();
        if !self.initialized {
            self.known_ids = current;
            self.initialized = true;
            return None;
        }
        let notice = if let Some(added) = filtered.iter().find(|w| !self.known_ids.contains(&w.id)) {
            Some((
                "window_create".to_string(),
                added.title.clone(),
                added.exe.clone(),
            ))
        } else if self.known_ids.len() > current.len() {
            Some(("window_destroy".to_string(), String::new(), String::new()))
        } else {
            None
        };
        self.known_ids = current;
        notice
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_atspi_roles_and_state_bitsets() {
        assert_eq!(normalize_atspi_role("push button"), "Button");
        assert_eq!(normalize_atspi_role("entry"), "Edit");
        assert_eq!(normalize_atspi_role("check box"), "CheckBox");
        assert_eq!(normalize_atspi_role("page tab"), "TabItem");
        assert_eq!(normalize_atspi_role("link"), "Hyperlink");

        let checked_words = vec![(1u32 << ATSPI_STATE_CHECKED) | (1u32 << ATSPI_STATE_SHOWING)];
        assert!(has_atspi_state(&checked_words, ATSPI_STATE_CHECKED));
        assert!(has_atspi_state(&checked_words, ATSPI_STATE_SHOWING));
        assert!(!has_atspi_state(&checked_words, ATSPI_STATE_DEFUNCT));
        assert_eq!(
            decode_atspi_state_label(&checked_words, "CheckBox").as_deref(),
            Some("checked")
        );

        let unchecked_words = vec![1u32 << ATSPI_STATE_SHOWING];
        assert_eq!(
            decode_atspi_state_label(&unchecked_words, "CheckBox").as_deref(),
            Some("unchecked")
        );
    }

    #[test]
    fn maps_interfaces_and_selects_action_indices() {
        let pats = map_atspi_interfaces_to_patterns(&[
            "org.a11y.atspi.Accessible".to_string(),
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.EditableText".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ]);
        assert_eq!(pats, vec!["invoke", "set_value", "focus"]);

        let actions = vec![
            ("focus".to_string(), String::new(), String::new()),
            ("click".to_string(), String::new(), String::new()),
            ("toggle".to_string(), String::new(), String::new()),
        ];
        assert_eq!(select_atspi_action_index("click", &actions), Some(1));
        assert_eq!(select_atspi_action_index("toggle", &actions), Some(2));
        assert_eq!(select_atspi_action_index("invoke", &actions), Some(1));
    }

    #[test]
    fn stale_state_id_fails_closed() {
        let act = LinuxBackgroundActuator::new();
        let mut nodes = HashMap::new();
        nodes.insert(
            "e1".to_string(),
            AtSpiNodeRef {
                bus_name: ":1.99".to_string(),
                object_path: "/org/a11y/atspi/accessible/1".to_string(),
            },
        );
        act.seed_test_cache("atspi:root:1", vec![], nodes);
        let outcome = act
            .act_element_with_state("e1", "click", None, Some("atspi:root:OLD"))
            .unwrap();
        assert!(outcome.stale_state);
    }
}
