use std::collections::HashSet;
use std::process::Command;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use freefall_core::activity::ActivityGate;
use freefall_core::commands::ParsedCommand;
use freefall_core::mapping::DisplayMapping;
use freefall_core::protocol::AxElement;
use freefall_core::traits::{AxActOutcome, AxProvider, AxSnapshot, BackgroundActuator};

pub const AX_QUERY_MAX_AGE_MS: u64 = 300;
pub const FUZZY_THRESHOLD_DEFAULT: f64 = 0.85;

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
        .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' })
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
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[bc.len()] as f64 / max_len as f64)
}

fn distinct_slot_count(matches: &[&AxElement]) -> usize {
    let mut slots: Vec<(i32, i32)> = Vec::new();
    for e in matches {
        if !slots
            .iter()
            .any(|&(sx, sy)| (sx - e.x).abs() <= COINCIDENT_BOX_PX && (sy - e.y).abs() <= COINCIDENT_BOX_PX)
        {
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

/// Probes whether the Linux AT-SPI2 accessibility bus is reachable (read-only).
pub fn at_spi_available() -> bool {
    if std::env::var_os("AT_SPI_BUS_ADDRESS").is_some() {
        return true;
    }
    Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.a11y.Bus",
            "--object-path",
            "/org/a11y/bus",
            "--method",
            "org.a11y.Bus.GetAddress",
        ])
        .output()
        .is_ok_and(|o| o.status.success())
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

#[derive(Debug, Default)]
pub struct LinuxBackgroundActuator {
    preferred_hwnd: AtomicIsize,
    invalidation_gen: AtomicU64,
    at_spi_present: bool,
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
            preferred_hwnd: AtomicIsize::new(0),
            invalidation_gen: AtomicU64::new(0),
            at_spi_present: at_spi_available(),
        }
    }

    pub fn warm_up(&self) {}

    pub fn invalidate_cache(&self) {
        self.invalidation_gen.fetch_add(1, Ordering::AcqRel);
    }

    pub fn invalidation_generation(&self) -> u64 {
        self.invalidation_gen.load(Ordering::Acquire)
    }

    pub fn trigger_background_refresh(&self, _target_app: Option<String>) {}

    pub fn set_preferred_hwnd(&self, hwnd: isize) {
        self.preferred_hwnd.store(hwnd, Ordering::Release);
    }

    pub fn at_spi_present(&self) -> bool {
        self.at_spi_present
    }

    pub fn query_cached(
        &self,
        target_app: Option<&str>,
        _max_age_ms: u64,
        _fresh: bool,
    ) -> Result<CachedUiaSnapshot> {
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
            "Linux background input requires Xephyr isolated workspace or AT-SPI2 actions (cmd={cmd:?})"
        ))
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
    fn query(&self, _target_app: Option<&str>) -> Result<AxSnapshot> {
        let windows = crate::window_find::list_visible_windows_cached(
            std::time::Duration::from_millis(crate::window_find::VISIBLE_WINDOWS_TTL_MS),
        )
        .unwrap_or_default()
        .into_iter()
        .map(|w| w.rect)
        .collect();
        Ok(AxSnapshot {
            windows,
            frame: None,
            elements: Vec::new(),
            state_id: None,
            root_hwnd: {
                let id = self.preferred_hwnd.load(Ordering::Acquire);
                (id > 0).then_some(id as u64)
            },
        })
    }

    fn act_element_with_state(
        &self,
        _id: &str,
        _action: &str,
        _value: Option<&str>,
        _expected_state_id: Option<&str>,
    ) -> Result<AxActOutcome> {
        Err(anyhow!(
            "Linux AT-SPI2 element actions are not yet enabled (at_spi={})",
            self.at_spi_present
        ))
    }
}

#[derive(Debug, Default)]
pub struct WindowEventWatcher {
    known_ids: HashSet<u64>,
    initialized: bool,
}

impl WindowEventWatcher {
    pub fn poll(&mut self, target_app: Option<&str>) -> Option<(String, String, String)> {
        let wins = crate::window_find::list_visible_windows_cached(
            std::time::Duration::from_millis(crate::window_find::VISIBLE_WINDOWS_TTL_MS),
        )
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
            Some(("window_create".to_string(), added.title.clone(), added.exe.clone()))
        } else if self.known_ids.len() > current.len() {
            Some(("window_destroy".to_string(), String::new(), String::new()))
        } else {
            None
        };
        self.known_ids = current;
        notice
    }
}
