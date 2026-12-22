use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{WindowFinder, WindowSummary};

/// How long a window enumeration is reused. Long enough to share one walk
/// between a capture tick and the UIA query that follows it, short enough that
/// a moved or closed window is noticed within a couple of frames.
pub const VISIBLE_WINDOWS_TTL_MS: u64 = 100;

pub fn is_freefall_pip_window(w: &WindowSummary) -> bool {
    let title_low = w.title.trim().to_ascii_lowercase();
    title_low.starts_with("freefall pip") || title_low.starts_with("freefall rdp")
}

/// Result of a pre-click `WindowFromPoint` hit-test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PointOcclusion {
    Clear,
    Occluded {
        blocker_hwnd: u64,
        blocker_pid: u32,
        blocker_exe: String,
        blocker_title: String,
    },
}

/// Pure occlusion decision used by [`check_point_occlusion`].
///
/// Returns `true` when the hit window belongs to the expected app (or is
/// unclassifiable, failing open), and `false` when a foreign window covers the
/// point.
pub fn classify_point_hit(
    expected_root: usize,
    expected_pid: u32,
    self_pid: u32,
    hit_root: usize,
    hit_owner: usize,
    hit_pid: u32,
) -> bool {
    if hit_root == 0 {
        return true;
    }
    // Freefall's own overlay/HUD/border must never occlude a target window.
    if hit_pid != 0 && hit_pid == self_pid {
        return true;
    }
    if hit_root == expected_root {
        return true;
    }
    if expected_pid != 0 && hit_pid == expected_pid {
        return true;
    }
    if hit_owner != 0 && hit_owner == expected_root {
        return true;
    }
    false
}

static EXE_LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// Number of Win32 PID -> executable name lookups performed so far.
pub fn exe_lookups() -> u64 {
    EXE_LOOKUPS.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn query_exe_name(pid: u32) -> String {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::path::Path;
    use windows::core::PWSTR;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };

    if pid == 0 {
        return String::new();
    }
    EXE_LOOKUPS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        let Ok(proc_handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return String::new();
        };
        let mut path_buf = [0u16; 512];
        let mut len = path_buf.len() as u32;
        let exe = if QueryFullProcessImageNameW(
            proc_handle,
            PROCESS_NAME_WIN32,
            PWSTR(path_buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok()
        {
            let full = OsString::from_wide(&path_buf[..len as usize])
                .to_string_lossy()
                .into_owned();
            Path::new(&full)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&full)
                .to_string()
        } else {
            String::new()
        };
        let _ = CloseHandle(proc_handle);
        exe
    }
}

/// Caches PID -> executable name lookups within and across window enumerations.
///
/// Persisted entries are keyed by `(hwnd, pid)` because a window's owning
/// process never changes, while a recycled HWND with a new PID misses and
/// re-queries. Empty results are never persisted so transient lookup failures
/// retry on the next pass. `resolve_pid_only` uses only the per-pass memo so
/// `ApplicationFrameHost` child mappings are never persisted across passes.
#[derive(Debug, Default)]
pub struct ExeNameCache {
    persisted: HashMap<(usize, u32), String>,
    pass_memo: HashMap<u32, String>,
    seen: HashSet<(usize, u32)>,
}

impl ExeNameCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resolve_window_exe(
        &mut self,
        hwnd: usize,
        pid: u32,
        lookup: &mut impl FnMut(u32) -> String,
    ) -> String {
        if pid == 0 {
            return String::new();
        }
        let key = (hwnd, pid);
        self.seen.insert(key);
        if let Some(exe) = self.persisted.get(&key) {
            return exe.clone();
        }
        let exe = self.resolve_pid_only(pid, lookup);
        if !exe.is_empty() {
            self.persisted.insert(key, exe.clone());
        }
        exe
    }

    pub fn resolve_pid_only(
        &mut self,
        pid: u32,
        lookup: &mut impl FnMut(u32) -> String,
    ) -> String {
        if pid == 0 {
            return String::new();
        }
        if let Some(exe) = self.pass_memo.get(&pid) {
            return exe.clone();
        }
        let exe = lookup(pid);
        self.pass_memo.insert(pid, exe.clone());
        exe
    }

    pub fn finish_pass(&mut self) {
        self.persisted.retain(|key, _| self.seen.contains(key));
        self.pass_memo.clear();
        self.seen.clear();
    }
}

static EXE_NAMES: OnceLock<Mutex<ExeNameCache>> = OnceLock::new();

fn exe_name_cache() -> &'static Mutex<ExeNameCache> {
    EXE_NAMES.get_or_init(|| Mutex::new(ExeNameCache::new()))
}

#[cfg(windows)]
fn resolve_window_exe_and_title(hwnd: windows::Win32::Foundation::HWND) -> (String, String) {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowTextW, GetWindowThreadProcessId};

    unsafe {
        let mut title_buf = [0u16; 256];
        let tlen = GetWindowTextW(hwnd, &mut title_buf);
        let title = if tlen > 0 {
            OsString::from_wide(&title_buf[..tlen as usize])
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let exe = query_exe_name(pid);
        (exe, title)
    }
}

/// Win32 `WindowFromPoint` occlusion hit-test for a single screen point.
///
/// The clear hot path only calls `WindowFromPoint`, `GetAncestor`,
/// `GetWindow`, and `GetWindowThreadProcessId`; process/title resolution is
/// deferred until the point is actually occluded by a foreign window.
#[cfg(windows)]
pub fn check_point_occlusion(
    expected_hwnd: usize,
    expected_pid: u32,
    x: i32,
    y: i32,
) -> PointOcclusion {
    use windows::Win32::Foundation::{HWND, POINT};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetWindow, GetWindowThreadProcessId, WindowFromPoint, GA_ROOT, GW_OWNER,
    };

    unsafe {
        let hit = WindowFromPoint(POINT { x, y });
        if hit.0.is_null() {
            return PointOcclusion::Clear;
        }
        let hit_root = {
            let root = GetAncestor(hit, GA_ROOT);
            if root.0.is_null() {
                hit
            } else {
                root
            }
        };
        let expected = HWND(expected_hwnd as *mut core::ffi::c_void);
        let expected_root = if expected.0.is_null() {
            0
        } else {
            let root = GetAncestor(expected, GA_ROOT);
            if root.0.is_null() {
                expected_hwnd
            } else {
                root.0 as usize
            }
        };
        let hit_owner = GetWindow(hit_root, GW_OWNER)
            .ok()
            .map(|owner| owner.0 as usize)
            .filter(|owner| *owner != 0)
            .unwrap_or(0);
        let mut hit_pid = 0u32;
        GetWindowThreadProcessId(hit_root, Some(&mut hit_pid));
        let mut expected_pid = expected_pid;
        if expected_pid == 0 && expected_root != 0 {
            GetWindowThreadProcessId(
                HWND(expected_root as *mut core::ffi::c_void),
                Some(&mut expected_pid),
            );
        }
        if classify_point_hit(
            expected_root,
            expected_pid,
            std::process::id(),
            hit_root.0 as usize,
            hit_owner,
            hit_pid,
        ) {
            return PointOcclusion::Clear;
        }
        let (exe, title) = resolve_window_exe_and_title(hit_root);
        PointOcclusion::Occluded {
            blocker_hwnd: hit_root.0 as usize as u64,
            blocker_pid: hit_pid,
            blocker_exe: if exe.is_empty() {
                "unknown".to_string()
            } else {
                exe
            },
            blocker_title: title,
        }
    }
}

#[cfg(not(windows))]
pub fn check_point_occlusion(
    _expected_hwnd: usize,
    _expected_pid: u32,
    _x: i32,
    _y: i32,
) -> PointOcclusion {
    PointOcclusion::Clear
}

/// Upper bound for the z-order walk, in case windows are reordered meanwhile.
#[cfg(windows)]
const MAX_Z_ORDER_WALK: usize = 4096;

/// The window whose elements are tested for occlusion.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy)]
struct OcclusionTarget {
    root: usize,
    pid: u32,
    self_pid: u32,
    /// `[x, y, width, height]`
    rect: [i32; 4],
}

/// A visible top-level window above the target in z-order.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy)]
struct WindowAbove {
    hwnd: usize,
    owner: usize,
    pid: u32,
    /// `[x, y, width, height]`
    rect: [i32; 4],
    cloaked: bool,
    click_through: bool,
    /// Has a window region or transparent pixels, so `rect` is only an upper bound.
    irregular: bool,
}

#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointCoverage {
    Clear,
    Covered,
    /// Window rectangles cannot decide this point; Windows has to be asked.
    Undecided,
}

/// Foreign windows above one target window, read once per UIA/MSAA walk so that
/// the walk needs no `WindowFromPoint` round trip per element.
///
/// Follows the rules of [`check_point_occlusion`]. That function stays the
/// authority right before a click and for the few points that rectangles cannot
/// decide.
#[cfg(any(windows, test))]
#[derive(Debug)]
pub struct OcclusionSnapshot {
    target: OcclusionTarget,
    blockers: Vec<[i32; 4]>,
    irregular_blockers: Vec<[i32; 4]>,
}

#[cfg(any(windows, test))]
impl OcclusionSnapshot {
    fn from_windows(
        target: OcclusionTarget,
        windows_above: impl IntoIterator<Item = WindowAbove>,
    ) -> Self {
        let mut snapshot = Self {
            target,
            blockers: Vec::new(),
            irregular_blockers: Vec::new(),
        };
        for window in windows_above {
            let is_foreign = !classify_point_hit(
                target.root,
                target.pid,
                target.self_pid,
                window.hwnd,
                window.owner,
                window.pid,
            );
            if !is_foreign
                || window.cloaked
                || window.click_through
                || rect_overlap_area(window.rect, target.rect) == 0
            {
                continue;
            }
            if window.irregular {
                snapshot.irregular_blockers.push(window.rect);
            } else {
                snapshot.blockers.push(window.rect);
            }
        }
        snapshot
    }

    fn coverage_at(&self, x: i32, y: i32) -> PointCoverage {
        let covers_point = |rect: &[i32; 4]| rect_contains_point(*rect, x, y);
        if !covers_point(&self.target.rect) {
            // Windows below the target count as well out here.
            PointCoverage::Undecided
        } else if self.blockers.iter().any(covers_point) {
            PointCoverage::Covered
        } else if self.irregular_blockers.iter().any(covers_point) {
            PointCoverage::Undecided
        } else {
            PointCoverage::Clear
        }
    }

    /// Whether a foreign window covers the screen point.
    pub fn is_occluded(&self, x: i32, y: i32) -> bool {
        match self.coverage_at(x, y) {
            PointCoverage::Clear => false,
            PointCoverage::Covered => true,
            PointCoverage::Undecided => matches!(
                check_point_occlusion(self.target.root, self.target.pid, x, y),
                PointOcclusion::Occluded { .. }
            ),
        }
    }

    /// Reads the windows above the top-level window of `target_hwnd`.
    #[cfg(windows)]
    pub fn capture(target_hwnd: usize, target_pid: u32) -> Self {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetAncestor, GetWindow, GA_ROOT, GW_HWNDPREV,
        };

        unsafe {
            let hwnd = HWND(target_hwnd as *mut core::ffi::c_void);
            let ancestor = GetAncestor(hwnd, GA_ROOT);
            let root = if ancestor.0.is_null() { hwnd } else { ancestor };
            let target = OcclusionTarget {
                root: root.0 as usize,
                pid: target_pid,
                self_pid: std::process::id(),
                // An unreadable rect stays empty, which leaves every point undecided.
                rect: window_rect(root.0 as usize).unwrap_or_default(),
            };
            let window_above = |window: &HWND| {
                GetWindow(*window, GW_HWNDPREV)
                    .ok()
                    .filter(|above| !above.0.is_null())
            };
            let windows_above = std::iter::successors(window_above(&root), window_above)
                .take(MAX_Z_ORDER_WALK)
                .filter_map(|window| read_window_above(window));
            Self::from_windows(target, windows_above)
        }
    }
}

#[cfg(any(windows, test))]
fn rect_contains_point(rect: [i32; 4], x: i32, y: i32) -> bool {
    let [left, top, width, height] = rect;
    x >= left
        && y >= top
        && x < left.saturating_add(width)
        && y < top.saturating_add(height)
}

/// `None` for windows that are hidden, gone or too small to cover anything.
#[cfg(windows)]
unsafe fn read_window_above(hwnd: windows::Win32::Foundation::HWND) -> Option<WindowAbove> {
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindow, GetWindowLongW, GetWindowThreadProcessId, IsWindowVisible, GWL_EXSTYLE,
        GW_OWNER, WINDOW_EX_STYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT,
    };

    if !IsWindowVisible(hwnd).as_bool() {
        return None;
    }
    let rect = window_rect(hwnd.0 as usize)?;
    if rect[2] <= 1 || rect[3] <= 1 {
        return None;
    }
    let ex_style = WINDOW_EX_STYLE(GetWindowLongW(hwnd, GWL_EXSTYLE) as u32);
    let mut pid = 0u32;
    GetWindowThreadProcessId(hwnd, Some(&mut pid));
    let mut cloaked = 0u32;
    // A failed read leaves the window uncloaked.
    let _ = DwmGetWindowAttribute(
        hwnd,
        DWMWA_CLOAKED,
        (&mut cloaked as *mut u32).cast(),
        std::mem::size_of::<u32>() as u32,
    );
    Some(WindowAbove {
        hwnd: hwnd.0 as usize,
        owner: GetWindow(hwnd, GW_OWNER)
            .map(|owner| owner.0 as usize)
            .unwrap_or(0),
        pid,
        rect,
        cloaked: cloaked != 0,
        click_through: ex_style.contains(WS_EX_TRANSPARENT),
        irregular: has_partial_window_region(hwnd, rect)
            || (ex_style.contains(WS_EX_LAYERED) && has_transparent_pixels(hwnd)),
    })
}

/// Whether a window region cuts away parts of the window rectangle.
#[cfg(windows)]
unsafe fn has_partial_window_region(
    hwnd: windows::Win32::Foundation::HWND,
    rect: [i32; 4],
) -> bool {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{GetWindowRgnBox, RGN_ERROR, SIMPLEREGION};

    let mut bounds = RECT::default();
    let region = GetWindowRgnBox(hwnd, &mut bounds);
    if region == RGN_ERROR {
        // The window has no region at all.
        return false;
    }
    let covers_window = region == SIMPLEREGION
        && bounds.left <= 0
        && bounds.top <= 0
        && bounds.right >= rect[2]
        && bounds.bottom >= rect[3];
    !covers_window
}

/// Whether a layered window may have pixels that let clicks through: a color key,
/// zero alpha or, when the attributes are unreadable, per-pixel alpha.
#[cfg(windows)]
unsafe fn has_transparent_pixels(hwnd: windows::Win32::Foundation::HWND) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetLayeredWindowAttributes, LAYERED_WINDOW_ATTRIBUTES_FLAGS, LWA_ALPHA, LWA_COLORKEY,
    };

    let mut alpha = 0u8;
    let mut flags = LAYERED_WINDOW_ATTRIBUTES_FLAGS::default();
    if GetLayeredWindowAttributes(hwnd, None, Some(&mut alpha), Some(&mut flags)).is_err() {
        return true;
    }
    flags.contains(LWA_COLORKEY) || (flags.contains(LWA_ALPHA) && alpha == 0)
}

fn is_substantial_app_window(w: &WindowSummary) -> bool {
    w.rect[2] >= 160 && w.rect[3] >= 120
}

fn rect_overlap_area(a: [i32; 4], b: [i32; 4]) -> i64 {
    let ax1 = i64::from(a[0]);
    let ay1 = i64::from(a[1]);
    let ax2 = ax1 + i64::from(a[2].max(0));
    let ay2 = ay1 + i64::from(a[3].max(0));
    let bx1 = i64::from(b[0]);
    let by1 = i64::from(b[1]);
    let bx2 = bx1 + i64::from(b[2].max(0));
    let by2 = by1 + i64::from(b[3].max(0));
    let overlap_w = (ax2.min(bx2) - ax1.max(bx1)).max(0);
    let overlap_h = (ay2.min(by2) - ay1.max(by1)).max(0);
    overlap_w * overlap_h
}

/// Physical virtual-desktop bounds of a display.
///
/// `DisplayInfo` stores `origin` and sizes in DPI-scaled points derived from
/// `DisplayDetail` physical pixels (`origin = left / scale`,
/// `width_pt = round(width_px / scale)`), so the exact physical rectangle is
/// recovered by multiplying back by `scale`.
pub fn display_physical_rect(display: &DisplayInfo) -> [i32; 4] {
    let scale = if display.scale.is_finite() && display.scale > 0.0 {
        display.scale
    } else {
        1.0
    };
    let left = (display.origin[0] * scale).round() as i32;
    let top = (display.origin[1] * scale).round() as i32;
    let width = (display.width_pt * scale).round().max(1.0) as i32;
    let height = (display.height_pt * scale).round().max(1.0) as i32;
    [left, top, width, height]
}

/// Picks the display containing the largest overlapping area of `rect`
/// (`[x, y, width, height]` in physical virtual-desktop pixels). Falls back to
/// the display whose center is closest to `rect`'s center when there is no
/// overlap at all.
pub fn display_for_window_rect<'a>(
    rect: [i32; 4],
    displays: &'a [DisplayInfo],
) -> Option<&'a DisplayInfo> {
    let mut best: Option<(&DisplayInfo, i64, i64)> = None;
    let rect_cx2 = i64::from(rect[0]) * 2 + i64::from(rect[2].max(0));
    let rect_cy2 = i64::from(rect[1]) * 2 + i64::from(rect[3].max(0));
    for display in displays {
        let display_rect = display_physical_rect(display);
        let overlap = rect_overlap_area(rect, display_rect);
        let display_cx2 = i64::from(display_rect[0]) * 2 + i64::from(display_rect[2]);
        let display_cy2 = i64::from(display_rect[1]) * 2 + i64::from(display_rect[3]);
        let dx = rect_cx2 - display_cx2;
        let dy = rect_cy2 - display_cy2;
        let dist_sq = dx
            .saturating_mul(dx)
            .saturating_add(dy.saturating_mul(dy));
        let better = match best {
            None => true,
            Some((_, best_overlap, best_dist)) => match (overlap > 0, best_overlap > 0) {
                (true, true) => overlap > best_overlap,
                (true, false) => true,
                (false, true) => false,
                (false, false) => dist_sq < best_dist,
            },
        };
        if better {
            best = Some((display, overlap, dist_sq));
        }
    }
    best.map(|(display, _, _)| display)
}

fn focused_candidate_id(windows: &[WindowSummary]) -> Option<u64> {
    windows
        .iter()
        .find(|w| is_hwnd_foreground(w.id as usize))
        .map(|w| w.id)
}

/// Sort key of one window that matches the target; the greatest key wins.
/// The field order is the priority order (derived `Ord`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WindowRank {
    preferred: bool,
    substantial: bool,
    has_title: bool,
    focused: bool,
    on_active_display: bool,
    area: i64,
}

/// Ranks one matching window. `preferred_hwnd` is the window Freefall launched
/// itself: it outranks older twins of the same app even when a twin is focused,
/// larger, or the launched window is currently minimized.
fn rank_window_candidate(
    window: &WindowSummary,
    focused_id: Option<u64>,
    active_display_rect: Option<[i32; 4]>,
    preferred_hwnd: Option<isize>,
) -> WindowRank {
    WindowRank {
        preferred: preferred_hwnd.is_some_and(|hwnd| hwnd == window.id as isize),
        substantial: is_substantial_app_window(window),
        has_title: !window.title.trim().is_empty(),
        focused: focused_id.is_some_and(|id| id == window.id),
        on_active_display: active_display_rect
            .is_some_and(|display_rect| rect_overlap_area(window.rect, display_rect) > 0),
        area: i64::from(window.rect[2].max(0)) * i64::from(window.rect[3].max(0)),
    }
}

fn best_window_match<'a>(
    candidates: Vec<&'a WindowSummary>,
    focused_id: Option<u64>,
    active_display_rect: Option<[i32; 4]>,
    preferred_hwnd: Option<isize>,
) -> Option<&'a WindowSummary> {
    candidates.into_iter().max_by_key(|w| {
        rank_window_candidate(w, focused_id, active_display_rect, preferred_hwnd)
    })
}

pub fn match_target_window<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
) -> Option<&'a WindowSummary> {
    match_target_window_ranked(windows, target_app, None, None, None)
}

/// Returns `true` when the visible window `hwnd` matches `target_app`.
pub fn hwnd_matches_target(windows: &[WindowSummary], hwnd: isize, target_app: &str) -> bool {
    windows
        .iter()
        .find(|w| w.id as isize == hwnd)
        .is_some_and(|w| match_target_window(std::slice::from_ref(w), target_app).is_some())
}

/// Multi-monitor aware target match: among equivalent matches, prefers the
/// window Freefall launched (`preferred_hwnd`), then the focused window and
/// windows overlapping the active display before falling back to the largest
/// area. Keeps [`match_target_window`] backward compatible.
pub fn match_target_window_preferring_display<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
    active_display_rect: Option<[i32; 4]>,
    preferred_hwnd: Option<isize>,
) -> Option<&'a WindowSummary> {
    let focused_id = focused_candidate_id(windows);
    match_target_window_ranked(
        windows,
        target_app,
        active_display_rect,
        focused_id,
        preferred_hwnd,
    )
}

/// Pure, deterministic variant of [`match_target_window_preferring_display`]
/// with an explicit focused window id.
pub fn match_target_window_preferring_display_with_focus<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
    active_display_rect: Option<[i32; 4]>,
    focused_id: Option<u64>,
    preferred_hwnd: Option<isize>,
) -> Option<&'a WindowSummary> {
    match_target_window_ranked(
        windows,
        target_app,
        active_display_rect,
        focused_id,
        preferred_hwnd,
    )
}

fn is_uwp_exe_alias(wanted_stem: &str, actual_stem: &str) -> bool {
    matches!(
        (wanted_stem, actual_stem),
        ("calc", "calculatorapp" | "calculator")
            | ("ms-settings", "systemsettings")
            | ("photos" | "ms-photos", "photosapp" | "microsoft.photos")
            | ("wt", "windowsterminal")
    )
}

fn launched_exe_matches(wanted_stem: &str, actual_exe: &str) -> bool {
    if wanted_stem.is_empty() {
        return false;
    }
    let actual_stem = exe_stem_lower(actual_exe);
    !actual_stem.is_empty()
        && (actual_stem == wanted_stem || is_uwp_exe_alias(wanted_stem, &actual_stem))
}

fn match_target_window_ranked<'a>(
    windows: &'a [WindowSummary],
    target_app: &str,
    active_display_rect: Option<[i32; 4]>,
    focused_id: Option<u64>,
    preferred_hwnd: Option<isize>,
) -> Option<&'a WindowSummary> {
    let needle = target_app.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    if let Ok(hwnd_id) = needle.parse::<u64>() {
        if let Some(found) = windows.iter().find(|w| w.id == hwnd_id) {
            return Some(found);
        }
    }
    let allow_pip = needle.contains("freefall pip") || needle.contains("freefall rdp");
    let needle_stem = exe_stem_lower(&needle);
    let exact_matches: Vec<&'a WindowSummary> = windows
        .iter()
        .filter(|w| {
            if !allow_pip && is_freefall_pip_window(w) {
                return false;
            }
            let exe_low = w.exe.to_ascii_lowercase();
            let exe_stem = exe_low.strip_suffix(".exe").unwrap_or(&exe_low);
            exe_low == needle
                || exe_stem == needle_stem
                || is_uwp_exe_alias(&needle_stem, exe_stem)
        })
        .collect();
    if let Some(best) = best_window_match(
        exact_matches,
        focused_id,
        active_display_rect,
        preferred_hwnd,
    ) {
        return Some(best);
    }
    let partial_matches: Vec<&'a WindowSummary> = windows
        .iter()
        .filter(|w| {
            if !allow_pip && is_freefall_pip_window(w) {
                return false;
            }
            let exe_low = w.exe.to_ascii_lowercase();
            let title_low = w.title.to_ascii_lowercase();
            exe_low.contains(&needle) || title_low.contains(&needle)
        })
        .collect();
    best_window_match(
        partial_matches,
        focused_id,
        active_display_rect,
        preferred_hwnd,
    )
}


/// Short-lived cache for `list_visible_windows`. One enumeration walks every
/// top-level window, asks DWM for its frame bounds and opens its process to
/// resolve the PID -> exe mapping, so the capture thread and every UIA query
/// used to pay for it again.
#[derive(Debug, Default)]
pub struct VisibleWindowCache {
    at: Option<Instant>,
    list: Vec<WindowSummary>,
    enumerations: u64,
}

impl VisibleWindowCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuses the cached list while it is younger than `ttl`, otherwise
    /// enumerates once. `enumerate` is only called on a miss.
    pub fn get_or_enumerate<F>(&mut self, ttl: Duration, enumerate: F) -> Result<Vec<WindowSummary>>
    where
        F: FnOnce() -> Result<Vec<WindowSummary>>,
    {
        self.get_or_enumerate_at(Instant::now(), ttl, enumerate)
    }

    pub fn get_or_enumerate_at<F>(
        &mut self,
        now: Instant,
        ttl: Duration,
        enumerate: F,
    ) -> Result<Vec<WindowSummary>>
    where
        F: FnOnce() -> Result<Vec<WindowSummary>>,
    {
        if let Some(at) = self.at {
            if now.saturating_duration_since(at) < ttl {
                return Ok(self.list.clone());
            }
        }
        let list = enumerate()?;
        self.enumerations += 1;
        self.at = Some(now);
        self.list = list.clone();
        Ok(list)
    }

    pub fn invalidate(&mut self) {
        self.at = None;
        self.list.clear();
    }

    /// How often the window list was really enumerated, for tests and metrics.
    pub fn enumerations(&self) -> u64 {
        self.enumerations
    }
}

static VISIBLE_WINDOWS: OnceLock<Mutex<VisibleWindowCache>> = OnceLock::new();

fn visible_window_cache() -> &'static Mutex<VisibleWindowCache> {
    VISIBLE_WINDOWS.get_or_init(|| Mutex::new(VisibleWindowCache::new()))
}

/// Cached window list for the hot paths: capture ticks and UIA queries.
pub fn list_visible_windows_cached(ttl: Duration) -> Result<Vec<WindowSummary>> {
    let mut cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.get_or_enumerate(ttl, list_visible_windows)
}

/// Drops the cached list after the capture target, the display or the input
/// state changed, so the next reader sees the new window geometry.
pub fn invalidate_visible_windows_cache() {
    let mut cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.invalidate();
}

/// Enumerations that really happened, so a caller can prove the cache works.
pub fn visible_window_enumerations() -> u64 {
    let cache = visible_window_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.enumerations()
}

pub struct WinWindowFinder;

impl WindowFinder for WinWindowFinder {
    fn list_windows(&self) -> Result<Vec<WindowSummary>> {
        list_visible_windows()
    }
}

pub fn list_visible_windows() -> Result<Vec<WindowSummary>> {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::mem::size_of;
        use std::os::windows::ffi::OsStringExt;
        use windows::Win32::Foundation::{BOOL, HWND, LPARAM, RECT};
        use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumChildWindows, EnumWindows, GetClassNameW, GetWindowRect, GetWindowTextW,
            GetWindowThreadProcessId, IsWindowVisible,
        };

        struct EnumCtx<'a> {
            list: &'a mut Vec<WindowSummary>,
            cache: &'a mut ExeNameCache,
        }

        /// UWP apps (Calculator, Settings, Photos) run inside an
        /// `ApplicationFrameHost.exe` shell window whose `Windows.UI.Core.CoreWindow`
        /// child belongs to the real app process (e.g. `CalculatorApp.exe`).
        unsafe fn resolve_uwp_child_pid_and_exe(
            hwnd: HWND,
            host_pid: u32,
            cache: &mut ExeNameCache,
        ) -> Option<(u32, String)> {
            struct UwpProbe {
                host_pid: u32,
                core_pid: Option<u32>,
                fallback_pid: Option<u32>,
            }
            unsafe extern "system" fn enum_uwp_child(child: HWND, lparam: LPARAM) -> BOOL {
                let probe = &mut *(lparam.0 as *mut UwpProbe);
                let mut child_pid = 0u32;
                GetWindowThreadProcessId(child, Some(&mut child_pid));
                if child_pid == 0 || child_pid == probe.host_pid {
                    return BOOL(1);
                }
                let mut cls_buf = [0u16; 128];
                let cls_len = GetClassNameW(child, &mut cls_buf);
                let is_core = cls_len > 0
                    && String::from_utf16_lossy(&cls_buf[..cls_len as usize])
                        == "Windows.UI.Core.CoreWindow";
                if is_core {
                    probe.core_pid = Some(child_pid);
                    return BOOL(0);
                }
                if probe.fallback_pid.is_none() {
                    probe.fallback_pid = Some(child_pid);
                }
                BOOL(1)
            }
            let mut probe = UwpProbe {
                host_pid,
                core_pid: None,
                fallback_pid: None,
            };
            let _ = EnumChildWindows(
                hwnd,
                Some(enum_uwp_child),
                LPARAM((&mut probe as *mut UwpProbe) as isize),
            );
            let child_pid = probe.core_pid.or(probe.fallback_pid)?;
            let child_exe = cache.resolve_pid_only(child_pid, &mut query_exe_name);
            if child_exe.is_empty() {
                None
            } else {
                Some((child_pid, child_exe))
            }
        }

        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let ctx = &mut *(lparam.0 as *mut EnumCtx<'_>);
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut rc = RECT::default();
            let got_dwm = DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut rc as *mut RECT).cast(),
                size_of::<RECT>() as u32,
            )
            .is_ok();
            if !got_dwm && GetWindowRect(hwnd, &mut rc).is_err() {
                return BOOL(1);
            }
            let w = rc.right - rc.left;
            let h = rc.bottom - rc.top;
            if w <= 1 || h <= 1 {
                return BOOL(1);
            }
            let mut title_buf = [0u16; 256];
            let tlen = GetWindowTextW(hwnd, &mut title_buf);
            let title = if tlen > 0 {
                OsString::from_wide(&title_buf[..tlen as usize])
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::new()
            };

            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let mut exe = ctx
                .cache
                .resolve_window_exe(hwnd.0 as usize, pid, &mut query_exe_name);
            if exe.eq_ignore_ascii_case("ApplicationFrameHost.exe") {
                if let Some((uwp_pid, uwp_exe)) =
                    resolve_uwp_child_pid_and_exe(hwnd, pid, ctx.cache)
                {
                    pid = uwp_pid;
                    exe = uwp_exe;
                }
            }
            if !title.is_empty() || !exe.is_empty() {
                ctx.list.push(WindowSummary {
                    id: hwnd.0 as usize as u64,
                    pid,
                    exe,
                    title,
                    rect: [rc.left, rc.top, w, h],
                });
            }
            BOOL(1)
        }

        let mut cache = {
            let mut guard = exe_name_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut *guard)
        };
        let mut windows = Vec::new();
        {
            let mut ctx = EnumCtx {
                list: &mut windows,
                cache: &mut cache,
            };
            unsafe {
                let _ = EnumWindows(Some(enum_proc), LPARAM((&mut ctx as *mut EnumCtx<'_>) as isize));
            }
        }
        cache.finish_pass();
        {
            let mut guard = exe_name_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.persisted.is_empty() {
                *guard = cache;
            } else {
                for (key, exe) in cache.persisted {
                    guard.persisted.entry(key).or_insert(exe);
                }
            }
        }
        Ok(windows)
    }

    #[cfg(not(windows))]
    {
        Ok(Vec::new())
    }
}

fn is_chromium_exe(exe: &str) -> bool {
    let low = exe.trim().to_ascii_lowercase();
    let name = low.rsplit(['\\', '/']).next().unwrap_or(&low);
    matches!(
        name,
        "chrome" | "chrome.exe" | "msedge" | "msedge.exe" | "chromium" | "chromium.exe" | "brave" | "brave.exe"
    )
}

fn augment_launch_args_for_position(
    exe: &str,
    args: &[String],
    position: Option<(i32, i32, i32, i32)>,
) -> Vec<String> {
    let mut out = args.to_vec();
    let Some((x, y, w, h)) = position else {
        return out;
    };
    if is_chromium_exe(exe) {
        if !out.iter().any(|a| a.starts_with("--window-position=")) {
            out.push(format!("--window-position={x},{y}"));
        }
        if w > 0 && h > 0 && !out.iter().any(|a| a.starts_with("--window-size=")) {
            out.push(format!("--window-size={w},{h}"));
        }
    }
    out
}

#[cfg(windows)]
fn lookup_app_path_in_registry(exe_name: &str) -> Option<String> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        RegGetValueW, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ,
    };

    let subkey = format!("SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{exe_name}");
    let subkey_w: Vec<u16> = std::ffi::OsStr::new(&subkey)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    for root in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut buf = [0u16; 1024];
        let mut bytes = (buf.len() * 2) as u32;
        let status = unsafe {
            RegGetValueW(
                root,
                PCWSTR(subkey_w.as_ptr()),
                PCWSTR::null(),
                RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                None,
                Some(buf.as_mut_ptr().cast()),
                Some(&mut bytes),
            )
        };
        if status == ERROR_SUCCESS && bytes >= 2 {
            let units = (bytes as usize / 2).saturating_sub(1);
            let raw = OsString::from_wide(&buf[..units]).to_string_lossy().into_owned();
            let cleaned = raw.trim().trim_matches('"').to_string();
            if !cleaned.is_empty() && std::path::Path::new(&cleaned).exists() {
                return Some(cleaned);
            }
        }
    }
    None
}

/// Resolves short app names like `"excel"` or `"excel.exe"` via Windows App Paths
/// so `CreateProcessW` finds Office/browser binaries even when they are not on `PATH`.
pub fn resolve_launch_exe(exe: &str) -> String {
    let trimmed = exe.trim().trim_matches('"');
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.contains('/')
        || std::path::Path::new(trimmed).exists()
    {
        return trimmed.to_string();
    }
    #[cfg(windows)]
    {
        if let Some(found) = lookup_app_path_in_registry(trimmed) {
            return found;
        }
        if !trimmed.to_ascii_lowercase().ends_with(".exe") {
            let with_exe = format!("{trimmed}.exe");
            if let Some(found) = lookup_app_path_in_registry(&with_exe) {
                return found;
            }
        }
    }
    trimmed.to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchShowWindow {
    Normal,
    Maximized,
    NoActivate,
}

/// Resolves the Win32 `STARTUPINFOW.wShowWindow` behavior for an app launch.
///
/// Background launches always use `NoActivate` (`SW_SHOWNOACTIVATE`) and never maximize.
/// Visible foreground launches use `Maximized` (`SW_SHOWMAXIMIZED`) when `maximize` is
/// enabled and no explicit target position was supplied; otherwise `Normal` (`SW_SHOWNORMAL`).
pub fn resolve_launch_show_window(
    background: bool,
    has_position: bool,
    maximize: bool,
) -> LaunchShowWindow {
    if background {
        LaunchShowWindow::NoActivate
    } else if maximize && !has_position {
        LaunchShowWindow::Maximized
    } else {
        LaunchShowWindow::Normal
    }
}

pub fn launch_app(exe: &str, args: &[String], background: bool) -> Result<u32> {
    launch_app_with_options(exe, args, background, None, !background)
}

pub fn launch_app_at(
    exe: &str,
    args: &[String],
    background: bool,
    position: Option<(i32, i32, i32, i32)>,
) -> Result<u32> {
    launch_app_with_options(
        exe,
        args,
        background,
        position,
        !background && position.is_none(),
    )
}

pub fn launch_app_with_options(
    exe: &str,
    args: &[String],
    background: bool,
    position: Option<(i32, i32, i32, i32)>,
    maximize: bool,
) -> Result<u32> {
    let resolved = resolve_launch_exe(exe);
    let trimmed = resolved.trim();
    anyhow::ensure!(!trimmed.is_empty(), "exe must not be empty");
    let effective_args = augment_launch_args_for_position(trimmed, args, position);
    let show_window = resolve_launch_show_window(background, position.is_some(), maximize);
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PWSTR;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            CreateProcessW, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION, STARTF_USEPOSITION,
            STARTF_USESHOWWINDOW, STARTF_USESIZE, STARTUPINFOW,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            SW_SHOWMAXIMIZED, SW_SHOWNOACTIVATE, SW_SHOWNORMAL,
        };

        fn quote_arg(s: &str) -> String {
            if s.is_empty() || s.contains([' ', '\t', '"']) {
                format!("\"{}\"", s.replace('"', "\\\""))
            } else {
                s.to_string()
            }
        }
        let mut cmdline = quote_arg(trimmed);
        for a in &effective_args {
            cmdline.push(' ');
            cmdline.push_str(&quote_arg(a));
        }
        let mut wide: Vec<u16> = std::ffi::OsStr::new(&cmdline)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut si = STARTUPINFOW::default();
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = match show_window {
            LaunchShowWindow::NoActivate => SW_SHOWNOACTIVATE.0 as u16,
            LaunchShowWindow::Maximized => SW_SHOWMAXIMIZED.0 as u16,
            LaunchShowWindow::Normal => SW_SHOWNORMAL.0 as u16,
        };
        if let Some((x, y, w, h)) = position {
            si.dwFlags |= STARTF_USEPOSITION;
            si.dwX = x as u32;
            si.dwY = y as u32;
            if w > 0 && h > 0 {
                si.dwFlags |= STARTF_USESIZE;
                si.dwXSize = w as u32;
                si.dwYSize = h as u32;
            }
        }
        let mut pi = PROCESS_INFORMATION::default();
        unsafe {
            CreateProcessW(
                None,
                PWSTR(wide.as_mut_ptr()),
                None,
                None,
                false,
                PROCESS_CREATION_FLAGS(0),
                None,
                None,
                &si,
                &mut pi,
            )?;
            if !pi.hThread.is_invalid() {
                let _ = CloseHandle(pi.hThread);
            }
            if !pi.hProcess.is_invalid() {
                let _ = CloseHandle(pi.hProcess);
            }
        }
        Ok(pi.dwProcessId)
    }
    #[cfg(not(windows))]
    {
        let _ = (effective_args, show_window, position);
        anyhow::bail!("launch_app only runs on Windows")
    }
}

/// Windows can take 10-40 ms to switch foreground across processes (Firefox,
/// Electron), so a single `GetForegroundWindow()` check right after
/// `SetForegroundWindow` reports false too early.
const FOREGROUND_SETTLE_TIMEOUT: Duration = Duration::from_millis(60);
const FOREGROUND_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// How long `maximize` / `restore` wait for the new show state. `ShowWindowAsync`
/// only posts the request, so a busy UI thread applies it much later than an idle
/// one. Only for callers that run off the session's select loop.
const SHOW_STATE_TIMEOUT: Duration = Duration::from_millis(1500);

/// A window reports its new show state before it has moved, so the rect is
/// polled for a moment longer.
const RECT_SETTLE_TIMEOUT: Duration = Duration::from_millis(250);
const RECT_SETTLE_POLL_INTERVAL: Duration = Duration::from_millis(25);

fn wait_for_condition(
    mut done: impl FnMut() -> bool,
    timeout: Duration,
    poll_interval: Duration,
) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        let elapsed = start.elapsed();
        if elapsed >= timeout {
            return false;
        }
        std::thread::sleep(poll_interval.min(timeout.saturating_sub(elapsed)));
    }
}

/// Polls `read_rect` until two consecutive reads agree and returns the last one.
/// With `change_expected`, `before` is stale and does not count as settled.
/// Returns `None` when the window is gone.
fn wait_for_settled_rect(
    before: Option<[i32; 4]>,
    change_expected: bool,
    mut read_rect: impl FnMut() -> Option<[i32; 4]>,
    timeout: Duration,
    poll_interval: Duration,
) -> Option<[i32; 4]> {
    let start = Instant::now();
    let mut latest = read_rect()?;
    while start.elapsed() < timeout {
        std::thread::sleep(poll_interval);
        let current = read_rect()?;
        let is_stale = change_expected && before == Some(current);
        let is_settled = current == latest && !is_stale;
        latest = current;
        if is_settled {
            break;
        }
    }
    Some(latest)
}

fn foreground_matches_target(target: usize, fg: usize, fg_root: usize) -> bool {
    target != 0 && (fg == target || fg_root == target)
}

#[cfg(windows)]
pub fn is_hwnd_foreground(hwnd_raw: usize) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GetAncestor, GetForegroundWindow, GA_ROOT};
    if hwnd_raw == 0 {
        return false;
    }
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return false;
        }
        let root = GetAncestor(fg, GA_ROOT);
        foreground_matches_target(hwnd_raw, fg.0 as usize, root.0 as usize)
    }
}

#[cfg(not(windows))]
pub fn is_hwnd_foreground(_hwnd_raw: usize) -> bool {
    false
}

#[cfg(windows)]
fn wait_for_foreground(target_raw: usize, timeout: Duration) -> bool {
    wait_for_condition(
        || is_hwnd_foreground(target_raw),
        timeout,
        FOREGROUND_POLL_INTERVAL,
    )
}

#[cfg(not(windows))]
fn wait_for_foreground(_target_raw: usize, _timeout: Duration) -> bool {
    false
}

#[cfg(windows)]
pub fn bring_hwnd_to_foreground(hwnd_raw: usize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
        KEYEVENTF_KEYUP, VK_MENU,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, BringWindowToTop, GetForegroundWindow,
        GetWindowThreadProcessId, IsIconic, IsWindow, SetForegroundWindow, SetWindowPos,
        ShowWindow, ASFW_ANY, HWND_NOTOPMOST, HWND_TOPMOST, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW, SW_RESTORE, SW_SHOW,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(hwnd).as_bool() {
            return false;
        }

        let was_iconic = IsIconic(hwnd).as_bool();
        let settle_timeout = if was_iconic {
            std::time::Duration::from_millis(180)
        } else {
            FOREGROUND_SETTLE_TIMEOUT
        };
        if was_iconic {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        } else {
            let _ = ShowWindow(hwnd, SW_SHOW);
        }
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        if wait_for_foreground(hwnd_raw, settle_timeout) {
            invalidate_visible_windows_cache();
            return true;
        }

        // Foreground-lock fallback: attach to foreground & target input threads,
        // briefly raise z-order (TOPMOST -> NOTOPMOST), and activate.
        let fg = GetForegroundWindow();
        let cur_tid = GetCurrentThreadId();
        let fg_tid = if !fg.0.is_null() {
            GetWindowThreadProcessId(fg, None)
        } else {
            0
        };
        let tgt_tid = GetWindowThreadProcessId(hwnd, None);
        let attached_fg =
            fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, true).as_bool();
        let attached_tgt = tgt_tid != 0
            && tgt_tid != cur_tid
            && tgt_tid != fg_tid
            && AttachThreadInput(cur_tid, tgt_tid, true).as_bool();

        let _ = SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = SetWindowPos(
            hwnd,
            HWND_NOTOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);

        if attached_tgt {
            let _ = AttachThreadInput(cur_tid, tgt_tid, false);
        }
        if attached_fg {
            let _ = AttachThreadInput(cur_tid, fg_tid, false);
        }
        if wait_for_foreground(hwnd_raw, FOREGROUND_SETTLE_TIMEOUT) {
            invalidate_visible_windows_cache();
            return true;
        }

        // Last resort when UIPI blocks AttachThreadInput: brief Alt pulse satisfies
        // Windows' foreground-lock input check, then focus target immediately.
        // Tag with OUR_TAG so Freefall's own WH_KEYBOARD_LL hook never mistakes
        // this synthetic pulse for user input and self-pauses Drive mode.
        let inputs = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        dwFlags: KEYEVENTF_EXTENDEDKEY,
                        dwExtraInfo: freefall_core::safety::OUR_TAG,
                        ..Default::default()
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        dwFlags: KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP,
                        dwExtraInfo: freefall_core::safety::OUR_TAG,
                        ..Default::default()
                    },
                },
            },
        ];
        let _ = SendInput(&inputs, core::mem::size_of::<INPUT>() as i32);
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        }
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        let focused = wait_for_foreground(hwnd_raw, settle_timeout);
        if focused {
            invalidate_visible_windows_cache();
        }
        focused
    }
}

#[cfg(not(windows))]
pub fn bring_hwnd_to_foreground(_hwnd_raw: usize) -> bool {
    false
}

fn activate_window(win: WindowSummary) -> Result<WindowSummary> {
    #[cfg(windows)]
    {
        let focused = bring_hwnd_to_foreground(activation_target(win.id as usize));
        // The next observe/UIA query must see the new foreground window, not
        // a cached list with the previous app still marked focused.
        invalidate_visible_windows_cache();
        if !focused {
            anyhow::bail!(
                "failed to bring window {:?} (hwnd={}) to foreground; another window holds foreground lock",
                win.title,
                win.id
            );
        }
    }
    Ok(win)
}

pub fn focus_window(target: &str) -> Result<WindowSummary> {
    let wins = list_visible_windows()?;
    let win = match_target_window(&wins, target)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("window {target:?} not found"))?;
    activate_window(win)
}

/// State of the popup that was last active among the windows of one root owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LastActivePopup {
    hwnd: usize,
    visible: bool,
    enabled: bool,
}

/// Picks the window to activate for a request to focus `hwnd`.
///
/// An enabled window takes the focus itself, even while a Find/Replace dialog or
/// a sibling form of the same app is open. Only a window that a modal dialog
/// disabled hands the focus to that dialog, and only if the dialog can take it.
fn select_activation_target(hwnd: usize, hwnd_enabled: bool, popup: LastActivePopup) -> usize {
    if !hwnd_enabled && popup.visible && popup.enabled {
        popup.hwnd
    } else {
        hwnd
    }
}

#[cfg(windows)]
fn activation_target(hwnd_raw: usize) -> usize {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetLastActivePopup, IsWindow, IsWindowVisible, GA_ROOTOWNER,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(hwnd).as_bool() {
            return hwnd_raw;
        }
        let popup = GetLastActivePopup(GetAncestor(hwnd, GA_ROOTOWNER));
        select_activation_target(
            hwnd_raw,
            IsWindowEnabled(hwnd).as_bool(),
            LastActivePopup {
                hwnd: popup.0 as usize,
                visible: IsWindowVisible(popup).as_bool(),
                enabled: IsWindowEnabled(popup).as_bool(),
            },
        )
    }
}

#[cfg(not(windows))]
fn activation_target(hwnd_raw: usize) -> usize {
    hwnd_raw
}

/// State of the window that currently holds the foreground.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ForegroundWindow {
    hwnd: usize,
    /// `GA_ROOT` of `hwnd`; the fields below describe this top-level window.
    root: usize,
    /// Owner chain of `root`, nearest owner first.
    owners: Vec<usize>,
    visible: bool,
    enabled: bool,
}

/// Decides whether a request to focus `hwnd` reached the foreground.
///
/// Counterpart of [`select_activation_target`]: besides the window itself, only a
/// usable dialog that it owns counts, and only while a modal dialog disabled it.
fn is_window_or_owned_modal_foreground(
    hwnd: usize,
    hwnd_enabled: bool,
    foreground: &ForegroundWindow,
) -> bool {
    foreground_matches_target(hwnd, foreground.hwnd, foreground.root)
        || (hwnd != 0
            && !hwnd_enabled
            && foreground.visible
            && foreground.enabled
            && foreground.owners.contains(&hwnd))
}

/// Upper bound for owner chains, in case a window is re-owned during the walk.
#[cfg(windows)]
const MAX_OWNER_DEPTH: usize = 16;

/// Whether `hwnd_raw`, or the modal dialog that [`focus_window`] activates in its
/// place, holds the foreground.
#[cfg(windows)]
pub fn is_hwnd_or_owned_modal_foreground(hwnd_raw: usize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetForegroundWindow, GetWindow, IsWindow, IsWindowVisible, GA_ROOT, GW_OWNER,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() || !IsWindow(hwnd).as_bool() {
            return false;
        }
        let root = GetAncestor(fg, GA_ROOT);
        let owner_of = |window: &HWND| {
            GetWindow(*window, GW_OWNER)
                .ok()
                .filter(|owner| !owner.0.is_null())
        };
        let owners = std::iter::successors(owner_of(&root), owner_of)
            .take(MAX_OWNER_DEPTH)
            .map(|owner| owner.0 as usize)
            .collect();
        is_window_or_owned_modal_foreground(
            hwnd_raw,
            IsWindowEnabled(hwnd).as_bool(),
            &ForegroundWindow {
                hwnd: fg.0 as usize,
                root: root.0 as usize,
                owners,
                visible: IsWindowVisible(root).as_bool(),
                enabled: IsWindowEnabled(root).as_bool(),
            },
        )
    }
}

#[cfg(not(windows))]
pub fn is_hwnd_or_owned_modal_foreground(_hwnd_raw: usize) -> bool {
    false
}

/// State of the root owner of a window that should be maximized or restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RootOwner {
    hwnd: usize,
    visible: bool,
    /// `[x, y, width, height]`
    rect: [i32; 4],
}

/// Picks the window that receives a maximize or restore request for `hwnd`.
///
/// A dialog passes the request on to the app's main window. Some frameworks own
/// their main window by a hidden or zero-sized helper window instead; showing
/// that helper would do nothing visible, so `hwnd` itself is used then.
fn select_show_target(hwnd: usize, root_owner: RootOwner) -> usize {
    let [_, _, width, height] = root_owner.rect;
    if root_owner.visible && width > 0 && height > 0 {
        root_owner.hwnd
    } else {
        hwnd
    }
}

#[cfg(windows)]
fn show_target(hwnd_raw: usize) -> usize {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetWindowRect, IsWindowVisible, GA_ROOTOWNER,
    };

    unsafe {
        let root = GetAncestor(HWND(hwnd_raw as *mut core::ffi::c_void), GA_ROOTOWNER);
        let mut rc = RECT::default();
        // A failed read leaves the rect empty, which rules the root owner out.
        let _ = GetWindowRect(root, &mut rc);
        select_show_target(
            hwnd_raw,
            RootOwner {
                hwnd: root.0 as usize,
                visible: IsWindowVisible(root).as_bool(),
                rect: [rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top],
            },
        )
    }
}

#[cfg(not(windows))]
fn show_target(hwnd_raw: usize) -> usize {
    hwnd_raw
}

/// Multi-monitor aware variant of [`focus_window`]: resolves the target with
/// [`match_target_window_preferring_display`] so focusing a generic app name
/// selects the freshly launched / focused / active-display window instead of an
/// older twin or a larger window on another monitor.
pub fn focus_window_preferring_display(
    target: &str,
    active_display_rect: Option<[i32; 4]>,
    preferred_hwnd: Option<isize>,
) -> Result<WindowSummary> {
    let wins = list_visible_windows()?;
    // A modal dialog of the launched window keeps the focus it already has.
    // Activating its disabled owner instead would take the keyboard away from it.
    let preferred_hwnd = preferred_hwnd.map(|preferred| {
        let active = activation_target(preferred.max(0) as usize) as isize;
        if hwnd_matches_target(&wins, active, target) {
            active
        } else {
            preferred
        }
    });
    let win =
        match_target_window_preferring_display(&wins, target, active_display_rect, preferred_hwnd)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("window {target:?} not found"))?;
    activate_window(win)
}

fn find_window_to_show(
    target: &str,
    active_display: u32,
    displays: &[DisplayInfo],
    preferred_hwnd: Option<isize>,
) -> Result<WindowSummary> {
    let active_display_rect = displays
        .iter()
        .find(|display| display.id == active_display)
        .map(display_physical_rect);
    let wins = list_visible_windows()?;
    match_target_window_preferring_display(&wins, target, active_display_rect, preferred_hwnd)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("window {target:?} not found"))
}

/// Show state that Windows reports for a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowShowState {
    pub maximized: bool,
    pub minimized: bool,
}

impl WindowShowState {
    fn read(hwnd_raw: usize) -> Self {
        Self {
            maximized: is_window_maximized(hwnd_raw),
            minimized: is_window_minimized(hwnd_raw),
        }
    }
}

/// A window after a maximize or restore request, with the show state it had
/// before the request and the one it has now.
#[derive(Debug, Clone)]
pub struct ShownWindow {
    pub window: WindowSummary,
    pub before: WindowShowState,
    pub after: WindowShowState,
}

impl ShownWindow {
    /// Whether the window left the state it had to be restored from. Windows
    /// ignores the request silently for windows of an elevated process.
    pub fn is_restored(&self) -> bool {
        if self.before.minimized {
            // It may come back maximized, so only the minimized state counts.
            !self.after.minimized
        } else {
            !self.after.maximized && !self.after.minimized
        }
    }
}

/// Focuses `window` after its show request and reads back what it looks like now,
/// because the activation can move or restore it once more.
fn activate_shown_window(window: WindowSummary, before: WindowShowState) -> Result<ShownWindow> {
    let mut window = activate_window(window)?;
    let shown = show_target(window.id as usize);
    if let Some(rect) = window_rect(shown) {
        window.rect = rect;
    }
    Ok(ShownWindow {
        window,
        before,
        after: WindowShowState::read(shown),
    })
}

/// Maximizes the best match for `target` on the monitor it is on and focuses it.
///
/// Uses `ShowWindow(SW_MAXIMIZE)` because `Win+Up` snaps a window first and then
/// opens the Windows 11 Snap Assist picker, which steals the foreground.
pub fn maximize_window_preferring_display(
    target: &str,
    active_display: u32,
    displays: &[DisplayInfo],
    preferred_hwnd: Option<isize>,
) -> Result<ShownWindow> {
    let mut win = find_window_to_show(target, active_display, displays, preferred_hwnd)?;
    let hwnd = win.id as usize;
    let before = WindowShowState::read(show_target(hwnd));
    win.rect = maximize_window_hwnd(hwnd, SHOW_STATE_TIMEOUT)
        .ok_or_else(|| anyhow::anyhow!("window {:?} (hwnd={}) is gone", win.title, win.id))?;
    // Windows ignores the request silently for windows of an elevated process.
    anyhow::ensure!(
        is_window_maximized(show_target(hwnd)),
        "window {:?} (hwnd={}) did not maximize",
        win.title,
        win.id
    );
    activate_shown_window(win, before)
}

/// Restores the best match for `target` from the maximized, snapped or minimized
/// state with `ShowWindow(SW_RESTORE)` and focuses it.
///
/// A window that was maximized before it was minimized comes back maximized.
pub fn restore_window_preferring_display(
    target: &str,
    active_display: u32,
    displays: &[DisplayInfo],
    preferred_hwnd: Option<isize>,
) -> Result<ShownWindow> {
    let mut win = find_window_to_show(target, active_display, displays, preferred_hwnd)?;
    let hwnd = win.id as usize;
    let before = WindowShowState::read(show_target(hwnd));
    win.rect = restore_window_hwnd(hwnd, SHOW_STATE_TIMEOUT)
        .ok_or_else(|| anyhow::anyhow!("window {:?} (hwnd={}) is gone", win.title, win.id))?;
    activate_shown_window(win, before)
}

/// Computes a clean visible landscape rect inside `work = (left, top, right, bottom)`
/// when a window opened off-screen or oversized (for example Excel inheriting an old
/// off-screen or portrait monitor rect from Windows registry). Returns `None` when
/// the window already sits reasonably inside `work`.
pub fn compute_visible_drive_rect(
    rect: [i32; 4],
    work: (i32, i32, i32, i32),
) -> Option<[i32; 4]> {
    let (wl, wt, wr, wb) = work;
    let work_w = (wr - wl).max(320);
    let work_h = (wb - wt).max(240);
    let [x, y, w, h] = rect;
    let cx = x.saturating_add(w / 2);
    let cy = y.saturating_add(h / 2);
    let center_inside = cx >= wl && cx < wr && cy >= wt && cy < wb;
    let mostly_offscreen = !center_inside
        || x.saturating_add(w) <= wl.saturating_add(64)
        || y.saturating_add(h) <= wt.saturating_add(64)
        || x >= wr.saturating_sub(64)
        || y >= wb.saturating_sub(64);
    let oversized = w > work_w.saturating_add(24) || h > work_h.saturating_add(24);
    if !mostly_offscreen && !oversized {
        return None;
    }
    let max_w = 1440.min(work_w.saturating_sub(40).max(320));
    let max_h = 900.min(work_h.saturating_sub(40).max(240));
    let min_w = 640.min(max_w);
    let min_h = 480.min(max_h);
    let target_w = if w <= 0 || w > max_w {
        max_w
    } else {
        w.clamp(min_w, max_w)
    };
    let target_h = if h <= 0 || h > max_h {
        max_h
    } else {
        h.clamp(min_h, max_h)
    };
    let target_x = wl + ((work_w - target_w) / 2).max(0);
    let target_y = wt + ((work_h - target_h) / 2).max(0);
    Some([target_x, target_y, target_w, target_h])
}

/// Moves and clamps an off-screen or oversized window cleanly onto `work`.
pub fn normalize_window_onto_work_area(
    hwnd_raw: usize,
    work: (i32, i32, i32, i32),
) -> Option<[i32; 4]> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowRect, IsIconic, IsWindow, IsZoomed, SetWindowPos, ShowWindow, SWP_NOZORDER,
            SWP_SHOWWINDOW, SW_RESTORE,
        };

        let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
        unsafe {
            if !IsWindow(hwnd).as_bool() {
                return None;
            }
            let mut rc = RECT::default();
            if GetWindowRect(hwnd, &mut rc).is_err() {
                return None;
            }
            let current = [rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top];
            let next = compute_visible_drive_rect(current, work)?;
            if IsZoomed(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetWindowPos(
                hwnd,
                HWND::default(),
                next[0],
                next[1],
                next[2],
                next[3],
                SWP_NOZORDER | SWP_SHOWWINDOW,
            );
            invalidate_visible_windows_cache();
            Some(next)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, work);
        None
    }
}

fn exe_stem_lower(path_or_name: &str) -> String {
    let trimmed = path_or_name.trim().trim_matches('"');
    let file = trimmed
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    file.strip_suffix(".exe").unwrap_or(&file).to_string()
}

/// Posts `show_command` to the show target of `hwnd_raw`, waits up to `timeout`
/// until it took effect and returns the window rect once it has settled.
#[cfg(windows)]
fn show_window_and_measure(
    hwnd_raw: usize,
    show_command: windows::Win32::UI::WindowsAndMessaging::SHOW_WINDOW_CMD,
    timeout: Duration,
) -> Option<[i32; 4]> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        IsIconic, IsWindow, IsZoomed, ShowWindowAsync, SW_MAXIMIZE, SW_RESTORE,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        if !IsWindow(hwnd).as_bool() {
            return None;
        }
        let shown_raw = show_target(hwnd_raw);
        let shown = HWND(shown_raw as *mut core::ffi::c_void);
        let was_minimized = IsIconic(shown).as_bool();
        let was_maximized = IsZoomed(shown).as_bool();
        let before_rect = window_rect(shown_raw);
        let _ = ShowWindowAsync(shown, show_command);
        let state_reached = wait_for_condition(
            || {
                if show_command == SW_MAXIMIZE {
                    IsZoomed(shown).as_bool()
                } else if show_command == SW_RESTORE && was_minimized {
                    // It may come back maximized, so only the minimized state counts.
                    !IsIconic(shown).as_bool()
                } else if show_command == SW_RESTORE {
                    !IsZoomed(shown).as_bool()
                } else {
                    true
                }
            },
            timeout,
            FOREGROUND_POLL_INTERVAL,
        );
        // A snapped window reports neither state, so restoring one may move it or
        // not. Then two equal reads are enough.
        let state_changed = if show_command == SW_MAXIMIZE {
            !was_maximized
        } else {
            was_minimized || was_maximized
        };
        let rect = wait_for_settled_rect(
            before_rect,
            state_reached && state_changed,
            || window_rect(shown_raw),
            RECT_SETTLE_TIMEOUT,
            RECT_SETTLE_POLL_INTERVAL,
        );
        invalidate_visible_windows_cache();
        rect
    }
}

/// Current `[x, y, width, height]` of the window.
#[cfg(windows)]
fn window_rect(hwnd_raw: usize) -> Option<[i32; 4]> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;

    let mut rc = RECT::default();
    unsafe { GetWindowRect(HWND(hwnd_raw as *mut core::ffi::c_void), &mut rc) }.ok()?;
    Some([rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top])
}

#[cfg(not(windows))]
fn window_rect(_hwnd_raw: usize) -> Option<[i32; 4]> {
    None
}

/// Maximizes `hwnd_raw` via `ShowWindowAsync(hwnd, SW_MAXIMIZE)`, waiting up to
/// `timeout` for the new state, and returns its updated `[x, y, width, height]`
/// bounding rectangle when available.
pub fn maximize_window_hwnd(hwnd_raw: usize, timeout: Duration) -> Option<[i32; 4]> {
    #[cfg(windows)]
    {
        show_window_and_measure(
            hwnd_raw,
            windows::Win32::UI::WindowsAndMessaging::SW_MAXIMIZE,
            timeout,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, timeout);
        None
    }
}

/// Restores `hwnd_raw` via `ShowWindowAsync(hwnd, SW_RESTORE)`, waiting up to
/// `timeout` for the new state, and returns its updated `[x, y, width, height]`
/// bounding rectangle when available.
pub fn restore_window_hwnd(hwnd_raw: usize, timeout: Duration) -> Option<[i32; 4]> {
    #[cfg(windows)]
    {
        show_window_and_measure(
            hwnd_raw,
            windows::Win32::UI::WindowsAndMessaging::SW_RESTORE,
            timeout,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, timeout);
        None
    }
}

#[cfg(windows)]
pub fn is_window_maximized(hwnd_raw: usize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::IsZoomed;

    unsafe { IsZoomed(HWND(hwnd_raw as *mut core::ffi::c_void)).as_bool() }
}

#[cfg(not(windows))]
pub fn is_window_maximized(_hwnd_raw: usize) -> bool {
    false
}

#[cfg(windows)]
fn is_window_minimized(hwnd_raw: usize) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::IsIconic;

    unsafe { IsIconic(HWND(hwnd_raw as *mut core::ffi::c_void)).as_bool() }
}

#[cfg(not(windows))]
fn is_window_minimized(_hwnd_raw: usize) -> bool {
    false
}

/// After a visible `launch_app`, waits briefly for the new top-level window to appear,
/// normalizes it onto `work` if it opened off-screen or oversized, maximizes it by default,
/// and focuses it.
pub fn wait_and_normalize_launched_window(
    pid: u32,
    exe: &str,
    before_ids: &[u64],
    work: (i32, i32, i32, i32),
    max_wait: Duration,
) -> Option<WindowSummary> {
    wait_and_normalize_launched_window_with_options(pid, exe, before_ids, work, max_wait, true)
}

fn work_area_for_display(display_id: u32, fallback: (i32, i32, i32, i32)) -> (i32, i32, i32, i32) {
    if let Ok(details) = crate::displays::cached_display_details() {
        if let Some(detail) = details.iter().find(|detail| detail.id == display_id) {
            if detail.primary {
                return crate::displays::primary_work_area();
            }
            return (
                detail.left,
                detail.top,
                detail.left.saturating_add(detail.width_px),
                detail.top.saturating_add(detail.height_px),
            );
        }
    }
    fallback
}

/// Work area of the monitor a newly launched window actually landed on, so a
/// window that opened on another monitor is never dragged onto the caller's
/// `requested_work` display. Off-screen windows with no matching display fall
/// back to `requested_work`.
fn effective_launch_work_area(
    win_rect: [i32; 4],
    requested_work: (i32, i32, i32, i32),
) -> (i32, i32, i32, i32) {
    if let Ok(displays) = crate::displays::cached_displays() {
        if let Some(display) = display_for_window_rect(win_rect, &displays) {
            return work_area_for_display(display.id, requested_work);
        }
    }
    requested_work
}

/// Result of waiting for a launched app window to settle.
///
/// `reused_existing` is `true` when a single-instance / tabbed app (such as
/// Win11 Notepad or an already-open browser/UWP app) activated an existing
/// window instead of creating a new HWND. Reused windows are never moved or
/// resized, but callers still follow their monitor and pin their target app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSettleOutcome {
    pub window: WindowSummary,
    pub reused_existing: bool,
}

const REUSED_WINDOW_FALLBACK_DELAY: Duration = Duration::from_millis(500);

/// Pure selection rule for [`wait_and_settle_launched_window_with_options`].
///
/// 1. Prefers any brand-new substantial window matching `pid` or `wanted_stem`
///    (including UWP launcher aliases such as `calc` -> `CalculatorApp.exe`).
/// 2. Falls back to a pre-existing matching window that became foreground after
///    launch (or remained foreground once `allow_already_foreground_reuse` is
///    set), marked `reused_existing = true` so callers never move/resize it.
fn select_launched_window_candidate(
    wins: &[WindowSummary],
    pid: u32,
    wanted_stem: &str,
    before_ids: &[u64],
    before_fg: Option<u64>,
    current_fg: Option<u64>,
    allow_already_foreground_reuse: bool,
) -> Option<LaunchSettleOutcome> {
    if let Some(new_win) = wins.iter().find(|w| {
        !before_ids.contains(&w.id)
            && !is_freefall_pip_window(w)
            && is_substantial_app_window(w)
            && (w.pid == pid || launched_exe_matches(wanted_stem, &w.exe))
    }) {
        return Some(LaunchSettleOutcome {
            window: new_win.clone(),
            reused_existing: false,
        });
    }
    let fg_id = current_fg?;
    let fg_changed = before_fg != Some(fg_id);
    if !fg_changed && !allow_already_foreground_reuse {
        return None;
    }
    wins.iter()
        .find(|w| {
            w.id == fg_id
                && before_ids.contains(&w.id)
                && !is_freefall_pip_window(w)
                && is_substantial_app_window(w)
                && (w.pid == pid || launched_exe_matches(wanted_stem, &w.exe))
        })
        .map(|existing| LaunchSettleOutcome {
            window: existing.clone(),
            reused_existing: true,
        })
}

/// After a visible `launch_app`, waits briefly for the new top-level window to appear,
/// normalizes it onto its own monitor's work area only if it opened off-screen or
/// oversized, optionally maximizes it (`ShowWindow(hwnd, SW_MAXIMIZE)`) before focusing,
/// and brings it to the foreground. Pre-existing windows (`before_ids`) are never moved
/// or resized; if a single-instance app activates a pre-existing window, it is returned
/// with `reused_existing = true` so callers can switch capture to its monitor.
pub fn wait_and_settle_launched_window_with_options(
    pid: u32,
    exe: &str,
    before_ids: &[u64],
    work: (i32, i32, i32, i32),
    max_wait: Duration,
    maximize: bool,
) -> Option<LaunchSettleOutcome> {
    let wanted_stem = exe_stem_lower(exe);
    let started = Instant::now();
    let deadline = started + max_wait;
    let before_fg = list_visible_windows()
        .ok()
        .and_then(|wins| focused_candidate_id(&wins));
    loop {
        invalidate_visible_windows_cache();
        if let Ok(wins) = list_visible_windows() {
            let current_fg = focused_candidate_id(&wins);
            let allow_already_fg = started.elapsed() >= REUSED_WINDOW_FALLBACK_DELAY;
            if let Some(mut outcome) = select_launched_window_candidate(
                &wins,
                pid,
                &wanted_stem,
                before_ids,
                before_fg,
                current_fg,
                allow_already_fg,
            ) {
                if !outcome.reused_existing {
                    let land_work = effective_launch_work_area(outcome.window.rect, work);
                    if let Some(next_rect) =
                        normalize_window_onto_work_area(outcome.window.id as usize, land_work)
                    {
                        outcome.window.rect = next_rect;
                    }
                    if maximize {
                        // The select loop awaits a launch directly, so this keeps the
                        // short wait instead of blocking Escape for SHOW_STATE_TIMEOUT.
                        if let Some(max_rect) = maximize_window_hwnd(
                            outcome.window.id as usize,
                            FOREGROUND_SETTLE_TIMEOUT,
                        ) {
                            outcome.window.rect = max_rect;
                        }
                    }
                    let _ = bring_hwnd_to_foreground(outcome.window.id as usize);
                }
                return Some(outcome);
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

/// Backward-compatible wrapper returning only the settled `WindowSummary`.
pub fn wait_and_normalize_launched_window_with_options(
    pid: u32,
    exe: &str,
    before_ids: &[u64],
    work: (i32, i32, i32, i32),
    max_wait: Duration,
    maximize: bool,
) -> Option<WindowSummary> {
    wait_and_settle_launched_window_with_options(pid, exe, before_ids, work, max_wait, maximize)
        .map(|outcome| outcome.window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_exact_exe_stem_before_substring() {
        let wins = vec![
            WindowSummary {
                id: 1,
                pid: 10,
                exe: "firefox.exe".into(),
                title: "Notepad docs - Firefox".into(),
                rect: [0, 0, 800, 600],
            },
            WindowSummary {
                id: 2,
                pid: 20,
                exe: "notepad.exe".into(),
                title: "Untitled".into(),
                rect: [100, 100, 500, 400],
            },
        ];
        assert_eq!(match_target_window(&wins, "notepad").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "notepad.exe").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "docs").unwrap().id, 1);
    }

    #[test]
    fn match_target_window_ignores_freefall_pip_preview_windows() {
        let wins = vec![
            WindowSummary {
                id: 10,
                pid: 100,
                exe: "freefall-client.exe".into(),
                title: "Freefall PiP · Unbenannt - Paint".into(),
                rect: [1200, 700, 640, 400],
            },
            WindowSummary {
                id: 20,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: "Unbenannt - Paint".into(),
                rect: [12000, 0, 1920, 1140],
            },
        ];
        assert_eq!(match_target_window(&wins, "Paint").unwrap().id, 20);
    }

    #[test]
    fn augment_launch_args_adds_window_position_for_chromium_only() {
        let chrome_args = augment_launch_args_for_position(
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            &["https://example.com".into()],
            Some((12_000, 0, 1280, 900)),
        );
        assert!(chrome_args.contains(&"--window-position=12000,0".to_string()));
        assert!(chrome_args.contains(&"--window-size=1280,900".to_string()));

        let paint_args = augment_launch_args_for_position(
            "mspaint.exe",
            &[],
            Some((12_000, 0, 1280, 900)),
        );
        assert!(paint_args.is_empty());
    }

    #[test]
    fn match_target_window_prefers_main_window_over_small_tooltip_popup() {
        let wins = vec![
            WindowSummary {
                id: 1,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: String::new(),
                rect: [12_900, 110, 110, 32],
            },
            WindowSummary {
                id: 2,
                pid: 200,
                exe: "mspaint.exe".into(),
                title: "Unbenannt - Paint".into(),
                rect: [12_000, 0, 1440, 960],
            },
        ];
        assert_eq!(match_target_window(&wins, "Paint").unwrap().id, 2);
        assert_eq!(match_target_window(&wins, "mspaint").unwrap().id, 2);
    }

    #[test]
    fn foreground_matches_direct_or_root_foreground_hwnd() {
        assert!(foreground_matches_target(100, 100, 100));
        // GetForegroundWindow can return a child/popup; GA_ROOT resolves the app window.
        assert!(foreground_matches_target(100, 200, 100));
        assert!(!foreground_matches_target(100, 200, 300));
        assert!(!foreground_matches_target(0, 0, 0));
    }

    #[test]
    fn classify_point_hit_allows_target_owned_and_self_windows_and_flags_foreign() {
        let expected = 0x1000usize;
        let expected_pid = 100u32;
        let self_pid = 4242u32;

        // Same top-level root.
        assert!(classify_point_hit(
            expected, expected_pid, self_pid, expected, 0, expected_pid
        ));
        // Same app PID dropdown/menu/ribbon popup (different root, no owner).
        assert!(classify_point_hit(
            expected, expected_pid, self_pid, 0x2000, 0, expected_pid
        ));
        // Owned dialog/popup of the expected window.
        assert!(classify_point_hit(
            expected, expected_pid, self_pid, 0x3000, expected, 777
        ));
        // Freefall's own overlay/HUD/border PID never occludes.
        assert!(classify_point_hit(
            expected, expected_pid, self_pid, 0x4000, 0, self_pid
        ));
        // Unresolved/desktop hit fails open.
        assert!(classify_point_hit(
            expected, expected_pid, self_pid, 0, 0, 0
        ));

        // Foreign window covering the point.
        assert!(!classify_point_hit(
            expected, expected_pid, self_pid, 0x5000, 0x6000, 999
        ));
    }

    /// The brain skips occluded elements when it picks a click target: a wrong
    /// `Covered` hides a usable button, a wrong `Clear` offers a covered one.
    #[test]
    fn occlusion_snapshot_keeps_only_foreign_windows_that_really_cover_the_target() {
        let target = OcclusionTarget {
            root: 0x1000,
            pid: 100,
            self_pid: 4242,
            rect: [0, 0, 1000, 800],
        };
        let foreign = WindowAbove {
            hwnd: 0x5000,
            owner: 0,
            pid: 999,
            rect: [600, 0, 900, 400],
            cloaked: false,
            click_through: false,
            irregular: false,
        };
        let coverage = |window: WindowAbove, x: i32, y: i32| {
            OcclusionSnapshot::from_windows(target, [window]).coverage_at(x, y)
        };

        // The right and bottom edges no longer belong to a window.
        assert_eq!(coverage(foreign, 600, 399), PointCoverage::Covered);
        assert_eq!(coverage(foreign, 599, 399), PointCoverage::Clear);
        assert_eq!(coverage(foreign, 600, 400), PointCoverage::Clear);

        for (case, window) in [
            ("same app", WindowAbove { pid: target.pid, ..foreign }),
            ("owned dialog", WindowAbove { owner: target.root, ..foreign }),
            ("Freefall itself", WindowAbove { pid: target.self_pid, ..foreign }),
            ("click-through overlay", WindowAbove { click_through: true, ..foreign }),
            ("cloaked window", WindowAbove { cloaked: true, ..foreign }),
        ] {
            assert_eq!(coverage(window, 700, 200), PointCoverage::Clear, "{case}");
        }

        // A window beside the target is dropped instead of being tested per element.
        let beside = WindowAbove { rect: [1000, 0, 900, 400], ..foreign };
        assert!(OcclusionSnapshot::from_windows(target, [beside]).blockers.is_empty());

        // Rectangles decide neither a see-through window nor a point off the target.
        let irregular = WindowAbove { irregular: true, ..foreign };
        assert_eq!(coverage(irregular, 700, 200), PointCoverage::Undecided);
        assert_eq!(coverage(irregular, 100, 200), PointCoverage::Clear);
        assert_eq!(coverage(foreign, 1200, 200), PointCoverage::Undecided);
    }

    #[test]
    fn wait_for_condition_polls_until_ready_and_is_time_bounded() {
        let mut attempts = 0;
        assert!(wait_for_condition(
            || {
                attempts += 1;
                attempts >= 3
            },
            Duration::from_millis(200),
            Duration::from_millis(2),
        ));
        assert_eq!(attempts, 3, "must stop polling as soon as the condition is true");

        let started = Instant::now();
        let mut failed_attempts = 0;
        assert!(!wait_for_condition(
            || {
                failed_attempts += 1;
                false
            },
            Duration::from_millis(30),
            Duration::from_millis(5),
        ));
        assert!(failed_attempts >= 2, "must poll repeatedly before giving up");
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(20), "must wait for foreground settle");
        assert!(elapsed < Duration::from_millis(1000), "wait must remain bounded");
    }

    /// `window(maximize)` returned the old rect because the maximized flag flips
    /// before the window has moved.
    #[test]
    fn show_request_reports_the_rect_after_the_window_has_moved() {
        let normal = [100, 100, 800, 600];
        let halfway = [40, 40, 1400, 800];
        let maximized = [0, 0, 1920, 1040];
        let settle = |change_expected: bool, reads: Vec<[i32; 4]>| {
            let mut reads = reads.into_iter();
            let mut latest = None;
            wait_for_settled_rect(
                Some(normal),
                change_expected,
                || {
                    latest = reads.next().or(latest);
                    latest
                },
                Duration::from_millis(100),
                Duration::from_millis(1),
            )
        };

        let late_move = vec![normal, normal, normal, halfway, maximized, maximized];
        assert_eq!(settle(true, late_move), Some(maximized));
        // Windows may also have ignored the request, so the wait has to end.
        assert_eq!(settle(true, vec![normal]), Some(normal));
        assert_eq!(settle(false, vec![normal, normal, maximized]), Some(normal));
    }

    #[test]
    fn restored_reflects_the_state_the_window_really_left() {
        let normal = WindowShowState { maximized: false, minimized: false };
        let maximized = WindowShowState { maximized: true, minimized: false };
        let minimized = WindowShowState { maximized: false, minimized: true };

        for (before, after, expected) in [
            (maximized, normal, true),
            (maximized, maximized, false),
            (minimized, normal, true),
            (minimized, maximized, true),
            (minimized, minimized, false),
        ] {
            let shown = ShownWindow {
                window: WindowSummary {
                    id: 1,
                    pid: 1,
                    exe: "app.exe".into(),
                    title: "App".into(),
                    rect: [0, 0, 800, 600],
                },
                before,
                after,
            };
            assert_eq!(shown.is_restored(), expected, "{before:?} -> {after:?}");
        }
    }

    #[test]
    fn focus_leaves_an_enabled_window_only_for_a_usable_modal_dialog() {
        let popup = |visible: bool, enabled: bool| LastActivePopup {
            hwnd: 300,
            visible,
            enabled,
        };
        // Find/Replace or a sibling form is open, but the requested window is
        // enabled: it gets the focus that was asked for.
        assert_eq!(select_activation_target(100, true, popup(true, true)), 100);
        // A modal dialog disabled the requested window: the dialog gets it.
        assert_eq!(select_activation_target(100, false, popup(true, true)), 300);
        // A hidden or disabled popup can never take the focus.
        assert_eq!(select_activation_target(100, false, popup(false, true)), 100);
        assert_eq!(select_activation_target(100, false, popup(true, false)), 100);
    }

    /// A wrong `false` fails the DSL `focus` line of an app with an open modal
    /// dialog; a wrong `true` lets the next keystrokes go to another window.
    #[test]
    fn focus_counts_as_reached_for_the_window_or_its_usable_modal_dialog() {
        let dialog = |owners: &[usize], visible: bool, enabled: bool| ForegroundWindow {
            hwnd: 300,
            root: 300,
            owners: owners.to_vec(),
            visible,
            enabled,
        };
        let main_window = ForegroundWindow {
            hwnd: 100,
            root: 100,
            owners: Vec::new(),
            visible: true,
            enabled: true,
        };
        assert!(is_window_or_owned_modal_foreground(100, true, &main_window));

        // A modal dialog, also one opened by another dialog of the window.
        assert!(is_window_or_owned_modal_foreground(100, false, &dialog(&[100], true, true)));
        assert!(is_window_or_owned_modal_foreground(
            100,
            false,
            &dialog(&[200, 100], true, true)
        ));

        for (case, hwnd_enabled, foreground) in [
            ("unrelated window without owner", false, dialog(&[], true, true)),
            ("dialog of another window", false, dialog(&[900], true, true)),
            ("hidden dialog", false, dialog(&[100], false, true)),
            ("disabled dialog", false, dialog(&[100], true, false)),
            ("modeless dialog of an enabled window", true, dialog(&[100], true, true)),
        ] {
            assert!(
                !is_window_or_owned_modal_foreground(100, hwnd_enabled, &foreground),
                "{case}"
            );
        }
    }

    #[test]
    fn maximize_and_restore_skip_a_hidden_or_empty_helper_owner() {
        let owner = |visible: bool, rect: [i32; 4]| RootOwner {
            hwnd: 200,
            visible,
            rect,
        };
        // A dialog of a real main window: the main window is maximized.
        assert_eq!(select_show_target(100, owner(true, [0, 0, 1200, 800])), 200);
        // Hidden helper owner, and the visible zero-sized one of Delphi apps.
        assert_eq!(select_show_target(100, owner(false, [0, 0, 1200, 800])), 100);
        assert_eq!(select_show_target(100, owner(true, [960, 540, 0, 0])), 100);
        assert_eq!(select_show_target(100, owner(true, [0, 0, 1200, 0])), 100);
    }
}

#[cfg(test)]
mod window_cache_tests {
    use super::*;

    fn window(id: u64) -> WindowSummary {
        WindowSummary {
            id,
            pid: id as u32,
            exe: "mspaint.exe".into(),
            title: "Unbenannt - Paint".into(),
            rect: [0, 0, 800, 600],
        }
    }

    #[test]
    fn repeated_readers_inside_the_ttl_enumerate_once() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        let mut calls = 0;

        // Ten UIA queries plus one capture tick inside one frame period: the
        // capture used to enumerate once and every query again.
        for step in 0..11 {
            let now = start + Duration::from_millis(step * 9);
            let list = cache
                .get_or_enumerate_at(now, ttl, || {
                    calls += 1;
                    Ok(vec![window(1), window(2)])
                })
                .expect("enumerate");
            assert_eq!(list.len(), 2);
        }
        assert_eq!(calls, 1, "all readers inside the TTL share one enumeration");
        assert_eq!(cache.enumerations(), 1);

        // Past the TTL the next reader refreshes.
        let later = start + Duration::from_millis(VISIBLE_WINDOWS_TTL_MS + 1);
        cache
            .get_or_enumerate_at(later, ttl, || {
                calls += 1;
                Ok(vec![window(3)])
            })
            .expect("enumerate");
        assert_eq!(calls, 2);
    }

    #[test]
    fn invalidation_forces_the_next_enumeration() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        let mut calls = 0;

        cache
            .get_or_enumerate_at(start, ttl, || {
                calls += 1;
                Ok(vec![window(1)])
            })
            .expect("first");
        cache.invalidate();
        let list = cache
            .get_or_enumerate_at(start, ttl, || {
                calls += 1;
                Ok(vec![window(2)])
            })
            .expect("after invalidation");
        assert_eq!(calls, 2);
        assert_eq!(list[0].id, 2);
    }

    #[test]
    fn focus_invalidation_clears_cached_foreground_state_immediately() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        let mut calls = 0;

        // A cached observe still lists explorer.exe as the foreground window.
        let before = cache
            .get_or_enumerate_at(start, ttl, || {
                calls += 1;
                Ok(vec![window(1)])
            })
            .expect("before focus");
        assert_eq!(before[0].id, 1);

        // focus_window invalidates after activation: the very next read inside the
        // TTL must enumerate fresh windows instead of returning the stale list.
        cache.invalidate();
        let after = cache
            .get_or_enumerate_at(start + Duration::from_millis(5), ttl, || {
                calls += 1;
                Ok(vec![window(2)])
            })
            .expect("after focus");
        assert_eq!(calls, 2);
        assert_eq!(after[0].id, 2);
    }

    #[test]
    fn failed_enumeration_is_not_cached() {
        let ttl = Duration::from_millis(VISIBLE_WINDOWS_TTL_MS);
        let start = Instant::now();
        let mut cache = VisibleWindowCache::new();
        assert!(cache
            .get_or_enumerate_at(start, ttl, || Err(anyhow::anyhow!("enum failed")))
            .is_err());
        let list = cache
            .get_or_enumerate_at(start, ttl, || Ok(vec![window(7)]))
            .expect("retry succeeds");
        assert_eq!(list.len(), 1);
        assert_eq!(cache.enumerations(), 1);
    }

    #[test]
    fn visible_drive_rect_leaves_normal_windows_alone_and_clamps_offscreen_or_oversized() {
        let work = (0, 0, 1920, 1152);
        // Normal visible window stays untouched.
        assert_eq!(compute_visible_drive_rect([120, 80, 1280, 800], work), None);

        // Off-screen parked / registry-remembered Excel gets centered cleanly inside work area.
        let fixed_offscreen =
            compute_visible_drive_rect([-232, -2264, 1440, 2100], work).expect("normalize offscreen");
        assert!(fixed_offscreen[0] >= work.0 && fixed_offscreen[1] >= work.1);
        assert!(fixed_offscreen[2] <= 1440 && fixed_offscreen[3] <= 900);
        assert!(fixed_offscreen[0] + fixed_offscreen[2] <= work.2);
        assert!(fixed_offscreen[1] + fixed_offscreen[3] <= work.3);

        // Oversized portrait-height window on landscape primary gets clamped to <= 1440x900.
        let fixed_tall =
            compute_visible_drive_rect([100, 20, 1200, 3200], work).expect("normalize oversized");
        assert_eq!(fixed_tall[2], 1200);
        assert_eq!(fixed_tall[3], 900);
    }

    #[test]
    fn resolve_launch_show_window_maximizes_visible_foreground_and_keeps_background_unchanged() {
        // Visible foreground launch maximizes by default when no explicit position is given.
        assert_eq!(
            resolve_launch_show_window(false, false, true),
            LaunchShowWindow::Maximized
        );
        // Caller opting out of maximize gets SW_SHOWNORMAL.
        assert_eq!(
            resolve_launch_show_window(false, false, false),
            LaunchShowWindow::Normal
        );
        // Explicit window placement respects position instead of forcing maximize.
        assert_eq!(
            resolve_launch_show_window(false, true, true),
            LaunchShowWindow::Normal
        );
        // Background / offscreen launches ALWAYS use SW_SHOWNOACTIVATE and never maximize.
        assert_eq!(
            resolve_launch_show_window(true, false, true),
            LaunchShowWindow::NoActivate
        );
        assert_eq!(
            resolve_launch_show_window(true, true, true),
            LaunchShowWindow::NoActivate
        );
        assert_eq!(
            resolve_launch_show_window(true, false, false),
            LaunchShowWindow::NoActivate
        );
    }

    fn three_monitor_layout() -> Vec<DisplayInfo> {
        vec![
            // Display 1: 1920x1200 @ 1.25 -> physical [0, 0, 1920, 1200]
            DisplayInfo {
                id: 1,
                width_pt: 1536.0,
                height_pt: 960.0,
                scale: 1.25,
                origin: [0.0, 0.0],
            },
            // Display 2: 2160x3840 @ 1.5 -> physical [-4720, -2264, 2160, 3840]
            DisplayInfo {
                id: 2,
                width_pt: 1440.0,
                height_pt: 2560.0,
                scale: 1.5,
                origin: [-3146.666_666_666_666_5, -1509.333_333_333_333_3],
            },
            // Display 3: 2560x1440 @ 1.0 -> physical [-2560, -949, 2560, 1440]
            DisplayInfo {
                id: 3,
                width_pt: 2560.0,
                height_pt: 1440.0,
                scale: 1.0,
                origin: [-2560.0, -949.0],
            },
        ]
    }

    #[test]
    fn display_physical_rect_recovers_mixed_dpi_physical_bounds() {
        let displays = three_monitor_layout();
        assert_eq!(display_physical_rect(&displays[0]), [0, 0, 1920, 1200]);
        assert_eq!(display_physical_rect(&displays[1]), [-4720, -2264, 2160, 3840]);
        assert_eq!(display_physical_rect(&displays[2]), [-2560, -949, 2560, 1440]);
    }

    #[test]
    fn display_for_window_rect_resolves_negative_origin_and_straddling_windows() {
        let displays = three_monitor_layout();
        // Exact Display 3 window (negative virtual-desktop coordinates).
        assert_eq!(
            display_for_window_rect([-2560, -949, 2560, 1440], &displays).map(|d| d.id),
            Some(3)
        );
        // Window on Display 1 (positive coordinates).
        assert_eq!(
            display_for_window_rect([100, 100, 1200, 800], &displays).map(|d| d.id),
            Some(1)
        );
        // Window on portrait Display 2 (negative mixed-DPI origin).
        assert_eq!(
            display_for_window_rect([-4500, -2000, 1200, 2000], &displays).map(|d| d.id),
            Some(2)
        );

        // Straddling Display 3 / Display 1, more overlap on Display 1.
        assert_eq!(
            display_for_window_rect([-300, 200, 1000, 800], &displays).map(|d| d.id),
            Some(1)
        );
        // Straddling Display 3 / Display 1, more overlap on Display 3.
        assert_eq!(
            display_for_window_rect([-1200, 0, 1400, 1000], &displays).map(|d| d.id),
            Some(3)
        );

        // No overlap: closest display center wins.
        assert_eq!(
            display_for_window_rect([-6000, -6000, 100, 100], &displays).map(|d| d.id),
            Some(2)
        );
        assert!(display_for_window_rect([0, 0, 100, 100], &[]).is_none());
    }

    #[test]
    fn match_target_window_preferring_display_prefers_focused_or_active_display_window() {
        let windows = vec![
            WindowSummary {
                id: 0x00AA_0001,
                pid: 10,
                exe: "firefox.exe".into(),
                title: "Docs - Firefox".into(),
                rect: [-2000, -500, 900, 700],
            },
            WindowSummary {
                id: 0x00AA_0002,
                pid: 11,
                exe: "firefox.exe".into(),
                title: "Inbox - Firefox".into(),
                rect: [0, 0, 1920, 1200],
            },
        ];
        let active_display_rect = [-2560, -949, 2560, 1440];

        // Backward-compatible match still ranks purely by area.
        assert_eq!(
            match_target_window(&windows, "firefox").unwrap().id,
            0x00AA_0002
        );
        // On the active Display 3, the smaller window there wins over the larger display-1 window.
        assert_eq!(
            match_target_window_preferring_display_with_focus(
                &windows,
                "firefox",
                Some(active_display_rect),
                None,
                None,
            )
            .unwrap()
            .id,
            0x00AA_0001
        );
        // Focused window wins even when the active display is elsewhere.
        assert_eq!(
            match_target_window_preferring_display_with_focus(
                &windows,
                "firefox.exe",
                Some([0, 0, 1920, 1200]),
                Some(0x00AA_0001),
                None,
            )
            .unwrap()
            .id,
            0x00AA_0001
        );
        // Public wrapper prefers the active-display window with no explicit focus hint.
        assert_eq!(
            match_target_window_preferring_display(
                &windows,
                "firefox",
                Some(active_display_rect),
                None,
            )
            .unwrap()
            .id,
            0x00AA_0001
        );
    }

    #[test]
    fn freshly_launched_window_outranks_older_twin_of_the_same_app() {
        let paint = |id: u64, rect: [i32; 4]| WindowSummary {
            id,
            pid: id as u32,
            exe: "mspaint.exe".into(),
            title: "Unbenannt - Paint".into(),
            rect,
        };
        let notepad = WindowSummary {
            id: 30,
            pid: 30,
            exe: "notepad.exe".into(),
            title: "Notes".into(),
            rect: [0, 0, 1920, 1200],
        };
        let display = [0, 0, 1920, 1200];
        let (older, launched) = (10u64, 20u64);
        let pick = |windows: &[WindowSummary], target: &str, preferred: Option<isize>| {
            // The older twin is the focused window, as in the live failure.
            match_target_window_preferring_display_with_focus(
                windows,
                target,
                Some(display),
                Some(older),
                preferred,
            )
            .map(|w| w.id)
        };

        let windows = vec![
            paint(launched, [200, 100, 1000, 700]),
            paint(older, display),
            notepad.clone(),
        ];
        assert_eq!(pick(&windows, "Paint", None), Some(older));
        assert_eq!(pick(&windows, "Paint", Some(20)), Some(launched));
        assert_eq!(pick(&windows, "mspaint.exe", Some(20)), Some(launched));
        // Minimized windows report a tiny off-screen rect but are still the launched one.
        let minimized = vec![paint(launched, [-32000, -32000, 160, 28]), paint(older, display)];
        assert_eq!(pick(&minimized, "Paint", Some(20)), Some(launched));

        // An explicit window id and a different app always beat the preference.
        assert_eq!(pick(&windows, "10", Some(20)), Some(older));
        assert_eq!(pick(&windows, "notepad", Some(20)), Some(30));
        // A launched window that was closed no longer influences the match.
        assert_eq!(
            pick(&[paint(older, display), notepad], "Paint", Some(20)),
            Some(older)
        );
    }

    #[test]
    fn visible_drive_rect_preserves_fullscreen_window_on_negative_secondary_monitor() {
        let display3_work = (-2560, -949, 0, 491);
        assert_eq!(
            compute_visible_drive_rect([-2560, -949, 2560, 1440], display3_work),
            None
        );
        // Using the wrong primary work area would treat that window as oversized and yank it.
        assert!(compute_visible_drive_rect(
            [-2560, -949, 2560, 1440],
            (0, 0, 1920, 1152)
        )
        .is_some());
    }

    #[test]
    fn uwp_calc_alias_matches_calculator_app_and_reused_notepad_follows_monitor() {
        let calc = WindowSummary {
            id: 501,
            pid: 9001,
            exe: "CalculatorApp.exe".into(),
            title: "Rechner".into(),
            rect: [0, 0, 500, 700],
        };
        let notepad_mon2 = WindowSummary {
            id: 602,
            pid: 8002,
            exe: "Notepad.exe".into(),
            title: "WawiNb.dll.config - Notepad".into(),
            rect: [-1920, 0, 1920, 1080],
        };
        let wins = vec![calc.clone(), notepad_mon2.clone()];

        // UWP launcher stub `calc.exe` resolves the hosted `CalculatorApp.exe` window.
        assert_eq!(match_target_window(&wins, "calc.exe").unwrap().id, 501);
        assert_eq!(match_target_window(&wins, "calc").unwrap().id, 501);
        let new_calc = select_launched_window_candidate(
            &wins,
            1234, // stub calc.exe pid already exited
            "calc",
            &[602],
            Some(602),
            Some(501),
            false,
        )
        .expect("new UWP Calculator window must match calc stub");
        assert_eq!(new_calc.window.id, 501);
        assert!(!new_calc.reused_existing);

        // Single-instance Win11 Notepad activated an existing window on Monitor 2:
        // must return reused_existing=true so runner switches display without resizing it.
        let reused = select_launched_window_candidate(
            &wins,
            7777, // stub notepad.exe pid
            "notepad",
            &[501, 602],
            Some(501),
            Some(602),
            false,
        )
        .expect("existing Notepad brought to foreground must settle as reused_existing");
        assert_eq!(reused.window.id, 602);
        assert!(reused.reused_existing);

        // If foreground did not change yet (still Calculator), do NOT falsely claim Notepad.
        assert!(select_launched_window_candidate(
            &wins,
            7777,
            "notepad",
            &[501, 602],
            Some(501),
            Some(501),
            false,
        )
        .is_none());
    }

    #[test]
    fn exe_name_cache_memoizes_per_pass_and_persists_seen_hwnd_pid_pairs() {
        let mut cache = ExeNameCache::new();
        let calls = std::cell::Cell::new(0u32);
        let mut lookup = |pid: u32| {
            calls.set(calls.get() + 1);
            format!("proc_{pid}.exe")
        };

        // Five HWNDs sharing one PID trigger exactly one lookup in pass 1.
        for hwnd in 1..=5 {
            assert_eq!(cache.resolve_window_exe(hwnd, 100, &mut lookup), "proc_100.exe");
        }
        assert_eq!(calls.get(), 1);
        cache.finish_pass();

        // Second pass with the same HWNDs reuses persisted entries with zero lookups.
        for hwnd in 1..=5 {
            assert_eq!(cache.resolve_window_exe(hwnd, 100, &mut lookup), "proc_100.exe");
        }
        assert_eq!(calls.get(), 1);
        cache.finish_pass();
    }

    #[test]
    fn exe_name_cache_misses_on_recycled_hwnd_and_prunes_vanished_windows() {
        let mut cache = ExeNameCache::new();
        let calls = std::cell::Cell::new(0u32);
        let mut lookup = |pid: u32| {
            calls.set(calls.get() + 1);
            format!("proc_{pid}.exe")
        };

        assert_eq!(cache.resolve_window_exe(1, 100, &mut lookup), "proc_100.exe");
        assert_eq!(cache.resolve_window_exe(2, 200, &mut lookup), "proc_200.exe");
        assert_eq!(calls.get(), 2);
        cache.finish_pass();

        // HWND 1 recycled with PID 300 misses; HWND 2 is absent and gets pruned.
        assert_eq!(cache.resolve_window_exe(1, 300, &mut lookup), "proc_300.exe");
        assert_eq!(calls.get(), 3);
        cache.finish_pass();

        assert_eq!(cache.persisted.len(), 1);
        assert!(cache.persisted.contains_key(&(1, 300)));
        // Returning old (1, 100) or vanished (2, 200) must re-query.
        assert_eq!(cache.resolve_window_exe(1, 100, &mut lookup), "proc_100.exe");
        assert_eq!(cache.resolve_window_exe(2, 200, &mut lookup), "proc_200.exe");
        assert_eq!(calls.get(), 5);
    }

    #[test]
    fn exe_name_cache_does_not_persist_empty_or_afh_child_lookups() {
        let mut cache = ExeNameCache::new();
        let fail_calls = std::cell::Cell::new(0u32);
        let mut fail_lookup = |pid: u32| {
            if pid == 300 {
                fail_calls.set(fail_calls.get() + 1);
                String::new()
            } else {
                format!("proc_{pid}.exe")
            }
        };

        // Empty result is memoized within the pass, never persisted across passes.
        assert_eq!(cache.resolve_window_exe(10, 300, &mut fail_lookup), "");
        assert_eq!(cache.resolve_window_exe(11, 300, &mut fail_lookup), "");
        assert_eq!(fail_calls.get(), 1);
        cache.finish_pass();

        assert_eq!(cache.resolve_window_exe(10, 300, &mut fail_lookup), "");
        assert_eq!(fail_calls.get(), 2);
        cache.finish_pass();

        // ApplicationFrameHost child PID uses per-pass memo only.
        let afh_calls = std::cell::Cell::new(0u32);
        let mut afh_lookup = |pid: u32| {
            afh_calls.set(afh_calls.get() + 1);
            format!("uwp_{pid}.exe")
        };
        assert_eq!(cache.resolve_pid_only(500, &mut afh_lookup), "uwp_500.exe");
        assert_eq!(cache.resolve_pid_only(500, &mut afh_lookup), "uwp_500.exe");
        assert_eq!(afh_calls.get(), 1);
        cache.finish_pass();
        assert!(cache.persisted.is_empty());

        assert_eq!(cache.resolve_pid_only(500, &mut afh_lookup), "uwp_500.exe");
        assert_eq!(afh_calls.get(), 2);
    }
}
