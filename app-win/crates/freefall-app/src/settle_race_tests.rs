use super::*;
use freefall_core::frame_gate::FrameGate;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tokio::sync::{mpsc, Notify};

const W: u32 = 64;
const H: u32 = 64;
const CLICK_W: u32 = 160;
const CLICK_H: u32 = 120;

fn solid_frame(level: u8, width: u32, height: u32) -> Vec<u8> {
    vec![level; (width as usize) * (height as usize) * 4]
}

fn paint_block(
    pixels: &mut [u8],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    level: u8,
) {
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y as usize) * (width as usize) + x as usize) * 4;
            pixels[idx] = level;
            pixels[idx + 1] = level;
            pixels[idx + 2] = level;
        }
    }
}

fn capture_tick(
    gate: &mut FrameGate,
    t_ms: u64,
    urgent: bool,
    pixels: &[u8],
    width: u32,
    height: u32,
) -> bool {
    let ts = t_ms as f64 / 1000.0;
    let result = if urgent {
        gate.evaluate_unthrottled(pixels, width, height, ts)
    } else {
        gate.evaluate(pixels, width, height, ts, true)
    };
    matches!(result, Some(Some(_)))
}

fn test_shared_capture() -> SharedCapture {
    let activity = Arc::new(ActivityGate::new());
    activity.set_session_connected(true);
    SharedCapture {
        ctrl: (
            Mutex::new(CaptureControl {
                display_id: 1,
                target_app: None,
                working: false,
                trigger: false,
                stop: false,
                urgent: false,
            }),
            Condvar::new(),
        ),
        latest_wire: Mutex::new(None),
        latest_event: Mutex::new(None),
        latest_raw_for_ocr: Mutex::new(None),
        wire_notify: Notify::new(),
        changed_seq: AtomicU64::new(0),
        start_instant: Instant::now(),
        activity,
    }
}

fn urgent_flag(shared: &SharedCapture) -> bool {
    shared.ctrl.0.lock().unwrap().urgent
}

fn emit_changed_frame(shared: &SharedCapture) {
    shared.changed_seq.fetch_add(1, Ordering::Release);
    shared.wire_notify.notify_one();
}

fn click_pixels(t_ms: u64, local: bool) -> Vec<u8> {
    let mut pixels = solid_frame(40, CLICK_W, CLICK_H);
    if (60..120).contains(&t_ms) {
        if local {
            paint_block(&mut pixels, CLICK_W, 72, 52, 88, 68, 220);
        } else {
            paint_block(&mut pixels, CLICK_W, 0, 0, 10, 10, 220);
        }
    }
    pixels
}

fn click_frame(pixels: Vec<u8>) -> LastFrameForOcr {
    LastFrameForOcr {
        pixels: pixels.into(),
        width: CLICK_W,
        height: CLICK_H,
        is_bgra: true,
        screen_rect: Some([0, 0, CLICK_W as i32, CLICK_H as i32]),
    }
}

fn simulate_click_verification(urgent: bool, local: bool) -> ClickRegionVerdict {
    let step_ms = capture_tick_period(urgent, Duration::from_millis(250)).as_millis() as u64;
    let mut gate = FrameGate::new(4.0, 1.0);
    let baseline = click_pixels(0, local);
    let before = click_frame(baseline.clone());
    assert!(capture_tick(&mut gate, 0, urgent, &baseline, CLICK_W, CLICK_H));
    let click = ScreenPoint { x: 80, y: 60 };
    let mut t = step_ms;
    while t <= CLICK_VERIFY_WAIT_MS {
        let pixels = click_pixels(t, local);
        if capture_tick(&mut gate, t, urgent, &pixels, CLICK_W, CLICK_H) {
            let after = click_frame(pixels);
            return verify_click_region_changed(&before, &after, click);
        }
        t += step_ms;
    }
    verify_click_region_changed(&before, &before, click)
}

fn scripted_settle_frame(t_ms: u64) -> Vec<u8> {
    // The window changes at +60 ms and +180 ms, then paints its final state at
    // +250 ms and stays quiet from there.
    let level = if t_ms < 60 {
        20
    } else if t_ms < 180 {
        90
    } else if t_ms < 250 {
        160
    } else {
        230
    };
    solid_frame(level, W, H)
}

#[test]
fn scripted_mock_capture_detects_short_change_and_settles_only_after_quiet() {
    fn transient(t_ms: u64) -> Vec<u8> {
        if (60..120).contains(&t_ms) {
            solid_frame(220, W, H)
        } else {
            solid_frame(20, W, H)
        }
    }

    let normal_step = capture_tick_period(false, Duration::from_millis(250));
    assert_eq!(normal_step, Duration::from_millis(250));
    let mut throttled = FrameGate::new(4.0, 1.0);
    let mut throttled_inside = Vec::new();
    let mut t = 0u64;
    while t <= 500 {
        let pixels = transient(t);
        if capture_tick(&mut throttled, t, false, &pixels, W, H)
            && (60..120).contains(&t)
        {
            throttled_inside.push(t);
        }
        t += normal_step.as_millis() as u64;
    }
    assert!(
        throttled_inside.is_empty(),
        "4 FPS sampling must miss the 60 ms change, saw {throttled_inside:?}"
    );

    assert_eq!(URGENT_CAPTURE_PERIOD_MS, 25);
    let urgent_step = capture_tick_period(true, Duration::from_millis(250));
    assert_eq!(urgent_step, Duration::from_millis(25));
    let mut urgent = FrameGate::new(4.0, 1.0);
    let mut urgent_inside = Vec::new();
    let mut t = 0u64;
    while t <= 500 {
        let pixels = transient(t);
        if capture_tick(&mut urgent, t, true, &pixels, W, H) && (60..120).contains(&t) {
            urgent_inside.push(t);
        }
        t += urgent_step.as_millis() as u64;
    }
    assert_eq!(urgent_inside, vec![75]);

    let step_ms = urgent_step.as_millis() as u64;
    let mut gate = FrameGate::new(4.0, 1.0);
    let mut tracker = SettleTracker::with_timings(120, 150, 1000);
    assert!(capture_tick(
        &mut gate,
        0,
        true,
        &scripted_settle_frame(0),
        W,
        H
    ));
    let mut changed_times = Vec::new();
    let mut settled_at = None;
    let mut t = step_ms;
    while t <= 600 {
        let pixels = scripted_settle_frame(t);
        let changed = capture_tick(&mut gate, t, true, &pixels, W, H);
        if changed {
            changed_times.push(t);
        }
        let outcome = tracker.update(t, changed);
        if outcome == SettleOutcome::Settled {
            settled_at = Some(t);
            break;
        }
        assert_eq!(outcome, SettleOutcome::Waiting, "at t={t} ms");
        t += step_ms;
    }
    assert_eq!(changed_times, vec![75, 200, 250]);
    let settled_at = settled_at.expect("scripted screen must settle");
    assert_eq!(settled_at, 375);
    assert!(settled_at >= changed_times.last().copied().unwrap() + 120);
}

#[test]
fn click_verification_is_local_and_needs_urgent_sampling_for_a_short_change() {
    match simulate_click_verification(true, true) {
        ClickRegionVerdict::Changed { mad } => {
            assert!(mad > CLICK_VERIFY_MAD_THRESHOLD, "local MAD {mad}")
        }
        other => panic!("expected a local change, got {other:?}"),
    }
    assert!(matches!(
        simulate_click_verification(true, false),
        ClickRegionVerdict::Unchanged { .. }
    ));
    assert!(matches!(
        simulate_click_verification(false, true),
        ClickRegionVerdict::Unchanged { .. }
    ));
}

#[test]
fn urgent_capture_period_and_flag_are_scoped_to_the_active_wait() {
    let period = Duration::from_millis(250);
    let shared = test_shared_capture();
    assert!(!urgent_flag(&shared));
    assert_eq!(capture_tick_period(urgent_flag(&shared), period), period);

    {
        let _urgent = UrgentCapture::new(&shared);
        assert!(urgent_flag(&shared));
        assert_eq!(
            capture_tick_period(urgent_flag(&shared), period),
            Duration::from_millis(25)
        );
    }

    assert!(!urgent_flag(&shared));
    assert_eq!(capture_tick_period(urgent_flag(&shared), period), period);
    assert_eq!(
        capture_tick_period(true, Duration::from_millis(33)),
        Duration::from_millis(25)
    );
    assert_eq!(
        capture_tick_period(true, Duration::from_millis(10)),
        Duration::from_millis(10)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn wait_for_settle_holds_urgent_only_while_the_wait_runs() {
    let shared = test_shared_capture();
    assert!(!urgent_flag(&shared));

    let mut wait = Box::pin(wait_for_settle(&shared, 0, 10_000, 10_000));
    tokio::select! {
        biased;
        outcome = wait.as_mut() => panic!("settle returned before any change: {outcome:?}"),
        _ = tokio::task::yield_now() => {}
    }
    assert!(urgent_flag(&shared));
    emit_changed_frame(&shared);
    let outcome = wait.await;
    assert_eq!(outcome, SettleOutcome::Settled);
    assert!(!urgent_flag(&shared));

    let mut cancelled = Box::pin(wait_for_settle(&shared, 0, 10_000, 10_000));
    tokio::select! {
        biased;
        outcome = cancelled.as_mut() => panic!("settle returned before any change: {outcome:?}"),
        _ = tokio::task::yield_now() => {}
    }
    assert!(urgent_flag(&shared));
    drop(cancelled);
    assert!(!urgent_flag(&shared));
}

#[tokio::test(flavor = "current_thread")]
async fn click_region_report_holds_urgent_only_while_checking() {
    let shared = Arc::new(test_shared_capture());
    let before = click_frame(click_pixels(0, true));
    let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
    let mut report = Box::pin(report_click_region_change(
        Arc::clone(&shared),
        before,
        ScreenPoint { x: 80, y: 60 },
        ui_tx,
    ));
    tokio::select! {
        biased;
        result = report.as_mut() => panic!("click verification finished before deadline: {result:?}"),
        _ = tokio::task::yield_now() => {}
    }
    assert!(urgent_flag(&shared));
    drop(report);
    assert!(!urgent_flag(&shared));
}
