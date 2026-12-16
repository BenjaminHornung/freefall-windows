use freefall_core::frame_gate::FrameGate;

const W: u32 = 64;
const H: u32 = 64;

fn solid(level: u8) -> Vec<u8> {
    vec![level; (W as usize) * (H as usize) * 4]
}

fn tick(gate: &mut FrameGate, t_ms: u64, urgent: bool, pixels: &[u8]) -> bool {
    let ts = t_ms as f64 / 1000.0;
    let result = if urgent {
        gate.evaluate_unthrottled(pixels, W, H, ts)
    } else {
        gate.evaluate(pixels, W, H, ts, true)
    };
    matches!(result, Some(Some(_)))
}

fn flash_60ms_at(t_ms: u64, start_ms: u64) -> Vec<u8> {
    if (start_ms..start_ms + 60).contains(&t_ms) {
        solid(220)
    } else {
        solid(20)
    }
}

#[test]
fn fixed_tick_script_detects_a_60ms_change_only_with_urgent_capture() {
    let script = |t_ms: u64| flash_60ms_at(t_ms, 60);

    let mut throttled = FrameGate::new(4.0, 1.0);
    let mut throttled_inside = Vec::new();
    let mut t = 0u64;
    while t <= 500 {
        let pixels = script(t);
        if tick(&mut throttled, t, false, &pixels) && (60..120).contains(&t) {
            throttled_inside.push(t);
        }
        t += 250;
    }
    assert!(
        throttled_inside.is_empty(),
        "4 FPS sampling must miss a 60 ms change, saw {throttled_inside:?}"
    );

    let mut urgent = FrameGate::new(4.0, 1.0);
    let mut urgent_inside = Vec::new();
    let mut t = 0u64;
    while t <= 500 {
        let pixels = script(t);
        if tick(&mut urgent, t, true, &pixels) && (60..120).contains(&t) {
            urgent_inside.push(t);
        }
        t += 25;
    }
    assert_eq!(urgent_inside, vec![75]);
}

#[test]
fn frame_gate_throttle_is_lifted_only_for_the_urgent_window_and_resumes_after() {
    // Each phase has a 60 ms flash: a normal 250 ms tick cannot sample it, while
    // 25 ms urgent ticks inside the wait can.
    let script = |t_ms: u64| {
        let flashed = (300..360).contains(&t_ms)
            || (1110..1170).contains(&t_ms)
            || (1850..1910).contains(&t_ms);
        if flashed {
            solid(220)
        } else {
            solid(20)
        }
    };
    let is_flash_window = |t_ms: u64| {
        (300..360).contains(&t_ms)
            || (1110..1170).contains(&t_ms)
            || (1850..1910).contains(&t_ms)
    };

    let mut gate = FrameGate::new(4.0, 1.0);
    let mut detected = Vec::new();
    let mut record = |gate: &mut FrameGate, t_ms: u64, urgent: bool| {
        let pixels = script(t_ms);
        if tick(gate, t_ms, urgent, &pixels) && is_flash_window(t_ms) {
            detected.push(t_ms);
        }
    };

    // Before the wait: throttled 250 ms cadence misses the first flash.
    for t in (0..=750).step_by(250) {
        record(&mut gate, t, false);
    }
    // While the wait is active: 25 ms urgent cadence catches the second flash.
    for t in (1000..=1500).step_by(25) {
        record(&mut gate, t, true);
    }
    // After the wait: back to the throttled 250 ms cadence and it misses again.
    for t in (1750..=2250).step_by(250) {
        record(&mut gate, t, false);
    }

    assert_eq!(detected, vec![1125]);
}
