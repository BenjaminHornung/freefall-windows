//! Zero-dependency native 24 kHz mono PCM16 speaker output for Windows.
//!
//! Mirrors the dynamic winmm.dll resolution in `mic.rs` (`LoadLibraryW` /
//! `GetProcAddress`), so no extra crate features or native libraries are
//! required. Non-Windows builds expose a compiling no-op stub.
//!
//! Playback keeps several buffers submitted at once so winmm never runs dry
//! between two chunks, and fades the edges of every utterance.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

pub const SPEAKER_SAMPLE_RATE_HZ: u32 = 24_000;
pub const SPEAKER_CHANNELS: u16 = 1;
pub const SPEAKER_BITS_PER_SAMPLE: u16 = 16;
pub const ANTI_ECHO_TAIL_MS: u64 = 250;

const BYTES_PER_SAMPLE: usize = SPEAKER_BITS_PER_SAMPLE as usize / 8;

/// 200 ms of 24 kHz mono PCM16: bounded playback buffer size.
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_CHUNK_MS: u32 = 200;
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_CHUNK_BYTES: usize = (SPEAKER_SAMPLE_RATE_HZ as usize / 1000)
    * SPEAKER_CHUNK_MS as usize
    * SPEAKER_CHANNELS as usize
    * BYTES_PER_SAMPLE;
/// Chunks that may wait for a free device buffer before new audio is dropped.
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_QUEUE_CAPACITY: usize = 64;

/// 2 ms: too short to hear, long enough to remove the DC step that a hard
/// start or stop sends to the loudspeaker as a click.
const EDGE_FADE_MS: usize = 2;
const EDGE_FADE_SAMPLES: usize = SPEAKER_SAMPLE_RATE_HZ as usize / 1000 * EDGE_FADE_MS;
#[cfg_attr(not(windows), allow(dead_code))]
const EDGE_FADE_BYTES: usize = EDGE_FADE_SAMPLES * BYTES_PER_SAMPLE;

/// Returns `true` while TTS audio is playing or within `tail_ms` after the
/// last playback buffer finished.
///
/// The client resets its live VAD and drops microphone chunks while this is
/// true, preventing Freefall's microphone from transcribing its own voice.
pub fn should_suppress_mic_for_echo(
    is_playing: bool,
    last_playback_ended: Option<Instant>,
    now: Instant,
    tail_ms: u64,
) -> bool {
    if is_playing {
        return true;
    }
    match last_playback_ended {
        Some(ended) => now.saturating_duration_since(ended) < Duration::from_millis(tail_ms),
        None => false,
    }
}

/// Splits a PCM16 byte stream into bounded, 2-byte aligned chunks.
///
/// A trailing odd byte is dropped safely because it cannot form a PCM16
/// sample. `max_chunk_bytes` is rounded down to an even boundary; a value
/// below two bytes yields no chunks.
pub fn chunk_pcm16_samples(pcm: &[u8], max_chunk_bytes: usize) -> Vec<Vec<u8>> {
    let max_chunk = max_chunk_bytes - (max_chunk_bytes % 2);
    if max_chunk < 2 {
        return Vec::new();
    }
    let usable = pcm.len() - (pcm.len() % 2);
    if usable == 0 {
        return Vec::new();
    }
    pcm[..usable]
        .chunks(max_chunk)
        .map(|chunk| chunk.to_vec())
        .collect()
}

/// Which edge of a PCM chunk [`apply_pcm16_edge_fade`] ramps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmEdge {
    /// Rises from silence at the first sample.
    FadeIn,
    /// Falls to silence at the last sample.
    FadeOut,
}

/// Applies a linear gain ramp over up to `fade_samples` samples to one edge of
/// little-endian PCM16 audio. The outermost sample becomes exactly zero; a
/// chunk shorter than the ramp is faded over its whole length.
pub fn apply_pcm16_edge_fade(pcm: &mut [u8], edge: PcmEdge, fade_samples: usize) {
    let sample_count = pcm.len() / BYTES_PER_SAMPLE;
    let ramp_samples = fade_samples.min(sample_count);
    for distance_from_edge in 0..ramp_samples {
        let sample_index = match edge {
            PcmEdge::FadeIn => distance_from_edge,
            PcmEdge::FadeOut => sample_count - 1 - distance_from_edge,
        };
        let offset = sample_index * BYTES_PER_SAMPLE;
        let sample = i16::from_le_bytes([pcm[offset], pcm[offset + 1]]);
        let faded = i64::from(sample) * distance_from_edge as i64 / ramp_samples as i64;
        pcm[offset..offset + BYTES_PER_SAMPLE].copy_from_slice(&(faded as i16).to_le_bytes());
    }
}

/// Fades the edges of an utterance that arrives as a chunk stream without an
/// end marker. The newest 2 ms are held back until either more audio arrives
/// (then they are played unchanged) or the utterance is over.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Default)]
struct UtteranceEdgeFader {
    started: bool,
    held_tail: Vec<u8>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl UtteranceEdgeFader {
    /// Accepts the next chunk and returns the audio that is ready to play.
    fn push(&mut self, chunk: &[u8]) -> Vec<u8> {
        let mut pcm = std::mem::take(&mut self.held_tail);
        pcm.extend_from_slice(chunk);
        if !self.started {
            self.started = true;
            apply_pcm16_edge_fade(&mut pcm, PcmEdge::FadeIn, EDGE_FADE_SAMPLES);
        }
        self.held_tail = pcm.split_off(pcm.len().saturating_sub(EDGE_FADE_BYTES));
        pcm
    }

    fn holds_tail(&self) -> bool {
        !self.held_tail.is_empty()
    }

    /// Ends the utterance and returns its faded-out tail.
    fn finish(&mut self) -> Vec<u8> {
        self.started = false;
        let mut tail = std::mem::take(&mut self.held_tail);
        apply_pcm16_edge_fade(&mut tail, PcmEdge::FadeOut, EDGE_FADE_SAMPLES);
        tail
    }

    /// Drops the held tail; the next chunk starts a new utterance.
    fn reset(&mut self) {
        self.started = false;
        self.held_tail.clear();
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::mem::{size_of, transmute_copy};
    use std::sync::atomic::Ordering;
    use std::sync::{Condvar, MutexGuard, OnceLock, PoisonError};
    use std::thread::JoinHandle;

    use anyhow::anyhow;
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const CALLBACK_NULL: u32 = 0;
    const WHDR_DONE: u32 = 0x0000_0001;
    const TIME_SAMPLES: u32 = 0x0000_0002;
    const MMSYSERR_NOERROR: u32 = 0;
    const WAVERR_UNPREPARED: u32 = 34;

    /// Buffers kept submitted at the same time. winmm starts the next buffer
    /// without a gap as long as it is already queued when the current one ends.
    const SPEAKER_QUEUE_DEPTH: usize = 4;
    /// How often finished buffers are replaced while audio is playing.
    const PLAYBACK_POLL: Duration = Duration::from_millis(5);
    /// The faded tail is submitted this long before the device runs dry. It
    /// covers the ~16 ms Windows timer granularity of `PLAYBACK_POLL`.
    const TAIL_LEAD: Duration = Duration::from_millis(50);
    /// How long a reset device may take to hand its buffers back.
    const RESET_TIMEOUT: Duration = Duration::from_millis(500);

    type WaveOutOpenFn = unsafe extern "system" fn(
        *mut *mut c_void,
        u32,
        *const WaveFormatEx,
        usize,
        usize,
        u32,
    ) -> u32;
    type WaveOutHeaderFn = unsafe extern "system" fn(*mut c_void, *mut WaveHdr, u32) -> u32;
    type WaveOutPositionFn = unsafe extern "system" fn(*mut c_void, *mut MmTime, u32) -> u32;
    type WaveOutSimpleFn = unsafe extern "system" fn(*mut c_void) -> u32;

    /// WAVEFORMATEX layout read by winmm.dll.
    #[repr(C, packed(1))]
    #[allow(dead_code)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    impl WaveFormatEx {
        fn pcm_24k_mono() -> Self {
            Self {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: SPEAKER_CHANNELS,
                n_samples_per_sec: SPEAKER_SAMPLE_RATE_HZ,
                n_avg_bytes_per_sec: SPEAKER_SAMPLE_RATE_HZ
                    * SPEAKER_CHANNELS as u32
                    * (SPEAKER_BITS_PER_SAMPLE as u32 / 8),
                n_block_align: SPEAKER_CHANNELS * (SPEAKER_BITS_PER_SAMPLE / 8),
                w_bits_per_sample: SPEAKER_BITS_PER_SAMPLE,
                cb_size: 0,
            }
        }
    }

    /// WAVEHDR layout shared with winmm.dll.
    #[repr(C)]
    #[allow(dead_code)]
    struct WaveHdr {
        lp_data: *mut u8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    /// MMTIME layout: a type tag followed by an 8-byte union whose first word
    /// is the sample count for `TIME_SAMPLES`.
    #[repr(C)]
    struct MmTime {
        w_type: u32,
        value: u32,
        union_tail: u32,
    }

    #[derive(Clone, Copy)]
    struct WinmmApi {
        wave_out_open: WaveOutOpenFn,
        wave_out_prepare_header: WaveOutHeaderFn,
        wave_out_write: WaveOutHeaderFn,
        wave_out_unprepare_header: WaveOutHeaderFn,
        wave_out_get_position: WaveOutPositionFn,
        wave_out_reset: WaveOutSimpleFn,
        wave_out_close: WaveOutSimpleFn,
    }

    fn load_proc(module: HMODULE, name: &[u8]) -> Option<usize> {
        let proc = unsafe { GetProcAddress(module, PCSTR(name.as_ptr())) }?;
        Some(proc as usize)
    }

    fn resolve<T: Copy>(
        module: HMODULE,
        name: &[u8],
        symbol: &str,
    ) -> std::result::Result<T, String> {
        let address = load_proc(module, name)
            .ok_or_else(|| format!("winmm.dll is missing required symbol {symbol}"))?;
        Ok(unsafe { transmute_copy::<usize, T>(&address) })
    }

    impl WinmmApi {
        fn load() -> Result<Self> {
            static API: OnceLock<std::result::Result<WinmmApi, String>> = OnceLock::new();
            let cached = API.get_or_init(|| {
                let wide: Vec<u16> = "winmm.dll"
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                // System DLLs stay loaded for the process lifetime, so the
                // resolved function pointers remain valid.
                let module = unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }
                    .map_err(|err| format!("failed to load winmm.dll: {err}"))?;
                Ok(WinmmApi {
                    wave_out_open: resolve(module, b"waveOutOpen\0", "waveOutOpen")?,
                    wave_out_prepare_header: resolve(
                        module,
                        b"waveOutPrepareHeader\0",
                        "waveOutPrepareHeader",
                    )?,
                    wave_out_write: resolve(module, b"waveOutWrite\0", "waveOutWrite")?,
                    wave_out_unprepare_header: resolve(
                        module,
                        b"waveOutUnprepareHeader\0",
                        "waveOutUnprepareHeader",
                    )?,
                    wave_out_get_position: resolve(
                        module,
                        b"waveOutGetPosition\0",
                        "waveOutGetPosition",
                    )?,
                    wave_out_reset: resolve(module, b"waveOutReset\0", "waveOutReset")?,
                    wave_out_close: resolve(module, b"waveOutClose\0", "waveOutClose")?,
                })
            });
            cached
                .as_ref()
                .map(|api| *api)
                .map_err(|message| anyhow!("{message}"))
        }
    }

    fn wave_out_error_label(code: u32) -> &'static str {
        match code {
            2 => "bad device id (no audio output device detected)",
            4 => "device already allocated",
            5 => "invalid handle",
            6 => "no audio output driver available",
            7 => "out of memory",
            8 => "operation not supported",
            11 => "invalid parameter",
            32 => "unsupported wave format",
            33 => "buffers still playing",
            34 => "buffer not prepared",
            _ => "waveOut error",
        }
    }

    /// One buffer handed to winmm. Both allocations must stay alive and in
    /// place until the header is unprepared.
    struct InFlightBuffer {
        header: Box<WaveHdr>,
        pcm: Box<[u8]>,
    }

    struct PlaybackResources {
        api: WinmmApi,
        handle: *mut c_void,
        /// Submitted buffers in playback order.
        in_flight: VecDeque<InFlightBuffer>,
        /// Samples in the buffers already taken back since the last device
        /// reset, i.e. the device position at which the front buffer starts.
        reclaimed_samples: u32,
        /// Estimated end of the submitted audio. The device starts slightly
        /// after submission, so the estimate is early rather than late.
        drained_at: Instant,
    }

    // The playback thread has exclusive ownership; the device handle and the
    // buffers are only touched on that thread after start() hands them over.
    unsafe impl Send for PlaybackResources {}

    impl PlaybackResources {
        fn new(api: WinmmApi, handle: *mut c_void) -> Self {
            Self {
                api,
                handle,
                in_flight: VecDeque::with_capacity(SPEAKER_QUEUE_DEPTH),
                reclaimed_samples: 0,
                drained_at: Instant::now(),
            }
        }

        fn open(api: WinmmApi) -> Result<Self> {
            let format = WaveFormatEx::pcm_24k_mono();
            let mut handle: *mut c_void = std::ptr::null_mut();
            let result = unsafe {
                (api.wave_out_open)(
                    &mut handle,
                    WAVE_MAPPER,
                    &format as *const WaveFormatEx,
                    0,
                    0,
                    CALLBACK_NULL,
                )
            };
            if result != MMSYSERR_NOERROR {
                return Err(anyhow!(
                    "failed to open speaker (waveOutOpen error {result}: {})",
                    wave_out_error_label(result)
                ));
            }
            Ok(Self::new(api, handle))
        }

        fn is_busy(&self) -> bool {
            !self.in_flight.is_empty()
        }

        fn has_free_slot(&self) -> bool {
            self.in_flight.len() < SPEAKER_QUEUE_DEPTH
        }

        /// `true` when the submitted audio ends within `TAIL_LEAD`.
        fn is_running_dry(&self) -> bool {
            self.in_flight.is_empty()
                || self.drained_at.saturating_duration_since(Instant::now()) <= TAIL_LEAD
        }

        /// Prepares and queues one buffer without waiting for playback.
        fn submit(&mut self, pcm: Vec<u8>) -> Result<()> {
            if pcm.is_empty() {
                return Ok(());
            }
            let mut pcm = pcm.into_boxed_slice();
            let mut header = Box::new(WaveHdr {
                lp_data: pcm.as_mut_ptr(),
                dw_buffer_length: pcm.len() as u32,
                dw_bytes_recorded: 0,
                dw_user: 0,
                dw_flags: 0,
                dw_loops: 0,
                lp_next: std::ptr::null_mut(),
                reserved: 0,
            });
            let header_size = size_of::<WaveHdr>() as u32;
            let result = unsafe {
                (self.api.wave_out_prepare_header)(self.handle, &mut *header, header_size)
            };
            if result != MMSYSERR_NOERROR {
                return Err(anyhow!(
                    "failed to prepare speaker buffer (waveOutPrepareHeader error {result}: {})",
                    wave_out_error_label(result)
                ));
            }
            let result =
                unsafe { (self.api.wave_out_write)(self.handle, &mut *header, header_size) };
            if result != MMSYSERR_NOERROR {
                unsafe {
                    let _ = (self.api.wave_out_unprepare_header)(
                        self.handle,
                        &mut *header,
                        header_size,
                    );
                }
                return Err(anyhow!(
                    "failed to queue speaker buffer (waveOutWrite error {result}: {})",
                    wave_out_error_label(result)
                ));
            }

            let now = Instant::now();
            let starts_at = if self.in_flight.is_empty() {
                now
            } else {
                self.drained_at.max(now)
            };
            let samples = (pcm.len() / BYTES_PER_SAMPLE) as u64;
            self.drained_at = starts_at
                + Duration::from_micros(samples * 1_000_000 / u64::from(SPEAKER_SAMPLE_RATE_HZ));
            self.in_flight.push_back(InFlightBuffer { header, pcm });
            Ok(())
        }

        fn submit_or_warn(&mut self, pcm: Vec<u8>) {
            if let Err(err) = self.submit(pcm) {
                tracing::warn!("freefall audio output failed: {err:#}");
            }
        }

        /// Takes back every buffer the device has finished, oldest first.
        fn reclaim_done(&mut self) {
            while let Some(front) = self.in_flight.front() {
                let flags = unsafe { std::ptr::read_volatile(&front.header.dw_flags) };
                if flags & WHDR_DONE == 0 {
                    return;
                }
                if let Some(buffer) = self.in_flight.pop_front() {
                    let samples = (buffer.pcm.len() / BYTES_PER_SAMPLE) as u32;
                    self.reclaimed_samples = self.reclaimed_samples.wrapping_add(samples);
                    self.unprepare(buffer);
                }
            }
        }

        fn unprepare(&self, mut buffer: InFlightBuffer) {
            let result = unsafe {
                (self.api.wave_out_unprepare_header)(
                    self.handle,
                    &mut *buffer.header,
                    size_of::<WaveHdr>() as u32,
                )
            };
            if result != MMSYSERR_NOERROR && result != WAVERR_UNPREPARED {
                // winmm may still reference the header/buffer; leak them
                // rather than freeing memory the audio driver could read.
                std::mem::forget(buffer);
                tracing::warn!(
                    "failed to unprepare speaker buffer (waveOutUnprepareHeader error {result}: {})",
                    wave_out_error_label(result)
                );
            }
        }

        /// Stops the device and takes every submitted buffer back.
        fn reset(&mut self) {
            unsafe {
                let _ = (self.api.wave_out_reset)(self.handle);
            }
            let deadline = Instant::now() + RESET_TIMEOUT;
            self.reclaim_done();
            while self.is_busy() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
                self.reclaim_done();
            }
            for buffer in self.in_flight.drain(..) {
                // Never returned by the driver, which may still read them.
                std::mem::forget(buffer);
            }
            self.reclaimed_samples = 0;
        }

        /// Cuts playback off at once. A 2 ms fade-out that continues at the
        /// current playback position replaces the hard step to silence.
        fn flush(&mut self) {
            if !self.is_busy() {
                return;
            }
            let mut fade_out = self.upcoming_pcm(EDGE_FADE_BYTES);
            self.reset();
            apply_pcm16_edge_fade(&mut fade_out, PcmEdge::FadeOut, EDGE_FADE_SAMPLES);
            self.submit_or_warn(fade_out);
        }

        /// Up to `max_bytes` of submitted audio that the device plays next.
        /// Empty when the driver cannot report a sample position.
        fn upcoming_pcm(&self, max_bytes: usize) -> Vec<u8> {
            let Some(position) = self.position_samples() else {
                return Vec::new();
            };
            let played_samples = position.wrapping_sub(self.reclaimed_samples) as usize;
            self.in_flight
                .iter()
                .flat_map(|buffer| buffer.pcm.iter().copied())
                .skip(played_samples.saturating_mul(BYTES_PER_SAMPLE))
                .take(max_bytes)
                .collect()
        }

        /// Samples played since the device was opened or last reset.
        fn position_samples(&self) -> Option<u32> {
            let mut time = MmTime {
                w_type: TIME_SAMPLES,
                value: 0,
                union_tail: 0,
            };
            let result = unsafe {
                (self.api.wave_out_get_position)(
                    self.handle,
                    &mut time,
                    size_of::<MmTime>() as u32,
                )
            };
            // A driver without sample positions answers in another unit.
            (result == MMSYSERR_NOERROR && time.w_type == TIME_SAMPLES).then_some(time.value)
        }
    }

    impl Drop for PlaybackResources {
        fn drop(&mut self) {
            if self.handle.is_null() {
                return;
            }
            self.reset();
            unsafe {
                let _ = (self.api.wave_out_close)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }

    /// What the playback thread has to do next.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PlaybackSignal {
        Play,
        Flush,
        Stop,
    }

    #[derive(Default)]
    struct PlaybackQueue {
        chunks: VecDeque<Vec<u8>>,
        flush_requested: bool,
        stopped: bool,
    }

    impl PlaybackQueue {
        fn has_command(&self) -> bool {
            self.flush_requested || self.stopped
        }
    }

    /// Hands audio and commands to the playback thread. Both share one lock,
    /// so a flush drops exactly the audio that was queued before it.
    #[derive(Default)]
    struct PlaybackControl {
        queue: Mutex<PlaybackQueue>,
        changed: Condvar,
    }

    impl PlaybackControl {
        fn lock(&self) -> MutexGuard<'_, PlaybackQueue> {
            self.queue.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Returns `false` when the chunk was dropped because the queue is full
        /// or playback has stopped.
        fn enqueue(&self, chunk: Vec<u8>) -> bool {
            let mut queue = self.lock();
            if queue.stopped || queue.chunks.len() >= SPEAKER_QUEUE_CAPACITY {
                return false;
            }
            queue.chunks.push_back(chunk);
            self.changed.notify_one();
            true
        }

        fn flush(&self) {
            let mut queue = self.lock();
            queue.chunks.clear();
            queue.flush_requested = true;
            self.changed.notify_one();
        }

        fn stop(&self) {
            self.lock().stopped = true;
            self.changed.notify_one();
        }

        /// Next chunk to play. While a command is pending the queue already
        /// belongs to the time after it, so nothing is handed out.
        fn next_chunk(&self) -> Option<Vec<u8>> {
            let mut queue = self.lock();
            if queue.has_command() {
                return None;
            }
            queue.chunks.pop_front()
        }

        /// Commands wake the thread at once. Without one, a busy device is
        /// serviced every `PLAYBACK_POLL`; an idle device waits for audio.
        fn wait(&self, device_busy: bool) -> PlaybackSignal {
            let queue = self.lock();
            let mut queue = if device_busy {
                self.changed
                    .wait_timeout_while(queue, PLAYBACK_POLL, |queue| !queue.has_command())
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            } else {
                self.changed
                    .wait_while(queue, |queue| {
                        !queue.has_command() && queue.chunks.is_empty()
                    })
                    .unwrap_or_else(PoisonError::into_inner)
            };
            if queue.stopped {
                PlaybackSignal::Stop
            } else if std::mem::take(&mut queue.flush_requested) {
                PlaybackSignal::Flush
            } else {
                PlaybackSignal::Play
            }
        }
    }

    /// Playback state read by the anti-echo gate of the microphone.
    #[derive(Clone, Default)]
    struct PlaybackStatus {
        is_playing: Arc<AtomicBool>,
        last_ended_at: Arc<Mutex<Option<Instant>>>,
    }

    impl PlaybackStatus {
        fn mark_started(&self) {
            self.is_playing.store(true, Ordering::SeqCst);
        }

        /// The end time is published first, so the microphone never sees
        /// "not playing" without the echo tail that follows it.
        fn mark_ended(&self) {
            *self
                .last_ended_at
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
            self.is_playing.store(false, Ordering::SeqCst);
        }
    }

    fn playback_loop(
        mut device: PlaybackResources,
        control: Arc<PlaybackControl>,
        status: PlaybackStatus,
    ) {
        // Keeps refills and flushes on time while the machine is busy.
        let _boost = crate::platform::thread_priority::boost_capture_thread();
        let mut fader = UtteranceEdgeFader::default();
        let mut playing = false;
        loop {
            match control.wait(device.is_busy() || fader.holds_tail()) {
                PlaybackSignal::Play => {}
                PlaybackSignal::Flush => {
                    fader.reset();
                    device.flush();
                    if std::mem::take(&mut playing) {
                        status.mark_ended();
                    }
                }
                PlaybackSignal::Stop => break,
            }

            device.reclaim_done();
            let mut queue_drained = false;
            while device.has_free_slot() {
                let Some(chunk) = control.next_chunk() else {
                    queue_drained = true;
                    break;
                };
                if !playing {
                    playing = true;
                    status.mark_started();
                }
                device.submit_or_warn(fader.push(&chunk));
            }
            if queue_drained && fader.holds_tail() && device.is_running_dry() {
                device.submit_or_warn(fader.finish());
            }
            if playing && queue_drained && !device.is_busy() && !fader.holds_tail() {
                playing = false;
                status.mark_ended();
            }
        }
        drop(device);
        if playing {
            status.mark_ended();
        }
    }

    /// Handle to a running 24 kHz mono PCM16 speaker playback thread.
    pub struct PcmAudioPlayer {
        control: Arc<PlaybackControl>,
        status: PlaybackStatus,
        join: Option<JoinHandle<()>>,
    }

    impl PcmAudioPlayer {
        /// Open the default output device and start the playback thread.
        pub fn start() -> Result<Self> {
            let api = WinmmApi::load()?;
            Self::spawn(PlaybackResources::open(api)?)
        }

        fn spawn(device: PlaybackResources) -> Result<Self> {
            let control = Arc::new(PlaybackControl::default());
            let status = PlaybackStatus::default();
            let thread_control = Arc::clone(&control);
            let thread_status = status.clone();
            let join = std::thread::Builder::new()
                .name("freefall-audio-out".to_string())
                .spawn(move || playback_loop(device, thread_control, thread_status))
                .map_err(|err| anyhow!("failed to spawn speaker playback thread: {err}"))?;
            Ok(Self {
                control,
                status,
                join: Some(join),
            })
        }

        /// Queue PCM16 bytes for playback. Oversized payloads are split into
        /// bounded 200 ms buffers; excess audio is dropped when the queue is full.
        pub fn enqueue(&self, pcm: Vec<u8>) {
            for chunk in chunk_pcm16_samples(&pcm, SPEAKER_CHUNK_BYTES) {
                if !self.control.enqueue(chunk) {
                    break;
                }
            }
        }

        /// Silences everything queued so far and returns without waiting.
        /// winmm stops within about one 10 ms device period. Audio enqueued
        /// afterwards plays normally.
        pub fn flush(&self) {
            self.control.flush();
        }

        pub fn is_playing_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.status.is_playing)
        }

        pub fn last_ended_at(&self) -> Arc<Mutex<Option<Instant>>> {
            Arc::clone(&self.status.last_ended_at)
        }

        pub fn stop(&mut self) {
            self.control.stop();
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
            self.status.is_playing.store(false, Ordering::SeqCst);
        }
    }

    impl Drop for PcmAudioPlayer {
        fn drop(&mut self) {
            self.stop();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const WAVERR_STILLPLAYING: u32 = 33;
        /// Required ring size, stated independently of the implementation.
        const GAPLESS_BUFFERS: usize = 4;

        #[derive(Default)]
        struct FakeDeviceState {
            /// Addresses of the submitted headers that have not finished.
            playing: VecDeque<usize>,
            /// PCM of every buffer ever submitted.
            written: Vec<Vec<u8>>,
            prepared: usize,
            resets: usize,
            position_samples: u32,
        }

        /// In-memory winmm device whose buffers only finish on request.
        #[derive(Default)]
        struct FakeDevice {
            state: Mutex<FakeDeviceState>,
        }

        unsafe fn mark_done(header: usize) {
            let flags = std::ptr::addr_of_mut!((*(header as *mut WaveHdr)).dw_flags);
            std::ptr::write_volatile(flags, std::ptr::read_volatile(flags) | WHDR_DONE);
        }

        unsafe fn fake_state<'a>(handle: *mut c_void) -> MutexGuard<'a, FakeDeviceState> {
            (*(handle as *const FakeDevice)).state()
        }

        unsafe extern "system" fn fake_open(
            _handle: *mut *mut c_void,
            _device: u32,
            _format: *const WaveFormatEx,
            _callback: usize,
            _instance: usize,
            _flags: u32,
        ) -> u32 {
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_prepare(
            handle: *mut c_void,
            _header: *mut WaveHdr,
            _size: u32,
        ) -> u32 {
            fake_state(handle).prepared += 1;
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_write(
            handle: *mut c_void,
            header: *mut WaveHdr,
            _size: u32,
        ) -> u32 {
            let mut state = fake_state(handle);
            let length = (*header).dw_buffer_length as usize;
            let pcm = std::slice::from_raw_parts((*header).lp_data, length).to_vec();
            state.written.push(pcm);
            state.playing.push_back(header as usize);
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_unprepare(
            handle: *mut c_void,
            header: *mut WaveHdr,
            _size: u32,
        ) -> u32 {
            let mut state = fake_state(handle);
            if state.playing.contains(&(header as usize)) {
                return WAVERR_STILLPLAYING;
            }
            state.prepared -= 1;
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_position(
            handle: *mut c_void,
            time: *mut MmTime,
            _size: u32,
        ) -> u32 {
            (*time).value = fake_state(handle).position_samples;
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_reset(handle: *mut c_void) -> u32 {
            let mut state = fake_state(handle);
            state.resets += 1;
            state.position_samples = 0;
            for header in std::mem::take(&mut state.playing) {
                mark_done(header);
            }
            MMSYSERR_NOERROR
        }

        unsafe extern "system" fn fake_close(_handle: *mut c_void) -> u32 {
            MMSYSERR_NOERROR
        }

        impl FakeDevice {
            fn start_player(self: &Arc<Self>) -> PcmAudioPlayer {
                let api = WinmmApi {
                    wave_out_open: fake_open,
                    wave_out_prepare_header: fake_prepare,
                    wave_out_write: fake_write,
                    wave_out_unprepare_header: fake_unprepare,
                    wave_out_get_position: fake_position,
                    wave_out_reset: fake_reset,
                    wave_out_close: fake_close,
                };
                let handle = Arc::as_ptr(self) as *mut c_void;
                PcmAudioPlayer::spawn(PlaybackResources::new(api, handle)).expect("start player")
            }

            fn state(&self) -> MutexGuard<'_, FakeDeviceState> {
                self.state.lock().unwrap_or_else(PoisonError::into_inner)
            }

            fn finish_oldest_buffer(&self) {
                if let Some(header) = self.state().playing.pop_front() {
                    unsafe { mark_done(header) };
                }
            }

            fn play_to_the_end(&self, player: &PcmAudioPlayer) {
                wait_until("playback ends", || {
                    self.finish_oldest_buffer();
                    !player.is_playing_flag().load(Ordering::SeqCst)
                });
            }
        }

        fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !condition() {
                assert!(Instant::now() < deadline, "timed out waiting until {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        fn constant_pcm(level: i16, samples: usize) -> Vec<u8> {
            level.to_le_bytes().repeat(samples)
        }

        #[test]
        fn playback_keeps_four_buffers_submitted_and_loses_no_audio() {
            const CHUNKS: usize = 6;
            let chunk_samples = SPEAKER_CHUNK_BYTES / BYTES_PER_SAMPLE;
            let device = Arc::new(FakeDevice::default());
            let mut player = device.start_player();

            player.enqueue(constant_pcm(1_000, CHUNKS * chunk_samples));
            wait_until("four buffers are submitted", || {
                device.state().playing.len() == GAPLESS_BUFFERS
            });
            std::thread::sleep(Duration::from_millis(40));
            assert_eq!(
                device.state().written.len(),
                GAPLESS_BUFFERS,
                "no more buffers than slots may be submitted"
            );

            device.finish_oldest_buffer();
            wait_until("the finished slot is refilled", || {
                device.state().written.len() == GAPLESS_BUFFERS + 1
            });
            assert!(player.is_playing_flag().load(Ordering::SeqCst));

            device.play_to_the_end(&player);
            let played = device.state().written.concat();
            assert_eq!(played.len(), CHUNKS * SPEAKER_CHUNK_BYTES);
            assert_eq!(played[..2], [0, 0], "utterance starts silent");
            assert_eq!(played[played.len() - 2..], [0, 0], "utterance ends silent");
            assert!(
                played[EDGE_FADE_BYTES..played.len() - EDGE_FADE_BYTES]
                    == constant_pcm(1_000, CHUNKS * chunk_samples - 2 * EDGE_FADE_SAMPLES)[..],
                "audio between the edges, including chunk borders, must be unchanged"
            );
            assert_eq!(device.state().prepared, 0, "every buffer is unprepared");
            assert!(player.last_ended_at().lock().unwrap().is_some());
            player.stop();
        }

        #[test]
        fn flush_silences_stale_speech_but_keeps_speech_queued_after_it() {
            let device = Arc::new(FakeDevice::default());
            let mut player = device.start_player();

            player.enqueue(constant_pcm(1_000, 10 * SPEAKER_CHUNK_BYTES / 2));
            wait_until("stale speech fills the device", || {
                device.state().playing.len() == GAPLESS_BUFFERS
            });
            device.state().position_samples = 100;

            player.flush();
            player.enqueue(constant_pcm(2_000, 2_400));
            wait_until("fresh speech is submitted", || {
                device.state().written.len() >= GAPLESS_BUFFERS + 2
            });
            {
                let state = device.state();
                assert_eq!(state.resets, 1, "the device must be reset");
                assert_eq!(
                    state.prepared,
                    state.playing.len(),
                    "stale buffers must be unprepared"
                );
                let fade_out = &state.written[GAPLESS_BUFFERS];
                assert_eq!(fade_out.len(), EDGE_FADE_BYTES);
                assert_eq!(fade_out[fade_out.len() - 2..], [0, 0]);
                let fresh = &state.written[GAPLESS_BUFFERS + 1];
                assert!(
                    fresh[EDGE_FADE_BYTES..]
                        .chunks_exact(2)
                        .all(|sample| sample == 2_000i16.to_le_bytes()),
                    "only speech queued after the flush may follow it"
                );
            }

            // Without newer speech, a flush ends playback for the echo gate ...
            player.flush();
            wait_until("playback is reported as ended", || {
                !player.is_playing_flag().load(Ordering::SeqCst)
            });
            device.play_to_the_end(&player);
            let ended_at = *player.last_ended_at().lock().unwrap();
            assert!(ended_at.is_some());

            // ... and an idle flush must not mute the microphone again.
            player.flush();
            std::thread::sleep(Duration::from_millis(40));
            assert_eq!(*player.last_ended_at().lock().unwrap(), ended_at);
            player.stop();
        }

        #[test]
        fn chunks_queued_behind_a_pending_flush_wait_for_the_device_reset() {
            let control = PlaybackControl::default();
            assert!(control.enqueue(vec![1, 1]));
            control.flush();
            assert!(control.enqueue(vec![2, 2]));

            assert_eq!(
                control.next_chunk(),
                None,
                "fresh speech submitted before the reset would be discarded by it"
            );
            assert_eq!(control.wait(true), PlaybackSignal::Flush);
            assert_eq!(control.next_chunk(), Some(vec![2, 2]));
        }

        #[test]
        fn wave_format_and_header_layout_match_winmm_expectations() {
            let format = WaveFormatEx::pcm_24k_mono();
            let w_format_tag = format.w_format_tag;
            let n_channels = format.n_channels;
            let n_samples_per_sec = format.n_samples_per_sec;
            let n_avg_bytes_per_sec = format.n_avg_bytes_per_sec;
            let n_block_align = format.n_block_align;
            let w_bits_per_sample = format.w_bits_per_sample;
            let cb_size = format.cb_size;
            assert_eq!(w_format_tag, 1);
            assert_eq!(n_channels, 1);
            assert_eq!(n_samples_per_sec, 24_000);
            assert_eq!(n_avg_bytes_per_sec, 48_000);
            assert_eq!(n_block_align, 2);
            assert_eq!(w_bits_per_sample, 16);
            assert_eq!(cb_size, 0);
            assert_eq!(size_of::<WaveFormatEx>(), 18);
            assert_eq!(size_of::<MmTime>(), 12);

            let expected_header = if cfg!(target_pointer_width = "64") {
                48
            } else {
                32
            };
            assert_eq!(size_of::<WaveHdr>(), expected_header);
            assert_eq!(
                SPEAKER_CHUNK_BYTES,
                (SPEAKER_SAMPLE_RATE_HZ as usize / 1000)
                    * SPEAKER_CHUNK_MS as usize
                    * SPEAKER_CHANNELS as usize
                    * (SPEAKER_BITS_PER_SAMPLE as usize / 8)
            );
            assert_eq!(SPEAKER_CHUNK_BYTES, 9_600);
        }
    }
}

#[cfg(windows)]
pub use platform::PcmAudioPlayer;

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::io::Write;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, RecvTimeoutError, Sender};
    use std::thread::JoinHandle;

    const IDLE_CLOSE_TIMEOUT: Duration = Duration::from_millis(350);

    pub(crate) fn select_linux_speaker_backend<F>(
        has_bin: F,
    ) -> Option<(&'static str, &'static [&'static str])>
    where
        F: Fn(&str) -> bool,
    {
        if has_bin("pw-play") {
            return Some((
                "pw-play",
                &["--format", "s16", "--rate", "24000", "--channels", "1", "-"],
            ));
        }
        if has_bin("paplay") {
            return Some((
                "paplay",
                &[
                    "--raw",
                    "--format=s16le",
                    "--rate=24000",
                    "--channels=1",
                    "--latency-msec=40",
                ],
            ));
        }
        if has_bin("aplay") {
            return Some((
                "aplay",
                &["-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1", "-"],
            ));
        }
        None
    }

    fn bin_in_path(name: &str) -> bool {
        let Some(path) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&path).any(|dir| dir.join(name).is_file())
    }

    enum PlayerCmd {
        Pcm(Vec<u8>),
        Flush,
        Stop,
    }

    fn close_child(
        child_opt: &mut Option<Child>,
        kill_now: bool,
        is_playing: &AtomicBool,
        last_ended_at: &Mutex<Option<Instant>>,
    ) {
        if let Some(mut child) = child_opt.take() {
            drop(child.stdin.take());
            if kill_now {
                let _ = child.kill();
            }
            let _ = child.wait();
            is_playing.store(false, Ordering::SeqCst);
            if let Ok(mut guard) = last_ended_at.lock() {
                *guard = Some(Instant::now());
            }
        }
    }

    /// Native Linux 24 kHz mono s16le speaker player via PipeWire (`pw-play`),
    /// PulseAudio (`paplay`), or ALSA (`aplay`). Fails soft to a quiet sink on
    /// headless hosts without audio utilities.
    pub struct PcmAudioPlayer {
        is_playing: Arc<AtomicBool>,
        last_ended_at: Arc<Mutex<Option<Instant>>>,
        tx: Option<Sender<PlayerCmd>>,
        join: Option<JoinHandle<()>>,
    }

    impl PcmAudioPlayer {
        pub fn start() -> Result<Self> {
            let is_playing = Arc::new(AtomicBool::new(false));
            let last_ended_at = Arc::new(Mutex::new(None));
            let Some((bin, args)) = select_linux_speaker_backend(bin_in_path) else {
                return Ok(Self {
                    is_playing,
                    last_ended_at,
                    tx: None,
                    join: None,
                });
            };

            let (tx, rx) = mpsc::channel::<PlayerCmd>();
            let playing = Arc::clone(&is_playing);
            let ended = Arc::clone(&last_ended_at);
            let join = std::thread::Builder::new()
                .name("freefall-linux-speaker".to_string())
                .spawn(move || {
                    let mut child: Option<Child> = None;
                    loop {
                        let msg = if child.is_some() {
                            match rx.recv_timeout(IDLE_CLOSE_TIMEOUT) {
                                Ok(cmd) => cmd,
                                Err(RecvTimeoutError::Timeout) => {
                                    close_child(&mut child, false, &playing, &ended);
                                    continue;
                                }
                                Err(RecvTimeoutError::Disconnected) => PlayerCmd::Stop,
                            }
                        } else {
                            match rx.recv() {
                                Ok(cmd) => cmd,
                                Err(_) => PlayerCmd::Stop,
                            }
                        };

                        match msg {
                            PlayerCmd::Pcm(pcm) => {
                                if pcm.is_empty() {
                                    continue;
                                }
                                if child.is_none() {
                                    if let Ok(spawned) = Command::new(bin)
                                        .args(args)
                                        .stdin(Stdio::piped())
                                        .stdout(Stdio::null())
                                        .stderr(Stdio::null())
                                        .spawn()
                                    {
                                        child = Some(spawned);
                                        playing.store(true, Ordering::SeqCst);
                                    }
                                }
                                if let Some(c) = child.as_mut() {
                                    if let Some(stdin) = c.stdin.as_mut() {
                                        if stdin.write_all(&pcm).is_err() {
                                            close_child(&mut child, true, &playing, &ended);
                                        }
                                    }
                                }
                            }
                            PlayerCmd::Flush => {
                                close_child(&mut child, true, &playing, &ended);
                            }
                            PlayerCmd::Stop => {
                                close_child(&mut child, true, &playing, &ended);
                                return;
                            }
                        }
                    }
                })?;

            Ok(Self {
                is_playing,
                last_ended_at,
                tx: Some(tx),
                join: Some(join),
            })
        }

        pub fn enqueue(&self, pcm: Vec<u8>) {
            if let Some(tx) = self.tx.as_ref() {
                let _ = tx.send(PlayerCmd::Pcm(pcm));
            }
        }

        pub fn flush(&self) {
            if let Some(tx) = self.tx.as_ref() {
                let _ = tx.send(PlayerCmd::Flush);
            }
        }

        pub fn is_playing_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.is_playing)
        }

        pub fn last_ended_at(&self) -> Arc<Mutex<Option<Instant>>> {
            Arc::clone(&self.last_ended_at)
        }

        pub fn stop(&mut self) {
            if let Some(tx) = self.tx.take() {
                let _ = tx.send(PlayerCmd::Stop);
            }
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
            self.is_playing.store(false, Ordering::SeqCst);
        }
    }

    impl Drop for PcmAudioPlayer {
        fn drop(&mut self) {
            self.stop();
        }
    }

    #[cfg(test)]
    mod linux_tests {
        use super::*;

        #[test]
        fn selects_pipewire_then_pulse_then_alsa_player() {
            assert_eq!(
                select_linux_speaker_backend(|b| b == "pw-play" || b == "paplay").map(|(b, _)| b),
                Some("pw-play")
            );
            assert_eq!(
                select_linux_speaker_backend(|b| b == "paplay" || b == "aplay").map(|(b, _)| b),
                Some("paplay")
            );
            assert_eq!(
                select_linux_speaker_backend(|b| b == "aplay").map(|(b, _)| b),
                Some("aplay")
            );
            assert!(select_linux_speaker_backend(|_| false).is_none());
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Non-Windows/non-Linux stub.
    pub struct PcmAudioPlayer {
        is_playing: Arc<AtomicBool>,
        last_ended_at: Arc<Mutex<Option<Instant>>>,
    }

    impl PcmAudioPlayer {
        pub fn start() -> Result<Self> {
            Ok(Self {
                is_playing: Arc::new(AtomicBool::new(false)),
                last_ended_at: Arc::new(Mutex::new(None)),
            })
        }

        pub fn enqueue(&self, _pcm: Vec<u8>) {}

        pub fn flush(&self) {}

        pub fn is_playing_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.is_playing)
        }

        pub fn last_ended_at(&self) -> Arc<Mutex<Option<Instant>>> {
            Arc::clone(&self.last_ended_at)
        }

        pub fn stop(&mut self) {
            self.is_playing.store(false, Ordering::SeqCst);
        }
    }

    impl Drop for PcmAudioPlayer {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(not(windows))]
pub use platform::PcmAudioPlayer;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_suppress_mic_for_echo_covers_playing_tail_and_expiry() {
        let ended = Instant::now();
        let at = |offset_ms| ended + Duration::from_millis(offset_ms);

        assert!(should_suppress_mic_for_echo(
            true,
            None,
            at(0),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(should_suppress_mic_for_echo(
            true,
            Some(ended),
            at(10_000),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(!should_suppress_mic_for_echo(
            false,
            None,
            at(0),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(should_suppress_mic_for_echo(
            false,
            Some(ended),
            at(0),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(should_suppress_mic_for_echo(
            false,
            Some(ended),
            at(249),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(!should_suppress_mic_for_echo(
            false,
            Some(ended),
            at(250),
            ANTI_ECHO_TAIL_MS
        ));
        assert!(!should_suppress_mic_for_echo(
            false,
            Some(ended),
            at(1_000),
            ANTI_ECHO_TAIL_MS
        ));
    }

    #[test]
    fn chunk_pcm16_samples_aligns_odd_bytes_and_splits_oversized_payloads() {
        assert!(chunk_pcm16_samples(&[], 9_600).is_empty());
        assert!(chunk_pcm16_samples(&[0x7F], 9_600).is_empty());
        assert_eq!(
            chunk_pcm16_samples(&[0x01, 0x02, 0x03], 9_600),
            vec![vec![0x01, 0x02]]
        );

        let data: Vec<u8> = (0..(9_600 * 2 + 5)).map(|i| (i % 251) as u8).collect();
        let chunks = chunk_pcm16_samples(&data, 9_600);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 9_600);
        assert_eq!(chunks[1].len(), 9_600);
        assert_eq!(chunks[2].len(), 4);
        assert_eq!(chunks.concat(), data[..19_204].to_vec());

        // A non-even limit is rounded down to a whole PCM16 sample boundary.
        assert_eq!(
            chunk_pcm16_samples(&[0u8; 8], 5),
            vec![vec![0u8; 4], vec![0u8; 4]]
        );
        assert!(chunk_pcm16_samples(&[0u8; 4], 1).is_empty());
    }

    #[test]
    fn edge_fade_ramps_one_edge_linearly_and_leaves_the_rest_untouched() {
        let faded = |samples: &[i16], edge| -> Vec<i16> {
            let mut pcm: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            apply_pcm16_edge_fade(&mut pcm, edge, 4);
            pcm.chunks_exact(2)
                .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
                .collect()
        };

        assert_eq!(
            faded(&[1_000; 6], PcmEdge::FadeIn),
            [0, 250, 500, 750, 1_000, 1_000]
        );
        assert_eq!(
            faded(&[1_000; 6], PcmEdge::FadeOut),
            [1_000, 1_000, 750, 500, 250, 0]
        );
        // Full-scale negative samples keep their sign, and a chunk shorter
        // than the ramp still ends in silence.
        assert_eq!(faded(&[i16::MIN; 2], PcmEdge::FadeOut), [-16_384, 0]);
        assert!(faded(&[], PcmEdge::FadeIn).is_empty());
    }
}
