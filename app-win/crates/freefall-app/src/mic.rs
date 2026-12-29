//! Lightweight native Windows 16 kHz mono PCM16 microphone capture.
//!
//! The Windows backend dynamically resolves winmm.dll functions through
//! LoadLibraryW/GetProcAddress so no additional crate features or native
//! libraries are required. Non-Windows builds expose a compiling stub.

use anyhow::Result;

pub const MIC_SAMPLE_RATE_HZ: u32 = 16_000;
pub const MIC_CHANNELS: u16 = 1;
pub const MIC_BITS_PER_SAMPLE: u16 = 16;
pub const MIC_CHUNK_MS: u32 = 20;
pub const MIC_CHUNK_BYTES: usize = 640;
pub const MIC_BUFFER_COUNT: usize = 8;
pub const MIC_CHANNEL_CAPACITY: usize = 64;

/// Normalized RMS level (0.0..=1.0) of a little-endian PCM16 byte slice.
///
/// Odd trailing bytes are ignored safely. Silence returns 0.0, a full-scale
/// square wave returns 1.0, and a full-scale sine returns approximately 0.707.
pub fn pcm16_rms_level(pcm: &[u8]) -> f32 {
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return 0.0;
    }
    let mut sum_squares: i64 = 0;
    for sample in pcm.chunks_exact(2) {
        let value = i16::from_le_bytes([sample[0], sample[1]]) as i64;
        sum_squares += value * value;
    }
    let rms = ((sum_squares as f64) / (sample_count as f64)).sqrt() / 32768.0;
    rms.clamp(0.0, 1.0) as f32
}

/// Output event emitted by [`LiveVadGate`] as 20 ms microphone chunks arrive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadAction {
    Idle,
    /// Speech onset confirmed; contains pre-roll + onset PCM chunks to send after `VoicePttStart`.
    SpeechStarted(Vec<Vec<u8>>),
    /// Continuing speech chunk to forward while recording.
    SpeechChunk(Vec<u8>),
    /// End-of-speech silence (or max duration) reached; flush and send `VoicePttStop`.
    SpeechEnded,
}

/// Pure energy-based Voice Activity Detection gate for `Mic · Live` mode.
///
/// Buffers a short pre-roll (300 ms) so the first syllable is never clipped,
/// triggers on 60 ms of voice energy, and emits [`VadAction::SpeechEnded`]
/// after 700 ms of trailing silence (or a 20 s safety cap).
#[derive(Debug, Clone)]
pub struct LiveVadGate {
    onset_rms: f32,
    silence_rms: f32,
    onset_chunks: usize,
    silence_chunks: usize,
    pre_roll_chunks: usize,
    max_speech_chunks: usize,
    speaking: bool,
    onset_run: usize,
    silence_run: usize,
    speech_chunks: usize,
    pre_roll: std::collections::VecDeque<Vec<u8>>,
}

impl Default for LiveVadGate {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveVadGate {
    pub fn new() -> Self {
        Self {
            onset_rms: 0.018,
            silence_rms: 0.011,
            onset_chunks: 3,       // 60 ms
            silence_chunks: 35,    // 700 ms
            pre_roll_chunks: 15,   // 300 ms
            max_speech_chunks: 1000, // 20 s
            speaking: false,
            onset_run: 0,
            silence_run: 0,
            speech_chunks: 0,
            pre_roll: std::collections::VecDeque::with_capacity(16),
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    pub fn reset(&mut self) {
        self.speaking = false;
        self.onset_run = 0;
        self.silence_run = 0;
        self.speech_chunks = 0;
        self.pre_roll.clear();
    }

    pub fn push_chunk(&mut self, chunk: Vec<u8>) -> VadAction {
        let rms = pcm16_rms_level(&chunk);
        if !self.speaking {
            if self.pre_roll.len() >= self.pre_roll_chunks {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(chunk);
            if rms >= self.onset_rms {
                self.onset_run += 1;
                if self.onset_run >= self.onset_chunks {
                    self.speaking = true;
                    self.onset_run = 0;
                    self.silence_run = 0;
                    let flushed: Vec<Vec<u8>> = self.pre_roll.drain(..).collect();
                    self.speech_chunks = flushed.len();
                    return VadAction::SpeechStarted(flushed);
                }
            } else {
                self.onset_run = 0;
            }
            return VadAction::Idle;
        }

        self.speech_chunks += 1;
        if rms < self.silence_rms {
            self.silence_run += 1;
        } else {
            self.silence_run = 0;
        }
        if self.silence_run >= self.silence_chunks || self.speech_chunks >= self.max_speech_chunks {
            self.reset();
            return VadAction::SpeechEnded;
        }
        VadAction::SpeechChunk(chunk)
    }
}

#[cfg(any(windows, test))]
fn drain_done_in_order(
    order: &mut std::collections::VecDeque<usize>,
    mut is_done: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    let mut ready = Vec::new();
    for _ in 0..order.len() {
        let Some(&index) = order.front() else {
            break;
        };
        if !is_done(index) {
            break;
        }
        order.pop_front();
        order.push_back(index);
        ready.push(index);
    }
    ready
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::mem::{size_of, transmute_copy};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
    use std::sync::{Arc, OnceLock};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use anyhow::anyhow;
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const CALLBACK_NULL: u32 = 0;
    const WHDR_DONE: u32 = 0x0000_0001;
    const MMSYSERR_NOERROR: u32 = 0;

    type WaveInOpenFn = unsafe extern "system" fn(
        *mut *mut c_void,
        u32,
        *const WaveFormatEx,
        usize,
        usize,
        u32,
    ) -> u32;
    type WaveInHeaderFn = unsafe extern "system" fn(*mut c_void, *mut WaveHdr, u32) -> u32;
    type WaveInSimpleFn = unsafe extern "system" fn(*mut c_void) -> u32;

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
        fn pcm_16k_mono() -> Self {
            Self {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: MIC_CHANNELS,
                n_samples_per_sec: MIC_SAMPLE_RATE_HZ,
                n_avg_bytes_per_sec: MIC_SAMPLE_RATE_HZ
                    * MIC_CHANNELS as u32
                    * (MIC_BITS_PER_SAMPLE as u32 / 8),
                n_block_align: MIC_CHANNELS * (MIC_BITS_PER_SAMPLE / 8),
                w_bits_per_sample: MIC_BITS_PER_SAMPLE,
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

    #[derive(Clone, Copy)]
    struct WinmmApi {
        wave_in_open: WaveInOpenFn,
        wave_in_prepare_header: WaveInHeaderFn,
        wave_in_add_buffer: WaveInHeaderFn,
        wave_in_start: WaveInSimpleFn,
        wave_in_stop: WaveInSimpleFn,
        wave_in_reset: WaveInSimpleFn,
        wave_in_unprepare_header: WaveInHeaderFn,
        wave_in_close: WaveInSimpleFn,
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
                    wave_in_open: resolve(module, b"waveInOpen\0", "waveInOpen")?,
                    wave_in_prepare_header: resolve(
                        module,
                        b"waveInPrepareHeader\0",
                        "waveInPrepareHeader",
                    )?,
                    wave_in_add_buffer: resolve(module, b"waveInAddBuffer\0", "waveInAddBuffer")?,
                    wave_in_start: resolve(module, b"waveInStart\0", "waveInStart")?,
                    wave_in_stop: resolve(module, b"waveInStop\0", "waveInStop")?,
                    wave_in_reset: resolve(module, b"waveInReset\0", "waveInReset")?,
                    wave_in_unprepare_header: resolve(
                        module,
                        b"waveInUnprepareHeader\0",
                        "waveInUnprepareHeader",
                    )?,
                    wave_in_close: resolve(module, b"waveInClose\0", "waveInClose")?,
                })
            });
            cached
                .as_ref()
                .map(|api| *api)
                .map_err(|message| anyhow!("{message}"))
        }
    }

    fn wave_in_error_label(code: u32) -> &'static str {
        match code {
            2 => "bad device id (no microphone detected)",
            4 => "device already allocated",
            6 => "no audio input device available (no microphone attached)",
            7 => "out of memory",
            11 => "invalid parameter",
            32 => "unsupported wave format",
            33 => "buffers still playing",
            34 => "buffer not prepared",
            _ => "waveIn error",
        }
    }

    struct CaptureResources {
        api: WinmmApi,
        handle: *mut c_void,
        headers: Box<[WaveHdr]>,
        prepared_headers: usize,
        // Keeps the buffer memory referenced by headers alive until Drop.
        _buffers: Vec<Box<[u8; MIC_CHUNK_BYTES]>>,
    }

    // The capture thread has exclusive ownership; raw pointers reference the
    // buffers owned by the same struct and are only handed to winmm on it.
    unsafe impl Send for CaptureResources {}

    impl CaptureResources {
        fn open(api: WinmmApi) -> Result<Self> {
            let format = WaveFormatEx::pcm_16k_mono();
            let mut handle: *mut c_void = std::ptr::null_mut();
            let result = unsafe {
                (api.wave_in_open)(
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
                    "failed to open microphone (waveInOpen error {result}: {})",
                    wave_in_error_label(result)
                ));
            }

            let buffers: Vec<Box<[u8; MIC_CHUNK_BYTES]>> = (0..MIC_BUFFER_COUNT)
                .map(|_| Box::new([0u8; MIC_CHUNK_BYTES]))
                .collect();
            let headers: Vec<WaveHdr> = buffers
                .iter()
                .map(|buffer| WaveHdr {
                    lp_data: buffer.as_ptr() as *mut u8,
                    dw_buffer_length: MIC_CHUNK_BYTES as u32,
                    dw_bytes_recorded: 0,
                    dw_user: 0,
                    dw_flags: 0,
                    dw_loops: 0,
                    lp_next: std::ptr::null_mut(),
                    reserved: 0,
                })
                .collect();
            let mut resources = Self {
                api,
                handle,
                headers: headers.into_boxed_slice(),
                prepared_headers: 0,
                _buffers: buffers,
            };
            let header_size = size_of::<WaveHdr>() as u32;
            for header in resources.headers.iter_mut() {
                let result = unsafe { (api.wave_in_prepare_header)(handle, header, header_size) };
                if result != MMSYSERR_NOERROR {
                    return Err(anyhow!(
                        "failed to prepare microphone buffer (waveInPrepareHeader error {result}: {})",
                        wave_in_error_label(result)
                    ));
                }
                resources.prepared_headers += 1;
            }
            for header in resources.headers.iter_mut() {
                let result = unsafe { (api.wave_in_add_buffer)(handle, header, header_size) };
                if result != MMSYSERR_NOERROR {
                    return Err(anyhow!(
                        "failed to queue microphone buffer (waveInAddBuffer error {result}: {})",
                        wave_in_error_label(result)
                    ));
                }
            }
            let result = unsafe { (api.wave_in_start)(handle) };
            if result != MMSYSERR_NOERROR {
                return Err(anyhow!(
                    "failed to start microphone capture (waveInStart error {result}: {})",
                    wave_in_error_label(result)
                ));
            }
            Ok(resources)
        }
    }

    impl Drop for CaptureResources {
        fn drop(&mut self) {
            if self.handle.is_null() {
                return;
            }
            let header_size = size_of::<WaveHdr>() as u32;
            unsafe {
                let _ = (self.api.wave_in_stop)(self.handle);
                let _ = (self.api.wave_in_reset)(self.handle);
                for header in self.headers[..self.prepared_headers].iter_mut() {
                    let _ = (self.api.wave_in_unprepare_header)(self.handle, header, header_size);
                }
                let _ = (self.api.wave_in_close)(self.handle);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn wave_format_and_header_layout_match_winmm_expectations() {
            let format = WaveFormatEx::pcm_16k_mono();
            let w_format_tag = format.w_format_tag;
            let n_channels = format.n_channels;
            let n_samples_per_sec = format.n_samples_per_sec;
            let n_avg_bytes_per_sec = format.n_avg_bytes_per_sec;
            let n_block_align = format.n_block_align;
            let w_bits_per_sample = format.w_bits_per_sample;
            let cb_size = format.cb_size;
            assert_eq!(w_format_tag, 1);
            assert_eq!(n_channels, 1);
            assert_eq!(n_samples_per_sec, 16_000);
            assert_eq!(n_avg_bytes_per_sec, 32_000);
            assert_eq!(n_block_align, 2);
            assert_eq!(w_bits_per_sample, 16);
            assert_eq!(cb_size, 0);
            assert_eq!(size_of::<WaveFormatEx>(), 18);

            let expected_header = if cfg!(target_pointer_width = "64") {
                48
            } else {
                32
            };
            assert_eq!(size_of::<WaveHdr>(), expected_header);
            assert_eq!(
                MIC_CHUNK_BYTES,
                (MIC_SAMPLE_RATE_HZ as usize / 1000) * MIC_CHUNK_MS as usize * 2
            );
        }
    }

    fn capture_loop(
        mut resources: CaptureResources,
        tx: SyncSender<Vec<u8>>,
        running: Arc<AtomicBool>,
        dropped_chunks: Arc<AtomicU64>,
    ) {
        let header_size = size_of::<WaveHdr>() as u32;
        let mut buffer_order: VecDeque<usize> = (0..resources.headers.len()).collect();
        while running.load(Ordering::Relaxed) {
            // Drain strictly from the front so wraparound stalls never reorder PCM chunks.
            let ready = drain_done_in_order(&mut buffer_order, |index| {
                let header_ptr: *mut WaveHdr = &mut resources.headers[index];
                let flags = unsafe { std::ptr::read_volatile(&(*header_ptr).dw_flags) };
                flags & WHDR_DONE != 0
            });
            if ready.is_empty() {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            for index in ready {
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                let header_ptr: *mut WaveHdr = &mut resources.headers[index];
                let recorded =
                    unsafe { std::ptr::read_volatile(&(*header_ptr).dw_bytes_recorded) } as usize;
                let length = recorded.min(MIC_CHUNK_BYTES);
                let data_ptr = unsafe { (*header_ptr).lp_data };
                let chunk = if length > 0 && !data_ptr.is_null() {
                    Some(unsafe { std::slice::from_raw_parts(data_ptr, length) }.to_vec())
                } else {
                    None
                };

                let requeued = unsafe {
                    (*header_ptr).dw_bytes_recorded = 0;
                    (*header_ptr).dw_flags &= !WHDR_DONE;
                    (resources.api.wave_in_add_buffer)(resources.handle, header_ptr, header_size)
                };
                if requeued != MMSYSERR_NOERROR {
                    running.store(false, Ordering::Relaxed);
                }

                if let Some(chunk) = chunk {
                    match tx.try_send(chunk) {
                        Ok(()) => {}
                        Err(TrySendError::Full(_)) => {
                            dropped_chunks.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(TrySendError::Disconnected(_)) => {
                            running.store(false, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        running.store(false, Ordering::Relaxed);
    }

    /// Handle to a running 16 kHz mono PCM16 microphone capture thread.
    pub struct PcmMicCapture {
        running: Arc<AtomicBool>,
        dropped_chunks: Arc<AtomicU64>,
        join: Option<JoinHandle<()>>,
    }

    impl PcmMicCapture {
        /// Loads winmm.dll in the background so the first real device open is
        /// not serialized behind driver resolution during cold start.
        pub fn prewarm() {
            let _ = std::thread::Builder::new()
                .name("freefall-mic-prewarm".to_string())
                .spawn(|| {
                    let _ = WinmmApi::load();
                });
        }

        /// Open the default capture device and start emitting 20 ms PCM chunks.
        pub fn start() -> Result<(Self, Receiver<Vec<u8>>)> {
            let api = WinmmApi::load()?;
            let resources = CaptureResources::open(api)?;
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(MIC_CHANNEL_CAPACITY);
            let running = Arc::new(AtomicBool::new(true));
            let dropped_chunks = Arc::new(AtomicU64::new(0));
            let thread_running = Arc::clone(&running);
            let thread_dropped = Arc::clone(&dropped_chunks);
            let join = std::thread::Builder::new()
                .name("freefall-mic-capture".to_string())
                .spawn(move || capture_loop(resources, tx, thread_running, thread_dropped))
                .map_err(|err| anyhow!("failed to spawn microphone capture thread: {err}"))?;
            Ok((
                Self {
                    running,
                    dropped_chunks,
                    join: Some(join),
                },
                rx,
            ))
        }

        pub fn is_running(&self) -> bool {
            self.running.load(Ordering::Relaxed) && self.join.is_some()
        }

        pub fn dropped_chunks(&self) -> u64 {
            self.dropped_chunks.load(Ordering::Relaxed)
        }

        pub fn stop(&mut self) {
            self.running.store(false, Ordering::Relaxed);
            if let Some(join) = self.join.take() {
                let _ = join.join();
                let dropped = self.dropped_chunks();
                if dropped > 0 {
                    tracing::warn!(
                        dropped_chunks = dropped,
                        "microphone capture dropped PCM chunks while channel was full"
                    );
                }
            }
        }
    }

    impl Drop for PcmMicCapture {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(windows)]
pub use platform::PcmMicCapture;

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::io::Read;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{self, Receiver, TrySendError};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;

    const CHANNEL_CAP: usize = 64;

    pub(crate) fn select_linux_mic_backend<F>(has_bin: F) -> Option<(&'static str, &'static [&'static str])>
    where
        F: Fn(&str) -> bool,
    {
        if has_bin("pw-record") {
            return Some((
                "pw-record",
                &["--format", "s16", "--rate", "16000", "--channels", "1", "-"],
            ));
        }
        if has_bin("parec") {
            return Some((
                "parec",
                &[
                    "--format=s16le",
                    "--rate=16000",
                    "--channels=1",
                    "--raw",
                    "--latency-msec=20",
                ],
            ));
        }
        if has_bin("arecord") {
            return Some((
                "arecord",
                &["-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1", "-"],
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

    /// Native Linux microphone capture streaming 16 kHz mono s16le via PipeWire
    /// (`pw-record`), PulseAudio (`parec`), or ALSA (`arecord`) with zero C deps.
    pub struct PcmMicCapture {
        running: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        child: Arc<Mutex<Option<Child>>>,
        join: Option<JoinHandle<()>>,
    }

    impl PcmMicCapture {
        pub fn prewarm() {}

        pub fn start() -> Result<(Self, Receiver<Vec<u8>>)> {
            let Some((bin, args)) = select_linux_mic_backend(bin_in_path) else {
                anyhow::bail!(
                    "Linux microphone capture requires pw-record (PipeWire), parec (PulseAudio), or arecord (ALSA)"
                );
            };
            let mut child = Command::new(bin)
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| anyhow::anyhow!("failed to spawn {bin}: {e}"))?;
            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| anyhow::anyhow!("{bin} stdout pipe unavailable"))?;

            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(CHANNEL_CAP);
            let running = Arc::new(AtomicBool::new(true));
            let dropped = Arc::new(AtomicU64::new(0));
            let child_slot = Arc::new(Mutex::new(Some(child)));

            let run_flag = Arc::clone(&running);
            let drop_cnt = Arc::clone(&dropped);
            let join = std::thread::Builder::new()
                .name("freefall-linux-mic".to_string())
                .spawn(move || {
                    let mut buf = vec![0u8; MIC_CHUNK_BYTES];
                    while run_flag.load(Ordering::Acquire) {
                        let mut filled = 0usize;
                        while filled < MIC_CHUNK_BYTES {
                            match stdout.read(&mut buf[filled..]) {
                                Ok(0) => {
                                    run_flag.store(false, Ordering::Release);
                                    return;
                                }
                                Ok(n) => filled += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(_) => {
                                    run_flag.store(false, Ordering::Release);
                                    return;
                                }
                            }
                        }
                        match tx.try_send(buf.clone()) {
                            Ok(()) => {}
                            Err(TrySendError::Full(_)) => {
                                drop_cnt.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(TrySendError::Disconnected(_)) => {
                                run_flag.store(false, Ordering::Release);
                                return;
                            }
                        }
                    }
                })?;

            Ok((
                Self {
                    running,
                    dropped,
                    child: child_slot,
                    join: Some(join),
                },
                rx,
            ))
        }

        pub fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }

        pub fn dropped_chunks(&self) -> u64 {
            self.dropped.load(Ordering::Relaxed)
        }

        pub fn stop(&mut self) {
            self.running.store(false, Ordering::Release);
            if let Ok(mut guard) = self.child.lock() {
                if let Some(mut c) = guard.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    impl Drop for PcmMicCapture {
        fn drop(&mut self) {
            self.stop();
        }
    }

    #[cfg(test)]
    mod linux_tests {
        use super::*;

        #[test]
        fn selects_pipewire_then_pulse_then_alsa() {
            assert_eq!(
                select_linux_mic_backend(|b| b == "pw-record" || b == "parec").map(|(b, _)| b),
                Some("pw-record")
            );
            assert_eq!(
                select_linux_mic_backend(|b| b == "parec" || b == "arecord").map(|(b, _)| b),
                Some("parec")
            );
            assert_eq!(
                select_linux_mic_backend(|b| b == "arecord").map(|(b, _)| b),
                Some("arecord")
            );
            assert!(select_linux_mic_backend(|_| false).is_none());
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::*;
    use std::sync::mpsc::Receiver;

    /// Non-Windows/non-Linux stub.
    pub struct PcmMicCapture;

    impl PcmMicCapture {
        pub fn prewarm() {}

        pub fn start() -> Result<(Self, Receiver<Vec<u8>>)> {
            Err(anyhow::anyhow!(
                "microphone capture is not implemented on this platform"
            ))
        }

        pub fn is_running(&self) -> bool {
            false
        }

        pub fn dropped_chunks(&self) -> u64 {
            0
        }

        pub fn stop(&mut self) {}
    }
}

#[cfg(not(windows))]
pub use platform::PcmMicCapture;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_rms_level_handles_silence_full_scale_sine_and_odd_bytes() {
        assert_eq!(pcm16_rms_level(&[]), 0.0);
        assert_eq!(pcm16_rms_level(&[0u8; 640]), 0.0);
        assert_eq!(pcm16_rms_level(&[0x7F]), 0.0);

        let mut square = Vec::with_capacity(MIC_CHUNK_BYTES);
        for _ in 0..(MIC_CHUNK_BYTES / 2) {
            square.extend_from_slice(&i16::MIN.to_le_bytes());
        }
        let level = pcm16_rms_level(&square);
        assert!((level - 1.0).abs() < 1e-6, "level={level}");

        // Odd trailing byte is ignored safely.
        let mut odd = square.clone();
        odd.push(0xFF);
        assert!((pcm16_rms_level(&odd) - 1.0).abs() < 1e-6);

        // Full-scale 1 kHz sine has RMS 1/sqrt(2).
        let mut sine = Vec::with_capacity(MIC_CHUNK_BYTES);
        for n in 0..(MIC_CHUNK_BYTES / 2) {
            let sample = (32767.0
                * (2.0 * std::f64::consts::PI * 1000.0 * (n as f64) / 16000.0).sin())
            .round() as i16;
            sine.extend_from_slice(&sample.to_le_bytes());
        }
        let sine_level = pcm16_rms_level(&sine);
        assert!(
            (sine_level - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01,
            "sine level={sine_level}"
        );

        let half = 16384_i16.to_le_bytes();
        assert!((pcm16_rms_level(&half) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn live_vad_gate_triggers_speech_with_preroll_and_ends_on_silence() {
        let mut vad = LiveVadGate::new();
        let silent = || vec![0u8; MIC_CHUNK_BYTES];
        let loud = || {
            let mut buf = Vec::with_capacity(MIC_CHUNK_BYTES);
            for _ in 0..(MIC_CHUNK_BYTES / 2) {
                buf.extend_from_slice(&4000_i16.to_le_bytes());
            }
            buf
        };

        for _ in 0..5 {
            assert_eq!(vad.push_chunk(silent()), VadAction::Idle);
        }
        assert_eq!(vad.push_chunk(loud()), VadAction::Idle);
        assert_eq!(vad.push_chunk(loud()), VadAction::Idle);
        match vad.push_chunk(loud()) {
            VadAction::SpeechStarted(chunks) => {
                assert!(chunks.len() >= 3, "must include pre-roll and onset chunks");
            }
            other => panic!("expected SpeechStarted, got {other:?}"),
        }
        assert!(vad.is_speaking());
        assert!(matches!(vad.push_chunk(loud()), VadAction::SpeechChunk(_)));

        let mut ended = false;
        for _ in 0..40 {
            if matches!(vad.push_chunk(silent()), VadAction::SpeechEnded) {
                ended = true;
                break;
            }
        }
        assert!(ended, "trailing silence must emit SpeechEnded");
        assert!(!vad.is_speaking());
    }

    #[test]
    fn drain_done_in_order_enforces_strict_fifo_ordering() {
        use std::collections::VecDeque;

        // Wraparound stall: {6, 7, 0} are done in FIFO order ahead of {1..5}.
        let mut order = VecDeque::from([6, 7, 0, 1, 2, 3, 4, 5]);
        let drained = drain_done_in_order(&mut order, |idx| matches!(idx, 6 | 7 | 0));
        assert_eq!(drained, vec![6, 7, 0]);
        assert_eq!(order, VecDeque::from([1, 2, 3, 4, 5, 6, 7, 0]));

        // Front not done while later indices are done: never skip ahead.
        let mut stalled = VecDeque::from([0, 1, 2, 3]);
        let drained = drain_done_in_order(&mut stalled, |idx| idx != 0);
        assert!(drained.is_empty(), "expected empty drain, got {drained:?}");
        assert_eq!(stalled, VecDeque::from([0, 1, 2, 3]));

        // All 8 buffers done wraps cleanly in exact FIFO order without looping.
        let mut full = VecDeque::from([0, 1, 2, 3, 4, 5, 6, 7]);
        let drained = drain_done_in_order(&mut full, |_| true);
        assert_eq!(drained, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(full, VecDeque::from([0, 1, 2, 3, 4, 5, 6, 7]));
    }
}
