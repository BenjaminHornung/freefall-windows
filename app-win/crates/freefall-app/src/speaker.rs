//! Zero-dependency native 24 kHz mono PCM16 speaker output for Windows.
//!
//! Mirrors the dynamic winmm.dll resolution in `mic.rs` (`LoadLibraryW` /
//! `GetProcAddress`), so no extra crate features or native libraries are
//! required. Non-Windows builds expose a compiling no-op stub.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

pub const SPEAKER_SAMPLE_RATE_HZ: u32 = 24_000;
pub const SPEAKER_CHANNELS: u16 = 1;
pub const SPEAKER_BITS_PER_SAMPLE: u16 = 16;
pub const ANTI_ECHO_TAIL_MS: u64 = 250;

/// 200 ms of 24 kHz mono PCM16: bounded playback buffer size.
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_CHUNK_MS: u32 = 200;
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_CHUNK_BYTES: usize = (SPEAKER_SAMPLE_RATE_HZ as usize / 1000)
    * SPEAKER_CHUNK_MS as usize
    * SPEAKER_CHANNELS as usize
    * (SPEAKER_BITS_PER_SAMPLE as usize / 8);
#[cfg_attr(not(windows), allow(dead_code))]
const SPEAKER_CHANNEL_CAPACITY: usize = 64;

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

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{size_of, transmute_copy};
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
    use std::sync::OnceLock;
    use std::thread::JoinHandle;

    use anyhow::anyhow;
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const CALLBACK_NULL: u32 = 0;
    const WHDR_DONE: u32 = 0x0000_0001;
    const MMSYSERR_NOERROR: u32 = 0;
    const WAVERR_UNPREPARED: u32 = 34;

    type WaveOutOpenFn = unsafe extern "system" fn(
        *mut *mut c_void,
        u32,
        *const WaveFormatEx,
        usize,
        usize,
        u32,
    ) -> u32;
    type WaveOutHeaderFn = unsafe extern "system" fn(*mut c_void, *mut WaveHdr, u32) -> u32;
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

    #[derive(Clone, Copy)]
    struct WinmmApi {
        wave_out_open: WaveOutOpenFn,
        wave_out_prepare_header: WaveOutHeaderFn,
        wave_out_write: WaveOutHeaderFn,
        wave_out_unprepare_header: WaveOutHeaderFn,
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

    struct PlaybackResources {
        api: WinmmApi,
        handle: *mut c_void,
    }

    // The playback thread has exclusive ownership; the device handle is only
    // touched on that thread after start() hands resources over.
    unsafe impl Send for PlaybackResources {}

    impl PlaybackResources {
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
            Ok(Self { api, handle })
        }

        fn play_chunk(&mut self, pcm: &[u8], running: &AtomicBool) -> Result<()> {
            let len = pcm.len() & !1;
            if len == 0 {
                return Ok(());
            }
            let mut buffer = pcm[..len].to_vec().into_boxed_slice();
            let mut header = Box::new(WaveHdr {
                lp_data: buffer.as_mut_ptr(),
                dw_buffer_length: len as u32,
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
            loop {
                let flags = unsafe { std::ptr::read_volatile(&header.dw_flags) };
                if flags & WHDR_DONE != 0 {
                    break;
                }
                if !running.load(Ordering::Relaxed) {
                    unsafe {
                        let _ = (self.api.wave_out_reset)(self.handle);
                    }
                    let deadline = Instant::now() + Duration::from_millis(500);
                    while Instant::now() < deadline {
                        let flags = unsafe { std::ptr::read_volatile(&header.dw_flags) };
                        if flags & WHDR_DONE != 0 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let unprepare = unsafe {
                (self.api.wave_out_unprepare_header)(self.handle, &mut *header, header_size)
            };
            if unprepare != MMSYSERR_NOERROR && unprepare != WAVERR_UNPREPARED {
                // winmm may still reference the header/buffer; leak them
                // rather than freeing memory the audio driver could read.
                std::mem::forget(header);
                std::mem::forget(buffer);
                return Err(anyhow!(
                    "failed to unprepare speaker buffer (waveOutUnprepareHeader error {unprepare}: {})",
                    wave_out_error_label(unprepare)
                ));
            }
            Ok(())
        }
    }

    impl Drop for PlaybackResources {
        fn drop(&mut self) {
            if self.handle.is_null() {
                return;
            }
            unsafe {
                let _ = (self.api.wave_out_reset)(self.handle);
                let _ = (self.api.wave_out_close)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }

    fn playback_loop(
        mut resources: PlaybackResources,
        rx: Receiver<Vec<u8>>,
        running: Arc<AtomicBool>,
        is_playing: Arc<AtomicBool>,
        last_ended_at: Arc<Mutex<Option<Instant>>>,
    ) {
        loop {
            if !running.load(Ordering::Relaxed) {
                break;
            }
            let first = match rx.recv() {
                Ok(chunk) => chunk,
                Err(_) => break,
            };
            is_playing.store(true, Ordering::SeqCst);
            let mut pending = Some(first);
            let mut played_any = false;
            while let Some(chunk) = pending.take() {
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                if chunk.len() >= 2 {
                    if let Err(err) = resources.play_chunk(&chunk, &running) {
                        tracing::warn!("freefall audio output failed: {err:#}");
                    }
                    played_any = true;
                }
                pending = match rx.try_recv() {
                    Ok(next) => Some(next),
                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => None,
                };
            }
            is_playing.store(false, Ordering::SeqCst);
            if played_any {
                *last_ended_at
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Instant::now());
            }
        }
        is_playing.store(false, Ordering::SeqCst);
    }

    /// Handle to a running 24 kHz mono PCM16 speaker playback thread.
    pub struct PcmAudioPlayer {
        tx: Option<SyncSender<Vec<u8>>>,
        running: Arc<AtomicBool>,
        is_playing: Arc<AtomicBool>,
        last_ended_at: Arc<Mutex<Option<Instant>>>,
        join: Option<JoinHandle<()>>,
    }

    impl PcmAudioPlayer {
        /// Open the default output device and start the playback thread.
        pub fn start() -> Result<Self> {
            let api = WinmmApi::load()?;
            let resources = PlaybackResources::open(api)?;
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(SPEAKER_CHANNEL_CAPACITY);
            let running = Arc::new(AtomicBool::new(true));
            let is_playing = Arc::new(AtomicBool::new(false));
            let last_ended_at = Arc::new(Mutex::new(None));
            let thread_running = Arc::clone(&running);
            let thread_is_playing = Arc::clone(&is_playing);
            let thread_last_ended = Arc::clone(&last_ended_at);
            let join = std::thread::Builder::new()
                .name("freefall-audio-out".to_string())
                .spawn(move || {
                    playback_loop(
                        resources,
                        rx,
                        thread_running,
                        thread_is_playing,
                        thread_last_ended,
                    )
                })
                .map_err(|err| anyhow!("failed to spawn speaker playback thread: {err}"))?;
            Ok(Self {
                tx: Some(tx),
                running,
                is_playing,
                last_ended_at,
                join: Some(join),
            })
        }

        /// Queue PCM16 bytes for playback. Oversized payloads are split into
        /// bounded 200 ms buffers; excess audio is dropped when the queue is full.
        pub fn enqueue(&self, pcm: Vec<u8>) {
            let Some(tx) = self.tx.as_ref() else {
                return;
            };
            for chunk in chunk_pcm16_samples(&pcm, SPEAKER_CHUNK_BYTES) {
                match tx.try_send(chunk) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => break,
                }
            }
        }

        pub fn is_playing_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.is_playing)
        }

        pub fn last_ended_at(&self) -> Arc<Mutex<Option<Instant>>> {
            Arc::clone(&self.last_ended_at)
        }

        pub fn stop(&mut self) {
            self.running.store(false, Ordering::Relaxed);
            self.tx.take();
            if let Some(join) = self.join.take() {
                let _ = join.join();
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
    mod tests {
        use super::*;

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

#[cfg(not(windows))]
mod platform {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Non-Windows stub: native speaker playback is Windows-only.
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
}
