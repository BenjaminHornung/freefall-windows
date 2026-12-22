use std::time::Duration;

use anyhow::Result;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{CaptureTick, CapturedFrame, Capturer, PixelFormat, RawFrame};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

use crate::displays::{cached_displays, virtual_desktop_bounds};
#[cfg(windows)]
use crate::window_find::{
    list_visible_windows_cached, match_target_window, VISIBLE_WINDOWS_TTL_MS,
};

pub fn encode_jpeg_append(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    quality: u8,
    out: &mut Vec<u8>,
) -> Result<()> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    anyhow::ensure!(
        pixels.len() >= expected && width > 0 && height > 0,
        "invalid pixel buffer for {}x{}: {} bytes",
        width,
        height,
        pixels.len()
    );
    out.reserve((width as usize * height as usize) / 4);
    let color = match format {
        PixelFormat::Rgba => ColorType::Rgba,
        PixelFormat::Bgra => ColorType::Bgra,
    };
    let mut enc = Encoder::new(out, quality.clamp(10, 100));
    enc.set_sampling_factor(SamplingFactor::F_2_2);
    enc.encode(&pixels[..expected], width as u16, height as u16, color)?;
    Ok(())
}

pub fn encode_jpeg_into(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    quality: u8,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    encode_jpeg_append(pixels, width, height, format, quality, out)
}

pub fn encode_jpeg_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    quality: u8,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((width as usize * height as usize) / 4);
    encode_jpeg_into(pixels, width, height, format, quality, &mut out)?;
    Ok(out)
}

pub fn encode_jpeg_rgba(rgba: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    encode_jpeg_pixels(rgba, width, height, PixelFormat::Rgba, quality)
}

pub fn compute_scaled_dims(width: u32, height: u32, max_edge: u32) -> Option<(u32, u32)> {
    let long_edge = width.max(height);
    if max_edge == 0 || width == 0 || height == 0 || long_edge <= max_edge {
        return None;
    }
    let scale = (max_edge as f64) / (long_edge as f64);
    let new_w = ((width as f64 * scale).round() as u32).max(1);
    let new_h = ((height as f64 * scale).round() as u32).max(1);
    Some((new_w, new_h))
}

pub fn downscale_4ch_max_edge(
    pixels: &[u8],
    width: u32,
    height: u32,
    max_edge: u32,
    out: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    let (new_w, new_h) = compute_scaled_dims(width, height, max_edge)?;
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if pixels.len() < expected {
        return None;
    }
    let nw = new_w as usize;
    let nh = new_h as usize;
    let w = width as usize;
    let h = height as usize;
    let dst_px = nw * nh;
    let dst_len = dst_px * 4;
    out.resize(dst_len, 0);

    let mut stack_map = [0u32; 4096];
    let mut heap_map: Vec<u32> = Vec::new();
    let x_map: &mut [u32] = if nw <= stack_map.len() {
        &mut stack_map[..nw]
    } else {
        heap_map.resize(nw, 0);
        &mut heap_map
    };
    for (dx, slot) in x_map.iter_mut().enumerate() {
        *slot = ((dx * w) / nw) as u32;
    }

    let src_px = w * h;
    let (s_head, s_u32, _s_tail) = unsafe { pixels[..expected].align_to::<u32>() };
    let (d_head, d_u32, _d_tail) = unsafe { out[..dst_len].align_to_mut::<u32>() };

    if s_head.is_empty() && d_head.is_empty() && s_u32.len() >= src_px && d_u32.len() >= dst_px {
        for dy in 0..nh {
            let sy = (dy * h) / nh;
            let src_row = &s_u32[sy * w..(sy + 1) * w];
            let dst_row = &mut d_u32[dy * nw..(dy + 1) * nw];
            for dx in 0..nw {
                dst_row[dx] = src_row[x_map[dx] as usize];
            }
        }
    } else {
        let src_stride = w * 4;
        let dst_stride = nw * 4;
        for dy in 0..nh {
            let sy = (dy * h) / nh;
            let src_row = &pixels[sy * src_stride..(sy + 1) * src_stride];
            let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];
            for (dx, &sx) in x_map.iter().enumerate() {
                let s = (sx as usize) * 4;
                let d = dx * 4;
                dst_row[d..d + 4].copy_from_slice(&src_row[s..s + 4]);
            }
        }
    }
    Some((new_w, new_h))
}

/// Smallest edge of a native crop, in native pixels.
pub const NATIVE_CROP_MIN_EDGE: u32 = 16;

/// The capture behind the newest wire frame, before any wire downscale.
#[derive(Debug, Clone)]
pub struct LastNativeFrame {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Size of the wire frame made from this capture; crop boxes use its pixels.
    pub send_w: u32,
    pub send_h: u32,
}

/// Pixels cut out of a [`LastNativeFrame`] without any scaling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeCrop {
    pub pixels: Vec<u8>,
    pub format: PixelFormat,
    /// `[x, y, w, h]` inside the native capture.
    pub native_box: [u32; 4],
}

impl LastNativeFrame {
    /// Cuts the native pixels behind `wire_box` (`[x, y, w, h]` in wire-frame
    /// pixels). `None` when the box is empty or lies outside the frame.
    pub fn crop(&self, wire_box: [i32; 4]) -> Option<NativeCrop> {
        let native_box = project_wire_box_to_native(
            wire_box,
            (self.send_w, self.send_h),
            (self.width, self.height),
        )?;
        let [x, y, w, h] = native_box.map(|value| value as usize);
        let stride = self.width as usize * 4;
        let mut pixels = Vec::with_capacity(w * h * 4);
        for row in y..y + h {
            let start = row * stride + x * 4;
            pixels.extend_from_slice(self.pixels.get(start..start + w * 4)?);
        }
        Some(NativeCrop {
            pixels,
            format: self.format,
            native_box,
        })
    }
}

impl NativeCrop {
    /// Encodes the crop as JPEG and returns it with its pixel size. Only a crop
    /// longer than `max_edge` is scaled down; 0 disables that limit.
    pub fn encode_jpeg(&self, quality: u8, max_edge: u32) -> Result<(Vec<u8>, u32, u32)> {
        let [_, _, width, height] = self.native_box;
        let mut scaled = Vec::new();
        let (pixels, width, height) =
            match downscale_4ch_max_edge(&self.pixels, width, height, max_edge, &mut scaled) {
                Some((scaled_w, scaled_h)) => (scaled.as_slice(), scaled_w, scaled_h),
                None => (self.pixels.as_slice(), width, height),
            };
        let jpeg = encode_jpeg_pixels(pixels, width, height, self.format, quality)?;
        Ok((jpeg, width, height))
    }
}

/// Scales a `[x, y, w, h]` dirty rect from `src` pixels to `dst` pixels by
/// rounding outward (floor origin, ceil far edge) and clamping to `[0, dst]`.
/// Returns `None` when the rect or dimensions are empty or do not intersect `src`.
pub fn scale_rect_outward(rect: [i32; 4], src: (u32, u32), dst: (u32, u32)) -> Option<[i32; 4]> {
    let [x, y, w, h] = rect;
    if w <= 0 || h <= 0 || src.0 == 0 || src.1 == 0 || dst.0 == 0 || dst.1 == 0 {
        return None;
    }
    let scale_span = |start: i32, len: i32, src_len: u32, dst_len: u32| -> Option<(i32, i32)> {
        let src_max = i64::from(src_len);
        let s0 = i64::from(start).clamp(0, src_max) as u64;
        let s1 = i64::from(start)
            .saturating_add(i64::from(len))
            .clamp(0, src_max) as u64;
        if s1 <= s0 {
            return None;
        }
        let src_u = u64::from(src_len);
        let dst_u = u64::from(dst_len);
        let d0 = ((s0 * dst_u) / src_u).min(dst_u) as i32;
        let d1 = ((s1 * dst_u + src_u - 1) / src_u).min(dst_u) as i32;
        (d1 > d0).then_some((d0, d1 - d0))
    };
    let (ox, ow) = scale_span(x, w, src.0, dst.0)?;
    let (oy, oh) = scale_span(y, h, src.1, dst.1)?;
    Some([ox, oy, ow, oh])
}

/// Copies `height` rows of `row_bytes` bytes from a pitched buffer into `out`,
/// reusing `out`'s existing capacity without zero-filling it first.
pub fn copy_pitched_rows(
    src: &[u8],
    row_pitch: usize,
    row_bytes: usize,
    height: usize,
    out: &mut Vec<u8>,
) {
    out.clear();
    let total_bytes = row_bytes.saturating_mul(height);
    if total_bytes == 0 {
        return;
    }
    assert!(
        row_pitch >= row_bytes,
        "row_pitch ({row_pitch}) must be >= row_bytes ({row_bytes})"
    );
    let required_src = (height - 1)
        .saturating_mul(row_pitch)
        .saturating_add(row_bytes);
    assert!(
        src.len() >= required_src,
        "pitched source too small: {} < {}",
        src.len(),
        required_src
    );
    out.reserve(total_bytes);
    if row_pitch == row_bytes {
        out.extend_from_slice(&src[..total_bytes]);
    } else {
        for y in 0..height {
            let start = y * row_pitch;
            out.extend_from_slice(&src[start..start + row_bytes]);
        }
    }
}

/// Maps `[x, y, w, h]` from wire-frame pixels to native capture pixels. The
/// result always lies inside the native frame and is at least
/// [`NATIVE_CROP_MIN_EDGE`] long where the frame allows it. `None` when the box
/// is empty or does not touch the wire frame.
pub fn project_wire_box_to_native(
    wire_box: [i32; 4],
    wire_size: (u32, u32),
    native_size: (u32, u32),
) -> Option<[u32; 4]> {
    let [x, y, w, h] = wire_box;
    let (native_x, native_w) = project_wire_span(x, w, wire_size.0, native_size.0)?;
    let (native_y, native_h) = project_wire_span(y, h, wire_size.1, native_size.1)?;
    Some([native_x, native_y, native_w, native_h])
}

fn project_wire_span(start: i32, len: i32, wire_len: u32, native_len: u32) -> Option<(u32, u32)> {
    if len <= 0 || wire_len == 0 || native_len == 0 {
        return None;
    }
    let wire_len = i64::from(wire_len);
    let native_len = i64::from(native_len);
    let wire_first = i64::from(start).clamp(0, wire_len);
    let wire_last = (i64::from(start) + i64::from(len)).clamp(0, wire_len);
    if wire_last <= wire_first {
        return None;
    }
    // Both edges are rounded on their own, so the span never drifts by the
    // accumulated error of a rounded origin plus a rounded length.
    let to_native = |edge: i64| (edge * native_len + wire_len / 2) / wire_len;
    let first = to_native(wire_first);
    let span = to_native(wire_last) - first;
    let size = span.max(i64::from(NATIVE_CROP_MIN_EDGE)).min(native_len);
    // A span grown to the minimum stays centered, then shifts back inside.
    let origin = (first - (size - span) / 2).clamp(0, native_len - size);
    Some((origin as u32, size as u32))
}

#[inline]
pub fn bgra_to_rgba_in_place(pixels: &mut [u8]) {
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
        chunk[3] = 255;
    }
}

/// Fast O(1)-capped check that samples evenly spaced 4-channel pixels across
/// the buffer and returns `true` when all sampled RGB channels are zero.
/// Used to reject all-black `PrintWindow` frames on UWP/WinUI3/DirectComposition
/// windows so capture cleanly falls through to DXGI/GDI.
pub fn is_frame_all_black(pixels: &[u8]) -> bool {
    let pixel_count = pixels.len() / 4;
    if pixel_count == 0 {
        return true;
    }
    let stride = (pixel_count / 256).max(1);
    for px in pixels.chunks_exact(4).step_by(stride) {
        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
            return false;
        }
    }
    true
}

pub struct WinCapturer {
    quality: u8,
    max_edge: Option<u32>,
    #[cfg(windows)]
    dxgi: Option<DxgiState>,
    #[cfg(windows)]
    print_cache: PrintWindowCache,
    #[cfg(windows)]
    last_raw_sync: Option<RawFrame>,
    #[cfg(not(windows))]
    mock_size: (u32, u32),
}

impl Default for WinCapturer {
    fn default() -> Self {
        Self::new(72)
    }
}

impl WinCapturer {
    pub fn new(quality: u8) -> Self {
        Self::with_max_edge(quality, None)
    }

    pub fn with_max_edge(quality: u8, max_edge: Option<u32>) -> Self {
        Self {
            quality,
            max_edge,
            #[cfg(windows)]
            dxgi: None,
            #[cfg(windows)]
            print_cache: PrintWindowCache::default(),
            #[cfg(windows)]
            last_raw_sync: None,
            #[cfg(not(windows))]
            mock_size: (320, 240),
        }
    }

    #[cfg(not(windows))]
    pub fn with_mock_size(mut self, width: u32, height: u32) -> Self {
        self.mock_size = (width.max(1), height.max(1));
        self
    }

    pub fn quality(&self) -> u8 {
        self.quality
    }

    pub fn max_edge(&self) -> Option<u32> {
        self.max_edge
    }

    /// Drops cached duplication/frame state before resuming from idle so the
    /// first frame after unlock/reconnect is a fresh desktop capture.
    pub fn prepare_for_fresh_capture(&mut self) {
        #[cfg(windows)]
        {
            self.dxgi = None;
            self.last_raw_sync = None;
        }
    }

    /// Writes the native-resolution BGRA pixels of the last captured frame to
    /// `out` and returns their size. `Ok(None)` means the frame was never
    /// downscaled, so its [`RawFrame`] already holds the native pixels.
    pub fn read_native_pixels(&mut self, out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
        #[cfg(windows)]
        {
            match self.dxgi.as_ref() {
                Some(dxgi) => dxgi.read_native_pixels(out),
                None => Ok(None),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = out;
            Ok(None)
        }
    }

    /// Returns a finished frame buffer so DXGI capture can reuse its capacity
    /// on the next frame instead of allocating and zero-filling a fresh one.
    pub fn recycle_pixels(&mut self, buf: Vec<u8>) {
        #[cfg(windows)]
        {
            if let Some(dxgi) = self.dxgi.as_mut() {
                dxgi.recycle_pixels(buf);
            }
        }
        #[cfg(not(windows))]
        {
            let _ = buf;
        }
    }

    /// Every capture starts without a staged native copy, so pixels of an
    /// earlier DXGI frame can never pass for a later PrintWindow or GDI frame.
    #[cfg(windows)]
    fn forget_native_copy(&mut self) {
        if let Some(dxgi) = self.dxgi.as_mut() {
            dxgi.native_copy = NativeCopy::NotDownscaled;
        }
    }

    /// Captures a specific window handle directly with PrintWindow, reusing
    /// this capturer's cached DIB section. Used for off-screen parked PiP sources.
    pub fn capture_hwnd_raw(&mut self, hwnd: isize) -> Result<RawFrame> {
        #[cfg(windows)]
        {
            self.forget_native_copy();
            use windows::Win32::Foundation::{HWND, RECT};
            use windows::Win32::Graphics::Dwm::{
                DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS,
            };
            use windows::Win32::UI::WindowsAndMessaging::{GetWindowRect, IsWindow};

            if hwnd == 0 {
                anyhow::bail!("invalid window handle");
            }
            let target = HWND(hwnd as usize as *mut core::ffi::c_void);
            let rect = unsafe {
                if !IsWindow(target).as_bool() {
                    anyhow::bail!("window handle is not valid");
                }
                let mut rect = RECT::default();
                let got_dwm = DwmGetWindowAttribute(
                    target,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&mut rect as *mut RECT).cast(),
                    std::mem::size_of::<RECT>() as u32,
                )
                .is_ok();
                if !got_dwm || rect.right <= rect.left || rect.bottom <= rect.top {
                    GetWindowRect(target, &mut rect)?;
                }
                [
                    rect.left,
                    rect.top,
                    (rect.right - rect.left).max(1),
                    (rect.bottom - rect.top).max(1),
                ]
            };
            capture_hwnd_print_window_cached(&mut self.print_cache, hwnd as u64, rect)
        }
        #[cfg(not(windows))]
        {
            let _ = hwnd;
            anyhow::bail!("capture_hwnd_raw is only supported on Windows")
        }
    }
}

impl Capturer for WinCapturer {
    fn displays(&self) -> Result<Vec<DisplayInfo>> {
        cached_displays()
    }

    fn virtual_desktop(&self) -> Result<VirtualDesktopBounds> {
        Ok(virtual_desktop_bounds())
    }

    fn capture_raw_tick(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CaptureTick> {
        #[cfg(windows)]
        {
            self.forget_native_copy();
            if let Some(target) = target_app {
                // Enumeration walks every window and opens each process for the
                // PID -> exe mapping; share one walk per TTL with the UIA path.
                let windows = list_visible_windows_cached(Duration::from_millis(
                    VISIBLE_WINDOWS_TTL_MS,
                ))?;
                if let Some(win) = match_target_window(&windows, target) {
                    if let Ok(mut frame) =
                        capture_hwnd_print_window_cached(&mut self.print_cache, win.id, win.rect)
                    {
                        frame.display_id = display_id;
                        return Ok(CaptureTick::Frame(frame));
                    }
                }
            }

            let output_idx = display_id.saturating_sub(1);
            if self.dxgi.is_none() {
                self.dxgi = DxgiState::init(output_idx).ok();
            }
            if let Some(dxgi) = self.dxgi.as_mut() {
                if dxgi.output_idx != output_idx {
                    self.dxgi = DxgiState::init(output_idx).ok();
                }
            }
            if let Some(dxgi) = self.dxgi.as_mut() {
                match dxgi.capture_tick(self.max_edge) {
                    Ok(CaptureTick::Unchanged) => return Ok(CaptureTick::Unchanged),
                    Ok(CaptureTick::Frame(mut frame)) => {
                        frame.display_id = display_id;
                        return Ok(CaptureTick::Frame(frame));
                    }
                    Err(_) => {
                        self.dxgi = DxgiState::init(output_idx).ok();
                        if let Some(reinit) = self.dxgi.as_mut() {
                            match reinit.capture_tick(self.max_edge) {
                                Ok(CaptureTick::Unchanged) => return Ok(CaptureTick::Unchanged),
                                Ok(CaptureTick::Frame(mut frame)) => {
                                    frame.display_id = display_id;
                                    return Ok(CaptureTick::Frame(frame));
                                }
                                Err(_) => {}
                            }
                        }
                    }
                }
            }

            let displays = cached_displays()?;
            let d = displays
                .iter()
                .find(|d| d.id == display_id)
                .or_else(|| displays.first())
                .cloned()
                .unwrap_or(DisplayInfo {
                    id: display_id,
                    width_pt: 1920.0,
                    height_pt: 1080.0,
                    scale: 1.0,
                    origin: [0.0, 0.0],
                });
            let left = (d.origin[0] * d.scale).round() as i32;
            let top = (d.origin[1] * d.scale).round() as i32;
            let width = (d.width_pt * d.scale).round().max(1.0) as u32;
            let height = (d.height_pt * d.scale).round().max(1.0) as u32;
            Ok(CaptureTick::Frame(capture_gdi_region_raw(
                display_id, d.scale, left, top, width, height,
            )?))
        }

        #[cfg(not(windows))]
        {
            Ok(CaptureTick::Frame(self.capture_raw(display_id, target_app)?))
        }
    }

    fn capture_raw(&mut self, display_id: u32, target_app: Option<&str>) -> Result<RawFrame> {
        #[cfg(windows)]
        {
            match self.capture_raw_tick(display_id, target_app)? {
                CaptureTick::Frame(f) => {
                    self.last_raw_sync = Some(f.clone());
                    Ok(f)
                }
                CaptureTick::Unchanged => {
                    if let Some(cached) = self.last_raw_sync.as_ref() {
                        return Ok(cached.clone());
                    }
                    let displays = cached_displays()?;
                    let d = displays
                        .iter()
                        .find(|d| d.id == display_id)
                        .or_else(|| displays.first())
                        .cloned()
                        .unwrap_or(DisplayInfo {
                            id: display_id,
                            width_pt: 1920.0,
                            height_pt: 1080.0,
                            scale: 1.0,
                            origin: [0.0, 0.0],
                        });
                    let left = (d.origin[0] * d.scale).round() as i32;
                    let top = (d.origin[1] * d.scale).round() as i32;
                    let width = (d.width_pt * d.scale).round().max(1.0) as u32;
                    let height = (d.height_pt * d.scale).round().max(1.0) as u32;
                    let f = capture_gdi_region_raw(display_id, d.scale, left, top, width, height)?;
                    self.last_raw_sync = Some(f.clone());
                    Ok(f)
                }
            }
        }

        #[cfg(not(windows))]
        {
            let _ = target_app;
            let (w, h) = self.mock_size;
            let pixels = vec![32u8; (w as usize) * (h as usize) * 4];
            Ok(RawFrame {
                width: w,
                height: h,
                format: PixelFormat::Bgra,
                pixels,
                display_id,
                scale: 1.0,
                region: None,
                windows: None,
                os_changed_rect: None,
            })
        }
    }

    fn capture(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CapturedFrame> {
        let mut raw = self.capture_raw(display_id, target_app)?;
        if let Some(max_e) = self.max_edge {
            let mut scaled = Vec::new();
            if let Some((nw, nh)) =
                downscale_4ch_max_edge(&raw.pixels, raw.width, raw.height, max_e, &mut scaled)
            {
                raw.pixels = scaled;
                raw.width = nw;
                raw.height = nh;
            }
        }
        let jpeg = encode_jpeg_pixels(&raw.pixels, raw.width, raw.height, raw.format, self.quality)?;
        if raw.format == PixelFormat::Bgra {
            bgra_to_rgba_in_place(&mut raw.pixels);
        }
        Ok(CapturedFrame {
            width: raw.width,
            height: raw.height,
            rgba: raw.pixels,
            jpeg,
            display_id: raw.display_id,
            scale: raw.scale,
            region: raw.region,
            windows: raw.windows,
        })
    }
}

#[cfg(windows)]
#[derive(Default)]
struct PrintWindowCache {
    mem_dc: isize,
    hbmp: isize,
    bits: *mut core::ffi::c_void,
    width: u32,
    height: u32,
}

#[cfg(windows)]
unsafe impl Send for PrintWindowCache {}
#[cfg(windows)]
unsafe impl Sync for PrintWindowCache {}

#[cfg(windows)]
impl Drop for PrintWindowCache {
    fn drop(&mut self) {
        use windows::Win32::Graphics::Gdi::{DeleteDC, DeleteObject, HDC, HGDIOBJ};
        unsafe {
            if self.hbmp != 0 {
                let _ = DeleteObject(HGDIOBJ(self.hbmp as *mut core::ffi::c_void));
            }
            if self.mem_dc != 0 {
                let _ = DeleteDC(HDC(self.mem_dc as *mut core::ffi::c_void));
            }
        }
    }
}

#[cfg(windows)]
struct VideoDownscaler {
    video_dev: windows::Win32::Graphics::Direct3D11::ID3D11VideoDevice,
    video_ctx: windows::Win32::Graphics::Direct3D11::ID3D11VideoContext,
    enumerator: windows::Win32::Graphics::Direct3D11::ID3D11VideoProcessorEnumerator,
    processor: windows::Win32::Graphics::Direct3D11::ID3D11VideoProcessor,
    rt_tex: windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    staging_tex: windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    out_view: windows::Win32::Graphics::Direct3D11::ID3D11VideoProcessorOutputView,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
}

#[cfg(windows)]
impl VideoDownscaler {
    unsafe fn create(
        device: &windows::Win32::Graphics::Direct3D11::ID3D11Device,
        context: &windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Self> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Texture2D, ID3D11VideoContext, ID3D11VideoDevice, D3D11_BIND_RENDER_TARGET,
            D3D11_CPU_ACCESS_READ, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
            D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE, D3D11_VIDEO_PROCESSOR_CONTENT_DESC,
            D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC, D3D11_VIDEO_USAGE_PLAYBACK_NORMAL,
            D3D11_VPOV_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_RATIONAL, DXGI_SAMPLE_DESC,
        };

        let video_dev: ID3D11VideoDevice = device.cast()?;
        let video_ctx: ID3D11VideoContext = context.cast()?;

        let content_desc = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
            InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            InputFrameRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 },
            InputWidth: src_w,
            InputHeight: src_h,
            OutputFrameRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 },
            OutputWidth: dst_w,
            OutputHeight: dst_h,
            Usage: D3D11_VIDEO_USAGE_PLAYBACK_NORMAL,
        };
        let enumerator = video_dev.CreateVideoProcessorEnumerator(&content_desc)?;
        let processor = video_dev.CreateVideoProcessor(&enumerator, 0)?;

        let rt_desc = D3D11_TEXTURE2D_DESC {
            Width: dst_w,
            Height: dst_h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut rt_tex: Option<ID3D11Texture2D> = None;
        device.CreateTexture2D(&rt_desc, None, Some(&mut rt_tex))?;
        let rt_tex = rt_tex.ok_or_else(|| anyhow::anyhow!("missing video rt texture"))?;

        let st_desc = D3D11_TEXTURE2D_DESC {
            Width: dst_w,
            Height: dst_h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut staging_tex: Option<ID3D11Texture2D> = None;
        device.CreateTexture2D(&st_desc, None, Some(&mut staging_tex))?;
        let staging_tex = staging_tex.ok_or_else(|| anyhow::anyhow!("missing video staging texture"))?;

        let vp_out_desc = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
            ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let rt_res: windows::Win32::Graphics::Direct3D11::ID3D11Resource = rt_tex.cast()?;
        let mut out_view = None;
        video_dev.CreateVideoProcessorOutputView(&rt_res, &enumerator, &vp_out_desc, Some(&mut out_view))?;
        let out_view = out_view.ok_or_else(|| anyhow::anyhow!("missing video output view"))?;

        Ok(Self {
            video_dev,
            video_ctx,
            enumerator,
            processor,
            rt_tex,
            staging_tex,
            out_view,
            src_w,
            src_h,
            dst_w,
            dst_h,
        })
    }

    unsafe fn scale_and_copy(
        &self,
        context: &windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
        src_tex: &windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    ) -> Result<&windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> {
        use windows::core::Interface;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Resource, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC, D3D11_VIDEO_PROCESSOR_STREAM,
            D3D11_VPIV_DIMENSION_TEXTURE2D,
        };

        let in_desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
            FourCC: 0,
            ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let src_res: ID3D11Resource = src_tex.cast()?;
        let mut in_view = None;
        self.video_dev.CreateVideoProcessorInputView(&src_res, &self.enumerator, &in_desc, Some(&mut in_view))?;
        let in_view = in_view.ok_or_else(|| anyhow::anyhow!("missing video input view"))?;

        let src_rect = RECT {
            left: 0,
            top: 0,
            right: self.src_w as i32,
            bottom: self.src_h as i32,
        };
        let dst_rect = RECT {
            left: 0,
            top: 0,
            right: self.dst_w as i32,
            bottom: self.dst_h as i32,
        };
        self.video_ctx
            .VideoProcessorSetStreamFrameFormat(&self.processor, 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        self.video_ctx
            .VideoProcessorSetStreamSourceRect(&self.processor, 0, true, Some(&src_rect));
        self.video_ctx
            .VideoProcessorSetStreamDestRect(&self.processor, 0, true, Some(&dst_rect));

        let stream = D3D11_VIDEO_PROCESSOR_STREAM {
            Enable: true.into(),
            pInputSurface: std::mem::ManuallyDrop::new(Some(in_view)),
            ..Default::default()
        };
        self.video_ctx
            .VideoProcessorBlt(&self.processor, &self.out_view, 0, std::slice::from_ref(&stream))?;
        let _ = std::mem::ManuallyDrop::into_inner(stream.pInputSurface);

        let dst_res: ID3D11Resource = self.staging_tex.cast()?;
        let rt_res: ID3D11Resource = self.rt_tex.cast()?;
        context.CopyResource(&dst_res, &rt_res);
        Ok(&self.staging_tex)
    }
}

/// Where the native pixels of the last DXGI frame are.
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeCopy {
    /// The frame was handed out at native size.
    NotDownscaled,
    /// The frame was downscaled on the GPU; `DxgiState::staging` holds the original.
    Staged,
    /// The frame was downscaled and copying the original failed.
    Unavailable,
}

#[cfg(windows)]
struct DxgiState {
    output_idx: u32,
    device: windows::Win32::Graphics::Direct3D11::ID3D11Device,
    context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
    dupl: windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication,
    staging: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    staging_dims: (u32, u32),
    native_copy: NativeCopy,
    downscaler: Option<VideoDownscaler>,
    downscaler_failed: bool,
    width: u32,
    height: u32,
    has_first_frame: bool,
    dirty_buf: Vec<windows::Win32::Foundation::RECT>,
    move_buf: Vec<windows::Win32::Graphics::Dxgi::DXGI_OUTDUPL_MOVE_RECT>,
    spare: Vec<u8>,
}

#[cfg(windows)]
impl DxgiState {
    fn init(output_idx: u32) -> Result<Self> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            D3D11_SDK_VERSION,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory1, IDXGIOutput1,
        };

        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
            // Discover outputs across all adapters so multi-GPU Optimus laptops always match the owning GPU.
            let mut global_idx = 0u32;
            let mut found = None;
            let mut a_idx = 0u32;
            while let Ok(adapter1) = factory.EnumAdapters1(a_idx) {
                let mut o_idx = 0u32;
                while let Ok(output) = adapter1.EnumOutputs(o_idx) {
                    if global_idx == output_idx {
                        found = Some((adapter1, output));
                        break;
                    }
                    global_idx += 1;
                    o_idx += 1;
                }
                if found.is_some() {
                    break;
                }
                a_idx += 1;
            }
            let (adapter1, output) =
                found.ok_or_else(|| anyhow::anyhow!("DXGI output {output_idx} not found"))?;
            let adapter: IDXGIAdapter = adapter1.cast()?;
            let desc = output.GetDesc()?;
            let width = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left).max(1) as u32;
            let height =
                (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top).max(1) as u32;

            let mut device: Option<ID3D11Device> = None;
            let mut context: Option<ID3D11DeviceContext> = None;
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )?;
            let device = device.ok_or_else(|| anyhow::anyhow!("missing D3D11 device"))?;
            let context = context.ok_or_else(|| anyhow::anyhow!("missing D3D11 context"))?;
            let output1: IDXGIOutput1 = output.cast()?;
            let dupl = output1.DuplicateOutput(&device)?;
            Ok(Self {
                output_idx,
                device,
                context,
                dupl,
                staging: None,
                staging_dims: (0, 0),
                native_copy: NativeCopy::NotDownscaled,
                downscaler: None,
                downscaler_failed: false,
                width,
                height,
                has_first_frame: false,
                dirty_buf: Vec::with_capacity(16),
                move_buf: Vec::with_capacity(8),
                spare: Vec::new(),
            })
        }
    }

    unsafe fn read_dirty_union(
        &mut self,
        meta_bytes: u32,
        src_w: u32,
        src_h: u32,
    ) -> Option<[i32; 4]> {
        use std::mem::size_of;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Dxgi::DXGI_OUTDUPL_MOVE_RECT;

        if meta_bytes == 0 {
            return None;
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        let mut push_rc = |r: &RECT| {
            if r.right > r.left && r.bottom > r.top {
                min_x = min_x.min(r.left.max(0));
                min_y = min_y.min(r.top.max(0));
                max_x = max_x.max(r.right.min(src_w as i32));
                max_y = max_y.max(r.bottom.min(src_h as i32));
            }
        };

        let max_moves = (meta_bytes as usize) / size_of::<DXGI_OUTDUPL_MOVE_RECT>().max(1) + 1;
        self.move_buf.resize(max_moves, DXGI_OUTDUPL_MOVE_RECT::default());
        let mut req_bytes = 0u32;
        if self
            .dupl
            .GetFrameMoveRects(
                (self.move_buf.len() * size_of::<DXGI_OUTDUPL_MOVE_RECT>()) as u32,
                self.move_buf.as_mut_ptr(),
                &mut req_bytes,
            )
            .is_ok()
        {
            let count = (req_bytes as usize) / size_of::<DXGI_OUTDUPL_MOVE_RECT>().max(1);
            for m in self.move_buf.iter().take(count) {
                push_rc(&m.DestinationRect);
            }
        }

        let max_dirty = (meta_bytes as usize) / size_of::<RECT>().max(1) + 1;
        self.dirty_buf.resize(max_dirty, RECT::default());
        let mut dirty_req = 0u32;
        if self
            .dupl
            .GetFrameDirtyRects(
                (self.dirty_buf.len() * size_of::<RECT>()) as u32,
                self.dirty_buf.as_mut_ptr(),
                &mut dirty_req,
            )
            .is_ok()
        {
            let count = (dirty_req as usize) / size_of::<RECT>().max(1);
            for d in self.dirty_buf.iter().take(count) {
                push_rc(d);
            }
        }

        if min_x < max_x && min_y < max_y {
            Some([min_x, min_y, (max_x - min_x).max(1), (max_y - min_y).max(1)])
        } else {
            None
        }
    }

    /// Copies the acquired desktop texture into the reused native-size staging
    /// texture. The copy stays on the GPU until [`Self::read_texture`] maps it.
    unsafe fn copy_to_staging(
        &mut self,
        gpu_tex: &windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
        desc: &windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC,
    ) -> Result<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Resource, D3D11_CPU_ACCESS_READ, D3D11_USAGE_STAGING,
        };

        if self.staging.is_none() || self.staging_dims != (desc.Width, desc.Height) {
            let mut sdesc = *desc;
            sdesc.Usage = D3D11_USAGE_STAGING;
            sdesc.BindFlags = 0;
            sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            sdesc.MiscFlags = 0;
            let mut st = None;
            self.device.CreateTexture2D(&sdesc, None, Some(&mut st))?;
            self.staging = st;
            self.staging_dims = (desc.Width, desc.Height);
        }
        let staging = self
            .staging
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing staging texture"))?;
        let dst_res: ID3D11Resource = staging.cast()?;
        let src_res: ID3D11Resource = gpu_tex.cast()?;
        self.context.CopyResource(&dst_res, &src_res);
        Ok(staging)
    }

    fn recycle_pixels(&mut self, buf: Vec<u8>) {
        if buf.capacity() > self.spare.capacity() {
            self.spare = buf;
        }
    }

    /// Reads a CPU-readable BGRA texture into tightly packed rows.
    unsafe fn read_texture(
        &self,
        texture: &windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
        width: u32,
        height: u32,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Resource, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ,
        };

        let resource: ID3D11Resource = texture.cast()?;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        self.context.Map(&resource, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let row_bytes = (width as usize) * 4;
        let height = height as usize;
        let row_pitch = mapped.RowPitch as usize;
        if height > 0 && row_bytes > 0 {
            let src_len = (height - 1) * row_pitch + row_bytes;
            let src = std::slice::from_raw_parts(mapped.pData as *const u8, src_len);
            copy_pitched_rows(src, row_pitch, row_bytes, height, out);
        } else {
            out.clear();
        }
        self.context.Unmap(&resource, 0);
        Ok(())
    }

    fn read_native_pixels(&self, out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
        match self.native_copy {
            NativeCopy::NotDownscaled => Ok(None),
            NativeCopy::Unavailable => Err(anyhow::anyhow!("native copy of the frame failed")),
            NativeCopy::Staged => {
                let staging = self
                    .staging
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing staging texture"))?;
                let (width, height) = self.staging_dims;
                unsafe { self.read_texture(staging, width, height, out)? };
                Ok(Some((width, height)))
            }
        }
    }

    fn capture_tick(&mut self, max_edge: Option<u32>) -> Result<CaptureTick> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{ID3D11Texture2D, D3D11_TEXTURE2D_DESC};
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO};

        unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res = None;
            let timeout_ms = if self.has_first_frame { 0 } else { 24 };
            match self.dupl.AcquireNextFrame(timeout_ms, &mut info, &mut res) {
                Ok(()) => {
                    if self.has_first_frame
                        && info.AccumulatedFrames == 0
                        && info.TotalMetadataBufferSize == 0
                    {
                        let _ = self.dupl.ReleaseFrame();
                        return Ok(CaptureTick::Unchanged);
                    }
                }
                Err(err) if err.code() == DXGI_ERROR_WAIT_TIMEOUT && self.has_first_frame => {
                    return Ok(CaptureTick::Unchanged);
                }
                Err(err) => return Err(err.into()),
            }

            let copy_res = (|| -> Result<(Vec<u8>, u32, u32, Option<[i32; 4]>, NativeCopy)> {
                let res = res.ok_or_else(|| anyhow::anyhow!("empty DXGI resource"))?;
                let gpu_tex: ID3D11Texture2D = res.cast()?;
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                gpu_tex.GetDesc(&mut desc);
                self.width = desc.Width;
                self.height = desc.Height;

                let raw_dirty =
                    self.read_dirty_union(info.TotalMetadataBufferSize, desc.Width, desc.Height);

                // Prefer D3D11 GPU VideoProcessorBlt downscale when max_edge shrinks desktop.
                let mut out_w = desc.Width;
                let mut out_h = desc.Height;
                let mut mapped_tex: Option<ID3D11Texture2D> = None;

                if let Some((dw, dh)) = max_edge.and_then(|m| compute_scaled_dims(desc.Width, desc.Height, m)) {
                    if !self.downscaler_failed {
                        let need_new = self
                            .downscaler
                            .as_ref()
                            .is_none_or(|d| d.src_w != desc.Width || d.src_h != desc.Height || d.dst_w != dw || d.dst_h != dh);
                        if need_new {
                            match VideoDownscaler::create(
                                &self.device,
                                &self.context,
                                desc.Width,
                                desc.Height,
                                dw,
                                dh,
                            ) {
                                Ok(ds) => self.downscaler = Some(ds),
                                Err(_) => self.downscaler_failed = true,
                            }
                        }
                        if let Some(ds) = self.downscaler.as_ref() {
                            if let Ok(st) = ds.scale_and_copy(&self.context, &gpu_tex) {
                                out_w = dw;
                                out_h = dh;
                                mapped_tex = Some(st.clone());
                            }
                        }
                    }
                }

                let (read_tex, native_copy) = if let Some(scaled) = mapped_tex {
                    // The desktop texture is only valid until ReleaseFrame, so
                    // keep a GPU-side copy now. The costly CPU readback waits
                    // until the caller asks for the native pixels.
                    let native_copy = match self.copy_to_staging(&gpu_tex, &desc) {
                        Ok(_) => NativeCopy::Staged,
                        Err(_) => NativeCopy::Unavailable,
                    };
                    (scaled, native_copy)
                } else {
                    let staging = self.copy_to_staging(&gpu_tex, &desc)?;
                    out_w = desc.Width;
                    out_h = desc.Height;
                    (staging, NativeCopy::NotDownscaled)
                };

                let mut bgra = std::mem::take(&mut self.spare);
                if let Err(err) = self.read_texture(&read_tex, out_w, out_h, &mut bgra) {
                    self.recycle_pixels(bgra);
                    return Err(err);
                }

                let scaled_dirty = raw_dirty
                    .and_then(|rect| scale_rect_outward(rect, (desc.Width, desc.Height), (out_w, out_h)));
                Ok((bgra, out_w, out_h, scaled_dirty, native_copy))
            })();

            let _ = self.dupl.ReleaseFrame();
            let (pixels, out_w, out_h, os_changed_rect, native_copy) = copy_res?;
            self.has_first_frame = true;
            self.native_copy = native_copy;
            Ok(CaptureTick::Frame(RawFrame {
                width: out_w,
                height: out_h,
                format: PixelFormat::Bgra,
                pixels,
                display_id: self.output_idx + 1,
                scale: 1.0,
                region: None,
                windows: None,
                os_changed_rect,
            }))
        }
    }
}

#[cfg(windows)]
fn is_sampled_black_or_transparent(bgra: &[u8], width: u32, height: u32) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || bgra.len() < w * h * 4 {
        return true;
    }
    let pts = [
        (w / 4, h / 4),
        (w / 2, h / 2),
        ((w * 3) / 4, h / 4),
        (w / 4, (h * 3) / 4),
        ((w * 3) / 4, (h * 3) / 4),
    ];
    for (x, y) in pts {
        let off = (y * w + x) * 4;
        if bgra[off] != 0 || bgra[off + 1] != 0 || bgra[off + 2] != 0 {
            return false;
        }
    }
    true
}

#[cfg(windows)]
fn capture_hwnd_print_window_cached(
    cache: &mut PrintWindowCache,
    hwnd_id: u64,
    rect: [i32; 4],
) -> Result<RawFrame> {
    use std::mem::size_of;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteObject, GetDC, ReleaseDC, SelectObject,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};

    let width = rect[2].max(1) as u32;
    let height = rect[3].max(1) as u32;
    let hwnd = HWND(hwnd_id as usize as *mut core::ffi::c_void);

    unsafe {
        if cache.mem_dc == 0 {
            let screen_dc = GetDC(HWND::default());
            let mdc = CreateCompatibleDC(screen_dc);
            ReleaseDC(HWND::default(), screen_dc);
            anyhow::ensure!(!mdc.0.is_null(), "CreateCompatibleDC failed");
            cache.mem_dc = mdc.0 as isize;
        }
        let mem_dc = HDC(cache.mem_dc as *mut core::ffi::c_void);

        if cache.hbmp == 0 || cache.width != width || cache.height != height || cache.bits.is_null() {
            if cache.hbmp != 0 {
                let _ = DeleteObject(HGDIOBJ(cache.hbmp as *mut core::ffi::c_void));
                cache.hbmp = 0;
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
            let hbmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0)?;
            cache.hbmp = hbmp.0 as isize;
            cache.bits = bits;
            cache.width = width;
            cache.height = height;
        }

        let hbmp = HBITMAP(cache.hbmp as *mut core::ffi::c_void);
        let old = SelectObject(mem_dc, hbmp);
        let mut ok = PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(2)).as_bool();
        let byte_len = (width as usize) * (height as usize) * 4;
        let mut bgra = Vec::new();
        if ok && !cache.bits.is_null() {
            let slice = std::slice::from_raw_parts(cache.bits as *const u8, byte_len);
            bgra = slice.to_vec();
            if is_sampled_black_or_transparent(&bgra, width, height) || is_frame_all_black(&bgra) {
                let ok_legacy = PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(0)).as_bool();
                if ok_legacy {
                    let retry_slice = std::slice::from_raw_parts(cache.bits as *const u8, byte_len);
                    if !is_sampled_black_or_transparent(retry_slice, width, height)
                        && !is_frame_all_black(retry_slice)
                    {
                        bgra.copy_from_slice(retry_slice);
                        ok = true;
                    }
                }
            }
        }
        SelectObject(mem_dc, old);
        anyhow::ensure!(ok && !bgra.is_empty(), "PrintWindow failed for HWND {hwnd_id}");
        anyhow::ensure!(
            !is_frame_all_black(&bgra),
            "PrintWindow returned an all-black frame for HWND {hwnd_id}"
        );

        Ok(RawFrame {
            width,
            height,
            format: PixelFormat::Bgra,
            pixels: bgra,
            display_id: 1,
            scale: 1.0,
            region: Some(rect),
            windows: Some(vec![rect]),
            os_changed_rect: None,
        })
    }
}

#[cfg(windows)]
pub fn capture_hwnd_print_window_raw(hwnd_id: u64, rect: [i32; 4]) -> Result<RawFrame> {
    let mut cache = PrintWindowCache::default();
    capture_hwnd_print_window_cached(&mut cache, hwnd_id, rect)
}

#[cfg(windows)]
pub fn capture_hwnd_print_window(
    hwnd_id: u64,
    rect: [i32; 4],
    quality: u8,
) -> Result<CapturedFrame> {
    let mut raw = capture_hwnd_print_window_raw(hwnd_id, rect)?;
    let jpeg = encode_jpeg_pixels(&raw.pixels, raw.width, raw.height, raw.format, quality)?;
    bgra_to_rgba_in_place(&mut raw.pixels);
    Ok(CapturedFrame {
        width: raw.width,
        height: raw.height,
        rgba: raw.pixels,
        jpeg,
        display_id: raw.display_id,
        scale: raw.scale,
        region: raw.region,
        windows: raw.windows,
    })
}

#[cfg(windows)]
pub fn capture_gdi_region_raw(
    display_id: u32,
    scale: f64,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
) -> Result<RawFrame> {
    use std::mem::size_of;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
        SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, SRCCOPY,
    };

    unsafe {
        let screen_dc = GetDC(HWND::default());
        let mem_dc = CreateCompatibleDC(screen_dc);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width as i32,
                biHeight: -(height as i32),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let hbmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0)?;
        let old = SelectObject(mem_dc, hbmp);
        let ok = BitBlt(
            mem_dc,
            0,
            0,
            width as i32,
            height as i32,
            screen_dc,
            left,
            top,
            SRCCOPY,
        )
        .is_ok();
        let byte_len = (width as usize) * (height as usize) * 4;
        let mut bgra = Vec::new();
        if ok && !bits.is_null() {
            let slice = std::slice::from_raw_parts(bits as *const u8, byte_len);
            bgra = slice.to_vec();
        }
        SelectObject(mem_dc, old);
        let _ = DeleteObject(hbmp);
        let _ = DeleteDC(mem_dc);
        ReleaseDC(HWND::default(), screen_dc);
        anyhow::ensure!(ok && !bgra.is_empty(), "BitBlt capture failed");

        Ok(RawFrame {
            width,
            height,
            format: PixelFormat::Bgra,
            pixels: bgra,
            display_id,
            scale,
            region: None,
            windows: None,
            os_changed_rect: None,
        })
    }
}

#[cfg(windows)]
pub fn capture_gdi_region(
    display_id: u32,
    scale: f64,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    quality: u8,
) -> Result<CapturedFrame> {
    let mut raw = capture_gdi_region_raw(display_id, scale, left, top, width, height)?;
    let jpeg = encode_jpeg_pixels(&raw.pixels, raw.width, raw.height, raw.format, quality)?;
    bgra_to_rgba_in_place(&mut raw.pixels);
    Ok(CapturedFrame {
        width: raw.width,
        height: raw.height,
        rgba: raw.pixels,
        jpeg,
        display_id: raw.display_id,
        scale: raw.scale,
        region: raw.region,
        windows: raw.windows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_rgba_and_bgra_buffers_to_valid_jpeg_magic() {
        let mut rgba = vec![0u8; 64 * 48 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
            px[3] = 255;
        }
        let jpg_rgba = encode_jpeg_rgba(&rgba, 64, 48, 75).unwrap();
        assert!(jpg_rgba.starts_with(b"\xff\xd8"));
        assert!(jpg_rgba.ends_with(b"\xff\xd9"));

        let mut bgra = vec![0u8; 64 * 48 * 4];
        for px in bgra.chunks_exact_mut(4) {
            px[0] = 50;  // B
            px[1] = 100; // G
            px[2] = 200; // R
            px[3] = 255; // A
        }
        let mut jpg_bgra = Vec::new();
        encode_jpeg_into(&bgra, 64, 48, PixelFormat::Bgra, 75, &mut jpg_bgra).unwrap();
        assert_eq!(jpg_rgba, jpg_bgra);
    }

    #[test]
    fn downscale_4ch_max_edge_preserves_aspect_and_skips_when_small() {
        let small = vec![10u8; 160 * 90 * 4];
        let mut out = Vec::new();
        assert_eq!(downscale_4ch_max_edge(&small, 160, 90, 320, &mut out), None);

        let large = vec![42u8; 1920 * 1080 * 4];
        let dims = downscale_4ch_max_edge(&large, 1920, 1080, 1366, &mut out).unwrap();
        assert_eq!(dims, (1366, 768));
        assert_eq!(out.len(), 1366 * 768 * 4);
    }

    #[test]
    fn projects_wire_boxes_into_native_1920x1200() {
        let project = |wire_box| project_wire_box_to_native(wire_box, (1366, 854), (1920, 1200));

        // The whole wire frame is the whole native frame, without drift.
        assert_eq!(project([0, 0, 1366, 854]), Some([0, 0, 1920, 1200]));
        // 500 * 1920/1366 = 702.8, 1046 * 1920/1366 = 1470.2,
        // 60 * 1200/854 = 84.3, 402 * 1200/854 = 564.9.
        assert_eq!(project([500, 60, 546, 342]), Some([703, 84, 767, 481]));
        // Overhang is cut at the frame edge instead of shifting the box.
        assert_eq!(project([-10, -10, 50, 50]), Some([0, 0, 56, 56]));
        assert_eq!(project([1300, 800, 500, 500]), Some([1827, 1124, 93, 76]));
        // A tiny box in the corner grows to the minimum and stays inside.
        assert_eq!(project([1364, 852, 2, 2]), Some([1904, 1184, 16, 16]));

        for refused in [[10, 10, 0, 20], [10, 10, 20, -1], [1366, 0, 40, 40], [0, -50, 40, 50]] {
            assert_eq!(project(refused), None, "{refused:?}");
        }
        // A frame smaller than the minimum edge limits the crop.
        assert_eq!(project_wire_box_to_native([0, 0, 4, 4], (8, 8), (12, 10)), Some([0, 0, 12, 10]));
    }

    #[test]
    fn native_crop_returns_the_unscaled_pixels_behind_the_wire_box() {
        // Every pixel stores its own coordinates, so a wrong origin, stride or
        // any resampling shows up in the cut-out bytes.
        let (width, height) = (192u32, 120u32);
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[x as u8, y as u8, 7, 255]);
            }
        }
        let frame = LastNativeFrame {
            pixels,
            width,
            height,
            format: PixelFormat::Bgra,
            send_w: 96,
            send_h: 60,
        };

        let crop = frame.crop([10, 20, 30, 15]).expect("box lies inside the frame");
        assert_eq!(crop.native_box, [20, 40, 60, 30]);
        assert_eq!(crop.pixels.len(), 60 * 30 * 4);
        for (index, px) in crop.pixels.chunks_exact(4).enumerate() {
            let (x, y) = (20 + index % 60, 40 + index / 60);
            assert_eq!(px, [x as u8, y as u8, 7, 255], "crop pixel {index}");
        }

        let (full, full_w, full_h) = crop.encode_jpeg(88, 0).unwrap();
        assert!(full.starts_with(b"\xff\xd8"));
        assert_eq!((full_w, full_h), (60, 30));
        let (_, limited_w, limited_h) = crop.encode_jpeg(88, 40).unwrap();
        assert_eq!((limited_w, limited_h), (40, 20));
    }

    #[test]
    fn swaps_bgra_to_rgba_in_place() {
        let mut px = vec![10, 20, 30, 0];
        bgra_to_rgba_in_place(&mut px);
        assert_eq!(px, vec![30, 20, 10, 255]);
    }

    #[test]
    fn is_frame_all_black_detects_black_and_non_black_frames() {
        assert!(is_frame_all_black(&[]));
        assert!(is_frame_all_black(&[0, 0, 0]));

        // All-zero RGB with opaque alpha is still an all-black frame.
        let mut black_opaque = vec![0u8; 64 * 48 * 4];
        for px in black_opaque.chunks_exact_mut(4) {
            px[3] = 255;
        }
        assert!(is_frame_all_black(&black_opaque));

        // Large 1920x1080 all-black frame.
        let large_black = vec![0u8; 1920 * 1080 * 4];
        assert!(is_frame_all_black(&large_black));

        // Small frame with a single non-black pixel.
        let mut small_lit = vec![0u8; 16 * 16 * 4];
        small_lit[40] = 12;
        assert!(!is_frame_all_black(&small_lit));

        // Large frame with non-black content.
        let mut large_lit = vec![0u8; 1920 * 1080 * 4];
        for px in large_lit.chunks_exact_mut(4) {
            px[1] = 20;
            px[3] = 255;
        }
        assert!(!is_frame_all_black(&large_lit));
    }

    #[test]
    fn scale_rect_outward_covers_edges_clamps_and_holds_property() {
        assert_eq!(scale_rect_outward([1, 0, 2, 1], (4, 2), (2, 1)), Some([0, 0, 2, 1]));

        let scaled_1366 =
            scale_rect_outward([4, 0, 1, 1], (1920, 1080), (1366, 768)).expect("covers px 3");
        assert!(
            scaled_1366[0] <= 3 && 3 < scaled_1366[0] + scaled_1366[2],
            "expected output pixel 3 inside {scaled_1366:?}"
        );

        assert_eq!(
            scale_rect_outward([17, 29, 300, 140], (1920, 1080), (1920, 1080)),
            Some([17, 29, 300, 140])
        );
        assert_eq!(
            scale_rect_outward([1919, 1079, 1, 1], (1920, 1080), (960, 540)),
            Some([959, 539, 1, 1])
        );
        assert_eq!(scale_rect_outward([10, 10, 0, 5], (100, 100), (50, 50)), None);
        assert_eq!(scale_rect_outward([100, 0, 5, 5], (100, 100), (50, 50)), None);
        assert_eq!(scale_rect_outward([0, 0, 5, 5], (0, 100), (50, 50)), None);
        assert_eq!(scale_rect_outward([0, 0, 5, 5], (100, 100), (50, 0)), None);

        // Exhaustive check across small sizes: every native pixel in `rect` maps
        // strictly inside the returned scaled rect, and the rect stays within dst.
        for src in 1..=64u32 {
            for dst in 1..=64u32 {
                let mut x = 0i32;
                while x < src as i32 {
                    let rem = src as i32 - x;
                    let widths = [1, 2, rem.max(1)];
                    for w in widths {
                        let out = scale_rect_outward([x, 0, w, 1], (src, 1), (dst, 1))
                            .expect("in-bounds rect must map to non-empty output");
                        let [ox, oy, ow, oh] = out;
                        assert!(ox >= 0 && ow >= 1 && ox + ow <= dst as i32);
                        assert_eq!((oy, oh), (0, 1));
                        for px in x..(x + w).min(src as i32) {
                            let p0 = u64::from(px as u32) * u64::from(dst);
                            let p1 = u64::from((px + 1) as u32) * u64::from(dst);
                            assert!(u64::from(ox as u32) * u64::from(src) <= p0);
                            assert!(p1 <= u64::from((ox + ow) as u32) * u64::from(src));
                        }
                        for dx in 0..dst {
                            let mapped_src = ((u64::from(dx) * u64::from(src)) / u64::from(dst)) as i32;
                            if mapped_src >= x && mapped_src < x + w {
                                assert!(
                                    ox <= dx as i32 && (dx as i32) < ox + ow,
                                    "dx={dx} for src={src}->dst={dst} rect=[{x},0,{w},1] outside {out:?}"
                                );
                            }
                        }

                        // Mirror on the vertical axis to verify symmetric y math.
                        let out_y = scale_rect_outward([0, x, 1, w], (1, src), (1, dst))
                            .expect("in-bounds y rect must map to non-empty output");
                        assert_eq!(out_y, [0, ox, 1, ow]);
                    }
                    x += if src <= 24 { 1 } else { 3 };
                }
            }
        }
    }

    #[test]
    fn copy_pitched_rows_strips_padding_and_reuses_capacity() {
        let tight: Vec<u8> = (0u8..24).collect();
        let mut out = Vec::new();
        copy_pitched_rows(&tight, 8, 8, 3, &mut out);
        assert_eq!(out, tight);

        let ptr = out.as_ptr();
        let cap = out.capacity();
        // Pitched source with 4 bytes of sentinel padding after each 8-byte row.
        let pitched = vec![
            10, 11, 12, 13, 14, 15, 16, 17, 0xEE, 0xEE, 0xEE, 0xEE,
            20, 21, 22, 23, 24, 25, 26, 27, 0xEE, 0xEE, 0xEE, 0xEE,
            30, 31, 32, 33, 34, 35, 36, 37,
        ];
        copy_pitched_rows(&pitched, 12, 8, 3, &mut out);
        assert_eq!(
            out,
            vec![
                10, 11, 12, 13, 14, 15, 16, 17,
                20, 21, 22, 23, 24, 25, 26, 27,
                30, 31, 32, 33, 34, 35, 36, 37,
            ]
        );
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out.capacity(), cap);
    }
}
