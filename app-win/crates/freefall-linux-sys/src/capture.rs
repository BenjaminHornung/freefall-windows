use anyhow::Result;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{CaptureTick, CapturedFrame, Capturer, PixelFormat, RawFrame};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

use crate::displays::{cached_displays, virtual_desktop_bounds};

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
    // SAFETY: We only access aligned `u32` chunks when `align_to` confirms empty head/tail alignment.
    let (s_head, s_u32, _s_tail) = unsafe { pixels[..expected].align_to::<u32>() };
    let (d_head, d_u32, _d_tail) = unsafe { out[..dst_len].align_to_mut::<u32>() };

    if s_head.is_empty() && d_head.is_empty() && s_u32.len() >= src_px && d_u32.len() >= dst_px {
        for dy in 0..nh {
            let sy = (dy * h) / nh;
            let src_row = &s_u32[sy * w..(sy + 1) * w];
            let dst_row = &mut d_u32[dy * nw..(dy + 1) * nw];
            for (dst_px, &sx) in dst_row.iter_mut().zip(x_map.iter()) {
                *dst_px = src_row[sx as usize];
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

pub const NATIVE_CROP_MIN_EDGE: u32 = 16;

#[derive(Debug, Clone)]
pub struct LastNativeFrame {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub send_w: u32,
    pub send_h: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeCrop {
    pub pixels: Vec<u8>,
    pub format: PixelFormat,
    pub native_box: [u32; 4],
}

impl LastNativeFrame {
    pub fn crop(&self, wire_box: [i32; 4]) -> Option<NativeCrop> {
        let native_box = project_wire_box_to_native(
            wire_box,
            (self.send_w, self.send_h),
            (self.width, self.height),
        )?;
        let [x, y, w, h] = native_box.map(|v| v as usize);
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
    pub fn encode_jpeg(&self, quality: u8, max_edge: u32) -> Result<(Vec<u8>, u32, u32)> {
        let [_, _, width, height] = self.native_box;
        let mut scaled = Vec::new();
        let (pixels, width, height) =
            match downscale_4ch_max_edge(&self.pixels, width, height, max_edge, &mut scaled) {
                Some((sw, sh)) => (scaled.as_slice(), sw, sh),
                None => (self.pixels.as_slice(), width, height),
            };
        let jpeg = encode_jpeg_pixels(pixels, width, height, self.format, quality)?;
        Ok((jpeg, width, height))
    }
}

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

pub fn project_wire_box_to_native(
    wire_box: [i32; 4],
    wire_size: (u32, u32),
    native_size: (u32, u32),
) -> Option<[u32; 4]> {
    let [x, y, w, h] = wire_box;
    let span = |start: i32, len: i32, wire_len: u32, native_len: u32| -> Option<(u32, u32)> {
        if len <= 0 || wire_len == 0 || native_len == 0 {
            return None;
        }
        let wl = i64::from(wire_len);
        let nl = i64::from(native_len);
        let wf = i64::from(start).clamp(0, wl);
        let wlast = (i64::from(start) + i64::from(len)).clamp(0, wl);
        if wlast <= wf {
            return None;
        }
        let to_native = |edge: i64| (edge * nl + wl / 2) / wl;
        let first = to_native(wf);
        let span = to_native(wlast) - first;
        let size = span.max(i64::from(NATIVE_CROP_MIN_EDGE)).min(nl);
        let origin = (first - (size - span) / 2).clamp(0, nl - size);
        Some((origin as u32, size as u32))
    };
    let (nx, nw) = span(x, w, wire_size.0, native_size.0)?;
    let (ny, nh) = span(y, h, wire_size.1, native_size.1)?;
    Some([nx, ny, nw, nh])
}

#[inline]
pub fn bgra_to_rgba_in_place(pixels: &mut [u8]) {
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
        chunk[3] = 255;
    }
}

#[cfg(target_os = "linux")]
struct ShmSegment {
    addr: *mut libc::c_void,
    size: usize,
    seg_id: u32,
    width: u16,
    height: u16,
}

#[cfg(target_os = "linux")]
// Safety: ShmSegment is private to X11CaptureState and only read/written behind `&mut self`
// (never dereferenced through shared `&self` references across threads).
unsafe impl Send for ShmSegment {}
#[cfg(target_os = "linux")]
unsafe impl Sync for ShmSegment {}

#[cfg(target_os = "linux")]
impl ShmSegment {
    fn create(
        conn: &x11rb::rust_connection::RustConnection,
        width: u16,
        height: u16,
    ) -> Option<Self> {
        use x11rb::connection::Connection;
        use x11rb::protocol::shm::ConnectionExt as _;

        let size = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if size == 0 {
            return None;
        }
        // SAFETY: POSIX SysV IPC shared memory allocation of `size` bytes.
        let shm_id = unsafe { libc::shmget(libc::IPC_PRIVATE, size, libc::IPC_CREAT | 0o600) };
        if shm_id < 0 {
            return None;
        }
        // SAFETY: Attach freshly created SysV segment with default read/write mapping.
        let addr = unsafe { libc::shmat(shm_id, std::ptr::null(), 0) };
        if addr == (-1isize) as *mut libc::c_void || addr.is_null() {
            unsafe {
                libc::shmctl(shm_id, libc::IPC_RMID, std::ptr::null_mut());
            }
            return None;
        }
        let seg_id = match conn.generate_id() {
            Ok(id) => id,
            Err(_) => {
                unsafe {
                    libc::shmdt(addr);
                    libc::shmctl(shm_id, libc::IPC_RMID, std::ptr::null_mut());
                }
                return None;
            }
        };
        let attached = conn
            .shm_attach(seg_id, shm_id as u32, false)
            .ok()
            .and_then(|c| c.check().ok())
            .is_some();
        // Always mark IPC_RMID immediately after attach attempt so the kernel reclaims the
        // segment automatically on process exit or SIGKILL even if Drop never runs.
        unsafe {
            libc::shmctl(shm_id, libc::IPC_RMID, std::ptr::null_mut());
        }
        if !attached {
            unsafe {
                libc::shmdt(addr);
            }
            return None;
        }
        Some(Self {
            addr,
            size,
            seg_id,
            width,
            height,
        })
    }

    fn copy_bgra_into(&self, expected: usize, out: &mut Vec<u8>) {
        let len = expected.min(self.size);
        out.resize(len, 0);
        // SAFETY: `self.addr` is mapped for `self.size` bytes while `self` is alive.
        let src = unsafe { std::slice::from_raw_parts(self.addr as *const u8, len) };
        let (s_head, s_u32, s_tail) = unsafe { src.align_to::<u32>() };
        let (d_head, d_u32, d_tail) = unsafe { out.align_to_mut::<u32>() };
        if s_head.is_empty() && d_head.is_empty() && s_tail.is_empty() && d_tail.is_empty() {
            // Single-pass copy + opaque alpha (BGRX -> BGRA with A=0xFF on little-endian)
            // halves memory bandwidth vs copy followed by a second alpha-fix loop.
            const ALPHA_MASK: u32 = u32::from_le_bytes([0, 0, 0, 0xFF]);
            for (d, &s) in d_u32.iter_mut().zip(s_u32.iter()) {
                *d = s | ALPHA_MASK;
            }
        } else {
            out.copy_from_slice(src);
            for px in out.chunks_exact_mut(4) {
                px[3] = 255;
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ShmSegment {
    fn drop(&mut self) {
        if !self.addr.is_null() && self.addr != (-1isize) as *mut libc::c_void {
            // SAFETY: Detaches the SysV shared memory mapping acquired in `ShmSegment::create`.
            unsafe {
                libc::shmdt(self.addr);
            }
            self.addr = std::ptr::null_mut();
        }
    }
}

#[cfg(target_os = "linux")]
struct X11CaptureState {
    conn: x11rb::rust_connection::RustConnection,
    root: u32,
    damage_id: Option<u32>,
    has_damage: bool,
    has_shm: bool,
    shm: Option<ShmSegment>,
    first_frame: bool,
}

#[cfg(target_os = "linux")]
impl X11CaptureState {
    fn connect() -> Result<Self> {
        use x11rb::connection::Connection;
        use x11rb::protocol::damage::{ConnectionExt as _, ReportLevel};
        use x11rb::protocol::shm::ConnectionExt as _;

        let display_override = crate::workspace::active_xephyr_display()
            .or_else(|| std::env::var("FREEFALL_DISPLAY").ok().filter(|s| !s.trim().is_empty()));
        if display_override.is_none() && std::env::var_os("DISPLAY").is_none() {
            anyhow::bail!("no DISPLAY set for X11 capture");
        }
        let (conn, screen_num) = x11rb::connect(display_override.as_deref())?;
        let root = conn.setup().roots[screen_num].root;
        let has_shm = conn
            .shm_query_version()
            .ok()
            .and_then(|c| c.reply().ok())
            .is_some();
        let mut damage_id = None;
        let mut has_damage = false;
        if let Ok(ext) = conn.damage_query_version(1, 1) {
            if ext.reply().is_ok() {
                if let Ok(did) = conn.generate_id() {
                    if conn
                        .damage_create(did, root, ReportLevel::DELTA_RECTANGLES)
                        .is_ok()
                    {
                        let _ = conn.flush();
                        damage_id = Some(did);
                        has_damage = true;
                    }
                }
            }
        }
        Ok(Self {
            conn,
            root,
            damage_id,
            has_damage,
            has_shm,
            shm: None,
            first_frame: true,
        })
    }

    fn drain_damage_rect(&mut self) -> Option<[i32; 4]> {
        use x11rb::connection::Connection;
        use x11rb::protocol::damage::ConnectionExt as _;
        use x11rb::protocol::Event;

        if !self.has_damage {
            return None;
        }
        let did = self.damage_id?;
        let mut dirty: Option<[i32; 4]> = None;
        while let Ok(Some(ev)) = self.conn.poll_for_event() {
            if let Event::DamageNotify(d) = ev {
                let x = i32::from(d.area.x);
                let y = i32::from(d.area.y);
                let w = i32::from(d.area.width);
                let h = i32::from(d.area.height);
                if w > 0 && h > 0 {
                    dirty = Some(match dirty {
                        None => [x, y, w, h],
                        Some([ax, ay, aw, ah]) => {
                            let x0 = ax.min(x);
                            let y0 = ay.min(y);
                            let x1 = (ax + aw).max(x + w);
                            let y1 = (ay + ah).max(y + h);
                            [x0, y0, x1 - x0, y1 - y0]
                        }
                    });
                }
            }
        }
        if dirty.is_some() {
            let _ = self.conn.damage_subtract(did, 0u32, 0u32);
            let _ = self.conn.flush();
        }
        dirty
    }

    fn detach_shm(&mut self) {
        use x11rb::protocol::shm::ConnectionExt as _;
        if let Some(old) = self.shm.take() {
            let _ = self.conn.shm_detach(old.seg_id);
        }
    }

    fn try_grab_shm(
        &mut self,
        drawable: u32,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
        buf: &mut Vec<u8>,
    ) -> bool {
        use x11rb::protocol::shm::ConnectionExt as _;
        use x11rb::protocol::xproto::ImageFormat;

        if !self.has_shm {
            return false;
        }
        let needs_alloc = match self.shm.as_ref() {
            Some(seg) => seg.width != width || seg.height != height,
            None => true,
        };
        if needs_alloc {
            self.detach_shm();
            match ShmSegment::create(&self.conn, width, height) {
                Some(seg) => self.shm = Some(seg),
                None => {
                    self.has_shm = false;
                    return false;
                }
            }
        }
        let Some(seg) = self.shm.as_ref() else {
            return false;
        };
        let reply = self
            .conn
            .shm_get_image(
                drawable,
                x,
                y,
                width,
                height,
                !0,
                ImageFormat::Z_PIXMAP.into(),
                seg.seg_id,
                0,
            )
            .ok()
            .and_then(|c| c.reply().ok());
        let Some(reply) = reply else {
            self.detach_shm();
            self.has_shm = false;
            return false;
        };
        let expected = (width as usize) * (height as usize) * 4;
        if (reply.size as usize) < expected {
            return false;
        }
        seg.copy_bgra_into(expected, buf);
        true
    }

    fn grab_drawable(
        &mut self,
        drawable: u32,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
        mut recycled: Vec<u8>,
    ) -> Result<Vec<u8>> {
        use x11rb::protocol::xproto::{ConnectionExt as _, ImageFormat};

        if self.try_grab_shm(drawable, x, y, width, height, &mut recycled) {
            return Ok(recycled);
        }

        let reply = self
            .conn
            .get_image(ImageFormat::Z_PIXMAP, drawable, x, y, width, height, !0)?
            .reply()?;
        let mut data = reply.data;
        let expected = (width as usize) * (height as usize) * 4;
        if data.len() >= expected {
            // X11 ZPixmap 32-bit truecolor on little-endian is BGRX.
            data.truncate(expected);
            const ALPHA_MASK: u32 = u32::from_le_bytes([0, 0, 0, 0xFF]);
            let (head, body, tail) = unsafe { data.align_to_mut::<u32>() };
            if head.is_empty() && tail.is_empty() {
                for px in body.iter_mut() {
                    *px |= ALPHA_MASK;
                }
            } else {
                for px in data.chunks_exact_mut(4) {
                    px[3] = 255;
                }
            }
            Ok(data)
        } else {
            anyhow::bail!(
                "unexpected X11 GetImage byte count: got {}, expected {expected}",
                data.len()
            )
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for X11CaptureState {
    fn drop(&mut self) {
        self.detach_shm();
    }
}

pub struct LinuxCapturer {
    quality: u8,
    max_edge: Option<u32>,
    mock_size: Option<(u32, u32)>,
    recycled: Vec<Vec<u8>>,
    #[cfg(target_os = "linux")]
    x11: Option<X11CaptureState>,
}

impl Default for LinuxCapturer {
    fn default() -> Self {
        Self::new(72)
    }
}

impl LinuxCapturer {
    pub fn new(quality: u8) -> Self {
        Self::with_max_edge(quality, Some(1366))
    }

    pub fn with_max_edge(quality: u8, max_edge: Option<u32>) -> Self {
        Self {
            quality: quality.clamp(10, 100),
            max_edge,
            mock_size: None,
            recycled: Vec::new(),
            #[cfg(target_os = "linux")]
            x11: None,
        }
    }

    pub fn with_mock_size(mut self, width: u32, height: u32) -> Self {
        self.mock_size = Some((width.max(1), height.max(1)));
        self
    }

    pub fn max_edge(&self) -> Option<u32> {
        self.max_edge
    }

    pub fn quality(&self) -> u8 {
        self.quality
    }

    pub fn prepare_for_fresh_capture(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(st) = self.x11.as_mut() {
            st.first_frame = true;
        }
    }

    pub fn recycle_pixels(&mut self, buf: Vec<u8>) {
        if self.recycled.len() < 4 && buf.capacity() > 0 {
            self.recycled.push(buf);
        }
    }

    /// `LinuxCapturer::capture_raw_tick` already returns native-resolution pixels in `RawFrame`,
    /// so returning `Ok(None)` lets `runner.rs::refresh_native_frame` zero-copy move `raw.pixels`
    /// straight into `LastNativeFrame` and recycle the old buffer back into `self.recycled`.
    pub fn read_native_pixels(&mut self, _out: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    fn ensure_x11(&mut self) -> Result<&mut X11CaptureState> {
        if self.x11.is_none() {
            self.x11 = Some(X11CaptureState::connect()?);
        }
        Ok(self.x11.as_mut().unwrap())
    }

    pub fn capture_hwnd_raw(&mut self, wid: isize) -> Result<RawFrame> {
        #[cfg(target_os = "linux")]
        {
            use x11rb::protocol::xproto::ConnectionExt as _;

            let buf = self.recycled.pop().unwrap_or_default();
            let st = self.ensure_x11()?;
            let geom = st.conn.get_geometry(wid as u32)?.reply()?;
            let w = geom.width.max(1);
            let h = geom.height.max(1);
            let pixels = st.grab_drawable(wid as u32, 0, 0, w, h, buf)?;
            return Ok(RawFrame {
                width: u32::from(w),
                height: u32::from(h),
                format: PixelFormat::Bgra,
                pixels,
                display_id: 1,
                scale: crate::displays::env_scale_hint(),
                region: None,
                windows: None,
                os_changed_rect: None,
            });
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = wid;
            anyhow::bail!("Linux X11 capture only runs on Linux")
        }
    }
}

impl Capturer for LinuxCapturer {
    fn displays(&self) -> Result<Vec<DisplayInfo>> {
        cached_displays()
    }

    fn virtual_desktop(&self) -> Result<VirtualDesktopBounds> {
        Ok(virtual_desktop_bounds())
    }

    fn capture_raw_tick(
        &mut self,
        display_id: u32,
        target_app: Option<&str>,
    ) -> Result<CaptureTick> {
        if let Some((mw, mh)) = self.mock_size {
            let mut pixels = self.recycled.pop().unwrap_or_default();
            pixels.resize((mw as usize) * (mh as usize) * 4, 0);
            for (i, px) in pixels.chunks_exact_mut(4).enumerate() {
                px[0] = (i & 0xFF) as u8;
                px[1] = ((i >> 8) & 0xFF) as u8;
                px[2] = 64;
                px[3] = 255;
            }
            return Ok(CaptureTick::Frame(RawFrame {
                width: mw,
                height: mh,
                format: PixelFormat::Bgra,
                pixels,
                display_id,
                scale: 1.0,
                region: None,
                windows: None,
                os_changed_rect: None,
            }));
        }
        #[cfg(target_os = "linux")]
        {
            if crate::wayland::is_native_wayland_host() {
                let output_name = crate::displays::cached_display_details()
                    .ok()
                    .and_then(|details| {
                        details
                            .iter()
                            .find(|d| d.id == display_id)
                            .or_else(|| details.first())
                            .map(|d| d.device_name.clone())
                    });
                if let Ok(raw) =
                    crate::wayland::capture_wayland_raw(display_id, output_name.as_deref())
                {
                    return Ok(CaptureTick::Frame(raw));
                }
            }
            if let Some(target) = target_app {
                let wins = crate::window_find::list_visible_windows_cached(
                    std::time::Duration::from_millis(crate::window_find::VISIBLE_WINDOWS_TTL_MS),
                )?;
                let disps = cached_displays()?;
                let active_rect = disps
                    .iter()
                    .find(|d| d.id == display_id)
                    .map(crate::window_find::display_physical_rect);
                if let Some(win) = crate::window_find::match_target_window_preferring_display(
                    &wins,
                    target,
                    active_rect,
                    None,
                ) {
                    if let Ok(raw) = self.capture_hwnd_raw(win.id as isize) {
                        return Ok(CaptureTick::Frame(raw));
                    }
                }
            }
            let disps = cached_displays()?;
            let disp = disps
                .iter()
                .find(|d| d.id == display_id)
                .or_else(|| disps.first())
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("no Linux display found"))?;
            let x = disp.origin[0].round() as i16;
            let y = disp.origin[1].round() as i16;
            let w = (disp.width_pt * disp.scale).round().max(1.0) as u16;
            let h = (disp.height_pt * disp.scale).round().max(1.0) as u16;

            let buf = self.recycled.pop().unwrap_or_default();
            let st = self.ensure_x11()?;
            let dirty = if st.first_frame {
                st.first_frame = false;
                None
            } else if st.has_damage {
                match st.drain_damage_rect() {
                    Some(rect) => Some(rect),
                    None => {
                        if buf.capacity() > 0 {
                            self.recycled.push(buf);
                        }
                        return Ok(CaptureTick::Unchanged);
                    }
                }
            } else {
                None
            };
            let pixels = st.grab_drawable(st.root, x, y, w, h, buf)?;
            return Ok(CaptureTick::Frame(RawFrame {
                width: u32::from(w),
                height: u32::from(h),
                format: PixelFormat::Bgra,
                pixels,
                display_id: disp.id,
                scale: disp.scale,
                region: None,
                windows: None,
                os_changed_rect: dirty,
            }));
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (display_id, target_app);
            anyhow::bail!("Linux X11 capture only runs on Linux")
        }
    }

    fn capture_raw(&mut self, display_id: u32, target_app: Option<&str>) -> Result<RawFrame> {
        self.prepare_for_fresh_capture();
        match self.capture_raw_tick(display_id, target_app)? {
            CaptureTick::Frame(raw) => Ok(raw),
            CaptureTick::Unchanged => anyhow::bail!("unexpected Unchanged on fresh capture"),
        }
    }

    fn capture(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CapturedFrame> {
        let mut raw = self.capture_raw(display_id, target_app)?;
        let mut scaled = Vec::new();
        let (buf, width, height) =
            match downscale_4ch_max_edge(
                &raw.pixels,
                raw.width,
                raw.height,
                self.max_edge.unwrap_or(0),
                &mut scaled,
            ) {
                Some((sw, sh)) => (scaled.as_mut_slice(), sw, sh),
                None => (raw.pixels.as_mut_slice(), raw.width, raw.height),
            };
        if raw.format == PixelFormat::Bgra {
            bgra_to_rgba_in_place(buf);
        }
        let jpeg = encode_jpeg_rgba(buf, width, height, self.quality)?;
        Ok(CapturedFrame {
            width,
            height,
            rgba: buf.to_vec(),
            jpeg,
            display_id: raw.display_id,
            scale: raw.scale,
            region: raw.region,
            windows: raw.windows,
        })
    }
}

pub fn capture_gdi_region_raw(
    display_id: u32,
    scale: f64,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
) -> Result<RawFrame> {
    #[cfg(target_os = "linux")]
    {
        let mut st = X11CaptureState::connect()?;
        let w = width.clamp(1, u16::MAX as u32) as u16;
        let h = height.clamp(1, u16::MAX as u32) as u16;
        let pixels = st.grab_drawable(
            st.root,
            left.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            top.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            w,
            h,
            Vec::new(),
        )?;
        return Ok(RawFrame {
            width: u32::from(w),
            height: u32::from(h),
            format: PixelFormat::Bgra,
            pixels,
            display_id,
            scale,
            region: Some([left, top, i32::from(w), i32::from(h)]),
            windows: None,
            os_changed_rect: None,
        });
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (display_id, scale, left, top, width, height);
        anyhow::bail!("Linux X11 region capture only runs on Linux")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_capture_recycles_buffer_and_downscales_aligned() {
        let mut cap = LinuxCapturer::new(72).with_mock_size(320, 200);
        let raw = cap.capture_raw(1, None).unwrap();
        assert_eq!((raw.width, raw.height), (320, 200));
        assert_eq!(raw.pixels.len(), 320 * 200 * 4);
        assert_eq!(raw.pixels[3], 255);
        // Native pixels are already inside `raw.pixels`; zero-copy move path returns None.
        let mut native = Vec::new();
        assert_eq!(cap.read_native_pixels(&mut native).unwrap(), None);

        let mut scaled = Vec::new();
        let (sw, sh) = downscale_4ch_max_edge(&raw.pixels, 320, 200, 160, &mut scaled).unwrap();
        assert_eq!((sw, sh), (160, 100));
        assert_eq!(scaled.len(), 160 * 100 * 4);
        assert_eq!(scaled[3], 255);

        cap.recycle_pixels(raw.pixels);
        assert_eq!(cap.recycled.len(), 1);
    }
}
