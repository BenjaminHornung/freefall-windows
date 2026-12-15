use anyhow::Result;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{CapturedFrame, Capturer, PixelFormat, RawFrame};
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

use crate::displays::{enumerate_displays, virtual_desktop_bounds};
#[cfg(windows)]
use crate::window_find::{list_visible_windows, match_target_window};

pub fn encode_jpeg_append(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    quality: u8,
    out: &mut Vec<u8>,
) -> Result<()> {
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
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

pub fn downscale_4ch_max_edge(
    pixels: &[u8],
    width: u32,
    height: u32,
    max_edge: u32,
    out: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    let long_edge = width.max(height);
    if max_edge == 0 || width == 0 || height == 0 || long_edge <= max_edge {
        return None;
    }
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if pixels.len() < expected {
        return None;
    }
    let scale = (max_edge as f64) / (long_edge as f64);
    let new_w = ((width as f64 * scale).round() as u32).max(1);
    let new_h = ((height as f64 * scale).round() as u32).max(1);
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

#[inline]
pub fn bgra_to_rgba_in_place(pixels: &mut [u8]) {
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
        chunk[3] = 255;
    }
}

pub struct WinCapturer {
    quality: u8,
    max_edge: Option<u32>,
    #[cfg(windows)]
    dxgi: Option<DxgiState>,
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
}

impl Capturer for WinCapturer {
    fn displays(&self) -> Result<Vec<DisplayInfo>> {
        enumerate_displays()
    }

    fn virtual_desktop(&self) -> Result<VirtualDesktopBounds> {
        Ok(virtual_desktop_bounds())
    }

    fn capture_raw(&mut self, display_id: u32, target_app: Option<&str>) -> Result<RawFrame> {
        #[cfg(windows)]
        {
            if let Some(target) = target_app {
                let windows = list_visible_windows()?;
                if let Some(win) = match_target_window(&windows, target) {
                    if let Ok(mut frame) = capture_hwnd_print_window_raw(win.id, win.rect) {
                        frame.display_id = display_id;
                        return Ok(frame);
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
                match dxgi.capture_raw_bgra() {
                    Ok(mut frame) => {
                        frame.display_id = display_id;
                        return Ok(frame);
                    }
                    Err(_) => {
                        self.dxgi = DxgiState::init(output_idx).ok();
                        if let Some(reinit) = self.dxgi.as_mut() {
                            if let Ok(mut frame) = reinit.capture_raw_bgra() {
                                frame.display_id = display_id;
                                return Ok(frame);
                            }
                        }
                    }
                }
            }

            let displays = enumerate_displays()?;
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
            return capture_gdi_region_raw(display_id, d.scale, left, top, width, height);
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
struct DxgiState {
    output_idx: u32,
    device: windows::Win32::Graphics::Direct3D11::ID3D11Device,
    context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
    dupl: windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication,
    staging: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    width: u32,
    height: u32,
    last_bgra: Vec<u8>,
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
            let adapter1 = factory.EnumAdapters1(0)?;
            let adapter: IDXGIAdapter = adapter1.cast()?;
            let output = adapter1.EnumOutputs(output_idx)?;
            let desc = output.GetDesc()?;
            let width = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left).max(1) as u32;
            let height = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top).max(1) as u32;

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
                width,
                height,
                last_bgra: Vec::new(),
            })
        }
    }

    fn capture_raw_bgra(&mut self) -> Result<RawFrame> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Resource, ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE,
            D3D11_MAP_READ, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        };
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO};

        unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res = None;
            let timeout_ms = if self.last_bgra.is_empty() { 16 } else { 0 };
            match self.dupl.AcquireNextFrame(timeout_ms, &mut info, &mut res) {
                Ok(()) => {
                    if info.AccumulatedFrames == 0
                        && info.TotalMetadataBufferSize == 0
                        && !self.last_bgra.is_empty()
                    {
                        let _ = self.dupl.ReleaseFrame();
                        return Ok(RawFrame {
                            width: self.width,
                            height: self.height,
                            format: PixelFormat::Bgra,
                            pixels: self.last_bgra.clone(),
                            display_id: self.output_idx + 1,
                            scale: 1.0,
                            region: None,
                            windows: None,
                        });
                    }
                }
                Err(err) if err.code() == DXGI_ERROR_WAIT_TIMEOUT && !self.last_bgra.is_empty() => {
                    return Ok(RawFrame {
                        width: self.width,
                        height: self.height,
                        format: PixelFormat::Bgra,
                        pixels: self.last_bgra.clone(),
                        display_id: self.output_idx + 1,
                        scale: 1.0,
                        region: None,
                        windows: None,
                    });
                }
                Err(err) => return Err(err.into()),
            }

            let copy_res = (|| -> Result<()> {
                let res = res.ok_or_else(|| anyhow::anyhow!("empty DXGI resource"))?;
                let gpu_tex: ID3D11Texture2D = res.cast()?;
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                gpu_tex.GetDesc(&mut desc);
                if self.staging.is_none() || self.width != desc.Width || self.height != desc.Height {
                    let mut sdesc = desc;
                    sdesc.Usage = D3D11_USAGE_STAGING;
                    sdesc.BindFlags = 0;
                    sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                    sdesc.MiscFlags = 0;
                    let mut st = None;
                    self.device.CreateTexture2D(&sdesc, None, Some(&mut st))?;
                    self.staging = st;
                    self.width = desc.Width;
                    self.height = desc.Height;
                }
                let staging = self.staging.as_ref().unwrap();
                let dst_res: ID3D11Resource = staging.cast()?;
                let src_res: ID3D11Resource = gpu_tex.cast()?;
                self.context.CopyResource(&dst_res, &src_res);

                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context.Map(&dst_res, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
                let row_bytes = (self.width as usize) * 4;
                let total_bytes = row_bytes * (self.height as usize);
                self.last_bgra.resize(total_bytes, 0);
                let base = mapped.pData as *const u8;
                if mapped.RowPitch as usize == row_bytes {
                    let src = std::slice::from_raw_parts(base, total_bytes);
                    self.last_bgra.copy_from_slice(src);
                } else {
                    for y in 0..self.height as usize {
                        let src = std::slice::from_raw_parts(
                            base.add(y * (mapped.RowPitch as usize)),
                            row_bytes,
                        );
                        self.last_bgra[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
                    }
                }
                self.context.Unmap(&dst_res, 0);
                Ok(())
            })();

            let _ = self.dupl.ReleaseFrame();
            copy_res?;
            Ok(RawFrame {
                width: self.width,
                height: self.height,
                format: PixelFormat::Bgra,
                pixels: self.last_bgra.clone(),
                display_id: self.output_idx + 1,
                scale: 1.0,
                region: None,
                windows: None,
            })
        }
    }
}

#[cfg(windows)]
pub fn capture_hwnd_print_window_raw(hwnd_id: u64, rect: [i32; 4]) -> Result<RawFrame> {
    use std::mem::size_of;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
        SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};

    let width = rect[2].max(1) as u32;
    let height = rect[3].max(1) as u32;
    let hwnd = HWND(hwnd_id as usize as *mut core::ffi::c_void);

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
        // PW_RENDERFULLCONTENT = 2 captures DirectComposition / Chromium / Electron / Edge
        let ok = PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(2)).as_bool();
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
        anyhow::ensure!(ok && !bgra.is_empty(), "PrintWindow failed for HWND {hwnd_id}");

        Ok(RawFrame {
            width,
            height,
            format: PixelFormat::Bgra,
            pixels: bgra,
            display_id: 1,
            scale: 1.0,
            region: Some(rect),
            windows: Some(vec![rect]),
        })
    }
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
    fn swaps_bgra_to_rgba_in_place() {
        let mut px = vec![10, 20, 30, 0];
        bgra_to_rgba_in_place(&mut px);
        assert_eq!(px, vec![30, 20, 10, 255]);
    }
}
