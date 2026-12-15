use anyhow::Result;
use freefall_core::mapping::VirtualDesktopBounds;
use freefall_core::protocol::DisplayInfo;
use freefall_core::traits::{CapturedFrame, Capturer};
use jpeg_encoder::{ColorType, Encoder};

use crate::displays::{enumerate_displays, virtual_desktop_bounds};
#[cfg(windows)]
use crate::window_find::{list_visible_windows, match_target_window};

pub fn encode_jpeg_rgba(rgba: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    anyhow::ensure!(
        rgba.len() >= expected && width > 0 && height > 0,
        "invalid RGBA buffer for {}x{}: {} bytes",
        width,
        height,
        rgba.len()
    );
    let mut out = Vec::with_capacity((width as usize * height as usize) / 4);
    let enc = Encoder::new(&mut out, quality.clamp(10, 100));
    enc.encode(rgba, width as u16, height as u16, ColorType::Rgba)?;
    Ok(out)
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
    #[cfg(windows)]
    dxgi: Option<DxgiState>,
}

impl Default for WinCapturer {
    fn default() -> Self {
        Self::new(72)
    }
}

impl WinCapturer {
    pub fn new(quality: u8) -> Self {
        Self {
            quality,
            #[cfg(windows)]
            dxgi: None,
        }
    }
}

impl Capturer for WinCapturer {
    fn displays(&self) -> Result<Vec<DisplayInfo>> {
        enumerate_displays()
    }

    fn virtual_desktop(&self) -> Result<VirtualDesktopBounds> {
        Ok(virtual_desktop_bounds())
    }

    fn capture(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CapturedFrame> {
        #[cfg(windows)]
        {
            if let Some(target) = target_app {
                let windows = list_visible_windows()?;
                if let Some(win) = match_target_window(&windows, target) {
                    if let Ok(mut frame) = capture_hwnd_print_window(win.id, win.rect, self.quality) {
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
                match dxgi.capture_frame(self.quality) {
                    Ok(mut frame) => {
                        frame.display_id = display_id;
                        return Ok(frame);
                    }
                    Err(_) => {
                        self.dxgi = DxgiState::init(output_idx).ok();
                        if let Some(reinit) = self.dxgi.as_mut() {
                            if let Ok(mut frame) = reinit.capture_frame(self.quality) {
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
            return capture_gdi_region(display_id, d.scale, left, top, width, height, self.quality);
        }

        #[cfg(not(windows))]
        {
            let _ = target_app;
            let w = 320u32;
            let h = 240u32;
            let rgba = vec![32u8; (w as usize) * (h as usize) * 4];
            let jpeg = encode_jpeg_rgba(&rgba, w, h, self.quality)?;
            Ok(CapturedFrame {
                width: w,
                height: h,
                rgba,
                jpeg,
                display_id,
                scale: 1.0,
                region: None,
                windows: None,
            })
        }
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
    last_rgba: Vec<u8>,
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
                last_rgba: Vec::new(),
            })
        }
    }

    fn capture_frame(&mut self, quality: u8) -> Result<CapturedFrame> {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Resource, ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE,
            D3D11_MAP_READ, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        };
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO};

        unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res = None;
            match self.dupl.AcquireNextFrame(16, &mut info, &mut res) {
                Ok(()) => {}
                Err(err) if err.code() == DXGI_ERROR_WAIT_TIMEOUT && !self.last_rgba.is_empty() => {
                    let jpeg = encode_jpeg_rgba(&self.last_rgba, self.width, self.height, quality)?;
                    return Ok(CapturedFrame {
                        width: self.width,
                        height: self.height,
                        rgba: self.last_rgba.clone(),
                        jpeg,
                        display_id: self.output_idx + 1,
                        scale: 1.0,
                        region: None,
                        windows: None,
                    });
                }
                Err(err) => return Err(err.into()),
            }

            let copy_res = (|| -> Result<Vec<u8>> {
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
                let mut rgba = vec![0u8; row_bytes * (self.height as usize)];
                let base = mapped.pData as *const u8;
                for y in 0..self.height as usize {
                    let src = std::slice::from_raw_parts(
                        base.add(y * (mapped.RowPitch as usize)),
                        row_bytes,
                    );
                    let dst = &mut rgba[y * row_bytes..(y + 1) * row_bytes];
                    dst.copy_from_slice(src);
                    bgra_to_rgba_in_place(dst);
                }
                self.context.Unmap(&dst_res, 0);
                Ok(rgba)
            })();

            let _ = self.dupl.ReleaseFrame();
            let rgba = copy_res?;
            self.last_rgba = rgba.clone();
            let jpeg = encode_jpeg_rgba(&rgba, self.width, self.height, quality)?;
            Ok(CapturedFrame {
                width: self.width,
                height: self.height,
                rgba,
                jpeg,
                display_id: self.output_idx + 1,
                scale: 1.0,
                region: None,
                windows: None,
            })
        }
    }
}

#[cfg(windows)]
pub fn capture_hwnd_print_window(
    hwnd_id: u64,
    rect: [i32; 4],
    quality: u8,
) -> Result<CapturedFrame> {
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
        let mut rgba = Vec::new();
        if ok && !bits.is_null() {
            let slice = std::slice::from_raw_parts(bits as *const u8, byte_len);
            rgba = slice.to_vec();
            bgra_to_rgba_in_place(&mut rgba);
        }
        SelectObject(mem_dc, old);
        let _ = DeleteObject(hbmp);
        let _ = DeleteDC(mem_dc);
        ReleaseDC(HWND::default(), screen_dc);
        anyhow::ensure!(ok && !rgba.is_empty(), "PrintWindow failed for HWND {hwnd_id}");

        let jpeg = encode_jpeg_rgba(&rgba, width, height, quality)?;
        Ok(CapturedFrame {
            width,
            height,
            rgba,
            jpeg,
            display_id: 1,
            scale: 1.0,
            region: Some(rect),
            windows: Some(vec![rect]),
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
        let mut rgba = Vec::new();
        if ok && !bits.is_null() {
            let slice = std::slice::from_raw_parts(bits as *const u8, byte_len);
            rgba = slice.to_vec();
            bgra_to_rgba_in_place(&mut rgba);
        }
        SelectObject(mem_dc, old);
        let _ = DeleteObject(hbmp);
        let _ = DeleteDC(mem_dc);
        ReleaseDC(HWND::default(), screen_dc);
        anyhow::ensure!(ok && !rgba.is_empty(), "BitBlt capture failed");

        let jpeg = encode_jpeg_rgba(&rgba, width, height, quality)?;
        Ok(CapturedFrame {
            width,
            height,
            rgba,
            jpeg,
            display_id,
            scale,
            region: None,
            windows: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_rgba_buffer_to_valid_jpeg_magic() {
        let mut rgba = vec![0u8; 64 * 48 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
            px[3] = 255;
        }
        let jpg = encode_jpeg_rgba(&rgba, 64, 48, 75).unwrap();
        assert!(jpg.starts_with(b"\xff\xd8"));
        assert!(jpg.ends_with(b"\xff\xd9"));
    }

    #[test]
    fn swaps_bgra_to_rgba_in_place() {
        let mut px = vec![10, 20, 30, 0];
        bgra_to_rgba_in_place(&mut px);
        assert_eq!(px, vec![30, 20, 10, 255]);
    }
}
