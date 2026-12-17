use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::Result;
use freefall_core::ocr_index::OcrIndex;
use freefall_core::protocol::{OcrLine, OcrWord};

#[derive(Debug, Clone)]
struct OcrJob {
    full_size: [i32; 2],
    patch_rect: Option<[i32; 4]>,
    width: u32,
    height: u32,
    is_bgra: bool,
    pixels: Vec<u8>,
}

/// Asynchronous dirty-rect Windows Offline OCR worker with a 1-slot latest-only queue.
pub struct OcrWorker {
    index: Arc<Mutex<OcrIndex>>,
    slot: Arc<(Mutex<Option<OcrJob>>, Condvar)>,
    stop: Arc<AtomicBool>,
}

impl Default for OcrWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl OcrWorker {
    pub fn new() -> Self {
        let index = Arc::new(Mutex::new(OcrIndex::new()));
        let slot: Arc<(Mutex<Option<OcrJob>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let idx_bg = Arc::clone(&index);
        let slot_bg = Arc::clone(&slot);
        let stop_bg = Arc::clone(&stop);
        let _ = std::thread::Builder::new()
            .name("freefall-ocr-bg".into())
            .spawn(move || {
                let _ = crate::thread_priority::set_background_priority();
                #[cfg(windows)]
                {
                    let _ = with_ocr_engine(|_| Ok(()));
                }
                loop {
                let job = {
                    let (lock, cv) = &*slot_bg;
                    let mut guard = lock.lock().unwrap();
                    while guard.is_none() && !stop_bg.load(Ordering::Relaxed) {
                        guard = cv.wait(guard).unwrap();
                    }
                    if stop_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    guard.take()
                };
                if let Some(j) = job {
                    if let Ok(lines) =
                        recognize_pixels(&j.pixels, j.width, j.height, j.is_bgra)
                    {
                        let mut idx = idx_bg.lock().unwrap();
                        if let Some(rect) = j.patch_rect {
                            idx.merge_patch(j.full_size, rect, lines);
                        } else {
                            idx.update_full(j.full_size, lines);
                        }
                    }
                }
                }
            });

        Self { index, slot, stop }
    }

    pub fn index(&self) -> Arc<Mutex<OcrIndex>> {
        Arc::clone(&self.index)
    }

    /// Submit a full-frame or dirty-rect OCR update without blocking the capture thread.
    pub fn submit_frame(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
        is_bgra: bool,
        changed_rect: Option<[i32; 4]>,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize) * (height as usize) * 4;
        if pixels.len() < expected {
            return;
        }
        let w_i = width as i32;
        let h_i = height as i32;
        let (patch_rect, pw, ph, patch_pixels) = if let Some([rx, ry, rw, rh]) = changed_rect {
            let area = (rw.max(0) as i64) * (rh.max(0) as i64);
            let full_area = (w_i as i64) * (h_i as i64);
            // If the dirty area covers < 60% of the screen AND we already have an index, OCR only the padded patch.
            let has_index = !self.index.lock().unwrap().is_empty();
            if has_index && area > 0 && area * 10 < full_area * 6 {
                let x0 = (rx - 12).clamp(0, w_i - 1);
                let y0 = (ry - 12).clamp(0, h_i - 1);
                let x1 = (rx + rw + 12).clamp(x0 + 1, w_i);
                let y1 = (ry + rh + 12).clamp(y0 + 1, h_i);
                let pw = (x1 - x0) as u32;
                let ph = (y1 - y0) as u32;
                let crop = crop_4ch(pixels, width, height, x0 as u32, y0 as u32, pw, ph);
                (Some([x0, y0, pw as i32, ph as i32]), pw, ph, crop)
            } else {
                (None, width, height, pixels[..expected].to_vec())
            }
        } else {
            (None, width, height, pixels[..expected].to_vec())
        };

        let job = OcrJob {
            full_size: [w_i, h_i],
            patch_rect,
            width: pw,
            height: ph,
            is_bgra,
            pixels: patch_pixels,
        };
        let (lock, cv) = &*self.slot;
        *lock.lock().unwrap() = Some(job);
        cv.notify_one();
    }

    pub fn query(
        &self,
        needle: Option<&str>,
        rect: Option<[i32; 4]>,
        fallback_frame: Option<(&[u8], u32, u32, bool)>,
    ) -> Result<(Option<[i32; 2]>, Vec<OcrLine>, f64)> {
        let t0 = Instant::now();
        if rect.is_none() {
            let idx = self.index.lock().unwrap();
            if !idx.is_empty() {
                let lines = match needle {
                    Some(q) => idx.find(q),
                    None => idx.lines.clone(),
                };
                return Ok((
                    Some(idx.frame_size),
                    lines,
                    t0.elapsed().as_secs_f64() * 1000.0,
                ));
            }
        }
        if let Some((pixels, width, height, is_bgra)) = fallback_frame {
            if let Some([rx, ry, rw, rh]) = rect {
                let x0 = rx.clamp(0, (width as i32).saturating_sub(1)) as u32;
                let y0 = ry.clamp(0, (height as i32).saturating_sub(1)) as u32;
                let pw = (rw.max(1) as u32).min(width.saturating_sub(x0)).max(1);
                let ph = (rh.max(1) as u32).min(height.saturating_sub(y0)).max(1);
                let crop = crop_4ch(pixels, width, height, x0, y0, pw, ph);
                let mut lines = recognize_pixels(&crop, pw, ph, is_bgra)?;
                for l in &mut lines {
                    l.x += x0 as i32;
                    l.y += y0 as i32;
                    for word in &mut l.words {
                        word.x += x0 as i32;
                        word.y += y0 as i32;
                    }
                }
                if let Some(q) = needle {
                    let ql = q.trim().to_ascii_lowercase();
                    if !ql.is_empty() {
                        lines.retain(|l| l.text.to_ascii_lowercase().contains(&ql));
                    }
                }
                return Ok((
                    Some([width as i32, height as i32]),
                    lines,
                    t0.elapsed().as_secs_f64() * 1000.0,
                ));
            }
            let lines = recognize_pixels(pixels, width, height, is_bgra)?;
            {
                let mut idx = self.index.lock().unwrap();
                idx.update_full([width as i32, height as i32], lines.clone());
            }
            let filtered = match needle {
                Some(q) if !q.trim().is_empty() => {
                    let ql = q.trim().to_ascii_lowercase();
                    lines
                        .into_iter()
                        .filter(|l| l.text.to_ascii_lowercase().contains(&ql))
                        .collect()
                }
                _ => lines,
            };
            return Ok((
                Some([width as i32, height as i32]),
                filtered,
                t0.elapsed().as_secs_f64() * 1000.0,
            ));
        }

        let idx = self.index.lock().unwrap();
        let lines = match needle {
            Some(q) => idx.find(q),
            None => idx.lines.clone(),
        };
        Ok((
            (idx.frame_size != [0, 0]).then_some(idx.frame_size),
            lines,
            t0.elapsed().as_secs_f64() * 1000.0,
        ))
    }

    pub fn contains_text(&self, needle: &str) -> bool {
        !self.index.lock().unwrap().find(needle).is_empty()
    }
}

impl Drop for OcrWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.slot.1.notify_all();
    }
}

fn crop_4ch(
    pixels: &[u8],
    src_w: u32,
    src_h: u32,
    x0: u32,
    y0: u32,
    crop_w: u32,
    crop_h: u32,
) -> Vec<u8> {
    let cw = crop_w.min(src_w.saturating_sub(x0)) as usize;
    let ch = crop_h.min(src_h.saturating_sub(y0)) as usize;
    let stride = (src_w as usize) * 4;
    let row_bytes = cw * 4;
    let mut out = vec![0u8; row_bytes * ch];
    for row in 0..ch {
        let src_off = ((y0 as usize) + row) * stride + (x0 as usize) * 4;
        let dst_off = row * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&pixels[src_off..src_off + row_bytes]);
    }
    out
}

/// One `OcrEngine` per thread, created on first use. Building it costs a WinRT
/// activation plus the user-profile language lookup, and the OCR worker thread
/// as well as the blocking-pool threads call this repeatedly.
#[cfg(windows)]
fn with_ocr_engine<T>(
    job: impl FnOnce(&windows::Media::Ocr::OcrEngine) -> Result<T>,
) -> Result<T> {
    use windows::Media::Ocr::OcrEngine;
    thread_local! {
        static ENGINE: std::cell::RefCell<Option<OcrEngine>> = const { std::cell::RefCell::new(None) };
    }
    ENGINE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(OcrEngine::TryCreateFromUserProfileLanguages()?);
        }
        match slot.as_ref() {
            Some(engine) => job(engine),
            None => anyhow::bail!("OCR engine unavailable"),
        }
    })
}

/// Native Windows Offline OCR via `Windows.Media.Ocr.OcrEngine`.
#[cfg(windows)]
pub fn recognize_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
) -> Result<Vec<OcrLine>> {
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Storage::Streams::{DataWriter, InMemoryRandomAccessStream};

    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    anyhow::ensure!(
        pixels.len() >= expected && width > 0 && height > 0,
        "invalid OCR buffer size"
    );

    let fmt = if is_bgra {
        BitmapPixelFormat::Bgra8
    } else {
        BitmapPixelFormat::Rgba8
    };
    let stream = InMemoryRandomAccessStream::new()?;
    let writer = DataWriter::CreateDataWriter(&stream)?;
    writer.WriteBytes(&pixels[..expected])?;
    let buf = writer.DetachBuffer()?;
    let bitmap = SoftwareBitmap::CreateCopyFromBuffer(&buf, fmt, width as i32, height as i32)?;

    let result = with_ocr_engine(|engine| Ok(engine.RecognizeAsync(&bitmap)?.get()?))?;
    let win_lines = result.Lines()?;
    let count = win_lines.Size()?;
    let mut out = Vec::with_capacity(count as usize);

    for i in 0..count {
        let line = win_lines.GetAt(i)?;
        let text = line.Text()?.to_string();
        if text.trim().is_empty() {
            continue;
        }
        let words = line.Words()?;
        let wcount = words.Size()?;
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        let mut line_words = Vec::with_capacity(wcount as usize);
        for j in 0..wcount {
            let word = words.GetAt(j)?;
            let r = word.BoundingRect()?;
            min_x = min_x.min(r.X);
            min_y = min_y.min(r.Y);
            max_x = max_x.max(r.X + r.Width);
            max_y = max_y.max(r.Y + r.Height);
            let word_text = word.Text()?.to_string();
            if !word_text.trim().is_empty() {
                line_words.push(OcrWord {
                    text: word_text.trim().to_string(),
                    x: r.X.floor() as i32,
                    y: r.Y.floor() as i32,
                    w: r.Width.ceil().max(1.0) as i32,
                    h: r.Height.ceil().max(1.0) as i32,
                });
            }
        }
        if min_x < max_x && min_y < max_y {
            out.push(OcrLine {
                text,
                x: min_x.floor() as i32,
                y: min_y.floor() as i32,
                w: (max_x - min_x).ceil().max(1.0) as i32,
                h: (max_y - min_y).ceil().max(1.0) as i32,
                words: line_words,
            });
        }
    }
    Ok(out)
}

#[cfg(not(windows))]
pub fn recognize_pixels(
    _pixels: &[u8],
    _width: u32,
    _height: u32,
    _is_bgra: bool,
) -> Result<Vec<OcrLine>> {
    Ok(Vec::new())
}
