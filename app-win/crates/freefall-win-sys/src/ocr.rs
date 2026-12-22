use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::Result;
use freefall_core::ocr_index::{scale_ocr_lines_to_space, OcrIndex};
use freefall_core::protocol::{OcrLine, OcrWord};

#[derive(Debug, Clone)]
struct OcrJob {
    full_size: [i32; 2],
    patch_rect: Option<[i32; 4]>,
    width: u32,
    height: u32,
    is_bgra: bool,
    pixels: Vec<u8>,
    frame_seq: u64,
    epoch: u64,
}

fn process_ocr_job(
    index: &Mutex<OcrIndex>,
    clear_epoch: &AtomicU64,
    job: OcrJob,
    recognize: impl FnOnce(&[u8], u32, u32, bool) -> Result<Vec<OcrLine>>,
) -> bool {
    if clear_epoch.load(Ordering::Acquire) != job.epoch {
        return false;
    }
    let Ok(lines) = recognize(&job.pixels, job.width, job.height, job.is_bgra) else {
        return false;
    };
    let mut idx = index.lock().unwrap();
    if clear_epoch.load(Ordering::Acquire) != job.epoch {
        return false;
    }
    if let Some(rect) = job.patch_rect {
        idx.replace_region(job.frame_seq, job.full_size, rect, lines);
    } else {
        idx.replace_all(job.frame_seq, job.full_size, lines);
    }
    true
}

/// Asynchronous dirty-rect Windows Offline OCR worker with a 1-slot latest-only queue.
pub struct OcrWorker {
    index: Arc<Mutex<OcrIndex>>,
    slot: Arc<(Mutex<Option<OcrJob>>, Condvar)>,
    stop: Arc<AtomicBool>,
    clear_epoch: Arc<AtomicU64>,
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
        let clear_epoch = Arc::new(AtomicU64::new(0));

        let idx_bg = Arc::clone(&index);
        let slot_bg = Arc::clone(&slot);
        let stop_bg = Arc::clone(&stop);
        let epoch_bg = Arc::clone(&clear_epoch);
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
                    process_ocr_job(&idx_bg, &epoch_bg, j, recognize_pixels);
                }
                }
            });

        Self {
            index,
            slot,
            stop,
            clear_epoch,
        }
    }

    pub fn index(&self) -> Arc<Mutex<OcrIndex>> {
        Arc::clone(&self.index)
    }

    /// Pixel dimensions of the frame currently indexed by OCR, if any.
    pub fn frame_size(&self) -> Option<[i32; 2]> {
        let idx = self.index.lock().unwrap();
        (idx.frame_size[0] > 0 && idx.frame_size[1] > 0).then_some(idx.frame_size)
    }

    /// Monotonic frame sequence of the latest completed OCR index update.
    pub fn indexed_seq(&self) -> u64 {
        self.index.lock().unwrap().indexed_seq()
    }

    /// Drop any queued OCR job and the currently indexed text.
    pub fn clear(&self) {
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        let (lock, _) = &*self.slot;
        let mut slot = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = None;
        drop(slot);
        let mut index = self
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        index.clear();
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
        self.submit_frame_with_seq(pixels, width, height, is_bgra, changed_rect, 0);
    }

    /// Submit a full-frame or dirty-rect OCR update stamped with its capture
    /// frame sequence so `OcrIndex::indexed_seq` tracks actual frame progress.
    pub fn submit_frame_with_seq(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
        is_bgra: bool,
        changed_rect: Option<[i32; 4]>,
        frame_seq: u64,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize) * (height as usize) * 4;
        if pixels.len() < expected {
            return;
        }
        let submit_epoch = self.clear_epoch.load(Ordering::Acquire);
        let w_i = width as i32;
        let h_i = height as i32;
        let full_size = [w_i, h_i];
        let incoming_patch = {
            let idx = self.index.lock().unwrap();
            plan_ocr_patch(idx.is_empty(), idx.frame_size, full_size, changed_rect)
        };

        let (lock, cv) = &*self.slot;
        let (mut merged_patch, mut buf) = {
            let mut slot = lock.lock().unwrap();
            if self.clear_epoch.load(Ordering::Acquire) != submit_epoch {
                return;
            }
            // Take any unstarted pending job so pixel copying/cropping happens
            // outside the slot lock without blocking clear() or the OCR worker.
            match slot.take() {
                Some(pending) => {
                    let merged = if pending.full_size == full_size {
                        merge_dirty_patch_rects(pending.patch_rect, incoming_patch, full_size)
                    } else {
                        incoming_patch
                    };
                    (merged, pending.pixels)
                }
                None => (incoming_patch, Vec::new()),
            }
        };

        loop {
            let (patch_rect, pw, ph) = if let Some(rect) = merged_patch {
                let [x0, y0, pw_i, ph_i] = rect;
                let pw = pw_i.max(0) as u32;
                let ph = ph_i.max(0) as u32;
                crop_4ch_into(
                    pixels,
                    width,
                    height,
                    [x0.max(0) as u32, y0.max(0) as u32, pw, ph],
                    &mut buf,
                );
                (Some(rect), pw, ph)
            } else {
                buf.clear();
                buf.extend_from_slice(&pixels[..expected]);
                (None, width, height)
            };

            let mut slot = lock.lock().unwrap();
            if self.clear_epoch.load(Ordering::Acquire) != submit_epoch {
                return;
            }
            if let Some(existing) = slot.as_ref() {
                if existing.full_size == full_size {
                    let combined =
                        merge_dirty_patch_rects(existing.patch_rect, patch_rect, full_size);
                    if combined != patch_rect {
                        let existing = slot.take().unwrap();
                        merged_patch = combined;
                        if existing.pixels.capacity() > buf.capacity() {
                            buf = existing.pixels;
                        }
                        continue;
                    }
                }
            }
            *slot = Some(OcrJob {
                full_size,
                patch_rect,
                width: pw,
                height: ph,
                is_bgra,
                pixels: buf,
                frame_seq,
                epoch: submit_epoch,
            });
            cv.notify_one();
            return;
        }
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

fn plan_ocr_patch(
    index_empty: bool,
    index_frame_size: [i32; 2],
    full_size: [i32; 2],
    changed_rect: Option<[i32; 4]>,
) -> Option<[i32; 4]> {
    // Incremental patches are only valid when the existing index was built
    // from the same frame geometry; a resize or display switch needs a full pass.
    if index_empty || index_frame_size != full_size {
        return None;
    }
    let [rx, ry, rw, rh] = changed_rect?;
    let [w_i, h_i] = full_size;
    let area = (rw.max(0) as i64) * (rh.max(0) as i64);
    let full_area = (w_i as i64) * (h_i as i64);
    // If the dirty area covers < 60% of the screen, OCR only the padded patch.
    if area > 0 && area * 10 < full_area * 6 {
        let x0 = (rx - 12).clamp(0, w_i - 1);
        let y0 = (ry - 12).clamp(0, h_i - 1);
        let x1 = (rx + rw + 12).clamp(x0 + 1, w_i);
        let y1 = (ry + rh + 12).clamp(y0 + 1, h_i);
        Some([x0, y0, x1 - x0, y1 - y0])
    } else {
        None
    }
}

fn clamped_rect_bounds(rect: [i32; 4], full_size: [i32; 2]) -> (i32, i32, i32, i32) {
    let [fw, fh] = full_size;
    let x0 = rect[0].clamp(0, fw);
    let y0 = rect[1].clamp(0, fh);
    let x1 = rect[0].saturating_add(rect[2].max(0)).clamp(x0, fw);
    let y1 = rect[1].saturating_add(rect[3].max(0)).clamp(y0, fh);
    (x0, y0, x1, y1)
}

/// Merge two pending dirty-rect patches into the smallest bounding rectangle
/// clamped to `full_size`. `None` represents a full-frame job, so any `None`
/// input wins; a union covering more than 60% of the frame also promotes to
/// full-frame OCR to avoid diminishing returns from a huge crop.
pub fn merge_dirty_patch_rects(
    existing: Option<[i32; 4]>,
    incoming: Option<[i32; 4]>,
    full_size: [i32; 2],
) -> Option<[i32; 4]> {
    let [fw, fh] = full_size;
    if fw <= 0 || fh <= 0 {
        return None;
    }
    let (Some(existing), Some(incoming)) = (existing, incoming) else {
        return None;
    };
    let (ax0, ay0, ax1, ay1) = clamped_rect_bounds(existing, full_size);
    let (bx0, by0, bx1, by1) = clamped_rect_bounds(incoming, full_size);
    let x0 = ax0.min(bx0);
    let y0 = ay0.min(by0);
    let x1 = ax1.max(bx1);
    let y1 = ay1.max(by1);
    let width = x1 - x0;
    let height = y1 - y0;
    if width <= 0 || height <= 0 {
        return None;
    }
    let area = i64::from(width) * i64::from(height);
    let full_area = i64::from(fw) * i64::from(fh);
    if area * 10 > full_area * 6 {
        None
    } else {
        Some([x0, y0, width, height])
    }
}

fn crop_4ch_into(pixels: &[u8], width: u32, height: u32, rect: [u32; 4], out: &mut Vec<u8>) {
    let [x0, y0, crop_w, crop_h] = rect;
    let cw = crop_w.min(width.saturating_sub(x0)) as usize;
    let ch = crop_h.min(height.saturating_sub(y0)) as usize;
    let stride = (width as usize) * 4;
    let row_bytes = cw * 4;
    let total = row_bytes * ch;
    out.clear();
    if total == 0 {
        return;
    }
    out.reserve(total);
    for row in 0..ch {
        let src_off = ((y0 as usize) + row) * stride + (x0 as usize) * 4;
        out.extend_from_slice(&pixels[src_off..src_off + row_bytes]);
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
    let mut out = Vec::new();
    crop_4ch_into(pixels, src_w, src_h, [x0, y0, crop_w, crop_h], &mut out);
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

/// Windows OCR is noticeably more accurate on downscaled frames
/// (for example 1366x854 or 960x600) when small UI text is upscaled first.
/// Frames below this long edge get a clean 1.5x-2x bilinear upscale for
/// recognition, with boxes scaled back to the submitted pixel space.
const OCR_SMALL_LONG_EDGE: u32 = 1600;
/// Stay safely below `OcrEngine::MaxImageDimension()` (2600).
const OCR_UPSCALE_MAX_LONG_EDGE: u32 = 2400;

fn ocr_upscale_dims(width: u32, height: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (width, height);
    }
    let long = width.max(height);
    if long >= OCR_SMALL_LONG_EDGE {
        return (width, height);
    }
    let factor = if long <= 1000 { 2.0 } else { 1.5 };
    let nw = ((width as f64 * factor).round() as u32).max(width + 1);
    let nh = ((height as f64 * factor).round() as u32).max(height + 1);
    if nw.max(nh) > OCR_UPSCALE_MAX_LONG_EDGE {
        return (width, height);
    }
    (nw, nh)
}

fn bilinear_coord(dst_idx: usize, src_len: usize, dst_len: usize) -> u64 {
    if dst_len <= 1 || src_len <= 1 {
        return 0;
    }
    let num = (2 * dst_idx as u64 + 1) * src_len as u64 * 65536;
    let den = 2 * dst_len as u64;
    let pos = num / den;
    pos.saturating_sub(32768)
        .min(((src_len as u64) - 1) << 16)
}

/// Source pixels of one output column: byte offsets inside a row and the 16-bit
/// weight of the right pixel.
struct BilinearColumn {
    left: usize,
    right: usize,
    right_weight: u32,
}

/// Stretches one source row to the output width, in 16.16 fixed point.
fn stretch_row(src_row: &[u8], columns: &[BilinearColumn], out: &mut [u32]) {
    for (pixel, column) in out.chunks_exact_mut(4).zip(columns) {
        let left = &src_row[column.left..column.left + 4];
        let right = &src_row[column.right..column.right + 4];
        for c in 0..4 {
            pixel[c] = u32::from(left[c]) * (65536 - column.right_weight)
                + u32::from(right[c]) * column.right_weight;
        }
    }
}

fn upscale_4ch_bilinear(
    pixels: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let columns: Vec<BilinearColumn> = (0..dw)
        .map(|x| {
            let fx = bilinear_coord(x, sw, dw);
            let x0 = (fx >> 16) as usize;
            let x1 = (x0 + 1).min(sw.saturating_sub(1));
            BilinearColumn {
                left: x0 * 4,
                right: x1 * 4,
                right_weight: (fx & 0xffff) as u32,
            }
        })
        .collect();
    let src_row = |y: usize| &pixels[y * sw * 4..(y + 1) * sw * 4];

    let mut out = vec![0u8; dw * dh * 4];
    // Neighboring output rows blend the same two source rows, so those are only
    // stretched again when the source row changes.
    let mut top = vec![0u32; dw * 4];
    let mut bottom = vec![0u32; dw * 4];
    let mut stretched_y: Option<usize> = None;
    for (y, dst_row) in out.chunks_exact_mut(dw * 4).enumerate() {
        let fy = bilinear_coord(y, sh, dh);
        let y0 = (fy >> 16) as usize;
        let y1 = (y0 + 1).min(sh.saturating_sub(1));
        let ty = fy & 0xffff;
        if stretched_y != Some(y0) {
            stretch_row(src_row(y0), &columns, &mut top);
            stretch_row(src_row(y1), &columns, &mut bottom);
            stretched_y = Some(y0);
        }
        for ((value, &above), &below) in dst_row.iter_mut().zip(&top).zip(&bottom) {
            *value = ((u64::from(above) * (65536 - ty) + u64::from(below) * ty) >> 32) as u8;
        }
    }
    out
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

    let (work_w, work_h) = ocr_upscale_dims(width, height);
    let upscaled = if (work_w, work_h) != (width, height) {
        Some(upscale_4ch_bilinear(
            &pixels[..expected],
            width,
            height,
            work_w,
            work_h,
        ))
    } else {
        None
    };
    let (ocr_pixels, ocr_w, ocr_h): (&[u8], u32, u32) = match upscaled.as_deref() {
        Some(buf) => (buf, work_w, work_h),
        None => (&pixels[..expected], width, height),
    };
    let ocr_expected = (ocr_w as usize) * (ocr_h as usize) * 4;

    let fmt = if is_bgra {
        BitmapPixelFormat::Bgra8
    } else {
        BitmapPixelFormat::Rgba8
    };
    let stream = InMemoryRandomAccessStream::new()?;
    let writer = DataWriter::CreateDataWriter(&stream)?;
    writer.WriteBytes(&ocr_pixels[..ocr_expected])?;
    let buf = writer.DetachBuffer()?;
    let bitmap =
        SoftwareBitmap::CreateCopyFromBuffer(&buf, fmt, ocr_w as i32, ocr_h as i32)?;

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
    if (ocr_w, ocr_h) != (width, height) {
        out = scale_ocr_lines_to_space(out, ocr_w, ocr_h, width, height);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_upscales_only_small_frames_within_engine_limit() {
        assert_eq!(ocr_upscale_dims(1366, 854), (2049, 1281));
        assert_eq!(ocr_upscale_dims(960, 600), (1920, 1200));
        assert_eq!(ocr_upscale_dims(1920, 1200), (1920, 1200));
        assert_eq!(ocr_upscale_dims(2560, 1440), (2560, 1440));
        assert_eq!(ocr_upscale_dims(0, 0), (0, 0));
    }

    #[test]
    fn bilinear_upscale_preserves_solid_color_and_dimensions() {
        let src = vec![17u8, 34, 51, 255].repeat(4);
        let out = upscale_4ch_bilinear(&src, 2, 2, 4, 4);
        assert_eq!(out.len(), 4 * 4 * 4);
        for px in out.chunks_exact(4) {
            assert_eq!(px, [17u8, 34, 51, 255]);
        }
    }

    /// A wrong row or column leaves solid colors intact but garbles small text.
    #[test]
    fn bilinear_upscale_blends_neighboring_columns_and_rows() {
        // Red rises to the right, green downwards. Output centers of a 2x upscale
        // lie at 0 (clamped), 1/4, 3/4 and 1 between the two source pixels.
        let src = [
            [0u8, 0, 9, 255],
            [100, 0, 9, 255],
            [0, 200, 9, 255],
            [100, 200, 9, 255],
        ]
        .concat();
        let out = upscale_4ch_bilinear(&src, 2, 2, 4, 4);
        for (index, px) in out.chunks_exact(4).enumerate() {
            let red = [0u8, 25, 75, 100][index % 4];
            let green = [0u8, 50, 150, 200][index / 4];
            assert_eq!(px, [red, green, 9, 255], "output pixel {index}");
        }
    }

    #[test]
    fn merge_dirty_patch_rects_unions_pending_regions_and_promotes_full_frames() {
        let full = [1000, 800];

        // Either side being a full frame keeps the whole frame.
        assert_eq!(merge_dirty_patch_rects(None, Some([10, 10, 50, 50]), full), None);
        assert_eq!(merge_dirty_patch_rects(Some([10, 10, 50, 50]), None, full), None);

        // Two small pending patches merge into their bounding union.
        assert_eq!(
            merge_dirty_patch_rects(Some([10, 20, 100, 50]), Some([300, 400, 80, 60]), full),
            Some([10, 20, 370, 440])
        );

        // Clamp rects to the frame before unioning.
        assert_eq!(
            merge_dirty_patch_rects(
                Some([-20, -10, 100, 50]),
                Some([900, 700, 100, 100]),
                [2000, 2000]
            ),
            Some([0, 0, 1000, 800])
        );
        assert_eq!(
            merge_dirty_patch_rects(
                Some([-20, -10, 30, 20]),
                Some([1900, 1800, 200, 200]),
                [2000, 2000]
            ),
            None
        );

        // Exactly 60% stays a patch; above 60% promotes to full-frame.
        assert_eq!(
            merge_dirty_patch_rects(Some([0, 0, 600, 800]), Some([0, 0, 600, 800]), full),
            Some([0, 0, 600, 800])
        );
        assert_eq!(
            merge_dirty_patch_rects(Some([0, 0, 601, 800]), Some([0, 0, 601, 800]), full),
            None
        );

        // Degenerate frames or rects fall back to full-frame instead of an empty crop.
        assert_eq!(merge_dirty_patch_rects(Some([0, 0, 10, 10]), Some([0, 0, 10, 10]), [0, 0]), None);
        assert_eq!(merge_dirty_patch_rects(Some([0, 0, 0, 0]), Some([0, 0, 0, 0]), full), None);
    }

    #[test]
    fn geometry_change_forces_full_frame_ocr_instead_of_stale_patch() {
        let full = [1920, 1080];
        let changed = Some([100, 100, 20, 20]);

        assert_eq!(plan_ocr_patch(true, full, full, changed), None);
        assert_eq!(plan_ocr_patch(false, [1280, 720], full, changed), None);
        assert_eq!(plan_ocr_patch(false, [0, 0], full, changed), None);
        assert!(plan_ocr_patch(false, full, full, changed).is_some());
        assert_eq!(plan_ocr_patch(false, full, full, None), None);
        assert_eq!(
            plan_ocr_patch(false, full, full, Some([0, 0, 1800, 1000])),
            None
        );
    }

    #[test]
    fn clear_empties_pending_job_and_stored_ocr_index() {
        let worker = OcrWorker {
            index: Arc::new(Mutex::new(OcrIndex::new())),
            slot: Arc::new((Mutex::new(None), Condvar::new())),
            stop: Arc::new(AtomicBool::new(true)),
            clear_epoch: Arc::new(AtomicU64::new(0)),
        };
        {
            let mut idx = worker.index.lock().unwrap();
            idx.replace_all(
                7,
                [640, 480],
                vec![OcrLine {
                    text: "secret pre-lock text".into(),
                    x: 10,
                    y: 20,
                    w: 120,
                    h: 24,
                    words: Vec::new(),
                }],
            );
        }
        {
            let (lock, _) = &*worker.slot;
            *lock.lock().unwrap() = Some(OcrJob {
                full_size: [640, 480],
                patch_rect: None,
                width: 4,
                height: 4,
                is_bgra: true,
                pixels: vec![0; 4 * 4 * 4],
                frame_seq: 8,
                epoch: 0,
            });
        }
        assert!(!worker.index.lock().unwrap().is_empty());
        worker.clear();
        assert!((worker.slot.0).lock().unwrap().is_none());
        let idx = worker.index.lock().unwrap();
        assert!(idx.is_empty());
        assert!(idx.lines.is_empty());
        assert_eq!(idx.frame_size, [0, 0]);
    }

    #[test]
    fn crop_4ch_into_matches_reference_crop_and_preserves_capacity() {
        let (w, h) = (17u32, 13u32);
        let pixel_at = |x: u32, y: u32| {
            [(x * 13) as u8, (y * 19) as u8, ((x ^ y) * 7) as u8, 255]
        };
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.extend_from_slice(&pixel_at(x, y));
            }
        }
        let expected_crop = |rect: [u32; 4]| {
            let [x0, y0, cw, ch] = rect;
            let x_end = x0.saturating_add(cw).min(w);
            let y_end = y0.saturating_add(ch).min(h);
            let mut expected = Vec::new();
            for y in y0.min(h)..y_end {
                for x in x0.min(w)..x_end {
                    expected.extend_from_slice(&pixel_at(x, y));
                }
            }
            expected
        };

        let rect1 = [3, 2, 7, 5];
        let mut out = Vec::new();
        crop_4ch_into(&pixels, w, h, rect1, &mut out);
        assert_eq!(out, expected_crop(rect1));
        assert_eq!(
            crop_4ch(&pixels, w, h, rect1[0], rect1[1], rect1[2], rect1[3]),
            out
        );
        let cap_before = out.capacity();
        assert!(cap_before >= (7 * 5 * 4));

        // Same-size rect at a different offset must overwrite every byte without reallocating.
        let rect2 = [6, 5, 7, 5];
        crop_4ch_into(&pixels, w, h, rect2, &mut out);
        assert_eq!(out, expected_crop(rect2));
        assert_eq!(out.capacity(), cap_before);

        // Clipped edge rect matches reference and keeps capacity when smaller.
        let clipped = [14, 10, 8, 9];
        crop_4ch_into(&pixels, w, h, clipped, &mut out);
        assert_eq!(out, expected_crop(clipped));
        assert_eq!(out.capacity(), cap_before);

        // Empty rect clears length without dropping capacity.
        crop_4ch_into(&pixels, w, h, [0, 0, 0, 0], &mut out);
        assert!(out.is_empty());
        assert_eq!(out.capacity(), cap_before);
    }

    #[test]
    fn submit_frame_with_seq_reuses_pending_buffer_capacity() {
        let worker = OcrWorker {
            index: Arc::new(Mutex::new(OcrIndex::new())),
            slot: Arc::new((Mutex::new(None), Condvar::new())),
            stop: Arc::new(AtomicBool::new(true)),
            clear_epoch: Arc::new(AtomicU64::new(0)),
        };

        let (w, h) = (16u32, 12u32);
        let expected = (w * h * 4) as usize;
        // Seed a larger pending capacity so allocating a fresh Vec for 16x12
        // would produce a strictly smaller capacity and fail deterministically.
        {
            let (lock, _) = &*worker.slot;
            *lock.lock().unwrap() = Some(OcrJob {
                full_size: [w as i32, h as i32],
                patch_rect: None,
                width: w,
                height: h,
                is_bgra: true,
                pixels: Vec::with_capacity(expected + 4096),
                frame_seq: 1,
                epoch: 0,
            });
        }
        let cap_before = worker.slot.0.lock().unwrap().as_ref().unwrap().pixels.capacity();

        let frame1 = vec![0x11u8; expected];
        worker.submit_frame_with_seq(&frame1, w, h, true, None, 2);
        let (cap_after_1, seq_1) = {
            let guard = worker.slot.0.lock().unwrap();
            let job = guard.as_ref().unwrap();
            assert_eq!(job.pixels, frame1);
            (job.pixels.capacity(), job.frame_seq)
        };
        assert_eq!(cap_after_1, cap_before);
        assert_eq!(seq_1, 2);

        let frame2 = vec![0x22u8; expected];
        worker.submit_frame_with_seq(&frame2, w, h, true, None, 3);
        let (cap_after_2, seq_2) = {
            let guard = worker.slot.0.lock().unwrap();
            let job = guard.as_ref().unwrap();
            assert_eq!(job.pixels, frame2);
            (job.pixels.capacity(), job.frame_seq)
        };
        assert_eq!(cap_after_2, cap_before);
        assert_eq!(seq_2, 3);
    }

    #[test]
    fn stale_epoch_job_is_discarded_after_clear_even_if_taken_before_clear_finishes() {
        let index = Mutex::new(OcrIndex::new());
        let clear_epoch = AtomicU64::new(1);
        let stale_job = OcrJob {
            full_size: [640, 480],
            patch_rect: None,
            width: 2,
            height: 2,
            is_bgra: true,
            pixels: vec![0; 2 * 2 * 4],
            frame_seq: 42,
            epoch: 0,
        };
        let make_line = |text: &str| OcrLine {
            text: text.into(),
            x: 10,
            y: 10,
            w: 100,
            h: 20,
            words: Vec::new(),
        };

        // Pre-clear job arriving after clear() bumped clear_epoch must not run or write.
        let mut recognize_called = false;
        let applied = process_ocr_job(&index, &clear_epoch, stale_job, |_, _, _, _| {
            recognize_called = true;
            Ok(vec![make_line("stale pre-clear secret")])
        });
        assert!(!applied);
        assert!(!recognize_called);
        assert!(index.lock().unwrap().is_empty());

        // Job whose epoch matches at start but clear() runs during recognition must also be dropped.
        let racing_job = OcrJob {
            full_size: [640, 480],
            patch_rect: None,
            width: 2,
            height: 2,
            is_bgra: true,
            pixels: vec![0; 2 * 2 * 4],
            frame_seq: 43,
            epoch: 1,
        };
        let applied = process_ocr_job(&index, &clear_epoch, racing_job, |_, _, _, _| {
            clear_epoch.fetch_add(1, Ordering::AcqRel);
            index.lock().unwrap().clear();
            Ok(vec![make_line("stale mid-recognize secret")])
        });
        assert!(!applied);
        assert!(index.lock().unwrap().is_empty());

        // A job matching the current epoch updates the index normally.
        let fresh_job = OcrJob {
            full_size: [640, 480],
            patch_rect: None,
            width: 2,
            height: 2,
            is_bgra: true,
            pixels: vec![0; 2 * 2 * 4],
            frame_seq: 44,
            epoch: 2,
        };
        let applied = process_ocr_job(&index, &clear_epoch, fresh_job, |_, _, _, _| {
            Ok(vec![make_line("fresh post-clear text")])
        });
        assert!(applied);
        assert!(!index.lock().unwrap().find("fresh post-clear text").is_empty());
    }
}
