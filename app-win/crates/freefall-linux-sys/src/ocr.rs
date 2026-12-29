//! Asynchronous Linux Tesseract OCR worker with dirty-rect cropping, 1-byte
//! grayscale PGM (`P5`) encoding, 2x small-patch upscaling, single-threaded
//! `OMP_THREAD_LIMIT=1` execution, and background thread nice priority.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::Result;
use freefall_core::ocr_index::OcrIndex;
use freefall_core::protocol::{OcrLine, OcrWord};

const PATCH_MARGIN_PX: i32 = 16;
const SMALL_PATCH_UPSCALE_MAX_W: u32 = 320;
const SMALL_PATCH_UPSCALE_MAX_H: u32 = 120;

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

/// Compute a padded dirty-rect crop inside `(width, height)`. Returns `None` if the
/// dirty region covers >= 60% of the frame (full-frame OCR is just as cheap).
pub(crate) fn compute_dirty_crop(
    rect: [i32; 4],
    frame_w: u32,
    frame_h: u32,
) -> Option<[i32; 4]> {
    let fw = frame_w as i32;
    let fh = frame_h as i32;
    if fw <= 0 || fh <= 0 || rect[2] <= 0 || rect[3] <= 0 {
        return None;
    }
    let x0 = (rect[0].saturating_sub(PATCH_MARGIN_PX)).clamp(0, fw);
    let y0 = (rect[1].saturating_sub(PATCH_MARGIN_PX)).clamp(0, fh);
    let x1 = (rect[0].saturating_add(rect[2]).saturating_add(PATCH_MARGIN_PX)).clamp(0, fw);
    let y1 = (rect[1].saturating_add(rect[3]).saturating_add(PATCH_MARGIN_PX)).clamp(0, fh);
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw <= 0 || ch <= 0 {
        return None;
    }
    let crop_area = i64::from(cw) * i64::from(ch);
    let full_area = i64::from(fw) * i64::from(fh);
    if crop_area * 10 >= full_area * 6 {
        return None;
    }
    Some([x0, y0, cw, ch])
}

/// Extract a sub-rectangle from a packed 4-channel frame.
pub(crate) fn crop_4ch_rect(
    pixels: &[u8],
    frame_w: u32,
    frame_h: u32,
    rect: [i32; 4],
) -> Option<(Vec<u8>, u32, u32)> {
    let [rx, ry, rw, rh] = rect;
    if rx < 0 || ry < 0 || rw <= 0 || rh <= 0 {
        return None;
    }
    let x = rx as usize;
    let y = ry as usize;
    let w = rw as usize;
    let h = rh as usize;
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if x + w > fw || y + h > fh || pixels.len() < fw * fh * 4 {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 4);
    let src_stride = fw * 4;
    let row_bytes = w * 4;
    for row in y..y + h {
        let start = row * src_stride + x * 4;
        out.extend_from_slice(&pixels[start..start + row_bytes]);
    }
    Some((out, w as u32, h as u32))
}

fn translate_lines(lines: &mut [OcrLine], dx: i32, dy: i32, scale_div: i32) {
    let div = scale_div.max(1);
    for line in lines.iter_mut() {
        line.x = line.x / div + dx;
        line.y = line.y / div + dy;
        line.w = (line.w + div - 1) / div;
        line.h = (line.h + div - 1) / div;
        for w in &mut line.words {
            w.x = w.x / div + dx;
            w.y = w.y / div + dy;
            w.w = (w.w + div - 1) / div;
            w.h = (w.h + div - 1) / div;
        }
    }
}

fn rect_intersects(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] < b[0].saturating_add(b[2])
        && a[0].saturating_add(a[2]) > b[0]
        && a[1] < b[1].saturating_add(b[3])
        && a[1].saturating_add(a[3]) > b[1]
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
    let (lines, effective_rect) = if let Some(r) = job.patch_rect {
        if job.width as i32 == r[2]
            && job.height as i32 == r[3]
            && (job.width as i32 != job.full_size[0] || job.height as i32 != job.full_size[1])
        {
            // Already cropped to `r` in submit_frame_with_seq.
            let Ok(sub_lines) = recognize(&job.pixels, job.width, job.height, job.is_bgra) else {
                return false;
            };
            (sub_lines, Some(r))
        } else if let Some(c) = compute_dirty_crop(r, job.width, job.height) {
            if let Some((sub_px, sw, sh)) = crop_4ch_rect(&job.pixels, job.width, job.height, c) {
                let Ok(sub_lines) = recognize(&sub_px, sw, sh, job.is_bgra) else {
                    return false;
                };
                (sub_lines, Some(c))
            } else {
                let Ok(full_lines) = recognize(&job.pixels, job.width, job.height, job.is_bgra)
                else {
                    return false;
                };
                (full_lines, None)
            }
        } else {
            let Ok(full_lines) = recognize(&job.pixels, job.width, job.height, job.is_bgra) else {
                return false;
            };
            (full_lines, None)
        }
    } else {
        let Ok(full_lines) = recognize(&job.pixels, job.width, job.height, job.is_bgra) else {
            return false;
        };
        (full_lines, None)
    };
    let mut idx = index.lock().unwrap();
    if clear_epoch.load(Ordering::Acquire) != job.epoch {
        return false;
    }
    if let Some(rect) = effective_rect {
        // `OcrIndex::replace_region` translates crop-local `lines` by `(rect[0], rect[1])`.
        idx.replace_region(job.frame_seq, job.full_size, rect, lines);
    } else {
        idx.replace_all(job.frame_seq, job.full_size, lines);
    }
    true
}

/// Asynchronous Tesseract CLI OCR worker with a 1-slot latest-only queue.
/// Fails soft (returns empty lines) when `tesseract` is not installed.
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
                crate::thread_priority::set_background_priority();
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

    pub fn frame_size(&self) -> Option<[i32; 2]> {
        let idx = self.index.lock().ok()?;
        (idx.frame_size[0] > 0 && idx.frame_size[1] > 0).then_some(idx.frame_size)
    }

    pub fn indexed_seq(&self) -> u64 {
        self.index.lock().map(|i| i.indexed_seq()).unwrap_or(0)
    }

    pub fn clear(&self) {
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.slot.0.lock() {
            *guard = None;
        }
        if let Ok(mut idx) = self.index.lock() {
            idx.clear();
        }
    }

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
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if pixels.len() < expected {
            return;
        }
        let (job_pixels, job_w, job_h, job_patch) = if let Some(c) =
            changed_rect.and_then(|r| compute_dirty_crop(r, width, height))
        {
            if let Some((sub_px, sw, sh)) = crop_4ch_rect(&pixels[..expected], width, height, c) {
                (sub_px, sw, sh, Some(c))
            } else {
                (pixels[..expected].to_vec(), width, height, None)
            }
        } else {
            (pixels[..expected].to_vec(), width, height, None)
        };
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let (lock, cv) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(OcrJob {
                full_size: [width as i32, height as i32],
                patch_rect: job_patch,
                width: job_w,
                height: job_h,
                is_bgra,
                pixels: job_pixels,
                frame_seq,
                epoch,
            });
            cv.notify_one();
        }
    }

    pub fn query(
        &self,
        needle: Option<&str>,
        rect: Option<[i32; 4]>,
        fallback_frame: Option<(&[u8], u32, u32, bool)>,
    ) -> Result<(Option<[i32; 2]>, Vec<OcrLine>, f64)> {
        let t0 = std::time::Instant::now();
        {
            let idx = self.index.lock().unwrap();
            if !idx.is_empty() {
                let mut lines = match needle {
                    Some(q) => idx.find(q),
                    None => idx.lines.clone(),
                };
                if let Some(r) = rect {
                    lines.retain(|l| rect_intersects([l.x, l.y, l.w, l.h], r));
                }
                let size = (idx.frame_size[0] > 0 && idx.frame_size[1] > 0)
                    .then_some(idx.frame_size);
                return Ok((size, lines, t0.elapsed().as_secs_f64() * 1000.0));
            }
        }
        if let Some((pixels, w, h, is_bgra)) = fallback_frame {
            if let Some(r) = rect {
                let clamped = [
                    r[0].clamp(0, w as i32),
                    r[1].clamp(0, h as i32),
                    r[2].min((w as i32).saturating_sub(r[0].max(0))),
                    r[3].min((h as i32).saturating_sub(r[1].max(0))),
                ];
                if let Some((sub_px, sw, sh)) = crop_4ch_rect(pixels, w, h, clamped) {
                    let mut lines = recognize_pixels(&sub_px, sw, sh, is_bgra)?;
                    translate_lines(&mut lines, clamped[0], clamped[1], 1);
                    if let Some(q) = needle {
                        let q_low = q.trim().to_ascii_lowercase();
                        lines.retain(|l| l.text.to_ascii_lowercase().contains(&q_low));
                    }
                    return Ok((
                        Some([w as i32, h as i32]),
                        lines,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    ));
                }
            }
            let lines = recognize_pixels(pixels, w, h, is_bgra)?;
            let mut idx = self.index.lock().unwrap();
            idx.replace_all(0, [w as i32, h as i32], lines.clone());
            let filtered = match needle {
                Some(q) => idx.find(q),
                None => lines,
            };
            return Ok((
                Some([w as i32, h as i32]),
                filtered,
                t0.elapsed().as_secs_f64() * 1000.0,
            ));
        }
        Ok((None, Vec::new(), t0.elapsed().as_secs_f64() * 1000.0))
    }
}

impl Drop for OcrWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.slot.1.notify_all();
    }
}

/// Encode 4-channel BGRA/RGBA pixels directly into 1-byte grayscale PGM (`P5`) —
/// 3x smaller pipe payload than RGB PPM (`P6`) and optional fast 2x nearest upscale
/// for small UI text patches.
pub(crate) fn encode_pgm_gray(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
    upscale_2x: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let out_w = if upscale_2x { w * 2 } else { w };
    let out_h = if upscale_2x { h * 2 } else { h };
    let header = format!("P5\n{out_w} {out_h}\n255\n");
    let mut buf = Vec::with_capacity(header.len() + out_w * out_h);
    buf.extend_from_slice(header.as_bytes());

    let expected = w * h * 4;
    let slice = &pixels[..expected.min(pixels.len())];
    if !upscale_2x {
        for px in slice.chunks_exact(4) {
            let (r, g, b) = if is_bgra {
                (u32::from(px[2]), u32::from(px[1]), u32::from(px[0]))
            } else {
                (u32::from(px[0]), u32::from(px[1]), u32::from(px[2]))
            };
            buf.push(((77 * r + 150 * g + 29 * b) >> 8) as u8);
        }
    } else {
        let mut row_gray = Vec::with_capacity(out_w);
        for row in slice.chunks_exact(w * 4) {
            row_gray.clear();
            for px in row.chunks_exact(4) {
                let (r, g, b) = if is_bgra {
                    (u32::from(px[2]), u32::from(px[1]), u32::from(px[0]))
                } else {
                    (u32::from(px[0]), u32::from(px[1]), u32::from(px[2]))
                };
                let luma = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
                row_gray.push(luma);
                row_gray.push(luma);
            }
            buf.extend_from_slice(&row_gray);
            buf.extend_from_slice(&row_gray);
        }
    }
    buf
}

pub fn parse_tesseract_tsv(tsv: &str) -> Vec<OcrLine> {
    use std::collections::BTreeMap;

    let mut groups: BTreeMap<(i32, i32, i32, i32), Vec<OcrWord>> = BTreeMap::new();
    for line in tsv.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 12 || cols[0] != "5" {
            continue;
        }
        let text = cols[11].trim();
        if text.is_empty() {
            continue;
        }
        let (Ok(page), Ok(block), Ok(par), Ok(ln)) = (
            cols[1].parse::<i32>(),
            cols[2].parse::<i32>(),
            cols[3].parse::<i32>(),
            cols[4].parse::<i32>(),
        ) else {
            continue;
        };
        let (Ok(left), Ok(top), Ok(w), Ok(h)) = (
            cols[6].parse::<i32>(),
            cols[7].parse::<i32>(),
            cols[8].parse::<i32>(),
            cols[9].parse::<i32>(),
        ) else {
            continue;
        };
        groups
            .entry((page, block, par, ln))
            .or_default()
            .push(OcrWord {
                text: text.to_string(),
                x: left,
                y: top,
                w: w.max(0),
                h: h.max(0),
            });
    }
    groups
        .into_values()
        .filter(|words| !words.is_empty())
        .map(|words| {
            let min_x = words.iter().map(|w| w.x).min().unwrap_or(0);
            let min_y = words.iter().map(|w| w.y).min().unwrap_or(0);
            let max_x = words
                .iter()
                .map(|w| w.x.saturating_add(w.w))
                .max()
                .unwrap_or(min_x);
            let max_y = words
                .iter()
                .map(|w| w.y.saturating_add(w.h))
                .max()
                .unwrap_or(min_y);
            let text = words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            OcrLine {
                text,
                x: min_x,
                y: min_y,
                w: (max_x - min_x).max(0),
                h: (max_y - min_y).max(0),
                words,
            }
        })
        .collect()
}

pub fn recognize_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    is_bgra: bool,
) -> Result<Vec<OcrLine>> {
    if width == 0 || height == 0 || pixels.len() < (width as usize) * (height as usize) * 4 {
        return Ok(Vec::new());
    }
    let lang = std::env::var("FREEFALL_OCR_LANG").unwrap_or_else(|_| "eng".to_string());
    let upscale = width <= SMALL_PATCH_UPSCALE_MAX_W && height <= SMALL_PATCH_UPSCALE_MAX_H;
    let pgm = encode_pgm_gray(pixels, width, height, is_bgra, upscale);
    let mut child = match Command::new("tesseract")
        .env("OMP_THREAD_LIMIT", "1")
        .args([
            "stdin",
            "stdout",
            "-l",
            &lang,
            "--psm",
            "6",
            "-c",
            "tessedit_do_invert=0",
            "tsv",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Ok(Vec::new()),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&pgm);
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Ok(Vec::new());
    }
    let mut lines = parse_tesseract_tsv(&String::from_utf8_lossy(&out.stdout));
    if upscale {
        translate_lines(&mut lines, 0, 0, 2);
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tesseract_tsv_lines_and_words() {
        let tsv = "\
level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
1\t1\t0\t0\t0\t0\t0\t0\t100\t50\t-1\t
5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t95\tHello
5\t1\t1\t1\t1\t2\t45\t20\t40\t12\t92\tWorld
";
        let lines = parse_tesseract_tsv(tsv);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "Hello World");
        assert_eq!(
            [lines[0].x, lines[0].y, lines[0].w, lines[0].h],
            [10, 20, 75, 12]
        );
        assert_eq!(lines[0].words.len(), 2);
    }

    #[test]
    fn dirty_rect_crop_encodes_pgm_and_offsets_results() {
        assert_eq!(
            compute_dirty_crop([100, 100, 80, 40], 1920, 1080),
            Some([84, 84, 112, 72])
        );
        // Full-screen dirty rect skips cropping.
        assert_eq!(compute_dirty_crop([0, 0, 1800, 1000], 1920, 1080), None);

        // 2x2 BGRA white/black test for PGM P5 + 2x upscale.
        let px = vec![
            255, 255, 255, 255, 0, 0, 0, 255, // row 0
            0, 0, 0, 255, 255, 255, 255, 255, // row 1
        ];
        let pgm1 = encode_pgm_gray(&px, 2, 2, true, false);
        assert!(pgm1.starts_with(b"P5\n2 2\n255\n"));
        assert_eq!(pgm1.len(), "P5\n2 2\n255\n".len() + 4);

        let pgm2 = encode_pgm_gray(&px, 2, 2, true, true);
        assert!(pgm2.starts_with(b"P5\n4 4\n255\n"));
        assert_eq!(pgm2.len(), "P5\n4 4\n255\n".len() + 16);

        let idx = Mutex::new(OcrIndex::new());
        let epoch = AtomicU64::new(0);
        let full = vec![0u8; 400 * 300 * 4];
        let job = OcrJob {
            full_size: [400, 300],
            patch_rect: Some([100, 80, 60, 30]),
            width: 400,
            height: 300,
            is_bgra: true,
            pixels: full,
            frame_seq: 7,
            epoch: 0,
        };
        let ran = process_ocr_job(&idx, &epoch, job, |_sub, sw, sh, _| {
            assert_eq!((sw, sh), (92, 62)); // padded by 16px on each side
            Ok(vec![OcrLine {
                text: "Save".into(),
                x: 10,
                y: 5,
                w: 30,
                h: 12,
                words: vec![OcrWord {
                    text: "Save".into(),
                    x: 10,
                    y: 5,
                    w: 30,
                    h: 12,
                }],
            }])
        });
        assert!(ran);
        let guard = idx.lock().unwrap();
        let found = guard.find("Save");
        assert_eq!(found.len(), 1);
        assert_eq!([found[0].x, found[0].y], [94, 69]); // 84+10, 64+5
    }
}
