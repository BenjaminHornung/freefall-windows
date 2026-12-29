use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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
            .spawn(move || loop {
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
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let (lock, cv) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(OcrJob {
                full_size: [width as i32, height as i32],
                patch_rect: changed_rect,
                width,
                height,
                is_bgra,
                pixels: pixels[..expected].to_vec(),
                frame_seq,
                epoch,
            });
            cv.notify_one();
        }
    }

    pub fn query(
        &self,
        needle: Option<&str>,
        _rect: Option<[i32; 4]>,
        fallback_frame: Option<(&[u8], u32, u32, bool)>,
    ) -> Result<(Option<[i32; 2]>, Vec<OcrLine>, f64)> {
        let t0 = std::time::Instant::now();
        {
            let idx = self.index.lock().unwrap();
            if !idx.is_empty() {
                let lines = match needle {
                    Some(q) => idx.find(q),
                    None => idx.lines.clone(),
                };
                let size = (idx.frame_size[0] > 0 && idx.frame_size[1] > 0)
                    .then_some(idx.frame_size);
                return Ok((size, lines, t0.elapsed().as_secs_f64() * 1000.0));
            }
        }
        if let Some((pixels, w, h, is_bgra)) = fallback_frame {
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

fn encode_ppm_rgb(pixels: &[u8], width: u32, height: u32, is_bgra: bool) -> Vec<u8> {
    let header = format!("P6\n{width} {height}\n255\n");
    let mut buf = Vec::with_capacity(header.len() + (width as usize) * (height as usize) * 3);
    buf.extend_from_slice(header.as_bytes());
    let expected = (width as usize) * (height as usize) * 4;
    for px in pixels[..expected.min(pixels.len())].chunks_exact(4) {
        if is_bgra {
            buf.extend_from_slice(&[px[2], px[1], px[0]]);
        } else {
            buf.extend_from_slice(&[px[0], px[1], px[2]]);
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
    let ppm = encode_ppm_rgb(pixels, width, height, is_bgra);
    let mut child = match Command::new("tesseract")
        .args(["stdin", "stdout", "-l", &lang, "--psm", "6", "tsv"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return Ok(Vec::new()),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&ppm);
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Ok(Vec::new());
    }
    Ok(parse_tesseract_tsv(&String::from_utf8_lossy(&out.stdout)))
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
        assert_eq!([lines[0].x, lines[0].y, lines[0].w, lines[0].h], [10, 20, 75, 12]);
        assert_eq!(lines[0].words.len(), 2);
    }
}
