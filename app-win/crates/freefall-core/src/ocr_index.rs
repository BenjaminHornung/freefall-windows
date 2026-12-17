use crate::protocol::OcrLine;

fn ocr_tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|token| {
            token
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|token| !token.is_empty())
        .collect()
}

/// Match `needle` as a single word or contiguous multi-word phrase against
/// `line.words`, ignoring case and surrounding punctuation.
///
/// Returns `(start, end, [x, y, w, h])` where `start..end` indexes
/// `line.words` and the rect is the exact union box of the matched words.
pub fn match_word_span(line: &OcrLine, needle: &str) -> Option<(usize, usize, [i32; 4])> {
    let needle_tokens = ocr_tokens(needle);
    if needle_tokens.is_empty() || line.words.len() < needle_tokens.len() {
        return None;
    }
    let word_tokens: Vec<String> = line
        .words
        .iter()
        .map(|word| ocr_tokens(&word.text).join(" "))
        .collect();
    for start in 0..=(line.words.len() - needle_tokens.len()) {
        let end = start + needle_tokens.len();
        let matches = word_tokens[start..end]
            .iter()
            .zip(&needle_tokens)
            .all(|(word, needle)| word == needle);
        if !matches {
            continue;
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for word in &line.words[start..end] {
            min_x = min_x.min(word.x);
            min_y = min_y.min(word.y);
            max_x = max_x.max(word.x.saturating_add(word.w));
            max_y = max_y.max(word.y.saturating_add(word.h));
        }
        if max_x > min_x && max_y > min_y {
            return Some((start, end, [min_x, min_y, max_x - min_x, max_y - min_y]));
        }
    }
    None
}

/// A word-aware match inside an indexed OCR line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrWordHit {
    pub line_index: usize,
    pub start: usize,
    pub end: usize,
    pub rect: [i32; 4],
}

impl OcrWordHit {
    pub fn center(&self) -> [i32; 2] {
        [
            self.rect[0] + self.rect[2] / 2,
            self.rect[1] + self.rect[3] / 2,
        ]
    }
}

/// In-memory spatial OCR index updated incrementally from dirty screen regions.
#[derive(Debug, Clone, Default)]
pub struct OcrIndex {
    pub frame_size: [i32; 2],
    pub lines: Vec<OcrLine>,
}

impl OcrIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.frame_size == [0, 0]
    }

    pub fn clear(&mut self) {
        self.frame_size = [0, 0];
        self.lines.clear();
    }

    pub fn update_full(&mut self, frame_size: [i32; 2], lines: Vec<OcrLine>) {
        self.frame_size = frame_size;
        self.lines = lines;
    }

    /// Replace OCR entries whose center lies inside `patch_rect` with newly recognized `patch_lines`
    /// (translated from patch-local coordinates to full-frame coordinates).
    pub fn merge_patch(&mut self, frame_size: [i32; 2], patch_rect: [i32; 4], patch_lines: Vec<OcrLine>) {
        self.frame_size = frame_size;
        let [px, py, pw, ph] = patch_rect;
        let px2 = px.saturating_add(pw);
        let py2 = py.saturating_add(ph);
        self.lines.retain(|line| {
            let cx = line.x + line.w / 2;
            let cy = line.y + line.h / 2;
            !(cx >= px && cx < px2 && cy >= py && cy < py2)
        });
        for mut line in patch_lines {
            line.x += px;
            line.y += py;
            for word in &mut line.words {
                word.x += px;
                word.y += py;
            }
            self.lines.push(line);
        }
    }

    /// Case-insensitive substring search returning matching lines with bounding boxes.
    pub fn find(&self, needle: &str) -> Vec<OcrLine> {
        let q = needle.trim();
        if q.is_empty() {
            return self.lines.clone();
        }
        let q_low = q.to_ascii_lowercase();
        self.lines
            .iter()
            .filter(|line| line.text.to_ascii_lowercase().contains(&q_low))
            .cloned()
            .collect()
    }

    /// Word-aware search returning exact union boxes for single words and
    /// contiguous multi-word phrases backed by per-word coordinates.
    pub fn find_word_matches(&self, needle: &str) -> Vec<OcrWordHit> {
        let mut hits = Vec::new();
        for (line_index, line) in self.lines.iter().enumerate() {
            if let Some((start, end, rect)) = match_word_span(line, needle) {
                hits.push(OcrWordHit {
                    line_index,
                    start,
                    end,
                    rect,
                });
            }
        }
        hits
    }

    /// Fast zero-ms local safety scan against indexed screen text.
    pub fn contains_any_keyword(&self, keywords: &[&str]) -> Vec<String> {
        let mut hits = Vec::new();
        for &kw in keywords {
            let kw_low = kw.to_ascii_lowercase();
            if self
                .lines
                .iter()
                .any(|line| line.text.to_ascii_lowercase().contains(&kw_low))
            {
                hits.push(kw.to_string());
            }
        }
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_index_full_patch_and_keyword_lookup() {
        let mut idx = OcrIndex::new();
        idx.update_full(
            [1366, 768],
            vec![
                OcrLine {
                    text: "File Edit View".into(),
                    x: 10,
                    y: 8,
                    w: 120,
                    h: 18,
                    words: Vec::new(),
                },
                OcrLine {
                    text: "Submit Draft".into(),
                    x: 500,
                    y: 400,
                    w: 100,
                    h: 24,
                    words: Vec::new(),
                },
            ],
        );
        assert_eq!(idx.find("submit").len(), 1);
        assert_eq!(idx.find("FILE").len(), 1);

        // Dirty region covers Submit Draft at (500, 400); untouched "File Edit View" must survive.
        idx.merge_patch(
            [1366, 768],
            [480, 380, 200, 80],
            vec![OcrLine {
                text: "Confirm Delete".into(),
                x: 20,
                y: 20,
                w: 110,
                h: 24,
                words: Vec::new(),
            }],
        );

        assert_eq!(idx.find("Submit Draft").len(), 0);
        assert_eq!(idx.find("File Edit View").len(), 1);
        let hits = idx.find("confirm delete");
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].x, hits[0].y), (500, 400));
        assert_eq!(
            idx.contains_any_keyword(&["delete", "format"]),
            vec!["delete".to_string()]
        );
    }

    #[test]
    fn ocr_index_find_word_matches_and_patch_translation() {
        use crate::protocol::OcrWord;

        let mut idx = OcrIndex::new();
        idx.update_full(
            [1366, 768],
            vec![OcrLine {
                text: "I Seitenlayout".into(),
                x: 10,
                y: 8,
                w: 200,
                h: 24,
                words: vec![
                    OcrWord {
                        text: "I".into(),
                        x: 10,
                        y: 8,
                        w: 4,
                        h: 24,
                    },
                    OcrWord {
                        text: "Seitenlayout".into(),
                        x: 30,
                        y: 8,
                        w: 180,
                        h: 24,
                    },
                ],
            }],
        );

        let hits = idx.find_word_matches("seitenlayout");
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].start, hits[0].end), (1, 2));
        assert_eq!(hits[0].rect, [30, 8, 180, 24]);
        assert_eq!(hits[0].center(), [120, 20]);
        assert_eq!(
            match_word_span(&idx.lines[0], "I Seitenlayout"),
            Some((0, 2, [10, 8, 200, 24]))
        );
        assert!(idx.find_word_matches("Tabelle").is_empty());

        idx.merge_patch(
            [1366, 768],
            [480, 380, 200, 80],
            vec![OcrLine {
                text: "Als Tabelle formatieren".into(),
                x: 20,
                y: 20,
                w: 180,
                h: 24,
                words: vec![
                    OcrWord {
                        text: "Als".into(),
                        x: 20,
                        y: 20,
                        w: 18,
                        h: 24,
                    },
                    OcrWord {
                        text: "Tabelle,".into(),
                        x: 42,
                        y: 20,
                        w: 58,
                        h: 24,
                    },
                    OcrWord {
                        text: "formatieren".into(),
                        x: 104,
                        y: 20,
                        w: 76,
                        h: 24,
                    },
                ],
            }],
        );

        let hits = idx.find_word_matches("Als Tabelle formatieren");
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].start, hits[0].end), (0, 3));
        // Patch-local words must be translated just like the line box.
        assert_eq!(hits[0].rect, [500, 400, 160, 24]);
        assert_eq!(hits[0].center(), [580, 412]);
    }
}
