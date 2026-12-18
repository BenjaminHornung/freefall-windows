use crate::protocol::OcrLine;

fn is_trim_punctuation(c: char) -> bool {
    // ASCII punctuation plus common Unicode punctuation (Spanish marks, German
    // and French quotes, bullets, dashes, ellipses, fullwidth/CJK brackets).
    // Combining marks (`Mn`, e.g. U+0301) are intentionally excluded so
    // decomposed diacritics like `e\u{0301}` are preserved.
    c.is_ascii_punctuation()
        || matches!(
            c,
            '¡'
                | '¿'
                | '«'
                | '»'
                | '·'
                | '\u{2010}'..='\u{2027}'
                | '\u{2030}'..='\u{205E}'
                | '\u{3001}'..='\u{3003}'
                | '\u{3008}'..='\u{301F}'
                | '\u{FF01}'..='\u{FF0F}'
                | '\u{FF1A}'..='\u{FF20}'
                | '\u{FF3B}'..='\u{FF40}'
                | '\u{FF5B}'..='\u{FF65}'
        )
}

fn ocr_tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|token| token.trim_matches(is_trim_punctuation).to_lowercase())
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
    if needle_tokens.is_empty() {
        return None;
    }
    // Flatten each word into its normalized tokens while remembering the
    // owning word index, so a single OcrWord containing several tokens still
    // participates in contiguous phrase matching.
    let mut flat: Vec<(usize, String)> = Vec::new();
    for (word_index, word) in line.words.iter().enumerate() {
        for token in ocr_tokens(&word.text) {
            flat.push((word_index, token));
        }
    }
    if flat.len() < needle_tokens.len() {
        return None;
    }
    for start_token in 0..=(flat.len() - needle_tokens.len()) {
        let window = &flat[start_token..start_token + needle_tokens.len()];
        let matches = window
            .iter()
            .zip(&needle_tokens)
            .all(|((_, token), needle)| token == needle);
        if !matches {
            continue;
        }
        let start = window.first()?.0;
        let end = window.last()?.0 + 1;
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

    #[test]
    fn ocr_word_matching_preserves_decomposed_accents_and_flattens_multi_token_words() {
        use crate::protocol::OcrWord;

        let line = OcrLine {
            text: "Cafe\u{0301} menu Apply Changes".into(),
            x: 0,
            y: 0,
            w: 130,
            h: 20,
            words: vec![
                OcrWord {
                    text: "«Cafe\u{0301}»".into(),
                    x: 0,
                    y: 0,
                    w: 40,
                    h: 20,
                },
                OcrWord {
                    text: "Apply Changes".into(),
                    x: 50,
                    y: 0,
                    w: 80,
                    h: 20,
                },
            ],
        };

        // Decomposed accent (e + combining acute) must survive punctuation trimming.
        assert_eq!(
            match_word_span(&line, "cafe\u{0301}"),
            Some((0, 1, [0, 0, 40, 20]))
        );
        // Whitespace inside a single OcrWord flattens into separate tokens.
        assert_eq!(
            match_word_span(&line, "apply"),
            Some((1, 2, [50, 0, 80, 20]))
        );
        assert_eq!(
            match_word_span(&line, "apply changes"),
            Some((1, 2, [50, 0, 80, 20]))
        );
        // Phrase spanning the multi-token word still unions the exact words.
        assert_eq!(
            match_word_span(&line, "Cafe\u{0301} Apply"),
            Some((0, 2, [0, 0, 130, 20]))
        );
        // Missing words do not match.
        assert_eq!(match_word_span(&line, "Apply Menu"), None);
    }

    #[test]
    fn ocr_word_matching_trims_unicode_punctuation_and_preserves_combining_marks() {
        use crate::protocol::OcrWord;

        let line = OcrLine {
            text: "„Datei“ ¿Seguro? ¡Hola! • · ‹x› «y» — – …".into(),
            x: 0,
            y: 0,
            w: 400,
            h: 20,
            words: vec![
                OcrWord {
                    text: "„Datei“".into(),
                    x: 0,
                    y: 0,
                    w: 60,
                    h: 20,
                },
                OcrWord {
                    text: "¿Seguro?".into(),
                    x: 70,
                    y: 0,
                    w: 60,
                    h: 20,
                },
                OcrWord {
                    text: "¡Hola!".into(),
                    x: 140,
                    y: 0,
                    w: 50,
                    h: 20,
                },
                OcrWord {
                    text: "•E\u{0301}lan·".into(),
                    x: 200,
                    y: 0,
                    w: 60,
                    h: 20,
                },
            ],
        };

        assert_eq!(match_word_span(&line, "datei"), Some((0, 1, [0, 0, 60, 20])));
        assert_eq!(
            match_word_span(&line, "¿Seguro?"),
            Some((1, 2, [70, 0, 60, 20]))
        );
        assert_eq!(match_word_span(&line, "Seguro"), Some((1, 2, [70, 0, 60, 20])));
        assert_eq!(
            match_word_span(&line, "¡Hola!"),
            Some((2, 3, [140, 0, 50, 20]))
        );
        assert_eq!(match_word_span(&line, "Hola"), Some((2, 3, [140, 0, 50, 20])));
        // Bullets/punctuation around a decomposed combining acute (U+0301) are
        // trimmed while the combining mark itself survives.
        assert_eq!(
            match_word_span(&line, "e\u{0301}lan"),
            Some((3, 4, [200, 0, 60, 20]))
        );
        assert_eq!(
            match_word_span(&line, "•e\u{0301}lan·"),
            Some((3, 4, [200, 0, 60, 20]))
        );

        let all_punct = ocr_tokens("„Datei“ ‚x‘ ¿y? ¡z! • · ‹a› «b» — – …");
        assert_eq!(all_punct, vec!["datei", "x", "y", "z", "a", "b"]);
    }
}
