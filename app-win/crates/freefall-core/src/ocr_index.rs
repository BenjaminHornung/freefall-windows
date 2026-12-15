use crate::protocol::OcrLine;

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
                },
                OcrLine {
                    text: "Submit Draft".into(),
                    x: 500,
                    y: 400,
                    w: 100,
                    h: 24,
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
}
