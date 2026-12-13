#![forbid(unsafe_code)]

//! Defensive scanning of FTS5 `highlight()` marker text (D-09, S-09).
//!
//! SQLite FTS5 can annotate matches in text (`highlight(table, 0, char(2),
//! char(3))`) but does not expose byte offsets through SQL. This module turns
//! that annotated text back into exact byte spans in the *original*, unmarked
//! chunk content.
//!
//! The scanner never trusts the annotated string blindly:
//!
//! * When `original` contains no literal `\x02`/`\x03` bytes, every marker is
//!   a delimiter; content bytes are verified against `original` as the scan
//!   advances.
//! * When `original` contains a literal marker byte, bytes are compared with
//!   `original[orig_pos]` first. Equal bytes (including literal control bytes)
//!   are consumed as content; only unmatched marker bytes are delimiters.
//!   The running original offset only advances after a verified content byte,
//!   so marker ambiguity can never desynchronize offsets beyond the original.
//!
//! `highlight()` wraps a whole phrase in one marker pair and each separate
//! query term in its own pair, so each returned span is exactly one match
//! occurrence. Spans are returned in source order.

/// Start-of-match marker produced by `char(2)` in the SQL query.
pub const START_MARKER: u8 = 0x02;

/// End-of-match marker produced by `char(3)` in the SQL query.
pub const END_MARKER: u8 = 0x03;

/// One highlighted span resolved against the original chunk content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchSpan {
    /// 0-based byte offset of the first matched byte in `original`.
    pub start_byte: usize,
    /// 0-based byte offset just past the last matched byte in `original`.
    pub end_byte: usize,
    /// 1-based line of `start_byte`.
    pub start_line: usize,
    /// 1-based line containing the final matched byte.
    pub end_line: usize,
}

/// Resolve every highlighted span in `marked` against `original`.
///
/// The returned offsets always index `original`, never `marked`. Calls are
/// total: malformed marker text, stray delimiters, and content mismatches are
/// handled defensively without panicking.
///
/// This is the exact function specified by S-09; it returns
/// `(start_byte, start_line)` pairs and is the API used by the search layer.
pub fn resolve_match_lines(marked: &str, original: &str) -> Vec<(usize, usize)> {
    resolve_match_spans(marked, original)
        .into_iter()
        .map(|span| (span.start_byte, span.start_line))
        .collect()
}

/// Resolve every highlighted span, including its end offset and end line.
pub fn resolve_match_spans(marked: &str, original: &str) -> Vec<MatchSpan> {
    let original_has_literal_markers =
        memchr::memchr2(START_MARKER, END_MARKER, original.as_bytes()).is_some();

    let spans = if original_has_literal_markers {
        scan_with_verified_content(marked, original)
    } else {
        scan_fast(marked, original)
    };
    if spans.is_empty() {
        return Vec::new();
    }

    let lines = LineIndex::new(original);
    spans
        .into_iter()
        .filter(|(start, end)| end >= start)
        .map(|(start, end)| {
            let last_byte = if end > start { end - 1 } else { start };
            MatchSpan {
                start_byte: start,
                end_byte: end,
                start_line: lines.line_number_at(start),
                end_line: lines.line_number_at(last_byte),
            }
        })
        .collect()
}

/// Fast path for ordinary UTF-8 source text: markers are always delimiters.
/// Uses SIMD `memchr2` to jump straight between marker bytes and verifies
/// intervening content runs in bulk when identical.
fn scan_fast(marked: &str, original: &str) -> Vec<(usize, usize)> {
    let marked = marked.as_bytes();
    let original = original.as_bytes();
    let mut spans = Vec::new();
    let mut position = 0;
    let mut original_position = 0;
    let mut open_start = None;

    while position < marked.len() {
        let next_marker = memchr::memchr2(START_MARKER, END_MARKER, &marked[position..])
            .map_or(marked.len(), |rel| position + rel);
        let run_len = next_marker - position;
        if run_len > 0 {
            let run = &marked[position..next_marker];
            if original_position + run_len <= original.len()
                && &original[original_position..original_position + run_len] == run
            {
                original_position += run_len;
            } else {
                // Defensive byte-by-byte verification when annotated text
                // diverges from original.
                for &byte in run {
                    if original_position < original.len() && original[original_position] == byte {
                        original_position += 1;
                    }
                }
            }
            position = next_marker;
        }
        if position < marked.len() {
            match marked[position] {
                START_MARKER => {
                    open_start.get_or_insert(original_position);
                    position += 1;
                }
                END_MARKER => {
                    if let Some(start) = open_start.take() {
                        spans.push((start, original_position));
                    }
                    position += 1;
                }
                _ => unreachable!("memchr2 only matches START_MARKER or END_MARKER"),
            }
        }
    }

    spans
}

/// Defensive path for content that itself contains literal `\x02`/`\x03`.
fn scan_with_verified_content(marked: &str, original: &str) -> Vec<(usize, usize)> {
    let marked = marked.as_bytes();
    let original = original.as_bytes();
    let mut spans = Vec::new();
    let mut position = 0;
    let mut original_position = 0;
    let mut open_start = None;

    while position < marked.len() {
        let byte = marked[position];

        if original_position < original.len() && original[original_position] == byte {
            // Verified content, including a literal control character.
            original_position += 1;
            position += 1;
            continue;
        }

        match byte {
            START_MARKER => {
                open_start.get_or_insert(original_position);
                position += 1;
            }
            END_MARKER => {
                if let Some(start) = open_start.take() {
                    spans.push((start, original_position));
                }
                position += 1;
            }
            _ => {
                // Unexpected annotated byte. Skipping it cannot desynchronize
                // the verified original offset.
                position += 1;
            }
        }
    }

    spans
}

/// Byte-offset to 1-based line/column helper using the chunker's line model.
///
/// A trailing newline terminates the final line rather than starting an extra
/// empty line, matching [`crate::indexer::chunker::line_count`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineIndex {
    starts: Vec<usize>,
    text_len: usize,
}

impl LineIndex {
    /// Build a line index for `text` using SIMD newline scanning.
    pub fn new(text: &str) -> Self {
        let mut starts = Vec::new();
        if !text.is_empty() {
            starts.push(0);
            let bytes = text.as_bytes();
            let last_idx = bytes.len() - 1;
            for offset in memchr::memchr_iter(b'\n', bytes) {
                if offset < last_idx {
                    starts.push(offset + 1);
                }
            }
        }
        Self {
            starts,
            text_len: text.len(),
        }
    }

    /// Number of lines, using the same trailing-newline semantics as the
    /// chunker. Empty text has zero lines.
    pub fn line_count(&self) -> usize {
        self.starts.len()
    }

    /// 1-based line number containing `offset`.
    ///
    /// Offsets beyond the end of the text are clamped to the final byte so
    /// callers mapping exclusive end offsets cannot panic.
    pub fn line_number_at(&self, offset: usize) -> usize {
        if self.starts.is_empty() {
            return 1;
        }
        let offset = offset.min(self.text_len.saturating_sub(1));
        self.starts.partition_point(|start| *start <= offset)
    }

    /// Byte offset of the first byte of the line containing `offset`.
    pub fn line_start_offset(&self, offset: usize) -> usize {
        if self.starts.is_empty() {
            return 0;
        }
        let offset = offset.min(self.text_len.saturating_sub(1));
        let line = self.line_number_at(offset);
        self.starts[line - 1]
    }

    /// 1-based byte column of `offset` within its line.
    pub fn column_at(&self, offset: usize) -> usize {
        offset
            .saturating_sub(self.line_start_offset(offset))
            .saturating_add(1)
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn resolves_multiple_spans_and_lines() {
        let original = "alpha needle beta\nsecond needle\n";
        let marked = "alpha \x02needle\x03 beta\nsecond \x02needle\x03\n";
        assert_eq!(resolve_match_lines(marked, original), vec![(6, 1), (25, 2)]);
    }

    #[test]
    fn resolves_phrase_span_containing_newlines() {
        let original = "aa\nbb\ncc dd";
        let marked = "\x02aa\nbb\ncc\x03 dd";
        let spans = resolve_match_spans(marked, original);
        assert_eq!(
            spans,
            vec![MatchSpan {
                start_byte: 0,
                end_byte: 8,
                start_line: 1,
                end_line: 3,
            }]
        );
    }

    #[test]
    fn literal_markers_outside_matches_are_consumed_as_content() {
        let original = "alpha \x02 literal \x03 needle";
        let marked = "alpha \x02 literal \x03 \x02needle\x03";
        assert_eq!(resolve_match_lines(marked, original), vec![(18, 1)]);
    }

    #[test]
    fn literal_marker_immediately_before_a_match_stays_aligned() {
        let original = "x\x02needle";
        let marked = "x\x02\x02needle\x03";
        assert_eq!(resolve_match_lines(marked, original), vec![(2, 1)]);
    }

    #[test]
    fn unmatched_delimiters_and_mismatches_do_not_panic() {
        assert!(resolve_match_lines("plain", "plain").is_empty());
        assert!(resolve_match_lines("\x02unterminated", "unterminated").is_empty());
        assert!(resolve_match_lines("abc\x03def", "abcdef").is_empty());
        assert_eq!(
            resolve_match_lines("\x02ab\x03X", "abZ"),
            vec![(0, 1)],
            "verified prefix is retained despite a defensive mismatch"
        );
    }

    #[test]
    fn line_index_uses_chunker_trailing_newline_semantics() {
        assert_eq!(LineIndex::new("").line_count(), 0);
        assert_eq!(LineIndex::new("a").line_count(), 1);
        assert_eq!(LineIndex::new("a\n").line_count(), 1);
        assert_eq!(LineIndex::new("a\nb").line_count(), 2);
        assert_eq!(LineIndex::new("\n\n").line_count(), 2);

        let index = LineIndex::new("ab\ncd\nef");
        assert_eq!(index.line_number_at(0), 1);
        assert_eq!(index.line_number_at(2), 1);
        assert_eq!(index.line_number_at(3), 2);
        assert_eq!(index.line_number_at(6), 3);
        assert_eq!(index.line_number_at(usize::MAX), 3);
        assert_eq!(index.column_at(0), 1);
        assert_eq!(index.column_at(2), 3);
        assert_eq!(index.column_at(3), 1);
        assert_eq!(index.column_at(7), 2);
    }

    #[test]
    fn line_index_handles_utf8_bytes_without_character_rounding() {
        let text = "éé\n日本語";
        let index = LineIndex::new(text);
        assert_eq!(index.line_number_at(0), 1);
        assert_eq!(index.line_number_at(4), 1);
        assert_eq!(index.line_number_at(5), 2);
        assert_eq!(index.column_at(8), 4);
    }
}
