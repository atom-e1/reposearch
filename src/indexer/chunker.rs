#![forbid(unsafe_code)]

//! Bounded overlapping chunking with persisted byte ownership (D-02, S-06).
//!
//! A file is split into a sequence of chunks whose *primary* ranges tile the
//! input byte-for-byte, each at most [`ChunkLimits::max_lines`] lines and
//! [`ChunkLimits::max_bytes`] bytes. Chunks longer than the byte budget are
//! split only at UTF-8 scalar boundaries.
//!
//! Every chunk also carries an overlap tail copied from the start of the next
//! chunk's primary range, bounded by both [`ChunkLimits::overlap_lines`] and
//! [`ChunkLimits::overlap_bytes`]. The tail makes FTS phrases and substring
//! matches spanning a chunk boundary discoverable inside a single chunk.
//!
//! The persisted ownership fields are:
//!
//! * `start_byte` — absolute byte offset of `content[0]` in the file.
//! * `primary_byte_len` — length of the canonical, non-overlapping prefix owned
//!   by this chunk. `0 < primary_byte_len <= content.len()`.
//!
//! Consequently, concatenating `content.as_bytes()[..primary_byte_len]` for
//! every chunk in `chunk_seq` order reconstructs the original file exactly.
//! A search hit at `local_byte_offset` is canonically owned by a chunk if and
//! only if `local_byte_offset < primary_byte_len`; hits that start in the
//! overlap tail belong to the following chunk (D-02).

use crate::config::Config;

/// Limits controlling chunk primary stride and overlap tail size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkLimits {
    /// Maximum number of source lines touched by a chunk's primary range.
    pub max_lines: usize,
    /// Maximum byte length of a chunk's primary range.
    pub max_bytes: usize,
    /// Maximum number of source lines copied into the overlap tail.
    pub overlap_lines: usize,
    /// Maximum number of bytes copied into the overlap tail.
    pub overlap_bytes: usize,
}

impl ChunkLimits {
    /// Build limits from the validated application configuration.
    pub fn from_config(config: &Config) -> Self {
        Self {
            max_lines: config.chunk_lines,
            max_bytes: config.chunk_max_bytes,
            overlap_lines: config.chunk_overlap_lines,
            overlap_bytes: config.chunk_overlap_bytes,
        }
    }

    /// Keep the chunker making progress even if a caller bypasses
    /// [`Config::validate`] and passes a zero stride.
    fn normalized(self) -> Self {
        Self {
            max_lines: self.max_lines.max(1),
            max_bytes: self.max_bytes.max(1),
            overlap_lines: self.overlap_lines,
            overlap_bytes: self.overlap_bytes,
        }
    }
}

impl Default for ChunkLimits {
    fn default() -> Self {
        Self {
            max_lines: 100,
            max_bytes: 32 * 1024,
            overlap_lines: 8,
            overlap_bytes: 4096,
        }
    }
}

impl From<&Config> for ChunkLimits {
    fn from(config: &Config) -> Self {
        Self::from_config(config)
    }
}

/// One indexed chunk with exact line and byte ownership metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// 0-based sequence within the file.
    pub chunk_seq: usize,
    /// 1-based line containing `content[0]` (`start_byte`).
    pub start_line: usize,
    /// 1-based line containing the last byte of the primary range.
    pub primary_end_line: usize,
    /// 1-based line containing the last byte of `content` (primary + tail).
    /// Always `>= primary_end_line`.
    pub end_line: usize,
    /// 0-based UTF-8 byte offset of `content[0]` within the file.
    pub start_byte: usize,
    /// Exact byte length of the canonical non-overlap prefix owned by this
    /// chunk. Always in `1..=content.len()`.
    pub primary_byte_len: usize,
    /// Primary bytes plus the overlap tail copied from the next primary range.
    pub content: String,
}

impl Chunk {
    /// The canonical, non-overlapping text owned by this chunk.
    pub fn primary_text(&self) -> &str {
        debug_assert!(self.content.is_char_boundary(self.primary_byte_len));
        &self.content[..self.primary_byte_len]
    }

    /// The canonical, non-overlapping bytes owned by this chunk.
    pub fn primary_bytes(&self) -> &[u8] {
        &self.content.as_bytes()[..self.primary_byte_len]
    }

    /// Absolute byte offset just past this chunk's primary range.
    pub fn primary_end_byte(&self) -> usize {
        self.start_byte + self.primary_byte_len
    }

    /// Absolute byte offset just past this chunk's content (including tail).
    pub fn content_end_byte(&self) -> usize {
        self.start_byte + self.content.len()
    }
}

/// Split `text` using the limits in `config` (D-02).
///
/// Empty input produces no chunks because every chunk must own at least one
/// byte (`0 < primary_byte_len`).
pub fn chunk_text(text: &str, config: &Config) -> Vec<Chunk> {
    chunk_with_limits(text, ChunkLimits::from_config(config))
}

/// Split `text` using explicit limits.
///
/// This is the implementation entry point used by [`chunk_text`] and by tests
/// that need smaller strides. Zero line/byte strides are normalized to one so
/// the function always makes progress.
pub fn chunk_with_limits(text: &str, limits: ChunkLimits) -> Vec<Chunk> {
    if text.is_empty() {
        return Vec::new();
    }

    let limits = limits.normalized();
    let lines = LineIndex::new(text);
    let mut ranges = Vec::new();

    let mut primary_start = 0;
    while primary_start < text.len() {
        let primary_end = primary_end(text, &lines, primary_start, &limits);
        debug_assert!(primary_end > primary_start);
        debug_assert!(primary_end <= text.len());
        ranges.push((primary_start, primary_end));
        primary_start = primary_end;
    }

    let mut chunks = Vec::with_capacity(ranges.len());
    for (chunk_seq, &(start_byte, primary_end_byte)) in ranges.iter().enumerate() {
        let content_end = match ranges.get(chunk_seq + 1) {
            Some(&(next_start, next_primary_end)) => {
                debug_assert_eq!(next_start, primary_end_byte);
                overlap_end(text, &lines, next_start, next_primary_end, &limits)
            }
            None => primary_end_byte,
        };

        let primary_byte_len = primary_end_byte - start_byte;
        debug_assert!(primary_byte_len > 0);
        debug_assert!(primary_byte_len <= content_end - start_byte);
        debug_assert!(text.is_char_boundary(start_byte));
        debug_assert!(text.is_char_boundary(primary_end_byte));
        debug_assert!(text.is_char_boundary(content_end));

        chunks.push(Chunk {
            chunk_seq,
            start_line: lines.line_number_at(start_byte),
            primary_end_line: lines.line_number_at(primary_end_byte - 1),
            end_line: lines.line_number_at(content_end - 1),
            start_byte,
            primary_byte_len,
            content: text[start_byte..content_end].to_owned(),
        });
    }

    chunks
}

/// Reassemble the canonical bytes of `chunks` in `chunk_seq` order.
///
/// For chunks produced from a single file this returns the original file text
/// exactly (D-02's lossless primary-byte reassembly).
pub fn reassemble_primary(chunks: &[Chunk]) -> String {
    let total = chunks
        .iter()
        .map(|chunk| chunk.primary_byte_len)
        .sum::<usize>();
    let mut reassembled = String::with_capacity(total);
    for chunk in chunks {
        reassembled.push_str(chunk.primary_text());
    }
    reassembled
}

/// Count source lines using the same line boundaries as the chunker.
///
/// A trailing newline terminates the final line rather than creating an empty
/// extra line; empty input has zero lines.
pub fn line_count(text: &str) -> usize {
    LineIndex::new(text).len()
}

/// Byte offsets of line starts plus helpers for line lookup.
struct LineIndex<'a> {
    text: &'a str,
    starts: Vec<usize>,
}

impl<'a> LineIndex<'a> {
    fn new(text: &'a str) -> Self {
        let mut starts = Vec::new();
        if !text.is_empty() {
            starts.push(0);
            for (offset, byte) in text.bytes().enumerate() {
                // A newline at the end of the file terminates the last line;
                // it does not start an additional empty line.
                if byte == b'\n' && offset + 1 < text.len() {
                    starts.push(offset + 1);
                }
            }
        }
        Self { text, starts }
    }

    fn len(&self) -> usize {
        self.starts.len()
    }

    /// 0-based index of the line containing `offset`.
    fn line_index(&self, offset: usize) -> usize {
        debug_assert!(offset < self.text.len());
        // `starts[0] == 0`, so `partition_point` is always at least one.
        self.starts.partition_point(|start| *start <= offset) - 1
    }

    /// 1-based line number containing `offset`.
    fn line_number_at(&self, offset: usize) -> usize {
        self.line_index(offset) + 1
    }

    /// Byte offset just past the line at `index`, including its newline.
    fn line_end(&self, index: usize) -> usize {
        self.starts
            .get(index + 1)
            .copied()
            .unwrap_or(self.text.len())
    }
}

/// Choose the end of the primary range beginning at `start`.
///
/// Complete lines are added while both the line and byte budgets allow. When
/// the first line alone exceeds the byte budget (a `> max_bytes` single line),
/// the range is split at the largest UTF-8 scalar boundary at or before the
/// byte cap. When later lines no longer fit, the range ends on the preceding
/// line boundary so ordinary chunks stay line-aligned.
fn primary_end(text: &str, lines: &LineIndex<'_>, start: usize, limits: &ChunkLimits) -> usize {
    let mut cursor = start;
    let mut lines_used = 0;

    while cursor < text.len() && lines_used < limits.max_lines {
        let line_index = lines.line_index(cursor);
        let line_end = lines.line_end(line_index);
        let remaining_bytes = limits.max_bytes.saturating_sub(cursor - start);
        let line_len = line_end - cursor;

        if line_len <= remaining_bytes {
            cursor = line_end;
            lines_used += 1;
            continue;
        }

        // The rest of this line does not fit in the remaining byte budget.
        // Only the first line of a chunk may be split mid-line; later lines
        // are left for the next chunk so line-based strides remain aligned.
        if lines_used == 0 {
            let byte_cap = start.saturating_add(limits.max_bytes).min(line_end);
            let split = floor_char_boundary(text, byte_cap);
            cursor = if split > start {
                split
            } else {
                // The byte cap falls inside the first scalar; advancing to the
                // next boundary is the only way to make progress. Production
                // limits (32 KiB) are far larger than any UTF-8 scalar.
                ceil_char_boundary(text, byte_cap)
            };
        }
        break;
    }

    cursor
}

/// End of the overlap tail copied from the next primary range.
///
/// The tail is a prefix of the next primary range, capped by both the line and
/// byte overlap limits so that it always remains within that next range.
fn overlap_end(
    text: &str,
    lines: &LineIndex<'_>,
    next_start: usize,
    next_primary_end: usize,
    limits: &ChunkLimits,
) -> usize {
    if next_start >= next_primary_end || limits.overlap_lines == 0 || limits.overlap_bytes == 0 {
        return next_start;
    }

    let mut end = next_primary_end;

    // Line cap: include at most `overlap_lines` source lines, counting a
    // partial first line as one line when the next primary starts mid-line.
    let mut cursor = next_start;
    for _ in 0..limits.overlap_lines {
        if cursor >= text.len() {
            break;
        }
        cursor = lines.line_end(lines.line_index(cursor));
    }
    end = end.min(cursor);

    // Byte cap, trimmed back to a UTF-8 scalar boundary.
    let byte_cap = next_start
        .saturating_add(limits.overlap_bytes)
        .min(text.len());
    end = end.min(floor_char_boundary(text, byte_cap));

    end.max(next_start)
}

fn floor_char_boundary(text: &str, offset: usize) -> usize {
    let mut offset = offset.min(text.len());
    while offset > 0 && !text.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

fn ceil_char_boundary(text: &str, offset: usize) -> usize {
    let mut offset = offset.min(text.len());
    while offset < text.len() && !text.is_char_boundary(offset) {
        offset += 1;
    }
    offset
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    fn numbered_lines(count: usize) -> String {
        (1..=count)
            .map(|line| format!("line {line:03}\n"))
            .collect()
    }

    /// Independent line-number calculation for assertions.
    fn expected_line_number(text: &str, offset: usize) -> usize {
        text.as_bytes()[..offset]
            .iter()
            .filter(|byte| **byte == b'\n')
            .count()
            + 1
    }

    fn assert_chunk_invariants(text: &str, chunks: &[Chunk], limits: ChunkLimits) {
        if text.is_empty() {
            assert!(chunks.is_empty());
            return;
        }

        let mut next_primary_start = 0;
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_seq, index, "chunk sequence");

            assert!(chunk.primary_byte_len > 0, "primary must be non-empty");
            assert!(
                chunk.primary_byte_len <= chunk.content.len(),
                "primary must fit inside content"
            );
            assert!(chunk.primary_byte_len <= limits.max_bytes.max(1));

            assert_eq!(
                chunk.start_byte, next_primary_start,
                "primary ranges must tile the file"
            );
            assert!(
                text.is_char_boundary(chunk.start_byte),
                "start_byte must be a char boundary"
            );
            assert!(
                text.is_char_boundary(chunk.start_byte + chunk.primary_byte_len),
                "primary end must be a char boundary"
            );
            assert!(
                text.is_char_boundary(chunk.content_end_byte()),
                "content end must be a char boundary"
            );

            assert_eq!(
                chunk.content,
                text[chunk.start_byte..chunk.content_end_byte()],
                "content must be a contiguous source slice"
            );
            assert_eq!(
                chunk.primary_text(),
                &text[chunk.start_byte..chunk.primary_end_byte()],
                "primary text must be the canonical source slice"
            );

            assert_eq!(
                chunk.start_line,
                expected_line_number(text, chunk.start_byte)
            );
            assert_eq!(
                chunk.primary_end_line,
                expected_line_number(text, chunk.primary_end_byte() - 1)
            );
            assert_eq!(
                chunk.end_line,
                expected_line_number(text, chunk.content_end_byte() - 1)
            );
            assert!(
                chunk.end_line >= chunk.primary_end_line,
                "end_line includes the overlap tail"
            );

            let overlap_bytes = chunk.content.len() - chunk.primary_byte_len;
            assert!(
                overlap_bytes <= limits.overlap_bytes,
                "overlap tail exceeds byte cap"
            );

            next_primary_start += chunk.primary_byte_len;
        }

        assert_eq!(
            next_primary_start,
            text.len(),
            "primary ranges must cover the whole file"
        );
        assert_eq!(
            reassemble_primary(chunks),
            text,
            "primary reassembly must be lossless"
        );
    }

    #[test]
    fn empty_input_produces_no_chunks() {
        assert_eq!(line_count(""), 0);
        assert!(chunk_text("", &Config::default()).is_empty());
    }

    #[test]
    fn line_count_matches_trailing_newline_semantics() {
        assert_eq!(line_count(""), 0);
        assert_eq!(line_count("a"), 1);
        assert_eq!(line_count("a\n"), 1);
        assert_eq!(line_count("a\nb"), 2);
        assert_eq!(line_count("\n"), 1);
        assert_eq!(line_count("\n\n"), 2);
        assert_eq!(line_count("a\n\nb\n"), 3);
    }

    #[test]
    fn two_hundred_line_file_produces_two_chunks_with_eight_line_overlap() {
        let text = numbered_lines(200);
        let chunks = chunk_text(&text, &Config::default());

        assert_eq!(chunks.len(), 2, "expected two primary strides");

        let first = &chunks[0];
        assert_eq!(first.chunk_seq, 0);
        assert_eq!(first.start_line, 1);
        assert_eq!(first.primary_end_line, 100);
        assert_eq!(
            first.end_line, 108,
            "eight overlap lines from lines 101..=108"
        );
        assert_eq!(first.start_byte, 0);
        assert_eq!(first.primary_byte_len, "line 001\n".len() * 100);
        assert_eq!(first.content, text[..first.content.len()]);
        assert_eq!(first.content.len(), "line 001\n".len() * 108);

        let second = &chunks[1];
        assert_eq!(second.chunk_seq, 1);
        assert_eq!(second.start_line, 101);
        assert_eq!(second.primary_end_line, 200);
        assert_eq!(second.end_line, 200);
        assert_eq!(second.start_byte, first.primary_byte_len);
        assert_eq!(second.primary_byte_len, text.len() - second.start_byte);
        assert_eq!(second.content, text[second.start_byte..]);

        assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
    }

    #[test]
    fn multiline_needle_across_chunk_boundary_is_inside_first_chunk() {
        let mut lines: Vec<String> = (1..=220)
            .map(|line| format!("filler {line:03}\n"))
            .collect();
        lines[99] = "alpha_start\n".to_owned();
        lines[100] = "beta_end\n".to_owned();
        let text = lines.concat();

        let chunks = chunk_text(&text, &Config::default());
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].primary_end_line, 100);
        assert_eq!(chunks[0].end_line, 108);
        assert!(
            chunks[0].content.contains("alpha_start\nbeta_end\n"),
            "the boundary-spanning needle must fit in the 8-line overlap tail"
        );
        assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
    }

    #[test]
    fn forty_kib_single_line_splits_on_char_boundaries_with_4096_byte_overlap() {
        // 3-byte CJK and 4-byte emoji scalars make the 32 KiB cap land inside
        // a scalar, exercising the boundary trim.
        let pattern = "漢字🙂abc";
        let mut text = String::new();
        while text.len() < 40 * 1024 {
            text.push_str(pattern);
        }
        assert!(!text.contains('\n'));

        let chunks = chunk_text(&text, &Config::default());
        assert_eq!(chunks.len(), 2, "40 KiB line needs two primary pieces");

        let first = &chunks[0];
        let second = &chunks[1];
        assert_eq!(first.start_line, 1);
        assert_eq!(first.primary_end_line, 1);
        assert_eq!(first.end_line, 1, "the whole file is one logical line");
        assert_eq!(second.start_line, 1);
        assert_eq!(second.primary_end_line, 1);
        assert_eq!(second.end_line, 1);

        assert_eq!(first.start_byte, 0);
        assert!(first.primary_byte_len <= 32 * 1024);
        assert_eq!(second.start_byte, first.primary_byte_len);
        assert_eq!(second.primary_byte_len, text.len() - second.start_byte);
        assert_eq!(second.start_byte, first.primary_end_byte());

        let overlap = first.content.len() - first.primary_byte_len;
        let expected_overlap_end = floor_char_boundary(&text, first.primary_byte_len + 4096);
        assert_eq!(
            first.content.len(),
            expected_overlap_end,
            "single-line overlap must extend as far as the 4096-byte cap allows"
        );
        assert!(
            (4090..=4096).contains(&overlap),
            "overlap should be capped at 4096 bytes after UTF-8 trimming, got {overlap}"
        );
        assert!(
            first.content.len() <= 32 * 1024 + 4096,
            "chunk content must respect the combined bound"
        );

        assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
    }

    #[test]
    fn overlap_tail_respects_both_line_and_byte_caps() {
        // Each line exceeds 1 KiB, so eight full overlap lines would exceed
        // the 4096-byte cap and the byte cap must win.
        let mut text = String::new();
        for line in 1..=80 {
            text.push_str(&format!("{line:03}{}\n", "x".repeat(1000)));
        }

        let chunks = chunk_text(&text, &Config::default());
        assert!(chunks.len() > 1);
        let first = &chunks[0];
        let overlap = first.content.len() - first.primary_byte_len;
        assert_eq!(overlap, 4096, "byte cap is the binding overlap limit");
        assert!(
            first.end_line - first.primary_end_line <= 8,
            "overlap may touch at most eight additional lines"
        );
        assert!(first.end_line > first.primary_end_line);
        assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
    }

    #[test]
    fn custom_line_limit_and_overlap_are_applied() {
        let text = numbered_lines(10);
        let limits = ChunkLimits {
            max_lines: 3,
            max_bytes: 32 * 1024,
            overlap_lines: 2,
            overlap_bytes: 4096,
        };

        let chunks = chunk_with_limits(&text, limits);
        assert_eq!(chunks.len(), 4);

        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].primary_end_line, 3);
        assert_eq!(chunks[0].end_line, 5);
        assert_eq!(chunks[1].start_line, 4);
        assert_eq!(chunks[1].primary_end_line, 6);
        assert_eq!(chunks[1].end_line, 8);
        assert_eq!(chunks[2].start_line, 7);
        assert_eq!(chunks[2].primary_end_line, 9);
        assert_eq!(chunks[2].end_line, 10);
        assert_eq!(chunks[3].start_line, 10);
        assert_eq!(chunks[3].primary_end_line, 10);
        assert_eq!(chunks[3].end_line, 10);

        assert_chunk_invariants(&text, &chunks, limits);
    }

    #[test]
    fn last_line_without_trailing_newline_is_owned_exactly_once() {
        let text = format!("{}tail", numbered_lines(150));
        let chunks = chunk_text(&text, &Config::default());

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].primary_end_line, 151);
        assert_eq!(chunks[1].end_line, 151);
        assert_eq!(chunks[1].content, text[chunks[1].start_byte..]);
        assert!(chunks[1].content.ends_with("tail"));
        assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
    }

    #[test]
    fn char_boundaries_hold_for_many_file_shapes() {
        let shapes = [
            String::from("short"),
            String::from("a\n"),
            String::from("\n\n\n"),
            "🙂".repeat(20_000),
            "漢\n".repeat(10_000),
            numbered_lines(1),
            numbered_lines(100),
            numbered_lines(101),
            numbered_lines(250),
            format!("{}{}", "x".repeat(40_000), "🙂\n"),
            format!("é{}", "a".repeat(70_000)),
        ];

        for text in shapes {
            let chunks = chunk_text(&text, &Config::default());
            assert_chunk_invariants(&text, &chunks, ChunkLimits::default());
        }
    }

    #[test]
    fn tiny_byte_limit_still_makes_progress_and_stays_utf8_safe() {
        let text = "🙂éx漢";
        let limits = ChunkLimits {
            max_lines: 100,
            max_bytes: 1,
            overlap_lines: 8,
            overlap_bytes: 4096,
        };

        let chunks = chunk_with_limits(text, limits);
        assert!(!chunks.is_empty());
        assert_eq!(reassemble_primary(&chunks), text);

        for chunk in &chunks {
            assert!(chunk.primary_byte_len > 0);
            assert!(text.is_char_boundary(chunk.start_byte));
            assert!(text.is_char_boundary(chunk.start_byte + chunk.primary_byte_len));
            assert_eq!(
                chunk.content,
                text[chunk.start_byte..chunk.content_end_byte()]
            );
        }
    }

    #[test]
    fn tail_is_always_a_prefix_of_the_next_primary_range() {
        let text = numbered_lines(220);
        let chunks = chunk_text(&text, &Config::default());

        for pair in chunks.windows(2) {
            let current = &pair[0];
            let next = &pair[1];
            assert_eq!(current.primary_end_byte(), next.start_byte);

            let tail = &current.content[current.primary_byte_len..];
            assert!(
                next.content.starts_with(tail),
                "overlap tail must be copied from the next primary range"
            );
        }
    }
}
