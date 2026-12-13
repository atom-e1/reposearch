#![forbid(unsafe_code)]

//! Compact minimap model and enclosing-symbol resolution (SPEC D-13,
//! STORIES S-08).
//!
//! [`MinimapSummary`] is deliberately independent of rendering. It stores:
//!
//! - a 1-based line count,
//! - a bounded set of at most [`MINIMAP_MAX_BINS`] line-density bars (so a
//!   pathological multi-megabyte file never forces one allocation per line),
//! - sorted, deduplicated match-line ticks, and
//! - a [`SymbolIndex`] for `O(log S)` enclosing-symbol lookup.
//!
//! Tick placement is inset from both edges and clamps the 1-based line into the
//! file. A hit on line 1 therefore lands at `MINIMAP_TICK_INSET`, a hit on the
//! last line lands at `height - MINIMAP_TICK_INSET`, and a 1 MiB single-line
//! minified file is simply a one-line summary with one tick (FT-26).

use std::mem::size_of;

use crate::lexer::{Symbol, SymbolIndex};

/// Maximum number of density bars retained for a minimap.
pub const MINIMAP_MAX_BINS: usize = 256;

/// Vertical inset used so first/last line ticks are never clipped at a canvas
/// edge.
pub const MINIMAP_TICK_INSET: f32 = 1.0;

/// One sorted match-line tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MinimapTick {
    /// 1-based line number, clamped to `[1, line_count]`.
    pub line: usize,
}

/// One fixed-width density bar spanning one or more lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MinimapBar {
    /// 1-based first line covered by the bar.
    pub start_line: usize,
    /// 1-based last line covered by the bar.
    pub end_line: usize,
    /// Longest line length in bytes covered by the bar.
    pub max_line_bytes: u32,
}

/// Compact, allocation-bounded minimap representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimapSummary {
    line_count: usize,
    byte_len: usize,
    bars: Vec<MinimapBar>,
    ticks: Vec<MinimapTick>,
    symbols: SymbolIndex,
}

impl Default for MinimapSummary {
    fn default() -> Self {
        Self::new("")
    }
}

impl MinimapSummary {
    /// Builds a summary for `text` with no symbols or match ticks.
    pub fn new(text: &str) -> Self {
        Self::build(text, &[], &[])
    }

    /// Builds a summary for `text` and `symbols` with no match ticks.
    pub fn with_symbols(text: &str, symbols: &[Symbol]) -> Self {
        Self::build(text, symbols, &[])
    }

    /// Builds the complete summary.
    ///
    /// `match_lines` are 1-based line numbers. Out-of-range values are clamped
    /// to the first/last line rather than dropped, so a stale hit can never
    /// crash or silently disappear from the minimap.
    pub fn build(text: &str, symbols: &[Symbol], match_lines: &[usize]) -> Self {
        let line_count = memchr::memchr_iter(b'\n', text.as_bytes()).count() + 1;
        let byte_len = text.len();
        let bars = build_bars(text, line_count);

        let mut ticks: Vec<MinimapTick> = match_lines
            .iter()
            .map(|line| MinimapTick {
                line: (*line).clamp(1, line_count),
            })
            .collect();
        ticks.sort_unstable_by_key(|tick| tick.line);
        ticks.dedup_by_key(|tick| tick.line);

        Self {
            line_count,
            byte_len,
            bars,
            ticks,
            symbols: SymbolIndex::from_slice(symbols),
        }
    }

    /// 1-based number of logical lines (always at least one).
    pub fn line_count(&self) -> usize {
        self.line_count
    }

    /// Total UTF-8 byte length of the analyzed text.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Bounded line-density bars.
    pub fn bars(&self) -> &[MinimapBar] {
        &self.bars
    }

    /// Sorted, deduplicated match ticks.
    pub fn ticks(&self) -> &[MinimapTick] {
        &self.ticks
    }

    /// Whether this summary's ticks match the normalized form of
    /// `match_lines`.
    ///
    /// Used by the live-file artifact cache: the heavy line bars and symbol
    /// index are identity-stable, but match ticks change with every query
    /// under the same freshness epoch.
    pub fn matches_match_lines(&self, match_lines: &[usize]) -> bool {
        let mut expected: Vec<usize> = match_lines
            .iter()
            .map(|line| (*line).clamp(1, self.line_count))
            .collect();
        expected.sort_unstable();
        expected.dedup();
        expected.len() == self.ticks.len()
            && expected
                .iter()
                .zip(self.ticks.iter())
                .all(|(line, tick)| *line == tick.line)
    }

    /// Indexed symbols.
    pub fn symbols(&self) -> &[Symbol] {
        self.symbols.symbols()
    }

    /// Resolves the innermost enclosing symbol for a 1-based line.
    pub fn enclosing_symbol(&self, line: usize) -> Option<&Symbol> {
        self.symbols.enclosing(line)
    }

    /// Returns the density bar containing `line`.
    pub fn bar_for_line(&self, line: usize) -> Option<&MinimapBar> {
        if self.bars.is_empty() {
            return None;
        }
        let line = line.clamp(1, self.line_count);
        let position = self.bars.partition_point(|bar| bar.end_line < line);
        self.bars.get(position)
    }

    /// Maps a 1-based line to a vertical pixel position inside `height`.
    ///
    /// The result is always finite and lies within
    /// `[MINIMAP_TICK_INSET, height - MINIMAP_TICK_INSET]` when `height` is
    /// large enough for the inset, so line 1 and the last line are never
    /// clipped off-canvas.
    pub fn tick_y(&self, line: usize, height: f32) -> f32 {
        if !height.is_finite() || height <= 0.0 {
            return 0.0;
        }
        let inset = MINIMAP_TICK_INSET.min(height / 2.0);
        let usable = (height - inset * 2.0).max(0.0);
        let fraction = if self.line_count <= 1 {
            0.0
        } else {
            let line = line.clamp(1, self.line_count);
            (line - 1) as f32 / (self.line_count - 1) as f32
        };
        (inset + fraction * usable).clamp(0.0, height)
    }

    /// Maps every match tick to a vertical pixel position inside `height`.
    pub fn tick_positions(&self, height: f32) -> Vec<f32> {
        self.ticks
            .iter()
            .map(|tick| self.tick_y(tick.line, height))
            .collect()
    }

    /// Approximate retained heap bytes for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.bars.len() * size_of::<MinimapBar>()
            + self.ticks.len() * size_of::<MinimapTick>()
            + self.symbols.estimated_bytes()
    }
}

fn build_bars(text: &str, line_count: usize) -> Vec<MinimapBar> {
    let bin_count = line_count.clamp(1, MINIMAP_MAX_BINS);
    let mut bars = Vec::with_capacity(bin_count);
    for bin in 0..bin_count {
        let start_line = 1 + (bin * line_count) / bin_count;
        let end_line = ((bin + 1) * line_count) / bin_count;
        bars.push(MinimapBar {
            start_line,
            end_line,
            max_line_bytes: 0,
        });
    }

    for (index, line) in text.split('\n').enumerate() {
        if index >= line_count {
            break;
        }
        let length = line.trim_end_matches('\r').len();
        let bin = (index * bin_count) / line_count;
        if let Some(bar) = bars.get_mut(bin) {
            bar.max_line_bytes = bar
                .max_line_bytes
                .max(u32::try_from(length).unwrap_or(u32::MAX));
        }
    }

    bars
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::lexer::extract_symbols;

    #[test]
    fn line_one_and_last_line_ticks_stay_on_canvas() {
        let summary = MinimapSummary::build("a\nb\nc\nd\n", &[], &[1, 4]);
        assert_eq!(summary.line_count(), 5);
        assert_eq!(summary.ticks().len(), 2);
        let height = 100.0;
        let first = summary.tick_y(1, height);
        let last = summary.tick_y(5, height);
        assert!(first >= 0.0 && first < height, "first tick={first}");
        assert!(last >= 0.0 && last <= height, "last tick={last}");
        assert!(first < last);
        for position in summary.tick_positions(height) {
            assert!(position >= 0.0 && position <= height, "{position}");
        }
    }

    #[test]
    fn pathological_single_line_minified_file_is_bounded_and_safe() {
        let text = "x".repeat(1_200_000);
        let symbols = extract_symbols("minified.js", &text);
        assert!(symbols.is_empty());
        let summary = MinimapSummary::build(&text, &symbols, &[1]);
        assert_eq!(summary.line_count(), 1);
        assert_eq!(summary.byte_len(), text.len());
        assert_eq!(summary.bars().len(), 1);
        assert_eq!(summary.ticks().len(), 1);
        assert!(summary.tick_y(1, 80.0).is_finite());
        assert!(summary.enclosing_symbol(1).is_none());
    }

    #[test]
    fn densely_tokenized_minified_line_does_not_panic() {
        let text = "var a=1;".repeat(140_000);
        assert!(text.len() > 1_000_000);
        assert!(!text.contains('\n'));
        let symbols = extract_symbols("minified.js", &text);
        let summary = MinimapSummary::build(&text, &symbols, &[1]);
        assert_eq!(summary.line_count(), 1);
        assert!(summary.tick_y(1, 40.0).is_finite());
        assert!(summary.enclosing_symbol(1).is_none());
    }

    #[test]
    fn out_of_range_and_zero_ticks_are_clamped() {
        let summary = MinimapSummary::build("a\nb\n", &[], &[0, 99]);
        assert_eq!(summary.ticks().len(), 2);
        assert_eq!(summary.ticks()[0].line, 1);
        assert_eq!(summary.ticks()[1].line, 3);
        assert_eq!(summary.tick_y(0, 50.0), summary.tick_y(1, 50.0));
        assert_eq!(summary.tick_y(99, 50.0), summary.tick_y(3, 50.0));
    }

    #[test]
    fn density_bars_are_bounded_and_cover_every_line() {
        let text = "line\n".repeat(10_000);
        let summary = MinimapSummary::build(&text, &[], &[]);
        assert!(summary.bars().len() <= MINIMAP_MAX_BINS);
        assert_eq!(summary.bars().first().map(|bar| bar.start_line), Some(1));
        assert_eq!(
            summary.bars().last().map(|bar| bar.end_line),
            Some(summary.line_count())
        );
        let mut previous_end = 0;
        for bar in summary.bars() {
            assert_eq!(bar.start_line, previous_end + 1);
            assert!(bar.end_line >= bar.start_line);
            previous_end = bar.end_line;
        }
    }

    #[test]
    fn enclosing_symbol_uses_sorted_binary_search() {
        let text = "class Outer:\n    def first(self):\n        pass\n\n    def second(self):\n        pass\n";
        let symbols = extract_symbols("app.py", text);
        let summary = MinimapSummary::build(text, &symbols, &[]);
        assert_eq!(
            summary
                .enclosing_symbol(2)
                .map(|symbol| symbol.name.as_str()),
            Some("first")
        );
        assert_eq!(
            summary
                .enclosing_symbol(3)
                .map(|symbol| symbol.name.as_str()),
            Some("first")
        );
        assert_eq!(
            summary
                .enclosing_symbol(4)
                .map(|symbol| symbol.name.as_str()),
            Some("Outer")
        );
        assert_eq!(
            summary
                .enclosing_symbol(5)
                .map(|symbol| symbol.name.as_str()),
            Some("second")
        );
    }

    #[test]
    fn zero_or_non_finite_heights_never_panic() {
        let summary = MinimapSummary::build("a\nb\n", &[], &[1, 2]);
        assert_eq!(summary.tick_y(1, 0.0), 0.0);
        assert_eq!(summary.tick_y(1, -5.0), 0.0);
        assert_eq!(summary.tick_y(1, f32::NAN), 0.0);
        assert_eq!(summary.tick_y(1, f32::INFINITY), 0.0);
    }
}
