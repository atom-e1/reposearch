//! Floating quick-preview popover for the tree canvas (SPEC D-04, D-06b,
//! STORIES S-16, FT-48).
//!
//! The popover renders only content that already arrived through the bounded
//! UI [`HydrationMap`](reposearch_gui_core::worker::HydrationMap). It never
//! touches the filesystem, never opens a database, and never receives raw
//! bytes from anywhere except a verified `HydratedFile` produced by the
//! background `LiveFileWorker`.
//!
//! # Placement
//!
//! [`place_popover`] is a pure function that clamps the popover strictly
//! inside the window viewport (with a fixed margin), choosing the preferred
//! side of the anchor and then clamping both axes. It is unit-tested with
//! anchors at every viewport corner, a tiny viewport, and a degenerate anchor.
//!
//! # Stale and blocked files
//!
//! When the live file is stale (`live_mtime_ns != indexed_mtime_ns`) the
//! popover still renders the current verified text with a visible `stale`
//! badge and applies [`clamp_utf8_span`] to every match span, so shifted or
//! adversarial byte offsets can never panic. Secret-excluded, extra-ignored,
//! binary, or otherwise blocked files render a structured blocked state with
//! zero content bytes.

use std::ops::Range;

use egui::{Align2, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use reposearch_gui_core::{
    lexer::{HighlightKind, HighlightSpan},
    live_file::{clamp_utf8_span, HydratedFile, HydrationState, LiveFileBlock},
};

use crate::theme::Palette;

/// Preferred popover width in points.
pub const QUICK_PREVIEW_WIDTH: f32 = 452.0;
/// Maximum popover height in points (content is clipped beyond this).
pub const QUICK_PREVIEW_MAX_HEIGHT: f32 = 320.0;
/// Minimum distance kept between the popover and the window edge.
pub const QUICK_PREVIEW_MARGIN: f32 = 8.0;
/// Header height in points.
pub const QUICK_PREVIEW_HEADER_HEIGHT: f32 = 22.0;
/// One code-line row height in points.
pub const QUICK_PREVIEW_LINE_HEIGHT: f32 = 15.0;
/// Footer (Open Line button) height in points.
pub const QUICK_PREVIEW_FOOTER_HEIGHT: f32 = 30.0;
/// Inner padding in points.
pub const QUICK_PREVIEW_PADDING: f32 = 10.0;
/// Lines rendered before the match line.
pub const QUICK_PREVIEW_LINES_BEFORE: usize = 2;
/// Lines rendered after the match line.
pub const QUICK_PREVIEW_LINES_AFTER: usize = 5;
/// Code font size.
pub const QUICK_PREVIEW_FONT_SIZE: f32 = 11.0;
/// Maximum bytes rendered from one (possibly minified) line.
pub const QUICK_PREVIEW_MAX_LINE_BYTES: usize = 512;

/// Identity of the selected leaf the popover describes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewTarget {
    /// Indexed `files.id`.
    pub file_id: i64,
    /// Repository-relative path.
    pub rel_path: String,
    /// 1-based target line.
    pub line: usize,
    /// 1-based byte column of the match start (or 1 for a whole symbol).
    pub column: usize,
    /// Global 0-based byte offset used only for the highlight.
    pub byte_offset: usize,
    /// Match length in bytes (zero renders no match highlight).
    pub match_byte_len: usize,
}

#[cfg(test)]
impl PreviewTarget {
    /// Creates a target at line 1, column 1.
    pub fn new(file_id: i64, rel_path: impl Into<String>, line: usize) -> Self {
        Self {
            file_id,
            rel_path: rel_path.into(),
            line: line.max(1),
            column: 1,
            byte_offset: 0,
            match_byte_len: 0,
        }
    }

    /// Sets the exact match coordinates from a search hit.
    pub fn with_match(mut self, column: usize, byte_offset: usize, match_byte_len: usize) -> Self {
        self.column = column.max(1);
        self.byte_offset = byte_offset;
        self.match_byte_len = match_byte_len;
        self
    }
}

/// One highlight span expressed relative to a rendered line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewSpan {
    /// Byte offset into [`PreviewLine::text`].
    pub start: usize,
    /// Byte offset one past the span.
    pub end: usize,
    /// Highlight class.
    pub kind: HighlightKind,
}

/// One rendered code line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewLine {
    /// 1-based line number.
    pub number: usize,
    /// Line text without the trailing newline.
    pub text: String,
    /// Syntax highlight spans relative to `text`.
    pub spans: Vec<PreviewSpan>,
    /// Match range relative to `text`, already UTF-8 clamped.
    pub match_range: Option<Range<usize>>,
    /// True for the target line.
    pub is_match: bool,
}

/// What the popover body currently renders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewBody {
    /// A hydration request is in flight.
    Loading,
    /// The background worker rejected the file; no bytes are attached.
    Blocked {
        /// Stable machine-readable reason code.
        code: String,
        /// Human-readable diagnostic.
        message: String,
    },
    /// Verified content is available.
    Ready {
        /// Rendered lines around the target.
        lines: Vec<PreviewLine>,
        /// True when the live file differs from the indexed mtime.
        stale: bool,
    },
    /// The live-file pipeline is not attached in this session.
    Unavailable {
        /// Human-readable diagnostic.
        message: String,
    },
}

impl PreviewBody {
    /// Number of body rows used for popover sizing.
    pub fn row_count(&self) -> usize {
        match self {
            Self::Loading => 3,
            Self::Blocked { .. } | Self::Unavailable { .. } => 2,
            Self::Ready { lines, .. } => lines.len().max(1),
        }
    }

    /// True for a structured blocked/unavailable state.
    #[cfg(test)]
    pub fn is_blocked(&self) -> bool {
        matches!(self, Self::Blocked { .. } | Self::Unavailable { .. })
    }
}

/// Action requested by the popover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuickPreviewAction {
    /// Launch the configured editor at the target line.
    OpenLine {
        /// Indexed `files.id`.
        file_id: i64,
        /// Repository-relative path.
        rel_path: String,
        /// 1-based line to open.
        line: u32,
        /// 1-based column to open.
        column: u32,
    },
}

/// Builds the rendered popover body from the current UI hydration state.
pub fn build_preview_body(state: Option<&HydrationState>, target: &PreviewTarget) -> PreviewBody {
    match state {
        None | Some(HydrationState::Loading) => PreviewBody::Loading,
        Some(HydrationState::Blocked(block)) => blocked_body(block),
        Some(HydrationState::Ready(file)) => ready_body(file, target),
    }
}

fn blocked_body(block: &LiveFileBlock) -> PreviewBody {
    PreviewBody::Blocked {
        code: block.code().to_owned(),
        message: block.message.clone(),
    }
}

/// Builds the ready body, clamping every byte span to valid UTF-8 boundaries.
fn ready_body(file: &HydratedFile, target: &PreviewTarget) -> PreviewBody {
    let text = file.text();
    let line_count = file.line_count().max(1);
    let line = target.line.clamp(1, line_count);
    let first = line.saturating_sub(QUICK_PREVIEW_LINES_BEFORE).max(1);
    let last = line
        .saturating_add(QUICK_PREVIEW_LINES_AFTER)
        .min(line_count);

    // Collect one extra start so the final rendered row ends at its own
    // newline instead of swallowing every remaining line.
    let starts = line_starts(text, last.saturating_add(1));
    let match_global = if target.match_byte_len == 0 {
        None
    } else {
        Some(clamp_utf8_span(
            text,
            target.byte_offset,
            target.match_byte_len,
        ))
    };

    let mut lines = Vec::with_capacity(last.saturating_sub(first) + 1);
    for number in first..=last {
        let Some(start) = starts.get(number - 1).copied() else {
            continue;
        };
        let end = line_end(text, starts.get(number).copied().unwrap_or(text.len()));
        if start > end || end > text.len() {
            continue;
        }
        let mut line_text = text[start..end].to_owned();
        if line_text.ends_with('\r') {
            line_text.pop();
        }
        if line_text.len() > QUICK_PREVIEW_MAX_LINE_BYTES {
            let mut cut = QUICK_PREVIEW_MAX_LINE_BYTES;
            while cut > 0 && !line_text.is_char_boundary(cut) {
                cut -= 1;
            }
            line_text.truncate(cut);
            line_text.push('…');
        }
        let line_len = line_text.len();
        let spans = relative_spans(file.highlights.spans(), start, start + line_len);
        let match_range = match_global.as_ref().and_then(|range| {
            let local_start = range.start.max(start);
            let local_end = range.end.min(start + line_len);
            if local_start < local_end {
                Some(local_start - start..local_end - start)
            } else {
                None
            }
        });
        lines.push(PreviewLine {
            number,
            text: line_text,
            spans,
            match_range,
            is_match: number == line,
        });
    }

    PreviewBody::Ready {
        lines,
        stale: file.stale,
    }
}

/// Byte offset of the first character of every line up to `max_line`.
fn line_starts(text: &str, max_line: usize) -> Vec<usize> {
    let mut starts = Vec::with_capacity(max_line.max(1));
    starts.push(0);
    let mut offset = 0usize;
    for segment in text.split_inclusive('\n') {
        offset += segment.len();
        if starts.len() >= max_line {
            break;
        }
        starts.push(offset);
    }
    starts
}

/// End offset of a line, excluding its trailing `\n` (and a preceding `\r`).
fn line_end(text: &str, next_start: usize) -> usize {
    let mut end = next_start.min(text.len());
    if end > 0 && text.as_bytes().get(end - 1) == Some(&b'\n') {
        end -= 1;
        if end > 0 && text.as_bytes().get(end - 1) == Some(&b'\r') {
            end -= 1;
        }
    }
    end
}

fn relative_spans(spans: &[HighlightSpan], line_start: usize, line_end: usize) -> Vec<PreviewSpan> {
    let mut relative = Vec::new();
    for span in spans {
        if span.end <= line_start || span.start >= line_end {
            continue;
        }
        let start = span.start.max(line_start) - line_start;
        let end = span.end.min(line_end) - line_start;
        if start < end {
            relative.push(PreviewSpan {
                start,
                end,
                kind: span.kind,
            });
        }
    }
    relative
}

/// Splits one rendered line into non-overlapping paint segments, taking both
/// syntax spans and the match highlight into account.
pub fn line_segments(line: &PreviewLine) -> Vec<(String, Option<HighlightKind>, bool)> {
    let len = line.text.len();
    if len == 0 {
        return Vec::new();
    }
    let mut boundaries = vec![0usize, len];
    for span in &line.spans {
        if span.start < len && line.text.is_char_boundary(span.start) {
            boundaries.push(span.start);
        }
        if span.end < len && line.text.is_char_boundary(span.end) {
            boundaries.push(span.end);
        }
    }
    if let Some(range) = &line.match_range {
        if range.start < len && line.text.is_char_boundary(range.start) {
            boundaries.push(range.start);
        }
        if range.end <= len && line.text.is_char_boundary(range.end) {
            boundaries.push(range.end);
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();

    let mut segments = Vec::new();
    for window in boundaries.windows(2) {
        let (start, end) = (window[0], window[1]);
        if start >= end {
            continue;
        }
        let is_match = line
            .match_range
            .as_ref()
            .is_some_and(|range| start >= range.start && end <= range.end);
        let kind = line
            .spans
            .iter()
            .find(|span| span.start <= start && span.end >= end)
            .map(|span| span.kind);
        segments.push((line.text[start..end].to_owned(), kind, is_match));
    }
    segments
}

/// Clamps `desired` inside `viewport` (with `margin`), preferring the
/// bottom-right of `anchor`.
pub fn place_popover(anchor: Rect, desired: Vec2, viewport: Rect, margin: f32) -> Rect {
    let viewport = Rect::from_min_max(
        Pos2::new(
            viewport.min.x.min(viewport.max.x),
            viewport.min.y.min(viewport.max.y),
        ),
        Pos2::new(
            viewport.min.x.max(viewport.max.x),
            viewport.min.y.max(viewport.max.y),
        ),
    );
    let margin = if margin.is_finite() {
        margin.max(0.0)
    } else {
        0.0
    };
    let max_width = (viewport.width() - margin * 2.0).max(1.0);
    let max_height = (viewport.height() - margin * 2.0).max(1.0);
    let size = Vec2::new(
        desired.x.clamp(1.0, max_width),
        desired.y.clamp(1.0, max_height),
    );

    let right = anchor.max.x + margin;
    let left = anchor.min.x - margin - size.x;
    let mut x = if right + size.x <= viewport.max.x - margin {
        right
    } else {
        left
    };
    let below = anchor.max.y + margin;
    let above = anchor.min.y - margin - size.y;
    let mut y = if below + size.y <= viewport.max.y - margin {
        below
    } else if above >= viewport.min.y + margin {
        above
    } else {
        below
    };

    let min_x = viewport.min.x + margin;
    let max_x = (viewport.max.x - margin - size.x).max(min_x);
    let min_y = viewport.min.y + margin;
    let max_y = (viewport.max.y - margin - size.y).max(min_y);
    x = x.clamp(min_x, max_x);
    y = y.clamp(min_y, max_y);

    Rect::from_min_size(Pos2::new(x, y), size)
}

/// Preferred popover size for a given number of body rows.
pub fn desired_size(row_count: usize) -> Vec2 {
    Vec2::new(
        QUICK_PREVIEW_WIDTH,
        (QUICK_PREVIEW_PADDING * 2.0
            + QUICK_PREVIEW_HEADER_HEIGHT
            + row_count as f32 * QUICK_PREVIEW_LINE_HEIGHT
            + QUICK_PREVIEW_FOOTER_HEIGHT)
            .min(QUICK_PREVIEW_MAX_HEIGHT),
    )
}

/// Computes the clamped popover rectangle for an anchor and row count.
pub fn popover_rect(viewport: Rect, anchor: Rect, row_count: usize) -> Rect {
    place_popover(
        anchor.expand(2.0),
        desired_size(row_count),
        viewport,
        QUICK_PREVIEW_MARGIN,
    )
}

/// The `Open Line N` button rectangle inside a popover.
pub fn open_button_rect(popover: Rect, line: usize) -> Rect {
    let inner = popover.shrink(QUICK_PREVIEW_PADDING);
    let label = format!("Open Line {}", line.max(1));
    let width = (label.chars().count() as f32 * 6.6 + 18.0).max(84.0);
    Rect::from_min_size(
        Pos2::new(
            inner.max.x - width,
            inner.max.y - QUICK_PREVIEW_FOOTER_HEIGHT + 6.0,
        ),
        Vec2::new(width, 22.0),
    )
}

/// Paints the popover for `body` near `anchor`, returning a user action.
pub fn show(
    ctx: &egui::Context,
    palette: &Palette,
    viewport: Rect,
    anchor: Rect,
    target: &PreviewTarget,
    body: &PreviewBody,
) -> Option<QuickPreviewAction> {
    let rect = popover_rect(viewport, anchor, body.row_count());
    let id = egui::Id::unique((
        "reposearch_quick_preview",
        target.file_id,
        target.line,
        body.row_count(),
    ));

    let area = egui::Area::new(id)
        .order(egui::Order::Middle)
        .fixed_pos(rect.min)
        .constrain(false)
        .interactable(true);

    let result = area.show(ctx, |ui| {
        ui.set_min_size(rect.size());
        let paint_rect = Rect::from_min_size(ui.min_rect().min, rect.size());
        let painter = ui.painter().with_clip_rect(paint_rect.intersect(viewport));

        // Elevated card with a faint cyan focus ring.
        painter.rect_filled(paint_rect, 10.0, palette.elevated);
        painter.rect_stroke(
            paint_rect,
            10.0,
            Stroke::new(1.0, palette.hairline),
            StrokeKind::Inside,
        );
        painter.rect_stroke(
            paint_rect.shrink(0.5),
            10.0,
            Stroke::new(1.0, palette.cyan.gamma_multiply(0.25)),
            StrokeKind::Outside,
        );

        let inner = paint_rect.shrink(QUICK_PREVIEW_PADDING);
        let mut y = inner.min.y;

        // Header: path, line, stale badge.
        let title = format!("{}:{}", truncate(&target.rel_path, 54), target.line.max(1));
        painter.text(
            Pos2::new(inner.min.x, y + 2.0),
            Align2::LEFT_TOP,
            title,
            FontId::monospace(11.0),
            palette.text,
        );
        if let PreviewBody::Ready { stale: true, .. } = body {
            let badge =
                Rect::from_min_size(Pos2::new(inner.max.x - 52.0, y), Vec2::new(52.0, 15.0));
            painter.rect_filled(badge, 4.0, palette.amber.gamma_multiply(0.22));
            painter.text(
                badge.center(),
                Align2::CENTER_CENTER,
                "stale",
                FontId::monospace(9.5),
                palette.amber,
            );
        }
        y += QUICK_PREVIEW_HEADER_HEIGHT;

        match body {
            PreviewBody::Loading => {
                for row in 0..3 {
                    let row_rect = Rect::from_min_size(
                        Pos2::new(
                            inner.min.x + 28.0,
                            y + row as f32 * QUICK_PREVIEW_LINE_HEIGHT,
                        ),
                        Vec2::new(
                            (inner.width() - 40.0).max(8.0) * (0.9 - row as f32 * 0.18),
                            7.0,
                        ),
                    );
                    painter.rect_filled(row_rect, 3.0, palette.faint.gamma_multiply(0.28));
                }
                painter.text(
                    Pos2::new(inner.min.x, y + 3.0 * QUICK_PREVIEW_LINE_HEIGHT + 2.0),
                    Align2::LEFT_TOP,
                    "loading verified preview…",
                    FontId::monospace(10.0),
                    palette.muted,
                );
            }
            PreviewBody::Blocked { code, message } => {
                painter.text(
                    Pos2::new(inner.min.x, y),
                    Align2::LEFT_TOP,
                    format!("blocked · {code}"),
                    FontId::monospace(10.5),
                    palette.danger,
                );
                painter.text(
                    Pos2::new(inner.min.x, y + QUICK_PREVIEW_LINE_HEIGHT + 2.0),
                    Align2::LEFT_TOP,
                    truncate(message, 78),
                    FontId::monospace(10.0),
                    palette.muted,
                );
            }
            PreviewBody::Unavailable { message } => {
                painter.text(
                    Pos2::new(inner.min.x, y),
                    Align2::LEFT_TOP,
                    "unavailable · live preview worker",
                    FontId::monospace(10.5),
                    palette.amber,
                );
                painter.text(
                    Pos2::new(inner.min.x, y + QUICK_PREVIEW_LINE_HEIGHT + 2.0),
                    Align2::LEFT_TOP,
                    truncate(message, 78),
                    FontId::monospace(10.0),
                    palette.muted,
                );
            }
            PreviewBody::Ready { lines, .. } => {
                for line in lines {
                    let row_rect = Rect::from_min_size(
                        Pos2::new(inner.min.x, y),
                        Vec2::new(inner.width(), QUICK_PREVIEW_LINE_HEIGHT),
                    );
                    if line.is_match {
                        painter.rect_filled(row_rect, 2.0, palette.amber.gamma_multiply(0.12));
                    }
                    painter.text(
                        Pos2::new(inner.min.x + 26.0, y),
                        Align2::RIGHT_TOP,
                        format!("{:>4}", line.number),
                        FontId::monospace(QUICK_PREVIEW_FONT_SIZE),
                        palette.faint,
                    );
                    let mut x = inner.min.x + 34.0;
                    for (text, kind, is_match) in line_segments(line) {
                        if x >= inner.max.x {
                            break;
                        }
                        let color = match kind {
                            Some(HighlightKind::Keyword) => palette.amber,
                            Some(HighlightKind::Type) => palette.cyan,
                            Some(HighlightKind::String) => palette.success,
                            Some(HighlightKind::Comment) => palette.faint,
                            Some(HighlightKind::Number) => palette.amber.gamma_multiply(0.85),
                            Some(HighlightKind::Heading) => palette.cyan,
                            None => palette.text,
                        };
                        let galley = painter.layout_no_wrap(
                            text.clone(),
                            FontId::monospace(QUICK_PREVIEW_FONT_SIZE),
                            if is_match { palette.text } else { color },
                        );
                        if is_match {
                            painter.rect_filled(
                                Rect::from_min_size(
                                    Pos2::new(x - 1.0, y - 1.0),
                                    galley.size() + Vec2::new(2.0, 2.0),
                                ),
                                2.0,
                                palette.amber.gamma_multiply(0.28),
                            );
                        }
                        painter.galley(Pos2::new(x, y), galley.clone(), color);
                        x += galley.size().x;
                    }
                    y += QUICK_PREVIEW_LINE_HEIGHT;
                }
            }
        }

        // Footer action: "Open Line N". Only verified content may launch an
        // editor; blocked/loading/unavailable states deliberately expose no
        // action that could hand a rejected path to an external process.
        if !matches!(body, PreviewBody::Ready { .. }) {
            return None;
        }
        let button_label = format!("Open Line {}", target.line.max(1));
        let button_rect = open_button_rect(rect, target.line);
        let response = ui.interact(button_rect, ui.scope_id().with("open_line"), Sense::click());
        painter.rect_filled(
            button_rect,
            5.0,
            if response.hovered() {
                palette.elevated_hover
            } else {
                palette.elevated_active
            },
        );
        painter.rect_stroke(
            button_rect,
            5.0,
            Stroke::new(
                1.0,
                if response.hovered() {
                    palette.cyan
                } else {
                    palette.hairline
                },
            ),
            StrokeKind::Inside,
        );
        painter.text(
            button_rect.center(),
            Align2::CENTER_CENTER,
            button_label,
            FontId::monospace(10.0),
            palette.text,
        );

        if response.clicked() {
            Some(QuickPreviewAction::OpenLine {
                file_id: target.file_id,
                rel_path: target.rel_path.clone(),
                line: u32::try_from(target.line.max(1)).unwrap_or(u32::MAX),
                column: u32::try_from(target.column.max(1)).unwrap_or(u32::MAX),
            })
        } else {
            None
        }
    });

    result.inner
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut truncated: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    truncated.push('…');
    truncated
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reposearch_gui_core::{
        lexer,
        live_file::{BlockReason, LiveFileBlock, LiveFileCacheKey},
        minimap::MinimapSummary,
    };

    use super::*;
    use crate::theme::OBSIDIAN;

    fn viewport() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))
    }

    fn hydrated(file_id: i64, rel_path: &str, text: &str, stale: bool) -> Arc<HydratedFile> {
        let symbols = lexer::scan_symbols(rel_path, text);
        let highlights = lexer::highlight(rel_path, text);
        let minimap = MinimapSummary::build(text, &symbols, &[]);
        let content: Arc<str> = Arc::from(text);
        Arc::new(HydratedFile {
            file_id,
            freshness_epoch: 1,
            config_generation: 0,
            db_dev: 1,
            db_ino: 2,
            repo_root_dev: 101,
            repo_root_ino: 201,
            rel_path: rel_path.to_owned(),
            live_dev: 1,
            live_ino: file_id as u64,
            live_mtime_ns: 1,
            live_ctime_ns: 1,
            live_size_bytes: text.len() as u64,
            indexed_mtime_ns: if stale { 0 } else { 1 },
            stale,
            content,
            symbols: Arc::from(symbols),
            highlights: Arc::new(highlights),
            minimap: Arc::new(minimap),
            cache_key: LiveFileCacheKey {
                db_dev: 1,
                db_ino: 2,
                freshness_epoch: 1,
                repo_root_dev: 101,
                repo_root_ino: 201,
                rel_path: rel_path.to_owned(),
                file_id,
                live_dev: 1,
                live_ino: file_id as u64,
                live_mtime_ns: 1,
                live_ctime_ns: 1,
                live_size_bytes: text.len() as u64,
                config_generation: 0,
            },
        })
    }

    #[test]
    fn popover_is_strictly_clamped_at_every_viewport_corner() {
        let viewport = viewport();
        let desired = Vec2::new(QUICK_PREVIEW_WIDTH, 210.0);
        let margin = QUICK_PREVIEW_MARGIN;

        for anchor in [
            Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(1220.0, 0.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(0.0, 776.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(1220.0, 776.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(620.0, 388.0), Vec2::new(60.0, 24.0)),
        ] {
            let placed = place_popover(anchor.expand(2.0), desired, viewport, margin);
            assert!(placed.min.x >= viewport.min.x + margin - f32::EPSILON);
            assert!(placed.min.y >= viewport.min.y + margin - f32::EPSILON);
            assert!(placed.max.x <= viewport.max.x - margin + f32::EPSILON);
            assert!(placed.max.y <= viewport.max.y - margin + f32::EPSILON);
            assert!(placed.width() > 0.0 && placed.height() > 0.0);
        }
    }

    #[test]
    fn popover_shrinks_inside_a_tiny_viewport_instead_of_overflowing() {
        let viewport = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(180.0, 120.0));
        let anchor = Rect::from_min_size(Pos2::new(120.0, 90.0), Vec2::new(40.0, 20.0));
        let placed = place_popover(
            anchor,
            Vec2::new(QUICK_PREVIEW_WIDTH, QUICK_PREVIEW_MAX_HEIGHT),
            viewport,
            QUICK_PREVIEW_MARGIN,
        );
        assert!(placed.width() <= viewport.width() - QUICK_PREVIEW_MARGIN * 2.0);
        assert!(placed.height() <= viewport.height() - QUICK_PREVIEW_MARGIN * 2.0);
        assert!(viewport.contains_rect(placed));
    }

    #[test]
    fn blocked_and_loading_bodies_are_structured_and_byte_free() {
        let target = PreviewTarget::new(7, "src/secret.rs", 3);
        let block = LiveFileBlock::new(BlockReason::SecretExcluded, "content secret pattern");
        let blocked = build_preview_body(Some(&HydrationState::Blocked(block)), &target);
        match &blocked {
            PreviewBody::Blocked { code, message } => {
                assert_eq!(code, "secret_excluded");
                assert!(message.contains("content secret"));
            }
            other => panic!("expected blocked body, got {other:?}"),
        }
        assert!(blocked.is_blocked());
        assert!(matches!(
            build_preview_body(None, &target),
            PreviewBody::Loading
        ));
        assert!(matches!(
            build_preview_body(Some(&HydrationState::Loading), &target),
            PreviewBody::Loading
        ));
    }

    #[test]
    fn ready_body_renders_lines_around_the_match_and_flags_stale() {
        let text = "fn alpha() {\n    let needle = 1;\n}\n";
        let file = hydrated(7, "src/lib.rs", text, true);
        let needle_offset = text.find("needle").expect("needle");
        let target = PreviewTarget::new(7, "src/lib.rs", 2).with_match(9, needle_offset, 6);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        match body {
            PreviewBody::Ready { lines, stale } => {
                assert!(stale);
                assert!(lines.iter().any(|line| line.is_match && line.number == 2));
                let line = lines.iter().find(|line| line.number == 2).unwrap();
                assert_eq!(line.match_range, Some(8..14));
                assert!(line.text.starts_with("    let needle"));
                assert!(line
                    .spans
                    .iter()
                    .any(|span| span.kind == HighlightKind::Keyword));
            }
            other => panic!("expected ready body, got {other:?}"),
        }
    }

    #[test]
    fn last_rendered_row_does_not_swallow_remaining_lines() {
        let text = (1..=12)
            .map(|line| format!("line{line}\n"))
            .collect::<String>();
        let file = hydrated(13, "src/long.rs", &text, false);
        let target = PreviewTarget::new(13, "src/long.rs", 1);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        match body {
            PreviewBody::Ready { lines, .. } => {
                assert!(lines.len() >= 5);
                for line in &lines {
                    assert!(
                        !line.text.contains('\n'),
                        "row {} swallowed newlines: {:?}",
                        line.number,
                        line.text
                    );
                }
                assert_eq!(lines.last().unwrap().number, 1 + QUICK_PREVIEW_LINES_AFTER);
                assert_eq!(
                    lines.last().unwrap().text,
                    format!("line{}", 1 + QUICK_PREVIEW_LINES_AFTER)
                );
            }
            other => panic!("expected ready body, got {other:?}"),
        }
    }

    #[test]
    fn pathological_single_line_files_are_rendered_with_a_bounded_line() {
        let text = "x".repeat(8_000);
        let file = hydrated(21, "src/min.js", &text, false);
        let target = PreviewTarget::new(21, "src/min.js", 1);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        match body {
            PreviewBody::Ready { lines, .. } => {
                assert_eq!(lines.len(), 1);
                assert!(
                    lines[0].text.len() <= QUICK_PREVIEW_MAX_LINE_BYTES + '…'.len_utf8(),
                    "single-line preview must be bounded, got {} bytes",
                    lines[0].text.len()
                );
                assert!(lines[0].text.ends_with('…'));
                let _ = line_segments(&lines[0]);
            }
            other => panic!("expected ready body, got {other:?}"),
        }
    }

    #[test]
    fn stale_match_offsets_are_utf8_clamped_and_never_panic() {
        let text = "αβγ\nlet café = \"💡\";\n";
        let file = hydrated(9, "src/unicode.rs", text, true);
        let target = PreviewTarget::new(9, "src/unicode.rs", 2).with_match(
            1,
            text.len().saturating_sub(1),
            999,
        );
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        match body {
            PreviewBody::Ready { lines, .. } => {
                let line = lines.iter().find(|line| line.is_match).unwrap();
                if let Some(range) = &line.match_range {
                    assert!(range.end <= line.text.len());
                    assert!(line.text.is_char_boundary(range.start));
                    assert!(line.text.is_char_boundary(range.end));
                }
                let _ = line_segments(line);
            }
            other => panic!("expected ready body, got {other:?}"),
        }
    }

    #[test]
    fn rendered_segments_split_match_and_syntax_spans() {
        let line = PreviewLine {
            number: 1,
            text: "let needle = 1;".to_owned(),
            spans: vec![
                PreviewSpan {
                    start: 0,
                    end: 3,
                    kind: HighlightKind::Keyword,
                },
                PreviewSpan {
                    start: 4,
                    end: 10,
                    kind: HighlightKind::String,
                },
            ],
            match_range: Some(4..10),
            is_match: true,
        };
        let segments = line_segments(&line);
        assert!(segments
            .iter()
            .any(|(text, _, is_match)| text == "needle" && *is_match));
        assert!(segments
            .iter()
            .any(|(text, kind, _)| text == "let" && *kind == Some(HighlightKind::Keyword)));
    }

    #[test]
    fn popover_area_rect_stays_inside_the_window_viewport_at_every_corner() {
        let ctx = egui::Context::default();
        let palette = &OBSIDIAN;
        let viewport = viewport();
        let target = PreviewTarget::new(7, "src/lib.rs", 2);
        let file = hydrated(7, "src/lib.rs", "fn a() {}\nfn b() {}\n", false);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        let id = egui::Id::unique((
            "reposearch_quick_preview",
            target.file_id,
            target.line,
            body.row_count(),
        ));

        for anchor in [
            Rect::from_min_size(Pos2::new(2.0, 2.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(1218.0, 2.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(2.0, 774.0), Vec2::new(60.0, 24.0)),
            Rect::from_min_size(Pos2::new(1218.0, 774.0), Vec2::new(60.0, 24.0)),
        ] {
            let mut action = None;
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    action = show(ui.ctx(), palette, viewport, anchor, &target, &body);
                },
            )
            .drop_without_applying_deltas();
            assert!(action.is_none());
            let area_rect = ctx
                .memory(|memory| memory.area_rect(id))
                .expect("quick preview area was shown");
            assert!(
                area_rect.min.x >= viewport.min.x + QUICK_PREVIEW_MARGIN - 0.5,
                "popover left edge escaped the viewport: {area_rect:?}"
            );
            assert!(
                area_rect.min.y >= viewport.min.y + QUICK_PREVIEW_MARGIN - 0.5,
                "popover top edge escaped the viewport: {area_rect:?}"
            );
            assert!(
                area_rect.max.x <= viewport.max.x - QUICK_PREVIEW_MARGIN + 0.5,
                "popover right edge escaped the viewport: {area_rect:?}"
            );
            assert!(
                area_rect.max.y <= viewport.max.y - QUICK_PREVIEW_MARGIN + 0.5,
                "popover bottom edge escaped the viewport: {area_rect:?}"
            );
        }
    }

    #[test]
    fn open_line_button_emits_the_editor_action_for_ready_content() {
        let ctx = egui::Context::default();
        let viewport = viewport();
        let target = PreviewTarget::new(7, "src/lib.rs", 2);
        let file = hydrated(7, "src/lib.rs", "fn a() {}\nfn b() {}\n", false);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);
        let anchor = Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(180.0, 24.0));
        let popover = popover_rect(viewport, anchor, body.row_count());
        let button = open_button_rect(popover, target.line);
        let press = button.center();

        let mut actions = Vec::new();
        let mut run = |events: Vec<egui::Event>, time: f64| {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    time: Some(time),
                    events,
                    focused: true,
                    ..Default::default()
                },
                |ui| {
                    if let Some(action) =
                        show(ui.ctx(), &OBSIDIAN, viewport, anchor, &target, &body)
                    {
                        actions.push(action);
                    }
                },
            )
            .drop_without_applying_deltas();
        };
        run(vec![egui::Event::PointerMoved(press)], 0.0);
        // The Area's button must be registered on the frame before the press
        // so egui's hit-test snapshot can route the click.
        run(vec![egui::Event::PointerMoved(press)], 0.05);
        run(
            vec![egui::Event::PointerButton {
                pos: press,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            0.1,
        );
        run(
            vec![egui::Event::PointerButton {
                pos: press,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            0.2,
        );

        assert!(actions.iter().any(|action| matches!(
            action,
            QuickPreviewAction::OpenLine {
                file_id: 7,
                line: 2,
                ..
            }
        )));
    }

    #[test]
    fn popover_paints_without_panicking_in_a_headless_context() {
        let ctx = egui::Context::default();
        let palette = &OBSIDIAN;
        let file = hydrated(7, "src/lib.rs", "fn a() {}\nfn b() {}\n", false);
        let target = PreviewTarget::new(7, "src/lib.rs", 2);
        let body = build_preview_body(Some(&HydrationState::Ready(file)), &target);

        let placed = place_popover(
            Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(180.0, 24.0)),
            Vec2::new(QUICK_PREVIEW_WIDTH, 200.0),
            viewport(),
            QUICK_PREVIEW_MARGIN,
        );
        assert!(viewport().contains_rect(placed));

        let mut seen = false;
        for _ in 0..2 {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport()),
                    ..Default::default()
                },
                |ui| {
                    let anchor =
                        Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(180.0, 24.0));
                    let action = show(ui.ctx(), palette, viewport(), anchor, &target, &body);
                    seen |= action.is_some();
                },
            )
            .drop_without_applying_deltas();
        }
        assert!(!seen, "no button click means no action");
    }
}
