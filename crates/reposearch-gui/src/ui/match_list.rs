//! Virtualized matches stream with `↑`/`↓`/`j`/`k` navigation, line:col and
//! repo badges, and a BM25 relevance spark-bar (STORIES S-15).
//!
//! Rows are painted with `ScrollArea::show_rows`, so a 500-hit result set only
//! lays out the visible window. Navigation keys are consumed **only when no
//! text edit has keyboard focus**; typing `j`/`k` or pressing arrows in the
//! query field always stays in the text field (FT-45/S-15).
//!
//! Snippets are rendered exclusively from the bounded UI `HydrationStore`
//! entries installed by the background `LiveFileWorker`. Loading rows paint a
//! skeleton; blocked rows paint a structured reason and never receive bytes.

use egui::{
    Align2, Color32, CornerRadius, FontId, Key, Modifiers, RichText, Sense, Stroke, Ui, Vec2,
};
use reposearch::search::SearchHit;
use reposearch_gui_core::{live_file::clamp_utf8_span, worker::HydrationState};

use crate::theme::Palette;

use super::{
    code_preview::{layout_line, request_for_hit, LineVisual, MatchLines},
    ViewAction, ViewContext,
};

/// Height of one virtualized match row, in logical points.
pub const MATCH_ROW_HEIGHT: f32 = 48.0;
/// Badge height.
const BADGE_HEIGHT: f32 = 16.0;
/// Spark-bar width.
const SPARK_WIDTH: f32 = 34.0;

/// Test-visible summary of one painted match row.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchRowDebug {
    /// Indexed file id.
    pub file_id: i64,
    /// 1-based match line.
    pub line: usize,
    /// Row is waiting for hydration.
    pub loading: bool,
    /// Structured blocked reason, when blocked.
    pub blocked: Option<&'static str>,
    /// Text painted for the snippet row (empty when loading/blocked).
    pub rendered_text: String,
    /// Whether at least one clamped match span was highlighted.
    pub has_match_highlight: bool,
}

/// State for the center virtualized matches pane.
#[derive(Default)]
pub struct MatchListPane {
    selected: Option<usize>,
    forced_offset: Option<f32>,
    last_search_generation: u64,
    initialized_generation: bool,
    max_score: f64,
    #[cfg(test)]
    rows: Vec<MatchRowDebug>,
}

impl MatchListPane {
    /// Creates an empty matches pane.
    pub fn new() -> Self {
        Self::default()
    }

    /// Currently selected hit index.
    pub fn selected_index(&self) -> Option<usize> {
        self.selected
    }

    /// Programmatically selects a hit index (used by the `--tour` walkthrough).
    pub fn select_index(&mut self, index: usize) {
        self.selected = Some(index);
        self.forced_offset = Some((index as f32 * MATCH_ROW_HEIGHT).max(0.0));
    }

    /// Test-visible painted rows from the last frame.
    #[cfg(test)]
    pub fn debug_rows(&self) -> &[MatchRowDebug] {
        &self.rows
    }

    /// Paints the matches pane.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        match_lines: &MatchLines,
        actions: &mut Vec<ViewAction>,
    ) {
        let palette = context.palette;
        self.sync_search(context, actions);
        self.handle_navigation(ui, context, actions);
        #[cfg(test)]
        {
            self.rows.clear();
        }

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Matches")
                    .size(11.5)
                    .strong()
                    .color(palette.muted),
            );
            ui.label(
                RichText::new(format!("{}", context.hits.len()))
                    .monospace()
                    .size(11.0)
                    .color(palette.faint),
            );
            if let Some(selected) = self.selected {
                if let Some(hit) = context.hits.get(selected) {
                    ui.label(
                        RichText::new(format!("· {}:{}", hit.rel_path, hit.line))
                            .monospace()
                            .size(10.5)
                            .color(palette.faint),
                    );
                }
            }
        });
        ui.separator();

        if context.hits.is_empty() {
            ui.add_space(8.0);
            ui.label(
                RichText::new(if context.query.is_empty() {
                    "Type a query to stream matches."
                } else {
                    "No matches under the active filters."
                })
                .color(palette.muted),
            );
            return;
        }

        let mut area = egui::ScrollArea::vertical()
            .id_salt("match-list-scroll")
            .auto_shrink([false, false]);
        if let Some(offset) = self.forced_offset.take() {
            area = area.vertical_scroll_offset(offset);
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        let _ = area.show_rows(ui, MATCH_ROW_HEIGHT, context.hits.len(), |ui, range| {
            for index in range {
                self.show_row(ui, context, index, match_lines, actions);
            }
        });
    }

    fn sync_search(&mut self, context: &ViewContext<'_>, actions: &mut Vec<ViewAction>) {
        if !self.initialized_generation || context.search_generation != self.last_search_generation
        {
            self.initialized_generation = true;
            self.last_search_generation = context.search_generation;
            self.max_score = context
                .hits
                .iter()
                .map(|hit| hit.score)
                .filter(|score| score.is_finite())
                .fold(0.0_f64, f64::max);
            self.selected = None;
            self.forced_offset = None;
        }

        if let Some(file_id) = context.selected_file {
            let matches = self
                .selected
                .and_then(|index| context.hits.get(index))
                .is_some_and(|hit| hit.file_id == file_id);
            if !matches {
                if let Some(index) = context.hits.iter().position(|hit| hit.file_id == file_id) {
                    self.selected = Some(index);
                    self.forced_offset = Some(offset_for_index(index));
                }
            }
        }

        if self
            .selected
            .is_some_and(|index| index >= context.hits.len())
        {
            self.selected = None;
        }

        if self.selected.is_none() && !context.hits.is_empty() {
            self.selected = Some(0);
            self.forced_offset = Some(0.0);
            actions.push(ViewAction::SelectFile {
                file_id: context.hits[0].file_id,
            });
        }
    }

    fn handle_navigation(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        actions: &mut Vec<ViewAction>,
    ) {
        // Never steal `j`/`k`/arrow keystrokes from a focused text input.
        if context.hits.is_empty() || ui.ctx().text_edit_focused() {
            return;
        }
        let down = ui.input_mut(|input| {
            input.consume_key(Modifiers::NONE, Key::J)
                || input.consume_key(Modifiers::NONE, Key::ArrowDown)
        });
        let up = ui.input_mut(|input| {
            input.consume_key(Modifiers::NONE, Key::K)
                || input.consume_key(Modifiers::NONE, Key::ArrowUp)
        });
        let home = ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Home));
        let end = ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::End));

        let current = self.selected.unwrap_or(0);
        let last = context.hits.len().saturating_sub(1);
        let next = if home {
            0
        } else if end {
            last
        } else if down {
            (current + 1).min(last)
        } else if up {
            current.saturating_sub(1)
        } else {
            return;
        };

        if self.selected != Some(next) {
            self.selected = Some(next);
            self.forced_offset = Some(offset_for_index(next));
            actions.push(ViewAction::SelectFile {
                file_id: context.hits[next].file_id,
            });
        }
    }

    fn show_row(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        index: usize,
        match_lines: &MatchLines,
        actions: &mut Vec<ViewAction>,
    ) {
        let palette = context.palette;
        let Some(hit) = context.hits.get(index) else {
            return;
        };
        let selected = self.selected == Some(index);
        let width = ui.available_width().max(0.0);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(width, MATCH_ROW_HEIGHT), Sense::click());
        let hovered = response.hovered();

        let epoch = context.freshness_epoch;
        if !context.hydration.contains(epoch, hit.file_id) {
            let lines = match_lines.get(&hit.file_id).map_or(&[][..], Vec::as_slice);
            if let Some(request) = request_for_hit(context, hit, lines) {
                context.hydration.ensure(request);
            }
        }
        let state = context.hydration.state(epoch, hit.file_id);

        let background = if selected {
            palette.elevated_active
        } else if hovered {
            palette.elevated_hover
        } else {
            palette.elevated
        };
        ui.painter()
            .rect_filled(rect, CornerRadius::ZERO, background);
        if selected {
            ui.painter().rect_filled(
                egui::Rect::from_min_size(rect.min, Vec2::new(2.0, rect.height())),
                CornerRadius::ZERO,
                palette.cyan,
            );
        }
        ui.painter().line_segment(
            [rect.left_bottom(), rect.right_bottom()],
            Stroke::new(1.0, palette.hairline),
        );

        let clip = egui::Rect::from_min_max(
            rect.min,
            egui::pos2(
                (rect.right() - SPARK_WIDTH - 4.0).max(rect.left()),
                rect.bottom(),
            ),
        );
        let painter = ui.painter().with_clip_rect(clip);
        let mut x = rect.left() + 8.0;
        let badge_y = rect.top() + 6.0;
        x += paint_badge(
            &painter,
            egui::pos2(x, badge_y),
            &format!("{}:{}", hit.line, hit.column),
            palette.amber,
            palette.canvas,
            palette.hairline,
        );
        x += 4.0;
        x += paint_badge(
            &painter,
            egui::pos2(x, badge_y),
            &hit.repo_name,
            palette.cyan,
            palette.canvas,
            palette.hairline,
        );
        x += 6.0;
        painter.text(
            egui::pos2(x, badge_y + BADGE_HEIGHT * 0.5),
            Align2::LEFT_CENTER,
            &hit.rel_path,
            FontId::monospace(10.5),
            palette.muted,
        );

        let snippet_top = rect.top() + 24.0;
        #[cfg(test)]
        let mut debug = MatchRowDebug {
            file_id: hit.file_id,
            line: hit.line,
            loading: false,
            blocked: None,
            rendered_text: String::new(),
            has_match_highlight: false,
        };
        match state {
            Some(HydrationState::Ready(file)) => {
                let (line_text, ranges, line_start, line_end) = snippet_for_hit(&file.content, hit);
                if !line_text.is_empty() {
                    let job = layout_line(
                        &file.content,
                        line_start,
                        line_end,
                        file.highlights.spans(),
                        &ranges,
                        &LineVisual {
                            palette,
                            font: FontId::monospace(10.5),
                        },
                    );
                    let galley = ui.painter().layout_job(job);
                    painter.galley(
                        egui::pos2(rect.left() + 8.0, snippet_top),
                        galley,
                        palette.text,
                    );
                }
                if file.stale {
                    paint_badge(
                        &ui.painter().with_clip_rect(rect),
                        egui::pos2(rect.right() - SPARK_WIDTH - 34.0, rect.top() + 5.0),
                        "stale",
                        palette.amber,
                        palette.elevated,
                        palette.amber,
                    );
                }
                #[cfg(test)]
                {
                    debug.rendered_text = line_text;
                    debug.has_match_highlight = !ranges.is_empty();
                }
            }
            Some(HydrationState::Blocked(block)) => {
                painter.text(
                    egui::pos2(rect.left() + 8.0, snippet_top + 4.0),
                    Align2::LEFT_TOP,
                    format!("⛔ {}", block.code()),
                    FontId::monospace(10.5),
                    palette.danger,
                );
                #[cfg(test)]
                {
                    debug.blocked = Some(block.code());
                }
            }
            Some(HydrationState::Loading) | None => {
                let skeleton = egui::Rect::from_min_size(
                    egui::pos2(rect.left() + 8.0, snippet_top + 2.0),
                    Vec2::new((width * 0.55).max(0.0), 8.0),
                );
                painter.rect_filled(skeleton, CornerRadius::same(3), palette.elevated_hover);
                #[cfg(test)]
                {
                    debug.loading = true;
                }
            }
        }

        let relevance = self.relevance(hit);
        paint_spark_bar(
            &ui.painter().with_clip_rect(rect),
            egui::pos2(rect.right() - SPARK_WIDTH - 4.0, rect.top() + 14.0),
            relevance,
            palette,
        );

        if response.clicked() {
            self.selected = Some(index);
            self.forced_offset = Some(offset_for_index(index));
            actions.push(ViewAction::SelectFile {
                file_id: hit.file_id,
            });
        }

        #[cfg(test)]
        {
            self.rows.push(debug);
        }
    }

    fn relevance(&self, hit: &SearchHit) -> f32 {
        if self.max_score <= 0.0 || !hit.score.is_finite() {
            return 1.0;
        }
        (1.0 - (hit.score / self.max_score).clamp(0.0, 1.0)) as f32
    }
}

fn offset_for_index(index: usize) -> f32 {
    (index as f32 * MATCH_ROW_HEIGHT - MATCH_ROW_HEIGHT).max(0.0)
}

/// Returns `(line_text, clamped_match_ranges, line_start, line_end)`.
fn snippet_for_hit(text: &str, hit: &SearchHit) -> (String, Vec<(usize, usize)>, usize, usize) {
    let (start, end) = line_bounds_for_line(text, hit.line.saturating_sub(1));
    if start >= end || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
        return (String::new(), Vec::new(), start, end);
    }
    let span = clamp_utf8_span(text, hit.byte_offset, hit.match_byte_len);
    let span_start = span.start.max(start).min(end);
    let span_end = span.end.min(end).max(span_start);
    let ranges = if span_start < span_end {
        vec![(span_start, span_end)]
    } else {
        Vec::new()
    };
    (text[start..end].to_owned(), ranges, start, end)
}

fn line_bounds_for_line(text: &str, line0: usize) -> (usize, usize) {
    let mut current = 0usize;
    let mut start = 0usize;
    for (index, byte) in text.bytes().enumerate() {
        if byte == b'\n' {
            if current == line0 {
                return (start, index);
            }
            current += 1;
            start = index + 1;
        }
    }
    if current == line0 {
        (start, text.len())
    } else {
        (text.len(), text.len())
    }
}

fn paint_badge(
    painter: &egui::Painter,
    position: egui::Pos2,
    text: &str,
    foreground: Color32,
    background: Color32,
    border: Color32,
) -> f32 {
    let width = (text.chars().count() as f32 * 6.2 + 12.0).max(16.0);
    let rect = egui::Rect::from_min_size(position, Vec2::new(width, BADGE_HEIGHT));
    painter.rect_filled(rect, CornerRadius::same(8), background);
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(10.5),
        foreground,
    );
    width
}

fn paint_spark_bar(
    painter: &egui::Painter,
    position: egui::Pos2,
    relevance: f32,
    palette: &Palette,
) {
    let relevance = relevance.clamp(0.0, 1.0);
    for index in 0..5 {
        let height = 3.0 + index as f32 * 2.2;
        let rect = egui::Rect::from_min_size(
            egui::pos2(
                position.x + index as f32 * 5.0,
                position.y + (12.0 - height),
            ),
            Vec2::new(3.0, height),
        );
        let filled = (index + 1) as f32 / 5.0 <= relevance + 1.0e-4;
        painter.rect_filled(
            rect,
            CornerRadius::same(1),
            if filled {
                palette.amber
            } else {
                palette.hairline
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippet_ranges_are_clamped_against_live_text() {
        let text = "fn main() {}\nsecond line\n";
        let hit = SearchHit {
            repo_id: 1,
            repo_name: "repo".to_owned(),
            file_id: 1,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: "src/main.rs".to_owned(),
            ext: "rs".to_owned(),
            line: 1,
            end_line: 1,
            column: 1,
            byte_offset: 9999,
            local_byte_offset: 0,
            match_byte_len: 9999,
            score: 1.0,
        };
        let (line, ranges, start, end) = snippet_for_hit(text, &hit);
        assert_eq!(line, "fn main() {}");
        assert!(ranges.is_empty());
        assert!(start <= end && end <= text.len());
    }

    #[test]
    fn snippet_highlights_the_exact_match_span() {
        let text = "let needle = 1;\n";
        let hit = SearchHit {
            repo_id: 1,
            repo_name: "repo".to_owned(),
            file_id: 1,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: "src/main.rs".to_owned(),
            ext: "rs".to_owned(),
            line: 1,
            end_line: 1,
            column: 5,
            byte_offset: 4,
            local_byte_offset: 0,
            match_byte_len: 6,
            score: 1.0,
        };
        let (_, ranges, _, _) = snippet_for_hit(text, &hit);
        assert_eq!(ranges, vec![(4, 10)]);
        assert_eq!(&text[ranges[0].0..ranges[0].1], "needle");
    }

    #[test]
    fn relevance_bar_is_normalized_and_finite() {
        let mut pane = MatchListPane::new();
        pane.max_score = 10.0;
        let mut hit = SearchHit {
            repo_id: 1,
            repo_name: String::new(),
            file_id: 1,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: String::new(),
            ext: String::new(),
            line: 1,
            end_line: 1,
            column: 1,
            byte_offset: 0,
            local_byte_offset: 0,
            match_byte_len: 1,
            score: 5.0,
        };
        assert!((pane.relevance(&hit) - 0.5).abs() < 1.0e-6);
        hit.score = f64::NAN;
        assert_eq!(pane.relevance(&hit), 1.0);
    }
}
