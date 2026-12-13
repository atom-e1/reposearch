//! Live code preview, enclosing-symbol badge, stale indicator, syntax
//! highlighting, and the clickable code minimap (SPEC D-06/D-06b/D-13/D-14,
//! STORIES S-15).
//!
//! The preview never reads the filesystem. It renders only the verified
//! `HydratedFile` installed in the bounded UI [`HydrationStore`] by the
//! background `LiveFileWorker`; while a file is hydrating it paints a clean
//! skeleton, and blocked files (secret/oversized/jail/binary) render a
//! structured state with zero attached bytes.
//!
//! Match offsets are always applied through [`clamp_utf8_span`], so a stale
//! file whose line numbers shifted can never cause a panic. Stale files still
//! render their current text with a visible amber `stale` badge.

use std::{collections::HashMap, sync::Arc};

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Key, Layout, Margin, Modifiers, RichText,
    Sense, Stroke, TextStyle, Ui, Vec2,
};
use reposearch::{repo::RepoRecord, search::SearchHit};
use reposearch_gui_core::{
    lexer::{HighlightKind, HighlightSpan},
    live_file::{clamp_utf8_span, HydratedFile, LiveFileRequest},
    worker::HydrationState,
};

use crate::theme::Palette;

use super::{pill, ViewAction, ViewContext};

/// All 1-based match lines for a file in the installed hit set.
pub(crate) type MatchLines = HashMap<i64, Vec<usize>>;

/// The minimap column width in logical points.
const MINIMAP_WIDTH: f32 = 16.0;
/// Gap between the code column and the minimap.
const MINIMAP_GAP: f32 = 6.0;
/// Maximum number of skeleton rows painted while hydrating.
const SKELETON_LINES: usize = 10;

/// Precomputed line-start table for virtualized preview rendering.
#[derive(Debug, Clone, Default)]
pub(crate) struct LineIndex {
    starts: Vec<usize>,
}

impl LineIndex {
    /// Builds a line index. The empty string has exactly one line.
    pub(crate) fn new(text: &str) -> Self {
        let mut starts = Vec::with_capacity(64);
        starts.push(0);
        for (index, byte) in text.bytes().enumerate() {
            if byte == b'\n' {
                starts.push(index + 1);
            }
        }
        Self { starts }
    }

    /// Number of logical lines (at least one).
    pub(crate) fn line_count(&self) -> usize {
        self.starts.len().max(1)
    }

    /// Byte range of a zero-based line, excluding the trailing newline.
    pub(crate) fn line_bounds(&self, text: &str, line0: usize) -> (usize, usize) {
        let Some(&start) = self.starts.get(line0) else {
            return (text.len(), text.len());
        };
        let mut end = self
            .starts
            .get(line0 + 1)
            .map_or(text.len(), |next| next.saturating_sub(1));
        if end > start && text.as_bytes().get(end.wrapping_sub(1)) == Some(&b'\r') {
            end -= 1;
        }
        (start.min(text.len()), end.min(text.len()))
    }
}

/// Build a hydration request for one hit.
///
/// All identity/config data comes from the current [`ViewContext`]; the request
/// is only ever handed to the background worker by the application.
pub(crate) fn request_for_hit(
    context: &ViewContext<'_>,
    hit: &SearchHit,
    match_lines: &[usize],
) -> Option<LiveFileRequest> {
    let catalog = context.catalog?;
    let repo_idx = catalog.repo_idx_by_id(hit.repo_id)?;
    let repo_entry = catalog.repo(repo_idx);
    let file_idx = catalog.file_idx_by_key(repo_idx, &hit.rel_path)?;
    let meta = catalog.file(u32::try_from(file_idx).ok()?);
    let repo = RepoRecord {
        id: repo_entry.repo_id,
        name: repo_entry.name.clone(),
        root_path: std::path::PathBuf::from(&repo_entry.root_path),
        root_dev: repo_entry.root_dev,
        root_ino: repo_entry.root_ino,
        created_at: 0,
        last_indexed_at: None,
        last_index_status: "ok".to_owned(),
        file_count: 0,
        chunk_count: 0,
    };
    let (db_dev, db_ino) = context.db_identity.unwrap_or((0, 0));
    Some(
        LiveFileRequest::new(repo, &hit.rel_path, hit.file_id, meta.mtime_ns)
            .with_db_identity(db_dev, db_ino)
            .with_generations(context.freshness_epoch, context.config_generation)
            .with_match_lines(match_lines.to_vec()),
    )
}

#[derive(Debug, Clone)]
struct PreviewHit {
    repo_id: i64,
    repo_name: String,
    file_id: i64,
    rel_path: String,
    line: usize,
    column: usize,
    byte_offset: usize,
}

impl PreviewHit {
    fn new(hit: &SearchHit) -> Self {
        Self {
            repo_id: hit.repo_id,
            repo_name: hit.repo_name.clone(),
            file_id: hit.file_id,
            rel_path: hit.rel_path.clone(),
            line: hit.line,
            column: hit.column,
            byte_offset: hit.byte_offset,
        }
    }
}

/// Test-visible summary of the last painted preview frame.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewDebugState {
    /// No match is selected.
    Empty,
    /// A hydration request is in flight.
    Loading {
        /// Indexed file id.
        file_id: i64,
    },
    /// Verified content is rendered.
    Ready {
        /// Indexed file id.
        file_id: i64,
        /// Live content differs from the indexed `mtime_ns`.
        stale: bool,
        /// Enclosing-symbol badge text.
        symbol: Option<String>,
        /// Text painted for the selected line (empty when it was off-screen).
        rendered_text: String,
    },
    /// A structured block is rendered; no bytes are attached.
    Blocked {
        /// Indexed file id.
        file_id: i64,
        /// Stable machine-readable reason.
        code: &'static str,
        /// Human-readable diagnostic.
        message: String,
    },
}

struct LineCache {
    content: Arc<str>,
    index: LineIndex,
}

/// State for the right-hand live preview and minimap pane.
#[derive(Default)]
pub struct CodePreviewPane {
    line_cache: Option<LineCache>,
    pending_scroll_line: Option<usize>,
    last_hit: Option<(i64, usize, usize)>,
    #[cfg(test)]
    debug: Option<PreviewDebugState>,
    #[cfg(test)]
    minimap_rect: Option<egui::Rect>,
    #[cfg(test)]
    editor_button_rect: Option<egui::Rect>,
    #[cfg(test)]
    last_minimap_click: Option<usize>,
}

impl CodePreviewPane {
    /// Creates an empty preview pane.
    pub fn new() -> Self {
        Self::default()
    }

    /// Test-visible state of the last painted frame.
    #[cfg(test)]
    pub fn debug_state(&self) -> Option<&PreviewDebugState> {
        self.debug.as_ref()
    }

    /// Test-visible minimap rectangle from the last painted frame.
    #[cfg(test)]
    pub fn minimap_rect(&self) -> Option<egui::Rect> {
        self.minimap_rect
    }

    /// Test-visible editor-button rectangle from the last painted frame.
    #[cfg(test)]
    pub fn editor_button_rect(&self) -> Option<egui::Rect> {
        self.editor_button_rect
    }

    /// Test-visible line requested by the last minimap click.
    #[cfg(test)]
    pub fn last_minimap_click(&self) -> Option<usize> {
        self.last_minimap_click
    }

    /// Paints the preview for the selected hit.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        hit_index: Option<usize>,
        match_lines: &MatchLines,
        actions: &mut Vec<ViewAction>,
    ) {
        let palette = context.palette;
        let Some(source_hit) = hit_index.and_then(|index| context.hits.get(index)) else {
            self.line_cache = None;
            ui.add_space(10.0);
            ui.label(
                RichText::new("Select a match to preview the verified live file.")
                    .color(palette.muted),
            );
            #[cfg(test)]
            {
                self.debug = Some(PreviewDebugState::Empty);
            }
            return;
        };
        let hit = PreviewHit::new(source_hit);

        if self.last_hit != Some((hit.file_id, hit.line, hit.byte_offset)) {
            if self
                .last_hit
                .is_some_and(|(previous_file, _, _)| previous_file != hit.file_id)
            {
                self.line_cache = None;
            }
            self.last_hit = Some((hit.file_id, hit.line, hit.byte_offset));
            self.pending_scroll_line = Some(hit.line.max(1));
        }

        let epoch = context.freshness_epoch;
        let lines = match_lines.get(&hit.file_id).map_or(&[][..], Vec::as_slice);
        let request = request_for_hit(context, source_hit, lines);
        match context.hydration.state(epoch, hit.file_id) {
            None => {
                if let Some(request) = request {
                    context.hydration.ensure(request);
                }
            }
            Some(HydrationState::Ready(file)) if !file.minimap.matches_match_lines(lines) => {
                if let Some(request) = request {
                    context.hydration.refresh(request);
                }
            }
            _ => {}
        }

        let symbol = self.show_header(ui, context, &hit, actions);
        if !ui.ctx().text_edit_focused()
            && !ui.ctx().egui_wants_keyboard_input()
            && ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Enter))
        {
            actions.push(ViewAction::OpenInEditor {
                repo_id: hit.repo_id,
                rel_path: hit.rel_path.clone(),
                line: hit.line,
                column: hit.column,
            });
        }
        #[cfg(not(test))]
        let _ = &symbol;
        let state = context.hydration.state(epoch, hit.file_id);
        let body_height = ui.available_height().max(0.0);

        match state {
            Some(HydrationState::Ready(file)) => {
                let rendered = self.show_ready(ui, context, &hit, &file, match_lines, body_height);
                #[cfg(not(test))]
                let _ = &rendered;
                #[cfg(test)]
                {
                    self.debug = Some(PreviewDebugState::Ready {
                        file_id: hit.file_id,
                        stale: file.stale,
                        symbol,
                        rendered_text: rendered,
                    });
                }
            }
            Some(HydrationState::Blocked(block)) => {
                self.line_cache = None;
                self.show_blocked(ui, context, &hit, &block);
                #[cfg(test)]
                {
                    self.debug = Some(PreviewDebugState::Blocked {
                        file_id: hit.file_id,
                        code: block.code(),
                        message: block.message.clone(),
                    });
                }
            }
            Some(HydrationState::Loading) | None => {
                self.line_cache = None;
                self.show_skeleton(ui, context, body_height);
                #[cfg(test)]
                {
                    self.debug = Some(PreviewDebugState::Loading {
                        file_id: hit.file_id,
                    });
                }
            }
        }
    }

    fn show_header(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        hit: &PreviewHit,
        actions: &mut Vec<ViewAction>,
    ) -> Option<String> {
        let palette = context.palette;
        let file = context
            .hydration
            .state(context.freshness_epoch, hit.file_id)
            .and_then(|state| match state {
                HydrationState::Ready(file) => Some(file),
                _ => None,
            });
        let symbol = file.as_ref().and_then(|file| {
            file.enclosing_symbol(hit.line).map(|symbol| {
                format!(
                    "{} {} · {}-{}",
                    symbol.kind.as_str(),
                    symbol.name,
                    symbol.start_line,
                    symbol.end_line
                )
            })
        });

        ui.horizontal(|ui| {
            let breadcrumb = format!("{} / {}", hit.repo_name, hit.rel_path);
            ui.label(
                RichText::new(breadcrumb)
                    .monospace()
                    .size(11.5)
                    .color(palette.text),
            )
            .on_hover_text("Repository / repository-relative path");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let response = ui
                    .button(RichText::new("⏎ Open in Editor").size(11.5))
                    .on_hover_text("Validate the live file and launch the configured editor");
                #[cfg(test)]
                {
                    self.editor_button_rect = Some(response.rect);
                }
                if response.clicked() {
                    actions.push(ViewAction::OpenInEditor {
                        repo_id: hit.repo_id,
                        rel_path: hit.rel_path.clone(),
                        line: hit.line,
                        column: hit.column,
                    });
                }
            });
        });

        ui.horizontal_wrapped(|ui| {
            pill(
                ui,
                &format!("{}:{}", hit.line, hit.column),
                palette.amber,
                palette.elevated,
                palette.hairline,
            );
            pill(
                ui,
                &hit.repo_name,
                palette.cyan,
                palette.elevated,
                palette.hairline,
            );
            if file.as_ref().is_some_and(|file| file.stale) {
                pill(
                    ui,
                    "stale — content changed since indexing",
                    palette.amber,
                    palette.elevated,
                    palette.amber,
                );
            }
            if let Some(symbol) = &symbol {
                pill(
                    ui,
                    symbol,
                    palette.success,
                    palette.elevated,
                    palette.hairline,
                );
            } else {
                pill(
                    ui,
                    "no enclosing symbol",
                    palette.faint,
                    palette.elevated,
                    palette.hairline,
                );
            }
        });
        ui.add_space(4.0);
        symbol
    }

    fn show_ready(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        hit: &PreviewHit,
        file: &Arc<HydratedFile>,
        match_lines: &MatchLines,
        height: f32,
    ) -> String {
        let palette = context.palette;
        if height < 1.0 {
            return String::new();
        }

        let rebuild = !self
            .line_cache
            .as_ref()
            .is_some_and(|cache| Arc::ptr_eq(&cache.content, &file.content));
        if rebuild {
            self.line_cache = Some(LineCache {
                content: Arc::clone(&file.content),
                index: LineIndex::new(&file.content),
            });
        }
        let Some(cache) = &self.line_cache else {
            return String::new();
        };
        let index = &cache.index;
        let line_count = index.line_count();
        let font_size = ui
            .style()
            .text_styles
            .get(&TextStyle::Monospace)
            .map_or(12.0, |font| font.size);
        let row_height = (font_size * 1.42).max(8.0);

        let scroll_to = self.pending_scroll_line.take();
        let mut area = egui::ScrollArea::vertical()
            .id_salt(("code-preview-scroll", hit.file_id))
            .auto_shrink([false, false]);
        if let Some(line) = scroll_to {
            let offset = (line.saturating_sub(1) as f32 * row_height - height * 0.35).max(0.0);
            area = area.vertical_scroll_offset(offset);
        }

        let file_matches = match_lines.get(&hit.file_id).map(Vec::as_slice);
        let mut debug_text = String::new();
        let mut scroll_offset = None;
        let mut minimap_click = None;
        let mut minimap_rect = None;
        let desired_line0 = hit.line.saturating_sub(1);
        let content = Arc::clone(&file.content);
        let highlights = Arc::clone(&file.highlights);
        let mut hits_for_file: Vec<&SearchHit> = context
            .hits
            .iter()
            .filter(|candidate| candidate.file_id == hit.file_id)
            .collect();
        hits_for_file.sort_by_key(|candidate| candidate.byte_offset);

        {
            let index = &cache.index;
            ui.horizontal_top(|ui| {
                let minimap_width = MINIMAP_WIDTH.min(ui.available_width().max(0.0));
                let code_width = (ui.available_width() - minimap_width - MINIMAP_GAP).max(0.0);

                ui.allocate_ui_with_layout(
                    Vec2::new(code_width, height),
                    Layout::top_down(Align::Min),
                    |ui| {
                        let output = area.show_viewport(ui, |ui, viewport| {
                            ui.set_height((line_count as f32 * row_height).max(0.0));
                            let top = ui.max_rect().top();
                            let left = ui.max_rect().left();
                            let width = ui.max_rect().width().max(0.0);
                            let gutter = (font_size * 2.8).max(24.0);
                            let first =
                                ((viewport.min.y / row_height).floor() as usize).min(line_count);
                            let last = (((viewport.max.y / row_height).ceil() as usize) + 1)
                                .min(line_count);

                            for line0 in first..last {
                                let y = top + line0 as f32 * row_height;
                                let line_no = line0 + 1;
                                let is_selected_line = line0 == desired_line0;
                                let is_match_line =
                                    file_matches.is_some_and(|lines| lines.contains(&line_no));
                                let row_rect = egui::Rect::from_min_size(
                                    egui::pos2(left, y),
                                    Vec2::new(width, row_height),
                                );
                                if is_match_line {
                                    let alpha = if is_selected_line { 58 } else { 30 };
                                    ui.painter().rect_filled(
                                        row_rect,
                                        0.0,
                                        Color32::from_rgba_unmultiplied(
                                            palette.amber.r(),
                                            palette.amber.g(),
                                            palette.amber.b(),
                                            alpha,
                                        ),
                                    );
                                }
                                if is_selected_line {
                                    ui.painter().rect_filled(
                                        egui::Rect::from_min_size(
                                            egui::pos2(left + gutter - 2.0, y),
                                            Vec2::new(2.0, row_height),
                                        ),
                                        0.0,
                                        palette.amber,
                                    );
                                }

                                ui.painter().text(
                                    egui::pos2(left + gutter - 6.0, y),
                                    Align2::RIGHT_TOP,
                                    line_no.to_string(),
                                    FontId::monospace(font_size * 0.85),
                                    palette.faint,
                                );

                                let (start, end) = index.line_bounds(&content, line0);
                                if line0 == desired_line0 {
                                    debug_text.push_str(&content[start..end]);
                                }
                                let mut match_ranges = Vec::new();
                                if is_match_line {
                                    for candidate in &hits_for_file {
                                        if candidate.line != line_no {
                                            continue;
                                        }
                                        let span = clamp_utf8_span(
                                            &content,
                                            candidate.byte_offset,
                                            candidate.match_byte_len,
                                        );
                                        let start = span.start.max(start).min(end);
                                        let stop = span.end.min(end).max(start);
                                        if start < stop {
                                            match_ranges.push((start, stop));
                                        }
                                    }
                                }
                                let job = layout_line(
                                    &content,
                                    start,
                                    end,
                                    highlights.spans(),
                                    &match_ranges,
                                    &LineVisual {
                                        palette,
                                        font: FontId::monospace(font_size),
                                    },
                                );
                                let galley = ui.painter().layout_job(job);
                                ui.painter().galley(
                                    egui::pos2(left + gutter + 2.0, y),
                                    galley,
                                    palette.text,
                                );
                            }
                        });
                        scroll_offset = Some(output.state.clamped_offset().y);
                    },
                );

                ui.add_space(MINIMAP_GAP);
                let (click, rect) = paint_minimap(ui, file, palette, height);
                minimap_click = click;
                minimap_rect = rect;
            });
        }

        let _ = scroll_offset;
        if let Some(line) = minimap_click {
            self.pending_scroll_line = Some(line);
            #[cfg(test)]
            {
                self.last_minimap_click = Some(line);
            }
        }
        #[cfg(test)]
        {
            self.minimap_rect = minimap_rect;
        }
        debug_text
    }

    fn show_skeleton(&mut self, ui: &mut Ui, context: &ViewContext<'_>, height: f32) {
        let palette = context.palette;
        let width = ui.available_width().max(0.0);
        let count = SKELETON_LINES.min((height / 18.0).ceil().max(1.0) as usize);
        ui.add_space(6.0);
        for index in 0..count {
            let fraction = 0.35 + ((index * 37) % 50) as f32 / 100.0;
            let rect = egui::Rect::from_min_size(
                ui.cursor().min,
                Vec2::new((width * fraction).max(0.0), 9.0),
            );
            ui.painter()
                .rect_filled(rect, CornerRadius::same(3), palette.elevated_hover);
            ui.add_space(9.0);
        }
        ui.label(
            RichText::new("hydrating verified bytes on the background worker…")
                .size(11.0)
                .color(palette.faint),
        );
    }

    fn show_blocked(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        hit: &PreviewHit,
        block: &reposearch_gui_core::live_file::LiveFileBlock,
    ) {
        let palette = context.palette;
        Frame::new()
            .fill(palette.elevated)
            .stroke(Stroke::new(1.0, palette.danger))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!("Preview blocked · {}", block.code()))
                        .strong()
                        .color(palette.danger),
                );
                ui.label(RichText::new(&block.message).color(palette.muted));
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "{} is not rendered. No file bytes are attached to this state.",
                        hit.rel_path
                    ))
                    .size(11.0)
                    .color(palette.faint),
                );
            });
    }
}

/// Paints the far-right clickable minimap. Returns the clicked 1-based line
/// (if any) and the allocated rectangle.
fn paint_minimap(
    ui: &mut Ui,
    file: &Arc<HydratedFile>,
    palette: &Palette,
    height: f32,
) -> (Option<usize>, Option<egui::Rect>) {
    let width = MINIMAP_WIDTH.min(ui.available_width().max(0.0));
    let height = height.max(0.0);
    if width <= 0.0 || height <= 0.0 {
        return (None, None);
    }
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, CornerRadius::same(3), palette.elevated);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, palette.hairline),
        egui::StrokeKind::Inside,
    );

    let summary = &file.minimap;
    let max_line_bytes = summary
        .bars()
        .iter()
        .map(|bar| bar.max_line_bytes)
        .max()
        .unwrap_or(1)
        .max(1);
    for bar in summary.bars() {
        let y0 = summary.tick_y(bar.start_line, height);
        let y1 = summary.tick_y(bar.end_line, height);
        let bar_height = (y1 - y0).max(1.0);
        let fraction = bar.max_line_bytes as f32 / max_line_bytes as f32;
        let bar_width = (1.0 + fraction * (width - 6.0)).clamp(1.0, (width - 4.0).max(1.0));
        painter.rect_filled(
            egui::Rect::from_min_size(
                egui::pos2(rect.left() + 2.0, rect.top() + y0),
                Vec2::new(bar_width, bar_height),
            ),
            CornerRadius::ZERO,
            palette.faint.gamma_multiply(0.45),
        );
    }
    for tick in summary.ticks() {
        let y = rect.top() + summary.tick_y(tick.line, height);
        painter.circle_filled(
            egui::pos2(rect.center().x, y),
            3.5,
            Color32::from_rgba_unmultiplied(
                palette.amber.r(),
                palette.amber.g(),
                palette.amber.b(),
                70,
            ),
        );
        painter.rect_filled(
            egui::Rect::from_min_size(
                egui::pos2(rect.left() + 3.0, y - 1.0),
                Vec2::new((width - 6.0).max(1.0), 2.0),
            ),
            CornerRadius::same(1),
            palette.amber,
        );
    }

    if response.clicked() {
        if let Some(position) = response.interact_pointer_pos() {
            let fraction = ((position.y - rect.top()) / height).clamp(0.0, 1.0);
            let line_count = summary.line_count().max(1);
            let line = ((fraction * (line_count.saturating_sub(1)) as f32).round() as usize)
                .saturating_add(1)
                .min(line_count);
            return (Some(line), Some(rect));
        }
    }
    (None, Some(rect))
}

/// Visual parameters for one rendered line.
pub(crate) struct LineVisual<'a> {
    /// Active palette.
    pub palette: &'a Palette,
    /// Monospace font.
    pub font: FontId,
}

/// Builds one syntax-highlighted and match-highlighted line.
///
/// `byte_start..byte_end` is the line range. Highlight spans and match ranges
/// are clipped to the line; match ranges must already have passed through
/// `clamp_utf8_span` against the live text (D-06b).
pub(crate) fn layout_line(
    text: &str,
    byte_start: usize,
    byte_end: usize,
    highlights: &[HighlightSpan],
    match_ranges: &[(usize, usize)],
    visual: &LineVisual<'_>,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let (byte_start, byte_end) = (byte_start.min(text.len()), byte_end.min(text.len()));
    if byte_start >= byte_end {
        return job;
    }

    let base = egui::TextFormat {
        font_id: visual.font.clone(),
        color: visual.palette.text,
        ..Default::default()
    };
    let match_bg = Color32::from_rgba_unmultiplied(
        visual.palette.amber.r(),
        visual.palette.amber.g(),
        visual.palette.amber.b(),
        78,
    );
    let match_styles: Vec<(usize, usize)> = match_ranges
        .iter()
        .filter_map(|(start, end)| {
            let start = (*start).max(byte_start).min(byte_end);
            let end = (*end).min(byte_end).max(start);
            (start < end && text.is_char_boundary(start) && text.is_char_boundary(end))
                .then_some((start, end))
        })
        .collect();

    let mut pieces: Vec<(usize, usize, Color32)> = Vec::new();
    let first = highlights.partition_point(|span| span.end <= byte_start);
    for span in highlights.iter().skip(first) {
        if span.start >= byte_end {
            break;
        }
        let start = span.start.max(byte_start).min(byte_end);
        let end = span.end.min(byte_end).max(start);
        if start >= end || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            continue;
        }
        let color = highlight_color(span.kind, visual.palette);
        let mut cursor = start;
        for (match_start, match_end) in &match_styles {
            let overlap_start = (*match_start).max(cursor);
            let overlap_end = (*match_end).min(end);
            if overlap_start >= overlap_end {
                continue;
            }
            if cursor < overlap_start {
                pieces.push((cursor, overlap_start, color));
            }
            cursor = overlap_end;
        }
        if cursor < end {
            pieces.push((cursor, end, color));
        }
    }
    pieces.sort_by_key(|(start, _, _)| *start);

    let mut cursor = byte_start;
    for (start, end, color) in pieces {
        let start = start.max(cursor);
        if start >= end {
            continue;
        }
        if cursor < start {
            job.append(&text[cursor..start], 0.0, base.clone());
        }
        job.append(
            &text[start..end],
            0.0,
            egui::TextFormat {
                font_id: visual.font.clone(),
                color,
                ..Default::default()
            },
        );
        cursor = end;
    }
    for (start, end) in &match_styles {
        let start = (*start).max(cursor);
        if start >= *end {
            continue;
        }
        if cursor < start {
            job.append(&text[cursor..start], 0.0, base.clone());
        }
        job.append(
            &text[start..*end],
            0.0,
            egui::TextFormat {
                font_id: visual.font.clone(),
                color: visual.palette.text,
                background: match_bg,
                ..Default::default()
            },
        );
        cursor = *end;
    }
    if cursor < byte_end {
        job.append(&text[cursor..byte_end], 0.0, base);
    }
    job
}

fn highlight_color(kind: HighlightKind, palette: &Palette) -> Color32 {
    match kind {
        HighlightKind::Keyword => palette.cyan,
        HighlightKind::Type => palette.success,
        HighlightKind::String => palette.success,
        HighlightKind::Comment => palette.faint,
        HighlightKind::Number => palette.amber,
        HighlightKind::Heading => palette.text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reposearch_gui_core::lexer::{HighlightKind, HighlightSet};

    #[test]
    fn line_index_bounds_are_utf8_safe_and_crlf_trimmed() {
        let text = "aé😀z\r\nsecond\n";
        let index = LineIndex::new(text);
        assert_eq!(index.line_count(), 3);
        let (start, end) = index.line_bounds(text, 0);
        assert_eq!(&text[start..end], "aé😀z");
        let (start, end) = index.line_bounds(text, 1);
        assert_eq!(&text[start..end], "second");
        let (start, end) = index.line_bounds(text, 2);
        assert_eq!(start, end);
    }

    #[test]
    fn layout_line_never_panics_on_adversarial_spans() {
        let text = "fn main() { /* é😀 */ }\n";
        let palette = &crate::theme::OBSIDIAN;
        let visual = LineVisual {
            palette,
            font: FontId::monospace(12.0),
        };
        let highlights = HighlightSet::new(vec![
            HighlightSpan::new(0, 2, HighlightKind::Keyword),
            HighlightSpan::new(999, 1200, HighlightKind::Comment),
        ]);
        let _ = layout_line(
            text,
            0,
            text.len() - 1,
            highlights.spans(),
            &[(999, 1400)],
            &visual,
        );
    }
}
