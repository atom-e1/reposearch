//! Three-pane split view: repository treemap + tree, virtualized matches, and
//! verified live preview + minimap (SPEC D-04/D-06/D-13b/D-14, STORIES S-15).
//!
//! Pane widths are persisted fractions from `gui.toml`. The layout is
//! defensive at every boundary: widths are finite and non-negative, panes are
//! floored at [`MIN_PANE_WIDTH`] when the window can afford it, and the panes
//! stack vertically below [`STACK_BREAKPOINT`] so every control stays reachable
//! at near-minimum window sizes (FT-47). All geometry is in logical points, so
//! a HiDPI/scale change only changes the available rectangle and never
//! corrupts bounds or hit targets (FT-48).
//!
//! The split view itself performs no filesystem I/O. Visible match rows and the
//! selected preview push hydration requests into the bounded
//! [`HydrationStore`](super::HydrationStore); the application submits them to
//! `LiveFileWorker` after painting. While hydrating, both surfaces paint
//! skeletons; blocked files paint structured states with zero attached bytes.

#[cfg(test)]
use std::collections::HashMap;

use egui::{Align, Layout, Rect, Sense, Ui, Vec2};
use reposearch_gui_core::config::PaneSizes;

use super::{
    code_preview::{CodePreviewPane, MatchLines},
    match_list::MatchListPane,
    treemap_widget::{CatalogIndex, TreePane, TreemapPane},
    ViewAction, ViewContext, ViewSlot,
};

/// Preferred minimum pane width in logical points.
pub(crate) const MIN_PANE_WIDTH: f32 = 72.0;
/// Width of a drag handle between panes.
pub(crate) const HANDLE_WIDTH: f32 = 7.0;
/// Comfortable pane width used to decide when the three-pane row no longer
/// leaves enough room for pane controls (badges, the editor button, and tree
/// rows).
pub(crate) const COMFORTABLE_PANE_WIDTH: f32 = 168.0;
/// Below this width the panes stack vertically instead of shrinking below the
/// comfortable width, keeping every control reachable (FT-47).
pub(crate) const STACK_BREAKPOINT: f32 = COMFORTABLE_PANE_WIDTH * 3.0 + HANDLE_WIDTH * 2.0;
/// Default pane fractions (must match `PaneSizes::default`).
const DEFAULT_FRACTIONS: [f32; 3] = [0.28, 0.36, 0.36];

#[derive(Debug, Clone, Copy)]
struct PaneDrag {
    handle: usize,
    start: [f32; 3],
}

struct PaneLayout {
    fractions: [f32; 3],
    drag: Option<PaneDrag>,
    pending: Option<[f32; 3]>,
    initialized: bool,
}

impl PaneLayout {
    fn from_sizes(sizes: PaneSizes) -> Self {
        let fractions = sanitize_fractions([
            sizes.tree as f32,
            sizes.matches as f32,
            sizes.preview as f32,
        ]);
        Self {
            fractions,
            drag: None,
            pending: None,
            initialized: true,
        }
    }
}

/// Test-visible pane geometry from the last painted frame.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PaneGeometry {
    pub(crate) panes: [Rect; 3],
    pub(crate) handles: [Option<Rect>; 2],
    pub(crate) stacked: bool,
    pub(crate) total: Rect,
}

/// The S-15 split view.
pub struct SplitView {
    panes: PaneLayout,
    treemap: TreemapPane,
    tree: TreePane,
    matches: MatchListPane,
    preview: CodePreviewPane,
    catalog_index: CatalogIndex,
    match_lines: MatchLines,
    search_generation: u64,
    initialized_generation: bool,
    #[cfg(test)]
    geometry: Option<PaneGeometry>,
}

impl SplitView {
    /// Creates a split view that adopts the persisted pane sizes on its first
    /// frame.
    pub fn new() -> Self {
        let mut view = Self::with_pane_sizes(PaneSizes::default());
        view.panes.initialized = false;
        view
    }

    /// Creates a split view with explicit persisted pane sizes.
    pub fn with_pane_sizes(sizes: PaneSizes) -> Self {
        Self {
            panes: PaneLayout::from_sizes(sizes),
            treemap: TreemapPane::new(),
            tree: TreePane::new(),
            matches: MatchListPane::new(),
            preview: CodePreviewPane::new(),
            catalog_index: CatalogIndex::default(),
            match_lines: MatchLines::new(),
            search_generation: 0,
            initialized_generation: false,
            #[cfg(test)]
            geometry: None,
        }
    }

    /// Test-visible pane fractions.
    #[cfg(test)]
    pub(crate) fn pane_fractions(&self) -> [f32; 3] {
        self.panes.fractions
    }

    /// Test-visible pane geometry from the last painted frame.
    #[cfg(test)]
    pub(crate) fn geometry(&self) -> Option<PaneGeometry> {
        self.geometry
    }

    /// Test-visible match-list state.
    #[cfg(test)]
    pub(crate) fn matches(&self) -> &MatchListPane {
        &self.matches
    }

    /// Test-visible preview state.
    #[cfg(test)]
    pub(crate) fn preview(&self) -> &CodePreviewPane {
        &self.preview
    }

    /// Test-visible treemap state.
    #[cfg(test)]
    pub(crate) fn treemap(&self) -> &TreemapPane {
        &self.treemap
    }

    /// Test-visible tree state.
    #[cfg(test)]
    pub(crate) fn tree(&self) -> &TreePane {
        &self.tree
    }

    fn sync(&mut self, context: &ViewContext<'_>) {
        if !self.panes.initialized {
            self.panes.fractions = sanitize_fractions([
                context.pane_sizes.tree as f32,
                context.pane_sizes.matches as f32,
                context.pane_sizes.preview as f32,
            ]);
            self.panes.initialized = true;
        }
        let rebuilt = context
            .catalog
            .is_some_and(|catalog| self.catalog_index.sync(catalog));
        if rebuilt {
            self.treemap.invalidate();
        }

        if !self.initialized_generation || self.search_generation != context.search_generation {
            self.initialized_generation = true;
            self.search_generation = context.search_generation;
            self.match_lines.clear();
            for hit in context.hits {
                self.match_lines
                    .entry(hit.file_id)
                    .or_default()
                    .push(hit.line);
            }
            for lines in self.match_lines.values_mut() {
                lines.sort_unstable();
                lines.dedup();
            }
            self.treemap.invalidate();
        }
    }

    fn selected_hit_index(&self, context: &ViewContext<'_>) -> Option<usize> {
        self.matches
            .selected_index()
            .filter(|index| *index < context.hits.len())
    }

    fn show_left(
        &mut self,
        ui: &mut Ui,
        width: f32,
        height: f32,
        context: &ViewContext<'_>,
        actions: &mut Vec<ViewAction>,
    ) {
        let top = (height * 0.56).max(0.0);
        let bottom = (height - top - 4.0).max(0.0);
        {
            let Self {
                treemap,
                catalog_index,
                ..
            } = self;
            pane(ui, width, top, |ui| {
                treemap.show(ui, context, catalog_index, actions);
            });
        }
        ui.add_space(4.0);
        {
            let Self {
                tree,
                treemap,
                catalog_index,
                ..
            } = self;
            pane(ui, width, bottom, |ui| {
                tree.show(
                    ui,
                    context,
                    catalog_index,
                    treemap.scope(),
                    treemap.overlay(),
                    actions,
                );
            });
        }
    }

    fn show_center(
        &mut self,
        ui: &mut Ui,
        width: f32,
        height: f32,
        context: &ViewContext<'_>,
        match_lines: &MatchLines,
        actions: &mut Vec<ViewAction>,
    ) {
        let Self { matches, .. } = self;
        pane(ui, width, height, |ui| {
            matches.show(ui, context, match_lines, actions);
        });
    }

    fn show_right(
        &mut self,
        ui: &mut Ui,
        width: f32,
        height: f32,
        context: &ViewContext<'_>,
        match_lines: &MatchLines,
        actions: &mut Vec<ViewAction>,
    ) {
        let selected = self.selected_hit_index(context);
        let Self { preview, .. } = self;
        pane(ui, width, height, |ui| {
            preview.show(ui, context, selected, match_lines, actions);
        });
    }

    fn handle(
        &mut self,
        ui: &mut Ui,
        index: usize,
        height: f32,
        content_width: f32,
        palette: &crate::theme::Palette,
    ) -> Option<Rect> {
        let height = safe(height);
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(HANDLE_WIDTH, height), Sense::drag());
        let active = response.hovered() || response.dragged();
        ui.painter().rect_filled(
            Rect::from_min_size(
                egui::pos2(rect.center().x - 1.0, rect.top()),
                Vec2::new(2.0, height),
            ),
            egui::CornerRadius::same(1),
            if active {
                palette.cyan
            } else {
                palette.hairline
            },
        );

        if response.drag_started() {
            self.panes.drag = Some(PaneDrag {
                handle: index,
                start: self.panes.fractions,
            });
        }
        if response.dragged() {
            if let Some(drag) = self.panes.drag {
                if drag.handle == index {
                    let delta = response.drag_delta().x;
                    self.panes.fractions = resize_pair(drag.start, index, delta, content_width);
                }
            }
        }
        if response.drag_stopped() {
            self.panes.drag = None;
            self.panes.pending = Some(self.panes.fractions);
        }
        if response.double_clicked() {
            self.panes.fractions = DEFAULT_FRACTIONS;
            self.panes.pending = Some(self.panes.fractions);
        }
        Some(rect)
    }
}

impl Default for SplitView {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewSlot for SplitView {
    fn show(&mut self, ui: &mut Ui, context: &mut ViewContext<'_>, actions: &mut Vec<ViewAction>) {
        self.sync(context);
        let available = ui.available_size();
        let width = safe(available.x);
        let height = safe(available.y);
        if width <= 0.0 || height <= 0.0 {
            return;
        }
        let match_lines = std::mem::take(&mut self.match_lines);

        if width < STACK_BREAKPOINT {
            let mut rects = [Rect::NOTHING; 3];
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let section = (height / 3.0).max(0.0);
                rects[0] = pane(ui, width, section, |ui| {
                    self.show_left(ui, width, section, context, actions);
                });
                rects[1] = pane(ui, width, section, |ui| {
                    self.show_center(ui, width, section, context, &match_lines, actions);
                });
                rects[2] = pane(ui, width, section, |ui| {
                    self.show_right(ui, width, section, context, &match_lines, actions);
                });
            });
            #[cfg(test)]
            {
                self.geometry = Some(PaneGeometry {
                    panes: rects,
                    handles: [None, None],
                    stacked: true,
                    total: Rect::from_min_size(ui.min_rect().min, Vec2::new(width, height)),
                });
            }
            let _ = rects;
        } else {
            let mut rects = [Rect::NOTHING; 3];
            let mut handles = [None; 2];
            let content_width = (width - 2.0 * HANDLE_WIDTH).max(0.0);
            let widths = fit_widths(content_width, self.panes.fractions);
            let palette = *context.palette;

            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                rects[0] = pane(ui, widths[0], height, |ui| {
                    self.show_left(ui, widths[0], height, context, actions);
                });
                handles[0] = self.handle(ui, 0, height, content_width, &palette);
                rects[1] = pane(ui, widths[1], height, |ui| {
                    self.show_center(ui, widths[1], height, context, &match_lines, actions);
                });
                handles[1] = self.handle(ui, 1, height, content_width, &palette);
                rects[2] = pane(ui, widths[2], height, |ui| {
                    self.show_right(ui, widths[2], height, context, &match_lines, actions);
                });
            });
            #[cfg(test)]
            {
                self.geometry = Some(PaneGeometry {
                    panes: rects,
                    handles,
                    stacked: false,
                    total: Rect::from_min_size(ui.min_rect().min, Vec2::new(width, height)),
                });
            }
            let _ = (rects, handles);
        }

        self.match_lines = match_lines;
        if let Some(fractions) = self.panes.pending.take() {
            let sizes = PaneSizes {
                tree: f64::from(fractions[0]),
                matches: f64::from(fractions[1]),
                preview: f64::from(fractions[2]),
            };
            if sizes.validate().is_ok() {
                actions.push(ViewAction::PaneSizesChanged(sizes));
            }
        }
    }

    fn apply_tour_cue(&mut self, cue: super::tour::TourCue) {
        if let super::tour::TourCue::SelectMatchIndex(index) = cue {
            self.matches.select_index(index);
        }
    }
}

fn pane(ui: &mut Ui, width: f32, height: f32, add_contents: impl FnOnce(&mut Ui)) -> Rect {
    let width = safe(width);
    let height = safe(height);
    let response = ui.allocate_ui_with_layout(
        Vec2::new(width, height),
        Layout::top_down(Align::Min),
        |ui| {
            ui.set_min_size(Vec2::new(width, height));
            ui.set_max_width(width);
            ui.set_max_height(height);
            add_contents(ui);
        },
    );
    response.response.rect
}

fn safe(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn sanitize_fractions(fractions: [f32; 3]) -> [f32; 3] {
    let mut fixed = [0.0_f32; 3];
    for (index, value) in fractions.iter().enumerate() {
        fixed[index] = if value.is_finite() && *value > 0.0 {
            *value
        } else {
            1.0 / 3.0
        };
    }
    let sum: f32 = fixed.iter().sum();
    if sum <= 0.0 {
        return DEFAULT_FRACTIONS;
    }
    for value in &mut fixed {
        *value /= sum;
    }
    fixed
}

/// Water-filling width allocation honoring [`MIN_PANE_WIDTH`] whenever the
/// available content width can afford it.
pub(crate) fn fit_widths(content_width: f32, fractions: [f32; 3]) -> [f32; 3] {
    let content = safe(content_width);
    if content <= 0.0 {
        return [0.0; 3];
    }
    let fractions = sanitize_fractions(fractions);
    let min = MIN_PANE_WIDTH.min(content / 3.0);
    let mut widths = [
        content * fractions[0],
        content * fractions[1],
        content * fractions[2],
    ];
    let mut fixed = [false; 3];
    for _ in 0..4 {
        let fixed_sum: f32 = (0..3)
            .filter(|index| fixed[*index])
            .map(|index| widths[index])
            .sum();
        let free_sum = (content - fixed_sum).max(0.0);
        let free_fraction: f32 = (0..3)
            .filter(|index| !fixed[*index])
            .map(|index| fractions[index])
            .sum();
        for index in 0..3 {
            if !fixed[index] {
                widths[index] = if free_fraction > 0.0 {
                    free_sum * fractions[index] / free_fraction
                } else {
                    free_sum / 3.0
                };
            }
        }
        let mut changed = false;
        for index in 0..3 {
            if !fixed[index] && widths[index] < min {
                fixed[index] = true;
                widths[index] = min;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let sum: f32 = widths.iter().sum();
    if sum > content && sum > 0.0 {
        let scale = content / sum;
        for width in &mut widths {
            *width *= scale;
        }
    }
    widths
}

fn resize_pair(start: [f32; 3], handle: usize, delta: f32, content_width: f32) -> [f32; 3] {
    if handle > 1 {
        return start;
    }
    let content = safe(content_width);
    if content <= 0.0 {
        return start;
    }
    let widths = fit_widths(content, start);
    let pair = widths[handle] + widths[handle + 1];
    if pair <= 0.0 {
        return start;
    }
    let min = MIN_PANE_WIDTH.min(pair / 2.0);
    let left = (widths[handle] + delta).clamp(min, (pair - min).max(min));
    let mut new_widths = widths;
    new_widths[handle] = left;
    new_widths[handle + 1] = (pair - left).max(0.0);
    let sum: f32 = new_widths.iter().sum();
    if sum <= 0.0 {
        return start;
    }
    sanitize_fractions([
        new_widths[0] / sum,
        new_widths[1] / sum,
        new_widths[2] / sum,
    ])
}

/// Builds the per-file match-line map for hydration/minimap ticks.
#[cfg(test)]
pub(crate) fn match_lines_for_hits(hits: &[reposearch::search::SearchHit]) -> MatchLines {
    let mut lines: HashMap<i64, Vec<usize>> = HashMap::new();
    for hit in hits {
        lines.entry(hit.file_id).or_default().push(hit.line);
    }
    for values in lines.values_mut() {
        values.sort_unstable();
        values.dedup();
    }
    lines
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect as EguiRect, Vec2 as EguiVec2};
    use reposearch::db::{FileMeta as DbFileMeta, WorkspaceCatalog};
    use reposearch::repo::RepoRecord;
    use reposearch::search::SearchHit;
    use reposearch_gui_core::{
        catalog::CatalogSnapshot,
        lexer::{self, Symbol},
        live_file::{BlockReason, HydratedFile, LiveFileBlock, LiveFileCacheKey},
        minimap::MinimapSummary,
    };

    use super::*;
    use crate::ui::treemap_widget::MapTarget;

    const SIZE: EguiVec2 = EguiVec2::new(1280.0, 800.0);

    fn catalog(file_count: usize) -> CatalogSnapshot {
        let mut files = Vec::new();
        for index in 0..file_count {
            files.push(DbFileMeta {
                file_id: index as i64 + 1,
                rel_path: format!("src/file_{index:04}.rs"),
                ext: "rs".to_owned(),
                size_bytes: 256,
                mtime_ns: 1,
            });
        }
        let repo = RepoRecord {
            id: 7,
            name: "fixture".to_owned(),
            root_path: std::path::PathBuf::from("/repos/fixture"),
            root_dev: 1,
            root_ino: 2,
            created_at: 0,
            last_indexed_at: None,
            last_index_status: "ok".to_owned(),
            file_count: file_count as i64,
            chunk_count: 0,
        };
        CatalogSnapshot::build(&WorkspaceCatalog {
            repos: vec![repo],
            files_by_repo: HashMap::from([(7, files)]),
            data_version: 1,
        })
    }

    fn hit(file_id: i64, line: usize, score: f64) -> SearchHit {
        SearchHit {
            repo_id: 7,
            repo_name: "fixture".to_owned(),
            file_id,
            chunk_id: file_id,
            chunk_seq: 0,
            rel_path: format!("src/file_{:04}.rs", file_id - 1),
            ext: "rs".to_owned(),
            line,
            end_line: line,
            column: 1,
            byte_offset: 0,
            local_byte_offset: 0,
            match_byte_len: 2,
            score,
        }
    }

    fn hydrated(file_id: i64, text: &str, stale: bool) -> Arc<HydratedFile> {
        let content: Arc<str> = Arc::from(text);
        let symbols: Arc<[Symbol]> = Arc::from(lexer::extract_symbols("src/main.rs", text));
        let highlights = Arc::new(lexer::highlight("src/main.rs", text));
        let minimap = Arc::new(MinimapSummary::build(&content, &symbols, &[1, 2]));
        Arc::new(HydratedFile {
            file_id,
            freshness_epoch: 0,
            config_generation: 0,
            db_dev: 1,
            db_ino: 2,
            repo_root_dev: 1,
            repo_root_ino: 2,
            rel_path: format!("src/file_{:04}.rs", file_id - 1),
            live_dev: 3,
            live_ino: 4,
            live_mtime_ns: 5,
            live_ctime_ns: 6,
            live_size_bytes: text.len() as u64,
            indexed_mtime_ns: if stale { 1 } else { 5 },
            stale,
            content,
            symbols,
            highlights,
            minimap,
            cache_key: LiveFileCacheKey {
                db_dev: 1,
                db_ino: 2,
                freshness_epoch: 0,
                repo_root_dev: 1,
                repo_root_ino: 2,
                rel_path: format!("src/file_{:04}.rs", file_id - 1),
                file_id,
                live_dev: 3,
                live_ino: 4,
                live_mtime_ns: 5,
                live_ctime_ns: 6,
                live_size_bytes: text.len() as u64,
                config_generation: 0,
            },
        })
    }

    fn raw_input(time: f64, events: Vec<Event>) -> RawInput {
        RawInput {
            screen_rect: Some(EguiRect::from_min_size(Pos2::ZERO, SIZE)),
            time: Some(time),
            events,
            focused: true,
            ..Default::default()
        }
    }

    struct Harness {
        ctx: egui::Context,
        split: SplitView,
        store: super::super::HydrationStore,
        catalog: CatalogSnapshot,
        hits: Vec<SearchHit>,
        actions: Vec<ViewAction>,
        time: f64,
    }

    impl Harness {
        fn new(catalog: CatalogSnapshot, hits: Vec<SearchHit>) -> Self {
            Self {
                ctx: egui::Context::default(),
                split: SplitView::default(),
                store: super::super::HydrationStore::new(),
                catalog,
                hits,
                actions: Vec::new(),
                time: 0.0,
            }
        }

        fn frame(&mut self, events: Vec<Event>) {
            self.frame_with_selected(events, None);
        }

        fn frame_with_selected(&mut self, events: Vec<Event>, selected_file: Option<i64>) {
            self.time += 0.05;
            let time = self.time;
            let input = raw_input(time, events);
            let split = &mut self.split;
            let store = &mut self.store;
            let catalog = &self.catalog;
            let hits = &self.hits;
            let actions = &mut self.actions;
            let search_generation = 1;
            let palette = &crate::theme::OBSIDIAN;
            self.ctx
                .run_ui(input, |ui| {
                    let mut context = ViewContext {
                        palette,
                        catalog: Some(catalog),
                        hits,
                        query: "needle",
                        selected_file,
                        db_ready: true,
                        config_generation: 0,
                        freshness_epoch: 0,
                        db_identity: Some((1, 2)),
                        search_generation,
                        pane_sizes: PaneSizes::default(),
                        hydration: store,
                        live: None,
                    };
                    split.show(ui, &mut context, actions);
                })
                .drop_without_applying_deltas();
        }

        fn click(&mut self, position: Pos2) {
            let press = Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            };
            let release = Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            };
            self.frame(vec![Event::PointerMoved(position)]);
            self.frame(vec![Event::PointerMoved(position), press]);
            self.frame(vec![Event::PointerMoved(position), release]);
        }

        fn take_actions(&mut self) -> Vec<ViewAction> {
            std::mem::take(&mut self.actions)
        }
    }

    fn finite_rect(rect: EguiRect) -> bool {
        rect.min.x.is_finite()
            && rect.min.y.is_finite()
            && rect.max.x.is_finite()
            && rect.max.y.is_finite()
            && rect.width() >= 0.0
            && rect.height() >= 0.0
    }

    #[test]
    fn fit_widths_never_goes_negative_or_exceeds_content() {
        for content in [0.0, 1.0, 50.0, 72.0, 120.0, 400.0, 10_000.0] {
            for fractions in [
                [0.28, 0.36, 0.36],
                [0.001, 0.998, 0.001],
                [0.5, 0.5, 0.0],
                [f32::NAN, 0.4, 0.6],
                [-1.0, 2.0, 0.5],
            ] {
                let widths = fit_widths(content, fractions);
                assert!(widths
                    .iter()
                    .all(|width| width.is_finite() && *width >= 0.0));
                let sum: f32 = widths.iter().sum();
                assert!(
                    sum <= content + 1.0e-3,
                    "content={content} widths={widths:?}"
                );
                if content >= STACK_BREAKPOINT {
                    assert!(
                        widths.iter().all(|width| *width >= MIN_PANE_WIDTH - 1.0e-3),
                        "content={content} widths={widths:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn resize_pair_honors_the_pane_floor() {
        let start = [0.28, 0.36, 0.36];
        for delta in [-10_000.0, -400.0, -50.0, 0.0, 50.0, 400.0, 10_000.0] {
            let fractions = resize_pair(start, 0, delta, 900.0);
            let widths = fit_widths(900.0 - 2.0 * HANDLE_WIDTH, fractions);
            assert!(widths.iter().all(|width| *width >= MIN_PANE_WIDTH - 1.0e-3));
            assert!(fractions.iter().all(|fraction| *fraction > 0.0));
            let sum: f32 = fractions.iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-4);
        }
    }

    #[test]
    fn ft47_panes_resize_to_the_floor_without_negative_geometry() {
        let mut harness = Harness::new(catalog(4), vec![hit(1, 1, 1.0)]);
        harness
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", false));
        harness.frame(Vec::new());
        let geometry = harness.split.geometry().expect("geometry");
        assert!(!geometry.stacked);
        for rect in geometry.panes {
            assert!(finite_rect(rect));
        }
        for rect in geometry.handles.into_iter().flatten() {
            assert!(finite_rect(rect));
        }

        // Drag the first handle hard to the left; the pane floor must hold.
        let handle = geometry.handles[0].expect("handle 0");
        let start = handle.center();
        harness.frame(vec![Event::PointerMoved(start)]);
        harness.frame(vec![
            Event::PointerMoved(start),
            Event::PointerButton {
                pos: start,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        let target = Pos2::new(start.x - 600.0, start.y);
        harness.frame(vec![Event::PointerMoved(target)]);
        harness.frame(vec![
            Event::PointerMoved(target),
            Event::PointerButton {
                pos: target,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ]);

        let fractions = harness.split.pane_fractions();
        assert!(fractions.iter().all(|fraction| *fraction > 0.0));
        let widths = fit_widths(1280.0 - 2.0 * HANDLE_WIDTH, fractions);
        assert!(widths.iter().all(|width| *width >= MIN_PANE_WIDTH - 1.0e-3));
        let geometry = harness.split.geometry().expect("geometry after drag");
        for rect in geometry.panes {
            assert!(finite_rect(rect));
        }

        // Near-minimum windows switch to the stacked layout, still with
        // non-negative geometry.
        for (width, height) in [(240.0, 240.0), (120.0, 90.0), (1.0, 1.0)] {
            let input = RawInput {
                screen_rect: Some(EguiRect::from_min_size(
                    Pos2::ZERO,
                    EguiVec2::new(width, height),
                )),
                time: Some(harness.time + 0.05),
                events: Vec::new(),
                focused: true,
                ..Default::default()
            };
            harness.time += 0.05;
            let split = &mut harness.split;
            let store = &mut harness.store;
            let catalog = &harness.catalog;
            let hits = &harness.hits;
            let actions = &mut harness.actions;
            let palette = &crate::theme::OBSIDIAN;
            harness
                .ctx
                .run_ui(input, |ui| {
                    let mut context = ViewContext {
                        palette,
                        catalog: Some(catalog),
                        hits,
                        query: "needle",
                        selected_file: None,
                        db_ready: true,
                        config_generation: 0,
                        freshness_epoch: 0,
                        db_identity: Some((1, 2)),
                        search_generation: 1,
                        pane_sizes: PaneSizes::default(),
                        hydration: store,
                        live: None,
                    };
                    split.show(ui, &mut context, actions);
                })
                .drop_without_applying_deltas();
            let geometry = harness.split.geometry().expect("geometry");
            for rect in geometry.panes {
                assert!(finite_rect(rect), "size {width}x{height}: {rect:?}");
            }
        }
    }

    #[test]
    fn ft48_hidpi_scale_changes_recompute_clean_geometry() {
        let mut harness = Harness::new(catalog(4), vec![hit(1, 1, 1.0)]);
        harness
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", false));
        for scale in [1.0_f32, 2.0, 1.25, 0.75] {
            harness.ctx.set_pixels_per_point(scale);
            harness.frame(Vec::new());
            let geometry = harness.split.geometry().expect("geometry");
            for rect in geometry.panes {
                assert!(finite_rect(rect), "scale {scale}: {rect:?}");
            }
            for rect in geometry.handles.into_iter().flatten() {
                assert!(finite_rect(rect), "scale {scale} handle: {rect:?}");
            }
            assert!(finite_rect(geometry.total));
        }
    }

    #[test]
    fn j_k_navigation_never_steals_focus_from_a_text_edit() {
        let mut harness = Harness::new(
            catalog(4),
            vec![hit(1, 1, 1.0), hit(2, 1, 2.0), hit(3, 1, 3.0)],
        );
        for file_id in 1..=3 {
            harness
                .store
                .install_ready(0, file_id, hydrated(file_id, "fn main() {}\n", false));
        }
        let focus_id = egui::Id::unique("focus-probe");
        let mut text = String::new();

        let run =
            |harness: &mut Harness, text: &mut String, events: Vec<Event>, request_focus: bool| {
                harness.time += 0.05;
                let time = harness.time;
                let input = raw_input(time, events);
                let split = &mut harness.split;
                let store = &mut harness.store;
                let catalog = &harness.catalog;
                let hits = &harness.hits;
                let actions = &mut harness.actions;
                let palette = &crate::theme::OBSIDIAN;
                harness
                    .ctx
                    .run_ui(input, |ui| {
                        let response = ui.add(
                            egui::TextEdit::singleline(text)
                                .id(focus_id)
                                .desired_width(180.0),
                        );
                        if request_focus {
                            response.request_focus();
                        }
                        let mut context = ViewContext {
                            palette,
                            catalog: Some(catalog),
                            hits,
                            query: "needle",
                            selected_file: None,
                            db_ready: true,
                            config_generation: 0,
                            freshness_epoch: 0,
                            db_identity: Some((1, 2)),
                            search_generation: 1,
                            pane_sizes: PaneSizes::default(),
                            hydration: store,
                            live: None,
                        };
                        split.show(ui, &mut context, actions);
                    })
                    .drop_without_applying_deltas();
            };

        run(&mut harness, &mut text, Vec::new(), true);
        run(&mut harness, &mut text, Vec::new(), false);
        assert!(harness.ctx.memory(|memory| memory.has_focus(focus_id)));
        let selected_before = harness.split.matches().selected_index();

        run(
            &mut harness,
            &mut text,
            vec![
                Event::Key {
                    key: Key::J,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
                Event::Text("j".to_owned()),
            ],
            false,
        );
        assert_eq!(text, "j", "the focused TextEdit must receive the keystroke");
        assert_eq!(harness.split.matches().selected_index(), selected_before);

        harness
            .ctx
            .memory_mut(|memory| memory.surrender_focus(focus_id));
        run(&mut harness, &mut text, Vec::new(), false);
        run(
            &mut harness,
            &mut text,
            vec![Event::Key {
                key: Key::J,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            false,
        );
        assert_eq!(harness.split.matches().selected_index(), Some(1));
        run(
            &mut harness,
            &mut text,
            vec![Event::Key {
                key: Key::K,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            false,
        );
        assert_eq!(harness.split.matches().selected_index(), Some(0));
        assert_eq!(text, "j");
    }

    #[test]
    fn loading_stale_and_blocked_states_render_without_leaked_bytes() {
        // Loading skeleton + exactly the viewport-priority requests.
        let mut harness = Harness::new(
            catalog(40),
            (1..=40).map(|id| hit(id, 1, id as f64)).collect(),
        );
        harness.frame(Vec::new());
        let requests = harness.store.take_requests();
        assert!(!requests.is_empty(), "visible rows must request hydration");
        assert!(
            requests.len() < harness.hits.len(),
            "only visible rows/preview should hydrate"
        );
        let state = harness
            .split
            .preview()
            .debug_state()
            .expect("preview state");
        assert!(matches!(
            state,
            super::super::code_preview::PreviewDebugState::Loading { .. }
        ));
        assert!(harness
            .split
            .matches()
            .debug_rows()
            .iter()
            .any(|row| row.loading && row.rendered_text.is_empty()));
        harness.frame(Vec::new());
        assert!(
            harness.store.take_requests().is_empty(),
            "duplicate Loading entries must not re-enqueue"
        );

        // Stale leaf renders current content plus the stale badge.
        let mut stale = Harness::new(catalog(2), vec![hit(1, 1, 1.0)]);
        stale
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", true));
        stale.frame(Vec::new());
        match stale.split.preview().debug_state().expect("state") {
            super::super::code_preview::PreviewDebugState::Ready {
                stale,
                rendered_text,
                ..
            } => {
                assert!(*stale);
                assert_eq!(rendered_text, "fn main() {}");
            }
            other => panic!("unexpected state {other:?}"),
        }
        let row = stale
            .split
            .matches()
            .debug_rows()
            .first()
            .expect("match row");
        assert!(row.has_match_highlight);
        assert!(!row.rendered_text.is_empty());

        // Blocked leaves attach zero bytes in both surfaces.
        let mut blocked = Harness::new(catalog(2), vec![hit(1, 1, 1.0)]);
        blocked.store.install_blocked(
            0,
            1,
            LiveFileBlock::new(BlockReason::SecretExcluded, "credential pattern"),
        );
        blocked.frame(Vec::new());
        match blocked.split.preview().debug_state().expect("state") {
            super::super::code_preview::PreviewDebugState::Blocked { code, .. } => {
                assert_eq!(*code, "secret_excluded");
            }
            other => panic!("unexpected state {other:?}"),
        }
        let row = blocked
            .split
            .matches()
            .debug_rows()
            .first()
            .expect("match row");
        assert_eq!(row.blocked, Some("secret_excluded"));
        assert!(row.rendered_text.is_empty());
    }

    #[test]
    fn split_view_requests_zero_repaints_when_idle() {
        let mut harness = Harness::new(catalog(3), vec![hit(1, 1, 1.0)]);
        harness
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", false));
        harness.frame(Vec::new());
        harness.frame(Vec::new());

        let repaints = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&repaints);
        harness.ctx.set_repaint_observer(move |_| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        for _ in 0..30 {
            harness.frame(Vec::new());
        }
        assert_eq!(
            repaints.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "an idle split view must not request repaints"
        );
    }

    #[test]
    fn treemap_tree_and_other_tiles_emit_scope_actions_and_drill_down() {
        let mut harness = Harness::new(catalog(300), vec![hit(1, 1, 1.0)]);
        harness
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", false));
        harness.frame(Vec::new());

        let repo_tile = harness
            .split
            .treemap()
            .debug_tiles()
            .iter()
            .find(|tile| tile.target == MapTarget::Repo(7))
            .cloned()
            .expect("repo tile");
        harness.click(repo_tile.rect.center());
        let actions = harness.take_actions();
        assert!(actions.iter().any(|action| matches!(
            action,
            ViewAction::ScopePath {
                repo_id: Some(7),
                ..
            }
        )));

        harness.frame(Vec::new());
        let src_tile = harness
            .split
            .treemap()
            .debug_tiles()
            .iter()
            .find(|tile| matches!(tile.target, MapTarget::Dir(_)))
            .cloned()
            .expect("src directory tile");
        harness.click(src_tile.rect.center());
        harness.frame(Vec::new());
        let file_tile = harness
            .split
            .treemap()
            .debug_tiles()
            .iter()
            .find(|tile| matches!(tile.target, MapTarget::File(_)))
            .cloned()
            .expect("file tile");
        harness.click(file_tile.rect.center());
        let actions = harness.take_actions();
        assert!(actions
            .iter()
            .any(|action| matches!(action, ViewAction::SelectFile { .. })));
        assert!(actions.iter().any(|action| matches!(
            action,
            ViewAction::ScopePath {
                repo_id: Some(7),
                path_glob: Some(_)
            }
        )));
        harness.frame(Vec::new());
        let other_tile = harness
            .split
            .treemap()
            .debug_tiles()
            .iter()
            .find(|tile| tile.target == MapTarget::Other)
            .cloned()
            .expect("+N other tile after scoping to 300 files");
        assert_eq!(other_tile.label, "+44 other");
        harness.click(other_tile.rect.center());
        assert_eq!(harness.split.treemap().page(), 1);

        // A tree directory click scopes the active path filter.
        let mut tree = Harness::new(catalog(20), vec![hit(1, 1, 1.0)]);
        tree.store
            .install_ready(0, 1, hydrated(1, "fn main() {}\n", false));
        tree.frame(Vec::new());
        let dir_node = tree
            .split
            .tree()
            .debug_nodes()
            .iter()
            .find(|node| matches!(node.kind, MapTarget::Dir(_)))
            .cloned()
            .expect("directory node");
        assert!(!dir_node.label.is_empty());
        tree.click(dir_node.rect.center());
        let actions = tree.take_actions();
        assert!(actions.iter().any(|action| matches!(
            action,
            ViewAction::ScopePath {
                repo_id: Some(7),
                path_glob: Some(_)
            }
        )));
    }

    #[test]
    fn minimap_and_editor_button_are_clickable() {
        let mut harness = Harness::new(catalog(2), vec![hit(1, 1, 1.0)]);
        harness
            .store
            .install_ready(0, 1, hydrated(1, "fn main() {\n    let x = 1;\n}", false));
        harness.frame(Vec::new());
        let minimap = harness
            .split
            .preview()
            .minimap_rect()
            .expect("minimap rect");
        harness.click(Pos2::new(minimap.center().x, minimap.bottom() - 2.0));
        assert_eq!(harness.split.preview().last_minimap_click(), Some(3));

        let button = harness
            .split
            .preview()
            .editor_button_rect()
            .expect("editor button rect");
        harness.take_actions();
        harness.click(button.center());
        let actions = harness.take_actions();
        assert!(actions.iter().any(|action| matches!(
            action,
            ViewAction::OpenInEditor {
                repo_id: 7,
                line: 1,
                ..
            }
        )));
    }

    #[test]
    fn match_lines_are_sorted_and_deduplicated() {
        let hit = |file_id: i64, line: usize| reposearch::search::SearchHit {
            repo_id: 1,
            repo_name: "repo".to_owned(),
            file_id,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: "src/main.rs".to_owned(),
            ext: "rs".to_owned(),
            line,
            end_line: line,
            column: 1,
            byte_offset: 0,
            local_byte_offset: 0,
            match_byte_len: 1,
            score: 1.0,
        };
        let map = match_lines_for_hits(&[hit(1, 5), hit(1, 2), hit(1, 5), hit(2, 1)]);
        assert_eq!(map.get(&1), Some(&vec![2, 5]));
        assert_eq!(map.get(&2), Some(&vec![1]));
    }
}
