//! Interactive branching-tree canvas for the Tree view (SPEC D-04, D-12, D-13b,
//! D-14, STORIES S-16, FT-48, PS-08).
//!
//! # Rendering contract
//!
//! * The canvas is an effectively infinite, subtle dot grid on the Obsidian
//!   `#0D1117` background.
//! * Branches are cubic Bezier curves. Hit paths glow amber, the currently
//!   selected path glows cyan, and zero-hit/collapsed pills are muted grey.
//! * **Frustum culling is mandatory**: the render loop asks
//!   [`Camera::frustum`] for the visible world rectangle and only paints the
//!   node/edge indices returned by [`BranchTreeLayout::cull`]. Off-screen
//!   nodes and edges are never painted or label-laid-out.
//! * **LOD text elision is mandatory**: when `camera.zoom() < 0.35` no node
//!   label is laid out or painted (D-14).
//!
//! # Content contract
//!
//! File contents, symbols, and previews are never read from the filesystem on
//! the UI/render thread. Expanding a file node lazily submits a
//! [`LiveFileRequest`] through the [`LiveFileAccess`] view service, which
//! marks the bounded [`HydrationMap`](reposearch_gui_core::worker::HydrationMap)
//! as loading and enqueues work for the background `LiveFileWorker`. Secret-
//! excluded and extra-ignored files therefore arrive as structured blocked
//! states with zero bytes.
//!
//! # Interaction
//!
//! * Drag to pan; scroll-wheel and trackpad pinch zoom around the cursor.
//! * `Fit`, `100%`, and `Reset` camera actions.
//! * `Matched branches only` toggle (ON by default, matching S-10).
//! * Clicking a repository/directory toggles its branch; clicking a file
//!   lazily expands its symbols and opens the quick-preview popover; clicking
//!   a `+N more` pill drills down (D-13b).
//! * Selecting or hovering a symbol asks the background `RefArcWorker` for
//!   bounded best-effort reference arcs and paints dashed glowing cyan curves
//!   labelled [`REFERENCE_UI_LABEL`] until deselection clears them.

use std::{
    collections::{hash_map::DefaultHasher, BTreeSet, HashMap, HashSet},
    hash::{Hash, Hasher},
    path::PathBuf,
    time::{Duration, Instant},
};

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use reposearch::{repo::RepoRecord, search::SearchHit};
use reposearch_gui_core::{
    branch_tree::{
        BranchEdge, BranchNodeKind, BranchSymbol, BranchTreeLayout, BranchTreeOptions,
        CulledBranchTree,
    },
    camera::{Camera, Rect as WorldRect, Vec2 as WorldVec2},
    catalog::CatalogSnapshot,
    hits::HitOverlay,
    live_file::{HydrationState, LiveFileRequest},
    ref_arcs::{
        RefArcDeselect, RefArcIntent, RefArcState, RefArcWorker, RefArcWorkerHandle,
        ReferenceSelection, MAX_REFERENCE_FILES, REFERENCE_HOVER_DEBOUNCE, REFERENCE_UI_LABEL,
    },
};

use crate::{
    theme::Palette,
    ui::{
        quick_preview::{self, PreviewBody, PreviewTarget, QuickPreviewAction},
        radar_minimap::{self, RadarMinimap},
        tour::TourCue,
        LiveFileAccess, ViewAction, ViewContext, ViewSlot,
    },
};

/// Infinite dot-grid world spacing in world units.
pub const DOT_GRID_WORLD_STEP: f64 = 32.0;
/// Smallest on-screen dot spacing before the grid step doubles.
pub const DOT_GRID_MIN_SCREEN_STEP: f32 = 12.0;
/// Hard bound on dot primitives per frame.
pub const DOT_GRID_MAX_DOTS: usize = 2_048;
/// Node corner radius in points.
pub const NODE_CORNER_RADIUS: f32 = 5.0;
/// Canvas overlay margin in points.
pub const CANVAS_OVERLAY_MARGIN: f32 = 12.0;
/// Expanded-file symbol animation duration.
pub const EXPANSION_ANIMATION: Duration = Duration::from_millis(160);
/// Maximum symbols contributed by one hydrated file.
pub const MAX_SYMBOLS_PER_FILE: usize = 64;
/// Maximum total symbols in one layout.
pub const MAX_LAYOUT_SYMBOLS: usize = 256;
/// Maximum time spent polling for a reference-arc result after submission.
pub const REF_ARC_POLL_WINDOW: Duration = Duration::from_secs(1);
/// Poll interval while a reference-arc request is awaiting its event.
pub const REF_ARC_POLL_INTERVAL: Duration = Duration::from_millis(16);

/// Stable identity of a laid-out node across layout rebuilds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKey {
    /// Workspace root.
    Workspace,
    /// Repository node.
    Repo(u32),
    /// Directory/compressed chain, keyed by its first directory.
    Dir(u32),
    /// Catalog file, keyed by `files.id`.
    File(i64),
    /// Symbol, keyed by owner `files.id` and 1-based declaration line.
    Symbol(i64, u32),
    /// `+N more` drill-down pill.
    More(u32),
}

/// One selected leaf in the canvas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedLeaf {
    /// Stable node identity.
    pub node_key: NodeKey,
    /// Indexed `files.id`.
    pub file_id: i64,
    /// Repository-relative path.
    pub rel_path: String,
    /// 1-based target line.
    pub line: usize,
    /// 1-based byte column.
    pub column: usize,
    /// Global 0-based byte offset (hits only; 0 for symbol selections).
    pub byte_offset: usize,
    /// Match length in bytes (0 for symbol selections).
    pub match_byte_len: usize,
    /// Symbol name when the leaf is a declaration.
    pub symbol_name: Option<String>,
}

impl SelectedLeaf {
    /// Builds the quick-preview target for this leaf.
    pub fn preview_target(&self) -> PreviewTarget {
        PreviewTarget {
            file_id: self.file_id,
            rel_path: self.rel_path.clone(),
            line: self.line,
            column: self.column,
            byte_offset: self.byte_offset,
            match_byte_len: self.match_byte_len,
        }
    }
}

/// Paint accounting captured from the last render pass (PS-08 proxy assertions).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PaintStats {
    /// Nodes actually painted this frame.
    pub nodes_painted: usize,
    /// Edges actually painted this frame.
    pub edges_painted: usize,
    /// Labels actually laid out and painted this frame.
    pub labels_painted: usize,
    /// Nodes returned by the frustum query.
    pub culled_nodes: usize,
    /// Edges returned by the frustum query.
    pub culled_edges: usize,
    /// Reference arcs painted this frame.
    pub reference_arcs_painted: usize,
}

/// The S-16 tree-canvas view slot.
pub struct TreeCanvasView {
    state: TreeCanvasState,
}

impl Default for TreeCanvasView {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeCanvasView {
    /// Creates the view. The bounded reference-arc worker is spawned lazily on
    /// the first hover/selection so an idle app carries no extra thread.
    pub fn new() -> Self {
        Self {
            state: TreeCanvasState::new(),
        }
    }

    /// Test-only access to the pure state for headless assertions.
    #[cfg(test)]
    fn state(&self) -> &TreeCanvasState {
        &self.state
    }

    /// Test-only mutable access to the pure state.
    #[cfg(test)]
    fn state_mut(&mut self) -> &mut TreeCanvasState {
        &mut self.state
    }
}

impl ViewSlot for TreeCanvasView {
    fn show(&mut self, ui: &mut Ui, context: &mut ViewContext<'_>, actions: &mut Vec<ViewAction>) {
        self.state.show(ui, context, actions);
    }

    fn apply_tour_cue(&mut self, cue: TourCue) {
        self.state.pending_tour_cues.push(cue);
    }
}

/// Pure-ish canvas state (camera, layout, selection, widget interactions).
pub struct TreeCanvasState {
    /// Pan/zoom camera.
    pub camera: Camera,
    /// Layout options, including the matched-branches-only toggle.
    pub options: BranchTreeOptions,
    collapsed: HashSet<NodeKey>,
    expanded_files: BTreeSet<i64>,
    selected: Option<SelectedLeaf>,
    hovered: Option<NodeKey>,
    layout: Option<BranchTreeLayout>,
    node_keys: Vec<NodeKey>,
    overlay: HitOverlay,
    layout_key: Option<u64>,
    catalog_ptr: usize,
    file_index: HashMap<i64, u32>,
    auto_fitted: bool,
    paint_stats: PaintStats,
    canvas_rect: Rect,
    controls_estimate: Rect,
    radar_estimate: Rect,
    preview_estimate: Rect,
    expansion_started: Option<Instant>,
    last_symbol_nodes: usize,
    ref_arcs: RefArcState,
    ref_worker: Option<RefArcWorkerHandle>,
    ref_intent: Option<RefArcIntent>,
    ref_requested: HashSet<i64>,
    ref_fingerprint: u64,
    ref_awaiting_event: bool,
    ref_poll_until: Option<Instant>,
    radar: RadarMinimap,
    pending_tour_cues: Vec<TourCue>,
}

impl Default for TreeCanvasState {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeCanvasState {
    /// Creates idle canvas state centered on the world origin at 100%.
    pub fn new() -> Self {
        Self {
            camera: Camera::from_size(1280.0, 800.0),
            options: BranchTreeOptions::default(),
            collapsed: HashSet::new(),
            expanded_files: BTreeSet::new(),
            selected: None,
            hovered: None,
            layout: None,
            node_keys: Vec::new(),
            overlay: HitOverlay::new(),
            layout_key: None,
            catalog_ptr: 0,
            file_index: HashMap::new(),
            auto_fitted: false,
            paint_stats: PaintStats::default(),
            canvas_rect: Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0)),
            controls_estimate: Rect::NOTHING,
            radar_estimate: Rect::NOTHING,
            preview_estimate: Rect::NOTHING,
            expansion_started: None,
            last_symbol_nodes: 0,
            ref_arcs: RefArcState::new(),
            ref_worker: None,
            ref_intent: None,
            ref_requested: HashSet::new(),
            ref_fingerprint: 0,
            ref_awaiting_event: false,
            ref_poll_until: None,
            radar: RadarMinimap::new(),
            pending_tour_cues: Vec::new(),
        }
    }

    fn show(&mut self, ui: &mut Ui, context: &mut ViewContext<'_>, actions: &mut Vec<ViewAction>) {
        let ctx = ui.ctx().clone();
        let canvas_rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(canvas_rect, Sense::click_and_drag());
        self.canvas_rect = canvas_rect;
        self.camera.set_viewport(world_rect_from_egui(canvas_rect));

        self.pump_ref_events();

        // Clone the palette token (Copy) and take temporary access to the
        // hydration service. `ViewContext` lives for this frame only.
        let palette = *context.palette;
        let mut live = context.live.take();

        let Some(catalog) = context.catalog else {
            self.clear_for_missing_catalog();
            self.paint_empty(ui, canvas_rect, &palette);
            return;
        };

        self.sync_catalog_identity(catalog);
        self.sync_layout(catalog, context.hits, &mut live);
        self.apply_pending_tour_cues(catalog, context.hits, context.query, &mut live, actions);

        let viewport = ctx.input(|input| input.content_rect());

        // Ensure a visible preview is being hydrated, then build its body once
        // for this frame. The body also determines the exact popover bounds
        // used for pointer arbitration below.
        self.ensure_preview_hydration(catalog, context.hits, &mut live);
        let preview = self.preview_model(&mut live);

        // Deterministic overlay rectangles used to keep canvas gestures from
        // stealing pointers over floating widgets.
        self.controls_estimate = Rect::from_min_size(
            Pos2::new(
                canvas_rect.min.x + CANVAS_OVERLAY_MARGIN,
                canvas_rect.min.y + CANVAS_OVERLAY_MARGIN,
            ),
            Vec2::new(430.0, 34.0),
        );
        self.radar_estimate = radar_minimap::widget_rect(canvas_rect);
        self.preview_estimate = preview
            .as_ref()
            .map(|(_, body, anchor)| {
                quick_preview::popover_rect(viewport, *anchor, body.row_count())
            })
            .unwrap_or(Rect::NOTHING);

        let pointer = ui.input(|input| input.pointer.hover_pos());
        let over_overlay = pointer.is_some_and(|point| {
            self.controls_estimate.contains(point)
                || self.radar_estimate.contains(point)
                || self.preview_estimate.contains(point)
        });

        // ---- pan -----------------------------------------------------------
        if !over_overlay && response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            self.camera
                .pan_by_screen(WorldVec2::new(f64::from(delta.x), f64::from(delta.y)));
        }

        // ---- cursor-anchored zoom (pinch and scroll) -----------------------
        if !over_overlay && response.hovered() {
            if let Some(cursor) = pointer {
                let anchor = WorldVec2::new(f64::from(cursor.x), f64::from(cursor.y));
                let (pinch, scroll) =
                    ui.input(|input| (input.zoom_delta(), input.smooth_scroll_delta().y));
                if (f64::from(pinch) - 1.0).abs() > 1.0e-4 {
                    self.camera.zoom_at_screen(anchor, f64::from(pinch));
                } else if scroll.abs() > 0.0 {
                    self.camera.zoom_by_scroll(anchor, f64::from(scroll));
                }
            }
        }

        // ---- culling (done once per frame, before interaction/painting) ----
        let culled = self.culled();
        let world_pointer = pointer.map(|point| {
            self.camera
                .screen_to_world(WorldVec2::new(f64::from(point.x), f64::from(point.y)))
        });

        // ---- click: expand/collapse/select/drill-down ---------------------
        if response.clicked() && !over_overlay {
            if let Some(world) = world_pointer {
                if let Some(index) = self.hit_test(world, &culled) {
                    let activation = self.activation_for(index);
                    self.activate(activation, catalog, context.hits, &mut live, actions);
                    self.pump_ref_events();
                } else {
                    self.clear_selection();
                }
            }
        }

        // ---- hover: debounced reference arcs -------------------------------
        self.update_hover(
            pointer,
            over_overlay,
            response.dragged(),
            &culled,
            catalog,
            context.hits,
            &mut live,
        );

        if ui.input(|input| input.key_pressed(egui::Key::Escape)) && self.selected.is_some() {
            self.clear_selection();
        }

        // ---- paint ---------------------------------------------------------
        let stats = self.paint_canvas(ui, canvas_rect, &palette, &culled);
        let animation = self.animation_progress();
        if animation.is_some_and(|progress| progress < 1.0) {
            ctx.request_repaint();
        }

        // ---- floating overlays --------------------------------------------
        let camera_command = self.show_controls(&ctx, canvas_rect, &palette);
        if let Some(command) = camera_command {
            self.apply_camera_command(command);
        }

        self.radar.show(
            &ctx,
            &palette,
            canvas_rect,
            self.layout.as_ref(),
            &mut self.camera,
        );

        if let Some((target, body, anchor)) = preview {
            if let Some(action) =
                quick_preview::show(&ctx, &palette, viewport, anchor, &target, &body)
            {
                match action {
                    QuickPreviewAction::OpenLine {
                        file_id,
                        rel_path,
                        line,
                        column,
                    } => {
                        if let Some(&file_idx) = self.file_index.get(&file_id) {
                            let repo_id = catalog.repo(catalog.file(file_idx).repo_idx).repo_id;
                            actions.push(ViewAction::OpenInEditor {
                                repo_id,
                                rel_path,
                                line: line as usize,
                                column: column as usize,
                            });
                        }
                    }
                }
            }
        }

        let legend_visible = self
            .selected
            .as_ref()
            .is_some_and(|selection| selection.symbol_name.is_some())
            || self.ref_arcs.hovered().is_some();
        if legend_visible {
            self.show_reference_legend(&ctx, canvas_rect, &palette);
        }

        // ---- reference-arc polling repaint ---------------------------------
        if self.ref_awaiting_event {
            let now = Instant::now();
            let still_waiting = self.ref_poll_until.is_some_and(|until| now < until);
            if still_waiting {
                ctx.request_repaint_after(REF_ARC_POLL_INTERVAL);
            } else {
                self.ref_awaiting_event = false;
            }
        }
        if self.ref_arcs.has_pending_hover() {
            ctx.request_repaint_after(REFERENCE_HOVER_DEBOUNCE);
        }

        self.paint_stats = stats;
    }

    fn clear_for_missing_catalog(&mut self) {
        if self.layout.is_none() && self.selected.is_none() {
            return;
        }
        self.layout = None;
        self.node_keys.clear();
        self.layout_key = None;
        self.file_index.clear();
        self.catalog_ptr = 0;
        self.expanded_files.clear();
        self.clear_selection();
        self.auto_fitted = false;
    }

    fn paint_empty(&self, ui: &mut Ui, canvas_rect: Rect, palette: &Palette) {
        let painter = ui.painter_at(canvas_rect);
        painter.rect_filled(canvas_rect, 0.0, palette.canvas);
        painter.text(
            canvas_rect.center(),
            Align2::CENTER_CENTER,
            "Waiting for an index…",
            FontId::monospace(12.0),
            palette.faint,
        );
    }

    fn sync_catalog_identity(&mut self, catalog: &CatalogSnapshot) {
        let pointer = std::ptr::from_ref(catalog) as usize;
        if self.catalog_ptr == pointer {
            return;
        }
        self.catalog_ptr = pointer;
        self.file_index = catalog
            .files
            .iter()
            .enumerate()
            .map(|(index, file)| (file.file_id, index as u32))
            .collect();
        self.expanded_files
            .retain(|file_id| self.file_index.contains_key(file_id));
        self.collapsed.clear();
        self.options.expanded_dirs.clear();
        self.layout_key = None;
        self.auto_fitted = false;
        // Node keys/indices belong to the previous snapshot; never carry a
        // selection or reference-arc target across an index replacement.
        self.clear_selection();
    }

    fn sync_layout(
        &mut self,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) {
        // Lazily hydrate expanded files (never reads the filesystem here).
        let expanded_ids: Vec<i64> = self.expanded_files.iter().copied().collect();
        let mut symbols: Vec<BranchSymbol> = Vec::new();
        for file_id in expanded_ids {
            let Some(&file_idx) = self.file_index.get(&file_id) else {
                continue;
            };
            let state = live
                .as_deref_mut()
                .and_then(|access| access.hydration_state(file_id));
            match state {
                None => {
                    if let Some(access) = live.as_deref_mut() {
                        let request = self.make_request(catalog, access, file_idx, hits);
                        access.ensure_hydrated(request);
                    }
                }
                Some(HydrationState::Ready(file)) => {
                    for symbol in file.symbols.iter().take(MAX_SYMBOLS_PER_FILE) {
                        if symbols.len() >= MAX_LAYOUT_SYMBOLS {
                            break;
                        }
                        symbols.push(BranchSymbol::new(
                            file.file_id,
                            symbol.name.clone(),
                            u32::try_from(symbol.start_line).unwrap_or(u32::MAX),
                        ));
                    }
                }
                Some(_) => {}
            }
        }

        let epoch = live
            .as_deref()
            .map(|access| access.freshness_epoch())
            .unwrap_or(0);
        let key = self.compute_layout_key(catalog, hits, &symbols, epoch);
        if self.layout_key == Some(key) {
            return;
        }
        self.layout_key = Some(key);
        self.overlay.apply_hits(catalog, hits);
        let layout = BranchTreeLayout::build(catalog, &self.overlay, &symbols, &self.options);
        let node_keys = build_node_keys(&layout, catalog, &symbols);
        let symbol_nodes = node_keys
            .iter()
            .filter(|key| matches!(key, NodeKey::Symbol(..)))
            .count();

        if let Some(selected) = &self.selected {
            if !catalog
                .files
                .iter()
                .any(|file| file.file_id == selected.file_id)
            {
                self.clear_selection();
            }
        }

        let previous_symbols = self.last_symbol_nodes;
        if symbol_nodes > previous_symbols {
            self.expansion_started = Some(Instant::now());
        }
        self.last_symbol_nodes = symbol_nodes;

        let first_layout = self.layout.is_none();
        let bounds = layout.bounds;
        self.layout = Some(layout);
        self.node_keys = node_keys;
        if first_layout || !self.auto_fitted {
            self.camera.fit(bounds);
            self.auto_fitted = true;
        } else if symbol_nodes > previous_symbols {
            // A lazy expansion can widen the tree past the previous viewport;
            // keep the newly revealed symbols reachable (animated fade starts
            // above).
            self.camera.fit(bounds);
        }
    }

    fn compute_layout_key(
        &self,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        symbols: &[BranchSymbol],
        freshness_epoch: u64,
    ) -> u64 {
        let mut hasher = DefaultHasher::new();
        freshness_epoch.hash(&mut hasher);
        self.catalog_ptr.hash(&mut hasher);
        catalog.files.len().hash(&mut hasher);
        catalog.repos.len().hash(&mut hasher);
        catalog.data_version.hash(&mut hasher);
        self.options.matched_only.hash(&mut hasher);
        self.options.max_visible_children.hash(&mut hasher);
        for dir in &self.options.expanded_dirs {
            dir.hash(&mut hasher);
        }
        hits.len().hash(&mut hasher);
        for hit in hits {
            hit.file_id.hash(&mut hasher);
            hit.line.hash(&mut hasher);
            hit.column.hash(&mut hasher);
            hit.byte_offset.hash(&mut hasher);
            hit.match_byte_len.hash(&mut hasher);
        }
        symbols.len().hash(&mut hasher);
        for symbol in symbols {
            symbol.file_id.hash(&mut hasher);
            symbol.label.hash(&mut hasher);
            symbol.line.hash(&mut hasher);
        }
        hasher.finish()
    }

    fn make_request(
        &self,
        catalog: &CatalogSnapshot,
        live: &dyn LiveFileAccess,
        file_idx: u32,
        hits: &[SearchHit],
    ) -> LiveFileRequest {
        let meta = catalog.file(file_idx);
        let repo = repo_record(catalog, meta.repo_idx);
        let rel_path = catalog.file_path_at(file_idx).to_owned();
        let match_lines: Vec<usize> = hits
            .iter()
            .filter(|hit| hit.file_id == meta.file_id)
            .map(|hit| hit.line)
            .take(64)
            .collect();
        let (db_dev, db_ino) = live.db_identity();
        LiveFileRequest::new(repo, rel_path, meta.file_id, meta.mtime_ns)
            .with_db_identity(db_dev, db_ino)
            .with_generations(live.freshness_epoch(), live.config_generation())
            .with_match_lines(match_lines)
    }

    fn ensure_requested(
        &self,
        file_idx: u32,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut dyn LiveFileAccess,
    ) -> i64 {
        let file_id = catalog.file(file_idx).file_id;
        if live.hydration_state(file_id).is_none() {
            let request = self.make_request(catalog, live, file_idx, hits);
            live.ensure_hydrated(request);
        }
        file_id
    }

    // ---- culling / hit-testing --------------------------------------------

    fn culled(&self) -> CulledBranchTree {
        self.layout
            .as_ref()
            .map(|layout| layout.cull(&self.camera.frustum()))
            .unwrap_or_default()
    }

    fn node_key(&self, index: u32) -> Option<NodeKey> {
        self.node_keys.get(index as usize).copied()
    }

    fn is_hidden(&self, index: u32) -> bool {
        let Some(layout) = &self.layout else {
            return true;
        };
        let Some(key) = self.node_key(index) else {
            return true;
        };
        if let NodeKey::Symbol(file_id, _) = key {
            if !self.expanded_files.contains(&file_id) {
                return true;
            }
        }
        let mut parent = layout.node(index).parent;
        while let Some(current) = parent {
            if let Some(key) = self.node_key(current) {
                if self.collapsed.contains(&key) {
                    return true;
                }
            }
            parent = layout.node(current).parent;
        }
        false
    }

    fn hit_test(&self, world: WorldVec2, culled: &CulledBranchTree) -> Option<u32> {
        let layout = self.layout.as_ref()?;
        for &index in culled.nodes.iter().rev() {
            if self.is_hidden(index) {
                continue;
            }
            if layout.node(index).rect.contains_half_open(world) {
                return Some(index);
            }
        }
        for &index in culled.nodes.iter().rev() {
            if self.is_hidden(index) {
                continue;
            }
            if layout.node(index).rect.contains(world) {
                return Some(index);
            }
        }
        None
    }

    // ---- interaction -------------------------------------------------------

    fn activation_for(&self, index: u32) -> Activation {
        let Some(layout) = &self.layout else {
            return Activation::None;
        };
        let node = layout.node(index);
        match (node.kind, self.node_key(index)) {
            (BranchNodeKind::Workspace, _) => Activation::None,
            (BranchNodeKind::Repo { repo_idx }, _) => Activation::Branch(NodeKey::Repo(repo_idx)),
            (BranchNodeKind::Dir { start_dir, .. }, _) => {
                Activation::Branch(NodeKey::Dir(start_dir))
            }
            (BranchNodeKind::More { dir_idx }, _) => Activation::More(dir_idx),
            (BranchNodeKind::File { file_idx }, Some(NodeKey::File(file_id))) => {
                Activation::File { file_idx, file_id }
            }
            (BranchNodeKind::Symbol { file_idx, .. }, Some(NodeKey::Symbol(file_id, line))) => {
                Activation::Symbol {
                    file_idx,
                    file_id,
                    line: line as usize,
                    label: node.label.clone(),
                }
            }
            _ => Activation::None,
        }
    }

    fn activate(
        &mut self,
        activation: Activation,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
        actions: &mut Vec<ViewAction>,
    ) {
        match activation {
            Activation::None => {}
            Activation::Branch(key) => {
                if !self.collapsed.remove(&key) {
                    self.collapsed.insert(key);
                }
            }
            Activation::More(dir_idx) => {
                self.options.expand_dir(dir_idx);
                self.layout_key = None;
            }
            Activation::File { file_idx, file_id } => {
                if let Some(access) = live.as_deref_mut() {
                    self.ensure_requested(file_idx, catalog, hits, access);
                }
                let hit = hits.iter().find(|hit| hit.file_id == file_id);
                let rel_path = catalog.file_path_at(file_idx).to_owned();
                let leaf = SelectedLeaf {
                    node_key: NodeKey::File(file_id),
                    file_id,
                    rel_path,
                    line: hit.map_or(1, |hit| hit.line),
                    column: hit.map_or(1, |hit| hit.column),
                    byte_offset: hit.map_or(0, |hit| hit.byte_offset),
                    match_byte_len: hit.map_or(0, |hit| hit.match_byte_len),
                    symbol_name: None,
                };
                self.select_leaf(leaf, catalog, hits, live);
                actions.push(ViewAction::SelectFile { file_id });

                if !self.expanded_files.remove(&file_id) {
                    self.expanded_files.insert(file_id);
                    self.expansion_started = Some(Instant::now());
                }
                self.layout_key = None;
            }
            Activation::Symbol {
                file_idx,
                file_id,
                line,
                label,
            } => {
                if let Some(access) = live.as_deref_mut() {
                    self.ensure_requested(file_idx, catalog, hits, access);
                }
                let rel_path = catalog.file_path_at(file_idx).to_owned();
                let leaf = SelectedLeaf {
                    node_key: NodeKey::Symbol(file_id, u32::try_from(line).unwrap_or(u32::MAX)),
                    file_id,
                    rel_path,
                    line,
                    column: 1,
                    byte_offset: 0,
                    match_byte_len: 0,
                    symbol_name: Some(label),
                };
                self.select_leaf(leaf, catalog, hits, live);
                actions.push(ViewAction::SelectFile { file_id });
            }
        }
    }

    fn select_leaf(
        &mut self,
        leaf: SelectedLeaf,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) {
        self.selected = Some(leaf.clone());
        self.ref_requested.clear();
        self.ref_fingerprint = 0;
        self.ref_awaiting_event = false;
        if let Some(name) = &leaf.symbol_name {
            let selection = ReferenceSelection::new(
                name.clone(),
                leaf.file_id,
                leaf.rel_path.clone(),
                leaf.line,
            );
            let intent = self.ref_arcs.select(selection);
            let candidates = self.reference_candidates(hits);
            self.submit_ref_intent(intent.clone(), candidates, catalog, hits, live);
            self.ref_intent = Some(intent);
        } else {
            let _: RefArcDeselect = self.ref_arcs.deselect();
            self.ref_intent = None;
        }
    }

    fn clear_selection(&mut self) {
        self.selected = None;
        self.hovered = None;
        let _: RefArcDeselect = self.ref_arcs.deselect();
        self.ref_intent = None;
        self.ref_requested.clear();
        self.ref_awaiting_event = false;
        self.ref_fingerprint = 0;
        self.preview_estimate = Rect::NOTHING;
    }

    #[allow(clippy::too_many_arguments)]
    fn update_hover(
        &mut self,
        pointer: Option<Pos2>,
        over_overlay: bool,
        dragging: bool,
        culled: &CulledBranchTree,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) {
        let now = Instant::now();
        let hovered_index = if over_overlay || dragging {
            None
        } else {
            pointer.and_then(|point| {
                self.hit_test(
                    self.camera
                        .screen_to_world(WorldVec2::new(f64::from(point.x), f64::from(point.y))),
                    culled,
                )
            })
        };
        let hovered_key = hovered_index.and_then(|index| self.node_key(index));
        let changed = self.hovered != hovered_key;
        self.hovered = hovered_key;

        if changed {
            self.ref_requested.clear();
            match hovered_key {
                Some(NodeKey::Symbol(file_id, line)) => {
                    if let Some(index) = hovered_index {
                        let label = self
                            .layout
                            .as_ref()
                            .and_then(|layout| {
                                layout
                                    .nodes
                                    .get(index as usize)
                                    .map(|node| node.label.clone())
                            })
                            .unwrap_or_default();
                        if let Some(file_idx) = self.file_index.get(&file_id).copied() {
                            let rel_path = catalog.file_path_at(file_idx).to_owned();
                            let selection =
                                ReferenceSelection::new(label, file_id, rel_path, line as usize);
                            self.ref_arcs.hover(selection, now);
                        }
                    }
                }
                _ => {
                    self.ref_arcs.clear_hover();
                }
            }
        }

        if let Some(intent) = self.ref_arcs.poll_hover(now) {
            let candidates = self.reference_candidates(hits);
            self.submit_ref_intent(intent.clone(), candidates, catalog, hits, live);
            self.ref_intent = Some(intent);
        }

        // Once a selection exists, keep re-submitting only when newly hydrated
        // candidate files change the ready set (bounded by ≤32 candidates).
        if self.ref_intent.is_some()
            && (self.ref_arcs.selected().is_some() || self.ref_arcs.hovered().is_some())
        {
            let intent = self.ref_intent.clone().expect("checked above");
            let candidates = self.reference_candidates(hits);
            self.submit_ref_intent(intent, candidates, catalog, hits, live);
        }
    }

    fn reference_candidates(&self, hits: &[SearchHit]) -> Vec<i64> {
        let mut candidates = Vec::new();
        if let Some(selected) = &self.selected {
            candidates.push(selected.file_id);
        }
        let culled = self.culled();
        for &index in &culled.nodes {
            if self.is_hidden(index) {
                continue;
            }
            if let Some(NodeKey::File(file_id)) = self.node_key(index) {
                if !candidates.contains(&file_id) {
                    candidates.push(file_id);
                }
            }
            if candidates.len() >= MAX_REFERENCE_FILES {
                break;
            }
        }
        // Files with hits are the most useful reference endpoints; put them
        // first after the declaring file, then keep the bounded remainder.
        let mut hit_files: Vec<i64> = hits
            .iter()
            .map(|hit| hit.file_id)
            .filter(|file_id| candidates.contains(file_id))
            .collect();
        hit_files.dedup();
        candidates.sort_by_key(|file_id| {
            (
                Some(*file_id) != self.selected.as_ref().map(|leaf| leaf.file_id),
                !hit_files.contains(file_id),
            )
        });
        candidates.truncate(MAX_REFERENCE_FILES);
        candidates
    }

    fn submit_ref_intent(
        &mut self,
        intent: RefArcIntent,
        candidates: Vec<i64>,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) {
        // Scope strictly to the currently matched/loaded file set (D-12).
        if let Some(access) = live.as_deref_mut() {
            for file_id in &candidates {
                if !self.ref_requested.insert(*file_id) {
                    continue;
                }
                if let Some(&file_idx) = self.file_index.get(file_id) {
                    self.ensure_requested(file_idx, catalog, hits, access);
                }
            }
        }
        let files = live
            .as_deref_mut()
            .map(|access| access.ready_files(MAX_REFERENCE_FILES, &candidates))
            .unwrap_or_default();
        let mut hasher = DefaultHasher::new();
        for file in &files {
            file.file_id.hash(&mut hasher);
            file.content.len().hash(&mut hasher);
            file.symbols.len().hash(&mut hasher);
        }
        let fingerprint = hasher.finish();
        if fingerprint == self.ref_fingerprint {
            return;
        }
        if self.ref_worker.is_none() {
            self.ref_worker = RefArcWorker::spawn().ok();
        }
        let Some(worker) = &self.ref_worker else {
            return;
        };
        let job = intent.job(files);
        match worker.client().submit(job) {
            Ok(()) => {
                self.ref_fingerprint = fingerprint;
                self.ref_awaiting_event = true;
                self.ref_poll_until = Some(Instant::now() + REF_ARC_POLL_WINDOW);
            }
            Err(_) => {
                self.ref_awaiting_event = false;
            }
        }
    }

    fn pump_ref_events(&mut self) {
        let Some(worker) = &self.ref_worker else {
            return;
        };
        while let Ok(event) = worker.events().try_recv() {
            let current = event.request_id == self.ref_arcs.generation();
            let installed = self.ref_arcs.install_event(&event);
            if current {
                self.ref_awaiting_event = false;
            }
            let _ = installed;
        }
    }

    fn ensure_preview_hydration(
        &self,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) {
        let Some(selected) = &self.selected else {
            return;
        };
        let Some(access) = live.as_deref_mut() else {
            return;
        };
        if access.hydration_state(selected.file_id).is_some() {
            return;
        }
        if let Some(&file_idx) = self.file_index.get(&selected.file_id) {
            let request = self.make_request(catalog, access, file_idx, hits);
            access.ensure_hydrated(request);
        }
    }

    fn preview_model(
        &self,
        live: &mut Option<&mut dyn LiveFileAccess>,
    ) -> Option<(PreviewTarget, PreviewBody, Rect)> {
        let selected = self.selected.as_ref()?;
        let target = selected.preview_target();
        let body = match live.as_deref_mut() {
            None => PreviewBody::Unavailable {
                message: "live preview worker is unavailable".to_owned(),
            },
            Some(access) => {
                let state = access.hydration_state(selected.file_id);
                quick_preview::build_preview_body(state.as_ref(), &target)
            }
        };
        let anchor = self
            .node_screen_rect(selected.node_key)
            .unwrap_or_else(|| Rect::from_center_size(self.canvas_rect.center(), Vec2::splat(1.0)));
        Some((target, body, anchor))
    }

    fn node_screen_rect(&self, key: NodeKey) -> Option<Rect> {
        let layout = self.layout.as_ref()?;
        let index = self
            .node_keys
            .iter()
            .position(|candidate| *candidate == key)?;
        Some(world_to_screen_rect(
            &self.camera,
            layout.node(index as u32).rect,
        ))
    }

    // ---- painting ----------------------------------------------------------

    fn animation_progress(&self) -> Option<f32> {
        let started = self.expansion_started?;
        let elapsed = started.elapsed();
        Some((elapsed.as_secs_f32() / EXPANSION_ANIMATION.as_secs_f32()).clamp(0.0, 1.0))
    }

    fn paint_canvas(
        &self,
        ui: &mut Ui,
        canvas_rect: Rect,
        palette: &Palette,
        culled: &CulledBranchTree,
    ) -> PaintStats {
        let painter = ui.painter_at(canvas_rect);
        painter.rect_filled(canvas_rect, 0.0, palette.canvas);
        self.paint_dot_grid(&painter, canvas_rect, palette);

        let Some(layout) = &self.layout else {
            return PaintStats::default();
        };
        let mut stats = PaintStats {
            culled_nodes: culled.nodes.len(),
            culled_edges: culled.edges.len(),
            ..PaintStats::default()
        };
        let labels_visible = self.camera.labels_visible();
        let animation = self.animation_progress();

        // Edges first so nodes sit on top.
        for &edge_index in &culled.edges {
            let edge = layout.edge(edge_index);
            if self.is_hidden(edge.parent) || self.is_hidden(edge.child) {
                continue;
            }
            let child_hit = layout.node(edge.child).hit_count > 0;
            let selected_path = self.selected_descends_from(layout, edge.child);
            let color = if selected_path {
                palette.cyan
            } else if child_hit {
                palette.amber
            } else {
                palette.faint
            };
            let points = bezier_points(&self.camera, edge);
            if !points.iter().all(|point| point.is_finite()) {
                continue;
            }
            paint_bezier(&painter, points, color, child_hit || selected_path);
            stats.edges_painted = stats.edges_painted.saturating_add(1);
        }

        for &index in &culled.nodes {
            if self.is_hidden(index) {
                continue;
            }
            let node = layout.node(index);
            let Some(key) = self.node_key(index) else {
                continue;
            };
            let selected = self
                .selected
                .as_ref()
                .is_some_and(|leaf| leaf.node_key == key);
            let hovered = self.hovered == Some(key);
            let hit = node.hit_count > 0;
            let collapsed = self.collapsed.contains(&key);
            let shown_rect = world_to_screen_rect(&self.camera, node.rect);
            if !shown_rect.is_finite() || shown_rect.width() < 0.5 || shown_rect.height() < 0.5 {
                continue;
            }

            let fade = if matches!(key, NodeKey::Symbol(..)) {
                animation.unwrap_or(1.0)
            } else {
                1.0
            };
            let fill = if selected {
                palette.cyan.gamma_multiply(0.18 * fade)
            } else if hit {
                palette.amber.gamma_multiply(0.10 * fade)
            } else {
                palette.elevated.gamma_multiply(fade)
            };
            let border = if selected {
                palette.cyan
            } else if hovered {
                palette.cyan.gamma_multiply(0.85 * fade)
            } else if hit {
                palette.amber.gamma_multiply(0.85 * fade)
            } else if node.is_more() || node.pill > 0 || collapsed {
                palette.faint.gamma_multiply(fade)
            } else {
                palette.hairline
            };

            if hit && !selected {
                painter.rect_stroke(
                    shown_rect.expand(2.0),
                    NODE_CORNER_RADIUS + 2.0,
                    Stroke::new(4.0, palette.amber.gamma_multiply(0.08 * fade)),
                    StrokeKind::Outside,
                );
            }
            painter.rect_filled(shown_rect, NODE_CORNER_RADIUS, fill);
            painter.rect_stroke(
                shown_rect,
                NODE_CORNER_RADIUS,
                Stroke::new(if selected { 2.0 } else { 1.0 }, border),
                StrokeKind::Inside,
            );
            stats.nodes_painted = stats.nodes_painted.saturating_add(1);

            if !labels_visible {
                continue;
            }
            let max_chars = ((shown_rect.width() / 6.8).floor() as usize).max(4);
            let label = truncate_label(&node.label, max_chars);
            let text_color = if selected {
                palette.cyan
            } else if node.is_more() {
                palette.faint
            } else if hit {
                palette.text
            } else {
                palette.muted
            };
            painter.text(
                Pos2::new(shown_rect.min.x + 7.0, shown_rect.center().y),
                Align2::LEFT_CENTER,
                label,
                FontId::monospace(11.0),
                text_color.gamma_multiply(fade),
            );
            stats.labels_painted = stats.labels_painted.saturating_add(1);

            if node.pill > 0 {
                let pill_text = format!("+{}", node.pill);
                painter.text(
                    Pos2::new(shown_rect.max.x - 6.0, shown_rect.center().y),
                    Align2::RIGHT_CENTER,
                    pill_text,
                    FontId::monospace(10.0),
                    palette.faint,
                );
            } else if hit && !node.is_more() {
                painter.text(
                    Pos2::new(shown_rect.max.x - 6.0, shown_rect.center().y),
                    Align2::RIGHT_CENTER,
                    node.hit_count.to_string(),
                    FontId::monospace(9.5),
                    palette.amber,
                );
            }
        }

        self.paint_reference_arcs(&painter, layout, palette, &mut stats);
        stats
    }

    fn paint_dot_grid(&self, painter: &egui::Painter, canvas_rect: Rect, palette: &Palette) {
        let zoom = self.camera.zoom();
        if !zoom.is_finite() || zoom <= 0.0 {
            return;
        }
        let mut world_step = DOT_GRID_WORLD_STEP;
        while world_step * zoom < f64::from(DOT_GRID_MIN_SCREEN_STEP) {
            world_step *= 2.0;
            if world_step > 1.0e12 {
                return;
            }
        }
        let world = self.camera.world_bounds();
        let start_x = (world.min.x / world_step).floor() * world_step;
        let start_y = (world.min.y / world_step).floor() * world_step;
        let color = palette
            .faint
            .gamma_multiply(if palette.dark_mode { 0.20 } else { 0.28 });
        let radius = (0.75 + (zoom.clamp(0.35, 1.6) - 0.35) * 0.25) as f32;

        // One mesh for the whole infinite grid: thousands of subtle dots cost a
        // single painter primitive instead of thousands of circle shapes
        // (relevant to PS-08's primitive budget).
        let mut mesh = egui::Mesh::default();
        let mut painted = 0usize;
        let mut x = start_x;
        while x <= world.max.x && painted < DOT_GRID_MAX_DOTS {
            let mut y = start_y;
            while y <= world.max.y && painted < DOT_GRID_MAX_DOTS {
                let point = self.camera.world_to_screen(WorldVec2::new(x, y));
                let position = Pos2::new(point.x as f32, point.y as f32);
                if canvas_rect.contains(position) {
                    mesh.add_colored_rect(
                        Rect::from_center_size(position, Vec2::splat(radius * 1.5)),
                        color,
                    );
                    painted = painted.saturating_add(1);
                }
                y += world_step;
            }
            x += world_step;
        }
        if !mesh.is_empty() {
            painter.add(egui::Shape::mesh(mesh));
        }
    }

    /// Source node for reference arcs: the explicit selection takes
    /// precedence, otherwise the currently displayed debounced hover target.
    fn arc_source_key(&self) -> Option<NodeKey> {
        if let Some(selected) = &self.selected {
            if selected.symbol_name.is_some() {
                return Some(selected.node_key);
            }
        }
        if let Some(hovered) = self.ref_arcs.hovered() {
            return Some(NodeKey::Symbol(
                hovered.file_id,
                u32::try_from(hovered.line).unwrap_or(u32::MAX),
            ));
        }
        self.selected.as_ref().map(|selected| selected.node_key)
    }

    fn paint_reference_arcs(
        &self,
        painter: &egui::Painter,
        layout: &BranchTreeLayout,
        palette: &Palette,
        stats: &mut PaintStats,
    ) {
        if self.ref_arcs.is_empty() {
            return;
        }
        let Some(source_key) = self.arc_source_key() else {
            return;
        };
        let Some(start_index) = self.node_keys.iter().position(|key| *key == source_key) else {
            return;
        };
        let start_rect = world_to_screen_rect(&self.camera, layout.node(start_index as u32).rect);
        let start = Pos2::new(start_rect.max.x, start_rect.center().y);

        for arc in self.ref_arcs.arcs() {
            let Some(target_index) = self
                .node_keys
                .iter()
                .position(|key| matches!(key, NodeKey::File(file_id) if *file_id == arc.file_id))
            else {
                continue;
            };
            if self.is_hidden(target_index as u32) {
                continue;
            }
            let end_rect =
                world_to_screen_rect(&self.camera, layout.node(target_index as u32).rect);
            let end = Pos2::new(end_rect.min.x, end_rect.center().y);
            let dx =
                ((end.x - start.x).abs() * 0.45 + 36.0) * if end.x >= start.x { 1.0 } else { -1.0 };
            let points = [
                start,
                Pos2::new(start.x + dx, start.y),
                Pos2::new(end.x - dx, end.y),
                end,
            ];

            // Soft glow pass.
            painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
                points,
                false,
                Color32::TRANSPARENT,
                Stroke::new(6.0, palette.cyan.gamma_multiply(0.12)),
            ));
            // Smooth dashed bright pass (sample the curve, draw every other
            // segment so the arc reads as dashed without hard corners).
            let mut previous = points[0];
            for step in 1..=24 {
                let t = f64::from(step) / 24.0;
                let point = cubic_bezier(points, t);
                if step % 2 == 0 {
                    painter.line_segment([previous, point], Stroke::new(1.35, palette.cyan));
                }
                previous = point;
            }
            painter.circle_filled(end, 2.4, palette.cyan);
            painter.circle_filled(end, 5.0, palette.cyan.gamma_multiply(0.16));
            stats.reference_arcs_painted = stats.reference_arcs_painted.saturating_add(1);
        }
    }

    fn selected_descends_from(&self, layout: &BranchTreeLayout, ancestor: u32) -> bool {
        let Some(selected) = &self.selected else {
            return false;
        };
        let Some(index) = self
            .node_keys
            .iter()
            .position(|key| *key == selected.node_key)
        else {
            return false;
        };
        let mut current = Some(index as u32);
        while let Some(node) = current {
            if node == ancestor {
                return true;
            }
            current = layout.node(node).parent;
        }
        false
    }

    // ---- overlays ----------------------------------------------------------

    fn show_controls(
        &mut self,
        ctx: &egui::Context,
        canvas_rect: Rect,
        palette: &Palette,
    ) -> Option<CameraCommand> {
        let mut command = None;
        let mut matched_only = self.options.matched_only;
        let position = Pos2::new(
            canvas_rect.min.x + CANVAS_OVERLAY_MARGIN,
            canvas_rect.min.y + CANVAS_OVERLAY_MARGIN,
        );
        let area = egui::Area::new(egui::Id::unique("reposearch_tree_controls"))
            .order(egui::Order::Middle)
            .fixed_pos(position)
            .constrain(false)
            .interactable(true);
        let inner = area.show(ctx, |ui| {
            egui::Frame::new()
                .fill(palette.elevated)
                .stroke(Stroke::new(1.0, palette.hairline))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(7, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .button(egui::RichText::new("Fit").size(11.0))
                            .on_hover_text("Fit the whole tree")
                            .clicked()
                        {
                            command = Some(CameraCommand::Fit);
                        }
                        if ui
                            .button(egui::RichText::new("100%").size(11.0))
                            .on_hover_text("One world unit per point")
                            .clicked()
                        {
                            command = Some(CameraCommand::HundredPercent);
                        }
                        if ui
                            .button(egui::RichText::new("Reset").size(11.0))
                            .on_hover_text("Return to the world origin")
                            .clicked()
                        {
                            command = Some(CameraCommand::Reset);
                        }
                        ui.separator();
                        ui.checkbox(
                            &mut matched_only,
                            egui::RichText::new("Matched branches only").size(11.0),
                        )
                        .on_hover_text(
                            "Show only branches containing at least one hit (ON by default)",
                        );
                    });
                });
        });
        self.controls_estimate = inner.response.rect;
        if matched_only != self.options.matched_only {
            self.options.matched_only = matched_only;
            self.layout_key = None;
        }
        command
    }

    fn apply_camera_command(&mut self, command: CameraCommand) {
        match command {
            CameraCommand::Fit => {
                if let Some(layout) = &self.layout {
                    self.camera.fit(layout.bounds);
                }
            }
            CameraCommand::HundredPercent => self.camera.zoom_100_percent(),
            CameraCommand::Reset => {
                self.camera.reset();
                self.auto_fitted = true;
            }
        }
    }

    fn apply_pending_tour_cues(
        &mut self,
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        query: &str,
        live: &mut Option<&mut dyn LiveFileAccess>,
        actions: &mut Vec<ViewAction>,
    ) {
        if self.pending_tour_cues.is_empty() {
            return;
        }
        let cues = std::mem::take(&mut self.pending_tour_cues);
        for cue in cues {
            match cue {
                TourCue::TreeFit => self.apply_camera_command(CameraCommand::Fit),
                TourCue::TreePanZoom { dx, dy, zoom } => {
                    self.camera
                        .pan_by_screen(WorldVec2::new(f64::from(dx), f64::from(dy)));
                    let center = self.camera.viewport().center();
                    self.camera.zoom_at_screen(center, f64::from(zoom));
                }
                TourCue::TreeMatchedOnly(flag) => {
                    if self.options.matched_only != flag {
                        self.options.matched_only = flag;
                        self.layout_key = None;
                        self.auto_fitted = false;
                        self.sync_layout(catalog, hits, live);
                    }
                }
                TourCue::TreeExpandFirstHitFile => {
                    if let Some((file_idx, file_id)) = hits.iter().find_map(|hit| {
                        self.file_index
                            .get(&hit.file_id)
                            .copied()
                            .map(|idx| (idx, hit.file_id))
                    }) {
                        self.expanded_files.remove(&file_id);
                        self.activate(
                            Activation::File { file_idx, file_id },
                            catalog,
                            hits,
                            live,
                            actions,
                        );
                        self.sync_layout(catalog, hits, live);
                        self.apply_camera_command(CameraCommand::Fit);
                    }
                }
                TourCue::TreeSelectSymbol => {
                    let query_lower = query.trim().to_ascii_lowercase();
                    let symbol_activation = self.layout.as_ref().and_then(|layout| {
                        let mut fallback = None;
                        for (index, node) in layout.nodes.iter().enumerate() {
                            if let (
                                BranchNodeKind::Symbol { file_idx, .. },
                                Some(NodeKey::Symbol(file_id, line)),
                            ) = (&node.kind, self.node_keys.get(index))
                            {
                                let candidate = Activation::Symbol {
                                    file_idx: *file_idx,
                                    file_id: *file_id,
                                    line: *line as usize,
                                    label: node.label.clone(),
                                };
                                if !query_lower.is_empty()
                                    && node.label.to_ascii_lowercase().contains(&query_lower)
                                {
                                    return Some(candidate);
                                }
                                if fallback.is_none() {
                                    fallback = Some(candidate);
                                }
                            }
                        }
                        fallback
                    });
                    if let Some(activation) = symbol_activation {
                        self.activate(activation, catalog, hits, live, actions);
                    }
                }
                TourCue::TreeClearSelection => self.clear_selection(),
                TourCue::SelectMatchIndex(_) => {}
            }
        }
    }

    fn show_reference_legend(&self, ctx: &egui::Context, canvas_rect: Rect, palette: &Palette) {
        let text = format!("{} · {} arcs", REFERENCE_UI_LABEL, self.ref_arcs.len());
        let width = (text.chars().count() as f32 * 6.2 + 18.0).min(canvas_rect.width() - 24.0);
        let rect = Rect::from_min_size(
            Pos2::new(
                canvas_rect.max.x - CANVAS_OVERLAY_MARGIN - width,
                canvas_rect.min.y + CANVAS_OVERLAY_MARGIN,
            ),
            Vec2::new(width, 24.0),
        );
        egui::Area::new(egui::Id::unique("reposearch_reference_legend"))
            .order(egui::Order::Middle)
            .fixed_pos(rect.min)
            .constrain(false)
            .interactable(false)
            .show(ctx, |ui| {
                ui.set_min_size(rect.size());
                let rect = Rect::from_min_size(ui.min_rect().min, rect.size());
                let painter = ui.painter().with_clip_rect(rect);
                painter.rect_filled(rect, 7.0, palette.elevated.gamma_multiply(0.92));
                painter.rect_stroke(
                    rect,
                    7.0,
                    Stroke::new(1.0, palette.cyan.gamma_multiply(0.45)),
                    StrokeKind::Inside,
                );
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    text,
                    FontId::monospace(9.5),
                    palette.cyan,
                );
            });
    }
}

enum Activation {
    None,
    Branch(NodeKey),
    File {
        file_idx: u32,
        file_id: i64,
    },
    Symbol {
        file_idx: u32,
        file_id: i64,
        line: usize,
        label: String,
    },
    More(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CameraCommand {
    Fit,
    HundredPercent,
    Reset,
}

fn repo_record(catalog: &CatalogSnapshot, repo_idx: u32) -> RepoRecord {
    let entry = catalog.repo(repo_idx);
    RepoRecord {
        id: entry.repo_id,
        name: entry.name.clone(),
        root_path: PathBuf::from(&entry.root_path),
        root_dev: entry.root_dev,
        root_ino: entry.root_ino,
        created_at: 0,
        last_indexed_at: None,
        last_index_status: "ok".to_owned(),
        file_count: 0,
        chunk_count: 0,
    }
}

fn build_node_keys(
    layout: &BranchTreeLayout,
    catalog: &CatalogSnapshot,
    symbols: &[BranchSymbol],
) -> Vec<NodeKey> {
    layout
        .nodes
        .iter()
        .map(|node| match node.kind {
            BranchNodeKind::Workspace => NodeKey::Workspace,
            BranchNodeKind::Repo { repo_idx } => NodeKey::Repo(repo_idx),
            BranchNodeKind::Dir { start_dir, .. } => NodeKey::Dir(start_dir),
            BranchNodeKind::File { file_idx } => NodeKey::File(catalog.file(file_idx).file_id),
            BranchNodeKind::Symbol {
                file_idx,
                symbol_index,
            } => {
                let symbol = symbols
                    .get(symbol_index as usize)
                    .map_or(0, |symbol| symbol.line);
                NodeKey::Symbol(catalog.file(file_idx).file_id, symbol)
            }
            BranchNodeKind::More { dir_idx } => NodeKey::More(dir_idx),
        })
        .collect()
}

fn world_rect_from_egui(rect: Rect) -> WorldRect {
    WorldRect::new(
        WorldVec2::new(f64::from(rect.min.x), f64::from(rect.min.y)),
        WorldVec2::new(f64::from(rect.max.x), f64::from(rect.max.y)),
    )
}

fn world_to_screen_rect(camera: &Camera, rect: WorldRect) -> Rect {
    let min = camera.world_to_screen(rect.min);
    let max = camera.world_to_screen(rect.max);
    Rect::from_min_max(
        Pos2::new(min.x as f32, min.y as f32),
        Pos2::new(max.x as f32, max.y as f32),
    )
}

fn bezier_points(camera: &Camera, edge: &BranchEdge) -> [Pos2; 4] {
    let map = |point: WorldVec2| {
        let screen = camera.world_to_screen(point);
        Pos2::new(screen.x as f32, screen.y as f32)
    };
    [
        map(edge.start),
        map(edge.control1),
        map(edge.control2),
        map(edge.end),
    ]
}

fn paint_bezier(painter: &egui::Painter, points: [Pos2; 4], color: Color32, glow: bool) {
    if glow {
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
            points,
            false,
            Color32::TRANSPARENT,
            Stroke::new(5.0, color.gamma_multiply(0.14)),
        ));
    }
    painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
        points,
        false,
        Color32::TRANSPARENT,
        Stroke::new(1.5, color),
    ));
}

fn cubic_bezier(points: [Pos2; 4], t: f64) -> Pos2 {
    let t = t.clamp(0.0, 1.0) as f32;
    let mt = 1.0 - t;
    let x = points[0].x * mt * mt * mt
        + points[1].x * 3.0 * mt * mt * t
        + points[2].x * 3.0 * mt * t * t
        + points[3].x * t * t * t;
    let y = points[0].y * mt * mt * mt
        + points[1].y * 3.0 * mt * mt * t
        + points[2].y * 3.0 * mt * t * t
        + points[3].y * t * t * t;
    Pos2::new(x, y)
}

fn truncate_label(label: &str, max_chars: usize) -> String {
    if label.chars().count() <= max_chars {
        return label.to_owned();
    }
    let mut truncated: String = label.chars().take(max_chars.saturating_sub(1)).collect();
    truncated.push('…');
    truncated
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        thread,
        time::{Duration, Instant},
    };

    use egui::{
        Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, RawInput, Rect,
        TouchPhase, Vec2,
    };
    use reposearch::{
        db::{FileMeta as DbFileMeta, WorkspaceCatalog},
        repo::RepoRecord,
        search::SearchHit,
    };
    use reposearch_gui_core::{
        lexer,
        live_file::{BlockReason, HydratedFile, HydrationState, LiveFileBlock, LiveFileCacheKey},
        minimap::MinimapSummary,
    };

    use super::*;
    use crate::theme::{self, ThemeMode};

    const SCREEN: Vec2 = Vec2::new(1280.0, 800.0);

    #[derive(Default)]
    struct FakeLive {
        states: HashMap<i64, HydrationState>,
        requests: Vec<LiveFileRequest>,
    }

    impl FakeLive {
        fn install(&mut self, file_id: i64, state: HydrationState) {
            self.states.insert(file_id, state);
        }

        fn request_count(&self, file_id: i64) -> usize {
            self.requests
                .iter()
                .filter(|request| request.file_id == file_id)
                .count()
        }
    }

    impl LiveFileAccess for FakeLive {
        fn freshness_epoch(&self) -> u64 {
            1
        }

        fn config_generation(&self) -> u64 {
            0
        }

        fn db_identity(&self) -> (u64, u64) {
            (1, 2)
        }

        fn hydration_state(&mut self, file_id: i64) -> Option<HydrationState> {
            self.states.get(&file_id).cloned()
        }

        fn ensure_hydrated(&mut self, request: LiveFileRequest) {
            if self.states.contains_key(&request.file_id) {
                return;
            }
            self.states.insert(request.file_id, HydrationState::Loading);
            self.requests.push(request);
        }
    }

    struct Harness {
        ctx: egui::Context,
        view: TreeCanvasView,
        catalog: CatalogSnapshot,
        hits: Vec<SearchHit>,
        live: FakeLive,
        time: f64,
        screen: Vec2,
        pixels_per_point: f32,
    }

    impl Harness {
        fn new(catalog: CatalogSnapshot, hits: Vec<SearchHit>, live: FakeLive) -> Self {
            let ctx = egui::Context::default();
            theme::apply(&ctx, ThemeMode::Obsidian);
            Self {
                ctx,
                view: TreeCanvasView::new(),
                catalog,
                hits,
                live,
                time: 0.0,
                screen: SCREEN,
                pixels_per_point: 1.0,
            }
        }

        fn run(&mut self, events: Vec<Event>) -> Vec<ViewAction> {
            self.time += 0.1;
            let Harness {
                ctx,
                view,
                catalog,
                hits,
                live,
                time,
                screen,
                pixels_per_point,
            } = self;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, *screen)),
                time: Some(*time),
                events,
                focused: true,
                viewports: std::iter::once((
                    egui::ViewportId::ROOT,
                    egui::ViewportInfo {
                        native_pixels_per_point: Some(*pixels_per_point),
                        ..Default::default()
                    },
                ))
                .collect(),
                ..Default::default()
            };
            let mut actions = Vec::new();
            let hydration = crate::ui::HydrationStore::new();
            let mut context = ViewContext {
                palette: &crate::theme::OBSIDIAN,
                catalog: Some(catalog),
                hits,
                query: "needle",
                selected_file: None,
                db_ready: true,
                config_generation: 0,
                freshness_epoch: 0,
                db_identity: None,
                search_generation: 0,
                pane_sizes: reposearch_gui_core::config::PaneSizes::default(),
                hydration: &hydration,
                live: Some(live as &mut dyn LiveFileAccess),
            };
            ctx.run_ui(input, |ui| view.show(ui, &mut context, &mut actions))
                .drop_without_applying_deltas();
            actions
        }

        fn warmup(&mut self, frames: usize) {
            for _ in 0..frames {
                self.run(Vec::new());
            }
        }

        fn file_node(&self, file_id: i64) -> u32 {
            let state = &self.view.state;
            let layout = state.layout.as_ref().expect("layout");
            layout
                .nodes
                .iter()
                .position(|node| match node.kind {
                    BranchNodeKind::File { file_idx } => {
                        self.catalog.file(file_idx).file_id == file_id
                    }
                    _ => false,
                })
                .expect("file node") as u32
        }

        fn symbol_node(&self, label: &str) -> u32 {
            let state = &self.view.state;
            let layout = state.layout.as_ref().expect("layout");
            layout
                .nodes
                .iter()
                .position(|node| {
                    matches!(node.kind, BranchNodeKind::Symbol { .. }) && node.label == label
                })
                .unwrap_or_else(|| panic!("missing symbol node {label}")) as u32
        }

        fn more_node(&self) -> u32 {
            let state = &self.view.state;
            let layout = state.layout.as_ref().expect("layout");
            layout
                .nodes
                .iter()
                .position(|node| node.is_more())
                .expect("+N more node") as u32
        }

        fn screen_center(&self, node_index: u32) -> Pos2 {
            let state = &self.view.state;
            let layout = state.layout.as_ref().expect("layout");
            let point = state
                .camera
                .world_to_screen(layout.node(node_index).rect.center());
            Pos2::new(point.x as f32, point.y as f32)
        }

        fn click(&mut self, position: Pos2) -> Vec<ViewAction> {
            self.run(vec![
                Event::PointerMoved(position),
                Event::PointerButton {
                    pos: position,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ]);
            self.run(vec![Event::PointerButton {
                pos: position,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }])
        }

        fn click_file(&mut self, file_id: i64) -> Vec<ViewAction> {
            let index = self.file_node(file_id);
            let position = self.screen_center(index);
            self.click(position)
        }

        fn state(&self) -> &TreeCanvasState {
            self.view.state()
        }

        fn state_mut(&mut self) -> &mut TreeCanvasState {
            self.view.state_mut()
        }
    }

    fn repo_record(id: i64, name: &str) -> RepoRecord {
        RepoRecord {
            id,
            name: name.to_owned(),
            root_path: PathBuf::from(format!("/repos/{name}")),
            root_dev: 101 + id,
            root_ino: 201 + id,
            created_at: 1,
            last_indexed_at: Some(2),
            last_index_status: "ok".to_owned(),
            file_count: 0,
            chunk_count: 0,
        }
    }

    fn db_file(file_id: i64, rel_path: &str) -> DbFileMeta {
        DbFileMeta {
            file_id,
            rel_path: rel_path.to_owned(),
            ext: rel_path
                .rsplit_once('.')
                .map_or("rs", |(_, ext)| ext)
                .to_owned(),
            size_bytes: 100 + file_id as u64,
            mtime_ns: file_id * 10,
        }
    }

    fn build_catalog(files: &[(i64, &str)]) -> CatalogSnapshot {
        let records = files
            .iter()
            .map(|(file_id, rel_path)| db_file(*file_id, rel_path))
            .collect();
        let mut files_by_repo = HashMap::new();
        files_by_repo.insert(1, records);
        CatalogSnapshot::build(&WorkspaceCatalog {
            repos: vec![repo_record(1, "alpha")],
            files_by_repo,
            data_version: 1,
        })
    }

    fn hit(
        file_id: i64,
        rel_path: &str,
        line: usize,
        column: usize,
        byte_offset: usize,
        match_byte_len: usize,
    ) -> SearchHit {
        SearchHit {
            repo_id: 1,
            repo_name: "alpha".to_owned(),
            file_id,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: rel_path.to_owned(),
            ext: "rs".to_owned(),
            line,
            end_line: line,
            column,
            byte_offset,
            local_byte_offset: 0,
            match_byte_len,
            score: 0.0,
        }
    }

    fn hydrated(file_id: i64, rel_path: &str, text: &str) -> HydrationState {
        let symbols = lexer::scan_symbols(rel_path, text);
        let highlights = lexer::highlight(rel_path, text);
        let minimap = MinimapSummary::build(text, &symbols, &[]);
        let content: Arc<str> = Arc::from(text);
        HydrationState::Ready(Arc::new(HydratedFile {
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
            indexed_mtime_ns: 1,
            stale: false,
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
        }))
    }

    fn simple_fixture() -> (CatalogSnapshot, Vec<SearchHit>, FakeLive) {
        let catalog = build_catalog(&[
            (10, "src/lib.rs"),
            (11, "src/util.rs"),
            (12, "src/main.rs"),
            (13, "docs/guide.md"),
        ]);
        let hits = vec![
            hit(10, "src/lib.rs", 1, 8, 7, 5),
            hit(11, "src/util.rs", 2, 4, 20, 6),
            hit(12, "src/main.rs", 1, 1, 0, 2),
        ];
        (catalog, hits, FakeLive::default())
    }

    fn flat_fixture(count: i64) -> (CatalogSnapshot, Vec<SearchHit>, FakeLive) {
        let files: Vec<(i64, String)> = (0..count)
            .map(|index| (100 + index, format!("flat/f{index:03}.rs")))
            .collect();
        let borrowed: Vec<(i64, &str)> = files
            .iter()
            .map(|(file_id, path)| (*file_id, path.as_str()))
            .collect();
        let catalog = build_catalog(&borrowed);
        (catalog, Vec::new(), FakeLive::default())
    }

    #[test]
    fn matched_branches_only_is_on_by_default() {
        assert!(TreeCanvasState::new().options.matched_only);
    }

    #[test]
    fn camera_pan_pinch_scroll_fit_100_and_reset() {
        let (catalog, hits, live) = simple_fixture();
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(3);

        // Drag to pan. Split across frames so egui sees a real press/move/release.
        let center_before = harness.state().camera.center();
        harness.run(vec![
            Event::PointerMoved(Pos2::new(640.0, 420.0)),
            Event::PointerButton {
                pos: Pos2::new(640.0, 420.0),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        harness.run(vec![Event::PointerMoved(Pos2::new(700.0, 460.0))]);
        harness.run(vec![Event::PointerButton {
            pos: Pos2::new(700.0, 460.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        let center_after = harness.state().camera.center();
        assert!(
            center_after.distance(center_before) > 1.0,
            "dragging must pan the camera"
        );
        assert!(harness.state().camera.is_finite());

        // Trackpad pinch keeps the world point under the cursor anchored.
        let anchor = Pos2::new(650.0, 380.0);
        harness.run(vec![Event::PointerMoved(anchor)]);
        let anchor_world_before = harness.state().camera.screen_to_world(camera_point(anchor));
        let zoom_before = harness.state().camera.zoom();
        harness.run(vec![Event::PointerMoved(anchor), Event::Zoom(1.5)]);
        let anchor_world_after = harness.state().camera.screen_to_world(camera_point(anchor));
        assert!(
            (harness.state().camera.zoom() - zoom_before).abs() > 1.0e-4,
            "pinch must change zoom"
        );
        assert!(
            anchor_world_before.distance(anchor_world_after) < 1.0e-3,
            "pinch zoom must stay cursor-anchored"
        );

        // Scroll-wheel zoom (smooth scroll may apply over multiple frames).
        let zoom_before_scroll = harness.state().camera.zoom();
        for _ in 0..6 {
            harness.run(vec![
                Event::PointerMoved(anchor),
                Event::MouseWheel {
                    unit: MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, 120.0),
                    phase: TouchPhase::Move,
                    source: MouseWheelSource::Unknown,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        assert!(
            (harness.state().camera.zoom() - zoom_before_scroll).abs() > 1.0e-4,
            "scroll wheel must zoom the canvas"
        );

        // Fit / 100% / Reset actions (same code path as the toolbar buttons).
        let bounds = harness.state().layout.as_ref().unwrap().bounds;
        harness.state_mut().apply_camera_command(CameraCommand::Fit);
        assert!(harness.state().camera.is_finite());
        for corner in [bounds.min, bounds.max, bounds.center()] {
            let screen = harness.state().camera.world_to_screen(corner);
            assert!(harness.state().camera.viewport().contains(screen));
        }

        harness
            .state_mut()
            .apply_camera_command(CameraCommand::HundredPercent);
        assert!((harness.state().camera.zoom() - 1.0).abs() < 1.0e-12);

        harness
            .state_mut()
            .apply_camera_command(CameraCommand::Reset);
        assert!((harness.state().camera.zoom() - 1.0).abs() < 1.0e-12);
        assert!(harness.state().camera.center().distance(WorldVec2::ZERO) < 1.0e-12);
    }

    fn camera_point(point: Pos2) -> WorldVec2 {
        WorldVec2::new(f64::from(point.x), f64::from(point.y))
    }

    #[test]
    fn radar_minimap_drag_pans_the_main_camera() {
        let (catalog, hits, live) = simple_fixture();
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(3);

        let canvas = Rect::from_min_size(Pos2::ZERO, SCREEN);
        let layout_bounds = harness.state().layout.as_ref().unwrap().bounds;
        let geometry =
            radar_minimap::RadarGeometry::new(radar_minimap::widget_rect(canvas), layout_bounds)
                .expect("radar geometry");
        let frame_center = geometry.viewport_rect(&harness.state().camera).center();
        let before = harness.state().camera.center();

        harness.run(vec![
            Event::PointerMoved(frame_center),
            Event::PointerButton {
                pos: frame_center,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        // First movement crosses egui's drag threshold; the second applies the
        // grabbed 1:1 frame translation.
        let mid = Pos2::new(frame_center.x + 12.0, frame_center.y + 4.0);
        harness.run(vec![Event::PointerMoved(mid)]);
        let end = Pos2::new(frame_center.x + 36.0, frame_center.y + 18.0);
        harness.run(vec![Event::PointerMoved(end)]);
        harness.run(vec![Event::PointerButton {
            pos: end,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);

        let after = harness.state().camera.center();
        assert!(
            after.distance(before) > 1.0,
            "dragging the radar viewport must pan the main camera"
        );
        assert!(harness.state().camera.is_finite());

        // Radar 100% / Fit / Reset buttons drive the same Camera actions.
        let buttons = geometry.button_rects();
        harness.run(vec![
            Event::PointerMoved(buttons[0].center()),
            Event::PointerButton {
                pos: buttons[0].center(),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        harness.run(vec![Event::PointerButton {
            pos: buttons[0].center(),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        assert!(
            (harness.state().camera.zoom() - 1.0).abs() < 1.0e-9,
            "radar 100% button must set zoom to 100%"
        );

        harness.run(vec![
            Event::PointerMoved(buttons[1].center()),
            Event::PointerButton {
                pos: buttons[1].center(),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        harness.run(vec![Event::PointerButton {
            pos: buttons[1].center(),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        let fit_zoom = harness.state().camera.zoom();
        assert!(fit_zoom > 0.0 && fit_zoom != 1.0);

        harness.run(vec![
            Event::PointerMoved(buttons[2].center()),
            Event::PointerButton {
                pos: buttons[2].center(),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
        ]);
        harness.run(vec![Event::PointerButton {
            pos: buttons[2].center(),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        assert!((harness.state().camera.zoom() - 1.0).abs() < 1.0e-9);
        assert!(harness.state().camera.center().distance(WorldVec2::ZERO) < 1.0e-9);
    }

    #[test]
    fn frustum_culling_and_lod_text_elision_happen_in_the_render_loop() {
        let (catalog, hits, live) = flat_fixture(70);
        let mut harness = Harness::new(catalog, hits, live);
        harness.state_mut().options.matched_only = false;
        harness.warmup(3);
        let total_nodes = harness.state().layout.as_ref().unwrap().node_count();
        assert!(total_nodes > 3);

        // Far outside the tree: no node and no label may be painted.
        harness
            .state_mut()
            .camera
            .set_center(WorldVec2::new(10_000_000.0, 10_000_000.0));
        harness.state_mut().camera.set_zoom(1.0);
        harness.run(Vec::new());
        let stats = harness.state().paint_stats;
        assert_eq!(
            stats.culled_nodes, 0,
            "frustum must cull everything off-screen"
        );
        assert_eq!(
            stats.nodes_painted, 0,
            "off-screen nodes must never be painted"
        );
        assert_eq!(
            stats.edges_painted, 0,
            "off-screen edges must never be painted"
        );
        assert_eq!(
            stats.labels_painted, 0,
            "off-screen labels must never be laid out"
        );

        // Whole tree visible at 100%: culling returns a subset, painting is bounded.
        let bounds = harness.state().layout.as_ref().unwrap().bounds;
        harness.state_mut().camera.set_center(bounds.center());
        harness.state_mut().camera.set_zoom(1.0);
        harness.run(Vec::new());
        let stats = harness.state().paint_stats;
        assert!(stats.nodes_painted > 0);
        assert!(stats.nodes_painted <= stats.culled_nodes);
        assert!(
            stats.culled_nodes < total_nodes,
            "a 100% viewport must not contain the entire fitted tree"
        );
        assert!(stats.labels_painted > 0, "labels are visible at 100%");

        // LOD: below zoom 0.35 labels are elided but nodes still paint.
        harness.state_mut().camera.set_center(bounds.center());
        harness.state_mut().camera.set_zoom(0.2);
        harness.run(Vec::new());
        let stats = harness.state().paint_stats;
        assert!(stats.nodes_painted > 0);
        assert_eq!(
            stats.labels_painted, 0,
            "zoom < 0.35 must skip label painting entirely"
        );
    }

    #[test]
    fn expansion_lazily_hydrates_symbols_and_blocked_files_never_leak() {
        let mut catalog = build_catalog(&[(10, "src/lib.rs"), (11, "src/secret.rs")]);
        let hits = vec![
            hit(10, "src/lib.rs", 1, 8, 7, 5),
            hit(11, "src/secret.rs", 1, 4, 3, 6),
        ];
        let _ = &mut catalog;
        let live = FakeLive::default();
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(2);
        assert!(
            harness.live.requests.is_empty(),
            "painting the tree must not hydrate file contents"
        );

        // Clicking a directory branch toggles collapse/expand.
        let dir_index = harness
            .state()
            .layout
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .position(|node| matches!(node.kind, BranchNodeKind::Dir { .. }) && node.label == "src")
            .expect("src directory node") as u32;
        let start_dir = match harness
            .state()
            .layout
            .as_ref()
            .unwrap()
            .node(dir_index)
            .kind
        {
            BranchNodeKind::Dir { start_dir, .. } => start_dir,
            other => panic!("expected directory node, got {other:?}"),
        };
        let dir_position = harness.screen_center(dir_index);
        harness.click(dir_position);
        assert!(harness.state().collapsed.contains(&NodeKey::Dir(start_dir)));
        harness.click(dir_position);
        assert!(!harness.state().collapsed.contains(&NodeKey::Dir(start_dir)));

        // Clicking a file requests hydration exactly once and expands it.
        let actions = harness.click_file(10);
        assert!(actions.iter().any(|action| matches!(
            action,
            ViewAction::SelectFile { file_id } if *file_id == 10
        )));
        assert!(harness.state().expanded_files.contains(&10));
        assert_eq!(harness.live.request_count(10), 1);
        assert_eq!(harness.state().selected.as_ref().unwrap().file_id, 10);
        let request = &harness.live.requests[0];
        assert_eq!(request.file_id, 10);
        assert_eq!(request.rel_path, "src/lib.rs");
        assert_eq!(request.freshness_epoch, 1);
        assert_eq!(request.config_generation, 0);
        assert_eq!((request.db_dev, request.db_ino), (1, 2));
        assert_eq!(request.match_lines, vec![1]);

        // Installing verified content on the next frame reveals symbol nodes.
        harness.live.install(
            10,
            hydrated(
                10,
                "src/lib.rs",
                "pub fn alpha() -> u8 { 1 }\npub fn beta() -> u8 { 2 }\n",
            ),
        );
        harness.run(Vec::new());
        assert!(harness.state().last_symbol_nodes > 0);
        assert!(harness
            .state()
            .layout
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .any(|node| {
                matches!(node.kind, BranchNodeKind::Symbol { .. }) && node.label == "alpha"
            }));

        // Collapse: symbol nodes disappear, and no duplicate request is made.
        let actions = harness.click_file(10);
        assert!(!actions.is_empty());
        assert!(!harness.state().expanded_files.contains(&10));
        harness.run(Vec::new());
        assert!(!harness
            .state()
            .layout
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .any(|node| { matches!(node.kind, BranchNodeKind::Symbol { .. }) }));
        assert_eq!(harness.live.request_count(10), 1);

        // Re-expanding uses the resident hydration state (no new fs request).
        harness.click_file(10);
        assert!(harness.state().expanded_files.contains(&10));
        assert_eq!(harness.live.request_count(10), 1);
        // Let the rebuilt (symbol-bearing) layout settle before the next click.
        harness.run(Vec::new());

        // Secret-blocked file: selecting it never yields symbols or preview
        // bytes, only a structured blocked state.
        harness.live.install(
            11,
            HydrationState::Blocked(LiveFileBlock::new(
                BlockReason::SecretExcluded,
                "content secret pattern",
            )),
        );
        // Dismiss the popover for file 10 so it cannot cover the sibling row.
        harness.state_mut().clear_selection();
        harness.run(Vec::new());
        harness.click_file(11);
        assert_eq!(harness.state().selected.as_ref().unwrap().file_id, 11);
        assert_eq!(harness.live.request_count(11), 0);
        harness.run(Vec::new());
        assert!(!harness
            .state()
            .node_keys
            .iter()
            .any(|key| matches!(key, NodeKey::Symbol(file_id, _) if *file_id == 11)));

        let live_ref: &mut dyn LiveFileAccess = &mut harness.live;
        let mut live_option: Option<&mut dyn LiveFileAccess> = Some(live_ref);
        let (_, body, _) = harness
            .view
            .state()
            .preview_model(&mut live_option)
            .expect("preview model");
        match body {
            PreviewBody::Blocked { code, message } => {
                assert_eq!(code, "secret_excluded");
                assert!(message.contains("content secret"));
            }
            other => panic!("expected blocked preview, got {other:?}"),
        }
    }

    #[test]
    fn more_pill_drills_down_into_capped_flat_directory() {
        let (catalog, hits, live) = flat_fixture(70);
        let mut harness = Harness::new(catalog, hits, live);
        harness.state_mut().options.matched_only = false;
        harness.warmup(3);

        let layout = harness.state().layout.as_ref().unwrap();
        let visible_files = layout
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, BranchNodeKind::File { .. }))
            .count();
        assert_eq!(
            visible_files,
            crate::ui::tree_canvas::BranchTreeOptions::default().max_visible_children
        );
        let more = harness.more_node();
        assert!(layout.node(more).label.starts_with('+'));
        let dir_idx = match layout.node(more).kind {
            BranchNodeKind::More { dir_idx } => dir_idx,
            other => panic!("expected more node, got {other:?}"),
        };

        let position = harness.screen_center(more);
        harness.click(position);
        assert!(harness.state().options.is_expanded(dir_idx));
        harness.run(Vec::new());
        let layout = harness.state().layout.as_ref().unwrap();
        assert!(
            layout.more_for_dir(dir_idx).is_none(),
            "drill-down must reveal hidden files"
        );
        assert_eq!(
            layout
                .nodes
                .iter()
                .filter(|node| matches!(node.kind, BranchNodeKind::File { .. }))
                .count(),
            70
        );
    }

    #[test]
    fn reference_arcs_display_for_selected_symbol_and_clear_on_deselect() {
        let catalog = build_catalog(&[(10, "src/lib.rs"), (11, "src/use.rs")]);
        let hits = vec![
            hit(10, "src/lib.rs", 1, 8, 7, 5),
            hit(11, "src/use.rs", 1, 1, 0, 3),
        ];
        let mut live = FakeLive::default();
        live.install(
            10,
            hydrated(10, "src/lib.rs", "pub fn alpha() -> u8 { 1 }\n"),
        );
        live.install(
            11,
            hydrated(11, "src/use.rs", "pub fn beta() -> u8 { alpha() }\n"),
        );
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(3);

        // Expand the declaring file, then select the symbol leaf.
        harness.click_file(10);
        harness.run(Vec::new());
        let symbol = harness.symbol_node("alpha");
        let position = harness.screen_center(symbol);
        harness.click(position);

        assert_eq!(
            harness
                .state()
                .selected
                .as_ref()
                .unwrap()
                .symbol_name
                .as_deref(),
            Some("alpha")
        );
        let deadline = Instant::now() + Duration::from_secs(3);
        while harness.state().ref_arcs.is_empty() && Instant::now() < deadline {
            harness.state_mut().pump_ref_events();
            thread::sleep(Duration::from_millis(3));
        }
        assert!(
            !harness.state().ref_arcs.is_empty(),
            "a textual reference in a matched file must produce an arc"
        );
        assert!(
            harness.state().ref_arcs.len() <= reposearch_gui_core::ref_arcs::MAX_REFERENCE_ARCS
        );
        assert_eq!(
            REFERENCE_UI_LABEL,
            "best-effort references (same-name matches)"
        );

        // Clicking empty canvas clears the selection and the arcs immediately
        // (no stale arc may survive a deselection).
        let empty = Pos2::new(1200.0, 80.0);
        harness.click(empty);
        assert!(harness.state().selected.is_none());
        assert_eq!(harness.state().ref_arcs.len(), 0);

        // Debounced hover also displays arcs and clears them when the pointer
        // leaves the symbol.
        let hover_index = harness.symbol_node("alpha");
        let hover_position = harness.screen_center(hover_index);
        harness.run(vec![Event::PointerMoved(hover_position)]);
        thread::sleep(Duration::from_millis(140));
        harness.run(vec![Event::PointerMoved(hover_position)]);
        let deadline = Instant::now() + Duration::from_secs(3);
        while harness.state().ref_arcs.is_empty() && Instant::now() < deadline {
            harness.state_mut().pump_ref_events();
            thread::sleep(Duration::from_millis(3));
        }
        assert!(
            !harness.state().ref_arcs.is_empty(),
            "debounced hover must display reference arcs"
        );
        harness.run(vec![Event::PointerMoved(empty)]);
        assert_eq!(
            harness.state().ref_arcs.len(),
            0,
            "leaving the hovered symbol must clear its arcs"
        );
    }

    #[test]
    fn ft48_hidpi_and_resize_preserve_node_bounds_and_click_targets() {
        let (catalog, hits, live) = simple_fixture();
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(3);
        let bounds_before = harness.state().layout.as_ref().unwrap().bounds;

        harness.click_file(10);
        assert_eq!(harness.state().selected.as_ref().unwrap().file_id, 10);
        harness.state_mut().clear_selection();

        // HiDPI scale change: point-space geometry is unchanged and the click
        // target still resolves to the same file.
        harness.pixels_per_point = 2.0;
        harness.run(Vec::new());
        let bounds_after = harness.state().layout.as_ref().unwrap().bounds;
        assert_eq!(bounds_before, bounds_after);
        harness.click_file(10);
        assert_eq!(harness.state().selected.as_ref().unwrap().file_id, 10);
        harness.state_mut().clear_selection();

        // Window resize also recomputes the viewport/hit-test without
        // corrupting node bounds.
        harness.pixels_per_point = 1.0;
        harness.screen = Vec2::new(1024.0, 700.0);
        harness.run(Vec::new());
        harness.click_file(10);
        assert_eq!(harness.state().selected.as_ref().unwrap().file_id, 10);
        assert!(harness.state().camera.is_finite());
        assert_eq!(
            harness.state().layout.as_ref().unwrap().bounds,
            bounds_before
        );
    }

    #[test]
    fn idle_tree_canvas_requests_zero_repaints() {
        let (catalog, hits, live) = simple_fixture();
        let mut harness = Harness::new(catalog, hits, live);
        harness.warmup(4);

        let repaints = Arc::new(AtomicUsize::new(0));
        {
            let repaints = Arc::clone(&repaints);
            harness.ctx.set_repaint_observer(move |_| {
                repaints.fetch_add(1, Ordering::SeqCst);
            });
        }
        for _ in 0..20 {
            harness.run(Vec::new());
        }
        assert_eq!(
            repaints.load(Ordering::SeqCst),
            0,
            "an idle tree canvas must not schedule repaints"
        );
    }
}
