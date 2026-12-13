//! Shared GUI shell widgets, view slots, and banner hooks (STORIES S-14,
//! S-16).
//!
//! S-14 ships the shell: the command bar, theme, async worker plumbing, and
//! these extension points. Later stories fill the slots without having to
//! restructure application state:
//!
//! * S-15 installs a split-view [`ViewSlot`] via
//!   [`crate::app::AppState::set_split_view`].
//! * S-16 installs the tree-canvas [`ViewSlot`]
//!   ([`tree_canvas::TreeCanvasView`]) via
//!   [`crate::app::AppState::set_tree_view`]; it is also the default Tree slot.
//! * S-17 installs the real resilience-banner stack
//!   ([`resilience_banner::ResilienceBanners`]) and the repository manager
//!   ([`repo_modal`]).
//!
//! S-15 installs the real three-pane split view, S-16 installs the branching
//! tree canvas, and S-17 installs the real resilience-banner stack and
//! repository manager. All repository content is rendered from the single
//! bounded [`HydrationStore`] (exposed to tree/preview views via
//! [`LiveFileAccess`]), which is filled asynchronously by the background
//! live-file worker.

pub mod code_preview;
pub mod command_bar;
pub mod match_list;
pub mod quick_preview;
pub mod radar_minimap;
pub mod repo_modal;
pub mod resilience_banner;
pub mod split_view;
pub mod tour;
pub mod tree_canvas;
pub mod treemap_widget;

use std::{cell::RefCell, collections::HashSet, path::Path, sync::Arc};

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use reposearch::search::SearchHit;
use reposearch_gui_core::catalog::CatalogSnapshot;
use reposearch_gui_core::config::{PaneSizes, ViewMode};
use reposearch_gui_core::live_file::{HydratedFile, LiveFileBlock, LiveFileRequest};
use reposearch_gui_core::worker::{HydrationMap, HydrationState, LiveFileEvent};

use crate::app::DbState;
use crate::theme::Palette;

/// The three primary shell views.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ViewKind {
    /// Split command view (treemap + matches + live preview in S-15).
    #[default]
    Split,
    /// Branching tree canvas (S-16).
    Tree,
    /// Treemap/heatmap map view (S-15).
    Map,
}

impl ViewKind {
    /// Human-readable button label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Split => "Split",
            Self::Tree => "Tree",
            Self::Map => "Map",
        }
    }

    /// Platform-appropriate shortcut hint for tooltips.
    pub fn shortcut_hint(self) -> &'static str {
        #[cfg(target_os = "macos")]
        {
            match self {
                Self::Split => "⌘1",
                Self::Tree => "⌘2",
                Self::Map => "⌘M",
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            match self {
                Self::Split => "Ctrl+1",
                Self::Tree => "Ctrl+2",
                Self::Map => "Ctrl+M",
            }
        }
    }

    /// Resolves the persisted view mode.
    pub fn from_gui_config(mode: ViewMode) -> Self {
        match mode {
            ViewMode::Split => Self::Split,
            ViewMode::TreeCanvas => Self::Tree,
            ViewMode::Treemap => Self::Map,
        }
    }

    /// Maps back to the persisted view mode.
    pub fn to_gui_config(self) -> ViewMode {
        match self {
            Self::Split => ViewMode::Split,
            Self::Tree => ViewMode::TreeCanvas,
            Self::Map => ViewMode::Treemap,
        }
    }
}

/// UI-side hydration state shared by every view slot (SPEC D-04).
///
/// All repository content is hydrated asynchronously by `LiveFileWorker`
/// (owned by [`crate::app::AppState`]); this store is the render thread's
/// bounded LRU view of that work. View slots may look states up, request a
/// hydration on a miss, and install test fixtures, but never read the
/// filesystem themselves. The application drains [`HydrationStore::take_requests`]
/// after painting each frame and submits the queue to the worker.
pub struct HydrationStore {
    map: RefCell<HydrationMap>,
    outbox: RefCell<Vec<LiveFileRequest>>,
    queued: RefCell<HashSet<(u64, i64)>>,
}

impl Default for HydrationStore {
    fn default() -> Self {
        Self::new()
    }
}

impl HydrationStore {
    /// Creates a store with the D-04 default caps (128 entries / 8 MiB).
    pub fn new() -> Self {
        Self::with_limits(
            reposearch_gui_core::worker::DEFAULT_HYDRATION_ENTRY_CAP,
            reposearch_gui_core::worker::DEFAULT_HYDRATION_BYTE_CAP,
        )
    }

    /// Creates a store with explicit entry/byte caps.
    pub fn with_limits(entry_cap: usize, byte_cap: usize) -> Self {
        Self {
            map: RefCell::new(HydrationMap::with_limits(entry_cap, byte_cap)),
            outbox: RefCell::new(Vec::new()),
            queued: RefCell::new(HashSet::new()),
        }
    }

    /// Current freshness epoch tracked by the LRU.
    #[cfg(test)]
    pub fn freshness_epoch(&self) -> u64 {
        self.map.borrow().freshness_epoch()
    }

    /// Current configuration generation tracked by the LRU.
    #[cfg(test)]
    pub fn config_generation(&self) -> u64 {
        self.map.borrow().config_generation()
    }

    /// Number of resident hydration states.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.map.borrow().len()
    }

    /// True when no hydration state is resident.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.map.borrow().is_empty()
    }

    /// Aggregate estimated resident bytes.
    #[cfg(test)]
    pub fn estimated_bytes(&self) -> usize {
        self.map.borrow().estimated_bytes()
    }

    /// Configured entry cap.
    #[cfg(test)]
    pub fn entry_cap(&self) -> usize {
        self.map.borrow().entry_cap()
    }

    /// Configured byte cap.
    #[cfg(test)]
    pub fn byte_cap(&self) -> usize {
        self.map.borrow().byte_cap()
    }

    /// Whether the exact epoch/file key is resident.
    pub fn contains(&self, freshness_epoch: u64, file_id: i64) -> bool {
        self.map.borrow().contains(freshness_epoch, file_id)
    }

    /// Looks up a state and refreshes its LRU recency.
    pub fn state(&self, freshness_epoch: u64, file_id: i64) -> Option<HydrationState> {
        self.map.borrow_mut().get(freshness_epoch, file_id).cloned()
    }

    /// Requests a hydration unless the key is already resident or queued.
    ///
    /// The entry immediately transitions to [`HydrationState::Loading`] so the
    /// renderer paints a skeleton until the worker event arrives.
    pub fn ensure(&self, request: LiveFileRequest) {
        let key = (request.freshness_epoch, request.file_id);
        {
            let mut map = self.map.borrow_mut();
            if map.get(key.0, key.1).is_some() {
                return;
            }
            map.mark_loading(key.0, key.1);
        }
        if self.queued.borrow_mut().insert(key) {
            self.outbox.borrow_mut().push(request);
        }
    }

    /// Queues a revalidation/artifact refresh even when a `Ready` entry is
    /// resident.
    ///
    /// Used when the installed hit set changes under the same freshness epoch
    /// (minimap ticks belong to the visible query) without replacing the
    /// currently painted text with a skeleton.
    pub fn refresh(&self, request: LiveFileRequest) {
        let key = (request.freshness_epoch, request.file_id);
        if self.queued.borrow_mut().insert(key) {
            self.outbox.borrow_mut().push(request);
        }
    }

    /// Installs a verified file (used by the worker bridge and tests).
    #[cfg(test)]
    pub fn install_ready(
        &self,
        freshness_epoch: u64,
        file_id: i64,
        file: std::sync::Arc<reposearch_gui_core::live_file::HydratedFile>,
    ) {
        self.queued.borrow_mut().remove(&(freshness_epoch, file_id));
        self.map
            .borrow_mut()
            .install_ready(freshness_epoch, file_id, file);
    }

    /// Installs a structured block (used by the worker bridge and tests).
    pub fn install_blocked(&self, freshness_epoch: u64, file_id: i64, block: LiveFileBlock) {
        self.queued.borrow_mut().remove(&(freshness_epoch, file_id));
        self.map
            .borrow_mut()
            .install_blocked(freshness_epoch, file_id, block);
    }

    /// Installs one worker event, discarding stale epoch/generation events.
    pub fn install_event(&self, event: &LiveFileEvent) -> bool {
        if let (Some(epoch), Some(file_id)) = (event.freshness_epoch(), event.file_id()) {
            self.queued.borrow_mut().remove(&(epoch, file_id));
        }
        self.map.borrow_mut().install_event(event)
    }

    /// Drops a failed queue submission so a later frame retries it.
    ///
    /// `Ready`/`Blocked` entries produced by a refresh are preserved; only an
    /// in-flight `Loading` placeholder is removed.
    pub fn retry_later(&self, freshness_epoch: u64, file_id: i64) {
        self.queued.borrow_mut().remove(&(freshness_epoch, file_id));
        let mut map = self.map.borrow_mut();
        if map
            .get(freshness_epoch, file_id)
            .is_some_and(HydrationState::is_loading)
        {
            map.remove(freshness_epoch, file_id);
        }
    }

    /// Drains the pending request queue in viewport-priority order.
    pub fn take_requests(&self) -> Vec<LiveFileRequest> {
        self.queued.borrow_mut().clear();
        std::mem::take(&mut *self.outbox.borrow_mut())
    }

    /// Advances the freshness epoch, clearing every resident state.
    pub fn advance_freshness_epoch(&self, freshness_epoch: u64) -> bool {
        let changed = self
            .map
            .borrow_mut()
            .advance_freshness_epoch(freshness_epoch);
        if changed {
            self.clear_queue();
        }
        changed
    }

    /// Advances the configuration generation, clearing every resident state.
    pub fn advance_config_generation(&self, config_generation: u64) -> bool {
        let changed = self
            .map
            .borrow_mut()
            .advance_config_generation(config_generation);
        if changed {
            self.clear_queue();
        }
        changed
    }

    /// Clears every resident state and pending request.
    pub fn clear(&self) {
        self.map.borrow_mut().clear();
        self.clear_queue();
    }

    fn clear_queue(&self) {
        self.outbox.borrow_mut().clear();
        self.queued.borrow_mut().clear();
    }
}

/// Read-only state plus the bounded hydration access made available to view
/// slots.
pub struct ViewContext<'a> {
    /// Active design tokens.
    pub palette: &'a Palette,
    /// Latest catalog snapshot, when the async DbWorker has loaded one.
    pub catalog: Option<&'a CatalogSnapshot>,
    /// Installed search hits (coordinates only; no file bytes).
    pub hits: &'a [SearchHit],
    /// Current command-bar query text.
    pub query: &'a str,
    /// Currently selected file id, if any.
    pub selected_file: Option<i64>,
    /// Whether a usable read-only database is open.
    #[allow(dead_code)]
    pub db_ready: bool,
    /// Configuration generation reported by the freshness monitor.
    pub config_generation: u64,
    /// Freshness epoch for hydration request admission.
    pub freshness_epoch: u64,
    /// Current database identity `(st_dev, st_ino)`, once known.
    pub db_identity: Option<(u64, u64)>,
    /// Monotonic counter bumped whenever a new hit set is installed.
    pub search_generation: u64,
    /// Persisted split-view pane fractions.
    pub pane_sizes: PaneSizes,
    /// Bounded asynchronous hydration map; never a filesystem API.
    pub hydration: &'a HydrationStore,
    /// Async live-file hydration service for content-bearing views.
    ///
    /// `None` when the background `LiveFileWorker` could not be started; views
    /// must render a clean unavailable state and never fall back to direct
    /// filesystem reads.
    pub live: Option<&'a mut dyn LiveFileAccess>,
}

/// UI-facing access to the bounded, background-hydrated live-file pipeline.
///
/// Implementations only read the in-memory
/// [`HydrationMap`](reposearch_gui_core::worker::HydrationMap) and enqueue
/// requests for the dedicated `LiveFileWorker`; they must never perform
/// filesystem I/O.
pub trait LiveFileAccess {
    /// Freshness epoch of the installed catalog.
    fn freshness_epoch(&self) -> u64;
    /// Current configuration generation.
    fn config_generation(&self) -> u64;
    /// Current database file identity `(st_dev, st_ino)`, or `(0, 0)`.
    fn db_identity(&self) -> (u64, u64);

    /// Cloned hydration state for a file, touching the LRU access order.
    fn hydration_state(&mut self, file_id: i64) -> Option<HydrationState>;

    /// Marks a request loading and enqueues it unless already resident.
    fn ensure_hydrated(&mut self, request: LiveFileRequest);

    /// Collects ready hydrated files for the given candidates, in order.
    fn ready_files(&mut self, max_files: usize, candidates: &[i64]) -> Vec<Arc<HydratedFile>> {
        let mut files = Vec::new();
        for file_id in candidates {
            if files.len() >= max_files {
                break;
            }
            if let Some(HydrationState::Ready(file)) = self.hydration_state(*file_id) {
                files.push(file);
            }
        }
        files
    }
}

/// Borrowed [`LiveFileAccess`] view backed by the single [`HydrationStore`].
pub struct StoreLiveAccess<'a> {
    store: &'a HydrationStore,
    freshness_epoch: u64,
    config_generation: u64,
    db_identity: (u64, u64),
}

impl<'a> StoreLiveAccess<'a> {
    /// Creates a frame-scoped adapter sharing the application's single
    /// [`HydrationStore`].
    pub fn new(
        store: &'a HydrationStore,
        freshness_epoch: u64,
        config_generation: u64,
        db_identity: (u64, u64),
    ) -> Self {
        Self {
            store,
            freshness_epoch,
            config_generation,
            db_identity,
        }
    }
}

impl LiveFileAccess for StoreLiveAccess<'_> {
    fn freshness_epoch(&self) -> u64 {
        self.freshness_epoch
    }

    fn config_generation(&self) -> u64 {
        self.config_generation
    }

    fn db_identity(&self) -> (u64, u64) {
        self.db_identity
    }

    fn hydration_state(&mut self, file_id: i64) -> Option<HydrationState> {
        self.store.state(self.freshness_epoch, file_id)
    }

    fn ensure_hydrated(&mut self, request: LiveFileRequest) {
        self.store.ensure(request);
    }
}

/// A view requests an application-level action after painting.
///
/// The variants are the stable S-14 slot contract; S-15/S-16 consume them.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum ViewAction {
    /// Select a file by id.
    SelectFile {
        /// Catalog file id.
        file_id: i64,
    },
    /// Scope the search to one repository (`None` clears the filter).
    ScopeRepo {
        /// Repository id or `None` for all repositories.
        repo_id: Option<i64>,
    },
    /// Scope the search to a repository and/or repository-relative path glob.
    ///
    /// `path_glob: None` clears any previous path filter. The application
    /// re-issues the active query under the current freshness epoch.
    ScopePath {
        /// Repository id or `None` for all repositories.
        repo_id: Option<i64>,
        /// `chunks.rel_path` glob, or `None` to clear it.
        path_glob: Option<String>,
    },
    /// Persist new split-view pane fractions (already validated by the view).
    PaneSizesChanged(PaneSizes),
    /// Open the selected match in the user's editor via `EditorLauncher`.
    OpenInEditor {
        /// Owning repository id.
        repo_id: i64,
        /// Repository-relative path.
        rel_path: String,
        /// 1-based target line.
        line: usize,
        /// 1-based target column.
        column: usize,
    },
    /// Return keyboard focus to the command-bar query field.
    FocusQuery,
    /// Open the repository-management modal (S-17).
    OpenRepoModal,
    /// Request one more repaint (used only for genuinely animated views).
    RequestRepaint,
}

/// Extension point for S-15's split view, S-16's tree canvas, and the map view.
pub trait ViewSlot {
    /// Paints one view and pushes any resulting actions.
    fn show(&mut self, ui: &mut Ui, context: &mut ViewContext<'_>, actions: &mut Vec<ViewAction>);

    /// Applies an interactive guided-tour cue (`reposearch-gui --tour`).
    fn apply_tour_cue(&mut self, _cue: tour::TourCue) {}
}

/// Slots for the three shell views.
pub struct ViewSlots {
    /// S-15 split view slot.
    pub split: Box<dyn ViewSlot>,
    /// S-16 tree-canvas slot.
    pub tree: Box<dyn ViewSlot>,
    /// Treemap/map slot.
    pub map: Box<dyn ViewSlot>,
}

impl Default for ViewSlots {
    fn default() -> Self {
        Self {
            split: Box::new(split_view::SplitView::default()),
            tree: Box::new(tree_canvas::TreeCanvasView::new()),
            map: Box::new(treemap_widget::TreemapView::default()),
        }
    }
}

impl ViewSlots {
    /// Dispatches to the requested view slot.
    pub fn show(
        &mut self,
        kind: ViewKind,
        ui: &mut Ui,
        context: &mut ViewContext<'_>,
        actions: &mut Vec<ViewAction>,
    ) {
        let slot: &mut dyn ViewSlot = match kind {
            ViewKind::Split => self.split.as_mut(),
            ViewKind::Tree => self.tree.as_mut(),
            ViewKind::Map => self.map.as_mut(),
        };
        slot.show(ui, context, actions);
    }

    /// Forwards a guided-tour cue to the active view slot.
    pub fn apply_tour_cue(&mut self, kind: ViewKind, cue: tour::TourCue) {
        let slot: &mut dyn ViewSlot = match kind {
            ViewKind::Split => self.split.as_mut(),
            ViewKind::Tree => self.tree.as_mut(),
            ViewKind::Map => self.map.as_mut(),
        };
        slot.apply_tour_cue(cue);
    }
}

/// Visual urgency of a resilience banner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BannerTone {
    /// Non-blocking warning (missing index, config fallback, capped/truncated).
    Warning,
    /// Blocking fault (corrupt/schema-mismatched database, worker failure).
    Danger,
}

/// Text model for one actionable resilience banner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BannerText {
    /// Short title.
    pub title: String,
    /// Actionable body copy.
    pub body: String,
    /// Optional command the user can copy.
    pub command: Option<String>,
    /// Visual urgency.
    pub tone: BannerTone,
}

/// Read-only state available to the banner slot.
pub struct BannerModel<'a> {
    /// Active design tokens.
    pub palette: &'a Palette,
    /// Data directory currently in use.
    pub data_dir: &'a Path,
    /// Current database lifecycle state.
    pub db_state: &'a DbState,
    /// `gui.toml` load/fallback warning, if any.
    pub config_warning: Option<&'a str>,
    /// Last structured query error, if any.
    pub search_error: Option<&'a str>,
}

/// Extension point for S-17's full resilience banner stack.
pub trait BannerSlot {
    /// Paints all active banners.
    fn show(&mut self, ui: &mut Ui, model: &BannerModel<'_>);
}

/// Small inline status pill used by the command bar.
pub fn pill(
    ui: &mut Ui,
    text: &str,
    foreground: Color32,
    background: Color32,
    border: Color32,
) -> egui::Response {
    Frame::new()
        .fill(background)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).monospace().color(foreground))
        })
        .inner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_kind_round_trips_through_gui_config() {
        for kind in [ViewKind::Split, ViewKind::Tree, ViewKind::Map] {
            assert_eq!(ViewKind::from_gui_config(kind.to_gui_config()), kind);
        }
        assert_eq!(ViewKind::Split.to_gui_config(), ViewMode::Split);
        assert_eq!(ViewKind::Tree.to_gui_config(), ViewMode::TreeCanvas);
        assert_eq!(ViewKind::Map.to_gui_config(), ViewMode::Treemap);
    }

    #[test]
    fn hydration_store_reports_bounded_state_and_generations() {
        let store = HydrationStore::with_limits(8, 1024);
        assert_eq!(store.entry_cap(), 8);
        assert_eq!(store.byte_cap(), 1024);
        assert_eq!(store.freshness_epoch(), 0);
        assert_eq!(store.config_generation(), 0);
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(store.estimated_bytes(), 0);
        assert!(store.advance_freshness_epoch(3));
        assert_eq!(store.freshness_epoch(), 3);
        assert!(store.advance_config_generation(2));
        assert_eq!(store.config_generation(), 2);
        store.clear();
        assert!(store.is_empty());
    }

    #[test]
    fn default_slots_paint_without_panicking() {
        let ctx = egui::Context::default();
        let mut slots = ViewSlots::default();
        let mut actions = Vec::new();
        let hydration = HydrationStore::new();
        let palette = &crate::theme::OBSIDIAN;
        let mut frame = || {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1024.0, 768.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    let mut context = ViewContext {
                        palette,
                        catalog: None,
                        hits: &[],
                        query: "",
                        selected_file: None,
                        db_ready: false,
                        config_generation: 0,
                        freshness_epoch: 0,
                        db_identity: None,
                        search_generation: 0,
                        pane_sizes: PaneSizes::default(),
                        hydration: &hydration,
                        live: None,
                    };
                    slots.show(ViewKind::Split, ui, &mut context, &mut actions);
                    slots.show(ViewKind::Tree, ui, &mut context, &mut actions);
                    slots.show(ViewKind::Map, ui, &mut context, &mut actions);
                },
            )
            .drop_without_applying_deltas();
        };
        frame();
    }
}
