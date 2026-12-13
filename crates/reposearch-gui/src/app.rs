//! Application shell state and async worker plumbing (SPEC D-02/D-04/D-05/D-09,
//! STORIES S-14/S-15).
//!
//! The first frame paints the command bar immediately. The `CatalogSnapshot`
//! is loaded asynchronously by [`DbWorker`], which owns the only read-only
//! SQLite connection; the UI thread never opens a database or reads repository
//! content. S-15 adds a second background owner, `LiveFileWorker`, whose only
//! job is jailed, verified live-file hydration; the split view reads those
//! states from the bounded [`HydrationStore`]. An uninitialized/missing
//! database is a normal state with an actionable banner (FT-50), never a panic.
//!
//! Repainting is strictly on demand: worker events wake the UI through a tiny
//! bridge thread, the debounced search schedules one deadline repaint, and an
//! editor launch schedules one short status repaint. An idle app requests zero
//! repaints (FT-46).
//!
//! View slots ([`ViewSlot`](crate::ui::ViewSlot)) host S-15 (split view) and
//! S-16 (tree canvas). S-17 adds the repository manager
//! ([`crate::ui::repo_modal`]) and the resilience banner/toast stack
//! ([`crate::ui::resilience_banner`]).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use egui::{Frame, Margin, Ui};
use reposearch::{
    config::{self as cli_config, Config},
    search::{GuiSearchResponse, SearchHit},
};
#[cfg(not(test))]
use reposearch::{policy::Policy, repo::RepoRecord};
#[cfg(not(test))]
use reposearch_gui_core::editor::{EditorLauncher, EditorPreset};
use reposearch_gui_core::{
    catalog::CatalogSnapshot,
    config::{self as gui_config, GuiConfig},
    live_file::LiveFileBlock,
    worker::{
        debounce_delay, AdminAction, AdminEvent, AdminWorker, AdminWorkerHandle, DbWorker,
        DbWorkerHandle, FreshnessEvent, LiveFileClient, LiveFileEvent, LiveFileSubmitError,
        LiveFileWorker, LiveFileWorkerHandle, ReindexScope, SearchClient, SearchOutcome,
        SearchRequest as WorkerSearchRequest, SearchResultEvent, SearchResultReducer, WorkerConfig,
    },
};

use crate::{
    theme::{self, Palette, ThemeMode},
    ui::{
        command_bar::{self, CommandBarState, CommandBarView, HitSummary, RepoFilter},
        repo_modal::{
            self, AdminUiState, RepoModalAction, RepoModalMode, RepoModalState, RepoModalView,
        },
        resilience_banner::{self, ResilienceBanners, Toast},
        tour::{TourCommand, TourState},
        BannerModel, BannerSlot, BannerText, BannerTone, HydrationStore, LiveFileAccess,
        StoreLiveAccess, ViewAction, ViewContext, ViewKind, ViewSlots,
    },
};

/// Construction options for the shell.
pub struct AppOptions {
    /// Data directory resolved from `--data-dir` / environment / default.
    pub data_dir: PathBuf,
    /// Print startup-to-first-frame milliseconds and close after one frame.
    pub exit_after_first_frame: bool,
    /// Start the interactive live guided tour (`--tour`).
    pub start_tour: bool,
    /// Process start timestamp used by the PS-12 diagnostic.
    pub started_at: Instant,
}

/// Database lifecycle shown by the banner stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DbState {
    /// Waiting for the worker's first freshness probe / catalog load.
    Loading,
    /// A usable read-only database and catalog are installed.
    Ready,
    /// No database has ever been available in this session (FT-50).
    Uninitialized {
        /// Freshness epoch of the transition.
        freshness_epoch: u64,
    },
    /// A previously valid database file disappeared or was replaced (FT-49).
    Missing {
        /// Freshness epoch of the transition.
        freshness_epoch: u64,
    },
    /// The database schema is incompatible with this binary.
    SchemaMismatch {
        /// Freshness epoch of the transition.
        freshness_epoch: u64,
        /// Actionable diagnostic from the worker.
        message: String,
    },
    /// The database exists but cannot be read as a valid index.
    Corrupted {
        /// Freshness epoch of the transition.
        freshness_epoch: u64,
        /// Actionable diagnostic from the worker.
        message: String,
    },
    /// The background worker could not be started or its bridge failed.
    WorkerUnavailable {
        /// Diagnostic message.
        message: String,
    },
}

impl DbState {
    /// True when a catalog snapshot is usable.
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Short status label for the shell.
    pub fn status_label(&self) -> &'static str {
        match self {
            Self::Loading => "loading index…",
            Self::Ready => "index ready",
            Self::Uninitialized { .. } => "index not initialized",
            Self::Missing { .. } => "index missing",
            Self::SchemaMismatch { .. } => "schema mismatch",
            Self::Corrupted { .. } => "index corrupted",
            Self::WorkerUnavailable { .. } => "worker unavailable",
        }
    }

    /// Actionable banner text, or `None` when no banner is needed.
    pub fn banner_text(&self, data_dir: &Path) -> Option<BannerText> {
        crate::ui::resilience_banner::db_state_banner(self, data_dir)
    }
}

/// Maps an incompatible-schema diagnostic to the correct actionable state.
///
/// A file that exists but has no initialized schema (`user_version 0`) is a
/// fresh/uninitialized data directory, not a schema from another binary.
fn schema_fault_state(freshness_epoch: u64, message: String) -> DbState {
    if message.contains("user_version 0") || message.contains("no initialized schema") {
        DbState::Uninitialized { freshness_epoch }
    } else {
        DbState::SchemaMismatch {
            freshness_epoch,
            message,
        }
    }
}

/// Installed search result state.
#[derive(Debug, Default)]
pub struct SearchResults {
    /// Hit coordinates only; source bytes are never read on the UI thread.
    pub hits: Vec<SearchHit>,
    /// Truthful capped/truncated summary.
    pub summary: Option<HitSummary>,
    /// Worker-measured duration of the installed result.
    pub latency: Option<Duration>,
    /// Truncation warning from the installed response.
    pub warning: Option<String>,
    /// Last structured query error; previous valid results remain installed.
    pub error: Option<String>,
    /// A debounced/submitted query is pending.
    pub pending: bool,
}

impl SearchResults {
    /// Clears every installed result and status.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

struct PendingSearch {
    deadline: Instant,
    request: WorkerSearchRequest,
}

/// Small bridge that turns worker channel arrivals into on-demand repaint
/// wakeups. `FreshnessEvent::Unchanged` is deliberately swallowed: routine
/// polling must never repaint an idle window.
struct EventBridge {
    stop: Sender<()>,
    join: Option<JoinHandle<()>>,
}

/// Receivers proxied through the wakeup bridge.
struct BridgeReceivers {
    search: Receiver<SearchResultEvent>,
    freshness: Receiver<FreshnessEvent>,
    admin: Receiver<AdminEvent>,
    live: Receiver<LiveFileEvent>,
}

impl EventBridge {
    fn spawn(
        ctx: egui::Context,
        search_events: Receiver<SearchResultEvent>,
        freshness_events: Receiver<FreshnessEvent>,
        admin_events: Receiver<AdminEvent>,
        live_file_events: Receiver<LiveFileEvent>,
    ) -> Result<(Self, BridgeReceivers), String> {
        let (proxy_search_tx, proxy_search_rx) = unbounded();
        let (proxy_freshness_tx, proxy_freshness_rx) = unbounded();
        let (proxy_admin_tx, proxy_admin_rx) = unbounded();
        let (proxy_live_tx, proxy_live_rx) = unbounded();
        let (stop_tx, stop_rx) = bounded(1);

        let join = thread::Builder::new()
            .name("reposearch-gui-wakeup".to_owned())
            .spawn(move || loop {
                crossbeam_channel::select! {
                    recv(search_events) -> message => match message {
                        Ok(event) => {
                            if proxy_search_tx.send(event).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                        }
                        Err(_) => break,
                    },
                    recv(freshness_events) -> message => match message {
                        Ok(FreshnessEvent::Unchanged) => {}
                        Ok(event) => {
                            if proxy_freshness_tx.send(event).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                        }
                        Err(_) => break,
                    },
                    recv(admin_events) -> message => match message {
                        Ok(event) => {
                            if proxy_admin_tx.send(event).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                        }
                        Err(_) => break,
                    },
                    recv(live_file_events) -> message => match message {
                        Ok(event) => {
                            if proxy_live_tx.send(event).is_err() {
                                break;
                            }
                            ctx.request_repaint();
                        }
                        Err(_) => break,
                    },
                    recv(stop_rx) -> _ => break,
                }
            })
            .map_err(|error| format!("could not spawn repaint bridge: {error}"))?;

        Ok((
            Self {
                stop: stop_tx,
                join: Some(join),
            },
            BridgeReceivers {
                search: proxy_search_rx,
                freshness: proxy_freshness_rx,
                admin: proxy_admin_rx,
                live: proxy_live_rx,
            },
        ))
    }
}

impl Drop for EventBridge {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// One editor launch recorded by headless tests instead of spawning.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingEditorLaunch {
    /// Owning repository id.
    pub repo_id: i64,
    /// Repository-relative path.
    pub rel_path: String,
    /// 1-based target line.
    pub line: usize,
    /// 1-based target column.
    pub column: usize,
}

/// Complete shell application state.
pub struct AppState {
    /// Data directory used by the CLI and GUI config.
    pub data_dir: PathBuf,
    /// Persisted GUI preferences.
    pub gui_config: GuiConfig,
    /// Effective CLI configuration used to build search requests.
    pub config: Config,
    /// Active theme choice.
    pub theme: ThemeMode,
    /// Active view.
    pub view: ViewKind,
    /// Command-bar editable state.
    pub command: CommandBarState,
    /// Database lifecycle state.
    pub db_state: DbState,
    /// Asynchronously loaded catalog snapshot.
    pub catalog: Option<Arc<CatalogSnapshot>>,
    /// Freshness epoch for request/response admission.
    pub freshness_epoch: u64,
    /// Configuration generation reported by the freshness monitor.
    pub config_generation: u64,
    /// Current database identity `(st_dev, st_ino)`, once observed.
    pub db_identity: Option<(u64, u64)>,
    /// Monotonic hit-set generation consumed by the split view.
    pub search_generation: u64,
    /// Bounded asynchronous live-file hydration map (D-04).
    pub hydration: HydrationStore,
    /// Installed search results.
    pub results: SearchResults,
    /// Currently selected file id.
    pub selected_file: Option<i64>,
    /// S-15/S-16 view slots.
    pub views: ViewSlots,
    /// S-17 banner slot.
    pub banners: Box<dyn BannerSlot>,
    /// S-17 repository manager state.
    pub repo_modal: RepoModalState,
    /// Background admin-worker progress mirrored for the command bar/modal.
    pub admin_state: AdminUiState,
    /// Active dismissible non-blocking toast.
    pub toast: Option<Toast>,
    /// Optional interactive guided tour (`reposearch-gui --tour`).
    tour: TourState,
    /// Editor launches recorded instead of spawned in headless tests.
    #[cfg(test)]
    pub editor_requests: Vec<PendingEditorLaunch>,

    worker: Option<DbWorkerHandle>,
    admin: Option<AdminWorkerHandle>,
    live_files: Option<LiveFileWorkerHandle>,
    bridge: Option<EventBridge>,
    search_client: Option<SearchClient>,
    live_client: Option<LiveFileClient>,
    search_events: Option<Receiver<SearchResultEvent>>,
    freshness_events: Option<Receiver<FreshnessEvent>>,
    admin_events: Option<Receiver<AdminEvent>>,
    live_events: Option<Receiver<LiveFileEvent>>,
    #[cfg(not(test))]
    editor_results: Receiver<String>,
    #[cfg(not(test))]
    editor_result_tx: Sender<String>,
    reducer: SearchResultReducer,
    next_query_gen: u64,
    pending_search: Option<PendingSearch>,
    config_notice: Option<String>,
    persistence_enabled: bool,
    preferences_dirty: bool,
    theme_dirty: bool,
    ever_ready: bool,
    exit_after_first_frame: bool,
    started_at: Instant,
    first_frame_completed: bool,
}

impl AppState {
    /// Creates shell state without touching the database.
    ///
    /// Preference files are read synchronously (they are tiny); the catalog is
    /// never loaded here, so the first frame is not gated on index size.
    pub fn new(options: AppOptions) -> Self {
        let mut notices = Vec::new();

        let (gui_config, gui_warning) = match gui_config::load(&options.data_dir) {
            Ok(loaded) => (loaded.config, loaded.warning),
            Err(error) => {
                notices.push(format!("Could not load gui.toml: {error}"));
                (GuiConfig::default(), None)
            }
        };
        if let Some(warning) = gui_warning {
            notices.push(format!(
                "gui.toml was malformed ({}) and defaults were restored; original preserved at {}.",
                warning.reason,
                warning.backup_path.display()
            ));
        }

        let config = match cli_config::load(&options.data_dir) {
            Ok(config) => config,
            Err(error) => {
                notices.push(format!(
                    "config.toml could not be loaded ({error}); using defaults."
                ));
                Config::default()
            }
        };

        let theme = ThemeMode::from_gui_config(gui_config.theme);
        let view = ViewKind::from_gui_config(gui_config.view_mode);
        #[cfg(not(test))]
        let (editor_result_tx, editor_results) = unbounded();

        Self {
            data_dir: options.data_dir,
            gui_config,
            config,
            theme,
            view,
            command: CommandBarState::default(),
            db_state: DbState::Loading,
            catalog: None,
            freshness_epoch: 0,
            config_generation: 0,
            db_identity: None,
            search_generation: 0,
            hydration: HydrationStore::new(),
            results: SearchResults::default(),
            selected_file: None,
            views: ViewSlots::default(),
            banners: Box::new(ResilienceBanners),
            repo_modal: RepoModalState::default(),
            admin_state: AdminUiState::default(),
            toast: None,
            tour: if options.start_tour {
                TourState::started()
            } else {
                TourState::inactive()
            },
            #[cfg(test)]
            editor_requests: Vec::new(),
            worker: None,
            admin: None,
            live_files: None,
            bridge: None,
            search_client: None,
            live_client: None,
            search_events: None,
            freshness_events: None,
            admin_events: None,
            live_events: None,
            #[cfg(not(test))]
            editor_results,
            #[cfg(not(test))]
            editor_result_tx,
            reducer: SearchResultReducer::new(),
            next_query_gen: 0,
            pending_search: None,
            config_notice: (!notices.is_empty()).then(|| notices.join(" ")),
            persistence_enabled: true,
            preferences_dirty: false,
            theme_dirty: true,
            ever_ready: false,
            exit_after_first_frame: options.exit_after_first_frame,
            started_at: options.started_at,
            first_frame_completed: false,
        }
    }

    /// Installs the S-15 split-view slot.
    #[allow(dead_code)]
    pub fn set_split_view(&mut self, slot: Box<dyn crate::ui::ViewSlot>) {
        self.views.split = slot;
    }

    /// Installs the S-16 tree-canvas slot.
    #[allow(dead_code)]
    pub fn set_tree_view(&mut self, slot: Box<dyn crate::ui::ViewSlot>) {
        self.views.tree = slot;
    }

    /// Installs the treemap/map slot.
    #[allow(dead_code)]
    pub fn set_map_view(&mut self, slot: Box<dyn crate::ui::ViewSlot>) {
        self.views.map = slot;
    }

    /// Installs the S-17 resilience-banner slot.
    #[allow(dead_code)]
    pub fn set_banner_slot(&mut self, slot: Box<dyn BannerSlot>) {
        self.banners = slot;
    }

    /// Starts the async `DbWorker`, the background `AdminWorker`, and their
    /// on-demand repaint bridge.
    ///
    /// This returns quickly: opening the database and loading/parsing the
    /// catalog happen on the worker thread, after the first frame is painted.
    pub fn attach_worker(&mut self, ctx: &egui::Context) {
        if self.worker.is_some() {
            return;
        }
        let handle = match DbWorker::spawn(self.data_dir.clone(), WorkerConfig::default()) {
            Ok(handle) => handle,
            Err(error) => {
                self.db_state = DbState::WorkerUnavailable {
                    message: error.to_string(),
                };
                return;
            }
        };

        let admin_handle = match AdminWorker::spawn(self.data_dir.clone()) {
            Ok(handle) => Some(handle),
            Err(error) => {
                self.admin_state.error =
                    Some(format!("Repository management is unavailable: {error}"));
                None
            }
        };

        // The live-file worker is the only path that reads repository content.
        // It is owned here, off the render thread, and hydrates both the split
        // view and tree canvas through the single bounded `HydrationStore`
        // (SPEC D-04).
        let live_handle = match LiveFileWorker::spawn_with_config(self.config.clone()) {
            Ok(handle) => Some(handle),
            Err(error) => {
                self.push_toast(Toast {
                    title: "Live preview unavailable".to_owned(),
                    body: format!(
                        "previews and lazy symbols are disabled for this session: {error}"
                    ),
                    tone: BannerTone::Danger,
                });
                None
            }
        };

        let search_events = handle.search_events().clone();
        let freshness_events = handle.freshness_events().clone();
        let admin_events = admin_handle
            .as_ref()
            .map(|admin| admin.events().clone())
            .unwrap_or_else(crossbeam_channel::never);
        let client = handle.client().clone();
        let live_events = live_handle.as_ref().map(|worker| worker.events().clone());
        let live_client = live_handle.as_ref().map(|worker| worker.client().clone());

        match EventBridge::spawn(
            ctx.clone(),
            search_events,
            freshness_events,
            admin_events,
            live_events.clone().unwrap_or_else(crossbeam_channel::never),
        ) {
            Ok((bridge, receivers)) => {
                self.search_client = Some(client);
                self.live_client = live_client;
                self.search_events = Some(receivers.search);
                self.freshness_events = Some(receivers.freshness);
                self.admin_events = Some(receivers.admin);
                self.live_events = live_events.map(|_| receivers.live);
                self.bridge = Some(bridge);
                self.worker = Some(handle);
                self.admin = admin_handle;
                self.live_files = live_handle;
            }
            Err(message) => {
                handle.shutdown();
                if let Some(admin) = admin_handle {
                    admin.shutdown();
                }
                if let Some(live) = live_handle {
                    live.shutdown();
                }
                self.db_state = DbState::WorkerUnavailable { message };
            }
        }
    }

    /// Test-only: start the admin worker without the read-only DB worker or the
    /// repaint bridge, so actions are drained synchronously by the test.
    #[cfg(test)]
    fn attach_admin_for_test(&mut self) {
        let handle = AdminWorker::spawn(self.data_dir.clone()).expect("spawn admin worker");
        self.admin_events = Some(handle.events().clone());
        self.admin = Some(handle);
    }

    /// Paints the complete shell.
    pub fn show(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();

        if self.theme_dirty {
            theme::apply(&ctx, self.theme);
            self.theme_dirty = false;
        }

        self.drain_worker(&ctx);
        self.intake_dropped_files(&ctx);
        if self.tour.is_visible() {
            let tour_commands =
                self.tour
                    .tick(&ctx, self.catalog.is_some(), self.results.hits.len());
            self.apply_tour_commands(&ctx, tour_commands);
        }
        self.tick_pending_search(&ctx);

        let repos: &[reposearch_gui_core::catalog::RepoEntry] = self
            .catalog
            .as_deref()
            .map_or(&[], |catalog| catalog.repos.as_slice());
        let admin_status = self.admin_state.progress_label();
        let command_view = CommandBarView {
            repos,
            hit_summary: self.results.summary,
            latency: self.results.latency,
            warning: self.results.warning.as_deref(),
            search_error: self.results.error.as_deref(),
            search_pending: self.results.pending,
            db_ready: self.db_state.is_ready(),
            db_status: self.db_state.status_label(),
            admin_status: admin_status.as_deref(),
            admin_busy: self.admin_state.busy,
        };
        let response = command_bar::show(
            ui,
            &mut self.command,
            &mut self.view,
            &mut self.theme,
            &command_view,
        );

        if response.search_changed {
            self.schedule_search(&ctx, false);
        }
        if response.view_changed || response.theme_changed {
            self.preferences_dirty = true;
        }
        if response.theme_changed {
            self.theme_dirty = true;
        }
        if response.manage_repos_requested {
            self.repo_modal.open_manage();
        }
        if response.add_repo_requested {
            self.repo_modal.open_add();
        }
        if self.theme_dirty {
            // Apply immediately so the rest of this frame uses the new style.
            theme::apply(&ctx, self.theme);
            self.theme_dirty = false;
        }

        let palette = self.palette(&ctx);
        let actions = egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(palette.canvas)
                    .inner_margin(Margin::symmetric(16, 12)),
            )
            .show(ui, |ui| {
                let banner_model = BannerModel {
                    palette,
                    data_dir: &self.data_dir,
                    db_state: &self.db_state,
                    config_warning: self.config_notice.as_deref(),
                    search_error: self.results.error.as_deref(),
                };
                self.banners.show(ui, &banner_model);

                let mut actions = Vec::new();
                let mut live_access = StoreLiveAccess::new(
                    &self.hydration,
                    self.freshness_epoch,
                    self.config_generation,
                    self.db_identity.unwrap_or((0, 0)),
                );
                let live_available = self.live_files.is_some();
                let mut view_context = ViewContext {
                    palette,
                    catalog: self.catalog.as_deref(),
                    hits: &self.results.hits,
                    query: &self.command.query,
                    selected_file: self.selected_file,
                    db_ready: self.db_state.is_ready(),
                    config_generation: self.config_generation,
                    freshness_epoch: self.freshness_epoch,
                    db_identity: self.db_identity,
                    search_generation: self.search_generation,
                    pane_sizes: self.gui_config.pane_sizes,
                    hydration: &self.hydration,
                    live: live_available.then_some(&mut live_access as &mut dyn LiveFileAccess),
                };
                self.views
                    .show(self.view, ui, &mut view_context, &mut actions);
                actions
            })
            .inner;

        self.submit_hydration_requests();
        self.handle_view_actions(&ctx, actions);
        self.show_repo_modal(&ctx, palette);
        self.show_toast(&ctx, palette);
        if self.tour.is_visible() {
            let card_commands = self.tour.show(&ctx, palette);
            self.apply_tour_commands(&ctx, card_commands);
        }
        self.tick_pending_search(&ctx);
        self.persist_preferences();
        self.complete_first_frame(&ctx);
    }

    fn palette(&self, ctx: &egui::Context) -> &'static Palette {
        theme::palette(self.theme, ctx.system_theme())
    }

    fn apply_tour_commands(&mut self, ctx: &egui::Context, commands: Vec<TourCommand>) {
        for command in commands {
            match command {
                TourCommand::SetView(kind) => {
                    self.view = kind;
                }
                TourCommand::SetMode(mode) => {
                    if self.command.mode != mode {
                        self.command.mode = mode;
                        if !self.command.query.trim().is_empty() {
                            self.schedule_search(ctx, true);
                        }
                    }
                }
                TourCommand::SetQuery(query) => {
                    if self.command.query != query {
                        self.command.query = query;
                        self.schedule_search(ctx, true);
                    }
                }
                TourCommand::SetPathGlob(glob) => {
                    if self.command.path_glob != glob {
                        self.command.path_glob = glob;
                        self.schedule_search(ctx, true);
                    }
                }
                TourCommand::SetTheme(mode) => {
                    if self.theme != mode {
                        self.theme = mode;
                        self.theme_dirty = true;
                        theme::apply(ctx, self.theme);
                        self.theme_dirty = false;
                    }
                }
                TourCommand::SetAddRepoModal(open) => {
                    if open {
                        self.repo_modal.open_add();
                    } else {
                        self.repo_modal.open = false;
                    }
                }
                TourCommand::ViewCue(cue) => {
                    self.views.apply_tour_cue(self.view, cue);
                }
            }
        }
    }

    fn handle_view_actions(&mut self, ctx: &egui::Context, actions: Vec<ViewAction>) {
        for action in actions {
            match action {
                ViewAction::SelectFile { file_id } => {
                    self.selected_file = Some(file_id);
                }
                ViewAction::ScopeRepo { repo_id } => {
                    let next = repo_id.map_or(RepoFilter::All, RepoFilter::Repo);
                    if self.command.repo_filter != next {
                        self.command.repo_filter = next;
                        self.schedule_search(ctx, true);
                    }
                }
                ViewAction::ScopePath { repo_id, path_glob } => {
                    let next_filter = repo_id.map_or(RepoFilter::All, RepoFilter::Repo);
                    let next_path = path_glob.unwrap_or_default();
                    let changed = self.command.repo_filter != next_filter
                        || self.command.path_glob != next_path;
                    self.command.repo_filter = next_filter;
                    self.command.path_glob = next_path;
                    if changed {
                        // S-15: scope changes re-issue the active query under
                        // the current freshness epoch (D-08).
                        self.schedule_search(ctx, true);
                    }
                }
                ViewAction::PaneSizesChanged(sizes) => {
                    if sizes.validate().is_ok() && sizes != self.gui_config.pane_sizes {
                        self.gui_config.pane_sizes = sizes;
                        self.preferences_dirty = true;
                    }
                }
                ViewAction::OpenInEditor {
                    repo_id,
                    rel_path,
                    line,
                    column,
                } => {
                    self.open_in_editor(repo_id, rel_path, line, column);
                    // Let the launch result notice appear without requiring
                    // another user interaction; this is not an idle repaint.
                    ctx.request_repaint_after(Duration::from_millis(250));
                }
                ViewAction::FocusQuery => {
                    self.command.focus_requested = true;
                }
                ViewAction::OpenRepoModal => {
                    self.repo_modal.open_manage();
                }
                ViewAction::RequestRepaint => ctx.request_repaint(),
            }
        }
    }

    /// Handles native drag-and-drop folder intake (D-10, S-17).
    ///
    /// Dropping a folder anywhere in the window opens the add form with that
    /// path prefilled; the user still confirms before registration/indexing.
    fn intake_dropped_files(&mut self, ctx: &egui::Context) {
        let (dropped, hovered) = ctx.input(|input| {
            let dropped: Vec<PathBuf> = input
                .raw
                .dropped_files
                .iter()
                .map(|file| file.path().to_path_buf())
                .collect();
            let hovered = input
                .raw
                .hovered_files
                .first()
                .and_then(|file| file.path.clone());
            (dropped, hovered)
        });
        self.repo_modal.hovered_path = hovered;
        if let Some(path) = dropped.into_iter().next() {
            self.repo_modal.intake_path(&path);
        }
    }

    fn show_repo_modal(&mut self, ctx: &egui::Context, palette: &'static Palette) {
        let repos: &[reposearch_gui_core::catalog::RepoEntry] = self
            .catalog
            .as_deref()
            .map_or(&[], |catalog| catalog.repos.as_slice());
        let actions = {
            let view = RepoModalView {
                palette,
                repos,
                admin: &self.admin_state,
                admin_available: self.admin.is_some(),
                db_ready: self.db_state.is_ready(),
            };
            repo_modal::show(ctx, &mut self.repo_modal, &view)
        };
        self.handle_repo_actions(actions);
    }

    /// Submits one repository mutation to the background `AdminWorker`.
    ///
    /// Submission is a non-blocking channel send: it never opens SQLite, takes
    /// `index.lock`, or indexes on the UI thread.
    fn handle_repo_actions(&mut self, actions: Vec<RepoModalAction>) {
        for action in actions {
            match action {
                RepoModalAction::AddRepo { path, alias } => {
                    self.submit_admin(AdminAction::AddRepo { path, alias });
                }
                RepoModalAction::RemoveRepo { target } => {
                    self.submit_admin(AdminAction::RemoveRepo { target });
                }
                RepoModalAction::ReindexRepo { target } => {
                    self.submit_admin(AdminAction::Reindex(ReindexScope::Repo(target)));
                }
                RepoModalAction::ReindexAll => {
                    self.submit_admin(AdminAction::Reindex(ReindexScope::All));
                }
            }
        }
    }

    fn submit_admin(&mut self, action: AdminAction) {
        let kind = action.kind();
        let Some(handle) = &self.admin else {
            let message = "Repository management is unavailable; restart the GUI.".to_owned();
            self.admin_state.error = Some(message.clone());
            self.push_toast(Toast {
                title: "Repository action unavailable".to_owned(),
                body: message,
                tone: BannerTone::Danger,
            });
            return;
        };
        match handle.client().submit(action) {
            Ok(request_id) => {
                self.admin_state.mark_submitted(request_id, kind);
                self.repo_modal.validation_error = None;
                self.toast = None;
            }
            Err(error) => {
                let message = error.to_string();
                self.admin_state.error = Some(message.clone());
                self.push_toast(Toast::action_failed(
                    repo_modal::action_label(kind),
                    &message,
                ));
            }
        }
    }

    fn show_toast(&mut self, ctx: &egui::Context, palette: &'static Palette) {
        let dismissed = self
            .toast
            .as_ref()
            .is_some_and(|toast| resilience_banner::show_toast(ctx, palette, toast));
        if dismissed {
            self.dismiss_toast();
        }
    }

    fn push_toast(&mut self, toast: Toast) {
        self.toast = Some(toast);
    }

    /// Dismisses the active toast without touching search/browsing state.
    pub fn dismiss_toast(&mut self) {
        self.toast = None;
    }

    /// Submits every hydration request produced by the view layer this frame.
    ///
    /// Requests are already deduplicated/coalesced by the view's
    /// [`HydrationStore`]; bounded-channel pressure leaves entries in the
    /// `Loading` state and retries on a later frame rather than stalling.
    fn submit_hydration_requests(&mut self) {
        let requests = self.hydration.take_requests();
        if requests.is_empty() {
            return;
        }
        let Some(client) = &self.live_client else {
            for request in requests {
                self.hydration.install_blocked(
                    request.freshness_epoch,
                    request.file_id,
                    LiveFileBlock::new(
                        reposearch_gui_core::live_file::BlockReason::Other,
                        "the background live-file worker is unavailable",
                    ),
                );
            }
            return;
        };
        for request in requests {
            let (epoch, file_id) = (request.freshness_epoch, request.file_id);
            match client.submit(request) {
                Ok(()) => {}
                Err(LiveFileSubmitError::QueueFull) => {
                    // Retry on a later frame; do not leave a permanent
                    // Loading entry with no queued request behind it.
                    self.hydration.retry_later(epoch, file_id);
                }
                Err(LiveFileSubmitError::Shutdown) => {
                    self.hydration.install_blocked(
                        epoch,
                        file_id,
                        LiveFileBlock::new(
                            reposearch_gui_core::live_file::BlockReason::Other,
                            "the background live-file worker has shut down",
                        ),
                    );
                }
            }
        }
    }

    fn open_in_editor(&mut self, repo_id: i64, rel_path: String, line: usize, column: usize) {
        #[cfg(test)]
        {
            self.editor_requests.push(PendingEditorLaunch {
                repo_id,
                rel_path,
                line,
                column,
            });
        }

        #[cfg(not(test))]
        {
            let line_u32 = u32::try_from(line).unwrap_or(u32::MAX).max(1);
            let column_u32 = u32::try_from(column).unwrap_or(u32::MAX).max(1);
            let Some(catalog) = self.catalog.clone() else {
                self.config_notice = Some("Open in Editor: no catalog is loaded yet.".to_owned());
                return;
            };
            let Some(repo_idx) = catalog.repo_idx_by_id(repo_id) else {
                self.config_notice = Some(format!(
                    "Open in Editor: repository {repo_id} is no longer in the catalog."
                ));
                return;
            };
            let entry = catalog.repo(repo_idx);
            let repo = RepoRecord {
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
            };
            let preset = match EditorPreset::from_gui_config(&self.gui_config) {
                Ok(preset) => preset,
                Err(error) => {
                    self.config_notice = Some(format!("Open in Editor: {error}"));
                    return;
                }
            };
            let config = self.config.clone();
            let result_tx = self.editor_result_tx.clone();
            thread::Builder::new()
                .name("reposearch-editor-launch".to_owned())
                .spawn(move || {
                    let message = match Policy::new(&config) {
                        Ok(policy) => match EditorLauncher::launch(
                            &config, &policy, &repo, &rel_path, line_u32, column_u32, &preset,
                        ) {
                            Ok(_child) => format!(
                                "Open in Editor: launched {preset:?} for {rel_path}:{line_u32}"
                            ),
                            Err(error) => {
                                format!("Open in Editor failed for {rel_path}:{line_u32}: {error}")
                            }
                        },
                        Err(error) => format!("Open in Editor: invalid policy: {error}"),
                    };
                    let _ = result_tx.send(message);
                })
                .ok();
        }
    }
    fn schedule_search(&mut self, ctx: &egui::Context, immediate: bool) {
        let request = self
            .command
            .build_search_request(self.config.max_fallback_scan_bytes);
        let empty = request.query.trim().is_empty();

        self.next_query_gen = self.next_query_gen.saturating_add(1);
        let wrapper = WorkerSearchRequest::new(self.next_query_gen, self.freshness_epoch, request);
        self.reducer.note_submitted(&wrapper);

        if empty {
            self.pending_search = None;
            self.results.reset();
            self.search_generation = self.search_generation.wrapping_add(1);
            return;
        }

        let delay = if immediate {
            Duration::ZERO
        } else {
            debounce_delay(&wrapper.request)
        };
        self.results.pending = true;
        self.results.error = None;

        if delay.is_zero() {
            self.submit_search(wrapper);
        } else {
            self.pending_search = Some(PendingSearch {
                deadline: Instant::now() + delay,
                request: wrapper,
            });
            ctx.request_repaint_after(delay);
        }
    }

    fn submit_search(&mut self, request: WorkerSearchRequest) {
        let Some(client) = &self.search_client else {
            self.results.pending = false;
            self.results.error = Some("search worker is unavailable".to_owned());
            return;
        };
        match client.submit(request) {
            Ok(()) => {}
            Err(error) => {
                self.results.pending = false;
                self.results.error = Some(error.to_string());
            }
        }
    }

    fn tick_pending_search(&mut self, ctx: &egui::Context) {
        let Some(pending) = &self.pending_search else {
            return;
        };
        let now = Instant::now();
        if now >= pending.deadline {
            let pending = self
                .pending_search
                .take()
                .expect("checked pending search above");
            self.submit_search(pending.request);
        } else {
            ctx.request_repaint_after(pending.deadline - now);
        }
    }

    fn drain_worker(&mut self, ctx: &egui::Context) {
        if let Some(receiver) = self.search_events.take() {
            while let Ok(event) = receiver.try_recv() {
                self.accept_search_event(event);
            }
            self.search_events = Some(receiver);
        }

        if let Some(receiver) = self.freshness_events.take() {
            while let Ok(event) = receiver.try_recv() {
                self.accept_freshness_event(ctx, event);
            }
            self.freshness_events = Some(receiver);
        }

        if let Some(receiver) = self.admin_events.take() {
            while let Ok(event) = receiver.try_recv() {
                self.accept_admin_event(event);
            }
            self.admin_events = Some(receiver);
        }

        if let Some(receiver) = self.live_events.take() {
            while let Ok(event) = receiver.try_recv() {
                self.hydration.install_event(&event);
            }
            self.live_events = Some(receiver);
        }

        #[cfg(not(test))]
        while let Ok(message) = self.editor_results.try_recv() {
            self.config_notice = Some(message);
        }
    }

    fn accept_admin_event(&mut self, event: AdminEvent) {
        let refresh = matches!(&event, AdminEvent::RefreshRequested { .. });
        let add_completed = matches!(&event, AdminEvent::AddRepoCompleted { .. });
        let toast = match &event {
            AdminEvent::WriteLockContended {
                action,
                path,
                elapsed,
                ..
            } => Some(Toast::write_lock_contended(
                repo_modal::action_label(*action),
                path,
                *elapsed,
            )),
            AdminEvent::Failed { action, error, .. } => Some(Toast::action_failed(
                repo_modal::action_label(*action),
                &error.to_string(),
            )),
            _ => None,
        };

        self.admin_state.apply(&event);
        if let Some(toast) = toast {
            self.push_toast(toast);
        }
        if refresh {
            if let Some(worker) = &self.worker {
                // Wake the unified freshness monitor; the catalog reload and
                // epoch bump happen on the worker thread (D-07/D-08).
                let _ = worker.repoll();
            }
        }
        if add_completed {
            self.repo_modal.add_path.clear();
            self.repo_modal.alias.clear();
            self.repo_modal.mode = RepoModalMode::Manage;
        }
    }

    fn accept_search_event(&mut self, event: SearchResultEvent) {
        let failure = event.error().map(ToString::to_string);
        if !self.reducer.accept(event) {
            return;
        }

        if let Some(error) = failure {
            self.results.error = Some(error);
            self.results.pending = false;
            return;
        }

        enum Installed {
            Results(GuiSearchResponse, Duration),
            Cleared,
        }

        let installed = match self.reducer.installed() {
            Some(event) => match &event.outcome {
                SearchOutcome::Results(response) => {
                    Installed::Results(response.clone(), event.elapsed)
                }
                SearchOutcome::Cleared => Installed::Cleared,
                SearchOutcome::Failed(_) => return,
            },
            None => return,
        };

        match installed {
            Installed::Results(response, elapsed) => {
                self.results.hits = response.response.hits.clone();
                self.results.summary = Some(HitSummary::from_gui_response(&response));
                self.results.warning = response.response.warning.clone();
                self.results.latency = Some(elapsed);
                self.results.error = None;
                self.results.pending = false;
                self.search_generation = self.search_generation.wrapping_add(1);
                if let Some(selected) = self.selected_file {
                    if !self.results.hits.iter().any(|hit| hit.file_id == selected) {
                        self.selected_file = None;
                    }
                }
            }
            Installed::Cleared => {
                self.results.reset();
                self.selected_file = None;
                self.search_generation = self.search_generation.wrapping_add(1);
            }
        }
    }

    fn accept_freshness_event(&mut self, ctx: &egui::Context, event: FreshnessEvent) {
        if event
            .freshness_epoch()
            .is_some_and(|epoch| self.is_stale_epoch(epoch))
        {
            return;
        }

        // The live-file cache owner applies the same transition (cache purge,
        // policy replacement, identity change) off the UI thread before any
        // new-generation requests are served (D-06/D-08, FT-34).
        if let Some(worker) = &self.live_files {
            let _ = worker.apply_freshness_event(&event);
        }

        match event {
            FreshnessEvent::Unchanged => {}
            FreshnessEvent::ConfigUpdated {
                config_generation,
                config,
                ..
            } => {
                self.config_generation = config_generation;
                self.config = config;
                self.hydration.advance_config_generation(config_generation);
            }
            FreshnessEvent::DataUpdated {
                freshness_epoch,
                catalog,
                ..
            } => {
                self.ever_ready = true;
                self.install_catalog(ctx, catalog, freshness_epoch);
            }
            FreshnessEvent::IdentityChanged {
                freshness_epoch,
                db_dev,
                db_ino,
                catalog,
                ..
            } => {
                self.ever_ready = true;
                self.db_identity = Some((db_dev, db_ino));
                self.db_state = DbState::Ready;
                self.install_catalog(ctx, catalog, freshness_epoch);
            }
            FreshnessEvent::Missing { freshness_epoch } => {
                self.db_identity = None;
                self.advance_freshness_epoch(freshness_epoch);
                self.db_state = if self.ever_ready {
                    DbState::Missing { freshness_epoch }
                } else {
                    // FT-50: a data directory that has never held an index
                    // is an uninitialized workspace, not a lost database.
                    DbState::Uninitialized { freshness_epoch }
                };
                self.clear_workspace_state();
            }
            FreshnessEvent::SchemaMismatch {
                freshness_epoch,
                message,
            } => {
                self.db_identity = None;
                self.advance_freshness_epoch(freshness_epoch);
                self.db_state = schema_fault_state(freshness_epoch, message);
                self.clear_workspace_state();
            }
            FreshnessEvent::Corrupted {
                freshness_epoch,
                message,
            } => {
                self.db_identity = None;
                self.advance_freshness_epoch(freshness_epoch);
                self.db_state = DbState::Corrupted {
                    freshness_epoch,
                    message,
                };
                self.clear_workspace_state();
            }
        }
    }

    fn is_stale_epoch(&self, freshness_epoch: u64) -> bool {
        freshness_epoch < self.freshness_epoch
    }

    fn advance_freshness_epoch(&mut self, freshness_epoch: u64) {
        if freshness_epoch > self.freshness_epoch {
            self.freshness_epoch = freshness_epoch;
            self.reducer.advance_freshness_epoch(freshness_epoch);
            // Reused file ids across a rebuilt index must never serve cached
            // content from the prior epoch (D-06, FT-10).
            self.hydration.advance_freshness_epoch(freshness_epoch);
        }
    }

    fn clear_workspace_state(&mut self) {
        // FT-49: a database fault clears catalog-derived state, but unrelated
        // UI state (query text, selected file id, pane sizes) is preserved so
        // automatic recovery does not disturb the user's layout/selection.
        self.catalog = None;
        self.pending_search = None;
        self.results.reset();
        self.hydration.clear();
        self.search_generation = self.search_generation.wrapping_add(1);
    }

    fn install_catalog(
        &mut self,
        ctx: &egui::Context,
        catalog: Arc<CatalogSnapshot>,
        freshness_epoch: u64,
    ) {
        let epoch_changed = freshness_epoch > self.freshness_epoch;
        self.ever_ready = true;
        self.advance_freshness_epoch(freshness_epoch);
        self.freshness_epoch = self.freshness_epoch.max(freshness_epoch);
        let has_reposearch = catalog.repos.iter().any(|repo| repo.name == "reposearch");
        let fallback_word = catalog
            .files
            .first()
            .and_then(|file| {
                catalog
                    .file_path(file)
                    .rsplit('/')
                    .next()
                    .and_then(|name| name.split('.').next())
            })
            .filter(|word| word.len() >= 3)
            .map(ToOwned::to_owned);
        self.tour
            .configure_for_catalog(has_reposearch, fallback_word.as_deref());
        self.catalog = Some(catalog);
        self.db_state = DbState::Ready;
        if let RepoFilter::Repo(repo_id) = self.command.repo_filter {
            let still_present = self
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.repos.iter().any(|repo| repo.repo_id == repo_id));
            if !still_present {
                self.command.repo_filter = RepoFilter::All;
            }
        }

        if epoch_changed && !self.command.query.trim().is_empty() {
            // Re-issue the active query under the new epoch (D-08).
            self.schedule_search(ctx, true);
        }
    }

    fn persist_preferences(&mut self) {
        if !self.persistence_enabled || !self.preferences_dirty {
            return;
        }
        self.preferences_dirty = false;
        self.gui_config.view_mode = self.view.to_gui_config();
        self.gui_config.theme = self.theme.to_gui_config();
        if let Err(error) = gui_config::save(&self.data_dir, &self.gui_config) {
            self.config_notice = Some(format!("Could not save gui.toml: {error}"));
        }
    }

    fn complete_first_frame(&mut self, ctx: &egui::Context) {
        if self.first_frame_completed {
            return;
        }
        self.first_frame_completed = true;

        if self.exit_after_first_frame {
            let millis = self.started_at.elapsed().as_secs_f64() * 1000.0;
            println!("startup-to-first-frame-ms: {millis:.2}");
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    #[cfg(test)]
    fn for_test() -> Self {
        let mut state = Self::new(AppOptions {
            data_dir: std::env::temp_dir().join("reposearch-gui-s14-headless"),
            exit_after_first_frame: false,
            start_tour: false,
            started_at: Instant::now(),
        });
        state.persistence_enabled = false;
        state
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        self.persist_preferences();
        // Stop the bridge first so it cannot request repaints while the workers
        // are shutting down.
        self.bridge = None;
        self.live_files = None;
        self.worker = None;
        self.admin = None;
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicU64, AtomicUsize, Ordering},
            Arc,
        },
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect, Vec2};
    use reposearch::db::{lock::WriterLock, Db};
    use reposearch_gui_core::config::PaneSizes;

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            let path = std::env::temp_dir().join(format!(
                "reposearch-gui-s17-{label}-{}-{nanos}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create test directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn raw_input(time: f64, events: Vec<Event>) -> RawInput {
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            time: Some(time),
            events,
            focused: true,
            ..Default::default()
        }
    }

    fn run_frame(ctx: &egui::Context, app: &mut AppState, input: RawInput) {
        ctx.run_ui(input, |ui| app.show(ui))
            .drop_without_applying_deltas();
    }

    fn key_event(key: Key, modifiers: Modifiers) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    fn wait_for_admin<F>(ctx: &egui::Context, app: &mut AppState, mut predicate: F)
    where
        F: FnMut(&AdminUiState) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !predicate(&app.admin_state) {
            app.drain_worker(ctx);
            assert!(
                Instant::now() < deadline,
                "timed out waiting for admin state: {:?}",
                app.admin_state
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn idle_app_requests_zero_repaints() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        let repaints = Arc::new(AtomicUsize::new(0));

        {
            let repaints = Arc::clone(&repaints);
            ctx.set_repaint_observer(move |_| {
                repaints.fetch_add(1, Ordering::SeqCst);
            });
        }

        // Warm up fonts/layout. The query field intentionally keeps focus on
        // the first frame (PS-12); the steady caret must not schedule repaints.
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        assert!(ctx.memory(|memory| memory.has_focus(command_bar::query_field_id())));
        run_frame(&ctx, &mut app, raw_input(0.1, Vec::new()));

        repaints.store(0, Ordering::SeqCst);
        for step in 0..30 {
            run_frame(
                &ctx,
                &mut app,
                raw_input(0.2 + f64::from(step) * 0.1, Vec::new()),
            );
        }

        assert_eq!(
            repaints.load(Ordering::SeqCst),
            0,
            "an idle app with no focus animation and no pending search must not request repaints"
        );
    }

    #[test]
    fn command_shortcuts_focus_and_switch_views_without_stealing_typing() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();

        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        assert_eq!(app.view, ViewKind::Split);

        // Cmd/Ctrl+K focuses the query field.
        run_frame(
            &ctx,
            &mut app,
            raw_input(0.1, vec![key_event(Key::K, Modifiers::COMMAND)]),
        );
        assert!(
            ctx.memory(|memory| memory.has_focus(command_bar::query_field_id())),
            "Cmd/Ctrl+K must focus the query field"
        );

        // Ordinary text events reach the focused TextEdit untouched.
        run_frame(
            &ctx,
            &mut app,
            raw_input(0.2, vec![Event::Text("fn main".to_owned())]),
        );
        assert_eq!(app.command.query, "fn main");
        assert_eq!(app.view, ViewKind::Split);

        // Modified view shortcuts still work while typing.
        run_frame(
            &ctx,
            &mut app,
            raw_input(0.3, vec![key_event(Key::Num2, Modifiers::COMMAND)]),
        );
        assert_eq!(app.view, ViewKind::Tree);

        run_frame(
            &ctx,
            &mut app,
            raw_input(0.4, vec![key_event(Key::M, Modifiers::COMMAND)]),
        );
        assert_eq!(app.view, ViewKind::Map);

        run_frame(
            &ctx,
            &mut app,
            raw_input(0.5, vec![key_event(Key::Num1, Modifiers::COMMAND)]),
        );
        assert_eq!(app.view, ViewKind::Split);

        // A plain letter while focused appends text and never switches views.
        run_frame(
            &ctx,
            &mut app,
            raw_input(
                0.6,
                vec![
                    key_event(Key::M, Modifiers::NONE),
                    Event::Text("m".to_owned()),
                ],
            ),
        );
        assert_eq!(app.command.query, "fn mainm");
        assert_eq!(app.view, ViewKind::Split);
    }

    #[test]
    fn uninitialized_database_renders_actionable_init_banner() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.accept_freshness_event(&ctx, FreshnessEvent::Missing { freshness_epoch: 1 });

        assert!(
            matches!(app.db_state, DbState::Uninitialized { .. }),
            "a data directory that never held an index is uninitialized, got {:?}",
            app.db_state
        );
        let banner = app
            .db_state
            .banner_text(&app.data_dir)
            .expect("uninitialized DB must produce a banner");
        assert!(banner.body.contains("reposearch init"));
        assert!(banner.body.contains("automatically"));
        assert_eq!(banner.tone, BannerTone::Warning);
        assert!(banner.command.is_some());

        // Rendering the banner must not panic.
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));

        // FT-50/FT-49: running `reposearch init` externally makes the banner
        // clear on its own once the valid database is observed.
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::IdentityChanged {
                freshness_epoch: 2,
                db_dev: 1,
                db_ino: 2,
                data_version: 3,
                catalog: Arc::new(CatalogSnapshot::empty()),
            },
        );
        assert!(app.db_state.is_ready());
        assert!(app.db_state.banner_text(&app.data_dir).is_none());
    }

    #[test]
    fn uninitialized_database_file_maps_to_uninitialized_banner() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::SchemaMismatch {
                freshness_epoch: 1,
                message: "/tmp/index.db exists but has no initialized schema (user_version 0); \
                          run `reposearch init`"
                    .to_owned(),
            },
        );
        assert!(matches!(app.db_state, DbState::Uninitialized { .. }));
    }

    #[test]
    fn database_recovery_preserves_query_selection_and_pane_sizes() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::IdentityChanged {
                freshness_epoch: 1,
                db_dev: 1,
                db_ino: 2,
                data_version: 3,
                catalog: Arc::new(CatalogSnapshot::empty()),
            },
        );
        assert!(app.db_state.is_ready());

        app.command.query = "needle".to_owned();
        app.selected_file = Some(42);
        app.gui_config.pane_sizes.tree = 0.31;
        app.gui_config.pane_sizes.matches = 0.33;
        app.gui_config.pane_sizes.preview = 0.36;
        let pane_sizes = app.gui_config.pane_sizes;

        // FT-49: deleting/replacing the database mid-session.
        app.accept_freshness_event(&ctx, FreshnessEvent::Missing { freshness_epoch: 2 });
        assert!(
            matches!(app.db_state, DbState::Missing { .. }),
            "a database lost after it was ready must use the Missing banner, got {:?}",
            app.db_state
        );
        assert!(app.catalog.is_none());
        assert_eq!(app.command.query, "needle");
        assert_eq!(app.selected_file, Some(42));
        assert_eq!(app.gui_config.pane_sizes, pane_sizes);

        let banner = app
            .db_state
            .banner_text(&app.data_dir)
            .expect("missing database banner");
        assert!(banner.body.contains("Restore a backup"));
        assert!(banner.body.contains("automatically"));
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        assert!(app.catalog.is_none());

        // The replacement database is observed: recovery is automatic and the
        // unrelated UI state survives.
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::IdentityChanged {
                freshness_epoch: 3,
                db_dev: 4,
                db_ino: 5,
                data_version: 6,
                catalog: Arc::new(CatalogSnapshot::empty()),
            },
        );
        assert!(app.db_state.is_ready());
        assert!(app.catalog.is_some());
        assert!(app.db_state.banner_text(&app.data_dir).is_none());
        assert_eq!(app.command.query, "needle");
        assert_eq!(app.selected_file, Some(42));
        assert_eq!(app.gui_config.pane_sizes, pane_sizes);
        assert_eq!(app.freshness_epoch, 3);
    }

    #[test]
    fn schema_and_corruption_events_render_distinct_banners() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();

        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::SchemaMismatch {
                freshness_epoch: 1,
                message: "index database schema version 9 is newer than supported version 1"
                    .to_owned(),
            },
        );
        assert!(matches!(app.db_state, DbState::SchemaMismatch { .. }));
        let schema_banner = app.db_state.banner_text(&app.data_dir).unwrap();

        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::Corrupted {
                freshness_epoch: 2,
                message: "index database integrity check failed".to_owned(),
            },
        );
        assert!(matches!(app.db_state, DbState::Corrupted { .. }));
        let corrupt_banner = app.db_state.banner_text(&app.data_dir).unwrap();

        assert_ne!(schema_banner.title, corrupt_banner.title);
        assert!(schema_banner.body.contains("Back up"));
        assert!(corrupt_banner
            .body
            .contains("Back up the entire data directory"));
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
    }

    #[test]
    fn identity_event_installs_catalog_and_ready_state() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::IdentityChanged {
                freshness_epoch: 7,
                db_dev: 1,
                db_ino: 2,
                data_version: 3,
                catalog: Arc::new(CatalogSnapshot::empty()),
            },
        );

        assert!(app.db_state.is_ready());
        assert!(app.catalog.is_some());
        assert_eq!(app.freshness_epoch, 7);
    }

    #[test]
    fn attached_worker_surfaces_uninitialized_db_banner() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        app.data_dir = std::env::temp_dir().join(format!(
            "reposearch-gui-s17-missing-{}-{nonce}",
            std::process::id()
        ));
        assert!(!app.data_dir.exists());

        app.attach_worker(&ctx);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !matches!(app.db_state, DbState::Uninitialized { .. }) {
            app.drain_worker(&ctx);
            assert!(
                Instant::now() < deadline,
                "worker did not report an uninitialized database: {:?}",
                app.db_state
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(app
            .db_state
            .banner_text(&app.data_dir)
            .expect("uninitialized database banner")
            .body
            .contains("reposearch init"));
    }

    #[test]
    fn stale_freshness_event_cannot_downgrade_newer_state() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.accept_freshness_event(
            &ctx,
            FreshnessEvent::IdentityChanged {
                freshness_epoch: 5,
                db_dev: 1,
                db_ino: 2,
                data_version: 3,
                catalog: Arc::new(CatalogSnapshot::empty()),
            },
        );
        assert!(app.db_state.is_ready());
        assert_eq!(app.freshness_epoch, 5);

        // An out-of-order older event must be discarded, not installed.
        app.accept_freshness_event(&ctx, FreshnessEvent::Missing { freshness_epoch: 4 });
        assert!(app.db_state.is_ready());
        assert!(app.catalog.is_some());
        assert_eq!(app.freshness_epoch, 5);
    }

    #[test]
    fn tree_view_is_wired_and_idle_requests_zero_repaints() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.view = ViewKind::Tree;

        let repaints = Arc::new(AtomicUsize::new(0));
        {
            let repaints = Arc::clone(&repaints);
            ctx.set_repaint_observer(move |_| {
                repaints.fetch_add(1, Ordering::SeqCst);
            });
        }

        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        run_frame(&ctx, &mut app, raw_input(0.1, Vec::new()));
        repaints.store(0, Ordering::SeqCst);
        for step in 0..20 {
            run_frame(
                &ctx,
                &mut app,
                raw_input(0.2 + f64::from(step) * 0.1, Vec::new()),
            );
        }
        assert_eq!(
            repaints.load(Ordering::SeqCst),
            0,
            "the wired tree canvas must not schedule repaints while idle"
        );
    }

    #[test]
    fn first_frame_renders_command_bar_without_a_catalog() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        assert!(app.catalog.is_none());
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        assert!(app.db_state.banner_text(&app.data_dir).is_none());
    }

    #[derive(Debug)]
    struct TestDroppedFile {
        path: PathBuf,
    }

    impl egui::DroppedFile for TestDroppedFile {
        fn path(&self) -> &Path {
            &self.path
        }

        fn bytes(&self) -> Result<Vec<u8>, String> {
            Err("test drops never expose file bytes".to_owned())
        }
    }

    #[test]
    fn dropped_folder_opens_add_repo_modal_with_path() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        let temp = TempDir::new("drop");
        let folder = temp.path().join("dropped-repo");
        fs::create_dir_all(&folder).expect("create dropped repository folder");

        let mut input = raw_input(0.0, Vec::new());
        input.dropped_files = vec![Arc::new(TestDroppedFile {
            path: folder.clone(),
        })];
        run_frame(&ctx, &mut app, input);

        assert!(app.repo_modal.open, "dropping a folder opens the manager");
        assert_eq!(app.repo_modal.mode, RepoModalMode::Add);
        assert_eq!(app.repo_modal.add_path, folder.display().to_string());
        assert!(app.repo_modal.validation_error.is_none());
    }

    #[test]
    fn write_lock_contention_surfaces_dismissible_non_blocking_toast() {
        let ctx = egui::Context::default();
        let temp = TempDir::new("lock");
        let data_dir = temp.path().join("data");
        Db::initialize(&data_dir).expect("initialize test database");
        let held = WriterLock::try_acquire(&data_dir).expect("hold writer lock");

        let mut app = AppState::for_test();
        app.data_dir = data_dir;
        app.attach_admin_for_test();
        app.handle_repo_actions(vec![RepoModalAction::ReindexAll]);

        wait_for_admin(&ctx, &mut app, |state| {
            state
                .error
                .as_deref()
                .is_some_and(|error| error.contains("index.lock"))
        });
        let toast = app.toast.as_ref().expect("lock contention toast");
        assert_eq!(toast.title, "Index is locked");
        assert!(toast.body.contains("index.lock"));
        assert!(toast.body.contains("Search and browsing keep working"));
        assert!(!app.admin_state.busy);

        // Non-blocking: ordinary query typing still reaches the command bar
        // while the toast is visible, and the toast stays until dismissed.
        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        run_frame(
            &ctx,
            &mut app,
            raw_input(0.1, vec![Event::Text("needle".to_owned())]),
        );
        assert_eq!(app.command.query, "needle");
        assert!(app.toast.is_some());
        run_frame(&ctx, &mut app, raw_input(0.2, Vec::new()));

        app.dismiss_toast();
        assert!(app.toast.is_none());
        drop(held);
    }

    #[test]
    fn repo_modal_actions_drive_admin_worker_progress_and_reports() {
        let ctx = egui::Context::default();
        let temp = TempDir::new("admin");
        let data_dir = temp.path().join("data");
        Db::initialize(&data_dir).expect("initialize test database");
        let repo_root = temp.path().join("alpha");
        fs::create_dir_all(repo_root.join("src")).expect("create repository tree");
        fs::write(
            repo_root.join("src/lib.rs"),
            "pub fn alpha_needle() -> u8 { 1 }\n",
        )
        .expect("write repository file");

        let mut app = AppState::for_test();
        app.data_dir = data_dir;
        app.attach_admin_for_test();

        app.handle_repo_actions(vec![RepoModalAction::AddRepo {
            path: repo_root,
            alias: Some("alpha".to_owned()),
        }]);
        wait_for_admin(&ctx, &mut app, |state| {
            !state.busy && (state.notice.is_some() || state.error.is_some())
        });
        assert!(
            app.admin_state.error.is_none(),
            "add failed: {:?}",
            app.admin_state.error
        );
        assert!(app
            .admin_state
            .notice
            .as_deref()
            .is_some_and(|notice| notice.contains("Added repository alpha")));
        assert_eq!(app.admin_state.completed_repos, 1);
        assert_eq!(app.admin_state.total_repos, 1);
        assert!(app
            .admin_state
            .recent_reports
            .iter()
            .any(|report| report.contains("alpha") && report.contains("1 scanned")));

        app.handle_repo_actions(vec![RepoModalAction::ReindexRepo {
            target: "alpha".to_owned(),
        }]);
        wait_for_admin(&ctx, &mut app, |state| {
            !state.busy
                && state
                    .notice
                    .as_deref()
                    .is_some_and(|notice| notice.contains("Reindex finished"))
        });
        assert!(app.admin_state.error.is_none());
        assert_eq!(app.admin_state.completed_repos, 1);
        assert_eq!(app.admin_state.total_repos, 1);

        app.handle_repo_actions(vec![RepoModalAction::ReindexAll]);
        wait_for_admin(&ctx, &mut app, |state| {
            !state.busy
                && state
                    .notice
                    .as_deref()
                    .is_some_and(|notice| notice.contains("Reindex finished"))
        });
        assert!(app.admin_state.error.is_none());
        assert_eq!(app.admin_state.completed_repos, 1);
        assert_eq!(app.admin_state.total_repos, 1);

        app.handle_repo_actions(vec![RepoModalAction::RemoveRepo {
            target: "alpha".to_owned(),
        }]);
        wait_for_admin(&ctx, &mut app, |state| {
            !state.busy
                && state
                    .notice
                    .as_deref()
                    .is_some_and(|notice| notice.contains("Removed repository alpha"))
        });
        assert!(app.admin_state.error.is_none());
    }

    #[test]
    fn idle_modal_and_toast_do_not_request_repaints() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.repo_modal.open_manage();
        app.push_toast(Toast {
            title: "Index is locked".to_owned(),
            body: "Search and browsing keep working.".to_owned(),
            tone: BannerTone::Warning,
        });

        let repaints = Arc::new(AtomicUsize::new(0));
        {
            let repaints = Arc::clone(&repaints);
            ctx.set_repaint_observer(move |_| {
                repaints.fetch_add(1, Ordering::SeqCst);
            });
        }

        run_frame(&ctx, &mut app, raw_input(0.0, Vec::new()));
        run_frame(&ctx, &mut app, raw_input(0.1, Vec::new()));
        repaints.store(0, Ordering::SeqCst);
        for step in 0..20 {
            run_frame(
                &ctx,
                &mut app,
                raw_input(0.2 + f64::from(step) * 0.1, Vec::new()),
            );
        }
        assert_eq!(
            repaints.load(Ordering::SeqCst),
            0,
            "an open non-animated manager window and toast must not schedule repaints"
        );
    }

    #[test]
    fn scope_path_action_updates_filters_and_reissues_under_current_epoch() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.command.query = "needle".to_owned();
        let before = app.next_query_gen;

        app.handle_view_actions(
            &ctx,
            vec![ViewAction::ScopePath {
                repo_id: Some(42),
                path_glob: Some("src/ui/**".to_owned()),
            }],
        );

        assert_eq!(app.command.repo_filter, RepoFilter::Repo(42));
        assert_eq!(app.command.path_glob, "src/ui/**");
        assert!(app.next_query_gen > before, "scoping must re-issue search");
    }

    #[test]
    fn pane_size_action_persists_validated_fractions() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        let sizes = PaneSizes {
            tree: 0.4,
            matches: 0.3,
            preview: 0.3,
        };
        app.handle_view_actions(&ctx, vec![ViewAction::PaneSizesChanged(sizes)]);
        assert_eq!(app.gui_config.pane_sizes, sizes);
        assert!(app.preferences_dirty);

        // Invalid fractions are ignored rather than persisted.
        app.handle_view_actions(
            &ctx,
            vec![ViewAction::PaneSizesChanged(PaneSizes {
                tree: 2.0,
                matches: 0.0,
                preview: -1.0,
            })],
        );
        assert_eq!(app.gui_config.pane_sizes, sizes);
    }

    #[test]
    fn editor_action_is_wired_to_the_launcher_request() {
        let ctx = egui::Context::default();
        let mut app = AppState::for_test();
        app.handle_view_actions(
            &ctx,
            vec![ViewAction::OpenInEditor {
                repo_id: 7,
                rel_path: "src/main.rs".to_owned(),
                line: 12,
                column: 3,
            }],
        );
        assert_eq!(
            app.editor_requests,
            vec![PendingEditorLaunch {
                repo_id: 7,
                rel_path: "src/main.rs".to_owned(),
                line: 12,
                column: 3,
            }]
        );
    }

    #[test]
    fn search_install_advances_the_split_view_generation() {
        let mut app = AppState::for_test();
        let before = app.search_generation;
        app.reducer.note_submitted(&WorkerSearchRequest::new(
            1,
            0,
            reposearch::search::SearchRequest::default(),
        ));
        app.accept_search_event(SearchResultEvent {
            query_gen: 1,
            freshness_epoch: 0,
            outcome: SearchOutcome::Cleared,
            elapsed: Duration::ZERO,
        });
        assert!(app.search_generation > before);
        assert!(app.results.hits.is_empty());
    }
}
