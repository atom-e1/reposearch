//! Repository management modal (SPEC D-07/D-10, STORIES S-17).
//!
//! `+ Add Repo` is deliberately an in-app path-entry form: directory
//! autocomplete is built on `std::fs` directory listing, and folders can also
//! be dragged in through native [`egui::DroppedFile`] events. No native
//! folder-picker dependency is used (D-10 explicitly bans `rfd`, whose Linux
//! backend pulls in `zbus`/`async-io`/`socket2`).
//!
//! Every mutation is submitted to the background
//! [`AdminWorker`](reposearch_gui_core::worker::AdminWorker); this module never
//! opens SQLite, takes `index.lock`, or indexes anything on the UI thread.
//! Progress is surfaced per repository: `completed_repos/total_repos`, the
//! active repository name, and a compact `IndexReport` summary.
//!
//! The manager is a floating window rather than an input-blocking modal so
//! search and browsing remain usable while an add/remove/reindex action runs.

use std::{
    fs,
    path::{Path, PathBuf},
};

use egui::{Align, Button, Frame, Layout, Margin, RichText, Stroke, TextEdit, Ui};
use reposearch::indexer::IndexReport;
use reposearch_gui_core::{
    catalog::RepoEntry,
    worker::{AdminActionKind, AdminEvent},
};

use crate::theme::Palette;

/// Maximum number of directory autocomplete rows rendered at once.
const MAX_SUGGESTIONS: usize = 8;

/// Maximum number of per-repository report summaries retained in the modal.
const MAX_REPORT_HISTORY: usize = 8;

/// Which tab of the repository manager is active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RepoModalMode {
    /// List registered repositories with reindex/remove controls.
    #[default]
    Manage,
    /// Enter (or drop) a folder to register and index.
    Add,
}

/// Stable id of the add-repository path field (used by tests and focus).
pub fn path_field_id() -> egui::Id {
    egui::Id::unique("reposearch-add-repo-path")
}

/// Editable repository-manager state owned by [`crate::app::AppState`].
#[derive(Debug, Clone)]
pub struct RepoModalState {
    /// Whether the floating repository window is visible.
    pub open: bool,
    /// Active tab.
    pub mode: RepoModalMode,
    /// Folder path being entered in the add form.
    pub add_path: String,
    /// Optional explicit repository name.
    pub alias: String,
    /// Repository name awaiting an inline remove confirmation.
    pub confirm_remove: Option<String>,
    /// Inline validation failure for the add form.
    pub validation_error: Option<String>,
    /// Folder currently hovered during a drag-and-drop gesture.
    pub hovered_path: Option<PathBuf>,
    /// Requests focus on the path field on the next paint.
    focus_path: bool,
}

impl Default for RepoModalState {
    fn default() -> Self {
        Self {
            open: false,
            mode: RepoModalMode::Manage,
            add_path: String::new(),
            alias: String::new(),
            confirm_remove: None,
            validation_error: None,
            hovered_path: None,
            focus_path: false,
        }
    }
}

impl RepoModalState {
    /// Opens the registered-repositories tab.
    pub fn open_manage(&mut self) {
        self.open = true;
        self.mode = RepoModalMode::Manage;
        self.confirm_remove = None;
        self.validation_error = None;
    }

    /// Opens the add-repository tab with the path field focused.
    pub fn open_add(&mut self) {
        self.open = true;
        self.mode = RepoModalMode::Add;
        self.confirm_remove = None;
        self.validation_error = None;
        self.focus_path = true;
    }

    /// Accepts a folder from a native drag-and-drop gesture.
    ///
    /// A dropped file is not a valid repository root; the form opens with an
    /// actionable inline error instead of silently indexing a file.
    pub fn intake_path(&mut self, path: &Path) {
        self.open = true;
        self.mode = RepoModalMode::Add;
        self.add_path = path.display().to_string();
        self.confirm_remove = None;
        if path.is_dir() {
            self.validation_error = None;
        } else {
            self.validation_error = Some("Drop a folder, not a file.".to_owned());
        }
        self.focus_path = false;
    }

    /// Validates the add-form path without opening SQLite or the writer lock.
    fn validated_add_path(&self) -> Result<PathBuf, String> {
        let trimmed = self.add_path.trim();
        if trimmed.is_empty() {
            return Err("Enter a repository folder path first.".to_owned());
        }
        let path = expand_tilde(trimmed);
        match fs::metadata(&path) {
            Ok(metadata) if metadata.is_dir() => Ok(path),
            Ok(_) => Err(format!("{} is a file, not a folder.", path.display())),
            Err(error) => Err(format!(
                "{} is not a readable folder: {error}",
                path.display()
            )),
        }
    }
}

/// One requested repository mutation, produced by the modal and submitted by
/// the application to [`reposearch_gui_core::worker::AdminWorker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepoModalAction {
    /// Register and initially index a folder.
    AddRepo {
        /// Repository root folder.
        path: PathBuf,
        /// Optional explicit repository name.
        alias: Option<String>,
    },
    /// Remove a registered repository by name.
    RemoveRepo {
        /// Registered repository name.
        target: String,
    },
    /// Reindex exactly one registered repository.
    ReindexRepo {
        /// Registered repository name.
        target: String,
    },
    /// Reindex every registered repository.
    ReindexAll,
}

/// UI-side progress state for the `AdminWorker`.
///
/// The worker serializes actions; this state mirrors the newest lifecycle
/// event so the command bar and modal can show truthful per-repository
/// progress without polling the filesystem.
#[derive(Debug, Clone, Default)]
pub struct AdminUiState {
    /// An action is running.
    pub busy: bool,
    /// Newest action classification.
    pub action: Option<AdminActionKind>,
    /// Correlation id of the newest action.
    pub request_id: Option<u64>,
    /// Repositories processed (successes plus failures).
    pub completed_repos: usize,
    /// Repositories selected for the action.
    pub total_repos: usize,
    /// Repository just processed.
    pub active_repo: String,
    /// Most recent successful `IndexReport`.
    pub last_report: Option<IndexReport>,
    /// Compact summaries of recently completed repositories, newest last.
    pub recent_reports: Vec<String>,
    /// Per-repository failures, newest last.
    pub failures: Vec<String>,
    /// Last successful completion message.
    pub notice: Option<String>,
    /// Last structured action error.
    pub error: Option<String>,
}

impl AdminUiState {
    /// Records a submission before the worker's `ActionStarted` arrives so the
    /// UI immediately shows a busy state.
    pub fn mark_submitted(&mut self, request_id: u64, action: AdminActionKind) {
        self.busy = true;
        self.action = Some(action);
        self.request_id = Some(request_id);
        self.completed_repos = 0;
        self.total_repos = 0;
        self.active_repo.clear();
        self.last_report = None;
        self.recent_reports.clear();
        self.failures.clear();
        self.notice = None;
        self.error = None;
    }

    /// Applies one worker lifecycle/progress event.
    pub fn apply(&mut self, event: &AdminEvent) {
        match event {
            AdminEvent::ActionStarted { request_id, action } => {
                self.busy = true;
                self.action = Some(*action);
                self.request_id = Some(*request_id);
                self.completed_repos = 0;
                self.total_repos = 0;
                self.active_repo.clear();
                self.last_report = None;
                self.recent_reports.clear();
                self.failures.clear();
                self.notice = None;
                self.error = None;
            }
            AdminEvent::WriteLockContended {
                request_id, action, ..
            } => {
                self.busy = false;
                self.action = Some(*action);
                self.request_id = Some(*request_id);
                self.error = Some(
                    "Another reposearch writer holds index.lock; the action did not start."
                        .to_owned(),
                );
            }
            AdminEvent::RepoProgress {
                request_id,
                completed_repos,
                total_repos,
                active_repo,
                report,
            } => {
                self.request_id = Some(*request_id);
                self.completed_repos = *completed_repos;
                self.total_repos = *total_repos;
                self.active_repo = active_repo.clone();
                self.last_report = Some(report.clone());
                self.recent_reports.push(Self::report_summary(report));
                if self.recent_reports.len() > MAX_REPORT_HISTORY {
                    self.recent_reports.remove(0);
                }
            }
            AdminEvent::RepoFailed {
                request_id,
                completed_repos,
                total_repos,
                active_repo,
                error,
            } => {
                self.request_id = Some(*request_id);
                self.completed_repos = *completed_repos;
                self.total_repos = *total_repos;
                self.active_repo = active_repo.clone();
                self.failures.push(format!("{active_repo}: {error}"));
                if self.failures.len() > MAX_REPORT_HISTORY {
                    self.failures.remove(0);
                }
            }
            AdminEvent::AddRepoCompleted { request_id, repo } => {
                self.busy = false;
                self.request_id = Some(*request_id);
                self.notice = Some(format!(
                    "Added repository {} at {}.",
                    repo.name,
                    repo.root_path.display()
                ));
            }
            AdminEvent::RemoveRepoCompleted {
                request_id,
                removal,
            } => {
                self.busy = false;
                self.request_id = Some(*request_id);
                self.notice = Some(match removal {
                    Some(removal) => format!(
                        "Removed repository {} ({} file rows deleted).",
                        removal.repo.name, removal.files_deleted
                    ),
                    None => "No registered repository matched that name.".to_owned(),
                });
            }
            AdminEvent::ReindexCompleted {
                request_id,
                reports,
                failures,
                completed_repos,
                total_repos,
                ..
            } => {
                self.busy = false;
                self.request_id = Some(*request_id);
                self.completed_repos = *completed_repos;
                self.total_repos = *total_repos;
                self.notice = Some(format!(
                    "Reindex finished: {completed_repos}/{total_repos} repositories, {} report(s), {} failure(s).",
                    reports.len(),
                    failures.len()
                ));
            }
            AdminEvent::RefreshRequested { .. } => {}
            AdminEvent::Failed {
                request_id, error, ..
            } => {
                self.busy = false;
                self.request_id = Some(*request_id);
                self.error = Some(error.to_string());
            }
        }
    }

    /// One-line progress text for the command bar and modal.
    ///
    /// Only allocated while an action is actually running, so an idle window
    /// allocates nothing for this surface (FT-46).
    pub fn progress_label(&self) -> Option<String> {
        if !self.busy {
            return None;
        }
        let action = self.action.map(action_label).unwrap_or("Repository action");
        if self.total_repos == 0 {
            return Some(format!("{action}…"));
        }
        if self.active_repo.is_empty() {
            Some(format!(
                "{action} · {}/{}",
                self.completed_repos, self.total_repos
            ))
        } else {
            Some(format!(
                "{action} · {}/{} · {}",
                self.completed_repos, self.total_repos, self.active_repo
            ))
        }
    }

    /// Compact, truthful summary of one repository's `IndexReport`.
    pub fn report_summary(report: &IndexReport) -> String {
        format!(
            "{} [{}]: {} scanned · {} changed · {} pruned · {} skipped · {} errors",
            report.repo_name,
            report.status.as_str(),
            report.files_scanned,
            report.files_changed,
            report.files_pruned,
            report.files_skipped,
            report.traversal_errors
        )
    }
}

/// Human-readable action label used by progress text and toasts.
pub fn action_label(action: AdminActionKind) -> &'static str {
    match action {
        AdminActionKind::AddRepo => "Adding repository",
        AdminActionKind::RemoveRepo => "Removing repository",
        AdminActionKind::ReindexRepo => "Reindexing repository",
        AdminActionKind::ReindexAll => "Reindexing all repositories",
    }
}

/// Read-only state made available to the repository window.
pub struct RepoModalView<'a> {
    /// Active design tokens.
    pub palette: &'a Palette,
    /// Registered repositories from the current catalog snapshot.
    pub repos: &'a [RepoEntry],
    /// Latest admin-worker progress.
    pub admin: &'a AdminUiState,
    /// Whether the admin worker is running.
    pub admin_available: bool,
    /// Whether a usable read-only index is open.
    pub db_ready: bool,
}

/// Paints the repository manager when open and returns requested mutations.
pub fn show(
    ctx: &egui::Context,
    state: &mut RepoModalState,
    view: &RepoModalView<'_>,
) -> Vec<RepoModalAction> {
    if !state.open {
        return Vec::new();
    }

    let palette = view.palette;
    let mut actions = Vec::new();
    let mut open = true;

    egui::Window::new("Manage repositories")
        .id(egui::Id::unique("reposearch-repo-modal"))
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_width(640.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut state.mode,
                    RepoModalMode::Manage,
                    "Registered repositories",
                );
                ui.selectable_value(&mut state.mode, RepoModalMode::Add, "+ Add repository");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !view.admin_available {
                        ui.label(
                            RichText::new("repository worker unavailable")
                                .size(10.5)
                                .color(palette.danger),
                        );
                    }
                });
            });
            ui.separator();

            match state.mode {
                RepoModalMode::Manage => manage_tab(ui, state, view, &mut actions),
                RepoModalMode::Add => add_tab(ui, state, view, &mut actions),
            }

            ui.separator();
            progress_panel(ui, view.admin, palette);
        });

    if !open {
        state.open = false;
    }
    actions
}

fn manage_tab(
    ui: &mut Ui,
    state: &mut RepoModalState,
    view: &RepoModalView<'_>,
    actions: &mut Vec<RepoModalAction>,
) {
    let palette = view.palette;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{} registered", view.repos.len()))
                .size(11.5)
                .color(palette.muted),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let enabled = !view.admin.busy && !view.repos.is_empty();
            if ui
                .add_enabled(enabled, Button::new("Reindex all repositories"))
                .on_hover_text("Run one index pass for every registered repository")
                .clicked()
            {
                actions.push(RepoModalAction::ReindexAll);
            }
        });
    });

    if !view.db_ready {
        ui.label(
            RichText::new(
                "The repository list appears automatically once a valid index database is open.",
            )
            .size(11.5)
            .color(palette.amber),
        );
    } else if view.repos.is_empty() {
        ui.label(
            RichText::new("No repositories registered yet. Use “+ Add repository”.")
                .size(11.5)
                .color(palette.muted),
        );
    }

    egui::ScrollArea::vertical()
        .max_height(300.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for repo in view.repos {
                Frame::new()
                    .fill(palette.elevated)
                    .stroke(Stroke::new(1.0, palette.hairline))
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(9, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.label(RichText::new(&repo.name).strong().color(palette.text));
                                ui.label(
                                    RichText::new(&repo.root_path)
                                        .monospace()
                                        .size(10.5)
                                        .color(palette.faint),
                                );
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add_enabled(!view.admin.busy, Button::new("Remove"))
                                    .on_hover_text("Remove this repository and its index rows")
                                    .clicked()
                                {
                                    state.confirm_remove = Some(repo.name.clone());
                                }
                                if ui
                                    .add_enabled(!view.admin.busy, Button::new("Reindex"))
                                    .on_hover_text("Run one index pass for this repository")
                                    .clicked()
                                {
                                    actions.push(RepoModalAction::ReindexRepo {
                                        target: repo.name.clone(),
                                    });
                                }
                            });
                        });

                        if state.confirm_remove.as_deref() == Some(repo.name.as_str()) {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "Remove {} and all of its indexed file rows?",
                                        repo.name
                                    ))
                                    .size(11.5)
                                    .color(palette.danger),
                                );
                                if ui.button("Cancel").clicked() {
                                    state.confirm_remove = None;
                                }
                                if ui
                                    .add_enabled(!view.admin.busy, Button::new("Confirm remove"))
                                    .clicked()
                                {
                                    state.confirm_remove = None;
                                    actions.push(RepoModalAction::RemoveRepo {
                                        target: repo.name.clone(),
                                    });
                                }
                            });
                        }
                    });
                ui.add_space(4.0);
            }
        });
}

fn add_tab(
    ui: &mut Ui,
    state: &mut RepoModalState,
    view: &RepoModalView<'_>,
    actions: &mut Vec<RepoModalAction>,
) {
    let palette = view.palette;

    if let Some(hovered) = &state.hovered_path {
        ui.label(
            RichText::new(format!("Drop to add: {}", hovered.display()))
                .monospace()
                .size(11.0)
                .color(palette.cyan),
        );
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Folder").size(11.5).color(palette.muted));
        if state.focus_path {
            ui.memory_mut(|memory| memory.request_focus(path_field_id()));
            state.focus_path = false;
        }
        ui.add(
            TextEdit::singleline(&mut state.add_path)
                .id(path_field_id())
                .hint_text("/absolute/path/to/repository")
                .font(egui::FontSelection::Style(egui::TextStyle::Monospace))
                .desired_width((ui.available_width() - 8.0).max(260.0)),
        );
    });

    if !state.add_path.trim().is_empty() {
        match fs::metadata(expand_tilde(state.add_path.trim())) {
            Ok(metadata) if metadata.is_dir() => {
                ui.label(
                    RichText::new("✓ folder exists")
                        .size(11.0)
                        .color(palette.success),
                );
            }
            Ok(_) => {
                ui.label(
                    RichText::new("This path is a file. Choose a repository folder.")
                        .size(11.0)
                        .color(palette.danger),
                );
            }
            Err(_) => {
                ui.label(
                    RichText::new("Folder not found yet; finish typing or drag one in.")
                        .size(11.0)
                        .color(palette.faint),
                );
            }
        }
    }

    let suggestions = path_suggestions(&state.add_path);
    if !suggestions.is_empty() {
        Frame::new()
            .fill(palette.canvas)
            .stroke(Stroke::new(1.0, palette.hairline))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(Margin::symmetric(6, 4))
            .show(ui, |ui| {
                ui.label(RichText::new("Folders").size(10.0).color(palette.faint));
                for suggestion in suggestions {
                    let label = format!("📁 {}", suggestion.display());
                    if ui
                        .add(
                            Button::new(
                                RichText::new(label)
                                    .monospace()
                                    .size(11.0)
                                    .color(palette.muted),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        state.add_path = suggestion.display().to_string();
                    }
                }
            });
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Name").size(11.5).color(palette.muted));
        ui.add(
            TextEdit::singleline(&mut state.alias)
                .id_salt("reposearch-add-repo-alias")
                .hint_text("optional alias")
                .desired_width(220.0),
        );
        ui.label(
            RichText::new("Defaults to the folder name.")
                .size(10.5)
                .color(palette.faint),
        );
    });

    if let Some(error) = &state.validation_error {
        ui.label(RichText::new(error).size(11.5).color(palette.danger));
    }

    ui.horizontal(|ui| {
        let enabled = !view.admin.busy && !state.add_path.trim().is_empty();
        if ui
            .add_enabled(enabled, Button::new("Add repository"))
            .on_hover_text("Register this folder and run its first index pass")
            .clicked()
        {
            match state.validated_add_path() {
                Ok(path) => {
                    state.validation_error = None;
                    let alias = state.alias.trim();
                    actions.push(RepoModalAction::AddRepo {
                        path,
                        alias: (!alias.is_empty()).then(|| alias.to_owned()),
                    });
                }
                Err(error) => state.validation_error = Some(error),
            }
        }
        if view.admin.busy {
            ui.label(
                RichText::new("An action is running; it finishes in the background.")
                    .size(11.0)
                    .color(palette.muted),
            );
        } else if !view.admin_available {
            ui.label(
                RichText::new("Repository actions are unavailable in this session.")
                    .size(11.0)
                    .color(palette.danger),
            );
        }
    });
}

fn progress_panel(ui: &mut Ui, admin: &AdminUiState, palette: &Palette) {
    if let Some(progress) = admin.progress_label() {
        ui.label(
            RichText::new(progress)
                .monospace()
                .size(11.5)
                .color(palette.cyan),
        );
        if let Some(report) = &admin.last_report {
            ui.label(
                RichText::new(AdminUiState::report_summary(report))
                    .monospace()
                    .size(10.5)
                    .color(palette.muted),
            );
        }
    } else if !admin.recent_reports.is_empty() {
        ui.label(
            RichText::new("Recent reports")
                .size(10.0)
                .color(palette.faint),
        );
        for report in admin.recent_reports.iter().rev().take(3) {
            ui.label(
                RichText::new(report)
                    .monospace()
                    .size(10.5)
                    .color(palette.muted),
            );
        }
    } else {
        ui.label(
            RichText::new("No repository action is running.")
                .size(10.5)
                .color(palette.faint),
        );
    }

    if let Some(notice) = &admin.notice {
        ui.label(RichText::new(notice).size(11.0).color(palette.success));
    }
    if let Some(error) = &admin.error {
        ui.label(RichText::new(error).size(11.0).color(palette.danger));
    }
    for failure in &admin.failures {
        ui.label(
            RichText::new(failure)
                .monospace()
                .size(10.5)
                .color(palette.danger),
        );
    }
}

/// Expands a leading `~` without performing any file content I/O.
fn expand_tilde(input: &str) -> PathBuf {
    if input == "~" {
        return home_dir();
    }
    if let Some(rest) = input.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    PathBuf::from(input)
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("~"), PathBuf::from)
}

/// Suggests immediate child directories for the typed path.
///
/// The typed path is treated as a directory prefix: if it resolves to an
/// existing directory its children are listed, otherwise its parent directory
/// is listed filtered by the final component. Only directories are suggested,
/// directories are sorted deterministically, and at most [`MAX_SUGGESTIONS`]
/// rows are returned.
pub fn path_suggestions(input: &str) -> Vec<PathBuf> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let expanded = expand_tilde(trimmed);
    let (directory, prefix) = if expanded.is_dir() {
        (expanded, String::new())
    } else {
        let Some(parent) = expanded.parent() else {
            return Vec::new();
        };
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let prefix = expanded
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        (parent.to_path_buf(), prefix)
    };

    let Ok(entries) = fs::read_dir(&directory) else {
        return Vec::new();
    };
    let mut suggestions: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| fs::metadata(path).is_ok_and(|metadata| metadata.is_dir()))
        .filter(|path| {
            prefix.is_empty()
                || path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(&prefix))
        })
        .collect();
    suggestions.sort();
    suggestions.truncate(MAX_SUGGESTIONS);
    suggestions
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    use reposearch::indexer::IndexRunStatus;

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            let path = std::env::temp_dir().join(format!(
                "reposearch-gui-repo-modal-{}-{nanos}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn report(repo_name: &str) -> IndexReport {
        IndexReport {
            repo_name: repo_name.to_owned(),
            status: IndexRunStatus::Ok,
            files_scanned: 12,
            files_changed: 3,
            files_pruned: 0,
            files_skipped: 1,
            files_retained: 9,
            files_unchanged: 9,
            files_unstable: 0,
            files_content_secret: 0,
            traversal_errors: 0,
            batches_committed: 1,
        }
    }

    #[test]
    fn path_suggestions_list_matching_directories_only() {
        let dir = TestDir::new();
        fs::create_dir_all(dir.path().join("alpha")).unwrap();
        fs::create_dir_all(dir.path().join("alpine")).unwrap();
        fs::create_dir_all(dir.path().join("beta")).unwrap();
        fs::write(dir.path().join("afile.txt"), "not a directory").unwrap();

        let prefix = dir.path().join("al");
        let suggestions = path_suggestions(&prefix.display().to_string());
        assert_eq!(
            suggestions,
            vec![dir.path().join("alpha"), dir.path().join("alpine")]
        );

        let all = path_suggestions(&dir.path().display().to_string());
        assert_eq!(all.len(), 3, "only directories are suggested: {all:?}");
        assert!(!all.iter().any(|path| path.ends_with("afile.txt")));
    }

    #[test]
    fn dropped_file_is_rejected_but_dropped_folder_is_accepted() {
        let dir = TestDir::new();
        let folder = dir.path().join("repo");
        fs::create_dir_all(&folder).unwrap();
        let file = dir.path().join("notes.txt");
        fs::write(&file, "x").unwrap();

        let mut state = RepoModalState::default();
        state.intake_path(&folder);
        assert!(state.open);
        assert_eq!(state.mode, RepoModalMode::Add);
        assert!(state.validation_error.is_none());

        state.intake_path(&file);
        assert!(state
            .validation_error
            .as_deref()
            .is_some_and(|error| error.contains("folder")));
    }

    #[test]
    fn progress_tracks_completed_total_active_repo_and_report_summary() {
        let mut admin = AdminUiState::default();
        admin.mark_submitted(7, AdminActionKind::ReindexAll);
        assert!(admin.busy);
        assert_eq!(
            admin.progress_label().unwrap(),
            "Reindexing all repositories…"
        );

        admin.apply(&AdminEvent::ActionStarted {
            request_id: 7,
            action: AdminActionKind::ReindexAll,
        });
        admin.apply(&AdminEvent::RepoProgress {
            request_id: 7,
            completed_repos: 2,
            total_repos: 5,
            active_repo: "beta".to_owned(),
            report: report("beta"),
        });

        assert_eq!(admin.completed_repos, 2);
        assert_eq!(admin.total_repos, 5);
        assert_eq!(admin.active_repo, "beta");
        assert_eq!(
            admin.progress_label().unwrap(),
            "Reindexing all repositories · 2/5 · beta"
        );
        let summary = admin.recent_reports.last().unwrap();
        assert!(summary.contains("beta"));
        assert!(summary.contains("12 scanned"));
        assert!(summary.contains("3 changed"));

        admin.apply(&AdminEvent::ReindexCompleted {
            request_id: 7,
            scope: reposearch_gui_core::worker::ReindexScope::All,
            reports: vec![report("beta")],
            failures: Vec::new(),
            completed_repos: 5,
            total_repos: 5,
        });
        assert!(!admin.busy);
        assert!(admin.progress_label().is_none());
        assert!(admin.notice.unwrap().contains("5/5"));
    }

    #[test]
    fn lock_contention_clears_busy_state_and_keeps_an_actionable_error() {
        let mut admin = AdminUiState::default();
        admin.mark_submitted(3, AdminActionKind::ReindexAll);
        admin.apply(&AdminEvent::WriteLockContended {
            request_id: 3,
            action: AdminActionKind::ReindexAll,
            path: PathBuf::from("/tmp/data/index.lock"),
            elapsed: Duration::from_micros(40),
        });
        assert!(!admin.busy);
        assert!(admin
            .error
            .as_deref()
            .is_some_and(|error| error.contains("index.lock")));
    }
}
