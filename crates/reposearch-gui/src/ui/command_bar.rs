//! Command bar: search input, modes, filters, view toggle, and truthful status.
//!
//! Keyboard policy (FT-45): only modified shortcuts (`Cmd`/`Ctrl` + key) are
//! consumed. Ordinary text events are never inspected or removed, so a
//! focused `TextEdit` always receives every character the user types.
//!
//! Truthful counts (D-09): the hit pill reports an exact count only when the
//! worker neither capped nor truncated the result set. Capped/truncated
//! results always say so; the UI never presents a partial aggregate as
//! complete.

use std::time::Duration;

use egui::{
    Align, ComboBox, FontSelection, Frame, Key, Layout, Margin, Modifiers, RichText, Stroke,
    TextEdit, TextStyle, Ui,
};
use reposearch::search::{SearchMode, SearchRequest, MAX_LIMIT};
use reposearch_gui_core::catalog::RepoEntry;

use super::{pill, ViewKind};
use crate::theme::{self, Palette, ThemeMode};

/// Stable id of the command-bar query field (used by `Cmd/Ctrl+K` and tests).
const QUERY_FIELD_SALT: &str = "reposearch-command-query";

/// Returns the egui id of the query field.
pub fn query_field_id() -> egui::Id {
    egui::Id::unique(QUERY_FIELD_SALT)
}

/// Platform shortcut modifier for the small hint in the command bar.
pub fn modifier_hint() -> &'static str {
    if cfg!(target_os = "macos") {
        "⌘"
    } else {
        "Ctrl+"
    }
}

/// Repository filter chosen in the command bar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RepoFilter {
    /// Search every repository.
    #[default]
    All,
    /// Search exactly one repository id.
    Repo(i64),
}

impl RepoFilter {
    /// Returns the repository id, when scoped.
    pub fn id(self) -> Option<i64> {
        match self {
            Self::All => None,
            Self::Repo(id) => Some(id),
        }
    }
}

/// Editable command-bar state.
#[derive(Debug, Clone)]
pub struct CommandBarState {
    /// Query text.
    pub query: String,
    /// Search mode (FTS / literal / regex).
    pub mode: SearchMode,
    /// Case-sensitive literal/regex matching.
    pub case_sensitive: bool,
    /// Repository filter.
    pub repo_filter: RepoFilter,
    /// Extension chip (without the leading dot).
    pub ext: String,
    /// Repository-relative path glob.
    pub path_glob: String,
    /// Set to focus the query field on the next pass.
    pub focus_requested: bool,
}

impl Default for CommandBarState {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: SearchMode::Fts,
            case_sensitive: false,
            repo_filter: RepoFilter::All,
            ext: String::new(),
            path_glob: String::new(),
            // PS-12 measures a command-bar-focused first frame.
            focus_requested: true,
        }
    }
}

impl CommandBarState {
    /// Builds the core search request for this command state.
    pub fn build_search_request(&self, max_fallback_scan_bytes: u64) -> SearchRequest {
        SearchRequest {
            query: self.query.clone(),
            mode: self.mode,
            repo_id: self.repo_filter.id(),
            ext: self.sanitized_ext(),
            path: self.sanitized_path_glob(),
            limit: MAX_LIMIT,
            ignore_case: !self.case_sensitive,
            allow_broad: false,
            max_fallback_scan_bytes,
        }
    }

    /// Normalized extension filter (`rs`, not `.rs`).
    pub fn sanitized_ext(&self) -> Option<String> {
        let ext = self.ext.trim().trim_start_matches('.').to_ascii_lowercase();
        (!ext.is_empty()).then_some(ext)
    }

    /// Normalized path glob.
    pub fn sanitized_path_glob(&self) -> Option<String> {
        let glob = self.path_glob.trim();
        (!glob.is_empty()).then(|| glob.to_owned())
    }
}

/// Truthful hit-count summary derived from `GuiSearchResponse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitSummary {
    /// Number of hit rows installed in the UI.
    pub hits: usize,
    /// A confirmed `(limit + 1)`-th match exists.
    pub limit_reached: bool,
    /// The bounded fallback scan was truncated.
    pub truncated: bool,
}

impl HitSummary {
    /// Builds a summary from the installed GUI response.
    pub fn from_gui_response(response: &reposearch::search::GuiSearchResponse) -> Self {
        Self {
            hits: response.response.hits.len(),
            limit_reached: response.limit_reached,
            truncated: response.response.truncated,
        }
    }

    /// Exact count only when neither capped nor truncated.
    pub fn is_exact(self) -> bool {
        !self.limit_reached && !self.truncated
    }

    /// Status-pill text following D-09 wording.
    pub fn pill_text(self) -> String {
        match (self.limit_reached, self.truncated) {
            (false, false) => format!("{} hits", self.hits),
            (true, false) => format!("{}+ hits (capped)", self.hits),
            (false, true) => format!("{} hits (truncated — narrow your query)", self.hits),
            (true, true) => format!(
                "{}+ hits (capped, truncated — narrow your query)",
                self.hits
            ),
        }
    }

    /// Accent color for the pill.
    pub fn accent(self, palette: &Palette) -> egui::Color32 {
        if self.is_exact() {
            palette.cyan
        } else {
            palette.amber
        }
    }
}

/// Formats the worker-measured search duration.
pub fn format_latency(duration: Duration) -> String {
    let millis = duration.as_secs_f64() * 1000.0;
    if millis < 0.1 {
        format!("{millis:.3} ms")
    } else if millis < 10.0 {
        format!("{millis:.2} ms")
    } else {
        format!("{millis:.1} ms")
    }
}

/// Read-only model passed to the command-bar renderer.
pub struct CommandBarView<'a> {
    /// Catalog repositories for the dropdown.
    pub repos: &'a [RepoEntry],
    /// Installed truthful hit summary.
    pub hit_summary: Option<HitSummary>,
    /// Worker-measured duration of the installed result.
    pub latency: Option<Duration>,
    /// Truncation warning from the installed response.
    pub warning: Option<&'a str>,
    /// Structured query error, if the latest request failed.
    pub search_error: Option<&'a str>,
    /// A query is debouncing or executing.
    pub search_pending: bool,
    /// Whether a usable database snapshot is open.
    pub db_ready: bool,
    /// Short database lifecycle label.
    pub db_status: &'a str,
    /// One-line background admin progress, when an action is running.
    pub admin_status: Option<&'a str>,
    /// Whether a repository action is currently running.
    pub admin_busy: bool,
}

/// What changed while painting the command bar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommandBarResponse {
    /// Query or filter changed; the app should schedule a debounced search.
    pub search_changed: bool,
    /// A view was selected by click or shortcut.
    pub view_changed: bool,
    /// The theme toggle changed the active theme.
    pub theme_changed: bool,
    /// The user asked for the registered-repositories manager.
    pub manage_repos_requested: bool,
    /// The user asked for the add-repository form.
    pub add_repo_requested: bool,
}

/// Handles only modified shortcuts and reports what fired.
fn handle_shortcuts(
    ctx: &egui::Context,
    state: &mut CommandBarState,
    view: &mut ViewKind,
) -> (bool, bool) {
    let (focus, split, tree, map) = ctx.input_mut(|input| {
        (
            input.consume_key(Modifiers::COMMAND, Key::K),
            input.consume_key(Modifiers::COMMAND, Key::Num1),
            input.consume_key(Modifiers::COMMAND, Key::Num2),
            input.consume_key(Modifiers::COMMAND, Key::M),
        )
    });

    if focus {
        state.focus_requested = true;
    }

    let mut view_changed = false;
    for (triggered, kind) in [
        (split, ViewKind::Split),
        (tree, ViewKind::Tree),
        (map, ViewKind::Map),
    ] {
        if triggered && *view != kind {
            *view = kind;
            view_changed = true;
        }
    }
    (focus, view_changed)
}

/// Paints the command bar.
pub fn show(
    ui: &mut Ui,
    state: &mut CommandBarState,
    view: &mut ViewKind,
    theme_mode: &mut ThemeMode,
    model: &CommandBarView<'_>,
) -> CommandBarResponse {
    let palette = theme::palette(*theme_mode, ui.ctx().system_theme());
    let (_, shortcut_view_changed) = handle_shortcuts(ui.ctx(), state, view);

    let mut response = CommandBarResponse {
        view_changed: shortcut_view_changed,
        ..Default::default()
    };

    egui::Panel::top("reposearch-command-bar")
        .resizable(false)
        .show_separator_line(false)
        .frame(
            Frame::new()
                .fill(palette.elevated)
                .stroke(Stroke::new(1.0, palette.hairline))
                .inner_margin(Margin::symmetric(14, 9)),
        )
        .show(ui, |ui| {
            // Brand + theme toggle.
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("reposearch")
                        .size(14.0)
                        .strong()
                        .color(palette.text),
                );
                ui.label(
                    RichText::new("obsidian shell")
                        .size(10.5)
                        .color(palette.faint),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .button(format!("{} {}", theme_mode.icon(), theme_mode.label()))
                        .on_hover_text("Cycle Obsidian → Light → System theme")
                        .clicked()
                    {
                        *theme_mode = theme_mode.cycle();
                        response.theme_changed = true;
                    }
                    if ui
                        .button("+ Add Repo")
                        .on_hover_text("Register and index a repository folder")
                        .clicked()
                    {
                        response.add_repo_requested = true;
                    }
                    if ui
                        .button("Manage Repos")
                        .on_hover_text("Add, remove, or reindex repositories")
                        .clicked()
                    {
                        response.manage_repos_requested = true;
                    }
                    ui.label(
                        RichText::new("⌘K / Ctrl+K to focus")
                            .size(10.5)
                            .color(palette.faint),
                    );
                });
            });

            // Search input.
            ui.horizontal(|ui| {
                ui.label(RichText::new("⌕").size(17.0).color(palette.cyan));
                if state.focus_requested {
                    ui.memory_mut(|memory| memory.request_focus(query_field_id()));
                    state.focus_requested = false;
                }
                let edit = TextEdit::singleline(&mut state.query)
                    .id(query_field_id())
                    .hint_text("Search code…")
                    .font(FontSelection::Style(TextStyle::Monospace))
                    .desired_width((ui.available_width() - 54.0).max(140.0));
                if ui.add(edit).changed() {
                    response.search_changed = true;
                }
                ui.label(
                    RichText::new(format!("{}{}", modifier_hint(), "K"))
                        .monospace()
                        .size(10.5)
                        .color(palette.faint),
                );
            });

            ui.add_space(2.0);

            // Modes and filters.
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("mode").size(10.5).color(palette.faint));
                for (mode, label) in [
                    (SearchMode::Fts, "FTS"),
                    (SearchMode::Literal, "Literal"),
                    (SearchMode::Regex, "Regex"),
                ] {
                    if ui.selectable_value(&mut state.mode, mode, label).changed() {
                        response.search_changed = true;
                    }
                }

                let case_response = ui
                    .add_enabled_ui(state.mode != SearchMode::Fts, |ui| {
                        ui.toggle_value(&mut state.case_sensitive, "Aa")
                            .on_hover_text("Case-sensitive literal/regex matching")
                    })
                    .inner;
                if case_response.changed() {
                    response.search_changed = true;
                }

                ui.add_space(8.0);
                let selected_repo = match state.repo_filter {
                    RepoFilter::All => "All repositories".to_owned(),
                    RepoFilter::Repo(id) => model
                        .repos
                        .iter()
                        .find(|repo| repo.repo_id == id)
                        .map_or_else(|| format!("repo #{id}"), |repo| repo.name.clone()),
                };
                let mut next_repo = state.repo_filter;
                ComboBox::from_id_salt("reposearch-repo-filter")
                    .selected_text(selected_repo)
                    .width(156.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut next_repo, RepoFilter::All, "All repositories");
                        for repo in model.repos {
                            ui.selectable_value(
                                &mut next_repo,
                                RepoFilter::Repo(repo.repo_id),
                                &repo.name,
                            );
                        }
                    });
                if next_repo != state.repo_filter {
                    state.repo_filter = next_repo;
                    response.search_changed = true;
                }

                // Extension chip.
                Frame::new()
                    .fill(palette.elevated)
                    .stroke(Stroke::new(1.0, palette.hairline))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(7, 2))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(".").monospace().color(palette.faint));
                            if ui
                                .add(
                                    TextEdit::singleline(&mut state.ext)
                                        .id_salt("reposearch-ext-chip")
                                        .hint_text("ext")
                                        .frame(Frame::NONE)
                                        .desired_width(44.0),
                                )
                                .changed()
                            {
                                response.search_changed = true;
                            }
                            if !state.ext.is_empty() && ui.small_button("×").clicked() {
                                state.ext.clear();
                                response.search_changed = true;
                            }
                        });
                    });

                ui.label(RichText::new("path").size(10.5).color(palette.faint));
                if ui
                    .add(
                        TextEdit::singleline(&mut state.path_glob)
                            .id_salt("reposearch-path-glob")
                            .hint_text("glob, e.g. src/**/*.rs")
                            .font(FontSelection::Style(TextStyle::Monospace))
                            .desired_width(172.0),
                    )
                    .changed()
                {
                    response.search_changed = true;
                }

                ui.add_space(8.0);
                for kind in [ViewKind::Split, ViewKind::Tree, ViewKind::Map] {
                    if ui
                        .selectable_value(view, kind, kind.label())
                        .on_hover_text(kind.shortcut_hint())
                        .changed()
                    {
                        response.view_changed = true;
                    }
                }
            });

            // Truthful status line.
            ui.horizontal(|ui| {
                if let Some(latency) = model.latency {
                    ui.label(
                        RichText::new(format_latency(latency))
                            .monospace()
                            .size(11.0)
                            .color(palette.muted),
                    )
                    .on_hover_text("Worker-measured query duration");
                }
                if let Some(summary) = model.hit_summary {
                    let accent = summary.accent(palette);
                    let pill_response =
                        pill(ui, &summary.pill_text(), accent, palette.canvas, accent);
                    if let Some(warning) = model.warning {
                        pill_response.on_hover_text(warning);
                    }
                }
                if model.search_pending {
                    ui.label(RichText::new("searching…").size(11.0).color(palette.muted));
                }
                if let Some(admin_status) = model.admin_status {
                    ui.label(RichText::new(admin_status).monospace().size(11.0).color(
                        if model.admin_busy {
                            palette.cyan
                        } else {
                            palette.muted
                        },
                    ))
                    .on_hover_text("Background repository action progress");
                }
                if let Some(error) = model.search_error {
                    ui.label(
                        RichText::new("query error")
                            .size(11.0)
                            .color(palette.danger),
                    )
                    .on_hover_text(error);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let color = if model.db_ready {
                        palette.success
                    } else {
                        palette.amber
                    };
                    ui.label(RichText::new(model.db_status).size(10.5).color(color));
                });
            });
        });

    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use reposearch::search::{GuiSearchResponse, SearchResponse};

    fn summary(hits: usize, limit_reached: bool, truncated: bool) -> HitSummary {
        HitSummary {
            hits,
            limit_reached,
            truncated,
        }
    }

    #[test]
    fn exact_hits_use_exact_language() {
        assert_eq!(summary(0, false, false).pill_text(), "0 hits");
        assert_eq!(summary(17, false, false).pill_text(), "17 hits");
        assert!(summary(500, false, false).is_exact());
    }

    #[test]
    fn capped_hits_match_the_spec_wording() {
        assert_eq!(summary(500, true, false).pill_text(), "500+ hits (capped)");
        assert!(!summary(500, true, false).is_exact());
    }

    #[test]
    fn truncation_warning_is_never_hidden() {
        assert_eq!(
            summary(12, false, true).pill_text(),
            "12 hits (truncated — narrow your query)"
        );
        assert_eq!(
            summary(500, true, true).pill_text(),
            "500+ hits (capped, truncated — narrow your query)"
        );
    }

    #[test]
    fn summary_tracks_gui_response_flags() {
        let response = GuiSearchResponse {
            response: SearchResponse {
                hits: Vec::new(),
                truncated: true,
                warning: Some("scan budget".to_owned()),
            },
            limit_reached: true,
        };
        let summary = HitSummary::from_gui_response(&response);
        assert_eq!(
            summary,
            HitSummary {
                hits: 0,
                limit_reached: true,
                truncated: true
            }
        );
    }

    #[test]
    fn latency_is_worker_measured_and_formatted() {
        assert_eq!(format_latency(Duration::from_secs_f64(0.00234)), "2.34 ms");
        assert_eq!(
            format_latency(Duration::from_secs_f64(0.000031)),
            "0.031 ms"
        );
        assert_eq!(format_latency(Duration::from_secs_f64(0.1234)), "123.4 ms");
    }

    #[test]
    fn search_request_maps_every_command_filter() {
        let state = CommandBarState {
            query: "needle".to_owned(),
            mode: SearchMode::Literal,
            case_sensitive: true,
            repo_filter: RepoFilter::Repo(42),
            ext: " .RS ".to_owned(),
            path_glob: " src/**/*.rs ".to_owned(),
            focus_requested: false,
        };
        let request = state.build_search_request(4096);
        assert_eq!(request.query, "needle");
        assert_eq!(request.mode, SearchMode::Literal);
        assert_eq!(request.repo_id, Some(42));
        assert_eq!(request.ext.as_deref(), Some("rs"));
        assert_eq!(request.path.as_deref(), Some("src/**/*.rs"));
        assert_eq!(request.limit, MAX_LIMIT);
        assert!(!request.ignore_case);
        assert_eq!(request.max_fallback_scan_bytes, 4096);
    }

    #[test]
    fn empty_filters_are_none() {
        let state = CommandBarState {
            ext: "  . ".to_owned(),
            path_glob: "   ".to_owned(),
            ..CommandBarState::default()
        };
        assert_eq!(state.sanitized_ext(), None);
        assert_eq!(state.sanitized_path_glob(), None);
    }
}
