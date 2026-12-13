//! Resilience banners and non-blocking toasts (SPEC D-08/D-10, STORIES S-17,
//! FT-49/FT-50).
//!
//! The banner stack distinguishes four actionable database states:
//!
//! * **Uninitialized** — no `index.db` has ever been available in this session
//!   (or the file exists but has no schema). The recovery action is to run
//!   `reposearch init`, add repositories, and index them.
//! * **Missing** — a database that was open disappeared or was replaced. The
//!   recovery action is to restore a backup or recreate the index; the banner
//!   clears automatically when a valid database reappears.
//! * **SchemaMismatch** — the file is a valid database written by an
//!   incompatible binary; this GUI never modifies it.
//! * **Corrupted** — the file exists but cannot be read as an index; back up
//!   the data directory before rebuilding.
//!
//! Automatic recovery is owned by [`crate::app::AppState`]: it reinstalls the
//! catalog and clears this banner when a freshness event reports a valid
//! database, while leaving unrelated UI state (query text, selection, pane
//! sizes) untouched.
//!
//! Writer-lock contention is surfaced separately as a compact, dismissible,
//! non-blocking toast; it never blocks search or browsing and never starts a
//! modal dialog.

use std::{path::Path, time::Duration};

use egui::{
    Align, Align2, Color32, CornerRadius, Frame, Layout, Margin, Order, RichText, Stroke, Ui,
};

use crate::{app::DbState, theme::Palette};

use super::{BannerModel, BannerSlot, BannerText, BannerTone};

/// The S-17 resilience banner stack.
#[derive(Debug, Default)]
pub struct ResilienceBanners;

impl BannerSlot for ResilienceBanners {
    fn show(&mut self, ui: &mut Ui, model: &BannerModel<'_>) {
        if let Some(banner) = model.db_state.banner_text(model.data_dir) {
            banner_card(ui, model.palette, &banner);
        }
        if let Some(warning) = model.config_warning {
            banner_card(
                ui,
                model.palette,
                &BannerText {
                    title: "Configuration notice".to_owned(),
                    body: warning.to_owned(),
                    command: None,
                    tone: BannerTone::Warning,
                },
            );
        }
        if let Some(error) = model.search_error {
            banner_card(
                ui,
                model.palette,
                &BannerText {
                    title: "Query failed".to_owned(),
                    body: format!(
                        "{error} — the previous valid result set is still shown. Fix the query and keep typing."
                    ),
                    command: None,
                    tone: BannerTone::Warning,
                },
            );
        }
    }
}

/// Builds the actionable banner for one database lifecycle state.
///
/// Every fault variant has its own title and recovery instructions; `Ready`
/// and the initial `Loading` state produce no banner.
pub fn db_state_banner(state: &DbState, data_dir: &Path) -> Option<BannerText> {
    let data_dir = data_dir.display().to_string();
    let init_command = format!(
        "reposearch init --data-dir {}",
        shell_quote(data_dir.as_str())
    );

    match state {
        DbState::Loading | DbState::Ready => None,
        DbState::Uninitialized { .. } => Some(BannerText {
            title: "Index not initialized".to_owned(),
            body: format!(
                "No index database exists in {data_dir} yet. Run `reposearch init` with the \
                 command below, then use “+ Add Repo” to register folders and index them (or run \
                 `reposearch add <folder>` and `reposearch index`). Search turns on automatically \
                 when a valid index.db appears; your query and layout are left untouched."
            ),
            command: Some(init_command),
            tone: BannerTone::Warning,
        }),
        DbState::Missing { .. } => Some(BannerText {
            title: "Index database disappeared".to_owned(),
            body: format!(
                "The index.db that was open in {data_dir} is gone or was replaced. Search is \
                 paused until a valid database is available. Restore a backup of index.db, or \
                 recreate the index with `reposearch init` using the command below; this banner \
                 clears automatically on recovery. Your query, selection, and pane sizes are \
                 preserved."
            ),
            command: Some(init_command),
            tone: BannerTone::Danger,
        }),
        DbState::SchemaMismatch { message, .. } => Some(BannerText {
            title: "Index schema is incompatible".to_owned(),
            body: format!(
                "{message}. This GUI will not modify the database. Back up index.db, then rebuild \
                 it with a compatible reposearch binary using `reposearch init` and the command \
                 below. Automatic recovery happens as soon as a compatible database appears."
            ),
            command: Some(init_command),
            tone: BannerTone::Danger,
        }),
        DbState::Corrupted { message, .. } => Some(BannerText {
            title: "Index database is unreadable".to_owned(),
            body: format!(
                "{message}. Search is disabled and this GUI will not attempt a destructive repair. \
                 Back up the entire data directory first, then rebuild the index with \
                 `reposearch init` and the command below. The banner clears automatically once a \
                 readable database appears."
            ),
            command: Some(init_command),
            tone: BannerTone::Danger,
        }),
        DbState::WorkerUnavailable { message } => Some(BannerText {
            title: "Background worker failed to start".to_owned(),
            body: format!(
                "{message}. Restart the GUI. If the problem persists, copy the message above \
                 into a bug report."
            ),
            command: None,
            tone: BannerTone::Danger,
        }),
    }
}

fn banner_card(ui: &mut Ui, palette: &Palette, banner: &BannerText) {
    let accent = match banner.tone {
        BannerTone::Warning => palette.amber,
        BannerTone::Danger => palette.danger,
    };
    Frame::new()
        .fill(palette.elevated)
        .stroke(Stroke::new(1.0, accent))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("!").strong().color(accent));
                ui.label(RichText::new(&banner.title).strong().color(palette.text));
            });
            ui.label(RichText::new(&banner.body).color(palette.muted));
            if let Some(command) = &banner.command {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(command).monospace().color(palette.cyan));
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(command.clone());
                    }
                });
            }
        });
    ui.add_space(6.0);
}

/// One compact, dismissible, non-blocking toast.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toast {
    /// Short title.
    pub title: String,
    /// Actionable body copy.
    pub body: String,
    /// Visual urgency.
    pub tone: BannerTone,
}

impl Toast {
    /// Builds the crisp writer-lock-contention toast.
    pub fn write_lock_contended(action: &str, lock_path: &Path, elapsed: Duration) -> Self {
        Self {
            title: "Index is locked".to_owned(),
            body: format!(
                "Another reposearch writer holds {} (checked in {}). {} did not start and nothing \
                 was changed. Search and browsing keep working — retry when the writer finishes.",
                lock_path.display(),
                elapsed_label(elapsed),
                action
            ),
            tone: BannerTone::Warning,
        }
    }

    /// Builds a toast for an admin action that failed before writing.
    pub fn action_failed(action: &str, error: &str) -> Self {
        Self {
            title: "Repository action failed".to_owned(),
            body: format!("{action} failed: {error}"),
            tone: BannerTone::Danger,
        }
    }

    /// The accent color for this toast.
    pub fn accent(&self, palette: &Palette) -> Color32 {
        match self.tone {
            BannerTone::Warning => palette.amber,
            BannerTone::Danger => palette.danger,
        }
    }
}

/// Paints the active toast in the top-right corner.
///
/// Returns `true` when the dismiss button was pressed. The toast is an
/// [`egui::Area`], not a modal: it never steals focus, never blocks input, and
/// schedules no repaint while it is idle.
pub fn show_toast(ctx: &egui::Context, palette: &Palette, toast: &Toast) -> bool {
    let mut dismissed = false;
    let accent = toast.accent(palette);

    egui::Area::new(egui::Id::unique("reposearch-toast"))
        .anchor(Align2::RIGHT_TOP, egui::vec2(-18.0, 18.0))
        .order(Order::Foreground)
        .interactable(true)
        .movable(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(palette.elevated)
                .stroke(Stroke::new(1.0, accent))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(11, 8))
                .show(ui, |ui| {
                    ui.set_max_width(380.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&toast.title).strong().color(accent));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                dismissed = true;
                            }
                        });
                    });
                    ui.label(RichText::new(&toast.body).color(palette.muted));
                });
        });

    dismissed
}

fn elapsed_label(elapsed: Duration) -> String {
    if elapsed.as_millis() >= 1 {
        format!("{} ms", elapsed.as_millis())
    } else {
        format!("{} µs", elapsed.as_micros())
    }
}

fn shell_quote(value: &str) -> String {
    if value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '/' | '.' | '_' | '-'))
    {
        value.to_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn state_label(state: &DbState) -> &'static str {
        match state {
            DbState::Uninitialized { .. } => "uninitialized",
            DbState::Missing { .. } => "missing",
            DbState::SchemaMismatch { .. } => "schema",
            DbState::Corrupted { .. } => "corrupted",
            _ => "other",
        }
    }

    fn fault_states() -> Vec<DbState> {
        vec![
            DbState::Uninitialized { freshness_epoch: 1 },
            DbState::Missing { freshness_epoch: 2 },
            DbState::SchemaMismatch {
                freshness_epoch: 3,
                message: "index database schema version 9 is newer than supported version 1"
                    .to_owned(),
            },
            DbState::Corrupted {
                freshness_epoch: 4,
                message: "index database integrity check failed".to_owned(),
            },
        ]
    }

    #[test]
    fn every_fault_state_has_a_distinct_actionable_banner() {
        let data_dir = Path::new("/tmp/reposearch-data");
        let mut titles = HashSet::new();
        for state in fault_states() {
            let banner = db_state_banner(&state, data_dir)
                .unwrap_or_else(|| panic!("{} must have a banner", state_label(&state)));
            assert!(
                titles.insert(banner.title.clone()),
                "duplicate banner title for {}: {}",
                state_label(&state),
                banner.title
            );
            assert!(
                banner.body.contains("reposearch init"),
                "{} banner must name the recovery command: {}",
                state_label(&state),
                banner.body
            );
            assert!(
                banner.body.to_lowercase().contains("automatic")
                    || banner.body.to_lowercase().contains("automatically"),
                "{} banner must explain automatic recovery: {}",
                state_label(&state),
                banner.body
            );
            assert!(banner.command.is_some());
        }
        assert_eq!(titles.len(), 4);
    }

    #[test]
    fn uninitialized_banner_names_init_and_repository_setup() {
        let banner = db_state_banner(
            &DbState::Uninitialized { freshness_epoch: 1 },
            Path::new("/tmp/data dir"),
        )
        .expect("uninitialized banner");
        assert!(banner.body.contains("No index database"));
        assert!(banner
            .command
            .as_deref()
            .unwrap()
            .contains("reposearch init"));
        assert!(banner
            .command
            .as_deref()
            .unwrap()
            .contains("'/tmp/data dir'"));
        assert_eq!(banner.tone, BannerTone::Warning);
    }

    #[test]
    fn missing_banner_explains_restore_and_preserved_state() {
        let banner = db_state_banner(
            &DbState::Missing { freshness_epoch: 2 },
            Path::new("/tmp/data"),
        )
        .expect("missing banner");
        assert!(banner.body.contains("Restore a backup"));
        assert!(banner.body.contains("selection"));
        assert_eq!(banner.tone, BannerTone::Danger);
    }

    #[test]
    fn ready_and_loading_states_do_not_paint_banners() {
        assert!(db_state_banner(&DbState::Loading, Path::new("/tmp/data")).is_none());
        assert!(db_state_banner(&DbState::Ready, Path::new("/tmp/data")).is_none());
    }

    #[test]
    fn lock_toast_is_actionable_and_non_blocking_in_shape() {
        let toast = Toast::write_lock_contended(
            "Reindexing all repositories",
            Path::new("/tmp/data/index.lock"),
            Duration::from_micros(40),
        );
        assert_eq!(toast.title, "Index is locked");
        assert!(toast.body.contains("/tmp/data/index.lock"));
        assert!(toast.body.contains("Search and browsing keep working"));
        assert_eq!(toast.tone, BannerTone::Warning);
    }

    #[test]
    fn resilience_banners_paint_every_fault_state_without_panicking() {
        let ctx = egui::Context::default();
        let palette = &crate::theme::OBSIDIAN;
        for state in fault_states() {
            let mut banners = ResilienceBanners;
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
                        let model = BannerModel {
                            palette,
                            data_dir: Path::new("/tmp/data"),
                            db_state: &state,
                            config_warning: None,
                            search_error: None,
                        };
                        banners.show(ui, &model);
                    },
                )
                .drop_without_applying_deltas();
            };
            frame();
        }
    }

    #[test]
    fn shell_quote_handles_spaces_and_quotes() {
        assert_eq!(shell_quote("/tmp/reposearch"), "/tmp/reposearch");
        assert_eq!(
            shell_quote("/tmp/with space/it's"),
            "'/tmp/with space/it'\\''s'"
        );
    }
}
