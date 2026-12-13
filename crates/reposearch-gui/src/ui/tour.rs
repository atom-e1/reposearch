//! Live interactive guided tour (`reposearch-gui --tour`).
//!
//! Drives the real `AppState` and GPU view slots step by step — typing a real
//! query, stepping through matches and syntax-highlighted previews, zooming
//! and panning the branching tree canvas, expanding file symbols to trigger
//! quick-preview + reference arcs, visiting the full treemap heatmap, and
//! previewing repo management — while rendering a floating narrator card with
//! Pause, Next, Replay, and Take Control buttons.
//!
//! When `--tour` is not enabled (or once finished/closed), `TourState` requests
//! zero repaints so normal FT-46 idle behavior is completely untouched.

use std::time::{Duration, Instant};

use egui::{Align2, Color32, CornerRadius, Frame, Margin, RichText, Stroke, Vec2};

use crate::theme::Palette;

/// Low-level UI cues delivered to the active [`super::ViewSlot`] during the
/// guided tour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TourCue {
    /// Highlight a specific match row in Split View (clamped to available hits).
    SelectMatchIndex(usize),
    /// Fit the branching tree camera to the full layout bounds.
    TreeFit,
    /// Smoothly pan/zoom the branching tree camera by one small step.
    TreePanZoom {
        /// Horizontal pan delta in screen points.
        dx: f32,
        /// Vertical pan delta in screen points.
        dy: f32,
        /// Multiplicative zoom factor around viewport center.
        zoom: f32,
    },
    /// Toggle `Matched branches only` on the branching tree canvas.
    TreeMatchedOnly(bool),
    /// Expand and select the first matched file node to show lazy symbols and
    /// the floating quick-preview popover.
    TreeExpandFirstHitFile,
    /// Select a visible symbol node (preferring one matching the query) to
    /// light up best-effort cyan reference arcs.
    TreeSelectSymbol,
    /// Clear any active selection/popover on the tree canvas.
    TreeClearSelection,
}

/// High-level actions emitted by [`TourState::tick`] for `AppState` to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum TourCommand {
    /// Switch the active top-level view (`Split` / `Tree` / `Map`).
    SetView(super::ViewKind),
    /// Switch the command-bar search mode (`Fts` / `Literal` / `Regex`).
    SetMode(reposearch::search::SearchMode),
    /// Replace the command-bar query text and execute search immediately.
    SetQuery(String),
    /// Set or clear the command-bar path glob filter.
    SetPathGlob(String),
    /// Switch theme temporarily (`Obsidian` / `Light`).
    SetTheme(crate::theme::ThemeMode),
    /// Open or close the repository management modal in Add mode.
    SetAddRepoModal(bool),
    /// Forward a view-specific cue to the active view slot.
    ViewCue(TourCue),
}

/// One narrated chapter of the guided tour.
#[derive(Debug, Clone, Copy)]
struct TourStep {
    title: &'static str,
    detail: &'static str,
    hint: &'static str,
    duration_secs: f32,
}

const STEPS: &[TourStep] = &[
    TourStep {
        title: "1. Instant FTS Search — `LiveFileWorker`",
        detail: "Typing `LiveFileWorker` in FTS mode searches across every indexed crate in under a millisecond — watch the amber treemap heatmap and matches light up live.",
        hint: "Shortcut: ⌘K focuses search from anywhere",
        duration_secs: 5.5,
    },
    TourStep {
        title: "2. Live Match Stream & Syntax-Highlighted Preview",
        detail: "Stepping through the center match list jumps the right-hand preview and minimap across `live_file_worker.rs`, `worker/mod.rs`, and `app.rs` — hydrated off the UI thread.",
        hint: "Shortcuts: ↑ / ↓ or j / k move matches · click 'Open Line' to jump to your editor",
        duration_secs: 6.0,
    },
    TourStep {
        title: "3. Regex Mode (`fn\\s+zoom_\\w+`) & Folder Scoping",
        detail: "Switching to Regex mode finds every `zoom_*` camera method across the codebase, then filters to `crates/**` before restoring the full workspace.",
        hint: "Try FTS, Literal, or Regex in the mode selector next to the search bar",
        duration_secs: 5.5,
    },
    TourStep {
        title: "4. Branching Tree Canvas (`HitOverlay` · ⌘2)",
        detail: "Switching to Tree View maps Workspace → Repo → Folder → File for `HitOverlay` with glowing amber branches. Watch the bottom-left Radar Minimap track pan & zoom 1:1.",
        hint: "Controls: drag to pan · scroll/pinch to zoom · drag inside the Radar Minimap",
        duration_secs: 6.0,
    },
    TourStep {
        title: "5. Symbols, Quick Preview & Reference Arcs (`CatalogSnapshot`)",
        detail: "Searching `CatalogSnapshot` and clicking a matched file expands its symbols live, pops open the Quick-Preview card, and draws cyan reference arcs across files.",
        hint: "Toggle 'Matched branches only' in the top-left to reveal the entire codebase tree",
        duration_secs: 7.5,
    },
    TourStep {
        title: "6. Literal Mode (`#![forbid(unsafe_code)]`) + Map Heatmap (⌘M)",
        detail: "Literal mode matches exact code punctuation (`#![forbid(unsafe_code)]`) across every crate root on the full-screen squarified Map heatmap — plus a quick peek at Light mode!",
        hint: "Shortcut: ⌘M opens Map View · click the theme toggle in the top-right",
        duration_secs: 5.5,
    },
    TourStep {
        title: "7. Add More Repos — Now It's Your Turn!",
        detail: "Click '+ Add Repo' (or drag and drop any project folder right onto this window) to index more codebases and search all of them at once. You're in full control now!",
        hint: "Click 'Replay' to watch again, or 'Take Control' to close this card",
        duration_secs: 4.5,
    },
];

/// State machine driving the built-in `--tour` walkthrough.
pub struct TourState {
    active: bool,
    paused: bool,
    finished: bool,
    started_catalog_wait: bool,
    step_index: usize,
    step_started_at: Option<Instant>,
    last_tick: Option<Instant>,
    last_typed_len: usize,
    last_sub_phase: usize,
    query_fts_primary: String,
    query_regex: String,
    query_tree: String,
    query_symbols: String,
    query_literal: String,
    demo_scope: String,
    camera_angle: f32,
}

impl Default for TourState {
    fn default() -> Self {
        Self::inactive()
    }
}

impl TourState {
    /// Creates an inactive tour (default for normal launches — zero repaints).
    pub fn inactive() -> Self {
        Self {
            active: false,
            paused: false,
            finished: false,
            started_catalog_wait: false,
            step_index: 0,
            step_started_at: None,
            last_tick: None,
            last_typed_len: 0,
            last_sub_phase: 0,
            query_fts_primary: "LiveFileWorker".to_owned(),
            query_regex: r"fn\s+zoom_\w+".to_owned(),
            query_tree: "HitOverlay".to_owned(),
            query_symbols: "CatalogSnapshot".to_owned(),
            query_literal: "#![forbid(unsafe_code)]".to_owned(),
            demo_scope: "crates/**".to_owned(),
            camera_angle: 0.0,
        }
    }

    /// Creates an active tour that begins automatically once the catalog loads.
    pub fn started() -> Self {
        let mut state = Self::inactive();
        state.active = true;
        state
    }

    /// True while the tour overlay should be rendered.
    pub fn is_visible(&self) -> bool {
        self.active
    }

    /// True when the tour is actively animating and needs another timed tick.
    pub fn is_playing(&self) -> bool {
        self.active && !self.paused && !self.finished
    }

    /// Selects queries that match the loaded catalog (defaults to rich
    /// multi-crate queries when the `reposearch` repository is indexed).
    pub fn configure_for_catalog(
        &mut self,
        has_reposearch_repo: bool,
        fallback_word: Option<&str>,
    ) {
        if has_reposearch_repo {
            self.query_fts_primary = "LiveFileWorker".to_owned();
            self.query_regex = r"fn\s+zoom_\w+".to_owned();
            self.query_tree = "HitOverlay".to_owned();
            self.query_symbols = "CatalogSnapshot".to_owned();
            self.query_literal = "#![forbid(unsafe_code)]".to_owned();
            self.demo_scope = "crates/**".to_owned();
        } else if let Some(word) = fallback_word {
            self.query_fts_primary = word.to_owned();
            self.query_regex = format!(r"{word}\w*");
            self.query_tree = word.to_owned();
            self.query_symbols = word.to_owned();
            self.query_literal = word.to_owned();
            self.demo_scope.clear();
        }
    }

    /// Advances the tour timeline and returns any commands for `AppState`.
    pub fn tick(
        &mut self,
        ctx: &egui::Context,
        catalog_ready: bool,
        hit_count: usize,
    ) -> Vec<TourCommand> {
        if !self.active || self.paused || self.finished {
            return Vec::new();
        }

        if !catalog_ready {
            if !self.started_catalog_wait {
                self.started_catalog_wait = true;
                ctx.request_repaint_after(Duration::from_millis(80));
            }
            return Vec::new();
        }

        let now = Instant::now();
        let mut commands = Vec::new();

        if self.step_started_at.is_none() {
            self.enter_step(0, now, &mut commands);
        }

        let dt = self
            .last_tick
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32().min(0.1))
            .unwrap_or(0.016);
        self.last_tick = Some(now);

        let elapsed = self
            .step_started_at
            .map(|started| now.saturating_duration_since(started).as_secs_f32())
            .unwrap_or(0.0);

        match self.step_index {
            0 => {
                // Type primary FTS query character by character over the first 2.2 s.
                let chars: Vec<char> = self.query_fts_primary.chars().collect();
                let target_len = if chars.is_empty() {
                    0
                } else {
                    (((elapsed - 0.5).max(0.0) / 2.2) * chars.len() as f32)
                        .ceil()
                        .clamp(0.0, chars.len() as f32) as usize
                };
                if target_len != self.last_typed_len {
                    self.last_typed_len = target_len;
                    let partial: String = chars.iter().take(target_len).collect();
                    commands.push(TourCommand::SetQuery(partial));
                }
            }
            1 => {
                // Step down through matches 0..5 every 1.1 s.
                let phase = ((elapsed / 1.1) as usize).min(4);
                if phase != self.last_sub_phase && hit_count > 0 {
                    self.last_sub_phase = phase;
                    let idx = phase.min(hit_count.saturating_sub(1));
                    commands.push(TourCommand::ViewCue(TourCue::SelectMatchIndex(idx)));
                }
            }
            2 => {
                // Apply path scope at 1.4 s, then clear it at 3.8 s.
                if elapsed >= 1.4 && self.last_sub_phase == 0 {
                    self.last_sub_phase = 1;
                    if !self.demo_scope.is_empty() {
                        commands.push(TourCommand::SetPathGlob(self.demo_scope.clone()));
                    }
                } else if elapsed >= 3.8 && self.last_sub_phase == 1 {
                    self.last_sub_phase = 2;
                    commands.push(TourCommand::SetPathGlob(String::new()));
                }
            }
            3 => {
                // Smooth camera pan & gentle zoom-in then back to Fit.
                if (0.7..4.5).contains(&elapsed) {
                    self.camera_angle += dt * 1.4;
                    let dx = self.camera_angle.cos() * 48.0 * dt;
                    let dy = self.camera_angle.sin() * 24.0 * dt;
                    let zoom = if elapsed < 2.6 {
                        1.0 + 0.14 * dt
                    } else {
                        1.0 - 0.08 * dt
                    };
                    commands.push(TourCommand::ViewCue(TourCue::TreePanZoom { dx, dy, zoom }));
                } else if elapsed >= 4.5 && self.last_sub_phase == 0 {
                    self.last_sub_phase = 1;
                    commands.push(TourCommand::ViewCue(TourCue::TreeFit));
                }
            }
            4 => {
                // 0.6 s: expand first hit file -> lazy symbols + quick preview.
                // 2.2 s: select symbol -> glowing cyan reference arcs.
                // 4.8 s: toggle matched-only OFF briefly so full repo tree shows.
                // 6.4 s: toggle matched-only back ON + Fit.
                if elapsed >= 0.6 && self.last_sub_phase == 0 {
                    self.last_sub_phase = 1;
                    commands.push(TourCommand::ViewCue(TourCue::TreeExpandFirstHitFile));
                } else if elapsed >= 2.2 && self.last_sub_phase == 1 {
                    self.last_sub_phase = 2;
                    commands.push(TourCommand::ViewCue(TourCue::TreeSelectSymbol));
                } else if elapsed >= 4.8 && self.last_sub_phase == 2 {
                    self.last_sub_phase = 3;
                    commands.push(TourCommand::ViewCue(TourCue::TreeClearSelection));
                    commands.push(TourCommand::ViewCue(TourCue::TreeMatchedOnly(false)));
                    commands.push(TourCommand::ViewCue(TourCue::TreeFit));
                } else if elapsed >= 6.4 && self.last_sub_phase == 3 {
                    self.last_sub_phase = 4;
                    commands.push(TourCommand::ViewCue(TourCue::TreeMatchedOnly(true)));
                    commands.push(TourCommand::ViewCue(TourCue::TreeFit));
                }
            }
            5 => {
                // Briefly preview Light theme at 2.0 s, then return to Obsidian at 3.8 s.
                if elapsed >= 2.0 && self.last_sub_phase == 0 {
                    self.last_sub_phase = 1;
                    commands.push(TourCommand::SetTheme(crate::theme::ThemeMode::Light));
                } else if elapsed >= 3.8 && self.last_sub_phase == 1 {
                    self.last_sub_phase = 2;
                    commands.push(TourCommand::SetTheme(crate::theme::ThemeMode::Obsidian));
                }
            }
            6 => {
                // Show Add Repo modal briefly, then close it so the user has full control.
                if elapsed >= 0.4 && self.last_sub_phase == 0 {
                    self.last_sub_phase = 1;
                    commands.push(TourCommand::SetAddRepoModal(true));
                } else if elapsed >= 3.4 && self.last_sub_phase == 1 {
                    self.last_sub_phase = 2;
                    commands.push(TourCommand::SetAddRepoModal(false));
                }
            }
            _ => {}
        }

        let step_duration = STEPS[self.step_index].duration_secs;
        if elapsed >= step_duration {
            if self.step_index + 1 < STEPS.len() {
                self.enter_step(self.step_index + 1, now, &mut commands);
            } else {
                self.finished = true;
                commands.push(TourCommand::SetAddRepoModal(false));
                commands.push(TourCommand::SetTheme(crate::theme::ThemeMode::Obsidian));
                commands.push(TourCommand::SetView(super::ViewKind::Split));
            }
        }

        if self.is_playing() {
            // Smooth 30–60 fps cadence during camera animation, lightweight
            // 50 ms tick otherwise. Never schedules repaints when paused/done.
            let next_delay = if self.step_index == 3 {
                Duration::from_millis(16)
            } else {
                Duration::from_millis(50)
            };
            ctx.request_repaint_after(next_delay);
        }

        commands
    }

    fn enter_step(&mut self, index: usize, now: Instant, commands: &mut Vec<TourCommand>) {
        self.step_index = index.min(STEPS.len() - 1);
        self.step_started_at = Some(now);
        self.last_sub_phase = 0;
        self.camera_angle = 0.0;

        match self.step_index {
            0 => {
                self.last_typed_len = 0;
                commands.push(TourCommand::SetAddRepoModal(false));
                commands.push(TourCommand::SetTheme(crate::theme::ThemeMode::Obsidian));
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Fts));
                commands.push(TourCommand::SetPathGlob(String::new()));
                commands.push(TourCommand::SetView(super::ViewKind::Split));
                commands.push(TourCommand::SetQuery(String::new()));
            }
            1 => {
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Fts));
                commands.push(TourCommand::SetView(super::ViewKind::Split));
                commands.push(TourCommand::SetQuery(self.query_fts_primary.clone()));
                commands.push(TourCommand::ViewCue(TourCue::SelectMatchIndex(0)));
            }
            2 => {
                commands.push(TourCommand::SetView(super::ViewKind::Split));
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Regex));
                commands.push(TourCommand::SetQuery(self.query_regex.clone()));
                commands.push(TourCommand::ViewCue(TourCue::SelectMatchIndex(0)));
            }
            3 => {
                commands.push(TourCommand::SetPathGlob(String::new()));
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Fts));
                commands.push(TourCommand::SetQuery(self.query_tree.clone()));
                commands.push(TourCommand::SetView(super::ViewKind::Tree));
                commands.push(TourCommand::ViewCue(TourCue::TreeMatchedOnly(true)));
                commands.push(TourCommand::ViewCue(TourCue::TreeFit));
            }
            4 => {
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Fts));
                commands.push(TourCommand::SetQuery(self.query_symbols.clone()));
                commands.push(TourCommand::SetView(super::ViewKind::Tree));
                commands.push(TourCommand::ViewCue(TourCue::TreeFit));
            }
            5 => {
                commands.push(TourCommand::ViewCue(TourCue::TreeClearSelection));
                commands.push(TourCommand::SetMode(
                    reposearch::search::SearchMode::Literal,
                ));
                commands.push(TourCommand::SetQuery(self.query_literal.clone()));
                commands.push(TourCommand::SetView(super::ViewKind::Map));
            }
            6 => {
                commands.push(TourCommand::SetTheme(crate::theme::ThemeMode::Obsidian));
                commands.push(TourCommand::SetMode(reposearch::search::SearchMode::Fts));
                commands.push(TourCommand::SetQuery(self.query_symbols.clone()));
                commands.push(TourCommand::SetView(super::ViewKind::Split));
            }
            _ => {}
        }
    }

    /// Paints the floating bottom-right guided-tour narrator card.
    pub fn show(&mut self, ctx: &egui::Context, palette: &Palette) -> Vec<TourCommand> {
        if !self.active {
            return Vec::new();
        }

        let mut commands = Vec::new();
        let step = STEPS[self.step_index];
        let progress = if self.finished {
            1.0
        } else {
            let elapsed = self
                .step_started_at
                .map(|started| started.elapsed().as_secs_f32())
                .unwrap_or(0.0);
            ((self.step_index as f32 + (elapsed / step.duration_secs).clamp(0.0, 1.0))
                / STEPS.len() as f32)
                .clamp(0.0, 1.0)
        };

        egui::Area::new(egui::Id::unique("reposearch_guided_tour_card"))
            .order(egui::Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-18.0, -18.0))
            .show(ctx, |ui| {
                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(
                        palette.elevated.r(),
                        palette.elevated.g(),
                        palette.elevated.b(),
                        246,
                    ))
                    .stroke(Stroke::new(1.5, palette.amber))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        ui.set_max_width(430.0);
                        ui.horizontal(|ui| {
                            let badge = if self.finished {
                                "TOUR COMPLETE".to_owned()
                            } else if self.paused {
                                format!("PAUSED · STEP {} / {}", self.step_index + 1, STEPS.len())
                            } else {
                                format!(
                                    "LIVE TOUR · STEP {} / {}",
                                    self.step_index + 1,
                                    STEPS.len()
                                )
                            };
                            ui.label(
                                RichText::new(badge)
                                    .size(10.5)
                                    .strong()
                                    .monospace()
                                    .color(palette.amber),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Take Control ✕").clicked() {
                                        self.active = false;
                                        self.finished = true;
                                        commands.push(TourCommand::SetAddRepoModal(false));
                                        commands.push(TourCommand::SetTheme(
                                            crate::theme::ThemeMode::Obsidian,
                                        ));
                                    }
                                },
                            );
                        });

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(step.title)
                                .size(14.0)
                                .strong()
                                .color(palette.text),
                        );
                        ui.add_space(3.0);
                        ui.label(RichText::new(step.detail).size(12.0).color(palette.muted));
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(step.hint)
                                .size(11.0)
                                .monospace()
                                .color(palette.cyan),
                        );

                        ui.add_space(8.0);
                        ui.add(
                            egui::ProgressBar::new(progress)
                                .desired_height(4.0)
                                .fill(palette.amber),
                        );
                        ui.add_space(6.0);

                        ui.horizontal(|ui| {
                            if self.finished {
                                if ui.button("↻ Replay Tour").clicked() {
                                    self.finished = false;
                                    self.paused = false;
                                    self.last_tick = None;
                                    self.enter_step(0, Instant::now(), &mut commands);
                                    ctx.request_repaint();
                                }
                            } else {
                                let label = if self.paused {
                                    "▶ Resume"
                                } else {
                                    "⏸ Pause"
                                };
                                if ui.button(label).clicked() {
                                    self.paused = !self.paused;
                                    self.last_tick = Some(Instant::now());
                                    if !self.paused {
                                        ctx.request_repaint();
                                    }
                                }
                                if ui.button("Next ▶").clicked() {
                                    self.paused = false;
                                    self.last_tick = Some(Instant::now());
                                    if self.step_index + 1 < STEPS.len() {
                                        self.enter_step(
                                            self.step_index + 1,
                                            Instant::now(),
                                            &mut commands,
                                        );
                                    } else {
                                        self.finished = true;
                                        commands.push(TourCommand::SetAddRepoModal(false));
                                        commands.push(TourCommand::SetTheme(
                                            crate::theme::ThemeMode::Obsidian,
                                        ));
                                        commands.push(TourCommand::SetView(super::ViewKind::Split));
                                    }
                                    ctx.request_repaint();
                                }
                                if ui.button("↻ Replay").clicked() {
                                    self.paused = false;
                                    self.finished = false;
                                    self.last_tick = None;
                                    self.enter_step(0, Instant::now(), &mut commands);
                                    ctx.request_repaint();
                                }
                            }
                        });
                    });
            });

        commands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_tour_emits_no_commands_and_no_repaints() {
        let ctx = egui::Context::default();
        let mut tour = TourState::inactive();
        assert!(!tour.is_visible());
        assert!(!tour.is_playing());
        assert!(tour.tick(&ctx, true, 10).is_empty());
    }

    #[test]
    fn active_tour_starts_on_step_zero_once_catalog_is_ready() {
        let ctx = egui::Context::default();
        let mut tour = TourState::started();
        assert!(tour.is_visible());
        assert!(tour.is_playing());
        let commands = tour.tick(&ctx, true, 12);
        assert!(commands
            .iter()
            .any(|cmd| matches!(cmd, TourCommand::SetView(super::super::ViewKind::Split))));
    }
}
