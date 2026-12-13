#![forbid(unsafe_code)]

//! Native `eframe`/`glow` shell for `reposearch-gui` (SPEC D-02, STORIES S-14).
//!
//! Startup is intentionally cheap: CLI/config parsing and the initial window
//! happen immediately, the command bar paints on frame one, and the catalog is
//! loaded asynchronously by the headless `DbWorker`. `--exit-after-first-frame`
//! prints the PS-12 startup diagnostic and closes cleanly.

mod app;
mod theme;
mod ui;

use std::{path::PathBuf, time::Instant};

use clap::Parser;
use eframe::egui;

/// Native desktop shell for offline local multi-repository code search.
#[derive(Debug, Parser)]
#[command(
    name = "reposearch-gui",
    version,
    about = "Native desktop GUI for offline local multi-repository code search"
)]
struct Cli {
    /// Data directory containing config.toml and index.db.
    ///
    /// Defaults to $REPOSEARCH_DATA_DIR, then the platform data directory used
    /// by the `reposearch` CLI.
    #[arg(long, value_name = "PATH")]
    data_dir: Option<PathBuf>,

    /// Print startup-to-first-frame milliseconds and exit after one frame.
    #[arg(long)]
    exit_after_first_frame: bool,

    /// Launch an interactive guided walkthrough demonstrating search, views,
    /// branching tree canvas, radar minimap, reference arcs, and repo setup.
    #[arg(long)]
    tour: bool,
}

fn main() -> eframe::Result {
    // Captured as close to process entry as the runtime allows; PS-12's
    // external wrapper measures the remaining exec-to-main time.
    let started_at = Instant::now();
    let cli = Cli::parse();

    let data_dir = match reposearch::config::resolve_data_dir(cli.data_dir.as_deref()) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("reposearch-gui: could not resolve data directory: {error}");
            std::process::exit(2);
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([720.0, 480.0])
            .with_app_id("reposearch-gui")
            .with_title("reposearch-gui"),
        // SPEC D-02: glow is the default backend. `wgpu-backend` is opt-in and
        // never affects default builds.
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    let app_options = app::AppOptions {
        data_dir,
        exit_after_first_frame: cli.exit_after_first_frame,
        start_tour: cli.tour,
        started_at,
    };

    eframe::run_native(
        "reposearch-gui",
        options,
        Box::new(move |creation_context| {
            let mut state = app::AppState::new(app_options);
            state.attach_worker(&creation_context.egui_ctx);
            Ok(Box::new(RepoSearchApp { state }))
        }),
    )
}

/// `eframe` application wrapper; all logic lives in [`app::AppState`] so it can
/// be exercised headlessly in unit tests.
struct RepoSearchApp {
    state: app::AppState,
}

impl eframe::App for RepoSearchApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.state.show(ui);
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }
}
