#![forbid(unsafe_code)]

//! Headless core logic for `reposearch-gui`.
//!
//! This crate deliberately has zero dependency on any GUI framework
//! (`egui`, `eframe`, `glow`, `wgpu`, or `winit`). Search orchestration,
//! catalog snapshots, layout math, symbol scanning, and security-sensitive
//! file hydration live here so they can be compiled and tested headlessly.
//!
//! S-01..S-13 provide the catalog snapshot, hit overlay, GUI config, safe
//! editor launcher, unified database worker with freshness monitoring, admin
//! worker, identity-pinned live-file worker + bounded UI hydration map,
//! multi-language lexical symbol scanner + minimap, squarified treemap,
//! branching-tree layout, pan/zoom camera, and bounded best-effort reference
//! arcs.

pub mod branch_tree;
pub mod camera;
pub mod catalog;
pub mod config;
pub mod editor;
pub mod hits;
pub mod lexer;
pub mod live_file;
pub mod minimap;
pub mod ref_arcs;
pub mod treemap;
pub mod worker;

/// SPEC D-13 refers to the lexical scanner as `reposearch-gui-core::symbols`;
/// the implementation lives in [`lexer`] per STORIES S-08.
pub use lexer as symbols;

pub use live_file::{clamp_utf8_span, HydratedFile, LiveFileService};
pub use minimap::MinimapSummary;
pub use worker::live_file_worker::{HydrationMap, HydrationState};

/// Version reported by workspace diagnostics.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::CRATE_VERSION;

    #[test]
    fn crate_root_is_available() {
        assert!(!CRATE_VERSION.is_empty());
    }
}
