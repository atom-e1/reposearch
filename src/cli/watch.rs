#![forbid(unsafe_code)]

//! `reposearch watch` (S-08).
//!
//! The writer lock, filesystem watcher, debounce loop, reconcile path, and
//! clean `SIGINT`/`SIGTERM` shutdown all live in [`crate::watch`]. This command
//! is the thin CLI adapter.

use std::path::Path;

use crate::{error::Result, watch};

/// Run watch mode until a termination signal arrives.
pub fn run(data_dir: &Path) -> Result<()> {
    watch::run(data_dir)?;
    Ok(())
}
