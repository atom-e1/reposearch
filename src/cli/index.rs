#![forbid(unsafe_code)]

//! `reposearch index` (S-07).
//!
//! The process-lifetime writer lock is acquired by `main` before dispatch
//! (D-17). This command opens the writer profile, runs the bounded indexing
//! pipeline for every registered repository, and prints one summary line per
//! repository.

use std::path::Path;

use crate::{
    cli::IndexArgs,
    config,
    db::Db,
    error::Result,
    indexer::{self, IndexOptions, IndexReport, IndexRunStatus},
};

/// Index every registered repository in name order.
pub fn run(data_dir: &Path, args: &IndexArgs) -> Result<()> {
    let config = config::load(data_dir)?;
    let mut db = Db::open_rw(data_dir)?;
    let options = IndexOptions {
        verify_hashes: args.verify_hashes,
    };
    let reports = indexer::index_all(db.conn_mut(), &config, &options)?;

    if reports.is_empty() {
        println!("no repositories registered; run `reposearch add <dir>` first");
        return Ok(());
    }

    for report in &reports {
        print_report(report);
    }

    let files_changed: u64 = reports.iter().map(|report| report.files_changed).sum();
    let files_pruned: u64 = reports.iter().map(|report| report.files_pruned).sum();
    let stale = reports
        .iter()
        .filter(|report| report.status == IndexRunStatus::Stale)
        .count();
    println!(
        "indexed {} repositories: {} files changed, {} pruned{}",
        reports.len(),
        files_changed,
        files_pruned,
        if stale > 0 {
            format!(", {stale} stale")
        } else {
            String::new()
        }
    );
    Ok(())
}

fn print_report(report: &IndexReport) {
    println!(
        "{}: {} scanned, {} changed, {} pruned, {} skipped, {} retained, status={}{}",
        report.repo_name,
        report.files_scanned,
        report.files_changed,
        report.files_pruned,
        report.files_skipped,
        report.files_retained,
        report.status.as_str(),
        if report.traversal_errors > 0 {
            format!(
                " ({} traversal errors; pruning skipped)",
                report.traversal_errors
            )
        } else {
            String::new()
        }
    );
}
