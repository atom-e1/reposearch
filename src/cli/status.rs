#![forbid(unsafe_code)]

//! `reposearch status [--json]` (S-05).
//!
//! Reports database/WAL sizes, the schema version, and per-repository file and
//! chunk counts plus the last index time/status. The JSON form is the stable
//! machine-readable schema; the human form is a compact table.

use std::path::Path;

use crate::{
    cli::StatusArgs,
    db::Db,
    error::{AppError, Result},
    repo::{self, StatusReport},
};

/// Print the status report for `data_dir`.
pub fn run(data_dir: &Path, args: &StatusArgs) -> Result<()> {
    let db = Db::open_ro(data_dir)?;
    let report = repo::status(&db)?;

    if args.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|error| AppError::Message(format!("could not encode status JSON: {error}")))?;
        println!("{json}");
    } else {
        print_human(&report);
    }
    Ok(())
}

fn print_human(report: &StatusReport) {
    println!("database: {}", report.db_path);
    println!("db size: {}", format_bytes(report.db_size_bytes));
    println!("wal size: {}", format_bytes(report.wal_size_bytes));
    println!("schema version: {}", report.schema_version);
    println!("repositories: {}", report.repos.len());

    if report.repos.is_empty() {
        return;
    }

    println!();
    println!(
        "{:<24} {:>8} {:>8} {:>14} {:<8} ROOT",
        "NAME", "FILES", "CHUNKS", "LAST INDEXED", "STATUS"
    );
    for repo in &report.repos {
        let last_indexed = repo
            .last_indexed_at
            .map(|timestamp| timestamp.to_string())
            .unwrap_or_else(|| "-".to_owned());
        println!(
            "{:<24} {:>8} {:>8} {:>14} {:<8} {}",
            repo.name,
            repo.file_count,
            repo.chunk_count,
            last_indexed,
            repo.last_index_status,
            repo.root_path
        );
    }
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;

    let value = bytes as f64;
    if value >= GIB {
        format!("{:.1} GiB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.1} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}
