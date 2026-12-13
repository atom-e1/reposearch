#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::search::types::SearchMode;

pub mod index;
pub mod init;
pub mod repo_cmd;
pub mod search;
pub mod status;
pub mod watch;

#[derive(Debug, Parser)]
#[command(
    name = "reposearch",
    version,
    about = "Offline local multi-repository code search"
)]
pub struct Cli {
    /// Data directory containing the database and config.toml.
    #[arg(long, global = true, value_name = "DIR")]
    pub data_dir: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    Init,
    Add(AddArgs),
    Remove(RemoveArgs),
    Index(IndexArgs),
    Watch,
    Status(StatusArgs),
    Search(SearchArgs),
    Mcp,
}

#[derive(Debug, Args)]
pub struct AddArgs {
    /// Repository root directory to register.
    pub dir: PathBuf,
    /// Explicit repository name (defaults to the canonical directory basename).
    #[arg(long)]
    pub name: Option<String>,
}

#[derive(Debug, Args)]
pub struct RemoveArgs {
    /// Registered repository name or directory path.
    pub repo: String,
}

#[derive(Debug, Args)]
pub struct IndexArgs {
    #[arg(long)]
    pub verify_hashes: bool,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Emit the status report as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, Args)]
pub struct SearchArgs {
    /// Search query: FTS5 expression, literal substring, or regex source.
    pub query: String,

    /// Search mode.
    #[arg(long, value_enum, default_value_t = SearchMode::Fts)]
    pub mode: SearchMode,

    /// Limit results to a registered repository name (or canonical root path).
    #[arg(long, value_name = "REPO")]
    pub repo: Option<String>,

    /// Glob filter applied to repository-relative paths.
    #[arg(long, value_name = "GLOB")]
    pub path: Option<String>,

    /// File extension filter without the leading dot (for example `rs`).
    #[arg(long, value_name = "EXT")]
    pub ext: Option<String>,

    /// Maximum number of match occurrences to return (1..=500).
    #[arg(
        long,
        default_value_t = crate::search::DEFAULT_LIMIT,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=500)
    )]
    pub limit: usize,

    /// Context lines before and after each match (0..=20).
    #[arg(
        long,
        default_value_t = 0,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=20)
    )]
    pub context: usize,

    /// Case-insensitive literal/regex matching (FTS is always token-folded).
    #[arg(short = 'i', long = "ignore-case", conflicts_with = "case_sensitive")]
    pub ignore_case: bool,

    /// Force case-sensitive literal/regex matching (the default).
    #[arg(long = "case-sensitive", conflicts_with = "ignore_case")]
    pub case_sensitive: bool,

    /// Emit the stable JSON result schema instead of the human table.
    #[arg(long)]
    pub json: bool,

    /// Raise the bounded fallback scan budget for this query (D-11).
    #[arg(long = "allow-broad")]
    pub allow_broad: bool,
}
