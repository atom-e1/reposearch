#![forbid(unsafe_code)]

//! `reposearch add` and `reposearch remove` (S-05, D-19, D-20).
//!
//! Both commands are writers: `main` acquires the process-lifetime writer
//! lock before dispatching here (D-17). The registry logic itself lives in
//! [`crate::repo`] so it can be shared with future MCP/status code.

use std::path::Path;

use crate::{
    cli::{AddArgs, RemoveArgs},
    db::Db,
    error::Result,
    repo,
};

/// Register a repository root (D-13, D-19, D-20).
pub fn add(data_dir: &Path, args: &AddArgs) -> Result<()> {
    let mut db = Db::open_rw(data_dir)?;
    let record = repo::add_repo(db.conn_mut(), &args.dir, args.name.as_deref())?;
    println!(
        "added repository '{}' at {}",
        record.name,
        record.root_path.display()
    );
    Ok(())
}

/// Remove a repository by name or directory path (D-20).
///
/// A target that is not registered is a deliberate no-op with a clear message
/// and exit code `0` (FT-04).
pub fn remove(data_dir: &Path, args: &RemoveArgs) -> Result<()> {
    let mut db = Db::open_rw(data_dir)?;
    match repo::remove_repo(db.conn_mut(), &args.repo)? {
        Some(removal) => {
            println!(
                "removed repository '{}' at {} ({} files, {} chunks)",
                removal.repo.name,
                removal.repo.root_path.display(),
                removal.files_deleted,
                removal.chunks_deleted
            );
        }
        None => {
            println!(
                "repository '{}' is not registered; nothing to remove",
                args.repo
            );
        }
    }
    Ok(())
}
