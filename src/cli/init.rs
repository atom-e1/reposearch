#![forbid(unsafe_code)]

//! `reposearch init` (S-05, S-02).
//!
//! Creates the data directory, writes `config.toml` with validated defaults
//! when it is absent, and applies every pending schema migration. Re-running
//! `init` against an up-to-date data directory is a no-op (FT-01).

use std::path::Path;

use crate::{config, db::Db, error::Result};

/// Initialize the data directory and index database.
pub fn run(data_dir: &Path) -> Result<()> {
    config::write_default(data_dir)?;
    let _config = config::load(data_dir)?;
    let db = Db::initialize(data_dir)?;

    println!(
        "initialized reposearch at {} (schema version {})",
        data_dir.display(),
        db.schema_version()?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::db::test_support::TestDir;

    #[test]
    fn init_creates_config_and_database_and_is_idempotent() {
        let dir = TestDir::new();
        let data_dir = dir.path().join("data");

        run(&data_dir).expect("first init");
        run(&data_dir).expect("second init is a no-op");

        assert!(data_dir.join("config.toml").is_file());
        assert!(crate::db::database_exists(&data_dir));

        let db = Db::open_ro(&data_dir).expect("open initialized database read-only");
        assert_eq!(db.schema_version().expect("schema version"), 1);
        db.integrity_check().expect("integrity check");
    }
}
