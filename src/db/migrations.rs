#![forbid(unsafe_code)]

//! Schema migration gate driven by `PRAGMA user_version`.
//!
//! Only version 1 exists today, but the runner is written as an ordered list so
//! later stories can append migrations without changing the open paths.

use rusqlite::{Connection, TransactionBehavior};

use super::{schema, DbError};

/// Schema version this binary understands and creates.
pub const CURRENT_SCHEMA_VERSION: i64 = 1;

type Migration = fn(&Connection) -> rusqlite::Result<()>;

const MIGRATIONS: &[(i64, Migration)] = &[(1, schema::create_v1)];

/// Read the persisted schema version.
pub fn schema_version(conn: &Connection) -> Result<i64, DbError> {
    Ok(conn.pragma_query_value(None, "user_version", |row| row.get(0))?)
}

/// Migrate `conn` up to [`CURRENT_SCHEMA_VERSION`].
///
/// Each migration and its `user_version` bump commit atomically. A database
/// written by a newer binary is rejected instead of being opened or modified.
pub fn migrate(conn: &mut Connection) -> Result<(), DbError> {
    let current = schema_version(conn)?;
    if current > CURRENT_SCHEMA_VERSION {
        return Err(DbError::SchemaTooNew {
            found: current,
            supported: CURRENT_SCHEMA_VERSION,
        });
    }
    if current == CURRENT_SCHEMA_VERSION {
        return Ok(());
    }

    for (version, apply) in MIGRATIONS {
        if *version <= current {
            continue;
        }
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        apply(&tx)?;
        tx.pragma_update(None, "user_version", *version)?;
        tx.commit()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::db::test_support::TestDir;

    #[test]
    fn fresh_database_is_migrated_to_current_version() {
        let dir = TestDir::new();
        let mut conn =
            Connection::open(crate::db::db_path(dir.path())).expect("open raw connection");
        assert_eq!(schema_version(&conn).expect("initial version"), 0);

        migrate(&mut conn).expect("migrate fresh database");

        assert_eq!(
            schema_version(&conn).expect("migrated version"),
            CURRENT_SCHEMA_VERSION
        );
        let chunks_table: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'chunks'",
                [],
                |row| row.get(0),
            )
            .expect("find chunks table");
        assert_eq!(chunks_table, 1);
    }

    #[test]
    fn migration_is_idempotent() {
        let dir = TestDir::new();
        let mut conn =
            Connection::open(crate::db::db_path(dir.path())).expect("open raw connection");

        migrate(&mut conn).expect("first migration");
        migrate(&mut conn).expect("second migration is a no-op");

        assert_eq!(
            schema_version(&conn).expect("schema version"),
            CURRENT_SCHEMA_VERSION
        );
    }

    #[test]
    fn newer_schema_version_is_rejected() {
        let dir = TestDir::new();
        let mut conn =
            Connection::open(crate::db::db_path(dir.path())).expect("open raw connection");
        conn.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION + 1)
            .expect("simulate newer schema");

        let error = migrate(&mut conn).expect_err("newer schema must be rejected");
        assert!(matches!(
            &error,
            DbError::SchemaTooNew {
                found,
                supported: CURRENT_SCHEMA_VERSION,
            } if *found == CURRENT_SCHEMA_VERSION + 1
        ));
        assert!(error.to_string().contains("newer"));
    }

    #[test]
    fn schema_version_reads_pragma() {
        let dir = TestDir::new();
        let conn = Connection::open(crate::db::db_path(dir.path())).expect("open raw connection");
        assert_eq!(schema_version(&conn).expect("read version"), 0);
        conn.pragma_update(None, "user_version", 7)
            .expect("set user_version");
        assert_eq!(schema_version(&conn).expect("read version"), 7);
    }
}
