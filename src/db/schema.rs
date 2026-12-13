#![forbid(unsafe_code)]

//! Canonical SQLite schema for `reposearch` (SPEC.md §3).
//!
//! The schema is applied exactly once, inside the migration transaction that
//! moves `PRAGMA user_version` from 0 to 1. `fts_unicode` and `fts_trigram`
//! index only `chunks.content`; repository and extension filters are applied by
//! joining `chunks` on the FTS rowid (D-09, D-10, D-16). Deletes are always
//! explicit (D-04), so the sync triggers below fire for every chunk removal.

use std::sync::OnceLock;

use rusqlite::Connection;

/// DDL for schema version 1. Table order matters: the external-content FTS
/// tables and their triggers reference `chunks` and must be created after it.
pub const SCHEMA_V1: &str = r#"
CREATE TABLE repos(
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  root_path TEXT NOT NULL UNIQUE,
  root_dev INTEGER NOT NULL,
  root_ino INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  last_indexed_at INTEGER,
  last_index_status TEXT NOT NULL DEFAULT 'never',
  file_count INTEGER NOT NULL DEFAULT 0,
  chunk_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE files(
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repos(id),
  rel_path TEXT NOT NULL,
  ext TEXT NOT NULL,
  mtime_ns INTEGER NOT NULL,
  ctime_ns INTEGER NOT NULL,
  size_bytes INTEGER NOT NULL,
  sha256 BLOB NOT NULL,
  line_count INTEGER NOT NULL,
  UNIQUE(repo_id, rel_path)
);
CREATE INDEX idx_files_repo_path ON files(repo_id, rel_path);

CREATE TABLE chunks(
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id),
  repo_id INTEGER NOT NULL,
  ext TEXT NOT NULL,
  rel_path TEXT NOT NULL,
  chunk_seq INTEGER NOT NULL,
  start_line INTEGER NOT NULL,
  primary_end_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  start_byte INTEGER NOT NULL,
  primary_byte_len INTEGER NOT NULL,
  content TEXT NOT NULL
);
CREATE INDEX idx_chunks_file_seq ON chunks(file_id, chunk_seq);
CREATE INDEX idx_chunks_repo_ext ON chunks(repo_id, ext, id);

CREATE VIRTUAL TABLE fts_unicode USING fts5(
  content,
  content='chunks', content_rowid='id',
  tokenize="unicode61 remove_diacritics 0"
);

CREATE VIRTUAL TABLE fts_trigram USING fts5(
  content,
  content='chunks', content_rowid='id',
  detail='none',
  tokenize="trigram case_sensitive 0"
);

CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO fts_unicode(rowid, content) VALUES (new.id, new.content);
  INSERT INTO fts_trigram(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO fts_unicode(fts_unicode, rowid, content) VALUES ('delete', old.id, old.content);
  INSERT INTO fts_trigram(fts_trigram, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO fts_unicode(fts_unicode, rowid, content) VALUES ('delete', old.id, old.content);
  INSERT INTO fts_unicode(rowid, content) VALUES (new.id, new.content);
  INSERT INTO fts_trigram(fts_trigram, rowid, content) VALUES ('delete', old.id, old.content);
  INSERT INTO fts_trigram(rowid, content) VALUES (new.id, new.content);
END;

CREATE TABLE index_runs(
  id INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL,
  started_at INTEGER NOT NULL,
  finished_at INTEGER,
  status TEXT NOT NULL,
  files_scanned INTEGER NOT NULL DEFAULT 0,
  files_changed INTEGER NOT NULL DEFAULT 0,
  files_pruned INTEGER NOT NULL DEFAULT 0,
  error_summary TEXT
);
"#;

/// Create every schema-v1 object on `conn`.
///
/// The caller (the migration runner) is responsible for wrapping this in a
/// transaction and recording `PRAGMA user_version = 1`.
pub fn create_v1(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(SCHEMA_V1)
}

static FTS5_SELF_TEST: OnceLock<Result<(), String>> = OnceLock::new();

/// Startup self-test for D-01: verify that the linked SQLite build provides
/// FTS5 and the `trigram` tokenizer, using a throwaway in-memory database.
///
/// The result is memoized for the lifetime of the process so subsequent DB
/// opens do not pay for a second probe.
pub fn verify_fts5_support() -> Result<(), String> {
    FTS5_SELF_TEST.get_or_init(run_fts5_self_test).clone()
}

fn run_fts5_self_test() -> Result<(), String> {
    let conn = Connection::open_in_memory().map_err(|error| error.to_string())?;
    conn.execute_batch("CREATE VIRTUAL TABLE tmp USING fts5(x, tokenize='trigram');")
        .map_err(|error| error.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::db::{migrations, test_support::TestDir, Db};

    #[test]
    fn bundled_sqlite_supports_fts5_and_trigram() {
        verify_fts5_support().expect("bundled SQLite must provide FTS5 + trigram");
    }

    #[test]
    fn schema_creates_expected_tables_indexes_and_triggers() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");
        let conn = db.conn();

        let names = |object_type: &str| -> Vec<String> {
            let mut stmt = conn
                .prepare("SELECT name FROM sqlite_master WHERE type = ?1 ORDER BY name")
                .expect("prepare sqlite_master query");
            let rows = stmt
                .query_map([object_type], |row| row.get::<_, String>(0))
                .expect("query sqlite_master");
            rows.map(|row| row.expect("read sqlite_master row"))
                .collect()
        };

        let tables = names("table");
        for expected in [
            "repos",
            "files",
            "chunks",
            "index_runs",
            "fts_unicode",
            "fts_trigram",
        ] {
            assert!(
                tables.iter().any(|name| name == expected),
                "missing table {expected}: {tables:?}"
            );
        }

        let indexes = names("index");
        for expected in [
            "idx_files_repo_path",
            "idx_chunks_file_seq",
            "idx_chunks_repo_ext",
        ] {
            assert!(
                indexes.iter().any(|name| name == expected),
                "missing index {expected}: {indexes:?}"
            );
        }

        let triggers = names("trigger");
        for expected in ["chunks_ai", "chunks_ad", "chunks_au"] {
            assert!(
                triggers.iter().any(|name| name == expected),
                "missing trigger {expected}: {triggers:?}"
            );
        }

        assert_eq!(
            db.schema_version().expect("schema version"),
            migrations::CURRENT_SCHEMA_VERSION
        );
    }

    #[test]
    fn schema_has_required_columns_and_no_cascades() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");
        let conn = db.conn();

        let columns = |table: &str| -> Vec<String> {
            let mut stmt = conn
                .prepare(&format!("PRAGMA table_info({table})"))
                .expect("prepare table_info");
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .expect("query table_info");
            rows.map(|row| row.expect("read table_info row")).collect()
        };

        let repo_columns = columns("repos");
        for expected in ["root_dev", "root_ino", "last_index_status", "file_count"] {
            assert!(
                repo_columns.iter().any(|name| name == expected),
                "{repo_columns:?}"
            );
        }
        let file_columns = columns("files");
        assert!(
            file_columns.iter().any(|name| name == "ctime_ns"),
            "{file_columns:?}"
        );
        let chunk_columns = columns("chunks");
        for expected in [
            "primary_end_line",
            "end_line",
            "start_byte",
            "primary_byte_len",
        ] {
            assert!(
                chunk_columns.iter().any(|name| name == expected),
                "missing chunks.{expected}: {chunk_columns:?}"
            );
        }

        let cascade_objects: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE sql LIKE '%ON DELETE CASCADE%'",
                [],
                |row| row.get(0),
            )
            .expect("scan sqlite_master for cascades");
        assert_eq!(cascade_objects, 0, "D-04 forbids ON DELETE CASCADE");

        for table in ["files", "chunks"] {
            let mut stmt = conn
                .prepare(&format!("PRAGMA foreign_key_list({table})"))
                .expect("prepare foreign_key_list");
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(6))
                .expect("query foreign_key_list");
            for on_delete in rows {
                assert_eq!(on_delete.expect("read on_delete"), "NO ACTION");
            }
        }
    }

    #[test]
    fn fts_tables_index_content_only() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");
        let conn = db.conn();

        for table in ["fts_unicode", "fts_trigram"] {
            let sql: String = conn
                .query_row(
                    "SELECT sql FROM sqlite_master WHERE name = ?1",
                    [table],
                    |row| row.get(0),
                )
                .expect("read FTS DDL");
            assert!(sql.contains("content='chunks'"), "{table}: {sql}");
            assert!(sql.contains("content_rowid='id'"), "{table}: {sql}");
            assert!(!sql.contains("repo_token"), "{table}: {sql}");
            assert!(!sql.contains("ext_token"), "{table}: {sql}");
            assert!(!sql.contains("rel_path"), "{table}: {sql}");
        }

        let trigram_sql: String = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name = 'fts_trigram'",
                [],
                |row| row.get(0),
            )
            .expect("read trigram DDL");
        assert!(trigram_sql.contains("detail='none'"));
        assert!(trigram_sql.contains("trigram case_sensitive 0"));
    }
}
