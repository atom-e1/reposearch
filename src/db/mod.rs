#![forbid(unsafe_code)]

//! SQLite engine, schema ownership, migrations, and writer locking (S-02).
//!
//! `Db::open_rw` is the writer profile: WAL, `synchronous=NORMAL`, foreign keys
//! on, 5 s busy timeout, 32 KiB page cache, mmap disabled, autocheckpoint 1000.
//! `Db::open_ro` is the reader profile used by `search` and `mcp`: a real
//! `SQLITE_OPEN_READ_ONLY` connection with `query_only=ON`, 1 s busy timeout,
//! 16 KiB page cache, and 64 MiB mmap (D-18).

pub mod lock;
pub mod migrations;
pub mod schema;

use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
};

use rusqlite::{Connection, OpenFlags};
use thiserror::Error;

use crate::repo::RepoRecord;

/// File name of the SQLite index inside the data directory.
pub const DB_FILE_NAME: &str = "index.db";

/// Failure modes for opening or checking the index database.
#[derive(Debug, Error)]
pub enum DbError {
    #[error("database I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("no initialized index database at {path}; run `reposearch init` first")]
    NotInitialized { path: PathBuf },

    #[error(
        "index database schema version {found} is newer than supported version {supported}; upgrade reposearch"
    )]
    SchemaTooNew { found: i64, supported: i64 },

    #[error(
        "index database schema version {found} is older than supported version {supported}; run `reposearch init` to migrate it"
    )]
    SchemaTooOld { found: i64, supported: i64 },

    #[error(
        "SQLite FTS5/trigram self-test failed: {0}; reposearch requires a SQLite build with FTS5 and the trigram tokenizer"
    )]
    Fts5SelfTestFailed(String),

    #[error("index database integrity check failed: {0}")]
    IntegrityCheckFailed(String),

    #[error("inconsistent index row: {0}")]
    InvalidIndex(String),
}

/// Path of the index database for `data_dir`.
pub fn db_path(data_dir: &Path) -> PathBuf {
    data_dir.join(DB_FILE_NAME)
}

/// Whether `data_dir` contains an index database file.
pub fn database_exists(data_dir: &Path) -> bool {
    db_path(data_dir).is_file()
}

/// One indexed file's lightweight metadata row for the GUI catalog (D-03.2).
///
/// Carries the indexed `files.mtime_ns` so the GUI computes the stale badge
/// without issuing a per-file database query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileMeta {
    /// `files.id`.
    pub file_id: i64,
    /// Repository-relative path.
    pub rel_path: String,
    /// Lowercase extension without the dot.
    pub ext: String,
    /// Indexed file size in bytes.
    pub size_bytes: u64,
    /// Indexed modification time in nanoseconds.
    pub mtime_ns: i64,
}

/// One read-only snapshot of the workspace catalog plus the connection's
/// `PRAGMA data_version` value observed in the same read snapshot (D-03.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceCatalog {
    /// Registered repositories ordered by `repos.id`.
    pub repos: Vec<RepoRecord>,
    /// Per-repository files ordered by `(repo_id, rel_path)`.
    ///
    /// Every repository has an entry, even when it currently has zero files.
    pub files_by_repo: HashMap<i64, Vec<FileMeta>>,
    /// `PRAGMA data_version` observed inside the same read snapshot.
    pub data_version: i64,
}

/// Load the full workspace catalog in one read-only snapshot.
///
/// The repository rows, file metadata rows, and `PRAGMA data_version` are all
/// read inside a single deferred read transaction when the connection is in
/// autocommit mode. No per-file follow-up queries are needed.
pub fn load_workspace_catalog(conn: &Connection) -> Result<WorkspaceCatalog, DbError> {
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        load_workspace_catalog_in_snapshot(&transaction)
    } else {
        load_workspace_catalog_in_snapshot(conn)
    }
}

fn load_workspace_catalog_in_snapshot(conn: &Connection) -> Result<WorkspaceCatalog, DbError> {
    let data_version: i64 = conn.pragma_query_value(None, "data_version", |row| row.get(0))?;

    let mut repo_stmt = conn.prepare(
        "SELECT id, name, root_path, root_dev, root_ino, created_at, \
         last_indexed_at, last_index_status, file_count, chunk_count \
         FROM repos ORDER BY id",
    )?;
    let repos = repo_stmt
        .query_map([], |row| {
            Ok(RepoRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                root_path: PathBuf::from(row.get::<_, String>(2)?),
                root_dev: row.get(3)?,
                root_ino: row.get(4)?,
                created_at: row.get(5)?,
                last_indexed_at: row.get(6)?,
                last_index_status: row.get(7)?,
                file_count: row.get(8)?,
                chunk_count: row.get(9)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(repo_stmt);

    let mut files_by_repo: HashMap<i64, Vec<FileMeta>> =
        repos.iter().map(|repo| (repo.id, Vec::new())).collect();

    let mut file_stmt = conn.prepare(
        "SELECT id, repo_id, rel_path, ext, size_bytes, mtime_ns \
         FROM files ORDER BY repo_id, rel_path",
    )?;
    let mut rows = file_stmt.query([])?;
    while let Some(row) = rows.next()? {
        let repo_id: i64 = row.get(1)?;
        let file_id: i64 = row.get(0)?;
        let size_bytes: i64 = row.get(4)?;
        let file = FileMeta {
            file_id,
            rel_path: row.get(2)?,
            ext: row.get(3)?,
            size_bytes: u64::try_from(size_bytes).map_err(|_| {
                DbError::InvalidIndex(format!(
                    "files.id {file_id} has negative size_bytes {size_bytes}"
                ))
            })?,
            mtime_ns: row.get(5)?,
        };
        files_by_repo.entry(repo_id).or_default().push(file);
    }

    Ok(WorkspaceCatalog {
        repos,
        files_by_repo,
        data_version,
    })
}

/// An open SQLite connection with its access profile applied.
#[derive(Debug)]
pub struct Db {
    conn: Connection,
    path: PathBuf,
    read_only: bool,
}

impl Db {
    /// Create the data directory and database if needed, applying all pending
    /// migrations. Re-running this against a current database is a no-op.
    pub fn initialize(data_dir: &Path) -> Result<Self, DbError> {
        Self::open_rw(data_dir)
    }

    /// Open (or create) the index database for writers and migrate it.
    ///
    /// A database written by a newer binary is rejected before any pragma that
    /// could modify the file is applied.
    pub fn open_rw(data_dir: &Path) -> Result<Self, DbError> {
        schema::verify_fts5_support().map_err(DbError::Fts5SelfTestFailed)?;

        fs::create_dir_all(data_dir).map_err(|source| DbError::Io {
            path: data_dir.to_path_buf(),
            source,
        })?;

        let path = db_path(data_dir);
        let mut conn = Connection::open(&path)?;

        let version = migrations::schema_version(&conn)?;
        if version > migrations::CURRENT_SCHEMA_VERSION {
            return Err(DbError::SchemaTooNew {
                found: version,
                supported: migrations::CURRENT_SCHEMA_VERSION,
            });
        }

        apply_rw_pragmas(&conn)?;
        migrations::migrate(&mut conn)?;

        Ok(Self {
            conn,
            path,
            read_only: false,
        })
    }

    /// Open an existing index database read-only with the D-18 profile.
    ///
    /// Fails fast with [`DbError::NotInitialized`] when the database does not
    /// exist, and refuses schemas that are newer or older than this binary.
    pub fn open_ro(data_dir: &Path) -> Result<Self, DbError> {
        Self::open_ro_with_pragmas(data_dir, apply_ro_pragmas)
    }

    /// Open an existing index database read-only with the GUI memory profile
    /// (D-02b): `query_only=ON`, `mmap_size=0`, `cache_size=-8192`
    /// (8 MiB), and `busy_timeout=50`.
    ///
    /// Schema-version validation and the FTS5 self-test are identical to
    /// [`Db::open_ro`]; only the memory/busy-timeout pragmas differ.
    pub fn open_ro_gui(data_dir: &Path) -> Result<Self, DbError> {
        Self::open_ro_with_pragmas(data_dir, apply_ro_gui_pragmas)
    }

    fn open_ro_with_pragmas(
        data_dir: &Path,
        apply_pragmas: fn(&Connection) -> Result<(), DbError>,
    ) -> Result<Self, DbError> {
        schema::verify_fts5_support().map_err(DbError::Fts5SelfTestFailed)?;

        let path = db_path(data_dir);
        if !path.is_file() {
            return Err(DbError::NotInitialized { path });
        }

        let conn = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;

        let version = migrations::schema_version(&conn)?;
        if version == 0 {
            return Err(DbError::NotInitialized { path });
        }
        if version > migrations::CURRENT_SCHEMA_VERSION {
            return Err(DbError::SchemaTooNew {
                found: version,
                supported: migrations::CURRENT_SCHEMA_VERSION,
            });
        }
        if version < migrations::CURRENT_SCHEMA_VERSION {
            return Err(DbError::SchemaTooOld {
                found: version,
                supported: migrations::CURRENT_SCHEMA_VERSION,
            });
        }

        apply_pragmas(&conn)?;

        Ok(Self {
            conn,
            path,
            read_only: true,
        })
    }

    /// Borrow the underlying connection.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Mutably borrow the underlying connection (needed for transactions).
    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    /// Path of the open database file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether this connection was opened with the read-only profile.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Read `PRAGMA user_version` from this connection.
    pub fn schema_version(&self) -> Result<i64, DbError> {
        migrations::schema_version(&self.conn)
    }

    /// Run `PRAGMA integrity_check` and require the canonical `ok` result.
    pub fn integrity_check(&self) -> Result<(), DbError> {
        let result: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
        if result.eq_ignore_ascii_case("ok") {
            Ok(())
        } else {
            Err(DbError::IntegrityCheckFailed(result))
        }
    }

    /// Run the FTS5 external-content integrity check for both indexes.
    ///
    /// This is a write operation (FTS5's special `integrity-check` command) and
    /// therefore requires a read-write connection.
    pub fn verify_fts_integrity(&self) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT INTO fts_unicode(fts_unicode) VALUES('integrity-check')",
            [],
        )?;
        self.conn.execute(
            "INSERT INTO fts_trigram(fts_trigram) VALUES('integrity-check')",
            [],
        )?;
        Ok(())
    }

    /// Consume the wrapper and return the raw connection (for later stories).
    pub fn into_connection(self) -> Connection {
        self.conn
    }
}

fn apply_rw_pragmas(conn: &Connection) -> Result<(), DbError> {
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    conn.pragma_update(None, "busy_timeout", 5000_i64)?;
    conn.pragma_update(None, "cache_size", -32768_i64)?;
    conn.pragma_update(None, "mmap_size", 0_i64)?;
    conn.pragma_update(None, "wal_autocheckpoint", 1000_i64)?;
    Ok(())
}

fn apply_ro_pragmas(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "PRAGMA query_only = ON; \
         PRAGMA busy_timeout = 1000; \
         PRAGMA cache_size = -16384; \
         PRAGMA mmap_size = 67108864;",
    )?;
    Ok(())
}

fn apply_ro_gui_pragmas(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "PRAGMA query_only = ON; \
         PRAGMA mmap_size = 0; \
         PRAGMA cache_size = -8192; \
         PRAGMA busy_timeout = 50;",
    )?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_support {
    #![forbid(unsafe_code)]

    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Self-cleaning unique temporary directory for database/lock tests.
    pub(crate) struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        pub(crate) fn new() -> Self {
            let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            let path = std::env::temp_dir().join(format!(
                "reposearch-test-{}-{nanos}-{nonce}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create test directory");
            Self { path }
        }

        pub(crate) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::db::migrations::CURRENT_SCHEMA_VERSION;
    use rusqlite::params;

    fn pragma_i64(db: &Db, pragma: &str) -> i64 {
        db.conn()
            .pragma_query_value(None, pragma, |row| row.get(0))
            .unwrap_or_else(|error| panic!("read PRAGMA {pragma}: {error}"))
    }

    fn fts_count(db: &Db, table: &str, term: &str) -> i64 {
        let sql = format!("SELECT count(*) FROM {table} WHERE {table} MATCH ?1");
        db.conn()
            .query_row(&sql, [term], |row| row.get(0))
            .unwrap_or_else(|error| panic!("query {table} for {term:?}: {error}"))
    }

    #[test]
    fn initialize_creates_schema_and_is_idempotent() {
        let dir = test_support::TestDir::new();
        {
            let db = Db::initialize(dir.path()).expect("first init");
            assert_eq!(
                db.schema_version().expect("schema version"),
                CURRENT_SCHEMA_VERSION
            );
            assert_eq!(db.path(), db_path(dir.path()));
            assert!(!db.is_read_only());
            db.integrity_check().expect("integrity check");
            db.verify_fts_integrity().expect("fts integrity check");
        }
        {
            let db = Db::initialize(dir.path()).expect("second init is a no-op");
            assert_eq!(
                db.schema_version().expect("schema version"),
                CURRENT_SCHEMA_VERSION
            );
            db.integrity_check().expect("integrity check");
        }
        assert!(database_exists(dir.path()));
    }

    #[test]
    fn read_write_pragmas_match_spec() {
        let dir = test_support::TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");

        let journal_mode: String = db
            .conn()
            .pragma_query_value(None, "journal_mode", |row| row.get(0))
            .expect("journal mode");
        assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
        assert_eq!(pragma_i64(&db, "synchronous"), 1, "NORMAL");
        assert_eq!(pragma_i64(&db, "foreign_keys"), 1);
        assert_eq!(pragma_i64(&db, "busy_timeout"), 5000);
        assert_eq!(pragma_i64(&db, "cache_size"), -32768);
        assert_eq!(pragma_i64(&db, "mmap_size"), 0);
        assert_eq!(pragma_i64(&db, "wal_autocheckpoint"), 1000);
        assert_eq!(pragma_i64(&db, "query_only"), 0);
    }

    #[test]
    fn read_only_pragmas_match_spec_and_reject_writes() {
        let dir = test_support::TestDir::new();
        drop(Db::initialize(dir.path()).expect("initialize database"));

        let db = Db::open_ro(dir.path()).expect("open read-only");
        assert!(db.is_read_only());
        assert_eq!(
            db.schema_version().expect("schema version"),
            CURRENT_SCHEMA_VERSION
        );
        assert_eq!(pragma_i64(&db, "query_only"), 1);
        assert_eq!(pragma_i64(&db, "busy_timeout"), 1000);
        assert_eq!(pragma_i64(&db, "cache_size"), -16384);
        assert_eq!(pragma_i64(&db, "mmap_size"), 67108864);

        let write_attempt = db.conn().execute("CREATE TABLE must_fail(x)", []);
        assert!(
            write_attempt.is_err(),
            "query_only connection must reject writes"
        );

        // Disabling query_only must still fail: the connection itself was
        // opened with SQLITE_OPEN_READ_ONLY (D-18).
        db.conn()
            .pragma_update(None, "query_only", "OFF")
            .expect("toggle query_only");
        let readonly_attempt = db.conn().execute("CREATE TABLE must_still_fail(x)", []);
        assert!(
            readonly_attempt.is_err(),
            "SQLITE_OPEN_READ_ONLY connection must reject writes"
        );

        db.integrity_check().expect("read-only integrity check");
    }

    #[test]
    fn gui_read_only_pragmas_match_low_memory_profile() {
        let dir = test_support::TestDir::new();
        drop(Db::initialize(dir.path()).expect("initialize database"));

        let db = Db::open_ro_gui(dir.path()).expect("open GUI read-only");
        assert!(db.is_read_only());
        assert_eq!(
            db.schema_version().expect("schema version"),
            CURRENT_SCHEMA_VERSION
        );
        assert_eq!(pragma_i64(&db, "query_only"), 1);
        assert_eq!(pragma_i64(&db, "mmap_size"), 0);
        assert_eq!(pragma_i64(&db, "cache_size"), -8192);
        assert_eq!(pragma_i64(&db, "busy_timeout"), 50);
        assert!(
            db.conn().execute("CREATE TABLE must_fail(x)", []).is_err(),
            "GUI read-only connection must reject writes"
        );
    }

    #[test]
    fn workspace_catalog_loads_repos_files_and_data_version_in_one_snapshot() {
        let dir = test_support::TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");
        let conn = db.conn();

        conn.execute(
            "INSERT INTO repos(id, name, root_path, root_dev, root_ino, created_at) \
             VALUES (10, 'alpha', '/tmp/alpha', 1, 2, 100)",
            [],
        )
        .expect("insert alpha repo");
        conn.execute(
            "INSERT INTO repos(id, name, root_path, root_dev, root_ino, created_at) \
             VALUES (20, 'beta', '/tmp/beta', 3, 4, 200)",
            [],
        )
        .expect("insert beta repo");
        conn.execute(
            "INSERT INTO repos(id, name, root_path, root_dev, root_ino, created_at) \
             VALUES (30, 'gamma', '/tmp/gamma', 5, 6, 300)",
            [],
        )
        .expect("insert empty gamma repo");
        for (repo_id, rel_path, ext, size, mtime) in [
            (10, "src/b.rs", "rs", 20_i64, 2_000_i64),
            (10, "src/a.rs", "rs", 10_i64, 1_000_i64),
            (20, "README.md", "md", 30_i64, 3_000_i64),
        ] {
            conn.execute(
                "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
                 VALUES (?1, ?2, ?3, ?4, ?4, ?5, ?6, 1)",
                params![
                    repo_id,
                    rel_path,
                    ext,
                    mtime,
                    size,
                    &[0_u8; 32][..],
                ],
            )
            .expect("insert file metadata");
        }
        drop(db);

        let db = Db::open_ro_gui(dir.path()).expect("open GUI read-only");
        let catalog = load_workspace_catalog(db.conn()).expect("load catalog");

        assert!(catalog.data_version >= 1);
        assert_eq!(
            catalog
                .repos
                .iter()
                .map(|repo| repo.name.as_str())
                .collect::<Vec<_>>(),
            vec!["alpha", "beta", "gamma"]
        );
        assert!(
            catalog.files_by_repo[&30].is_empty(),
            "repos with no indexed files must still have a catalog entry"
        );
        assert_eq!(catalog.files_by_repo[&20].len(), 1);
        assert_eq!(
            catalog.files_by_repo[&10],
            vec![
                FileMeta {
                    file_id: 2,
                    rel_path: "src/a.rs".to_owned(),
                    ext: "rs".to_owned(),
                    size_bytes: 10,
                    mtime_ns: 1_000,
                },
                FileMeta {
                    file_id: 1,
                    rel_path: "src/b.rs".to_owned(),
                    ext: "rs".to_owned(),
                    size_bytes: 20,
                    mtime_ns: 2_000,
                },
            ]
        );
        assert_eq!(catalog.files_by_repo[&20][0].rel_path, "README.md");
    }

    #[test]
    fn open_ro_fails_when_database_is_missing() {
        let dir = test_support::TestDir::new();
        let error = Db::open_ro(dir.path()).expect_err("missing DB must fail");
        assert!(matches!(error, DbError::NotInitialized { .. }));
        assert!(
            error.to_string().contains("reposearch init"),
            "actionable message: {error}"
        );
    }

    #[test]
    fn opening_a_newer_schema_fails_cleanly() {
        let dir = test_support::TestDir::new();
        drop(Db::initialize(dir.path()).expect("initialize database"));
        {
            let conn = Connection::open(db_path(dir.path())).expect("raw open");
            conn.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION + 1)
                .expect("simulate newer schema");
        }

        let rw_error = Db::open_rw(dir.path()).expect_err("newer schema must fail for writer");
        assert!(matches!(rw_error, DbError::SchemaTooNew { .. }));
        assert!(rw_error.to_string().contains("newer"));

        let ro_error = Db::open_ro(dir.path()).expect_err("newer schema must fail for reader");
        assert!(matches!(ro_error, DbError::SchemaTooNew { .. }));
    }

    #[test]
    fn read_only_rejects_an_unversioned_database() {
        let dir = test_support::TestDir::new();
        drop(Db::initialize(dir.path()).expect("initialize database"));
        {
            let conn = Connection::open(db_path(dir.path())).expect("raw open");
            conn.pragma_update(None, "user_version", 0)
                .expect("reset user_version");
        }

        let error = Db::open_ro(dir.path()).expect_err("version 0 is not initialized");
        assert!(matches!(error, DbError::NotInitialized { .. }));
    }

    #[test]
    fn fts_triggers_stay_in_sync_on_insert_update_delete() {
        let dir = test_support::TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize database");
        let conn = db.conn();

        conn.execute(
            "INSERT INTO repos(name, root_path, root_dev, root_ino, created_at) \
             VALUES ('repo', '/tmp/repo', 1, 2, 0)",
            [],
        )
        .expect("insert repo");
        let repo_id = conn.last_insert_rowid();

        conn.execute(
            "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
             VALUES (?1, 'src/lib.rs', 'rs', 0, 0, 10, ?2, 1)",
            params![repo_id, vec![0_u8; 32]],
        )
        .expect("insert file");
        let file_id = conn.last_insert_rowid();

        conn.execute(
            "INSERT INTO chunks(file_id, repo_id, ext, rel_path, chunk_seq, start_line, \
             primary_end_line, end_line, start_byte, primary_byte_len, content) \
             VALUES (?1, ?2, 'rs', 'src/lib.rs', 0, 1, 1, 1, 0, 10, 'needle haystack')",
            params![file_id, repo_id],
        )
        .expect("insert chunk");
        let chunk_id = conn.last_insert_rowid();

        assert_eq!(fts_count(&db, "fts_unicode", "needle"), 1);
        assert_eq!(fts_count(&db, "fts_trigram", "nee"), 1);

        conn.execute(
            "UPDATE chunks SET content = 'updated_haystack' WHERE id = ?1",
            [chunk_id],
        )
        .expect("update chunk");
        assert_eq!(fts_count(&db, "fts_unicode", "needle"), 0);
        assert_eq!(fts_count(&db, "fts_unicode", "updated"), 1);
        assert_eq!(fts_count(&db, "fts_trigram", "nee"), 0);
        assert_eq!(fts_count(&db, "fts_trigram", "upd"), 1);

        conn.execute("DELETE FROM chunks WHERE id = ?1", [chunk_id])
            .expect("delete chunk");
        assert_eq!(fts_count(&db, "fts_unicode", "updated"), 0);
        assert_eq!(fts_count(&db, "fts_trigram", "upd"), 0);

        db.verify_fts_integrity().expect("fts integrity check");
        db.integrity_check().expect("database integrity check");
    }

    #[test]
    fn db_path_and_database_exists_track_the_index_file() {
        let dir = test_support::TestDir::new();
        assert_eq!(db_path(dir.path()), dir.path().join(DB_FILE_NAME));
        assert!(!database_exists(dir.path()));
        drop(Db::initialize(dir.path()).expect("initialize database"));
        assert!(database_exists(dir.path()));
    }
}

/// Tests for non-blocking writer-lock contention.
///
/// This module is named `lock_contention` so the story verification command
/// `cargo test db::lock_contention` selects it directly.
#[cfg(test)]
mod lock_contention {
    #![forbid(unsafe_code)]

    use super::{
        lock::{LockError, WriterLock},
        test_support::TestDir,
    };

    #[test]
    fn second_writer_fails_fast_and_lock_recovers_after_drop() {
        let dir = TestDir::new();
        let first = WriterLock::acquire(dir.path()).expect("first writer lock");

        for attempt in 0..3 {
            let error = WriterLock::acquire(dir.path())
                .err()
                .unwrap_or_else(|| panic!("secondary writer {attempt} unexpectedly acquired"));
            assert!(matches!(error, LockError::Contended { .. }));
        }

        drop(first);
        let _second = WriterLock::acquire(dir.path()).expect("lock released after drop");
    }

    #[test]
    fn contention_error_is_clear() {
        let dir = TestDir::new();
        let _first = WriterLock::acquire(dir.path()).expect("first writer lock");
        let error = WriterLock::acquire(dir.path()).expect_err("second writer must fail");
        assert!(matches!(error, LockError::Contended { .. }));
        let message = error.to_string();
        assert!(
            message.contains("another reposearch write is in progress"),
            "unexpected message: {message}"
        );
    }
}
