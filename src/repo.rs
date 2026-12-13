#![forbid(unsafe_code)]

//! Repository registry: `add`, `remove`, and `status` (S-05, D-13, D-19, D-20).
//!
//! Registration canonicalizes the requested directory once, then reopens the
//! canonical path through the S-04 filesystem jail with zero symlink
//! components and pins the directory identity as `(st_dev, st_ino)` (D-13).
//! Nested or overlapping roots are rejected before insertion (D-19). Removal
//! uses one explicit child-first transaction — `chunks` then `files` then the
//! repository row (plus its `index_runs` history) — so the FTS delete triggers
//! fire for every chunk and no orphaned search rows survive (D-04).

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{params, Connection, OptionalExtension, Row, TransactionBehavior};
use serde::Serialize;
use thiserror::Error;

use crate::{
    db::{Db, DbError},
    secure_fs::{open_repo_root, JailError},
};

/// Columns selected for every [`RepoRecord`], in [`repo_from_row`] order.
const REPO_COLUMNS: &str = "id, name, root_path, root_dev, root_ino, created_at, \
     last_indexed_at, last_index_status, file_count, chunk_count";

/// Failure modes for repository registration, removal, and status queries.
#[derive(Debug, Error)]
pub enum RepoError {
    #[error("could not canonicalize repository path {path}: {source}")]
    Canonicalize {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("repository path {path} is not a directory")]
    NotADirectory { path: PathBuf },

    #[error("repository path is not valid UTF-8 and cannot be stored: {path:?}")]
    NonUtf8Path { path: PathBuf },

    #[error("repository root was rejected by the filesystem jail: {0}")]
    Jail(#[from] JailError),

    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("database error: {0}")]
    Db(#[from] DbError),

    #[error(
        "repository root {root} overlaps already-registered root {existing}; nested or overlapping repositories are not allowed"
    )]
    NestedRoot { root: PathBuf, existing: PathBuf },

    #[error("repository name {name:?} is already registered; choose a different --name")]
    DuplicateName { name: String },

    #[error("invalid repository name {name:?}: {reason}")]
    InvalidName { name: String, reason: &'static str },

    #[error("repository root {path} has no file name; pass --name to register it")]
    NameRequired { path: PathBuf },
}

/// One registered repository as persisted in `repos`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoRecord {
    pub id: i64,
    pub name: String,
    pub root_path: PathBuf,
    pub root_dev: i64,
    pub root_ino: i64,
    pub created_at: i64,
    pub last_indexed_at: Option<i64>,
    pub last_index_status: String,
    /// Cached count maintained by the indexer (S-07).
    pub file_count: i64,
    /// Cached count maintained by the indexer (S-07).
    pub chunk_count: i64,
}

/// Result of a successful [`remove_repo`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Removal {
    pub repo: RepoRecord,
    pub files_deleted: usize,
    pub chunks_deleted: usize,
    pub index_runs_deleted: usize,
}

/// One repository row in [`StatusReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoStatus {
    pub name: String,
    pub root_path: String,
    pub file_count: i64,
    pub chunk_count: i64,
    pub last_indexed_at: Option<i64>,
    pub last_index_status: String,
}

/// Data returned by `reposearch status [--json]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StatusReport {
    pub db_path: String,
    pub db_size_bytes: u64,
    pub wal_size_bytes: u64,
    pub schema_version: i64,
    pub repos: Vec<RepoStatus>,
}

/// Register `dir` under an optional alias.
///
/// The directory is canonicalized (resolving OS path aliases such as macOS'
/// `/tmp` → `/private/tmp`), opened through [`open_repo_root`] with zero
/// symlink components, and its `(st_dev, st_ino)` identity is persisted. The
/// default name is the canonical root's final component. Duplicate canonical
/// roots, nested/overlapping roots (either direction), and duplicate names are
/// rejected.
pub fn add_repo(
    conn: &mut Connection,
    dir: &Path,
    alias: Option<&str>,
) -> Result<RepoRecord, RepoError> {
    let canonical = fs::canonicalize(dir).map_err(|source| RepoError::Canonicalize {
        path: dir.to_path_buf(),
        source,
    })?;

    let metadata = fs::metadata(&canonical).map_err(|source| RepoError::Canonicalize {
        path: canonical.clone(),
        source,
    })?;
    if !metadata.is_dir() {
        return Err(RepoError::NotADirectory { path: canonical });
    }

    // The returned descriptor is intentionally dropped: reopening later uses
    // the persisted (dev, ino) identity via `open_repo_root(..., Some(..))`.
    let (_root_fd, root_dev, root_ino) = open_repo_root(&canonical, None)?;

    let canonical_text =
        canonical
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| RepoError::NonUtf8Path {
                path: canonical.clone(),
            })?;

    let name = match alias {
        Some(alias) => validate_name(alias)?,
        None => canonical
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .map(validate_name)
            .transpose()?
            .ok_or_else(|| RepoError::NameRequired {
                path: canonical.clone(),
            })?,
    };

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

    let mut stmt = tx.prepare("SELECT id, root_path FROM repos")?;
    let existing_roots = stmt
        .query_map([], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);

    for (_, existing) in &existing_roots {
        let existing_path = Path::new(existing);
        if canonical.starts_with(existing_path) || existing_path.starts_with(&canonical) {
            return Err(RepoError::NestedRoot {
                root: canonical,
                existing: existing_path.to_path_buf(),
            });
        }
    }

    let duplicate_name: Option<i64> = tx
        .query_row("SELECT id FROM repos WHERE name = ?1", [&name], |row| {
            row.get(0)
        })
        .optional()?;
    if duplicate_name.is_some() {
        return Err(RepoError::DuplicateName { name });
    }

    let created_at = unix_now();
    tx.execute(
        "INSERT INTO repos(name, root_path, root_dev, root_ino, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            name,
            canonical_text,
            root_dev as i64,
            root_ino as i64,
            created_at
        ],
    )?;
    let id = tx.last_insert_rowid();
    tx.commit()?;

    Ok(RepoRecord {
        id,
        name,
        root_path: canonical,
        root_dev: root_dev as i64,
        root_ino: root_ino as i64,
        created_at,
        last_indexed_at: None,
        last_index_status: "never".to_owned(),
        file_count: 0,
        chunk_count: 0,
    })
}

/// Remove a repository by registered name, canonical directory path, or a
/// filesystem path that canonicalizes to one.
///
/// Returns `Ok(None)` when the target is not registered so the CLI can print a
/// clear no-op message and exit `0` (D-20). All row deletion happens in one
/// explicit child-first transaction (D-04).
pub fn remove_repo(conn: &mut Connection, target: &str) -> Result<Option<Removal>, RepoError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let Some(repo) = find_repo(&tx, target)? else {
        return Ok(None);
    };

    let chunks_deleted = tx.execute("DELETE FROM chunks WHERE repo_id = ?1", [repo.id])?;
    let files_deleted = tx.execute("DELETE FROM files WHERE repo_id = ?1", [repo.id])?;
    let index_runs_deleted = tx.execute("DELETE FROM index_runs WHERE repo_id = ?1", [repo.id])?;
    tx.execute("DELETE FROM repos WHERE id = ?1", [repo.id])?;
    tx.commit()?;

    Ok(Some(Removal {
        repo,
        files_deleted,
        chunks_deleted,
        index_runs_deleted,
    }))
}

/// List every registered repository in name order.
pub fn list_repos(conn: &Connection) -> Result<Vec<RepoRecord>, RepoError> {
    let sql = format!("SELECT {REPO_COLUMNS} FROM repos ORDER BY name");
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], repo_from_row)?;
    let repos = rows.collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(repos)
}

/// Build the status report for an open database.
///
/// Per-repository file/chunk counts are computed from the `files`/`chunks`
/// tables (DB ground truth) rather than trusting the cached counters alone.
pub fn status(db: &Db) -> Result<StatusReport, RepoError> {
    let schema_version = db.schema_version()?;
    let mut stmt = db.conn().prepare(
        "SELECT r.name, r.root_path, \
                (SELECT count(*) FROM files f WHERE f.repo_id = r.id), \
                (SELECT count(*) FROM chunks c WHERE c.repo_id = r.id), \
                r.last_indexed_at, r.last_index_status \
         FROM repos r ORDER BY r.name",
    )?;
    let repos = stmt
        .query_map([], |row| {
            Ok(RepoStatus {
                name: row.get(0)?,
                root_path: row.get(1)?,
                file_count: row.get(2)?,
                chunk_count: row.get(3)?,
                last_indexed_at: row.get(4)?,
                last_index_status: row.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    let db_size_bytes = fs::metadata(db.path())
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let wal_size_bytes = fs::metadata(wal_path(db.path()))
        .map(|metadata| metadata.len())
        .unwrap_or(0);

    Ok(StatusReport {
        db_path: db.path().display().to_string(),
        db_size_bytes,
        wal_size_bytes,
        schema_version,
        repos,
    })
}

fn find_repo(conn: &Connection, target: &str) -> Result<Option<RepoRecord>, RepoError> {
    let target_path = Path::new(target);

    // An absolute filesystem path is matched by canonical identity first so a
    // repository whose name happens to equal a relative directory name cannot
    // shadow it.
    if target_path.is_absolute() {
        if let Ok(canonical) = fs::canonicalize(target_path) {
            if let Some(repo) = find_by_root(conn, &canonical.to_string_lossy())? {
                return Ok(Some(repo));
            }
        }
    }

    if let Some(repo) = find_by_name(conn, target)? {
        return Ok(Some(repo));
    }
    if let Some(repo) = find_by_root(conn, target)? {
        return Ok(Some(repo));
    }
    if !target_path.is_absolute() {
        if let Ok(canonical) = fs::canonicalize(target_path) {
            return find_by_root(conn, &canonical.to_string_lossy());
        }
    }
    Ok(None)
}

fn find_by_name(conn: &Connection, name: &str) -> Result<Option<RepoRecord>, RepoError> {
    let sql = format!("SELECT {REPO_COLUMNS} FROM repos WHERE name = ?1");
    Ok(conn.query_row(&sql, [name], repo_from_row).optional()?)
}

fn find_by_root(conn: &Connection, root_path: &str) -> Result<Option<RepoRecord>, RepoError> {
    let sql = format!("SELECT {REPO_COLUMNS} FROM repos WHERE root_path = ?1");
    Ok(conn
        .query_row(&sql, [root_path], repo_from_row)
        .optional()?)
}

fn repo_from_row(row: &Row<'_>) -> rusqlite::Result<RepoRecord> {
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
}

fn validate_name(name: &str) -> Result<String, RepoError> {
    if name.is_empty() {
        return Err(RepoError::InvalidName {
            name: name.to_owned(),
            reason: "must not be empty",
        });
    }
    if name.contains('\0') {
        return Err(RepoError::InvalidName {
            name: name.to_owned(),
            reason: "must not contain NUL bytes",
        });
    }
    if name.contains('/') {
        return Err(RepoError::InvalidName {
            name: name.to_owned(),
            reason: "must not contain path separators",
        });
    }
    if name == "." || name == ".." {
        return Err(RepoError::InvalidName {
            name: name.to_owned(),
            reason: "must not be `.` or `..`",
        });
    }
    Ok(name.to_owned())
}

fn wal_path(db_path: &Path) -> PathBuf {
    let mut path = db_path.as_os_str().to_owned();
    path.push("-wal");
    PathBuf::from(path)
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::os::unix::fs::MetadataExt;

    use rusqlite::params;

    use super::*;
    use crate::{db::test_support::TestDir, secure_fs::open_repo_root};

    fn make_dir(path: &Path) {
        fs::create_dir_all(path).expect("create fixture directory");
    }

    fn canonical(path: &Path) -> PathBuf {
        fs::canonicalize(path).expect("canonicalize fixture directory")
    }

    fn open_db(base: &Path) -> Db {
        Db::initialize(&base.join("data")).expect("initialize test database")
    }

    fn insert_file_with_chunks(conn: &Connection, repo_id: i64, rel_path: &str, chunks: &[&str]) {
        conn.execute(
            "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
             VALUES (?1, ?2, 'rs', 1, 2, 10, ?3, 1)",
            params![repo_id, rel_path, vec![0_u8; 32]],
        )
        .expect("insert fixture file");
        let file_id = conn.last_insert_rowid();

        for (seq, content) in chunks.iter().enumerate() {
            conn.execute(
                "INSERT INTO chunks(file_id, repo_id, ext, rel_path, chunk_seq, start_line, \
                 primary_end_line, end_line, start_byte, primary_byte_len, content) \
                 VALUES (?1, ?2, 'rs', ?3, ?4, 1, 1, 1, 0, ?5, ?6)",
                params![
                    file_id,
                    repo_id,
                    rel_path,
                    seq as i64,
                    content.len() as i64,
                    content
                ],
            )
            .expect("insert fixture chunk");
        }
    }

    fn fts_hits(db: &Db, table: &str, term: &str) -> i64 {
        let sql = format!("SELECT count(*) FROM {table} WHERE {table} MATCH ?1");
        db.conn()
            .query_row(&sql, [term], |row| row.get(0))
            .unwrap_or_else(|error| panic!("query {table} for {term:?}: {error}"))
    }

    #[test]
    fn add_canonicalizes_and_captures_root_identity() {
        let dir = TestDir::new();
        let repo_dir = dir.path().join("repo-a");
        make_dir(&repo_dir);

        let mut db = open_db(dir.path());
        let record = add_repo(db.conn_mut(), &repo_dir, None).expect("register repository");

        let expected = canonical(&repo_dir);
        assert_eq!(record.root_path, expected);
        assert_eq!(record.name, "repo-a");
        assert_eq!(record.last_index_status, "never");
        assert_eq!(record.file_count, 0);
        assert_eq!(record.chunk_count, 0);
        assert!(record.created_at > 0);

        let metadata = fs::metadata(&expected).expect("root metadata");
        assert_eq!(record.root_dev, metadata.dev() as i64);
        assert_eq!(record.root_ino, metadata.ino() as i64);

        let (_fd, dev, ino) = open_repo_root(&expected, Some((metadata.dev(), metadata.ino())))
            .expect("jail reopens registered identity");
        assert_eq!((dev as i64, ino as i64), (record.root_dev, record.root_ino));

        let listed = list_repos(db.conn()).expect("list repositories");
        assert_eq!(listed, vec![record]);
    }

    #[test]
    fn add_rejects_duplicate_and_nested_roots_in_both_directions() {
        let dir = TestDir::new();
        let parent = dir.path().join("projects");
        let child = parent.join("sub");
        make_dir(&child);

        let mut db = open_db(dir.path());
        add_repo(db.conn_mut(), &parent, None).expect("register parent");

        let duplicate = add_repo(db.conn_mut(), &parent, Some("other"))
            .expect_err("same canonical root must be rejected");
        assert!(
            matches!(duplicate, RepoError::NestedRoot { .. }),
            "unexpected error: {duplicate:?}"
        );
        assert!(duplicate.to_string().contains("overlaps"));

        let nested =
            add_repo(db.conn_mut(), &child, None).expect_err("descendant must be rejected");
        assert!(
            matches!(nested, RepoError::NestedRoot { .. }),
            "unexpected error: {nested:?}"
        );
        assert!(nested.to_string().contains("nested or overlapping"));

        let mut reverse_db = open_db(&dir.path().join("reverse"));
        add_repo(reverse_db.conn_mut(), &child, None).expect("register child");
        let ancestor = add_repo(reverse_db.conn_mut(), &parent, None)
            .expect_err("ancestor must be rejected after child");
        assert!(
            matches!(ancestor, RepoError::NestedRoot { .. }),
            "unexpected error: {ancestor:?}"
        );
    }

    #[test]
    fn add_rejects_duplicate_names_and_accepts_an_explicit_alias() {
        let dir = TestDir::new();
        let first = dir.path().join("first/repo");
        let second = dir.path().join("second/repo");
        make_dir(&first);
        make_dir(&second);

        let mut db = open_db(dir.path());
        add_repo(db.conn_mut(), &first, None).expect("register first repository");

        let duplicate = add_repo(db.conn_mut(), &second, None)
            .expect_err("identical default basenames must conflict");
        assert!(
            matches!(duplicate, RepoError::DuplicateName { .. }),
            "unexpected error: {duplicate:?}"
        );
        assert!(duplicate.to_string().contains("already registered"));

        let aliased = add_repo(db.conn_mut(), &second, Some("repo-two"))
            .expect("explicit alias disambiguates the basename");
        assert_eq!(aliased.name, "repo-two");
        assert_eq!(aliased.root_path, canonical(&second));

        let names: Vec<String> = list_repos(db.conn())
            .expect("list repositories")
            .into_iter()
            .map(|repo| repo.name)
            .collect();
        assert_eq!(names, vec!["repo", "repo-two"]);
    }

    #[test]
    fn add_rejects_non_directories_and_invalid_names() {
        let dir = TestDir::new();
        let file = dir.path().join("not-a-dir.txt");
        fs::write(&file, "content").expect("write fixture file");
        let repo_dir = dir.path().join("repo");
        make_dir(&repo_dir);

        let mut db = open_db(dir.path());
        let error = add_repo(db.conn_mut(), &file, None).expect_err("file is not a directory");
        assert!(
            matches!(error, RepoError::NotADirectory { .. }),
            "unexpected error: {error:?}"
        );

        for alias in ["", ".", "..", "a/b", "nul\0name"] {
            let error = add_repo(db.conn_mut(), &repo_dir, Some(alias))
                .err()
                .unwrap_or_else(|| panic!("alias {alias:?} must be rejected"));
            assert!(
                matches!(error, RepoError::InvalidName { .. }),
                "alias {alias:?} returned unexpected error: {error:?}"
            );
        }

        let missing = dir.path().join("does-not-exist");
        let error = add_repo(db.conn_mut(), &missing, None).expect_err("missing path must fail");
        assert!(
            matches!(error, RepoError::Canonicalize { .. }),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn remove_by_name_and_path_clears_rows_and_fts() {
        let dir = TestDir::new();
        let repo_dir = dir.path().join("repo");
        make_dir(&repo_dir);

        let mut db = open_db(dir.path());
        let record = add_repo(db.conn_mut(), &repo_dir, None).expect("register repository");
        insert_file_with_chunks(
            db.conn(),
            record.id,
            "src/lib.rs",
            &["needle_one haystack", "needle_two haystack"],
        );
        assert_eq!(fts_hits(&db, "fts_unicode", "needle_one"), 1);
        assert_eq!(fts_hits(&db, "fts_trigram", "nee"), 2);

        let removal = remove_repo(db.conn_mut(), "repo")
            .expect("remove repository by name")
            .expect("repository found by name");
        assert_eq!(removal.repo.id, record.id);
        assert_eq!(removal.files_deleted, 1);
        assert_eq!(removal.chunks_deleted, 2);
        assert!(list_repos(db.conn()).expect("list repositories").is_empty());
        assert_eq!(fts_hits(&db, "fts_unicode", "needle_one"), 0);
        assert_eq!(fts_hits(&db, "fts_trigram", "nee"), 0);
        db.verify_fts_integrity()
            .expect("fts integrity after removal");
        db.integrity_check()
            .expect("database integrity after removal");

        let again = add_repo(db.conn_mut(), &repo_dir, None).expect("name is reusable");
        insert_file_with_chunks(db.conn(), again.id, "src/main.rs", &["replacement text"]);
        assert_eq!(fts_hits(&db, "fts_unicode", "needle_one"), 0);
        assert_eq!(fts_hits(&db, "fts_unicode", "replacement"), 1);

        let canonical_text = canonical(&repo_dir);
        let removal = remove_repo(db.conn_mut(), &canonical_text.to_string_lossy())
            .expect("remove repository by canonical path")
            .expect("repository found by canonical path");
        assert_eq!(removal.repo.id, again.id);
        assert!(remove_repo(db.conn_mut(), "repo")
            .expect("removing an absent repo is a no-op")
            .is_none());
        db.verify_fts_integrity()
            .expect("fts integrity after path removal");
    }

    #[test]
    fn remove_absent_target_is_a_noop() {
        let dir = TestDir::new();
        let mut db = open_db(dir.path());
        let outcome = remove_repo(db.conn_mut(), "not-registered").expect("no-op removal");
        assert!(outcome.is_none());
        assert!(list_repos(db.conn()).expect("list repositories").is_empty());
    }

    #[test]
    fn remove_then_add_different_root_under_same_name_leaves_no_orphans() {
        let dir = TestDir::new();
        let old_root = dir.path().join("old");
        let new_root = dir.path().join("new");
        make_dir(&old_root);
        make_dir(&new_root);

        let mut db = open_db(dir.path());
        let old = add_repo(db.conn_mut(), &old_root, Some("shared"))
            .expect("register old root under shared name");
        insert_file_with_chunks(db.conn(), old.id, "old.rs", &["old_unique_needle"]);

        remove_repo(db.conn_mut(), "shared")
            .expect("remove old repository")
            .expect("old repository found");

        let new = add_repo(db.conn_mut(), &new_root, Some("shared"))
            .expect("re-add different root under the freed name");
        assert_eq!(new.name, "shared");
        assert_eq!(new.root_path, canonical(&new_root));
        assert_ne!(new.root_path, old.root_path);

        let files: i64 = db
            .conn()
            .query_row("SELECT count(*) FROM files", [], |row| row.get(0))
            .expect("count files");
        let chunks: i64 = db
            .conn()
            .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
            .expect("count chunks");
        assert_eq!((files, chunks), (0, 0));
        assert_eq!(fts_hits(&db, "fts_unicode", "old_unique_needle"), 0);
        db.verify_fts_integrity().expect("fts integrity");
    }

    #[test]
    fn status_reports_db_sizes_schema_and_per_repo_counts() {
        let dir = TestDir::new();
        let first = dir.path().join("alpha");
        let second = dir.path().join("beta");
        make_dir(&first);
        make_dir(&second);

        let mut db = open_db(dir.path());
        let alpha = add_repo(db.conn_mut(), &first, Some("alpha")).expect("register alpha");
        let beta = add_repo(db.conn_mut(), &second, Some("beta")).expect("register beta");
        insert_file_with_chunks(db.conn(), alpha.id, "src/a.rs", &["alpha_one", "alpha_two"]);
        insert_file_with_chunks(db.conn(), beta.id, "src/b.rs", &["beta_one"]);
        insert_file_with_chunks(db.conn(), beta.id, "src/c.rs", &["beta_two"]);

        db.conn()
            .execute(
                "UPDATE repos SET last_indexed_at = 1234, last_index_status = 'ok' WHERE id = ?1",
                [alpha.id],
            )
            .expect("set alpha index status");
        db.conn()
            .execute(
                "UPDATE repos SET file_count = 99, chunk_count = 99 WHERE id = ?1",
                [beta.id],
            )
            .expect("set deliberately stale cached counters");

        let report = status(&db).expect("build status report");
        assert_eq!(report.schema_version, 1);
        assert_eq!(report.db_path, db.path().display().to_string());
        assert!(report.db_size_bytes > 0);
        assert_eq!(report.repos.len(), 2);

        let alpha_status = report
            .repos
            .iter()
            .find(|repo| repo.name == "alpha")
            .expect("alpha in status report");
        assert_eq!(alpha_status.file_count, 1);
        assert_eq!(alpha_status.chunk_count, 2);
        assert_eq!(alpha_status.last_indexed_at, Some(1234));
        assert_eq!(alpha_status.last_index_status, "ok");

        let beta_status = report
            .repos
            .iter()
            .find(|repo| repo.name == "beta")
            .expect("beta in status report");
        assert_eq!(
            beta_status.file_count, 2,
            "actual rows win over stale cache"
        );
        assert_eq!(beta_status.chunk_count, 2);
        assert_eq!(beta_status.last_indexed_at, None);
        assert_eq!(beta_status.last_index_status, "never");

        let json = serde_json::to_value(&report).expect("serialize status report");
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["repos"][0]["name"], "alpha");
        assert_eq!(json["repos"][1]["file_count"], 2);
    }
}
