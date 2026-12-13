#![forbid(unsafe_code)]

//! Indexing subsystem: stable reads, SHA-256, whole-file secret filtering,
//! bounded pipeline, transactional publication, and pruning (S-07).
//!
//! The indexing pass for one repository is a three-stage pipeline:
//!
//! 1. `ignore::WalkParallel` walks the registered root through the S-03 policy
//!    predicate. Each worker applies the S-07 metadata fast path
//!    (`mtime_ns`, `ctime_ns`, `size_bytes` all match) unless
//!    [`IndexOptions::verify_hashes`] forces a re-read.
//! 2. Changed files are opened through the S-04 `rustix` jail, read with the
//!    D-05 stable-read protocol (two `fstat`s on the same descriptor around a
//!    hard-capped read, up to three attempts), classified as UTF-8 text, and
//!    scanned **whole-file** with [`policy::content_secret_scan`] before any
//!    rows are emitted (D-25).
//! 3. A single writer thread commits batches of at most 250 files / 4 MiB in
//!    `BEGIN IMMEDIATE` transactions. Pruning is a separate final transaction
//!    that runs only when the walk reported zero traversal errors (D-06).
//!
//! The producer channel is bounded by both item count (128) and queued payload
//! bytes (64 MiB), so peak memory is independent of corpus size (D-08).

pub mod chunker;
pub mod writer;

use std::{
    collections::HashMap,
    io::{self, Read},
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use crossbeam_channel::{bounded, Sender};
use rusqlite::{params, Connection};
use thiserror::Error;

use crate::{
    config::Config,
    hash,
    policy::{self, Policy, PolicyError, SkipReason},
    repo::{RepoError, RepoRecord},
    secure_fs::{self, JailError},
};

use chunker::{chunk_text, line_count};
use writer::{FilePayload, Writer};

/// Maximum number of queued work items between walkers and the writer.
pub const CHANNEL_ITEM_CAPACITY: usize = 128;

/// Maximum queued chunk-content payload bytes between walkers and the writer.
pub const CHANNEL_BYTE_CAPACITY: usize = 64 * 1024 * 1024;

/// Number of attempts made by the D-05 stable-read protocol.
pub const STABLE_READ_ATTEMPTS: usize = 3;

/// Failure modes for an indexing run.
#[derive(Debug, Error)]
pub enum IndexError {
    #[error("database error: {0}")]
    Db(#[from] crate::db::DbError),

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("repository registry error: {0}")]
    Repo(#[from] RepoError),

    #[error("invalid ignore/secret policy: {0}")]
    Policy(#[from] PolicyError),

    #[error("filesystem jail error for repository {repo}: {source}")]
    Jail {
        repo: String,
        #[source]
        source: JailError,
    },

    #[error("I/O error while indexing {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("indexer worker for repository {repo} panicked")]
    WorkerPanic { repo: String },
}

/// Options controlling one index pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexOptions {
    /// Re-hash every file even when `(mtime_ns, ctime_ns, size_bytes)` match
    /// the stored record (D-07).
    pub verify_hashes: bool,
}

/// Terminal status of an index run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexRunStatus {
    Ok,
    Stale,
}

impl IndexRunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Stale => "stale",
        }
    }
}

/// Summary of one repository's index pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexReport {
    pub repo_name: String,
    pub status: IndexRunStatus,
    pub files_scanned: u64,
    pub files_changed: u64,
    pub files_pruned: u64,
    pub files_skipped: u64,
    pub files_retained: u64,
    pub files_unchanged: u64,
    pub files_unstable: u64,
    pub files_content_secret: u64,
    pub traversal_errors: u64,
    pub batches_committed: u64,
}

/// One stored file version loaded into memory for the metadata fast path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExistingFile {
    pub id: i64,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
    pub size_bytes: i64,
    pub sha256: Vec<u8>,
}

impl ExistingFile {
    fn metadata_matches(&self, fingerprint: MetadataFingerprint) -> bool {
        self.mtime_ns == fingerprint.mtime_ns
            && self.ctime_ns == fingerprint.ctime_ns
            && self.size_bytes == fingerprint.size_bytes
    }
}

/// Metadata triple used by D-07's fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MetadataFingerprint {
    mtime_ns: i64,
    ctime_ns: i64,
    size_bytes: i64,
}

/// Index every registered repository in name order.
pub fn index_all(
    conn: &mut Connection,
    config: &Config,
    options: &IndexOptions,
) -> Result<Vec<IndexReport>, IndexError> {
    let repos = crate::repo::list_repos(conn)?;
    let mut reports = Vec::with_capacity(repos.len());
    for repo in repos {
        reports.push(index_repo(conn, config, &repo, options)?);
    }
    Ok(reports)
}

/// Index one repository, recording its `index_runs` row and updating the
/// cached state in `repos` (S-07).
pub fn index_repo(
    conn: &mut Connection,
    config: &Config,
    repo: &RepoRecord,
    options: &IndexOptions,
) -> Result<IndexReport, IndexError> {
    let started_at = unix_now();
    conn.execute(
        "INSERT INTO index_runs(repo_id, started_at, status) VALUES (?1, ?2, 'running')",
        params![repo.id, started_at],
    )?;
    let run_id = conn.last_insert_rowid();

    match run_index(conn, config, repo, options, run_id) {
        Ok(report) => Ok(report),
        Err(error) => {
            mark_run_failed(conn, run_id, repo.id, &error);
            Err(error)
        }
    }
}

fn run_index(
    conn: &mut Connection,
    config: &Config,
    repo: &RepoRecord,
    options: &IndexOptions,
    run_id: i64,
) -> Result<IndexReport, IndexError> {
    let existing = Arc::new(load_existing(conn, repo.id)?);
    let (root_fd, _dev, _ino) = secure_fs::open_repo_root(
        &repo.root_path,
        Some((repo.root_dev as u64, repo.root_ino as u64)),
    )
    .map_err(|source| IndexError::Jail {
        repo: repo.name.clone(),
        source,
    })?;
    let root_fd = Arc::new(root_fd);
    let policy = Policy::new(config)?;

    let (sender, receiver) = bounded::<WorkItem>(CHANNEL_ITEM_CAPACITY);
    let budget = Arc::new(ByteBudget::new(CHANNEL_BYTE_CAPACITY));
    let counters = Arc::new(Counters::default());

    let context = Arc::new(WorkerContext {
        root: repo.root_path.clone(),
        root_fd: Arc::clone(&root_fd),
        existing: Arc::clone(&existing),
        config: Arc::new(config.clone()),
        verify_hashes: options.verify_hashes,
        sender,
        budget: Arc::clone(&budget),
        counters: Arc::clone(&counters),
    });

    let walker_context = Arc::clone(&context);
    let walker_root = repo.root_path.clone();
    let walker_threads = config.indexer_threads.max(1);
    let walker_handle = thread::Builder::new()
        .name(format!("reposearch-index-{}", repo.name))
        .spawn(move || {
            let mut builder = policy.walk_builder(&walker_root);
            builder.threads(walker_threads);
            let walker = builder.build_parallel();
            walker.run(|| {
                let visitor_context = Arc::clone(&walker_context);
                Box::new(move |result| visitor_context.visit(result))
            });
        })
        .map_err(|source| IndexError::Io {
            path: repo.root_path.clone(),
            source,
        })?;

    // The main thread is the single writer. Dropping our sender clone means the
    // bounded channel closes as soon as every walk worker finishes.
    drop(context);

    let mut writer = Writer::new(conn, repo.id);
    let mut writer_error = None;
    loop {
        match receiver.recv() {
            Ok(WorkItem::Publish {
                payload,
                payload_bytes,
            }) => {
                let result = writer.publish(payload);
                budget.release(payload_bytes);
                if let Err(error) = result {
                    writer_error = Some(error);
                    break;
                }
            }
            Ok(WorkItem::Retain { rel_path }) => writer.retain(rel_path),
            Err(_) => break,
        }
    }

    // Wake any producer blocked on the byte budget and let blocked sends fail
    // if the writer stopped early.
    budget.close();
    drop(receiver);

    let join_result = walker_handle.join();
    if let Some(error) = writer_error {
        return Err(error);
    }
    if join_result.is_err() {
        return Err(IndexError::WorkerPanic {
            repo: repo.name.clone(),
        });
    }

    let snapshot = counters.snapshot();

    // The walk itself is path-based (`ignore` has no fd-relative API), so
    // re-verify the registered root identity after the walk. A root or
    // ancestor swapped during the walk makes the seen-file set untrustworthy:
    // publish what was safely read through the pinned fd, but never prune.
    let root_verified = secure_fs::open_repo_root(
        &repo.root_path,
        Some((repo.root_dev as u64, repo.root_ino as u64)),
    )
    .is_ok();
    if !root_verified {
        tracing::warn!(
            repo = %repo.name,
            root = %repo.root_path.display(),
            "repository root changed during the walk; marking the run stale and skipping pruning"
        );
    }
    let traversal_errors =
        snapshot
            .traversal_errors
            .saturating_add(if root_verified { 0 } else { 1 });
    let clean_walk = traversal_errors == 0;
    let stale = !clean_walk || snapshot.files_unstable > 0 || snapshot.file_errors > 0;

    writer.flush()?;
    let files_pruned = if clean_walk {
        writer.prune(existing.as_ref())? as u64
    } else {
        0
    };
    let stats = writer.stats();
    drop(writer);

    let report = IndexReport {
        repo_name: repo.name.clone(),
        status: if stale {
            IndexRunStatus::Stale
        } else {
            IndexRunStatus::Ok
        },
        files_scanned: snapshot.files_scanned,
        files_changed: stats.files_changed,
        files_pruned,
        files_skipped: snapshot.files_skipped,
        files_retained: snapshot.files_retained,
        files_unchanged: snapshot.files_unchanged,
        files_unstable: snapshot.files_unstable,
        files_content_secret: snapshot.files_content_secret,
        traversal_errors,
        batches_committed: stats.batches_committed,
    };

    update_run_state(conn, run_id, repo.id, &report, None)?;
    Ok(report)
}

fn update_run_state(
    conn: &Connection,
    run_id: i64,
    repo_id: i64,
    report: &IndexReport,
    error_summary: Option<&str>,
) -> Result<(), IndexError> {
    let finished_at = unix_now();
    let (file_count, chunk_count): (i64, i64) = conn.query_row(
        "SELECT (SELECT count(*) FROM files WHERE repo_id = ?1), \
                (SELECT count(*) FROM chunks WHERE repo_id = ?1)",
        [repo_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;

    conn.execute(
        "UPDATE repos SET last_indexed_at = ?1, last_index_status = ?2, \
         file_count = ?3, chunk_count = ?4 WHERE id = ?5",
        params![
            finished_at,
            report.status.as_str(),
            file_count,
            chunk_count,
            repo_id
        ],
    )?;
    conn.execute(
        "UPDATE index_runs SET finished_at = ?1, status = ?2, files_scanned = ?3, \
         files_changed = ?4, files_pruned = ?5, error_summary = ?6 WHERE id = ?7",
        params![
            finished_at,
            report.status.as_str(),
            report.files_scanned as i64,
            report.files_changed as i64,
            report.files_pruned as i64,
            error_summary,
            run_id
        ],
    )?;
    Ok(())
}

fn mark_run_failed(conn: &Connection, run_id: i64, repo_id: i64, error: &IndexError) {
    let finished_at = unix_now();
    let summary = error.to_string();
    let _ = conn.execute(
        "UPDATE index_runs SET finished_at = ?1, status = 'failed', error_summary = ?2 \
         WHERE id = ?3",
        params![finished_at, summary, run_id],
    );

    // Batches committed before the failure are real; keep the cached counts
    // truthful even though the run itself failed.
    let counts: Option<(i64, i64)> = conn
        .query_row(
            "SELECT (SELECT count(*) FROM files WHERE repo_id = ?1), \
                    (SELECT count(*) FROM chunks WHERE repo_id = ?1)",
            [repo_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .ok();
    let (file_count, chunk_count) = counts.unwrap_or((0, 0));
    let _ = conn.execute(
        "UPDATE repos SET last_indexed_at = ?1, last_index_status = 'failed', \
         file_count = ?2, chunk_count = ?3 WHERE id = ?4",
        params![finished_at, file_count, chunk_count, repo_id],
    );
}

fn load_existing(
    conn: &Connection,
    repo_id: i64,
) -> Result<HashMap<String, ExistingFile>, IndexError> {
    let mut stmt = conn.prepare(
        "SELECT id, rel_path, mtime_ns, ctime_ns, size_bytes, sha256 \
         FROM files WHERE repo_id = ?1",
    )?;
    let rows = stmt.query_map([repo_id], |row| {
        Ok((
            row.get::<_, String>(1)?,
            ExistingFile {
                id: row.get(0)?,
                mtime_ns: row.get(2)?,
                ctime_ns: row.get(3)?,
                size_bytes: row.get(4)?,
                sha256: row.get(5)?,
            },
        ))
    })?;

    let mut existing = HashMap::new();
    for row in rows {
        let (rel_path, file) = row?;
        existing.insert(rel_path, file);
    }
    Ok(existing)
}

/// Work item sent from a walk worker to the single writer.
enum WorkItem {
    Publish {
        payload: FilePayload,
        payload_bytes: usize,
    },
    Retain {
        rel_path: String,
    },
}

/// Shared per-repository worker state.
struct WorkerContext {
    root: PathBuf,
    root_fd: Arc<OwnedFd>,
    existing: Arc<HashMap<String, ExistingFile>>,
    config: Arc<Config>,
    verify_hashes: bool,
    sender: Sender<WorkItem>,
    budget: Arc<ByteBudget>,
    counters: Arc<Counters>,
}

impl WorkerContext {
    fn visit(&self, result: Result<ignore::DirEntry, ignore::Error>) -> ignore::WalkState {
        let entry = match result {
            Ok(entry) => entry,
            Err(error) => {
                self.counters
                    .traversal_errors
                    .fetch_add(1, Ordering::Relaxed);
                tracing::debug!(root = %self.root.display(), %error, "walk traversal error");
                return ignore::WalkState::Continue;
            }
        };

        if entry.depth() == 0 {
            return ignore::WalkState::Continue;
        }
        if entry.path_is_symlink() {
            self.skip(SkipReason::Symlink);
            return ignore::WalkState::Continue;
        }
        let Some(file_type) = entry.file_type() else {
            return ignore::WalkState::Continue;
        };
        if !file_type.is_file() {
            return ignore::WalkState::Continue;
        }

        let rel_path = match entry.path().strip_prefix(&self.root) {
            Ok(path) => match path.to_str() {
                Some(path) => path.to_owned(),
                None => {
                    self.skip(SkipReason::UnsafePath);
                    return ignore::WalkState::Continue;
                }
            },
            Err(_) => {
                self.skip(SkipReason::UnsafePath);
                return ignore::WalkState::Continue;
            }
        };

        self.counters.files_scanned.fetch_add(1, Ordering::Relaxed);

        let metadata = match entry.metadata() {
            Ok(metadata) => metadata,
            Err(error) => {
                self.note_file_error(&rel_path, &error);
                return self.retain(&rel_path);
            }
        };
        let fingerprint = metadata_fingerprint(&metadata);

        if !self.verify_hashes {
            if let Some(existing) = self.existing.get(&rel_path) {
                if existing.metadata_matches(fingerprint) {
                    self.counters
                        .files_unchanged
                        .fetch_add(1, Ordering::Relaxed);
                    return self.retain(&rel_path);
                }
            }
        }

        self.read_and_publish(&rel_path, entry.path())
    }

    fn read_and_publish(
        &self,
        rel_path: &str,
        absolute_path: &std::path::Path,
    ) -> ignore::WalkState {
        let read = self.read_stable(rel_path, absolute_path);
        let stable = match read {
            Ok(StableReadResult::Stable(stable)) => stable,
            Ok(StableReadResult::TooLarge) => {
                self.skip(SkipReason::TooLarge);
                return ignore::WalkState::Continue;
            }
            Ok(StableReadResult::Unstable) => {
                self.counters.files_unstable.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    path = %absolute_path.display(),
                    "file metadata kept changing during read; retaining the previous version"
                );
                return self.retain(rel_path);
            }
            Err(error) => return self.handle_read_error(rel_path, absolute_path, error),
        };

        let text = match policy::validate_text(&stable.bytes) {
            Ok(text) => text,
            Err(reason) => {
                self.skip(reason);
                return ignore::WalkState::Continue;
            }
        };

        // D-25: the scan covers the entire decoded file, before chunking, so a
        // credential spanning a chunk boundary can never be published.
        if policy::content_secret_scan(text) {
            self.counters
                .files_content_secret
                .fetch_add(1, Ordering::Relaxed);
            self.skip(SkipReason::ContentSecret);
            return ignore::WalkState::Continue;
        }

        let existing = self.existing.get(rel_path);
        if let Some(existing) = existing {
            if existing.sha256.as_slice() == stable.sha256 {
                self.counters
                    .files_unchanged
                    .fetch_add(1, Ordering::Relaxed);
                return self.retain(rel_path);
            }
        }

        let chunks = chunk_text(text, &self.config);
        let payload = FilePayload {
            rel_path: rel_path.to_owned(),
            ext: extension_for(rel_path),
            mtime_ns: stable.mtime_ns,
            ctime_ns: stable.ctime_ns,
            size_bytes: stable.size_bytes,
            sha256: stable.sha256,
            line_count: line_count(text) as i64,
            chunks,
            existing_file_id: existing.map(|file| file.id),
        };
        let payload_bytes = payload.payload_bytes();
        if self.send(
            WorkItem::Publish {
                payload,
                payload_bytes,
            },
            payload_bytes,
        ) {
            ignore::WalkState::Continue
        } else {
            ignore::WalkState::Quit
        }
    }

    fn handle_read_error(
        &self,
        rel_path: &str,
        absolute_path: &std::path::Path,
        error: JailError,
    ) -> ignore::WalkState {
        match &error {
            JailError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound => {
                // The file disappeared between the walk and the open. A clean
                // walk's final prune removes its old rows.
                self.counters.files_skipped.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(path = %absolute_path.display(), "file disappeared before read");
                ignore::WalkState::Continue
            }
            JailError::Io { source, .. } if source.kind() == io::ErrorKind::PermissionDenied => {
                self.counters.file_errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    path = %absolute_path.display(),
                    "permission denied while reading; retaining the previous version"
                );
                self.retain(rel_path)
            }
            JailError::SymlinkRejected { .. } => {
                self.skip(SkipReason::Symlink);
                ignore::WalkState::Continue
            }
            JailError::NotRegularFile { .. } => {
                self.skip(SkipReason::Symlink);
                ignore::WalkState::Continue
            }
            JailError::UnsafePath { .. } => {
                self.skip(SkipReason::UnsafePath);
                ignore::WalkState::Continue
            }
            _ => {
                self.counters.file_errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    path = %absolute_path.display(),
                    error = %error,
                    "could not read file; retaining the previous version"
                );
                self.retain(rel_path)
            }
        }
    }

    fn read_stable(
        &self,
        rel_path: &str,
        _absolute_path: &std::path::Path,
    ) -> Result<StableReadResult, JailError> {
        #[cfg(test)]
        if test_support::is_forced_unstable(rel_path) {
            let absolute_path = _absolute_path.to_path_buf();
            return read_stable_file_with_hook(
                self.root_fd.as_fd(),
                rel_path,
                self.config.max_file_size_bytes,
                |_| {
                    use std::io::Write;
                    if let Ok(mut file) = std::fs::OpenOptions::new()
                        .append(true)
                        .open(&absolute_path)
                    {
                        let _ = file.write_all(b"x");
                    }
                },
            );
        }

        read_stable_file(
            self.root_fd.as_fd(),
            rel_path,
            self.config.max_file_size_bytes,
        )
    }

    fn skip(&self, reason: SkipReason) {
        self.counters.files_skipped.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(reason = reason.as_str(), "skipping file");
    }

    fn retain(&self, rel_path: &str) -> ignore::WalkState {
        self.counters.files_retained.fetch_add(1, Ordering::Relaxed);
        self.sender
            .send(WorkItem::Retain {
                rel_path: rel_path.to_owned(),
            })
            .map(|()| ignore::WalkState::Continue)
            .unwrap_or(ignore::WalkState::Quit)
    }

    fn send(&self, item: WorkItem, payload_bytes: usize) -> bool {
        if !self.budget.acquire(payload_bytes) {
            return false;
        }
        match self.sender.send(item) {
            Ok(()) => true,
            Err(_) => {
                self.budget.release(payload_bytes);
                false
            }
        }
    }

    fn note_file_error(&self, rel_path: &str, error: &ignore::Error) {
        self.counters.file_errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(path = %rel_path, %error, "could not read file metadata");
    }
}

/// Counters filled concurrently by walk workers.
#[derive(Default)]
struct Counters {
    files_scanned: AtomicU64,
    files_skipped: AtomicU64,
    files_unchanged: AtomicU64,
    files_retained: AtomicU64,
    files_unstable: AtomicU64,
    files_content_secret: AtomicU64,
    file_errors: AtomicU64,
    traversal_errors: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default)]
struct CounterSnapshot {
    files_scanned: u64,
    files_skipped: u64,
    files_unchanged: u64,
    files_retained: u64,
    files_unstable: u64,
    files_content_secret: u64,
    file_errors: u64,
    traversal_errors: u64,
}

impl Counters {
    fn snapshot(&self) -> CounterSnapshot {
        CounterSnapshot {
            files_scanned: self.files_scanned.load(Ordering::Relaxed),
            files_skipped: self.files_skipped.load(Ordering::Relaxed),
            files_unchanged: self.files_unchanged.load(Ordering::Relaxed),
            files_retained: self.files_retained.load(Ordering::Relaxed),
            files_unstable: self.files_unstable.load(Ordering::Relaxed),
            files_content_secret: self.files_content_secret.load(Ordering::Relaxed),
            file_errors: self.file_errors.load(Ordering::Relaxed),
            traversal_errors: self.traversal_errors.load(Ordering::Relaxed),
        }
    }
}

/// Dual item/byte bound for the producer channel (D-08).
///
/// Item count is bounded by the crossbeam channel itself. This type adds a
/// blocking payload-byte budget. A single item larger than the whole budget is
/// allowed to make progress when nothing else is queued; every other producer
/// waits for the writer to drain bytes first.
struct ByteBudget {
    capacity: usize,
    state: Mutex<BudgetState>,
    available: Condvar,
}

#[derive(Debug, Default)]
struct BudgetState {
    queued: usize,
    closed: bool,
}

impl ByteBudget {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(BudgetState::default()),
            available: Condvar::new(),
        }
    }

    fn acquire(&self, bytes: usize) -> bool {
        let mut state = self.lock();
        loop {
            if state.closed {
                return false;
            }
            if state.queued == 0 || state.queued.saturating_add(bytes) <= self.capacity {
                state.queued = state.queued.saturating_add(bytes);
                return true;
            }
            state = self
                .available
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn release(&self, bytes: usize) {
        let mut state = self.lock();
        state.queued = state.queued.saturating_sub(bytes);
        self.available.notify_all();
    }

    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        self.available.notify_all();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BudgetState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Result of the D-05 stable-read protocol.
#[derive(Debug)]
pub(crate) enum StableReadResult {
    Stable(StableFile),
    TooLarge,
    Unstable,
}

/// A stable file snapshot whose bytes, hash, and metadata all describe the
/// same version.
#[derive(Debug)]
pub(crate) struct StableFile {
    pub(crate) bytes: Vec<u8>,
    pub(crate) sha256: [u8; 32],
    pub(crate) mtime_ns: i64,
    pub(crate) ctime_ns: i64,
    pub(crate) size_bytes: i64,
}

/// Read a file through the S-04 jail using the D-05 protocol.
///
/// Watch mode calls this directly for every notified path (D-07): it never
/// consults the metadata fast path before a stable read.
pub(crate) fn read_stable_file(
    root_fd: BorrowedFd<'_>,
    rel_path: &str,
    max_file_size_bytes: u64,
) -> Result<StableReadResult, JailError> {
    read_stable_file_with_hook(root_fd, rel_path, max_file_size_bytes, |_| {})
}

/// Stable-read implementation with a test hook invoked after each read and
/// before the second `fstat` on the same descriptor.
fn read_stable_file_with_hook<F>(
    root_fd: BorrowedFd<'_>,
    rel_path: &str,
    max_file_size_bytes: u64,
    mut after_read: F,
) -> Result<StableReadResult, JailError>
where
    F: FnMut(usize),
{
    for attempt in 0..STABLE_READ_ATTEMPTS {
        let (mut file, _stat) = secure_fs::resolve_regular_file(root_fd, rel_path)?;

        let before = file.metadata().map_err(|source| JailError::Io {
            path: rel_path.to_owned(),
            source,
        })?;
        if before.len() > max_file_size_bytes {
            return Ok(StableReadResult::TooLarge);
        }

        let read_cap = max_file_size_bytes.saturating_add(1);
        let mut bytes = Vec::with_capacity(
            usize::try_from(before.len().min(read_cap))
                .unwrap_or(usize::MAX)
                .min(1024 * 1024),
        );
        {
            let mut limited = (&mut file).take(read_cap);
            limited
                .read_to_end(&mut bytes)
                .map_err(|source| JailError::Io {
                    path: rel_path.to_owned(),
                    source,
                })?;
        }
        if bytes.len() as u64 > max_file_size_bytes {
            return Ok(StableReadResult::TooLarge);
        }

        after_read(attempt);

        let after = file.metadata().map_err(|source| JailError::Io {
            path: rel_path.to_owned(),
            source,
        })?;
        let before_fingerprint = metadata_fingerprint(&before);
        let after_fingerprint = metadata_fingerprint(&after);

        if before_fingerprint == after_fingerprint {
            return Ok(StableReadResult::Stable(StableFile {
                sha256: hash::sha256_bytes(&bytes),
                bytes,
                mtime_ns: after_fingerprint.mtime_ns,
                ctime_ns: after_fingerprint.ctime_ns,
                size_bytes: after_fingerprint.size_bytes,
            }));
        }

        if attempt + 1 < STABLE_READ_ATTEMPTS {
            thread::sleep(Duration::from_millis(2 * (attempt as u64 + 1)));
        }
    }

    Ok(StableReadResult::Unstable)
}

fn metadata_fingerprint(metadata: &std::fs::Metadata) -> MetadataFingerprint {
    use std::os::unix::fs::MetadataExt;

    MetadataFingerprint {
        mtime_ns: nanosecond_timestamp(metadata.mtime(), metadata.mtime_nsec()),
        ctime_ns: nanosecond_timestamp(metadata.ctime(), metadata.ctime_nsec()),
        size_bytes: i64::try_from(metadata.len()).unwrap_or(i64::MAX),
    }
}

fn nanosecond_timestamp(seconds: i64, nanos: i64) -> i64 {
    seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
}

pub(crate) fn extension_for(rel_path: &str) -> String {
    std::path::Path::new(rel_path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod test_support {
    #![forbid(unsafe_code)]

    use std::sync::Mutex;

    static FORCED_UNSTABLE: Mutex<Option<String>> = Mutex::new(None);

    pub(crate) fn force_unstable_path(path: Option<&str>) {
        let mut guard = FORCED_UNSTABLE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = path.map(str::to_owned);
    }

    pub(crate) fn is_forced_unstable(path: &str) -> bool {
        let guard = FORCED_UNSTABLE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.as_deref().is_some_and(|forced| forced == path)
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        fs,
        io::Write,
        os::unix::fs::PermissionsExt,
        path::{Path, PathBuf},
        process::Command,
        thread,
        time::Duration,
    };

    use rusqlite::{params, OptionalExtension};

    use super::*;
    use crate::{
        db::{test_support::TestDir, Db},
        repo::add_repo,
    };

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct FileRow {
        id: i64,
        mtime_ns: i64,
        ctime_ns: i64,
        size_bytes: i64,
        sha256: Vec<u8>,
        line_count: i64,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StoredChunk {
        chunk_seq: i64,
        start_line: i64,
        primary_end_line: i64,
        end_line: i64,
        start_byte: i64,
        primary_byte_len: i64,
        content: String,
    }

    struct Fixture {
        _dir: TestDir,
        root: PathBuf,
        db: Db,
        repo: RepoRecord,
        config: Config,
    }

    impl Fixture {
        fn new(config: Config) -> Self {
            let dir = TestDir::new();
            let data_dir = dir.path().join("data");
            let root = dir.path().join("repo");
            fs::create_dir_all(&root).expect("create fixture root");
            let mut db = Db::initialize(&data_dir).expect("initialize fixture database");
            let repo = add_repo(db.conn_mut(), &root, None).expect("register fixture repo");
            Self {
                _dir: dir,
                root: repo.root_path.clone(),
                db,
                repo,
                config,
            }
        }

        fn write(&self, rel_path: &str, contents: impl AsRef<[u8]>) -> PathBuf {
            let path = self.root.join(rel_path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create fixture parent");
            }
            fs::write(&path, contents).expect("write fixture file");
            path
        }

        fn index(&mut self) -> IndexReport {
            self.index_with(IndexOptions::default())
        }

        fn index_with(&mut self, options: IndexOptions) -> IndexReport {
            index_repo(self.db.conn_mut(), &self.config, &self.repo, &options)
                .expect("index fixture")
        }

        fn file_row(&self, rel_path: &str) -> Option<FileRow> {
            self.db
                .conn()
                .query_row(
                    "SELECT id, mtime_ns, ctime_ns, size_bytes, sha256, line_count \
                     FROM files WHERE repo_id = ?1 AND rel_path = ?2",
                    params![self.repo.id, rel_path],
                    |row| {
                        Ok(FileRow {
                            id: row.get(0)?,
                            mtime_ns: row.get(1)?,
                            ctime_ns: row.get(2)?,
                            size_bytes: row.get(3)?,
                            sha256: row.get(4)?,
                            line_count: row.get(5)?,
                        })
                    },
                )
                .optional()
                .expect("read file row")
        }

        fn all_file_rows(&self) -> Vec<(String, FileRow)> {
            let mut stmt = self
                .db
                .conn()
                .prepare(
                    "SELECT rel_path, id, mtime_ns, ctime_ns, size_bytes, sha256, line_count \
                     FROM files WHERE repo_id = ?1 ORDER BY rel_path",
                )
                .expect("prepare file rows");
            stmt.query_map([self.repo.id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    FileRow {
                        id: row.get(1)?,
                        mtime_ns: row.get(2)?,
                        ctime_ns: row.get(3)?,
                        size_bytes: row.get(4)?,
                        sha256: row.get(5)?,
                        line_count: row.get(6)?,
                    },
                ))
            })
            .expect("query file rows")
            .collect::<rusqlite::Result<Vec<_>>>()
            .expect("read file rows")
        }

        fn chunks_for(&self, rel_path: &str) -> Vec<StoredChunk> {
            let mut stmt = self
                .db
                .conn()
                .prepare(
                    "SELECT chunk_seq, start_line, primary_end_line, end_line, start_byte, \
                     primary_byte_len, content FROM chunks \
                     WHERE repo_id = ?1 AND rel_path = ?2 ORDER BY chunk_seq",
                )
                .expect("prepare chunk rows");
            stmt.query_map(params![self.repo.id, rel_path], |row| {
                Ok(StoredChunk {
                    chunk_seq: row.get(0)?,
                    start_line: row.get(1)?,
                    primary_end_line: row.get(2)?,
                    end_line: row.get(3)?,
                    start_byte: row.get(4)?,
                    primary_byte_len: row.get(5)?,
                    content: row.get(6)?,
                })
            })
            .expect("query chunk rows")
            .collect::<rusqlite::Result<Vec<_>>>()
            .expect("read chunk rows")
        }

        fn scalar(&self, sql: &str) -> i64 {
            self.db
                .conn()
                .query_row(sql, [], |row| row.get(0))
                .unwrap_or_else(|error| panic!("scalar query {sql:?}: {error}"))
        }

        fn fts_hits(&self, term: &str) -> i64 {
            self.db
                .conn()
                .query_row(
                    "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH ?1",
                    [term],
                    |row| row.get(0),
                )
                .unwrap_or_else(|error| panic!("fts query {term:?}: {error}"))
        }

        fn repo_status(&self) -> (String, i64, i64, Option<i64>) {
            self.db
                .conn()
                .query_row(
                    "SELECT last_index_status, file_count, chunk_count, last_indexed_at \
                     FROM repos WHERE id = ?1",
                    [self.repo.id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .expect("read repo status")
        }

        fn last_run(&self) -> (String, i64, i64, i64, Option<String>) {
            self.db
                .conn()
                .query_row(
                    "SELECT status, files_scanned, files_changed, files_pruned, error_summary \
                     FROM index_runs WHERE repo_id = ?1 ORDER BY id DESC LIMIT 1",
                    [self.repo.id],
                    |row| {
                        Ok((
                            row.get(0)?,
                            row.get(1)?,
                            row.get(2)?,
                            row.get(3)?,
                            row.get(4)?,
                        ))
                    },
                )
                .expect("read last index run")
        }

        fn assert_integrity(&self) {
            self.db.integrity_check().expect("database integrity");
            self.db.verify_fts_integrity().expect("fts integrity");
        }
    }

    fn touch_with_timestamp(path: &Path, stamp: &str) {
        let status = Command::new("touch")
            .arg("-t")
            .arg(stamp)
            .arg(path)
            .status()
            .expect("run touch");
        assert!(status.success(), "touch failed for {}", path.display());
    }

    struct ForcedUnstableGuard;

    impl Drop for ForcedUnstableGuard {
        fn drop(&mut self) {
            test_support::force_unstable_path(None);
        }
    }

    struct DirectoryModeGuard {
        path: PathBuf,
        permissions: fs::Permissions,
    }

    impl Drop for DirectoryModeGuard {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.path, self.permissions.clone());
        }
    }

    #[test]
    fn indexes_text_into_files_chunks_and_fts_with_exact_ownership() {
        let mut fixture = Fixture::new(Config {
            indexer_threads: 2,
            ..Config::default()
        });
        let main_contents = "fn main() {\n    println!(\"hello_unique\");\n}\n";
        fixture.write("src/main.rs", main_contents);
        fixture.write("docs/readme.md", "# Title\n\nreadme_unique\n");
        fixture.write("empty.txt", "");

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_scanned, 3);
        assert_eq!(report.files_changed, 3);
        assert_eq!(report.files_unchanged, 0);
        assert_eq!(report.files_pruned, 0);
        assert_eq!(report.traversal_errors, 0);
        assert_eq!(report.batches_committed, 1);

        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 3);
        assert_eq!(fixture.scalar("SELECT count(*) FROM chunks"), 2);
        assert_eq!(fixture.fts_hits("hello_unique"), 1);
        assert_eq!(fixture.fts_hits("readme_unique"), 1);
        assert_eq!(fixture.fts_hits("missing_token"), 0);

        let main_row = fixture.file_row("src/main.rs").expect("main.rs row");
        assert_eq!(main_row.size_bytes, main_contents.len() as i64);
        assert_eq!(main_row.line_count, 3);
        assert_eq!(
            main_row.sha256,
            hash::sha256_bytes(main_contents.as_bytes())
        );
        assert_eq!(main_row.sha256.len(), hash::SHA256_LEN);

        let empty_row = fixture.file_row("empty.txt").expect("empty row");
        assert_eq!(empty_row.line_count, 0);
        assert!(fixture.chunks_for("empty.txt").is_empty());

        let stored = fixture.chunks_for("src/main.rs");
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].chunk_seq, 0);
        assert_eq!(stored[0].start_line, 1);
        assert_eq!(stored[0].primary_end_line, 3);
        assert_eq!(stored[0].end_line, 3);
        assert_eq!(stored[0].start_byte, 0);
        assert_eq!(stored[0].primary_byte_len, main_contents.len() as i64);
        assert_eq!(stored[0].content, main_contents);

        let (last_status, file_count, chunk_count, last_indexed_at) = fixture.repo_status();
        assert_eq!(last_status, "ok");
        assert_eq!(file_count, 3);
        assert_eq!(chunk_count, 2);
        assert!(last_indexed_at.is_some());

        let (run_status, scanned, changed, pruned, error_summary) = fixture.last_run();
        assert_eq!(run_status, "ok");
        assert_eq!(scanned, 3);
        assert_eq!(changed, 3);
        assert_eq!(pruned, 0);
        assert!(error_summary.is_none());
        fixture.assert_integrity();
    }

    #[test]
    fn long_file_persists_two_chunks_with_overlap_and_lossless_primary_bytes() {
        let mut fixture = Fixture::new(Config::default());
        let text: String = (1..=200).map(|line| format!("line {line:03}\n")).collect();
        fixture.write("src/long.rs", &text);

        let report = fixture.index();
        assert_eq!(report.files_changed, 1);

        let chunks = fixture.chunks_for("src/long.rs");
        assert_eq!(chunks.len(), 2);
        let first = &chunks[0];
        let second = &chunks[1];
        assert_eq!(first.start_line, 1);
        assert_eq!(first.primary_end_line, 100);
        assert_eq!(first.end_line, 108);
        assert_eq!(second.start_line, 101);
        assert_eq!(second.primary_end_line, 200);

        let line_len = "line 001\n".len() as i64;
        assert_eq!(first.start_byte, 0);
        assert_eq!(first.primary_byte_len, line_len * 100);
        assert_eq!(second.start_byte, line_len * 100);
        assert_eq!(second.primary_byte_len, text.len() as i64 - line_len * 100);

        let mut reassembled = String::new();
        for chunk in &chunks {
            reassembled.push_str(&chunk.content[..chunk.primary_byte_len as usize]);
        }
        assert_eq!(reassembled, text);
        assert_eq!(
            first.content.len() as i64,
            first.primary_byte_len + 8 * line_len,
            "chunk 0 content includes the eight-line overlap tail"
        );
    }

    #[test]
    fn unchanged_reindex_rewrites_zero_file_or_chunk_rows() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/one.rs", "pub fn one() -> u8 { 1 }\n");
        fixture.write("src/two.rs", "pub fn two() -> u8 { 2 }\n");
        fixture.index();

        let files_before = fixture.all_file_rows();
        let chunks_before: Vec<_> = files_before
            .iter()
            .map(|(path, _)| fixture.chunks_for(path))
            .collect();

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_changed, 0);
        assert_eq!(report.files_pruned, 0);
        assert_eq!(report.files_unchanged, 2);
        assert_eq!(report.files_retained, 2);

        assert_eq!(fixture.all_file_rows(), files_before);
        let chunks_after: Vec<_> = files_before
            .iter()
            .map(|(path, _)| fixture.chunks_for(path))
            .collect();
        assert_eq!(chunks_after, chunks_before);
    }

    #[test]
    fn default_metadata_fast_path_detects_backdated_same_size_edit_via_ctime() {
        let mut fixture = Fixture::new(Config::default());
        let path = fixture.write("src/edit.rs", "alpha = 1\n");
        touch_with_timestamp(&path, "200001010000");
        fixture.index();

        let before = fixture.file_row("src/edit.rs").expect("initial row");
        thread::sleep(Duration::from_millis(20));

        fixture.write("src/edit.rs", "beta  = 2\n");
        touch_with_timestamp(&path, "200001010000");

        let metadata = fs::metadata(&path).expect("edited metadata");
        let fingerprint = metadata_fingerprint(&metadata);
        assert_eq!(
            fingerprint.mtime_ns, before.mtime_ns,
            "touch must restore the original mtime"
        );
        assert!(
            fingerprint.ctime_ns > before.ctime_ns,
            "the kernel must have advanced ctime"
        );

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_changed, 1);

        let after = fixture.file_row("src/edit.rs").expect("republished row");
        assert_eq!(after.mtime_ns, before.mtime_ns);
        assert_eq!(after.size_bytes, before.size_bytes);
        assert!(after.ctime_ns > before.ctime_ns);
        assert_ne!(after.sha256, before.sha256);
        assert_eq!(fixture.fts_hits("alpha"), 0);
        assert_eq!(fixture.fts_hits("beta"), 1);
    }

    #[test]
    fn verify_hashes_rehashes_even_when_metadata_fast_path_would_skip() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/gap.rs", "alpha = 1\n");
        fixture.index();
        let before = fixture.file_row("src/gap.rs").expect("initial row");

        thread::sleep(Duration::from_millis(20));
        fixture.write("src/gap.rs", "beta  = 2\n");

        // Simulate the documented residual D-07 gap: the stored metadata is
        // manually made identical to the live file, hiding the edit from the
        // fast path. Only --verify-hashes can recover it.
        let metadata = fs::metadata(fixture.root.join("src/gap.rs")).expect("metadata");
        let fingerprint = metadata_fingerprint(&metadata);
        fixture
            .db
            .conn()
            .execute(
                "UPDATE files SET mtime_ns = ?1, ctime_ns = ?2, size_bytes = ?3 \
                 WHERE repo_id = ?4 AND rel_path = 'src/gap.rs'",
                params![
                    fingerprint.mtime_ns,
                    fingerprint.ctime_ns,
                    fingerprint.size_bytes,
                    fixture.repo.id
                ],
            )
            .expect("simulate metadata gap");

        let fast = fixture.index();
        assert_eq!(fast.files_changed, 0);
        assert_eq!(
            fixture.file_row("src/gap.rs").expect("row").sha256,
            before.sha256
        );

        let verified = fixture.index_with(IndexOptions {
            verify_hashes: true,
        });
        assert_eq!(verified.files_changed, 1);
        let after = fixture.file_row("src/gap.rs").expect("row");
        assert_ne!(after.sha256, before.sha256);
        assert_eq!(fixture.fts_hits("alpha"), 0);
        assert_eq!(fixture.fts_hits("beta"), 1);
    }

    #[test]
    fn stable_read_returns_matching_bytes_hash_and_metadata() {
        let dir = TestDir::new();
        let root = fs::canonicalize(dir.path()).expect("canonicalize fixture");
        fs::write(root.join("stable.txt"), "stable payload\n").expect("write fixture");
        let (root_fd, _, _) = secure_fs::open_repo_root(&root, None).expect("open root");

        match read_stable_file(root_fd.as_fd(), "stable.txt", 1024).expect("stable read") {
            StableReadResult::Stable(stable) => {
                assert_eq!(stable.bytes, b"stable payload\n");
                assert_eq!(stable.sha256, hash::sha256_bytes(b"stable payload\n"));
                assert_eq!(stable.size_bytes, 15);
                let metadata = fs::metadata(root.join("stable.txt")).expect("metadata");
                let fingerprint = metadata_fingerprint(&metadata);
                assert_eq!(stable.mtime_ns, fingerprint.mtime_ns);
                assert_eq!(stable.ctime_ns, fingerprint.ctime_ns);
            }
            other => panic!("expected stable read, got {other:?}"),
        }

        match read_stable_file(root_fd.as_fd(), "stable.txt", 4).expect("oversized read") {
            StableReadResult::TooLarge => {}
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }

    #[test]
    fn stable_read_retries_three_times_when_metadata_keeps_changing() {
        let dir = TestDir::new();
        let root = fs::canonicalize(dir.path()).expect("canonicalize fixture");
        let path = root.join("churn.txt");
        fs::write(&path, "initial\n").expect("write fixture");
        let (root_fd, _, _) = secure_fs::open_repo_root(&root, None).expect("open root");

        let mut attempts = 0;
        let result = read_stable_file_with_hook(root_fd.as_fd(), "churn.txt", 1024, |_| {
            attempts += 1;
            let mut file = fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .expect("open churn file");
            file.write_all(b"x").expect("append churn byte");
        })
        .expect("churn read");

        assert_eq!(attempts, STABLE_READ_ATTEMPTS);
        assert!(matches!(result, StableReadResult::Unstable));
    }

    #[test]
    fn unstable_metadata_retains_previous_rows_and_marks_run_stale() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/unstable.rs", "stable_needle\n");
        fixture.index();
        let before = fixture.file_row("src/unstable.rs").expect("initial row");
        let chunks_before = fixture.chunks_for("src/unstable.rs");

        test_support::force_unstable_path(Some("src/unstable.rs"));
        let _guard = ForcedUnstableGuard;

        // Force the read path: an unchanged metadata triple would otherwise
        // take the fast path and never open the file.
        let report = fixture.index_with(IndexOptions {
            verify_hashes: true,
        });
        assert_eq!(report.status, IndexRunStatus::Stale);
        assert_eq!(report.files_unstable, 1);
        assert_eq!(report.files_changed, 0);
        assert_eq!(report.files_pruned, 0);
        assert_eq!(report.files_retained, 1);

        assert_eq!(
            fixture.file_row("src/unstable.rs").expect("retained row"),
            before
        );
        assert_eq!(fixture.chunks_for("src/unstable.rs"), chunks_before);
        assert_eq!(fixture.repo_status().0, "stale");
        let (run_status, _, _, _, _) = fixture.last_run();
        assert_eq!(run_status, "stale");
        assert_eq!(fixture.fts_hits("stable_needle"), 1);
    }

    #[test]
    fn content_secret_is_whole_file_excluded_and_previous_rows_are_pruned() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/clean.rs", "clean_marker = 1;\n");
        fixture.write("src/embedded.rs", "ordinary_prefix_marker\n");
        fixture.index();
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 2);

        // Put `let token =` and its value in different chunks, separated only
        // by whitespace. No single chunk sees the whole assignment, but the
        // whole-file D-25 scan must still exclude the entire file.
        let mut lines: Vec<String> = (1..=220)
            .map(|line| format!("let filler_{line:03} = {line};"))
            .collect();
        lines[94] = "let token =".to_owned();
        for line in lines.iter_mut().take(109).skip(95) {
            line.clear();
        }
        lines[109] = "    \"abcdefghijklmnop1234\";".to_owned();
        fixture.write("src/embedded.rs", lines.join("\n") + "\n");

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_content_secret, 1);
        assert_eq!(report.files_pruned, 1);
        assert_eq!(report.files_changed, 0);
        assert_eq!(report.files_skipped, 1);

        assert!(fixture.file_row("src/embedded.rs").is_none());
        assert!(fixture.chunks_for("src/embedded.rs").is_empty());
        assert_eq!(fixture.fts_hits("filler_150"), 0);
        assert_eq!(fixture.fts_hits("abcdefghijklmnop1234"), 0);
        assert!(fixture.file_row("src/clean.rs").is_some());
        fixture.assert_integrity();

        fixture.write(
            "src/new_secret.rs",
            "// AKIAABCDEFGHIJKLMNOP\nfn ordinary_name() {}\n",
        );
        let report = fixture.index();
        // The previously edited embedded file is still secret and is scanned
        // again, plus the new secret file.
        assert_eq!(report.files_content_secret, 2);
        assert_eq!(report.files_changed, 0);
        assert!(fixture.file_row("src/new_secret.rs").is_none());
        assert!(fixture.chunks_for("src/new_secret.rs").is_empty());
    }

    #[test]
    fn policy_excluded_paths_are_never_walked_or_indexed() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write(".env", "API_KEY=abcdefghijklmnop1234\n");
        fixture.write("Auth.JSON", "{\"token\":\"abcdefghijklmnop1234\"}");
        fixture.write("target/out.rs", "target_marker\n");
        fixture.write("node_modules/pkg/index.js", "node_marker\n");
        fixture.write(".git/config", "SENTINEL_NEVER_INDEXED\n");
        fixture.write("src/main.rs", "visible_marker\n");

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_scanned, 1);
        assert_eq!(report.files_changed, 1);
        assert_eq!(report.files_skipped, 0);
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 1);
        assert!(fixture.file_row("src/main.rs").is_some());
        assert_eq!(fixture.fts_hits("visible_marker"), 1);
        assert_eq!(fixture.fts_hits("target_marker"), 0);
        assert_eq!(fixture.fts_hits("node_marker"), 0);
        assert_eq!(fixture.fts_hits("SENTINEL_NEVER_INDEXED"), 0);
    }

    #[test]
    fn file_at_the_size_cap_is_indexed_and_growth_prunes_it() {
        let mut fixture = Fixture::new(Config {
            max_file_size_bytes: 64,
            ..Config::default()
        });
        fixture.write("boundary.txt", "a".repeat(64));
        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_changed, 1);
        assert!(fixture.file_row("boundary.txt").is_some());

        fixture.write("boundary.txt", "a".repeat(65));
        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_changed, 0);
        assert_eq!(report.files_skipped, 1);
        assert_eq!(report.files_pruned, 1);
        assert!(fixture.file_row("boundary.txt").is_none());
        assert!(fixture.chunks_for("boundary.txt").is_empty());
        fixture.assert_integrity();
    }

    #[test]
    fn binary_and_non_utf8_files_are_skipped_and_pruned() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/bin.rs", "text_before\n");
        fixture.write("src/latin.rs", "text_before\n");
        fixture.index();
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 2);

        fixture.write("src/bin.rs", [0_u8, 1, 2, 3]);
        fixture.write("src/latin.rs", [b'c', b'a', b'f', 0xe9]);

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_changed, 0);
        assert_eq!(report.files_skipped, 2);
        assert_eq!(report.files_pruned, 2);
        assert!(fixture.file_row("src/bin.rs").is_none());
        assert!(fixture.file_row("src/latin.rs").is_none());
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 0);
        fixture.assert_integrity();
    }

    #[test]
    fn deletions_and_renames_prune_old_paths_without_orphaned_fts_rows() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("old.rs", "unique_old_marker\n");
        fixture.write("gone.rs", "gone_marker\n");
        fixture.write("keep.rs", "keep_marker\n");
        fixture.index();
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 3);

        fs::rename(fixture.root.join("old.rs"), fixture.root.join("new.rs"))
            .expect("rename fixture file");
        fs::remove_file(fixture.root.join("gone.rs")).expect("delete fixture file");

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Ok);
        assert_eq!(report.files_pruned, 2);
        assert_eq!(report.files_changed, 1);
        assert_eq!(report.files_unchanged, 1);
        assert!(fixture.file_row("old.rs").is_none());
        assert!(fixture.file_row("gone.rs").is_none());
        assert!(fixture.file_row("new.rs").is_some());
        assert!(fixture.file_row("keep.rs").is_some());
        assert_eq!(fixture.fts_hits("unique_old_marker"), 1);
        assert_eq!(fixture.fts_hits("gone_marker"), 0);
        assert_eq!(fixture.fts_hits("keep_marker"), 1);
        let new_chunks = fixture.chunks_for("new.rs");
        assert_eq!(new_chunks.len(), 1);
        fixture.assert_integrity();
    }

    #[test]
    fn permission_denied_subtree_retains_rows_and_marks_run_stale() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("free.rs", "free_marker\n");
        fixture.write("locked/file.rs", "locked_marker\n");
        fixture.index();
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 2);

        let locked = fixture.root.join("locked");
        let original = fs::metadata(&locked)
            .expect("locked metadata")
            .permissions();
        let guard = DirectoryModeGuard {
            path: locked.clone(),
            permissions: original,
        };
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000))
            .expect("remove locked directory permissions");

        if fs::read_dir(&locked).is_ok() {
            // Running as root (or on a filesystem that ignores mode bits): the
            // premise of this test cannot be established.
            drop(guard);
            eprintln!("skipping permission test: process can still read mode-000 directory");
            return;
        }

        let report = fixture.index();
        assert_eq!(report.status, IndexRunStatus::Stale);
        assert!(report.traversal_errors > 0);
        assert_eq!(report.files_pruned, 0);
        assert_eq!(report.files_changed, 0);
        assert_eq!(fixture.scalar("SELECT count(*) FROM files"), 2);
        assert!(fixture.file_row("locked/file.rs").is_some());
        assert!(fixture.file_row("free.rs").is_some());
        assert_eq!(fixture.repo_status().0, "stale");
        let (run_status, _, _, pruned, summary) = fixture.last_run();
        assert_eq!(run_status, "stale");
        assert_eq!(pruned, 0);
        assert!(summary.is_none(), "traversal errors are not a failed run");
        drop(guard);
        fixture.assert_integrity();
    }

    #[test]
    fn replaced_registered_root_fails_cleanly_and_retains_previous_rows() {
        let mut fixture = Fixture::new(Config::default());
        fixture.write("src/keep.rs", "registered_marker\n");
        fixture.index();
        let before = fixture.file_row("src/keep.rs").expect("initial row");

        let parked = fixture.root.with_file_name("repo-parked");
        fs::rename(&fixture.root, &parked).expect("park registered root");
        fs::create_dir_all(fixture.root.join("src")).expect("create replacement root");
        fs::write(fixture.root.join("src/keep.rs"), "outside_replacement\n")
            .expect("write replacement file");

        let error = index_repo(
            fixture.db.conn_mut(),
            &fixture.config,
            &fixture.repo,
            &IndexOptions::default(),
        )
        .expect_err("replaced root must fail");
        assert!(
            matches!(
                error,
                IndexError::Jail {
                    source: JailError::RootReplacedOrSymlink,
                    ..
                }
            ),
            "unexpected error: {error:?}"
        );

        assert_eq!(
            fixture.file_row("src/keep.rs").expect("retained row"),
            before
        );
        assert_eq!(fixture.repo_status().0, "failed");
        let (run_status, _, _, _, summary) = fixture.last_run();
        assert_eq!(run_status, "failed");
        assert!(summary.is_some());
        assert_eq!(fixture.fts_hits("registered_marker"), 1);
        assert_eq!(fixture.fts_hits("outside_replacement"), 0);
    }

    #[test]
    fn index_all_processes_every_registered_repository() {
        let dir = TestDir::new();
        let data_dir = dir.path().join("data");
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        fs::create_dir_all(&first).expect("create first repo");
        fs::create_dir_all(&second).expect("create second repo");
        fs::write(first.join("a.rs"), "first_marker\n").expect("write first file");
        fs::write(second.join("b.rs"), "second_marker\n").expect("write second file");

        let mut db = Db::initialize(&data_dir).expect("initialize db");
        add_repo(db.conn_mut(), &first, Some("first")).expect("register first");
        add_repo(db.conn_mut(), &second, Some("second")).expect("register second");

        let reports = index_all(db.conn_mut(), &Config::default(), &IndexOptions::default())
            .expect("index all repositories");
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].repo_name, "first");
        assert_eq!(reports[1].repo_name, "second");
        assert_eq!(reports[0].files_changed, 1);
        assert_eq!(reports[1].files_changed, 1);

        let first_hits: i64 = db
            .conn()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'first_marker'",
                [],
                |row| row.get(0),
            )
            .expect("first fts");
        let second_hits: i64 = db
            .conn()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'second_marker'",
                [],
                |row| row.get(0),
            )
            .expect("second fts");
        assert_eq!((first_hits, second_hits), (1, 1));
    }
}

/// SIGKILL crash-safety harness (S-07).
///
/// A child process runs a real index pass and is killed at a randomized point
/// by the parent. The parent then proves `PRAGMA integrity_check` and the FTS
/// integrity check are clean, re-runs the index to completion, and compares
/// the converged database against a clean reference run.
#[cfg(test)]
mod crash_safety {
    #![forbid(unsafe_code)]

    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        thread,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    use super::*;
    use crate::{
        db::{test_support::TestDir, Db},
        repo::{self, add_repo},
    };

    type FileSnapshotRow = (String, String, i64, i64, i64, Vec<u8>, i64);
    type ChunkSnapshotRow = (String, i64, i64, i64, i64, i64, i64, String);

    #[derive(Debug, PartialEq, Eq)]
    struct Snapshot {
        files: Vec<FileSnapshotRow>,
        chunks: Vec<ChunkSnapshotRow>,
    }

    fn snapshot(data_dir: &Path) -> Snapshot {
        let db = Db::open_ro(data_dir).expect("open snapshot database");
        let files = {
            let mut stmt = db
                .conn()
                .prepare(
                    "SELECT rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count \
                     FROM files ORDER BY rel_path",
                )
                .expect("prepare file snapshot");
            stmt.query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                ))
            })
            .expect("query file snapshot")
            .collect::<rusqlite::Result<Vec<_>>>()
            .expect("read file snapshot")
        };
        let chunks = {
            let mut stmt = db
                .conn()
                .prepare(
                    "SELECT f.rel_path, c.chunk_seq, c.start_line, c.primary_end_line, \
                     c.end_line, c.start_byte, c.primary_byte_len, c.content \
                     FROM chunks c JOIN files f ON f.id = c.file_id \
                     ORDER BY f.rel_path, c.chunk_seq",
                )
                .expect("prepare chunk snapshot");
            stmt.query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                ))
            })
            .expect("query chunk snapshot")
            .collect::<rusqlite::Result<Vec<_>>>()
            .expect("read chunk snapshot")
        };
        Snapshot { files, chunks }
    }

    fn create_corpus(root: &Path, file_count: usize) {
        for index in 0..file_count {
            let path = root.join(format!("src/module_{index:04}.rs"));
            fs::create_dir_all(path.parent().expect("corpus parent")).expect("create corpus dir");
            let contents = format!(
                "pub const VALUE_{index:04}: usize = {index};\n\
                 pub fn needle_{index:04}() -> &'static str {{ \"unique_{index:04}\" }}\n"
            );
            fs::write(path, contents).expect("write corpus file");
        }
    }

    fn next_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn wait_for_ready(ready: &Path) {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while !ready.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "indexer child did not become ready"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn kill_child(child: &mut Child) -> bool {
        match child.try_wait().expect("poll child") {
            Some(_) => false,
            None => {
                child.kill().expect("SIGKILL indexer child");
                true
            }
        }
    }

    #[test]
    fn sigkill_mid_index_keeps_integrity_and_next_run_converges() {
        let dir = TestDir::new();
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("create corpus root");
        create_corpus(&root, 600);

        let clean_data = dir.path().join("clean-data");
        {
            let mut db = Db::initialize(&clean_data).expect("initialize clean database");
            let repo = add_repo(db.conn_mut(), &root, None).expect("register clean repo");
            index_repo(
                db.conn_mut(),
                &Config::default(),
                &repo,
                &IndexOptions::default(),
            )
            .expect("clean reference index");
            db.integrity_check().expect("clean integrity");
            db.verify_fts_integrity().expect("clean fts integrity");
        }
        let expected = snapshot(&clean_data);
        assert_eq!(expected.files.len(), 600);

        let mut random = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos() as u64
            | 1;
        let mut killed_any = false;

        for iteration in 0..3 {
            let data_dir = dir.path().join(format!("crash-data-{iteration}"));
            {
                let mut db = Db::initialize(&data_dir).expect("initialize crash database");
                add_repo(db.conn_mut(), &root, None).expect("register crash repo");
            }

            let ready = data_dir.join("child-ready");
            let mut child = Command::new(env::current_exe().expect("current test binary"))
                .args([
                    "indexer::crash_safety::crash_safety_child_indexer",
                    "--exact",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env("REPOSEARCH_CRASH_DATA_DIR", &data_dir)
                .env("REPOSEARCH_CRASH_REPO_ROOT", &root)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn indexer child");
            wait_for_ready(&ready);

            let delay_ms = 1 + (next_random(&mut random) % 25);
            thread::sleep(Duration::from_millis(delay_ms));
            killed_any |= kill_child(&mut child);
            let status = child.wait().expect("reap indexer child");

            // A clean SIGKILL should leave SQLite able to recover from the WAL
            // and both FTS indexes internally consistent.
            let mut db = Db::open_rw(&data_dir).expect("reopen crashed database");
            db.integrity_check()
                .unwrap_or_else(|error| panic!("iteration {iteration} integrity: {error}"));
            db.verify_fts_integrity()
                .unwrap_or_else(|error| panic!("iteration {iteration} fts integrity: {error}"));

            let repo = repo::list_repos(db.conn())
                .expect("list crashed repo")
                .into_iter()
                .next()
                .expect("registered crash repo");
            let report = index_repo(
                db.conn_mut(),
                &Config::default(),
                &repo,
                &IndexOptions::default(),
            )
            .expect("post-crash index");
            assert_eq!(
                report.status,
                IndexRunStatus::Ok,
                "iteration {iteration} status; child exit: {status:?}"
            );

            let actual = snapshot(&data_dir);
            assert_eq!(
                actual, expected,
                "iteration {iteration} did not converge to the clean reference"
            );
            db.integrity_check().expect("post-convergence integrity");
            db.verify_fts_integrity()
                .expect("post-convergence fts integrity");
        }

        assert!(
            killed_any,
            "no iteration managed to SIGKILL an in-flight index pass"
        );
    }

    /// Child helper launched by [`sigkill_mid_index_keeps_integrity_and_next_run_converges`].
    /// Ignored in normal runs and selected with `--exact --ignored`.
    #[test]
    #[ignore = "spawned by the SIGKILL crash-safety test"]
    fn crash_safety_child_indexer() {
        let data_dir = env::var_os("REPOSEARCH_CRASH_DATA_DIR")
            .map(PathBuf::from)
            .expect("REPOSEARCH_CRASH_DATA_DIR is set by the parent");
        let root = env::var_os("REPOSEARCH_CRASH_REPO_ROOT")
            .map(PathBuf::from)
            .expect("REPOSEARCH_CRASH_REPO_ROOT is set by the parent");
        let root = fs::canonicalize(&root).expect("child canonicalizes repo root");

        let mut db = Db::open_rw(&data_dir).expect("child opens database");
        let repo = repo::list_repos(db.conn())
            .expect("child lists repos")
            .into_iter()
            .find(|repo| repo.root_path == root)
            .expect("child finds registered repo");
        fs::write(data_dir.join("child-ready"), b"ready").expect("write ready marker");
        let _ = index_repo(
            db.conn_mut(),
            &Config::default(),
            &repo,
            &IndexOptions::default(),
        );
    }
}
