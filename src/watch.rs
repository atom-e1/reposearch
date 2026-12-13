#![forbid(unsafe_code)]

//! Watch mode (S-08, D-07 watch override, D-17).
//!
//! `reposearch watch` is a long-lived writer:
//!
//! * It acquires the advisory writer lock **once** at startup and keeps the
//!   returned [`WriterLock`] alive for the entire process lifetime. Bursts do
//!   not release/reacquire it, so a concurrent `index`/`add`/`remove`/`watch`
//!   fails deterministically (D-17).
//! * A `notify` watcher feeds raw events into a jittered debounce window
//!   (~50 ms quiet, ~150 ms maximum flush). Every notified file bypasses the
//!   D-07 metadata fast path: it is always re-opened through the S-04 jail,
//!   stable-read, hashed, and republished or pruned.
//! * Deletions and the old half of renames delete the exact `rel_path` or any
//!   indexed descendant using exact, case-sensitive binary range comparison
//!   (`rel_path >= prefix || '/'` and `rel_path < prefix || '0'`). Renames are
//!   deliberately delete-old + add-new; v1 does not track cross-rename history.
//! * Exclusion transitions are re-evaluated with the full S-03 policy on every
//!   create/modify event. A file that becomes a secret path, mandatory-dir
//!   member, binary/non-UTF-8/oversized file, `.gitignore`-ignored path, or a
//!   D-25 content-secret match has its existing rows pruned instead of being
//!   republished.
//! * Watcher overflow and `.gitignore` changes trigger a full incremental
//!   reconcile of the affected repository while the same lock stays held.
//! * `SIGINT`/`SIGTERM` stop the event loop, drain the currently queued batch,
//!   checkpoint the WAL, and then release the lock by dropping the guard.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ffi::OsStr,
    fs, io,
    os::fd::{AsFd, OwnedFd},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, RecvTimeoutError},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use thiserror::Error;

use crate::{
    config::{Config, ConfigError},
    db::{lock::WriterLock, Db, DbError},
    indexer::{
        self,
        chunker::line_count,
        extension_for,
        writer::{FilePayload, Writer},
        IndexError, IndexOptions, IndexReport, StableReadResult,
    },
    policy::{self, Policy, PolicyError, SkipReason},
    repo::{self, RepoError, RepoRecord},
    secure_fs::{self, JailError},
};

/// Quiet period after the last event before a batch is applied.
pub const DEBOUNCE_QUIET: Duration = Duration::from_millis(50);

/// Maximum time an event may wait for the debounce window to go quiet.
pub const DEBOUNCE_MAX: Duration = Duration::from_millis(150);

/// How often the event loop wakes to observe `SIGINT`/`SIGTERM` while idle.
const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Debounce configuration for the watch event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchOptions {
    /// Apply a batch after this much event-free time.
    pub debounce_quiet: Duration,
    /// Apply a batch after this much total time even under a constant event
    /// stream.
    pub debounce_max: Duration,
}

impl Default for WatchOptions {
    fn default() -> Self {
        Self {
            debounce_quiet: DEBOUNCE_QUIET,
            debounce_max: DEBOUNCE_MAX,
        }
    }
}

/// Failure modes for watch startup and lifecycle operations.
#[derive(Debug, Error)]
pub enum WatchError {
    #[error("configuration error: {0}")]
    Config(#[from] ConfigError),

    #[error("writer lock error: {0}")]
    WriterLock(#[from] crate::db::lock::LockError),

    #[error("database error: {0}")]
    Db(#[from] DbError),

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("repository registry error: {0}")]
    Repo(#[from] RepoError),

    #[error("indexing error: {0}")]
    Index(#[from] IndexError),

    #[error("invalid ignore/secret policy: {0}")]
    Policy(#[from] PolicyError),

    #[error("filesystem jail error for repository {repo}: {source}")]
    Jail {
        repo: String,
        #[source]
        source: JailError,
    },

    #[error("could not create filesystem watcher: {0}")]
    Notify(#[from] notify::Error),

    #[error("could not watch {path}: {source}")]
    WatchPath {
        path: PathBuf,
        #[source]
        source: notify::Error,
    },

    #[error("could not register SIGINT/SIGTERM handler: {0}")]
    Signal(#[from] io::Error),

    #[error("filesystem watcher event channel disconnected")]
    ChannelDisconnected,
}

/// Run watch mode until `SIGINT`/`SIGTERM`.
///
/// The writer lock is acquired here and held for the full lifetime of this
/// function, including every debounced burst, WAL checkpoint, and clean
/// shutdown (D-17).
pub fn run(data_dir: &Path) -> Result<(), WatchError> {
    let config = crate::config::load(data_dir)?;
    let _writer_lock = WriterLock::acquire(data_dir)?;

    let shutdown = Arc::new(AtomicBool::new(false));
    let _sigint = signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&shutdown))?;
    let _sigterm =
        signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&shutdown))?;

    run_with_shutdown(data_dir, &config, shutdown, WatchOptions::default())
}

/// Run one watch event loop with a caller-provided shutdown flag.
fn run_with_shutdown(
    data_dir: &Path,
    config: &Config,
    shutdown: Arc<AtomicBool>,
    options: WatchOptions,
) -> Result<(), WatchError> {
    let mut engine = WatchEngine::open(data_dir, config.clone())?;

    if engine.repos.is_empty() {
        eprintln!("reposearch: no repositories registered; run `reposearch add <dir>` first");
        return Ok(());
    }

    let (sender, receiver) = std::sync::mpsc::channel();
    let mut watcher: RecommendedWatcher =
        notify::recommended_watcher(move |result: notify::Result<Event>| {
            let _ = sender.send(result);
        })?;
    for repo in &engine.repos {
        watcher
            .watch(&repo.root_path, RecursiveMode::Recursive)
            .map_err(|source| WatchError::WatchPath {
                path: repo.root_path.clone(),
                source,
            })?;
    }

    eprintln!(
        "reposearch: watching {} repositories; press Ctrl-C to stop",
        engine.repos.len()
    );
    #[cfg(test)]
    test_ready_hook();

    let outcome = engine.event_loop(receiver, &shutdown, options);
    let checkpoint = engine.checkpoint();

    // Keep the watcher alive until the loop has fully returned, then let the
    // caller's writer lock drop after the checkpoint.
    drop(watcher);
    outcome?;
    checkpoint?;
    tracing::info!("watch shut down cleanly");
    Ok(())
}

/// Test-only readiness marker used by the in-module lifecycle test. The CLI
/// itself never sets the environment variable.
#[cfg(test)]
fn test_ready_hook() {
    if let Some(path) = std::env::var_os("REPOSEARCH_WATCH_READY_FILE") {
        let _ = fs::write(path, b"ready");
    }
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Raw watch state accumulated during one debounce window.
#[derive(Debug, Default)]
struct PendingBatch {
    paths: BTreeSet<PathBuf>,
    rescan_repos: BTreeSet<i64>,
    rescan_all: bool,
}

impl PendingBatch {
    fn is_empty(&self) -> bool {
        self.paths.is_empty() && self.rescan_repos.is_empty() && !self.rescan_all
    }

    fn clear(&mut self) {
        self.paths.clear();
        self.rescan_repos.clear();
        self.rescan_all = false;
    }
}

/// A long-lived watch engine: one writer connection, the registered repos, and
/// their pinned root descriptors.
struct WatchEngine {
    db: Db,
    config: Config,
    policy: Policy,
    repos: Vec<RepoRecord>,
    root_fds: HashMap<i64, OwnedFd>,
}

impl WatchEngine {
    fn open(data_dir: &Path, config: Config) -> Result<Self, WatchError> {
        let db = Db::open_rw(data_dir)?;
        let repos = repo::list_repos(db.conn())?;
        let policy = Policy::new(&config)?;

        let mut root_fds = HashMap::new();
        for repo in &repos {
            let (root_fd, _dev, _ino) = secure_fs::open_repo_root(
                &repo.root_path,
                Some((repo.root_dev as u64, repo.root_ino as u64)),
            )
            .map_err(|source| WatchError::Jail {
                repo: repo.name.clone(),
                source,
            })?;
            root_fds.insert(repo.id, root_fd);
        }

        Ok(Self {
            db,
            config,
            policy,
            repos,
            root_fds,
        })
    }

    fn checkpoint(&self) -> Result<(), WatchError> {
        self.db
            .conn()
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }

    /// Debounced event loop. It owns only raw event collection; all filesystem
    /// and database work is delegated to [`Self::apply_batch`].
    fn event_loop(
        &mut self,
        receiver: Receiver<notify::Result<Event>>,
        shutdown: &AtomicBool,
        options: WatchOptions,
    ) -> Result<(), WatchError> {
        let mut batch = PendingBatch::default();
        let mut first_event: Option<Instant> = None;
        let mut last_event: Option<Instant> = None;

        loop {
            if shutdown.load(Ordering::Relaxed) {
                // Drain every event that has already reached our channel before
                // acknowledging the signal, then apply it as one final batch.
                loop {
                    match receiver.try_recv() {
                        Ok(Ok(event)) => self.queue_event(event, &mut batch),
                        Ok(Err(error)) => {
                            tracing::warn!(%error, "watcher error while draining shutdown events");
                            batch.rescan_all = true;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                    }
                }
                if !batch.is_empty() {
                    self.apply_batch(&batch)?;
                    batch.clear();
                }
                return Ok(());
            }

            if !batch.is_empty() {
                let now = Instant::now();
                let quiet_deadline = last_event.map(|last| last + options.debounce_quiet);
                let max_deadline = first_event.map(|first| first + options.debounce_max);
                let deadline = match (quiet_deadline, max_deadline) {
                    (Some(quiet), Some(max)) => Some(quiet.min(max)),
                    (Some(quiet), None) => Some(quiet),
                    (None, Some(max)) => Some(max),
                    (None, None) => None,
                };
                if deadline.is_some_and(|deadline| now >= deadline) {
                    let result = self.apply_batch(&batch);
                    batch.clear();
                    first_event = None;
                    last_event = None;
                    result?;
                    continue;
                }
            }

            let timeout = next_timeout(&batch, first_event, last_event, options);
            match receiver.recv_timeout(timeout) {
                Ok(Ok(event)) => {
                    let now = Instant::now();
                    first_event.get_or_insert(now);
                    last_event = Some(now);
                    self.queue_event(event, &mut batch);
                }
                Ok(Err(error)) => {
                    tracing::warn!(%error, "filesystem watcher reported an error; scheduling a full rescan");
                    first_event.get_or_insert_with(Instant::now);
                    last_event = Some(Instant::now());
                    batch.rescan_all = true;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(WatchError::ChannelDisconnected);
                }
            }
        }
    }

    fn queue_event(&self, event: Event, batch: &mut PendingBatch) {
        if event.need_rescan() || matches!(event.kind, EventKind::Other) {
            batch.rescan_all = true;
            return;
        }
        if matches!(event.kind, EventKind::Access(_)) {
            return;
        }
        if event.paths.is_empty() {
            // An event without a path cannot be targeted; reconcile every repo.
            batch.rescan_all = true;
            return;
        }

        for path in event.paths {
            let Some(repo) = self.repo_for_path(&path) else {
                continue;
            };
            if path.file_name() == Some(OsStr::new(".gitignore")) {
                batch.rescan_repos.insert(repo.id);
            } else {
                batch.paths.insert(path);
            }
        }
    }

    fn repo_for_path(&self, path: &Path) -> Option<&RepoRecord> {
        self.repos
            .iter()
            .find(|repo| path == repo.root_path || path.starts_with(&repo.root_path))
    }

    fn repo_for_id(&self, repo_id: i64) -> Option<&RepoRecord> {
        self.repos.iter().find(|repo| repo.id == repo_id)
    }

    /// Apply one debounced batch. Repository rescans run first; individual
    /// paths belonging to those repositories are then redundant.
    fn apply_batch(&mut self, batch: &PendingBatch) -> Result<(), WatchError> {
        if batch.rescan_all {
            for repo_id in self.repos.iter().map(|repo| repo.id).collect::<Vec<_>>() {
                self.reconcile_repo(repo_id, false)?;
            }
            return Ok(());
        }

        let mut rescanned = HashSet::new();
        for repo_id in &batch.rescan_repos {
            self.reconcile_repo(*repo_id, false)?;
            rescanned.insert(*repo_id);
        }

        let mut grouped: BTreeMap<i64, Vec<String>> = BTreeMap::new();
        for path in &batch.paths {
            let Some((repo_id, rel_path)) = self.relative_path(path) else {
                continue;
            };
            if rescanned.contains(&repo_id) {
                continue;
            }
            if rel_path.is_empty() {
                // The registered root itself changed: reconcile the whole repo.
                self.reconcile_repo(repo_id, true)?;
                rescanned.insert(repo_id);
                continue;
            }
            grouped.entry(repo_id).or_default().push(rel_path);
        }

        for (repo_id, rel_paths) in grouped {
            if rescanned.contains(&repo_id) {
                continue;
            }
            let Some(repo) = self.repo_for_id(repo_id).cloned() else {
                continue;
            };
            let paths = collapse_paths(&repo.root_path, rel_paths);
            self.apply_paths(&repo, &paths)?;
        }

        Ok(())
    }

    fn relative_path(&self, absolute: &Path) -> Option<(i64, String)> {
        let repo = self.repo_for_path(absolute)?;
        let relative = absolute.strip_prefix(&repo.root_path).ok()?;
        if relative.as_os_str().is_empty() {
            return Some((repo.id, String::new()));
        }
        Some((repo.id, relative.to_str()?.to_owned()))
    }

    /// Apply final-state semantics for a repository's notified paths.
    ///
    /// The filesystem is inspected at flush time, not at event-delivery time:
    /// a path that exists is treated as a create/modify, a missing path is
    /// treated as a delete, and a directory causes a full repo reconcile so
    /// newly moved-in trees are walked with the same policy as `index`.
    fn apply_paths(&mut self, repo: &RepoRecord, rel_paths: &[String]) -> Result<(), WatchError> {
        let mut stale = false;

        for rel_path in rel_paths {
            let absolute = repo.root_path.join(rel_path);
            match fs::symlink_metadata(&absolute) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    self.delete_path(repo.id, rel_path)?;
                }
                Ok(metadata) if metadata.is_dir() => {
                    if let Some(reason) = self.exclusion_reason(repo, rel_path, true) {
                        tracing::debug!(
                            repo = %repo.name,
                            path = %rel_path,
                            reason,
                            "watched directory is excluded; pruning any prior rows"
                        );
                        self.delete_path(repo.id, rel_path)?;
                    } else {
                        // A directory create/rename can bring in an arbitrary
                        // subtree. A full default-rehashed reconcile applies
                        // nested .gitignore rules and the traversal-error
                        // pruning rules correctly.
                        self.reconcile_repo(repo.id, true)?;
                        return Ok(());
                    }
                }
                Ok(metadata) if metadata.is_file() => {
                    if let Some(reason) = self.exclusion_reason(repo, rel_path, false) {
                        tracing::debug!(
                            repo = %repo.name,
                            path = %rel_path,
                            reason,
                            "watched path is now excluded; pruning prior rows"
                        );
                        self.delete_path(repo.id, rel_path)?;
                    } else if self.publish_file(repo, rel_path)? {
                        stale = true;
                    }
                }
                Ok(_) => {
                    self.delete_path(repo.id, rel_path)?;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    self.delete_path(repo.id, rel_path)?;
                }
                Err(error) => {
                    stale = true;
                    tracing::warn!(
                        repo = %repo.name,
                        path = %rel_path,
                        %error,
                        "could not stat watched path; retaining the previous version"
                    );
                }
            }
        }

        refresh_repo_stats(self.db.conn(), repo.id, if stale { "stale" } else { "ok" })?;
        Ok(())
    }

    fn exclusion_reason(
        &self,
        repo: &RepoRecord,
        rel_path: &str,
        is_dir: bool,
    ) -> Option<&'static str> {
        if let Some(reason) = self.policy.check_rel_path(Path::new(rel_path)) {
            return Some(reason.as_str());
        }
        if self.policy.is_extra_ignored(Path::new(rel_path)) {
            return Some("extra_ignore");
        }
        if is_gitignored(&repo.root_path, rel_path, is_dir) {
            return Some("gitignore");
        }
        None
    }

    /// Read, validate, chunk, and republish one notified file. Returns whether
    /// the file was retained in a stale state (unstable read or I/O error).
    fn publish_file(&mut self, repo: &RepoRecord, rel_path: &str) -> Result<bool, WatchError> {
        let Some(root_fd) = self.root_fds.get(&repo.id) else {
            return Err(WatchError::Jail {
                repo: repo.name.clone(),
                source: JailError::UnsafeRootPath {
                    path: repo.root_path.clone(),
                    reason: "root descriptor is not open",
                },
            });
        };

        // D-07 watch override: do not consult stored metadata first. Every
        // notification performs a fresh stable read and hash.
        let read =
            indexer::read_stable_file(root_fd.as_fd(), rel_path, self.config.max_file_size_bytes);

        let stable = match read {
            Ok(StableReadResult::Stable(stable)) => stable,
            Ok(StableReadResult::TooLarge) => {
                self.delete_path(repo.id, rel_path)?;
                return Ok(false);
            }
            Ok(StableReadResult::Unstable) => {
                tracing::warn!(
                    repo = %repo.name,
                    path = %rel_path,
                    "watched file metadata kept changing; retaining the previous version"
                );
                return Ok(true);
            }
            Err(error) => match &error {
                JailError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound => {
                    self.delete_path(repo.id, rel_path)?;
                    return Ok(false);
                }
                JailError::Io { source, .. }
                    if source.kind() == io::ErrorKind::PermissionDenied =>
                {
                    tracing::warn!(
                        repo = %repo.name,
                        path = %rel_path,
                        "permission denied while reading watched file; retaining the previous version"
                    );
                    return Ok(true);
                }
                JailError::SymlinkRejected { .. }
                | JailError::NotRegularFile { .. }
                | JailError::UnsafePath { .. } => {
                    self.delete_path(repo.id, rel_path)?;
                    return Ok(false);
                }
                _ => {
                    tracing::warn!(
                        repo = %repo.name,
                        path = %rel_path,
                        error = %error,
                        "could not read watched file; retaining the previous version"
                    );
                    return Ok(true);
                }
            },
        };

        let text = match policy::validate_text(&stable.bytes) {
            Ok(text) => text,
            Err(reason) => {
                tracing::debug!(
                    repo = %repo.name,
                    path = %rel_path,
                    reason = reason.as_str(),
                    "watched file is no longer indexable; pruning prior rows"
                );
                self.delete_path(repo.id, rel_path)?;
                return Ok(false);
            }
        };

        // D-25: whole-file scan before any chunk is produced, exactly as the
        // normal indexer does. A newly embedded credential prunes the file.
        if policy::content_secret_scan(text) {
            tracing::debug!(
                repo = %repo.name,
                path = %rel_path,
                reason = SkipReason::ContentSecret.as_str(),
                "watched file now contains a credential pattern; pruning prior rows"
            );
            self.delete_path(repo.id, rel_path)?;
            return Ok(false);
        }

        let existing_file_id: Option<i64> = self
            .db
            .conn()
            .query_row(
                "SELECT id FROM files WHERE repo_id = ?1 AND rel_path = ?2",
                params![repo.id, rel_path],
                |row| row.get(0),
            )
            .optional()?;

        let chunks = indexer::chunker::chunk_text(text, &self.config);
        let payload = FilePayload {
            rel_path: rel_path.to_owned(),
            ext: extension_for(rel_path),
            mtime_ns: stable.mtime_ns,
            ctime_ns: stable.ctime_ns,
            size_bytes: stable.size_bytes,
            sha256: stable.sha256,
            line_count: line_count(text) as i64,
            chunks,
            existing_file_id,
        };

        let mut writer = Writer::new(self.db.conn_mut(), repo.id);
        writer.publish(payload)?;
        writer.flush()?;
        Ok(false)
    }

    /// Delete the exact path or any indexed descendant of a deleted/renamed
    /// directory.
    ///
    /// The range comparison is deliberately binary and case-sensitive:
    /// `rel_path >= prefix || '/'` and `rel_path < prefix || '0'` selects
    /// exactly the descendants of `prefix`, using `idx_files_repo_path` and
    /// never a `LIKE` wildcard (prefix precision).
    fn delete_path(&mut self, repo_id: i64, rel_path: &str) -> Result<u64, WatchError> {
        delete_path(self.db.conn_mut(), repo_id, rel_path)
    }

    fn reconcile_repo(
        &mut self,
        repo_id: i64,
        verify_hashes: bool,
    ) -> Result<IndexReport, WatchError> {
        let Some(repo) = self.repo_for_id(repo_id).cloned() else {
            return Ok(IndexReport {
                repo_name: format!("repo-{repo_id}"),
                status: indexer::IndexRunStatus::Stale,
                files_scanned: 0,
                files_changed: 0,
                files_pruned: 0,
                files_skipped: 0,
                files_retained: 0,
                files_unchanged: 0,
                files_unstable: 0,
                files_content_secret: 0,
                traversal_errors: 1,
                batches_committed: 0,
            });
        };
        let options = IndexOptions { verify_hashes };
        indexer::index_repo(self.db.conn_mut(), &self.config, &repo, &options)
            .map_err(WatchError::from)
    }
}

fn next_timeout(
    batch: &PendingBatch,
    first_event: Option<Instant>,
    last_event: Option<Instant>,
    options: WatchOptions,
) -> Duration {
    if batch.is_empty() {
        return SHUTDOWN_POLL_INTERVAL;
    }
    let (Some(first_event), Some(last_event)) = (first_event, last_event) else {
        return SHUTDOWN_POLL_INTERVAL;
    };
    let now = Instant::now();
    let quiet_deadline = last_event + options.debounce_quiet;
    let max_deadline = first_event + options.debounce_max;
    quiet_deadline
        .min(max_deadline)
        .saturating_duration_since(now)
        .min(SHUTDOWN_POLL_INTERVAL)
}

/// Collapse event paths covered by an already-kept ancestor.
///
/// A missing ancestor means the descendant is covered by the ancestor's prefix
/// deletion. A directory ancestor means a recursive reconcile covers it.
fn collapse_paths(root: &Path, mut rel_paths: Vec<String>) -> Vec<String> {
    rel_paths.sort_by(|left, right| {
        left.matches('/')
            .count()
            .cmp(&right.matches('/').count())
            .then_with(|| left.cmp(right))
    });
    rel_paths.dedup();

    let mut kept: Vec<String> = Vec::new();
    for rel_path in rel_paths {
        let covered = kept.iter().any(|ancestor| {
            let Some(rest) = rel_path.strip_prefix(ancestor.as_str()) else {
                return false;
            };
            if !rest.starts_with('/') {
                return false;
            }
            match fs::symlink_metadata(root.join(ancestor)) {
                Ok(metadata) => metadata.is_dir(),
                Err(error) if error.kind() == io::ErrorKind::NotFound => true,
                Err(_) => false,
            }
        });
        if !covered {
            kept.push(rel_path);
        }
    }
    kept
}

fn delete_path(conn: &mut Connection, repo_id: i64, rel_path: &str) -> Result<u64, WatchError> {
    // Exact, case-sensitive binary range comparison: neither a LIKE wildcard
    // nor any collation folding is involved. `a/x` and `a/b/x` are deleted with
    // prefix `a`; `a0/x` and `ab/x` are not.
    let selection =
        "repo_id = ?1 AND (rel_path = ?2 OR (rel_path >= (?2 || '/') AND rel_path < (?2 || '0')))";

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute(
        &format!(
            "DELETE FROM chunks WHERE file_id IN \
             (SELECT id FROM files WHERE {selection})"
        ),
        params![repo_id, rel_path],
    )?;
    let deleted = tx.execute(
        &format!("DELETE FROM files WHERE {selection}"),
        params![repo_id, rel_path],
    )?;
    tx.commit()?;
    Ok(deleted as u64)
}

fn refresh_repo_stats(conn: &Connection, repo_id: i64, status: &str) -> Result<(), WatchError> {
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
        params![finished_at, status, file_count, chunk_count, repo_id],
    )?;
    Ok(())
}

/// One parsed `.gitignore` layer, rooted at the directory containing it.
struct GitignoreLayer {
    directory: PathBuf,
    matcher: ignore::gitignore::Gitignore,
}

/// Evaluate `.gitignore` rules for a specific repo-relative path.
///
/// The normal walker applies ignore files while descending. Watch mode receives
/// only the leaf path, so it reconstructs the same result by:
///
/// 1. compiling every `.gitignore` from the repo root down to the file's parent
///    directory;
/// 2. checking each ancestor directory from the root downward, so a file inside
///    an ignored directory cannot be re-included by a deeper negation;
/// 3. finally checking the file itself, deepest ignore layer first.
fn is_gitignored(root: &Path, rel_path: &str, is_dir: bool) -> bool {
    let relative = Path::new(rel_path);
    if relative
        .components()
        .any(|component| !matches!(component, Component::Normal(_)))
    {
        return true;
    }

    let mut directory = root.to_path_buf();
    let mut layers = Vec::new();
    load_gitignore_layer(&directory, &mut layers);

    let mut ancestors: Vec<PathBuf> = Vec::new();
    if let Some(parent) = relative.parent() {
        for component in parent.components() {
            let Component::Normal(name) = component else {
                continue;
            };
            directory.push(name);
            ancestors.push(directory.clone());
            load_gitignore_layer(&directory, &mut layers);
        }
    }

    for ancestor in &ancestors {
        if matches_gitignore(&layers, ancestor, true) == Some(true) {
            return true;
        }
    }

    matches_gitignore(&layers, &root.join(relative), is_dir) == Some(true)
}

fn load_gitignore_layer(directory: &Path, layers: &mut Vec<GitignoreLayer>) {
    let path = directory.join(".gitignore");
    if !path.is_file() {
        return;
    }
    let (matcher, error) = ignore::gitignore::Gitignore::new(&path);
    if let Some(error) = error {
        tracing::debug!(path = %path.display(), %error, "could not fully parse .gitignore");
    }
    layers.push(GitignoreLayer {
        directory: directory.to_path_buf(),
        matcher,
    });
}

/// Return `Some(true)` for ignored, `Some(false)` for explicitly whitelisted,
/// and `None` when no layer matches. Deeper layers are evaluated first, which
/// matches git's precedence rules.
fn matches_gitignore(layers: &[GitignoreLayer], candidate: &Path, is_dir: bool) -> Option<bool> {
    for layer in layers.iter().rev() {
        if !candidate.starts_with(&layer.directory) {
            continue;
        }
        match layer.matcher.matched_path_or_any_parents(candidate, is_dir) {
            ignore::Match::Ignore(_) => return Some(true),
            ignore::Match::Whitelist(_) => return Some(false),
            ignore::Match::None => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        fs,
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        thread,
        time::{Duration, Instant},
    };

    use rusqlite::{params, OptionalExtension};

    use super::*;
    use crate::{
        config::Config,
        db::{
            lock::{LockError, WriterLock},
            test_support::TestDir,
        },
        indexer::{index_repo, IndexOptions},
        repo::add_repo,
    };

    struct Fixture {
        _dir: TestDir,
        data_dir: PathBuf,
        root: PathBuf,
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
                data_dir,
                root: repo.root_path.clone(),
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

        fn index(&self) {
            let mut db = Db::open_rw(&self.data_dir).expect("open fixture database for indexing");
            let repo = repo::list_repos(db.conn())
                .expect("list fixture repos")
                .into_iter()
                .find(|repo| repo.id == self.repo.id)
                .expect("fixture repo present");
            index_repo(db.conn_mut(), &self.config, &repo, &IndexOptions::default())
                .expect("index fixture");
        }

        fn engine(&self) -> WatchEngine {
            WatchEngine::open(&self.data_dir, self.config.clone()).expect("open watch engine")
        }

        fn file_row(&self, engine: &WatchEngine, rel_path: &str) -> Option<(i64, Vec<u8>)> {
            engine
                .db
                .conn()
                .query_row(
                    "SELECT id, sha256 FROM files WHERE repo_id = ?1 AND rel_path = ?2",
                    params![self.repo.id, rel_path],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .expect("query file row")
        }

        fn fts_hits(&self, engine: &WatchEngine, term: &str) -> i64 {
            engine
                .db
                .conn()
                .query_row(
                    "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH ?1",
                    [term],
                    |row| row.get(0),
                )
                .unwrap_or_else(|error| panic!("fts query {term:?}: {error}"))
        }

        fn apply(&self, engine: &mut WatchEngine, paths: &[PathBuf]) {
            let mut batch = PendingBatch::default();
            for path in paths {
                engine.queue_event(
                    Event::new(EventKind::Modify(notify::event::ModifyKind::Any))
                        .add_path(path.clone()),
                    &mut batch,
                );
            }
            engine.apply_batch(&batch).expect("apply watch batch");
        }

        fn assert_integrity(&self, engine: &WatchEngine) {
            engine.db.integrity_check().expect("database integrity");
            engine.db.verify_fts_integrity().expect("fts integrity");
        }
    }

    fn wait_for_ready(path: &Path, child: &mut Child) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while !path.exists() {
            if let Some(status) = child.try_wait().expect("poll watch child") {
                panic!("watch child exited before becoming ready: {status}");
            }
            assert!(
                Instant::now() < deadline,
                "watch child did not become ready in time"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn wait_for_hits(fixture: &Fixture, term: &str, expected: i64) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(db) = Db::open_ro(&fixture.data_dir) {
                let hits: i64 = db
                    .conn()
                    .query_row(
                        "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH ?1",
                        [term],
                        |row| row.get(0),
                    )
                    .unwrap_or(0);
                if hits == expected {
                    return;
                }
            }
            assert!(
                Instant::now() < deadline,
                "watch did not publish expected {expected} hit(s) for {term:?}"
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    struct ChildGuard(Option<Child>);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(child) = self.0.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[test]
    fn edit_is_republished_even_when_metadata_fast_path_would_skip() {
        let fixture = Fixture::new(Config::default());
        fixture.write("src/edit.rs", "alpha = 1\n");
        fixture.index();

        let mut engine = fixture.engine();
        let before = fixture
            .file_row(&engine, "src/edit.rs")
            .expect("initial file row");

        // Same-size edit, then make the *stored* metadata identical to the live
        // metadata. A default index pass would now skip the file; watch must
        // still re-read and republish it.
        fixture.write("src/edit.rs", "beta  = 2\n");
        let metadata = fs::metadata(fixture.root.join("src/edit.rs")).expect("edited metadata");
        use std::os::unix::fs::MetadataExt;
        let fingerprint = (
            metadata.mtime() * 1_000_000_000 + metadata.mtime_nsec(),
            metadata.ctime() * 1_000_000_000 + metadata.ctime_nsec(),
            metadata.len() as i64,
        );
        engine
            .db
            .conn()
            .execute(
                "UPDATE files SET mtime_ns = ?1, ctime_ns = ?2, size_bytes = ?3 \
                 WHERE repo_id = ?4 AND rel_path = 'src/edit.rs'",
                params![fingerprint.0, fingerprint.1, fingerprint.2, fixture.repo.id],
            )
            .expect("simulate metadata fast-path equality");

        fixture.apply(&mut engine, &[fixture.root.join("src/edit.rs")]);

        let after = fixture
            .file_row(&engine, "src/edit.rs")
            .expect("republished file row");
        assert_ne!(after.1, before.1, "content hash must change");
        assert_eq!(fixture.fts_hits(&engine, "alpha"), 0);
        assert_eq!(fixture.fts_hits(&engine, "beta"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn delete_removes_exact_path_and_descendants_without_prefix_false_positives() {
        let fixture = Fixture::new(Config::default());
        fixture.write("dir/a.rs", "needle_dir_a\n");
        fixture.write("dir/nested/b.rs", "needle_dir_b\n");
        fixture.write("dirx/c.rs", "needle_dirx\n");
        fixture.write("dir0/d.rs", "needle_dir0\n");
        fixture.write("dir.rs", "needle_dir_file\n");
        fixture.index();

        let mut engine = fixture.engine();
        fs::remove_dir_all(fixture.root.join("dir")).expect("delete dir");
        fixture.apply(&mut engine, &[fixture.root.join("dir")]);

        assert!(fixture.file_row(&engine, "dir/a.rs").is_none());
        assert!(fixture.file_row(&engine, "dir/nested/b.rs").is_none());
        assert!(fixture.file_row(&engine, "dirx/c.rs").is_some());
        assert!(fixture.file_row(&engine, "dir0/d.rs").is_some());
        assert!(fixture.file_row(&engine, "dir.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "needle_dir_a"), 0);
        assert_eq!(fixture.fts_hits(&engine, "needle_dir_b"), 0);
        assert_eq!(fixture.fts_hits(&engine, "needle_dirx"), 1);
        assert_eq!(fixture.fts_hits(&engine, "needle_dir0"), 1);
        assert_eq!(fixture.fts_hits(&engine, "needle_dir_file"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn delete_exact_file_removes_rows_and_fts() {
        let fixture = Fixture::new(Config::default());
        fixture.write("gone.rs", "gone_unique\n");
        fixture.write("keep.rs", "keep_unique\n");
        fixture.index();

        let mut engine = fixture.engine();
        fs::remove_file(fixture.root.join("gone.rs")).expect("delete file");
        fixture.apply(&mut engine, &[fixture.root.join("gone.rs")]);

        assert!(fixture.file_row(&engine, "gone.rs").is_none());
        assert!(fixture.file_row(&engine, "keep.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "gone_unique"), 0);
        assert_eq!(fixture.fts_hits(&engine, "keep_unique"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn rename_is_delete_old_plus_publish_new() {
        let fixture = Fixture::new(Config::default());
        fixture.write("old.rs", "rename_unique\n");
        fixture.index();

        let mut engine = fixture.engine();
        fs::rename(fixture.root.join("old.rs"), fixture.root.join("new.rs")).expect("rename file");
        fixture.apply(
            &mut engine,
            &[fixture.root.join("old.rs"), fixture.root.join("new.rs")],
        );

        assert!(fixture.file_row(&engine, "old.rs").is_none());
        assert!(fixture.file_row(&engine, "new.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "rename_unique"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn rename_into_excluded_secret_path_prunes_old_rows() {
        let fixture = Fixture::new(Config::default());
        fixture.write("visible.rs", "secret_transition_unique\n");
        fixture.index();

        let mut engine = fixture.engine();
        fs::rename(fixture.root.join("visible.rs"), fixture.root.join(".env"))
            .expect("rename to secret path");
        fixture.apply(
            &mut engine,
            &[fixture.root.join("visible.rs"), fixture.root.join(".env")],
        );

        assert!(fixture.file_row(&engine, "visible.rs").is_none());
        assert!(fixture.file_row(&engine, ".env").is_none());
        assert_eq!(fixture.fts_hits(&engine, "secret_transition_unique"), 0);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn content_binary_non_utf8_oversized_and_secret_transitions_prune_rows() {
        let config = Config {
            max_file_size_bytes: 128,
            ..Config::default()
        };
        let fixture = Fixture::new(config);
        fixture.write("src/binary.rs", "binary_before_unique\n");
        fixture.write("src/latin.rs", "latin_before_unique\n");
        fixture.write("src/large.rs", "large_before_unique\n");
        fixture.write("src/secret.rs", "secret_before_unique\n");
        fixture.index();

        let mut engine = fixture.engine();

        fixture.write("src/binary.rs", [0_u8, 1, 2, 3]);
        fixture.write("src/latin.rs", [b'c', b'a', b'f', 0xe9]);
        fixture.write("src/large.rs", "x".repeat(129));
        fixture.write(
            "src/secret.rs",
            "// AKIAABCDEFGHIJKLMNOP\nfn still_ordinary() {}\n",
        );
        fixture.apply(
            &mut engine,
            &[
                fixture.root.join("src/binary.rs"),
                fixture.root.join("src/latin.rs"),
                fixture.root.join("src/large.rs"),
                fixture.root.join("src/secret.rs"),
            ],
        );

        for path in [
            "src/binary.rs",
            "src/latin.rs",
            "src/large.rs",
            "src/secret.rs",
        ] {
            assert!(
                fixture.file_row(&engine, path).is_none(),
                "{path} must be pruned"
            );
        }
        assert_eq!(fixture.fts_hits(&engine, "binary_before_unique"), 0);
        assert_eq!(fixture.fts_hits(&engine, "latin_before_unique"), 0);
        assert_eq!(fixture.fts_hits(&engine, "large_before_unique"), 0);
        assert_eq!(fixture.fts_hits(&engine, "secret_before_unique"), 0);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn move_into_mandatory_directory_prunes_rows() {
        let fixture = Fixture::new(Config::default());
        fixture.write("src/keep.rs", "mandatory_transition_unique\n");
        fixture.index();

        fs::create_dir_all(fixture.root.join("target")).expect("create target");
        let mut engine = fixture.engine();
        fs::rename(
            fixture.root.join("src/keep.rs"),
            fixture.root.join("target/keep.rs"),
        )
        .expect("move into target");
        fixture.apply(
            &mut engine,
            &[
                fixture.root.join("src/keep.rs"),
                fixture.root.join("target/keep.rs"),
            ],
        );

        assert!(fixture.file_row(&engine, "src/keep.rs").is_none());
        assert!(fixture.file_row(&engine, "target/keep.rs").is_none());
        assert_eq!(fixture.fts_hits(&engine, "mandatory_transition_unique"), 0);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn gitignore_edit_reconciles_and_prunes_and_restores_files() {
        let fixture = Fixture::new(Config::default());
        fixture.write(".gitignore", "");
        fixture.write("src/visible.rs", "gitignore_visible_unique\n");
        fixture.write("src/ignored.log", "gitignore_ignored_unique\n");
        fixture.index();
        {
            let engine = fixture.engine();
            assert!(fixture.file_row(&engine, "src/ignored.log").is_some());
            assert!(fixture.file_row(&engine, "src/visible.rs").is_some());
        }

        let mut engine = fixture.engine();
        fixture.write(".gitignore", "src/visible.rs\n");
        fixture.apply(&mut engine, &[fixture.root.join(".gitignore")]);

        assert!(fixture.file_row(&engine, "src/ignored.log").is_some());
        assert!(fixture.file_row(&engine, "src/visible.rs").is_none());
        assert_eq!(fixture.fts_hits(&engine, "gitignore_visible_unique"), 0);
        assert_eq!(fixture.fts_hits(&engine, "gitignore_ignored_unique"), 1);

        fixture.write(".gitignore", "src/ignored.log\n");
        fixture.apply(&mut engine, &[fixture.root.join(".gitignore")]);
        assert!(fixture.file_row(&engine, "src/ignored.log").is_none());
        assert!(fixture.file_row(&engine, "src/visible.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "gitignore_ignored_unique"), 0);

        fixture.write(".gitignore", "");
        fixture.apply(&mut engine, &[fixture.root.join(".gitignore")]);
        assert!(fixture.file_row(&engine, "src/ignored.log").is_some());
        assert!(fixture.file_row(&engine, "src/visible.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "gitignore_ignored_unique"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn new_directory_event_walks_and_indexes_the_whole_subtree() {
        let fixture = Fixture::new(Config::default());
        fixture.write("existing.rs", "existing_unique\n");
        fixture.index();

        let mut engine = fixture.engine();
        fixture.write("newdir/a.rs", "newdir_a_unique\n");
        fixture.write("newdir/nested/b.rs", "newdir_b_unique\n");
        fixture.apply(&mut engine, &[fixture.root.join("newdir")]);

        assert!(fixture.file_row(&engine, "newdir/a.rs").is_some());
        assert!(fixture.file_row(&engine, "newdir/nested/b.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "newdir_a_unique"), 1);
        assert_eq!(fixture.fts_hits(&engine, "newdir_b_unique"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn overflow_rescan_reconciles_every_repo() {
        let fixture = Fixture::new(Config::default());
        fixture.write("before.rs", "before_unique\n");
        fixture.index();

        let mut engine = fixture.engine();
        fixture.write("after.rs", "after_unique\n");
        let batch = PendingBatch {
            rescan_all: true,
            ..PendingBatch::default()
        };
        engine.apply_batch(&batch).expect("overflow rescan");

        assert!(fixture.file_row(&engine, "after.rs").is_some());
        assert_eq!(fixture.fts_hits(&engine, "after_unique"), 1);
        fixture.assert_integrity(&engine);
    }

    #[test]
    fn watch_process_holds_lock_serves_edits_and_stops_on_sigterm() {
        let fixture = Fixture::new(Config::default());
        fixture.write("src/live.rs", "before_watch_unique\n");
        fixture.index();

        let ready = fixture.data_dir.join("watch-ready");
        let child = Command::new(std::env::current_exe().expect("current test binary"))
            .args([
                "watch::tests::watch_child_process",
                "--exact",
                "--ignored",
                "--test-threads=1",
            ])
            .env("REPOSEARCH_WATCH_TEST_DATA_DIR", &fixture.data_dir)
            .env("REPOSEARCH_WATCH_READY_FILE", &ready)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn watch child");
        let mut child = ChildGuard(Some(child));

        wait_for_ready(&ready, child.0.as_mut().expect("child present"));

        // D-17: the lock is held for the whole watch lifetime.
        let contention = WriterLock::acquire(&fixture.data_dir)
            .err()
            .unwrap_or_else(|| panic!("watch must hold the writer lock for its lifetime"));
        assert!(
            matches!(contention, LockError::Contended { .. }),
            "unexpected lock error: {contention:?}"
        );

        fixture.write("src/live.rs", "after_watch_unique\n");
        wait_for_hits(&fixture, "after_watch_unique", 1);

        let pid = child.0.as_ref().expect("child present").id();
        let kill_status = Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status()
            .expect("send SIGTERM to watch child");
        assert!(kill_status.success(), "kill -TERM failed");

        let deadline = Instant::now() + Duration::from_secs(15);
        let status = loop {
            if let Some(status) = child
                .0
                .as_mut()
                .expect("child present")
                .try_wait()
                .expect("poll watch child")
            {
                break status;
            }
            if Instant::now() >= deadline {
                panic!("watch child did not exit after SIGTERM");
            }
            thread::sleep(Duration::from_millis(25));
        };
        assert!(status.success(), "watch exited uncleanly: {status}");
        child.0 = None;

        // The lock was released, and the shutdown checkpoint left a healthy DB.
        let _lock = WriterLock::acquire(&fixture.data_dir).expect("lock released on shutdown");
        let db = Db::open_rw(&fixture.data_dir).expect("reopen after shutdown");
        db.integrity_check().expect("integrity after shutdown");
        db.verify_fts_integrity()
            .expect("fts integrity after shutdown");
    }

    /// Child-process helper for the lifecycle test. Ignored during normal runs.
    #[test]
    #[ignore = "spawned by the watch lifecycle test"]
    fn watch_child_process() {
        let data_dir = std::env::var_os("REPOSEARCH_WATCH_TEST_DATA_DIR")
            .map(PathBuf::from)
            .expect("REPOSEARCH_WATCH_TEST_DATA_DIR is set by the parent");
        crate::cli::watch::run(&data_dir).expect("watch child exits cleanly");
    }

    #[test]
    fn gitignore_helper_respects_nested_layers_and_negation() {
        let dir = TestDir::new();
        let root = dir.path();
        fs::create_dir_all(root.join("nested")).expect("create nested");
        fs::write(root.join(".gitignore"), "*.tmp\n!important.tmp\n")
            .expect("write root gitignore");
        fs::write(root.join("nested/.gitignore"), "local.out\n").expect("write nested gitignore");

        assert!(is_gitignored(root, "scratch.tmp", false));
        assert!(!is_gitignored(root, "important.tmp", false));
        assert!(is_gitignored(root, "nested/local.out", false));
        assert!(!is_gitignored(root, "nested/keep.rs", false));
    }

    #[test]
    fn prefix_delete_range_does_not_cross_component_boundaries() {
        let dir = TestDir::new();
        let mut db = Db::initialize(&dir.path().join("data")).expect("initialize test db");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("create repo");
        let repo = add_repo(db.conn_mut(), &root, None).expect("register repo");
        for path in ["a/x.rs", "a/y/z.rs", "ab/x.rs", "a0/x.rs", "a.rs"] {
            let file_id = {
                db.conn()
                    .execute(
                        "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
                         VALUES (?1, ?2, 'rs', 1, 2, 3, ?3, 1)",
                        params![repo.id, path, vec![0_u8; 32]],
                    )
                    .expect("insert file");
                db.conn().last_insert_rowid()
            };
            db.conn()
                .execute(
                    "INSERT INTO chunks(file_id, repo_id, ext, rel_path, chunk_seq, start_line, \
                     primary_end_line, end_line, start_byte, primary_byte_len, content) \
                     VALUES (?1, ?2, 'rs', ?3, 0, 1, 1, 1, 0, 3, 'abc')",
                    params![file_id, repo.id, path],
                )
                .expect("insert chunk");
        }

        delete_path(db.conn_mut(), repo.id, "a").expect("delete prefix");
        let remaining = {
            let mut stmt = db
                .conn()
                .prepare("SELECT rel_path FROM files ORDER BY rel_path")
                .expect("prepare remaining paths");
            stmt.query_map([], |row| row.get::<_, String>(0))
                .expect("query remaining paths")
                .collect::<rusqlite::Result<Vec<_>>>()
                .expect("read remaining paths")
        };
        assert_eq!(remaining, vec!["a.rs", "a0/x.rs", "ab/x.rs"]);
        db.verify_fts_integrity().expect("fts integrity");
    }
}
