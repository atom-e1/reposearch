//! Background admin worker for repository mutations (S-13, SPEC D-07).
//!
//! [`AdminWorker`] is a dedicated thread that serializes `+ Add Repo`,
//! `Remove Repo`, and `Reindex` (one repository or all repositories) actions.
//! Every action reuses the existing `reposearch` library surface:
//!
//! * [`reposearch::repo::add_repo`] / [`reposearch::repo::remove_repo`] /
//!   [`reposearch::repo::list_repos`],
//! * [`reposearch::indexer::index_repo`] for per-repository indexing, and
//! * [`reposearch::db::lock::WriterLock::try_acquire`] for cross-process writer
//!   serialization.
//!
//! # Non-blocking writer-lock acquisition
//!
//! Before any write the worker calls `WriterLock::try_acquire`, the explicit
//! non-blocking alias over the existing `fd_lock::RwLock::try_write` path. A
//! [`LockError::Contended`] result immediately emits
//! [`AdminEvent::WriteLockContended`] and the action ends: the worker never
//! blocks, sleeps, or retries on the lock. Read-only search/browsing in
//! [`crate::worker::db_worker::DbWorker`] is unaffected throughout because it
//! never takes `index.lock` and uses its own read-only SQLite connection.
//!
//! # Progress and refresh
//!
//! Reindex actions emit one [`AdminEvent::RepoProgress`] per repository with
//! `completed_repos`/`total_repos`, the active repository name, and the
//! resulting [`IndexReport`]. Failures emit [`AdminEvent::RepoFailed`] and the
//! loop continues with the remaining repositories, so one removed repository
//! root cannot abort an `All` reindex or invalidate the read-only catalog that
//! `DbWorker` already published.
//!
//! After a successful write (including registration succeeded but its initial
//! indexing failed), the worker invokes the optional [`RefreshTrigger`] and
//! emits [`AdminEvent::RefreshRequested`]. A trigger is typically a closure
//! that calls `DbWorkerHandle::repoll`; the unified freshness monitor then
//! observes the committed `PRAGMA data_version` change, reloads the catalog
//! snapshot, and bumps the freshness epoch without an app restart (D-08).
//!
//! # Concurrency with search
//!
//! The worker opens one short-lived read-write [`Db`] connection per action
//! while holding the writer lock. `DbWorker` keeps a separate read-only
//! connection in WAL mode, so concurrent reindexing and rapid searches do not
//! produce `SQLITE_BUSY` errors or block the caller-facing submission path.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crossbeam_channel::{unbounded, Receiver, Sender};
use reposearch::{
    config::{self, ConfigError},
    db::{
        lock::{LockError, WriterLock},
        Db, DbError,
    },
    indexer::{self, IndexOptions, IndexReport},
    repo::{self, Removal, RepoError, RepoRecord},
};
use thiserror::Error;

/// Callback invoked after a successful write so the read-only owner can
/// refresh its catalog and bump its freshness epoch (D-07/D-08).
///
/// The callback runs on the admin worker thread after the writer lock and the
/// read-write connection have been dropped. It must return promptly; the usual
/// implementation is a non-blocking `DbWorkerHandle::repoll()` call.
pub type RefreshTrigger = Arc<dyn Fn() + Send + Sync + 'static>;

/// One repository-scoped admin operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdminAction {
    /// Register a repository root and run its first index pass.
    AddRepo {
        /// Repository root directory to register.
        path: PathBuf,
        /// Optional explicit repository name.
        alias: Option<String>,
    },
    /// Remove a registered repository by name or canonical root path.
    RemoveRepo {
        /// Registered name or root path.
        target: String,
    },
    /// Reindex one repository or every registered repository.
    Reindex(ReindexScope),
}

impl AdminAction {
    /// Stable action classification used by events and UI state.
    pub fn kind(&self) -> AdminActionKind {
        match self {
            Self::AddRepo { .. } => AdminActionKind::AddRepo,
            Self::RemoveRepo { .. } => AdminActionKind::RemoveRepo,
            Self::Reindex(ReindexScope::Repo(_)) => AdminActionKind::ReindexRepo,
            Self::Reindex(ReindexScope::All) => AdminActionKind::ReindexAll,
        }
    }
}

/// Classification of an [`AdminAction`] carried by lifecycle events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdminActionKind {
    /// Register and initially index a repository.
    AddRepo,
    /// Remove a repository and all of its rows.
    RemoveRepo,
    /// Reindex exactly one repository.
    ReindexRepo,
    /// Reindex every registered repository.
    ReindexAll,
}

impl AdminActionKind {
    /// Stable machine-readable identifier for logs and tests.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AddRepo => "add_repo",
            Self::RemoveRepo => "remove_repo",
            Self::ReindexRepo => "reindex_repo",
            Self::ReindexAll => "reindex_all",
        }
    }
}

/// Scope of a reindex action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReindexScope {
    /// A registered repository name, or its canonical root path.
    Repo(String),
    /// Every registered repository, in name order.
    All,
}

/// One repository that could not be indexed during an admin action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFailure {
    /// Repository whose index pass failed.
    pub repo_name: String,
    /// Specific, actionable error text.
    pub message: String,
}

/// Observable admin-worker event.
///
/// Lifecycle order for a successful write is:
/// `ActionStarted` -> (`RepoProgress`)* -> `RefreshRequested` -> completion.
/// Lock contention is terminal immediately after `ActionStarted`; fatal
/// setup/registration failures are terminal with [`AdminEvent::Failed`].
#[derive(Debug)]
pub enum AdminEvent {
    /// The action was dequeued and is about to attempt the writer lock.
    ActionStarted {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Action classification.
        action: AdminActionKind,
    },
    /// Another writer holds `index.lock`; the action stopped without waiting.
    WriteLockContended {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Action classification.
        action: AdminActionKind,
        /// Lock file path reported by [`LockError::Contended`].
        path: PathBuf,
        /// Time spent in the non-blocking `try_acquire` call.
        elapsed: Duration,
    },
    /// One repository finished indexing successfully.
    RepoProgress {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Repositories processed so far (successes plus failures).
        completed_repos: usize,
        /// Repositories selected for this action.
        total_repos: usize,
        /// Repository just processed.
        active_repo: String,
        /// Resulting index report.
        report: IndexReport,
    },
    /// One repository could not be indexed; the action continues where
    /// applicable so the previous read-only snapshot remains usable.
    RepoFailed {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Repositories processed so far (successes plus failures).
        completed_repos: usize,
        /// Repositories selected for this action.
        total_repos: usize,
        /// Repository just processed.
        active_repo: String,
        /// Specific index failure.
        error: String,
    },
    /// Repository registration succeeded (its initial index may still have
    /// failed, which is reported separately with [`AdminEvent::RepoFailed`]).
    AddRepoCompleted {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Newly registered repository row.
        repo: RepoRecord,
    },
    /// Repository removal finished. `removal` is `None` when the target was not
    /// registered (a deliberate no-op, matching `reposearch remove`).
    RemoveRepoCompleted {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Removal summary, if anything was removed.
        removal: Option<Removal>,
    },
    /// A reindex action finished, possibly with per-repository failures.
    ReindexCompleted {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Requested scope.
        scope: ReindexScope,
        /// Successful reports, in processing order.
        reports: Vec<IndexReport>,
        /// Repositories that failed, in processing order.
        failures: Vec<RepoFailure>,
        /// Repositories processed (successes plus failures).
        completed_repos: usize,
        /// Repositories selected for this action.
        total_repos: usize,
    },
    /// A successful write was published; the read-only owner should reload its
    /// catalog and bump its freshness epoch.
    RefreshRequested {
        /// Correlates every event for one submission.
        request_id: u64,
    },
    /// Fatal setup/registration/removal failure; no further events follow for
    /// this request.
    Failed {
        /// Correlates every event for one submission.
        request_id: u64,
        /// Action classification.
        action: AdminActionKind,
        /// Specific failure.
        error: AdminError,
    },
}

impl AdminEvent {
    /// Request id carried by every event.
    pub fn request_id(&self) -> u64 {
        match self {
            Self::ActionStarted { request_id, .. }
            | Self::WriteLockContended { request_id, .. }
            | Self::RepoProgress { request_id, .. }
            | Self::RepoFailed { request_id, .. }
            | Self::AddRepoCompleted { request_id, .. }
            | Self::RemoveRepoCompleted { request_id, .. }
            | Self::ReindexCompleted { request_id, .. }
            | Self::RefreshRequested { request_id }
            | Self::Failed { request_id, .. } => *request_id,
        }
    }

    /// True when no further events will follow for this request.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::WriteLockContended { .. }
                | Self::AddRepoCompleted { .. }
                | Self::RemoveRepoCompleted { .. }
                | Self::ReindexCompleted { .. }
                | Self::Failed { .. }
        )
    }
}

/// Failure modes surfaced by [`AdminEvent::Failed`].
#[derive(Debug, Error)]
pub enum AdminError {
    /// The writer lock could not be opened or acquired for a reason other than
    /// contention.
    #[error("writer lock error: {0}")]
    Lock(#[from] LockError),

    /// The read-write database could not be opened.
    #[error("database error: {0}")]
    Db(#[from] DbError),

    /// Repository registration/removal failed.
    #[error("repository error: {0}")]
    Repo(#[from] RepoError),

    /// Configuration loading/validation failed before the action could start.
    #[error("configuration error: {0}")]
    Config(#[from] ConfigError),

    /// A requested repository is not registered.
    #[error("repository {target:?} is not registered")]
    UnknownRepo {
        /// Name or path supplied by the caller.
        target: String,
    },
}

/// Submission failure for [`AdminClient::submit`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum AdminSubmitError {
    /// The worker thread has shut down and its command channel is disconnected.
    #[error("admin worker has shut down")]
    Shutdown,
}

/// Thread-spawn failure for [`AdminWorker::spawn`].
#[derive(Debug, Error)]
pub enum AdminWorkerSpawnError {
    /// The operating system refused to create the worker thread.
    #[error("could not spawn admin worker thread: {0}")]
    Spawn(#[from] std::io::Error),
}

/// Tunable worker configuration.
#[derive(Clone, Default)]
pub struct AdminWorkerConfig {
    /// Options forwarded to every [`indexer::index_repo`] call.
    pub index_options: IndexOptions,
    /// Optional refresh trigger invoked after every successful write.
    pub refresh: Option<RefreshTrigger>,
}

impl fmt::Debug for AdminWorkerConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdminWorkerConfig")
            .field("index_options", &self.index_options)
            .field("refresh", &self.refresh.as_ref().map(|_| "<callback>"))
            .finish()
    }
}

/// Handle used by the UI/event loop to submit admin actions.
#[derive(Clone)]
pub struct AdminClient {
    commands: Sender<AdminCommand>,
    next_request_id: Arc<AtomicU64>,
}

impl AdminClient {
    /// Enqueues `action` and returns its correlation id.
    ///
    /// Submission never touches `index.lock`, SQLite, or the filesystem; it is
    /// a non-blocking send to the worker's queue.
    pub fn submit(&self, action: AdminAction) -> Result<u64, AdminSubmitError> {
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        self.commands
            .send(AdminCommand::Run { request_id, action })
            .map_err(|_| AdminSubmitError::Shutdown)?;
        Ok(request_id)
    }

    /// Registers `path` and runs its first index pass.
    pub fn add_repo(
        &self,
        path: impl Into<PathBuf>,
        alias: Option<String>,
    ) -> Result<u64, AdminSubmitError> {
        self.submit(AdminAction::AddRepo {
            path: path.into(),
            alias,
        })
    }

    /// Removes a registered repository by name or canonical root path.
    pub fn remove_repo(&self, target: impl Into<String>) -> Result<u64, AdminSubmitError> {
        self.submit(AdminAction::RemoveRepo {
            target: target.into(),
        })
    }

    /// Reindexes one repository or all repositories.
    pub fn reindex(&self, scope: ReindexScope) -> Result<u64, AdminSubmitError> {
        self.submit(AdminAction::Reindex(scope))
    }

    /// Reindexes one registered repository.
    pub fn reindex_repo(&self, repo: impl Into<String>) -> Result<u64, AdminSubmitError> {
        self.reindex(ReindexScope::Repo(repo.into()))
    }

    /// Reindexes every registered repository in name order.
    pub fn reindex_all(&self) -> Result<u64, AdminSubmitError> {
        self.reindex(ReindexScope::All)
    }
}

/// Handle to one running [`AdminWorker`].
pub struct AdminWorkerHandle {
    client: AdminClient,
    commands: Sender<AdminCommand>,
    events: Receiver<AdminEvent>,
    join: Option<JoinHandle<()>>,
}

impl AdminWorkerHandle {
    /// Submission handle.
    pub fn client(&self) -> &AdminClient {
        &self.client
    }

    /// Receives lifecycle/progress events in emission order.
    pub fn events(&self) -> &Receiver<AdminEvent> {
        &self.events
    }

    /// Convenience wrapper around [`AdminClient::submit`].
    pub fn submit(&self, action: AdminAction) -> Result<u64, AdminSubmitError> {
        self.client.submit(action)
    }

    /// Asks the worker to stop after the current action and waits for it.
    pub fn shutdown(mut self) {
        let _ = self.commands.send(AdminCommand::Shutdown);
        self.join_worker();
    }

    fn join_worker(&mut self) {
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for AdminWorkerHandle {
    fn drop(&mut self) {
        let _ = self.commands.send(AdminCommand::Shutdown);
        self.join_worker();
    }
}

/// Namespace for spawning the dedicated admin worker thread.
pub struct AdminWorker;

impl AdminWorker {
    /// Spawns an admin worker with default options and no refresh trigger.
    pub fn spawn(data_dir: impl Into<PathBuf>) -> Result<AdminWorkerHandle, AdminWorkerSpawnError> {
        Self::spawn_with_config(data_dir, AdminWorkerConfig::default())
    }

    /// Spawns an admin worker that calls `refresh` after every successful write.
    pub fn spawn_with_refresh(
        data_dir: impl Into<PathBuf>,
        refresh: RefreshTrigger,
    ) -> Result<AdminWorkerHandle, AdminWorkerSpawnError> {
        Self::spawn_with_config(
            data_dir,
            AdminWorkerConfig {
                refresh: Some(refresh),
                ..AdminWorkerConfig::default()
            },
        )
    }

    /// Spawns an admin worker with explicit configuration.
    pub fn spawn_with_config(
        data_dir: impl Into<PathBuf>,
        config: AdminWorkerConfig,
    ) -> Result<AdminWorkerHandle, AdminWorkerSpawnError> {
        let data_dir = data_dir.into();
        let (command_tx, command_rx) = unbounded();
        let (event_tx, event_rx) = unbounded();

        let client = AdminClient {
            commands: command_tx.clone(),
            next_request_id: Arc::new(AtomicU64::new(1)),
        };

        let join = thread::Builder::new()
            .name("reposearch-admin-worker".to_owned())
            .spawn(move || {
                let worker = AdminLoop {
                    data_dir,
                    config,
                    commands: command_rx,
                    events: event_tx,
                };
                worker.run();
            })?;

        Ok(AdminWorkerHandle {
            client,
            commands: command_tx,
            events: event_rx,
            join: Some(join),
        })
    }
}

enum AdminCommand {
    Run {
        request_id: u64,
        action: AdminAction,
    },
    Shutdown,
}

struct AdminLoop {
    data_dir: PathBuf,
    config: AdminWorkerConfig,
    commands: Receiver<AdminCommand>,
    events: Sender<AdminEvent>,
}

impl AdminLoop {
    fn run(mut self) {
        while let Ok(command) = self.commands.recv() {
            match command {
                AdminCommand::Run { request_id, action } => {
                    self.handle_action(request_id, action);
                }
                AdminCommand::Shutdown => break,
            }
        }
    }

    fn handle_action(&mut self, request_id: u64, action: AdminAction) {
        let action_kind = action.kind();
        self.emit(AdminEvent::ActionStarted {
            request_id,
            action: action_kind,
        });

        // D-07: try-lock before any write. `try_acquire` is the explicit
        // non-blocking alias over the existing fd_lock try_write path. A
        // contended lock ends the action immediately; there is deliberately no
        // sleep, retry, or blocking acquisition anywhere below.
        let acquire_started = Instant::now();
        let writer_lock = match WriterLock::try_acquire(&self.data_dir) {
            Ok(lock) => lock,
            Err(LockError::Contended { path }) => {
                self.emit(AdminEvent::WriteLockContended {
                    request_id,
                    action: action_kind,
                    path,
                    elapsed: acquire_started.elapsed(),
                });
                return;
            }
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: action_kind,
                    error: AdminError::Lock(error),
                });
                return;
            }
        };

        let mut db = match Db::open_rw(&self.data_dir) {
            Ok(db) => db,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: action_kind,
                    error: AdminError::Db(error),
                });
                return;
            }
        };

        let outcome = match action {
            AdminAction::AddRepo { path, alias } => {
                self.dispatch_add(request_id, &mut db, path, alias)
            }
            AdminAction::RemoveRepo { target } => {
                self.dispatch_remove(request_id, &mut db, &target)
            }
            AdminAction::Reindex(scope) => self.dispatch_reindex(request_id, &mut db, scope),
        };

        // Release the read-write connection and the cross-process lock before
        // waking the read-only owner or publishing the terminal event.
        drop(db);
        drop(writer_lock);

        let Some(outcome) = outcome else {
            return;
        };
        if outcome.wrote() {
            self.trigger_refresh(request_id);
        }
        self.emit_completion(request_id, outcome);
    }

    fn dispatch_add(
        &self,
        request_id: u64,
        db: &mut Db,
        path: PathBuf,
        alias: Option<String>,
    ) -> Option<ActionOutcome> {
        // Load the current configuration before registering so a malformed
        // config never leaves a half-added repository behind.
        let config = match config::load(&self.data_dir) {
            Ok(config) => config,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: AdminActionKind::AddRepo,
                    error: AdminError::Config(error),
                });
                return None;
            }
        };

        let repo = match repo::add_repo(db.conn_mut(), &path, alias.as_deref()) {
            Ok(repo) => repo,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: AdminActionKind::AddRepo,
                    error: AdminError::Repo(error),
                });
                return None;
            }
        };

        // Registering and indexing under the same writer lock gives the UI a
        // ready-to-search repository in one action. A failed first index is
        // reported against the registered repo, which remains recoverable via
        // a later reindex.
        let total_repos = 1;
        match indexer::index_repo(db.conn_mut(), &config, &repo, &self.config.index_options) {
            Ok(report) => self.emit(AdminEvent::RepoProgress {
                request_id,
                completed_repos: 1,
                total_repos,
                active_repo: repo.name.clone(),
                report,
            }),
            Err(error) => self.emit(AdminEvent::RepoFailed {
                request_id,
                completed_repos: 1,
                total_repos,
                active_repo: repo.name.clone(),
                error: error.to_string(),
            }),
        }

        Some(ActionOutcome::Added { repo })
    }

    fn dispatch_remove(&self, request_id: u64, db: &mut Db, target: &str) -> Option<ActionOutcome> {
        match repo::remove_repo(db.conn_mut(), target) {
            Ok(removal) => Some(ActionOutcome::Removed { removal }),
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: AdminActionKind::RemoveRepo,
                    error: AdminError::Repo(error),
                });
                None
            }
        }
    }

    fn dispatch_reindex(
        &self,
        request_id: u64,
        db: &mut Db,
        scope: ReindexScope,
    ) -> Option<ActionOutcome> {
        let config = match config::load(&self.data_dir) {
            Ok(config) => config,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: action_for_scope(&scope),
                    error: AdminError::Config(error),
                });
                return None;
            }
        };

        let repos = match repo::list_repos(db.conn()) {
            Ok(repos) => repos,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: action_for_scope(&scope),
                    error: AdminError::Repo(error),
                });
                return None;
            }
        };

        let selected = match select_repos(repos, &scope) {
            Ok(selected) => selected,
            Err(error) => {
                self.emit(AdminEvent::Failed {
                    request_id,
                    action: action_for_scope(&scope),
                    error,
                });
                return None;
            }
        };

        let total_repos = selected.len();
        let mut completed_repos = 0;
        let mut reports = Vec::with_capacity(total_repos);
        let mut failures = Vec::new();

        for repo in selected {
            // A single failing repository (for example a root removed after
            // registration) must not abort an `All` pass or touch the
            // read-only catalog: report it and continue with the next repo.
            match indexer::index_repo(db.conn_mut(), &config, &repo, &self.config.index_options) {
                Ok(report) => {
                    completed_repos += 1;
                    self.emit(AdminEvent::RepoProgress {
                        request_id,
                        completed_repos,
                        total_repos,
                        active_repo: repo.name.clone(),
                        report: report.clone(),
                    });
                    reports.push(report);
                }
                Err(error) => {
                    completed_repos += 1;
                    let message = error.to_string();
                    self.emit(AdminEvent::RepoFailed {
                        request_id,
                        completed_repos,
                        total_repos,
                        active_repo: repo.name.clone(),
                        error: message.clone(),
                    });
                    failures.push(RepoFailure {
                        repo_name: repo.name,
                        message,
                    });
                }
            }
        }

        Some(ActionOutcome::Reindexed {
            scope,
            reports,
            failures,
            completed_repos,
            total_repos,
        })
    }

    fn trigger_refresh(&self, request_id: u64) {
        if let Some(refresh) = self.config.refresh.as_ref() {
            refresh();
        }
        self.emit(AdminEvent::RefreshRequested { request_id });
    }

    fn emit_completion(&self, request_id: u64, outcome: ActionOutcome) {
        match outcome {
            ActionOutcome::Added { repo } => {
                self.emit(AdminEvent::AddRepoCompleted { request_id, repo });
            }
            ActionOutcome::Removed { removal } => {
                self.emit(AdminEvent::RemoveRepoCompleted {
                    request_id,
                    removal,
                });
            }
            ActionOutcome::Reindexed {
                scope,
                reports,
                failures,
                completed_repos,
                total_repos,
            } => {
                self.emit(AdminEvent::ReindexCompleted {
                    request_id,
                    scope,
                    reports,
                    failures,
                    completed_repos,
                    total_repos,
                });
            }
        }
    }

    fn emit(&self, event: AdminEvent) {
        // A dropped UI receiver must never take the admin worker down.
        let _ = self.events.send(event);
    }
}

enum ActionOutcome {
    Added {
        repo: RepoRecord,
    },
    Removed {
        removal: Option<Removal>,
    },
    Reindexed {
        scope: ReindexScope,
        reports: Vec<IndexReport>,
        failures: Vec<RepoFailure>,
        completed_repos: usize,
        total_repos: usize,
    },
}

impl ActionOutcome {
    /// Whether at least one write was committed and the read-only owner should
    /// be woken to reload its catalog/freshness epoch.
    fn wrote(&self) -> bool {
        match self {
            Self::Added { .. } => true,
            Self::Removed { removal } => removal.is_some(),
            Self::Reindexed { reports, .. } => !reports.is_empty(),
        }
    }
}

fn action_for_scope(scope: &ReindexScope) -> AdminActionKind {
    match scope {
        ReindexScope::Repo(_) => AdminActionKind::ReindexRepo,
        ReindexScope::All => AdminActionKind::ReindexAll,
    }
}

fn select_repos(
    repos: Vec<RepoRecord>,
    scope: &ReindexScope,
) -> Result<Vec<RepoRecord>, AdminError> {
    match scope {
        ReindexScope::All => Ok(repos),
        ReindexScope::Repo(target) => {
            let target_path = Path::new(target);
            repos
                .into_iter()
                .find(|repo| repo.name == *target || repo.root_path == target_path)
                .map(|repo| vec![repo])
                .ok_or_else(|| AdminError::UnknownRepo {
                    target: target.clone(),
                })
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::{
        fs,
        sync::{
            atomic::{AtomicUsize, Ordering as AtomicOrdering},
            Arc, Mutex,
        },
        time::{Duration, Instant},
    };

    use reposearch::search::SearchMode;

    use super::*;
    use crate::worker::{
        db_worker::SearchRequest,
        test_support::{submit_and_wait, wait_ready, Fixture},
    };

    const EVENT_TIMEOUT: Duration = Duration::from_secs(20);

    fn collect_until_terminal(handle: &AdminWorkerHandle) -> Vec<AdminEvent> {
        let mut events = Vec::new();
        let deadline = Instant::now() + EVENT_TIMEOUT;
        loop {
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out waiting for admin terminal event; collected {events:#?}"
            );
            match handle
                .events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) => {
                    let terminal = event.is_terminal();
                    events.push(event);
                    if terminal {
                        return events;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for admin terminal event; collected {events:#?}")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("admin event channel disconnected")
                }
            }
        }
    }

    fn refresh_hits(events: &[AdminEvent]) -> Vec<u64> {
        events
            .iter()
            .filter_map(|event| match event {
                AdminEvent::RefreshRequested { request_id } => Some(*request_id),
                _ => None,
            })
            .collect()
    }

    fn literal_request(
        query_gen: u64,
        freshness_epoch: u64,
        query: &str,
        limit: usize,
    ) -> SearchRequest {
        SearchRequest::new(
            query_gen,
            freshness_epoch,
            reposearch::search::SearchRequest::new(query, SearchMode::Literal).with_limit(limit),
        )
    }

    fn write_file(root: &Path, rel_path: &str, contents: &str) {
        let path = root.join(rel_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture parent");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    #[test]
    fn add_repo_registers_indexes_and_requests_refresh() {
        let fixture = Fixture::new();
        let root = fixture.path().join("added-repo");
        write_file(&root, "src/lib.rs", "pub fn added_needle() -> u8 { 1 }\n");

        let (refresh_tx, refresh_rx) = crossbeam_channel::bounded(4);
        let refresh_tx = Arc::new(refresh_tx);
        let handle = AdminWorker::spawn_with_config(
            fixture.data_dir(),
            AdminWorkerConfig {
                refresh: Some(Arc::new(move || {
                    let _ = refresh_tx.try_send(());
                })),
                ..AdminWorkerConfig::default()
            },
        )
        .expect("spawn admin worker");

        let request_id = handle
            .client()
            .add_repo(&root, Some("added".to_owned()))
            .expect("submit add repo");
        let events = collect_until_terminal(&handle);

        let repo = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::AddRepoCompleted { repo, .. } => Some(repo.clone()),
                _ => None,
            })
            .expect("add completion event");
        assert_eq!(repo.name, "added");
        assert_eq!(
            repo.root_path,
            fs::canonicalize(&root).expect("canonical root")
        );

        let report = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::RepoProgress {
                    request_id: id,
                    completed_repos,
                    total_repos,
                    active_repo,
                    report,
                } if *id == request_id => {
                    assert_eq!(*completed_repos, 1);
                    assert_eq!(*total_repos, 1);
                    assert_eq!(active_repo, "added");
                    Some(report.clone())
                }
                _ => None,
            })
            .expect("initial index progress");
        assert_eq!(report.repo_name, "added");
        assert_eq!(report.files_changed, 1);

        assert_eq!(refresh_hits(&events), vec![request_id]);
        refresh_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("refresh callback fired");

        let repos = repo::list_repos(fixture.db().conn()).expect("list repos");
        assert_eq!(repos.len(), 1);
        let files: i64 = fixture
            .db()
            .conn()
            .query_row(
                "SELECT count(*) FROM files WHERE repo_id = ?1",
                [repo.id],
                |row| row.get(0),
            )
            .expect("count indexed files");
        assert_eq!(files, 1);
    }

    #[test]
    fn remove_repo_requests_refresh_and_clears_registry() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/main.rs", "pub fn alpha() {}\n")]);

        let refresh_count = Arc::new(AtomicUsize::new(0));
        let refresh_counter = Arc::clone(&refresh_count);
        let handle = AdminWorker::spawn_with_config(
            fixture.data_dir(),
            AdminWorkerConfig {
                refresh: Some(Arc::new(move || {
                    refresh_counter.fetch_add(1, AtomicOrdering::SeqCst);
                })),
                ..AdminWorkerConfig::default()
            },
        )
        .expect("spawn admin worker");

        let request_id = handle
            .client()
            .remove_repo("alpha")
            .expect("submit remove repo");
        let events = collect_until_terminal(&handle);

        let removal = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::RemoveRepoCompleted { removal, .. } => Some(removal.clone()),
                _ => None,
            })
            .expect("remove completion event")
            .expect("removal summary");
        assert_eq!(removal.repo.name, "alpha");
        assert_eq!(removal.files_deleted, 1);
        assert_eq!(refresh_hits(&events), vec![request_id]);
        assert_eq!(refresh_count.load(AtomicOrdering::SeqCst), 1);

        assert!(repo::list_repos(fixture.db().conn())
            .expect("list repos")
            .is_empty());

        // Removing an absent repository is a no-op and must not request a
        // refresh.
        let missing_id = handle
            .client()
            .remove_repo("alpha")
            .expect("submit second remove");
        let missing_events = collect_until_terminal(&handle);
        assert!(matches!(
            missing_events.last(),
            Some(AdminEvent::RemoveRepoCompleted { removal: None, .. })
        ));
        assert!(refresh_hits(&missing_events).is_empty());
        assert_ne!(missing_id, request_id);
    }

    #[test]
    fn reindex_all_emits_per_repo_progress_reports_and_refresh() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha_v1() {}\n")]);
        fixture.add_repo("beta", &[("src/b.rs", "pub fn beta_v1() {}\n")]);

        // Force real work so the run is not a pure metadata fast path.
        write_file(
            &fixture.path().join("alpha"),
            "src/a.rs",
            "pub fn alpha_v2() -> u8 { 2 }\n",
        );
        write_file(
            &fixture.path().join("beta"),
            "src/b.rs",
            "pub fn beta_v2() -> u8 { 3 }\n",
        );

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let request_id = handle.client().reindex_all().expect("submit reindex all");
        let events = collect_until_terminal(&handle);

        let progress: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                AdminEvent::RepoProgress {
                    request_id: id,
                    completed_repos,
                    total_repos,
                    active_repo,
                    report,
                } if *id == request_id => Some((
                    *completed_repos,
                    *total_repos,
                    active_repo.clone(),
                    report.clone(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(progress.len(), 2);
        assert_eq!(
            progress
                .iter()
                .map(|(completed, total, repo, _)| (*completed, *total, repo.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, 2, "alpha"), (2, 2, "beta")]
        );
        assert!(progress.iter().all(|(_, _, _, report)| {
            report.status == indexer::IndexRunStatus::Ok && report.files_changed == 1
        }));

        let (reports, failures, completed, total) = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::ReindexCompleted {
                    reports,
                    failures,
                    completed_repos,
                    total_repos,
                    ..
                } => Some((
                    reports.clone(),
                    failures.clone(),
                    *completed_repos,
                    *total_repos,
                )),
                _ => None,
            })
            .expect("reindex completion event");
        assert_eq!(completed, 2);
        assert_eq!(total, 2);
        assert_eq!(reports.len(), 2);
        assert!(failures.is_empty());
        assert_eq!(refresh_hits(&events), vec![request_id]);
    }

    #[test]
    fn reindex_single_repo_only_processes_that_repo() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha() {}\n")]);
        fixture.add_repo("beta", &[("src/b.rs", "pub fn beta() {}\n")]);

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let request_id = handle
            .client()
            .reindex_repo("beta")
            .expect("submit single reindex");
        let events = collect_until_terminal(&handle);

        let active: Vec<String> = events
            .iter()
            .filter_map(|event| match event {
                AdminEvent::RepoProgress {
                    request_id: id,
                    active_repo,
                    ..
                } if *id == request_id => Some(active_repo.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(active, vec!["beta"]);

        let (reports, total) = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::ReindexCompleted {
                    reports,
                    total_repos,
                    ..
                } => Some((reports.clone(), *total_repos)),
                _ => None,
            })
            .expect("reindex completion event");
        assert_eq!(total, 1);
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].repo_name, "beta");

        // Unknown repositories fail with a specific error and do not trigger a
        // refresh.
        let missing_id = handle
            .client()
            .reindex_repo("missing")
            .expect("submit missing reindex");
        let missing_events = collect_until_terminal(&handle);
        let error = missing_events
            .iter()
            .find_map(|event| match event {
                AdminEvent::Failed {
                    request_id: id,
                    error,
                    ..
                } if *id == missing_id => Some(error.to_string()),
                _ => None,
            })
            .expect("failed event for unknown repo");
        assert!(error.contains("missing"));
        assert!(refresh_hits(&missing_events).is_empty());
    }

    #[test]
    fn contended_writer_lock_reports_immediately_and_never_blocks() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha() {}\n")]);

        // Simulate `reposearch watch`/another admin holding the writer lock.
        let held = WriterLock::try_acquire(fixture.data_dir()).expect("hold writer lock");

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let submit_started = Instant::now();
        let request_id = handle.client().reindex_all().expect("submit reindex all");
        let submit_elapsed = submit_started.elapsed();
        assert!(
            submit_elapsed < Duration::from_millis(50),
            "submission must not block on index.lock; took {submit_elapsed:?}"
        );

        let events = collect_until_terminal(&handle);
        let (path, elapsed) = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::WriteLockContended {
                    request_id: id,
                    path,
                    elapsed,
                    ..
                } if *id == request_id => Some((path.clone(), *elapsed)),
                _ => None,
            })
            .expect("write lock contended event");
        assert_eq!(path, reposearch::db::lock::lock_path(fixture.data_dir()));
        assert!(
            elapsed < Duration::from_millis(100),
            "try_acquire must not block on contention; took {elapsed:?}"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AdminEvent::RepoProgress { .. })),
            "no indexing may run while the writer lock is held"
        );

        drop(held);
        let retry_id = handle
            .client()
            .reindex_all()
            .expect("submit reindex after lock release");
        let retry_events = collect_until_terminal(&handle);
        assert!(
            retry_events.iter().any(|event| matches!(
                event,
                AdminEvent::ReindexCompleted { request_id: id, .. } if *id == retry_id
            )),
            "admin worker must recover after the lock is released"
        );
    }

    #[test]
    fn failed_reindex_preserves_previous_read_only_snapshot() {
        let mut fixture = Fixture::new();
        fixture.add_repo(
            "alpha",
            &[(
                "src/a.rs",
                "pub fn needle_alpha() -> u8 { 42 }\nconst NEEDLE_ALPHA: &str = \"needle_alpha\";\n",
            )],
        );

        let db_worker = fixture.start_worker();
        let ready = wait_ready(&db_worker);
        let epoch = ready.freshness_epoch().expect("initial freshness epoch");

        let before = submit_and_wait(&db_worker, literal_request(1, epoch, "needle_alpha", 50));
        let before_hits = before
            .results()
            .expect("initial search result")
            .response
            .hits
            .len();
        assert!(before_hits >= 1);

        // The registered root disappears; reindexing must fail cleanly.
        fs::remove_dir_all(fixture.path().join("alpha")).expect("remove repository root");

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let request_id = handle
            .client()
            .reindex_repo("alpha")
            .expect("submit failing reindex");
        let events = collect_until_terminal(&handle);

        let failure = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::RepoFailed {
                    request_id: id,
                    active_repo,
                    error,
                    ..
                } if *id == request_id => Some((active_repo.clone(), error.clone())),
                _ => None,
            })
            .expect("per-repo failure event");
        assert_eq!(failure.0, "alpha");
        assert!(
            !failure.1.is_empty(),
            "failure must name the specific error"
        );
        assert!(refresh_hits(&events).is_empty());

        let (reports, failures) = events
            .iter()
            .find_map(|event| match event {
                AdminEvent::ReindexCompleted {
                    reports, failures, ..
                } => Some((reports.clone(), failures.clone())),
                _ => None,
            })
            .expect("reindex completion event");
        assert!(reports.is_empty());
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].repo_name, "alpha");

        // The prior read-only snapshot stays fully usable: no catalog reset and
        // no SQLITE_BUSY / database-unavailable error.
        let after = submit_and_wait(&db_worker, literal_request(2, epoch, "needle_alpha", 50));
        let after_response = after.results().expect("search remains usable");
        assert_eq!(after_response.response.hits.len(), before_hits);
        assert!(after.error().is_none());
    }

    #[test]
    fn concurrent_reindex_and_rapid_searches_have_zero_busy_and_no_stall() {
        const FILES_PER_REPO: usize = 60;

        let mut fixture = Fixture::new();
        for repo_name in ["alpha", "beta", "gamma"] {
            let files: Vec<(String, String)> = (0..FILES_PER_REPO)
                .map(|index| {
                    (
                        format!("src/file_{index:03}.rs"),
                        format!(
                            "pub fn needle_{repo_name}_{index:03}() -> usize {{ {index} }}\n\
                             const NEEDLE_{index:03}: &str = \"needle_{repo_name}\";\n"
                        ),
                    )
                })
                .collect();
            let borrowed: Vec<(&str, &str)> = files
                .iter()
                .map(|(path, contents)| (path.as_str(), contents.as_str()))
                .collect();
            fixture.add_repo(repo_name, &borrowed);
        }

        // Rewrite the corpus so the reindex performs real reads/writes while
        // searches run concurrently.
        for repo_name in ["alpha", "beta", "gamma"] {
            for index in 0..FILES_PER_REPO {
                write_file(
                    &fixture.path().join(repo_name),
                    &format!("src/file_{index:03}.rs"),
                    &format!(
                        "pub fn needle_v2_{repo_name}_{index:03}() -> usize {{ {index} }}\n\
                         // rewritten for the concurrent reindex test\n\
                         const NEEDLE_V2_{index:03}: &str = \"needle_v2_{repo_name}\";\n"
                    ),
                );
            }
        }

        let db_worker = fixture.start_worker();
        let ready = wait_ready(&db_worker);
        let epoch = ready.freshness_epoch().expect("initial freshness epoch");

        let db_worker = Arc::new(db_worker);
        let refresh_handle = Arc::clone(&db_worker);
        let admin = AdminWorker::spawn_with_config(
            fixture.data_dir(),
            AdminWorkerConfig {
                refresh: Some(Arc::new(move || {
                    let _ = refresh_handle.repoll();
                })),
                ..AdminWorkerConfig::default()
            },
        )
        .expect("spawn admin worker");

        let admin_submit_started = Instant::now();
        let admin_request = admin
            .client()
            .reindex_all()
            .expect("submit concurrent reindex");
        assert!(
            admin_submit_started.elapsed() < Duration::from_millis(50),
            "admin submission must not stall the caller"
        );

        let mut errors = Vec::new();
        let mut completed_searches = 0_usize;
        let mut completed_while_reindexing = 0_usize;
        let mut max_submit_latency = Duration::ZERO;
        let mut query_gen = 1_u64;
        let mut admin_done = false;
        let deadline = Instant::now() + EVENT_TIMEOUT;

        while Instant::now() < deadline {
            let submit_started = Instant::now();
            db_worker
                .client()
                .submit(literal_request(query_gen, epoch, "needle", 500))
                .expect("submit concurrent search");
            max_submit_latency = max_submit_latency.max(submit_started.elapsed());
            query_gen += 1;

            while let Ok(event) = db_worker.search_events().try_recv() {
                completed_searches += 1;
                completed_while_reindexing += 1;
                if let Some(error) = event.error() {
                    errors.push(error.to_string());
                }
            }

            while let Ok(event) = admin.events().try_recv() {
                match &event {
                    AdminEvent::ReindexCompleted { request_id, .. }
                        if *request_id == admin_request =>
                    {
                        admin_done = true;
                    }
                    AdminEvent::Failed { error, .. } => {
                        panic!("admin action failed during concurrent reindex: {error}")
                    }
                    AdminEvent::WriteLockContended { .. } => {
                        panic!("unexpected writer-lock contention")
                    }
                    _ => {}
                }
            }

            if admin_done {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        assert!(admin_done, "reindex did not finish before the deadline");

        // Install one final search result and drain every remaining event so no
        // transient failure can hide behind the latest-wins channel.
        let final_gen = query_gen;
        db_worker
            .client()
            .submit(literal_request(final_gen, epoch, "needle", 500))
            .expect("submit final search");
        let final_deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let now = Instant::now();
            assert!(now < final_deadline, "timed out waiting for final search");
            match db_worker
                .search_events()
                .recv_timeout(final_deadline.saturating_duration_since(now))
            {
                Ok(event) => {
                    completed_searches += 1;
                    if let Some(error) = event.error() {
                        errors.push(error.to_string());
                    }
                    if event.query_gen == final_gen {
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for final search result")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("search channel disconnected")
                }
            }
        }

        assert!(
            completed_searches > 0 && completed_while_reindexing > 0,
            "searches must complete concurrently with the reindex (before completion): {completed_while_reindexing}"
        );
        assert!(
            errors.is_empty(),
            "zero SQLITE_BUSY/search failures expected during concurrent reindex: {errors:?}"
        );
        assert!(
            max_submit_latency < Duration::from_millis(50),
            "search submission must not stall the UI thread; max {max_submit_latency:?}"
        );

        // The refresh trigger must have woken the read-only worker: a new
        // catalog epoch is published after the write commits.
        let deadline = Instant::now() + EVENT_TIMEOUT;
        let mut saw_refresh = false;
        while Instant::now() < deadline {
            let now = Instant::now();
            match db_worker
                .freshness_events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) => {
                    if event.freshness_epoch().is_some_and(|new| new > epoch) {
                        let catalog = event.catalog().expect("catalog reload event");
                        assert_eq!(catalog.repo_count(), 3);
                        saw_refresh = true;
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => break,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("freshness channel disconnected")
                }
            }
        }
        assert!(
            saw_refresh,
            "successful reindex must bump the read-only freshness epoch"
        );
    }

    #[test]
    fn refresh_trigger_bumps_db_worker_epoch_without_restart() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha() {}\n")]);

        let db_worker = Arc::new(
            fixture.start_worker_with_hooks(crate::worker::db_worker::WorkerTestHooks::default()),
        );
        let ready = wait_ready(&db_worker);
        let old_epoch = ready.freshness_epoch().expect("initial freshness epoch");

        let refresh_handle = Arc::clone(&db_worker);
        let admin = AdminWorker::spawn_with_config(
            fixture.data_dir(),
            AdminWorkerConfig {
                refresh: Some(Arc::new(move || {
                    let _ = refresh_handle.repoll();
                })),
                ..AdminWorkerConfig::default()
            },
        )
        .expect("spawn admin worker");

        admin
            .client()
            .reindex_repo("alpha")
            .expect("submit reindex");
        let terminal = collect_until_terminal(&admin);
        assert!(matches!(
            terminal.last(),
            Some(AdminEvent::ReindexCompleted { .. })
        ));

        let deadline = Instant::now() + EVENT_TIMEOUT;
        loop {
            let now = Instant::now();
            assert!(now < deadline, "timed out waiting for refreshed epoch");
            match db_worker
                .freshness_events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) => {
                    if let Some(epoch) = event.freshness_epoch() {
                        assert!(epoch > old_epoch, "refresh must bump the epoch");
                        let catalog = event.catalog().expect("catalog reload event");
                        assert_eq!(catalog.repo_count(), 1);
                        assert!(catalog.file_count() >= 1);
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for refreshed epoch")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("freshness channel disconnected")
                }
            }
        }

        // The catalog reload happened without recreating the worker: searches
        // still answer under the new epoch.
        let search = submit_and_wait(&db_worker, literal_request(1, old_epoch + 1, "alpha", 10));
        assert!(search.error().is_none());
        assert!(!search
            .results()
            .expect("search response")
            .response
            .hits
            .is_empty());
    }

    #[test]
    fn no_lock_is_held_between_actions() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha() {}\n")]);

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        handle.client().reindex_all().expect("submit reindex");
        collect_until_terminal(&handle);

        // A short-lived external writer must be able to acquire immediately
        // once the action's terminal event has been observed.
        let lock = WriterLock::try_acquire(fixture.data_dir())
            .expect("writer lock must be released between actions");
        drop(lock);
    }

    #[test]
    fn malformed_config_does_not_register_or_modify_repo() {
        let fixture = Fixture::new();
        fs::write(fixture.data_dir().join("config.toml"), "not = [valid toml")
            .expect("write malformed config");

        let root = fixture.path().join("new-repo");
        write_file(&root, "src/lib.rs", "pub fn thing() {}\n");

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let request_id = handle
            .client()
            .add_repo(&root, Some("new".to_owned()))
            .expect("submit add repo");
        let events = collect_until_terminal(&handle);

        assert!(events.iter().any(|event| matches!(
            event,
            AdminEvent::Failed {
                request_id: id,
                error: AdminError::Config(_),
                ..
            } if *id == request_id
        )));
        assert!(repo::list_repos(fixture.db().conn())
            .expect("list repos")
            .is_empty());
    }

    #[test]
    fn queued_actions_are_serialized_and_all_complete() {
        let mut fixture = Fixture::new();
        fixture.add_repo("alpha", &[("src/a.rs", "pub fn alpha() {}\n")]);

        let handle = AdminWorker::spawn(fixture.data_dir()).expect("spawn admin worker");
        let request_ids = Arc::new(Mutex::new(Vec::new()));
        for _ in 0..3 {
            request_ids
                .lock()
                .expect("request id list")
                .push(handle.client().reindex_all().expect("submit reindex"));
        }
        let events = collect_until_terminal(&handle);
        // Only the first action is terminal so far; drain the rest.
        let latest = *request_ids.lock().expect("request id list").last().unwrap();
        let mut seen_latest = events
            .iter()
            .any(|event| event.is_terminal() && event.request_id() == latest);
        let deadline = Instant::now() + EVENT_TIMEOUT;
        while !seen_latest {
            let now = Instant::now();
            assert!(now < deadline, "timed out waiting for serialized actions");
            let event = handle
                .events()
                .recv_timeout(deadline.saturating_duration_since(now))
                .expect("serialized admin event");
            seen_latest = event.is_terminal() && event.request_id() == latest;
        }
    }

    #[test]
    fn event_accessors_are_stable() {
        let event = AdminEvent::RefreshRequested { request_id: 7 };
        assert_eq!(event.request_id(), 7);
        assert!(!event.is_terminal());
        assert_eq!(AdminActionKind::ReindexAll.as_str(), "reindex_all");
        assert_eq!(
            AdminAction::Reindex(ReindexScope::All).kind(),
            AdminActionKind::ReindexAll
        );
        assert_eq!(
            AdminAction::Reindex(ReindexScope::Repo("x".to_owned())).kind(),
            AdminActionKind::ReindexRepo
        );
    }
}
