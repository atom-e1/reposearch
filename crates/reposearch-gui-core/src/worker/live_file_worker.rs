#![forbid(unsafe_code)]

//! Background live-file worker and bounded UI-side hydration map (SPEC D-04,
//! D-06, STORIES S-07).
//!
//! [`LiveFileWorker`] is the **only** owner of
//! [`crate::live_file::LiveFileService`]. Every jailed revalidation, file read,
//! secret scan, symbol extraction, highlight pass, and minimap build therefore
//! happens on this dedicated background thread; the UI/render thread only
//! submits requests and installs events into its own [`HydrationMap`].
//!
//! The request channel is bounded at 128 and coalesces duplicate
//! `(freshness_epoch, file_id)` submissions. Events are tagged with the
//! producing [`std::thread::ThreadId`] so tests (and the benchmark harness) can
//! assert that no content work ever ran on the caller thread.
//!
//! [`HydrationMap`] is itself a bounded LRU keyed by
//! `(freshness_epoch, file_id)` with the D-04 defaults of 128 entries and
//! 8 MiB aggregate. It holds `Arc<HydratedFile>` clones shared with the worker
//! caches (never a second independent copy of file bytes), transitions
//! `Loading -> Ready(Arc<HydratedFile>) -> Blocked`, and clears proactively on
//! freshness-epoch or configuration-generation bumps.

use std::{
    collections::{hash_map::DefaultHasher, HashSet},
    hash::{Hash, Hasher},
    io,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle, ThreadId},
};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender, TrySendError};
use reposearch::{
    config::Config,
    policy::{Policy, PolicyError},
};
use thiserror::Error;

use crate::{
    live_file::{ByteLruCache, HydratedFile, LiveFileBlock, LiveFileRequest, LiveFileService},
    worker::freshness::FreshnessEvent,
};

/// Default UI-side hydration entry cap (D-04).
pub const DEFAULT_HYDRATION_ENTRY_CAP: usize = 128;
/// Default UI-side hydration byte cap (D-04).
pub const DEFAULT_HYDRATION_BYTE_CAP: usize = 8 * 1024 * 1024;
/// Bounded live-file request queue capacity (D-04).
pub const LIVE_FILE_REQUEST_QUEUE_CAPACITY: usize = 128;

/// UI-side hydration state machine (D-04).
#[derive(Debug, Clone)]
pub enum HydrationState {
    /// A request is in flight; render a skeleton/placeholder.
    Loading,
    /// Verified content is available (shared `Arc` with the worker cache).
    Ready(Arc<HydratedFile>),
    /// The worker rejected the file; render a structured blocked state.
    Blocked(LiveFileBlock),
}

impl HydrationState {
    /// True for [`HydrationState::Loading`].
    pub fn is_loading(&self) -> bool {
        matches!(self, Self::Loading)
    }

    /// True for [`HydrationState::Ready`].
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    /// True for [`HydrationState::Blocked`].
    pub fn is_blocked(&self) -> bool {
        matches!(self, Self::Blocked(_))
    }

    /// Verified file, when ready.
    pub fn file(&self) -> Option<&Arc<HydratedFile>> {
        match self {
            Self::Ready(file) => Some(file),
            _ => None,
        }
    }

    /// Structured block, when blocked.
    pub fn block(&self) -> Option<&LiveFileBlock> {
        match self {
            Self::Blocked(block) => Some(block),
            _ => None,
        }
    }

    /// Approximate retained bytes for the UI map's aggregate byte cap.
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Loading => 0,
            Self::Ready(file) => file.estimated_bytes(),
            Self::Blocked(block) => std::mem::size_of::<Self>() + block.message.len(),
        }
    }
}

type HydrationKey = (u64, i64);
type PendingKey = (u64, u64, i64, u64);

/// Bounded UI-side LRU of hydration states (D-04, FT-52).
///
/// Eviction is `O(1)` amortized through the same intrusive LRU used by the
/// worker caches; no full scan happens on insert. Access order, not insertion
/// order, decides the victim.
pub struct HydrationMap {
    entries: ByteLruCache<HydrationKey, HydrationState>,
    freshness_epoch: u64,
    config_generation: u64,
}

impl Default for HydrationMap {
    fn default() -> Self {
        Self::new()
    }
}

impl HydrationMap {
    /// Creates a map with the D-04 default caps.
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_HYDRATION_ENTRY_CAP, DEFAULT_HYDRATION_BYTE_CAP)
    }

    /// Creates a map with explicit entry/byte caps.
    pub fn with_limits(entry_cap: usize, byte_cap: usize) -> Self {
        Self {
            entries: ByteLruCache::new(byte_cap, entry_cap),
            freshness_epoch: 0,
            config_generation: 0,
        }
    }

    /// Current freshness epoch.
    pub fn freshness_epoch(&self) -> u64 {
        self.freshness_epoch
    }

    /// Current configuration generation.
    pub fn config_generation(&self) -> u64 {
        self.config_generation
    }

    /// Configured entry cap.
    pub fn entry_cap(&self) -> usize {
        self.entries.entry_budget()
    }

    /// Configured aggregate byte cap.
    pub fn byte_cap(&self) -> usize {
        self.entries.byte_budget()
    }

    /// Number of resident states.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no states are resident.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Aggregate estimated resident bytes.
    pub fn estimated_bytes(&self) -> usize {
        self.entries.bytes()
    }

    /// Whether the exact epoch/file key is resident.
    pub fn contains(&self, freshness_epoch: u64, file_id: i64) -> bool {
        self.entries.contains_key(&(freshness_epoch, file_id))
    }

    /// Looks up and marks an entry as most recently used.
    pub fn get(&mut self, freshness_epoch: u64, file_id: i64) -> Option<&HydrationState> {
        self.entries.get(&(freshness_epoch, file_id))
    }

    /// Records a request as in flight.
    pub fn mark_loading(&mut self, freshness_epoch: u64, file_id: i64) {
        self.entries
            .insert((freshness_epoch, file_id), HydrationState::Loading, 0);
    }

    /// Installs a verified file.
    pub fn install_ready(&mut self, freshness_epoch: u64, file_id: i64, file: Arc<HydratedFile>) {
        let state = HydrationState::Ready(file);
        let bytes = state.estimated_bytes();
        self.entries
            .insert((freshness_epoch, file_id), state, bytes);
    }

    /// Installs a structured block.
    pub fn install_blocked(&mut self, freshness_epoch: u64, file_id: i64, block: LiveFileBlock) {
        let state = HydrationState::Blocked(block);
        let bytes = state.estimated_bytes();
        self.entries
            .insert((freshness_epoch, file_id), state, bytes);
    }

    /// Installs a worker event, discarding stale epoch/generation events.
    ///
    /// Returns `true` when the event was current and installed (or, for
    /// [`LiveFileEvent::CachePurged`], applied).
    pub fn install_event(&mut self, event: &LiveFileEvent) -> bool {
        match event {
            LiveFileEvent::Ready {
                file_id,
                freshness_epoch,
                config_generation,
                file,
                ..
            } => {
                if *freshness_epoch < self.freshness_epoch
                    || *config_generation < self.config_generation
                    || file.freshness_epoch != *freshness_epoch
                    || file.config_generation != *config_generation
                {
                    return false;
                }
                self.install_ready(*freshness_epoch, *file_id, Arc::clone(file));
                true
            }
            LiveFileEvent::Blocked {
                file_id,
                freshness_epoch,
                config_generation,
                block,
                ..
            } => {
                if *freshness_epoch < self.freshness_epoch
                    || *config_generation < self.config_generation
                {
                    return false;
                }
                self.install_blocked(*freshness_epoch, *file_id, block.clone());
                true
            }
            LiveFileEvent::CachePurged { config_generation } => {
                if *config_generation >= self.config_generation {
                    self.config_generation = *config_generation;
                    self.clear();
                }
                true
            }
        }
    }

    /// Removes one exact epoch/file entry.
    pub fn remove(&mut self, freshness_epoch: u64, file_id: i64) -> Option<HydrationState> {
        self.entries.remove(&(freshness_epoch, file_id))
    }

    /// Evicts every entry outside `visible_file_ids` (viewport GC pass).
    pub fn retain_visible(&mut self, visible_file_ids: &HashSet<i64>) {
        self.entries
            .remove_where(|(_, file_id)| !visible_file_ids.contains(file_id));
    }

    /// Clears every resident state.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Advances the freshness epoch, clearing the map on any change.
    ///
    /// Returns `true` when the epoch changed and entries were discarded.
    pub fn advance_freshness_epoch(&mut self, freshness_epoch: u64) -> bool {
        if freshness_epoch <= self.freshness_epoch {
            return false;
        }
        self.freshness_epoch = freshness_epoch;
        self.clear();
        true
    }

    /// Advances the configuration generation, clearing the map on change.
    ///
    /// Returns `true` when the generation changed and entries were discarded.
    pub fn advance_config_generation(&mut self, config_generation: u64) -> bool {
        if config_generation <= self.config_generation {
            return false;
        }
        self.config_generation = config_generation;
        self.clear();
        true
    }
}

/// One event emitted by the background live-file worker.
#[derive(Debug, Clone)]
pub enum LiveFileEvent {
    /// Verified content, symbols, highlights, and minimap are ready.
    Ready {
        /// Indexed `files.id`.
        file_id: i64,
        /// Freshness epoch copied from the request.
        freshness_epoch: u64,
        /// Configuration generation copied from the request.
        config_generation: u64,
        /// Shared verified view.
        file: Arc<HydratedFile>,
        /// Thread that performed the filesystem work (test/bench assertion).
        worker_thread: ThreadId,
    },
    /// The file was blocked; zero bytes are attached.
    Blocked {
        /// Indexed `files.id`.
        file_id: i64,
        /// Freshness epoch copied from the request.
        freshness_epoch: u64,
        /// Configuration generation copied from the request.
        config_generation: u64,
        /// Structured block reason.
        block: LiveFileBlock,
        /// Thread that performed the revalidation (test/bench assertion).
        worker_thread: ThreadId,
    },
    /// A wholesale cache purge completed after an identity/config transition.
    CachePurged {
        /// Configuration generation now active in the worker.
        config_generation: u64,
    },
}

impl LiveFileEvent {
    /// Stable machine-readable event kind.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Ready { .. } => "ready",
            Self::Blocked { .. } => "blocked",
            Self::CachePurged { .. } => "cache_purged",
        }
    }

    /// File id carried by a ready/blocked event.
    pub fn file_id(&self) -> Option<i64> {
        match self {
            Self::Ready { file_id, .. } | Self::Blocked { file_id, .. } => Some(*file_id),
            Self::CachePurged { .. } => None,
        }
    }

    /// Freshness epoch carried by a ready/blocked event.
    pub fn freshness_epoch(&self) -> Option<u64> {
        match self {
            Self::Ready {
                freshness_epoch, ..
            }
            | Self::Blocked {
                freshness_epoch, ..
            } => Some(*freshness_epoch),
            Self::CachePurged { .. } => None,
        }
    }

    /// Configuration generation carried by any event.
    pub fn config_generation(&self) -> u64 {
        match self {
            Self::Ready {
                config_generation, ..
            }
            | Self::Blocked {
                config_generation, ..
            }
            | Self::CachePurged { config_generation } => *config_generation,
        }
    }

    /// Producing thread for content events (none for control events).
    pub fn worker_thread(&self) -> Option<ThreadId> {
        match self {
            Self::Ready { worker_thread, .. } | Self::Blocked { worker_thread, .. } => {
                Some(*worker_thread)
            }
            Self::CachePurged { .. } => None,
        }
    }

    /// Verified file carried by [`LiveFileEvent::Ready`].
    pub fn file(&self) -> Option<&Arc<HydratedFile>> {
        match self {
            Self::Ready { file, .. } => Some(file),
            _ => None,
        }
    }

    /// Structured block carried by [`LiveFileEvent::Blocked`].
    pub fn block(&self) -> Option<&LiveFileBlock> {
        match self {
            Self::Blocked { block, .. } => Some(block),
            _ => None,
        }
    }
}

/// Submission failure for [`LiveFileClient::submit`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum LiveFileSubmitError {
    /// The worker thread has shut down.
    #[error("live-file worker has shut down")]
    Shutdown,
    /// The bounded request queue is full; retry on a later frame.
    #[error("live-file request queue is full")]
    QueueFull,
}

/// Clonable UI-side submission handle.
#[derive(Clone)]
pub struct LiveFileClient {
    requests: Sender<LiveFileRequest>,
    pending: Arc<Mutex<HashSet<PendingKey>>>,
}

impl LiveFileClient {
    /// Enqueues a hydration request, coalescing a duplicate that is already
    /// pending for the same `(freshness_epoch, file_id)`.
    pub fn submit(&self, request: LiveFileRequest) -> Result<(), LiveFileSubmitError> {
        let key = pending_key(&request);
        let mut pending = lock_pending(&self.pending);
        if pending.contains(&key) {
            return Ok(());
        }
        match self.requests.try_send(request) {
            Ok(()) => {
                pending.insert(key);
                Ok(())
            }
            Err(TrySendError::Full(_)) => Err(LiveFileSubmitError::QueueFull),
            Err(TrySendError::Disconnected(_)) => Err(LiveFileSubmitError::Shutdown),
        }
    }

    /// Number of queued-but-not-yet-started requests.
    pub fn pending_len(&self) -> usize {
        lock_pending(&self.pending).len()
    }
}

fn lock_pending(pending: &Mutex<HashSet<PendingKey>>) -> MutexGuard<'_, HashSet<PendingKey>> {
    pending.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Coalescing key: one pending hydration per file/generation/query tick set.
///
/// The tick fingerprint is not part of the file cache identity; it only keeps
/// a newer search's minimap-tick refresh from being silently coalesced into an
/// already queued older request for the same file.
fn pending_key(request: &LiveFileRequest) -> PendingKey {
    let mut hasher = DefaultHasher::new();
    request.match_lines.hash(&mut hasher);
    (
        request.freshness_epoch,
        request.config_generation,
        request.file_id,
        hasher.finish(),
    )
}

enum LiveFileControl {
    ApplyConfiguration {
        config_generation: u64,
        config: Box<Config>,
        policy: Box<Policy>,
    },
    SetDatabaseIdentity {
        db_dev: u64,
        db_ino: u64,
    },
    ClearDatabaseIdentity,
    Purge,
    Shutdown,
}

/// Thread-spawn failure for [`LiveFileWorker::spawn`].
#[derive(Debug, Error)]
pub enum LiveFileWorkerSpawnError {
    /// The configured policy could not be compiled.
    #[error(transparent)]
    Policy(#[from] PolicyError),
    /// The operating system refused to create the worker thread.
    #[error("could not spawn live-file worker thread: {0}")]
    Spawn(#[from] io::Error),
}

/// Handle to one running [`LiveFileWorker`].
pub struct LiveFileWorkerHandle {
    client: LiveFileClient,
    control: Sender<LiveFileControl>,
    events: Receiver<LiveFileEvent>,
    worker_thread: ThreadId,
    join: Option<JoinHandle<()>>,
}

impl LiveFileWorkerHandle {
    /// Submission handle.
    pub fn client(&self) -> &LiveFileClient {
        &self.client
    }

    /// Receives hydration events.
    pub fn events(&self) -> &Receiver<LiveFileEvent> {
        &self.events
    }

    /// Id of the dedicated background thread that owns the service.
    pub fn worker_thread_id(&self) -> ThreadId {
        self.worker_thread
    }

    /// Applies a `FreshnessEvent::ConfigUpdated` transition.
    ///
    /// The worker purges every cache and emits [`LiveFileEvent::CachePurged`]
    /// before requests under the new generation are served.
    pub fn apply_config_update(
        &self,
        config_generation: u64,
        config: Config,
        policy: Policy,
    ) -> Result<(), LiveFileSubmitError> {
        self.control
            .send(LiveFileControl::ApplyConfiguration {
                config_generation,
                config: Box::new(config),
                policy: Box::new(policy),
            })
            .map_err(|_| LiveFileSubmitError::Shutdown)
    }

    /// Applies a freshness event to the live-file cache owner.
    pub fn apply_freshness_event(&self, event: &FreshnessEvent) -> Result<(), LiveFileSubmitError> {
        let command = match event {
            FreshnessEvent::ConfigUpdated {
                config_generation,
                config,
                policy,
            } => LiveFileControl::ApplyConfiguration {
                config_generation: *config_generation,
                config: Box::new(config.clone()),
                policy: Box::new(policy.clone()),
            },
            FreshnessEvent::IdentityChanged { db_dev, db_ino, .. } => {
                LiveFileControl::SetDatabaseIdentity {
                    db_dev: *db_dev,
                    db_ino: *db_ino,
                }
            }
            FreshnessEvent::Missing { .. } => LiveFileControl::ClearDatabaseIdentity,
            FreshnessEvent::SchemaMismatch { .. } | FreshnessEvent::Corrupted { .. } => {
                LiveFileControl::Purge
            }
            FreshnessEvent::DataUpdated { .. } | FreshnessEvent::Unchanged => return Ok(()),
        };
        self.control
            .send(command)
            .map_err(|_| LiveFileSubmitError::Shutdown)
    }

    /// Purges every worker cache immediately.
    pub fn purge_caches(&self) -> Result<(), LiveFileSubmitError> {
        self.control
            .send(LiveFileControl::Purge)
            .map_err(|_| LiveFileSubmitError::Shutdown)
    }

    /// Stops the worker and waits for the service to be dropped.
    pub fn shutdown(mut self) {
        let _ = self.control.send(LiveFileControl::Shutdown);
        self.join_worker();
    }

    fn join_worker(&mut self) {
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for LiveFileWorkerHandle {
    fn drop(&mut self) {
        let _ = self.control.send(LiveFileControl::Shutdown);
        self.join_worker();
    }
}

/// Dedicated background owner of [`LiveFileService`].
pub struct LiveFileWorker;

impl LiveFileWorker {
    /// Spawns the worker around an already constructed service.
    pub fn spawn(
        service: LiveFileService,
    ) -> Result<LiveFileWorkerHandle, LiveFileWorkerSpawnError> {
        let (request_tx, request_rx) = bounded(LIVE_FILE_REQUEST_QUEUE_CAPACITY);
        let (control_tx, control_rx) = unbounded();
        let (event_tx, event_rx) = unbounded();
        let pending = Arc::new(Mutex::new(HashSet::new()));

        let client = LiveFileClient {
            requests: request_tx,
            pending: Arc::clone(&pending),
        };

        let join = thread::Builder::new()
            .name("reposearch-live-file-worker".to_owned())
            .spawn(move || {
                LiveFileWorkerRunner {
                    service,
                    requests: request_rx,
                    control: control_rx,
                    events: event_tx,
                    pending,
                }
                .run();
            })?;
        let worker_thread = join.thread().id();

        Ok(LiveFileWorkerHandle {
            client,
            control: control_tx,
            events: event_rx,
            worker_thread,
            join: Some(join),
        })
    }

    /// Builds a service from `config` and spawns the worker.
    pub fn spawn_with_config(
        config: Config,
    ) -> Result<LiveFileWorkerHandle, LiveFileWorkerSpawnError> {
        let service = LiveFileService::new(config)?;
        Self::spawn(service)
    }
}

struct LiveFileWorkerRunner {
    service: LiveFileService,
    requests: Receiver<LiveFileRequest>,
    control: Receiver<LiveFileControl>,
    events: Sender<LiveFileEvent>,
    pending: Arc<Mutex<HashSet<PendingKey>>>,
}

impl LiveFileWorkerRunner {
    fn run(mut self) {
        loop {
            crossbeam_channel::select! {
                recv(self.requests) -> message => {
                    match message {
                        Ok(request) => {
                            if !self.drain_control() {
                                break;
                            }
                            lock_pending(&self.pending).remove(&pending_key(&request));
                            self.handle_request(request);
                        }
                        Err(_) => {
                            // All clients dropped; keep servicing control until
                            // the handle itself shuts the worker down.
                            self.requests = crossbeam_channel::never();
                        }
                    }
                }
                recv(self.control) -> message => {
                    match message {
                        Ok(command) => {
                            if !self.handle_control(command) {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    }

    fn handle_request(&mut self, request: LiveFileRequest) {
        let worker_thread = thread::current().id();
        match self.service.hydrate(&request) {
            Ok(file) => {
                let _ = self.events.send(LiveFileEvent::Ready {
                    file_id: request.file_id,
                    freshness_epoch: request.freshness_epoch,
                    config_generation: request.config_generation,
                    file,
                    worker_thread,
                });
            }
            Err(block) => {
                let _ = self.events.send(LiveFileEvent::Blocked {
                    file_id: request.file_id,
                    freshness_epoch: request.freshness_epoch,
                    config_generation: request.config_generation,
                    block,
                    worker_thread,
                });
            }
        }
    }

    /// Applies any control commands already queued before a hydration request.
    ///
    /// The UI calls `apply_config_update`/`apply_freshness_event` before
    /// submitting requests under the new generation. Draining here closes the
    /// cross-channel select race so a request can never be served against an
    /// old policy merely because both channels became ready together.
    fn drain_control(&mut self) -> bool {
        loop {
            match self.control.try_recv() {
                Ok(command) => {
                    if !self.handle_control(command) {
                        return false;
                    }
                }
                Err(crossbeam_channel::TryRecvError::Empty) => return true,
                Err(crossbeam_channel::TryRecvError::Disconnected) => return true,
            }
        }
    }

    fn handle_control(&mut self, command: LiveFileControl) -> bool {
        match command {
            LiveFileControl::ApplyConfiguration {
                config_generation,
                config,
                policy,
            } => {
                self.service
                    .apply_configuration(config_generation, *config, *policy);
                let _ = self.events.send(LiveFileEvent::CachePurged {
                    config_generation: self.service.config_generation(),
                });
            }
            LiveFileControl::SetDatabaseIdentity { db_dev, db_ino } => {
                self.service.set_db_identity(db_dev, db_ino);
                let _ = self.events.send(LiveFileEvent::CachePurged {
                    config_generation: self.service.config_generation(),
                });
            }
            LiveFileControl::ClearDatabaseIdentity => {
                self.service.clear_db_identity();
                let _ = self.events.send(LiveFileEvent::CachePurged {
                    config_generation: self.service.config_generation(),
                });
            }
            LiveFileControl::Purge => {
                self.service.purge_all();
                let _ = self.events.send(LiveFileEvent::CachePurged {
                    config_generation: self.service.config_generation(),
                });
            }
            LiveFileControl::Shutdown => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        fs,
        os::unix::fs::MetadataExt,
        sync::Arc,
        thread,
        time::{Duration, Instant},
    };

    use crate::{
        lexer::{HighlightSet, Symbol},
        live_file::{BlockReason, LiveFileBlock, LiveFileCacheKey, LiveFileService},
        minimap::MinimapSummary,
        worker::test_support::Fixture,
    };

    use super::*;

    fn mtime_ns(path: &std::path::Path) -> i64 {
        let metadata = fs::metadata(path).expect("stat fixture file");
        metadata
            .mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(metadata.mtime_nsec())
    }

    fn test_key(file_id: i64) -> LiveFileCacheKey {
        LiveFileCacheKey {
            db_dev: 1,
            db_ino: 2,
            freshness_epoch: 3,
            repo_root_dev: 4,
            repo_root_ino: 5,
            rel_path: format!("src/file_{file_id}.rs"),
            file_id,
            live_dev: 6,
            live_ino: 7,
            live_mtime_ns: 8,
            live_ctime_ns: 9,
            live_size_bytes: 10,
            config_generation: 0,
        }
    }

    fn test_file(file_id: i64, content: &str) -> Arc<HydratedFile> {
        let content: Arc<str> = Arc::from(content);
        let symbols: Arc<[Symbol]> = Arc::from(Vec::new());
        let highlights = Arc::new(HighlightSet::default());
        let minimap = Arc::new(MinimapSummary::build(&content, &[], &[1]));
        Arc::new(HydratedFile {
            file_id,
            freshness_epoch: 3,
            config_generation: 0,
            db_dev: 1,
            db_ino: 2,
            repo_root_dev: 4,
            repo_root_ino: 5,
            rel_path: format!("src/file_{file_id}.rs"),
            live_dev: 6,
            live_ino: 7,
            live_mtime_ns: 8,
            live_ctime_ns: 9,
            live_size_bytes: 10,
            indexed_mtime_ns: 8,
            stale: false,
            content,
            symbols,
            highlights,
            minimap,
            cache_key: test_key(file_id),
        })
    }

    fn ready_event(file_id: i64, content: &str) -> LiveFileEvent {
        LiveFileEvent::Ready {
            file_id,
            freshness_epoch: 3,
            config_generation: 0,
            file: test_file(file_id, content),
            worker_thread: thread::current().id(),
        }
    }

    fn recv_until<F>(handle: &LiveFileWorkerHandle, predicate: F) -> LiveFileEvent
    where
        F: Fn(&LiveFileEvent) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let now = Instant::now();
            assert!(now < deadline, "timed out waiting for live-file event");
            match handle
                .events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) if predicate(&event) => return event,
                Ok(_) => {}
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for live-file event")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("live-file event channel disconnected")
                }
            }
        }
    }

    #[test]
    fn worker_performs_all_content_work_off_the_caller_thread() {
        let mut fixture = Fixture::new();
        let repo = fixture.add_repo("repo", &[("src/main.rs", "fn main() {}\n")]);
        let mtime = mtime_ns(&repo.root_path.join("src/main.rs"));
        let request = LiveFileRequest::new(repo, "src/main.rs", 1, mtime)
            .with_db_identity(11, 12)
            .with_generations(1, 0);
        let service = LiveFileService::new(Config::default()).expect("service");
        let handle = LiveFileWorker::spawn(service).expect("spawn worker");

        assert_ne!(
            handle.worker_thread_id(),
            thread::current().id(),
            "worker must own a dedicated thread"
        );
        handle
            .client()
            .submit(request)
            .expect("submit hydration request");
        let event = recv_until(&handle, |event| event.kind() == "ready");
        assert_eq!(event.worker_thread(), Some(handle.worker_thread_id()));
        assert_eq!(event.file_id(), Some(1));
        let file = event.file().expect("ready file");
        assert_eq!(file.text(), "fn main() {}\n");
        assert_eq!(
            file.symbols.first().map(|symbol| symbol.name.as_str()),
            Some("main")
        );
        handle.shutdown();
    }

    #[test]
    fn config_generation_bump_purges_and_blocks_extra_ignored_file() {
        let mut fixture = Fixture::new();
        let repo = fixture.add_repo("repo", &[("src/ignored.rs", "fn hidden() {}\n")]);
        let mtime = mtime_ns(&repo.root_path.join("src/ignored.rs"));
        let service = LiveFileService::new(Config::default()).expect("service");
        let handle = LiveFileWorker::spawn(service).expect("spawn worker");

        let initial = LiveFileRequest::new(repo.clone(), "src/ignored.rs", 5, mtime)
            .with_db_identity(21, 22)
            .with_generations(4, 0);
        handle
            .client()
            .submit(initial)
            .expect("submit initial hydration");
        recv_until(&handle, |event| event.kind() == "ready");

        let config = Config {
            extra_ignore_globs: vec!["src/ignored.rs".to_owned()],
            ..Config::default()
        };
        let policy = Policy::new(&config).expect("policy");
        handle
            .apply_config_update(1, config, policy)
            .expect("apply config update");

        let updated = LiveFileRequest::new(repo, "src/ignored.rs", 5, mtime)
            .with_db_identity(21, 22)
            .with_generations(4, 1);
        handle
            .client()
            .submit(updated)
            .expect("submit post-config hydration");
        let event = recv_until(&handle, |event| event.kind() == "blocked");
        assert_eq!(
            event.block().map(|block| block.reason),
            Some(BlockReason::ExtraIgnored)
        );
        handle.shutdown();
    }

    #[test]
    fn duplicate_pending_requests_are_coalesced() {
        let (request_tx, request_rx) = bounded(8);
        let pending = Arc::new(Mutex::new(HashSet::new()));
        let client = LiveFileClient {
            requests: request_tx,
            pending: Arc::clone(&pending),
        };
        let mut fixture = Fixture::new();
        let repo = fixture.add_repo("repo", &[("src/main.rs", "fn main() {}\n")]);
        let request = LiveFileRequest::new(repo, "src/main.rs", 9, 0)
            .with_db_identity(1, 2)
            .with_generations(7, 0);
        client.submit(request.clone()).expect("first submit");
        client.submit(request.clone()).expect("duplicate submit");
        assert_eq!(client.pending_len(), 1);
        assert_eq!(request_rx.len(), 1);
        let received = request_rx.recv().expect("queued request");
        lock_pending(&pending).remove(&pending_key(&received));
        client
            .submit(request.clone())
            .expect("re-submit after start");
        assert_eq!(request_rx.len(), 1);

        let with_other_ticks = request.with_match_lines([2, 3]);
        client
            .submit(with_other_ticks)
            .expect("distinct tick set must not coalesce");
        assert_eq!(client.pending_len(), 2);
    }

    #[test]
    fn hydration_map_transitions_loading_ready_blocked_and_purges_by_epoch() {
        let mut map = HydrationMap::new();
        assert_eq!(map.entry_cap(), DEFAULT_HYDRATION_ENTRY_CAP);
        assert_eq!(map.byte_cap(), DEFAULT_HYDRATION_BYTE_CAP);
        assert!(map.advance_freshness_epoch(3));

        map.mark_loading(3, 1);
        assert!(map.get(3, 1).is_some_and(HydrationState::is_loading));

        map.install_ready(3, 1, test_file(1, "fn main() {}\n"));
        assert!(map.get(3, 1).is_some_and(HydrationState::is_ready));

        map.install_blocked(
            3,
            1,
            LiveFileBlock::new(BlockReason::SecretExcluded, "nope"),
        );
        assert!(map.get(3, 1).is_some_and(HydrationState::is_blocked));

        assert!(map.advance_freshness_epoch(4));
        assert!(map.is_empty());
        assert!(map.get(3, 1).is_none());

        map.install_ready(4, 2, test_file(2, "fn other() {}\n"));
        assert!(map.advance_config_generation(2));
        assert!(map.is_empty());
    }

    #[test]
    fn stale_events_are_discarded_by_epoch_and_generation() {
        let mut map = HydrationMap::new();
        map.advance_freshness_epoch(5);
        map.advance_config_generation(2);

        let mut stale_epoch = ready_event(1, "fn main() {}\n");
        if let LiveFileEvent::Ready {
            freshness_epoch, ..
        } = &mut stale_epoch
        {
            *freshness_epoch = 4;
        }
        assert!(!map.install_event(&stale_epoch));
        assert!(map.is_empty());

        let stale_generation = LiveFileEvent::Ready {
            file_id: 1,
            freshness_epoch: 5,
            config_generation: 1,
            file: test_file(1, "fn main() {}\n"),
            worker_thread: thread::current().id(),
        };
        assert!(!map.install_event(&stale_generation));
        assert!(map.is_empty());

        let current = LiveFileEvent::Ready {
            file_id: 1,
            freshness_epoch: 5,
            config_generation: 2,
            file: Arc::new(HydratedFile {
                freshness_epoch: 5,
                config_generation: 2,
                ..(*test_file(1, "fn main() {}\n")).clone()
            }),
            worker_thread: thread::current().id(),
        };
        assert!(map.install_event(&current));
        assert!(map.get(5, 1).is_some_and(HydrationState::is_ready));
    }

    #[test]
    fn ft52_thousands_of_hydrations_never_exceed_map_caps() {
        let mut map = HydrationMap::new();
        let mut max_entries = 0usize;
        let mut max_bytes = 0usize;
        for file_id in 0..5_000 {
            let content = format!("fn function_{file_id}() {{ let value = {file_id}; }}\n");
            map.install_ready(9, file_id, test_file(file_id, &content));
            max_entries = max_entries.max(map.len());
            max_bytes = max_bytes.max(map.estimated_bytes());
            assert!(
                map.len() <= DEFAULT_HYDRATION_ENTRY_CAP,
                "hydration map grew to {} entries",
                map.len()
            );
            assert!(
                map.estimated_bytes() <= DEFAULT_HYDRATION_BYTE_CAP,
                "hydration map grew to {} bytes",
                map.estimated_bytes()
            );
        }
        assert_eq!(max_entries, DEFAULT_HYDRATION_ENTRY_CAP);
        assert!(max_bytes <= DEFAULT_HYDRATION_BYTE_CAP);
        assert_eq!(map.len(), DEFAULT_HYDRATION_ENTRY_CAP);
    }

    #[test]
    fn ft52_large_900k_hydrations_respect_ui_byte_cap() {
        let content = "a".repeat(900 * 1024);
        let mut map = HydrationMap::new();
        for file_id in 0..200 {
            map.install_ready(9, file_id, test_file(file_id, &content));
            assert!(map.len() <= DEFAULT_HYDRATION_ENTRY_CAP);
            assert!(
                map.estimated_bytes() <= DEFAULT_HYDRATION_BYTE_CAP,
                "hydration map grew to {} bytes",
                map.estimated_bytes()
            );
        }
        assert!(
            map.len() <= 9,
            "900 KiB entries must be byte-bound, not entry-bound"
        );
    }

    #[test]
    fn hydration_map_byte_cap_evicts_lru_and_respects_access_order() {
        let mut map = HydrationMap::with_limits(128, 200 * 1024);
        for file_id in 0..100 {
            map.install_ready(1, file_id, test_file(file_id, &"a".repeat(4 * 1024)));
        }
        assert!(map.estimated_bytes() <= 200 * 1024);
        assert!(map.len() < 100);
        assert!(!map.get(1, 0).is_some());

        let mut small = HydrationMap::with_limits(2, 8 * 1024 * 1024);
        small.install_ready(1, 0, test_file(0, "a"));
        small.install_ready(1, 1, test_file(1, "b"));
        assert!(small.get(1, 0).is_some(), "touch file 0");
        small.install_ready(1, 2, test_file(2, "c"));
        assert!(small.get(1, 0).is_some(), "recently used entry was evicted");
        assert!(
            small.get(1, 1).is_none(),
            "least recently used entry survived"
        );
    }

    #[test]
    fn viewport_gc_removes_offscreen_entries() {
        let mut map = HydrationMap::new();
        for file_id in 0..10 {
            map.mark_loading(1, file_id);
        }
        let visible: HashSet<i64> = [2, 4, 6].into_iter().collect();
        map.retain_visible(&visible);
        assert_eq!(map.len(), 3);
        for file_id in 0..10 {
            assert_eq!(map.contains(1, file_id), visible.contains(&file_id));
        }
    }
}
