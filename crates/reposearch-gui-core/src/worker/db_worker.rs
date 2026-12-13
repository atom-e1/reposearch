//! Unified database worker: single read-only connection ownership, race-free
//! search cancellation, backpressure, and integrated freshness polling
//! (SPEC D-04/D-05/D-08, STORIES S-05 and S-06).
//!
//! # One connection, one owner
//!
//! [`DbWorker`] exclusively owns `Option<Db>`, opened through
//! [`Db::open_ro_gui`]. Search requests and freshness probes are serviced by
//! the same thread in one event loop, so the GUI can never observe two
//! independent SQLite snapshots (and never pins a search connection to an
//! unlinked database inode after an atomic index replacement).
//!
//! # Race-free cancellation
//!
//! A single `Arc<Mutex<InterruptState>>` carries the SQLite
//! [`InterruptHandle`], the newest admitted generation, and the generation
//! currently executing (if any). There is deliberately **no** separate
//! `AtomicBool`.
//!
//! * [`SearchClient::submit`] advances `latest_gen`, atomically replaces the
//!   superseded unread item in the `crossbeam_channel::bounded(1)` latest-wins
//!   channel, and only calls `interrupt()` when the in-flight generation is
//!   strictly older than the submitted generation, all while holding the state
//!   lock.
//! * After dequeuing a request, the worker rechecks `query_gen < latest_gen`
//!   under the same lock before touching SQLite, then marks
//!   `in_flight_gen = Some(query_gen)` with an RAII guard that clears it on
//!   return, error, cancellation, or panic.
//!
//! Because both paths use the exact same mutex, a submitter can never
//! interrupt its own latest query, and a submitter can never interrupt the
//! freshness monitor: freshness is probed only while `in_flight_gen == None`.
//!
//! # Adaptive debounce
//!
//! [`debounce_delay`] implements D-05's 0 ms/35 ms policy using the existing
//! sound-prefilter classifier: FTS searches and sound literal/regex searches
//! submit immediately; broad fallback queries wait briefly on the caller side.
//!
//! # Results
//!
//! Every request and result carries `(query_gen, freshness_epoch)`.
//! [`SearchResultReducer`] is the small UI-side reducer that installs only the
//! latest generation under the current freshness epoch; stale out-of-order
//! responses and responses from an older index epoch are discarded.
//! `SQLITE_INTERRUPT` is treated as a benign cancellation: no error event is
//! emitted and the worker immediately services the newest queued request.

use std::{
    any::Any,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crossbeam_channel::{after, bounded, unbounded, Receiver, Sender, TrySendError};
use reposearch::{
    db::Db,
    search::{self, GuiSearchResponse, SearchError, SearchMode},
};
use rusqlite::{ErrorCode, InterruptHandle};
use thiserror::Error;

use crate::{
    catalog::CatalogSnapshot,
    worker::freshness::{
        FreshnessEvent, FreshnessMonitor, DEFAULT_FOCUSED_POLL_INTERVAL,
        DEFAULT_UNFOCUSED_POLL_INTERVAL,
    },
};

/// Debounce applied to FTS and sound literal/regex queries (D-05).
pub const SOUND_QUERY_DEBOUNCE: Duration = Duration::from_millis(0);

/// Micro-debounce applied to broad fallback queries.
pub const BROAD_QUERY_DEBOUNCE: Duration = Duration::from_millis(35);

/// Minimum configured poll interval. Zero-length intervals would otherwise
/// spin the worker loop.
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// Shared, mutex-protected cancellation state (D-05).
pub type SharedInterruptState = Arc<Mutex<InterruptState>>;

/// Unified cancellation/admission state shared by [`SearchClient`] and
/// [`DbWorker`].
///
/// The struct intentionally has exactly three pieces of production state:
/// the SQLite interrupt handle, the newest admitted generation, and the
/// generation currently executing. Both callers take the *same* mutex for
/// admission, in-flight transition, and interrupt decisions, which is what
/// eliminates the dequeue-to-execution race described in SPEC D-05.
pub struct InterruptState {
    handle: Option<InterruptHandle>,
    latest_gen: u64,
    in_flight_gen: Option<u64>,
    #[cfg(test)]
    interrupt_observations: Vec<(u64, u64)>,
}

impl InterruptState {
    pub(crate) fn new() -> Self {
        Self {
            handle: None,
            latest_gen: 0,
            in_flight_gen: None,
            #[cfg(test)]
            interrupt_observations: Vec::new(),
        }
    }

    /// Newest generation admitted by [`SearchClient::submit`].
    pub fn latest_gen(&self) -> u64 {
        self.latest_gen
    }

    /// Generation currently executing a SQLite search, if any.
    pub fn in_flight_gen(&self) -> Option<u64> {
        self.in_flight_gen
    }

    /// True when an interrupt handle can currently be issued.
    pub fn has_handle(&self) -> bool {
        self.handle.is_some()
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.in_flight_gen.is_none()
    }

    pub(crate) fn install_handle(&mut self, handle: InterruptHandle) {
        self.handle = Some(handle);
    }

    pub(crate) fn clear_handle(&mut self) {
        self.handle = None;
    }

    fn interrupt_if_strictly_older(&mut self, requested_gen: u64) -> bool {
        let Some(in_flight_gen) = self.in_flight_gen else {
            return false;
        };
        if in_flight_gen >= requested_gen {
            return false;
        }
        let Some(handle) = self.handle.as_ref() else {
            return false;
        };
        handle.interrupt();
        #[cfg(test)]
        self.interrupt_observations
            .push((in_flight_gen, requested_gen));
        true
    }
}

/// Acquires the shared interrupt state, recovering from a poisoned mutex.
///
/// The state contains no partially-initialized invariants that a panic could
/// leave unsafe: after a panic the RAII in-flight guard has already cleared
/// `in_flight_gen`, and a missing/extra handle is repaired by the freshness
/// monitor on its next transition.
pub(crate) fn lock_interrupt_state(
    state: &Mutex<InterruptState>,
) -> MutexGuard<'_, InterruptState> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// RAII guard that clears `in_flight_gen` under the shared lock.
struct InFlightGuard {
    state: SharedInterruptState,
    generation: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut state = lock_interrupt_state(&self.state);
        if state.in_flight_gen == Some(self.generation) {
            state.in_flight_gen = None;
        }
    }
}

/// Atomically rechecks admission and transitions to in-flight.
///
/// Returns `None` when a newer request was admitted between the channel
/// dequeue and this call; the stale request must be dropped without touching
/// SQLite. On success the returned guard clears `in_flight_gen` when dropped.
fn begin_in_flight(state: &SharedInterruptState, generation: u64) -> Option<InFlightGuard> {
    let mut guard_state = lock_interrupt_state(state);
    if generation < guard_state.latest_gen {
        return None;
    }
    guard_state.in_flight_gen = Some(generation);
    drop(guard_state);
    Some(InFlightGuard {
        state: Arc::clone(state),
        generation,
    })
}

/// One debounced search submission tagged with both generations (D-05).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchRequest {
    /// Monotonically increasing query generation.
    pub query_gen: u64,
    /// Freshness epoch the query was authored under.
    pub freshness_epoch: u64,
    /// The underlying search request.
    pub request: reposearch::search::SearchRequest,
}

impl SearchRequest {
    /// Wraps `request` with its query generation and freshness epoch.
    pub fn new(
        query_gen: u64,
        freshness_epoch: u64,
        request: reposearch::search::SearchRequest,
    ) -> Self {
        Self {
            query_gen,
            freshness_epoch,
            request,
        }
    }
}

/// Structured search failure emitted by the worker.
#[derive(Debug, Error)]
pub enum SearchWorkerError {
    /// The search core rejected or failed the query.
    #[error("{0}")]
    Search(#[from] SearchError),

    /// No usable read-only database is currently open.
    #[error("index database is unavailable (missing, replaced, or not initialized)")]
    DatabaseUnavailable,

    /// The search closure panicked. The worker remains alive and the RAII
    /// in-flight guard has already cleared `in_flight_gen`; the UI may retry
    /// the query or restart the worker.
    #[error("search worker panicked: {message}")]
    Panicked {
        /// Captured panic message.
        message: String,
    },
}

/// Terminal outcome of one search generation.
#[derive(Debug)]
pub enum SearchOutcome {
    /// The query completed; the GUI response preserves `truncated`, `warning`,
    /// and `limit_reached` exactly as `execute_for_gui` produced them.
    Results(GuiSearchResponse),
    /// The query was empty, so the UI should clear hits/treemap/selection/
    /// preview without any SQLite work (FT-05).
    Cleared,
    /// The query failed in a structured, non-fatal way.
    Failed(SearchWorkerError),
}

impl SearchOutcome {
    /// Completed GUI response, if any.
    pub fn results(&self) -> Option<&GuiSearchResponse> {
        match self {
            Self::Results(response) => Some(response),
            _ => None,
        }
    }

    /// Structured failure, if any.
    pub fn error(&self) -> Option<&SearchWorkerError> {
        match self {
            Self::Failed(error) => Some(error),
            _ => None,
        }
    }
}

/// One search result, tagged with both generations (D-05).
#[derive(Debug)]
pub struct SearchResultEvent {
    /// Generation copied from the request.
    pub query_gen: u64,
    /// Freshness epoch copied from the request.
    pub freshness_epoch: u64,
    /// Result or structured failure.
    pub outcome: SearchOutcome,
    /// Worker-measured execution duration (excluding debounce and queueing).
    pub elapsed: Duration,
}

impl SearchResultEvent {
    /// Completed GUI response, if any.
    pub fn results(&self) -> Option<&GuiSearchResponse> {
        self.outcome.results()
    }

    /// Structured failure, if any.
    pub fn error(&self) -> Option<&SearchWorkerError> {
        self.outcome.error()
    }
}

/// Submission failure for [`SearchClient::submit`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    /// The worker thread has shut down and its request channel is disconnected.
    #[error("search worker has shut down")]
    Shutdown,

    /// The bounded latest-wins channel was unexpectedly full.
    #[error("search request channel is unexpectedly full")]
    Full,
}

/// Latest-wins search submission handle.
#[derive(Clone)]
pub struct SearchClient {
    requests: Sender<SearchRequest>,
    drain: Receiver<SearchRequest>,
    state: SharedInterruptState,
}

impl SearchClient {
    /// Adds a request to the bounded(1) latest-wins channel.
    ///
    /// The entire admission sequence runs under the shared state lock:
    /// advance `latest_gen`, replace any unread request, then interrupt only a
    /// strictly older in-flight generation. This is the atomic handoff that
    /// makes it impossible for a submitter to interrupt its own latest query
    /// or to land an interrupt on a freshness probe.
    pub fn submit(&self, request: SearchRequest) -> Result<(), SubmitError> {
        let requested_gen = request.query_gen;
        let mut state = lock_interrupt_state(&self.state);

        state.latest_gen = state.latest_gen.max(requested_gen);
        while self.drain.try_recv().is_ok() {}

        let mut pending = request;
        loop {
            match self.requests.try_send(pending) {
                Ok(()) => break,
                Err(TrySendError::Full(returned)) => {
                    // The channel is capacity one and submissions are
                    // serialized by the state lock; drain the superseded item
                    // and retry so a latest-wins replacement is never lost.
                    let _ = self.drain.try_recv();
                    pending = returned;
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(SubmitError::Shutdown);
                }
            }
        }

        state.interrupt_if_strictly_older(requested_gen);
        Ok(())
    }

    /// Newest admitted generation.
    pub fn latest_gen(&self) -> u64 {
        lock_interrupt_state(&self.state).latest_gen
    }

    /// Generation currently executing, if any.
    pub fn in_flight_gen(&self) -> Option<u64> {
        lock_interrupt_state(&self.state).in_flight_gen
    }

    /// True when a SQLite interrupt handle is installed.
    pub fn has_interrupt_handle(&self) -> bool {
        lock_interrupt_state(&self.state).has_handle()
    }

    /// Test-only history of `(in_flight_gen, requested_gen)` interrupt calls.
    #[cfg(test)]
    pub(crate) fn interrupt_observations(&self) -> Vec<(u64, u64)> {
        lock_interrupt_state(&self.state)
            .interrupt_observations
            .clone()
    }
}

/// Adaptive debounce delay for one request (D-05).
///
/// FTS queries submit immediately. Literal queries of at least three
/// characters submit immediately (the trigram plan is sound). Regex queries
/// submit immediately only when [`search::regex_search::is_sound_prefiltered`]
/// certifies the pattern; 1–2 character literals and literal-free regexes use
/// the 35 ms broad-query micro-debounce.
pub fn debounce_delay(request: &reposearch::search::SearchRequest) -> Duration {
    match request.mode {
        SearchMode::Fts => SOUND_QUERY_DEBOUNCE,
        SearchMode::Literal => {
            if request.query.chars().count() >= 3 {
                SOUND_QUERY_DEBOUNCE
            } else {
                BROAD_QUERY_DEBOUNCE
            }
        }
        SearchMode::Regex => {
            if request.query.chars().count() >= 3
                && search::regex_search::is_sound_prefiltered(&request.query)
            {
                SOUND_QUERY_DEBOUNCE
            } else {
                BROAD_QUERY_DEBOUNCE
            }
        }
    }
}

/// Worker loop tuning.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Whether the window starts focused.
    pub focused: bool,
    /// Freshness poll interval while focused (D-08 default 750 ms).
    pub focused_poll_interval: Duration,
    /// Freshness poll interval while unfocused (D-08 default 5 s).
    pub unfocused_poll_interval: Duration,
    /// Start with freshness polling paused.
    pub paused: bool,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            focused: true,
            focused_poll_interval: DEFAULT_FOCUSED_POLL_INTERVAL,
            unfocused_poll_interval: DEFAULT_UNFOCUSED_POLL_INTERVAL,
            paused: false,
        }
    }
}

/// Thread-spawn failure for [`DbWorker::spawn`].
#[derive(Debug, Error)]
pub enum WorkerSpawnError {
    /// The operating system refused to create the worker thread.
    #[error("could not spawn database worker thread: {0}")]
    Spawn(#[from] std::io::Error),
}

/// UI-side reducer that installs only the newest generation under the current
/// freshness epoch (D-05, FT-07/FT-08).
///
/// Failed queries record `last_error` but leave the previously installed
/// results untouched, so invalid regex/glob input never erases the last good
/// result set (FT-03).
#[derive(Debug, Default)]
pub struct SearchResultReducer {
    latest_query_gen: u64,
    freshness_epoch: u64,
    installed: Option<SearchResultEvent>,
    last_error: Option<String>,
}

impl SearchResultReducer {
    /// Creates an empty reducer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a newly submitted request.
    pub fn note_submitted(&mut self, request: &SearchRequest) {
        self.latest_query_gen = self.latest_query_gen.max(request.query_gen);
        self.freshness_epoch = self.freshness_epoch.max(request.freshness_epoch);
    }

    /// Advances the freshness epoch, invalidating in-flight responses.
    pub fn advance_freshness_epoch(&mut self, freshness_epoch: u64) {
        self.freshness_epoch = self.freshness_epoch.max(freshness_epoch);
    }

    /// Installs `event` only when it is the latest generation for the current
    /// freshness epoch. Returns whether the event was current.
    pub fn accept(&mut self, event: SearchResultEvent) -> bool {
        if event.query_gen != self.latest_query_gen || event.freshness_epoch != self.freshness_epoch
        {
            return false;
        }
        match &event.outcome {
            SearchOutcome::Results(_) | SearchOutcome::Cleared => {
                self.installed = Some(event);
                self.last_error = None;
            }
            SearchOutcome::Failed(error) => {
                self.last_error = Some(error.to_string());
            }
        }
        true
    }

    /// Latest submitted generation.
    pub fn latest_query_gen(&self) -> u64 {
        self.latest_query_gen
    }

    /// Current freshness epoch used for admission.
    pub fn freshness_epoch(&self) -> u64 {
        self.freshness_epoch
    }

    /// Installed result event, if any.
    pub fn installed(&self) -> Option<&SearchResultEvent> {
        self.installed.as_ref()
    }

    /// Installed generation, if any.
    pub fn installed_query_gen(&self) -> Option<u64> {
        self.installed.as_ref().map(|event| event.query_gen)
    }

    /// Most recent structured failure, if the latest accepted event failed.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
}

enum WorkerCommand {
    SetFocused(bool),
    Pause,
    Resume,
    Repoll,
    Shutdown,
}

enum ExecutionOutcome {
    Completed(SearchOutcome),
    Cancelled,
}

/// Handle to one running [`DbWorker`].
pub struct DbWorkerHandle {
    client: SearchClient,
    control: Sender<WorkerCommand>,
    search_events: Receiver<SearchResultEvent>,
    freshness_events: Receiver<FreshnessEvent>,
    join: Option<JoinHandle<()>>,
}

impl DbWorkerHandle {
    /// Search submission handle.
    pub fn client(&self) -> &SearchClient {
        &self.client
    }

    /// Receives search results in execution order.
    pub fn search_events(&self) -> &Receiver<SearchResultEvent> {
        &self.search_events
    }

    /// Receives freshness/state events.
    pub fn freshness_events(&self) -> &Receiver<FreshnessEvent> {
        &self.freshness_events
    }

    /// Changes the focused/unfocused poll cadence.
    pub fn set_focused(&self, focused: bool) -> Result<(), SubmitError> {
        self.control
            .send(WorkerCommand::SetFocused(focused))
            .map_err(|_| SubmitError::Shutdown)
    }

    /// Pauses freshness polling. Searches continue.
    pub fn pause(&self) -> Result<(), SubmitError> {
        self.control
            .send(WorkerCommand::Pause)
            .map_err(|_| SubmitError::Shutdown)
    }

    /// Resumes freshness polling and requests an immediate probe.
    pub fn resume(&self) -> Result<(), SubmitError> {
        self.control
            .send(WorkerCommand::Resume)
            .map_err(|_| SubmitError::Shutdown)
    }

    /// Requests an immediate freshness probe.
    pub fn repoll(&self) -> Result<(), SubmitError> {
        self.control
            .send(WorkerCommand::Repoll)
            .map_err(|_| SubmitError::Shutdown)
    }

    /// Asks the worker to stop and waits for it to drop its connection.
    pub fn shutdown(mut self) {
        let _ = self.control.send(WorkerCommand::Shutdown);
        self.join_worker();
    }

    fn join_worker(&mut self) {
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for DbWorkerHandle {
    fn drop(&mut self) {
        let _ = self.control.send(WorkerCommand::Shutdown);
        self.join_worker();
    }
}

pub struct DbWorker {
    requests: Receiver<SearchRequest>,
    interrupt_state: SharedInterruptState,
    control: Receiver<WorkerCommand>,
    search_events: Sender<SearchResultEvent>,
    freshness_events: Sender<FreshnessEvent>,
    monitor: FreshnessMonitor,
    db: Option<Db>,
    catalog: CatalogSnapshot,
    focused: bool,
    focused_poll_interval: Duration,
    unfocused_poll_interval: Duration,
    paused: bool,
    test_hooks: WorkerTestHooks,
}

impl DbWorker {
    /// Spawns the unified database worker.
    pub fn spawn(
        data_dir: impl Into<PathBuf>,
        config: WorkerConfig,
    ) -> Result<DbWorkerHandle, WorkerSpawnError> {
        Self::spawn_inner(data_dir.into(), config, WorkerTestHooks::default())
    }

    #[cfg(test)]
    pub(crate) fn spawn_with_hooks(
        data_dir: impl Into<PathBuf>,
        config: WorkerConfig,
        test_hooks: WorkerTestHooks,
    ) -> Result<DbWorkerHandle, WorkerSpawnError> {
        Self::spawn_inner(data_dir.into(), config, test_hooks)
    }

    fn spawn_inner(
        data_dir: PathBuf,
        config: WorkerConfig,
        test_hooks: WorkerTestHooks,
    ) -> Result<DbWorkerHandle, WorkerSpawnError> {
        let (request_tx, request_rx) = bounded(1);
        let (control_tx, control_rx) = unbounded();
        let (search_tx, search_rx) = unbounded();
        let (freshness_tx, freshness_rx) = unbounded();
        let interrupt_state = Arc::new(Mutex::new(InterruptState::new()));

        let client = SearchClient {
            requests: request_tx,
            drain: request_rx.clone(),
            state: Arc::clone(&interrupt_state),
        };
        let focused = config.focused;
        let focused_poll_interval = config.focused_poll_interval.max(MIN_POLL_INTERVAL);
        let unfocused_poll_interval = config.unfocused_poll_interval.max(MIN_POLL_INTERVAL);
        let paused = config.paused;

        let join = thread::Builder::new()
            .name("reposearch-db-worker".to_owned())
            .spawn(move || {
                let worker = DbWorker {
                    requests: request_rx,
                    interrupt_state,
                    control: control_rx,
                    search_events: search_tx,
                    freshness_events: freshness_tx,
                    monitor: FreshnessMonitor::new(&data_dir),
                    db: None,
                    catalog: CatalogSnapshot::empty(),
                    focused,
                    focused_poll_interval,
                    unfocused_poll_interval,
                    paused,
                    test_hooks,
                };
                worker.run();
            })?;

        Ok(DbWorkerHandle {
            client,
            control: control_tx,
            search_events: search_rx,
            freshness_events: freshness_rx,
            join: Some(join),
        })
    }

    fn run(mut self) {
        let mut next_poll = Instant::now();

        loop {
            if !self.paused && self.requests.is_empty() && Instant::now() >= next_poll {
                self.poll_freshness();
                next_poll = Instant::now() + self.poll_interval();
                continue;
            }

            let wait = if self.paused {
                Duration::from_secs(3600)
            } else {
                next_poll.saturating_duration_since(Instant::now())
            };

            crossbeam_channel::select! {
                recv(self.requests) -> message => {
                    match message {
                        Ok(request) => self.handle_search(request),
                        Err(_) => {
                            // All clients dropped: disable this branch instead
                            // of spinning on a disconnected receiver.
                            self.requests = crossbeam_channel::never();
                        }
                    }
                }
                recv(self.control) -> message => {
                    match message {
                        Ok(command) => {
                            if !self.handle_control(command, &mut next_poll) {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                recv(after(wait)) -> _ => {}
            }
        }

        self.shutdown_state();
    }

    fn poll_interval(&self) -> Duration {
        if self.focused {
            self.focused_poll_interval
        } else {
            self.unfocused_poll_interval
        }
    }

    fn poll_freshness(&mut self) {
        {
            let state = lock_interrupt_state(&self.interrupt_state);
            if !state.is_idle() {
                return;
            }
        }

        #[cfg(test)]
        let events = match self.test_hooks.freshness_gate.clone() {
            Some(gate) => self.monitor.probe_with_test_hook(
                &mut self.db,
                &mut self.catalog,
                &self.interrupt_state,
                &|| gate.enter(),
            ),
            None => self
                .monitor
                .probe(&mut self.db, &mut self.catalog, &self.interrupt_state),
        };

        #[cfg(not(test))]
        let events = self
            .monitor
            .probe(&mut self.db, &mut self.catalog, &self.interrupt_state);

        for event in events {
            let _ = self.freshness_events.send(event);
        }
    }

    fn handle_control(&mut self, command: WorkerCommand, next_poll: &mut Instant) -> bool {
        match command {
            WorkerCommand::SetFocused(focused) => {
                self.focused = focused;
                *next_poll = Instant::now();
            }
            WorkerCommand::Pause => self.paused = true,
            WorkerCommand::Resume => {
                self.paused = false;
                *next_poll = Instant::now();
            }
            WorkerCommand::Repoll => *next_poll = Instant::now(),
            WorkerCommand::Shutdown => return false,
        }
        true
    }

    fn handle_search(&mut self, request: SearchRequest) {
        self.test_hooks.on_dequeue(request.query_gen);

        let Some(in_flight_guard) = begin_in_flight(&self.interrupt_state, request.query_gen)
        else {
            // A newer request was admitted during the dequeue window. Skip
            // before touching SQLite; the worker will dequeue the newer item.
            return;
        };

        let started = Instant::now();
        let outcome = self.execute_request(&request);
        let elapsed = started.elapsed();
        drop(in_flight_guard);

        let latest_gen = lock_interrupt_state(&self.interrupt_state).latest_gen;
        if request.query_gen < latest_gen {
            // Superseded while executing; only the final generation may be
            // installed by the UI.
            return;
        }

        match outcome {
            ExecutionOutcome::Cancelled => {}
            ExecutionOutcome::Completed(outcome) => {
                let _ = self.search_events.send(SearchResultEvent {
                    query_gen: request.query_gen,
                    freshness_epoch: request.freshness_epoch,
                    outcome,
                    elapsed,
                });
            }
        }
    }

    fn execute_request(&self, request: &SearchRequest) -> ExecutionOutcome {
        if request.request.query.trim().is_empty() {
            return ExecutionOutcome::Completed(SearchOutcome::Cleared);
        }

        let Some(db) = self.db.as_ref() else {
            return ExecutionOutcome::Completed(SearchOutcome::Failed(
                SearchWorkerError::DatabaseUnavailable,
            ));
        };

        self.test_hooks.on_execute(request.query_gen);

        #[cfg(test)]
        let panic_on_gen = self.test_hooks.panic_on_gen;
        #[cfg(test)]
        let interrupt_on_gen = self.test_hooks.interrupt_on_gen;

        let executed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            if panic_on_gen == Some(request.query_gen) {
                panic!("injected search worker panic");
            }
            #[cfg(test)]
            if interrupt_on_gen == Some(request.query_gen) {
                return Err(interrupted_search_error());
            }
            search::execute_for_gui(db.conn(), &request.request)
        }));

        match executed {
            Ok(Ok(response)) => ExecutionOutcome::Completed(SearchOutcome::Results(response)),
            Ok(Err(error)) if is_benign_cancellation(&error) => ExecutionOutcome::Cancelled,
            Ok(Err(error)) => {
                ExecutionOutcome::Completed(SearchOutcome::Failed(SearchWorkerError::Search(error)))
            }
            Err(payload) => {
                ExecutionOutcome::Completed(SearchOutcome::Failed(SearchWorkerError::Panicked {
                    message: panic_message(payload),
                }))
            }
        }
    }

    fn shutdown_state(&mut self) {
        {
            let mut state = lock_interrupt_state(&self.interrupt_state);
            state.clear_handle();
            state.in_flight_gen = None;
        }
        if let Some(db) = self.db.take() {
            drop(db);
        }
    }
}

fn is_benign_cancellation(error: &SearchError) -> bool {
    matches!(
        error,
        SearchError::Database(inner)
            if matches!(
                inner,
                rusqlite::Error::SqliteFailure(code, _)
                    if code.code == ErrorCode::OperationInterrupted
            )
    )
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

#[cfg(test)]
fn interrupted_search_error() -> SearchError {
    SearchError::Database(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_INTERRUPT),
        Some("interrupted".to_owned()),
    ))
}

/// Test-only synchronization gate used for deterministic dequeue/freshness
/// boundary tests. Production builds compile this to a no-op hook.
#[cfg(test)]
pub(crate) struct TestGate {
    armed: Mutex<bool>,
    entered: (Sender<()>, Receiver<()>),
    release: (Sender<()>, Receiver<()>),
}

#[cfg(test)]
impl TestGate {
    pub(crate) fn new(armed: bool) -> Arc<Self> {
        let (entered_tx, entered_rx) = unbounded();
        let (release_tx, release_rx) = unbounded();
        Arc::new(Self {
            armed: Mutex::new(armed),
            entered: (entered_tx, entered_rx),
            release: (release_tx, release_rx),
        })
    }

    pub(crate) fn arm(&self) {
        *self.armed.lock().unwrap_or_else(PoisonError::into_inner) = true;
    }

    pub(crate) fn wait_entered(&self) -> bool {
        self.entered.1.recv_timeout(Duration::from_secs(5)).is_ok()
    }

    pub(crate) fn release(&self) {
        let _ = self.release.0.send(());
    }

    pub(crate) fn enter(&self) {
        let was_armed = {
            let mut armed = self.armed.lock().unwrap_or_else(PoisonError::into_inner);
            let was_armed = *armed;
            *armed = false;
            was_armed
        };
        if !was_armed {
            return;
        }
        let _ = self.entered.0.send(());
        let _ = self.release.1.recv_timeout(Duration::from_secs(5));
    }
}

/// Test-only worker hooks. The type exists in production as a zero-sized
/// no-op so the worker code has a single code path.
#[derive(Clone, Default)]
pub(crate) struct WorkerTestHooks {
    #[cfg(test)]
    pub(crate) dequeue_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    pub(crate) freshness_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    pub(crate) executed_generations: Option<Arc<Mutex<Vec<u64>>>>,
    #[cfg(test)]
    pub(crate) panic_on_gen: Option<u64>,
    #[cfg(test)]
    pub(crate) interrupt_on_gen: Option<u64>,
}

impl WorkerTestHooks {
    fn on_dequeue(&self, _generation: u64) {
        #[cfg(test)]
        if let Some(gate) = &self.dequeue_gate {
            gate.enter();
        }
    }

    fn on_execute(&self, _generation: u64) {
        #[cfg(test)]
        if let Some(executed) = &self.executed_generations {
            executed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(_generation);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        os::unix::fs::PermissionsExt,
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    use crossbeam_channel::RecvTimeoutError;
    use reposearch::{
        config::Config,
        db::{self, Db},
        search::{SearchRequest as CoreSearchRequest, SearchResponse},
    };

    use super::*;
    use crate::worker::{
        freshness::FreshnessEvent,
        test_support::{
            executed_log, submit_and_wait, test_worker_config, wait_freshness, wait_ready, Fixture,
            TestDir,
        },
    };

    fn literal(query_gen: u64, freshness_epoch: u64, query: &str, limit: usize) -> SearchRequest {
        SearchRequest::new(
            query_gen,
            freshness_epoch,
            CoreSearchRequest::new(query, SearchMode::Literal).with_limit(limit),
        )
    }

    fn fts(query_gen: u64, freshness_epoch: u64, query: &str, limit: usize) -> SearchRequest {
        SearchRequest::new(
            query_gen,
            freshness_epoch,
            CoreSearchRequest::new(query, SearchMode::Fts).with_limit(limit),
        )
    }

    fn regex(query_gen: u64, freshness_epoch: u64, query: &str, limit: usize) -> SearchRequest {
        SearchRequest::new(
            query_gen,
            freshness_epoch,
            CoreSearchRequest::new(query, SearchMode::Regex).with_limit(limit),
        )
    }

    fn results(event: &SearchResultEvent) -> &GuiSearchResponse {
        event
            .results()
            .unwrap_or_else(|| panic!("expected results, got {:?}", event.outcome))
    }

    fn recv_search_generation(handle: &DbWorkerHandle, generation: u64) -> SearchResultEvent {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out waiting for search generation {generation}"
            );
            match handle
                .search_events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) if event.query_gen == generation => return event,
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for search generation {generation}")
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("worker search channel disconnected")
                }
            }
        }
    }

    fn wait_until<F>(what: &str, mut predicate: F)
    where
        F: FnMut() -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if predicate() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for {what}");
    }

    fn ready_epoch(handle: &DbWorkerHandle) -> u64 {
        wait_ready(handle)
            .freshness_epoch()
            .expect("ready event carries a freshness epoch")
    }

    /// FT-01: every mode/filter combination matches `search::execute`
    /// coordinate-for-coordinate.
    #[test]
    fn ft01_worker_matches_public_execute_for_all_modes_and_filters() {
        let mut fixture = Fixture::new();
        let alpha = fixture.add_repo(
            "repo-alpha",
            &[
                (
                    "src/alpha.rs",
                    "pub fn alpha_handler() { let alpha_test = 1; }\n",
                ),
                ("src/names.txt", "alpha_test ALPHA_TEST Alpha_Test\n"),
                ("README.md", "# Alpha Test\n"),
            ],
        );
        let beta = fixture.add_repo("repo-beta", &[("lib/code.rs", "alpha_test\n")]);
        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);

        let direct_connection = Db::open_ro(fixture.data_dir()).expect("open direct reader");
        let cases = [
            CoreSearchRequest::new("alpha_test", SearchMode::Fts).with_limit(50),
            CoreSearchRequest::new("alpha_test", SearchMode::Fts)
                .with_limit(50)
                .with_repo_id(alpha.id),
            CoreSearchRequest::new("alpha_test", SearchMode::Fts)
                .with_limit(50)
                .with_repo_id(beta.id),
            CoreSearchRequest::new("alpha_test", SearchMode::Fts)
                .with_limit(50)
                .with_ext("rs"),
            CoreSearchRequest::new("alpha_test", SearchMode::Fts)
                .with_limit(50)
                .with_path("src/*.rs"),
            CoreSearchRequest::new("alpha_test", SearchMode::Literal).with_limit(50),
            CoreSearchRequest::new("alpha_test", SearchMode::Literal)
                .with_limit(50)
                .with_ignore_case(true),
            CoreSearchRequest::new("alpha_[a-z]+", SearchMode::Regex).with_limit(50),
            CoreSearchRequest::new("ALPHA_[A-Z]+", SearchMode::Regex)
                .with_limit(50)
                .with_ignore_case(true),
            CoreSearchRequest::new(r"\d+", SearchMode::Regex).with_limit(50),
            CoreSearchRequest::new("a", SearchMode::Literal).with_limit(50),
        ];

        for (index, core_request) in cases.into_iter().enumerate() {
            let direct = core_request
                .execute(direct_connection.conn())
                .expect("direct execute");
            let event = submit_and_wait(
                &handle,
                SearchRequest::new(index as u64 + 1, epoch, core_request),
            );
            let gui = results(&event);
            assert_eq!(
                gui.response, direct,
                "case {index} must match the public execute coordinates exactly"
            );
            assert!(
                !gui.limit_reached,
                "case {index} has fewer than 50 matches, so the cap must not fire"
            );
        }

        handle.shutdown();
    }

    /// FT-02: the worker preserves the single-pass cap/truncation semantics.
    #[test]
    fn ft02_limit_reached_at_boundaries_and_truncation_preserved() {
        let mut fixture = Fixture::new();
        let exact = fixture.add_repo("repo-exact", &[("exact.txt", "needle needle needle\n")]);
        let over = fixture.add_repo(
            "repo-over",
            &[("over.txt", "needle needle needle needle\n")],
        );
        let exact_500 = fixture.add_repo(
            "repo-exact-500",
            &[("exact500.txt", &"needle ".repeat(500))],
        );
        let over_500 =
            fixture.add_repo("repo-over-500", &[("over500.txt", &"needle ".repeat(501))]);
        let truncated = fixture.add_repo("repo-truncated", &[("trunc.txt", "ab ab\n")]);

        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);
        let direct_connection = Db::open_ro(fixture.data_dir()).expect("open direct reader");

        for (generation, repo, limit, expected) in [
            (1_u64, &exact, 3_usize, false),
            (2, &over, 3, true),
            (3, &exact_500, 500, false),
            (4, &over_500, 500, true),
        ] {
            let core_request = CoreSearchRequest::new("needle", SearchMode::Literal)
                .with_limit(limit)
                .with_repo_id(repo.id);
            let direct = core_request
                .execute(direct_connection.conn())
                .expect("direct execute");
            let event =
                submit_and_wait(&handle, SearchRequest::new(generation, epoch, core_request));
            let gui = results(&event);
            assert_eq!(gui.limit_reached, expected, "repo {} cap flag", repo.name);
            assert_eq!(gui.response.hits.len(), direct.hits.len());
            assert_eq!(gui.response, direct);
        }

        let truncated_request = CoreSearchRequest::new("ab", SearchMode::Literal)
            .with_limit(5)
            .with_repo_id(truncated.id)
            .with_max_fallback_scan_bytes(1);
        let direct = truncated_request
            .execute(direct_connection.conn())
            .expect("direct truncated execute");
        let event = submit_and_wait(&handle, SearchRequest::new(5, epoch, truncated_request));
        let gui = results(&event);
        assert!(gui.response.truncated);
        assert!(gui
            .response
            .warning
            .as_deref()
            .is_some_and(|warning| warning.contains("scan budget")));
        assert_eq!(gui.response, direct);
        assert!(!gui.limit_reached);

        handle.shutdown();
    }

    /// FT-03: structured failures never kill the worker or erase prior results.
    #[test]
    fn ft03_invalid_regex_and_glob_keep_worker_alive_and_previous_results() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle = 1;\n")]);
        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);

        let mut reducer = SearchResultReducer::new();
        let valid = literal(1, epoch, "needle", 10);
        reducer.note_submitted(&valid);
        let first = submit_and_wait(&handle, valid);
        assert!(reducer.accept(first));
        assert_eq!(reducer.installed_query_gen(), Some(1));

        let invalid_regex = regex(2, epoch, "(", 10);
        reducer.note_submitted(&invalid_regex);
        let failed = submit_and_wait(&handle, invalid_regex);
        assert!(matches!(
            failed.error(),
            Some(SearchWorkerError::Search(SearchError::InvalidRegex { .. }))
        ));
        assert!(reducer.accept(failed));
        assert_eq!(
            reducer.installed_query_gen(),
            Some(1),
            "previous valid results must remain installed"
        );
        assert!(reducer
            .last_error()
            .is_some_and(|message| message.contains("invalid regular expression")));

        let invalid_glob = literal(3, epoch, "needle", 10);
        let mut invalid_glob = invalid_glob;
        invalid_glob.request.path = Some("[".to_owned());
        reducer.note_submitted(&invalid_glob);
        let failed = submit_and_wait(&handle, invalid_glob);
        assert!(matches!(
            failed.error(),
            Some(SearchWorkerError::Search(
                SearchError::InvalidPathGlob { .. }
            ))
        ));
        assert!(reducer.accept(failed));
        assert_eq!(reducer.installed_query_gen(), Some(1));

        let recovery = literal(4, epoch, "needle", 10);
        reducer.note_submitted(&recovery);
        let recovered = submit_and_wait(&handle, recovery);
        assert!(reducer.accept(recovered));
        assert_eq!(reducer.installed_query_gen(), Some(4));

        handle.shutdown();
    }

    /// FT-04: a pathological regex stays inside the existing regex bounds and
    /// never hangs the worker.
    #[test]
    fn ft04_pathological_regex_is_bounded_and_worker_recovers() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/pathological.txt", &"a".repeat(64 * 1024))]);
        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);

        let started = Instant::now();
        let event = submit_and_wait(&handle, regex(1, epoch, "(a+)+b", 10));
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "pathological regex must respect the regex size/DFA bounds"
        );
        match &event.outcome {
            SearchOutcome::Results(_) => {}
            SearchOutcome::Failed(SearchWorkerError::Search(SearchError::InvalidRegex {
                ..
            })) => {}
            other => panic!("unexpected pathological-regex outcome: {other:?}"),
        }

        let recovery = literal(2, epoch, "a", 10);
        let recovered = submit_and_wait(&handle, recovery);
        assert!(matches!(recovered.outcome, SearchOutcome::Results(_)));

        handle.shutdown();
    }

    /// FT-05: an empty query clears state without any SQLite work.
    #[test]
    fn ft05_empty_query_clears_without_executing_search() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let executed = executed_log();
        let handle = fixture.start_worker_with_hooks(WorkerTestHooks {
            executed_generations: Some(Arc::clone(&executed)),
            ..WorkerTestHooks::default()
        });
        let epoch = ready_epoch(&handle);

        let empty = fts(1, epoch, "", 10);
        let mut reducer = SearchResultReducer::new();
        reducer.note_submitted(&empty);
        let event = submit_and_wait(&handle, empty);
        assert!(matches!(event.outcome, SearchOutcome::Cleared));
        assert!(reducer.accept(event));
        assert!(matches!(
            reducer.installed().map(|event| &event.outcome),
            Some(SearchOutcome::Cleared)
        ));

        std::thread::sleep(Duration::from_millis(50));
        assert!(
            executed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "empty query must not reach SQLite"
        );

        let next_request = literal(2, epoch, "needle", 10);
        reducer.note_submitted(&next_request);
        let event = submit_and_wait(&handle, next_request);
        assert!(reducer.accept(event));
        assert_eq!(
            executed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_slice(),
            &[2]
        );

        handle.shutdown();
    }

    /// FT-06: Unicode literal/regex hits keep exact byte offsets and land on
    /// UTF-8 boundaries.
    #[test]
    fn ft06_unicode_offsets_and_columns_are_exact() {
        let content = "prefix héllo 😀 e\u{0301} 世界 alpha_test suffix\n";
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/unicode.txt", content)]);
        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);
        let direct_connection = Db::open_ro(fixture.data_dir()).expect("open direct reader");

        let cases = [
            CoreSearchRequest::new("😀", SearchMode::Literal).with_limit(10),
            CoreSearchRequest::new("e\u{0301}", SearchMode::Literal).with_limit(10),
            CoreSearchRequest::new("héllo", SearchMode::Literal).with_limit(10),
            CoreSearchRequest::new("世界", SearchMode::Regex).with_limit(10),
            CoreSearchRequest::new("h.llo", SearchMode::Regex).with_limit(10),
        ];

        for (index, core_request) in cases.into_iter().enumerate() {
            let direct = core_request
                .execute(direct_connection.conn())
                .expect("direct unicode execute");
            let event = submit_and_wait(
                &handle,
                SearchRequest::new(index as u64 + 1, epoch, core_request),
            );
            let gui = results(&event);
            assert_eq!(gui.response, direct);
            for hit in &direct.hits {
                let end = hit.byte_offset + hit.match_byte_len;
                assert!(
                    content.is_char_boundary(hit.byte_offset),
                    "hit start must be a UTF-8 boundary: {hit:?}"
                );
                assert!(
                    content.is_char_boundary(end),
                    "hit end must be a UTF-8 boundary: {hit:?}"
                );
            }
        }

        handle.shutdown();
    }

    /// FT-07: 100 rapid submissions only interrupt strictly older generations,
    /// and only the final generation is installed.
    #[test]
    fn ft07_rapid_submissions_interrupt_only_strictly_older_and_final_wins() {
        let mut fixture = Fixture::new();
        fixture.add_repo(
            "repo",
            &[("src/corpus.txt", &"needle alpha beta gamma\n".repeat(2_000))],
        );
        let handle = fixture.start_worker();
        let epoch = ready_epoch(&handle);
        let client = handle.client();

        let mut reducer = SearchResultReducer::new();
        for generation in 1..=100 {
            let request = literal(generation, epoch, "needle", 50);
            reducer.note_submitted(&request);
            client.submit(request).expect("rapid submit");
        }

        let deadline = Instant::now() + Duration::from_secs(15);
        let mut installed_final = false;
        while Instant::now() < deadline {
            match handle
                .search_events()
                .recv_timeout(Duration::from_millis(100))
            {
                Ok(event) => {
                    reducer.accept(event);
                    if reducer.installed_query_gen() == Some(100) {
                        installed_final = true;
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }

        assert!(installed_final, "the final generation must be installed");
        assert_eq!(reducer.installed_query_gen(), Some(100));
        assert!(reducer.last_error().is_none());

        for (in_flight, requested) in client.interrupt_observations() {
            assert!(
                in_flight < requested,
                "interrupt fired for ({in_flight}, {requested}); only strictly older generations may be interrupted"
            );
        }

        handle.shutdown();
    }

    /// FT-07: deterministic dequeue-to-in_flight barrier test. A request that
    /// is superseded between channel dequeue and execution start is skipped
    /// before touching SQLite.
    #[test]
    fn ft07_dequeue_boundary_rechecks_latest_and_skips_stale_request() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let gate = TestGate::new(true);
        let executed = executed_log();
        let handle = fixture.start_worker_with_hooks(WorkerTestHooks {
            dequeue_gate: Some(Arc::clone(&gate)),
            executed_generations: Some(Arc::clone(&executed)),
            ..WorkerTestHooks::default()
        });
        let epoch = ready_epoch(&handle);

        handle
            .client()
            .submit(literal(1, epoch, "needle", 10))
            .expect("submit stale request");
        assert!(
            gate.wait_entered(),
            "worker must reach the dequeue boundary"
        );

        handle
            .client()
            .submit(literal(2, epoch, "needle", 10))
            .expect("submit newer request");
        gate.release();

        let event = recv_search_generation(&handle, 2);
        assert!(matches!(event.outcome, SearchOutcome::Results(_)));
        assert_eq!(
            executed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_slice(),
            &[2],
            "the superseded request must be skipped before SQLite"
        );
        assert!(
            handle.search_events().try_recv().is_err(),
            "the stale generation must never emit a result"
        );

        handle.shutdown();
    }

    /// FT-07: `SQLITE_INTERRUPT` is classified as benign cancellation and
    /// clears the in-flight generation without an error event.
    #[test]
    fn ft07_sqlite_interrupt_is_benign_cancellation() {
        let interrupt = SearchError::Database(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_INTERRUPT),
            Some("interrupted".to_owned()),
        ));
        assert!(is_benign_cancellation(&interrupt));
        let other = SearchError::Database(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
            Some("busy".to_owned()),
        ));
        assert!(!is_benign_cancellation(&other));

        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let handle = fixture.start_worker_with_hooks(WorkerTestHooks {
            interrupt_on_gen: Some(1),
            ..WorkerTestHooks::default()
        });
        let epoch = ready_epoch(&handle);

        handle
            .client()
            .submit(literal(1, epoch, "needle", 10))
            .expect("submit interrupted query");
        wait_until("interrupted query to clear in-flight", || {
            handle.client().in_flight_gen().is_none()
        });
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            handle.search_events().try_recv().is_err(),
            "benign cancellation must not emit a search error"
        );

        let event = submit_and_wait(&handle, literal(2, epoch, "needle", 10));
        assert!(matches!(event.outcome, SearchOutcome::Results(_)));
        handle.shutdown();
    }

    /// FT-07: a panicking search is caught, clears the RAII guard, and the
    /// worker remains usable.
    #[test]
    fn ft07_worker_panic_is_caught_and_in_flight_is_cleared() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let handle = fixture.start_worker_with_hooks(WorkerTestHooks {
            panic_on_gen: Some(1),
            ..WorkerTestHooks::default()
        });
        let epoch = ready_epoch(&handle);

        let event = submit_and_wait(&handle, literal(1, epoch, "needle", 10));
        assert!(matches!(
            event.error(),
            Some(SearchWorkerError::Panicked { .. })
        ));
        assert!(handle.client().in_flight_gen().is_none());

        let recovered = submit_and_wait(&handle, literal(2, epoch, "needle", 10));
        assert!(matches!(recovered.outcome, SearchOutcome::Results(_)));
        handle.shutdown();
    }

    /// FT-07: interrupts need a strict ordering and never self-interrupt.
    #[test]
    fn ft07_interrupt_state_requires_strictly_older_in_flight_generation() {
        let conn = rusqlite::Connection::open_in_memory().expect("in-memory connection");
        let mut state = InterruptState::new();
        state.install_handle(conn.get_interrupt_handle());
        state.latest_gen = 5;
        state.in_flight_gen = Some(4);

        assert!(state.interrupt_if_strictly_older(5));
        assert!(!state.interrupt_if_strictly_older(4));
        assert!(!state.interrupt_if_strictly_older(3));
        assert_eq!(state.interrupt_observations, vec![(4, 5)]);

        state.in_flight_gen = None;
        assert!(!state.interrupt_if_strictly_older(6));
        assert_eq!(state.interrupt_observations, vec![(4, 5)]);
    }

    /// FT-08: the reducer discards responses from stale query generations and
    /// stale freshness epochs.
    #[test]
    fn ft08_reducer_discards_stale_generation_and_epoch() {
        let response = || GuiSearchResponse {
            response: SearchResponse::default(),
            limit_reached: false,
        };
        let mut reducer = SearchResultReducer::new();
        reducer.note_submitted(&literal(2, 1, "needle", 10));

        let stale_generation = SearchResultEvent {
            query_gen: 1,
            freshness_epoch: 1,
            outcome: SearchOutcome::Results(response()),
            elapsed: Duration::ZERO,
        };
        assert!(!reducer.accept(stale_generation));
        assert!(reducer.installed().is_none());

        reducer.advance_freshness_epoch(2);
        let stale_epoch = SearchResultEvent {
            query_gen: 2,
            freshness_epoch: 1,
            outcome: SearchOutcome::Results(response()),
            elapsed: Duration::ZERO,
        };
        assert!(!reducer.accept(stale_epoch));
        assert!(reducer.installed().is_none());

        let current = SearchResultEvent {
            query_gen: 2,
            freshness_epoch: 2,
            outcome: SearchOutcome::Results(response()),
            elapsed: Duration::ZERO,
        };
        assert!(reducer.accept(current));
        assert_eq!(reducer.installed_query_gen(), Some(2));

        let late_stale_epoch = SearchResultEvent {
            query_gen: 2,
            freshness_epoch: 1,
            outcome: SearchOutcome::Results(response()),
            elapsed: Duration::ZERO,
        };
        assert!(
            !reducer.accept(late_stale_epoch),
            "a late response from an older epoch must be discarded"
        );
        assert_eq!(reducer.installed_query_gen(), Some(2));
    }

    /// FT-09/FT-55: deleting the DB drops the connection and interrupt handle.
    #[test]
    fn ft09_missing_db_drops_connection_clears_handle_and_blocks_stale_search() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let handle = fixture.start_worker();
        let old_epoch = ready_epoch(&handle);
        assert!(handle.client().has_interrupt_handle());

        fixture.drop_db();
        let db_path = db::db_path(fixture.data_dir());
        let _ = fs::remove_file(db_path.with_extension("db-wal"));
        let _ = fs::remove_file(db_path.with_extension("db-shm"));
        let _ = fs::remove_file(&db_path);

        let event = wait_freshness(&handle, |event| {
            matches!(event, FreshnessEvent::Missing { .. })
        });
        assert!(
            event.freshness_epoch().unwrap() > old_epoch,
            "Missing must bump the freshness epoch"
        );
        assert!(!handle.client().has_interrupt_handle());

        let event = submit_and_wait(&handle, literal(2, old_epoch, "needle", 10));
        assert!(matches!(
            event.error(),
            Some(SearchWorkerError::DatabaseUnavailable)
        ));

        handle.shutdown();
    }

    /// FT-10: replacing index.db with a new inode drops/reopens the connection,
    /// refreshes the handle, reloads the catalog, and bumps the epoch.
    #[test]
    fn ft10_identity_change_reopens_reloads_catalog_and_bumps_epoch() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo-old", &[("src/old.txt", "old_marker\n")]);
        let handle = fixture.start_worker();
        let old_epoch = ready_epoch(&handle);

        let other_data = fixture.path().join("new-data");
        let other_root = fixture.path().join("repo-new");
        fs::create_dir_all(&other_root).expect("create replacement repo");
        fs::write(other_root.join("new.txt"), "new_marker_xyz\n").expect("write replacement file");
        let mut other_db = Db::initialize(&other_data).expect("initialize replacement database");
        let other_repo =
            reposearch::repo::add_repo(other_db.conn_mut(), &other_root, Some("repo-new"))
                .expect("register replacement repo");
        reposearch::indexer::index_repo(
            other_db.conn_mut(),
            &Config::default(),
            &other_repo,
            &reposearch::indexer::IndexOptions::default(),
        )
        .expect("index replacement repo");
        drop(other_db);

        let db_path = db::db_path(fixture.data_dir());
        fixture.drop_db();
        let _ = fs::remove_file(db_path.with_extension("db-wal"));
        let _ = fs::remove_file(db_path.with_extension("db-shm"));
        fs::remove_file(&db_path).expect("remove old index");
        fs::rename(other_data.join("index.db"), &db_path).expect("install replacement index");

        let event = wait_freshness(&handle, |event| {
            matches!(event, FreshnessEvent::IdentityChanged { .. })
        });
        assert!(
            event.freshness_epoch().unwrap() > old_epoch,
            "IdentityChanged must bump the freshness epoch"
        );
        let catalog = event.catalog().expect("IdentityChanged carries catalog");
        assert!(catalog.repos.iter().any(|repo| repo.name == "repo-new"));
        assert!(handle.client().has_interrupt_handle());

        let new_event = submit_and_wait(&handle, literal(2, old_epoch + 1, "new_marker_xyz", 10));
        let gui = results(&new_event);
        assert_eq!(gui.response.hits.len(), 1);
        assert_eq!(gui.response.hits[0].rel_path, "new.txt");

        let old_event = submit_and_wait(&handle, literal(3, old_epoch + 1, "old_marker", 10));
        assert!(results(&old_event).response.hits.is_empty());

        handle.shutdown();
    }

    /// FT-11: an external writer commit is observed within one poll cycle.
    #[test]
    fn ft11_external_commit_bumps_data_version_within_one_poll() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let handle = fixture.start_worker();
        let old_epoch = ready_epoch(&handle);

        fixture
            .db()
            .conn()
            .execute(
                "INSERT INTO repos(name, root_path, root_dev, root_ino, created_at) \
                 VALUES ('late_repo', '/tmp/late-repo', 1, 2, 0)",
                [],
            )
            .expect("external commit");

        let event = wait_freshness(&handle, |event| {
            matches!(event, FreshnessEvent::DataUpdated { .. })
        });
        assert!(
            event.freshness_epoch().unwrap() > old_epoch,
            "DataUpdated must bump the freshness epoch"
        );
        let catalog = event.catalog().expect("DataUpdated carries catalog");
        assert!(catalog.repos.iter().any(|repo| repo.name == "late_repo"));

        handle.shutdown();
    }

    /// FT-34 boundary: an edited config is detected by the integrated worker
    /// monitor, bumps `config_generation`, and rebuilds `extra_ignore_globs`.
    #[test]
    fn config_edit_through_worker_bumps_generation_and_policy() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let handle = fixture.start_worker();
        let _epoch = ready_epoch(&handle);

        fs::write(
            fixture
                .data_dir()
                .join(crate::worker::freshness::CONFIG_FILE_NAME),
            "extra_ignore_globs = [\"*.secret\"]\n",
        )
        .expect("edit config");

        let event = wait_freshness(&handle, |event| {
            matches!(event, FreshnessEvent::ConfigUpdated { .. })
        });
        match event {
            FreshnessEvent::ConfigUpdated {
                config_generation,
                config,
                policy,
            } => {
                assert_eq!(config_generation, 1);
                assert_eq!(config.extra_ignore_globs, vec!["*.secret"]);
                assert!(policy.is_extra_ignored(Path::new("notes.secret")));
            }
            other => panic!("expected ConfigUpdated, got {other:?}"),
        }
        handle.shutdown();
    }

    /// FT-12: two concurrent GUI workers can read the same data dir.
    #[test]
    fn ft12_two_workers_share_the_data_directory_safely() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let first = fixture.start_worker();
        let second = fixture.start_worker();
        let first_epoch = ready_epoch(&first);
        let second_epoch = ready_epoch(&second);

        let first_event = submit_and_wait(&first, literal(1, first_epoch, "needle", 10));
        let second_event = submit_and_wait(&second, literal(1, second_epoch, "needle", 10));
        assert_eq!(
            results(&first_event).response,
            results(&second_event).response
        );
        assert!(!results(&first_event).response.hits.is_empty());

        first.shutdown();
        second.shutdown();
    }

    /// FT-13: newer/older schemas and corrupt files produce distinct
    /// actionable states instead of panics.
    #[test]
    fn ft13_schema_mismatch_and_corruption_are_distinct() {
        let current = reposearch::db::migrations::CURRENT_SCHEMA_VERSION;

        let mut newer_fixture = Fixture::new();
        let newer_path = db::db_path(newer_fixture.data_dir());
        newer_fixture.drop_db();
        let connection = rusqlite::Connection::open(&newer_path).expect("open raw db");
        connection
            .pragma_update(None, "user_version", current + 1)
            .expect("set newer schema");
        drop(connection);
        let newer_handle = newer_fixture.start_worker();
        let newer_event = wait_ready(&newer_handle);
        match newer_event {
            FreshnessEvent::SchemaMismatch { message, .. } => {
                assert!(message.contains("newer"), "actionable message: {message}");
            }
            other => panic!("expected SchemaMismatch, got {other:?}"),
        }
        newer_handle.shutdown();

        let mut older_fixture = Fixture::new();
        let older_path = db::db_path(older_fixture.data_dir());
        older_fixture.drop_db();
        let connection = rusqlite::Connection::open(&older_path).expect("open raw db");
        connection
            .pragma_update(None, "user_version", -1_i64)
            .expect("set older schema");
        drop(connection);
        let older_handle = older_fixture.start_worker();
        let older_event = wait_ready(&older_handle);
        match older_event {
            FreshnessEvent::SchemaMismatch { message, .. } => {
                assert!(message.contains("older"), "actionable message: {message}");
            }
            other => panic!("expected SchemaMismatch, got {other:?}"),
        }
        older_handle.shutdown();

        let corrupted_dir = TestDir::new();
        fs::write(
            corrupted_dir.path().join(db::DB_FILE_NAME),
            b"this is definitely not a sqlite database",
        )
        .expect("write corrupt db");
        let corrupted_handle =
            DbWorker::spawn(corrupted_dir.path().to_path_buf(), test_worker_config())
                .expect("spawn corrupted worker");
        let corrupted_event = wait_ready(&corrupted_handle);
        match corrupted_event {
            FreshnessEvent::Corrupted { message, .. } => {
                assert!(!message.is_empty());
            }
            other => panic!("expected Corrupted, got {other:?}"),
        }
        corrupted_handle.shutdown();

        let truncated_dir = TestDir::new();
        let mut source_fixture = Fixture::new();
        source_fixture.drop_db();
        let source_path = db::db_path(source_fixture.data_dir());
        let truncated_path = truncated_dir.path().join(db::DB_FILE_NAME);
        fs::copy(&source_path, &truncated_path).expect("copy database");
        let file = fs::OpenOptions::new()
            .write(true)
            .open(&truncated_path)
            .expect("open truncated candidate");
        file.set_len(128).expect("truncate database");
        drop(file);
        let truncated_handle =
            DbWorker::spawn(truncated_dir.path().to_path_buf(), test_worker_config())
                .expect("spawn truncated worker");
        let truncated_event = wait_ready(&truncated_handle);
        assert!(
            matches!(truncated_event, FreshnessEvent::Corrupted { .. }),
            "truncated databases must be Corrupted, got {truncated_event:?}"
        );
        truncated_handle.shutdown();
    }

    /// FT-14: a read-only data directory either opens successfully or reports a
    /// clear structured error, never a panic.
    #[test]
    fn ft14_read_only_data_directory_never_panics() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        fixture.drop_db();

        let data_dir = fixture.data_dir().to_path_buf();
        let restore = ReadOnlyDirectory::make_read_only(&data_dir);

        let handle = fixture.start_worker();
        let event = wait_ready(&handle);
        match event {
            FreshnessEvent::IdentityChanged { .. } => {
                assert!(handle.client().has_interrupt_handle());
                let search = submit_and_wait(&handle, literal(1, 1, "needle", 10));
                assert!(matches!(search.outcome, SearchOutcome::Results(_)));
            }
            FreshnessEvent::Missing { .. }
            | FreshnessEvent::Corrupted { .. }
            | FreshnessEvent::SchemaMismatch { .. } => {
                let search = submit_and_wait(&handle, literal(1, 1, "needle", 10));
                assert!(matches!(
                    search.error(),
                    Some(SearchWorkerError::DatabaseUnavailable)
                ));
            }
            other => panic!("unexpected read-only state: {other:?}"),
        }
        handle.shutdown();
        drop(restore);
    }

    /// FT-55: a submit racing a freshness poll never calls `interrupt()`.
    #[test]
    fn ft55_zero_interrupts_while_freshness_probe_is_running() {
        let mut fixture = Fixture::new();
        fixture.add_repo("repo", &[("src/one.rs", "needle\n")]);
        let gate = TestGate::new(false);
        let handle = fixture.start_worker_with_hooks(WorkerTestHooks {
            freshness_gate: Some(Arc::clone(&gate)),
            ..WorkerTestHooks::default()
        });
        let epoch = ready_epoch(&handle);

        gate.arm();
        assert!(gate.wait_entered(), "worker must enter a freshness probe");
        assert!(handle.client().in_flight_gen().is_none());

        handle
            .client()
            .submit(literal(2, epoch, "needle", 10))
            .expect("submit during freshness probe");
        assert!(
            handle.client().interrupt_observations().is_empty(),
            "freshness polls must never be interrupted"
        );

        gate.release();
        let event = recv_search_generation(&handle, 2);
        assert!(matches!(event.outcome, SearchOutcome::Results(_)));
        assert!(
            handle.client().interrupt_observations().is_empty(),
            "no interrupt may fire while in_flight_gen is None"
        );

        handle.shutdown();
    }

    /// D-05 adaptive debounce policy.
    #[test]
    fn debounce_uses_sound_prefilter_classification() {
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new("x", SearchMode::Fts)),
            SOUND_QUERY_DEBOUNCE
        );
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new("abc", SearchMode::Literal)),
            SOUND_QUERY_DEBOUNCE
        );
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new("ab", SearchMode::Literal)),
            BROAD_QUERY_DEBOUNCE
        );
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new("needle", SearchMode::Regex)),
            SOUND_QUERY_DEBOUNCE
        );
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new(r"\d+", SearchMode::Regex)),
            BROAD_QUERY_DEBOUNCE
        );
        assert_eq!(
            debounce_delay(&CoreSearchRequest::new("ab", SearchMode::Regex)),
            BROAD_QUERY_DEBOUNCE
        );
    }

    /// Restores a data directory's permissions after FT-14.
    struct ReadOnlyDirectory {
        dir: PathBuf,
        entries: Vec<PathBuf>,
    }

    impl ReadOnlyDirectory {
        fn make_read_only(dir: &Path) -> Self {
            let mut entries = Vec::new();
            for entry in fs::read_dir(dir).expect("read data dir") {
                let path = entry.expect("read dir entry").path();
                if path.is_file() {
                    let mut permissions = fs::metadata(&path).expect("file metadata").permissions();
                    permissions.set_mode(0o444);
                    fs::set_permissions(&path, permissions).expect("chmod file");
                    entries.push(path);
                }
            }
            let mut permissions = fs::metadata(dir).expect("dir metadata").permissions();
            permissions.set_mode(0o555);
            fs::set_permissions(dir, permissions).expect("chmod dir");
            Self {
                dir: dir.to_path_buf(),
                entries,
            }
        }
    }

    impl Drop for ReadOnlyDirectory {
        fn drop(&mut self) {
            for entry in &self.entries {
                let mut permissions = fs::metadata(entry)
                    .map(|metadata| metadata.permissions())
                    .unwrap_or_else(|_| fs::Permissions::from_mode(0o644));
                permissions.set_mode(0o644);
                let _ = fs::set_permissions(entry, permissions);
            }
            let mut permissions = fs::metadata(&self.dir)
                .map(|metadata| metadata.permissions())
                .unwrap_or_else(|_| fs::Permissions::from_mode(0o755));
            permissions.set_mode(0o755);
            let _ = fs::set_permissions(&self.dir, permissions);
        }
    }
}
