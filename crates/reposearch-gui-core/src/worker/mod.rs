//! Headless background workers for `reposearch-gui`.
//!
//! S-05 and S-06 implement the unified [`db_worker::DbWorker`]: one
//! read-only `Option<Db>` connection owner, race-free generation cancellation,
//! bounded latest-wins search admission, and an integrated freshness monitor.
//! S-07 adds [`live_file_worker::LiveFileWorker`], the exclusive background
//! owner of the jailed live-file service, plus the bounded UI-side
//! [`live_file_worker::HydrationMap`]. S-13 adds the dedicated
//! [`admin_worker::AdminWorker`] for non-blocking add/remove/reindex actions.

pub mod admin_worker;
pub mod db_worker;
pub mod freshness;
pub mod live_file_worker;

pub use admin_worker::{
    AdminAction, AdminActionKind, AdminClient, AdminError, AdminEvent, AdminSubmitError,
    AdminWorker, AdminWorkerConfig, AdminWorkerHandle, AdminWorkerSpawnError, RefreshTrigger,
    ReindexScope, RepoFailure,
};
pub use db_worker::{
    debounce_delay, DbWorker, DbWorkerHandle, InterruptState, SearchClient, SearchOutcome,
    SearchRequest, SearchResultEvent, SearchResultReducer, SearchWorkerError, SharedInterruptState,
    SubmitError, WorkerConfig, WorkerSpawnError, BROAD_QUERY_DEBOUNCE, SOUND_QUERY_DEBOUNCE,
};
pub use freshness::{
    FreshnessEvent, FreshnessMonitor, CONFIG_FILE_NAME, DEFAULT_FOCUSED_POLL_INTERVAL,
    DEFAULT_UNFOCUSED_POLL_INTERVAL,
};
pub use live_file_worker::{
    HydrationMap, HydrationState, LiveFileClient, LiveFileEvent, LiveFileSubmitError,
    LiveFileWorker, LiveFileWorkerHandle, LiveFileWorkerSpawnError, DEFAULT_HYDRATION_BYTE_CAP,
    DEFAULT_HYDRATION_ENTRY_CAP, LIVE_FILE_REQUEST_QUEUE_CAPACITY,
};

#[cfg(test)]
pub(crate) mod test_support {
    #![allow(dead_code)]

    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicU64, Ordering},
            Arc, Mutex,
        },
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    use reposearch::{
        config::Config,
        db::Db,
        indexer::{self, IndexOptions},
        repo::{self, RepoRecord},
    };

    use crate::worker::db_worker::{
        DbWorker, DbWorkerHandle, SearchRequest, SearchResultEvent, WorkerConfig, WorkerTestHooks,
    };
    use crate::worker::freshness::FreshnessEvent;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Self-cleaning unique temporary directory.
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
                "reposearch-worker-test-{}-{nanos}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create worker test directory");
            Self { path }
        }

        pub(crate) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// One initialized data directory plus an indexed repository.
    pub(crate) struct Fixture {
        dir: TestDir,
        data_dir: PathBuf,
        db: Option<Db>,
        config: Config,
        repo_ids: Vec<i64>,
    }

    impl Fixture {
        pub(crate) fn new() -> Self {
            let dir = TestDir::new();
            let data_dir = dir.path().join("data");
            let db = Db::initialize(&data_dir).expect("initialize fixture database");
            Self {
                dir,
                data_dir,
                db: Some(db),
                config: Config::default(),
                repo_ids: Vec::new(),
            }
        }

        pub(crate) fn path(&self) -> &Path {
            self.dir.path()
        }

        pub(crate) fn data_dir(&self) -> &Path {
            &self.data_dir
        }

        pub(crate) fn config(&self) -> &Config {
            &self.config
        }

        pub(crate) fn db(&self) -> &Db {
            self.db.as_ref().expect("fixture writer connection is open")
        }

        pub(crate) fn db_mut(&mut self) -> &mut Db {
            self.db.as_mut().expect("fixture writer connection is open")
        }

        pub(crate) fn take_db(&mut self) -> Db {
            self.db.take().expect("fixture writer connection is open")
        }

        pub(crate) fn drop_db(&mut self) {
            self.db = None;
        }

        pub(crate) fn repo_ids(&self) -> &[i64] {
            &self.repo_ids
        }

        pub(crate) fn add_repo(&mut self, name: &str, files: &[(&str, &str)]) -> RepoRecord {
            let root = self.dir.path().join(name);
            fs::create_dir_all(&root).expect("create repository root");
            for (rel_path, contents) in files {
                let path = root.join(rel_path);
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).expect("create fixture parent");
                }
                fs::write(&path, contents).expect("write fixture file");
            }

            let mut db = self.take_db();
            let repo = repo::add_repo(db.conn_mut(), &root, Some(name)).expect("register repo");
            indexer::index_repo(db.conn_mut(), &self.config, &repo, &IndexOptions::default())
                .expect("index fixture repo");
            self.repo_ids.push(repo.id);
            self.db = Some(db);
            repo
        }

        pub(crate) fn start_worker(&self) -> DbWorkerHandle {
            DbWorker::spawn(self.data_dir.clone(), test_worker_config())
                .expect("spawn database worker")
        }

        pub(crate) fn start_worker_with_hooks(&self, hooks: WorkerTestHooks) -> DbWorkerHandle {
            DbWorker::spawn_with_hooks(self.data_dir.clone(), test_worker_config(), hooks)
                .expect("spawn database worker with hooks")
        }
    }

    pub(crate) fn test_worker_config() -> WorkerConfig {
        WorkerConfig {
            focused: true,
            focused_poll_interval: Duration::from_millis(10),
            unfocused_poll_interval: Duration::from_millis(10),
            paused: false,
        }
    }

    pub(crate) fn wait_ready(handle: &DbWorkerHandle) -> FreshnessEvent {
        wait_freshness(handle, |event| event.is_state_event())
    }

    pub(crate) fn wait_freshness<F>(handle: &DbWorkerHandle, predicate: F) -> FreshnessEvent
    where
        F: Fn(&FreshnessEvent) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let now = Instant::now();
            assert!(now < deadline, "timed out waiting for freshness event");
            match handle
                .freshness_events()
                .recv_timeout(deadline.saturating_duration_since(now))
            {
                Ok(event) if predicate(&event) => return event,
                Ok(_) => {}
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for freshness event")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("worker freshness channel disconnected")
                }
            }
        }
    }

    pub(crate) fn submit_and_wait(
        handle: &DbWorkerHandle,
        request: SearchRequest,
    ) -> SearchResultEvent {
        let generation = request.query_gen;
        handle
            .client()
            .submit(request)
            .expect("submit search request");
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
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    panic!("timed out waiting for search generation {generation}")
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    panic!("worker search channel disconnected")
                }
            }
        }
    }

    pub(crate) fn executed_log() -> Arc<Mutex<Vec<u64>>> {
        Arc::new(Mutex::new(Vec::new()))
    }
}
