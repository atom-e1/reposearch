//! Freshness detection and `config.toml` reloading for the unified `DbWorker`
//! (SPEC D-08, STORIES S-06).
//!
//! [`FreshnessMonitor`] runs inside `DbWorker`'s single event loop and is only
//! polled while no search is in flight (`InterruptState::in_flight_gen ==
//! None`). It probes in the strict order required by D-08:
//!
//! 1. `<data-dir>/config.toml` metadata `(st_dev, st_ino, mtime_ns, size)`,
//!    reloading [`Config`]/[`Policy`] and bumping `config_generation` on
//!    change (appearance or removal included).
//! 2. `<data-dir>/index.db` existence via `fs::metadata`.
//! 3. `(st_dev, st_ino)` identity of the database file, reopening the single
//!    owned `Option<Db>` through [`Db::open_ro_gui`] whenever the identity
//!    changes (atomic replace, recreate) or the connection was previously
//!    dropped.
//! 4. `PRAGMA data_version` on the existing connection, reloading the
//!    `WorkspaceCatalog`/`CatalogSnapshot` and bumping `freshness_epoch` on a
//!    committed external write.
//! 5. Schema/corruption classification for any failed open, catalog reload, or
//!    `data_version` read.
//!
//! The monitor deliberately owns no second connection: `DbWorker` passes its
//! one `Option<Db>` in, so search and freshness can never split-brain across
//! two SQLite handles. Whenever the connection is dropped, the shared
//! interrupt handle is cleared as part of the same transition, and a
//! successful reopen installs a fresh one before the connection is published
//! to the search path.

use std::{
    fs, io,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Duration,
};

use reposearch::{
    config::{self, Config},
    db::{self, Db, DbError},
    policy::Policy,
};

use crate::{
    catalog::CatalogSnapshot,
    worker::db_worker::{lock_interrupt_state, SharedInterruptState},
};

/// Default freshness poll interval while the GUI window is focused (D-08).
pub const DEFAULT_FOCUSED_POLL_INTERVAL: Duration = Duration::from_millis(750);

/// Default freshness poll interval while the GUI window is unfocused (D-08).
pub const DEFAULT_UNFOCUSED_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// File name of the CLI configuration inside the data directory.
pub const CONFIG_FILE_NAME: &str = "config.toml";

/// One observable freshness transition emitted to the UI (and, for
/// [`FreshnessEvent::ConfigUpdated`], to the live-file cache owner).
///
/// `Unchanged` is emitted only after a complete probe observed no change.
#[derive(Debug, Clone)]
pub enum FreshnessEvent {
    /// The complete probe found no change.
    Unchanged,
    /// `config.toml` changed; `config_generation` was advanced and the new
    /// configuration/policy must replace every cached policy decision.
    ConfigUpdated {
        /// Monotonically increasing configuration generation.
        config_generation: u64,
        /// Newly loaded CLI configuration.
        config: Config,
        /// Policy rebuilt from `config`.
        policy: Policy,
    },
    /// An external writer committed data; the catalog snapshot was reloaded.
    DataUpdated {
        /// Freshness epoch after the bump.
        freshness_epoch: u64,
        /// Connection `PRAGMA data_version` observed during the reload.
        data_version: i64,
        /// Reloaded catalog snapshot.
        catalog: std::sync::Arc<CatalogSnapshot>,
    },
    /// `index.db` was created, recreated, or replaced by a new inode.
    IdentityChanged {
        /// Freshness epoch after the bump.
        freshness_epoch: u64,
        /// Database identity `(st_dev, st_ino)` of the newly opened file.
        db_dev: u64,
        /// Database inode of the newly opened file.
        db_ino: u64,
        /// Connection `PRAGMA data_version` observed during the open.
        data_version: i64,
        /// Reloaded catalog snapshot.
        catalog: std::sync::Arc<CatalogSnapshot>,
    },
    /// The database file is absent and the owned connection has been dropped.
    Missing {
        /// Freshness epoch after the bump.
        freshness_epoch: u64,
    },
    /// The database exists but its schema is incompatible with this binary.
    SchemaMismatch {
        /// Freshness epoch after the bump.
        freshness_epoch: u64,
        /// Actionable diagnostic message.
        message: String,
    },
    /// The database exists but could not be opened or read as a valid index.
    Corrupted {
        /// Freshness epoch after the bump.
        freshness_epoch: u64,
        /// Actionable diagnostic message.
        message: String,
    },
}

impl FreshnessEvent {
    /// Stable machine-readable identifier for logs and tests.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::ConfigUpdated { .. } => "config_updated",
            Self::DataUpdated { .. } => "data_updated",
            Self::IdentityChanged { .. } => "identity_changed",
            Self::Missing { .. } => "missing",
            Self::SchemaMismatch { .. } => "schema_mismatch",
            Self::Corrupted { .. } => "corrupted",
        }
    }

    /// Freshness epoch carried by this event, when it moved the epoch.
    pub fn freshness_epoch(&self) -> Option<u64> {
        match self {
            Self::DataUpdated {
                freshness_epoch, ..
            }
            | Self::IdentityChanged {
                freshness_epoch, ..
            }
            | Self::Missing { freshness_epoch }
            | Self::SchemaMismatch {
                freshness_epoch, ..
            }
            | Self::Corrupted {
                freshness_epoch, ..
            } => Some(*freshness_epoch),
            Self::Unchanged | Self::ConfigUpdated { .. } => None,
        }
    }

    /// True for events that establish a new database state.
    pub fn is_state_event(&self) -> bool {
        matches!(
            self,
            Self::IdentityChanged { .. }
                | Self::Missing { .. }
                | Self::SchemaMismatch { .. }
                | Self::Corrupted { .. }
        )
    }

    /// Catalog snapshot carried by a reload event.
    pub fn catalog(&self) -> Option<&std::sync::Arc<CatalogSnapshot>> {
        match self {
            Self::DataUpdated { catalog, .. } | Self::IdentityChanged { catalog, .. } => {
                Some(catalog)
            }
            _ => None,
        }
    }
}

/// One metadata fingerprint for `config.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    dev: u64,
    ino: u64,
    mtime_ns: i64,
    size: u64,
}

impl FileStamp {
    fn read(path: &Path) -> io::Result<Option<Self>> {
        match fs::metadata(path) {
            Ok(metadata) => Ok(Some(Self {
                dev: metadata.dev(),
                ino: metadata.ino(),
                mtime_ns: metadata
                    .mtime()
                    .saturating_mul(1_000_000_000)
                    .saturating_add(metadata.mtime_nsec()),
                size: metadata.len(),
            })),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// Database-state class used to suppress repeated failure events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DbStatus {
    Unknown,
    Ready,
    Missing,
    SchemaMismatch,
    Corrupted,
}

/// Database fault classes that are actionable but not "missing".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DbFault {
    SchemaMismatch,
    Corrupted,
}

/// Stateful, ordered freshness probe for one data directory.
///
/// The monitor is owned by `DbWorker` and never shared; the worker's single
/// thread is the only caller.
pub struct FreshnessMonitor {
    data_dir: PathBuf,
    config_path: PathBuf,
    db_path: PathBuf,
    config: Config,
    policy: Policy,
    config_generation: u64,
    freshness_epoch: u64,
    config_stamp: Option<FileStamp>,
    db_identity: Option<(u64, u64)>,
    fault_identity: Option<(u64, u64)>,
    data_version: Option<i64>,
    status: DbStatus,
}

impl FreshnessMonitor {
    /// Creates a monitor for `data_dir`, loading the current configuration.
    ///
    /// A missing `config.toml` means default configuration minus a config
    /// generation bump. A malformed configuration falls back to the last
    /// known-good defaults and is retried only when the file metadata changes.
    pub fn new(data_dir: &Path) -> Self {
        let config_path = data_dir.join(CONFIG_FILE_NAME);
        let config_stamp = FileStamp::read(&config_path).ok().flatten();
        let config = config::load(data_dir).unwrap_or_default();
        let policy = Policy::new(&config).unwrap_or_default();

        Self {
            data_dir: data_dir.to_path_buf(),
            config_path,
            db_path: db::db_path(data_dir),
            config,
            policy,
            config_generation: 0,
            freshness_epoch: 0,
            config_stamp,
            db_identity: None,
            fault_identity: None,
            data_version: None,
            status: DbStatus::Unknown,
        }
    }

    /// Current configuration generation.
    pub fn config_generation(&self) -> u64 {
        self.config_generation
    }

    /// Current freshness epoch.
    pub fn freshness_epoch(&self) -> u64 {
        self.freshness_epoch
    }

    /// Current effective configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Current effective policy.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Identity of the currently opened database, if any.
    pub fn db_identity(&self) -> Option<(u64, u64)> {
        self.db_identity
    }

    /// Last observed `PRAGMA data_version`, if a database is open.
    pub fn data_version(&self) -> Option<i64> {
        self.data_version
    }

    /// Probes every freshness source in D-08 order.
    ///
    /// Returns one event per transition observed during this pass, or a single
    /// [`FreshnessEvent::Unchanged`] when the whole probe was stable. The
    /// function is a no-op returning an empty vector if a search is currently
    /// marked in flight; `DbWorker` already guarantees this cannot race with
    /// `interrupt()` because submission only interrupts a strictly older
    /// in-flight generation under the same [`std::sync::Mutex`].
    pub fn probe(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
    ) -> Vec<FreshnessEvent> {
        self.probe_with_hook(db, catalog, interrupt_state, None)
    }

    #[cfg(test)]
    pub(crate) fn probe_with_test_hook(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        hook: &dyn Fn(),
    ) -> Vec<FreshnessEvent> {
        self.probe_with_hook(db, catalog, interrupt_state, Some(hook))
    }

    fn probe_with_hook(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        hook: Option<&dyn Fn()>,
    ) -> Vec<FreshnessEvent> {
        {
            let state = lock_interrupt_state(interrupt_state);
            if !state.is_idle() {
                return Vec::new();
            }
        }

        let mut events = Vec::new();

        if let Some(event) = self.check_config() {
            events.push(event);
        }
        if let Some(hook) = hook {
            // Test-only barrier placed exactly between the config probe and
            // the database probe (metadata/dev-ino/data_version), mirroring
            // D-08's ordering.
            hook();
        }
        self.check_database(db, catalog, interrupt_state, &mut events);

        if events.is_empty() {
            events.push(FreshnessEvent::Unchanged);
        }
        events
    }

    fn check_config(&mut self) -> Option<FreshnessEvent> {
        let stamp = match FileStamp::read(&self.config_path) {
            Ok(stamp) => stamp,
            // An unreadable-but-present config is treated as stable until its
            // metadata changes; keeping the last known-good policy is safer
            // than silently widening or narrowing security rules.
            Err(_) => return None,
        };
        if stamp == self.config_stamp {
            return None;
        }
        self.config_stamp = stamp;

        let Ok(config) = config::load(&self.data_dir) else {
            return None;
        };
        let Ok(policy) = Policy::new(&config) else {
            return None;
        };

        self.config = config;
        self.policy = policy;
        self.config_generation = self.config_generation.saturating_add(1);
        Some(FreshnessEvent::ConfigUpdated {
            config_generation: self.config_generation,
            config: self.config.clone(),
            policy: self.policy.clone(),
        })
    }

    fn check_database(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        events: &mut Vec<FreshnessEvent>,
    ) {
        // Step 2: existence.
        let metadata = match fs::metadata(&self.db_path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                self.record_missing(db, catalog, interrupt_state, events);
                return;
            }
            Err(_) => {
                self.record_missing(db, catalog, interrupt_state, events);
                return;
            }
        };

        // Step 3: identity before touching data_version.
        let identity = (metadata.dev(), metadata.ino());
        let identity_changed = self.db_identity != Some(identity);
        if db.is_none() || identity_changed {
            self.reopen(db, catalog, interrupt_state, identity, events);
            return;
        }

        // Steps 4 and 5: data version on the existing connection.
        let Some(active_db) = db.as_ref() else {
            return;
        };
        let observed = match active_db
            .conn()
            .pragma_query_value(None, "data_version", |row| row.get::<_, i64>(0))
        {
            Ok(version) => version,
            Err(rusqlite::Error::SqliteFailure(code, _))
                if code.code == rusqlite::ErrorCode::OperationInterrupted =>
            {
                // A freshness probe must never be interrupted (D-05/D-08).
                // Treat a stray interrupt as a benign no-op rather than
                // reporting a corrupt database.
                return;
            }
            Err(error) => {
                if is_transient_sqlite_error(&error) {
                    return;
                }
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    DbFault::Corrupted,
                    format!("could not read PRAGMA data_version: {error}"),
                    events,
                );
                return;
            }
        };

        if self.data_version == Some(observed) {
            return;
        }

        match active_db.schema_version() {
            Ok(version) if version == reposearch::db::migrations::CURRENT_SCHEMA_VERSION => {}
            Ok(version) => {
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    DbFault::SchemaMismatch,
                    schema_mismatch_message(version),
                    events,
                );
                return;
            }
            Err(error) => {
                if is_transient_db_error(&error) {
                    return;
                }
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    DbFault::Corrupted,
                    format!("could not read index schema version: {error}"),
                    events,
                );
                return;
            }
        }

        match db::load_workspace_catalog(active_db.conn()) {
            Ok(workspace) => {
                let snapshot = CatalogSnapshot::build(&workspace);
                *catalog = snapshot.clone();
                self.data_version = Some(workspace.data_version);
                self.status = DbStatus::Ready;
                self.fault_identity = None;
                self.freshness_epoch = self.freshness_epoch.saturating_add(1);
                events.push(FreshnessEvent::DataUpdated {
                    freshness_epoch: self.freshness_epoch,
                    data_version: workspace.data_version,
                    catalog: std::sync::Arc::new(snapshot),
                });
            }
            Err(error) => {
                if is_transient_db_error(&error) {
                    // Keep the open connection and retry the catalog reload on
                    // the next poll; a transient BUSY/LOCKED must not discard
                    // the only read-only connection.
                    return;
                }
                let (fault, message) = classify_db_error(&error);
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    fault,
                    message,
                    events,
                );
            }
        }
    }

    fn reopen(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        identity: (u64, u64),
        events: &mut Vec<FreshnessEvent>,
    ) {
        self.drop_connection(db, interrupt_state);
        *catalog = CatalogSnapshot::empty();
        self.data_version = None;
        self.db_identity = Some(identity);

        let opened = match Db::open_ro_gui(&self.data_dir) {
            Ok(opened) => opened,
            Err(DbError::NotInitialized { .. }) if !self.db_path.is_file() => {
                self.record_missing(db, catalog, interrupt_state, events);
                return;
            }
            Err(error) => {
                let (fault, message) = classify_db_error(&error);
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    fault,
                    message,
                    events,
                );
                return;
            }
        };

        let workspace = match db::load_workspace_catalog(opened.conn()) {
            Ok(workspace) => workspace,
            Err(error) if is_transient_db_error(&error) => {
                // Publish the connection but leave the catalog empty; the next
                // poll re-reads the catalog once the writer releases its lock.
                let handle = opened.conn().get_interrupt_handle();
                {
                    let mut state = lock_interrupt_state(interrupt_state);
                    state.install_handle(handle);
                }
                self.data_version = None;
                self.status = DbStatus::Unknown;
                *db = Some(opened);
                return;
            }
            Err(error) => {
                drop(opened);
                let (fault, message) = classify_db_error(&error);
                self.record_fault(
                    db,
                    catalog,
                    interrupt_state,
                    identity,
                    fault,
                    message,
                    events,
                );
                return;
            }
        };

        let handle = opened.conn().get_interrupt_handle();
        {
            let mut state = lock_interrupt_state(interrupt_state);
            state.install_handle(handle);
        }

        let snapshot = CatalogSnapshot::build(&workspace);
        *catalog = snapshot.clone();
        self.data_version = Some(workspace.data_version);
        self.status = DbStatus::Ready;
        self.fault_identity = None;
        self.freshness_epoch = self.freshness_epoch.saturating_add(1);
        *db = Some(opened);

        events.push(FreshnessEvent::IdentityChanged {
            freshness_epoch: self.freshness_epoch,
            db_dev: identity.0,
            db_ino: identity.1,
            data_version: workspace.data_version,
            catalog: std::sync::Arc::new(snapshot),
        });
    }

    fn record_missing(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        events: &mut Vec<FreshnessEvent>,
    ) {
        self.drop_connection(db, interrupt_state);
        *catalog = CatalogSnapshot::empty();
        self.db_identity = None;
        self.fault_identity = None;
        self.data_version = None;

        if self.status != DbStatus::Missing {
            self.status = DbStatus::Missing;
            self.freshness_epoch = self.freshness_epoch.saturating_add(1);
            events.push(FreshnessEvent::Missing {
                freshness_epoch: self.freshness_epoch,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_fault(
        &mut self,
        db: &mut Option<Db>,
        catalog: &mut CatalogSnapshot,
        interrupt_state: &SharedInterruptState,
        identity: (u64, u64),
        fault: DbFault,
        message: String,
        events: &mut Vec<FreshnessEvent>,
    ) {
        self.drop_connection(db, interrupt_state);
        *catalog = CatalogSnapshot::empty();
        self.data_version = None;
        self.db_identity = Some(identity);

        let status = match fault {
            DbFault::SchemaMismatch => DbStatus::SchemaMismatch,
            DbFault::Corrupted => DbStatus::Corrupted,
        };
        if self.status == status && self.fault_identity == Some(identity) {
            return;
        }
        self.status = status;
        self.fault_identity = Some(identity);
        self.freshness_epoch = self.freshness_epoch.saturating_add(1);
        events.push(match fault {
            DbFault::SchemaMismatch => FreshnessEvent::SchemaMismatch {
                freshness_epoch: self.freshness_epoch,
                message,
            },
            DbFault::Corrupted => FreshnessEvent::Corrupted {
                freshness_epoch: self.freshness_epoch,
                message,
            },
        });
    }

    fn drop_connection(&self, db: &mut Option<Db>, interrupt_state: &SharedInterruptState) {
        {
            let mut state = lock_interrupt_state(interrupt_state);
            state.clear_handle();
        }
        if let Some(connection) = db.take() {
            drop(connection);
        }
    }
}

fn classify_db_error(error: &DbError) -> (DbFault, String) {
    match error {
        DbError::SchemaTooNew { .. } | DbError::SchemaTooOld { .. } => {
            (DbFault::SchemaMismatch, error.to_string())
        }
        DbError::NotInitialized { path } => (
            DbFault::SchemaMismatch,
            format!(
                "{} exists but has no initialized schema (user_version 0); \
                 run `reposearch init`",
                path.display()
            ),
        ),
        DbError::IntegrityCheckFailed(detail) => (
            DbFault::Corrupted,
            format!(
                "index database integrity check failed ({detail}); \
                 back up the data directory and run `reposearch init`"
            ),
        ),
        DbError::Sqlite(inner) if is_corruption(inner) => (
            DbFault::Corrupted,
            format!(
                "index database is corrupt or unreadable ({inner}); \
                 back up the data directory and run `reposearch init`"
            ),
        ),
        _ => (
            DbFault::Corrupted,
            format!("index database could not be opened: {error}"),
        ),
    }
}

fn is_corruption(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(code, _)
            if matches!(
                code.code,
                rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase
            )
    )
}

fn is_transient_sqlite_error(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(code, _)
            if matches!(
                code.code,
                rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
            )
    )
}

fn is_transient_db_error(error: &DbError) -> bool {
    matches!(error, DbError::Sqlite(inner) if is_transient_sqlite_error(inner))
}

fn schema_mismatch_message(found: i64) -> String {
    let supported = reposearch::db::migrations::CURRENT_SCHEMA_VERSION;
    if found > supported {
        format!(
            "index database schema version {found} is newer than supported version {supported}; \
             upgrade reposearch or run `reposearch init`"
        )
    } else {
        format!(
            "index database schema version {found} is older than supported version {supported}; \
             run `reposearch init` to migrate it"
        )
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::{Arc, Mutex},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;
    use crate::worker::db_worker::InterruptState;

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            let path = std::env::temp_dir().join(format!(
                "reposearch-freshness-unit-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create freshness test directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn state() -> SharedInterruptState {
        Arc::new(Mutex::new(InterruptState::new()))
    }

    #[test]
    fn default_poll_intervals_match_d08() {
        assert_eq!(DEFAULT_FOCUSED_POLL_INTERVAL, Duration::from_millis(750));
        assert_eq!(DEFAULT_UNFOCUSED_POLL_INTERVAL, Duration::from_secs(5));
    }

    #[test]
    fn config_edit_bumps_generation_and_rebuilds_extra_ignore_policy() {
        let dir = TestDir::new();
        let mut monitor = FreshnessMonitor::new(dir.path());
        let mut db = None;
        let mut catalog = CatalogSnapshot::empty();
        let state = state();

        let first = monitor.probe(&mut db, &mut catalog, &state);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].kind(), "missing");

        fs::write(
            dir.path().join(CONFIG_FILE_NAME),
            "extra_ignore_globs = [\"*.secret\"]\n\
             extra_secret_globs = [\"*.vault\"]\n",
        )
        .expect("write config");

        let events = monitor.probe(&mut db, &mut catalog, &state);
        let config_event = events
            .iter()
            .find_map(|event| match event {
                FreshnessEvent::ConfigUpdated {
                    config_generation,
                    config,
                    policy,
                } => Some((*config_generation, config, policy)),
                _ => None,
            })
            .expect("ConfigUpdated event");
        assert_eq!(config_event.0, 1);
        assert_eq!(config_event.1.extra_ignore_globs, vec!["*.secret"]);
        assert!(config_event.2.is_extra_ignored(Path::new("notes.secret")));
        assert_eq!(monitor.config_generation(), 1);
    }

    #[test]
    fn missing_transition_bumps_epoch_only_once() {
        let dir = TestDir::new();
        let mut monitor = FreshnessMonitor::new(dir.path());
        let mut db = None;
        let mut catalog = CatalogSnapshot::empty();
        let state = state();

        let first = monitor.probe(&mut db, &mut catalog, &state);
        assert!(matches!(
            first.as_slice(),
            [FreshnessEvent::Missing { freshness_epoch: 1 }]
        ));
        let second = monitor.probe(&mut db, &mut catalog, &state);
        assert!(matches!(second.as_slice(), [FreshnessEvent::Unchanged]));
        assert_eq!(monitor.freshness_epoch(), 1);
    }

    #[test]
    fn schema_errors_are_classified_as_mismatch() {
        let too_new = DbError::SchemaTooNew {
            found: 9,
            supported: 1,
        };
        let (fault, message) = classify_db_error(&too_new);
        assert_eq!(fault, DbFault::SchemaMismatch);
        assert!(message.contains("newer"));

        let too_old = DbError::SchemaTooOld {
            found: 0,
            supported: 1,
        };
        let (fault, message) = classify_db_error(&too_old);
        assert_eq!(fault, DbFault::SchemaMismatch);
        assert!(message.contains("older"));

        let uninitialized = DbError::NotInitialized {
            path: PathBuf::from("/tmp/index.db"),
        };
        let (fault, message) = classify_db_error(&uninitialized);
        assert_eq!(fault, DbFault::SchemaMismatch);
        assert!(message.contains("user_version 0"));
    }
}
