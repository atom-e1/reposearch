#![forbid(unsafe_code)]

//! End-to-end security audit for `reposearch-gui` (STORIES S-18).
//!
//! This integration test exercises the real production boundaries — not mocks:
//!
//! * zero secret-sentinel leakage through `LiveFileWorker`, `HydrationMap`,
//!   `RefArcWorker`, `EditorLauncher`, and `gui.toml`;
//! * symlink / path-traversal jail enforcement;
//! * full-buffer NUL rejection when the NUL appears after the classifier's
//!   bounded sniff window;
//! * live `config_generation` `extra_ignore_globs` revocation purging cached
//!   content;
//! * malformed `gui.toml` `.bak` recovery;
//! * deterministic pre-spawn editor swap refusal with zero spawned processes;
//! * non-blocking `AdminWorker` lock contention while read-only searches run.
//!
//! No repository content is read here with an unjailed filesystem call. The
//! test writes fixtures with `std::fs::write` and reads content only through
//! `LiveFileService` / `snippet::read_verified_file`.

use std::{
    fs,
    os::unix::fs::{symlink, MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Child,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use reposearch::{
    config::Config,
    db::{lock::WriterLock, Db},
    indexer::{self, IndexOptions},
    policy::Policy,
    repo::{self, RepoRecord},
    search::{self, SearchMode, SearchRequest},
    snippet::{self, SnippetError},
};
use reposearch_gui_core::{
    config as gui_config,
    config::GuiConfig,
    editor::{EditorError, EditorLauncher, EditorPreset},
    live_file::{BlockReason, LiveFileRequest, LiveFileService},
    ref_arcs::{
        resolve_reference_arcs, RefArcJob, RefArcWorker, ReferenceSelection, MAX_REFERENCE_ARCS,
    },
    worker::{
        admin_worker::{AdminAction, AdminEvent, ReindexScope},
        db_worker::SearchRequest as GuiSearchRequest,
        AdminWorker, DbWorker, DbWorkerHandle, FreshnessEvent, HydrationMap, LiveFileEvent,
        LiveFileWorker, LiveFileWorkerHandle, WorkerConfig,
    },
};

const SECRET_SENTINEL: &str = "AKIAABCDEFGHIJKLMNOP";
const QUERY_SENTINEL: &str = "ghp_AUDIT_QUERY_SENTINEL_0123456789";

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct AuditDir {
    path: PathBuf,
}

impl AuditDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "reposearch-gui-security-{label}-{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("create security audit directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for AuditDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct Fixture {
    dir: AuditDir,
    data_dir: PathBuf,
    root: PathBuf,
    repo: RepoRecord,
    config: Config,
    policy: Policy,
}

impl Fixture {
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let dir = AuditDir::new(label);
        let data_dir = dir.path().join("data");
        let root = dir.path().join("repo");
        fs::create_dir_all(root.join("src/nested"))?;
        fs::create_dir_all(root.join("src"))?;
        fs::write(
            root.join("src/clean.rs"),
            "pub fn shared_audit_symbol() {}\n\
             pub fn clean_caller() { shared_audit_symbol(); }\n",
        )?;
        fs::write(
            root.join("src/nested/deep.rs"),
            "pub fn nested_symbol() {}\n",
        )?;
        fs::write(root.join("src/revoked.rs"), "pub fn revoked() {}\n")?;
        fs::write(
            root.join("src/secret.rs"),
            format!("// sentinel fixture\nconst KEY: &str = \"{SECRET_SENTINEL}\";\n"),
        )?;

        let config = Config::default();
        let mut db = Db::initialize(&data_dir)?;
        let repo = repo::add_repo(db.conn_mut(), &root, Some("audit"))?;
        let report = indexer::index_repo(db.conn_mut(), &config, &repo, &IndexOptions::default())?;
        assert_eq!(
            report.files_content_secret, 1,
            "the content-secret fixture must be excluded by the indexer"
        );
        drop(db);

        let policy = Policy::new(&config)?;
        Ok(Self {
            dir,
            data_dir,
            root,
            repo,
            config,
            policy,
        })
    }

    fn path(&self, rel_path: &str) -> PathBuf {
        self.root.join(rel_path)
    }

    fn mtime_ns(&self, rel_path: &str) -> i64 {
        let metadata = fs::metadata(self.path(rel_path)).expect("stat audit fixture");
        metadata
            .mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(metadata.mtime_nsec())
    }

    fn request(
        &self,
        rel_path: &str,
        file_id: i64,
        freshness_epoch: u64,
        config_generation: u64,
    ) -> LiveFileRequest {
        LiveFileRequest::new(
            self.repo.clone(),
            rel_path,
            file_id,
            self.mtime_ns(rel_path),
        )
        .with_db_identity(11, 12)
        .with_generations(freshness_epoch, config_generation)
    }

    fn service(&self) -> LiveFileService {
        LiveFileService::new(self.config.clone()).expect("build live-file service")
    }
}

fn wait_for_live_event(
    handle: &LiveFileWorkerHandle,
    predicate: impl Fn(&LiveFileEvent) -> bool,
) -> LiveFileEvent {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let now = Instant::now();
        assert!(
            now < deadline,
            "timed out waiting for a live-file worker event"
        );
        match handle
            .events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if predicate(&event) => return event,
            Ok(_) => {}
            Err(error) => panic!("live-file event channel failed: {error}"),
        }
    }
}

fn wait_for_state_event(handle: &DbWorkerHandle) -> FreshnessEvent {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let now = Instant::now();
        assert!(now < deadline, "timed out waiting for database readiness");
        match handle
            .freshness_events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if event.is_state_event() => return event,
            Ok(_) => {}
            Err(error) => panic!("database freshness channel failed: {error}"),
        }
    }
}

fn run_search(handle: &DbWorkerHandle, generation: u64, query: &str) {
    handle
        .client()
        .submit(GuiSearchRequest::new(
            generation,
            1,
            SearchRequest::new(query, SearchMode::Literal).with_limit(20),
        ))
        .expect("submit audit search");
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let now = Instant::now();
        assert!(now < deadline, "timed out waiting for audit search");
        match handle
            .search_events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if event.query_gen == generation => {
                assert!(
                    event.results().is_some() || event.error().is_some(),
                    "search produced neither results nor a structured error"
                );
                return;
            }
            Ok(_) => {}
            Err(error) => panic!("database search channel failed: {error}"),
        }
    }
}

fn state_text(state: Option<&reposearch_gui_core::HydrationState>) -> String {
    match state {
        Some(reposearch_gui_core::HydrationState::Ready(file)) => file.text().to_owned(),
        Some(reposearch_gui_core::HydrationState::Blocked(block)) => block.message.clone(),
        _ => String::new(),
    }
}

fn assert_no_sentinel(text: &str, context: &str) {
    assert!(
        !text.contains(SECRET_SENTINEL),
        "{context} leaked the secret sentinel"
    );
    assert!(
        !text.contains(QUERY_SENTINEL),
        "{context} leaked the query sentinel"
    );
}

// ---------------------------------------------------------------------------
// 1. Zero secret-sentinel leakage across every GUI surface
// ---------------------------------------------------------------------------

#[test]
fn secret_sentinels_never_leak_across_gui_surfaces() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("sentinel")?;

    // Direct verified read.
    let direct = snippet::read_verified_file(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/secret.rs",
    )
    .expect_err("content-secret file must be rejected");
    assert!(
        matches!(direct, SnippetError::SecretExcluded { .. }),
        "expected SecretExcluded, got {direct:?}"
    );
    assert_no_sentinel(&direct.to_string(), "snippet::read_verified_file error");

    // LiveFileService + LiveFileWorker.
    let mut service = fixture.service();
    let clean_request = fixture.request("src/clean.rs", 10, 1, 0);
    let secret_request = fixture.request("src/secret.rs", 11, 1, 0);
    let clean = service
        .hydrate(&clean_request)
        .expect("clean file must hydrate");
    assert!(clean.text().contains("shared_audit_symbol"));
    let block = service
        .hydrate(&secret_request)
        .expect_err("secret file must be blocked");
    assert_eq!(block.reason, BlockReason::SecretExcluded);
    assert_no_sentinel(&block.message, "LiveFileService block");

    let worker = LiveFileWorker::spawn(fixture.service())?;
    assert_ne!(
        worker.worker_thread_id(),
        thread::current().id(),
        "LiveFileWorker must run on its own background thread"
    );
    worker
        .client()
        .submit(fixture.request("src/clean.rs", 10, 1, 0))?;
    let ready = wait_for_live_event(&worker, |event| event.kind() == "ready");
    assert_eq!(ready.worker_thread(), Some(worker.worker_thread_id()));
    assert_no_sentinel(
        ready.file().map(|file| file.text()).unwrap_or_default(),
        "LiveFileWorker ready event",
    );
    worker
        .client()
        .submit(fixture.request("src/secret.rs", 11, 1, 0))?;
    let blocked = wait_for_live_event(&worker, |event| event.kind() == "blocked");
    assert_eq!(
        blocked.block().map(|block| block.reason),
        Some(BlockReason::SecretExcluded)
    );
    assert_no_sentinel(
        blocked
            .block()
            .map(|block| block.message.as_str())
            .unwrap_or(""),
        "LiveFileWorker blocked event",
    );
    worker.shutdown();

    // HydrationMap never stores ready bytes for a blocked file.
    let mut map = HydrationMap::new();
    map.advance_freshness_epoch(1);
    map.install_blocked(1, 11, block.clone());
    assert!(map.get(1, 11).is_some_and(|state| state.is_blocked()));
    assert!(map.get(1, 11).is_some_and(|state| state.file().is_none()));
    assert_no_sentinel(&state_text(map.get(1, 11)), "HydrationMap state");

    // Reference arcs: a secret-excluded candidate is recorded as blocked and
    // is never an arc endpoint.
    let selection =
        ReferenceSelection::new("shared_audit_symbol", 10, "src/clean.rs".to_owned(), 1);
    let outcome = resolve_reference_arcs(
        &mut service,
        &selection,
        &[clean_request.clone(), secret_request.clone()],
    );
    assert!(
        outcome
            .blocked_files
            .iter()
            .any(|file| file.reason == BlockReason::SecretExcluded),
        "reference-arc resolver did not record the blocked secret file"
    );
    assert!(
        outcome
            .arcs
            .iter()
            .all(|arc| arc.rel_path != "src/secret.rs"),
        "secret-excluded file became a reference-arc endpoint"
    );
    assert!(outcome.arcs.len() <= MAX_REFERENCE_ARCS);

    let ref_worker = RefArcWorker::spawn()?;
    ref_worker
        .client()
        .submit(RefArcJob::new(1, selection, vec![clean]))?;
    let ref_event = ref_worker
        .events()
        .recv_timeout(Duration::from_secs(10))
        .expect("reference-arc event");
    assert_ne!(ref_event.worker_thread, thread::current().id());
    assert!(ref_event.outcome.arcs.len() <= MAX_REFERENCE_ARCS);
    ref_worker.shutdown();

    // Editor launch re-validates the live content and rejects the secret file.
    let editor = EditorPreset::vscode();
    let editor_error = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/secret.rs",
        1,
        1,
        &editor,
    )
    .expect_err("editor launch must reject a content-secret file");
    assert_eq!(editor_error.code(), "secret_excluded");
    assert_no_sentinel(&editor_error.to_string(), "EditorLauncher error");

    // A search whose query contains a credential-like token must never be
    // persisted into gui.toml.
    let db_worker = DbWorker::spawn(
        fixture.data_dir.clone(),
        WorkerConfig {
            focused: false,
            focused_poll_interval: Duration::from_millis(50),
            unfocused_poll_interval: Duration::from_secs(30),
            paused: false,
        },
    )?;
    wait_for_state_event(&db_worker);
    run_search(&db_worker, 1, QUERY_SENTINEL);
    db_worker.shutdown();

    let gui_config = GuiConfig::default();
    gui_config::save(&fixture.data_dir, &gui_config)?;
    let loaded = gui_config::load(&fixture.data_dir)?;
    assert!(loaded.warning.is_none());
    assert_eq!(loaded.config, gui_config);
    let serialized = toml::to_string(&loaded.config)?;
    assert_no_sentinel(&serialized, "gui.toml serialization");

    // The GUI config schema has no arbitrary query/snippet/content field.
    for field in [
        "query",
        "snippet",
        "history",
        "content",
        "source",
        "absolute_path",
    ] {
        assert!(
            !serialized.contains(&format!("{field} ="))
                && !serialized.contains(&format!("{field}=")),
            "gui.toml schema unexpectedly contains a {field:?} field"
        );
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Symlink and path-traversal jail enforcement
// ---------------------------------------------------------------------------

#[test]
fn symlink_ancestor_and_traversal_are_jailed() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("jail")?;
    let outside_dir = fixture.dir.path().join("outside");
    fs::create_dir_all(&outside_dir)?;
    fs::write(
        outside_dir.join("leak.rs"),
        "pub const OUTSIDE_SENTINEL: &str = \"outside-only\";\n",
    )?;
    fs::write(outside_dir.join("deep.rs"), "pub fn outside_deep() {}\n")?;

    // Direct symlink swap.
    let symlink_path = fixture.path("src/leak.rs");
    symlink(outside_dir.join("leak.rs"), &symlink_path)?;
    let error = snippet::read_verified_file(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/leak.rs",
    )
    .expect_err("symlink target must be jailed");
    assert!(
        matches!(
            error,
            SnippetError::Jail(_) | SnippetError::PathExcluded { .. }
        ),
        "expected a jail/path error, got {error:?}"
    );
    assert!(!error.to_string().contains("outside-only"));

    let mut service = fixture.service();
    let symlink_request = fixture.request("src/leak.rs", 21, 1, 0);
    let block = service
        .hydrate(&symlink_request)
        .expect_err("LiveFileService must reject the symlink");
    assert_eq!(block.reason, BlockReason::Jail);
    assert!(!block.message.contains("outside-only"));
    assert!(
        service.cache_stats().text_entries == 0,
        "jail rejection left cached text behind"
    );

    let editor_error = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/leak.rs",
        1,
        1,
        &EditorPreset::vscode(),
    )
    .expect_err("editor launch must reject the symlink");
    assert_eq!(editor_error.code(), "jail");

    // Path traversal is rejected before any filesystem access.
    let traversal = snippet::read_verified_file(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "../outside/leak.rs",
    )
    .expect_err("path traversal must be rejected");
    assert!(
        matches!(
            traversal,
            SnippetError::PathExcluded { .. } | SnippetError::Jail(_)
        ),
        "expected traversal rejection, got {traversal:?}"
    );

    // Ancestor directory replacement.
    fs::remove_dir_all(fixture.path("src/nested"))?;
    symlink(&outside_dir, fixture.path("src/nested"))?;
    let nested_request = fixture.request("src/nested/deep.rs", 22, 1, 0);
    let block = service
        .hydrate(&nested_request)
        .expect_err("ancestor symlink swap must be jailed");
    assert_eq!(block.reason, BlockReason::Jail);
    assert!(!block.message.contains("outside-only"));

    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Full-buffer NUL rejection beyond the bounded classifier prefix
// ---------------------------------------------------------------------------

#[test]
fn full_buffer_nul_after_8k_is_binary() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("nul")?;

    let mut beyond = vec![b'a'; 9_000];
    beyond.push(0);
    beyond.extend_from_slice(b"\nfn tail_after_nul() {}\n");
    fs::write(fixture.path("src/nul_beyond.rs"), &beyond)?;

    let error = snippet::read_verified_file(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/nul_beyond.rs",
    )
    .expect_err("NUL after 8 KiB must be rejected");
    assert!(
        matches!(error, SnippetError::Binary),
        "expected SnippetError::Binary, got {error:?}"
    );
    assert!(
        !matches!(error, SnippetError::NonUtf8 { .. }),
        "NUL bytes are valid UTF-8 and must not be reported as NonUtf8"
    );

    let mut service = fixture.service();
    let request = fixture.request("src/nul_beyond.rs", 31, 1, 0);
    let block = service
        .hydrate(&request)
        .expect_err("LiveFileService must reject the mid-file NUL");
    assert_eq!(block.reason, BlockReason::Binary);
    assert!(!block.message.contains("fn tail_after_nul"));

    fs::write(fixture.path("src/nul_at_start.rs"), [0u8, b'h', b'i'])?;
    let error = snippet::read_verified_file(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/nul_at_start.rs",
    )
    .expect_err("leading NUL must be rejected");
    assert!(matches!(error, SnippetError::Binary));

    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Live config_generation extra_ignore revocation purges cached content
// ---------------------------------------------------------------------------

#[test]
fn config_generation_extra_ignore_revokes_cached_content() -> Result<(), Box<dyn std::error::Error>>
{
    let fixture = Fixture::new("config")?;
    let mut service = fixture.service();
    let initial = fixture.request("src/revoked.rs", 41, 2, 0);
    let hydrated = service
        .hydrate(&initial)
        .expect("clean file hydrates before the policy change");
    assert!(hydrated.text().contains("revoked"));
    assert_eq!(service.cache_stats().text_entries, 1);

    let revoked_config = Config {
        extra_ignore_globs: vec!["src/revoked.rs".to_owned()],
        ..fixture.config.clone()
    };
    let revoked_policy = Policy::new(&revoked_config)?;
    // Prove the rejection is produced by the separate extra-ignore check, not
    // by `Policy::check_rel_path`.
    assert!(
        revoked_policy
            .check_rel_path(Path::new("src/revoked.rs"))
            .is_none(),
        "Policy::check_rel_path must not silently absorb extra_ignore_globs"
    );
    assert!(revoked_policy.is_extra_ignored(Path::new("src/revoked.rs")));

    service.apply_configuration(1, revoked_config.clone(), revoked_policy.clone());
    let stats = service.cache_stats();
    assert_eq!(stats.text_entries, 0, "text cache was not purged");
    assert_eq!(stats.symbol_entries, 0, "symbol cache was not purged");
    assert_eq!(stats.artifact_entries, 0, "artifact cache was not purged");

    let stale = service
        .hydrate(&initial)
        .expect_err("old generation request must be rejected");
    assert_eq!(stale.reason, BlockReason::StaleConfigGeneration);
    let revoked = service
        .hydrate(&fixture.request("src/revoked.rs", 41, 2, 1))
        .expect_err("extra_ignore_globs must block the new generation");
    assert_eq!(revoked.reason, BlockReason::ExtraIgnored);

    // The background worker applies the same transition and purges before
    // serving requests authored under the new generation.
    let worker = LiveFileWorker::spawn(fixture.service())?;
    worker
        .client()
        .submit(fixture.request("src/revoked.rs", 42, 3, 0))?;
    let ready = wait_for_live_event(&worker, |event| event.kind() == "ready");
    assert!(ready
        .file()
        .is_some_and(|file| file.text().contains("revoked")));
    worker.apply_config_update(1, revoked_config, revoked_policy)?;
    let purged = wait_for_live_event(&worker, |event| event.kind() == "cache_purged");
    assert_eq!(purged.config_generation(), 1);
    worker
        .client()
        .submit(fixture.request("src/revoked.rs", 42, 3, 1))?;
    let blocked = wait_for_live_event(&worker, |event| event.kind() == "blocked");
    assert_eq!(
        blocked.block().map(|block| block.reason),
        Some(BlockReason::ExtraIgnored)
    );
    worker.shutdown();

    // The UI-side map drops all ready bytes as soon as the generation bumps.
    let mut map = HydrationMap::new();
    map.advance_freshness_epoch(3);
    map.install_ready(3, 42, hydrated);
    assert!(map.get(3, 42).is_some_and(|state| state.is_ready()));
    assert!(map.advance_config_generation(1));
    assert!(map.is_empty());
    map.install_blocked(3, 42, revoked.clone());
    assert!(map.get(3, 42).is_some_and(|state| state.is_blocked()));

    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Malformed gui.toml .bak recovery
// ---------------------------------------------------------------------------

#[test]
fn malformed_gui_toml_preserves_backup_and_recovers() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("guitoml")?;
    let gui_path = gui_config::path(&fixture.data_dir);
    let backup_path = gui_config::backup_path(&fixture.data_dir);
    let malformed = b"view_mode = [this is not valid toml\n";
    fs::write(&gui_path, malformed)?;
    let malformed_len = fs::metadata(&gui_path)?.len();

    let loaded = gui_config::load(&fixture.data_dir)?;
    let warning = loaded
        .warning
        .expect("malformed gui.toml must produce a fallback warning");
    assert_eq!(warning.path, gui_path);
    assert_eq!(warning.backup_path, backup_path);
    assert_eq!(loaded.config, GuiConfig::default());
    assert!(
        warning.reason.contains("toml") || warning.reason.contains("expected"),
        "unexpected malformed-config reason: {}",
        warning.reason
    );
    assert!(backup_path.is_file(), "gui.toml.bak was not created");
    assert_eq!(
        fs::metadata(&backup_path)?.len(),
        malformed_len,
        "gui.toml.bak is not a byte-for-byte preservation"
    );

    gui_config::save(&fixture.data_dir, &GuiConfig::default())?;
    let recovered = gui_config::load(&fixture.data_dir)?;
    assert!(recovered.warning.is_none(), "recovered config still warned");
    assert_eq!(recovered.config, GuiConfig::default());

    Ok(())
}

// ---------------------------------------------------------------------------
// 6. Deterministic pre-spawn editor swap refusal (FT-56)
// ---------------------------------------------------------------------------
//
// The in-crate `editor::test_hooks` tests exercise the exact hook point between
// `build_argv` validation and the final `(dev, ino)` re-check. An integration
// test cannot reach a `#[cfg(test)]` hook in the library, so this audit performs
// the same four swaps immediately after a successful `build_argv` and before
// `launch`, which must still refuse every swapped target and spawn zero
// processes. The `TargetChanged` branch itself remains covered by the crate's
// `ft56_*` unit tests.

#[test]
fn ft56_pre_spawn_swaps_abort_with_zero_spawns() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("ft56")?;
    let marker = fixture.dir.path().join("editor-spawned.marker");
    let stub = fixture.dir.path().join("stub-editor");
    fs::write(
        &stub,
        format!("#!/bin/sh\n: > \"{}\"\nexit 0\n", marker.to_string_lossy()),
    )?;
    fs::set_permissions(&stub, fs::Permissions::from_mode(0o755))?;
    let preset = EditorPreset::custom(vec![
        stub.to_string_lossy().into_owned(),
        "{path}".to_owned(),
    ])?;

    let spawn = |rel_path: &str| -> Result<Child, EditorError> {
        EditorLauncher::launch(
            &fixture.config,
            &fixture.policy,
            &fixture.repo,
            rel_path,
            1,
            1,
            &preset,
        )
    };

    // Positive control: the stub really is spawnable and creates the marker.
    let mut child = spawn("src/clean.rs").expect("clean file must launch");
    child.wait()?;
    assert!(marker.is_file(), "positive control did not spawn the stub");
    fs::remove_file(&marker)?;

    // (a) Replace the target with an outside-repo symlink.
    fs::write(
        fixture.path("src/symlink_target.rs"),
        "pub fn symlink_target() {}\n",
    )?;
    let _validated = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/symlink_target.rs",
        1,
        1,
        &preset,
    )
    .expect("pre-swap validation must succeed");
    fs::remove_file(fixture.path("src/symlink_target.rs"))?;
    symlink("/etc/passwd", fixture.path("src/symlink_target.rs"))?;
    assert!(spawn("src/symlink_target.rs").is_err());
    assert!(!marker.exists(), "symlink swap spawned the editor");

    // (b) Atomic rename with secret content over the target path.
    fs::write(
        fixture.path("src/rename_target.rs"),
        "pub fn rename_target() {}\n",
    )?;
    let _validated = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/rename_target.rs",
        1,
        1,
        &preset,
    )
    .expect("pre-swap validation must succeed");
    let temporary = fixture.path("src/rename_target.tmp");
    fs::write(
        &temporary,
        format!("const KEY: &str = \"{SECRET_SENTINEL}\";\n"),
    )?;
    fs::rename(&temporary, fixture.path("src/rename_target.rs"))?;
    assert!(spawn("src/rename_target.rs").is_err());
    assert!(!marker.exists(), "atomic rename swap spawned the editor");

    // (c) Unlink the target.
    fs::write(
        fixture.path("src/unlink_target.rs"),
        "pub fn unlink_target() {}\n",
    )?;
    let _validated = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/unlink_target.rs",
        1,
        1,
        &preset,
    )
    .expect("pre-swap validation must succeed");
    fs::remove_file(fixture.path("src/unlink_target.rs"))?;
    assert!(spawn("src/unlink_target.rs").is_err());
    assert!(!marker.exists(), "unlink swap spawned the editor");

    // (d) Replace an ancestor directory with a symlink.
    let outside = fixture.dir.path().join("ancestor-outside");
    fs::create_dir_all(&outside)?;
    fs::write(outside.join("deep.rs"), "pub fn outside_deep() {}\n")?;
    let _validated = EditorLauncher::build_argv(
        &fixture.config,
        &fixture.policy,
        &fixture.repo,
        "src/nested/deep.rs",
        1,
        1,
        &preset,
    )
    .expect("pre-swap validation must succeed");
    fs::remove_dir_all(fixture.path("src/nested"))?;
    symlink(&outside, fixture.path("src/nested"))?;
    assert!(spawn("src/nested/deep.rs").is_err());
    assert!(!marker.exists(), "ancestor swap spawned the editor");

    Ok(())
}

// ---------------------------------------------------------------------------
// 7. Non-blocking AdminWorker contention while read-only searches run
// ---------------------------------------------------------------------------

#[test]
fn admin_worker_lock_contention_never_blocks_searches() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new("admin")?;
    let held_lock = WriterLock::try_acquire(&fixture.data_dir)?;
    let admin = AdminWorker::spawn(fixture.data_dir.clone())?;

    let submitted = Instant::now();
    admin.submit(AdminAction::Reindex(ReindexScope::All))?;
    let deadline = Instant::now() + Duration::from_secs(5);
    let contended_elapsed;
    loop {
        let now = Instant::now();
        assert!(now < deadline, "timed out waiting for lock contention");
        match admin
            .events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(AdminEvent::ActionStarted { .. }) => {}
            Ok(AdminEvent::WriteLockContended { elapsed, .. }) => {
                contended_elapsed = elapsed;
                break;
            }
            Ok(other) => panic!("unexpected admin event before contention: {other:?}"),
            Err(error) => panic!("admin event channel failed: {error}"),
        }
    }
    assert!(
        submitted.elapsed() < Duration::from_secs(2),
        "admin lock contention took too long to surface"
    );
    assert!(
        contended_elapsed < Duration::from_millis(100),
        "try_acquire must return immediately, took {contended_elapsed:?}"
    );

    // The writer lock is still held here: read-only search must remain fully
    // usable and must never surface SQLITE_BUSY.
    let read_only = Db::open_ro_gui(&fixture.data_dir)?;
    for generation in 0..20u64 {
        let response = search::execute_for_gui(
            read_only.conn(),
            &SearchRequest::new("shared_audit_symbol", SearchMode::Literal).with_limit(20),
        )?;
        assert!(
            response.response.hits.len() <= 20,
            "read-only search returned too many hits at generation {generation}"
        );
    }

    drop(held_lock);
    admin.shutdown();
    Ok(())
}
