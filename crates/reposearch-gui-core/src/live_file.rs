#![forbid(unsafe_code)]

//! Identity-pinned live-file hydration with bounded caches (SPEC D-04, D-06,
//! D-06b, STORIES S-07/S-08).
//!
//! [`LiveFileService`] is the **only** module allowed to perform repository
//! content I/O in the GUI crates. It is owned exclusively by a background
//! [`crate::worker::live_file_worker::LiveFileWorker`]; the UI never calls it
//! directly and never touches the filesystem for content.
//!
//! # Cache identity
//!
//! Every cached artifact is keyed by the complete tuple
//! `(db_dev, db_ino, freshness_epoch, repo_root_dev, repo_root_ino, rel_path,
//! file_id, live_dev, live_ino, live_mtime_ns, live_ctime_ns,
//! live_size_bytes, config_generation)`. Caches are purged wholesale when the
//! database identity changes or `config_generation` bumps, so a rebuilt index
//! that reuses `file_id`s can never serve old bytes.
//!
//! # Jailed revalidation
//!
//! A cache lookup always performs a **zero-byte** re-resolution first:
//!
//! 1. [`Policy::check_rel_path`] against the current policy,
//! 2. [`Policy::is_extra_ignored`] as a distinct additive check, and
//! 3. [`reposearch::secure_fs::open_repo_root`] pinned to the persisted root
//!    `(dev, ino)` followed by
//!    [`reposearch::secure_fs::resolve_regular_file`] (`O_NOFOLLOW` traversal,
//!    regular files only).
//!
//! The code never `fstat`s a retained descriptor and never calls unjailed
//! `std::fs::metadata` on repository content. A changed live tuple produces a
//! different key, which falls back to
//! [`reposearch::snippet::read_verified_file`] (full-buffer NUL scan,
//! binary/UTF-8 checks, size cap, and whole-file secret scan). Any block or
//! error evicts every text/symbol/highlight/minimap artifact for that
//! `file_id` before a [`LiveFileBlock`] is returned.
//!
//! # Memory bounds
//!
//! Three byte-bounded LRUs are maintained:
//!
//! - text: at most 16 MiB and 64 files,
//! - symbols: at most 4 MiB, and
//! - highlight + minimap artifacts: at most 4 MiB.
//!
//! Eviction is `O(1)` amortized through an intrusive doubly-linked LRU list,
//! never a full scan.

use std::{
    collections::HashMap, hash::Hash, mem::size_of, ops::Range, os::fd::AsFd, path::Path, sync::Arc,
};

use reposearch::{
    config::Config,
    policy::{Policy, PolicyError, SkipReason},
    repo::RepoRecord,
    secure_fs::{self, JailError},
    snippet::{self, SnippetError},
};
use rustix::fs::Stat;

use crate::{
    lexer::{self, HighlightSet, Symbol},
    minimap::MinimapSummary,
};

/// The UI-side hydration LRU is defined beside the worker (STORIES S-07) and
/// re-exported here as well, matching SPEC D-04's `live_file::HydrationMap`
/// terminology.
pub use crate::worker::live_file_worker::{HydrationMap, HydrationState};

/// Text-cache byte budget (D-06).
pub const TEXT_CACHE_BYTE_BUDGET: usize = 16 * 1024 * 1024;
/// Text-cache file budget (D-06).
pub const TEXT_CACHE_FILE_BUDGET: usize = 64;
/// Symbol-cache byte budget (D-06).
pub const SYMBOL_CACHE_BYTE_BUDGET: usize = 4 * 1024 * 1024;
/// Highlight/minimap-cache byte budget (D-06).
pub const ARTIFACT_CACHE_BYTE_BUDGET: usize = 4 * 1024 * 1024;
/// Soft entry cap for the symbol cache. The byte budget is authoritative.
pub const SYMBOL_CACHE_ENTRY_BUDGET: usize = 512;
/// Soft entry cap for the highlight/minimap cache. The byte budget is
/// authoritative.
pub const ARTIFACT_CACHE_ENTRY_BUDGET: usize = 512;

/// Full identity pinned to every cache entry (D-06).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiveFileCacheKey {
    /// Database file `st_dev`.
    pub db_dev: u64,
    /// Database file `st_ino`.
    pub db_ino: u64,
    /// Freshness epoch under which the entry was produced.
    pub freshness_epoch: u64,
    /// Repository root `st_dev` captured at registration.
    pub repo_root_dev: u64,
    /// Repository root `st_ino` captured at registration.
    pub repo_root_ino: u64,
    /// Repository-relative path.
    pub rel_path: String,
    /// Indexed `files.id`.
    pub file_id: i64,
    /// Live file `st_dev`.
    pub live_dev: u64,
    /// Live file `st_ino`.
    pub live_ino: u64,
    /// Live file `st_mtime` in nanoseconds.
    pub live_mtime_ns: i64,
    /// Live file `st_ctime` in nanoseconds.
    pub live_ctime_ns: i64,
    /// Live file `st_size` in bytes.
    pub live_size_bytes: u64,
    /// Configuration generation under which the entry was produced.
    pub config_generation: u64,
}

/// Structured reason a file could not be hydrated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockReason {
    /// The whole live file contains a high-confidence credential pattern.
    SecretExcluded,
    /// The D-15 path policy excluded the path.
    PathExcluded,
    /// The additive `extra_ignore_globs` policy excluded the path.
    ExtraIgnored,
    /// The jailed `O_NOFOLLOW` resolution rejected the path/root.
    Jail,
    /// The file exceeded `max_file_size_bytes`.
    FileTooLarge,
    /// The full-buffer NUL scan or bounded binary sniff classified the file as
    /// binary.
    Binary,
    /// The file is not valid UTF-8.
    NonUtf8,
    /// An I/O error occurred after the jailed open.
    Io,
    /// The target changed between zero-byte revalidation and the verified
    /// read.
    IdentityChanged,
    /// The request was authored under an older configuration generation.
    StaleConfigGeneration,
    /// Another structured failure (database/policy/unknown).
    Other,
}

impl BlockReason {
    /// Stable machine-readable code for the UI.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SecretExcluded => "secret_excluded",
            Self::PathExcluded => "path_excluded",
            Self::ExtraIgnored => "extra_ignored",
            Self::Jail => "jail",
            Self::FileTooLarge => "file_too_large",
            Self::Binary => "binary",
            Self::NonUtf8 => "non_utf8",
            Self::Io => "io",
            Self::IdentityChanged => "identity_changed",
            Self::StaleConfigGeneration => "stale_config_generation",
            Self::Other => "other",
        }
    }
}

/// One structured hydration failure. No file bytes are ever attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveFileBlock {
    /// Machine-readable failure class.
    pub reason: BlockReason,
    /// Human-readable diagnostic.
    pub message: String,
}

impl LiveFileBlock {
    /// Creates a block.
    pub fn new(reason: BlockReason, message: impl Into<String>) -> Self {
        Self {
            reason,
            message: message.into(),
        }
    }

    /// Stable machine-readable code.
    pub fn code(&self) -> &'static str {
        self.reason.as_str()
    }
}

/// Highlight and minimap artifacts cached together (D-06's fourth budget).
#[derive(Debug, Clone)]
pub struct HighlightArtifacts {
    /// Syntax-highlight spans for the live text.
    pub highlights: Arc<HighlightSet>,
    /// Compact minimap including match ticks and enclosing-symbol index.
    pub minimap: Arc<MinimapSummary>,
}

impl HighlightArtifacts {
    /// Approximate retained heap bytes for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.highlights.estimated_bytes() + self.minimap.estimated_bytes()
    }
}

/// Fully verified, cached live-file view returned to the UI worker.
#[derive(Debug, Clone)]
pub struct HydratedFile {
    /// Indexed `files.id`.
    pub file_id: i64,
    /// Freshness epoch copied from the request.
    pub freshness_epoch: u64,
    /// Configuration generation copied from the request.
    pub config_generation: u64,
    /// Database identity under which this view was produced.
    pub db_dev: u64,
    /// Database identity under which this view was produced.
    pub db_ino: u64,
    /// Repository root identity captured at registration.
    pub repo_root_dev: u64,
    /// Repository root identity captured at registration.
    pub repo_root_ino: u64,
    /// Repository-relative path.
    pub rel_path: String,
    /// Live file `st_dev`.
    pub live_dev: u64,
    /// Live file `st_ino`.
    pub live_ino: u64,
    /// Live file `st_mtime` in nanoseconds.
    pub live_mtime_ns: i64,
    /// Live file `st_ctime` in nanoseconds.
    pub live_ctime_ns: i64,
    /// Live file `st_size` in bytes.
    pub live_size_bytes: u64,
    /// Indexed `files.mtime_ns`.
    pub indexed_mtime_ns: i64,
    /// True when `live_mtime_ns != indexed_mtime_ns`.
    pub stale: bool,
    /// Complete verified UTF-8 text.
    pub content: Arc<str>,
    /// Lexical symbols extracted from `content`.
    pub symbols: Arc<[Symbol]>,
    /// Syntax-highlight spans for `content`.
    pub highlights: Arc<HighlightSet>,
    /// Minimap summary with match-line ticks and enclosing-symbol lookup.
    pub minimap: Arc<MinimapSummary>,
    /// The exact full-identity key that produced this view.
    pub cache_key: LiveFileCacheKey,
}

impl HydratedFile {
    /// Complete verified text.
    pub fn text(&self) -> &str {
        &self.content
    }

    /// True when the live file differs from the indexed `mtime_ns`.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// Number of logical lines in the verified text.
    pub fn line_count(&self) -> usize {
        self.minimap.line_count()
    }

    /// Innermost lexical symbol enclosing a 1-based line.
    pub fn enclosing_symbol(&self, line: usize) -> Option<&Symbol> {
        self.minimap.enclosing_symbol(line)
    }

    /// Approximate retained heap bytes for UI-side accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.content.len()
            + self
                .symbols
                .iter()
                .map(Symbol::estimated_bytes)
                .sum::<usize>()
            + self.highlights.estimated_bytes()
            + self.minimap.estimated_bytes()
            + self.cache_key.rel_path.len()
    }
}

/// One hydration request from the UI (never performs I/O itself).
#[derive(Debug, Clone)]
pub struct LiveFileRequest {
    /// Indexed `files.id`.
    pub file_id: i64,
    /// Database file `st_dev` from the current catalog epoch.
    pub db_dev: u64,
    /// Database file `st_ino` from the current catalog epoch.
    pub db_ino: u64,
    /// Freshness epoch the UI is currently displaying.
    pub freshness_epoch: u64,
    /// Configuration generation the UI is currently using.
    pub config_generation: u64,
    /// Registered repository record (root identity included).
    pub repo: RepoRecord,
    /// Repository-relative path.
    pub rel_path: String,
    /// Indexed `files.mtime_ns` used only to compute the stale badge.
    pub indexed_mtime_ns: i64,
    /// 1-based match lines for minimap ticks.
    pub match_lines: Vec<usize>,
}

impl LiveFileRequest {
    /// Creates a request with zeroed generations/identity and no ticks.
    pub fn new(
        repo: RepoRecord,
        rel_path: impl Into<String>,
        file_id: i64,
        indexed_mtime_ns: i64,
    ) -> Self {
        Self {
            file_id,
            db_dev: 0,
            db_ino: 0,
            freshness_epoch: 0,
            config_generation: 0,
            repo,
            rel_path: rel_path.into(),
            indexed_mtime_ns,
            match_lines: Vec::new(),
        }
    }

    /// Sets the database identity.
    pub fn with_db_identity(mut self, db_dev: u64, db_ino: u64) -> Self {
        self.db_dev = db_dev;
        self.db_ino = db_ino;
        self
    }

    /// Sets the freshness epoch and configuration generation.
    pub fn with_generations(mut self, freshness_epoch: u64, config_generation: u64) -> Self {
        self.freshness_epoch = freshness_epoch;
        self.config_generation = config_generation;
        self
    }

    /// Sets the 1-based match lines used for minimap ticks.
    pub fn with_match_lines(mut self, match_lines: impl Into<Vec<usize>>) -> Self {
        self.match_lines = match_lines.into();
        self
    }
}

/// Cache occupancy and work counters (used by FT-27/PS-05 assertions).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveFileCacheStats {
    /// Cached text entries.
    pub text_entries: usize,
    /// Retained text content bytes.
    pub text_bytes: usize,
    /// Cached symbol entries.
    pub symbol_entries: usize,
    /// Retained symbol bytes.
    pub symbol_bytes: usize,
    /// Cached highlight/minimap entries.
    pub artifact_entries: usize,
    /// Retained highlight/minimap bytes.
    pub artifact_bytes: usize,
    /// Number of full `read_verified_file` calls.
    pub verified_reads: u64,
    /// Number of zero-byte jailed revalidations.
    pub revalidations: u64,
}

/// Identity-pinned, byte-bounded live-file service (D-06).
///
/// This type is intentionally not `Clone`, `Send`-shared, or reachable from a
/// [`LiveFileWorkerHandle`](crate::worker::live_file_worker::LiveFileWorkerHandle):
/// the background worker owns the single instance.
pub struct LiveFileService {
    config: Config,
    policy: Policy,
    config_generation: u64,
    db_identity: Option<(u64, u64)>,
    text_cache: ByteLruCache<LiveFileCacheKey, Arc<str>>,
    symbol_cache: ByteLruCache<LiveFileCacheKey, Arc<[Symbol]>>,
    artifact_cache: ByteLruCache<LiveFileCacheKey, Arc<HighlightArtifacts>>,
    verified_reads: u64,
    revalidations: u64,
}

impl LiveFileService {
    /// Builds a service from `config` with the D-06 default budgets.
    pub fn new(config: Config) -> Result<Self, PolicyError> {
        let policy = Policy::new(&config)?;
        Ok(Self::with_policy(config, policy))
    }

    /// Builds a service from an already compiled policy.
    pub fn with_policy(config: Config, policy: Policy) -> Self {
        Self::with_cache_budgets(
            config,
            policy,
            TEXT_CACHE_BYTE_BUDGET,
            TEXT_CACHE_FILE_BUDGET,
            SYMBOL_CACHE_BYTE_BUDGET,
            ARTIFACT_CACHE_BYTE_BUDGET,
        )
    }

    /// Builds a service with explicit byte/entry budgets.
    ///
    /// Production callers use [`LiveFileService::new`]; the explicit form is
    /// used by memory-bound tests and benchmark harnesses.
    pub fn with_cache_budgets(
        config: Config,
        policy: Policy,
        text_bytes: usize,
        text_entries: usize,
        symbol_bytes: usize,
        artifact_bytes: usize,
    ) -> Self {
        Self {
            config,
            policy,
            config_generation: 0,
            db_identity: None,
            text_cache: ByteLruCache::new(text_bytes, text_entries),
            symbol_cache: ByteLruCache::new(symbol_bytes, SYMBOL_CACHE_ENTRY_BUDGET),
            artifact_cache: ByteLruCache::new(artifact_bytes, ARTIFACT_CACHE_ENTRY_BUDGET),
            verified_reads: 0,
            revalidations: 0,
        }
    }

    /// Current configuration generation.
    pub fn config_generation(&self) -> u64 {
        self.config_generation
    }

    /// Current database identity, once observed.
    pub fn db_identity(&self) -> Option<(u64, u64)> {
        self.db_identity
    }

    /// Applies a `FreshnessEvent::ConfigUpdated` transition.
    ///
    /// A generation bump or configuration change purges every cache
    /// wholesale before requests authored under the new generation can run.
    pub fn apply_configuration(&mut self, config_generation: u64, config: Config, policy: Policy) {
        if config_generation < self.config_generation {
            // Out-of-order control event: never roll the policy backwards.
            return;
        }
        if config_generation != self.config_generation || config != self.config {
            self.purge_all();
        }
        self.config_generation = config_generation;
        self.config = config;
        self.policy = policy;
    }

    /// Records the current database identity, purging caches on change.
    ///
    /// Returns `true` when a wholesale purge was performed.
    pub fn set_db_identity(&mut self, db_dev: u64, db_ino: u64) -> bool {
        let new_identity = (db_dev, db_ino);
        match self.db_identity {
            Some(identity) if identity == new_identity => false,
            Some(_) => {
                self.db_identity = Some(new_identity);
                self.purge_all();
                true
            }
            None => {
                self.db_identity = Some(new_identity);
                false
            }
        }
    }

    /// Forgets the database identity and purges caches (for `Missing` events).
    pub fn clear_db_identity(&mut self) -> bool {
        if self.db_identity.take().is_some() {
            self.purge_all();
            true
        } else {
            false
        }
    }

    /// Purges every cached text/symbol/highlight/minimap entry.
    pub fn purge_all(&mut self) {
        self.text_cache.clear();
        self.symbol_cache.clear();
        self.artifact_cache.clear();
    }

    /// Evicts every artifact belonging to `file_id`.
    pub fn evict_file(&mut self, file_id: i64) {
        self.text_cache.remove_where(|key| key.file_id == file_id);
        self.symbol_cache.remove_where(|key| key.file_id == file_id);
        self.artifact_cache
            .remove_where(|key| key.file_id == file_id);
    }

    /// Evicts superseded identities for `file_id`, preserving `keep`.
    ///
    /// Called on a content-cache miss, which is exactly the edit / atomic
    /// rename / epoch-change case: the previous entry for this logical file is
    /// removed instead of lingering until generic LRU pressure.
    fn evict_file_except(&mut self, file_id: i64, keep: &LiveFileCacheKey) {
        self.text_cache
            .remove_where(|key| key.file_id == file_id && key != keep);
        self.symbol_cache
            .remove_where(|key| key.file_id == file_id && key != keep);
        self.artifact_cache
            .remove_where(|key| key.file_id == file_id && key != keep);
    }

    /// Current cache occupancy and work counters.
    pub fn cache_stats(&self) -> LiveFileCacheStats {
        LiveFileCacheStats {
            text_entries: self.text_cache.len(),
            text_bytes: self.text_cache.bytes(),
            symbol_entries: self.symbol_cache.len(),
            symbol_bytes: self.symbol_cache.bytes(),
            artifact_entries: self.artifact_cache.len(),
            artifact_bytes: self.artifact_cache.bytes(),
            verified_reads: self.verified_reads,
            revalidations: self.revalidations,
        }
    }

    /// Hydrates one file, returning either a verified cached view or a
    /// structured, byte-free block.
    ///
    /// This method performs filesystem I/O and must only be called from the
    /// background `LiveFileWorker` thread.
    pub fn hydrate(
        &mut self,
        request: &LiveFileRequest,
    ) -> Result<Arc<HydratedFile>, LiveFileBlock> {
        if request.config_generation != self.config_generation {
            self.evict_file(request.file_id);
            return Err(LiveFileBlock::new(
                BlockReason::StaleConfigGeneration,
                format!(
                    "request config generation {} does not match active generation {}",
                    request.config_generation, self.config_generation
                ),
            ));
        }

        if self.db_identity != Some((request.db_dev, request.db_ino)) {
            self.set_db_identity(request.db_dev, request.db_ino);
        }

        let rel_path = Path::new(&request.rel_path);
        if let Some(reason) = self.policy.check_rel_path(rel_path) {
            self.evict_file(request.file_id);
            let block_reason = match reason {
                SkipReason::SecretPath | SkipReason::ContentSecret => BlockReason::SecretExcluded,
                _ => BlockReason::PathExcluded,
            };
            return Err(LiveFileBlock::new(
                block_reason,
                format!(
                    "path {:?} is excluded by the security policy ({})",
                    request.rel_path,
                    reason.as_str()
                ),
            ));
        }
        if self.policy.is_extra_ignored(rel_path) {
            self.evict_file(request.file_id);
            return Err(LiveFileBlock::new(
                BlockReason::ExtraIgnored,
                format!("path {:?} matches extra_ignore_globs", request.rel_path),
            ));
        }

        let resolved = secure_fs::open_repo_root(
            &request.repo.root_path,
            Some((request.repo.root_dev as u64, request.repo.root_ino as u64)),
        )
        .and_then(|(root_fd, _dev, _ino)| {
            secure_fs::resolve_regular_file(root_fd.as_fd(), &request.rel_path)
        });
        let (resolved_file, stat) = match resolved {
            Ok(resolved) => resolved,
            Err(error) => {
                self.evict_file(request.file_id);
                return Err(block_from_jail(error));
            }
        };
        // The descriptor is used only for the fresh `fstat` performed inside
        // `resolve_regular_file`; it is never retained or re-stat'ed later.
        drop(resolved_file);
        self.revalidations = self.revalidations.saturating_add(1);

        let live = LiveStat::from_stat(&stat);
        let key = LiveFileCacheKey {
            db_dev: request.db_dev,
            db_ino: request.db_ino,
            freshness_epoch: request.freshness_epoch,
            repo_root_dev: request.repo.root_dev as u64,
            repo_root_ino: request.repo.root_ino as u64,
            rel_path: request.rel_path.clone(),
            file_id: request.file_id,
            live_dev: live.dev,
            live_ino: live.ino,
            live_mtime_ns: live.mtime_ns,
            live_ctime_ns: live.ctime_ns,
            live_size_bytes: live.size_bytes,
            config_generation: request.config_generation,
        };

        let cached_text = self.text_cache.get(&key).cloned();
        let cached_symbols = self.symbol_cache.get(&key).cloned();
        let cached_artifacts = self.artifact_cache.get(&key).cloned();
        if cached_text.is_none() {
            // The live tuple changed (or the text entry was already evicted).
            // Drop every older identity for this `file_id` before reading the
            // new bytes so a reused id can never retain an old artifact.
            self.evict_file_except(request.file_id, &key);
        }

        let content = match cached_text {
            Some(content) => content,
            None => {
                self.verified_reads = self.verified_reads.saturating_add(1);
                let verified = match snippet::read_verified_file(
                    &self.config,
                    &self.policy,
                    &request.repo,
                    &request.rel_path,
                ) {
                    Ok(verified) => verified,
                    Err(error) => {
                        self.evict_file(request.file_id);
                        return Err(block_from_snippet(error));
                    }
                };
                if verified.live_dev != live.dev
                    || verified.live_ino != live.ino
                    || verified.current_mtime_ns != live.mtime_ns
                    || verified.current_ctime_ns != live.ctime_ns
                    || verified.size_bytes != live.size_bytes
                {
                    self.evict_file(request.file_id);
                    return Err(LiveFileBlock::new(
                        BlockReason::IdentityChanged,
                        format!(
                            "file {:?} changed between zero-byte revalidation and verified read",
                            request.rel_path
                        ),
                    ));
                }
                let content: Arc<str> = Arc::from(verified.content);
                self.text_cache
                    .insert(key.clone(), Arc::clone(&content), content.len());
                content
            }
        };

        let mut pending_highlights: Option<HighlightSet> = None;
        let symbols = match cached_symbols {
            Some(symbols) => symbols,
            None => {
                let analysis = lexer::analyze(&request.rel_path, &content);
                let symbols: Arc<[Symbol]> = Arc::from(analysis.symbols);
                let bytes = symbols.iter().map(Symbol::estimated_bytes).sum::<usize>();
                self.symbol_cache
                    .insert(key.clone(), Arc::clone(&symbols), bytes);
                pending_highlights = Some(analysis.highlights);
                symbols
            }
        };

        let artifacts = match cached_artifacts {
            Some(artifacts) if artifacts.minimap.matches_match_lines(&request.match_lines) => {
                artifacts
            }
            Some(artifacts) => {
                // The file bytes/symbols/highlights are identity-stable, but
                // the minimap's match ticks belong to the currently displayed
                // hit set. Rebuild only the ticks-bearing summary (no file
                // reread, no re-lex) when the query changed under the same
                // freshness epoch.
                let minimap = MinimapSummary::build(&content, &symbols, &request.match_lines);
                let artifacts = Arc::new(HighlightArtifacts {
                    highlights: Arc::clone(&artifacts.highlights),
                    minimap: Arc::new(minimap),
                });
                self.artifact_cache.insert(
                    key.clone(),
                    Arc::clone(&artifacts),
                    artifacts.estimated_bytes(),
                );
                artifacts
            }
            None => {
                let highlights = pending_highlights
                    .unwrap_or_else(|| lexer::highlight(&request.rel_path, &content));
                let minimap = MinimapSummary::build(&content, &symbols, &request.match_lines);
                let artifacts = Arc::new(HighlightArtifacts {
                    highlights: Arc::new(highlights),
                    minimap: Arc::new(minimap),
                });
                self.artifact_cache.insert(
                    key.clone(),
                    Arc::clone(&artifacts),
                    artifacts.estimated_bytes(),
                );
                artifacts
            }
        };

        Ok(Arc::new(HydratedFile {
            file_id: request.file_id,
            freshness_epoch: request.freshness_epoch,
            config_generation: request.config_generation,
            db_dev: request.db_dev,
            db_ino: request.db_ino,
            repo_root_dev: request.repo.root_dev as u64,
            repo_root_ino: request.repo.root_ino as u64,
            rel_path: request.rel_path.clone(),
            live_dev: live.dev,
            live_ino: live.ino,
            live_mtime_ns: live.mtime_ns,
            live_ctime_ns: live.ctime_ns,
            live_size_bytes: live.size_bytes,
            indexed_mtime_ns: request.indexed_mtime_ns,
            stale: live.mtime_ns != request.indexed_mtime_ns,
            content,
            symbols,
            highlights: Arc::clone(&artifacts.highlights),
            minimap: Arc::clone(&artifacts.minimap),
            cache_key: key,
        }))
    }
}

/// Identity-pinned UTF-8-safe span clamp (D-06b).
///
/// Both the start and end offsets are clamped to `[0, text.len()]` and floored
/// to the nearest `char` boundary. The returned range is always valid for
/// slicing `text` and never panics, even for stale/shifted search offsets.
pub fn clamp_utf8_span(text: &str, byte_start: usize, byte_len: usize) -> Range<usize> {
    let length = text.len();
    let raw_start = byte_start.min(length);
    let raw_end = byte_start.saturating_add(byte_len).min(length);
    let start = floor_char_boundary(text, raw_start);
    let end = floor_char_boundary(text, raw_end.max(start));
    start..end
}

fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[derive(Debug, Clone, Copy)]
struct LiveStat {
    dev: u64,
    ino: u64,
    mtime_ns: i64,
    ctime_ns: i64,
    size_bytes: u64,
}

impl LiveStat {
    fn from_stat(stat: &Stat) -> Self {
        #[allow(clippy::unnecessary_cast)]
        {
            Self {
                dev: stat.st_dev as u64,
                ino: stat.st_ino as u64,
                mtime_ns: stat_mtime_ns(stat),
                ctime_ns: stat_ctime_ns(stat),
                size_bytes: u64::try_from(stat.st_size).unwrap_or(u64::MAX),
            }
        }
    }
}

fn stat_mtime_ns(stat: &Stat) -> i64 {
    #[allow(clippy::unnecessary_cast)]
    {
        (stat.st_mtime as i64)
            .saturating_mul(1_000_000_000)
            .saturating_add(stat.st_mtime_nsec as i64)
    }
}

fn stat_ctime_ns(stat: &Stat) -> i64 {
    #[allow(clippy::unnecessary_cast)]
    {
        (stat.st_ctime as i64)
            .saturating_mul(1_000_000_000)
            .saturating_add(stat.st_ctime_nsec as i64)
    }
}

fn block_from_jail(error: JailError) -> LiveFileBlock {
    LiveFileBlock::new(BlockReason::Jail, error.to_string())
}

fn block_from_snippet(error: SnippetError) -> LiveFileBlock {
    let reason = match &error {
        SnippetError::SecretExcluded { .. } => BlockReason::SecretExcluded,
        SnippetError::PathExcluded { .. } => BlockReason::PathExcluded,
        SnippetError::ExtraIgnored => BlockReason::ExtraIgnored,
        SnippetError::Jail(_) => BlockReason::Jail,
        SnippetError::FileTooLarge { .. } => BlockReason::FileTooLarge,
        SnippetError::Binary => BlockReason::Binary,
        SnippetError::NonUtf8 { .. } => BlockReason::NonUtf8,
        SnippetError::Io { .. } => BlockReason::Io,
        _ => BlockReason::Other,
    };
    LiveFileBlock::new(reason, error.to_string())
}

struct LruNode<K, V> {
    key: K,
    value: V,
    bytes: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

/// Byte-and-entry-bounded LRU with `O(1)` amortized eviction.
///
/// The cache is shared with the UI-side `HydrationMap`, which is why it lives
/// here rather than being an implementation detail of the worker. It is not
/// `pub`.
pub(crate) struct ByteLruCache<K, V> {
    index: HashMap<K, usize>,
    nodes: Vec<Option<LruNode<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    byte_budget: usize,
    entry_budget: usize,
    total_bytes: usize,
}

impl<K, V> ByteLruCache<K, V>
where
    K: Clone + Eq + Hash,
{
    pub(crate) fn new(byte_budget: usize, entry_budget: usize) -> Self {
        Self {
            index: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            byte_budget,
            entry_budget,
            total_bytes: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.total_bytes
    }

    pub(crate) fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    pub(crate) fn entry_budget(&self) -> usize {
        self.entry_budget
    }

    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<&V> {
        let index = *self.index.get(key)?;
        self.move_to_front(index);
        self.nodes
            .get(index)
            .and_then(|node| node.as_ref())
            .map(|node| &node.value)
    }

    pub(crate) fn insert(&mut self, key: K, value: V, bytes: usize) {
        if let Some(&index) = self.index.get(&key) {
            if let Some(node) = self.nodes.get_mut(index).and_then(Option::as_mut) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(node.bytes)
                    .saturating_add(bytes);
                node.value = value;
                node.bytes = bytes;
            }
            self.move_to_front(index);
            self.trim();
            return;
        }

        let index = self.free.pop().unwrap_or_else(|| {
            self.nodes.push(None);
            self.nodes.len() - 1
        });
        self.nodes[index] = Some(LruNode {
            key: key.clone(),
            value,
            bytes,
            previous: None,
            next: self.head,
        });
        if let Some(head) = self.head {
            if let Some(node) = self.nodes[head].as_mut() {
                node.previous = Some(index);
            }
        }
        self.head = Some(index);
        if self.tail.is_none() {
            self.tail = Some(index);
        }
        self.index.insert(key, index);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.trim();
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let index = self.index.remove(key)?;
        self.unlink(index);
        let node = self.nodes.get_mut(index).and_then(Option::take)?;
        self.free.push(index);
        self.total_bytes = self.total_bytes.saturating_sub(node.bytes);
        Some(node.value)
    }

    pub(crate) fn remove_where<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&K) -> bool,
    {
        let keys: Vec<K> = self
            .index
            .keys()
            .filter(|key| predicate(key))
            .cloned()
            .collect();
        for key in keys {
            self.remove(&key);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.index.clear();
        self.nodes.clear();
        self.free.clear();
        self.head = None;
        self.tail = None;
        self.total_bytes = 0;
    }

    fn trim(&mut self) {
        while self.total_bytes > self.byte_budget || self.index.len() > self.entry_budget {
            let Some(tail) = self.tail else {
                break;
            };
            let key = self
                .nodes
                .get(tail)
                .and_then(|node| node.as_ref())
                .map(|node| node.key.clone());
            let Some(key) = key else {
                break;
            };
            self.remove(&key);
        }
    }

    fn move_to_front(&mut self, index: usize) {
        if self.head == Some(index) {
            return;
        }
        self.unlink(index);
        if let Some(node) = self.nodes.get_mut(index).and_then(Option::as_mut) {
            node.previous = None;
            node.next = self.head;
        }
        if let Some(head) = self.head {
            if let Some(node) = self.nodes[head].as_mut() {
                node.previous = Some(index);
            }
        }
        self.head = Some(index);
        if self.tail.is_none() {
            self.tail = Some(index);
        }
    }

    fn unlink(&mut self, index: usize) {
        let Some((previous, next)) = self
            .nodes
            .get(index)
            .and_then(|node| node.as_ref())
            .map(|node| (node.previous, node.next))
        else {
            return;
        };
        match previous {
            Some(previous) => {
                if let Some(node) = self.nodes[previous].as_mut() {
                    node.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(next) => {
                if let Some(node) = self.nodes[next].as_mut() {
                    node.previous = previous;
                }
            }
            None => self.tail = previous,
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        env, fs,
        os::unix::fs::{symlink, MetadataExt},
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    const DB_DEV: u64 = 7;
    const DB_INO: u64 = 9;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let path = env::temp_dir().join(format!(
                "reposearch-gui-core-live-file-{}-{nanos}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create live-file test directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct Fixture {
        dir: TempDir,
        root: PathBuf,
        repo: RepoRecord,
    }

    impl Fixture {
        fn new(files: &[(&str, &[u8])]) -> Self {
            let dir = TempDir::new();
            let root = dir.path().join("repo");
            fs::create_dir_all(&root).expect("create repo root");
            for (rel_path, contents) in files {
                let path = root.join(rel_path);
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).expect("create fixture parent");
                }
                fs::write(path, contents).expect("write fixture file");
            }
            let canonical = fs::canonicalize(&root).expect("canonicalize root");
            let metadata = fs::metadata(&canonical).expect("stat canonical root");
            let repo = RepoRecord {
                id: 1,
                name: "repo".to_owned(),
                root_path: canonical,
                root_dev: metadata.dev() as i64,
                root_ino: metadata.ino() as i64,
                created_at: 0,
                last_indexed_at: None,
                last_index_status: "ok".to_owned(),
                file_count: 0,
                chunk_count: 0,
            };
            Self { dir, root, repo }
        }

        fn path(&self, rel_path: &str) -> PathBuf {
            self.root.join(rel_path)
        }

        fn write_bytes(&self, rel_path: &str, contents: &[u8]) {
            let path = self.path(rel_path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create fixture parent");
            }
            fs::write(path, contents).expect("write fixture file");
        }

        fn write(&self, rel_path: &str, contents: &str) {
            self.write_bytes(rel_path, contents.as_bytes());
        }

        fn mtime_ns(&self, rel_path: &str) -> i64 {
            let metadata = fs::metadata(self.path(rel_path)).expect("stat fixture file");
            metadata
                .mtime()
                .saturating_mul(1_000_000_000)
                .saturating_add(metadata.mtime_nsec())
        }

        fn request(&self, rel_path: &str, file_id: i64) -> LiveFileRequest {
            LiveFileRequest::new(
                self.repo.clone(),
                rel_path,
                file_id,
                self.mtime_ns(rel_path),
            )
            .with_db_identity(DB_DEV, DB_INO)
        }

        fn request_at_generation(
            &self,
            rel_path: &str,
            file_id: i64,
            generation: u64,
        ) -> LiveFileRequest {
            self.request(rel_path, file_id)
                .with_generations(5, generation)
        }
    }

    fn assert_no_cached_artifacts(service: &LiveFileService) {
        let stats = service.cache_stats();
        assert_eq!(stats.text_entries, 0, "text cache not purged");
        assert_eq!(stats.text_bytes, 0, "text bytes not purged");
        assert_eq!(stats.symbol_entries, 0, "symbol cache not purged");
        assert_eq!(stats.symbol_bytes, 0, "symbol bytes not purged");
        assert_eq!(stats.artifact_entries, 0, "artifact cache not purged");
        assert_eq!(stats.artifact_bytes, 0, "artifact bytes not purged");
    }

    #[test]
    fn clamp_utf8_span_is_always_sliceable() {
        let text = "aé😀z";
        for start in 0..text.len() + 8 {
            for length in 0..text.len() + 8 {
                let range = clamp_utf8_span(text, start, length);
                assert!(range.start <= range.end);
                assert!(range.end <= text.len());
                assert!(text.is_char_boundary(range.start));
                assert!(text.is_char_boundary(range.end));
                let _ = &text[range];
            }
        }
        assert_eq!(clamp_utf8_span("", 99, 99), 0..0);
        assert_eq!(
            clamp_utf8_span(text, usize::MAX, usize::MAX),
            text.len()..text.len()
        );
    }

    #[test]
    fn clean_file_cache_hit_revalidates_zero_bytes() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11);

        let first = service.hydrate(&request).expect("first hydration");
        assert_eq!(first.text(), "fn main() {}\n");
        assert!(!first.stale);
        assert_eq!(
            first.symbols.first().map(|symbol| symbol.name.as_str()),
            Some("main")
        );
        assert!(!first.highlights.is_empty());

        let second = service.hydrate(&request).expect("cached hydration");
        assert!(Arc::ptr_eq(&first.content, &second.content));
        let stats = service.cache_stats();
        assert_eq!(stats.verified_reads, 1, "cached hit re-read file bytes");
        assert_eq!(stats.revalidations, 2);
        assert_eq!(stats.text_entries, 1);
        assert_eq!(stats.symbol_entries, 1);
        assert_eq!(stats.artifact_entries, 1);
    }

    #[test]
    fn stale_badge_is_live_mtime_versus_indexed_mtime() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let mut request = fixture.request("src/main.rs", 11);
        request.indexed_mtime_ns = 1;
        let hydrated = service.hydrate(&request).expect("hydration");
        assert!(hydrated.stale);
        assert!(hydrated.is_stale());

        request.indexed_mtime_ns = fixture.mtime_ns("src/main.rs");
        let hydrated = service.hydrate(&request).expect("hydration");
        assert!(!hydrated.stale);
    }

    #[test]
    fn full_identity_key_carries_every_required_component() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture
            .request_at_generation("src/main.rs", 42, 3)
            .with_generations(77, 3);
        service.apply_configuration(3, Config::default(), Policy::default());
        let hydrated = service.hydrate(&request).expect("hydration");
        let key = &hydrated.cache_key;
        assert_eq!(key.db_dev, DB_DEV);
        assert_eq!(key.db_ino, DB_INO);
        assert_eq!(key.freshness_epoch, 77);
        assert_eq!(key.repo_root_dev, fixture.repo.root_dev as u64);
        assert_eq!(key.repo_root_ino, fixture.repo.root_ino as u64);
        assert_eq!(key.rel_path, "src/main.rs");
        assert_eq!(key.file_id, 42);
        assert_eq!(
            key.live_dev,
            fs::metadata(fixture.path("src/main.rs")).unwrap().dev()
        );
        assert_eq!(
            key.live_ino,
            fs::metadata(fixture.path("src/main.rs")).unwrap().ino()
        );
        assert_eq!(key.live_mtime_ns, fixture.mtime_ns("src/main.rs"));
        assert_eq!(
            key.live_size_bytes,
            fs::metadata(fixture.path("src/main.rs")).unwrap().len()
        );
        assert_eq!(key.config_generation, 3);
    }

    #[test]
    fn in_place_secret_injection_blocks_and_purges_every_artifact() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11);
        service.hydrate(&request).expect("clean hydration");

        fixture.write(
            "src/main.rs",
            "fn main() {}\nconst KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
        );
        let block = service
            .hydrate(&request)
            .expect_err("secret rewrite must be blocked");
        assert_eq!(block.reason, BlockReason::SecretExcluded);
        assert_eq!(block.code(), "secret_excluded");
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn atomic_rename_with_secret_blocks_and_purges_every_artifact() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11);
        service.hydrate(&request).expect("clean hydration");

        let temporary = fixture.root.join("main.rs.tmp");
        fs::write(
            &temporary,
            "fn main() {}\n// -----BEGIN RSA PRIVATE KEY-----\n",
        )
        .expect("write replacement");
        fs::rename(&temporary, fixture.path("src/main.rs")).expect("atomic rename");

        let block = service
            .hydrate(&request)
            .expect_err("atomic secret rewrite must be blocked");
        assert_eq!(block.reason, BlockReason::SecretExcluded);
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn clean_atomic_rename_is_reread_and_old_identity_evicted() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11);
        let first = service.hydrate(&request).expect("initial hydration");
        assert_eq!(first.text(), "fn main() {}\n");
        assert_eq!(service.cache_stats().text_entries, 1);

        let temporary = fixture.root.join("main.rs.tmp");
        fs::write(&temporary, "fn renamed() {}\n").expect("write replacement");
        fs::rename(&temporary, fixture.path("src/main.rs")).expect("atomic rename");

        let second = service.hydrate(&request).expect("post-rename hydration");
        assert_eq!(second.text(), "fn renamed() {}\n");
        assert_ne!(first.cache_key.live_ino, second.cache_key.live_ino);
        assert_eq!(
            service.cache_stats().text_entries,
            1,
            "the superseded inode entry lingered in the text cache"
        );
        assert_eq!(
            second.symbols.first().map(|symbol| symbol.name.as_str()),
            Some("renamed")
        );
    }

    #[test]
    fn symlink_swap_is_rejected_by_jail_and_reads_zero_bytes() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11);
        service.hydrate(&request).expect("clean hydration");
        let reads_before = service.cache_stats().verified_reads;

        fs::remove_file(fixture.path("src/main.rs")).expect("remove target");
        symlink("/etc/passwd", fixture.path("src/main.rs")).expect("create outside symlink");

        let block = service
            .hydrate(&request)
            .expect_err("symlink swap must be blocked");
        assert_eq!(block.reason, BlockReason::Jail);
        assert_eq!(
            service.cache_stats().verified_reads,
            reads_before,
            "the jail rejected the target before any read"
        );
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn parent_directory_symlink_swap_is_rejected_by_jail() {
        let fixture = Fixture::new(&[("src/nested/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/nested/main.rs", 11);
        service.hydrate(&request).expect("clean hydration");

        let outside = fixture.dir.path().join("outside");
        fs::create_dir_all(&outside).expect("create outside directory");
        fs::write(outside.join("main.rs"), "fn leaked() {}\n").expect("write outside file");
        fs::remove_dir_all(fixture.root.join("src")).expect("remove real parent");
        symlink(&outside, fixture.root.join("src")).expect("replace parent with symlink");

        let block = service
            .hydrate(&request)
            .expect_err("parent symlink swap must be blocked");
        assert_eq!(block.reason, BlockReason::Jail);
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn database_identity_change_purges_wholesale() {
        let fixture = Fixture::new(&[
            ("src/main.rs", b"fn main() {}\n"),
            ("src/lib.rs", b"pub fn helper() {}\n"),
        ]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let first = fixture.request("src/main.rs", 1);
        let second = fixture.request("src/lib.rs", 2);
        service.hydrate(&first).expect("first file");
        service.hydrate(&second).expect("second file");
        assert_eq!(service.cache_stats().text_entries, 2);

        let mut replaced = fixture.request("src/main.rs", 1);
        replaced.db_ino = DB_INO + 1;
        let hydrated = service.hydrate(&replaced).expect("post-identity hydration");
        assert_eq!(hydrated.text(), "fn main() {}\n");
        let stats = service.cache_stats();
        assert_eq!(
            stats.text_entries, 1,
            "old identity entries survived the purge"
        );
        assert_eq!(service.db_identity(), Some((DB_DEV, DB_INO + 1)));
    }

    #[test]
    fn config_generation_bump_enforces_extra_ignore_and_purges() {
        let fixture = Fixture::new(&[("src/ignored.rs", b"fn hidden() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request_at_generation("src/ignored.rs", 5, 0);
        service.hydrate(&request).expect("pre-config hydration");

        let config = Config {
            extra_ignore_globs: vec!["src/ignored.rs".to_owned()],
            ..Config::default()
        };
        let policy = Policy::new(&config).expect("policy");
        service.apply_configuration(1, config, policy);

        let block = service
            .hydrate(&fixture.request_at_generation("src/ignored.rs", 5, 1))
            .expect_err("extra_ignore_globs must block");
        assert_eq!(block.reason, BlockReason::ExtraIgnored);
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn stale_generation_requests_are_rejected_without_reading() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        service.apply_configuration(2, Config::default(), Policy::default());
        let block = service
            .hydrate(&fixture.request_at_generation("src/main.rs", 1, 1))
            .expect_err("old generation must be rejected");
        assert_eq!(block.reason, BlockReason::StaleConfigGeneration);
        assert_eq!(service.cache_stats().verified_reads, 0);
    }

    #[test]
    fn oversized_and_binary_rewrites_block_and_evict() {
        let small_config = Config {
            max_file_size_bytes: 64,
            ..Config::default()
        };
        let fixture = Fixture::new(&[
            ("src/big.rs", b"fn big() {}\n"),
            ("src/nul.rs", b"fn nul() {}\n"),
            ("src/utf8.rs", b"fn utf8() {}\n"),
        ]);
        let mut small_service = LiveFileService::new(small_config).expect("service");

        small_service
            .hydrate(&fixture.request("src/big.rs", 1))
            .expect("small file before growth");
        fixture.write("src/big.rs", &"a".repeat(128));
        let block = small_service
            .hydrate(&fixture.request("src/big.rs", 1))
            .expect_err("grown file must block");
        assert_eq!(block.reason, BlockReason::FileTooLarge);
        assert_no_cached_artifacts(&small_service);

        small_service
            .hydrate(&fixture.request("src/utf8.rs", 3))
            .expect("small UTF-8 file before rewrite");
        fixture.write_bytes("src/utf8.rs", &[b'f', b'n', b' ', 0x80, b'x']);
        let block = small_service
            .hydrate(&fixture.request("src/utf8.rs", 3))
            .expect_err("invalid UTF-8 must block");
        assert_eq!(block.reason, BlockReason::NonUtf8);

        let mut service = LiveFileService::new(Config::default()).expect("service");
        service
            .hydrate(&fixture.request("src/nul.rs", 2))
            .expect("small file before NUL");
        let mut nul_content = vec![b'a'; 9000];
        nul_content.push(0);
        nul_content.extend_from_slice(b"tail");
        fixture.write_bytes("src/nul.rs", &nul_content);
        let block = service
            .hydrate(&fixture.request("src/nul.rs", 2))
            .expect_err("NUL after the classifier prefix must block");
        assert_eq!(block.reason, BlockReason::Binary);
        assert_no_cached_artifacts(&service);
    }

    #[test]
    fn protected_paths_are_blocked_before_any_read() {
        let fixture = Fixture::new(&[("src/.env", b"TOKEN=value\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let block = service
            .hydrate(&fixture.request("src/.env", 1))
            .expect_err("secret basename must block");
        assert_eq!(block.reason, BlockReason::SecretExcluded);
        assert_eq!(service.cache_stats().verified_reads, 0);
    }

    #[test]
    fn two_hundred_large_loads_stay_inside_every_budget() {
        let content = "a".repeat(900 * 1024);
        let fixture = Fixture::new(&[("src/large.rs", content.as_bytes())]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/large.rs", 1);

        for file_id in 0..200 {
            let mut request = request.clone();
            request.file_id = file_id;
            request.freshness_epoch = file_id as u64;
            service.hydrate(&request).expect("large hydration");
            let stats = service.cache_stats();
            assert!(
                stats.text_bytes <= TEXT_CACHE_BYTE_BUDGET,
                "text bytes {} exceeded budget",
                stats.text_bytes
            );
            assert!(
                stats.text_entries <= TEXT_CACHE_FILE_BUDGET,
                "text entries {} exceeded budget",
                stats.text_entries
            );
            assert!(
                stats.symbol_bytes <= SYMBOL_CACHE_BYTE_BUDGET,
                "symbol bytes {} exceeded budget",
                stats.symbol_bytes
            );
            assert!(
                stats.artifact_bytes <= ARTIFACT_CACHE_BYTE_BUDGET,
                "artifact bytes {} exceeded budget",
                stats.artifact_bytes
            );
        }
        assert_eq!(service.cache_stats().verified_reads, 200);
    }

    #[test]
    fn symbol_and_artifact_caches_respect_byte_budgets() {
        let mut content = String::new();
        for index in 0..2_000 {
            content.push_str(&format!("fn function_{index}() {{}}\n"));
        }
        let fixture = Fixture::new(&[("src/symbols.rs", content.as_bytes())]);
        let config = Config::default();
        let policy = Policy::new(&config).expect("policy");
        let mut service = LiveFileService::with_cache_budgets(
            config,
            policy,
            TEXT_CACHE_BYTE_BUDGET,
            TEXT_CACHE_FILE_BUDGET,
            1024 * 1024,
            1024 * 1024,
        );
        let request = fixture.request("src/symbols.rs", 1);
        for file_id in 0..20 {
            let mut request = request.clone();
            request.file_id = file_id;
            request.freshness_epoch = file_id as u64;
            let hydrated = service.hydrate(&request).expect("symbol-heavy hydration");
            assert_eq!(hydrated.symbols.len(), 2_000);
            let stats = service.cache_stats();
            assert!(
                stats.symbol_bytes <= 1024 * 1024,
                "symbol cache grew to {} bytes",
                stats.symbol_bytes
            );
            assert!(
                stats.artifact_bytes <= 1024 * 1024,
                "artifact cache grew to {} bytes",
                stats.artifact_bytes
            );
        }
    }

    #[test]
    fn minimap_ticks_refresh_when_match_lines_change_without_rereading() {
        let fixture = Fixture::new(&[("src/main.rs", b"fn main() {\n    one();\n    two();\n}\n")]);
        let mut service = LiveFileService::new(Config::default()).expect("service");
        let request = fixture.request("src/main.rs", 11).with_match_lines([1]);
        let first = service.hydrate(&request).expect("first hydration");
        assert_eq!(
            first
                .minimap
                .ticks()
                .iter()
                .map(|tick| tick.line)
                .collect::<Vec<_>>(),
            vec![1]
        );
        let reads = service.cache_stats().verified_reads;

        let request = request.with_match_lines([2, 4]);
        let second = service.hydrate(&request).expect("second hydration");
        assert_eq!(
            second
                .minimap
                .ticks()
                .iter()
                .map(|tick| tick.line)
                .collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert_eq!(
            service.cache_stats().verified_reads,
            reads,
            "tick refresh must reuse the verified text cache"
        );
    }

    #[test]
    fn lru_evicts_least_recently_used_entry_first() {
        let mut cache: ByteLruCache<u32, u32> = ByteLruCache::new(30, 10);
        cache.insert(1, 10, 10);
        cache.insert(2, 20, 10);
        cache.insert(3, 30, 10);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get(&1), Some(&10));
        cache.insert(4, 40, 10);
        assert!(cache.contains_key(&1));
        assert!(
            !cache.contains_key(&2),
            "least recently used entry survived"
        );
        // An entry larger than the whole byte budget is inserted and then
        // immediately evicted, so the cache is empty rather than over budget.
        cache.insert(5, 50, 95);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes(), 0);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);
    }
}
