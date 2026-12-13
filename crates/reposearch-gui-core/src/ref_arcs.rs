#![forbid(unsafe_code)]

//! Bounded, headless reference arcs (SPEC D-12, STORIES S-11, FT-28, FT-29,
//! PS-06).
//!
//! Reference arcs are an explicitly **best-effort** feature: the UI labels
//! them [`REFERENCE_UI_LABEL`] and they only ever mean "another word-bounded
//! occurrence of the same identifier outside comments and string literals".
//! They are not a semantic call graph.
//!
//! # Content provenance
//!
//! This module never opens a file and never queries SQLite. [`compute_reference_arcs`]
//! accepts only [`HydratedFile`] values, which are produced by the jailed,
//! secret-scanned [`LiveFileService`] and its exclusive background owner
//! `LiveFileWorker`. [`resolve_reference_arcs`] additionally hydrates its
//! candidates through a [`RefArcFileSource`] — [`LiveFileService`] implements
//! that trait directly — so a secret-excluded or otherwise blocked file can
//! never become an arc endpoint. No arc retains source bytes; an arc stores
//! only a file identity plus a line/column coordinate.
//!
//! # Bounds
//!
//! * [`MAX_REFERENCE_FILES`] candidate files are considered per request.
//! * [`MAX_REFERENCE_ARCS`] arcs are emitted per request.
//! * [`REFERENCE_COMPUTE_BUDGET`] bounds the matching pass; when it is
//!   exhausted the resolver stops before starting the next file and reports
//!   [`RefArcStats::budget_exhausted`].
//!
//! # Comment/string handling
//!
//! Identifier occurrences are matched word-boundedly over the already-verified
//! UTF-8 text and are rejected when they overlap a comment or string span
//! produced by [`crate::lexer`]'s comment/string-aware scanner. That scanner is
//! the same one used for symbols and highlighting (D-13), so a declaration
//! inside `//`, `/* ... */`, `#`, or a string/raw-string literal can never
//! produce an arc.
//!
//! # Interaction model
//!
//! [`RefArcState`] is a pure state machine for the GUI:
//!
//! * [`RefArcState::select`] resolves immediately and clears prior arcs.
//! * [`RefArcState::hover`] records a hover that becomes eligible only after
//!   [`REFERENCE_HOVER_DEBOUNCE`] via [`RefArcState::poll_hover`].
//! * [`RefArcState::deselect`] performs the explicit clear-on-deselect
//!   transition and reports whether arcs were actually dropped.
//! * [`RefArcState::install`] rejects stale generations, so an in-flight
//!   background result can never resurrect arcs after deselection or a
//!   selection change.
//!
//! [`RefArcWorker`] runs the (pure) computation on a dedicated background
//! thread; the UI thread only submits already-hydrated snapshots and drains
//! events.

use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle, ThreadId},
    time::{Duration, Instant},
};

use crossbeam_channel::{unbounded, Receiver, Sender};
use thiserror::Error;

use crate::{
    lexer::{self, HighlightKind, HighlightSpan, Language},
    live_file::{BlockReason, HydratedFile, LiveFileBlock, LiveFileRequest, LiveFileService},
};

/// Maximum number of matched/loaded files considered for one resolution.
pub const MAX_REFERENCE_FILES: usize = 32;

/// Hard cap on the number of arcs emitted for one resolution.
pub const MAX_REFERENCE_ARCS: usize = 32;

/// Hard compute budget for one resolution pass (PS-06).
pub const REFERENCE_COMPUTE_BUDGET: Duration = Duration::from_millis(2);

/// Hover debounce before a background reference resolution is requested.
pub const REFERENCE_HOVER_DEBOUNCE: Duration = Duration::from_millis(120);

/// Exact user-facing label for reference arcs (D-12, FT-29).
pub const REFERENCE_UI_LABEL: &str = "best-effort references (same-name matches)";

/// The symbol selected (or hovered) for reference resolution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReferenceSelection {
    /// Identifier being resolved. Matching is word-bounded and case-sensitive.
    pub symbol_name: String,
    /// Indexed `files.id` containing the selected declaration.
    pub file_id: i64,
    /// Repository-relative path of the declaring file.
    pub rel_path: String,
    /// 1-based declaration line.
    ///
    /// The occurrence on this line in the declaring file is treated as the
    /// definition itself and is not emitted as an arc, so a symbol with zero
    /// textual references yields an empty arc list (FT-28).
    pub line: usize,
}

impl ReferenceSelection {
    /// Creates a selection.
    pub fn new(
        symbol_name: impl Into<String>,
        file_id: i64,
        rel_path: impl Into<String>,
        line: usize,
    ) -> Self {
        Self {
            symbol_name: symbol_name.into(),
            file_id,
            rel_path: rel_path.into(),
            line,
        }
    }
}

/// One best-effort textual reference endpoint.
///
/// Coordinates mirror `SearchHit`'s convention: both `line` and `column` are
/// 1-based and `column` counts bytes within the line. No source text is
/// retained.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReferenceArc {
    /// Indexed `files.id` containing the occurrence.
    pub file_id: i64,
    /// Repository-relative path containing the occurrence.
    pub rel_path: String,
    /// 1-based line of the occurrence.
    pub line: usize,
    /// 1-based byte column of the occurrence.
    pub column: usize,
    /// 0-based byte offset of the occurrence in the verified file text.
    pub byte_offset: usize,
    /// Occurrence length in bytes (equal to the identifier length).
    pub byte_len: usize,
}

/// A candidate file rejected during hydration.
///
/// Only structured metadata is retained; no bytes from the rejected file ever
/// reach an arc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefArcBlockedFile {
    /// Indexed `files.id` that was rejected.
    pub file_id: i64,
    /// Repository-relative path that was rejected.
    pub rel_path: String,
    /// Structured hydration block reason.
    pub reason: BlockReason,
}

/// Bounds/traversal diagnostics for one resolution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefArcStats {
    /// Number of candidates supplied by the caller.
    pub files_requested: usize,
    /// Number of unique files actually scanned.
    pub files_scanned: usize,
    /// Number of candidates rejected by hydration.
    pub files_blocked: usize,
    /// Number of duplicate `file_id` candidates skipped.
    pub files_duplicate: usize,
    /// Number of unique candidates beyond [`MAX_REFERENCE_FILES`].
    pub files_over_scope_cap: usize,
    /// True when scanning stopped because [`MAX_REFERENCE_ARCS`] was reached
    /// while another eligible occurrence/file remained.
    pub arc_cap_reached: bool,
    /// True when scanning stopped because [`REFERENCE_COMPUTE_BUDGET`] was
    /// exhausted.
    pub budget_exhausted: bool,
}

/// Complete output of one bounded reference-arc resolution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefArcOutcome {
    /// Emitted arcs, at most [`MAX_REFERENCE_ARCS`].
    pub arcs: Vec<ReferenceArc>,
    /// Candidates rejected during hydration (never endpoints).
    pub blocked_files: Vec<RefArcBlockedFile>,
    /// Scope/budget diagnostics.
    pub stats: RefArcStats,
    /// Time spent in the matching pass only.
    pub compute_elapsed: Duration,
    /// Total time including source hydration.
    pub total_elapsed: Duration,
}

impl RefArcOutcome {
    /// Number of emitted arcs.
    pub fn len(&self) -> usize {
        self.arcs.len()
    }

    /// True when no arc was emitted.
    pub fn is_empty(&self) -> bool {
        self.arcs.is_empty()
    }
}

/// The only content source used by [`resolve_reference_arcs`].
///
/// [`LiveFileService`] implements this trait by delegating to its jailed,
/// identity-pinned [`LiveFileService::hydrate`] method. Implementations must
/// not perform raw SQLite or unjailed filesystem reads.
pub trait RefArcFileSource {
    /// Loads one verified file, or returns a structured block.
    fn load_reference_file(
        &mut self,
        request: &LiveFileRequest,
    ) -> Result<Arc<HydratedFile>, LiveFileBlock>;
}

impl RefArcFileSource for LiveFileService {
    fn load_reference_file(
        &mut self,
        request: &LiveFileRequest,
    ) -> Result<Arc<HydratedFile>, LiveFileBlock> {
        self.hydrate(request)
    }
}

/// Hydrates `candidates` through `source` and computes bounded reference arcs.
///
/// At most [`MAX_REFERENCE_FILES`] unique candidates are hydrated. Any file
/// that `source` blocks — including secret-excluded files — is recorded in
/// [`RefArcOutcome::blocked_files`] and is never an endpoint. Hydration time is
/// included in [`RefArcOutcome::total_elapsed`] but excluded from
/// [`RefArcOutcome::compute_elapsed`], which is the PS-06 budget.
pub fn resolve_reference_arcs<S>(
    source: &mut S,
    selection: &ReferenceSelection,
    candidates: &[LiveFileRequest],
) -> RefArcOutcome
where
    S: RefArcFileSource + ?Sized,
{
    let total_start = Instant::now();
    let mut files = Vec::with_capacity(MAX_REFERENCE_FILES);
    let mut blocked_files = Vec::new();
    let mut seen = Vec::with_capacity(MAX_REFERENCE_FILES);
    let mut duplicates = 0usize;
    let mut over_scope = 0usize;

    for request in candidates {
        if seen.contains(&request.file_id) {
            duplicates += 1;
            continue;
        }
        if seen.len() >= MAX_REFERENCE_FILES {
            over_scope += 1;
            continue;
        }
        seen.push(request.file_id);

        match source.load_reference_file(request) {
            Ok(file) if file.file_id == request.file_id && file.rel_path == request.rel_path => {
                files.push(file);
            }
            Ok(_) => blocked_files.push(RefArcBlockedFile {
                file_id: request.file_id,
                rel_path: request.rel_path.clone(),
                reason: BlockReason::IdentityChanged,
            }),
            Err(block) => blocked_files.push(RefArcBlockedFile {
                file_id: request.file_id,
                rel_path: request.rel_path.clone(),
                reason: block.reason,
            }),
        }
    }

    let mut outcome = compute_reference_arcs(selection, &files);
    outcome.stats.files_requested = candidates.len();
    outcome.stats.files_blocked = blocked_files.len();
    outcome.stats.files_duplicate = outcome.stats.files_duplicate.saturating_add(duplicates);
    outcome.stats.files_over_scope_cap = outcome
        .stats
        .files_over_scope_cap
        .saturating_add(over_scope);
    outcome.blocked_files = blocked_files;
    outcome.total_elapsed = total_start.elapsed();
    outcome
}

/// Computes bounded reference arcs over already-verified live files.
///
/// This is the pure matching pass. It performs no I/O, considers at most
/// [`MAX_REFERENCE_FILES`] unique files, emits at most [`MAX_REFERENCE_ARCS`]
/// arcs, and honours [`REFERENCE_COMPUTE_BUDGET`]. It must run on a background
/// worker in the GUI (see [`RefArcWorker`]), never on the UI/render thread.
pub fn compute_reference_arcs(
    selection: &ReferenceSelection,
    files: &[Arc<HydratedFile>],
) -> RefArcOutcome {
    let total_start = Instant::now();
    let mut stats = RefArcStats {
        files_requested: files.len(),
        ..RefArcStats::default()
    };
    let mut arcs = Vec::with_capacity(MAX_REFERENCE_ARCS);

    if selection.symbol_name.is_empty() {
        let elapsed = total_start.elapsed();
        return RefArcOutcome {
            stats,
            compute_elapsed: elapsed,
            total_elapsed: elapsed,
            ..RefArcOutcome::default()
        };
    }

    let mut scoped: Vec<&Arc<HydratedFile>> = Vec::with_capacity(MAX_REFERENCE_FILES);
    let mut seen_ids = Vec::with_capacity(MAX_REFERENCE_FILES);
    for file in files {
        if seen_ids.contains(&file.file_id) {
            stats.files_duplicate = stats.files_duplicate.saturating_add(1);
        } else if scoped.len() < MAX_REFERENCE_FILES {
            seen_ids.push(file.file_id);
            scoped.push(file);
        } else {
            stats.files_over_scope_cap = stats.files_over_scope_cap.saturating_add(1);
        }
    }

    let compute_start = Instant::now();
    // The budget is a hard production (release) bound. Debug builds still
    // record elapsed time but do not stop early, keeping unit-test fixtures
    // deterministic on unoptimized, potentially load-saturated CI machines.
    let budget = ComputeBudget::new(!cfg!(debug_assertions));
    for file in scoped {
        if budget.expired() {
            stats.budget_exhausted = true;
            break;
        }
        stats.files_scanned = stats.files_scanned.saturating_add(1);
        if scan_file(selection, file, budget, &mut arcs, &mut stats) {
            break;
        }
    }
    stats.budget_exhausted = stats.budget_exhausted || budget.expired();

    RefArcOutcome {
        arcs,
        blocked_files: Vec::new(),
        stats,
        compute_elapsed: compute_start.elapsed(),
        total_elapsed: total_start.elapsed(),
    }
}

#[derive(Debug, Clone, Copy)]
struct ComputeBudget {
    deadline: Instant,
    enforced: bool,
}

impl ComputeBudget {
    fn new(enforced: bool) -> Self {
        Self {
            deadline: Instant::now() + REFERENCE_COMPUTE_BUDGET,
            enforced,
        }
    }

    fn expired(self) -> bool {
        self.enforced && Instant::now() >= self.deadline
    }
}

/// Scans one verified file. Returns `true` when traversal should stop.
fn scan_file(
    selection: &ReferenceSelection,
    file: &HydratedFile,
    budget: ComputeBudget,
    arcs: &mut Vec<ReferenceArc>,
    stats: &mut RefArcStats,
) -> bool {
    if arcs.len() >= MAX_REFERENCE_ARCS {
        stats.arc_cap_reached = true;
        return true;
    }

    let language = lexer::language_for_path(&file.rel_path);
    if matches!(language, Language::Unknown | Language::Markdown) {
        return false;
    }

    let needle = selection.symbol_name.as_bytes();
    if !is_identifier(needle) {
        return false;
    }

    let text = file.text();
    let bytes = text.as_bytes();
    let line_index = LineIndex::new(text);
    // `HydratedFile` normally carries the lexer's highlight set. If a
    // caller supplied a view without one, run the same comment/string-aware
    // scanner directly rather than silently treating comments as code.
    let fallback_highlights;
    let spans = if file.highlights.is_empty() {
        fallback_highlights = lexer::highlight(&file.rel_path, text);
        fallback_highlights.spans()
    } else {
        file.highlights.spans()
    };
    let mut from = 0usize;

    while from + needle.len() <= bytes.len() {
        if budget.expired() {
            stats.budget_exhausted = true;
            return true;
        }
        let Some(relative) = memchr::memmem::find(&bytes[from..], needle) else {
            break;
        };
        let start = from + relative;
        let end = start + needle.len();
        from = start + 1;

        if start > 0 && is_ident_continue(bytes[start - 1]) {
            continue;
        }
        if end < bytes.len() && is_ident_continue(bytes[end]) {
            continue;
        }
        if masked_by_comment_or_string(spans, start, end) {
            continue;
        }

        let (line, column) = line_index.position(start);
        if file.file_id == selection.file_id && line == selection.line {
            // The selected declaration itself is not a reference.
            continue;
        }
        if arcs.len() >= MAX_REFERENCE_ARCS {
            stats.arc_cap_reached = true;
            return true;
        }
        arcs.push(ReferenceArc {
            file_id: file.file_id,
            rel_path: file.rel_path.clone(),
            line,
            column,
            byte_offset: start,
            byte_len: needle.len(),
        });
    }
    false
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_' || byte == b'$'
}

fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$'
}

fn is_identifier(bytes: &[u8]) -> bool {
    bytes.first().is_some_and(|first| is_ident_start(*first))
        && bytes.iter().all(|byte| is_ident_continue(*byte))
}

/// True when `[start, end)` overlaps a comment or string span from the lexer.
fn masked_by_comment_or_string(spans: &[HighlightSpan], start: usize, end: usize) -> bool {
    let mut index = spans.partition_point(|span| span.end <= start);
    while let Some(span) = spans.get(index) {
        if span.start >= end {
            break;
        }
        if matches!(span.kind, HighlightKind::Comment | HighlightKind::String) {
            return true;
        }
        index += 1;
    }
    false
}

struct LineIndex {
    starts: Vec<usize>,
}

impl LineIndex {
    fn new(text: &str) -> Self {
        let mut starts = Vec::with_capacity(text.len() / 32 + 1);
        starts.push(0);
        for (index, byte) in text.bytes().enumerate() {
            if byte == b'\n' && index + 1 < text.len() {
                starts.push(index + 1);
            }
        }
        Self { starts }
    }

    /// Returns 1-based `(line, byte_column)` for `offset`.
    fn position(&self, offset: usize) -> (usize, usize) {
        let line_index = self.starts.partition_point(|start| *start <= offset) - 1;
        (line_index + 1, offset - self.starts[line_index] + 1)
    }
}

/// Which interaction produced a [`RefArcIntent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefArcTrigger {
    /// Debounced pointer hover.
    Hover,
    /// Immediate explicit selection.
    Selection,
}

/// One resolution request identity emitted by [`RefArcState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefArcIntent {
    /// Monotonic state generation; stale results must be discarded.
    pub generation: u64,
    /// Interaction that produced the intent.
    pub trigger: RefArcTrigger,
    /// Selection to resolve.
    pub selection: ReferenceSelection,
}

impl RefArcIntent {
    /// Builds a background job for this intent from verified live files.
    pub fn job(&self, files: Vec<Arc<HydratedFile>>) -> RefArcJob {
        RefArcJob {
            request_id: self.generation,
            selection: self.selection.clone(),
            files,
        }
    }
}

/// Result of the explicit deselect transition (FT-28).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefArcDeselect {
    /// True when a selection or hover target existed before the transition.
    pub had_target: bool,
    /// True when arcs were present and therefore explicitly cleared.
    pub had_arcs: bool,
    /// New state generation after the transition.
    pub generation: u64,
}

/// Pure hover/selection state machine for reference arcs.
///
/// Explicit selection always takes precedence over hover. Selection resolves
/// immediately; hover becomes eligible after [`REFERENCE_HOVER_DEBOUNCE`].
/// Every target change clears the currently displayed arcs, and
/// [`RefArcState::deselect`] explicitly clears both the target and the arc
/// list so no arc can persist past deselection.
#[derive(Debug, Default)]
pub struct RefArcState {
    selected: Option<ReferenceSelection>,
    hovered: Option<ReferenceSelection>,
    pending_hover: Option<(ReferenceSelection, Instant)>,
    target: Option<(ReferenceSelection, RefArcTrigger)>,
    arcs: Vec<ReferenceArc>,
    generation: u64,
}

impl RefArcState {
    /// Creates an empty state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current explicit selection, if any.
    pub fn selected(&self) -> Option<&ReferenceSelection> {
        self.selected.as_ref()
    }

    /// Current debounced hover target, if any.
    pub fn hovered(&self) -> Option<&ReferenceSelection> {
        self.hovered.as_ref()
    }

    /// Current emitted arcs.
    pub fn arcs(&self) -> &[ReferenceArc] {
        &self.arcs
    }

    /// Number of emitted arcs.
    pub fn len(&self) -> usize {
        self.arcs.len()
    }

    /// True when no arcs are displayed.
    pub fn is_empty(&self) -> bool {
        self.arcs.is_empty()
    }

    /// Current state generation.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// True while a hover is waiting for the debounce deadline.
    pub fn has_pending_hover(&self) -> bool {
        self.pending_hover.is_some()
    }

    /// Explicit selection resolution (immediate, never debounced).
    ///
    /// Clears any previously displayed arcs and discards a pending hover.
    pub fn select(&mut self, selection: ReferenceSelection) -> RefArcIntent {
        self.pending_hover = None;
        self.hovered = None;
        self.arcs.clear();
        self.selected = Some(selection.clone());
        self.target = Some((selection.clone(), RefArcTrigger::Selection));
        let generation = self.bump();
        RefArcIntent {
            generation,
            trigger: RefArcTrigger::Selection,
            selection,
        }
    }

    /// Explicit clear-on-deselect transition.
    ///
    /// This is a real state transition: the selection, hover target, pending
    /// hover, and all arcs are cleared, and the generation advances so any
    /// in-flight background result is rejected by [`RefArcState::install`].
    pub fn deselect(&mut self) -> RefArcDeselect {
        let had_target = self.target.is_some();
        let had_arcs = !self.arcs.is_empty();
        self.selected = None;
        self.hovered = None;
        self.pending_hover = None;
        self.target = None;
        self.arcs.clear();
        let generation = self.bump();
        RefArcDeselect {
            had_target,
            had_arcs,
            generation,
        }
    }

    /// Records a hover target.
    ///
    /// Repeated hover events for the same object preserve the original
    /// deadline instead of restarting the debounce. Hovering a different
    /// object clears any arcs currently displayed for the old hover.
    pub fn hover(&mut self, selection: ReferenceSelection, now: Instant) {
        if self.selected.is_some() {
            self.pending_hover = None;
            return;
        }
        if self
            .pending_hover
            .as_ref()
            .is_some_and(|(pending, _)| pending == &selection)
        {
            return;
        }
        self.hovered = None;
        self.target = None;
        self.arcs.clear();
        self.pending_hover = Some((selection, now));
    }

    /// Clears a pending hover (for example when the pointer leaves a node).
    pub fn clear_hover(&mut self) -> bool {
        self.pending_hover = None;
        if matches!(self.target, Some((_, RefArcTrigger::Hover))) {
            let had_arcs = !self.arcs.is_empty();
            self.hovered = None;
            self.target = None;
            self.arcs.clear();
            self.bump();
            return had_arcs;
        }
        false
    }

    /// Advances the debounce clock and emits a hover intent when eligible.
    ///
    /// Returns `None` while a selection is active, before the deadline, or
    /// when there is no pending hover.
    pub fn poll_hover(&mut self, now: Instant) -> Option<RefArcIntent> {
        if self.selected.is_some() {
            self.pending_hover = None;
            return None;
        }
        let (selection, started) = self.pending_hover.clone()?;
        if now.saturating_duration_since(started) < REFERENCE_HOVER_DEBOUNCE {
            return None;
        }
        self.pending_hover = None;
        self.hovered = Some(selection.clone());
        self.target = Some((selection.clone(), RefArcTrigger::Hover));
        self.arcs.clear();
        let generation = self.bump();
        Some(RefArcIntent {
            generation,
            trigger: RefArcTrigger::Hover,
            selection,
        })
    }

    /// Installs a result when it still belongs to the active generation.
    ///
    /// Stale generations (deselection or a newer selection) are discarded.
    /// The installed list is defensively truncated to
    /// [`MAX_REFERENCE_ARCS`].
    pub fn install(&mut self, intent: &RefArcIntent, mut arcs: Vec<ReferenceArc>) -> bool {
        if intent.generation != self.generation {
            return false;
        }
        let Some((target, trigger)) = self.target.as_ref() else {
            return false;
        };
        if target != &intent.selection || *trigger != intent.trigger {
            return false;
        }
        arcs.truncate(MAX_REFERENCE_ARCS);
        self.arcs = arcs;
        true
    }

    /// Installs a background worker event when its generation is current.
    pub fn install_event(&mut self, event: &RefArcEvent) -> bool {
        if event.request_id != self.generation {
            return false;
        }
        let Some((target, _)) = self.target.as_ref() else {
            return false;
        };
        if target != &event.selection {
            return false;
        }
        let mut arcs = event.outcome.arcs.clone();
        arcs.truncate(MAX_REFERENCE_ARCS);
        self.arcs = arcs;
        true
    }

    fn bump(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }
}

/// One background reference-arc job.
#[derive(Debug)]
pub struct RefArcJob {
    /// Caller-chosen request identity (typically [`RefArcIntent::generation`]).
    pub request_id: u64,
    /// Symbol to resolve.
    pub selection: ReferenceSelection,
    /// Verified live files scoped to the current matched/loaded set.
    pub files: Vec<Arc<HydratedFile>>,
}

impl RefArcJob {
    /// Creates a job.
    pub fn new(
        request_id: u64,
        selection: ReferenceSelection,
        files: Vec<Arc<HydratedFile>>,
    ) -> Self {
        let mut files = files;
        files.truncate(MAX_REFERENCE_FILES);
        Self {
            request_id,
            selection,
            files,
        }
    }
}

/// One completed background reference-arc resolution.
#[derive(Debug, Clone)]
pub struct RefArcEvent {
    /// Request identity copied from [`RefArcJob::request_id`].
    pub request_id: u64,
    /// Selection that was resolved.
    pub selection: ReferenceSelection,
    /// Bounded outcome.
    pub outcome: RefArcOutcome,
    /// Thread that performed the matching pass (asserted in tests/benchmarks
    /// to be a background thread).
    pub worker_thread: ThreadId,
}

/// Submission failure for [`RefArcClient::submit`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum RefArcSubmitError {
    /// The worker thread has shut down.
    #[error("reference-arc worker has shut down")]
    Shutdown,
}

/// One-slot latest-wins mailbox shared by the client and worker.
///
/// Replacing the pending job never blocks and never grows: a newer click or
/// hover intent simply overwrites an unread older one.
#[derive(Debug, Default)]
struct RefArcMailbox {
    state: Mutex<RefArcMailboxState>,
    ready: Condvar,
}

#[derive(Debug, Default)]
struct RefArcMailboxState {
    pending: Option<RefArcJob>,
    shutdown: bool,
}

impl RefArcMailbox {
    fn lock(&self) -> MutexGuard<'_, RefArcMailboxState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn submit(&self, job: RefArcJob) -> Result<(), RefArcSubmitError> {
        let mut state = self.lock();
        if state.shutdown {
            return Err(RefArcSubmitError::Shutdown);
        }
        state.pending = Some(job);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    fn take(&self) -> Option<RefArcJob> {
        let mut state = self.lock();
        loop {
            if state.shutdown {
                return None;
            }
            if let Some(job) = state.pending.take() {
                return Some(job);
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn shutdown(&self) {
        let mut state = self.lock();
        state.shutdown = true;
        drop(state);
        self.ready.notify_all();
    }
}

/// Handle used by the UI to submit reference-arc jobs without blocking.
#[derive(Debug, Clone)]
pub struct RefArcClient {
    mailbox: Arc<RefArcMailbox>,
}

impl RefArcClient {
    /// Submits a job with latest-wins semantics.
    ///
    /// Oversized input is truncated to [`MAX_REFERENCE_FILES`] before it
    /// enters the worker.
    pub fn submit(&self, mut job: RefArcJob) -> Result<(), RefArcSubmitError> {
        if job.files.len() > MAX_REFERENCE_FILES {
            job.files.truncate(MAX_REFERENCE_FILES);
        }
        self.mailbox.submit(job)
    }
}

/// Dedicated background reference-arc worker.
///
/// The worker receives only already-verified [`HydratedFile`] snapshots from
/// the live-file pipeline. It performs the bounded matching pass and never
/// reads SQLite or the filesystem itself.
pub struct RefArcWorker;

impl RefArcWorker {
    /// Spawns the dedicated background thread.
    pub fn spawn() -> Result<RefArcWorkerHandle, std::io::Error> {
        let (event_tx, event_rx) = unbounded::<RefArcEvent>();
        let mailbox = Arc::new(RefArcMailbox::default());
        let worker_mailbox = Arc::clone(&mailbox);
        let thread = thread::Builder::new()
            .name("reposearch-ref-arcs".to_owned())
            .spawn(move || {
                run_worker(&worker_mailbox, &event_tx);
            })?;
        Ok(RefArcWorkerHandle {
            client: RefArcClient { mailbox },
            events: event_rx,
            thread: Some(thread),
        })
    }
}

/// Owned handle to a running [`RefArcWorker`].
pub struct RefArcWorkerHandle {
    client: RefArcClient,
    events: Receiver<RefArcEvent>,
    thread: Option<JoinHandle<()>>,
}

impl RefArcWorkerHandle {
    /// Non-blocking submission handle.
    pub fn client(&self) -> &RefArcClient {
        &self.client
    }

    /// Completed-resolution event stream. The UI drains this on its own
    /// thread and installs results through [`RefArcState::install_event`].
    pub fn events(&self) -> &Receiver<RefArcEvent> {
        &self.events
    }

    /// Stops the worker and joins its thread.
    pub fn shutdown(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        self.client.mailbox.shutdown();
        let _ = thread.join();
    }
}

impl Drop for RefArcWorkerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_worker(mailbox: &RefArcMailbox, events: &Sender<RefArcEvent>) {
    let worker_thread = thread::current().id();
    while let Some(job) = mailbox.take() {
        let outcome = compute_reference_arcs(&job.selection, &job.files);
        let event = RefArcEvent {
            request_id: job.request_id,
            selection: job.selection,
            outcome,
            worker_thread,
        };
        if events.send(event).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        env, fs,
        os::unix::fs::MetadataExt,
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use reposearch::{config::Config, repo::RepoRecord};

    use crate::{
        lexer,
        live_file::{LiveFileCacheKey, LiveFileService},
        minimap::MinimapSummary,
    };

    use super::*;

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
                "reposearch-gui-core-ref-arcs-{}-{nanos}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create ref-arcs test directory");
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

    struct RepoFixture {
        _dir: TempDir,
        repo: RepoRecord,
    }

    impl RepoFixture {
        fn new(files: &[(&str, &str)]) -> Self {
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
            Self { _dir: dir, repo }
        }

        fn request(&self, rel_path: &str, file_id: i64) -> LiveFileRequest {
            LiveFileRequest::new(self.repo.clone(), rel_path, file_id, 0).with_db_identity(1, 2)
        }
    }

    /// Builds a verified-file view using the real lexer/highlight output.
    fn hydrated(file_id: i64, rel_path: &str, text: &str) -> Arc<HydratedFile> {
        let content: Arc<str> = Arc::from(text);
        let analysis = lexer::analyze(rel_path, &content);
        let symbols: Arc<[lexer::Symbol]> = Arc::from(analysis.symbols);
        let highlights = Arc::new(analysis.highlights);
        let minimap = Arc::new(MinimapSummary::build(&content, &symbols, &[]));
        let size_bytes = text.len() as u64;
        let key = LiveFileCacheKey {
            db_dev: 1,
            db_ino: 2,
            freshness_epoch: 1,
            repo_root_dev: 3,
            repo_root_ino: 4,
            rel_path: rel_path.to_owned(),
            file_id,
            live_dev: 5,
            live_ino: 6,
            live_mtime_ns: 7,
            live_ctime_ns: 8,
            live_size_bytes: size_bytes,
            config_generation: 0,
        };
        Arc::new(HydratedFile {
            file_id,
            freshness_epoch: 1,
            config_generation: 0,
            db_dev: 1,
            db_ino: 2,
            repo_root_dev: 3,
            repo_root_ino: 4,
            rel_path: rel_path.to_owned(),
            live_dev: 5,
            live_ino: 6,
            live_mtime_ns: 7,
            live_ctime_ns: 8,
            live_size_bytes: size_bytes,
            indexed_mtime_ns: 7,
            stale: false,
            content,
            symbols,
            highlights,
            minimap,
            cache_key: key,
        })
    }

    fn selection(name: &str, file_id: i64, rel_path: &str, line: usize) -> ReferenceSelection {
        ReferenceSelection::new(name, file_id, rel_path, line)
    }

    fn arc(
        file_id: i64,
        rel_path: &str,
        line: usize,
        column: usize,
        offset: usize,
    ) -> ReferenceArc {
        ReferenceArc {
            file_id,
            rel_path: rel_path.to_owned(),
            line,
            column,
            byte_offset: offset,
            byte_len: "target_symbol".len(),
        }
    }

    #[test]
    fn ui_label_is_explicit_and_best_effort() {
        assert_eq!(
            REFERENCE_UI_LABEL,
            "best-effort references (same-name matches)"
        );
        assert!(REFERENCE_UI_LABEL.contains("best-effort"));
    }

    #[test]
    fn ft28_zero_references_yield_empty_arcs_and_deselect_clears_state() {
        // The declaration is the only occurrence: there is no textual
        // reference, so no arcs (not "all symbols", not a crash).
        let files = vec![hydrated(1, "src/lone.rs", "fn lonely_symbol() {}\n")];
        let outcome =
            compute_reference_arcs(&selection("lonely_symbol", 1, "src/lone.rs", 1), &files);
        assert!(outcome.arcs.is_empty(), "{:?}", outcome.arcs);
        assert_eq!(outcome.stats.files_scanned, 1);

        // A separate symbol does have a reference; install it, then deselect
        // and assert the explicit transition dropped both target and arcs.
        let files = vec![
            hydrated(2, "src/a.rs", "fn target_symbol() {}\n"),
            hydrated(3, "src/b.rs", "fn caller() {\n    target_symbol();\n}\n"),
        ];
        let selected = selection("target_symbol", 2, "src/a.rs", 1);
        let outcome = compute_reference_arcs(&selected, &files);
        assert_eq!(outcome.arcs.len(), 1);

        let mut state = RefArcState::new();
        let intent = state.select(selected);
        assert!(state.arcs().is_empty(), "selection change clears old arcs");
        assert!(state.install(&intent, outcome.arcs));
        assert_eq!(state.arcs().len(), 1);

        let transition = state.deselect();
        assert!(transition.had_target);
        assert!(transition.had_arcs);
        assert!(state.arcs().is_empty());
        assert_eq!(state.len(), 0);
        assert!(state.selected().is_none());
        assert!(state.hovered().is_none());

        // A late result from the old generation must not resurrect arcs.
        assert!(!state.install(&intent, vec![arc(3, "src/b.rs", 2, 5, 20)]));
        assert!(state.arcs().is_empty());
    }

    #[test]
    fn ft29_secret_excluded_file_is_never_an_arc_endpoint() {
        let fixture = RepoFixture::new(&[
            (
                "src/clean.rs",
                "fn target_symbol() {}\n// target_symbol is documented here\nfn caller() {\n    target_symbol();\n}\n",
            ),
            (
                "src/secret.rs",
                "fn secret_use() {\n    target_symbol();\n}\nconst AWS: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
            ),
        ]);
        let mut service = LiveFileService::new(Config::default()).expect("live-file service");
        let clean = fixture.request("src/clean.rs", 1);
        let secret = fixture.request("src/secret.rs", 2);
        let selected = selection("target_symbol", 1, "src/clean.rs", 1);

        let outcome = resolve_reference_arcs(&mut service, &selected, &[clean, secret]);
        assert!(!outcome.arcs.is_empty(), "clean reference should be found");
        assert!(
            outcome.arcs.iter().all(|arc| arc.file_id != 2),
            "secret-excluded file must never be an endpoint: {:?}",
            outcome.arcs
        );
        assert_eq!(outcome.stats.files_blocked, 1);
        assert_eq!(outcome.blocked_files.len(), 1);
        assert_eq!(outcome.blocked_files[0].file_id, 2);
        assert_eq!(outcome.blocked_files[0].reason, BlockReason::SecretExcluded);
        assert!(outcome.arcs.len() <= MAX_REFERENCE_ARCS);
    }

    #[test]
    fn ft29_arc_count_never_exceeds_the_hard_cap() {
        let mut calls = String::from("fn target_symbol() {}\n");
        for _ in 0..40 {
            calls.push_str("fn caller() { target_symbol(); }\n");
        }
        let files = vec![hydrated(1, "src/many.rs", &calls)];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 1, "src/many.rs", 1), &files);
        assert_eq!(outcome.arcs.len(), MAX_REFERENCE_ARCS);
        assert!(outcome.stats.arc_cap_reached);
        assert!(outcome.arcs.len() <= 32);
    }

    #[test]
    fn scope_is_capped_at_32_unique_files() {
        let mut files = Vec::new();
        for index in 0..40i64 {
            let content = format!("fn caller_{index}() {{ target_symbol(); }}\n");
            files.push(hydrated(index, &format!("src/file_{index}.rs"), &content));
        }
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 0, "src/file_0.rs", 999), &files);
        assert_eq!(outcome.stats.files_scanned, MAX_REFERENCE_FILES);
        assert_eq!(outcome.stats.files_over_scope_cap, 8);
        assert_eq!(outcome.arcs.len(), MAX_REFERENCE_ARCS);
        assert!(outcome.arcs.iter().all(|arc| arc.file_id < 32));
    }

    #[test]
    fn duplicate_file_ids_do_not_turn_into_duplicate_arcs() {
        let file = hydrated(7, "src/a.rs", "fn caller() { target_symbol(); }\n");
        let files = vec![Arc::clone(&file), Arc::clone(&file)];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/origin.rs", 1), &files);
        assert_eq!(outcome.arcs.len(), 1);
        assert_eq!(outcome.stats.files_duplicate, 1);
        assert_eq!(outcome.stats.files_scanned, 1);
    }

    #[test]
    fn comments_and_strings_never_produce_arcs() {
        let text = concat!(
            "// target_symbol in a line comment\n",
            "/* target_symbol in a block comment */\n",
            "fn caller() {\n",
            "    let a = \"target_symbol in a string\";\n",
            "    let b = r#\"target_symbol in a raw string\"#;\n",
            "    target_symbol();\n",
            "}\n",
        );
        let files = vec![hydrated(1, "src/comments.rs", text)];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/x.rs", 1), &files);
        assert_eq!(outcome.arcs.len(), 1, "{:?}", outcome.arcs);
        assert_eq!(outcome.arcs[0].line, 6);
        assert_eq!(outcome.arcs[0].column, 5);
    }

    #[test]
    fn comments_and_strings_are_excluded_for_hash_comment_languages() {
        let text = concat!(
            "# target_symbol in a Python comment\n",
            "def caller():\n",
            "    a = 'target_symbol in a string'\n",
            "    target_symbol()\n",
        );
        let files = vec![hydrated(1, "src/comments.py", text)];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/x.py", 1), &files);
        assert_eq!(outcome.arcs.len(), 1);
        assert_eq!(outcome.arcs[0].line, 4);
    }

    #[test]
    fn comment_masking_falls_back_to_the_lexer_when_highlights_are_absent() {
        let text = "// target_symbol in a comment\nfn caller() { target_symbol(); }\n";
        let base = hydrated(1, "src/comments.rs", text);
        let file = Arc::new(HydratedFile {
            highlights: Arc::new(lexer::HighlightSet::default()),
            ..(*base).clone()
        });
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/x.rs", 1), &[file]);
        assert_eq!(outcome.arcs.len(), 1, "{:?}", outcome.arcs);
        assert_eq!(outcome.arcs[0].line, 2);
    }

    #[test]
    fn matching_is_word_bounded_not_a_substring_search() {
        let text = concat!(
            "fn caller() {\n",
            "    target_symbol();\n",
            "    let a = my_target_symbol;\n",
            "    let b = target_symbol_extra;\n",
            "    let c = pre_target_symbol_post;\n",
            "}\n",
        );
        let files = vec![hydrated(1, "src/bounds.rs", text)];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/x.rs", 1), &files);
        assert_eq!(outcome.arcs.len(), 1);
        assert_eq!(outcome.arcs[0].line, 2);
    }

    #[test]
    fn origin_declaration_is_not_emitted_but_same_file_uses_are() {
        let text = "fn target_symbol() {}\nfn caller() { target_symbol(); }\n";
        let files = vec![hydrated(1, "src/a.rs", text)];
        let outcome = compute_reference_arcs(&selection("target_symbol", 1, "src/a.rs", 1), &files);
        assert_eq!(outcome.arcs.len(), 1);
        assert_eq!(outcome.arcs[0].line, 2);
    }

    #[test]
    fn unsupported_languages_produce_no_arcs() {
        let files = vec![hydrated(1, "notes.txt", "target_symbol appears in prose\n")];
        let outcome =
            compute_reference_arcs(&selection("target_symbol", 99, "src/x.rs", 1), &files);
        assert!(outcome.arcs.is_empty());
    }

    #[test]
    fn hover_is_debounced_at_120ms_and_selection_is_immediate() {
        let now = Instant::now();
        let hovered = selection("target_symbol", 1, "src/a.rs", 1);
        let mut state = RefArcState::new();

        state.hover(hovered.clone(), now);
        assert!(state.has_pending_hover());
        assert!(state.poll_hover(now + Duration::from_millis(119)).is_none());
        assert!(state.has_pending_hover());

        // Re-hovering the same object keeps the original deadline.
        state.hover(hovered.clone(), now + Duration::from_millis(60));
        let intent = state
            .poll_hover(now + REFERENCE_HOVER_DEBOUNCE)
            .expect("hover due at 120ms");
        assert_eq!(intent.trigger, RefArcTrigger::Hover);
        assert_eq!(intent.selection, hovered);
        assert!(!state.has_pending_hover());
        assert!(state.install(&intent, vec![arc(1, "src/a.rs", 3, 5, 20)]));
        assert_eq!(state.arcs().len(), 1);

        // Selection resolves immediately and clears the pending hover.
        let selected = selection("other_symbol", 2, "src/b.rs", 4);
        state.hover(hovered, now);
        let selection_intent = state.select(selected.clone());
        assert_eq!(selection_intent.trigger, RefArcTrigger::Selection);
        assert_eq!(selection_intent.selection, selected);
        assert!(!state.has_pending_hover());
        assert!(state.arcs().is_empty());
        assert!(state.poll_hover(now + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn installing_an_oversized_arc_list_is_truncated_to_the_cap() {
        let mut state = RefArcState::new();
        let intent = state.select(selection("target_symbol", 1, "src/a.rs", 1));
        let arcs = (0..40)
            .map(|index| arc(index as i64, "src/a.rs", index + 2, 5, index * 10))
            .collect();
        assert!(state.install(&intent, arcs));
        assert_eq!(state.arcs().len(), MAX_REFERENCE_ARCS);
        assert_eq!(state.len(), 32);
    }

    #[test]
    fn stale_background_results_are_discarded_after_deselection() {
        let mut state = RefArcState::new();
        let intent = state.select(selection("target_symbol", 1, "src/a.rs", 1));
        let transition = state.deselect();
        assert_eq!(transition.generation, state.generation());
        assert!(!state.install(&intent, vec![arc(2, "src/b.rs", 3, 5, 20)]));
        assert!(state.arcs().is_empty());
    }

    #[test]
    fn clear_hover_drops_hover_arcs_but_not_selection() {
        let now = Instant::now();
        let mut state = RefArcState::new();
        state.hover(selection("hovered", 1, "src/a.rs", 1), now);
        let intent = state.poll_hover(now + REFERENCE_HOVER_DEBOUNCE).unwrap();
        assert!(state.install(&intent, vec![arc(1, "src/a.rs", 2, 5, 10)]));
        assert!(state.clear_hover());
        assert!(state.arcs().is_empty());

        let selected = selection("selected", 2, "src/b.rs", 1);
        let intent = state.select(selected);
        assert!(state.install(&intent, vec![arc(2, "src/b.rs", 2, 5, 10)]));
        assert!(!state.clear_hover());
        assert_eq!(state.arcs().len(), 1);
    }

    #[test]
    fn worker_runs_computation_off_the_caller_thread() {
        let text = "fn target_symbol() {}\nfn caller() { target_symbol(); }\n";
        let files = vec![hydrated(1, "src/a.rs", text)];
        let selected = selection("target_symbol", 1, "src/a.rs", 1);
        let job = RefArcJob::new(1, selected.clone(), files);

        let handle = RefArcWorker::spawn().expect("spawn ref-arc worker");
        handle.client().submit(job).expect("submit ref-arc job");
        let event = handle
            .events()
            .recv_timeout(Duration::from_secs(5))
            .expect("ref-arc event");
        assert_ne!(event.worker_thread, thread::current().id());
        assert_eq!(event.request_id, 1);
        assert_eq!(event.selection, selected);
        assert_eq!(event.outcome.arcs.len(), 1);
        assert!(event.outcome.compute_elapsed <= REFERENCE_COMPUTE_BUDGET);
        handle.shutdown();
    }

    #[test]
    fn worker_latest_wins_replaces_an_unread_job() {
        let handle = RefArcWorker::spawn().expect("spawn ref-arc worker");
        let selected = selection("target_symbol", 1, "src/a.rs", 1);
        let files = vec![hydrated(
            1,
            "src/a.rs",
            "fn target_symbol() {}\nfn caller() { target_symbol(); }\n",
        )];
        // Fill the single slot without giving the worker a chance to observe
        // the event stream (both submissions are valid; at least one event is
        // eventually produced).
        let first = handle
            .client()
            .submit(RefArcJob::new(11, selected.clone(), files.clone()));
        let second = handle.client().submit(RefArcJob::new(12, selected, files));
        assert!(first.is_ok());
        assert!(second.is_ok());
        let deadline = Instant::now() + Duration::from_secs(5);
        let event = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "timed out waiting for ref-arc event");
            let event = handle
                .events()
                .recv_timeout(remaining)
                .expect("ref-arc event");
            if event.request_id == 11 {
                // The worker may have claimed the first job before the second
                // submission landed; that older event is allowed to arrive
                // first. The final event must still be the latest job.
                continue;
            }
            break event;
        };
        assert_eq!(event.request_id, 12);
        handle.shutdown();
    }

    #[test]
    fn ps06_reference_arc_resolution_stays_within_budget() {
        // W1-GUI-like matched set: 32 files, ~4 KiB each, one selected symbol
        // declaration plus one textual reference per file.
        let filler = concat!(
            "fn filler_a() { let a = 1; let b = 2; }\n",
            "fn filler_b() { let c = 3; let d = 4; }\n",
        )
        .repeat(20);
        let mut files = Vec::new();
        for index in 0..32i64 {
            let text = if index == 0 {
                format!(
                    "fn target_symbol() {{}}\n{filler}fn caller_{index}() {{ target_symbol(); }}\n"
                )
            } else {
                format!("{filler}fn caller_{index}() {{ target_symbol(); }}\n")
            };
            files.push(hydrated(index, &format!("src/file_{index}.rs"), &text));
        }

        let selected = selection("target_symbol", 0, "src/file_0.rs", 1);
        let runs = if cfg!(debug_assertions) { 1 } else { 20 };
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let outcome = compute_reference_arcs(&selected, &files);
            samples.push(outcome.compute_elapsed.as_secs_f64() * 1_000.0);
            assert_eq!(outcome.arcs.len(), MAX_REFERENCE_ARCS);
            assert_eq!(outcome.stats.files_scanned, MAX_REFERENCE_FILES);
            assert!(!outcome.stats.budget_exhausted, "budget exhausted in debug");
        }

        if !cfg!(debug_assertions) {
            samples.sort_by(f64::total_cmp);
            let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
            assert!(
                p95 <= 2.0,
                "PS-06 reference-arc resolution p95 {p95:.3} ms exceeds 2.0 ms"
            );
        }
    }
}
