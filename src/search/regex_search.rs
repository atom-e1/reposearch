#![forbid(unsafe_code)]

//! Regex search with sound-literal trigram acceleration and bounded fallback
//! (S-10, D-02, D-11, D-12).
//!
//! Required prefix/suffix literals are extracted with
//! `regex_syntax::hir::literal::Extractor`. Only finite sequences are used, and
//! every alternative must yield at least one trigram; otherwise the search uses
//! the bounded full scan. Candidate chunks or files are selected through
//! `fts_trigram`, then the regex itself verifies every span in Rust.
//!
//! `RegexBuilder` uses 10 MiB `size_limit`/`dfa_size_limit`, so malformed or
//! oversized patterns become structured [`SearchError::InvalidRegex`] errors
//! and ReDoS-shaped patterns stay within linear-time automata (D-12/D-22).
//!
//! Regexes whose potential match span can exceed the 8-line / 4,096-byte chunk
//! overlap window (unbounded repetition, explicit multi-line spans, or an
//! unknown maximum length) are verified against losslessly reassembled
//! primary bytes, with `truncated: true` if `max_fallback_scan_bytes` is hit.

use globset::GlobMatcher;
use regex::Regex;
use regex_syntax::hir::{
    literal::{ExtractKind, Extractor, Seq},
    Class, Hir, HirKind,
};
use rusqlite::{params, Connection};

use super::line_map::LineIndex;
use super::trigram::{combine_plans, TrigramPlan};
use super::{
    compile_path, effective_scan_budget, file_primary_byte_len, load_primary_file, load_repo_names,
    newline_count, stream_reassembled_files, validate_limit, CandidateFile, HitAccumulator,
    IndexedChunk, SearchError, SearchResponse, DEFAULT_LIMIT, DEFAULT_MAX_FALLBACK_SCAN_BYTES,
    MAX_OVERLAP_BYTES, MAX_OVERLAP_LINES, REGEX_SIZE_LIMIT,
};

const TRIGRAM_REGEX_UNFILTERED_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM fts_trigram \
     JOIN chunks c ON c.id = fts_trigram.rowid \
     WHERE fts_trigram MATCH ?1";

const TRIGRAM_REGEX_FILTERED_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM fts_trigram \
     JOIN chunks c ON c.id = fts_trigram.rowid \
     WHERE fts_trigram MATCH ?1 \
       AND (?2 IS NULL OR c.repo_id = ?2) \
       AND (?3 IS NULL OR c.ext = ?3)";

const TRIGRAM_REGEX_CANDIDATE_FILES_SQL: &str =
    "SELECT DISTINCT c.file_id, c.repo_id, c.ext, c.rel_path \
     FROM fts_trigram \
     JOIN chunks c ON c.id = fts_trigram.rowid \
     WHERE fts_trigram MATCH ?1 \
       AND (?2 IS NULL OR c.repo_id = ?2) \
       AND (?3 IS NULL OR c.ext = ?3) \
     ORDER BY c.file_id";

const BOUNDED_REGEX_CHUNKS_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM chunks c \
     WHERE (?1 IS NULL OR c.repo_id = ?1) AND (?2 IS NULL OR c.ext = ?2) \
     ORDER BY c.id";

/// Maximum number of literal alternatives accepted for one prefilter query.
const MAX_PREFILTER_ALTERNATIVES: usize = 32;

/// Maximum finite match span accepted by the regex engine.
///
/// Fixed-size repetitions larger than this would compile into an enormous
/// automaton (e.g. `a{100000}`), turning a single query into an unbounded
/// resource sink. The D-12 acceptance criterion explicitly allows such an
/// oversized pattern to fail cleanly instead of running; the check happens
/// before compilation so the rejection is deterministic and cheap.
pub const MAX_REGEX_SPAN_BYTES: usize = 64 * 1024;

/// Maximum `{n}` repetition count accepted at any one repetition node.
///
/// This is a second, automaton-size-oriented guard: a span can stay under
/// [`MAX_REGEX_SPAN_BYTES`] while still expanding a single counted repetition
/// into tens of thousands of NFA states.
pub const MAX_REGEX_REPETITION: u32 = 16 * 1024;

/// Parameters for one regex search (D-11/D-12).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexSearchRequest {
    /// Regular expression source.
    pub pattern: String,
    /// Optional `chunks.repo_id` equality filter (always parameterized).
    pub repo_id: Option<i64>,
    /// Optional `chunks.ext` equality filter (always parameterized).
    pub ext: Option<String>,
    /// Optional glob applied to `chunks.rel_path`.
    pub path: Option<String>,
    /// Maximum number of individual match spans to return.
    pub limit: usize,
    /// Enable case-insensitive matching (D-23).
    pub ignore_case: bool,
    /// Raise the bounded scan budget for this query (D-11).
    pub allow_broad: bool,
    /// Byte budget for the bounded/reassembly fallback paths.
    pub max_fallback_scan_bytes: u64,
}

impl Default for RegexSearchRequest {
    fn default() -> Self {
        Self {
            pattern: String::new(),
            repo_id: None,
            ext: None,
            path: None,
            limit: DEFAULT_LIMIT,
            ignore_case: false,
            allow_broad: false,
            max_fallback_scan_bytes: DEFAULT_MAX_FALLBACK_SCAN_BYTES,
        }
    }
}

impl RegexSearchRequest {
    /// Build a request for `pattern` with spec defaults.
    pub fn new(pattern: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            ..Self::default()
        }
    }

    /// Set the repository id filter.
    pub fn with_repo_id(mut self, repo_id: i64) -> Self {
        self.repo_id = Some(repo_id);
        self
    }

    /// Set the extension filter (for example `rs`, without a leading dot).
    pub fn with_ext(mut self, ext: impl Into<String>) -> Self {
        self.ext = Some(ext.into());
        self
    }

    /// Set the `rel_path` glob filter.
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Set the result limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Enable case-insensitive matching.
    pub fn with_ignore_case(mut self, ignore_case: bool) -> Self {
        self.ignore_case = ignore_case;
        self
    }

    /// Enable `--allow-broad` scan-budget raising.
    pub fn with_allow_broad(mut self, allow_broad: bool) -> Self {
        self.allow_broad = allow_broad;
        self
    }

    /// Set the bounded fallback scan budget.
    pub fn with_max_fallback_scan_bytes(mut self, bytes: u64) -> Self {
        self.max_fallback_scan_bytes = bytes;
        self
    }
}

/// Execute one regex search.
///
/// The search runs inside one read transaction when the connection is in
/// autocommit mode, so candidate rows, column lookups, and reassembly all
/// observe a single WAL snapshot even while a writer is active (D-18).
pub fn search_regex(
    conn: &Connection,
    request: &RegexSearchRequest,
) -> Result<SearchResponse, SearchError> {
    validate_limit(request.limit)?;
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_regex_in_snapshot(&transaction, request)
    } else {
        search_regex_in_snapshot(conn, request)
    }
}

/// Execute a regex request without the public `MAX_LIMIT` validation.
///
/// Crate-internal, used exclusively by `search::execute_raw_unclamped`.
pub(crate) fn search_raw(
    conn: &Connection,
    request: &RegexSearchRequest,
) -> Result<SearchResponse, SearchError> {
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_regex_in_snapshot(&transaction, request)
    } else {
        search_regex_in_snapshot(conn, request)
    }
}

fn search_regex_in_snapshot(
    conn: &Connection,
    request: &RegexSearchRequest,
) -> Result<SearchResponse, SearchError> {
    let analysis = analyze(&request.pattern)?;
    let regex = build_regex(&request.pattern, request.ignore_case)?;
    let path = compile_path(request.path.as_deref())?;
    let budget = effective_scan_budget(request.max_fallback_scan_bytes, request.allow_broad);

    if analysis.needs_reassembly {
        let reassembly_plans = analysis
            .prefilter_fits_overlap
            .then_some(analysis.prefilter.as_deref())
            .flatten();
        search_reassembled(
            conn,
            request,
            path.as_ref(),
            &regex,
            reassembly_plans,
            budget,
        )
    } else {
        match analysis.prefilter.as_deref() {
            Some(plans) => search_prefiltered_chunks(conn, request, path.as_ref(), &regex, plans),
            None => search_bounded_chunks(conn, request, path.as_ref(), &regex, budget),
        }
    }
}

/// Alias matching the story's `regex_search` module terminology.
pub fn search(
    conn: &Connection,
    request: &RegexSearchRequest,
) -> Result<SearchResponse, SearchError> {
    search_regex(conn, request)
}

fn build_regex(pattern: &str, ignore_case: bool) -> Result<Regex, SearchError> {
    regex::RegexBuilder::new(pattern)
        .case_insensitive(ignore_case)
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_SIZE_LIMIT)
        .build()
        .map_err(|error| SearchError::InvalidRegex {
            pattern: pattern.to_owned(),
            reason: error.to_string(),
        })
}

/// Static analysis deciding the execution path and prefilter.
struct RegexAnalysis {
    /// Verify against losslessly reassembled whole files (D-02/D-12).
    needs_reassembly: bool,
    /// Trigram alternatives for `fts_trigram` candidate selection.
    prefilter: Option<Vec<TrigramPlan>>,
    /// True when every extracted literal fits inside the chunk overlap window,
    /// making chunk-level `fts_trigram` file prefiltering 100% sound even when
    /// the overall regex requires whole-file reassembly.
    prefilter_fits_overlap: bool,
}

fn analyze(pattern: &str) -> Result<RegexAnalysis, SearchError> {
    let hir = regex_syntax::ParserBuilder::new()
        .build()
        .parse(pattern)
        .map_err(|error| SearchError::InvalidRegex {
            pattern: pattern.to_owned(),
            reason: error.to_string(),
        })?;

    let max_bytes = hir.properties().maximum_len();
    if let Some(bytes) = max_bytes {
        if bytes > MAX_REGEX_SPAN_BYTES {
            return Err(SearchError::InvalidRegex {
                pattern: pattern.to_owned(),
                reason: format!(
                    "potential match span of {bytes} bytes exceeds the {MAX_REGEX_SPAN_BYTES}-byte resource bound"
                ),
            });
        }
    }
    let max_newlines = max_newlines(&hir);
    let largest_repetition = largest_repetition(&hir);
    if largest_repetition > MAX_REGEX_REPETITION {
        return Err(SearchError::InvalidRegex {
            pattern: pattern.to_owned(),
            reason: format!(
                "counted repetition of {largest_repetition} exceeds the {MAX_REGEX_REPETITION}-repetition resource bound"
            ),
        });
    }
    // Look-around assertions depend on bytes outside a match. Start/end
    // anchors (`^`, `$`, `\A`, `\z`, multi-line forms) especially refer to the
    // whole haystack, and `\b` at a mid-line chunk edge would observe the
    // wrong neighbours. Patterns containing any look assertion therefore use
    // whole-file reassembly.
    let has_lookaround = !hir.properties().look_set().is_empty();
    let needs_reassembly = has_lookaround
        || max_bytes.is_none_or(|bytes| bytes > MAX_OVERLAP_BYTES)
        || max_newlines.is_none_or(|newlines| newlines > MAX_OVERLAP_LINES as u64);

    let (prefilter, prefilter_fits_overlap) = prefilter_plans(&hir);
    Ok(RegexAnalysis {
        needs_reassembly,
        prefilter,
        prefilter_fits_overlap,
    })
}

/// Whether `pattern` has a sound trigram prefilter that fits the chunk
/// overlap window (D-05 adaptive debounce input).
///
/// Invalid patterns and literal-free/broad patterns return `false`; callers
/// use this to choose the 0 ms fast-path debounce versus the 35 ms broad-query
/// micro-debounce without duplicating HIR analysis.
pub fn is_sound_prefiltered(pattern: &str) -> bool {
    analyze(pattern)
        .is_ok_and(|analysis| analysis.prefilter.is_some() && analysis.prefilter_fits_overlap)
}

/// Extract sound prefix alternatives, falling back to suffix alternatives.
///
/// Every match begins with one of the prefix literals (or ends with one of the
/// suffix literals). Each alternative must produce at least one trigram;
/// otherwise no trigram prefilter can be sound and the caller falls back to the
/// bounded full scan (D-12).
fn prefilter_plans(hir: &Hir) -> (Option<Vec<TrigramPlan>>, bool) {
    let prefix = Extractor::new().extract(hir);
    if let Some((plans, fits_overlap)) = plans_from_seq(&prefix) {
        return (Some(plans), fits_overlap);
    }
    let suffix = Extractor::new().kind(ExtractKind::Suffix).extract(hir);
    match plans_from_seq(&suffix) {
        Some((plans, fits_overlap)) => (Some(plans), fits_overlap),
        None => (None, false),
    }
}

fn plans_from_seq(sequence: &Seq) -> Option<(Vec<TrigramPlan>, bool)> {
    let literals = sequence.literals()?;
    if literals.is_empty() || literals.len() > MAX_PREFILTER_ALTERNATIVES {
        return None;
    }

    let mut plans = Vec::with_capacity(literals.len());
    let mut fits_overlap = true;
    for literal in literals {
        if literal.is_empty() {
            return None;
        }
        let bytes = literal.as_bytes();
        if bytes.len() > MAX_OVERLAP_BYTES || newline_count(bytes) > MAX_OVERLAP_LINES {
            fits_overlap = false;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        plans.push(TrigramPlan::new(text)?);
    }
    Some((plans, fits_overlap))
}

/// Conservative upper bound on the number of `\n` bytes in any match.
///
/// `None` means unbounded (or a regex matching nothing), either of which forces
/// the reassembly path. A class contributes one newline when it can match
/// `\n`; literals contribute their newline count; repetitions multiply.
fn max_newlines(hir: &Hir) -> Option<u64> {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => Some(0),
        HirKind::Literal(literal) => {
            Some(literal.0.iter().filter(|byte| **byte == b'\n').count() as u64)
        }
        HirKind::Class(class) => Some(u64::from(class_contains_newline(class))),
        HirKind::Repetition(repetition) => {
            let inner = max_newlines(&repetition.sub)?;
            if inner == 0 {
                return Some(0);
            }
            repetition
                .max
                .map(|max| inner.saturating_mul(u64::from(max)))
        }
        HirKind::Capture(capture) => max_newlines(&capture.sub),
        HirKind::Concat(parts) => {
            let mut total = 0_u64;
            for part in parts {
                total = total.saturating_add(max_newlines(part)?);
            }
            Some(total)
        }
        HirKind::Alternation(parts) => {
            let mut maximum = 0_u64;
            for part in parts {
                maximum = maximum.max(max_newlines(part)?);
            }
            Some(maximum)
        }
    }
}

fn class_contains_newline(class: &Class) -> bool {
    match class {
        Class::Unicode(class) => class
            .ranges()
            .iter()
            .any(|range| (range.start()..=range.end()).contains(&'\n')),
        Class::Bytes(class) => class
            .ranges()
            .iter()
            .any(|range| (range.start()..=range.end()).contains(&b'\n')),
    }
}

/// Largest explicit `{n}` / `{m,n}` repetition count anywhere in the HIR.
fn largest_repetition(hir: &Hir) -> u32 {
    match hir.kind() {
        HirKind::Empty | HirKind::Literal(_) | HirKind::Class(_) | HirKind::Look(_) => 0,
        HirKind::Repetition(repetition) => repetition
            .max
            .unwrap_or(repetition.min)
            .max(largest_repetition(&repetition.sub)),
        HirKind::Capture(capture) => largest_repetition(&capture.sub),
        HirKind::Concat(parts) | HirKind::Alternation(parts) => {
            parts.iter().map(largest_repetition).max().unwrap_or(0)
        }
    }
}

fn search_prefiltered_chunks(
    conn: &Connection,
    request: &RegexSearchRequest,
    path: Option<&GlobMatcher>,
    regex: &Regex,
    plans: &[TrigramPlan],
) -> Result<SearchResponse, SearchError> {
    let expression = combine_plans(plans).ok_or_else(|| {
        SearchError::InvalidIndex("regex prefilter produced no usable expression".to_owned())
    })?;

    let repo_names = load_repo_names(conn)?;
    let unfiltered = request.repo_id.is_none() && request.ext.is_none();
    let mut statement = if unfiltered {
        conn.prepare_cached(TRIGRAM_REGEX_UNFILTERED_SQL)?
    } else {
        conn.prepare_cached(TRIGRAM_REGEX_FILTERED_SQL)?
    };
    let mut rows = if unfiltered {
        statement.query(params![expression])?
    } else {
        statement.query(params![expression, request.repo_id, request.ext.as_deref()])?
    };

    let mut accumulator = HitAccumulator::new(conn, request.limit);
    while !accumulator.is_full() {
        let Some(row) = rows.next()? else {
            break;
        };
        if let Some(matcher) = path {
            let rel_path = row.get_ref(4)?.as_str().map_err(rusqlite::Error::from)?;
            if !matcher.is_match(rel_path) {
                continue;
            }
        }
        let content = row.get_ref(9)?.as_str().map_err(rusqlite::Error::from)?;
        let mut decoded: Option<IndexedChunk<'_>> = None;
        for matched in regex.find_iter(content) {
            let chunk = match decoded {
                Some(chunk) => chunk,
                None => {
                    let c = IndexedChunk::from_row_with_repos(row, &repo_names, content)?;
                    decoded = Some(c);
                    c
                }
            };
            accumulator.push_chunk_span(&chunk, matched.start(), matched.end())?;
            if accumulator.is_full() {
                break;
            }
        }
    }

    Ok(accumulator.finish(false, None))
}

fn search_bounded_chunks(
    conn: &Connection,
    request: &RegexSearchRequest,
    path: Option<&GlobMatcher>,
    regex: &Regex,
    budget: u64,
) -> Result<SearchResponse, SearchError> {
    let repo_names = load_repo_names(conn)?;
    let mut statement = conn.prepare_cached(BOUNDED_REGEX_CHUNKS_SQL)?;
    let mut rows = statement.query(params![request.repo_id, request.ext.as_deref()])?;

    let mut accumulator = HitAccumulator::new(conn, request.limit);
    let mut scanned_bytes = 0_u64;
    let mut truncated = false;
    let mut warning = None;

    while !accumulator.is_full() {
        let Some(row) = rows.next()? else {
            break;
        };
        if let Some(matcher) = path {
            let rel_path = row.get_ref(4)?.as_str().map_err(rusqlite::Error::from)?;
            if !matcher.is_match(rel_path) {
                continue;
            }
        }
        let content = row.get_ref(9)?.as_str().map_err(rusqlite::Error::from)?;

        let chunk_bytes = u64::try_from(content.len()).unwrap_or(u64::MAX);
        if scanned_bytes.saturating_add(chunk_bytes) > budget {
            truncated = true;
            warning = Some(budget_warning(budget));
            break;
        }
        scanned_bytes = scanned_bytes.saturating_add(chunk_bytes);

        let mut decoded: Option<IndexedChunk<'_>> = None;
        for matched in regex.find_iter(content) {
            let chunk = match decoded {
                Some(chunk) => chunk,
                None => {
                    let c = IndexedChunk::from_row_with_repos(row, &repo_names, content)?;
                    decoded = Some(c);
                    c
                }
            };
            accumulator.push_chunk_span(&chunk, matched.start(), matched.end())?;
            if accumulator.is_full() {
                break;
            }
        }
    }

    Ok(accumulator.finish(truncated, warning))
}

fn search_reassembled(
    conn: &Connection,
    request: &RegexSearchRequest,
    path: Option<&GlobMatcher>,
    regex: &Regex,
    prefilter: Option<&[TrigramPlan]>,
    budget: u64,
) -> Result<SearchResponse, SearchError> {
    if let Some(plans) = prefilter {
        if let Some(expression) = combine_plans(plans) {
            // Sound file-level prefilter: every extracted alternative literal
            // fits inside the 8-line / 4,096-byte overlap window, so any file
            // containing a match has at least one chunk matching `fts_trigram`.
            let repo_names = load_repo_names(conn)?;
            let mut stmt = conn.prepare_cached(TRIGRAM_REGEX_CANDIDATE_FILES_SQL)?;
            let mut rows =
                stmt.query(params![expression, request.repo_id, request.ext.as_deref()])?;

            let mut files = Vec::new();
            while let Some(row) = rows.next()? {
                let rel_path_ref = row.get_ref(3)?.as_str().map_err(rusqlite::Error::from)?;
                if let Some(matcher) = path {
                    if !matcher.is_match(rel_path_ref) {
                        continue;
                    }
                }
                let r_id: i64 = row.get(1)?;
                files.push(CandidateFile {
                    file_id: row.get(0)?,
                    repo_id: r_id,
                    ext: row.get(2)?,
                    rel_path: rel_path_ref.to_owned(),
                    repo_name: repo_names.get(&r_id).cloned().unwrap_or_default(),
                });
            }

            let mut accumulator = HitAccumulator::new(conn, request.limit);
            let mut scanned_bytes = 0_u64;
            let mut truncated = false;
            let mut warning = None;

            for file in files {
                if accumulator.is_full() {
                    break;
                }
                let file_bytes = file_primary_byte_len(conn, file.file_id)?;
                if scanned_bytes.saturating_add(file_bytes) > budget {
                    truncated = true;
                    warning = Some(budget_warning(budget));
                    break;
                }
                let Some(loaded) = load_primary_file(conn, file.file_id)? else {
                    continue;
                };
                scanned_bytes = scanned_bytes.saturating_add(file_bytes);
                let mut lines: Option<LineIndex> = None;
                for matched in regex.find_iter(&loaded.text) {
                    let idx = lines.get_or_insert_with(|| LineIndex::new(&loaded.text));
                    accumulator.push_file_span(
                        file.as_view(),
                        &loaded.text,
                        &loaded.chunks,
                        idx,
                        matched.start(),
                        matched.end(),
                    )?;
                    if accumulator.is_full() {
                        break;
                    }
                }
            }
            return Ok(accumulator.finish(truncated, warning));
        }
    }

    // Literal-free or long-literal regex: stream all chunks in ONE single SQL
    // query reusing buffers across files and lazily building LineIndex only on
    // files that actually match.
    let mut accumulator = HitAccumulator::new(conn, request.limit);
    let truncated = stream_reassembled_files(
        conn,
        request.repo_id,
        request.ext.as_deref(),
        path,
        budget,
        |file, text, chunks| {
            let mut lines: Option<LineIndex> = None;
            for matched in regex.find_iter(text) {
                let idx = lines.get_or_insert_with(|| LineIndex::new(text));
                accumulator.push_file_span(
                    file,
                    text,
                    chunks,
                    idx,
                    matched.start(),
                    matched.end(),
                )?;
                if accumulator.is_full() {
                    break;
                }
            }
            Ok(!accumulator.is_full())
        },
    )?;

    let warning = truncated.then(|| budget_warning(budget));
    Ok(accumulator.finish(truncated, warning))
}

fn budget_warning(budget: u64) -> String {
    format!("regex search scan budget of {budget} bytes exhausted; results may be incomplete")
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;
    use crate::{
        config::Config,
        db::{test_support::TestDir, Db},
        indexer::chunker::{chunk_text, line_count},
    };

    fn parse_hir(pattern: &str) -> Hir {
        regex_syntax::ParserBuilder::new()
            .build()
            .parse(pattern)
            .expect("parse pattern")
    }

    fn insert_repo(conn: &Connection, name: &str) -> i64 {
        conn.execute(
            "INSERT INTO repos(name, root_path, root_dev, root_ino, created_at) \
             VALUES (?1, ?2, 0, 0, 0)",
            params![name, format!("/tmp/{name}")],
        )
        .expect("insert repo");
        conn.last_insert_rowid()
    }

    fn insert_file(conn: &Connection, repo_id: i64, rel_path: &str, ext: &str, text: &str) -> i64 {
        conn.execute(
            "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
             VALUES (?1, ?2, ?3, 0, 0, ?4, ?5, ?6)",
            params![
                repo_id,
                rel_path,
                ext,
                text.len() as i64,
                &[0_u8; 32][..],
                line_count(text) as i64,
            ],
        )
        .expect("insert file");
        let file_id = conn.last_insert_rowid();

        for chunk in chunk_text(text, &Config::default()) {
            conn.execute(
                "INSERT INTO chunks(file_id, repo_id, ext, rel_path, chunk_seq, start_line, \
                 primary_end_line, end_line, start_byte, primary_byte_len, content) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    file_id,
                    repo_id,
                    ext,
                    rel_path,
                    chunk.chunk_seq as i64,
                    chunk.start_line as i64,
                    chunk.primary_end_line as i64,
                    chunk.end_line as i64,
                    chunk.start_byte as i64,
                    chunk.primary_byte_len as i64,
                    chunk.content,
                ],
            )
            .expect("insert chunk");
        }
        file_id
    }

    fn run(db: &Db, request: RegexSearchRequest) -> SearchResponse {
        search_regex(db.conn(), &request).expect("regex search succeeds")
    }

    #[test]
    fn max_newline_bound_is_conservative() {
        assert_eq!(max_newlines(&parse_hir("abc")), Some(0));
        assert_eq!(max_newlines(&parse_hir("a\\nb")), Some(1));
        assert_eq!(max_newlines(&parse_hir("\\n{9}")), Some(9));
        assert_eq!(max_newlines(&parse_hir("(?:x\\ny|z){2}")), Some(2));
        assert_eq!(max_newlines(&parse_hir("[\\s\\S]{0,80}")), Some(80));
        assert_eq!(max_newlines(&parse_hir("\\s+")), None);
        assert_eq!(max_newlines(&parse_hir("a*")), Some(0));
    }

    #[test]
    fn sound_prefix_and_suffix_literals_are_extracted() {
        let (plans, fits_overlap) = prefilter_plans(&parse_hir("foo|bar"));
        let plans = plans.expect("prefix alternatives");
        assert!(fits_overlap);
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].trigrams, vec!["foo"]);
        assert_eq!(plans[1].trigrams, vec!["bar"]);

        let (suffix, suffix_fits) = prefilter_plans(&parse_hir("fn\\s+\\w+_test\\("));
        let suffix = suffix.expect("suffix extraction must find _test(");
        assert!(suffix_fits);
        assert!(
            suffix
                .iter()
                .any(|plan| plan.trigrams.iter().any(|trigram| trigram == "_te")),
            "suffix literals must be in source order: {suffix:?}"
        );

        assert!(prefilter_plans(&parse_hir("\\d+")).0.is_none());
    }

    #[test]
    fn sound_prefilter_classification_drives_adaptive_debounce() {
        assert!(is_sound_prefiltered("needle"));
        assert!(is_sound_prefiltered("foo|bar"));
        assert!(is_sound_prefiltered(r"fn\s+\w+_test\("));
        assert!(!is_sound_prefiltered(r"\d+"));
        assert!(!is_sound_prefiltered("("));
        assert!(!is_sound_prefiltered("[0-9]{5000}"));
    }

    #[test]
    fn multichar_regex_finds_matches_with_exact_lines() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        let text = "fn alpha_test() {}\nfn beta_test() {}\nnot a test\n";
        insert_file(conn, repo, "src/lib.rs", "rs", text);

        let response = run(&db, RegexSearchRequest::new(r"fn\s+\w+_test\("));
        assert_eq!(response.hits.len(), 2);
        assert_eq!(response.hits[0].line, 1);
        assert_eq!(response.hits[0].column, 1);
        assert_eq!(response.hits[0].byte_offset, 0);
        assert_eq!(response.hits[1].line, 2);
        assert_eq!(
            response.hits[1].byte_offset,
            text.find("fn beta").expect("beta")
        );
    }

    #[test]
    fn literal_free_regex_reports_truncation_instead_of_silent_incompleteness() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "src/n.txt", "txt", "123");

        let truncated = run(
            &db,
            RegexSearchRequest::new(r"^\s*\d+$").with_max_fallback_scan_bytes(1),
        );
        assert!(truncated.truncated);
        assert!(truncated.hits.is_empty());
        assert!(truncated.warning.is_some());

        let broad = run(
            &db,
            RegexSearchRequest::new(r"^\s*\d+$")
                .with_max_fallback_scan_bytes(1)
                .with_allow_broad(true),
        );
        assert!(!broad.truncated);
        assert_eq!(broad.hits.len(), 1);
        assert_eq!(broad.hits[0].line, 1);
    }

    #[test]
    fn invalid_and_oversized_regexes_are_structured_errors() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        assert!(matches!(
            search_regex(db.conn(), &RegexSearchRequest::new("(")),
            Err(SearchError::InvalidRegex { .. })
        ));

        let oversized = regex::RegexBuilder::new("a{100000}")
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_SIZE_LIMIT)
            .build();
        if oversized.is_err() {
            assert!(matches!(
                search_regex(db.conn(), &RegexSearchRequest::new("a{100000}")),
                Err(SearchError::InvalidRegex { .. })
            ));
        }

        // Under the finite-span cap but still a pathological automaton size.
        assert!(matches!(
            search_regex(db.conn(), &RegexSearchRequest::new("a{20000}")),
            Err(SearchError::InvalidRegex { reason, .. }) if reason.contains("repetition")
        ));
    }

    #[test]
    fn regex_filters_and_case_folding_apply() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "src/a.rs", "rs", "NEEDLE one\n");
        insert_file(conn, repo, "tests/b.txt", "txt", "needle two\n");

        assert_eq!(run(&db, RegexSearchRequest::new("needle")).hits.len(), 1);
        let folded = run(
            &db,
            RegexSearchRequest::new("needle").with_ignore_case(true),
        );
        assert_eq!(folded.hits.len(), 2);

        assert_eq!(
            run(
                &db,
                RegexSearchRequest::new("needle")
                    .with_ignore_case(true)
                    .with_ext("rs")
            )
            .hits
            .len(),
            1
        );
        assert_eq!(
            run(
                &db,
                RegexSearchRequest::new("needle")
                    .with_ignore_case(true)
                    .with_path("tests/**")
            )
            .hits
            .len(),
            1
        );
        assert_eq!(
            run(
                &db,
                RegexSearchRequest::new("needle")
                    .with_ignore_case(true)
                    .with_limit(1)
            )
            .hits
            .len(),
            1
        );
    }

    #[test]
    fn start_and_end_anchors_use_whole_file_reassembly() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines: Vec<String> = (1..=220).map(|line| format!("line {line:03}")).collect();
        // Chunk 1 would consist entirely of digits; a per-chunk `^...$`
        // match would be a false positive that whole-file verification avoids.
        for line in &mut lines[100..208] {
            *line = "123".to_owned();
        }
        let text = format!("{}\n", lines.join("\n"));
        insert_file(conn, repo, "src/anchors.txt", "txt", &text);

        let response = run(&db, RegexSearchRequest::new(r"^\s*\d+$"));
        assert!(
            response.hits.is_empty(),
            "anchors must be evaluated against the whole file: {:?}",
            response.hits
        );
    }

    #[test]
    fn end_anchor_at_eof_is_reported_without_an_index_error() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "src/eof.txt", "txt", "abc");

        let response = run(&db, RegexSearchRequest::new("$"));
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].byte_offset, 3);
        assert_eq!(response.hits[0].line, 1);
        assert_eq!(response.hits[0].match_byte_len, 0);
    }

    #[test]
    fn regex_search_works_on_the_read_only_profile() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        {
            let conn = db.conn();
            let repo = insert_repo(conn, "repo");
            insert_file(conn, repo, "src/lib.rs", "rs", "abc123\n");
        }
        drop(db);

        let db = Db::open_ro(dir.path()).expect("open read-only");
        let response = search_regex(db.conn(), &RegexSearchRequest::new(r"\d+")).expect("search");
        assert_eq!(response.hits.len(), 1);
    }
}
