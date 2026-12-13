#![forbid(unsafe_code)]

//! Literal substring search (S-10, D-02, D-10, D-11).
//!
//! Three execution paths mirror the spec:
//!
//! 1. **Trigram-accelerated** (at least 3 Unicode scalars, at most 8 newlines,
//!    at most 4,096 bytes): build an `fts_trigram MATCH` expression of
//!    single-token trigrams joined by `AND`, join back to `chunks` for
//!    parameterized `repo_id`/`ext` filtering, then verify exact matches with
//!    `memchr::memmem` (or a case-folded regex variant under `--ignore-case`).
//! 2. **Bounded full scan** (1–2 scalar literals): stream the filtered chunk
//!    set, stopping at `max_fallback_scan_bytes` and reporting `truncated`.
//! 3. **Lossless reassembly** (more than 8 newlines or more than 4,096 bytes):
//!    reassemble `&content[..primary_byte_len]` in `chunk_seq` order and verify
//!    the literal against the whole file, so boundary-spanning matches are
//!    never silently missed.
//!
//! Every hit is mapped to a global byte offset (`chunk.start_byte +
//! local_byte_offset`) and is canonically owned only when
//! `local_byte_offset < primary_byte_len` (D-02). Duplicate overlap copies are
//! additionally deduplicated by `(file_id, global_byte_offset)`.

use globset::GlobMatcher;
use memchr::memmem;
use regex::Regex;
use rusqlite::{params, Connection};

use super::line_map::LineIndex;
use super::trigram::TrigramPlan;
use super::{
    compile_path, effective_scan_budget, load_repo_names, newline_count, stream_reassembled_files,
    validate_limit, HitAccumulator, IndexedChunk, SearchError, SearchResponse, DEFAULT_LIMIT,
    DEFAULT_MAX_FALLBACK_SCAN_BYTES, MAX_OVERLAP_BYTES, MAX_OVERLAP_LINES, REGEX_SIZE_LIMIT,
};

const TRIGRAM_UNFILTERED_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM fts_trigram \
     JOIN chunks c ON c.id = fts_trigram.rowid \
     WHERE fts_trigram MATCH ?1";

const TRIGRAM_FILTERED_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM fts_trigram \
     JOIN chunks c ON c.id = fts_trigram.rowid \
     WHERE fts_trigram MATCH ?1 \
       AND (?2 IS NULL OR c.repo_id = ?2) \
       AND (?3 IS NULL OR c.ext = ?3)";

const BOUNDED_CHUNKS_SQL: &str = "SELECT c.id, c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len, c.content \
     FROM chunks c \
     WHERE (?1 IS NULL OR c.repo_id = ?1) AND (?2 IS NULL OR c.ext = ?2) \
     ORDER BY c.id";

/// Parameters for one literal substring search (D-10/D-11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiteralSearchRequest {
    /// Literal substring to search for, case-sensitive unless `ignore_case`.
    pub query: String,
    /// Optional `chunks.repo_id` equality filter (always parameterized).
    pub repo_id: Option<i64>,
    /// Optional `chunks.ext` equality filter (always parameterized).
    pub ext: Option<String>,
    /// Optional glob applied to `chunks.rel_path`.
    pub path: Option<String>,
    /// Maximum number of individual match spans to return.
    pub limit: usize,
    /// Fold ASCII/Unicode case while verifying matches (D-23).
    pub ignore_case: bool,
    /// Raise the bounded scan budget for this query (D-11).
    pub allow_broad: bool,
    /// Byte budget for the short-literal/long-literal fallback paths.
    pub max_fallback_scan_bytes: u64,
}

impl Default for LiteralSearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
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

impl LiteralSearchRequest {
    /// Build a request for `query` with spec defaults.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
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

/// Execute one literal substring search.
///
/// The search runs inside one read transaction when the connection is in
/// autocommit mode, so chunk rows, column lookups, and reassembly all observe
/// a single WAL snapshot even while a writer is active (D-18).
pub fn search_literal(
    conn: &Connection,
    request: &LiteralSearchRequest,
) -> Result<SearchResponse, SearchError> {
    validate_limit(request.limit)?;
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_literal_in_snapshot(&transaction, request)
    } else {
        search_literal_in_snapshot(conn, request)
    }
}

/// Execute a literal request without the public `MAX_LIMIT` validation.
///
/// Crate-internal, used exclusively by `search::execute_raw_unclamped`.
pub(crate) fn search_raw(
    conn: &Connection,
    request: &LiteralSearchRequest,
) -> Result<SearchResponse, SearchError> {
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_literal_in_snapshot(&transaction, request)
    } else {
        search_literal_in_snapshot(conn, request)
    }
}

fn search_literal_in_snapshot(
    conn: &Connection,
    request: &LiteralSearchRequest,
) -> Result<SearchResponse, SearchError> {
    let path = compile_path(request.path.as_deref())?;

    if request.query.is_empty() {
        return Ok(SearchResponse::default());
    }

    let verifier = LiteralVerifier::new(&request.query, request.ignore_case)?;
    let budget = effective_scan_budget(request.max_fallback_scan_bytes, request.allow_broad);

    if is_long_literal(&request.query) {
        return search_reassembled(conn, request, path.as_ref(), &verifier, budget);
    }

    if request.query.chars().count() < 3 {
        return search_bounded_chunks(conn, request, path.as_ref(), &verifier, budget);
    }

    let Some(plan) = TrigramPlan::new(&request.query) else {
        return search_bounded_chunks(conn, request, path.as_ref(), &verifier, budget);
    };
    search_trigram_chunks(conn, request, path.as_ref(), &verifier, &plan)
}

/// Alias matching the story's `literal` module terminology.
pub fn search(
    conn: &Connection,
    request: &LiteralSearchRequest,
) -> Result<SearchResponse, SearchError> {
    search_literal(conn, request)
}

/// A literal longer than the overlap window needs whole-file reassembly.
fn is_long_literal(query: &str) -> bool {
    query.len() > MAX_OVERLAP_BYTES || newline_count(query.as_bytes()) > MAX_OVERLAP_LINES
}

/// Exact or case-folded literal verifier with pre-built SIMD searcher.
enum LiteralVerifier {
    /// Case-sensitive byte substring search using a pre-built `memmem::Finder`.
    Exact {
        finder: memmem::Finder<'static>,
        needle_len: usize,
    },
    /// Case-insensitive verification; the escaped literal is compiled once.
    Folded(Regex),
}

impl LiteralVerifier {
    fn new(query: &str, ignore_case: bool) -> Result<Self, SearchError> {
        if ignore_case {
            let regex = regex::RegexBuilder::new(&regex::escape(query))
                .case_insensitive(true)
                .size_limit(REGEX_SIZE_LIMIT)
                .dfa_size_limit(REGEX_SIZE_LIMIT)
                .build()
                .map_err(|error| SearchError::InvalidRegex {
                    pattern: query.to_owned(),
                    reason: error.to_string(),
                })?;
            Ok(Self::Folded(regex))
        } else {
            Ok(Self::Exact {
                finder: memmem::Finder::new(query.as_bytes()).into_owned(),
                needle_len: query.len(),
            })
        }
    }

    /// Stream non-overlapping `(start, end)` match spans without intermediate allocation.
    fn for_each_span<F>(&self, haystack: &str, mut f: F) -> Result<(), SearchError>
    where
        F: FnMut(usize, usize) -> Result<bool, SearchError>,
    {
        match self {
            Self::Exact { finder, needle_len } => {
                for start in finder.find_iter(haystack.as_bytes()) {
                    if !f(start, start.saturating_add(*needle_len))? {
                        break;
                    }
                }
            }
            Self::Folded(regex) => {
                for matched in regex.find_iter(haystack) {
                    if !f(matched.start(), matched.end())? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

fn search_trigram_chunks(
    conn: &Connection,
    request: &LiteralSearchRequest,
    path: Option<&GlobMatcher>,
    verifier: &LiteralVerifier,
    plan: &TrigramPlan,
) -> Result<SearchResponse, SearchError> {
    let repo_names = load_repo_names(conn)?;
    let unfiltered = request.repo_id.is_none() && request.ext.is_none();
    let mut statement = if unfiltered {
        conn.prepare_cached(TRIGRAM_UNFILTERED_SQL)?
    } else {
        conn.prepare_cached(TRIGRAM_FILTERED_SQL)?
    };
    let mut rows = if unfiltered {
        statement.query(params![plan.expression])?
    } else {
        statement.query(params![
            plan.expression,
            request.repo_id,
            request.ext.as_deref()
        ])?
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
        verifier.for_each_span(content, |start, end| {
            let chunk = match decoded {
                Some(chunk) => chunk,
                None => {
                    let c = IndexedChunk::from_row_with_repos(row, &repo_names, content)?;
                    decoded = Some(c);
                    c
                }
            };
            accumulator.push_chunk_span(&chunk, start, end)?;
            Ok(!accumulator.is_full())
        })?;
    }

    Ok(accumulator.finish(false, None))
}

fn search_bounded_chunks(
    conn: &Connection,
    request: &LiteralSearchRequest,
    path: Option<&GlobMatcher>,
    verifier: &LiteralVerifier,
    budget: u64,
) -> Result<SearchResponse, SearchError> {
    let repo_names = load_repo_names(conn)?;
    let mut statement = conn.prepare_cached(BOUNDED_CHUNKS_SQL)?;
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
        verifier.for_each_span(content, |start, end| {
            let chunk = match decoded {
                Some(chunk) => chunk,
                None => {
                    let c = IndexedChunk::from_row_with_repos(row, &repo_names, content)?;
                    decoded = Some(c);
                    c
                }
            };
            accumulator.push_chunk_span(&chunk, start, end)?;
            Ok(!accumulator.is_full())
        })?;
    }

    Ok(accumulator.finish(truncated, warning))
}

fn search_reassembled(
    conn: &Connection,
    request: &LiteralSearchRequest,
    path: Option<&GlobMatcher>,
    verifier: &LiteralVerifier,
    budget: u64,
) -> Result<SearchResponse, SearchError> {
    let mut accumulator = HitAccumulator::new(conn, request.limit);
    let truncated = stream_reassembled_files(
        conn,
        request.repo_id,
        request.ext.as_deref(),
        path,
        budget,
        |file, text, chunks| {
            let mut lines: Option<LineIndex> = None;
            verifier.for_each_span(text, |start, end| {
                let idx = lines.get_or_insert_with(|| LineIndex::new(text));
                accumulator.push_file_span(file, text, chunks, idx, start, end)?;
                Ok(!accumulator.is_full())
            })?;
            Ok(!accumulator.is_full())
        },
    )?;

    let warning = truncated.then(|| budget_warning(budget));
    Ok(accumulator.finish(truncated, warning))
}

fn budget_warning(budget: u64) -> String {
    format!("literal search scan budget of {budget} bytes exhausted; results may be incomplete")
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

    fn run(db: &Db, request: LiteralSearchRequest) -> SearchResponse {
        search_literal(db.conn(), &request).expect("literal search succeeds")
    }

    fn numbered_file(count: usize) -> Vec<String> {
        (1..=count)
            .map(|line| format!("filler {line:03}"))
            .collect()
    }

    fn text_of(lines: &[String]) -> String {
        let mut text = lines.join("\n");
        text.push('\n');
        text
    }

    fn expected_position(text: &str, offset: usize) -> (usize, usize) {
        let line = text.as_bytes()[..offset]
            .iter()
            .filter(|byte| **byte == b'\n')
            .count()
            + 1;
        let line_start = text.as_bytes()[..offset]
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map_or(0, |position| position + 1);
        (line, offset - line_start + 1)
    }

    #[test]
    fn literal_matches_are_case_sensitive_by_default_and_fold_on_request() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        let text = "foo_bar = Result< ::new(\nFOO_BAR Result< ::new(\n";
        insert_file(conn, repo, "src/lib.rs", "rs", text);

        for needle in ["foo_bar", "Result<", "::new("] {
            let response = run(&db, LiteralSearchRequest::new(needle));
            let offsets: Vec<usize> = text
                .match_indices(needle)
                .map(|(offset, _)| offset)
                .collect();
            assert_eq!(response.hits.len(), offsets.len(), "needle {needle:?}");
            for (hit, offset) in response.hits.iter().zip(offsets) {
                let (line, column) = expected_position(text, offset);
                assert_eq!(hit.byte_offset, offset);
                assert_eq!(hit.line, line);
                assert_eq!(hit.column, column);
                assert_eq!(hit.match_byte_len, needle.len());
                assert_eq!(hit.score, 0.0);
            }
        }

        assert!(
            run(&db, LiteralSearchRequest::new("foo_BAR"))
                .hits
                .is_empty(),
            "case-sensitive by default"
        );

        let folded = run(
            &db,
            LiteralSearchRequest::new("foo_BAR").with_ignore_case(true),
        )
        .hits;
        assert_eq!(folded.len(), 2);
        assert_eq!(folded[0].line, 1);
        assert_eq!(folded[1].line, 2);
    }

    #[test]
    fn literal_crossing_a_line_chunk_boundary_is_found_once() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        lines[99] = "alpha_start".to_owned();
        lines[100] = "beta_end".to_owned();
        let text = text_of(&lines);
        insert_file(conn, repo, "src/boundary.rs", "rs", &text);

        let needle = "alpha_start\nbeta_end";
        let response = run(&db, LiteralSearchRequest::new(needle));
        assert_eq!(response.hits.len(), 1, "zero duplicates across overlap");
        let hit = &response.hits[0];
        assert_eq!(hit.byte_offset, text.find(needle).expect("needle"));
        assert_eq!(hit.line, 100);
        assert_eq!(hit.end_line, 101);
        assert_eq!(hit.column, 1);
        assert_eq!(hit.chunk_seq, 0);
        assert!(hit.local_byte_offset < 32 * 1024);
    }

    #[test]
    fn literal_crossing_a_single_line_byte_split_is_found_once() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut text = "x".repeat(32760);
        text.push_str("split_needle");
        text.push_str(&"y".repeat(20_000));
        insert_file(conn, repo, "src/minified.js", "js", &text);

        let response = run(&db, LiteralSearchRequest::new("split_needle"));
        assert_eq!(response.hits.len(), 1);
        let hit = &response.hits[0];
        assert_eq!(hit.byte_offset, 32760);
        assert_eq!(hit.line, 1);
        assert_eq!(hit.column, 32761);
        assert_eq!(hit.chunk_seq, 0);
    }

    #[test]
    fn long_literal_uses_lossless_reassembly_with_exact_offset() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let needle: String = "L".repeat(5000);
        let mut text = "x".repeat(32_000);
        text.push_str(&needle);
        text.push_str(&"z".repeat(10_000));
        insert_file(conn, repo, "src/long.js", "js", &text);

        let response = run(&db, LiteralSearchRequest::new(needle.clone()));
        assert!(!response.truncated);
        assert_eq!(response.hits.len(), 1);
        let hit = &response.hits[0];
        assert_eq!(hit.byte_offset, 32_000);
        assert_eq!(hit.line, 1);
        assert_eq!(hit.column, 32_001);
        assert_eq!(hit.match_byte_len, 5000);
    }

    #[test]
    fn multiline_literal_beyond_overlap_uses_reassembly() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        let needle = (95..=110)
            .map(|line| format!("reassembly_line_{line}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(newline_count(needle.as_bytes()) > MAX_OVERLAP_LINES);
        for (offset, line) in (95..=110).enumerate() {
            lines[offset + 94] = format!("reassembly_line_{line}");
        }
        let text = text_of(&lines);
        insert_file(conn, repo, "src/multiline.rs", "rs", &text);

        let response = run(&db, LiteralSearchRequest::new(&needle));
        assert!(!response.truncated);
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].line, 95);
        assert_eq!(response.hits[0].end_line, 110);
        assert_eq!(
            response.hits[0].byte_offset,
            text.find(&needle).expect("needle")
        );
    }

    #[test]
    fn short_literal_bounded_scan_reports_truncation_and_allow_broad() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        let text = format!("ab{}", "x".repeat(200));
        insert_file(conn, repo, "src/short.txt", "txt", &text);

        let truncated = run(
            &db,
            LiteralSearchRequest::new("ab").with_max_fallback_scan_bytes(32),
        );
        assert!(truncated.truncated);
        assert!(truncated.hits.is_empty());
        assert!(truncated
            .warning
            .as_deref()
            .is_some_and(|warning| warning.contains("budget")));

        let broad = run(
            &db,
            LiteralSearchRequest::new("ab")
                .with_max_fallback_scan_bytes(32)
                .with_allow_broad(true),
        );
        assert!(!broad.truncated);
        assert_eq!(broad.hits.len(), 1);
        assert_eq!(broad.hits[0].byte_offset, 0);
    }

    #[test]
    fn literal_filters_and_limit_narrow_results() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo_a = insert_repo(conn, "a");
        let repo_b = insert_repo(conn, "b");
        insert_file(conn, repo_a, "src/a.rs", "rs", "needle one\nneedle two\n");
        insert_file(conn, repo_a, "tests/a.txt", "txt", "needle three\n");
        insert_file(conn, repo_b, "src/b.rs", "rs", "needle four\n");

        assert_eq!(
            run(
                &db,
                LiteralSearchRequest::new("needle").with_repo_id(repo_a)
            )
            .hits
            .len(),
            3
        );
        assert_eq!(
            run(&db, LiteralSearchRequest::new("needle").with_ext("rs"))
                .hits
                .len(),
            3
        );
        assert_eq!(
            run(&db, LiteralSearchRequest::new("needle").with_path("src/**"))
                .hits
                .len(),
            3
        );
        assert_eq!(
            run(&db, LiteralSearchRequest::new("needle").with_limit(1))
                .hits
                .len(),
            1
        );
    }

    #[test]
    fn unicode_literal_case_folding_uses_trigram_and_regex_verification() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        let text = "CAFÉ ÉÉÉ\n";
        insert_file(conn, repo, "src/unicode.txt", "txt", text);

        assert!(run(&db, LiteralSearchRequest::new("café ééé"))
            .hits
            .is_empty());

        let folded = run(
            &db,
            LiteralSearchRequest::new("café ééé").with_ignore_case(true),
        );
        assert_eq!(folded.hits.len(), 1);
        assert_eq!(folded.hits[0].byte_offset, 0);
        assert_eq!(folded.hits[0].line, 1);
        assert_eq!(folded.hits[0].column, 1);
        assert_eq!(folded.hits[0].match_byte_len, text.trim_end().len());
    }

    #[test]
    fn special_and_injection_shaped_literals_are_plain_text() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        let text = "quote \" star * caret ^ AND OR\n'; DROP TABLE files; --\nfoo\tbar\n";
        insert_file(conn, repo, "src/special.txt", "txt", text);

        for needle in [
            "quote \"",
            "star *",
            "caret ^",
            "AND",
            "OR",
            "'; DROP TABLE files; --",
            "foo\tbar",
        ] {
            let response = run(&db, LiteralSearchRequest::new(needle));
            assert_eq!(response.hits.len(), 1, "needle {needle:?}");
            assert_eq!(
                response.hits[0].byte_offset,
                text.find(needle).expect("needle")
            );
        }

        let table_count: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'files'",
                [],
                |row| row.get(0),
            )
            .expect("files table still exists");
        assert_eq!(table_count, 1);
    }

    #[test]
    fn empty_literal_is_an_empty_result() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let response = run(&db, LiteralSearchRequest::new(""));
        assert!(response.hits.is_empty());
        assert!(!response.truncated);
    }

    #[test]
    fn literal_search_works_on_the_read_only_profile() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        {
            let conn = db.conn();
            let repo = insert_repo(conn, "repo");
            insert_file(conn, repo, "src/lib.rs", "rs", "readonly needle\n");
        }
        drop(db);

        let db = Db::open_ro(dir.path()).expect("open read-only");
        let response =
            search_literal(db.conn(), &LiteralSearchRequest::new("needle")).expect("search");
        assert_eq!(response.hits.len(), 1);
    }

    #[test]
    fn invalid_limit_is_a_structured_error() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        assert!(matches!(
            search_literal(db.conn(), &LiteralSearchRequest::new("x").with_limit(0)),
            Err(SearchError::InvalidLimit { .. })
        ));
    }
}
