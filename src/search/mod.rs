#![forbid(unsafe_code)]

//! Search core: FTS5 keyword/phrase (S-09), literal (S-10), and regex (S-10).
//!
//! The FTS entry point is [`fts::search`]. It issues a content-only
//! `fts_unicode MATCH` query joined back to the real `chunks` table, so
//! `repo_id`/`ext` filters are ordinary parameterized B-tree predicates and
//! never part of the FTS expression. `--path` globs are applied in Rust after
//! the ranked row stream is produced.
//!
//! FTS5's SQL surface does not expose byte offsets. Match spans therefore come
//! from `highlight(fts_unicode, 0, char(2), char(3))` and are recovered by the
//! defensive marker scanner in [`line_map`]. Every span is mapped to a global
//! file byte offset with `chunk.start_byte + local_byte_offset` and is owned by
//! a chunk only when `local_byte_offset < chunk.primary_byte_len` (D-02).
//!
//! Quoted phrase queries longer than the chunk-overlap window (more than 4096
//! bytes, more than 8 newlines, or more than 32 `unicode61` tokens) bypass the
//! per-chunk index. Candidate files are pre-filtered by intersecting the
//! postings of each individual phrase token, then each candidate's canonical
//! primary bytes are reassembled losslessly and verified up to
//! `max_fallback_scan_bytes`; hitting the budget sets `truncated` explicitly.
//!
//! Literal search ([`literal`]) and regex search ([`regex_search`]) share the
//! same chunk-overlap ownership model and fall back to lossless primary-byte
//! reassembly whenever a potential match can exceed the 8-line / 4,096-byte
//! overlap window.

pub mod fts;
pub mod line_map;
pub mod literal;
#[cfg(test)]
mod literal_regex;
pub mod regex_search;
pub mod trigram;
pub mod types;

use std::collections::{HashMap, HashSet};

use globset::{Error as GlobError, Glob, GlobMatcher};
use rusqlite::{params, Connection, OptionalExtension};
use thiserror::Error;

pub use fts::{search, search_fts};
pub use line_map::{resolve_match_lines, resolve_match_spans, LineIndex, MatchSpan};
pub use literal::{search_literal, LiteralSearchRequest};
pub use regex_search::{search_regex, RegexSearchRequest};
pub use trigram::{build_match_expression, extract_trigrams, TrigramPlan};
pub use types::{SearchHitJson, SearchMode, SearchOutput, SearchRequest};

/// Default result limit used by the CLI (S-11).
pub const DEFAULT_LIMIT: usize = 20;

/// Hard maximum accepted by `--limit` (D-22).
pub const MAX_LIMIT: usize = 500;

/// Default bounded fallback scan budget (D-02/D-09).
pub const DEFAULT_MAX_FALLBACK_SCAN_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum newlines allowed inside a quoted phrase before reassembly (D-02).
pub const MAX_FTS_PHRASE_NEWLINES: usize = 8;

/// Maximum byte length allowed inside a quoted phrase before reassembly (D-02).
pub const MAX_FTS_PHRASE_BYTES: usize = 4096;

/// Maximum `unicode61` token count allowed in a quoted phrase (D-02).
pub const MAX_FTS_PHRASE_TOKENS: usize = 32;

/// Chunk overlap window in lines (D-02).
pub const MAX_OVERLAP_LINES: usize = 8;

/// Chunk overlap window in bytes (D-02).
pub const MAX_OVERLAP_BYTES: usize = 4096;

/// Multiplier applied to the bounded scan budget by `--allow-broad` (D-11).
pub const BROAD_SCAN_FACTOR: u64 = 8;

/// `RegexBuilder::size_limit` / `dfa_size_limit` (D-12/D-22).
pub const REGEX_SIZE_LIMIT: usize = 10 * 1024 * 1024;

/// Maximum number of trigrams used in one FTS5 trigram prefilter (D-10).
pub const MAX_TRIGRAMS: usize = 16;

/// Parameters for one FTS5 keyword/phrase search (D-09).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsSearchRequest {
    /// FTS5 query expression: words, quoted phrases, prefixes, and booleans.
    pub query: String,
    /// Optional `chunks.repo_id` equality filter (always parameterized).
    pub repo_id: Option<i64>,
    /// Optional `chunks.ext` equality filter (always parameterized).
    pub ext: Option<String>,
    /// Optional glob applied to `chunks.rel_path` after the ranked query.
    pub path: Option<String>,
    /// Maximum number of individual match spans to return.
    pub limit: usize,
    /// Byte budget for the long-phrase primary-byte reassembly fallback.
    pub max_fallback_scan_bytes: u64,
}

impl Default for FtsSearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            repo_id: None,
            ext: None,
            path: None,
            limit: DEFAULT_LIMIT,
            max_fallback_scan_bytes: DEFAULT_MAX_FALLBACK_SCAN_BYTES,
        }
    }
}

impl FtsSearchRequest {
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

    /// Set the `rel_path` glob post-filter.
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Set the result limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Set the long-phrase reassembly byte budget.
    pub fn with_max_fallback_scan_bytes(mut self, bytes: u64) -> Self {
        self.max_fallback_scan_bytes = bytes;
        self
    }
}

/// One exact match occurrence at a global file byte offset.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Owning repository id.
    pub repo_id: i64,
    /// Owning repository display name (empty if the repo row is absent).
    pub repo_name: String,
    /// `files.id`.
    pub file_id: i64,
    /// `chunks.id` that owns this span.
    pub chunk_id: i64,
    /// `chunks.chunk_seq` of the owning chunk.
    pub chunk_seq: usize,
    /// Repository-relative path.
    pub rel_path: String,
    /// Lowercase extension without the dot.
    pub ext: String,
    /// Exact 1-based line of the match start.
    pub line: usize,
    /// Exact 1-based line containing the final match byte.
    pub end_line: usize,
    /// Exact 1-based byte column of the match start within its line.
    pub column: usize,
    /// Global 0-based byte offset in the file.
    pub byte_offset: usize,
    /// Chunk-local 0-based byte offset.
    pub local_byte_offset: usize,
    /// Match span length in bytes.
    pub match_byte_len: usize,
    /// FTS5 `bm25()` score (lower is better).
    pub score: f64,
}

/// Result of one FTS search.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SearchResponse {
    /// Match occurrences in ranked chunk order.
    pub hits: Vec<SearchHit>,
    /// True when the bounded fallback scan budget stopped the scan early.
    pub truncated: bool,
    /// Human-readable truncation warning, when `truncated` is true.
    pub warning: Option<String>,
}

/// Additive GUI wrapper around [`SearchResponse`] carrying truthful hit-cap
/// information (D-03.5, D-09).
///
/// This is a GUI-internal Rust value: it deliberately has **no**
/// `Serialize`/`Deserialize` derive and never crosses a text/JSON boundary.
/// `SearchResponse` itself is left byte-for-byte unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct GuiSearchResponse {
    /// The search response, with hits trimmed to the effective public limit.
    pub response: SearchResponse,
    /// True only when a confirmed `(effective_limit + 1)`-th match exists.
    pub limit_reached: bool,
}

/// Execute one search request for the GUI, reporting a sound `limit_reached`.
///
/// `effective_limit = min(req.limit, MAX_LIMIT)` preserves the public visible
/// cap. The internal single-pass probe asks for `effective_limit + 1` hits so
/// the cap signal is confirmed rather than inferred, including exactly at
/// `MAX_LIMIT == 500`. `SearchResponse::truncated` and
/// `SearchResponse::warning` are preserved verbatim from the same pass.
pub fn execute_for_gui(
    conn: &Connection,
    req: &SearchRequest,
) -> Result<GuiSearchResponse, SearchError> {
    if req.limit == 0 {
        return Err(SearchError::InvalidLimit {
            limit: req.limit,
            max: MAX_LIMIT,
        });
    }

    let effective_limit = req.limit.min(MAX_LIMIT);
    let mut response = execute_raw_unclamped(conn, req, effective_limit + 1)?;
    let limit_reached = response.hits.len() > effective_limit;
    if limit_reached {
        response.hits.truncate(effective_limit);
    }
    Ok(GuiSearchResponse {
        response,
        limit_reached,
    })
}

/// Execute the identical search pipeline with an arbitrary raw row limit.
///
/// Crate-internal and called **only** by [`execute_for_gui`]. Unlike
/// [`SearchRequest::execute`], this bypasses the public `MAX_LIMIT`
/// validation so the GUI can observe the `(effective_limit + 1)`-th row even
/// when `effective_limit == MAX_LIMIT`; the public clamp and CLI/MCP behavior
/// are untouched.
pub(crate) fn execute_raw_unclamped(
    conn: &Connection,
    req: &SearchRequest,
    raw_limit: usize,
) -> Result<SearchResponse, SearchError> {
    match req.mode {
        SearchMode::Fts => fts::search_raw(
            conn,
            &FtsSearchRequest {
                query: req.query.clone(),
                repo_id: req.repo_id,
                ext: req.ext.clone(),
                path: req.path.clone(),
                limit: raw_limit,
                max_fallback_scan_bytes: req.max_fallback_scan_bytes,
            },
        ),
        SearchMode::Literal => literal::search_raw(
            conn,
            &LiteralSearchRequest {
                query: req.query.clone(),
                repo_id: req.repo_id,
                ext: req.ext.clone(),
                path: req.path.clone(),
                limit: raw_limit,
                ignore_case: req.ignore_case,
                allow_broad: req.allow_broad,
                max_fallback_scan_bytes: req.max_fallback_scan_bytes,
            },
        ),
        SearchMode::Regex => regex_search::search_raw(
            conn,
            &RegexSearchRequest {
                pattern: req.query.clone(),
                repo_id: req.repo_id,
                ext: req.ext.clone(),
                path: req.path.clone(),
                limit: raw_limit,
                ignore_case: req.ignore_case,
                allow_broad: req.allow_broad,
                max_fallback_scan_bytes: req.max_fallback_scan_bytes,
            },
        ),
    }
}

/// Failure modes for search request preparation and execution.
#[derive(Debug, Error)]
pub enum SearchError {
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("invalid FTS5 query {query:?}: {reason}")]
    InvalidQuery { query: String, reason: String },

    #[error("invalid regular expression {pattern:?}: {reason}")]
    InvalidRegex { pattern: String, reason: String },

    #[error("invalid path glob {pattern:?}: {source}")]
    InvalidPathGlob {
        pattern: String,
        #[source]
        source: GlobError,
    },

    #[error("invalid search limit {limit}; expected 1..={max}")]
    InvalidLimit { limit: usize, max: usize },

    #[error("inconsistent index row: {0}")]
    InvalidIndex(String),
}

/// Validate a requested result limit against D-22.
pub(crate) fn validate_limit(limit: usize) -> Result<(), SearchError> {
    if limit == 0 || limit > MAX_LIMIT {
        return Err(SearchError::InvalidLimit {
            limit,
            max: MAX_LIMIT,
        });
    }
    Ok(())
}

/// Compile the optional `--path` glob shared by every search mode.
pub(crate) fn compile_path(pattern: Option<&str>) -> Result<Option<GlobMatcher>, SearchError> {
    pattern
        .map(|pattern| {
            Glob::new(pattern)
                .map(|glob| glob.compile_matcher())
                .map_err(|source| SearchError::InvalidPathGlob {
                    pattern: pattern.to_owned(),
                    source,
                })
        })
        .transpose()
}

/// Apply the `--allow-broad` multiplier to a configured scan budget (D-11).
pub(crate) fn effective_scan_budget(configured: u64, allow_broad: bool) -> u64 {
    if allow_broad {
        configured.saturating_mul(BROAD_SCAN_FACTOR)
    } else {
        configured
    }
}

/// Convert a non-negative SQLite integer into a `usize`.
pub(crate) fn usize_from_i64(value: i64, field: &'static str) -> Result<usize, SearchError> {
    usize::try_from(value).map_err(|_| {
        SearchError::InvalidIndex(format!("{field} must be non-negative, found {value}"))
    })
}

/// Number of `\n` bytes in `bytes`.
pub(crate) fn newline_count(bytes: &[u8]) -> usize {
    memchr::memchr_iter(b'\n', bytes).count()
}

/// Load the small `repos(id -> name)` map once per query via a cached statement.
pub(crate) fn load_repo_names(conn: &Connection) -> Result<HashMap<i64, String>, SearchError> {
    let mut stmt = conn.prepare_cached("SELECT id, name FROM repos")?;
    let mut rows = stmt.query([])?;
    let mut names = HashMap::new();
    while let Some(row) = rows.next()? {
        names.insert(row.get::<_, i64>(0)?, row.get::<_, String>(1)?);
    }
    Ok(names)
}

/// One borrowed indexed chunk row as read by literal/regex queries.
///
/// Borrows strings directly from the SQLite row and preloaded repo-name map so
/// non-matching or sparsely-matching scans avoid heap allocations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedChunk<'a> {
    pub chunk_id: i64,
    pub file_id: i64,
    pub repo_id: i64,
    pub repo_name: &'a str,
    pub ext: &'a str,
    pub rel_path: &'a str,
    pub chunk_seq: usize,
    pub start_line: usize,
    pub start_byte: usize,
    pub primary_byte_len: usize,
    pub content: &'a str,
}

impl<'a> IndexedChunk<'a> {
    /// Decode a chunk row selected without a per-row `repos` join, borrowing
    /// string slices directly from `row` and `repo_names`.
    pub(crate) fn from_row_with_repos(
        row: &'a rusqlite::Row<'_>,
        repo_names: &'a HashMap<i64, String>,
        content: &'a str,
    ) -> Result<Self, SearchError> {
        let chunk_id: i64 = row.get(0)?;
        let repo_id: i64 = row.get(2)?;
        let primary_byte_len = usize_from_i64(row.get(8)?, "chunks.primary_byte_len")?;
        if primary_byte_len == 0
            || primary_byte_len > content.len()
            || !content.is_char_boundary(primary_byte_len)
        {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {chunk_id} has invalid primary_byte_len {primary_byte_len}"
            )));
        }
        Ok(Self {
            chunk_id,
            file_id: row.get(1)?,
            repo_id,
            repo_name: repo_names.get(&repo_id).map(String::as_str).unwrap_or(""),
            ext: row.get_ref(3)?.as_str().map_err(rusqlite::Error::from)?,
            rel_path: row.get_ref(4)?.as_str().map_err(rusqlite::Error::from)?,
            chunk_seq: usize_from_i64(row.get(5)?, "chunks.chunk_seq")?,
            start_line: usize_from_i64(row.get(6)?, "chunks.start_line")?,
            start_byte: usize_from_i64(row.get(7)?, "chunks.start_byte")?,
            primary_byte_len,
            content,
        })
    }
}

/// Borrowed file metadata view shared across streaming & prefiltered reassembly.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FileView<'a> {
    pub file_id: i64,
    pub repo_id: i64,
    pub ext: &'a str,
    pub rel_path: &'a str,
    pub repo_name: &'a str,
}

/// One file candidate for the lossless primary-byte reassembly fallback.
#[derive(Debug, Clone)]
pub(crate) struct CandidateFile {
    pub file_id: i64,
    pub repo_id: i64,
    pub ext: String,
    pub rel_path: String,
    pub repo_name: String,
}

impl CandidateFile {
    pub(crate) fn as_view(&self) -> FileView<'_> {
        FileView {
            file_id: self.file_id,
            repo_id: self.repo_id,
            ext: &self.ext,
            rel_path: &self.rel_path,
            repo_name: &self.repo_name,
        }
    }
}

/// One chunk's canonical ownership metadata inside a reassembled file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChunkMeta {
    pub id: i64,
    pub chunk_seq: usize,
    pub start_byte: usize,
    pub primary_byte_len: usize,
}

/// A file rebuilt from `&chunk.content[..primary_byte_len]` (D-02).
#[derive(Debug)]
pub(crate) struct LoadedFile {
    pub text: String,
    pub chunks: Vec<ChunkMeta>,
}

/// Total canonical primary bytes of a file.
pub(crate) fn file_primary_byte_len(conn: &Connection, file_id: i64) -> Result<u64, SearchError> {
    let mut stmt = conn.prepare_cached(
        "SELECT COALESCE(SUM(primary_byte_len), 0) FROM chunks WHERE file_id = ?1",
    )?;
    let total: i64 = stmt.query_row([file_id], |row| row.get(0))?;
    u64::try_from(total)
        .map_err(|_| SearchError::InvalidIndex(format!("file {file_id} has negative byte count")))
}

const STREAM_ALL_CHUNKS_BY_FILE_SQL: &str = "SELECT c.file_id, c.repo_id, c.ext, c.rel_path, \
     c.id, c.chunk_seq, c.start_byte, c.primary_byte_len, c.content \
     FROM chunks c \
     WHERE (?1 IS NULL OR c.repo_id = ?1) AND (?2 IS NULL OR c.ext = ?2) \
     ORDER BY c.file_id, c.chunk_seq";

/// Stream losslessly reassembled files in a single SQL query (eliminating N+1
/// per-file queries and per-file heap allocations during bounded whole-file scans).
///
/// Reuses one text buffer, one chunk-meta buffer, and reusable `ext`/`rel_path`
/// buffers across all files. Calls `visit(&file, text, chunks)` for each matching
/// file until `visit` returns `Ok(false)` (limit reached) or the byte budget is
/// exhausted (returning `Ok(true)` to signal truncation).
pub(crate) fn stream_reassembled_files<F>(
    conn: &Connection,
    repo_id: Option<i64>,
    ext: Option<&str>,
    path: Option<&GlobMatcher>,
    budget: u64,
    mut visit: F,
) -> Result<bool, SearchError>
where
    F: FnMut(FileView<'_>, &str, &[ChunkMeta]) -> Result<bool, SearchError>,
{
    let repo_names = load_repo_names(conn)?;
    let mut stmt = conn.prepare_cached(STREAM_ALL_CHUNKS_BY_FILE_SQL)?;
    let mut rows = stmt.query(params![repo_id, ext])?;

    let mut scanned_bytes = 0_u64;
    let mut current_ids: Option<(i64, i64)> = None;
    let mut current_ext = String::with_capacity(16);
    let mut current_rel_path = String::with_capacity(128);
    let mut current_text = String::with_capacity(65_536);
    let mut current_chunks: Vec<ChunkMeta> = Vec::with_capacity(16);
    let mut skip_file_id: Option<i64> = None;
    let mut over_budget = false;

    let flush = |ids: (i64, i64),
                 ext_buf: &str,
                 rel_path_buf: &str,
                 text: &mut String,
                 chunks: &mut Vec<ChunkMeta>,
                 scanned: &mut u64,
                 visit: &mut F|
     -> Result<(bool /*continue*/, bool /*truncated*/), SearchError> {
        let file_bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
        if scanned.saturating_add(file_bytes) > budget {
            text.clear();
            chunks.clear();
            return Ok((false, true));
        }
        *scanned = scanned.saturating_add(file_bytes);
        let view = FileView {
            file_id: ids.0,
            repo_id: ids.1,
            ext: ext_buf,
            rel_path: rel_path_buf,
            repo_name: repo_names.get(&ids.1).map(String::as_str).unwrap_or(""),
        };
        let keep_going = visit(view, text.as_str(), chunks.as_slice())?;
        text.clear();
        chunks.clear();
        Ok((keep_going, false))
    };

    while let Some(row) = rows.next()? {
        let file_id: i64 = row.get(0)?;
        if skip_file_id == Some(file_id) {
            continue;
        }

        if current_ids.is_some_and(|(id, _)| id != file_id) {
            let prev = current_ids.take().unwrap();
            let (keep_going, truncated) = flush(
                prev,
                &current_ext,
                &current_rel_path,
                &mut current_text,
                &mut current_chunks,
                &mut scanned_bytes,
                &mut visit,
            )?;
            if truncated {
                over_budget = true;
                break;
            }
            if !keep_going {
                return Ok(false);
            }
        }

        if current_ids.is_none() {
            let rel_path_ref = row.get_ref(3)?.as_str().map_err(rusqlite::Error::from)?;
            if let Some(matcher) = path {
                if !matcher.is_match(rel_path_ref) {
                    skip_file_id = Some(file_id);
                    continue;
                }
            }
            let r_id: i64 = row.get(1)?;
            let ext_ref = row.get_ref(2)?.as_str().map_err(rusqlite::Error::from)?;
            current_ext.clear();
            current_ext.push_str(ext_ref);
            current_rel_path.clear();
            current_rel_path.push_str(rel_path_ref);
            current_ids = Some((file_id, r_id));
        }

        let id: i64 = row.get(4)?;
        let chunk_seq = usize_from_i64(row.get(5)?, "chunks.chunk_seq")?;
        let start_byte = usize_from_i64(row.get(6)?, "chunks.start_byte")?;
        let primary_byte_len = usize_from_i64(row.get(7)?, "chunks.primary_byte_len")?;
        let content_ref = row.get_ref(8)?.as_str().map_err(rusqlite::Error::from)?;

        if primary_byte_len == 0
            || primary_byte_len > content_ref.len()
            || !content_ref.is_char_boundary(primary_byte_len)
        {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {id} has invalid primary_byte_len {primary_byte_len}"
            )));
        }
        if start_byte != current_text.len() {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {id} starts at {start_byte}, expected contiguous offset {}",
                current_text.len()
            )));
        }

        current_text.push_str(&content_ref[..primary_byte_len]);
        current_chunks.push(ChunkMeta {
            id,
            chunk_seq,
            start_byte,
            primary_byte_len,
        });
    }

    if !over_budget {
        if let Some(prev) = current_ids.take() {
            let (_keep_going, truncated) = flush(
                prev,
                &current_ext,
                &current_rel_path,
                &mut current_text,
                &mut current_chunks,
                &mut scanned_bytes,
                &mut visit,
            )?;
            over_budget = truncated;
        }
    }

    Ok(over_budget)
}

/// Losslessly reassemble `&chunk.content[..primary_byte_len]` in sequence.
pub(crate) fn load_primary_file(
    conn: &Connection,
    file_id: i64,
) -> Result<Option<LoadedFile>, SearchError> {
    let mut statement = conn.prepare_cached(
        "SELECT id, chunk_seq, start_byte, primary_byte_len, content \
         FROM chunks WHERE file_id = ?1 ORDER BY chunk_seq",
    )?;
    let mut rows = statement.query([file_id])?;

    let mut text = String::new();
    let mut chunks = Vec::new();

    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let chunk_seq = usize_from_i64(row.get(1)?, "chunks.chunk_seq")?;
        let start_byte = usize_from_i64(row.get(2)?, "chunks.start_byte")?;
        let primary_byte_len = usize_from_i64(row.get(3)?, "chunks.primary_byte_len")?;
        let content_ref = row.get_ref(4)?.as_str().map_err(rusqlite::Error::from)?;

        if primary_byte_len == 0
            || primary_byte_len > content_ref.len()
            || !content_ref.is_char_boundary(primary_byte_len)
        {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {id} has invalid primary_byte_len {primary_byte_len}"
            )));
        }
        if start_byte != text.len() {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {id} starts at {start_byte}, expected contiguous offset {}",
                text.len()
            )));
        }

        text.push_str(&content_ref[..primary_byte_len]);
        chunks.push(ChunkMeta {
            id,
            chunk_seq,
            start_byte,
            primary_byte_len,
        });
    }

    if chunks.is_empty() {
        Ok(None)
    } else {
        Ok(Some(LoadedFile { text, chunks }))
    }
}

/// Find the chunk canonically owning `offset`.
pub(crate) fn owner_chunk(chunks: &[ChunkMeta], offset: usize) -> Option<&ChunkMeta> {
    chunks.iter().find(|chunk| {
        offset >= chunk.start_byte
            && offset < chunk.start_byte.saturating_add(chunk.primary_byte_len)
    })
}

/// Resolve the exact 1-based global byte column for a chunk-local offset.
///
/// A chunk that begins mid-line after a `>32 KiB` single-line split needs bytes
/// from previous chunks to find the actual line start. The walk backwards uses
/// only canonical primary bytes of each previous chunk.
pub(crate) fn resolve_column(
    conn: &Connection,
    file_id: i64,
    chunk_seq: usize,
    chunk_start_byte: usize,
    content: &str,
    local_offset: usize,
) -> Result<usize, SearchError> {
    if let Some(column) = column_within(content, local_offset) {
        return Ok(column);
    }

    let global = chunk_start_byte
        .checked_add(local_offset)
        .ok_or_else(|| SearchError::InvalidIndex("global byte offset overflow".to_owned()))?;

    let mut current_start = chunk_start_byte;
    let mut current_seq = chunk_seq;

    while current_seq > 0 {
        let mut prev_stmt = conn.prepare_cached(
            "SELECT chunk_seq, start_byte, content FROM chunks \
             WHERE file_id = ?1 AND chunk_seq < ?2 ORDER BY chunk_seq DESC LIMIT 1",
        )?;
        let previous: Option<(i64, i64, String)> = prev_stmt
            .query_row(
                params![file_id, i64::try_from(current_seq).unwrap_or(i64::MAX)],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        let Some((previous_seq, previous_start, previous_content)) = previous else {
            break;
        };
        let previous_seq = usize_from_i64(previous_seq, "chunks.chunk_seq")?;
        let previous_start = usize_from_i64(previous_start, "chunks.start_byte")?;

        let usable = current_start
            .saturating_sub(previous_start)
            .min(previous_content.len());
        if let Some(position) = memchr::memrchr(b'\n', &previous_content.as_bytes()[..usable]) {
            let line_start = previous_start
                .checked_add(position)
                .and_then(|offset| offset.checked_add(1))
                .ok_or_else(|| {
                    SearchError::InvalidIndex("line start offset overflow".to_owned())
                })?;
            return Ok(global.saturating_sub(line_start).saturating_add(1));
        }

        current_start = previous_start;
        current_seq = previous_seq;
    }

    Ok(global.saturating_add(1))
}

fn column_within(content: &str, local_offset: usize) -> Option<usize> {
    let prefix = content.as_bytes().get(..local_offset)?;
    memchr::memrchr(b'\n', prefix).map(|position| local_offset - position)
}

/// Collects exact hits with canonical overlap ownership and deduplication.
pub(crate) struct HitAccumulator<'conn> {
    conn: &'conn Connection,
    limit: usize,
    hits: Vec<SearchHit>,
    seen: HashSet<(i64, usize)>,
}

impl<'conn> HitAccumulator<'conn> {
    pub(crate) fn new(conn: &'conn Connection, limit: usize) -> Self {
        Self {
            conn,
            limit,
            hits: Vec::new(),
            seen: HashSet::new(),
        }
    }

    /// Whether the requested result limit has been reached.
    pub(crate) fn is_full(&self) -> bool {
        self.hits.len() >= self.limit
    }

    /// Record a match found directly inside one chunk's content.
    ///
    /// Spans beginning in the overlap tail are dropped: they belong to the
    /// following chunk (D-02). `(file_id, global_offset)` dedup guarantees a
    /// boundary-spanning match owned by exactly one chunk.
    pub(crate) fn push_chunk_span(
        &mut self,
        chunk: &IndexedChunk<'_>,
        local_start: usize,
        local_end: usize,
    ) -> Result<(), SearchError> {
        // An empty match at the very end of the final chunk (for example the
        // `$` anchor) has no following chunk to own it; keep it on this chunk.
        let empty_at_eof = local_start == local_end
            && chunk.primary_byte_len == chunk.content.len()
            && local_start == chunk.content.len();
        if local_start >= chunk.primary_byte_len && !empty_at_eof {
            return Ok(());
        }
        if local_end < local_start || local_end > chunk.content.len() {
            return Err(SearchError::InvalidIndex(format!(
                "chunk {} span {local_start}..{local_end} outside content length {}",
                chunk.chunk_id,
                chunk.content.len()
            )));
        }

        let global = chunk.start_byte.checked_add(local_start).ok_or_else(|| {
            SearchError::InvalidIndex(format!(
                "global byte offset overflow in chunk {}",
                chunk.chunk_id
            ))
        })?;
        if !self.seen.insert((chunk.file_id, global)) {
            return Ok(());
        }

        let line = chunk
            .start_line
            .checked_add(newline_count(&chunk.content.as_bytes()[..local_start]))
            .ok_or_else(|| {
                SearchError::InvalidIndex(format!("line overflow in chunk {}", chunk.chunk_id))
            })?;
        let end_line = if local_end > local_start {
            line.checked_add(newline_count(
                &chunk.content.as_bytes()[local_start..local_end - 1],
            ))
            .ok_or_else(|| {
                SearchError::InvalidIndex(format!("line overflow in chunk {}", chunk.chunk_id))
            })?
        } else {
            line
        };
        let column = resolve_column(
            self.conn,
            chunk.file_id,
            chunk.chunk_seq,
            chunk.start_byte,
            chunk.content,
            local_start,
        )?;

        self.hits.push(SearchHit {
            repo_id: chunk.repo_id,
            repo_name: chunk.repo_name.to_owned(),
            file_id: chunk.file_id,
            chunk_id: chunk.chunk_id,
            chunk_seq: chunk.chunk_seq,
            rel_path: chunk.rel_path.to_owned(),
            ext: chunk.ext.to_owned(),
            line,
            end_line,
            column,
            byte_offset: global,
            local_byte_offset: local_start,
            match_byte_len: local_end.saturating_sub(local_start),
            score: 0.0,
        });
        Ok(())
    }

    /// Record a match found in a losslessly reassembled file.
    pub(crate) fn push_file_span(
        &mut self,
        file: FileView<'_>,
        text: &str,
        chunks: &[ChunkMeta],
        lines: &LineIndex,
        start: usize,
        end: usize,
    ) -> Result<(), SearchError> {
        if end < start || end > text.len() {
            return Err(SearchError::InvalidIndex(format!(
                "file {} span {start}..{end} outside reassembled length {}",
                file.file_id,
                text.len()
            )));
        }
        if !self.seen.insert((file.file_id, start)) {
            return Ok(());
        }
        let owner = match owner_chunk(chunks, start) {
            Some(owner) => owner,
            // An empty match at EOF (for example `$`) belongs to the final
            // chunk's trailing edge.
            None if start == end && start == text.len() => chunks.last().ok_or_else(|| {
                SearchError::InvalidIndex(format!(
                    "no chunk owns byte {start} of file {}",
                    file.file_id
                ))
            })?,
            None => {
                return Err(SearchError::InvalidIndex(format!(
                    "no chunk owns byte {start} of file {}",
                    file.file_id
                )));
            }
        };

        let line = lines.line_number_at(start);
        let end_line = if end > start {
            lines.line_number_at(end - 1)
        } else {
            line
        };
        self.hits.push(SearchHit {
            repo_id: file.repo_id,
            repo_name: file.repo_name.to_owned(),
            file_id: file.file_id,
            chunk_id: owner.id,
            chunk_seq: owner.chunk_seq,
            rel_path: file.rel_path.to_owned(),
            ext: file.ext.to_owned(),
            line,
            end_line,
            column: lines.column_at(start),
            byte_offset: start,
            local_byte_offset: start.saturating_sub(owner.start_byte),
            match_byte_len: end.saturating_sub(start),
            score: 0.0,
        });
        Ok(())
    }

    /// Finish the response with the collected hits.
    pub(crate) fn finish(self, truncated: bool, warning: Option<String>) -> SearchResponse {
        SearchResponse {
            hits: self.hits,
            truncated,
            warning,
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use rusqlite::params;

    use super::*;
    use crate::{
        config::Config,
        db::{test_support::TestDir, Db},
        indexer::chunker::{chunk_text, line_count},
    };

    struct Fixture {
        _dir: TestDir,
        db: Db,
    }

    impl Fixture {
        fn new(text: &str) -> Self {
            let dir = TestDir::new();
            let db = Db::initialize(dir.path()).expect("initialize database");
            let conn = db.conn();
            conn.execute(
                "INSERT INTO repos(id, name, root_path, root_dev, root_ino, created_at) \
                 VALUES (1, 'repo', '/tmp/repo', 0, 0, 0)",
                [],
            )
            .expect("insert repo");
            conn.execute(
                "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
                 VALUES (1, 'src/fixture.txt', 'txt', 0, 0, ?1, ?2, ?3)",
                params![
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
                     VALUES (?1, 1, 'txt', 'src/fixture.txt', ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        file_id,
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

            Self { _dir: dir, db }
        }

        fn literal(&self, needle: &str, limit: usize) -> SearchRequest {
            SearchRequest::new(needle, SearchMode::Literal).with_limit(limit)
        }
    }

    #[test]
    fn execute_for_gui_reports_limit_reached_at_every_boundary() {
        let three = Fixture::new("needle needle needle\n");
        let request = three.literal("needle", 2);
        let gui = execute_for_gui(three.db.conn(), &request).expect("GUI search");
        assert!(gui.limit_reached);
        assert_eq!(gui.response.hits.len(), 2);
        assert_eq!(
            gui.response,
            request.execute(three.db.conn()).expect("public execute")
        );

        let exact_two = Fixture::new("needle needle\n");
        let gui = execute_for_gui(exact_two.db.conn(), &exact_two.literal("needle", 2))
            .expect("GUI search");
        assert!(!gui.limit_reached);
        assert_eq!(gui.response.hits.len(), 2);

        let exact_500 = Fixture::new(&"needle ".repeat(MAX_LIMIT));
        let gui = execute_for_gui(exact_500.db.conn(), &exact_500.literal("needle", MAX_LIMIT))
            .expect("GUI search at MAX_LIMIT");
        assert!(
            !gui.limit_reached,
            "exactly 500 matches must not set the cap flag"
        );
        assert_eq!(gui.response.hits.len(), MAX_LIMIT);

        let over_500 = Fixture::new(&"needle ".repeat(MAX_LIMIT + 1));
        let gui = execute_for_gui(over_500.db.conn(), &over_500.literal("needle", MAX_LIMIT))
            .expect("GUI search above MAX_LIMIT");
        assert!(
            gui.limit_reached,
            "the confirmed 501st match must set the cap flag at MAX_LIMIT"
        );
        assert_eq!(gui.response.hits.len(), MAX_LIMIT);
    }

    #[test]
    fn execute_for_gui_applies_all_search_modes() {
        let fixture = Fixture::new("alpha_test alpha_test alpha_test\n");

        for mode in [SearchMode::Fts, SearchMode::Literal, SearchMode::Regex] {
            let request = SearchRequest::new("alpha_test", mode).with_limit(2);
            let gui = execute_for_gui(fixture.db.conn(), &request).expect("GUI search");
            assert!(gui.limit_reached, "{mode:?} must observe the third match");
            assert_eq!(gui.response.hits.len(), 2, "{mode:?}");
            assert_eq!(
                gui.response,
                request.execute(fixture.db.conn()).expect("public execute"),
                "{mode:?} trimmed response must match the public pipeline"
            );
        }
    }

    #[test]
    fn gui_limit_reached_is_sound_at_max_limit_for_every_mode() {
        for (count, expected) in [(MAX_LIMIT, false), (MAX_LIMIT + 1, true)] {
            let fixture = Fixture::new(&"needle ".repeat(count));
            for mode in [SearchMode::Fts, SearchMode::Literal, SearchMode::Regex] {
                let request = SearchRequest::new("needle", mode).with_limit(MAX_LIMIT);
                let gui = execute_for_gui(fixture.db.conn(), &request).expect("GUI search");
                assert_eq!(
                    gui.response.hits.len(),
                    MAX_LIMIT,
                    "{mode:?} with {count} matches must return exactly MAX_LIMIT hits"
                );
                assert_eq!(
                    gui.limit_reached, expected,
                    "{mode:?} with {count} matches reported the wrong cap flag"
                );
            }
        }
    }

    #[test]
    fn execute_raw_unclamped_observes_the_max_limit_plus_one_probe() {
        let fixture = Fixture::new(&"needle ".repeat(MAX_LIMIT + 1));
        let request = fixture.literal("needle", MAX_LIMIT);

        let raw = execute_raw_unclamped(fixture.db.conn(), &request, MAX_LIMIT + 1)
            .expect("raw unclamped probe");
        assert_eq!(raw.hits.len(), MAX_LIMIT + 1);

        let error = request
            .with_limit(MAX_LIMIT + 1)
            .execute(fixture.db.conn())
            .expect_err("public execute must still enforce MAX_LIMIT");
        assert!(matches!(
            error,
            SearchError::InvalidLimit {
                limit,
                max: MAX_LIMIT
            } if limit == MAX_LIMIT + 1
        ));
    }

    #[test]
    fn execute_for_gui_preserves_truncation_and_warning_in_one_pass() {
        let fixture = Fixture::new("ab ab\n");
        let request = fixture.literal("ab", 5).with_max_fallback_scan_bytes(1);

        let gui = execute_for_gui(fixture.db.conn(), &request).expect("GUI search");
        assert!(gui.response.truncated);
        assert!(gui
            .response
            .warning
            .as_deref()
            .is_some_and(|warning| warning.contains("scan budget")));
        assert!(!gui.limit_reached);
        assert_eq!(
            gui.response,
            request.execute(fixture.db.conn()).expect("public execute")
        );
    }

    #[test]
    fn execute_for_gui_rejects_a_zero_limit() {
        let fixture = Fixture::new("needle\n");
        let error = execute_for_gui(fixture.db.conn(), &fixture.literal("needle", 0))
            .expect_err("zero limit must fail");
        assert!(matches!(error, SearchError::InvalidLimit { limit: 0, .. }));
    }
}
