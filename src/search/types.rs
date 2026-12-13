#![forbid(unsafe_code)]

//! Shared search request/response types for the CLI (`reposearch search`) and
//! the MCP `search_code` tool (S-11, S-13).
//!
//! [`SearchRequest`] is the single normalized request shape both front ends
//! build. It dispatches to the S-09/S-10 search cores with the identical
//! parameter-binding path, so a crafted query can never widen or narrow the
//! effective repository/extension scope (D-16). [`SearchOutput`] is the stable
//! JSON schema emitted by `reposearch search --json` and reused by MCP.

use clap::ValueEnum;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::{
    fts::search as search_fts,
    literal::{search_literal, LiteralSearchRequest},
    regex_search::{search_regex, RegexSearchRequest},
    FtsSearchRequest, SearchError, SearchHit, SearchResponse, DEFAULT_LIMIT,
    DEFAULT_MAX_FALLBACK_SCAN_BYTES,
};

/// Maximum `--context` lines accepted by the CLI and MCP (D-22).
pub const MAX_CONTEXT: usize = 20;

/// Search mode selected by `--mode` (D-10/D-11/D-23).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// FTS5 keyword/phrase/prefix/boolean search (S-09).
    #[default]
    Fts,
    /// Literal substring search (S-10).
    Literal,
    /// Regex search (S-10).
    Regex,
}

impl SearchMode {
    /// Stable machine-readable identifier used in JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fts => "fts",
            Self::Literal => "literal",
            Self::Regex => "regex",
        }
    }
}

impl std::fmt::Display for SearchMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One normalized search request shared by the CLI and MCP (S-11/S-13).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchRequest {
    /// User query: FTS expression, literal substring, or regex source.
    pub query: String,
    /// Search mode.
    pub mode: SearchMode,
    /// Optional `chunks.repo_id` equality filter (always parameterized).
    pub repo_id: Option<i64>,
    /// Optional lowercase extension filter without the leading dot.
    pub ext: Option<String>,
    /// Optional `rel_path` glob post-filter.
    pub path: Option<String>,
    /// Maximum number of match occurrences to return.
    pub limit: usize,
    /// Fold case for literal/regex modes (D-23).
    pub ignore_case: bool,
    /// Raise the bounded fallback scan budget for one query (D-11).
    pub allow_broad: bool,
    /// Byte budget for bounded fallback/reassembly scans.
    pub max_fallback_scan_bytes: u64,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: SearchMode::Fts,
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

impl SearchRequest {
    /// Build a request for `query` with spec defaults.
    pub fn new(query: impl Into<String>, mode: SearchMode) -> Self {
        Self {
            query: query.into(),
            mode,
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

    /// Enable case-insensitive literal/regex matching.
    pub fn with_ignore_case(mut self, ignore_case: bool) -> Self {
        self.ignore_case = ignore_case;
        self
    }

    /// Enable `--allow-broad`.
    pub fn with_allow_broad(mut self, allow_broad: bool) -> Self {
        self.allow_broad = allow_broad;
        self
    }

    /// Set the bounded fallback scan budget.
    pub fn with_max_fallback_scan_bytes(mut self, bytes: u64) -> Self {
        self.max_fallback_scan_bytes = bytes;
        self
    }

    /// Execute this request against the search core for its mode.
    pub fn execute(&self, conn: &Connection) -> Result<SearchResponse, SearchError> {
        match self.mode {
            SearchMode::Fts => search_fts(
                conn,
                &FtsSearchRequest {
                    query: self.query.clone(),
                    repo_id: self.repo_id,
                    ext: self.ext.clone(),
                    path: self.path.clone(),
                    limit: self.limit,
                    max_fallback_scan_bytes: self.max_fallback_scan_bytes,
                },
            ),
            SearchMode::Literal => search_literal(
                conn,
                &LiteralSearchRequest {
                    query: self.query.clone(),
                    repo_id: self.repo_id,
                    ext: self.ext.clone(),
                    path: self.path.clone(),
                    limit: self.limit,
                    ignore_case: self.ignore_case,
                    allow_broad: self.allow_broad,
                    max_fallback_scan_bytes: self.max_fallback_scan_bytes,
                },
            ),
            SearchMode::Regex => search_regex(
                conn,
                &RegexSearchRequest {
                    pattern: self.query.clone(),
                    repo_id: self.repo_id,
                    ext: self.ext.clone(),
                    path: self.path.clone(),
                    limit: self.limit,
                    ignore_case: self.ignore_case,
                    allow_broad: self.allow_broad,
                    max_fallback_scan_bytes: self.max_fallback_scan_bytes,
                },
            ),
        }
    }
}

/// One user-facing search result in the stable JSON schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHitJson {
    /// Registered repository name.
    pub repo: String,
    /// Repository-relative path.
    pub path: String,
    /// Lowercase extension without the dot.
    pub ext: String,
    /// 1-based line of the match start.
    pub line: usize,
    /// 1-based line containing the final match byte.
    pub end_line: usize,
    /// 1-based byte column of the match start.
    pub column: usize,
    /// 0-based global byte offset in the file.
    pub byte_offset: usize,
    /// Match length in bytes.
    pub match_bytes: usize,
    /// FTS5 `bm25()` score (lower is better; `0.0` for literal/regex).
    pub score: f64,
    /// Live snippet content (matches plus `--context` lines), if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    /// 1-based line number of the first line in `snippet`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet_start_line: Option<usize>,
    /// True when the snippet was clamped by line/byte limits or EOF.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub snippet_truncated: bool,
    /// Structured reason a snippet could not be produced.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet_error: Option<String>,
}

impl SearchHitJson {
    /// Convert a core hit into the user-facing schema without a snippet.
    pub fn from_hit(hit: &SearchHit) -> Self {
        Self {
            repo: hit.repo_name.clone(),
            path: hit.rel_path.clone(),
            ext: hit.ext.clone(),
            line: hit.line,
            end_line: hit.end_line,
            column: hit.column,
            byte_offset: hit.byte_offset,
            match_bytes: hit.match_byte_len,
            score: hit.score,
            snippet: None,
            snippet_start_line: None,
            snippet_truncated: false,
            snippet_error: None,
        }
    }
}

/// Stable JSON output for `reposearch search --json` and MCP `search_code`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOutput {
    /// Original query string.
    pub query: String,
    /// Effective search mode.
    pub mode: SearchMode,
    /// Results in the core's ranked/streamed order.
    pub hits: Vec<SearchHitJson>,
    /// True when a bounded fallback scan stopped early (D-11).
    pub truncated: bool,
    /// Human-readable truncation/filter warning, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

impl SearchOutput {
    /// Build an output from a core response.
    pub fn from_response(
        query: impl Into<String>,
        mode: SearchMode,
        response: SearchResponse,
    ) -> Self {
        Self {
            query: query.into(),
            mode,
            hits: response.hits.iter().map(SearchHitJson::from_hit).collect(),
            truncated: response.truncated,
            warning: response.warning,
        }
    }

    /// Build an empty (zero-hit) output, optionally with a warning.
    pub fn empty(query: impl Into<String>, mode: SearchMode, warning: Option<String>) -> Self {
        Self {
            query: query.into(),
            mode,
            hits: Vec::new(),
            truncated: false,
            warning,
        }
    }
}
