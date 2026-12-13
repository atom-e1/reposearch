#![forbid(unsafe_code)]

//! FTS5 keyword/phrase search implementation (S-09, D-09, D-16).
//!
//! The SQL query shape is intentionally narrow:
//!
//! ```sql
//! SELECT ... FROM fts_unicode
//! JOIN chunks c ON c.id = fts_unicode.rowid
//! WHERE fts_unicode.content MATCH ?1
//!   AND (?2 IS NULL OR c.repo_id = ?2)
//!   AND (?3 IS NULL OR c.ext = ?3)
//! ORDER BY bm25(fts_unicode), c.id
//! ```
//!
//! `repo_id` and `ext` are ordinary parameterized predicates on the real
//! `chunks` table; no metadata token ever enters the FTS vocabulary (D-16).
//! `--path` is a globset post-filter over the streamed rows, so the SQL stream
//! is over-fetched until the result limit is satisfied.

use std::collections::HashSet;

use globset::{Glob, GlobMatcher};
use rusqlite::{params, Connection, OptionalExtension};

use super::line_map::{resolve_match_spans, LineIndex, MatchSpan};
use super::{
    FtsSearchRequest, SearchError, SearchHit, SearchResponse, MAX_FTS_PHRASE_BYTES,
    MAX_FTS_PHRASE_NEWLINES, MAX_FTS_PHRASE_TOKENS, MAX_LIMIT,
};

/// Single-statement Top-K CTE (unfiltered): SQLite ranks ONLY `(rowid, score)`
/// inside the bounded `LIMIT`/`OFFSET` subquery (16 bytes/row in the top-K heap,
/// zero `chunks.content` copies for losing documents, zero `highlight()` calls),
/// then hydrates ONLY the `<= page_size` winning chunks via PK lookup.
const TOP_UNFILTERED_SQL: &str = r#"
SELECT c.id, c.file_id, c.repo_id, COALESCE(r.name, ''), c.ext, c.rel_path,
       c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len,
       c.content, top.score
FROM (
    SELECT rowid AS id, bm25(fts_unicode) AS score
    FROM fts_unicode
    WHERE fts_unicode.content MATCH ?1
    ORDER BY score, rowid
    LIMIT ?2 OFFSET ?3
) AS top
JOIN chunks c ON c.id = top.id
LEFT JOIN repos r ON r.id = c.repo_id
ORDER BY top.score, top.id
"#;

/// Single-statement Top-K CTE (`repo_id` and/or `ext` filtered): ranks only
/// `(rowid, score)` inside the bounded subquery and fetches `chunks.content`
/// only for the `<= page_size` winning chunks.
const TOP_FILTERED_SQL: &str = r#"
SELECT c.id, c.file_id, c.repo_id, COALESCE(r.name, ''), c.ext, c.rel_path,
       c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len,
       c.content, top.score
FROM (
    SELECT fts_unicode.rowid AS id, bm25(fts_unicode) AS score
    FROM fts_unicode
    JOIN chunks cf ON cf.id = fts_unicode.rowid
    WHERE fts_unicode.content MATCH ?1
      AND (?2 IS NULL OR cf.repo_id = ?2)
      AND (?3 IS NULL OR cf.ext = ?3)
    ORDER BY score, fts_unicode.rowid
    LIMIT ?4 OFFSET ?5
) AS top
JOIN chunks c ON c.id = top.id
LEFT JOIN repos r ON r.id = c.repo_id
ORDER BY top.score, top.id
"#;

/// Path-glob filtered ranking: reads only `(rowid, rel_path, score)` in rank
/// order so non-matching paths never read `chunks.content`.
const RANK_PATH_SQL: &str = r#"
SELECT fts_unicode.rowid, c.rel_path, bm25(fts_unicode) AS score
FROM fts_unicode
JOIN chunks c ON c.id = fts_unicode.rowid
WHERE fts_unicode.content MATCH ?1
  AND (?2 IS NULL OR c.repo_id = ?2)
  AND (?3 IS NULL OR c.ext = ?3)
ORDER BY score, fts_unicode.rowid
"#;

/// Primary-key chunk fetch used for path-glob matches (zero FTS5 re-scan).
const FETCH_CHUNK_BY_ID_SQL: &str = r#"
SELECT c.id, c.file_id, c.repo_id, COALESCE(r.name, ''), c.ext, c.rel_path,
       c.chunk_seq, c.start_line, c.start_byte, c.primary_byte_len,
       c.content
FROM chunks c
LEFT JOIN repos r ON r.id = c.repo_id
WHERE c.id = ?1
"#;

const PREV_CHUNK_SQL: &str = "SELECT chunk_seq, start_byte, content FROM chunks \
    WHERE file_id = ?1 AND chunk_seq < ?2 ORDER BY chunk_seq DESC LIMIT 1";

const CANDIDATE_SQL: &str = r#"
SELECT DISTINCT c.file_id, c.repo_id, c.ext, c.rel_path, COALESCE(r.name, '')
FROM fts_unicode
JOIN chunks c ON c.id = fts_unicode.rowid
LEFT JOIN repos r ON r.id = c.repo_id
WHERE fts_unicode.content MATCH ?1
  AND (?2 IS NULL OR c.repo_id = ?2)
  AND (?3 IS NULL OR c.ext = ?3)
ORDER BY c.file_id
"#;

const CANDIDATE_ID_SQL: &str = r#"
SELECT DISTINCT c.file_id
FROM fts_unicode
JOIN chunks c ON c.id = fts_unicode.rowid
WHERE fts_unicode.content MATCH ?1
  AND (?2 IS NULL OR c.repo_id = ?2)
  AND (?3 IS NULL OR c.ext = ?3)
ORDER BY c.file_id
"#;

/// Execute one FTS5 keyword/phrase search.
///
/// Invalid FTS5 syntax (for example an unterminated quote or a stray `*`) is
/// retried as a sequence of quoted literal tokens, so user-supplied
/// punctuation and SQL-injection-shaped strings produce an empty or ordinary
/// result instead of leaking a SQLite parser error (FT-45).
pub fn search(
    conn: &Connection,
    request: &FtsSearchRequest,
) -> Result<SearchResponse, SearchError> {
    validate_request(request)?;
    let path = compile_path(request.path.as_deref())?;

    // A single statement (the short query) already has a consistent SQLite
    // snapshot. The fallback path issues several reads (token postings, chunk
    // sizing, primary-byte reassembly), so wrap it in one read transaction
    // when the caller has not already established one. The transaction is
    // read-only and rolls back on drop.
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_in_snapshot(&transaction, request, path.as_ref())
    } else {
        search_in_snapshot(conn, request, path.as_ref())
    }
}

fn search_in_snapshot(
    conn: &Connection,
    request: &FtsSearchRequest,
    path: Option<&GlobMatcher>,
) -> Result<SearchResponse, SearchError> {
    if let Some(phrase) = parse_single_quoted_phrase(&request.query) {
        if is_long_phrase(&phrase) {
            return search_long_phrase(conn, request, path, &phrase);
        }
    }

    match search_short_fts(conn, request, &request.query, path) {
        Ok(response) => Ok(response),
        Err(error @ SearchError::InvalidQuery { .. }) => {
            let sanitized = sanitize_fts_query(&request.query);
            if sanitized.is_empty() {
                return Ok(SearchResponse::default());
            }
            match search_short_fts(conn, request, &sanitized, path) {
                Ok(response) => Ok(response),
                Err(SearchError::InvalidQuery { .. }) => Err(error),
                Err(other) => Err(other),
            }
        }
        Err(error) => Err(error),
    }
}

/// Alias matching the story's `search::fts` terminology.
pub fn search_fts(
    conn: &Connection,
    request: &FtsSearchRequest,
) -> Result<SearchResponse, SearchError> {
    search(conn, request)
}

/// Execute an FTS request without the public `MAX_LIMIT` validation.
///
/// Crate-internal, used exclusively by `search::execute_raw_unclamped` for the
/// GUI's `(effective_limit + 1)` hit-cap probe. The query/ranking/filtering
/// pipeline is identical to [`search`].
pub(crate) fn search_raw(
    conn: &Connection,
    request: &FtsSearchRequest,
) -> Result<SearchResponse, SearchError> {
    let path = compile_path(request.path.as_deref())?;
    if conn.is_autocommit() {
        let transaction = conn.unchecked_transaction()?;
        search_in_snapshot(&transaction, request, path.as_ref())
    } else {
        search_in_snapshot(conn, request, path.as_ref())
    }
}

fn validate_request(request: &FtsSearchRequest) -> Result<(), SearchError> {
    if request.limit == 0 || request.limit > MAX_LIMIT {
        return Err(SearchError::InvalidLimit {
            limit: request.limit,
            max: MAX_LIMIT,
        });
    }
    Ok(())
}

fn compile_path(pattern: Option<&str>) -> Result<Option<GlobMatcher>, SearchError> {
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

fn search_short_fts(
    conn: &Connection,
    request: &FtsSearchRequest,
    query: &str,
    path: Option<&GlobMatcher>,
) -> Result<SearchResponse, SearchError> {
    let fast_plan = parse_fast_ascii_fts_plan(query);
    let mut scratch: Option<ScratchHighlighter> = None;
    let mut hits = Vec::with_capacity(request.limit.min(64));
    let mut seen = HashSet::with_capacity(request.limit.min(64));

    if let Some(path_matcher) = path {
        let mut rank_stmt = conn
            .prepare_cached(RANK_PATH_SQL)
            .map_err(|error| map_query_error(error, query))?;
        let mut fetch_stmt = conn.prepare_cached(FETCH_CHUNK_BY_ID_SQL)?;
        let mut rows = rank_stmt
            .query(params![query, request.repo_id, request.ext.as_deref()])
            .map_err(|error| map_query_error(error, query))?;

        while hits.len() < request.limit {
            let row = match rows.next() {
                Ok(Some(row)) => row,
                Ok(None) => break,
                Err(error) => return Err(map_query_error(error, query)),
            };
            let chunk_id: i64 = row.get(0)?;
            let rel_path = row.get_ref(1)?.as_str().map_err(rusqlite::Error::from)?;
            if !path_matcher.is_match(rel_path) {
                continue;
            }
            let score: f64 = row.get(2)?;
            let mut chunk_rows = fetch_stmt.query([chunk_id])?;
            let Some(chunk_row) = chunk_rows.next()? else {
                continue;
            };
            collect_chunk_row_hits(
                conn,
                chunk_row,
                score,
                query,
                fast_plan.as_deref(),
                &mut scratch,
                request.limit,
                &mut seen,
                &mut hits,
            )?;
        }
    } else {
        // Single-statement bounded Top-K CTE: SQLite sorts only `(rowid, score)`
        // in a small top-K heap and fetches `chunks.content` only for winning
        // rows. On dense terms (like `filler` with limit=500), breaking once
        // `hits.len() >= request.limit` stops after only a handful of chunks.
        let mut page_size = request.limit.saturating_add(16).min(256);
        let mut offset = 0usize;
        let unfiltered = request.repo_id.is_none() && request.ext.is_none();

        while hits.len() < request.limit {
            let mut fetched = 0usize;
            if unfiltered {
                let mut stmt = conn
                    .prepare_cached(TOP_UNFILTERED_SQL)
                    .map_err(|error| map_query_error(error, query))?;
                let mut rows = stmt
                    .query(params![
                        query,
                        i64::try_from(page_size).unwrap_or(i64::MAX),
                        i64::try_from(offset).unwrap_or(i64::MAX),
                    ])
                    .map_err(|error| map_query_error(error, query))?;
                while hits.len() < request.limit {
                    let row = match rows.next() {
                        Ok(Some(row)) => row,
                        Ok(None) => break,
                        Err(error) => return Err(map_query_error(error, query)),
                    };
                    fetched += 1;
                    let score: f64 = row.get(11)?;
                    collect_chunk_row_hits(
                        conn,
                        row,
                        score,
                        query,
                        fast_plan.as_deref(),
                        &mut scratch,
                        request.limit,
                        &mut seen,
                        &mut hits,
                    )?;
                }
            } else {
                let mut stmt = conn
                    .prepare_cached(TOP_FILTERED_SQL)
                    .map_err(|error| map_query_error(error, query))?;
                let mut rows = stmt
                    .query(params![
                        query,
                        request.repo_id,
                        request.ext.as_deref(),
                        i64::try_from(page_size).unwrap_or(i64::MAX),
                        i64::try_from(offset).unwrap_or(i64::MAX),
                    ])
                    .map_err(|error| map_query_error(error, query))?;
                while hits.len() < request.limit {
                    let row = match rows.next() {
                        Ok(Some(row)) => row,
                        Ok(None) => break,
                        Err(error) => return Err(map_query_error(error, query)),
                    };
                    fetched += 1;
                    let score: f64 = row.get(11)?;
                    collect_chunk_row_hits(
                        conn,
                        row,
                        score,
                        query,
                        fast_plan.as_deref(),
                        &mut scratch,
                        request.limit,
                        &mut seen,
                        &mut hits,
                    )?;
                }
            }

            if hits.len() >= request.limit || fetched < page_size {
                break;
            }
            offset = offset.saturating_add(fetched);
            page_size = request
                .limit
                .saturating_sub(hits.len())
                .saturating_add(32)
                .clamp(64, 512);
        }
    }

    Ok(SearchResponse {
        hits,
        truncated: false,
        warning: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_chunk_row_hits(
    conn: &Connection,
    row: &rusqlite::Row<'_>,
    score: f64,
    query: &str,
    fast_plan: Option<&[FastPhrase]>,
    scratch: &mut Option<ScratchHighlighter>,
    limit: usize,
    seen: &mut HashSet<(i64, usize)>,
    hits: &mut Vec<SearchHit>,
) -> Result<(), SearchError> {
    let chunk_id: i64 = row.get(0)?;
    let file_id: i64 = row.get(1)?;
    let repo_id: i64 = row.get(2)?;
    let repo_name = row.get_ref(3)?.as_str().map_err(rusqlite::Error::from)?;
    let ext = row.get_ref(4)?.as_str().map_err(rusqlite::Error::from)?;
    let rel_path = row.get_ref(5)?.as_str().map_err(rusqlite::Error::from)?;
    let chunk_seq = to_usize(row.get(6)?, "chunks.chunk_seq")?;
    let start_line = to_usize(row.get(7)?, "chunks.start_line")?;
    let start_byte = to_usize(row.get(8)?, "chunks.start_byte")?;
    let primary_byte_len = to_usize(row.get(9)?, "chunks.primary_byte_len")?;
    let content = row.get_ref(10)?.as_str().map_err(rusqlite::Error::from)?;

    if primary_byte_len == 0 || primary_byte_len > content.len() {
        return Err(SearchError::InvalidIndex(format!(
            "chunk {chunk_id} has primary_byte_len {primary_byte_len} outside content length {}",
            content.len()
        )));
    }

    let spans = match fast_plan {
        Some(phrases) if content.is_ascii() => {
            find_ascii_fts_spans(phrases, content, primary_byte_len)
        }
        _ => {
            let highlighter = match scratch.as_mut() {
                Some(h) => h,
                None => scratch.insert(ScratchHighlighter::new()?),
            };
            let marked = highlighter.highlight(content, query)?;
            resolve_match_spans(&marked, content)
        }
    };

    for span in spans {
        if span.start_byte >= primary_byte_len {
            continue;
        }

        let global_byte_offset = start_byte.checked_add(span.start_byte).ok_or_else(|| {
            SearchError::InvalidIndex(format!("global byte offset overflow in chunk {chunk_id}"))
        })?;

        if !seen.insert((file_id, global_byte_offset)) {
            continue;
        }

        let line = start_line
            .checked_add(span.start_line.saturating_sub(1))
            .ok_or_else(|| {
                SearchError::InvalidIndex(format!("line overflow in chunk {chunk_id}"))
            })?;
        let end_line = start_line
            .checked_add(span.end_line.saturating_sub(1))
            .ok_or_else(|| {
                SearchError::InvalidIndex(format!("line overflow in chunk {chunk_id}"))
            })?;
        let column = column_for_local_offset(
            conn,
            file_id,
            chunk_seq,
            start_byte,
            content,
            span.start_byte,
        )?;

        hits.push(SearchHit {
            repo_id,
            repo_name: repo_name.to_owned(),
            file_id,
            chunk_id,
            chunk_seq,
            rel_path: rel_path.to_owned(),
            ext: ext.to_owned(),
            line,
            end_line,
            column,
            byte_offset: global_byte_offset,
            local_byte_offset: span.start_byte,
            match_byte_len: span.end_byte.saturating_sub(span.start_byte),
            score,
        });

        if hits.len() >= limit {
            break;
        }
    }
    Ok(())
}

/// Lazily initialized single-row in-memory FTS5 highlighter used ONLY for
/// non-ASCII chunks or complex FTS5 syntax (`NOT`, `NEAR`, `^`, parens, etc.).
/// Guarantees 100% SQLite-native `highlight()` semantics without ever
/// re-scanning the main `fts_unicode` table.
struct ScratchHighlighter {
    conn: Connection,
}

impl ScratchHighlighter {
    fn new() -> Result<Self, SearchError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            r#"CREATE VIRTUAL TABLE fts_hl USING fts5(
                   content,
                   tokenize="unicode61 remove_diacritics 0"
               );"#,
        )?;
        Ok(Self { conn })
    }

    fn highlight(&mut self, content: &str, query: &str) -> Result<String, SearchError> {
        {
            let mut del = self.conn.prepare_cached("DELETE FROM fts_hl")?;
            del.execute([])?;
            let mut ins = self
                .conn
                .prepare_cached("INSERT INTO fts_hl(rowid, content) VALUES (1, ?1)")?;
            ins.execute([content])?;
        }
        let mut sel = self.conn.prepare_cached(
            "SELECT highlight(fts_hl, 0, char(2), char(3)) FROM fts_hl WHERE fts_hl MATCH ?1",
        )?;
        let marked: Option<String> = sel
            .query_row([query], |row| row.get(0))
            .optional()
            .map_err(|error| map_query_error(error, query))?;
        Ok(marked.unwrap_or_default())
    }
}

/// One parsed ASCII FTS5 phrase/term for SIMD span matching under exact
/// `unicode61 remove_diacritics 0` rules.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FastPhrase {
    tokens: Vec<Vec<u8>>,
    prefix_last: bool,
}

/// Parse simple ASCII FTS5 queries (bare terms, `_`-separated barewords,
/// trailing `*` prefixes, double-quoted phrases, and `AND`/`OR` combinations)
/// into exact `unicode61` match phrases.
///
/// Any query using `NOT`, `NEAR`, parentheses, column filters (`:`), `^`, `+`,
/// `-`, escaped quotes, or non-ASCII characters returns `None` and falls back
/// to [`ScratchHighlighter`].
fn parse_fast_ascii_fts_plan(query: &str) -> Option<Vec<FastPhrase>> {
    if !query.is_ascii() {
        return None;
    }
    let bytes = query.as_bytes();
    let mut phrases = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'*' {
                    return None;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return None;
            }
            let inner = &bytes[start..i];
            i += 1; // consume closing quote
            if i < bytes.len() && bytes[i] == b'"' {
                // Escaped quote inside phrase — let SQLite handle it.
                return None;
            }
            let prefix_last = if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                true
            } else {
                false
            };
            if i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                return None;
            }
            if prefix_last && inner.last().is_some_and(|b| !b.is_ascii_alphanumeric()) {
                return None;
            }
            let tokens = split_ascii_alnum_lower(inner);
            if tokens.is_empty() {
                return None;
            }
            phrases.push(FastPhrase {
                tokens,
                prefix_last,
            });
        } else if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &bytes[start..i];
            let prefix_last = if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                true
            } else {
                false
            };
            if i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                return None;
            }
            if !prefix_last && (word == b"AND" || word == b"OR") {
                continue;
            }
            if !prefix_last && (word == b"NOT" || word == b"NEAR") {
                return None;
            }
            if prefix_last && word.last() == Some(&b'_') {
                return None;
            }
            let tokens = split_ascii_alnum_lower(word);
            if tokens.is_empty() {
                return None;
            }
            phrases.push(FastPhrase {
                tokens,
                prefix_last,
            });
        } else {
            return None;
        }
    }

    if phrases.is_empty() {
        None
    } else {
        Some(phrases)
    }
}

fn split_ascii_alnum_lower(slice: &[u8]) -> Vec<Vec<u8>> {
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        while i < slice.len() && !slice[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let start = i;
        while i < slice.len() && slice[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i > start {
            tokens.push(
                slice[start..i]
                    .iter()
                    .map(|b| b.to_ascii_lowercase())
                    .collect(),
            );
        }
    }
    tokens
}

/// Find exact `unicode61 remove_diacritics 0` match spans in an ASCII chunk
/// using SIMD `memchr2`, stopping span starts at `primary_byte_len`.
fn find_ascii_fts_spans(
    phrases: &[FastPhrase],
    content: &str,
    primary_byte_len: usize,
) -> Vec<MatchSpan> {
    let bytes = content.as_bytes();
    let limit_start = primary_byte_len.min(bytes.len());
    let mut raw_spans: Vec<(usize, usize)> = Vec::new();

    for phrase in phrases {
        let first = &phrase.tokens[0];
        let first_lower = first[0];
        let first_upper = first_lower.to_ascii_uppercase();
        let mut pos = 0usize;

        while pos < limit_start {
            let rel = if first_lower == first_upper {
                memchr::memchr(first_lower, &bytes[pos..limit_start])
            } else {
                memchr::memchr2(first_lower, first_upper, &bytes[pos..limit_start])
            };
            let Some(rel) = rel else {
                break;
            };
            let start = pos + rel;
            pos = start + 1;

            if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
                continue;
            }
            let first_end = start + first.len();
            if first_end > bytes.len() || !bytes[start..first_end].eq_ignore_ascii_case(first) {
                continue;
            }

            if phrase.tokens.len() == 1 {
                if phrase.prefix_last {
                    let mut end = first_end;
                    while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
                        end += 1;
                    }
                    raw_spans.push((start, end));
                    pos = end;
                } else if first_end == bytes.len() || !bytes[first_end].is_ascii_alphanumeric() {
                    raw_spans.push((start, first_end));
                    pos = first_end;
                }
            } else {
                if first_end >= bytes.len() || bytes[first_end].is_ascii_alphanumeric() {
                    continue;
                }
                let mut cur = first_end;
                let mut matched = true;
                let last_idx = phrase.tokens.len() - 1;
                for (idx, tok) in phrase.tokens.iter().enumerate().skip(1) {
                    while cur < bytes.len() && !bytes[cur].is_ascii_alphanumeric() {
                        cur += 1;
                    }
                    let tok_end = cur + tok.len();
                    if tok_end > bytes.len() || !bytes[cur..tok_end].eq_ignore_ascii_case(tok) {
                        matched = false;
                        break;
                    }
                    cur = tok_end;
                    if idx == last_idx && phrase.prefix_last {
                        while cur < bytes.len() && bytes[cur].is_ascii_alphanumeric() {
                            cur += 1;
                        }
                    } else if cur < bytes.len() && bytes[cur].is_ascii_alphanumeric() {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    raw_spans.push((start, cur));
                }
            }
        }
    }

    if raw_spans.is_empty() {
        return Vec::new();
    }

    if phrases.len() > 1 {
        raw_spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
        for (start, end) in raw_spans {
            if let Some(last) = merged.last_mut() {
                if start < last.1 {
                    if end > last.1 {
                        last.1 = end;
                    }
                    continue;
                }
            }
            merged.push((start, end));
        }
        raw_spans = merged;
    }

    // Single forward SIMD newline count to turn byte spans into MatchSpan.
    let mut out = Vec::with_capacity(raw_spans.len());
    let mut cursor = 0usize;
    let mut line = 1usize;
    for (start, end) in raw_spans {
        if start > cursor {
            line += memchr::memchr_iter(b'\n', &bytes[cursor..start]).count();
            cursor = start;
        }
        let start_line = line;
        let end_line = if end > start {
            let extra = memchr::memchr_iter(b'\n', &bytes[start..end - 1]).count();
            line += extra;
            cursor = end - 1;
            line
        } else {
            start_line
        };
        out.push(MatchSpan {
            start_byte: start,
            end_byte: end,
            start_line,
            end_line,
        });
    }
    out
}

/// Resolve the exact global byte column for a chunk-local match start.
///
/// Most chunks start on a line boundary and the line start is inside the same
/// chunk. A chunk may begin mid-line after a `>32 KiB` single-line split; in
/// that case walk backwards through the file's previous chunks to find the
/// actual line start, excluding overlap-tail bytes at/after this chunk.
fn column_for_local_offset(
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
        let mut prev_stmt = conn.prepare_cached(PREV_CHUNK_SQL)?;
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
        let previous_seq = to_usize(previous_seq, "chunks.chunk_seq")?;
        let previous_start = to_usize(previous_start, "chunks.start_byte")?;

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

// ---------------------------------------------------------------------------
// Long quoted-phrase fallback (D-02/D-09)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CandidateFile {
    file_id: i64,
    repo_id: i64,
    ext: String,
    rel_path: String,
    repo_name: String,
}

#[derive(Debug, Clone, Copy)]
struct ChunkMeta {
    id: i64,
    chunk_seq: usize,
    start_byte: usize,
    primary_byte_len: usize,
}

#[derive(Debug)]
struct LoadedFile {
    text: String,
    chunks: Vec<ChunkMeta>,
}

fn search_long_phrase(
    conn: &Connection,
    request: &FtsSearchRequest,
    path: Option<&GlobMatcher>,
    phrase: &str,
) -> Result<SearchResponse, SearchError> {
    let tokens = unicode61_tokens(phrase);
    if tokens.is_empty() {
        return Ok(SearchResponse::default());
    }

    let candidates = candidate_files(conn, request, path, &tokens)?;
    if candidates.is_empty() {
        return Ok(SearchResponse::default());
    }

    let scratch = Connection::open_in_memory()?;
    scratch.execute_batch(
        r#"CREATE VIRTUAL TABLE fts_fallback USING fts5(
               content,
               tokenize="unicode61 remove_diacritics 0"
           );"#,
    )?;

    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    let mut scanned_bytes: u64 = 0;
    let mut truncated = false;
    let mut warning = None;

    for candidate in &candidates {
        if hits.len() >= request.limit {
            break;
        }

        let file_size = file_primary_byte_len(conn, candidate.file_id)?;
        let next_scanned = scanned_bytes.saturating_add(file_size);
        if next_scanned > request.max_fallback_scan_bytes {
            truncated = true;
            warning = Some(format!(
                "long-phrase fallback scan budget of {} bytes exhausted; results may be incomplete",
                request.max_fallback_scan_bytes
            ));
            break;
        }

        let Some(file) = load_primary_file(conn, candidate.file_id)? else {
            continue;
        };
        scanned_bytes = next_scanned;

        scratch.execute("DELETE FROM fts_fallback", [])?;
        scratch.execute(
            "INSERT INTO fts_fallback(content) VALUES (?1)",
            [&file.text],
        )?;

        let matched: Option<(String, f64)> = scratch
            .query_row(
                "SELECT highlight(fts_fallback, 0, char(2), char(3)), \
                        bm25(fts_fallback) \
                 FROM fts_fallback WHERE fts_fallback MATCH ?1",
                [&request.query],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)),
            )
            .optional()
            .map_err(|error| map_query_error(error, &request.query))?;
        let Some((marked, score)) = matched else {
            continue;
        };

        let lines = LineIndex::new(&file.text);
        for span in resolve_match_spans(&marked, &file.text) {
            if !seen.insert((candidate.file_id, span.start_byte)) {
                continue;
            }
            let Some(owner) = owner_chunk(&file.chunks, span.start_byte) else {
                continue;
            };

            hits.push(SearchHit {
                repo_id: candidate.repo_id,
                repo_name: candidate.repo_name.clone(),
                file_id: candidate.file_id,
                chunk_id: owner.id,
                chunk_seq: owner.chunk_seq,
                rel_path: candidate.rel_path.clone(),
                ext: candidate.ext.clone(),
                line: span.start_line,
                end_line: span.end_line,
                column: lines.column_at(span.start_byte),
                byte_offset: span.start_byte,
                local_byte_offset: span.start_byte.saturating_sub(owner.start_byte),
                match_byte_len: span.end_byte.saturating_sub(span.start_byte),
                score,
            });

            if hits.len() >= request.limit {
                break;
            }
        }
    }

    Ok(SearchResponse {
        hits,
        truncated,
        warning,
    })
}

/// Intersect each phrase token's file postings, then apply the path glob.
///
/// Intersecting per-token queries (rather than one chunk-level `AND`) is
/// required: for a phrase spanning more than the overlap window, the tokens
/// live in different chunks of the same file, so no single chunk contains all
/// of them.
fn candidate_files(
    conn: &Connection,
    request: &FtsSearchRequest,
    path: Option<&GlobMatcher>,
    tokens: &[String],
) -> Result<Vec<CandidateFile>, SearchError> {
    let Some((first, remaining)) = tokens.split_first() else {
        return Ok(Vec::new());
    };

    let first_match = fts_quoted(first);
    let mut statement = conn
        .prepare(CANDIDATE_SQL)
        .map_err(|error| map_query_error(error, &first_match))?;
    let mut rows = statement
        .query(params![
            first_match,
            request.repo_id,
            request.ext.as_deref()
        ])
        .map_err(|error| map_query_error(error, &first_match))?;

    let mut candidates = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|error| map_query_error(error, &first_match))?
    {
        let rel_path: String = row.get(3)?;
        if let Some(path) = path {
            if !path.is_match(&rel_path) {
                continue;
            }
        }
        candidates.push(CandidateFile {
            file_id: row.get(0)?,
            repo_id: row.get(1)?,
            ext: row.get(2)?,
            rel_path,
            repo_name: row.get(4)?,
        });
    }

    let mut file_ids: HashSet<i64> = candidates
        .iter()
        .map(|candidate| candidate.file_id)
        .collect();
    for token in remaining {
        if file_ids.is_empty() {
            break;
        }

        let token_match = fts_quoted(token);
        let mut statement = conn
            .prepare(CANDIDATE_ID_SQL)
            .map_err(|error| map_query_error(error, &token_match))?;
        let mut rows = statement
            .query(params![
                token_match,
                request.repo_id,
                request.ext.as_deref()
            ])
            .map_err(|error| map_query_error(error, &token_match))?;
        let mut matching = HashSet::new();
        while let Some(row) = rows
            .next()
            .map_err(|error| map_query_error(error, &token_match))?
        {
            matching.insert(row.get::<_, i64>(0)?);
        }
        file_ids.retain(|file_id| matching.contains(file_id));
    }

    candidates.retain(|candidate| file_ids.contains(&candidate.file_id));
    Ok(candidates)
}

fn file_primary_byte_len(conn: &Connection, file_id: i64) -> Result<u64, SearchError> {
    let total: i64 = conn.query_row(
        "SELECT COALESCE(SUM(primary_byte_len), 0) FROM chunks WHERE file_id = ?1",
        [file_id],
        |row| row.get(0),
    )?;
    u64::try_from(total)
        .map_err(|_| SearchError::InvalidIndex(format!("file {file_id} has negative byte count")))
}

/// Losslessly reassemble `&chunk.content[..primary_byte_len]` in sequence.
fn load_primary_file(conn: &Connection, file_id: i64) -> Result<Option<LoadedFile>, SearchError> {
    let mut statement = conn.prepare(
        "SELECT id, chunk_seq, start_byte, primary_byte_len, content \
         FROM chunks WHERE file_id = ?1 ORDER BY chunk_seq",
    )?;
    let mut rows = statement.query([file_id])?;

    let mut text = String::new();
    let mut chunks = Vec::new();

    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let chunk_seq = to_usize(row.get(1)?, "chunks.chunk_seq")?;
        let start_byte = to_usize(row.get(2)?, "chunks.start_byte")?;
        let primary_byte_len = to_usize(row.get(3)?, "chunks.primary_byte_len")?;
        let content: String = row.get(4)?;

        if primary_byte_len == 0
            || primary_byte_len > content.len()
            || !content.is_char_boundary(primary_byte_len)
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

        text.push_str(&content[..primary_byte_len]);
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

fn owner_chunk(chunks: &[ChunkMeta], offset: usize) -> Option<&ChunkMeta> {
    chunks.iter().find(|chunk| {
        offset >= chunk.start_byte
            && offset < chunk.start_byte.saturating_add(chunk.primary_byte_len)
    })
}

// ---------------------------------------------------------------------------
// Query parsing, tokenization, and error mapping
// ---------------------------------------------------------------------------

/// Parse a query whose complete non-whitespace content is one double-quoted
/// FTS5 phrase. Escaped quotes (`""`) are unescaped in the returned content.
fn parse_single_quoted_phrase(query: &str) -> Option<String> {
    let trimmed = query.trim();
    let bytes = trimmed.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }

    let mut phrase = Vec::new();
    let mut index = 1;
    while index < bytes.len() {
        match bytes[index] {
            b'"' => {
                if bytes.get(index + 1) == Some(&b'"') {
                    phrase.push(b'"');
                    index += 2;
                } else {
                    index += 1;
                    return trimmed[index..]
                        .trim()
                        .is_empty()
                        .then(|| String::from_utf8(phrase).ok())
                        .flatten();
                }
            }
            byte => {
                phrase.push(byte);
                index += 1;
            }
        }
    }
    None
}

fn is_long_phrase(phrase: &str) -> bool {
    phrase.len() > MAX_FTS_PHRASE_BYTES
        || phrase.bytes().filter(|byte| *byte == b'\n').count() > MAX_FTS_PHRASE_NEWLINES
        || unicode61_tokens(phrase).len() > MAX_FTS_PHRASE_TOKENS
}

/// A conservative `unicode61`-style tokenizer used only for fallback
/// pre-filtering and verification. SQLite performs the authoritative phrase
/// match; this splitter only needs to produce the phrase's alphanumeric runs.
fn unicode61_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for character in text.chars() {
        if character.is_alphanumeric() {
            current.extend(character.to_lowercase());
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn fts_quoted(token: &str) -> String {
    let mut quoted = String::with_capacity(token.len().saturating_add(2));
    quoted.push('"');
    for character in token.chars() {
        if character == '"' {
            quoted.push('"');
        }
        quoted.push(character);
    }
    quoted.push('"');
    quoted
}

/// Retry an invalid FTS expression as quoted literal tokens joined by implicit
/// `AND`. Punctuation never reaches the FTS query parser as syntax.
fn sanitize_fts_query(query: &str) -> String {
    unicode61_tokens(query)
        .into_iter()
        .map(|token| fts_quoted(&token))
        .collect::<Vec<_>>()
        .join(" ")
}

fn map_query_error(error: rusqlite::Error, query: &str) -> SearchError {
    if let rusqlite::Error::SqliteFailure(_, Some(message)) = &error {
        if is_fts_query_error(message) {
            return SearchError::InvalidQuery {
                query: query.to_owned(),
                reason: message.clone(),
            };
        }
    }
    SearchError::Database(error)
}

fn is_fts_query_error(message: &str) -> bool {
    message.contains("fts5:")
        || message.contains("unterminated string")
        || message.contains("unknown special query")
        || message.contains("no such column")
}

fn to_usize(value: i64, field: &'static str) -> Result<usize, SearchError> {
    usize::try_from(value).map_err(|_| {
        SearchError::InvalidIndex(format!("{field} must be non-negative, found {value}"))
    })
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

    fn run(db: &Db, request: FtsSearchRequest) -> SearchResponse {
        search(db.conn(), &request).expect("search succeeds")
    }

    #[test]
    fn keyword_phrase_prefix_and_boolean_queries_return_exact_lines() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(
            conn,
            repo,
            "src/lib.rs",
            "rs",
            "alpha needle beta\nsecond needle gamma\nalpha haystack\n",
        );

        let hits = run(&db, FtsSearchRequest::new("needle")).hits;
        assert_eq!(
            hits.iter()
                .map(|hit| (hit.line, hit.byte_offset))
                .collect::<Vec<_>>(),
            vec![(1, 6), (2, 25)]
        );
        assert!(hits.iter().all(|hit| hit.rel_path == "src/lib.rs"));
        assert!(hits.iter().all(|hit| hit.repo_name == "repo"));

        let phrase = run(&db, FtsSearchRequest::new("\"alpha needle\"")).hits;
        assert_eq!(phrase.len(), 1);
        assert_eq!(phrase[0].line, 1);
        assert_eq!(phrase[0].byte_offset, 0);

        let prefix = run(&db, FtsSearchRequest::new("needle*")).hits;
        assert_eq!(prefix.len(), 2);
        assert_eq!(prefix[0].line, 1);
        assert_eq!(prefix[1].line, 2);

        let boolean = run(&db, FtsSearchRequest::new("alpha AND haystack")).hits;
        assert!(!boolean.is_empty());
        assert!(boolean.iter().any(|hit| hit.line == 3));
        assert!(boolean.iter().all(|hit| hit.line == 1 || hit.line == 3));
    }

    #[test]
    fn not_boolean_query_excludes_chunks_containing_the_negated_term() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "src/plain.rs", "rs", "needle standalone\n");
        insert_file(conn, repo, "src/mixed.rs", "rs", "needle haystack\n");

        let hits = run(&db, FtsSearchRequest::new("needle NOT haystack")).hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].rel_path, "src/plain.rs");
        assert_eq!(hits[0].line, 1);
    }

    #[test]
    fn join_filters_and_metadata_words_never_match_content_vocabulary() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let rs_repo = insert_repo(conn, "rs");
        let json_repo = insert_repo(conn, "json");
        insert_file(conn, rs_repo, "go.go", "go", "hello world\n");
        insert_file(conn, json_repo, "data.json", "json", "go code\n");

        assert!(run(&db, FtsSearchRequest::new("rs")).hits.is_empty());
        assert!(run(&db, FtsSearchRequest::new("json")).hits.is_empty());
        assert!(run(&db, FtsSearchRequest::new("e")).hits.is_empty());
        assert!(run(&db, FtsSearchRequest::new("1")).hits.is_empty());

        let go = run(&db, FtsSearchRequest::new("go")).hits;
        assert_eq!(go.len(), 1);
        assert_eq!(go[0].repo_id, json_repo);
        assert_eq!(go[0].ext, "json");

        assert!(run(&db, FtsSearchRequest::new("go").with_repo_id(rs_repo))
            .hits
            .is_empty());

        let filtered = run(
            &db,
            FtsSearchRequest::new("go")
                .with_repo_id(json_repo)
                .with_ext("json"),
        )
        .hits;
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].rel_path, "data.json");
    }

    #[test]
    fn path_glob_post_filter_overfetches_until_limit_is_satisfied() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "tests/a.txt", "txt", "common needle\n");
        insert_file(conn, repo, "src/b.rs", "rs", "common needle\n");

        let hits = run(
            &db,
            FtsSearchRequest::new("needle")
                .with_path("src/**")
                .with_limit(1),
        )
        .hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].rel_path, "src/b.rs");

        let basename_glob = run(&db, FtsSearchRequest::new("needle").with_path("*.rs")).hits;
        assert_eq!(basename_glob.len(), 1);
        assert_eq!(basename_glob[0].rel_path, "src/b.rs");

        assert!(
            run(&db, FtsSearchRequest::new("needle").with_path("nope/**"))
                .hits
                .is_empty()
        );
    }

    #[test]
    fn overlap_phrase_is_owned_by_exactly_one_chunk_and_deduped() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        lines[100] = "gamma_start".to_owned();
        lines[101] = "delta_end".to_owned();
        let text = text_of(&lines);
        insert_file(conn, repo, "src/boundary.rs", "rs", &text);

        let hits = run(&db, FtsSearchRequest::new("\"gamma_start delta_end\"")).hits;
        assert_eq!(hits.len(), 1, "overlap copy must be deduplicated");
        assert_eq!(hits[0].line, 101);
        assert_eq!(hits[0].chunk_seq, 1);

        let (chunk_start, primary_byte_len): (i64, i64) = conn
            .query_row(
                "SELECT start_byte, primary_byte_len FROM chunks \
                 WHERE file_id = ?1 AND chunk_seq = 1",
                [hits[0].file_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .expect("chunk ownership");
        assert!(hits[0].local_byte_offset < primary_byte_len as usize);
        assert_eq!(
            hits[0].byte_offset,
            chunk_start as usize + hits[0].local_byte_offset
        );
    }

    #[test]
    fn phrase_straddling_primary_into_overlap_is_found_once() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        lines[98] = "boundary_start".to_owned();
        lines[99] = "boundary_middle_one".to_owned();
        lines[100] = "boundary_middle_two".to_owned();
        lines[101] = "boundary_end".to_owned();
        let text = text_of(&lines);
        insert_file(conn, repo, "src/span.rs", "rs", &text);

        let hits = run(
            &db,
            FtsSearchRequest::new(
                "\"boundary_start boundary_middle_one boundary_middle_two boundary_end\"",
            ),
        )
        .hits;
        assert_eq!(hits.len(), 1, "phrase must be discovered in the overlap");
        assert_eq!(hits[0].line, 99);
        assert_eq!(hits[0].chunk_seq, 0);
        assert_eq!(
            hits[0].match_byte_len,
            "boundary_start boundary_middle_one boundary_middle_two boundary_end".len()
        );
    }

    #[test]
    fn phrase_crossing_a_single_line_byte_split_has_exact_global_offset() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        // The 32 KiB primary split lands inside the phrase; the 4 KiB overlap
        // tail keeps the whole phrase inside chunk 0.
        let mut text = "a".repeat(32759);
        text.push(' ');
        text.push_str("split_here");
        text.push(' ');
        text.push_str(&"b".repeat(8000));
        insert_file(conn, repo, "src/minified.js", "js", &text);

        let hits = run(&db, FtsSearchRequest::new("\"split_here\"")).hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 1);
        assert_eq!(hits[0].column, 32761);
        assert_eq!(hits[0].byte_offset, 32760);
        assert_eq!(hits[0].chunk_seq, 0);
        assert!(hits[0].local_byte_offset < 32768);
    }

    #[test]
    fn isolated_overlap_word_returns_zero_duplicate_hits() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        lines[100] = "overlap_needle".to_owned();
        let text = text_of(&lines);
        insert_file(conn, repo, "src/overlap.rs", "rs", &text);

        let hits = run(&db, FtsSearchRequest::new("overlap_needle")).hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 101);
    }

    #[test]
    fn literal_control_markers_in_content_stay_offset_aligned() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(
            conn,
            repo,
            "src/control.rs",
            "rs",
            "alpha\u{2}needle beta\nomega\u{3}needle\n",
        );

        let hits = run(&db, FtsSearchRequest::new("needle")).hits;
        assert_eq!(
            hits.iter()
                .map(|hit| (hit.line, hit.byte_offset))
                .collect::<Vec<_>>(),
            vec![(1, 6), (2, 24)]
        );
    }

    #[test]
    fn long_multiline_phrase_uses_primary_byte_reassembly() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        let phrase_tokens: Vec<String> = (95..=108)
            .map(|line| format!("fallback_word_{line}"))
            .collect();
        for (offset, token) in phrase_tokens.iter().enumerate() {
            lines[94 + offset] = token.clone();
        }
        let text = text_of(&lines);
        insert_file(conn, repo, "src/long_phrase.rs", "rs", &text);

        let query = format!("\"{}\"", phrase_tokens.join("\n"));
        let response = run(&db, FtsSearchRequest::new(query));

        assert!(!response.truncated);
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].line, 95);
        assert_eq!(response.hits[0].chunk_seq, 0);
    }

    #[test]
    fn more_than_thirty_two_tokens_use_reassembly_and_verify_tokens() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        let phrase_tokens: Vec<String> = (0..40).map(|token| format!("tok{token:02}")).collect();
        lines[49] = phrase_tokens.join(" ");
        let text = text_of(&lines);
        insert_file(conn, repo, "src/tokens.rs", "rs", &text);

        let query = format!("\"{}\"", phrase_tokens.join(" "));
        let response = run(&db, FtsSearchRequest::new(query));

        assert!(!response.truncated);
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].line, 50);
    }

    #[test]
    fn phrase_over_4096_bytes_uses_reassembly() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        let phrase_tokens: Vec<String> = (0..20)
            .map(|token| format!("{token:02}{}", "a".repeat(210)))
            .collect();
        let phrase = phrase_tokens.join(" ");
        assert!(phrase.len() > MAX_FTS_PHRASE_BYTES);
        lines[99] = phrase.clone();
        let text = text_of(&lines);
        insert_file(conn, repo, "src/bytes.rs", "rs", &text);

        let response = run(&db, FtsSearchRequest::new(format!("\"{phrase}\"")));
        assert!(!response.truncated);
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].line, 100);
    }

    #[test]
    fn fallback_budget_exhaustion_is_reported_as_truncated() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");

        let mut lines = numbered_file(220);
        let phrase_tokens: Vec<String> = (95..=108)
            .map(|line| format!("budget_word_{line}"))
            .collect();
        for (offset, token) in phrase_tokens.iter().enumerate() {
            lines[94 + offset] = token.clone();
        }
        let text = text_of(&lines);
        insert_file(conn, repo, "src/budget.rs", "rs", &text);

        let query = format!("\"{}\"", phrase_tokens.join("\n"));
        let response = run(
            &db,
            FtsSearchRequest::new(query).with_max_fallback_scan_bytes(16),
        );

        assert!(response.truncated);
        assert!(response.hits.is_empty());
        assert!(response.warning.as_deref().is_some_and(|warning| {
            warning.contains("budget") && warning.contains("incomplete")
        }));
    }

    #[test]
    fn special_and_injection_shaped_queries_do_not_leak_sql_errors() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let conn = db.conn();
        let repo = insert_repo(conn, "repo");
        insert_file(conn, repo, "src/lib.rs", "rs", "foo bar baz\n");

        for query in [
            "'",
            "\"",
            "*",
            "^",
            "AND",
            "OR",
            "\t",
            "'; DROP TABLE files; --",
            "repo_id:1",
            "ext:rs",
        ] {
            let response = run(&db, FtsSearchRequest::new(query));
            assert!(response.hits.is_empty(), "unexpected hits for {query:?}");
        }

        let repaired = run(&db, FtsSearchRequest::new("foo\""));
        assert_eq!(repaired.hits.len(), 1);
        assert_eq!(repaired.hits[0].line, 1);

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
    fn invalid_limit_and_glob_return_structured_errors() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");

        assert!(matches!(
            search(db.conn(), &FtsSearchRequest::new("x").with_limit(0)),
            Err(SearchError::InvalidLimit { .. })
        ));
        assert!(matches!(
            search(
                db.conn(),
                &FtsSearchRequest::new("x").with_limit(MAX_LIMIT + 1)
            ),
            Err(SearchError::InvalidLimit { .. })
        ));
        assert!(matches!(
            search(db.conn(), &FtsSearchRequest::new("x").with_path("[")),
            Err(SearchError::InvalidPathGlob { .. })
        ));
    }

    #[test]
    fn empty_query_is_an_empty_result_not_an_error() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let response = run(&db, FtsSearchRequest::new("   "));
        assert!(response.hits.is_empty());
        assert!(!response.truncated);
    }

    #[test]
    fn search_works_on_the_read_only_connection_profile() {
        let dir = TestDir::new();
        let db = Db::initialize(dir.path()).expect("initialize");
        let repo = {
            let conn = db.conn();
            let repo = insert_repo(conn, "repo");
            insert_file(
                conn,
                repo,
                "src/lib.rs",
                "rs",
                "readonly needle\nsecond needle\n",
            );
            repo
        };
        drop(db);

        let db = Db::open_ro(dir.path()).expect("open read-only");
        let hits = search(db.conn(), &FtsSearchRequest::new("needle"))
            .expect("search read-only")
            .hits;
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.repo_id == repo));
    }

    #[test]
    fn fast_ascii_spans_match_sqlite_highlight_verbatim() {
        let mut highlighter = ScratchHighlighter::new().expect("scratch fts5");
        let docs = [
            "let goldencommonneedle = 1000;\nfn GOLDENCOMMONNEEDLE() {}\n",
            "// golden phrase alpha\nlet x = golden_phrase-ALPHA;\ngolden\nphrase\nalpha\n",
            "let goldenprefixneedle = 3000;\nlet goldenprefix_other = 4;\n",
            "// goldenbooleanalpha goldenbooleanbeta\nfoo bar baz\n",
            "open_repo_root(&root);\nopen repo root\nopen_repo_root_extra\n",
            "a b c\na_b_c\n",
        ];
        let queries = [
            "goldencommonneedle",
            "\"golden phrase alpha\"",
            "goldenprefix*",
            "goldenbooleanalpha AND goldenbooleanbeta",
            "goldenbooleanalpha goldenbooleanbeta",
            "open_repo_root",
            "open_repo_root*",
            "\"a b\" OR \"b c\"",
            "goldenprefix* OR goldenprefixneedle",
            "foo OR baz",
        ];

        for doc in docs {
            for query in queries {
                let plan = parse_fast_ascii_fts_plan(query)
                    .unwrap_or_else(|| panic!("expected fast plan for {query:?}"));
                let fast_spans = find_ascii_fts_spans(&plan, doc, doc.len());
                let marked = highlighter
                    .highlight(doc, query)
                    .unwrap_or_else(|e| panic!("sqlite highlight failed for {query:?}: {e}"));
                let sqlite_spans = resolve_match_spans(&marked, doc);
                if marked.is_empty() {
                    // Document did not satisfy boolean formula (Phase A filters these out).
                    continue;
                }
                assert_eq!(
                    fast_spans, sqlite_spans,
                    "span mismatch for query={query:?} doc={doc:?}"
                );
            }
        }

        // Complex queries must decline the fast path and defer to SQLite.
        for complex in [
            "foo NOT bar",
            "NEAR(foo bar, 2)",
            "(foo OR bar) AND baz",
            "^foo",
            "content:foo",
            "café",
            "\"a\"\"b\"",
        ] {
            assert!(
                parse_fast_ascii_fts_plan(complex).is_none(),
                "complex query {complex:?} must use SQLite fallback"
            );
        }
    }
}
