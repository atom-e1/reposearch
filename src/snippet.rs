#![forbid(unsafe_code)]

//! Live-file snippet retrieval shared by the CLI and MCP `get_file_snippet`
//! tool (S-11, S-13; D-14, D-15, D-25).
//!
//! Every read goes through the S-04 atomic no-follow jail:
//!
//! 1. The registered repository root is reopened from `/` and verified against
//!    the persisted `(root_dev, root_ino)` identity (D-13).
//! 2. The repository-relative path is resolved component-by-component with
//!    `O_NOFOLLOW`, and non-regular targets are rejected before any read.
//! 3. The file is read with a hard `Read::take(max_file_size_bytes + 1)` cap so
//!    a file that grew concurrently past the configured limit is rejected
//!    rather than returned (D-14).
//! 4. The **whole live file** is re-checked against the D-15 path policy and
//!    the D-25 [`crate::policy::content_secret_scan`] content patterns before
//!    any bytes are returned. A credential added seconds ago is therefore
//!    never leaked through a snippet, even before the next index/watch pass.
//!
//! The returned range is clamped to `[1, line_count]`, limited to
//! `max_snippet_lines`, and limited to `max_snippet_bytes`; every clamp sets
//! `truncated` with a human-readable note instead of erroring (FT-50). Line
//! numbers are 1-based and match the chunker's trailing-newline semantics.

use std::{
    collections::HashMap,
    io::Read,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    path::{Path, PathBuf},
};

use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use thiserror::Error;

use crate::{
    config::Config,
    policy::{self, ContentKind, Policy, PolicyError, SkipReason},
    repo::RepoRecord,
    secure_fs::{self, JailError},
};

/// Failure modes for live snippet retrieval.
#[derive(Debug, Error)]
pub enum SnippetError {
    /// The requested repository is not registered.
    #[error("repository {repo:?} is not registered")]
    UnknownRepo { repo: String },

    /// The requested line range was inverted or used a 0 line number.
    #[error(
        "invalid snippet line range {start_line}..={end_line}; lines are 1-based and start_line must be <= end_line"
    )]
    InvalidRange { start_line: usize, end_line: usize },

    /// The configured ignore/secret policy could not be compiled.
    #[error("invalid ignore/secret policy: {0}")]
    Policy(#[from] PolicyError),

    /// The D-15 mandatory-directory or secret-basename policy excluded the
    /// requested path.
    #[error("path {rel_path:?} is excluded by the security policy ({reason})")]
    PathExcluded {
        rel_path: String,
        reason: SkipReason,
    },

    /// The whole live file matches a D-25 credential pattern; zero bytes are
    /// returned.
    #[error(
        "file {rel_path:?} in repository {repo:?} contains a high-confidence credential pattern; refusing to return its contents"
    )]
    SecretExcluded { repo: String, rel_path: String },

    /// The S-04 jail rejected the root or relative path.
    #[error(transparent)]
    Jail(#[from] JailError),

    /// An I/O error occurred after the jailed open.
    #[error("I/O error while reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// The live file exceeds `max_file_size_bytes`, including concurrent growth
    /// observed during the capped read.
    #[error(
        "file {rel_path:?} exceeds max_file_size_bytes ({max_file_size_bytes}); refusing to read it"
    )]
    FileTooLarge {
        rel_path: String,
        max_file_size_bytes: u64,
    },

    /// The live file is not valid UTF-8 text.
    #[error("file {rel_path:?} is not valid UTF-8 text")]
    NonUtf8 { rel_path: String },

    /// The live file contains binary content: either a NUL byte anywhere in
    /// the full buffer or a positive classification from the existing
    /// bounded-prefix binary sniff.
    #[error("file is binary content and cannot be returned as text")]
    Binary,

    /// The path matches the additive `extra_ignore_globs` policy. This check
    /// is GUI-only: CLI/MCP `get_file_snippet` keeps its existing semantics.
    #[error("path matches extra_ignore_globs and is excluded")]
    ExtraIgnored,

    /// A database lookup failed.
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),
}

impl SnippetError {
    /// Stable machine-readable error code for CLI/MCP consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownRepo { .. } => "unknown_repo",
            Self::InvalidRange { .. } => "invalid_range",
            Self::Policy(_) => "policy",
            Self::PathExcluded { .. } => "path_excluded",
            Self::SecretExcluded { .. } => "secret_excluded",
            Self::Jail(_) => "jail",
            Self::Io { .. } => "io",
            Self::FileTooLarge { .. } => "file_too_large",
            Self::NonUtf8 { .. } => "non_utf8",
            Self::Binary => "binary",
            Self::ExtraIgnored => "extra_ignored",
            Self::Database(_) => "database",
        }
    }
}

/// One live snippet response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Snippet {
    /// Registered repository name.
    pub repo: String,
    /// Repository-relative path.
    pub rel_path: String,
    /// Requested 1-based first line.
    pub requested_start_line: usize,
    /// Requested 1-based last line.
    pub requested_end_line: usize,
    /// Actual clamped 1-based first line (`0` for an empty file).
    pub start_line: usize,
    /// Actual clamped 1-based last line (`0` for an empty file).
    pub end_line: usize,
    /// Total number of lines in the live file.
    pub line_count: usize,
    /// Returned lines, without their trailing newline bytes.
    pub lines: Vec<String>,
    /// Returned lines joined with `\n` (no trailing newline).
    pub content: String,
    /// `mtime_ns` freshly observed on the opened descriptor.
    pub current_mtime_ns: i64,
    /// Indexed `files.mtime_ns`, when the path has an indexed row.
    pub requested_mtime_ns: Option<i64>,
    /// True when the live file differs from the indexed version.
    pub stale: bool,
    /// True when the range or content was clamped by a bound.
    pub truncated: bool,
    /// Human-readable explanation of any clamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// One fully verified live file returned to the GUI (D-03.1).
///
/// Unlike [`Snippet`], this carries the complete file text with no
/// `max_snippet_lines`/`max_snippet_bytes` clamp. The GUI's `LiveFileWorker`
/// owns all bounded caching; [`read_verified_file`] itself retains nothing
/// across calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLiveFile {
    /// The complete verified UTF-8 file content.
    pub content: String,
    /// Live `st_dev` from the opened descriptor.
    pub live_dev: u64,
    /// Live `st_ino` from the opened descriptor.
    pub live_ino: u64,
    /// Live `st_mtime` in nanoseconds.
    pub current_mtime_ns: i64,
    /// Live `st_ctime` in nanoseconds.
    pub current_ctime_ns: i64,
    /// Live `st_size` in bytes.
    pub size_bytes: u64,
}

/// Reusable per-search live snippet reader (D-13, D-14, D-15, D-25).
///
/// Compiles [`Policy`] once, opens each repository root via `open_repo_root`
/// once, and reads/scans each unique `(repo_id, rel_path)` live from disk once
/// while serving multiple match windows within a single search invocation.
pub struct SnippetSession<'a> {
    config: &'a Config,
    policy: Policy,
    roots: HashMap<i64, OwnedFd>,
    files: HashMap<(i64, String), CachedLiveFile>,
}

struct CachedLiveFile {
    repo_name: String,
    text: String,
    starts: Vec<usize>,
    current_mtime_ns: i64,
    requested_mtime_ns: Option<i64>,
}

impl<'a> SnippetSession<'a> {
    /// Construct a new session with a single pre-compiled policy.
    pub fn new(config: &'a Config) -> Result<Self, SnippetError> {
        let policy = Policy::new(config)?;
        Ok(Self {
            config,
            policy,
            roots: HashMap::new(),
            files: HashMap::new(),
        })
    }

    /// Read a live snippet window using cached root descriptors and live-read
    /// file buffers within this session.
    pub fn read_snippet(
        &mut self,
        conn: &Connection,
        repo: &RepoRecord,
        rel_path: &str,
        start_line: usize,
        end_line: usize,
    ) -> Result<Snippet, SnippetError> {
        validate_range(start_line, end_line)?;

        let key = (repo.id, rel_path.to_owned());
        if !self.files.contains_key(&key) {
            let live = self.load_live_file(conn, repo, rel_path)?;
            self.files.insert(key.clone(), live);
        }

        let live = &self.files[&key];
        Ok(build_snippet_from_live(
            self.config,
            live,
            rel_path,
            start_line,
            end_line,
        ))
    }

    /// Convenience wrapper over [`read_verified_file`] using this session's
    /// pre-compiled policy. The session cache is deliberately not consulted:
    /// the GUI's `LiveFileWorker` owns bounded caching instead.
    pub fn read_verified_file(
        &self,
        repo: &RepoRecord,
        rel_path: &str,
    ) -> Result<VerifiedLiveFile, SnippetError> {
        read_verified_file(self.config, &self.policy, repo, rel_path)
    }

    fn load_live_file(
        &mut self,
        conn: &Connection,
        repo: &RepoRecord,
        rel_path: &str,
    ) -> Result<CachedLiveFile, SnippetError> {
        check_snippet_path(&self.policy, repo, rel_path)?;

        let root_fd = match self.roots.entry(repo.id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let (fd, _dev, _ino) = secure_fs::open_repo_root(
                    &repo.root_path,
                    Some((repo.root_dev as u64, repo.root_ino as u64)),
                )?;
                entry.insert(fd)
            }
        };
        read_and_scan_live_file(conn, self.config, repo, root_fd.as_fd(), rel_path)
    }
}

fn check_snippet_path(
    policy: &Policy,
    repo: &RepoRecord,
    rel_path: &str,
) -> Result<(), SnippetError> {
    if let Some(reason) = policy.check_rel_path(Path::new(rel_path)) {
        if reason == SkipReason::UnsafePath {
            return Err(SnippetError::PathExcluded {
                rel_path: rel_path.to_owned(),
                reason,
            });
        }
        return Err(SnippetError::SecretExcluded {
            repo: repo.name.clone(),
            rel_path: rel_path.to_owned(),
        });
    }
    Ok(())
}

/// Open, resolve, and read a live file through the shared D-13/D-14 jail and
/// size cap. Returns the complete resident byte buffer plus its `fstat`.
fn read_capped_live_bytes(
    root_fd: BorrowedFd<'_>,
    config: &Config,
    rel_path: &str,
) -> Result<(Vec<u8>, rustix::fs::Stat), SnippetError> {
    let (mut file, stat) = secure_fs::resolve_regular_file(root_fd, rel_path)?;

    let declared_size = u64::try_from(stat.st_size).unwrap_or(u64::MAX);
    if declared_size > config.max_file_size_bytes {
        return Err(SnippetError::FileTooLarge {
            rel_path: rel_path.to_owned(),
            max_file_size_bytes: config.max_file_size_bytes,
        });
    }

    let read_cap = config.max_file_size_bytes.saturating_add(1);
    let initial_capacity = usize::try_from(declared_size.min(read_cap))
        .unwrap_or(usize::MAX)
        .min(1024 * 1024);
    let mut bytes = Vec::with_capacity(initial_capacity);
    {
        let mut limited = (&mut file).take(read_cap);
        limited
            .read_to_end(&mut bytes)
            .map_err(|source| SnippetError::Io {
                path: rel_path.to_owned(),
                source,
            })?;
    }
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > config.max_file_size_bytes {
        return Err(SnippetError::FileTooLarge {
            rel_path: rel_path.to_owned(),
            max_file_size_bytes: config.max_file_size_bytes,
        });
    }

    Ok((bytes, stat))
}

fn read_and_scan_live_file(
    conn: &Connection,
    config: &Config,
    repo: &RepoRecord,
    root_fd: BorrowedFd<'_>,
    rel_path: &str,
) -> Result<CachedLiveFile, SnippetError> {
    let (bytes, stat) = read_capped_live_bytes(root_fd, config, rel_path)?;

    let text = String::from_utf8(bytes).map_err(|_| SnippetError::NonUtf8 {
        rel_path: rel_path.to_owned(),
    })?;

    // D-25: scan the entire live file before slicing or returning any bytes.
    if policy::content_secret_scan(&text) {
        return Err(SnippetError::SecretExcluded {
            repo: repo.name.clone(),
            rel_path: rel_path.to_owned(),
        });
    }

    let starts = line_starts(&text);
    let mut mtime_stmt =
        conn.prepare_cached("SELECT mtime_ns FROM files WHERE repo_id = ?1 AND rel_path = ?2")?;
    let requested_mtime_ns: Option<i64> = mtime_stmt
        .query_row(rusqlite::params![repo.id, rel_path], |row| row.get(0))
        .optional()?;
    let current_mtime_ns = stat_mtime_ns(&stat);

    Ok(CachedLiveFile {
        repo_name: repo.name.clone(),
        text,
        starts,
        current_mtime_ns,
        requested_mtime_ns,
    })
}

/// Read a complete live file for the GUI (D-03.1), returning no snippet clamp.
///
/// This reuses the exact `get_file_snippet` jail and live-read sequence
/// (`open_repo_root` pinned to `(root_dev, root_ino)` → `resolve_regular_file`
/// → capped read → whole-file `content_secret_scan`), plus three additive GUI
/// checks:
///
/// 1. `policy.is_extra_ignored(rel_path)` is evaluated separately **after**
///    `Policy::check_rel_path`. `check_rel_path` itself is not modified, and
///    CLI/MCP snippet semantics remain unchanged.
/// 2. The existing bounded-prefix [`policy::classify_bytes`] binary sniff runs
///    before UTF-8 decoding.
/// 3. An independent, mandatory **full-buffer** NUL scan runs over every
///    resident byte, closing the gap where a NUL after the classifier's
///    sniffed prefix would otherwise pass `String::from_utf8`.
///
/// No cache is retained across calls; the GUI's `LiveFileWorker` owns all
/// bounded caching.
pub fn read_verified_file(
    config: &Config,
    policy: &Policy,
    repo: &RepoRecord,
    rel_path: &str,
) -> Result<VerifiedLiveFile, SnippetError> {
    check_snippet_path(policy, repo, rel_path)?;
    if policy.is_extra_ignored(Path::new(rel_path)) {
        return Err(SnippetError::ExtraIgnored);
    }

    let (root_fd, _dev, _ino) = secure_fs::open_repo_root(
        &repo.root_path,
        Some((repo.root_dev as u64, repo.root_ino as u64)),
    )?;
    let (bytes, stat) = read_capped_live_bytes(root_fd.as_fd(), config, rel_path)?;

    // Mandatory full-buffer NUL scan: `0x00` is valid UTF-8, so a bounded
    // prefix sniff alone cannot guarantee NUL exclusion.
    if bytes.contains(&0u8) {
        return Err(SnippetError::Binary);
    }
    // Retain the existing bounded-prefix binary classifier for general
    // non-NUL binary formats (images, archives, ...). Both checks run before
    // any UTF-8 decoding is attempted.
    if policy::classify_bytes(&bytes) == ContentKind::Binary {
        return Err(SnippetError::Binary);
    }

    let content = String::from_utf8(bytes).map_err(|_| SnippetError::NonUtf8 {
        rel_path: rel_path.to_owned(),
    })?;

    // D-25: scan the entire live file before returning any bytes.
    if policy::content_secret_scan(&content) {
        return Err(SnippetError::SecretExcluded {
            repo: repo.name.clone(),
            rel_path: rel_path.to_owned(),
        });
    }

    let (live_dev, live_ino) = stat_dev_ino(&stat);
    Ok(VerifiedLiveFile {
        size_bytes: u64::try_from(stat.st_size).unwrap_or(u64::MAX),
        content,
        live_dev,
        live_ino,
        current_mtime_ns: stat_mtime_ns(&stat),
        current_ctime_ns: stat_ctime_ns(&stat),
    })
}

fn build_snippet_from_live(
    config: &Config,
    live: &CachedLiveFile,
    rel_path: &str,
    start_line: usize,
    end_line: usize,
) -> Snippet {
    let requested_start_line = start_line;
    let requested_end_line = end_line;
    let line_count = live.starts.len();
    let stale = live
        .requested_mtime_ns
        .is_some_and(|mtime| mtime != live.current_mtime_ns);

    let mut truncated = false;
    let mut notes: Vec<String> = Vec::new();

    let (start_line, end_line, mut lines) = slice_lines(
        &live.text,
        &live.starts,
        start_line,
        end_line,
        &mut truncated,
        &mut notes,
    );
    enforce_snippet_limits(config, &mut lines, &mut truncated, &mut notes);
    let content = lines.join("\n");

    Snippet {
        repo: live.repo_name.clone(),
        rel_path: rel_path.to_owned(),
        requested_start_line,
        requested_end_line,
        start_line,
        end_line,
        line_count,
        lines,
        content,
        current_mtime_ns: live.current_mtime_ns,
        requested_mtime_ns: live.requested_mtime_ns,
        stale,
        truncated,
        note: (!notes.is_empty()).then(|| notes.join("; ")),
    }
}

/// Read `start_line..=end_line` from the live file at `rel_path` inside `repo`.
///
/// The file is opened through the D-13 jail, read with the D-14 hard cap, and
/// checked against both D-15 and D-25 before any content is returned.
pub fn read_snippet(
    conn: &Connection,
    config: &Config,
    repo: &RepoRecord,
    rel_path: &str,
    start_line: usize,
    end_line: usize,
) -> Result<Snippet, SnippetError> {
    validate_range(start_line, end_line)?;

    let policy = Policy::new(config)?;
    check_snippet_path(&policy, repo, rel_path)?;

    let (root_fd, _dev, _ino) = secure_fs::open_repo_root(
        &repo.root_path,
        Some((repo.root_dev as u64, repo.root_ino as u64)),
    )?;
    let live = read_and_scan_live_file(conn, config, repo, root_fd.as_fd(), rel_path)?;
    Ok(build_snippet_from_live(
        config, &live, rel_path, start_line, end_line,
    ))
}

fn validate_range(start_line: usize, end_line: usize) -> Result<(), SnippetError> {
    if start_line == 0 || start_line > end_line {
        return Err(SnippetError::InvalidRange {
            start_line,
            end_line,
        });
    }
    Ok(())
}

/// Byte offsets of every line start, using SIMD newline scanning and chunker
/// trailing-newline semantics.
fn line_starts(text: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    if !text.is_empty() {
        starts.push(0);
        let bytes = text.as_bytes();
        let last_idx = bytes.len() - 1;
        for offset in memchr::memchr_iter(b'\n', bytes) {
            if offset < last_idx {
                starts.push(offset + 1);
            }
        }
    }
    starts
}

/// Clamp `start_line..=end_line` to file bounds and return the selected lines.
fn slice_lines(
    text: &str,
    starts: &[usize],
    requested_start: usize,
    requested_end: usize,
    truncated: &mut bool,
    notes: &mut Vec<String>,
) -> (usize, usize, Vec<String>) {
    if starts.is_empty() {
        *truncated = true;
        notes.push("file is empty".to_owned());
        return (0, 0, Vec::new());
    }

    let line_count = starts.len();
    let mut start = requested_start;
    let mut end = requested_end;

    if start > line_count {
        // Clamp a range that begins past EOF to the final line; the caller gets
        // the last line plus an explicit truncation note rather than an error.
        start = line_count;
        end = line_count;
        *truncated = true;
        notes.push(format!(
            "requested start line {requested_start} is past end of file (line {line_count})"
        ));
    } else if end > line_count {
        end = line_count;
        *truncated = true;
        notes.push(format!(
            "requested end line {requested_end} clamped to end of file (line {line_count})"
        ));
    }

    if start < 1 {
        start = 1;
        *truncated = true;
        notes.push("requested start line clamped to 1".to_owned());
    }

    let mut lines = Vec::with_capacity(end.saturating_sub(start).saturating_add(1));
    for line_number in start..=end {
        let offset = starts[line_number - 1];
        let line_end = starts.get(line_number).copied().unwrap_or(text.len());
        let mut line = &text[offset..line_end];
        if let Some(stripped) = line.strip_suffix('\n') {
            line = stripped;
        }
        lines.push(line.to_owned());
    }

    (start, end, lines)
}

/// Enforce `max_snippet_lines` and `max_snippet_bytes`, truncating on UTF-8
/// character boundaries and recording notes.
fn enforce_snippet_limits(
    config: &Config,
    lines: &mut Vec<String>,
    truncated: &mut bool,
    notes: &mut Vec<String>,
) {
    if lines.len() > config.max_snippet_lines {
        lines.truncate(config.max_snippet_lines);
        *truncated = true;
        notes.push(format!(
            "snippet truncated to max_snippet_lines ({})",
            config.max_snippet_lines
        ));
    }

    let max_bytes = config.max_snippet_bytes;
    let mut used = 0_usize;
    for index in 0..lines.len() {
        let separator = usize::from(index > 0);
        let line_len = lines[index].len();
        let next = used.saturating_add(separator).saturating_add(line_len);
        if next > max_bytes {
            let available = max_bytes.saturating_sub(used.saturating_add(separator));
            let mut cut = line_len.min(available);
            let line = lines[index].clone();
            while cut > 0 && !line.is_char_boundary(cut) {
                cut -= 1;
            }
            lines[index].truncate(cut);
            lines.truncate(index + usize::from(cut > 0));
            *truncated = true;
            notes.push(format!(
                "snippet truncated to max_snippet_bytes ({max_bytes})"
            ));
            return;
        }
        used = next;
    }
}

fn stat_mtime_ns(stat: &rustix::fs::Stat) -> i64 {
    // `st_mtime`/`st_mtime_nsec` are signed 64-bit on the supported platforms;
    // the casts also cover the 32-bit Linux fallback layout.
    #[allow(clippy::unnecessary_cast)]
    let seconds = stat.st_mtime as i64;
    #[allow(clippy::unnecessary_cast)]
    let nanos = stat.st_mtime_nsec as i64;
    seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
}

fn stat_ctime_ns(stat: &rustix::fs::Stat) -> i64 {
    #[allow(clippy::unnecessary_cast)]
    let seconds = stat.st_ctime as i64;
    #[allow(clippy::unnecessary_cast)]
    let nanos = stat.st_ctime_nsec as i64;
    seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
}

fn stat_dev_ino(stat: &rustix::fs::Stat) -> (u64, u64) {
    // `st_dev`/`st_ino` are `u64` on Linux and signed on macOS.
    #[allow(clippy::unnecessary_cast)]
    {
        (stat.st_dev as u64, stat.st_ino as u64)
    }
}

/// Find a registered repository by name or canonical root path.
///
/// This mirrors `repo::remove`'s identity rules so MCP can resolve the `repo`
/// argument passed to `get_file_snippet` without duplicating SQL.
pub fn find_repo(conn: &Connection, target: &str) -> Result<Option<RepoRecord>, SnippetError> {
    if let Some(record) = query_repo(conn, target)? {
        return Ok(Some(record));
    }

    let path = PathBuf::from(target);
    if let Ok(canonical) = std::fs::canonicalize(&path) {
        if let Some(record) = query_repo(conn, &canonical.to_string_lossy())? {
            return Ok(Some(record));
        }
    }

    Ok(None)
}

fn query_repo(conn: &Connection, target: &str) -> Result<Option<RepoRecord>, SnippetError> {
    let sql = "SELECT id, name, root_path, root_dev, root_ino, created_at, \
               last_indexed_at, last_index_status, file_count, chunk_count \
               FROM repos WHERE name = ?1 OR root_path = ?1";
    Ok(conn
        .query_row(sql, [target], |row| {
            Ok(RepoRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                root_path: PathBuf::from(row.get::<_, String>(2)?),
                root_dev: row.get(3)?,
                root_ino: row.get(4)?,
                created_at: row.get(5)?,
                last_indexed_at: row.get(6)?,
                last_index_status: row.get(7)?,
                file_count: row.get(8)?,
                chunk_count: row.get(9)?,
            })
        })
        .optional()?)
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        fs,
        os::unix::fs::{symlink, MetadataExt},
        path::Path,
    };

    use rusqlite::params;

    use super::*;
    use crate::{
        config::Config,
        db::{test_support::TestDir, Db},
        repo,
    };

    struct Fixture {
        _dir: TestDir,
        db: Db,
        repo: RepoRecord,
    }

    impl Fixture {
        fn new(files: &[(&str, &str)]) -> Self {
            let dir = TestDir::new();
            let root = dir.path().join("repo");
            fs::create_dir_all(&root).expect("create repo root");
            for (rel_path, contents) in files {
                write(&root, rel_path, contents);
            }

            let mut db = Db::initialize(&dir.path().join("data")).expect("initialize database");
            let repo = repo::add_repo(db.conn_mut(), &root, Some("repo"))
                .expect("register fixture repository");
            Self {
                _dir: dir,
                db,
                repo,
            }
        }

        fn read(
            &self,
            config: &Config,
            rel_path: &str,
            start_line: usize,
            end_line: usize,
        ) -> Result<Snippet, SnippetError> {
            read_snippet(
                self.db.conn(),
                config,
                &self.repo,
                rel_path,
                start_line,
                end_line,
            )
        }
    }

    fn write(root: &Path, rel_path: &str, contents: &str) {
        let path = root.join(rel_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture directory");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    #[test]
    fn reads_live_lines_with_mtime_and_stale_flag() {
        let fixture = Fixture::new(&[("src/main.rs", "line one\nline two\nline three\n")]);
        let config = Config::default();

        let snippet = fixture
            .read(&config, "src/main.rs", 1, 2)
            .expect("read snippet");
        assert_eq!(snippet.repo, "repo");
        assert_eq!(snippet.rel_path, "src/main.rs");
        assert_eq!(snippet.requested_start_line, 1);
        assert_eq!(snippet.requested_end_line, 2);
        assert_eq!(snippet.start_line, 1);
        assert_eq!(snippet.end_line, 2);
        assert_eq!(snippet.line_count, 3);
        assert_eq!(snippet.lines, vec!["line one", "line two"]);
        assert_eq!(snippet.content, "line one\nline two");
        assert!(snippet.current_mtime_ns > 0);
        assert_eq!(snippet.requested_mtime_ns, None);
        assert!(!snippet.stale);
        assert!(!snippet.truncated);

        // D-14: snippets always reflect the current disk contents.
        write(
            fixture.repo.root_path.as_path(),
            "src/main.rs",
            "updated first line\nupdated second line\n",
        );
        let live = fixture
            .read(&config, "src/main.rs", 1, 1)
            .expect("read updated snippet");
        assert_eq!(live.content, "updated first line");

        fixture
            .db
            .conn()
            .execute(
                "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
                 VALUES (?1, 'src/main.rs', 'rs', 0, 0, 10, ?2, 3)",
                params![fixture.repo.id, vec![0_u8; 32]],
            )
            .expect("insert indexed mtime row");
        let stale = fixture
            .read(&config, "src/main.rs", 1, 1)
            .expect("read stale snippet");
        assert_eq!(stale.requested_mtime_ns, Some(0));
        assert!(stale.stale);
    }

    #[test]
    fn rejects_secret_paths_and_live_content_secrets_before_returning_bytes() {
        let fixture = Fixture::new(&[
            ("auth.json", "{\"ok\": true}\n"),
            (".env", "NORMAL=value\n"),
            (
                "src/guarded.rs",
                "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
            ),
            (
                "src/key.rs",
                "-----BEGIN OPENSSH PRIVATE KEY-----\nbody\n-----END OPENSSH PRIVATE KEY-----\n",
            ),
            ("src/plain.rs", "fn main() {}\n"),
            ("target/generated.rs", "fn generated() {}\n"),
        ]);
        let config = Config::default();

        for rel_path in [".env", "auth.json"] {
            let error = fixture
                .read(&config, rel_path, 1, 1)
                .expect_err("secret path must be rejected");
            assert!(
                matches!(error, SnippetError::SecretExcluded { .. }),
                "{rel_path} returned unexpected error: {error:?}"
            );
            assert_eq!(error.code(), "secret_excluded");
        }

        let error = fixture
            .read(&config, "target/generated.rs", 1, 1)
            .expect_err("mandatory directory must be rejected");
        assert!(
            matches!(error, SnippetError::SecretExcluded { .. }),
            "unexpected error: {error:?}"
        );

        for rel_path in ["src/guarded.rs", "src/key.rs"] {
            let error = fixture
                .read(&config, rel_path, 1, 1)
                .expect_err("content secret must be rejected");
            assert!(
                matches!(error, SnippetError::SecretExcluded { .. }),
                "{rel_path} returned unexpected error: {error:?}"
            );
            assert_eq!(error.code(), "secret_excluded");
        }

        assert_eq!(
            fixture
                .read(&config, "src/plain.rs", 1, 1)
                .expect("ordinary file")
                .content,
            "fn main() {}"
        );
    }

    #[test]
    fn rejects_traversal_symlinks_and_non_regular_targets() {
        let fixture = Fixture::new(&[("real.txt", "inside\n"), ("sub/nested.txt", "nested\n")]);
        let config = Config::default();
        let root = fixture.repo.root_path.as_path();
        symlink(root.join("real.txt"), root.join("link.txt")).expect("create symlink");

        for rel_path in ["../outside.txt", "../../etc/passwd", "/etc/passwd"] {
            let error = fixture
                .read(&config, rel_path, 1, 1)
                .expect_err("unsafe path must be rejected");
            assert!(
                matches!(
                    error,
                    SnippetError::PathExcluded {
                        reason: SkipReason::UnsafePath,
                        ..
                    }
                ),
                "{rel_path} returned unexpected error: {error:?}"
            );
        }

        let error = fixture
            .read(&config, "link.txt", 1, 1)
            .expect_err("symlink must be rejected");
        assert!(
            matches!(error, SnippetError::Jail(JailError::SymlinkRejected { .. })),
            "unexpected error: {error:?}"
        );

        let error = fixture
            .read(&config, "sub", 1, 1)
            .expect_err("directory must be rejected");
        assert!(
            matches!(error, SnippetError::Jail(JailError::NotRegularFile { .. })),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn enforces_size_cap_and_clamps_ranges_with_notes() {
        let fixture = Fixture::new(&[("src/three.txt", "one\ntwo\nthree\n"), ("empty.txt", "")]);
        let config = Config::default();

        let small = Config {
            max_file_size_bytes: 8,
            ..Config::default()
        };
        let error = fixture
            .read(&small, "src/three.txt", 1, 1)
            .expect_err("oversized file must be rejected");
        assert!(matches!(error, SnippetError::FileTooLarge { .. }));
        assert_eq!(error.code(), "file_too_large");

        assert!(matches!(
            fixture
                .read(&config, "src/three.txt", 3, 2)
                .expect_err("inverted range"),
            SnippetError::InvalidRange {
                start_line: 3,
                end_line: 2
            }
        ));
        assert!(matches!(
            fixture
                .read(&config, "src/three.txt", 0, 1)
                .expect_err("0 line number"),
            SnippetError::InvalidRange {
                start_line: 0,
                end_line: 1
            }
        ));

        let clamped = fixture
            .read(&config, "src/three.txt", 2, 99)
            .expect("end beyond EOF is clamped");
        assert_eq!(clamped.start_line, 2);
        assert_eq!(clamped.end_line, 3);
        assert_eq!(clamped.lines, vec!["two", "three"]);
        assert!(clamped.truncated);
        assert!(clamped
            .note
            .as_deref()
            .is_some_and(|note| note.contains("clamped")));

        let past_eof = fixture
            .read(&config, "src/three.txt", 99, 100)
            .expect("start beyond EOF is clamped");
        assert_eq!(past_eof.start_line, 3);
        assert_eq!(past_eof.end_line, 3);
        assert_eq!(past_eof.lines, vec!["three"]);
        assert!(past_eof.truncated);
        assert!(past_eof
            .note
            .as_deref()
            .is_some_and(|note| note.contains("past end")));

        let empty = fixture
            .read(&config, "empty.txt", 1, 1)
            .expect("empty file");
        assert_eq!(
            (empty.start_line, empty.end_line, empty.line_count),
            (0, 0, 0)
        );
        assert!(empty.lines.is_empty());
        assert!(empty.truncated);
        assert!(empty
            .note
            .as_deref()
            .is_some_and(|note| note.contains("empty")));
    }

    #[test]
    fn enforces_snippet_line_and_byte_limits_on_utf8_boundaries() {
        let fixture = Fixture::new(&[
            (
                "src/many.txt",
                "line one\nline two\nline three\nline four\n",
            ),
            ("src/wide.txt", "ééé\nnext\n"),
        ]);

        let line_limited = Config {
            max_snippet_lines: 2,
            ..Config::default()
        };
        let snippet = fixture
            .read(&line_limited, "src/many.txt", 1, 4)
            .expect("line-limited snippet");
        assert_eq!(snippet.lines, vec!["line one", "line two"]);
        assert!(snippet.truncated);
        assert!(snippet
            .note
            .as_deref()
            .is_some_and(|note| note.contains("max_snippet_lines")));

        let byte_limited = Config {
            max_snippet_bytes: 4,
            ..Config::default()
        };
        let snippet = fixture
            .read(&byte_limited, "src/wide.txt", 1, 2)
            .expect("byte-limited snippet");
        assert_eq!(snippet.lines, vec!["éé"]);
        assert_eq!(snippet.content, "éé");
        assert!(snippet.truncated);
        assert!(snippet
            .note
            .as_deref()
            .is_some_and(|note| note.contains("max_snippet_bytes")));
        assert!(snippet.content.len() <= 4);
    }

    #[test]
    fn find_repo_resolves_name_and_canonical_path() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);

        let by_name = find_repo(fixture.db.conn(), "repo")
            .expect("lookup by name")
            .expect("repo exists");
        assert_eq!(by_name.id, fixture.repo.id);

        let root_text = fixture.repo.root_path.to_string_lossy().into_owned();
        let by_path = find_repo(fixture.db.conn(), &root_text)
            .expect("lookup by path")
            .expect("repo exists");
        assert_eq!(by_path.id, fixture.repo.id);

        assert!(find_repo(fixture.db.conn(), "missing")
            .expect("lookup missing")
            .is_none());
    }

    #[test]
    fn snippet_serializes_for_mcp_consumers() {
        let fixture = Fixture::new(&[("src/main.rs", "alpha\nbeta\n")]);
        let snippet = fixture
            .read(&Config::default(), "src/main.rs", 1, 2)
            .expect("read snippet");
        let json = serde_json::to_value(&snippet).expect("serialize snippet");
        assert_eq!(json["repo"], "repo");
        assert_eq!(json["rel_path"], "src/main.rs");
        assert_eq!(json["content"], "alpha\nbeta");
        assert_eq!(json["requested_mtime_ns"], serde_json::Value::Null);
        assert_eq!(json["stale"], false);
    }

    #[test]
    fn verified_live_file_returns_full_content_and_live_identity() {
        let body: String = (1..=300)
            .map(|line| format!("line {line:03} with some content"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let fixture = Fixture::new(&[("src/big.txt", &body)]);
        let config = Config::default();
        let policy = Policy::new(&config).expect("compile policy");

        let verified = read_verified_file(&config, &policy, &fixture.repo, "src/big.txt")
            .expect("read verified file");

        // No 200-line/64 KiB snippet clamp: the full file comes back.
        assert_eq!(verified.content, body);
        assert_eq!(verified.size_bytes, u64::try_from(body.len()).expect("len"));
        let metadata =
            fs::metadata(fixture.repo.root_path.join("src/big.txt")).expect("fixture metadata");
        assert_eq!(verified.live_dev, metadata.dev());
        assert_eq!(verified.live_ino, metadata.ino());
        assert_eq!(
            verified.current_mtime_ns,
            metadata.mtime().saturating_mul(1_000_000_000) + metadata.mtime_nsec()
        );
        assert_eq!(
            verified.current_ctime_ns,
            metadata.ctime().saturating_mul(1_000_000_000) + metadata.ctime_nsec()
        );

        let session = SnippetSession::new(&config).expect("session");
        assert_eq!(
            session
                .read_verified_file(&fixture.repo, "src/big.txt")
                .expect("session wrapper"),
            verified
        );
    }

    #[test]
    fn verified_live_file_rejects_extra_ignored_paths_before_reading() {
        let fixture = Fixture::new(&[("src/keep.rs", "fn main() {}\n")]);
        let config = Config {
            extra_ignore_globs: vec!["*.log".to_owned(), "generated/**".to_owned()],
            ..Config::default()
        };
        let policy = Policy::new(&config).expect("compile policy");

        // The path does not even exist: the extra-ignore check must run before
        // any filesystem read.
        for rel_path in ["missing.log", "generated/missing.rs"] {
            let error = read_verified_file(&config, &policy, &fixture.repo, rel_path)
                .expect_err("extra-ignored path must be rejected");
            assert!(
                matches!(error, SnippetError::ExtraIgnored),
                "{rel_path} returned unexpected error: {error:?}"
            );
            assert_eq!(error.code(), "extra_ignored");
        }
    }

    #[test]
    fn verified_live_file_rejects_nul_anywhere_and_binary_prefixes() {
        let fixture = Fixture::new(&[("src/plain.rs", "fn main() {}\n")]);
        let config = Config::default();
        let policy = Policy::new(&config).expect("compile policy");
        let root = fixture.repo.root_path.as_path();

        let mut nul_after_sniff = vec![b'a'; policy::BINARY_SNIFF_BYTES + 512];
        nul_after_sniff[policy::BINARY_SNIFF_BYTES + 1] = 0;
        // Prove the full-buffer scan is the check that catches this case: the
        // bounded-prefix classifier alone sees nothing.
        assert_eq!(policy::classify_bytes(&nul_after_sniff), ContentKind::Text);
        fs::write(root.join("nul-after.txt"), &nul_after_sniff).expect("write NUL fixture");

        let mut nul_inside_sniff = b"plain prefix".to_vec();
        nul_inside_sniff.push(0);
        nul_inside_sniff.extend_from_slice(b"suffix");
        fs::write(root.join("nul-inside.txt"), &nul_inside_sniff).expect("write NUL fixture");

        for rel_path in ["nul-after.txt", "nul-inside.txt"] {
            let error = read_verified_file(&config, &policy, &fixture.repo, rel_path)
                .expect_err("NUL-bearing content must be rejected as binary");
            assert!(
                matches!(error, SnippetError::Binary),
                "{rel_path} returned unexpected error: {error:?}"
            );
            assert_eq!(error.code(), "binary");
        }

        // No NUL, but invalid UTF-8: the full-buffer NUL scan passes and the
        // decode failure maps to NonUtf8, not Binary.
        fs::write(root.join("latin1.txt"), [b'c', b'a', b'f', 0xe9])
            .expect("write invalid UTF-8 fixture");
        let error = read_verified_file(&config, &policy, &fixture.repo, "latin1.txt")
            .expect_err("invalid UTF-8 must be rejected");
        assert!(
            matches!(error, SnippetError::NonUtf8 { .. }),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.code(), "non_utf8");

        assert_eq!(
            read_verified_file(&config, &policy, &fixture.repo, "src/plain.rs")
                .expect("clean file")
                .content,
            "fn main() {}\n"
        );
    }

    #[test]
    fn verified_live_file_applies_the_existing_jail_and_policy() {
        let fixture = Fixture::new(&[
            ("real.txt", "inside\n"),
            (".env", "VALUE=1\n"),
            (
                "src/secret.rs",
                "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
            ),
            ("target/generated.rs", "fn generated() {}\n"),
        ]);
        let config = Config::default();
        let policy = Policy::new(&config).expect("compile policy");
        let root = fixture.repo.root_path.as_path();
        symlink(root.join("real.txt"), root.join("link.txt")).expect("create symlink");

        for rel_path in ["../outside.txt", "/etc/passwd"] {
            let error = read_verified_file(&config, &policy, &fixture.repo, rel_path)
                .expect_err("unsafe path must be rejected");
            assert!(
                matches!(
                    error,
                    SnippetError::PathExcluded {
                        reason: SkipReason::UnsafePath,
                        ..
                    }
                ),
                "{rel_path} returned unexpected error: {error:?}"
            );
        }

        let error = read_verified_file(&config, &policy, &fixture.repo, "link.txt")
            .expect_err("symlink must be rejected");
        assert!(matches!(
            error,
            SnippetError::Jail(JailError::SymlinkRejected { .. })
        ));

        let error = read_verified_file(&config, &policy, &fixture.repo, ".env")
            .expect_err("secret path must be rejected");
        assert!(matches!(error, SnippetError::SecretExcluded { .. }));

        let error = read_verified_file(&config, &policy, &fixture.repo, "target/generated.rs")
            .expect_err("mandatory excluded directory must be rejected");
        assert!(matches!(error, SnippetError::SecretExcluded { .. }));

        let error = read_verified_file(&config, &policy, &fixture.repo, "src/secret.rs")
            .expect_err("content secret must be rejected");
        assert!(matches!(error, SnippetError::SecretExcluded { .. }));

        let small = Config {
            max_file_size_bytes: 4,
            ..Config::default()
        };
        let small_policy = Policy::new(&small).expect("compile policy");
        let error = read_verified_file(&small, &small_policy, &fixture.repo, "real.txt")
            .expect_err("oversized file must be rejected");
        assert!(matches!(error, SnippetError::FileTooLarge { .. }));
    }
}
