#![forbid(unsafe_code)]

//! S-10 acceptance tests for literal and regex search (FT-38/39/40/41/65).
//!
//! The module lives at `search::literal_regex` so the story's verification
//! command (`cargo test search::literal_regex`) runs this exact suite.

use rusqlite::{params, Connection};

use super::literal::{search_literal, LiteralSearchRequest};
use super::regex_search::{search_regex, RegexSearchRequest};
use super::SearchError;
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

fn literal(db: &Db, request: LiteralSearchRequest) -> super::SearchResponse {
    search_literal(db.conn(), &request).expect("literal search")
}

fn regex(db: &Db, request: RegexSearchRequest) -> super::SearchResponse {
    search_regex(db.conn(), &request).expect("regex search")
}

#[test]
fn literal_acceptance_symbols_and_case_folding() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    let text = "foo_bar\nResult<\n::new(\nFOO_BAR\n";
    insert_file(conn, repo, "src/symbols.rs", "rs", text);

    for needle in ["foo_bar", "Result<", "::new("] {
        let response = literal(&db, LiteralSearchRequest::new(needle));
        assert_eq!(response.hits.len(), 1, "needle {needle:?}");
        assert_eq!(
            response.hits[0].byte_offset,
            text.find(needle).expect("needle")
        );
    }

    assert_eq!(
        literal(&db, LiteralSearchRequest::new("foo_bar")).hits[0].line,
        1
    );
    assert!(literal(&db, LiteralSearchRequest::new("Foo_Bar"))
        .hits
        .is_empty());
    assert_eq!(
        literal(
            &db,
            LiteralSearchRequest::new("Foo_Bar").with_ignore_case(true)
        )
        .hits
        .len(),
        2
    );
}

#[test]
fn literal_multiline_straddles_lines_99_to_103_with_exact_lines() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let mut lines = numbered_file(220);
    lines[99] = "alpha_start".to_owned();
    lines[100] = "middle_line".to_owned();
    lines[101] = "beta_end".to_owned();
    let text = text_of(&lines);
    insert_file(conn, repo, "src/boundary.rs", "rs", &text);

    let needle = "alpha_start\nmiddle_line\nbeta_end";
    let response = literal(&db, LiteralSearchRequest::new(needle));
    assert_eq!(response.hits.len(), 1, "zero duplicate hits");
    let hit = &response.hits[0];
    assert_eq!(hit.line, 100);
    assert_eq!(hit.end_line, 102);
    assert_eq!(hit.column, 1);
    assert_eq!(hit.byte_offset, text.find(needle).expect("needle"));
    assert_eq!(hit.end_line - hit.line + 1, 3);
}

#[test]
fn regex_multiline_straddles_lines_99_to_103_with_exact_lines() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let mut lines = numbered_file(220);
    lines[98] = "// before".to_owned();
    lines[99] = "fn boundary_a() {}".to_owned();
    lines[100] = "let middle = 1;".to_owned();
    lines[101] = "let other = 2;".to_owned();
    lines[102] = "boundary_b".to_owned();
    let text = text_of(&lines);
    insert_file(conn, repo, "src/regex_boundary.rs", "rs", &text);

    let response = regex(
        &db,
        RegexSearchRequest::new(r"fn boundary_a[\s\S]{0,80}boundary_b"),
    );
    assert_eq!(response.hits.len(), 1, "zero duplicate hits");
    let hit = &response.hits[0];
    assert_eq!(hit.line, 100);
    assert_eq!(hit.end_line, 103);
    assert_eq!(hit.column, 1);
    assert_eq!(
        hit.byte_offset,
        text.find("fn boundary_a").expect("boundary start")
    );

    // A bounded span inside the 8-line overlap is discovered directly.
    let mut overlap_lines = numbered_file(220);
    overlap_lines[99] = "boundary_a".to_owned();
    overlap_lines[100] = "xyz".to_owned();
    overlap_lines[101] = "boundary_b".to_owned();
    let overlap_text = text_of(&overlap_lines);
    insert_file(conn, repo, "src/regex_overlap.rs", "rs", &overlap_text);
    let overlap = regex(
        &db,
        RegexSearchRequest::new(r"boundary_a[\s\S]{0,8}boundary_b"),
    );
    assert_eq!(overlap.hits.len(), 1);
    assert_eq!(overlap.hits[0].rel_path, "src/regex_overlap.rs");
    assert_eq!(overlap.hits[0].line, 100);
    assert_eq!(overlap.hits[0].end_line, 102);
}

#[test]
fn literal_and_bounded_regex_cross_a_32k_single_line_split() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let mut literal_text = "x".repeat(32_760);
    literal_text.push_str("split_needle");
    literal_text.push_str(&"y".repeat(30_000));
    insert_file(conn, repo, "src/minified.js", "js", &literal_text);

    let response = literal(&db, LiteralSearchRequest::new("split_needle"));
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].byte_offset, 32_760);
    assert_eq!(response.hits[0].line, 1);
    assert_eq!(response.hits[0].column, 32_761);
    assert_eq!(response.hits[0].chunk_seq, 0);

    let mut regex_text = "x".repeat(32_760);
    regex_text.push_str("split_abcdefghijkl_needle");
    regex_text.push_str(&"y".repeat(30_000));
    insert_file(conn, repo, "src/minified_regex.js", "js", &regex_text);

    let response = regex(&db, RegexSearchRequest::new(r"split_[a-z]{12}_needle"));
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].rel_path, "src/minified_regex.js");
    assert_eq!(response.hits[0].byte_offset, 32_760);
    assert_eq!(response.hits[0].line, 1);
    assert_eq!(response.hits[0].column, 32_761);
}

#[test]
fn long_literal_and_regex_use_lossless_reassembly() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let needle = "L".repeat(5000);
    let mut literal_text = "x".repeat(32_000);
    literal_text.push_str(&needle);
    literal_text.push_str(&"z".repeat(10_000));
    insert_file(conn, repo, "src/long_literal.js", "js", &literal_text);

    let response = literal(&db, LiteralSearchRequest::new(needle));
    assert!(!response.truncated);
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].byte_offset, 32_000);
    assert_eq!(response.hits[0].match_byte_len, 5000);
    assert_eq!(response.hits[0].line, 1);
    assert_eq!(response.hits[0].column, 32_001);

    let mut regex_text = "x".repeat(32_000);
    regex_text.push_str(&"R".repeat(5000));
    regex_text.push_str(&"z".repeat(10_000));
    insert_file(conn, repo, "src/long_regex.js", "js", &regex_text);

    let response = regex(&db, RegexSearchRequest::new("R{5000}"));
    assert!(!response.truncated);
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].byte_offset, 32_000);
    assert_eq!(response.hits[0].match_byte_len, 5000);
}

#[test]
fn long_multiline_literal_uses_reassembly_and_reports_budget_truncation() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let mut lines = numbered_file(220);
    let needle_lines: Vec<String> = (95..=110)
        .map(|line| format!("reassembly_{line}"))
        .collect();
    for (offset, line) in (95..=110).enumerate() {
        lines[offset + 94] = format!("reassembly_{line}");
    }
    let text = text_of(&lines);
    insert_file(conn, repo, "src/long_multiline.rs", "rs", &text);
    let needle = needle_lines.join("\n");

    let response = literal(&db, LiteralSearchRequest::new(&needle));
    assert!(!response.truncated);
    assert_eq!(response.hits.len(), 1);
    assert_eq!(response.hits[0].line, 95);
    assert_eq!(response.hits[0].end_line, 110);

    let truncated = literal(
        &db,
        LiteralSearchRequest::new(needle).with_max_fallback_scan_bytes(16),
    );
    assert!(truncated.truncated);
    assert!(truncated.hits.is_empty());
    assert!(truncated.warning.is_some());
}

#[test]
fn short_literal_bounded_scan_and_allow_broad() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    insert_file(
        conn,
        repo,
        "src/short.txt",
        "txt",
        &format!("ab{}", "x".repeat(200)),
    );

    let found = literal(&db, LiteralSearchRequest::new("ab"));
    assert_eq!(found.hits.len(), 1);
    assert_eq!(found.hits[0].byte_offset, 0);

    let truncated = literal(
        &db,
        LiteralSearchRequest::new("ab").with_max_fallback_scan_bytes(32),
    );
    assert!(truncated.truncated);
    assert!(truncated.hits.is_empty());
    assert!(truncated.warning.is_some());

    let broad = literal(
        &db,
        LiteralSearchRequest::new("ab")
            .with_max_fallback_scan_bytes(32)
            .with_allow_broad(true),
    );
    assert!(!broad.truncated);
    assert_eq!(broad.hits.len(), 1);
}

#[test]
fn literal_free_regex_is_never_silently_incomplete() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    insert_file(conn, repo, "src/digits.txt", "txt", "123");

    let found = regex(&db, RegexSearchRequest::new(r"^\s*\d+$"));
    assert_eq!(found.hits.len(), 1);
    assert_eq!(found.hits[0].line, 1);
    assert_eq!(found.hits[0].column, 1);

    let truncated = regex(
        &db,
        RegexSearchRequest::new(r"^\s*\d+$").with_max_fallback_scan_bytes(1),
    );
    assert!(truncated.truncated);
    assert!(truncated.hits.is_empty());
    assert!(truncated.warning.is_some());

    let broad = regex(
        &db,
        RegexSearchRequest::new(r"^\s*\d+$")
            .with_max_fallback_scan_bytes(1)
            .with_allow_broad(true),
    );
    assert!(!broad.truncated);
    assert_eq!(broad.hits.len(), 1);
}

#[test]
fn redos_shaped_and_oversized_patterns_stay_bounded_and_never_panic() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    insert_file(conn, repo, "src/redos.txt", "txt", &"a".repeat(100_000));

    let response = regex(&db, RegexSearchRequest::new(r"(a+)+$").with_limit(1));
    assert_eq!(response.hits.len(), 1);

    // The 64 KiB finite-span resource bound rejects it before compilation or
    // scanning, so there is no panic, hang, or multi-minute automaton walk.
    match search_regex(
        db.conn(),
        &RegexSearchRequest::new("a{100000}").with_limit(1),
    ) {
        Ok(response) => assert!(response.hits.len() <= 1),
        Err(SearchError::InvalidRegex { reason, .. }) => {
            assert!(reason.contains("resource bound"), "reason: {reason}");
        }
        Err(other) => panic!("unexpected error for oversized pattern: {other}"),
    }
}

#[test]
fn later_chunk_match_has_exact_global_offset_and_column() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");

    let mut lines = numbered_file(220);
    lines[149] = "prefix later_chunk_needle".to_owned();
    let text = text_of(&lines);
    insert_file(conn, repo, "src/later.rs", "rs", &text);

    let needle = "later_chunk_needle";
    let response = literal(&db, LiteralSearchRequest::new(needle));
    assert_eq!(response.hits.len(), 1);
    let hit = &response.hits[0];
    assert_eq!(hit.line, 150);
    assert_eq!(hit.column, 8);
    assert_eq!(hit.byte_offset, text.find(needle).expect("needle"));
    assert!(hit.chunk_seq >= 1, "match must be owned by a later chunk");

    let (chunk_start, primary_byte_len): (i64, i64) = conn
        .query_row(
            "SELECT start_byte, primary_byte_len FROM chunks WHERE id = ?1",
            [hit.chunk_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("chunk ownership row");
    assert!(hit.local_byte_offset < primary_byte_len as usize);
    assert_eq!(
        hit.byte_offset,
        chunk_start as usize + hit.local_byte_offset
    );
}

#[test]
fn regex_alternation_across_files_is_complete() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    insert_file(conn, repo, "src/foo.rs", "rs", "foo_baz here\n");
    insert_file(conn, repo, "src/bar.rs", "rs", "bar_baz there\n");
    insert_file(conn, repo, "src/none.rs", "rs", "nothing\n");

    let response = regex(&db, RegexSearchRequest::new("(foo|bar)_baz"));
    assert!(!response.truncated);
    assert_eq!(response.hits.len(), 2);
    let mut paths: Vec<&str> = response
        .hits
        .iter()
        .map(|hit| hit.rel_path.as_str())
        .collect();
    paths.sort_unstable();
    assert_eq!(paths, vec!["src/bar.rs", "src/foo.rs"]);
}

#[test]
fn zero_results_and_empty_queries_are_valid_empty_responses() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo = insert_repo(conn, "repo");
    insert_file(conn, repo, "src/lib.rs", "rs", "hello world\n");

    let literal_miss = literal(&db, LiteralSearchRequest::new("absent_needle"));
    assert!(literal_miss.hits.is_empty());
    assert!(!literal_miss.truncated);

    let regex_miss = regex(&db, RegexSearchRequest::new("absent_[0-9]+"));
    assert!(regex_miss.hits.is_empty());
    assert!(!regex_miss.truncated);

    assert!(literal(&db, LiteralSearchRequest::new("")).hits.is_empty());
    let empty_regex = regex(&db, RegexSearchRequest::new(""));
    assert!(!empty_regex.truncated);
    assert!(
        !empty_regex.hits.is_empty(),
        "empty regex matches everywhere"
    );
}

#[test]
fn literal_and_regex_filters_never_broaden_results() {
    let dir = TestDir::new();
    let db = Db::initialize(dir.path()).expect("initialize");
    let conn = db.conn();
    let repo_a = insert_repo(conn, "a");
    let repo_b = insert_repo(conn, "b");
    insert_file(conn, repo_a, "src/a.rs", "rs", "needle_a\n");
    insert_file(conn, repo_b, "src/b.rs", "rs", "needle_b\n");

    let literal_filtered = literal(
        &db,
        LiteralSearchRequest::new("needle_")
            .with_repo_id(repo_a)
            .with_ext("rs"),
    );
    assert_eq!(literal_filtered.hits.len(), 1);
    assert_eq!(literal_filtered.hits[0].repo_id, repo_a);

    let regex_filtered = regex(
        &db,
        RegexSearchRequest::new("needle_.")
            .with_repo_id(repo_b)
            .with_ext("rs"),
    );
    assert_eq!(regex_filtered.hits.len(), 1);
    assert_eq!(regex_filtered.hits[0].repo_id, repo_b);

    assert!(literal(
        &db,
        LiteralSearchRequest::new("needle_")
            .with_repo_id(repo_a)
            .with_ext("txt")
    )
    .hits
    .is_empty());

    // FTS column-qualifier-shaped strings are plain literal/regex text.
    assert!(literal(&db, LiteralSearchRequest::new("repo_id:1"))
        .hits
        .is_empty());
    assert!(regex(&db, RegexSearchRequest::new("ext:rs"))
        .hits
        .is_empty());
}
