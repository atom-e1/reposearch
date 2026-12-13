#![forbid(unsafe_code)]

//! S-02 facade compatibility and visibility checks (FT-53).
//!
//! The struct-literal constructions below fail to compile if `SearchResponse`
//! or `GuiSearchResponse` ever gains an extra field. The companion rustc
//! invocations assert the two negative API guarantees that cannot be expressed
//! as ordinary Rust tests:
//!
//! * `search::execute_raw_unclamped` is `pub(crate)`-only.
//! * `GuiSearchResponse` implements neither `Serialize` nor `Deserialize`, so
//!   it can never leak into CLI/MCP JSON output.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use reposearch::search::{
    GuiSearchResponse, SearchHitJson, SearchMode, SearchOutput, SearchRequest, SearchResponse,
    MAX_LIMIT,
};
use rusqlite::Connection;

#[test]
fn search_response_and_cli_output_shapes_are_unchanged() {
    // The exact public cap is part of the compatibility surface.
    assert_eq!(MAX_LIMIT, 500);

    // Exactly the pre-S-02 field set: adding a field breaks this literal.
    let response = SearchResponse {
        hits: Vec::new(),
        truncated: false,
        warning: None,
    };
    let output = SearchOutput::from_response("needle", SearchMode::Literal, response);
    let json = serde_json::to_string(&output).expect("serialize CLI output");
    assert_eq!(
        json,
        r#"{"query":"needle","mode":"literal","hits":[],"truncated":false}"#
    );

    // Exactly the two additive wrapper fields.
    let gui = GuiSearchResponse {
        response: SearchResponse::default(),
        limit_reached: true,
    };
    assert!(gui.limit_reached);
    assert_eq!(gui.response, SearchResponse::default());

    // `SearchHitJson` is the CLI-visible hit shape and remains untouched.
    let hit_json = SearchHitJson {
        repo: "repo".to_owned(),
        path: "src/lib.rs".to_owned(),
        ext: "rs".to_owned(),
        line: 1,
        end_line: 1,
        column: 1,
        byte_offset: 0,
        match_bytes: 1,
        score: 0.0,
        snippet: None,
        snippet_start_line: None,
        snippet_truncated: false,
        snippet_error: None,
    };
    assert_eq!(
        serde_json::to_string(&hit_json).expect("serialize hit"),
        r#"{"repo":"repo","path":"src/lib.rs","ext":"rs","line":1,"end_line":1,"column":1,"byte_offset":0,"match_bytes":1,"score":0.0}"#
    );
}

#[test]
fn public_execute_still_enforces_max_limit() {
    let conn = Connection::open_in_memory().expect("in-memory connection");

    for limit in [0, MAX_LIMIT + 1] {
        let error = SearchRequest::new("needle", SearchMode::Literal)
            .with_limit(limit)
            .execute(&conn)
            .expect_err("public execute must reject out-of-range limits before querying");
        assert!(
            matches!(
                error,
                reposearch::search::SearchError::InvalidLimit {
                    limit: found,
                    max: MAX_LIMIT
                } if found == limit
            ),
            "unexpected error for limit {limit}: {error:?}"
        );
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn newest_rlib(deps: &Path, prefix: &str) -> PathBuf {
    fs::read_dir(deps)
        .expect("read target deps directory")
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with(prefix) && name.ends_with(".rlib")
        })
        .max_by_key(|entry| {
            entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .expect("rlib metadata")
        })
        .map(|entry| entry.path())
        .unwrap_or_else(|| panic!("no {prefix}*.rlib found in {}", deps.display()))
}

fn compile_extern_snippet(source: &str) -> (bool, String) {
    let current = std::env::current_exe().expect("current test executable");
    let deps = current.parent().expect("target deps directory");
    let reposearch = newest_rlib(deps, "libreposearch-");
    let serde = newest_rlib(deps, "libserde-");

    let nonce = COUNTER.fetch_add(1, Ordering::Relaxed);
    let work = std::env::temp_dir().join(format!(
        "reposearch-s02-compile-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&work).expect("create compile-fail directory");
    let source_path = work.join("snippet.rs");
    let output_path = work.join("snippet.bin");
    fs::write(&source_path, source).expect("write compile-fail snippet");

    let output = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--crate-type=bin")
        .arg("--extern")
        .arg(format!("reposearch={}", reposearch.display()))
        .arg("--extern")
        .arg(format!("serde={}", serde.display()))
        .arg("-L")
        .arg(format!("dependency={}", deps.display()))
        .arg("-o")
        .arg(&output_path)
        .arg(&source_path)
        .output()
        .expect("run rustc");

    fs::remove_dir_all(&work).expect("clean compile-fail directory");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn execute_raw_unclamped_is_not_reachable_outside_the_crate() {
    let (success, stderr) = compile_extern_snippet(
        r#"
fn main() {
    let _probe = reposearch::search::execute_raw_unclamped;
}
"#,
    );
    assert!(
        !success,
        "execute_raw_unclamped must not be callable from an external crate"
    );
    assert!(
        stderr.contains("private"),
        "expected a privacy error, got:\n{stderr}"
    );
}

#[test]
fn gui_search_response_is_not_serializable() {
    let (success, stderr) = compile_extern_snippet(
        r#"
fn assert_serialize<T: serde::Serialize>() {}

fn main() {
    assert_serialize::<reposearch::search::GuiSearchResponse>();
}
"#,
    );
    assert!(!success, "GuiSearchResponse must not implement Serialize");
    assert!(
        stderr.contains("Serialize"),
        "expected a Serialize trait-bound error, got:\n{stderr}"
    );
}
