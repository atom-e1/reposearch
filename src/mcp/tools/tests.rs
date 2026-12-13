#![forbid(unsafe_code)]

//! S-13 tool tests: ground-truth status, CLI JSON parity, validation, and the
//! live jailed/secret-scanned snippet contract.

use std::{
    fs,
    io::Cursor,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
};

use serde_json::{json, Value};

use super::*;
use crate::{
    cli::SearchArgs,
    config::Config,
    db::{test_support::TestDir, Db},
    indexer::{self, IndexOptions},
    mcp::{serve, ContentBlock},
    repo,
    search::types::SearchMode,
};

struct Fixture {
    _dir: TestDir,
    data_dir: PathBuf,
    root: PathBuf,
}

impl Fixture {
    fn new(files: &[(&str, &str)]) -> Self {
        let dir = TestDir::new();
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("create repository root");
        for (rel_path, contents) in files {
            write(&root, rel_path, contents);
        }

        let data_dir = dir.path().join("data");
        let mut db = Db::initialize(&data_dir).expect("initialize database");
        repo::add_repo(db.conn_mut(), &root, Some("repo")).expect("register fixture repository");
        indexer::index_all(db.conn_mut(), &Config::default(), &IndexOptions::default())
            .expect("index fixture repository");
        drop(db);

        Self {
            _dir: dir,
            data_dir,
            root,
        }
    }

    fn tools(&self) -> ReposearchTools {
        ReposearchTools::new(&self.data_dir)
    }

    fn open_ro(&self) -> Db {
        Db::open_ro(&self.data_dir).expect("open read-only database")
    }
}

fn write(root: &Path, rel_path: &str, contents: &str) {
    let path = root.join(rel_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture directory");
    }
    fs::write(path, contents).expect("write fixture file");
}

fn call(tools: &ReposearchTools, name: &str, arguments: Value) -> CallToolResult {
    tools
        .call_tool(name, Some(&arguments))
        .expect("tool dispatch")
}

fn text_of(result: &CallToolResult) -> &str {
    match result.content.as_slice() {
        [ContentBlock::Text { text }] => text,
        other => panic!("expected exactly one text block, got {other:?}"),
    }
}

fn ok_json(tools: &ReposearchTools, name: &str, arguments: Value) -> Value {
    let result = call(tools, name, arguments);
    assert_ne!(
        result.is_error,
        Some(true),
        "unexpected tool error for {name}: {}",
        text_of(&result)
    );
    serde_json::from_str(text_of(&result)).expect("tool result must be JSON")
}

fn err_json(tools: &ReposearchTools, name: &str, arguments: Value) -> Value {
    let result = call(tools, name, arguments);
    assert_eq!(
        result.is_error,
        Some(true),
        "expected isError for {name}, got {}",
        text_of(&result)
    );
    serde_json::from_str(text_of(&result)).expect("tool error must be JSON")
}

fn cli_args(query: &str, mode: SearchMode) -> SearchArgs {
    SearchArgs {
        query: query.to_owned(),
        mode,
        repo: None,
        path: None,
        ext: None,
        limit: 20,
        context: 0,
        ignore_case: false,
        case_sensitive: false,
        json: true,
        allow_broad: false,
    }
}

#[test]
fn list_tools_advertises_all_four_tools_with_object_schemas() {
    let fixture = Fixture::new(&[]);
    let tools = fixture.tools();
    let definitions = tools.list_tools();

    let names: Vec<&str> = definitions.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "list_repos",
            "index_status",
            "search_code",
            "get_file_snippet"
        ]
    );

    for definition in &definitions {
        assert_eq!(definition.input_schema["type"], "object");
        assert!(
            !definition.description.is_empty(),
            "{} needs a description",
            definition.name
        );
    }

    let search = definitions
        .iter()
        .find(|tool| tool.name == "search_code")
        .expect("search_code definition");
    assert_eq!(search.input_schema["required"], json!(["query"]));
    assert_eq!(
        search.input_schema["properties"]["mode"]["enum"],
        json!(["fts", "literal", "regex"])
    );

    let snippet = definitions
        .iter()
        .find(|tool| tool.name == "get_file_snippet")
        .expect("get_file_snippet definition");
    assert_eq!(
        snippet.input_schema["required"],
        json!(["repo", "path", "start_line", "end_line"])
    );
}

#[test]
fn list_repos_and_index_status_match_database_ground_truth() {
    let fixture = Fixture::new(&[
        ("src/a.rs", "alpha needle\n"),
        ("src/b.txt", "beta needle\n"),
        ("docs/readme.md", "gamma\nneedle\n"),
    ]);
    let tools = fixture.tools();
    let db = fixture.open_ro();
    let report = repo::status(&db).expect("build status report");
    let expected_repos = serde_json::to_value(&report.repos).expect("serialize repos");
    let expected_status = serde_json::to_value(&report).expect("serialize status");

    let listed = ok_json(&tools, "list_repos", json!({}));
    assert_eq!(listed, json!({ "repos": expected_repos }));
    assert_eq!(listed["repos"][0]["name"], "repo");
    assert_eq!(listed["repos"][0]["file_count"], 3);
    assert_eq!(listed["repos"][0]["last_index_status"], "ok");
    assert!(listed["repos"][0]["chunk_count"].as_u64().unwrap_or(0) >= 3);

    let status = ok_json(&tools, "index_status", json!({}));
    assert_eq!(status, expected_status);
    assert_eq!(status["schema_version"], 1);
    assert_eq!(status["repos"][0]["file_count"], 3);

    // Ground truth is the real row count, not a stale cached counter.
    let ground_truth: i64 = db
        .conn()
        .query_row("SELECT count(*) FROM files", [], |row| row.get(0))
        .expect("count files");
    assert_eq!(
        listed["repos"][0]["file_count"].as_i64(),
        Some(ground_truth)
    );
}

#[test]
fn search_code_matches_cli_search_json_for_equivalent_parameters() {
    let fixture = Fixture::new(&[
        ("src/a.rs", "alpha needle beta\nsecond needle_two gamma\n"),
        ("tests/b.txt", "another needle_two here\n"),
    ]);
    let tools = fixture.tools();
    let db = fixture.open_ro();
    let config = Config::default();

    let mut literal = cli_args("needle_two", SearchMode::Literal);
    literal.repo = Some("repo".to_owned());
    literal.ext = Some("rs".to_owned());
    literal.path = Some("src/**".to_owned());
    literal.limit = 5;
    literal.context = 2;
    literal.ignore_case = true;

    let mut regex = cli_args(r"needle_\w+", SearchMode::Regex);
    regex.limit = 10;

    let cases = [
        (
            json!({
                "query": "needle",
                "mode": "fts",
                "limit": 20,
                "context": 0
            }),
            cli_args("needle", SearchMode::Fts),
        ),
        (
            json!({
                "query": "needle_two",
                "mode": "literal",
                "repo": "repo",
                "ext": "rs",
                "path": "src/**",
                "limit": 5,
                "context": 2,
                "ignore_case": true
            }),
            literal,
        ),
        (
            json!({
                "query": "needle_\\w+",
                "mode": "regex",
                "limit": 10
            }),
            regex,
        ),
    ];

    for (arguments, cli_request) in cases {
        let mcp_output = ok_json(&tools, "search_code", arguments.clone());
        let cli_output = crate::cli::search::execute(db.conn(), &config, &cli_request)
            .expect("CLI search execute");
        let expected = serde_json::to_value(cli_output).expect("serialize CLI search output");
        assert_eq!(
            mcp_output, expected,
            "MCP and CLI results diverged for {arguments}"
        );
        assert!(!mcp_output["hits"]
            .as_array()
            .expect("hits array")
            .is_empty());
    }
}

#[test]
fn search_code_validation_failures_are_structured_iserror_results() {
    let fixture = Fixture::new(&[("src/a.rs", "needle\n")]);
    let tools = fixture.tools();

    let cases = [
        (
            json!({ "query": "needle", "mode": "semantic" }),
            "invalid_mode",
        ),
        (json!({ "query": "needle", "limit": 501 }), "invalid_limit"),
        (json!({ "query": "needle", "limit": 0 }), "invalid_limit"),
        (
            json!({ "query": "needle", "limit": -1 }),
            "invalid_arguments",
        ),
        (
            json!({ "query": "needle", "context": 21 }),
            "invalid_context",
        ),
        (json!({ "query": "(", "mode": "regex" }), "invalid_regex"),
        (
            json!({ "query": "needle", "path": "[" }),
            "invalid_path_glob",
        ),
        (json!({ "mode": "fts" }), "invalid_arguments"),
        (json!({ "query": "needle", "mode": 7 }), "invalid_arguments"),
    ];

    for (arguments, expected_code) in cases {
        let error = err_json(&tools, "search_code", arguments.clone());
        assert_eq!(
            error["error"]["code"], expected_code,
            "unexpected code for {arguments}: {error}"
        );
        assert!(error["error"]["message"].is_string());
    }

    // A validation failure must not poison later requests.
    assert!(ok_json(&tools, "list_repos", json!({}))["repos"].is_array());
}

#[test]
fn get_file_snippet_returns_live_content_with_stale_flag_and_clamps_ranges() {
    let fixture = Fixture::new(&[("src/three.txt", "one\ntwo\nthree\n")]);
    let tools = fixture.tools();

    let snippet = ok_json(
        &tools,
        "get_file_snippet",
        json!({
            "repo": "repo",
            "path": "src/three.txt",
            "start_line": 1,
            "end_line": 2
        }),
    );
    assert_eq!(snippet["repo"], "repo");
    assert_eq!(snippet["content"], "one\ntwo");
    assert_eq!(snippet["line_count"], 3);
    assert_eq!(snippet["stale"], false);
    assert!(snippet["requested_mtime_ns"].is_number());
    assert_eq!(snippet["truncated"], false);

    // D-14: edit the file without reindexing; the snippet is live and marks
    // itself stale relative to the indexed version.
    write(&fixture.root, "src/three.txt", "one\nTWO changed\nthree\n");
    let live = ok_json(
        &tools,
        "get_file_snippet",
        json!({
            "repo": "repo",
            "path": "src/three.txt",
            "start_line": 1,
            "end_line": 2
        }),
    );
    assert_eq!(live["content"], "one\nTWO changed");
    assert_eq!(live["stale"], true);

    // FT-50: a range extending past EOF is clamped with a truncation note.
    let clamped = ok_json(
        &tools,
        "get_file_snippet",
        json!({
            "repo": "repo",
            "path": "src/three.txt",
            "start_line": 2,
            "end_line": 99
        }),
    );
    assert_eq!(clamped["start_line"], 2);
    assert_eq!(clamped["end_line"], 3);
    assert_eq!(clamped["truncated"], true);
    assert!(clamped["note"]
        .as_str()
        .is_some_and(|note| note.contains("clamped")));

    let past_eof = ok_json(
        &tools,
        "get_file_snippet",
        json!({
            "repo": "repo",
            "path": "src/three.txt",
            "start_line": 99,
            "end_line": 100
        }),
    );
    assert_eq!(past_eof["start_line"], 3);
    assert_eq!(past_eof["end_line"], 3);
    assert_eq!(past_eof["content"], "three");
    assert!(past_eof["note"]
        .as_str()
        .is_some_and(|note| note.contains("past end")));
}

#[test]
fn get_file_snippet_rejects_secret_paths_live_secrets_and_traversal() {
    let fixture = Fixture::new(&[
        ("auth.json", "{\"ok\": true}\n"),
        (".env", "NORMAL=value\n"),
        (
            "src/guarded.rs",
            "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
        ),
        ("src/plain.rs", "fn plain() {}\n"),
        ("sub/nested.txt", "nested\n"),
    ]);
    let tools = fixture.tools();
    let root = fixture.root.as_path();
    symlink(root.join("src/plain.rs"), root.join("link.rs")).expect("create symlink");

    let cases = [
        ("repo", ".env", 1, 1, "secret_excluded"),
        ("repo", "auth.json", 1, 1, "secret_excluded"),
        ("repo", "target/generated.rs", 1, 1, "secret_excluded"),
        ("repo", "src/guarded.rs", 1, 1, "secret_excluded"),
        ("repo", "../outside.txt", 1, 1, "path_excluded"),
        ("repo", "/etc/passwd", 1, 1, "path_excluded"),
        ("repo", "link.rs", 1, 1, "jail"),
        ("repo", "sub", 1, 1, "jail"),
        ("missing", "src/plain.rs", 1, 1, "unknown_repo"),
        ("repo", "src/three.txt", 3, 2, "invalid_range"),
        ("repo", "src/plain.rs", 0, 1, "invalid_range"),
        ("repo", "src/plain.rs", -1, 2, "invalid_arguments"),
    ];

    for (repo_target, rel_path, start_line, end_line, expected_code) in cases {
        let error = err_json(
            &tools,
            "get_file_snippet",
            json!({
                "repo": repo_target,
                "path": rel_path,
                "start_line": start_line,
                "end_line": end_line
            }),
        );
        assert_eq!(
            error["error"]["code"], expected_code,
            "unexpected code for {rel_path} ({start_line}..={end_line}): {error}"
        );
    }

    // FT-64: an ordinary indexed file edited on disk to embed a credential is
    // rejected before any reindex or watch pass, and no file bytes leak into
    // the error.
    assert_eq!(
        ok_json(
            &tools,
            "get_file_snippet",
            json!({
                "repo": "repo",
                "path": "src/plain.rs",
                "start_line": 1,
                "end_line": 1
            })
        )["content"],
        "fn plain() {}"
    );
    write(
        &fixture.root,
        "src/plain.rs",
        "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
    );
    let error = err_json(
        &tools,
        "get_file_snippet",
        json!({
            "repo": "repo",
            "path": "src/plain.rs",
            "start_line": 1,
            "end_line": 1
        }),
    );
    assert_eq!(error["error"]["code"], "secret_excluded");
    let message = error["error"]["message"]
        .as_str()
        .expect("error message string");
    assert!(
        !message.contains("AKIA"),
        "error message must not echo file bytes: {message}"
    );
}

#[test]
fn deleting_the_database_mid_session_is_a_structured_tool_error() {
    let fixture = Fixture::new(&[("src/a.rs", "needle\n")]);
    let tools = fixture.tools();

    assert!(ok_json(&tools, "list_repos", json!({}))["repos"].is_array());
    fs::remove_file(fixture.data_dir.join(crate::db::DB_FILE_NAME)).expect("delete database");

    let error = err_json(&tools, "list_repos", json!({}));
    assert_eq!(error["error"]["code"], "database");
    assert!(error["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("reposearch init")));
}

#[test]
fn stdio_tool_list_and_call_emit_only_jsonrpc_lines() {
    let fixture = Fixture::new(&[("src/a.rs", "needle here\n")]);
    let tools = fixture.tools();
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"search_code\",\"arguments\":{\"query\":\"needle\"}}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"get_file_snippet\",\"arguments\":{\"repo\":\"repo\",\"path\":\"src/a.rs\",\"start_line\":1,\"end_line\":1}}}\n",
    );

    let mut reader = Cursor::new(input.as_bytes().to_vec());
    let mut output = Vec::new();
    serve(&mut reader, &mut output, &tools).expect("serve scripted session");

    let stdout = String::from_utf8(output).expect("stdout must be UTF-8");
    let messages: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("stdout line must be JSON"))
        .collect();
    assert_eq!(messages.len(), 3);
    for (index, message) in messages.iter().enumerate() {
        assert_eq!(message["jsonrpc"], "2.0");
        assert_eq!(message["id"], index as u64 + 1);
        assert!(message.get("result").is_some() ^ message.get("error").is_some());
    }

    assert_eq!(
        messages[0]["result"]["tools"]
            .as_array()
            .expect("tools array")
            .len(),
        4
    );

    let search_text = messages[1]["result"]["content"][0]["text"]
        .as_str()
        .expect("search text");
    let search: Value = serde_json::from_str(search_text).expect("search result JSON");
    assert_eq!(search["hits"][0]["path"], "src/a.rs");
    assert!(messages[1]["result"].get("isError").is_none());

    let snippet_text = messages[2]["result"]["content"][0]["text"]
        .as_str()
        .expect("snippet text");
    let snippet: Value = serde_json::from_str(snippet_text).expect("snippet JSON");
    assert_eq!(snippet["content"], "needle here");
    assert_eq!(snippet["stale"], false);
}

#[test]
fn unknown_tool_is_reported_as_an_unknown_tool_dispatch_error() {
    let fixture = Fixture::new(&[]);
    let tools = fixture.tools();
    let error = tools
        .call_tool("not_a_tool", None)
        .expect_err("unknown tool must fail dispatch");
    assert!(matches!(
        error,
        crate::mcp::ToolDispatchError::UnknownTool { .. }
    ));
}
