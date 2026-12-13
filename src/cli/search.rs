#![forbid(unsafe_code)]

//! `reposearch search <query>` (S-11; D-14, D-22, D-23, D-25).
//!
//! Supports the three search modes from S-09/S-10 (`fts`, `literal`, `regex`)
//! with `--repo`/`--path`/`--ext`/`--limit`/`--context`/`-i`/`--json` filters.
//! Filter predicates are delegated to the shared [`SearchRequest`] so the CLI
//! and MCP `search_code` tool apply the identical parameterized join path
//! (D-16). Each hit is displayed with a live snippet read through
//! [`crate::snippet::read_snippet`], so `--context` spans chunk boundaries and
//! every returned byte passes the D-14/D-15/D-25 live-read guards.
//!
//! Exit codes: `0` success (including zero hits), `2` invalid query/arguments,
//! `1` runtime/I/O/database errors (mapped by [`crate::error::AppError`]).

use std::collections::HashMap;
use std::path::Path;

use rusqlite::Connection;

use crate::{
    cli::SearchArgs,
    config::{self, Config},
    db::Db,
    error::{AppError, Result},
    repo::{self, RepoRecord},
    search::{
        types::{SearchHitJson, SearchMode, SearchOutput, SearchRequest, MAX_CONTEXT},
        MAX_LIMIT,
    },
    snippet,
};

/// Execute `reposearch search` and print the human or JSON result.
pub fn run(data_dir: &Path, args: &SearchArgs) -> Result<()> {
    let config = config::load(data_dir)?;
    run_with_config(data_dir, &config, args)
}

/// Execute `reposearch search` reusing an already-loaded [`Config`].
pub fn run_with_config(data_dir: &Path, config: &Config, args: &SearchArgs) -> Result<()> {
    let db = Db::open_ro(data_dir)?;
    let output = execute(db.conn(), config, args)?;

    if args.json {
        let json = serde_json::to_string_pretty(&output).map_err(|error| {
            AppError::Message(format!("could not encode search result JSON: {error}"))
        })?;
        println!("{json}");
    } else {
        print_human(&output, args.context);
    }

    if let Some(warning) = &output.warning {
        eprintln!("warning: {warning}");
    }
    Ok(())
}

/// Build and run the normalized request without printing anything.
///
/// This is the testable core used by `cargo test cli::search` and mirrors what
/// the MCP `search_code` adapter will call in S-13.
pub fn execute(conn: &Connection, config: &Config, args: &SearchArgs) -> Result<SearchOutput> {
    validate_args(args)?;

    let repos = repo::list_repos(conn)?;
    let repos_by_id: HashMap<i64, &RepoRecord> =
        repos.iter().map(|record| (record.id, record)).collect();

    let repo_id = match args.repo.as_deref() {
        Some(target) => match find_repo(&repos, target) {
            Some(record) => Some(record.id),
            None => {
                return Ok(SearchOutput::empty(
                    args.query.clone(),
                    args.mode,
                    Some(format!(
                        "repository {target:?} is not registered; zero results"
                    )),
                ));
            }
        },
        None => None,
    };

    let ext = args
        .ext
        .as_deref()
        .map(|ext| ext.trim_start_matches('.').to_ascii_lowercase())
        .filter(|ext| !ext.is_empty());

    let request = SearchRequest {
        query: args.query.clone(),
        mode: args.mode,
        repo_id,
        ext,
        path: args.path.clone(),
        limit: args.limit,
        ignore_case: args.ignore_case && !args.case_sensitive,
        allow_broad: args.allow_broad,
        max_fallback_scan_bytes: config.max_fallback_scan_bytes,
    };

    let response = request.execute(conn)?;
    let mut hits = Vec::with_capacity(response.hits.len());
    let mut session = if response.hits.is_empty() {
        None
    } else {
        Some(snippet::SnippetSession::new(config)?)
    };
    for hit in &response.hits {
        let mut item = SearchHitJson::from_hit(hit);
        if let Some(session) = session.as_mut() {
            attach_snippet(conn, session, args, &repos_by_id, hit, &mut item);
        }
        hits.push(item);
    }

    Ok(SearchOutput {
        query: args.query.clone(),
        mode: args.mode,
        hits,
        truncated: response.truncated,
        warning: response.warning,
    })
}

fn attach_snippet(
    conn: &Connection,
    session: &mut snippet::SnippetSession<'_>,
    args: &SearchArgs,
    repos: &HashMap<i64, &RepoRecord>,
    hit: &crate::search::SearchHit,
    item: &mut SearchHitJson,
) {
    let Some(repo) = repos.get(&hit.repo_id) else {
        item.snippet_error = Some("unknown_repo".to_owned());
        return;
    };

    let start_line = hit.line.saturating_sub(args.context).max(1);
    let end_line = hit.end_line.saturating_add(args.context);

    match session.read_snippet(conn, repo, &hit.rel_path, start_line, end_line) {
        Ok(snippet) => {
            item.snippet = Some(snippet.content);
            item.snippet_start_line = Some(snippet.start_line);
            item.snippet_truncated = snippet.truncated;
        }
        Err(error) => {
            item.snippet_error = Some(error.code().to_owned());
        }
    }
}

fn validate_args(args: &SearchArgs) -> Result<()> {
    if args.limit == 0 || args.limit > MAX_LIMIT {
        return Err(AppError::Usage(format!(
            "invalid --limit {}; expected 1..={MAX_LIMIT}",
            args.limit
        )));
    }
    if args.context > MAX_CONTEXT {
        return Err(AppError::Usage(format!(
            "invalid --context {}; expected 0..={MAX_CONTEXT}",
            args.context
        )));
    }
    Ok(())
}

fn find_repo<'a>(repos: &'a [RepoRecord], target: &str) -> Option<&'a RepoRecord> {
    repos.iter().find(|record| {
        record.name == target || record.root_path.to_string_lossy().as_ref() == target
    })
}

fn print_human(output: &SearchOutput, context: usize) {
    println!(
        "{} hit(s) for {:?} ({} mode)",
        output.hits.len(),
        output.query,
        output.mode
    );

    if output.hits.is_empty() {
        return;
    }

    if context == 0 {
        print_table(output);
    } else {
        print_blocks(output);
    }
}

fn print_table(output: &SearchOutput) {
    println!();
    println!(
        "{:<16} {:<36} {:>12} {:>10}  SNIPPET",
        "REPO", "PATH", "LINE:COL", "SCORE"
    );
    for hit in &output.hits {
        let score = if output.mode == SearchMode::Fts {
            format!("{:.4}", hit.score)
        } else {
            "-".to_owned()
        };
        let snippet = match (&hit.snippet, &hit.snippet_error) {
            (Some(snippet), _) => snippet.lines().next().unwrap_or("").to_owned(),
            (None, Some(error)) => format!("[snippet unavailable: {error}]"),
            (None, None) => String::new(),
        };
        println!(
            "{:<16} {:<36} {:>12} {:>10}  {}",
            hit.repo,
            hit.path,
            format!("{}:{}", hit.line, hit.column),
            score,
            snippet
        );
    }
}

fn print_blocks(output: &SearchOutput) {
    for hit in &output.hits {
        let score = if output.mode == SearchMode::Fts {
            format!(" score={:.4}", hit.score)
        } else {
            String::new()
        };
        println!(
            "\n{}/{}:{}:{}{}",
            hit.repo, hit.path, hit.line, hit.column, score
        );

        match (&hit.snippet, &hit.snippet_error) {
            (Some(snippet), _) => {
                let start = hit.snippet_start_line.unwrap_or(hit.line);
                for (offset, line) in snippet.lines().enumerate() {
                    let line_number = start.saturating_add(offset);
                    let marker = if (hit.line..=hit.end_line).contains(&line_number) {
                        ">"
                    } else {
                        " "
                    };
                    println!("{marker} {line_number:>6} | {line}");
                }
                if hit.snippet_truncated {
                    println!("  ... (snippet truncated)");
                }
            }
            (None, Some(error)) => println!("  [snippet unavailable: {error}]"),
            (None, None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::fs;

    use clap::Parser;

    use super::*;
    use crate::{
        cli::Cli,
        config::Config,
        db::{test_support::TestDir, Db},
        indexer::{self, IndexOptions},
        repo,
        search::SearchError,
        search::SearchMode,
    };

    fn write_file(root: &Path, rel_path: &str, contents: &str) {
        let path = root.join(rel_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture directory");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    fn setup(files: &[(&str, &str)]) -> (TestDir, std::path::PathBuf, Config) {
        let dir = TestDir::new();
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("create repo root");
        for (rel_path, contents) in files {
            write_file(&root, rel_path, contents);
        }

        let data_dir = dir.path().join("data");
        let mut db = Db::initialize(&data_dir).expect("initialize database");
        repo::add_repo(db.conn_mut(), &root, Some("repo")).expect("register repository");
        let config = Config::default();
        indexer::index_all(db.conn_mut(), &config, &IndexOptions::default())
            .expect("index fixture repository");
        drop(db);

        (dir, data_dir, config)
    }

    fn args(query: &str) -> SearchArgs {
        SearchArgs {
            query: query.to_owned(),
            mode: SearchMode::Fts,
            repo: None,
            path: None,
            ext: None,
            limit: 20,
            context: 0,
            ignore_case: false,
            case_sensitive: false,
            json: false,
            allow_broad: false,
        }
    }

    fn numbered_file(count: usize) -> String {
        let mut text = String::new();
        for line in 1..=count {
            if line == 100 {
                text.push_str("alpha needle beta\n");
            } else {
                text.push_str(&format!("filler {line:03}\n"));
            }
        }
        text
    }

    #[test]
    fn fts_json_contains_hits_and_zero_hits_are_ok() {
        let (_dir, data_dir, config) = setup(&[
            ("src/a.rs", "alpha needle beta\nsecond needle gamma\n"),
            ("src/b.txt", "another needle here\n"),
        ]);
        let db = Db::open_ro(&data_dir).expect("open read-only");
        let mut request = args("needle");
        request.json = true;

        let output = execute(db.conn(), &config, &request).expect("fts search");
        assert_eq!(output.hits.len(), 3);
        assert!(!output.truncated);
        assert!(output.hits.iter().all(|hit| hit.snippet.is_some()));
        assert!(output
            .hits
            .iter()
            .all(|hit| hit.repo == "repo" && hit.path.starts_with("src/")));

        let json = serde_json::to_value(&output).expect("serialize search JSON");
        assert_eq!(json["query"], "needle");
        assert_eq!(json["mode"], "fts");
        assert_eq!(json["hits"].as_array().map(Vec::len), Some(3));
        assert!(json["hits"][0]["snippet"].is_string());
        assert_eq!(json["truncated"], false);

        let mut missing = args("absent_needle");
        missing.json = true;
        let output = execute(db.conn(), &config, &missing).expect("zero-hit search is Ok");
        assert!(output.hits.is_empty());
        assert!(!output.truncated);
        assert_eq!(
            serde_json::to_value(&output).expect("serialize empty JSON")["hits"],
            serde_json::json!([])
        );
    }

    #[test]
    fn literal_and_regex_modes_honor_case_and_filters() {
        let (_dir, data_dir, config) = setup(&[
            ("src/a.rs", "Needle_One\nneedle_two\n"),
            ("tests/b.txt", "needle_two in tests\n"),
        ]);
        let db = Db::open_ro(&data_dir).expect("open read-only");

        let mut literal = args("needle_two");
        literal.mode = SearchMode::Literal;
        let output = execute(db.conn(), &config, &literal).expect("literal search");
        assert_eq!(output.hits.len(), 2);

        let mut upper = args("NEEDLE_TWO");
        upper.mode = SearchMode::Literal;
        assert!(execute(db.conn(), &config, &upper)
            .expect("case-sensitive literal")
            .hits
            .is_empty());

        upper.ignore_case = true;
        assert_eq!(
            execute(db.conn(), &config, &upper)
                .expect("case-insensitive literal")
                .hits
                .len(),
            2
        );

        // `--case-sensitive` wins over `-i` even if both are set directly.
        upper.case_sensitive = true;
        assert!(execute(db.conn(), &config, &upper)
            .expect("case-sensitive override")
            .hits
            .is_empty());

        let mut regex = args("Needle_One");
        regex.mode = SearchMode::Regex;
        regex.ext = Some(".RS".to_owned());
        let output = execute(db.conn(), &config, &regex).expect("regex search");
        assert_eq!(output.hits.len(), 1);
        assert_eq!(output.hits[0].path, "src/a.rs");
        assert_eq!(output.hits[0].ext, "rs");

        let mut path_filtered = args("needle_two");
        path_filtered.mode = SearchMode::Literal;
        path_filtered.path = Some("tests/**".to_owned());
        let output = execute(db.conn(), &config, &path_filtered).expect("path filter");
        assert_eq!(output.hits.len(), 1);
        assert_eq!(output.hits[0].path, "tests/b.txt");

        let mut repo_filtered = args("needle_two");
        repo_filtered.mode = SearchMode::Literal;
        repo_filtered.repo = Some("repo".to_owned());
        assert_eq!(
            execute(db.conn(), &config, &repo_filtered)
                .expect("known repo filter")
                .hits
                .len(),
            2
        );

        let mut unknown_repo = args("needle_two");
        unknown_repo.mode = SearchMode::Literal;
        unknown_repo.repo = Some("not-registered".to_owned());
        let output = execute(db.conn(), &config, &unknown_repo).expect("unknown repo");
        assert!(
            output.hits.is_empty(),
            "an unknown --repo must narrow to zero, never broaden"
        );
        assert!(output
            .warning
            .as_deref()
            .is_some_and(|warning| warning.contains("not registered")));
    }

    #[test]
    fn context_pulls_lines_across_chunk_boundaries_without_truncation() {
        let (_dir, data_dir, config) = setup(&[("src/long.rs", &numbered_file(220))]);
        let db = Db::open_ro(&data_dir).expect("open read-only");

        let mut request = args("needle");
        request.context = 10;
        let output = execute(db.conn(), &config, &request).expect("context search");
        assert_eq!(output.hits.len(), 1);
        let hit = &output.hits[0];
        assert_eq!(hit.line, 100);
        assert_eq!(hit.snippet_start_line, Some(90));
        assert!(!hit.snippet_truncated, "chunk-boundary context is complete");

        let snippet = hit.snippet.as_deref().expect("snippet");
        let lines: Vec<&str> = snippet.lines().collect();
        assert_eq!(lines.len(), 21, "lines 90..=110 inclusive");
        assert_eq!(lines.first(), Some(&"filler 090"));
        assert_eq!(lines.last(), Some(&"filler 110"));
        assert_eq!(lines[10], "alpha needle beta");

        let mut no_context = args("needle");
        no_context.context = 0;
        let output = execute(db.conn(), &config, &no_context).expect("no-context search");
        assert_eq!(output.hits[0].snippet_start_line, Some(100));
        assert_eq!(output.hits[0].snippet.as_deref(), Some("alpha needle beta"));
    }

    #[test]
    fn invalid_queries_and_arguments_map_to_exit_code_2() {
        let (_dir, data_dir, config) = setup(&[("src/a.rs", "needle\n")]);
        let db = Db::open_ro(&data_dir).expect("open read-only");

        let mut zero_limit = args("needle");
        zero_limit.limit = 0;
        let error = execute(db.conn(), &config, &zero_limit).expect_err("zero limit");
        assert_eq!(error.exit_code(), 2);

        let mut huge_limit = args("needle");
        huge_limit.limit = MAX_LIMIT + 1;
        let error = execute(db.conn(), &config, &huge_limit).expect_err("oversized limit");
        assert_eq!(error.exit_code(), 2);

        let mut huge_context = args("needle");
        huge_context.context = MAX_CONTEXT + 1;
        let error = execute(db.conn(), &config, &huge_context).expect_err("oversized context");
        assert_eq!(error.exit_code(), 2);

        let mut bad_regex = args("(");
        bad_regex.mode = SearchMode::Regex;
        let error = execute(db.conn(), &config, &bad_regex).expect_err("invalid regex");
        assert!(
            matches!(&error, AppError::Search(SearchError::InvalidRegex { .. })),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.exit_code(), 2);

        let mut bad_glob = args("needle");
        bad_glob.path = Some("[".to_owned());
        let error = execute(db.conn(), &config, &bad_glob).expect_err("invalid glob");
        assert!(
            matches!(
                &error,
                AppError::Search(SearchError::InvalidPathGlob { .. })
            ),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.exit_code(), 2);
    }

    #[test]
    fn clap_rejects_out_of_range_flags_with_exit_code_2() {
        for argv in [
            vec!["reposearch", "search", "x", "--limit", "0"],
            vec!["reposearch", "search", "x", "--limit", "501"],
            vec!["reposearch", "search", "x", "--context", "21"],
            vec!["reposearch", "search", "x", "-i", "--case-sensitive"],
        ] {
            let error = Cli::try_parse_from(argv).expect_err("argv must be rejected");
            assert_eq!(error.exit_code(), 2);
        }
    }
}
