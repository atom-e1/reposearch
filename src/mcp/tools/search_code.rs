#![forbid(unsafe_code)]

//! MCP `search_code` tool (S-13; D-16, D-18, D-22, D-23).
//!
//! A thin adapter over [`crate::cli::search::execute`]: the MCP arguments are
//! validated, then the CLI's own `SearchArgs`/`SearchRequest` path is reused so
//! the two front ends produce byte-identical `--json` results for equivalent
//! parameters. Repository and extension filters therefore flow through the
//! same parameterized `chunks.repo_id`/`chunks.ext` join predicates and can
//! never be influenced by the query string (D-16).

use rusqlite::Connection;
use serde_json::{json, Value};

use crate::{
    cli::SearchArgs,
    config::Config,
    mcp::ToolDefinition,
    search::{
        types::{SearchMode, MAX_CONTEXT},
        DEFAULT_LIMIT, MAX_LIMIT,
    },
};

use super::{
    encode, optional_bool, optional_string, optional_usize, required_string, search_error,
    ToolError,
};

/// Tool name advertised by `tools/list`.
pub const NAME: &str = "search_code";

/// Descriptor returned by `tools/list`.
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: NAME.to_owned(),
        description: "Search the indexed repositories. Modes: `fts` (keyword, \
                      quoted phrase, prefix, boolean), `literal` (substring; \
                      case-sensitive by default), and `regex` (case-sensitive \
                      by default). Returns the same stable JSON schema as \
                      `reposearch search --json`, including live snippets."
            .to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "FTS5 expression, literal substring, or regex source."
                },
                "mode": {
                    "type": "string",
                    "enum": ["fts", "literal", "regex"],
                    "default": "fts"
                },
                "repo": {
                    "type": "string",
                    "description": "Registered repository name or canonical root path."
                },
                "path": {
                    "type": "string",
                    "description": "Glob filter applied to repository-relative paths."
                },
                "ext": {
                    "type": "string",
                    "description": "File extension filter without the leading dot (for example `rs`)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 20
                },
                "context": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 20,
                    "default": 0
                },
                "ignore_case": {
                    "type": "boolean",
                    "default": false,
                    "description": "Fold case for literal/regex modes (FTS is token-folded)."
                },
                "allow_broad": {
                    "type": "boolean",
                    "default": false,
                    "description": "Raise the bounded fallback scan budget for this query."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
    }
}

/// Execute `search_code` against an open read-only connection.
pub fn run(
    conn: &Connection,
    config: &Config,
    arguments: Option<&Value>,
) -> Result<Value, ToolError> {
    let query = required_string(arguments, "query")?;
    let mode = parse_mode(arguments)?;

    let limit = optional_usize(arguments, "limit")?.unwrap_or(DEFAULT_LIMIT);
    if limit == 0 || limit > MAX_LIMIT {
        return Err(ToolError::new(
            "invalid_limit",
            format!("invalid limit {limit}; expected 1..={MAX_LIMIT}"),
        ));
    }

    let context = optional_usize(arguments, "context")?.unwrap_or(0);
    if context > MAX_CONTEXT {
        return Err(ToolError::new(
            "invalid_context",
            format!("invalid context {context}; expected 0..={MAX_CONTEXT}"),
        ));
    }

    let args = SearchArgs {
        query,
        mode,
        repo: optional_string(arguments, "repo")?,
        path: optional_string(arguments, "path")?,
        ext: optional_string(arguments, "ext")?,
        limit,
        context,
        ignore_case: optional_bool(arguments, "ignore_case")?.unwrap_or(false),
        // `ignore_case` is the only case knob exposed through MCP; leaving this
        // false means `ignore_case: true` takes effect, matching CLI `-i`.
        case_sensitive: false,
        json: true,
        allow_broad: optional_bool(arguments, "allow_broad")?.unwrap_or(false),
    };

    let output = crate::cli::search::execute(conn, config, &args).map_err(search_error)?;
    encode(output)
}

fn parse_mode(arguments: Option<&Value>) -> Result<SearchMode, ToolError> {
    match optional_string(arguments, "mode")?.as_deref() {
        None | Some("fts") => Ok(SearchMode::Fts),
        Some("literal") => Ok(SearchMode::Literal),
        Some("regex") => Ok(SearchMode::Regex),
        Some(other) => Err(ToolError::new(
            "invalid_mode",
            format!("unknown search mode {other:?}; expected \"fts\", \"literal\", or \"regex\""),
        )),
    }
}
