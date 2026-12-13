#![forbid(unsafe_code)]

//! MCP `get_file_snippet` tool (S-13; D-14, D-15, D-25).
//!
//! Delegates directly to [`crate::snippet::read_snippet`], so a request passes
//! through the S-04 atomic no-follow jail, the D-15 mandatory path/secret
//! denylist, the D-25 whole-file live content scan before any bytes are
//! returned, the `max_file_size_bytes` hard read cap, and the snippet
//! line/byte clamps. A file edited to contain a credential seconds ago is
//! rejected even before the next index or watch pass (FT-64), and an
//! out-of-bounds range is clamped with a truncation note rather than failing
//! (FT-50).

use rusqlite::Connection;
use serde_json::{json, Value};

use crate::{config::Config, mcp::ToolDefinition, snippet};

use super::{encode, required_string, required_usize, snippet_error, ToolError};

/// Tool name advertised by `tools/list`.
pub const NAME: &str = "get_file_snippet";

/// Descriptor returned by `tools/list`.
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: NAME.to_owned(),
        description: "Return a 1-based line range from the live on-disk file. \
                      Reads through the symlink/traversal jail, re-checks the \
                      secret path policy and the whole-file credential pattern \
                      scan, and reports `stale` when the live mtime differs \
                      from the indexed version. Out-of-bounds ranges are \
                      clamped with a truncation note."
            .to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "repo": {
                    "type": "string",
                    "description": "Registered repository name or canonical root path."
                },
                "path": {
                    "type": "string",
                    "description": "Repository-relative file path."
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based first line (inclusive)."
                },
                "end_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based last line (inclusive)."
                }
            },
            "required": ["repo", "path", "start_line", "end_line"],
            "additionalProperties": false
        }),
    }
}

/// Execute `get_file_snippet`.
pub fn run(
    conn: &Connection,
    config: &Config,
    arguments: Option<&Value>,
) -> Result<Value, ToolError> {
    let repo_target = required_string(arguments, "repo")?;
    let rel_path = required_string(arguments, "path")?;
    let start_line = required_usize(arguments, "start_line")?;
    let end_line = required_usize(arguments, "end_line")?;

    // Implementation note S-13: inverted and non-positive ranges are argument
    // errors. Ranges that are merely past EOF are clamped by `read_snippet`.
    if start_line == 0 || end_line == 0 || start_line > end_line {
        return Err(ToolError::new(
            "invalid_range",
            format!(
                "invalid snippet line range {start_line}..={end_line}; lines are 1-based \
                 and start_line must be <= end_line"
            ),
        ));
    }

    let repo = snippet::find_repo(conn, &repo_target)
        .map_err(snippet_error)?
        .ok_or_else(|| {
            ToolError::new(
                "unknown_repo",
                format!("repository {repo_target:?} is not registered"),
            )
        })?;

    let snippet = snippet::read_snippet(conn, config, &repo, &rel_path, start_line, end_line)
        .map_err(snippet_error)?;
    encode(snippet)
}
