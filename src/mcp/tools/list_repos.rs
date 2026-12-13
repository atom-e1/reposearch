#![forbid(unsafe_code)]

//! MCP `list_repos` tool (S-13).
//!
//! Reports every registered repository with its canonical root, index status,
//! and row counts computed from the `files`/`chunks` tables (DB ground truth),
//! mirroring `reposearch status --json`.

use serde_json::{json, Value};

use crate::{db::Db, mcp::ToolDefinition, repo};

use super::{repo_error, ToolError};

/// Tool name advertised by `tools/list`.
pub const NAME: &str = "list_repos";

/// Descriptor returned by `tools/list`.
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: NAME.to_owned(),
        description: "List every registered repository with its canonical root, \
                      last index status/time, and actual file/chunk counts."
            .to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
    }
}

/// Execute `list_repos`.
pub fn run(db: &Db) -> Result<Value, ToolError> {
    let report = repo::status(db).map_err(repo_error)?;
    Ok(json!({ "repos": report.repos }))
}
