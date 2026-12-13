#![forbid(unsafe_code)]

//! MCP `index_status` tool (S-13).
//!
//! Returns the same stable report as `reposearch status --json`: database and
//! WAL sizes, schema version, and per-repository file/chunk counts plus the
//! last index time and terminal status.

use serde_json::{json, Value};

use crate::{db::Db, mcp::ToolDefinition, repo};

use super::{repo_error, ToolError};

/// Tool name advertised by `tools/list`.
pub const NAME: &str = "index_status";

/// Descriptor returned by `tools/list`.
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: NAME.to_owned(),
        description: "Report the index database path/size, WAL size, schema \
                      version, and per-repository index status and row counts."
            .to_owned(),
        input_schema: json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
    }
}

/// Execute `index_status`.
pub fn run(db: &Db) -> Result<Value, ToolError> {
    let report = repo::status(db).map_err(repo_error)?;
    Ok(json!(report))
}
