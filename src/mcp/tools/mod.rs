#![forbid(unsafe_code)]

//! MCP tools: `list_repos`, `index_status`, `search_code`, `get_file_snippet`
//! (S-13; D-14, D-16, D-18).
//!
//! [`ReposearchTools`] is the real [`ToolDispatcher`] wired into
//! `reposearch mcp`. Every request opens a fresh read-only connection through
//! [`Db::open_ro`] (D-18), so a database removed or replaced mid-session
//! surfaces as a structured tool error instead of leaving a stale handle
//! behind (FT-35).
//!
//! `search_code` delegates to [`crate::cli::search::execute`], which builds and
//! runs the same normalized [`crate::search::types::SearchRequest`] the CLI
//! uses, so parameter binding and `--repo`/`--ext` filtering are identical
//! (D-16). `get_file_snippet` delegates to
//! [`crate::snippet::read_snippet`], inheriting the S-04 jail, the D-15 path
//! policy, the D-25 live whole-file content scan, and the clamping rules.
//!
//! Argument and execution failures are returned as structured `isError: true`
//! tool results with a machine-readable `code`, never as protocol errors,
//! panics, or raw filesystem errors.

pub mod get_file_snippet;
pub mod index_status;
pub mod list_repos;
pub mod search_code;

use std::{
    fs,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::{
    config::{self, Config},
    db::{self, Db},
    error::AppError,
    mcp::{CallToolResult, ToolDefinition, ToolDispatchError, ToolDispatcher},
    repo::RepoError,
    search::SearchError,
    snippet::SnippetError,
};

/// Stable tool-level error carried inside an `isError: true` MCP result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolError {
    /// Machine-readable error code (for example `invalid_regex`).
    pub code: &'static str,
    /// Human-readable explanation.
    pub message: String,
}

impl ToolError {
    /// Build a tool error with a stable code.
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Build an argument-validation error.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new("invalid_arguments", message)
    }

    /// Encode as `{"error": {"code": ..., "message": ...}}`.
    pub fn to_value(&self) -> Value {
        json!({
            "error": {
                "code": self.code,
                "message": self.message,
            }
        })
    }
}

#[derive(Debug)]
struct CachedMcpState {
    db: Db,
    db_identity: (u64, u64),
    config: Config,
    config_stamp: Option<(Option<SystemTime>, u64)>,
}

/// The real MCP dispatcher over a reposearch data directory.
///
/// Reuses a warm read-only [`Db`] connection and compiled statement cache
/// across calls while validating `index.db` existence and `(dev, ino)` on
/// every request, so a removed or replaced database immediately surfaces as a
/// structured tool error (FT-35).
#[derive(Debug, Clone)]
pub struct ReposearchTools {
    data_dir: PathBuf,
    cache: Arc<Mutex<Option<CachedMcpState>>>,
}

impl ReposearchTools {
    /// Create a dispatcher over `data_dir`.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Data directory this dispatcher reads.
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    fn with_state<F>(&self, f: F) -> Result<Value, ToolError>
    where
        F: FnOnce(&Db, &Config) -> Result<Value, ToolError>,
    {
        let mut guard = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let db_file = db::db_path(&self.data_dir);
        let db_meta = match fs::metadata(&db_file) {
            Ok(meta) if meta.is_file() => meta,
            _ => {
                *guard = None;
                return Err(ToolError::new(
                    "database",
                    format!(
                        "no initialized index database at {}; run `reposearch init` first",
                        db_file.display()
                    ),
                ));
            }
        };
        let current_identity = (db_meta.dev(), db_meta.ino());

        let cfg_file = self.data_dir.join("config.toml");
        let current_cfg_stamp = fs::metadata(&cfg_file)
            .ok()
            .map(|m| (m.modified().ok(), m.len()));

        let needs_reopen = match guard.as_ref() {
            Some(state) => state.db_identity != current_identity,
            None => true,
        };

        if needs_reopen {
            *guard = None;
            let config = config::load(&self.data_dir)
                .map_err(|error| ToolError::new("config", error.to_string()))?;
            let db = Db::open_ro(&self.data_dir)
                .map_err(|error| ToolError::new("database", error.to_string()))?;
            *guard = Some(CachedMcpState {
                db,
                db_identity: current_identity,
                config,
                config_stamp: current_cfg_stamp,
            });
        } else if let Some(state) = guard.as_mut() {
            if state.config_stamp != current_cfg_stamp {
                state.config = config::load(&self.data_dir)
                    .map_err(|error| ToolError::new("config", error.to_string()))?;
                state.config_stamp = current_cfg_stamp;
            }
        }

        let state = guard.as_ref().expect("cached MCP state populated");
        f(&state.db, &state.config)
    }

    fn dispatch(&self, name: &str, arguments: Option<&Value>) -> Result<Value, ToolError> {
        match name {
            "list_repos" => self.with_state(|db, _config| list_repos::run(db)),
            "index_status" => self.with_state(|db, _config| index_status::run(db)),
            "search_code" => {
                self.with_state(|db, config| search_code::run(db.conn(), config, arguments))
            }
            "get_file_snippet" => {
                self.with_state(|db, config| get_file_snippet::run(db.conn(), config, arguments))
            }
            _ => Err(ToolError::new(
                "unknown_tool",
                format!("unknown tool: {name}"),
            )),
        }
    }
}

impl ToolDispatcher for ReposearchTools {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![
            list_repos::definition(),
            index_status::definition(),
            search_code::definition(),
            get_file_snippet::definition(),
        ]
    }

    fn call_tool(
        &self,
        name: &str,
        arguments: Option<&Value>,
    ) -> Result<CallToolResult, ToolDispatchError> {
        if !matches!(
            name,
            "list_repos" | "index_status" | "search_code" | "get_file_snippet"
        ) {
            return Err(ToolDispatchError::UnknownTool {
                name: name.to_owned(),
            });
        }

        match self.dispatch(name, arguments) {
            Ok(value) => Ok(CallToolResult::text(value.to_string())),
            Err(error) => Ok(CallToolResult::error(error.to_value().to_string())),
        }
    }
}

/// Return the argument object, accepting an omitted or `null` payload.
fn object(arguments: Option<&Value>) -> Result<Option<&Map<String, Value>>, ToolError> {
    match arguments {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(object)) => Ok(Some(object)),
        Some(_) => Err(ToolError::invalid("arguments must be a JSON object")),
    }
}

/// Read a required string argument.
pub(super) fn required_string(arguments: Option<&Value>, key: &str) -> Result<String, ToolError> {
    let Some(value) = object(arguments)?.and_then(|object| object.get(key)) else {
        return Err(ToolError::invalid(format!(
            "missing required argument {key:?}"
        )));
    };
    match value {
        Value::String(value) => Ok(value.clone()),
        _ => Err(ToolError::invalid(format!(
            "argument {key:?} must be a string"
        ))),
    }
}

/// Read an optional string argument; `null` is treated as absent.
pub(super) fn optional_string(
    arguments: Option<&Value>,
    key: &str,
) -> Result<Option<String>, ToolError> {
    let Some(value) = object(arguments)?.and_then(|object| object.get(key)) else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(None),
        Value::String(value) => Ok(Some(value.clone())),
        _ => Err(ToolError::invalid(format!(
            "argument {key:?} must be a string"
        ))),
    }
}

/// Read an optional boolean argument; `null` is treated as absent.
pub(super) fn optional_bool(
    arguments: Option<&Value>,
    key: &str,
) -> Result<Option<bool>, ToolError> {
    let Some(value) = object(arguments)?.and_then(|object| object.get(key)) else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(None),
        Value::Bool(value) => Ok(Some(*value)),
        _ => Err(ToolError::invalid(format!(
            "argument {key:?} must be a boolean"
        ))),
    }
}

/// Read a required non-negative integer argument.
pub(super) fn required_usize(arguments: Option<&Value>, key: &str) -> Result<usize, ToolError> {
    let Some(value) = object(arguments)?.and_then(|object| object.get(key)) else {
        return Err(ToolError::invalid(format!(
            "missing required argument {key:?}"
        )));
    };
    number_to_usize(value, key)
}

/// Read an optional non-negative integer argument; `null` is absent.
pub(super) fn optional_usize(
    arguments: Option<&Value>,
    key: &str,
) -> Result<Option<usize>, ToolError> {
    let Some(value) = object(arguments)?.and_then(|object| object.get(key)) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    number_to_usize(value, key).map(Some)
}

fn number_to_usize(value: &Value, key: &str) -> Result<usize, ToolError> {
    let number = value.as_u64().ok_or_else(|| {
        ToolError::invalid(format!("argument {key:?} must be a non-negative integer"))
    })?;
    usize::try_from(number)
        .map_err(|_| ToolError::invalid(format!("argument {key:?} is too large")))
}

/// Encode a serializable tool result as JSON.
pub(super) fn encode<T: Serialize>(value: T) -> Result<Value, ToolError> {
    serde_json::to_value(value).map_err(|error| {
        ToolError::new("internal", format!("could not encode tool result: {error}"))
    })
}

/// Map a repository registry failure to a stable tool error.
pub(super) fn repo_error(error: RepoError) -> ToolError {
    let code = match &error {
        RepoError::Database(_) | RepoError::Db(_) => "database",
        _ => "repository",
    };
    ToolError::new(code, error.to_string())
}

/// Map a search failure to a stable tool error.
pub(super) fn search_error(error: AppError) -> ToolError {
    let code = match &error {
        AppError::Search(SearchError::InvalidQuery { .. }) => "invalid_query",
        AppError::Search(SearchError::InvalidRegex { .. }) => "invalid_regex",
        AppError::Search(SearchError::InvalidPathGlob { .. }) => "invalid_path_glob",
        AppError::Search(SearchError::InvalidLimit { .. }) => "invalid_limit",
        AppError::Database(_) => "database",
        _ => "search_error",
    };
    ToolError::new(code, error.to_string())
}

/// Map a snippet failure to its stable [`SnippetError::code`].
pub(super) fn snippet_error(error: SnippetError) -> ToolError {
    ToolError::new(error.code(), error.to_string())
}

#[cfg(test)]
mod tests;
