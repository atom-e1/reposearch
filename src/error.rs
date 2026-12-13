#![forbid(unsafe_code)]

use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("configuration error: {0}")]
    Config(#[from] crate::config::ConfigError),

    #[error("database error: {0}")]
    Database(#[from] crate::db::DbError),

    #[error("writer lock error: {0}")]
    WriterLock(#[from] crate::db::lock::LockError),

    #[error("repository registry error: {0}")]
    Repo(#[from] crate::repo::RepoError),

    #[error("indexing error: {0}")]
    Index(#[from] crate::indexer::IndexError),

    #[error("watch error: {0}")]
    Watch(Box<crate::watch::WatchError>),

    #[error("MCP server error: {0}")]
    Mcp(#[from] crate::mcp::McpError),

    #[error("search error: {0}")]
    Search(#[from] crate::search::SearchError),

    #[error("snippet error: {0}")]
    Snippet(#[from] crate::snippet::SnippetError),

    #[error("{0}")]
    Usage(String),

    #[error("I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("{0}")]
    Message(String),
}

pub type Result<T> = std::result::Result<T, AppError>;

impl AppError {
    /// Process exit code for this failure (S-11).
    ///
    /// `2` is reserved for invalid queries/arguments, `1` for runtime, I/O, and
    /// database errors, and `0` is never returned from an error value.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => 2,
            Self::Search(
                crate::search::SearchError::InvalidQuery { .. }
                | crate::search::SearchError::InvalidRegex { .. }
                | crate::search::SearchError::InvalidPathGlob { .. }
                | crate::search::SearchError::InvalidLimit { .. },
            ) => 2,
            Self::Snippet(crate::snippet::SnippetError::InvalidRange { .. }) => 2,
            _ => 1,
        }
    }
}

impl From<crate::watch::WatchError> for AppError {
    fn from(error: crate::watch::WatchError) -> Self {
        Self::Watch(Box::new(error))
    }
}
