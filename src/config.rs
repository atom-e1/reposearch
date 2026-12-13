#![forbid(unsafe_code)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const DEFAULT_MAX_FILE_SIZE_BYTES: u64 = 1024 * 1024;
const DEFAULT_CHUNK_LINES: usize = 100;
const DEFAULT_CHUNK_MAX_BYTES: usize = 32 * 1024;
const DEFAULT_CHUNK_OVERLAP_LINES: usize = 8;
const DEFAULT_CHUNK_OVERLAP_BYTES: usize = 4096;
const DEFAULT_MAX_FALLBACK_SCAN_BYTES: u64 = 128 * 1024 * 1024;
const DEFAULT_MAX_SNIPPET_LINES: usize = 200;
const DEFAULT_MAX_SNIPPET_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub max_file_size_bytes: u64,
    pub chunk_lines: usize,
    pub chunk_max_bytes: usize,
    pub chunk_overlap_lines: usize,
    pub chunk_overlap_bytes: usize,
    pub max_fallback_scan_bytes: u64,
    pub max_snippet_lines: usize,
    pub max_snippet_bytes: usize,
    pub extra_ignore_globs: Vec<String>,
    pub extra_secret_globs: Vec<String>,
    pub indexer_threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_file_size_bytes: DEFAULT_MAX_FILE_SIZE_BYTES,
            chunk_lines: DEFAULT_CHUNK_LINES,
            chunk_max_bytes: DEFAULT_CHUNK_MAX_BYTES,
            chunk_overlap_lines: DEFAULT_CHUNK_OVERLAP_LINES,
            chunk_overlap_bytes: DEFAULT_CHUNK_OVERLAP_BYTES,
            max_fallback_scan_bytes: DEFAULT_MAX_FALLBACK_SCAN_BYTES,
            max_snippet_lines: DEFAULT_MAX_SNIPPET_LINES,
            max_snippet_bytes: DEFAULT_MAX_SNIPPET_BYTES,
            extra_ignore_globs: Vec::new(),
            extra_secret_globs: Vec::new(),
            indexer_threads: 1,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let positive = [
            ("max_file_size_bytes", self.max_file_size_bytes),
            ("chunk_lines", self.chunk_lines as u64),
            ("chunk_max_bytes", self.chunk_max_bytes as u64),
            ("chunk_overlap_lines", self.chunk_overlap_lines as u64),
            ("chunk_overlap_bytes", self.chunk_overlap_bytes as u64),
            ("max_fallback_scan_bytes", self.max_fallback_scan_bytes),
            ("max_snippet_lines", self.max_snippet_lines as u64),
            ("max_snippet_bytes", self.max_snippet_bytes as u64),
            ("indexer_threads", self.indexer_threads as u64),
        ];
        if let Some((name, _)) = positive.into_iter().find(|(_, value)| *value == 0) {
            return Err(ConfigError::InvalidValue {
                field: name,
                reason: "must be greater than zero",
            });
        }
        if self.chunk_overlap_lines >= self.chunk_lines {
            return Err(ConfigError::InvalidValue {
                field: "chunk_overlap_lines",
                reason: "must be less than chunk_lines",
            });
        }
        if self.chunk_overlap_bytes > self.chunk_max_bytes {
            return Err(ConfigError::InvalidValue {
                field: "chunk_overlap_bytes",
                reason: "must not exceed chunk_max_bytes",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not determine the home directory; set --data-dir or REPOSEARCH_DATA_DIR")]
    HomeDirectoryUnavailable,

    #[error("could not read config file {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("could not parse config file {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },

    #[error("invalid config value for {field}: {reason}")]
    InvalidValue {
        field: &'static str,
        reason: &'static str,
    },

    #[error("could not serialize default config: {0}")]
    Serialize(#[from] toml::ser::Error),

    #[error("could not write config file {path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

pub fn default_data_dir() -> Result<PathBuf, ConfigError> {
    if let Some(home) = env::var_os("HOME") {
        return Ok(PathBuf::from(home).join(".local/share/reposearch"));
    }
    Err(ConfigError::HomeDirectoryUnavailable)
}

pub fn resolve_data_dir(cli_data_dir: Option<&Path>) -> Result<PathBuf, ConfigError> {
    if let Some(path) = cli_data_dir {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = env::var_os("REPOSEARCH_DATA_DIR") {
        if !path.is_empty() {
            return Ok(PathBuf::from(path));
        }
    }
    default_data_dir()
}

pub fn load(data_dir: &Path) -> Result<Config, ConfigError> {
    let path = data_dir.join("config.toml");
    if !path.exists() {
        let config = Config::default();
        config.validate()?;
        return Ok(config);
    }
    let contents = fs::read_to_string(&path).map_err(|source| ConfigError::Read {
        path: path.clone(),
        source,
    })?;
    let config: Config =
        toml::from_str(&contents).map_err(|source| ConfigError::Parse { path, source })?;
    config.validate()?;
    Ok(config)
}

pub fn write_default(data_dir: &Path) -> Result<(), ConfigError> {
    fs::create_dir_all(data_dir).map_err(|source| ConfigError::Write {
        path: data_dir.to_path_buf(),
        source,
    })?;
    let path = data_dir.join("config.toml");
    if !path.exists() {
        let contents = toml::to_string_pretty(&Config::default())?;
        fs::write(&path, contents).map_err(|source| ConfigError::Write { path, source })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn defaults_match_spec() {
        let config = Config::default();
        assert_eq!(config.max_file_size_bytes, 1024 * 1024);
        assert_eq!(config.chunk_lines, 100);
        assert_eq!(config.chunk_max_bytes, 32768);
        assert_eq!(config.chunk_overlap_lines, 8);
        assert_eq!(config.chunk_overlap_bytes, 4096);
        assert_eq!(config.max_fallback_scan_bytes, 128 * 1024 * 1024);
        assert_eq!(config.max_snippet_lines, 200);
        assert_eq!(config.max_snippet_bytes, 65536);
    }

    #[test]
    fn zero_value_is_rejected() {
        let config = Config {
            indexer_threads: 0,
            ..Config::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn cli_data_dir_has_priority() {
        let cli = Path::new("/tmp/reposearch-test");
        assert_eq!(resolve_data_dir(Some(cli)).unwrap(), cli);
    }
}
