//! GUI preference persistence for `<data-dir>/gui.toml` (SPEC D-03, STORIES S-04).
//!
//! `gui.toml` is deliberately separate from `config.toml`: it uses a distinct
//! schema and file name so the CLI's `deny_unknown_fields` config never has to
//! accommodate GUI preferences.
//!
//! # Non-sensitive-only invariant
//!
//! `GuiConfig` persists UI preferences only: the active view, pane fractions,
//! theme, editor preset name, and an argv-only editor template. It has **no**
//! field capable of holding query text, search history, snippets, source
//! content, or absolute repository paths (FT-40). `deny_unknown_fields` plus
//! the schema allowlist test keep the persisted surface exactly that small.
//!
//! # Atomic writes
//!
//! [`save`] serializes to `gui.toml.tmp` in the same directory, calls
//! `fsync` on the temporary file, then `rename`s it over `gui.toml`. A reader
//! therefore sees either the previous complete file or the new complete file,
//! never a partial write.
//!
//! # Malformed files
//!
//! [`load`] never fails merely because the file is malformed, carries unknown
//! fields, or holds semantically invalid values. In every such case the
//! original bytes are copied to `gui.toml.bak` (and fsynced) before returning
//! [`GuiConfig::default`] plus a [`GuiConfigWarning`], matching STORIES S-04.

use std::{
    fs::{self, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// File name used inside the data directory (never mixed with `config.toml`).
pub const FILE_NAME: &str = "gui.toml";
/// Backup file name written when a malformed `gui.toml` is encountered.
pub const BACKUP_FILE_NAME: &str = "gui.toml.bak";
/// Temporary file name used by the atomic [tmp, fsync, rename] write sequence.
pub const TEMP_FILE_NAME: &str = "gui.toml.tmp";

/// Default editor preset name. S-12 resolves the effective editor preset.
const DEFAULT_EDITOR_PRESET_NAME: &str = "system";

/// Maximum accepted `editor_preset_name` length, in bytes.
const MAX_EDITOR_PRESET_NAME_BYTES: usize = 64;
/// Maximum number of argv template tokens accepted for a custom editor.
const MAX_EDITOR_ARGV_TOKENS: usize = 32;
/// Maximum length of a single argv template token, in bytes.
const MAX_EDITOR_TOKEN_BYTES: usize = 1024;
/// Tolerance for pane fractions summing to 1.0.
const PANE_SIZE_SUM_TOLERANCE: f64 = 1e-3;

/// Primary split-view mode persisted across sessions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewMode {
    /// Split view: treemap, match list, and live preview.
    #[default]
    Split,
    /// Treemap heatmap view.
    Treemap,
    /// Branching tree canvas view.
    TreeCanvas,
}

/// UI theme selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Theme {
    /// The default Obsidian dark theme.
    #[default]
    Obsidian,
    /// Follow the operating system's light/dark preference.
    System,
}

/// Width fractions for the three split-view panes.
///
/// Fractions are relative to the usable viewport width and must be finite,
/// strictly between 0 and 1, and sum to 1.0 (within a small serialization
/// tolerance). They describe preference only; no absolute coordinates are
/// persisted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PaneSizes {
    /// Treemap/repository tree pane fraction.
    pub tree: f64,
    /// Match-list pane fraction.
    pub matches: f64,
    /// Live-preview pane fraction.
    pub preview: f64,
}

impl Default for PaneSizes {
    fn default() -> Self {
        Self {
            tree: 0.28,
            matches: 0.36,
            preview: 0.36,
        }
    }
}

impl PaneSizes {
    /// Validates pane fractions. See [`GuiConfig::validate`].
    pub fn validate(&self) -> Result<(), GuiConfigError> {
        for (field, value) in [
            ("pane_sizes.tree", self.tree),
            ("pane_sizes.matches", self.matches),
            ("pane_sizes.preview", self.preview),
        ] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(GuiConfigError::InvalidValue {
                    field,
                    reason: format!("must be a finite fraction between 0 and 1 (got {value})"),
                });
            }
        }
        let sum = self.tree + self.matches + self.preview;
        if (sum - 1.0).abs() > PANE_SIZE_SUM_TOLERANCE {
            return Err(GuiConfigError::InvalidValue {
                field: "pane_sizes",
                reason: format!("fractions must sum to 1.0 (got {sum})"),
            });
        }
        Ok(())
    }
}

/// Persisted GUI preferences.
///
/// This is the complete persisted schema. There is intentionally no field for
/// query text, search history, snippets, source bytes, or repository paths.
/// `deny_unknown_fields` rejects any attempt to add one via the file, which
/// then flows through the malformed-file fallback (backup + defaults).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuiConfig {
    /// Last active view mode.
    pub view_mode: ViewMode,
    /// Split-view pane width fractions.
    pub pane_sizes: PaneSizes,
    /// UI theme.
    pub theme: Theme,
    /// Named editor preset (validated as a short identifier, not free text).
    pub editor_preset_name: String,
    /// Optional argv-only custom editor template.
    ///
    /// Tokens may contain only the placeholders `{path}`, `{line}`, and
    /// `{col}`; at least one token must contain `{path}`. Values are executed
    /// argv-only in S-12 (never passed through a shell), and shell executables
    /// are rejected here so a template can never reintroduce shell parsing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_editor_argv_template: Option<Vec<String>>,
}

impl Default for GuiConfig {
    fn default() -> Self {
        Self {
            view_mode: ViewMode::default(),
            pane_sizes: PaneSizes::default(),
            theme: Theme::default(),
            editor_preset_name: DEFAULT_EDITOR_PRESET_NAME.to_owned(),
            custom_editor_argv_template: None,
        }
    }
}

impl GuiConfig {
    /// Validates semantic constraints that TOML deserialization cannot express.
    ///
    /// Structural/type errors and unknown fields are surfaced by `serde`
    /// during [`load`]. This method covers value ranges, the editor preset
    /// name allowlist, and argv template placeholder rules.
    pub fn validate(&self) -> Result<(), GuiConfigError> {
        self.pane_sizes.validate()?;
        validate_editor_preset_name(&self.editor_preset_name)?;
        if let Some(template) = &self.custom_editor_argv_template {
            validate_editor_argv_template(template)?;
        }
        Ok(())
    }
}

/// Warning returned when `gui.toml` was malformed and defaults were used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiConfigWarning {
    /// Path of the malformed file that was left in place.
    pub path: PathBuf,
    /// Path of the preserved copy of the malformed bytes.
    pub backup_path: PathBuf,
    /// Human-readable parse/validation failure reason.
    pub reason: String,
}

/// Result of [`load`]: the effective config plus an optional fallback warning.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedGuiConfig {
    /// Effective configuration (defaults when `warning` is `Some`).
    pub config: GuiConfig,
    /// Present only when the file was malformed and `gui.toml.bak` was written.
    pub warning: Option<GuiConfigWarning>,
}

/// Errors from loading or saving GUI preferences.
#[derive(Debug, Error)]
pub enum GuiConfigError {
    /// The config file exists but could not be read.
    #[error("could not read GUI config file {path}: {source}")]
    Read {
        /// File that could not be read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// A malformed file could not be preserved as `gui.toml.bak`.
    #[error("could not preserve malformed GUI config {path} as {backup_path}: {source}")]
    Backup {
        /// Malformed source file.
        path: PathBuf,
        /// Intended backup destination.
        backup_path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// The config path exists but is not a regular file.
    #[error("GUI config path is not a regular file: {path}")]
    NotAFile {
        /// Offending path.
        path: PathBuf,
    },

    /// A semantically invalid value was supplied.
    #[error("invalid GUI config value for {field}: {reason}")]
    InvalidValue {
        /// Dotted field name.
        field: &'static str,
        /// Why the value was rejected.
        reason: String,
    },

    /// Serialization of [`GuiConfig`] failed (should be unreachable).
    #[error("could not serialize GUI config: {0}")]
    Serialize(#[from] toml::ser::Error),

    /// Writing or atomically replacing the config file failed.
    #[error("could not write GUI config file {path}: {source}")]
    Write {
        /// Final destination path.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Returns `<data_dir>/gui.toml`.
pub fn path(data_dir: &Path) -> PathBuf {
    data_dir.join(FILE_NAME)
}

/// Returns `<data_dir>/gui.toml.bak`.
pub fn backup_path(data_dir: &Path) -> PathBuf {
    data_dir.join(BACKUP_FILE_NAME)
}

/// Loads `<data_dir>/gui.toml`, falling back to defaults on malformed input.
///
/// A missing file yields defaults with no warning and does not create a file.
/// A malformed, unknown-field, non-UTF-8, or semantically invalid file is
/// copied to `gui.toml.bak` (fsynced) before defaults are returned with a
/// [`GuiConfigWarning`]. The malformed original is left untouched so a user
/// can inspect it; the next successful [`save`] replaces it atomically.
pub fn load(data_dir: &Path) -> Result<LoadedGuiConfig, GuiConfigError> {
    let file_path = path(data_dir);
    let bytes = match fs::read(&file_path) {
        Ok(bytes) => bytes,
        Err(source) if source.kind() == ErrorKind::NotFound => {
            let config = GuiConfig::default();
            debug_assert!(
                config.validate().is_ok(),
                "default GUI config must be valid"
            );
            return Ok(LoadedGuiConfig {
                config,
                warning: None,
            });
        }
        Err(source) => {
            return Err(GuiConfigError::Read {
                path: file_path,
                source,
            });
        }
    };

    let contents = match String::from_utf8(bytes) {
        Ok(contents) => contents,
        Err(error) => {
            return malformed_fallback(
                data_dir,
                &file_path,
                format!("file is not valid UTF-8: {error}"),
            );
        }
    };

    match toml::from_str::<GuiConfig>(&contents) {
        Ok(config) => match config.validate() {
            Ok(()) => Ok(LoadedGuiConfig {
                config,
                warning: None,
            }),
            Err(error) => malformed_fallback(data_dir, &file_path, error.to_string()),
        },
        Err(error) => malformed_fallback(data_dir, &file_path, error.to_string()),
    }
}

/// Atomically writes `<data_dir>/gui.toml` and returns once it is durable.
///
/// If an existing `gui.toml` is malformed or invalid, its bytes are first
/// preserved as `gui.toml.bak`. The write sequence is: create
/// `gui.toml.tmp` (exclusive), write, `fsync`, `rename` over `gui.toml`, then
/// a best-effort directory `fsync`. The temporary file is removed and the
/// final file is left untouched if any step fails.
pub fn save(data_dir: &Path, config: &GuiConfig) -> Result<(), GuiConfigError> {
    config.validate()?;

    fs::create_dir_all(data_dir).map_err(|source| GuiConfigError::Write {
        path: data_dir.to_path_buf(),
        source,
    })?;

    let file_path = path(data_dir);

    // Preserve a malformed existing file before replacing it, so `save` is
    // also safe when called without a preceding `load` (e.g. tests or a
    // future auto-save path).
    match fs::metadata(&file_path) {
        Ok(metadata) if metadata.is_dir() => {
            return Err(GuiConfigError::NotAFile { path: file_path });
        }
        Ok(_) => {
            let existing_is_valid = fs::read_to_string(&file_path)
                .ok()
                .and_then(|contents| toml::from_str::<GuiConfig>(&contents).ok())
                .is_some_and(|existing| existing.validate().is_ok());
            if !existing_is_valid {
                preserve_backup(&file_path, &backup_path(data_dir))?;
            }
        }
        Err(source) if source.kind() == ErrorKind::NotFound => {}
        Err(source) => {
            return Err(GuiConfigError::Read {
                path: file_path,
                source,
            });
        }
    }

    let contents = toml::to_string_pretty(config)?;
    atomic_write(&file_path, &contents)
}

/// Copies a malformed file to its `.bak` sibling and fsyncs the copy.
fn preserve_backup(source_path: &Path, target_path: &Path) -> Result<(), GuiConfigError> {
    let backup_error = |source: std::io::Error| GuiConfigError::Backup {
        path: source_path.to_path_buf(),
        backup_path: target_path.to_path_buf(),
        source,
    };
    fs::copy(source_path, target_path).map_err(backup_error)?;
    let backup = OpenOptions::new()
        .read(true)
        .open(target_path)
        .map_err(backup_error)?;
    backup.sync_all().map_err(backup_error)?;
    Ok(())
}

/// Shared malformed-file path: preserve the original, then return defaults.
fn malformed_fallback(
    data_dir: &Path,
    file_path: &Path,
    reason: String,
) -> Result<LoadedGuiConfig, GuiConfigError> {
    let preserved_path = backup_path(data_dir);
    preserve_backup(file_path, &preserved_path)?;
    Ok(LoadedGuiConfig {
        config: GuiConfig::default(),
        warning: Some(GuiConfigWarning {
            path: file_path.to_path_buf(),
            backup_path: preserved_path,
            reason,
        }),
    })
}

/// Writes `contents` to a same-directory temporary file, fsyncs, then renames.
fn atomic_write(file_path: &Path, contents: &str) -> Result<(), GuiConfigError> {
    let directory = file_path.parent().unwrap_or_else(|| Path::new("."));
    let temp_path = directory.join(TEMP_FILE_NAME);

    match fs::remove_file(&temp_path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(source) => {
            return Err(GuiConfigError::Write {
                path: file_path.to_path_buf(),
                source,
            });
        }
    }

    let result = (|| {
        // `create_new` refuses to follow a pre-existing symlink planted at the
        // temporary path; the stale entry was unlinked above.
        let mut temporary = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        temporary.write_all(contents.as_bytes())?;
        temporary.sync_all()?;
        drop(temporary);
        fs::rename(&temp_path, file_path)?;
        Ok::<(), std::io::Error>(())
    })();

    if let Err(source) = result {
        let _ = fs::remove_file(&temp_path);
        return Err(GuiConfigError::Write {
            path: file_path.to_path_buf(),
            source,
        });
    }

    // Best effort: persist the directory entry. Some filesystems reject
    // fsync on directories; the file-level fsync + rename above already
    // satisfy the required atomic-write contract.
    if let Ok(directory_handle) = OpenOptions::new().read(true).open(directory) {
        let _ = directory_handle.sync_all();
    }

    Ok(())
}

fn validate_editor_preset_name(name: &str) -> Result<(), GuiConfigError> {
    if name.is_empty() {
        return Err(GuiConfigError::InvalidValue {
            field: "editor_preset_name",
            reason: "must not be empty".to_owned(),
        });
    }
    if name.len() > MAX_EDITOR_PRESET_NAME_BYTES {
        return Err(GuiConfigError::InvalidValue {
            field: "editor_preset_name",
            reason: format!(
                "must be at most {MAX_EDITOR_PRESET_NAME_BYTES} bytes (got {})",
                name.len()
            ),
        });
    }
    if !name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(GuiConfigError::InvalidValue {
            field: "editor_preset_name",
            reason: "must contain only ASCII letters, digits, '-', '_', or '.'".to_owned(),
        });
    }
    Ok(())
}

fn validate_editor_argv_template(tokens: &[String]) -> Result<(), GuiConfigError> {
    if tokens.is_empty() {
        return Err(GuiConfigError::InvalidValue {
            field: "custom_editor_argv_template",
            reason: "must contain at least the editor executable".to_owned(),
        });
    }
    if tokens.len() > MAX_EDITOR_ARGV_TOKENS {
        return Err(GuiConfigError::InvalidValue {
            field: "custom_editor_argv_template",
            reason: format!(
                "must contain at most {MAX_EDITOR_ARGV_TOKENS} argv tokens (got {})",
                tokens.len()
            ),
        });
    }
    if is_shell_executable(&tokens[0]) {
        return Err(GuiConfigError::InvalidValue {
            field: "custom_editor_argv_template",
            reason: "must invoke an editor directly, not a shell".to_owned(),
        });
    }

    let mut has_path_placeholder = false;
    for (index, token) in tokens.iter().enumerate() {
        if token.trim().is_empty() {
            return Err(GuiConfigError::InvalidValue {
                field: "custom_editor_argv_template",
                reason: format!("argv token {index} must not be empty or whitespace"),
            });
        }
        if token.len() > MAX_EDITOR_TOKEN_BYTES {
            return Err(GuiConfigError::InvalidValue {
                field: "custom_editor_argv_template",
                reason: format!(
                    "argv token {index} must be at most {MAX_EDITOR_TOKEN_BYTES} bytes"
                ),
            });
        }
        if token.chars().any(char::is_control) {
            return Err(GuiConfigError::InvalidValue {
                field: "custom_editor_argv_template",
                reason: format!("argv token {index} must not contain control characters"),
            });
        }
        validate_placeholders(token, index, &mut has_path_placeholder)?;
    }

    if !has_path_placeholder {
        return Err(GuiConfigError::InvalidValue {
            field: "custom_editor_argv_template",
            reason: "must contain a {path} placeholder".to_owned(),
        });
    }
    Ok(())
}

/// Validates `{...}` placeholders, allowing embedding (`{path}:{line}:{col}`).
fn validate_placeholders(
    token: &str,
    index: usize,
    has_path_placeholder: &mut bool,
) -> Result<(), GuiConfigError> {
    let mut remaining = token;
    loop {
        match remaining.find('{') {
            Some(open) => {
                if remaining[..open].contains('}') {
                    return Err(GuiConfigError::InvalidValue {
                        field: "custom_editor_argv_template",
                        reason: format!("argv token {index} contains an unmatched '}}'"),
                    });
                }
                let after_open = &remaining[open + 1..];
                let Some(close) = after_open.find('}') else {
                    return Err(GuiConfigError::InvalidValue {
                        field: "custom_editor_argv_template",
                        reason: format!("argv token {index} contains an unclosed '{{'"),
                    });
                };
                match &after_open[..close] {
                    "path" => *has_path_placeholder = true,
                    "line" | "col" => {}
                    unknown => {
                        return Err(GuiConfigError::InvalidValue {
                            field: "custom_editor_argv_template",
                            reason: format!(
                                "argv token {index} uses unsupported placeholder \
                                 '{{{unknown}}}'; only {{path}}, {{line}}, and {{col}} are allowed"
                            ),
                        });
                    }
                }
                remaining = &after_open[close + 1..];
            }
            None => {
                if remaining.contains('}') {
                    return Err(GuiConfigError::InvalidValue {
                        field: "custom_editor_argv_template",
                        reason: format!("argv token {index} contains an unmatched '}}'"),
                    });
                }
                return Ok(());
            }
        }
    }
}

fn is_shell_executable(token: &str) -> bool {
    let file_name = Path::new(token)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(token);
    matches!(
        file_name,
        "sh" | "bash" | "dash" | "zsh" | "ksh" | "csh" | "tcsh" | "fish" | "busybox"
    )
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        env,
        path::{Path, PathBuf},
        process,
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let unique = format!(
                "reposearch-gui-core-config-{tag}-{}-{nanos}-{}",
                process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            );
            let path = env::temp_dir().join(unique);
            fs::create_dir_all(&path).expect("create temp data dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn file(&self) -> PathBuf {
            path(self.path())
        }

        fn backup(&self) -> PathBuf {
            backup_path(self.path())
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_raw(dir: &TempDir, contents: &str) {
        fs::write(dir.file(), contents).expect("write raw gui.toml");
    }

    fn custom_config() -> GuiConfig {
        GuiConfig {
            view_mode: ViewMode::TreeCanvas,
            pane_sizes: PaneSizes {
                tree: 0.2,
                matches: 0.5,
                preview: 0.3,
            },
            theme: Theme::System,
            editor_preset_name: "custom".to_owned(),
            custom_editor_argv_template: Some(vec![
                "cursor".to_owned(),
                "--goto".to_owned(),
                "{path}:{line}:{col}".to_owned(),
            ]),
        }
    }

    #[test]
    fn missing_file_loads_defaults_without_creating_one() {
        let dir = TempDir::new("missing");
        let loaded = load(dir.path()).expect("load missing config");
        assert_eq!(loaded.config, GuiConfig::default());
        assert!(loaded.warning.is_none());
        assert!(!dir.file().exists(), "load must not create gui.toml");
    }

    #[test]
    fn default_config_round_trips() {
        let dir = TempDir::new("roundtrip-default");
        let config = GuiConfig::default();
        save(dir.path(), &config).expect("save default config");

        assert!(!dir.path().join(TEMP_FILE_NAME).exists());
        let loaded = load(dir.path()).expect("load default config");
        assert_eq!(loaded.config, config);
        assert!(loaded.warning.is_none());
    }

    #[test]
    fn custom_config_round_trips() {
        let dir = TempDir::new("roundtrip-custom");
        let config = custom_config();
        save(dir.path(), &config).expect("save custom config");

        let loaded = load(dir.path()).expect("load custom config");
        assert_eq!(loaded.config, config);
        assert!(loaded.warning.is_none());
    }

    #[test]
    fn partial_file_uses_per_field_defaults() {
        let dir = TempDir::new("partial");
        write_raw(&dir, "theme = \"system\"\nview_mode = \"treemap\"\n");

        let loaded = load(dir.path()).expect("load partial config");
        assert!(loaded.warning.is_none());
        assert_eq!(loaded.config.theme, Theme::System);
        assert_eq!(loaded.config.view_mode, ViewMode::Treemap);
        assert_eq!(loaded.config.pane_sizes, PaneSizes::default());
        assert_eq!(loaded.config.editor_preset_name, DEFAULT_EDITOR_PRESET_NAME);
        assert_eq!(loaded.config.custom_editor_argv_template, None);
        assert!(!dir.backup().exists());
    }

    #[test]
    fn malformed_file_falls_back_and_preserves_backup() {
        let dir = TempDir::new("malformed");
        let original = "view_mode = \"definitely-not-a-mode\"\n[unterminated\n";
        write_raw(&dir, original);

        let loaded = load(dir.path()).expect("malformed load still succeeds");
        assert_eq!(loaded.config, GuiConfig::default());

        let warning = loaded.warning.expect("malformed file must warn");
        assert_eq!(warning.path, dir.file());
        assert_eq!(warning.backup_path, dir.backup());
        assert!(!warning.reason.is_empty());
        assert_eq!(
            fs::read_to_string(dir.backup()).expect("read backup"),
            original
        );
        assert_eq!(
            fs::read_to_string(dir.file()).expect("original left in place"),
            original
        );
    }

    #[test]
    fn unknown_field_falls_back_and_preserves_backup() {
        let dir = TempDir::new("unknown-field");
        let original = concat!(
            "view_mode = \"split\"\n",
            "theme = \"obsidian\"\n",
            "editor_preset_name = \"vscode\"\n",
            "search_history = [\"ghp_testtoken1234567890\"]\n",
        );
        write_raw(&dir, original);

        let loaded = load(dir.path()).expect("unknown field load still succeeds");
        assert_eq!(loaded.config, GuiConfig::default());
        assert!(loaded.warning.is_some());
        assert_eq!(
            fs::read_to_string(dir.backup()).expect("read backup"),
            original
        );
    }

    #[test]
    fn invalid_values_fall_back_and_preserve_backup() {
        let dir = TempDir::new("invalid-values");
        let original = concat!(
            "view_mode = \"split\"\n",
            "theme = \"obsidian\"\n",
            "editor_preset_name = \"vscode\"\n",
            "[pane_sizes]\n",
            "tree = 2.0\n",
            "matches = 0.4\n",
            "preview = 0.3\n",
        );
        write_raw(&dir, original);

        let loaded = load(dir.path()).expect("invalid value load still succeeds");
        assert_eq!(loaded.config, GuiConfig::default());
        let warning = loaded.warning.expect("invalid values must warn");
        assert!(
            warning.reason.contains("pane_sizes"),
            "warning should name the invalid field: {}",
            warning.reason
        );
        assert_eq!(
            fs::read_to_string(dir.backup()).expect("read backup"),
            original
        );
    }

    #[test]
    fn save_preserves_malformed_existing_file_before_overwrite() {
        let dir = TempDir::new("save-preserves");
        let original = "this is not = valid toml [[[\n";
        write_raw(&dir, original);

        save(dir.path(), &GuiConfig::default()).expect("save over malformed file");
        assert_eq!(
            fs::read_to_string(dir.backup()).expect("read backup"),
            original
        );
        let loaded = load(dir.path()).expect("load replaced config");
        assert_eq!(loaded.config, GuiConfig::default());
        assert!(loaded.warning.is_none(), "replaced file must be valid");
    }

    #[test]
    fn save_does_not_back_up_a_valid_existing_file() {
        let dir = TempDir::new("save-valid");
        save(dir.path(), &GuiConfig::default()).expect("first save");
        save(dir.path(), &custom_config()).expect("second save");
        assert!(
            !dir.backup().exists(),
            "a valid config must not be copied to gui.toml.bak"
        );
    }

    #[test]
    fn save_creates_missing_data_directories() {
        let dir = TempDir::new("missing-dirs");
        let nested = dir.path().join("a").join("b");
        save(&nested, &GuiConfig::default()).expect("save into nested data dir");
        assert!(path(&nested).is_file());
        assert_eq!(
            load(&nested).expect("load nested config").config,
            GuiConfig::default()
        );
    }

    #[cfg(unix)]
    #[test]
    fn save_replaces_the_file_by_rename_not_in_place() {
        use std::os::unix::fs::MetadataExt;

        let dir = TempDir::new("atomic-rename");
        save(dir.path(), &GuiConfig::default()).expect("first save");
        let first_inode = fs::metadata(dir.file()).expect("stat first").ino();

        save(dir.path(), &custom_config()).expect("second save");
        let second_inode = fs::metadata(dir.file()).expect("stat second").ino();

        assert_ne!(
            first_inode, second_inode,
            "atomic writes must rename a new inode over gui.toml"
        );
    }

    #[test]
    fn editor_template_accepts_supported_placeholders() {
        for template in [
            vec!["code".to_owned(), "{path}".to_owned()],
            vec![
                "code".to_owned(),
                "--goto".to_owned(),
                "{path}:{line}:{col}".to_owned(),
            ],
            vec![
                "/usr/local/bin/zed".to_owned(),
                "--line-column".to_owned(),
                "{line}".to_owned(),
                "{col}".to_owned(),
                "{path}".to_owned(),
            ],
        ] {
            let config = GuiConfig {
                custom_editor_argv_template: Some(template),
                ..GuiConfig::default()
            };
            config.validate().expect("template should be valid");
        }
    }

    #[test]
    fn editor_template_rejects_unknown_or_unbalanced_placeholders() {
        for (template, needle) in [
            (vec!["code".to_owned(), "{cwd}".to_owned()], "unsupported"),
            (vec!["code".to_owned(), "{path".to_owned()], "unclosed"),
            (vec!["code".to_owned(), "path}".to_owned()], "unmatched"),
            (vec!["code".to_owned(), "{path}}".to_owned()], "unmatched"),
        ] {
            let config = GuiConfig {
                custom_editor_argv_template: Some(template),
                ..GuiConfig::default()
            };
            let error = config.validate().expect_err("template must be rejected");
            assert!(
                error.to_string().contains(needle),
                "expected {needle:?} in {error}"
            );
        }
    }

    #[test]
    fn editor_template_requires_a_path_placeholder() {
        let config = GuiConfig {
            custom_editor_argv_template: Some(vec![
                "code".to_owned(),
                "--wait".to_owned(),
                "{line}".to_owned(),
            ]),
            ..GuiConfig::default()
        };
        let error = config
            .validate()
            .expect_err("missing {path} must be rejected");
        assert!(error.to_string().contains("{path}"), "{error}");
    }

    #[test]
    fn editor_template_rejects_shells_empty_tokens_and_controls() {
        for template in [
            vec!["sh".to_owned(), "-c".to_owned(), "code {path}".to_owned()],
            vec!["/bin/bash".to_owned(), "{path}".to_owned()],
            vec!["code".to_owned(), String::new()],
            vec!["code".to_owned(), "   ".to_owned()],
            vec!["co\nde".to_owned(), "{path}".to_owned()],
            Vec::new(),
        ] {
            let config = GuiConfig {
                custom_editor_argv_template: Some(template),
                ..GuiConfig::default()
            };
            assert!(
                config.validate().is_err(),
                "template must be rejected: {:?}",
                config.custom_editor_argv_template
            );
        }
    }

    #[test]
    fn editor_preset_name_is_a_short_identifier() {
        for valid in ["system", "vscode", "zed", "my_preset-1.2"] {
            let config = GuiConfig {
                editor_preset_name: valid.to_owned(),
                ..GuiConfig::default()
            };
            config.validate().expect("preset name should be valid");
        }
        for invalid in ["", "vs code", "code;rm -rf /", "é", "/usr/bin/code"] {
            let config = GuiConfig {
                editor_preset_name: invalid.to_owned(),
                ..GuiConfig::default()
            };
            assert!(config.validate().is_err(), "{invalid:?} should be rejected");
        }
        let long = "a".repeat(MAX_EDITOR_PRESET_NAME_BYTES + 1);
        let config = GuiConfig {
            editor_preset_name: long,
            ..GuiConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn pane_sizes_must_be_finite_bounded_and_sum_to_one() {
        PaneSizes::default().validate().expect("defaults are valid");

        let valid = PaneSizes {
            tree: 0.25,
            matches: 0.35,
            preview: 0.4,
        };
        valid.validate().expect("sum-to-one fractions are valid");

        for invalid in [
            PaneSizes {
                tree: 0.0,
                ..PaneSizes::default()
            },
            PaneSizes {
                tree: -0.1,
                matches: 0.7,
                preview: 0.4,
            },
            PaneSizes {
                tree: 1.0,
                matches: 0.0,
                preview: 0.0,
            },
            PaneSizes {
                tree: f64::NAN,
                matches: 0.5,
                preview: 0.5,
            },
            PaneSizes {
                tree: f64::INFINITY,
                matches: 0.5,
                preview: 0.5,
            },
            PaneSizes {
                tree: 0.1,
                matches: 0.1,
                preview: 0.1,
            },
        ] {
            assert!(
                invalid.validate().is_err(),
                "{invalid:?} should be rejected"
            );
        }
    }

    #[test]
    fn schema_allowlist_is_exact() {
        let serialized = toml::to_string_pretty(&custom_config()).expect("serialize config");
        let value: toml::Value = toml::from_str(&serialized).expect("parse serialized config");
        let table = value.as_table().expect("top-level table");

        let top_level: BTreeMap<&str, &toml::Value> = table
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .collect();
        assert_eq!(
            top_level.keys().copied().collect::<Vec<_>>(),
            vec![
                "custom_editor_argv_template",
                "editor_preset_name",
                "pane_sizes",
                "theme",
                "view_mode",
            ]
        );

        let panes = table["pane_sizes"].as_table().expect("pane_sizes table");
        assert_eq!(
            panes.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["matches", "preview", "tree"]
        );

        for forbidden in [
            "query",
            "snippet",
            "search_history",
            "last_query",
            "source",
            "content",
            "rel_path",
            "file_path",
            "repo_path",
        ] {
            assert!(
                !table.contains_key(forbidden),
                "gui.toml schema must not contain {forbidden:?}"
            );
        }
    }

    #[test]
    fn gui_config_struct_has_no_free_form_content_fields() {
        const SOURCE: &str = include_str!("config.rs");
        let start = SOURCE
            .find("pub struct GuiConfig {")
            .expect("GuiConfig struct present");
        let tail = &SOURCE[start..];
        let end = tail.find("\n}").expect("GuiConfig struct terminator");
        let body = &tail[..end];

        let mut fields = BTreeMap::new();
        for line in body.lines().skip(1) {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("pub ") else {
                continue;
            };
            let Some((name, ty)) = rest.split_once(':') else {
                continue;
            };
            fields.insert(name.trim(), ty.trim().trim_end_matches(','));
        }

        let expected = BTreeMap::from([
            ("view_mode", "ViewMode"),
            ("pane_sizes", "PaneSizes"),
            ("theme", "Theme"),
            ("editor_preset_name", "String"),
            ("custom_editor_argv_template", "Option<Vec<String>>"),
        ]);
        assert_eq!(fields, expected, "GuiConfig field allowlist changed");

        assert!(
            !body.contains("Vec<u8>"),
            "GuiConfig must not hold arbitrary byte buffers"
        );
        for forbidden in [
            "query",
            "snippet",
            "search_history",
            "last_query",
            "source_content",
            "rel_path",
        ] {
            assert!(
                !body.contains(forbidden),
                "GuiConfig must not contain {forbidden:?}"
            );
        }
    }

    #[test]
    fn persisted_config_contains_no_query_snippet_or_source_material() {
        let dir = TempDir::new("no-content");
        let config = GuiConfig {
            view_mode: ViewMode::Treemap,
            ..GuiConfig::default()
        };
        save(dir.path(), &config).expect("save preferences");

        let persisted = fs::read_to_string(dir.file()).expect("read gui.toml");
        for sentinel in [
            "ghp_testtoken1234567890",
            "AKIAIOSFODNN7EXAMPLE",
            "-----BEGIN",
            "fn secret_marker",
            "src/secret.rs",
            "unique-query-text",
        ] {
            assert!(
                !persisted.contains(sentinel),
                "gui.toml leaked {sentinel:?}"
            );
        }

        let value: toml::Value = toml::from_str(&persisted).expect("gui.toml is TOML");
        for forbidden in [
            "query",
            "snippet",
            "search_history",
            "last_query",
            "source",
            "content",
            "rel_path",
            "file_path",
        ] {
            assert!(
                value.get(forbidden).is_none(),
                "gui.toml gained forbidden key {forbidden:?}"
            );
        }

        // A file that tries to smuggle content through an unknown field must
        // be rejected (and backed up), and the next save must still leak none.
        let smuggling = "query = \"ghp_testtoken1234567890\"\n";
        write_raw(&dir, smuggling);
        let loaded = load(dir.path()).expect("smuggling file falls back");
        assert_eq!(loaded.config, GuiConfig::default());
        save(dir.path(), &loaded.config).expect("save fallback config");

        let persisted = fs::read_to_string(dir.file()).expect("read gui.toml");
        assert!(!persisted.contains("ghp_testtoken1234567890"));
        assert_eq!(
            fs::read_to_string(dir.backup()).expect("read backup"),
            smuggling
        );
    }
}
