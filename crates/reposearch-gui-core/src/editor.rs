#![forbid(unsafe_code)]

//! Safe editor-command construction and launch (SPEC D-11, STORIES S-12).
//!
//! # Security model
//!
//! All previews, snippets, minimaps, and symbols rendered *inside* the GUI are
//! read through the jailed, identity-pinned [`reposearch::snippet::read_verified_file`]
//! path. Opening an external editor is different: `code`, `cursor`, `zed`, and
//! `$EDITOR` are unmodified same-UID processes that need a real pathname (for
//! saves, language detection, and IPC forwarding to an already-running editor
//! daemon). Handing them a per-process descriptor path is broken across
//! `O_CLOEXEC`, child PID resolution, parent descriptor lifetime, and editor
//! daemon IPC, so this module deliberately never does that.
//!
//! Instead, [`EditorLauncher`] enforces the strongest sound *pre-spawn*
//! contract uniformly on Linux and macOS:
//!
//! 1. Re-apply [`Policy::check_rel_path`] and [`Policy::is_extra_ignored`].
//! 2. Re-open the repository root through [`secure_fs::open_repo_root`] pinned
//!    to the persisted `(root_dev, root_ino)` identity.
//! 3. Resolve the target through [`secure_fs::resolve_regular_file`]
//!    (`O_NOFOLLOW` traversal, regular files only) and record the fresh live
//!    `(dev, ino)`.
//! 4. Read and verify the complete file through
//!    [`reposearch::snippet::read_verified_file`], including its whole-file
//!    secret scan and full-buffer binary/NUL rejection.
//! 5. Build a canonical absolute path and an argv-only command, rejecting
//!    control characters, flag/`+cmd`-style basenames, and ambiguous
//!    `path:line:col` grammars.
//! 6. Immediately before spawning, re-resolve the target with zero reads and
//!    abort with [`EditorError::TargetChanged`] if the root or file identity
//!    changed (symlink swap, atomic rename, ancestor replacement, unlink).
//!
//! The command is always [`Command::new`] plus `.args(...)`; no shell is ever
//! invoked and no shell string is ever assembled. `$EDITOR` is accepted only
//! as a single bare executable token.
//!
//! # External-process trust boundary
//!
//! A concurrent same-UID process can still mutate the filesystem after the
//! final pre-spawn check and before the external editor executes its own
//! `open()`. That window is outside any user-space launcher's OS trust
//! boundary on both Linux and macOS; it is explicitly documented in the
//! security model rather than falsely claimed closed.

use std::{
    env,
    ffi::{OsStr, OsString},
    io,
    os::{fd::AsFd, unix::ffi::OsStrExt},
    path::{Component, Path, PathBuf},
    process::{Child, Command, Stdio},
};

use reposearch::{
    config::Config,
    policy::{Policy, SkipReason},
    repo::RepoRecord,
    secure_fs::{self, JailError},
    snippet::{self, SnippetError},
};
use thiserror::Error;

use crate::config::GuiConfig;

/// Maximum argv template tokens accepted for a custom editor (matches S-04).
const MAX_CUSTOM_ARGV_TOKENS: usize = 32;
/// Maximum bytes accepted in one custom argv template token (matches S-04).
const MAX_CUSTOM_TOKEN_BYTES: usize = 1024;

/// Characters that make an `$EDITOR` value shell-like rather than a single
/// bare executable token.
const SHELL_METACHARACTERS: &[char] = &[
    ';', '|', '&', '$', '(', ')', '{', '}', '<', '>', '`', '\'', '"', '\\',
];

/// Which command grammar [`EditorPreset`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorPresetKind {
    /// Resolve the executable from the `$EDITOR` environment variable.
    System,
    /// VS Code (`code --goto file:line:col`).
    VsCode,
    /// Cursor (`cursor --goto file:line:col`).
    Cursor,
    /// Zed (`zed -- file:line:col`).
    Zed,
    /// A user-configured argv-only template.
    Custom,
}

/// A validated editor preset.
///
/// The preset stores an optional executable override. Built-in presets use
/// their canonical executable name (`code`, `cursor`, `zed`), while
/// [`EditorPreset::system`] resolves `$EDITOR` at launch time. Tests (and
/// integrations that keep an editor outside `$PATH`) can override the
/// executable with [`EditorPreset::with_program`] without changing the preset's
/// argv grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditorPreset {
    kind: EditorPresetKind,
    program: Option<OsString>,
    argv_template: Vec<String>,
}

impl EditorPreset {
    /// Resolve the executable from `$EDITOR` at launch time.
    pub fn system() -> Self {
        Self {
            kind: EditorPresetKind::System,
            program: None,
            argv_template: Vec::new(),
        }
    }

    /// VS Code preset (`code --goto path:line:col`).
    pub fn vscode() -> Self {
        Self {
            kind: EditorPresetKind::VsCode,
            program: Some(OsString::from("code")),
            argv_template: Vec::new(),
        }
    }

    /// Cursor preset (`cursor --goto path:line:col`).
    pub fn cursor() -> Self {
        Self {
            kind: EditorPresetKind::Cursor,
            program: Some(OsString::from("cursor")),
            argv_template: Vec::new(),
        }
    }

    /// Zed preset (`zed -- path:line:col`).
    pub fn zed() -> Self {
        Self {
            kind: EditorPresetKind::Zed,
            program: Some(OsString::from("zed")),
            argv_template: Vec::new(),
        }
    }

    /// Build a custom argv-only preset from a validated template.
    ///
    /// The first token is the executable; every token may use only the
    /// `{path}`, `{line}`, and `{col}` placeholders, and at least one token must
    /// contain `{path}`. Shell executables are rejected.
    pub fn custom(argv_template: Vec<String>) -> Result<Self, EditorError> {
        validate_custom_template(&argv_template)?;
        let program = argv_template
            .first()
            .map(|token| OsString::from(token.clone()));
        Ok(Self {
            kind: EditorPresetKind::Custom,
            program,
            argv_template,
        })
    }

    /// Override the executable while keeping the preset's argv grammar.
    ///
    /// This does not weaken any path or template validation; the override is
    /// re-validated by [`EditorLauncher::build_argv`].
    pub fn with_program(mut self, program: impl Into<OsString>) -> Self {
        self.program = Some(program.into());
        self
    }

    /// Resolve the preset named by `gui.toml`.
    pub fn from_gui_config(config: &GuiConfig) -> Result<Self, EditorError> {
        match config.editor_preset_name.to_ascii_lowercase().as_str() {
            "system" => Ok(Self::system()),
            "vscode" | "vs-code" | "code" => Ok(Self::vscode()),
            "cursor" => Ok(Self::cursor()),
            "zed" => Ok(Self::zed()),
            "custom" => {
                let template = config.custom_editor_argv_template.clone().ok_or_else(|| {
                    EditorError::InvalidCustomPreset {
                        reason: "the custom editor preset requires a \
                                 custom_editor_argv_template in gui.toml"
                            .to_owned(),
                    }
                })?;
                Self::custom(template)
            }
            other => Err(EditorError::UnknownPreset {
                name: other.to_owned(),
            }),
        }
    }

    /// The preset's grammar.
    pub fn kind(&self) -> EditorPresetKind {
        self.kind
    }

    /// The configured executable override, if any.
    pub fn program(&self) -> Option<&OsStr> {
        self.program.as_deref()
    }

    fn resolved_program(&self) -> Result<OsString, EditorError> {
        match &self.program {
            Some(program) => validate_program_token(program),
            None => resolve_editor_env(),
        }
    }

    fn build_args(
        &self,
        absolute_path: &Path,
        line: u32,
        col: u32,
    ) -> Result<(Vec<OsString>, bool), EditorError> {
        let path_has_colon = absolute_path.as_os_str().as_bytes().contains(&b':');

        match self.kind {
            EditorPresetKind::System => Ok((
                vec![OsString::from("--"), absolute_path.as_os_str().to_owned()],
                true,
            )),
            EditorPresetKind::VsCode | EditorPresetKind::Cursor => {
                if path_has_colon {
                    // VS Code-family CLIs use `--goto path:line:col`; there is
                    // no escaping for a colon inside the pathname. Opening the
                    // plain positional path after `--` is the documented
                    // colon-safe fallback and deliberately drops line/col.
                    Ok((
                        vec![OsString::from("--"), absolute_path.as_os_str().to_owned()],
                        true,
                    ))
                } else {
                    Ok((
                        vec![
                            OsString::from("--goto"),
                            position_argument(absolute_path, line, col),
                        ],
                        false,
                    ))
                }
            }
            EditorPresetKind::Zed => {
                if path_has_colon {
                    // Zed parses `path:line:col` from a positional argument,
                    // so `--` does not disambiguate the colon. Refuse instead
                    // of silently opening the wrong path/position.
                    Err(EditorError::AmbiguousColonPath {
                        path: absolute_path.display().to_string(),
                        preset: "zed",
                    })
                } else {
                    Ok((
                        vec![
                            OsString::from("--"),
                            position_argument(absolute_path, line, col),
                        ],
                        false,
                    ))
                }
            }
            EditorPresetKind::Custom => self.build_custom_args(absolute_path, line, col),
        }
    }

    fn build_custom_args(
        &self,
        absolute_path: &Path,
        line: u32,
        col: u32,
    ) -> Result<(Vec<OsString>, bool), EditorError> {
        if self.argv_template.is_empty() {
            return Err(EditorError::InvalidCustomPreset {
                reason: "must contain at least the editor executable".to_owned(),
            });
        }

        let path_has_colon = absolute_path.as_os_str().as_bytes().contains(&b':');
        let path_text = absolute_path
            .to_str()
            .ok_or_else(|| EditorError::UnsafePath {
                path: absolute_path.display().to_string(),
                reason: "custom argv templates require a UTF-8 path",
            })?;
        let line_text = line.to_string();
        let col_text = col.to_string();

        let mut args = Vec::with_capacity(self.argv_template.len().saturating_sub(1));
        for token in self.argv_template.iter().skip(1) {
            let placeholders = template_placeholders(token)?;
            if path_has_colon && placeholders.path && (placeholders.line || placeholders.col) {
                return Err(EditorError::AmbiguousColonPath {
                    path: absolute_path.display().to_string(),
                    preset: "custom",
                });
            }

            if token == "{path}" {
                args.push(absolute_path.as_os_str().to_owned());
            } else {
                let expanded = token
                    .replace("{path}", path_text)
                    .replace("{line}", &line_text)
                    .replace("{col}", &col_text);
                args.push(OsString::from(expanded));
            }
        }
        Ok((args, false))
    }
}

/// A fully validated editor command ready for the final pre-spawn check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEditorLaunch {
    /// Executable to invoke (never a shell).
    pub program: OsString,
    /// Exact argv (excluding the executable), never shell-joined.
    pub argv: Vec<OsString>,
    /// Canonical absolute target path (`/...`, never relative).
    pub path: PathBuf,
    /// Requested 1-based line.
    pub line: u32,
    /// Requested 1-based column.
    pub col: u32,
    /// Live `st_dev` verified when the target was read.
    pub live_dev: u64,
    /// Live `st_ino` verified when the target was read.
    pub live_ino: u64,
    /// True when the preset grammar could not safely carry line/col (a colon
    /// in the pathname, or `$EDITOR`'s generic grammar).
    pub position_dropped: bool,
}

/// Failure modes for safe editor launch.
#[derive(Debug, Error)]
pub enum EditorError {
    /// The D-15 path policy excluded the target.
    #[error("path {rel_path:?} is excluded by the security policy ({reason})")]
    PathExcluded {
        /// Repository-relative path.
        rel_path: String,
        /// Policy rejection reason.
        reason: SkipReason,
    },

    /// The additive `extra_ignore_globs` policy excluded the target.
    #[error("path {rel_path:?} matches extra_ignore_globs")]
    ExtraIgnored {
        /// Repository-relative path.
        rel_path: String,
    },

    /// The path was not a safe canonical editor target.
    #[error("unsafe editor target path {path:?}: {reason}")]
    UnsafePath {
        /// Offending path.
        path: String,
        /// Why it was rejected.
        reason: &'static str,
    },

    /// The preset's `path:line:col` grammar cannot represent a path with `:`.
    #[error(
        "editor target {path:?} contains ':' and the {preset} preset's \
         path:line:col grammar is ambiguous; configure a colon-safe custom argv \
         template or use an editor preset that accepts a plain path"
    )]
    AmbiguousColonPath {
        /// Offending absolute path.
        path: String,
        /// Preset name used in the diagnostic.
        preset: &'static str,
    },

    /// The configured executable was not a single bare token.
    #[error(
        "invalid editor command {value:?}: {reason}; configure an explicit \
         editor preset in gui.toml instead (shell commands and arguments are \
         not supported)"
    )]
    InvalidEditorCommand {
        /// Raw configured value.
        value: String,
        /// Why it was rejected.
        reason: &'static str,
    },

    /// The preset name in `gui.toml` is unknown.
    #[error("unknown editor preset {name:?}")]
    UnknownPreset {
        /// Unknown preset name.
        name: String,
    },

    /// A custom argv template was malformed.
    #[error("invalid custom editor preset: {reason}")]
    InvalidCustomPreset {
        /// Human-readable explanation.
        reason: String,
    },

    /// The requested line or column was zero.
    #[error("invalid editor position {line}:{col}; line and column are 1-based")]
    InvalidPosition {
        /// Requested line.
        line: u32,
        /// Requested column.
        col: u32,
    },

    /// The target changed between initial validation and the final pre-spawn
    /// identity check.
    #[error("editor target {rel_path:?} changed after validation: {detail}")]
    TargetChanged {
        /// Repository-relative path.
        rel_path: String,
        /// Why the target no longer matches.
        detail: String,
    },

    /// The S-04 jail rejected the root or relative path.
    #[error(transparent)]
    Jail(#[from] JailError),

    /// The live-file verification path rejected the target.
    #[error(transparent)]
    Snippet(#[from] SnippetError),

    /// Spawning the editor process failed.
    #[error("failed to spawn editor {program:?}: {source}")]
    Spawn {
        /// Executable that failed to start.
        program: String,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
}

impl EditorError {
    /// Stable machine-readable code for logs and UI diagnostics.
    pub fn code(&self) -> &'static str {
        match self {
            Self::PathExcluded { .. } => "path_excluded",
            Self::ExtraIgnored { .. } => "extra_ignored",
            Self::UnsafePath { .. } => "unsafe_path",
            Self::AmbiguousColonPath { .. } => "ambiguous_colon_path",
            Self::InvalidEditorCommand { .. } => "invalid_editor_command",
            Self::UnknownPreset { .. } => "unknown_preset",
            Self::InvalidCustomPreset { .. } => "invalid_custom_preset",
            Self::InvalidPosition { .. } => "invalid_position",
            Self::TargetChanged { .. } => "target_changed",
            Self::Jail(_) => "jail",
            Self::Snippet(error) => error.code(),
            Self::Spawn { .. } => "spawn",
        }
    }
}

/// Safe editor-command builder and launcher.
///
/// See the module documentation for the complete cross-platform validation
/// sequence. `EditorLauncher` is stateless; every call re-validates from the
/// repository identity down.
#[derive(Debug, Clone, Copy, Default)]
pub struct EditorLauncher;

impl EditorLauncher {
    /// Re-validate the target and construct a canonical argv-only command.
    ///
    /// This performs every pre-spawn check except the final zero-read
    /// `(dev, ino)` comparison, which [`EditorLauncher::launch`] performs
    /// immediately before spawning. Splitting the steps makes the contract
    /// testable without starting an external process.
    pub fn build_argv(
        config: &Config,
        policy: &Policy,
        repo: &RepoRecord,
        rel_path: &str,
        line: u32,
        col: u32,
        preset: &EditorPreset,
    ) -> Result<ValidatedEditorLaunch, EditorError> {
        if line == 0 || col == 0 {
            return Err(EditorError::InvalidPosition { line, col });
        }

        let absolute_path = repo.root_path.join(rel_path);
        validate_rel_controls(rel_path)?;

        if let Some(reason) = policy.check_rel_path(Path::new(rel_path)) {
            return Err(EditorError::PathExcluded {
                rel_path: rel_path.to_owned(),
                reason,
            });
        }
        if policy.is_extra_ignored(Path::new(rel_path)) {
            return Err(EditorError::ExtraIgnored {
                rel_path: rel_path.to_owned(),
            });
        }
        validate_final_basename(rel_path)?;

        // Step 1/2: identity-pinned jailed root + no-follow target resolution.
        let (root_fd, _root_dev, _root_ino) = secure_fs::open_repo_root(
            &repo.root_path,
            Some((repo.root_dev as u64, repo.root_ino as u64)),
        )?;
        let (_file, stat) = secure_fs::resolve_regular_file(root_fd.as_fd(), rel_path)?;
        let resolved_identity = stat_identity(&stat);

        // Step 2 (continued): read/scan/verify the complete live file. This
        // re-applies the path policy, `is_extra_ignored`, the whole-file
        // secret scan, and the full-buffer binary/NUL checks.
        let verified = snippet::read_verified_file(config, policy, repo, rel_path)?;
        if (verified.live_dev, verified.live_ino) != resolved_identity {
            return Err(EditorError::TargetChanged {
                rel_path: rel_path.to_owned(),
                detail: "the file identity changed between jail resolution and \
                         verified read"
                    .to_owned(),
            });
        }

        // Step 3/4: canonical absolute path, control-character rejection,
        // explicit colon handling, and argv-only construction.
        validate_absolute_target(&repo.root_path, &absolute_path)?;
        let program = preset.resolved_program()?;
        let (argv, position_dropped) = preset.build_args(&absolute_path, line, col)?;

        Ok(ValidatedEditorLaunch {
            program,
            argv,
            path: absolute_path,
            line,
            col,
            live_dev: verified.live_dev,
            live_ino: verified.live_ino,
            position_dropped,
        })
    }

    /// Validate, perform the final pre-spawn identity re-check, and spawn.
    ///
    /// The returned [`Child`] is the user's editor process. The launcher never
    /// waits for it, never invokes a shell, and connects the child's standard
    /// streams to `/dev/null` so a GUI launch can never block on a terminal.
    pub fn launch(
        config: &Config,
        policy: &Policy,
        repo: &RepoRecord,
        rel_path: &str,
        line: u32,
        col: u32,
        preset: &EditorPreset,
    ) -> Result<Child, EditorError> {
        let validated = Self::build_argv(config, policy, repo, rel_path, line, col, preset)?;

        // FT-56: deterministic test-only hook placed between the initial
        // `build_argv` validation and the final zero-read identity check.
        #[cfg(test)]
        test_hooks::run_pre_spawn_hook();

        // Step 5: final jailed zero-byte re-resolution immediately before
        // `Command::spawn`. Any root/file replacement, symlink swap, ancestor
        // swap, or unlink aborts here with zero processes spawned.
        verify_pre_spawn_identity(
            policy,
            repo,
            rel_path,
            (validated.live_dev, validated.live_ino),
        )?;

        // Step 6: argv-only spawn; never a shell command string, never a
        // shell-joined argument list.
        let mut command = Command::new(&validated.program);
        command
            .args(&validated.argv)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        command.spawn().map_err(|source| EditorError::Spawn {
            program: validated.program.to_string_lossy().into_owned(),
            source,
        })
    }
}

fn verify_pre_spawn_identity(
    policy: &Policy,
    repo: &RepoRecord,
    rel_path: &str,
    expected_identity: (u64, u64),
) -> Result<(), EditorError> {
    // Re-check policy too: `config.toml` may have been reloaded with a new
    // `extra_secret_globs`/`extra_ignore_globs` entry between build and spawn.
    if let Some(reason) = policy.check_rel_path(Path::new(rel_path)) {
        return Err(EditorError::PathExcluded {
            rel_path: rel_path.to_owned(),
            reason,
        });
    }
    if policy.is_extra_ignored(Path::new(rel_path)) {
        return Err(EditorError::ExtraIgnored {
            rel_path: rel_path.to_owned(),
        });
    }

    let changed = |detail: String| EditorError::TargetChanged {
        rel_path: rel_path.to_owned(),
        detail,
    };

    let (root_fd, _dev, _ino) = secure_fs::open_repo_root(
        &repo.root_path,
        Some((repo.root_dev as u64, repo.root_ino as u64)),
    )
    .map_err(|error| changed(format!("repository root identity changed: {error}")))?;

    let (_file, stat) = secure_fs::resolve_regular_file(root_fd.as_fd(), rel_path)
        .map_err(|error| changed(format!("target no longer resolves safely: {error}")))?;

    let current_identity = stat_identity(&stat);
    if current_identity != expected_identity {
        return Err(changed(format!(
            "resolved (dev, ino) changed from {expected_identity:?} to {current_identity:?}"
        )));
    }

    Ok(())
}

fn position_argument(path: &Path, line: u32, col: u32) -> OsString {
    let mut argument = path.as_os_str().to_owned();
    argument.push(format!(":{line}:{col}"));
    argument
}

fn validate_rel_controls(rel_path: &str) -> Result<(), EditorError> {
    if rel_path.is_empty() {
        return Err(EditorError::UnsafePath {
            path: String::new(),
            reason: "must not be empty",
        });
    }
    if rel_path
        .as_bytes()
        .iter()
        .any(|byte| is_control_byte(*byte))
    {
        return Err(EditorError::UnsafePath {
            path: rel_path.to_owned(),
            reason: "must not contain NUL or ASCII control characters",
        });
    }
    Ok(())
}

fn validate_final_basename(rel_path: &str) -> Result<(), EditorError> {
    let basename = Path::new(rel_path)
        .file_name()
        .ok_or_else(|| EditorError::UnsafePath {
            path: rel_path.to_owned(),
            reason: "must have a final file-name component",
        })?;
    if matches!(basename.as_bytes().first(), Some(b'-') | Some(b'+')) {
        return Err(EditorError::UnsafePath {
            path: rel_path.to_owned(),
            reason: "the final path segment must not start with '-' or '+'",
        });
    }
    Ok(())
}

fn validate_absolute_target(repo_root: &Path, absolute_path: &Path) -> Result<(), EditorError> {
    if !absolute_path.is_absolute() {
        return Err(EditorError::UnsafePath {
            path: absolute_path.display().to_string(),
            reason: "the canonical editor target must be absolute",
        });
    }
    if !absolute_path.starts_with(repo_root) {
        return Err(EditorError::UnsafePath {
            path: absolute_path.display().to_string(),
            reason: "the editor target must be beneath the repository root",
        });
    }
    for component in absolute_path.components() {
        match component {
            Component::ParentDir => {
                return Err(EditorError::UnsafePath {
                    path: absolute_path.display().to_string(),
                    reason: "the editor target must not contain '..' components",
                });
            }
            Component::Prefix(_) => {
                return Err(EditorError::UnsafePath {
                    path: absolute_path.display().to_string(),
                    reason: "the editor target must not contain a platform prefix",
                });
            }
            Component::RootDir | Component::CurDir | Component::Normal(_) => {}
        }
    }
    if absolute_path
        .as_os_str()
        .as_bytes()
        .iter()
        .any(|byte| is_control_byte(*byte))
    {
        return Err(EditorError::UnsafePath {
            path: absolute_path.display().to_string(),
            reason: "must not contain NUL or ASCII control characters",
        });
    }

    Ok(())
}

fn is_control_byte(byte: u8) -> bool {
    byte < 0x20 || byte == 0x7f
}

fn stat_identity(stat: &rustix::fs::Stat) -> (u64, u64) {
    // `st_dev`/`st_ino` are unsigned on Linux and partly signed on macOS.
    #[allow(clippy::unnecessary_cast)]
    {
        (stat.st_dev as u64, stat.st_ino as u64)
    }
}

fn resolve_editor_env() -> Result<OsString, EditorError> {
    let raw = env::var_os("EDITOR").ok_or_else(|| EditorError::InvalidEditorCommand {
        value: String::new(),
        reason: "EDITOR is not set",
    })?;
    let text = raw
        .to_str()
        .ok_or_else(|| EditorError::InvalidEditorCommand {
            value: raw.to_string_lossy().into_owned(),
            reason: "EDITOR must be valid UTF-8",
        })?;
    let trimmed = text.trim();

    if trimmed.is_empty() {
        return Err(EditorError::InvalidEditorCommand {
            value: text.to_owned(),
            reason: "EDITOR is empty",
        });
    }
    if trimmed.chars().any(char::is_control) {
        return Err(EditorError::InvalidEditorCommand {
            value: text.to_owned(),
            reason: "EDITOR must not contain control characters",
        });
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(EditorError::InvalidEditorCommand {
            value: text.to_owned(),
            reason: "EDITOR must be a single bare executable token",
        });
    }
    if trimmed
        .chars()
        .any(|character| SHELL_METACHARACTERS.contains(&character))
    {
        return Err(EditorError::InvalidEditorCommand {
            value: text.to_owned(),
            reason: "EDITOR must not contain shell metacharacters",
        });
    }
    let program = OsString::from(trimmed);
    validate_program_token(&program)
}

fn validate_program_token(program: &OsStr) -> Result<OsString, EditorError> {
    if program.is_empty() {
        return Err(EditorError::InvalidEditorCommand {
            value: String::new(),
            reason: "the editor executable must not be empty",
        });
    }
    if program.as_bytes().iter().any(|byte| is_control_byte(*byte)) {
        return Err(EditorError::InvalidEditorCommand {
            value: program.to_string_lossy().into_owned(),
            reason: "the editor executable must not contain control characters",
        });
    }
    let name = Path::new(program)
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or_default();
    if is_shell_name(name) {
        return Err(EditorError::InvalidEditorCommand {
            value: program.to_string_lossy().into_owned(),
            reason: "the editor executable must not be a shell",
        });
    }
    match Path::new(program).file_name().and_then(OsStr::to_str) {
        Some(name) if name.starts_with('-') => Err(EditorError::InvalidEditorCommand {
            value: program.to_string_lossy().into_owned(),
            reason: "the editor executable must not start with '-'",
        }),
        _ => Ok(program.to_owned()),
    }
}

fn is_shell_name(name: &str) -> bool {
    matches!(
        name,
        "sh" | "bash" | "dash" | "zsh" | "ksh" | "csh" | "tcsh" | "fish" | "busybox"
    )
}

#[derive(Debug, Clone, Copy, Default)]
struct TemplatePlaceholders {
    path: bool,
    line: bool,
    col: bool,
}

fn validate_custom_template(tokens: &[String]) -> Result<(), EditorError> {
    if tokens.is_empty() {
        return Err(EditorError::InvalidCustomPreset {
            reason: "must contain at least the editor executable".to_owned(),
        });
    }
    if tokens.len() > MAX_CUSTOM_ARGV_TOKENS {
        return Err(EditorError::InvalidCustomPreset {
            reason: format!(
                "must contain at most {MAX_CUSTOM_ARGV_TOKENS} argv tokens (got {})",
                tokens.len()
            ),
        });
    }
    if tokens[0].contains('{') || tokens[0].contains('}') {
        return Err(EditorError::InvalidCustomPreset {
            reason: "the first argv token (the executable) must not contain placeholders"
                .to_owned(),
        });
    }
    if is_shell_name(
        Path::new(&tokens[0])
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or(&tokens[0]),
    ) {
        return Err(EditorError::InvalidCustomPreset {
            reason: "must invoke an editor directly, not a shell".to_owned(),
        });
    }

    let mut has_path_placeholder = false;
    for (index, token) in tokens.iter().enumerate() {
        if token.trim().is_empty() {
            return Err(EditorError::InvalidCustomPreset {
                reason: format!("argv token {index} must not be empty or whitespace"),
            });
        }
        if token.len() > MAX_CUSTOM_TOKEN_BYTES {
            return Err(EditorError::InvalidCustomPreset {
                reason: format!(
                    "argv token {index} must be at most {MAX_CUSTOM_TOKEN_BYTES} bytes"
                ),
            });
        }
        if token.chars().any(char::is_control) {
            return Err(EditorError::InvalidCustomPreset {
                reason: format!("argv token {index} must not contain control characters"),
            });
        }
        let placeholders = template_placeholders(token)?;
        if index == 0 && (placeholders.path || placeholders.line || placeholders.col) {
            return Err(EditorError::InvalidCustomPreset {
                reason: "the first argv token (the executable) must not contain placeholders"
                    .to_owned(),
            });
        }
        has_path_placeholder |= placeholders.path;
    }
    if !has_path_placeholder {
        return Err(EditorError::InvalidCustomPreset {
            reason: "must contain a {path} placeholder".to_owned(),
        });
    }
    Ok(())
}

fn template_placeholders(token: &str) -> Result<TemplatePlaceholders, EditorError> {
    let mut placeholders = TemplatePlaceholders::default();
    let mut remaining = token;
    loop {
        match remaining.find('{') {
            Some(open) => {
                if remaining[..open].contains('}') {
                    return Err(EditorError::InvalidCustomPreset {
                        reason: "contains an unmatched '}'".to_owned(),
                    });
                }
                let after_open = &remaining[open + 1..];
                let Some(close) = after_open.find('}') else {
                    return Err(EditorError::InvalidCustomPreset {
                        reason: "contains an unclosed '{'".to_owned(),
                    });
                };
                match &after_open[..close] {
                    "path" => placeholders.path = true,
                    "line" => placeholders.line = true,
                    "col" => placeholders.col = true,
                    unknown => {
                        return Err(EditorError::InvalidCustomPreset {
                            reason: format!(
                                "uses unsupported placeholder '{{{unknown}}}'; only \
                                 {{path}}, {{line}}, and {{col}} are allowed"
                            ),
                        });
                    }
                }
                remaining = &after_open[close + 1..];
            }
            None => {
                if remaining.contains('}') {
                    return Err(EditorError::InvalidCustomPreset {
                        reason: "contains an unmatched '}'".to_owned(),
                    });
                }
                return Ok(placeholders);
            }
        }
    }
}

/// Deterministic test-only pre-spawn hook (FT-56).
///
/// The hook runs on the launching thread after [`EditorLauncher::build_argv`]
/// succeeds and before the final `(dev, ino)` re-check, allowing tests to
/// perform symlink, rename, ancestor, and unlink swaps at exactly the documented
/// TOCTOU boundary.
#[cfg(test)]
pub(crate) mod test_hooks {
    #![forbid(unsafe_code)]

    use std::{cell::RefCell, thread_local};

    thread_local! {
        static PRE_SPAWN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    pub(crate) fn install_pre_spawn_hook<F>(hook: F)
    where
        F: FnOnce() + 'static,
    {
        PRE_SPAWN_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(hook));
        });
    }

    pub(crate) fn clear_pre_spawn_hook() {
        PRE_SPAWN_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }

    pub(crate) fn run_pre_spawn_hook() {
        let hook = PRE_SPAWN_HOOK.with(|slot| slot.borrow_mut().take());
        if let Some(hook) = hook {
            hook();
        }
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        env,
        ffi::{OsStr, OsString},
        fs,
        os::unix::{
            ffi::OsStringExt,
            fs::{symlink, MetadataExt},
        },
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc, Mutex, OnceLock,
        },
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;
    use crate::config::GuiConfig;

    const STUB_SOURCE: &str = r#"
use std::{env, fs, io::Write, os::unix::ffi::OsStrExt};

fn main() {
    let executable = env::current_exe().expect("stub current_exe");
    let marker = executable.with_extension(format!("argv.{}", std::process::id()));
    let mut output = fs::File::create(marker).expect("create stub marker");
    for argument in env::args_os().skip(1) {
        output.write_all(argument.as_bytes()).expect("write argv");
        output.write_all(&[0]).expect("write separator");
    }
}
"#;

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
            let path = env::temp_dir().join(format!(
                "reposearch-gui-core-editor-{tag}-{}-{nanos}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create editor test directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn stub_template() -> &'static Path {
        static TEMPLATE: OnceLock<PathBuf> = OnceLock::new();
        TEMPLATE.get_or_init(|| {
            let directory = env::temp_dir().join(format!(
                "reposearch-gui-core-editor-stub-template-{}",
                std::process::id()
            ));
            fs::create_dir_all(&directory).expect("create stub template directory");
            let source = directory.join("editor_stub.rs");
            fs::write(&source, STUB_SOURCE).expect("write editor stub source");
            let output = directory.join("editor-stub");
            let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
            let status = Command::new(rustc)
                .arg("--edition=2021")
                .arg("-C")
                .arg("debuginfo=0")
                .arg("-o")
                .arg(&output)
                .arg(&source)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .expect("run rustc for editor stub");
            assert!(status.success(), "editor stub must compile");
            output
        })
    }

    struct Fixture {
        dir: TempDir,
        root: PathBuf,
        repo: RepoRecord,
        stub: PathBuf,
    }

    impl Fixture {
        fn new(files: &[(&str, &str)]) -> Self {
            let dir = TempDir::new("fixture");
            let root_path = dir.path().join("repo");
            fs::create_dir_all(&root_path).expect("create fixture root");
            for (rel_path, contents) in files {
                write_file(&root_path, rel_path, contents);
            }
            let root = fs::canonicalize(&root_path).expect("canonicalize fixture root");
            let metadata = fs::metadata(&root).expect("stat fixture root");
            let stub = dir.path().join("editor-stub");
            fs::copy(stub_template(), &stub).expect("copy editor stub");

            let repo = RepoRecord {
                id: 1,
                name: "repo".to_owned(),
                root_path: root.clone(),
                root_dev: metadata.dev() as i64,
                root_ino: metadata.ino() as i64,
                created_at: 0,
                last_indexed_at: None,
                last_index_status: "ok".to_owned(),
                file_count: 0,
                chunk_count: 0,
            };

            Self {
                dir,
                root,
                repo,
                stub,
            }
        }

        fn write(&self, rel_path: &str, contents: &str) {
            write_file(&self.root, rel_path, contents);
        }

        fn target(&self, rel_path: &str) -> PathBuf {
            self.root.join(rel_path)
        }

        fn preset(&self, preset: EditorPreset) -> EditorPreset {
            preset.with_program(&self.stub)
        }

        fn launch(
            &self,
            rel_path: &str,
            line: u32,
            col: u32,
            preset: &EditorPreset,
        ) -> Result<Child, EditorError> {
            let config = Config::default();
            let policy = Policy::new(&config).expect("compile policy");
            EditorLauncher::launch(&config, &policy, &self.repo, rel_path, line, col, preset)
        }

        fn launch_with_policy(
            &self,
            config: &Config,
            policy: &Policy,
            rel_path: &str,
            preset: &EditorPreset,
        ) -> Result<Child, EditorError> {
            EditorLauncher::launch(config, policy, &self.repo, rel_path, 3, 4, preset)
        }

        fn spawn_args(
            &self,
            rel_path: &str,
            line: u32,
            col: u32,
            preset: &EditorPreset,
        ) -> Vec<OsString> {
            let mut child = self
                .launch(rel_path, line, col, preset)
                .unwrap_or_else(|error| panic!("launch {rel_path:?}: {error}"));
            let pid = child.id();
            let status = child.wait().expect("wait for editor stub");
            assert!(status.success(), "editor stub failed: {status}");
            self.read_stub_args(pid)
        }

        fn read_stub_args(&self, pid: u32) -> Vec<OsString> {
            let marker = self.stub.with_extension(format!("argv.{pid}"));
            let bytes = fs::read(&marker)
                .unwrap_or_else(|error| panic!("read stub marker {}: {error}", marker.display()));
            bytes
                .split(|byte| *byte == 0)
                .filter(|part| !part.is_empty())
                .map(|part| OsString::from_vec(part.to_vec()))
                .collect()
        }

        fn assert_no_spawn(&self) {
            assert_eq!(
                self.spawn_marker_count(),
                0,
                "an editor process was spawned"
            );
        }

        fn spawn_marker_count(&self) -> usize {
            let prefix = "editor-stub.argv.";
            fs::read_dir(self.dir.path())
                .expect("read fixture directory")
                .filter_map(Result::ok)
                .filter(|entry| entry.file_name().to_string_lossy().starts_with(prefix))
                .count()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            test_hooks::clear_pre_spawn_hook();
        }
    }

    fn write_file(root: &Path, rel_path: &str, contents: &str) {
        let path = root.join(rel_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture directory");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    fn position_arg(path: &Path, line: u32, col: u32) -> OsString {
        position_argument(path, line, col)
    }

    fn default_preset() -> EditorPreset {
        EditorPreset::vscode()
    }

    fn default_config() -> (Config, Policy) {
        let config = Config::default();
        let policy = Policy::new(&config).expect("compile policy");
        (config, policy)
    }

    struct HookGuard;

    impl HookGuard {
        fn new() -> Self {
            test_hooks::clear_pre_spawn_hook();
            Self
        }
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            test_hooks::clear_pre_spawn_hook();
        }
    }

    static EDITOR_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_editor_env<T>(value: Option<&OsStr>, action: impl FnOnce() -> T) -> T {
        let _guard = EDITOR_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = env::var_os("EDITOR");
        match value {
            Some(value) => env::set_var("EDITOR", value),
            None => env::remove_var("EDITOR"),
        }
        let result = action();
        match previous {
            Some(previous) => env::set_var("EDITOR", previous),
            None => env::remove_var("EDITOR"),
        }
        result
    }

    fn assert_safe_editor_error(error: EditorError) {
        assert!(
            matches!(
                error,
                EditorError::PathExcluded { .. }
                    | EditorError::ExtraIgnored { .. }
                    | EditorError::UnsafePath { .. }
                    | EditorError::AmbiguousColonPath { .. }
                    | EditorError::InvalidPosition { .. }
                    | EditorError::TargetChanged { .. }
                    | EditorError::Jail(_)
                    | EditorError::Snippet(_)
            ),
            "unexpected editor error: {error:?}"
        );
    }

    #[test]
    fn build_argv_returns_verified_identity_and_absolute_path() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let (config, policy) = default_config();
        let preset = fixture.preset(EditorPreset::vscode());

        let validated = EditorLauncher::build_argv(
            &config,
            &policy,
            &fixture.repo,
            "src/main.rs",
            12,
            5,
            &preset,
        )
        .expect("build validated argv");

        let target = fixture.target("src/main.rs");
        let metadata = fs::metadata(&target).expect("stat target");
        assert!(validated.path.is_absolute());
        assert_eq!(validated.path, target);
        assert_eq!(validated.line, 12);
        assert_eq!(validated.col, 5);
        assert_eq!(validated.live_dev, metadata.dev());
        assert_eq!(validated.live_ino, metadata.ino());
        assert_eq!(validated.program, fixture.stub.as_os_str());
        assert_eq!(
            validated.argv,
            vec![OsString::from("--goto"), position_arg(&target, 12, 5)]
        );
        assert!(!validated.position_dropped);
    }

    #[test]
    fn vscode_and_cursor_presets_spawn_exact_goto_argv() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");

        for preset in [EditorPreset::vscode(), EditorPreset::cursor()] {
            let args = fixture.spawn_args("src/main.rs", 7, 2, &fixture.preset(preset));
            assert_eq!(
                args,
                vec![OsString::from("--goto"), position_arg(&target, 7, 2)]
            );
        }
    }

    #[test]
    fn zed_preset_uses_separator_and_position() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let args = fixture.spawn_args("src/main.rs", 9, 3, &fixture.preset(EditorPreset::zed()));
        assert_eq!(
            args,
            vec![OsString::from("--"), position_arg(&target, 9, 3),]
        );
    }

    #[test]
    fn custom_preset_expands_placeholders_in_exact_argv_order() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let preset = fixture.preset(
            EditorPreset::custom(vec![
                "custom-editor".to_owned(),
                "--line".to_owned(),
                "{line}".to_owned(),
                "--column".to_owned(),
                "{col}".to_owned(),
                "{path}".to_owned(),
            ])
            .expect("valid custom preset"),
        );

        let args = fixture.spawn_args("src/main.rs", 11, 4, &preset);
        assert_eq!(
            args,
            vec![
                OsString::from("--line"),
                OsString::from("11"),
                OsString::from("--column"),
                OsString::from("4"),
                target.into_os_string(),
            ]
        );
    }

    #[test]
    fn paths_with_spaces_and_unicode_remain_single_argv_entries() {
        let fixture = Fixture::new(&[
            ("src/with space.rs", "fn spaced() {}\n"),
            ("src/naïve_日本.rs", "fn unicode() {}\n"),
            ("src/quo'te\"double.rs", "fn quoted() {}\n"),
        ]);
        let preset = fixture.preset(EditorPreset::vscode());

        for rel_path in [
            "src/with space.rs",
            "src/naïve_日本.rs",
            "src/quo'te\"double.rs",
        ] {
            let target = fixture.target(rel_path);
            let args = fixture.spawn_args(rel_path, 3, 1, &preset);
            assert_eq!(
                args,
                vec![OsString::from("--goto"), position_arg(&target, 3, 1),],
                "{rel_path:?}"
            );
        }
    }

    #[test]
    fn colon_paths_are_handled_explicitly_per_preset() {
        let fixture = Fixture::new(&[("src/foo:12.rs", "fn colon() {}\n")]);
        let target = fixture.target("src/foo:12.rs");

        for preset in [EditorPreset::vscode(), EditorPreset::cursor()] {
            let args = fixture.spawn_args("src/foo:12.rs", 12, 5, &fixture.preset(preset));
            assert_eq!(args, vec![OsString::from("--"), target.clone().into()]);
        }

        let before = fixture.spawn_marker_count();

        let error = fixture
            .launch("src/foo:12.rs", 12, 5, &fixture.preset(EditorPreset::zed()))
            .expect_err("Zed's positional grammar is ambiguous for colon paths");
        assert!(
            matches!(error, EditorError::AmbiguousColonPath { preset: "zed", .. }),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.code(), "ambiguous_colon_path");
        assert_eq!(
            fixture.spawn_marker_count(),
            before,
            "the rejected Zed launch must not spawn a process"
        );
    }

    #[test]
    fn custom_colon_template_is_rejected_only_when_combined() {
        let fixture = Fixture::new(&[("src/foo:12.rs", "fn colon() {}\n")]);
        let target = fixture.target("src/foo:12.rs");

        let combined = fixture.preset(
            EditorPreset::custom(vec![
                "custom-editor".to_owned(),
                "--goto".to_owned(),
                "{path}:{line}:{col}".to_owned(),
            ])
            .expect("valid custom template"),
        );
        let error = fixture
            .launch("src/foo:12.rs", 1, 1, &combined)
            .expect_err("combined colon grammar must be rejected");
        assert!(
            matches!(
                error,
                EditorError::AmbiguousColonPath {
                    preset: "custom",
                    ..
                }
            ),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();

        let separate = fixture.preset(
            EditorPreset::custom(vec![
                "custom-editor".to_owned(),
                "--line".to_owned(),
                "{line}".to_owned(),
                "--column".to_owned(),
                "{col}".to_owned(),
                "{path}".to_owned(),
            ])
            .expect("valid custom template"),
        );
        let args = fixture.spawn_args("src/foo:12.rs", 6, 8, &separate);
        assert_eq!(
            args,
            vec![
                OsString::from("--line"),
                OsString::from("6"),
                OsString::from("--column"),
                OsString::from("8"),
                target.into_os_string(),
            ]
        );
    }

    #[test]
    fn adversarial_shell_payloads_are_literal_argv_entries() {
        let payloads = [
            "src/evil;touch PWNED_SEMICOLON.rs",
            "src/evil$(touch PWNED_SUBST).rs",
            "src/evil`touch PWNED_BACKTICK`.rs",
            "src/evil && touch PWNED_AND.rs",
            "src/evil | touch PWNED_PIPE.rs",
        ];
        let files: Vec<(&str, &str)> = payloads
            .iter()
            .map(|path| (*path, "fn payload() {}\n"))
            .collect();
        let fixture = Fixture::new(&files);
        let preset = fixture.preset(EditorPreset::vscode());

        for rel_path in payloads {
            let target = fixture.target(rel_path);
            let args = fixture.spawn_args(rel_path, 2, 3, &preset);
            assert_eq!(
                args,
                vec![OsString::from("--goto"), position_arg(&target, 2, 3),],
                "payload {rel_path:?} was not passed literally"
            );
        }

        for marker in [
            "PWNED_SEMICOLON",
            "PWNED_SUBST",
            "PWNED_BACKTICK",
            "PWNED_AND",
            "PWNED_PIPE",
        ] {
            assert!(
                !Path::new(marker).exists(),
                "shell payload created marker {marker}"
            );
            assert!(
                !fixture.root.join(marker).exists(),
                "shell payload created marker {marker} in the repo"
            );
        }
    }

    #[test]
    fn rejects_leading_dash_and_plus_basenames_without_spawning() {
        let fixture = Fixture::new(&[
            ("-danger.rs", "fn dash() {}\n"),
            ("+!rm.rs", "fn plus() {}\n"),
            ("src/-nested.rs", "fn nested() {}\n"),
        ]);
        let preset = fixture.preset(EditorPreset::vscode());

        for rel_path in ["-danger.rs", "+!rm.rs", "src/-nested.rs"] {
            let error = fixture
                .launch(rel_path, 1, 1, &preset)
                .expect_err("dash/plus basename must be rejected");
            assert!(
                matches!(error, EditorError::UnsafePath { .. }),
                "{rel_path} returned unexpected error: {error:?}"
            );
            assert_eq!(error.code(), "unsafe_path");
        }
        fixture.assert_no_spawn();
    }

    #[test]
    fn rejects_control_characters_and_nul_without_spawning() {
        let fixture = Fixture::new(&[("src/plain.rs", "fn main() {}\n")]);
        let preset = fixture.preset(EditorPreset::vscode());

        for rel_path in [
            "src/evil\nname.rs",
            "src/evil\x1b[31m.rs",
            "src/evil\tname.rs",
            "src/nul\0name.rs",
            "src/del\x7fname.rs",
        ] {
            let error = fixture
                .launch(rel_path, 1, 1, &preset)
                .expect_err("control character must be rejected");
            assert!(
                matches!(error, EditorError::UnsafePath { .. }),
                "{rel_path:?} returned unexpected error: {error:?}"
            );
        }
        fixture.assert_no_spawn();
    }

    #[test]
    fn rejects_traversal_absolute_and_symlink_targets() {
        let fixture = Fixture::new(&[("real.txt", "inside\n")]);
        let outside = fixture.dir.path().join("outside.txt");
        fs::write(&outside, "OUTSIDE SENTINEL\n").expect("write outside file");
        symlink(&outside, fixture.target("link.txt")).expect("create symlink");
        let preset = fixture.preset(EditorPreset::vscode());

        for rel_path in ["../outside.txt", "/etc/passwd"] {
            let error = fixture
                .launch(rel_path, 1, 1, &preset)
                .expect_err("unsafe path must be rejected");
            assert!(
                matches!(
                    error,
                    EditorError::PathExcluded {
                        reason: SkipReason::UnsafePath,
                        ..
                    }
                ),
                "{rel_path} returned unexpected error: {error:?}"
            );
        }

        let error = fixture
            .launch("link.txt", 1, 1, &preset)
            .expect_err("symlink target must be rejected");
        assert!(
            matches!(error, EditorError::Jail(JailError::SymlinkRejected { .. })),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn revalidates_extra_ignored_path_at_launch() {
        let fixture = Fixture::new(&[("ignored/secret.rs", "fn ignored() {}\n")]);
        let config = Config {
            extra_ignore_globs: vec!["ignored/**".to_owned()],
            ..Config::default()
        };
        let policy = Policy::new(&config).expect("compile policy");
        let preset = fixture.preset(EditorPreset::vscode());

        let error = fixture
            .launch_with_policy(&config, &policy, "ignored/secret.rs", &preset)
            .expect_err("extra-ignored path must be rejected");
        assert!(
            matches!(error, EditorError::ExtraIgnored { .. }),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.code(), "extra_ignored");
        fixture.assert_no_spawn();
    }

    #[test]
    fn revalidates_path_and_content_secret_at_launch() {
        let fixture = Fixture::new(&[("src/clean.rs", "fn clean() {}\n")]);
        let preset = fixture.preset(EditorPreset::vscode());

        fixture.write(
            "src/clean.rs",
            "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n",
        );
        let error = fixture
            .launch("src/clean.rs", 1, 1, &preset)
            .expect_err("content secret must be rejected");
        assert!(
            matches!(
                error,
                EditorError::Snippet(SnippetError::SecretExcluded { .. })
            ),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.code(), "secret_excluded");
        fixture.assert_no_spawn();

        // A newly path-excluded basename is also re-rejected without spawning.
        fixture.write(".env", "VALUE=1\n");
        let error = fixture
            .launch(".env", 1, 1, &preset)
            .expect_err("secret path must be rejected");
        assert!(
            matches!(
                error,
                EditorError::PathExcluded {
                    reason: SkipReason::SecretPath,
                    ..
                }
            ),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn revalidates_binary_nul_and_oversized_files_at_launch() {
        let fixture = Fixture::new(&[("src/nul.rs", "fn clean() {}\n"), ("src/big.rs", "abcd\n")]);
        let preset = fixture.preset(EditorPreset::vscode());

        // Place the NUL after the bounded-prefix sniff window so the
        // mandatory full-buffer scan in `read_verified_file` is what catches it.
        let mut bytes = vec![b'a'; reposearch::policy::BINARY_SNIFF_BYTES + 32];
        bytes[reposearch::policy::BINARY_SNIFF_BYTES + 1] = 0;
        fs::write(fixture.target("src/nul.rs"), bytes).expect("write NUL fixture");

        let error = fixture
            .launch("src/nul.rs", 1, 1, &preset)
            .expect_err("NUL-bearing content must be rejected");
        assert!(
            matches!(error, EditorError::Snippet(SnippetError::Binary)),
            "unexpected error: {error:?}"
        );
        assert_eq!(error.code(), "binary");
        fixture.assert_no_spawn();

        let config = Config {
            max_file_size_bytes: 4,
            ..Config::default()
        };
        let policy = Policy::new(&config).expect("compile policy");
        let error = fixture
            .launch_with_policy(&config, &policy, "src/big.rs", &preset)
            .expect_err("oversized file must be rejected");
        assert!(
            matches!(
                error,
                EditorError::Snippet(SnippetError::FileTooLarge { .. })
            ),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn rejects_zero_line_or_column() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let preset = fixture.preset(EditorPreset::vscode());
        let (config, policy) = default_config();

        for (line, col) in [(0, 1), (1, 0)] {
            let error = EditorLauncher::build_argv(
                &config,
                &policy,
                &fixture.repo,
                "src/main.rs",
                line,
                col,
                &preset,
            )
            .expect_err("zero position must be rejected");
            assert!(
                matches!(error, EditorError::InvalidPosition { .. }),
                "unexpected error: {error:?}"
            );
        }
    }

    #[test]
    fn editor_env_rejects_multi_token_and_shell_values() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let preset = EditorPreset::system();

        let shell_value = ["sh", "-c \"id\""].join(" ");
        for value in [
            shell_value.as_str(),
            "code --wait",
            "code;rm -rf /",
            "code$(id)",
            "code`id`",
            "code|cat",
            "'code'",
            "\"code\"",
            "co de",
            "",
            "   ",
        ] {
            let error = with_editor_env(Some(OsStr::new(value)), || {
                fixture
                    .launch("src/main.rs", 1, 1, &preset)
                    .expect_err("shell-like EDITOR must be rejected")
            });
            assert!(
                matches!(error, EditorError::InvalidEditorCommand { .. }),
                "{value:?} returned unexpected error: {error:?}"
            );
            assert!(
                error.to_string().contains("gui.toml"),
                "error must be actionable: {error}"
            );
        }
        fixture.assert_no_spawn();

        let missing = with_editor_env(None, || {
            fixture
                .launch("src/main.rs", 1, 1, &preset)
                .expect_err("missing EDITOR must be rejected")
        });
        assert!(matches!(missing, EditorError::InvalidEditorCommand { .. }));
    }

    #[test]
    fn editor_env_accepts_a_single_bare_executable_and_spawns_it() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let stub = fixture.stub.clone();
        let preset = EditorPreset::system();

        let mut child = with_editor_env(Some(stub.as_os_str()), || {
            fixture
                .launch("src/main.rs", 1, 1, &preset)
                .expect("single bare EDITOR token must launch")
        });
        let pid = child.id();
        let status = child.wait().expect("wait for editor stub");
        assert!(status.success());
        assert_eq!(
            fixture.read_stub_args(pid),
            vec![OsString::from("--"), target.into_os_string()]
        );

        let accepted = with_editor_env(Some(OsStr::new("code")), resolve_editor_env)
            .expect("bare executable token");
        assert_eq!(accepted, OsString::from("code"));
    }

    #[test]
    fn ft56_symlink_swap_aborts_with_zero_spawns() {
        let _hook_guard = HookGuard::new();
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let outside = fixture.dir.path().join("outside.rs");
        fs::write(&outside, "OUTSIDE SENTINEL\n").expect("write outside file");
        let swapped = Arc::new(AtomicBool::new(false));

        let flag = Arc::clone(&swapped);
        test_hooks::install_pre_spawn_hook(move || {
            fs::remove_file(&target).expect("remove target before symlink swap");
            symlink(&outside, &target).expect("swap target to outside symlink");
            flag.store(true, Ordering::SeqCst);
        });

        let error = fixture
            .launch("src/main.rs", 1, 1, &fixture.preset(default_preset()))
            .expect_err("symlink swap must abort");
        assert!(swapped.load(Ordering::SeqCst), "pre-spawn hook did not run");
        assert!(
            matches!(error, EditorError::TargetChanged { .. }),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn ft56_atomic_rename_swap_aborts_with_zero_spawns() {
        let _hook_guard = HookGuard::new();
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let replacement = fixture.target("src/replacement.rs");
        fs::write(&replacement, "fn replacement() {}\n").expect("write replacement");
        let swapped = Arc::new(AtomicBool::new(false));

        let flag = Arc::clone(&swapped);
        test_hooks::install_pre_spawn_hook(move || {
            fs::rename(&replacement, &target).expect("atomically rename new inode over target");
            flag.store(true, Ordering::SeqCst);
        });

        let error = fixture
            .launch("src/main.rs", 1, 1, &fixture.preset(default_preset()))
            .expect_err("atomic rename swap must abort");
        assert!(swapped.load(Ordering::SeqCst), "pre-spawn hook did not run");
        assert!(
            matches!(error, EditorError::TargetChanged { .. }),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn ft56_ancestor_directory_swap_aborts_with_zero_spawns() {
        let _hook_guard = HookGuard::new();
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let source_dir = fixture.target("src");
        let parked_dir = fixture.root.join("src-parked");
        let outside_dir = fixture.dir.path().join("outside-src");
        fs::create_dir_all(&outside_dir).expect("create outside directory");
        fs::write(outside_dir.join("main.rs"), "OUTSIDE SENTINEL\n").expect("write outside file");
        let swapped = Arc::new(AtomicBool::new(false));

        let flag = Arc::clone(&swapped);
        let target = fixture.target("src/main.rs");
        test_hooks::install_pre_spawn_hook(move || {
            fs::rename(&source_dir, &parked_dir).expect("park real ancestor");
            symlink(&outside_dir, &source_dir).expect("replace ancestor with symlink");
            flag.store(true, Ordering::SeqCst);
        });

        let error = fixture
            .launch("src/main.rs", 1, 1, &fixture.preset(default_preset()))
            .expect_err("ancestor swap must abort");
        assert!(swapped.load(Ordering::SeqCst), "pre-spawn hook did not run");
        assert!(
            matches!(error, EditorError::TargetChanged { .. }),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
        assert_eq!(
            fs::read_to_string(target).expect("read swapped target"),
            "OUTSIDE SENTINEL\n"
        );
    }

    #[test]
    fn ft56_unlink_aborts_with_zero_spawns() {
        let _hook_guard = HookGuard::new();
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let target = fixture.target("src/main.rs");
        let swapped = Arc::new(AtomicBool::new(false));

        let flag = Arc::clone(&swapped);
        test_hooks::install_pre_spawn_hook(move || {
            fs::remove_file(&target).expect("unlink target");
            flag.store(true, Ordering::SeqCst);
        });

        let error = fixture
            .launch("src/main.rs", 1, 1, &fixture.preset(default_preset()))
            .expect_err("unlink must abort");
        assert!(swapped.load(Ordering::SeqCst), "pre-spawn hook did not run");
        assert!(
            matches!(error, EditorError::TargetChanged { .. }),
            "unexpected error: {error:?}"
        );
        fixture.assert_no_spawn();
    }

    #[test]
    fn preset_resolution_from_gui_config_is_allowlisted() {
        let mut config = GuiConfig::default();
        assert_eq!(
            EditorPreset::from_gui_config(&config)
                .expect("default preset")
                .kind(),
            EditorPresetKind::System
        );

        for (name, kind) in [
            ("vscode", EditorPresetKind::VsCode),
            ("code", EditorPresetKind::VsCode),
            ("cursor", EditorPresetKind::Cursor),
            ("zed", EditorPresetKind::Zed),
        ] {
            config.editor_preset_name = name.to_owned();
            assert_eq!(
                EditorPreset::from_gui_config(&config)
                    .expect("known preset")
                    .kind(),
                kind,
                "{name}"
            );
        }

        config.editor_preset_name = "custom".to_owned();
        config.custom_editor_argv_template = Some(vec!["editor".to_owned(), "{path}".to_owned()]);
        assert_eq!(
            EditorPreset::from_gui_config(&config)
                .expect("custom preset")
                .kind(),
            EditorPresetKind::Custom
        );

        config.editor_preset_name = "emacs".to_owned();
        let error = EditorPreset::from_gui_config(&config).expect_err("unknown preset");
        assert!(matches!(error, EditorError::UnknownPreset { .. }));
        assert_eq!(error.code(), "unknown_preset");

        config.editor_preset_name = "custom".to_owned();
        config.custom_editor_argv_template = None;
        let error = EditorPreset::from_gui_config(&config).expect_err("missing template");
        assert!(matches!(error, EditorError::InvalidCustomPreset { .. }));
    }

    #[test]
    fn custom_template_validation_rejects_shells_unknown_placeholders_and_missing_path() {
        for template in [
            vec!["sh".to_owned(), "-c".to_owned(), "id".to_owned()],
            vec!["/bin/bash".to_owned(), "{path}".to_owned()],
            vec!["editor".to_owned(), "{cwd}".to_owned()],
            vec!["editor".to_owned(), "--line".to_owned()],
            vec!["editor".to_owned(), "{path}".to_owned(), String::new()],
            vec!["{path}".to_owned()],
            Vec::new(),
        ] {
            let error = EditorPreset::custom(template.clone())
                .expect_err("invalid custom template must be rejected");
            assert!(
                matches!(error, EditorError::InvalidCustomPreset { .. }),
                "{template:?} returned unexpected error: {error:?}"
            );
        }

        assert!(EditorPreset::custom(vec![
            "editor".to_owned(),
            "--goto".to_owned(),
            "{path}:{line}:{col}".to_owned(),
        ])
        .is_ok());
    }

    #[test]
    fn program_overrides_cannot_be_shells_or_flags() {
        let fixture = Fixture::new(&[("src/main.rs", "fn main() {}\n")]);
        let (config, policy) = default_config();

        for program in ["sh", "/bin/bash", "-code"] {
            let preset = EditorPreset::vscode().with_program(program);
            let error = EditorLauncher::build_argv(
                &config,
                &policy,
                &fixture.repo,
                "src/main.rs",
                1,
                1,
                &preset,
            )
            .expect_err("unsafe program must be rejected");
            assert!(
                matches!(error, EditorError::InvalidEditorCommand { .. }),
                "{program} returned unexpected error: {error:?}"
            );
        }
    }

    #[test]
    fn source_never_uses_proc_self_fd_or_shell_launch() {
        let source = include_str!("editor.rs");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production section");
        let forbidden = [
            ["/proc", "self", "fd"].join("/"),
            ["sh", "-c"].join(" "),
            ["Command", "::", "new", "(\"sh\")"].join(""),
            ["Command", "::", "new", "(\"bash\")"].join(""),
        ];
        for needle in forbidden {
            assert!(
                !production.contains(&needle),
                "editor launcher must not contain {needle:?}"
            );
        }
        assert!(
            production.contains(".args(&validated.argv)"),
            "launch must pass an argv array"
        );
        assert!(
            production.contains("Stdio::null()"),
            "launch must detach standard streams"
        );
    }

    #[test]
    fn safe_editor_error_classification_is_stable() {
        let errors = [
            EditorError::UnsafePath {
                path: "x".to_owned(),
                reason: "test",
            },
            EditorError::AmbiguousColonPath {
                path: "x".to_owned(),
                preset: "zed",
            },
            EditorError::TargetChanged {
                rel_path: "x".to_owned(),
                detail: "test".to_owned(),
            },
        ];
        for error in errors {
            assert_safe_editor_error(error);
        }
    }
}
