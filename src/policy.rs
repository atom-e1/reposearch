#![forbid(unsafe_code)]

//! Security and ignore policy shared by indexing, watch, and live reads (S-03).
//!
//! This module is the single source of truth for D-15 and D-25:
//!
//! * Mandatory excluded directories (`.git`, `target`, `node_modules`,
//!   `vendor`, `.venv`, `dist`, `build`) and secret basename globs
//!   are checked case-insensitively, independently of `.gitignore`, so no
//!   negation rule can ever re-include them.
//! * [`Policy::walk_builder`] configures `ignore` with `require_git(false)` and
//!   `follow_links(false)`, applies the mandatory/secret policy at the entry
//!   predicate, and skips symlinks without descending through them.
//! * [`classify_bytes`] implements the binary NUL sniff over the first 8 KiB
//!   followed by full UTF-8 validation.
//! * [`content_secret_scan`] runs the full D-25 high-confidence credential
//!   pattern set over an entire decoded text file, never per chunk.

use std::{
    path::{Component, Path},
    sync::OnceLock,
};

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use ignore::{Walk, WalkBuilder, WalkParallel};
use regex::{Regex, RegexSet};
use thiserror::Error;

use crate::config::Config;

/// Directories excluded unconditionally, regardless of any `.gitignore`.
///
/// `vendor` is deliberately mandatory per the unified spec: dependency trees
/// are never indexed even when they are ordinary (non-`.git`) directories.
pub const MANDATORY_EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "vendor",
    ".venv",
    "dist",
    "build",
];

/// Secret/sensitive basenames excluded case-insensitively, independently of
/// `.gitignore`. User-supplied `extra_secret_globs` are additive to this list.
pub const SECRET_BASENAME_GLOBS: &[&str] = &[
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "auth.json",
    "credentials*",
    ".netrc",
    ".npmrc",
    ".pgpass",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.ppk",
    "kubeconfig*",
];

/// Number of leading bytes inspected for a NUL byte when classifying a file.
pub const BINARY_SNIFF_BYTES: usize = 8 * 1024;

/// Why a path or file was excluded from indexing/return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkipReason {
    /// A path component matched [`MANDATORY_EXCLUDED_DIRS`].
    MandatoryDir,
    /// A path component matched a secret basename glob.
    SecretPath,
    /// The relative path was absolute or contained `..`/prefix components.
    UnsafePath,
    /// The entry is a symlink (never followed, D-03).
    Symlink,
    /// The file exceeded `max_file_size_bytes`.
    TooLarge,
    /// A NUL byte appeared in the first [`BINARY_SNIFF_BYTES`] bytes.
    Binary,
    /// The file was not valid UTF-8.
    NonUtf8,
    /// The whole file matched a D-25 content-secret pattern.
    ContentSecret,
}

impl SkipReason {
    /// Stable machine-readable identifier for logs and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MandatoryDir => "mandatory_dir",
            Self::SecretPath => "secret_path",
            Self::UnsafePath => "unsafe_path",
            Self::Symlink => "symlink",
            Self::TooLarge => "too_large",
            Self::Binary => "binary",
            Self::NonUtf8 => "non_utf8",
            Self::ContentSecret => "content_secret",
        }
    }
}

impl std::fmt::Display for SkipReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::MandatoryDir => "mandatory excluded directory",
            Self::SecretPath => "secret/sensitive path",
            Self::UnsafePath => "unsafe relative path",
            Self::Symlink => "symlink",
            Self::TooLarge => "file exceeds max_file_size_bytes",
            Self::Binary => "binary file (NUL byte)",
            Self::NonUtf8 => "file is not valid UTF-8",
            Self::ContentSecret => "file contains a high-confidence credential pattern",
        };
        formatter.write_str(message)
    }
}

/// Failure modes while constructing a [`Policy`].
#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("invalid policy glob pattern {pattern:?}: {source}")]
    InvalidGlob {
        pattern: String,
        #[source]
        source: globset::Error,
    },

    #[error("could not compile policy glob set: {0}")]
    GlobSet(#[source] globset::Error),
}

/// Compiled ignore/secret policy derived from [`Config`].
#[derive(Debug, Clone)]
pub struct Policy {
    secret_globs: GlobSet,
    extra_ignore_globs: GlobSet,
}

impl Policy {
    /// Compile the built-in D-15 denylists plus the additive config globs.
    ///
    /// Secret globs are matched case-insensitively. Additive `extra_ignore_globs`
    /// keep `.gitignore`-style case sensitivity.
    pub fn new(config: &Config) -> Result<Self, PolicyError> {
        let secret_patterns = SECRET_BASENAME_GLOBS
            .iter()
            .map(|pattern| (*pattern).to_owned())
            .chain(config.extra_secret_globs.iter().cloned());

        let secret_globs = build_glob_set(secret_patterns, true)?;
        let extra_ignore_globs = build_glob_set(config.extra_ignore_globs.iter().cloned(), false)?;

        Ok(Self {
            secret_globs,
            extra_ignore_globs,
        })
    }

    /// Whether `name` matches a secret basename glob (case-insensitively).
    pub fn is_secret_basename(&self, name: &str) -> bool {
        self.secret_globs.is_match(Path::new(name))
    }

    /// Apply the D-15 path policy to a repo-relative path.
    ///
    /// Any component matching a mandatory excluded directory or any secret
    /// basename glob (including directory components, so `credentials/...` is
    /// rejected) yields the corresponding [`SkipReason`]. Absolute paths and
    /// `..` traversal components are rejected as [`SkipReason::UnsafePath`].
    pub fn check_rel_path(&self, rel_path: &Path) -> Option<SkipReason> {
        for component in rel_path.components() {
            match component {
                Component::CurDir => continue,
                Component::Normal(name) => {
                    let name = name.to_string_lossy();
                    if is_mandatory_excluded_dir(&name) {
                        return Some(SkipReason::MandatoryDir);
                    }
                    if self.is_secret_basename(&name) {
                        return Some(SkipReason::SecretPath);
                    }
                }
                Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                    return Some(SkipReason::UnsafePath);
                }
            }
        }
        None
    }

    /// Build the canonical `ignore` walker for a registered repo root.
    ///
    /// The walker never follows symlinks, honors each nested `.gitignore` even
    /// when the parent directory is not a git repository (`require_git(false)`,
    /// FT-11), and applies mandatory-directory/secret-basename filtering before
    /// and independently of `.gitignore` at the entry predicate. Hidden files
    /// are not skipped wholesale; only the explicit D-15 policy excludes them.
    pub fn walk_builder(&self, root: &Path) -> WalkBuilder {
        let mut builder = WalkBuilder::new(root);
        builder.follow_links(false).require_git(false).hidden(false);

        let policy = self.clone();
        let root = root.to_path_buf();
        builder.filter_entry(move |entry| entry_is_allowed(&policy, &root, entry));
        builder
    }

    /// Convenience wrapper returning a sequential walk for `root`.
    pub fn walk(&self, root: &Path) -> Walk {
        self.walk_builder(root).build()
    }

    /// Convenience wrapper returning a parallel walk for `root`.
    pub fn walk_parallel(&self, root: &Path) -> WalkParallel {
        self.walk_builder(root).build_parallel()
    }

    /// Whether `rel_path` (or its basename) matches an `extra_ignore_globs`
    /// pattern. Watch mode re-applies the same additive ignore policy to every
    /// notified file that a fresh walk would apply.
    pub fn is_extra_ignored(&self, rel_path: &Path) -> bool {
        if self.extra_ignore_globs.is_match(rel_path) {
            return true;
        }
        rel_path
            .file_name()
            .is_some_and(|name| self.extra_ignore_globs.is_match(Path::new(name)))
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self::new(&Config::default()).expect("built-in policy globs must compile")
    }
}

fn build_glob_set(
    patterns: impl IntoIterator<Item = String>,
    case_insensitive: bool,
) -> Result<GlobSet, PolicyError> {
    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        let glob = GlobBuilder::new(&pattern)
            .case_insensitive(case_insensitive)
            .build()
            .map_err(|source| PolicyError::InvalidGlob { pattern, source })?;
        builder.add(glob);
    }
    builder.build().map_err(PolicyError::GlobSet)
}

fn entry_is_allowed(policy: &Policy, root: &Path, entry: &ignore::DirEntry) -> bool {
    // Never reject the registered root itself: the user selected it explicitly,
    // even if its basename happens to look like a mandatory/secret directory.
    if entry.depth() == 0 {
        return true;
    }
    if entry
        .file_type()
        .is_some_and(|file_type| file_type.is_symlink())
    {
        return false;
    }

    let path = entry.path();
    let rel_path = path.strip_prefix(root).unwrap_or(path);
    if policy.check_rel_path(rel_path).is_some() {
        return false;
    }
    !policy.is_extra_ignored(rel_path)
}

/// Case-insensitive mandatory-directory check (D-15).
pub fn is_mandatory_excluded_dir(name: &str) -> bool {
    MANDATORY_EXCLUDED_DIRS
        .iter()
        .any(|excluded| name.eq_ignore_ascii_case(excluded))
}

/// Classification of raw file bytes before chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentKind {
    /// Valid UTF-8 with no NUL byte in the first [`BINARY_SNIFF_BYTES`].
    Text,
    /// A NUL byte was found in the first [`BINARY_SNIFF_BYTES`].
    Binary,
    /// No NUL byte was sniffed, but the full content is not valid UTF-8.
    NonUtf8,
}

/// Classify raw file bytes using the S-03 binary sniff + UTF-8 checks.
///
/// The NUL sniff is deliberately limited to the first 8 KiB (the binary
/// classifier is a cheap heuristic); UTF-8 validation covers the whole file.
pub fn classify_bytes(bytes: &[u8]) -> ContentKind {
    if bytes.iter().take(BINARY_SNIFF_BYTES).any(|&byte| byte == 0) {
        return ContentKind::Binary;
    }
    if std::str::from_utf8(bytes).is_ok() {
        ContentKind::Text
    } else {
        ContentKind::NonUtf8
    }
}

/// Validate that `bytes` may be indexed as text, returning the decoded `str`.
///
/// Returns [`SkipReason::Binary`] for a NUL byte in the first 8 KiB and
/// [`SkipReason::NonUtf8`] for invalid UTF-8 anywhere in the file.
pub fn validate_text(bytes: &[u8]) -> Result<&str, SkipReason> {
    if bytes.iter().take(BINARY_SNIFF_BYTES).any(|&byte| byte == 0) {
        return Err(SkipReason::Binary);
    }
    std::str::from_utf8(bytes).map_err(|_| SkipReason::NonUtf8)
}

struct SecretPatterns {
    /// Single-pass combined DFA across all 8 fixed patterns (indices 0..8)
    /// plus the assignment prefilter (index 8).
    all: RegexSet,
    assignment_index: usize,
    assignment: Regex,
}

fn secret_patterns() -> &'static SecretPatterns {
    static PATTERNS: OnceLock<SecretPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        const ASSIGNMENT_PATTERN: &str = r#"(?i)(?:^|[\s,{;(])(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key|secret|token|password|passwd)\s*[=:]\s*["']?(?P<value>[A-Za-z0-9+/_.\-]{16,})["']?"#;
        const ALL_PATTERNS: &[&str] = &[
            // 0: AWS access key IDs (D-25 / FT-63 / R4P6-1).
            r"(?:AKIA|ASIA)[0-9A-Z]{16}",
            // 1: PEM private-key block headers (RSA, EC, OPENSSH, ...).
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
            // 2-3: GitHub classic and fine-grained tokens.
            r"gh[pousr]_[A-Za-z0-9]{20,}",
            r"github_pat_[A-Za-z0-9_]{22,}",
            // 4: OpenAI/Anthropic legacy and project-scoped keys.
            r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}",
            // 5: Google API keys.
            r"AIza[0-9A-Za-z_\-]{35}",
            // 6: Slack bot/app/user/refresh/... tokens.
            r"xox[baprs]-[A-Za-z0-9\-]{10,}",
            // 7: Stripe live secret keys.
            r"sk_live_[0-9A-Za-z]{20,}",
            // 8: Quoted or unquoted credential assignments (prefilter).
            ASSIGNMENT_PATTERN,
        ];

        let all = RegexSet::new(ALL_PATTERNS)
            .expect("built-in content-secret RegexSet must compile");
        let assignment = Regex::new(ASSIGNMENT_PATTERN)
            .expect("built-in content-secret assignment regex must compile");

        SecretPatterns {
            all,
            assignment_index: ALL_PATTERNS.len() - 1,
            assignment,
        }
    })
}

const PLACEHOLDER_MARKERS: &[&str] = &["example", "changeme", "xxxx"];

fn is_placeholder_value(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    PLACEHOLDER_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Whether an entire decoded UTF-8 file contains a D-25 high-confidence
/// credential pattern.
///
/// Callers must pass the **whole file** text (never a chunk) so credentials
/// split across chunk boundaries cannot evade detection. Ordinary assignment
/// values that are obvious placeholders (`example`, `changeme`, `xxxx`) are
/// not treated as secrets.
pub fn content_secret_scan(full_file_text: &str) -> bool {
    let patterns = secret_patterns();
    let matches = patterns.all.matches(full_file_text);
    if !matches.matched_any() {
        return false;
    }
    // Any fixed-prefix credential hit (indices 0..assignment_index) is
    // immediately a secret without needing capture extraction.
    for idx in matches.iter() {
        if idx < patterns.assignment_index {
            return true;
        }
    }

    // Only the assignment pattern matched; extract capture values to filter
    // obvious placeholders (`example`, `changeme`, `xxxx`).
    patterns
        .assignment
        .captures_iter(full_file_text)
        .any(|captures| {
            captures
                .name("value")
                .is_some_and(|value| !is_placeholder_value(value.as_str()))
        })
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::fs;

    use std::path::PathBuf;

    use super::*;
    use crate::db::test_support::TestDir;

    fn test_policy(config: &Config) -> Policy {
        Policy::new(config).expect("compile policy")
    }

    fn walk_paths(policy: &Policy, root: &Path) -> Vec<PathBuf> {
        policy
            .walk(root)
            .map(|entry| entry.expect("walk entry").into_path())
            .collect()
    }

    fn walk_file_names(policy: &Policy, root: &Path) -> Vec<String> {
        walk_paths(policy, root)
            .into_iter()
            .filter_map(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .collect()
    }

    fn write(relative: &str, contents: &str, root: &Path) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture parent directory");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    #[test]
    fn mandatory_directories_include_vendor_and_all_spec_entries() {
        for required in [
            ".git",
            "target",
            "node_modules",
            "vendor",
            ".venv",
            "dist",
            "build",
        ] {
            assert!(
                MANDATORY_EXCLUDED_DIRS.contains(&required),
                "{required} must be a mandatory excluded directory"
            );
            assert!(is_mandatory_excluded_dir(required));
            assert!(
                is_mandatory_excluded_dir(&required.to_uppercase()),
                "mandatory directory matching must be case-insensitive"
            );
        }
        assert!(!is_mandatory_excluded_dir("src"));
        assert!(!is_mandatory_excluded_dir("vendored"));
    }

    #[test]
    fn secret_globs_cover_the_full_d15_set() {
        for required in [
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "id_rsa*",
            "id_ed25519*",
            "id_ecdsa*",
            "auth.json",
            "credentials*",
            ".netrc",
            ".npmrc",
            ".pgpass",
            "*.p12",
            "*.pfx",
            "*.jks",
            "*.ppk",
            "kubeconfig*",
        ] {
            assert!(
                SECRET_BASENAME_GLOBS.contains(&required),
                "{required} must be a built-in secret glob"
            );
        }
    }

    #[test]
    fn secret_basenames_match_case_insensitively() {
        let policy = Policy::default();
        for name in [
            ".env",
            ".ENV",
            ".Env.local",
            ".env.production",
            "server.pem",
            "Server.PEM",
            "tls.KEY",
            "id_rsa",
            "ID_RSA",
            "id_rsa.pub",
            "ID_ED25519",
            "ID_ECDSA",
            "auth.json",
            "Auth.JSON",
            "credentials",
            "Credentials-prod.json",
            ".netrc",
            ".NPMRC",
            ".PGPASS",
            "cert.p12",
            "cert.PFX",
            "store.JKS",
            "key.PPK",
            "kubeconfig",
            "KUBECONFIG.prod",
        ] {
            assert!(
                policy.is_secret_basename(name),
                "{name} must be classified as a secret basename"
            );
        }

        for name in [
            "main.rs",
            "env.rs",
            "environment.rs",
            "keyboard.rs",
            "monkey.rs",
            "Dockerfile",
        ] {
            assert!(
                !policy.is_secret_basename(name),
                "{name} must not be classified as a secret basename"
            );
        }

        // Prefix globs intentionally cover related names.
        assert!(policy.is_secret_basename("credentials_test.rs"));
    }

    #[test]
    fn relative_path_policy_checks_every_component() {
        let policy = Policy::default();

        assert_eq!(
            policy.check_rel_path(Path::new("src/vendor/lib.rs")),
            Some(SkipReason::MandatoryDir)
        );
        assert_eq!(
            policy.check_rel_path(Path::new("SRC/Target/debug/app")),
            Some(SkipReason::MandatoryDir)
        );
        assert_eq!(
            policy.check_rel_path(Path::new("credentials/key.txt")),
            Some(SkipReason::SecretPath)
        );
        assert_eq!(
            policy.check_rel_path(Path::new("nested/.ENV")),
            Some(SkipReason::SecretPath)
        );
        assert_eq!(
            policy.check_rel_path(Path::new("../outside.txt")),
            Some(SkipReason::UnsafePath)
        );
        assert_eq!(
            policy.check_rel_path(Path::new("/etc/passwd")),
            Some(SkipReason::UnsafePath)
        );
        assert_eq!(policy.check_rel_path(Path::new("src/main.rs")), None);
        assert_eq!(policy.check_rel_path(Path::new("./src/lib.rs")), None);
    }

    #[test]
    fn gitignore_negation_cannot_reinclude_secret_or_mandatory_paths() {
        let dir = TestDir::new();
        let root = dir.path();

        write(
            ".gitignore",
            "!.env\n!auth.json\ndist/\n!dist/keep.txt\ntarget/\n!target/keep.txt\nvendor/\n!vendor/lib.rs\n.git/\n!.git/config\n",
            root,
        );
        write("keep.txt", "ordinary", root);
        write(".env", "SECRET=1", root);
        write("auth.json", "{}", root);
        write("dist/keep.txt", "mandatory dir", root);
        write("target/keep.txt", "mandatory dir", root);
        write("vendor/lib.rs", "dependency", root);
        write(".git/config", "SENTINEL", root);

        let names = walk_file_names(&Policy::default(), root);

        assert!(names.contains(&"keep.txt".to_owned()));
        assert!(!names.contains(&".env".to_owned()));
        assert!(!names.contains(&"auth.json".to_owned()));
        assert!(
            !names.iter().any(|name| name == ".git"),
            ".git must always be excluded"
        );
        assert!(
            !walk_paths(&Policy::default(), root).iter().any(|path| path
                .starts_with(root.join("dist"))
                || path.starts_with(root.join("target"))
                || path.starts_with(root.join("vendor"))
                || path.starts_with(root.join(".git"))),
            "mandatory directories must never be walked"
        );
    }

    #[test]
    fn case_variant_secret_files_are_excluded_from_walks() {
        let dir = TestDir::new();
        let root = dir.path();
        write("main.rs", "fn main() {}", root);
        write(".ENV", "SECRET=1", root);
        write("Auth.JSON", "{}", root);
        write("ID_RSA", "key", root);
        write("Server.PEM", "pem", root);

        let names = walk_file_names(&Policy::default(), root);
        assert!(names.contains(&"main.rs".to_owned()));
        for excluded in [".ENV", "Auth.JSON", "ID_RSA", "Server.PEM"] {
            assert!(
                !names.contains(&excluded.to_owned()),
                "{excluded} must be excluded regardless of case"
            );
        }
    }

    #[test]
    fn mandatory_directories_are_excluded_without_any_gitignore() {
        let dir = TestDir::new();
        let root = dir.path();
        write("main.rs", "fn main() {}", root);
        for mandatory in MANDATORY_EXCLUDED_DIRS {
            write(&format!("{mandatory}/nested/file.txt"), "content", root);
        }

        let paths = walk_paths(&Policy::default(), root);
        assert!(paths.contains(&root.join("main.rs")));
        for mandatory in MANDATORY_EXCLUDED_DIRS {
            assert!(
                !paths
                    .iter()
                    .any(|path| path.starts_with(root.join(mandatory))),
                "{mandatory} must never be walked"
            );
        }
    }

    #[test]
    fn nested_gitignores_are_honored_without_a_git_parent() {
        let dir = TestDir::new();
        let root = dir.path();
        // No `.git` directory anywhere above or below: require_git(false) must
        // still apply each nested repository's own .gitignore (FT-11).
        assert!(!root.join(".git").exists());

        write("repo-a/.gitignore", "ignored.txt\n", root);
        write("repo-a/ignored.txt", "ignored", root);
        write("repo-a/keep.txt", "keep", root);

        write("repo-b/.gitignore", "*.tmp\n", root);
        write("repo-b/scratch.tmp", "ignored", root);
        write("repo-b/keep.rs", "fn keep() {}", root);

        let paths = walk_paths(&Policy::default(), root);
        assert!(paths.contains(&root.join("repo-a/keep.txt")));
        assert!(!paths.contains(&root.join("repo-a/ignored.txt")));
        assert!(paths.contains(&root.join("repo-b/keep.rs")));
        assert!(!paths.contains(&root.join("repo-b/scratch.tmp")));
    }

    #[test]
    fn gitignore_negation_still_works_for_ordinary_files() {
        let dir = TestDir::new();
        let root = dir.path();
        write(".gitignore", "*.log\n!important.log\n", root);
        write("debug.log", "ignored", root);
        write("important.log", "included", root);
        write("main.rs", "fn main() {}", root);

        let paths = walk_paths(&Policy::default(), root);
        assert!(paths.contains(&root.join("important.log")));
        assert!(!paths.contains(&root.join("debug.log")));
        assert!(paths.contains(&root.join("main.rs")));
    }

    #[test]
    fn extra_secret_and_ignore_globs_are_additive() {
        let config = Config {
            extra_secret_globs: vec!["*.token".to_owned()],
            extra_ignore_globs: vec!["*.log".to_owned()],
            ..Config::default()
        };
        let policy = test_policy(&config);

        let dir = TestDir::new();
        let root = dir.path();
        write("app.token", "secret", root);
        write("APP.TOKEN", "secret", root);
        write("debug.log", "ignored", root);
        write("main.rs", "fn main() {}", root);

        let names = walk_file_names(&policy, root);
        assert!(names.contains(&"main.rs".to_owned()));
        assert!(!names.contains(&"app.token".to_owned()));
        assert!(!names.contains(&"APP.TOKEN".to_owned()));
        assert!(!names.contains(&"debug.log".to_owned()));
    }

    #[test]
    fn invalid_config_glob_fails_fast() {
        let config = Config {
            extra_secret_globs: vec!["[".to_owned()],
            ..Config::default()
        };
        let error = Policy::new(&config).expect_err("invalid glob must fail");
        assert!(matches!(error, PolicyError::InvalidGlob { .. }));
        assert!(error.to_string().contains("invalid policy glob pattern"));

        let config = Config {
            extra_ignore_globs: vec!["[".to_owned()],
            ..Config::default()
        };
        assert!(matches!(
            Policy::new(&config),
            Err(PolicyError::InvalidGlob { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn walker_never_follows_symlinks() {
        let dir = TestDir::new();
        let root = dir.path().join("repo");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&root).expect("create repo");
        fs::create_dir_all(&outside).expect("create outside dir");
        write("keep.txt", "inside", &root);
        write("secret.txt", "OUTSIDE SENTINEL", &outside);

        std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("linked.txt"))
            .expect("create file symlink");
        std::os::unix::fs::symlink(&outside, root.join("linked-dir"))
            .expect("create directory symlink");

        let paths = walk_paths(&Policy::default(), &root);
        assert!(paths.contains(&root.join("keep.txt")));
        assert!(
            !paths
                .iter()
                .any(|path| path.starts_with(root.join("linked"))),
            "symlink entries must never be walked: {paths:?}"
        );
    }

    #[test]
    fn binary_sniff_only_checks_first_8k() {
        let mut bytes = vec![b'a'; 8192];
        bytes[8191] = 0;
        assert_eq!(classify_bytes(&bytes), ContentKind::Binary);
        assert_eq!(validate_text(&bytes), Err(SkipReason::Binary));

        let mut bytes = vec![b'a'; 8193];
        bytes[8192] = 0;
        // A NUL beyond the sniff window is still valid UTF-8, matching the
        // documented first-8-KiB heuristic.
        assert_eq!(classify_bytes(&bytes), ContentKind::Text);
        assert!(validate_text(&bytes).is_ok());

        let latin1 = [b'c', b'a', b'f', 0xe9];
        assert_eq!(classify_bytes(&latin1), ContentKind::NonUtf8);
        assert_eq!(validate_text(&latin1), Err(SkipReason::NonUtf8));
        assert_eq!(classify_bytes(b"fn main() {}"), ContentKind::Text);
    }

    #[test]
    fn content_secret_scan_detects_every_pattern_family() {
        // Assemble synthetic test fixtures from prefix + dummy body at runtime
        // so static secret scanners do not raise false positives on unit tests.
        let cases: Vec<String> = [
            // AWS access key IDs, both current prefixes.
            ("AKIA", "ABCDEFGHIJKLMNOP"),
            ("ASIA", "ABCDEFGHIJKLMNOP"),
            // PEM private-key headers.
            ("-----BEGIN ", "RSA PRIVATE KEY-----"),
            ("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
            ("-----BEGIN ", "EC PRIVATE KEY-----"),
            ("-----BEGIN ", "PRIVATE KEY-----"),
            // GitHub classic and fine-grained tokens.
            ("ghp_", "0123456789abcdefghij"),
            ("gho_", "0123456789abcdefghij"),
            ("ghu_", "0123456789abcdefghij"),
            ("ghs_", "0123456789abcdefghij"),
            ("ghr_", "0123456789abcdefghij"),
            ("github_pat_", "11ABCDEFG0123456789ABC"),
            // OpenAI/Anthropic key forms.
            ("sk-", "abcdefghijklmnopqrst"),
            ("sk-proj-", "abcdefghijklmnopqrst"),
            ("sk-ant-", "abcdefghijklmnopqrst"),
            // Google, Slack, Stripe.
            ("AIza", "0123456789abcdefghijklmnopqrstuvwxy"),
            ("xoxb-", "0123456789"),
            ("xoxp-", "0123456789"),
            ("xoxa-", "0123456789"),
            ("xoxr-", "0123456789"),
            ("xoxs-", "0123456789"),
            ("sk_live_", "0123456789abcdefghij"),
        ]
        .into_iter()
        .map(|(prefix, body)| format!("{prefix}{body}"))
        .collect();
        for case in &cases {
            assert!(
                content_secret_scan(case),
                "must detect credential pattern in {case:?}"
            );
        }
    }

    #[test]
    fn content_secret_scan_detects_quoted_and_unquoted_assignments() {
        let assignments = [
            "let api_key = \"abcdefghijklmnop1234\";",
            "api-key: abcdefghijklmnop1234",
            "API_KEY=abcdefghijklmnop1234",
            "access_token = abcdefghijklmnop1234",
            "auth_token: 'abcdefghijklmnop1234'",
            "client_secret = abcdefghijklmnop1234",
            "secret_key: abcdefghijklmnop1234",
            "secret=abcdefghijklmnop1234",
            "token = abcdefghijklmnop1234",
            "PASSWORD=abcdefghijklmnop1234",
            "passwd: \"abcdefghijklmnop1234\"",
            "let token =\n    \"abcdefghijklmnop1234\";",
        ];
        for assignment in assignments {
            assert!(
                content_secret_scan(assignment),
                "must detect credential assignment in {assignment:?}"
            );
        }
    }

    #[test]
    fn content_secret_scan_ignores_placeholders_and_ordinary_code() {
        let benign = [
            "api_key = \"example_api_key_1234\"",
            "token = \"xxxxxxxxxxxxxxxxxxxx\"",
            "password = \"changeme\"",
            "fn main() { println!(\"hello world\"); }",
            "pub struct Config { pub api_key: String, pub token: String }",
            "let token = user.len();",
            "const MAX_TOKEN: usize = 42;",
            "// This function authenticates the user and stores a session.",
            "-----BEGIN PUBLIC KEY-----",
        ];
        for text in benign {
            assert!(
                !content_secret_scan(text),
                "must not flag benign text {text:?}"
            );
        }
    }

    #[test]
    fn content_secret_scan_covers_whole_file_across_chunk_boundaries() {
        let mut lines: Vec<String> = (1..=220).map(|line| format!("// line {line}")).collect();
        lines[99] = "// boundary area".to_owned();
        lines[100] = "const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";".to_owned();
        let text = lines.join("\n");
        assert!(content_secret_scan(&text));

        let mut lines: Vec<String> = (1..=220).map(|line| format!("// line {line}")).collect();
        // 200 lines of content exercise a chunk boundary without embedding any
        // credential pattern at all.
        lines[101] = "let harmless = 1;".to_owned();
        let text = lines.join("\n");
        assert!(!content_secret_scan(&text));
    }

    #[test]
    fn skip_reason_identifiers_are_stable() {
        assert_eq!(SkipReason::ContentSecret.as_str(), "content_secret");
        assert_eq!(SkipReason::MandatoryDir.as_str(), "mandatory_dir");
        assert_eq!(SkipReason::SecretPath.as_str(), "secret_path");
        assert_eq!(SkipReason::Binary.as_str(), "binary");
        assert_eq!(SkipReason::NonUtf8.as_str(), "non_utf8");
        assert_eq!(SkipReason::TooLarge.as_str(), "too_large");
        assert_eq!(SkipReason::Symlink.as_str(), "symlink");
        assert_eq!(SkipReason::UnsafePath.as_str(), "unsafe_path");
        assert_eq!(
            SkipReason::ContentSecret.to_string(),
            "file contains a high-confidence credential pattern"
        );
    }
}
