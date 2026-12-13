#![forbid(unsafe_code)]

//! Jailed filesystem access shared by the indexer and MCP (S-04, D-03, D-13).
//!
//! Every filesystem hop is performed with safe `rustix::fs` calls:
//!
//! * [`open_repo_root`] starts at `/` and traverses the registered canonical
//!   root with zero symlinks permitted, then verifies the opened descriptor's
//!   `(st_dev, st_ino)` against the identity captured at registration time.
//! * [`resolve_regular_file`] resolves a repo-relative path beneath an already
//!   opened root descriptor, enforcing `O_NOFOLLOW` atomically at every
//!   component and rejecting anything that is not a regular file via `fstat`
//!   on the opened descriptor (never on a path).
//!
//! Linux uses the atomic `openat2(..., RESOLVE_NO_SYMLINKS)` /
//! `RESOLVE_BENEATH` fast path and falls back to component-wise `openat` when
//! `openat2` is unavailable (`ENOSYS`). macOS always uses the component-wise
//! `openat` path. Neither path ever performs a `stat`-then-`open` sequence, so
//! there is no check/use window for an attacker to swap in a symlink.

use std::{
    io,
    os::fd::{BorrowedFd, OwnedFd},
    path::{Component, Path, PathBuf},
};

use rustix::fs::{fstat, openat, FileType, Mode, OFlags, Stat};
use thiserror::Error;

/// Failure modes for jailed filesystem resolution.
#[derive(Debug, Error)]
pub enum JailError {
    /// A repo-relative path was empty, absolute, contained a NUL byte, or
    /// contained `.`/`..`/empty components.
    #[error("unsafe relative path {path:?}: {reason}")]
    UnsafePath { path: String, reason: &'static str },

    /// A repository root path was not absolute or contained traversal.
    #[error("unsafe repository root path {path:?}: {reason}")]
    UnsafeRootPath { path: PathBuf, reason: &'static str },

    /// The registered root (or one of its ancestors) was replaced by a
    /// symlink or a different directory, or the root is no longer a directory.
    #[error(
        "repository root was replaced by a symlink or a different directory; refusing to follow it"
    )]
    RootReplacedOrSymlink,

    /// A symlink (or a non-directory) was encountered in an intermediate
    /// component of a repo-relative path.
    #[error("refusing to resolve {path:?}: a symlink or non-directory was encountered")]
    SymlinkRejected { path: String },

    /// The opened target exists but is not a regular file (FIFO, socket,
    /// device, directory, ...).
    #[error("refusing to open {path:?}: target is not a regular file")]
    NotRegularFile { path: String },

    /// Any other I/O failure from the jailed open.
    #[error("filesystem error while resolving {path:?}: {source}")]
    Io {
        path: String,
        #[source]
        source: io::Error,
    },
}

/// Open the registered repository root through an atomic no-follow traversal
/// starting at `/` (D-13).
///
/// `canonical_root` must be the canonicalized absolute root persisted at `add`
/// time (zero symlink components). When `expected_identity` is `Some`, the
/// opened directory's `(st_dev, st_ino)` must match exactly; otherwise the
/// call fails with [`JailError::RootReplacedOrSymlink`]. The returned identity
/// on success is always the freshly `fstat`'d `(dev, ino)`.
pub fn open_repo_root(
    canonical_root: &Path,
    expected_identity: Option<(u64, u64)>,
) -> Result<(OwnedFd, u64, u64), JailError> {
    validate_root_path(canonical_root)?;

    let root_fd = open_root_no_follow(canonical_root)?;
    let stat = fstat(&root_fd).map_err(|source| JailError::Io {
        path: canonical_root.display().to_string(),
        source: io::Error::from(source),
    })?;

    if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
        return Err(JailError::RootReplacedOrSymlink);
    }

    let (dev, ino) = dev_ino(&stat);
    if expected_identity.is_some_and(|expected| expected != (dev, ino)) {
        return Err(JailError::RootReplacedOrSymlink);
    }

    Ok((root_fd, dev, ino))
}

/// Resolve `rel_path` beneath `root_fd` to an opened regular file.
///
/// The path is validated before any syscall. Intermediate directories are
/// opened with `O_NOFOLLOW | O_DIRECTORY`, the leaf with
/// `O_NOFOLLOW | O_NONBLOCK`, and the resulting descriptor is `fstat`'d on the
/// fd itself. Non-regular targets are rejected without ever reading from them.
pub fn resolve_regular_file(
    root_fd: BorrowedFd<'_>,
    rel_path: &str,
) -> Result<(std::fs::File, Stat), JailError> {
    validate_rel_path(rel_path)?;

    let file_fd = open_rel_no_follow(root_fd, rel_path)?;
    let stat = fstat(&file_fd).map_err(|source| JailError::Io {
        path: rel_path.to_owned(),
        source: io::Error::from(source),
    })?;

    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(JailError::NotRegularFile {
            path: rel_path.to_owned(),
        });
    }

    Ok((std::fs::File::from(file_fd), stat))
}

fn validate_root_path(path: &Path) -> Result<(), JailError> {
    use std::os::unix::ffi::OsStrExt;

    if !path.is_absolute() {
        return Err(JailError::UnsafeRootPath {
            path: path.to_path_buf(),
            reason: "must be an absolute canonical path",
        });
    }
    if path.as_os_str().as_bytes().contains(&0) {
        return Err(JailError::UnsafeRootPath {
            path: path.to_path_buf(),
            reason: "must not contain NUL bytes",
        });
    }
    for component in path.components() {
        match component {
            Component::RootDir | Component::Normal(_) => {}
            Component::CurDir | Component::ParentDir | Component::Prefix(_) => {
                return Err(JailError::UnsafeRootPath {
                    path: path.to_path_buf(),
                    reason: "must not contain `.`, `..`, or platform-prefix components",
                });
            }
        }
    }
    Ok(())
}

fn validate_rel_path(rel_path: &str) -> Result<(), JailError> {
    if rel_path.is_empty() {
        return Err(unsafe_rel(rel_path, "must not be empty"));
    }
    if rel_path.starts_with('/') {
        return Err(unsafe_rel(rel_path, "must not be absolute"));
    }
    if rel_path.contains('\0') {
        return Err(unsafe_rel(rel_path, "must not contain NUL bytes"));
    }
    for segment in rel_path.split('/') {
        if segment.is_empty() {
            return Err(unsafe_rel(rel_path, "must not contain empty components"));
        }
        if segment == "." || segment == ".." {
            return Err(unsafe_rel(
                rel_path,
                "must not contain `.` or `..` components",
            ));
        }
    }
    Ok(())
}

fn unsafe_rel(path: &str, reason: &'static str) -> JailError {
    JailError::UnsafePath {
        path: path.to_owned(),
        reason,
    }
}

fn dev_ino(stat: &Stat) -> (u64, u64) {
    // `st_dev`/`st_ino` are `u64` on some platforms (Linux) and signed on
    // others (macOS); the cast is necessary on the latter and harmless on the
    // former.
    #[allow(clippy::unnecessary_cast)]
    {
        (stat.st_dev as u64, stat.st_ino as u64)
    }
}

fn open_root_no_follow(canonical_root: &Path) -> Result<OwnedFd, JailError> {
    let slash = rustix::fs::open(
        "/",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|source| JailError::Io {
        path: "/".to_owned(),
        source: io::Error::from(source),
    })?;

    if canonical_root == Path::new("/") {
        return Ok(slash);
    }

    #[cfg(target_os = "linux")]
    if let Some(root_fd) = try_openat2_root(&slash, canonical_root)? {
        return Ok(root_fd);
    }

    open_root_componentwise(slash, canonical_root)
}

#[cfg(target_os = "linux")]
fn try_openat2_root(slash: &OwnedFd, canonical_root: &Path) -> Result<Option<OwnedFd>, JailError> {
    use rustix::{
        fs::{openat2, ResolveFlags},
        io::Errno,
    };

    let relative = canonical_root
        .strip_prefix("/")
        .map_err(|_| JailError::UnsafeRootPath {
            path: canonical_root.to_path_buf(),
            reason: "must be an absolute canonical path",
        })?;

    match openat2(
        slash,
        relative,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS,
    ) {
        Ok(root_fd) => Ok(Some(root_fd)),
        Err(error) if error == Errno::NOSYS => Ok(None),
        Err(error) => Err(root_error(canonical_root, error)),
    }
}

fn open_root_componentwise(
    mut current: OwnedFd,
    canonical_root: &Path,
) -> Result<OwnedFd, JailError> {
    for component in canonical_root.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => {
                current = openat(
                    &current,
                    name,
                    OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC,
                    Mode::empty(),
                )
                .map_err(|source| root_error(canonical_root, source))?;
            }
            // Rejected by `validate_root_path`.
            Component::ParentDir | Component::Prefix(_) => {
                return Err(JailError::UnsafeRootPath {
                    path: canonical_root.to_path_buf(),
                    reason: "must not contain `..` or platform-prefix components",
                });
            }
        }
    }
    Ok(current)
}

fn root_error(path: &Path, source: rustix::io::Errno) -> JailError {
    if is_symlink_or_nondir(source) {
        JailError::RootReplacedOrSymlink
    } else {
        JailError::Io {
            path: path.display().to_string(),
            source: io::Error::from(source),
        }
    }
}

fn open_rel_no_follow(root_fd: BorrowedFd<'_>, rel_path: &str) -> Result<OwnedFd, JailError> {
    #[cfg(target_os = "linux")]
    if let Some(file_fd) = try_openat2_file(root_fd, rel_path)? {
        return Ok(file_fd);
    }

    open_rel_componentwise(root_fd, rel_path)
}

#[cfg(target_os = "linux")]
fn try_openat2_file(root_fd: BorrowedFd<'_>, rel_path: &str) -> Result<Option<OwnedFd>, JailError> {
    use rustix::{
        fs::{openat2, ResolveFlags},
        io::Errno,
    };

    match openat2(
        root_fd,
        rel_path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    ) {
        Ok(file_fd) => Ok(Some(file_fd)),
        Err(error) if error == Errno::NOSYS => Ok(None),
        Err(error) => Err(rel_error(rel_path, error)),
    }
}

fn open_rel_componentwise(root_fd: BorrowedFd<'_>, rel_path: &str) -> Result<OwnedFd, JailError> {
    // `validate_rel_path` guarantees at least one non-empty segment, so
    // `next_back` always yields a leaf and the remaining iterator yields the
    // intermediate directories in order.
    let mut segments = rel_path.split('/');
    let leaf = segments
        .next_back()
        .expect("validated relative path has a leaf component");

    let mut current = rustix::io::dup(root_fd).map_err(|source| JailError::Io {
        path: rel_path.to_owned(),
        source: io::Error::from(source),
    })?;

    for directory in segments {
        current = openat(
            &current,
            directory,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|source| rel_error(rel_path, source))?;
    }

    openat(
        &current,
        leaf,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|source| rel_error(rel_path, source))
}

fn rel_error(path: &str, source: rustix::io::Errno) -> JailError {
    if is_symlink_or_nondir(source) {
        JailError::SymlinkRejected {
            path: path.to_owned(),
        }
    } else {
        JailError::Io {
            path: path.to_owned(),
            source: io::Error::from(source),
        }
    }
}

fn is_symlink_or_nondir(error: rustix::io::Errno) -> bool {
    use rustix::io::Errno;
    error == Errno::LOOP || error == Errno::MLINK || error == Errno::NOTDIR
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::{
        fs,
        io::Read,
        os::{
            fd::AsFd,
            unix::fs::{symlink, MetadataExt},
        },
        path::{Path, PathBuf},
        process::Command,
        sync::atomic::{AtomicBool, Ordering},
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::db::test_support::TestDir;

    fn canonical(path: &Path) -> PathBuf {
        fs::canonicalize(path).expect("canonicalize fixture path")
    }

    fn make_dir(path: &Path) {
        fs::create_dir_all(path).expect("create fixture directory");
    }

    fn write_file(root: &Path, rel: &str, contents: &str) {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            make_dir(parent);
        }
        fs::write(path, contents).expect("write fixture file");
    }

    fn open_verified(root: &Path) -> (OwnedFd, u64, u64) {
        let (root_fd, dev, ino) = open_repo_root(root, None).expect("open repo root");
        let metadata = fs::metadata(root).expect("read fixture root metadata");
        assert_eq!((dev, ino), (metadata.dev(), metadata.ino()));
        (root_fd, dev, ino)
    }

    #[test]
    fn opens_regular_files_beneath_the_root() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        write_file(&root, "src/main.rs", "fn main() {}\n");

        let (root_fd, _, _) = open_verified(&root);
        let (mut file, stat) =
            resolve_regular_file(root_fd.as_fd(), "src/main.rs").expect("resolve regular file");
        assert_eq!(stat.st_size, 13);

        let mut contents = String::new();
        file.read_to_string(&mut contents).expect("read file");
        assert_eq!(contents, "fn main() {}\n");
    }

    #[test]
    fn verifies_expected_root_identity() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        write_file(&root, "main.rs", "fn main() {}");

        let (root_fd, dev, ino) = open_verified(&root);
        drop(root_fd);

        let (reopened, reopened_dev, reopened_ino) =
            open_repo_root(&root, Some((dev, ino))).expect("identity matches");
        drop(reopened);
        assert_eq!((reopened_dev, reopened_ino), (dev, ino));

        let other = dir.path().join("other");
        make_dir(&other);
        let other = canonical(&other);
        let error = open_repo_root(&other, Some((dev, ino))).expect_err("identity must mismatch");
        assert!(
            matches!(error, JailError::RootReplacedOrSymlink),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn rejects_unsafe_relative_paths_before_any_syscall() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        write_file(&root, "inside.txt", "inside");
        let (root_fd, _, _) = open_verified(&root);

        for rel_path in [
            "",
            "/etc/passwd",
            "../outside.txt",
            "../../etc/passwd",
            ".",
            "..",
            "a/../b",
            "a/./b",
            "a//b",
            "a/",
            "nul\0byte",
        ] {
            let error = resolve_regular_file(root_fd.as_fd(), rel_path)
                .err()
                .unwrap_or_else(|| panic!("{rel_path:?} must be rejected"));
            assert!(
                matches!(error, JailError::UnsafePath { .. }),
                "{rel_path:?} returned unexpected error: {error:?}"
            );
        }
    }

    #[test]
    fn rejects_file_and_directory_symlinks_inside_the_repo() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        let outside_path = dir.path().join("outside");
        make_dir(&outside_path);
        write_file(&outside_path, "secret.txt", "OUTSIDE SENTINEL");
        let outside = canonical(&outside_path);

        write_file(&root, "real.txt", "inside");
        write_file(&root, "real_dir/inner.txt", "inside inner");
        symlink(root.join("real.txt"), root.join("linked.txt")).expect("create file symlink");
        symlink(root.join("real_dir"), root.join("linked_dir")).expect("create dir symlink");
        symlink(outside.join("secret.txt"), root.join("outside_link.txt"))
            .expect("create outside file symlink");
        symlink(&outside, root.join("outside_dir_link")).expect("create outside dir symlink");

        let (root_fd, _, _) = open_verified(&root);
        for rel_path in [
            "linked.txt",
            "linked_dir/inner.txt",
            "outside_link.txt",
            "outside_dir_link/secret.txt",
        ] {
            let error = resolve_regular_file(root_fd.as_fd(), rel_path)
                .err()
                .unwrap_or_else(|| panic!("{rel_path:?} must be rejected"));
            assert!(
                matches!(error, JailError::SymlinkRejected { .. }),
                "{rel_path:?} returned unexpected error: {error:?}"
            );
        }
    }

    #[test]
    fn rejects_directories_as_non_regular_files() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        write_file(&root, "sub/file.txt", "content");

        let (root_fd, _, _) = open_verified(&root);
        let error = resolve_regular_file(root_fd.as_fd(), "sub").expect_err("directory rejected");
        assert!(
            matches!(error, JailError::NotRegularFile { .. }),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn rejects_relative_and_traversal_root_paths() {
        for root_path in [Path::new("relative/repo"), Path::new("/tmp/../etc")] {
            let error = open_repo_root(root_path, None).expect_err("unsafe root path rejected");
            assert!(
                matches!(error, JailError::UnsafeRootPath { .. }),
                "{root_path:?} returned unexpected error: {error:?}"
            );
        }
    }

    #[test]
    fn rejects_unix_domain_sockets_without_hanging() {
        // macOS' canonical temporary directory is long; keep the socket path
        // below `SUN_LEN` by placing this fixture directly under `/tmp`.
        struct ShortTempDir {
            path: PathBuf,
        }

        impl ShortTempDir {
            fn new() -> Self {
                use std::sync::atomic::{AtomicU64, Ordering};
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let base = fs::canonicalize("/tmp").expect("canonicalize /tmp");
                let path = base.join(format!(
                    "rs-sock-{}-{}",
                    std::process::id(),
                    COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                make_dir(&path);
                Self { path }
            }
        }

        impl Drop for ShortTempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.path);
            }
        }

        let dir = ShortTempDir::new();
        let root = canonical(&dir.path);
        let socket_path = root.join("api.sock");
        let _listener =
            std::os::unix::net::UnixListener::bind(&socket_path).expect("bind unix socket");

        let (root_fd, _, _) = open_verified(&root);
        let start = Instant::now();
        let error = resolve_regular_file(root_fd.as_fd(), "api.sock")
            .expect_err("unix socket must be rejected");
        let elapsed = start.elapsed();

        assert!(
            matches!(
                error,
                JailError::NotRegularFile { .. } | JailError::Io { .. }
            ),
            "unexpected error: {error:?}"
        );
        assert!(
            elapsed < Duration::from_millis(50),
            "socket rejection took {elapsed:?}"
        );
    }

    #[test]
    fn rejects_fifo_without_blocking_or_reading() {
        let dir = TestDir::new();
        let root = canonical(dir.path());
        let fifo = root.join("pipe");
        let status = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("run mkfifo");
        assert!(status.success(), "mkfifo failed: {status}");

        let (root_fd, _, _) = open_verified(&root);
        let start = Instant::now();
        let error = resolve_regular_file(root_fd.as_fd(), "pipe").expect_err("FIFO rejected");
        let elapsed = start.elapsed();

        assert!(
            matches!(error, JailError::NotRegularFile { .. }),
            "unexpected error: {error:?}"
        );
        assert!(
            elapsed < Duration::from_millis(50),
            "FIFO rejection took {elapsed:?}"
        );
    }

    #[test]
    fn rejects_root_replaced_by_a_symlink() {
        let dir = TestDir::new();
        let base = canonical(dir.path());
        let root = base.join("repo");
        make_dir(&root);
        write_file(&root, "inside.txt", "inside");
        let outside = base.join("outside");
        make_dir(&outside);
        write_file(&outside, "inside.txt", "OUTSIDE SENTINEL");

        let (root_fd, dev, ino) = open_verified(&root);
        drop(root_fd);

        let parked = base.join("repo-parked");
        fs::rename(&root, &parked).expect("park original root");
        symlink(&outside, &root).expect("replace root with symlink");

        let error = open_repo_root(&root, Some((dev, ino))).expect_err("swapped root rejected");
        assert!(
            matches!(error, JailError::RootReplacedOrSymlink),
            "unexpected error: {error:?}"
        );

        // Even without a pinned identity, a root path that resolves through a
        // symlink is never followed during registration.
        let error = open_repo_root(&root, None).expect_err("symlink root rejected");
        assert!(
            matches!(error, JailError::RootReplacedOrSymlink),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn rejects_ancestor_replaced_by_a_symlink() {
        let dir = TestDir::new();
        let base = canonical(dir.path());
        let ancestor = base.join("ancestor");
        let root = ancestor.join("repo");
        make_dir(&root);
        write_file(&root, "inside.txt", "inside");

        let outside_ancestor = base.join("outside-ancestor");
        make_dir(&outside_ancestor.join("repo"));
        write_file(
            &outside_ancestor.join("repo"),
            "inside.txt",
            "OUTSIDE SENTINEL",
        );

        let (root_fd, dev, ino) = open_verified(&root);
        drop(root_fd);

        let parked = base.join("ancestor-parked");
        fs::rename(&ancestor, &parked).expect("park original ancestor");
        symlink(&outside_ancestor, &ancestor).expect("replace ancestor with symlink");

        let error = open_repo_root(&root, Some((dev, ino))).expect_err("swapped ancestor rejected");
        assert!(
            matches!(error, JailError::RootReplacedOrSymlink),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn rejects_root_replaced_by_a_different_real_directory() {
        let dir = TestDir::new();
        let base = canonical(dir.path());
        let root = base.join("repo");
        make_dir(&root);
        write_file(&root, "inside.txt", "original");

        let (root_fd, dev, ino) = open_verified(&root);
        drop(root_fd);

        let parked = base.join("repo-parked");
        fs::rename(&root, &parked).expect("park original root");
        make_dir(&root);
        write_file(&root, "inside.txt", "replacement");

        let error = open_repo_root(&root, Some((dev, ino))).expect_err("replacement rejected");
        assert!(
            matches!(error, JailError::RootReplacedOrSymlink),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn concurrent_root_swap_never_follows_symlinks_or_returns_outside_bytes() {
        use rustix::fs::{open, renameat_with, RenameFlags};

        let dir = TestDir::new();
        let base = canonical(dir.path());
        let live = base.join("live");
        make_dir(&live);
        write_file(&live, "inside.txt", "INSIDE");

        let outside = base.join("outside");
        make_dir(&outside);
        write_file(&outside, "inside.txt", "OUTSIDE SENTINEL");

        let decoy = base.join("decoy");
        symlink(&outside, &decoy).expect("create decoy symlink");

        let (root_fd, dev, ino) = open_verified(&live);
        drop(root_fd);

        let base_fd = open(
            &base,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .expect("open fixture base");

        let stop = AtomicBool::new(false);
        let swapping = AtomicBool::new(false);
        let iterations = 400usize;

        thread::scope(|scope| {
            let stop_ref = &stop;
            let swapping_ref = &swapping;
            let swapper = scope.spawn(move || {
                swapping_ref.store(true, Ordering::Release);
                while !stop_ref.load(Ordering::Acquire) {
                    renameat_with(&base_fd, "live", &base_fd, "decoy", RenameFlags::EXCHANGE)
                        .expect("atomically swap root and symlink");
                    thread::yield_now();
                }
            });

            while !swapping.load(Ordering::Acquire) {
                thread::yield_now();
            }

            let mut pinned = 0usize;
            let mut rejected = 0usize;
            for _ in 0..iterations {
                match open_repo_root(&live, Some((dev, ino))) {
                    Ok((opened, opened_dev, opened_ino)) => {
                        assert_eq!(
                            (opened_dev, opened_ino),
                            (dev, ino),
                            "a successful open must be pinned to the registered inode"
                        );
                        let (mut file, _) = resolve_regular_file(opened.as_fd(), "inside.txt")
                            .expect("resolve inside.txt from pinned root");
                        let mut contents = String::new();
                        file.read_to_string(&mut contents).expect("read inside.txt");
                        assert_eq!(contents, "INSIDE", "outside bytes were returned");
                        pinned += 1;
                    }
                    Err(JailError::RootReplacedOrSymlink) => rejected += 1,
                    Err(other) => panic!("unexpected jail error during swap race: {other:?}"),
                }
                thread::yield_now();
            }

            stop.store(true, Ordering::Release);
            swapper.join().expect("join swapper thread");
            assert_eq!(pinned + rejected, iterations);
            assert!(pinned > 0, "race never observed a pinned successful open");
            assert!(rejected > 0, "race never observed the symlink replacement");
        });
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn concurrent_intermediate_swap_never_follows_symlinks() {
        use rustix::fs::{open, renameat_with, RenameFlags};

        let dir = TestDir::new();
        let base = canonical(dir.path());
        let root = base.join("repo");
        make_dir(&root.join("sub"));
        write_file(&root, "sub/inside.txt", "INSIDE");

        let outside = base.join("outside");
        make_dir(&outside);
        write_file(&outside, "inside.txt", "OUTSIDE SENTINEL");

        let decoy = root.join("decoy");
        symlink(&outside, &decoy).expect("create decoy symlink");

        let (root_fd, _, _) = open_verified(&root);
        let root_dir = open(
            &root,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .expect("open repo root");

        let stop = AtomicBool::new(false);
        let swapping = AtomicBool::new(false);
        let iterations = 400usize;

        thread::scope(|scope| {
            let stop_ref = &stop;
            let swapping_ref = &swapping;
            let swapper = scope.spawn(move || {
                swapping_ref.store(true, Ordering::Release);
                while !stop_ref.load(Ordering::Acquire) {
                    renameat_with(&root_dir, "sub", &root_dir, "decoy", RenameFlags::EXCHANGE)
                        .expect("atomically swap subdirectory and symlink");
                    thread::yield_now();
                }
            });

            while !swapping.load(Ordering::Acquire) {
                thread::yield_now();
            }

            let mut resolved = 0usize;
            let mut rejected = 0usize;
            for _ in 0..iterations {
                match resolve_regular_file(root_fd.as_fd(), "sub/inside.txt") {
                    Ok((mut file, _)) => {
                        let mut contents = String::new();
                        file.read_to_string(&mut contents).expect("read inside.txt");
                        assert_eq!(contents, "INSIDE", "outside bytes were returned");
                        resolved += 1;
                    }
                    Err(JailError::SymlinkRejected { .. }) => rejected += 1,
                    Err(other) => panic!("unexpected jail error during swap race: {other:?}"),
                }
                thread::yield_now();
            }

            stop.store(true, Ordering::Release);
            swapper.join().expect("join swapper thread");
            assert_eq!(resolved + rejected, iterations);
            assert!(resolved > 0, "race never observed a successful resolve");
            assert!(rejected > 0, "race never observed the symlink replacement");
        });
    }
}
