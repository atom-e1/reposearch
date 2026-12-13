#![forbid(unsafe_code)]

//! Cross-process writer serialization (D-17).
//!
//! Every write command — `init`, `add`, `remove`, `index`, and `watch` — must
//! acquire exactly one [`WriterLock`] at startup and keep it alive for the
//! process lifetime. `watch` in particular must not release/reacquire between
//! debounce bursts. Readers (`search`/`mcp`) never take this lock and rely on
//! SQLite WAL snapshot isolation instead.

use std::{
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
};

use fd_lock::RwLock;
use rustix::fs::{flock, FlockOperation};
use thiserror::Error;

/// Name of the advisory lock file inside the data directory.
pub const LOCK_FILE_NAME: &str = "index.lock";

/// Path of the writer lock for `data_dir`.
pub fn lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join(LOCK_FILE_NAME)
}

/// Failure modes for acquiring the writer lock.
#[derive(Debug, Error)]
pub enum LockError {
    #[error("could not create data directory {path}: {source}")]
    CreateDataDir {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("could not open writer lock file {path}: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("could not clone writer lock handle {path}: {source}")]
    CloneHandle {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error(
        "another reposearch write is in progress (lock file {path}); wait for it to finish and retry"
    )]
    Contended { path: PathBuf },

    #[error("could not acquire writer lock {path}: {source}")]
    Acquire {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// An exclusive advisory lock held for as long as this value is alive.
///
/// The lock is an OS `flock` on `<data_dir>/index.lock`. The `fd_lock` guard is
/// deliberately forgotten: forgetting it skips the guard's own unlock, while
/// the open file description owned by `_lock` keeps the advisory lock held.
/// Dropping this value explicitly unlocks that description and then closes both
/// descriptors; `SIGKILL` releases the lock via normal process teardown (D-17).
///
/// The explicit [`flock`] unlock avoids a subtle pathological case: if the
/// process forks (or spawns a child that has not yet exec'd) while the lock is
/// held, the child transiently owns a duplicate of the same open file
/// description, and `close` alone would not release the lock until that
/// duplicate is gone. Explicitly unlocking the shared description makes
/// release immediate, which is what "held for the lifetime of any writer"
/// means in practice.
#[derive(Debug)]
pub struct WriterLock {
    _lock: RwLock<File>,
    unlock_handle: File,
    path: PathBuf,
}

impl Drop for WriterLock {
    fn drop(&mut self) {
        let _ = flock(&self.unlock_handle, FlockOperation::Unlock);
    }
}

impl WriterLock {
    /// Acquire the writer lock without blocking.
    ///
    /// Returns [`LockError::Contended`] immediately when another process (or
    /// another lock handle in this process) already holds it.
    pub fn acquire(data_dir: &Path) -> Result<Self, LockError> {
        std::fs::create_dir_all(data_dir).map_err(|source| LockError::CreateDataDir {
            path: data_dir.to_path_buf(),
            source,
        })?;

        let path = lock_path(data_dir);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|source| LockError::Open {
                path: path.clone(),
                source,
            })?;
        let unlock_handle = file.try_clone().map_err(|source| LockError::CloneHandle {
            path: path.clone(),
            source,
        })?;
        let mut lock = RwLock::new(file);

        loop {
            match lock.try_write() {
                Ok(guard) => {
                    // Keep the open file description (and therefore the flock)
                    // alive until WriterLock is dropped. See the type docs.
                    std::mem::forget(guard);
                    break;
                }
                Err(source) if source.kind() == io::ErrorKind::Interrupted => continue,
                Err(source) if is_contention(&source) => {
                    return Err(LockError::Contended { path });
                }
                Err(source) => return Err(LockError::Acquire { path, source }),
            }
        }

        Ok(Self {
            _lock: lock,
            unlock_handle,
            path,
        })
    }

    /// Explicit non-blocking alias for [`WriterLock::acquire`] (D-03.4).
    ///
    /// Returns [`LockError::Contended`] immediately when another writer holds
    /// the lock; it never blocks or retries on the calling thread.
    pub fn try_acquire(data_dir: &Path) -> Result<Self, LockError> {
        Self::acquire(data_dir)
    }

    /// Path of the advisory lock file backing this guard.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn is_contention(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::AlreadyExists
    )
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::time::{Duration, Instant};

    use super::*;
    use crate::db::test_support::TestDir;

    /// Kills and reaps the spawned helper even if an assertion panics.
    struct ChildGuard(std::process::Child);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn lock_path_lives_in_data_dir() {
        let data_dir = Path::new("/tmp/reposearch-lock-path");
        assert_eq!(
            lock_path(data_dir),
            data_dir.join(LOCK_FILE_NAME),
            "lock file must be index.lock inside the data dir"
        );
    }

    #[test]
    fn acquire_creates_data_dir_and_lock_file() {
        let dir = TestDir::new();
        let data_dir = dir.path().join("nested/data");
        let lock = WriterLock::acquire(&data_dir).expect("acquire writer lock");
        assert_eq!(lock.path(), data_dir.join(LOCK_FILE_NAME));
        assert!(lock.path().is_file());
    }

    #[test]
    fn try_acquire_returns_immediately_on_contention() {
        let dir = TestDir::new();
        let first = WriterLock::try_acquire(dir.path()).expect("first try_acquire");

        let started = Instant::now();
        let error = WriterLock::try_acquire(dir.path()).expect_err("second try_acquire contended");
        let elapsed = started.elapsed();
        assert!(matches!(error, LockError::Contended { .. }));
        assert!(
            elapsed < Duration::from_millis(100),
            "try_acquire must not block on contention; took {elapsed:?}"
        );

        drop(first);
        let _second = WriterLock::try_acquire(dir.path()).expect("reacquire after drop");
    }

    #[test]
    fn lock_is_released_when_guard_is_dropped() {
        let dir = TestDir::new();
        {
            let _first = WriterLock::acquire(dir.path()).expect("first writer lock");
        }
        let _second = WriterLock::acquire(dir.path()).expect("reacquire after drop");
    }

    #[test]
    fn cross_process_contention_and_sigkill_release() {
        let dir = TestDir::new();
        let ready = dir.path().join("holder-ready");
        let mut child = ChildGuard(
            std::process::Command::new(
                std::env::current_exe().expect("path of the current test binary"),
            )
            .args([
                "db::lock::tests::hold_lock_until_killed",
                "--exact",
                "--ignored",
            ])
            .env("REPOSEARCH_TEST_LOCK_DIR", dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn lock holder process"),
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "lock holder did not become ready in time"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let error = WriterLock::acquire(dir.path()).expect_err("child must hold the lock");
        assert!(matches!(error, LockError::Contended { .. }));

        child.0.kill().expect("SIGKILL the lock holder");
        child.0.wait().expect("reap the lock holder");

        let _lock = WriterLock::acquire(dir.path()).expect("OS must release flock on SIGKILL");
    }

    /// Child-process helper for [`cross_process_contention_and_sigkill_release`].
    /// Ignored during normal test runs and launched with `--ignored --exact`.
    #[test]
    #[ignore = "spawned by the cross-process lock release test"]
    fn hold_lock_until_killed() {
        let data_dir = std::env::var_os("REPOSEARCH_TEST_LOCK_DIR")
            .map(PathBuf::from)
            .expect("REPOSEARCH_TEST_LOCK_DIR is set by the parent test");
        let _lock = WriterLock::acquire(&data_dir).expect("child acquires writer lock");
        std::fs::write(data_dir.join("holder-ready"), b"ready").expect("write ready marker");
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}
