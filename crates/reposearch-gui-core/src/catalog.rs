//! Deterministic, memory-bounded workspace catalog snapshot (SPEC S-03).
//!
//! [`CatalogSnapshot`] is the GUI core's immutable view of one
//! `reposearch::db::WorkspaceCatalog`. It owns:
//!
//! - one contiguous [`String`] path arena holding every repository-relative
//!   file path exactly once,
//! - a flat, compact [`FileMeta`] table sorted by `(repo_idx, rel_path)` so a
//!   hit can be resolved with a binary search,
//! - one [`DirNode`] per repository directory, including a root node for every
//!   repository (even an empty one), and
//! - precomputed single-child-chain compression markers on each [`DirNode`].
//!
//! Layout is intentionally not performed here; S-10 consumes the trie and the
//! compression markers to build the branching-tree geometry.
//!
//! # Determinism
//!
//! Repositories are ordered by `repos.id`, then files by
//! `(repo_idx, rel_path)`. Directory nodes are created in that same traversal
//! order, so two builds from an equal workspace catalog produce equal
//! snapshots. Directory child links are catalog-path ordered (deterministic);
//! consumers that need name ordering can sort the links they iterate.
//!
//! # Memory
//!
//! File records store arena offsets rather than owned paths. [`FileMeta`] and
//! [`DirNode`] therefore stay small, and [`CatalogSnapshot::estimated_heap_bytes`]
//! can be checked against the S-03 W1/W3-CATALOG budgets (2 MiB / 16 MiB).

use std::{collections::HashMap, mem::size_of};

use reposearch::db::{FileMeta as DbFileMeta, WorkspaceCatalog};
use reposearch::repo::RepoRecord;

/// Sentinel-free compact range into an owned string arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StringRange {
    start: u32,
    len: u32,
}

impl StringRange {
    fn as_str<'a>(&self, arena: &'a str) -> &'a str {
        let start = self.start as usize;
        let end = start + self.len as usize;
        &arena[start..end]
    }
}

/// One repository entry in a [`CatalogSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoEntry {
    /// `repos.id`.
    pub repo_id: i64,
    /// Repository display name.
    pub name: String,
    /// Repository root path as indexed.
    pub root_path: String,
    /// Root directory device identity captured at index time.
    pub root_dev: i64,
    /// Root directory inode identity captured at index time.
    pub root_ino: i64,
    /// Index into [`CatalogSnapshot::dirs`] for this repository's root.
    pub root_dir: u32,
}

impl RepoEntry {
    /// Returns the repository's root [`DirNode`] index.
    pub fn root_dir(&self) -> u32 {
        self.root_dir
    }
}

/// One flat catalog file record.
///
/// The record is deliberately compact: the path lives in
/// [`CatalogSnapshot::path_arena`], addressed by [`FileMeta::path_start`] and
/// [`FileMeta::path_len`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileMeta {
    /// `files.id`.
    pub file_id: i64,
    /// Index into [`CatalogSnapshot::repos`].
    pub repo_idx: u32,
    /// Index into [`CatalogSnapshot::dirs`] for the containing directory.
    pub dir_idx: u32,
    /// Byte offset of the relative path inside `path_arena`.
    pub path_start: u32,
    /// Byte length of the relative path inside `path_arena`.
    pub path_len: u32,
    /// Index into the catalog's extension pool.
    pub ext_id: u32,
    /// Indexed file size in bytes.
    pub size_bytes: u64,
    /// Indexed modification time in nanoseconds.
    pub mtime_ns: i64,
}

impl FileMeta {
    /// Returns this file's relative path from `snapshot`.
    pub fn rel_path<'a>(&self, snapshot: &'a CatalogSnapshot) -> &'a str {
        snapshot.file_path(self)
    }
}

/// Alias emphasizing that this is a catalog record, not a database row.
pub type CatalogFile = FileMeta;

/// One directory in the catalog trie.
///
/// Repository roots have `parent == None`, `depth == 0`, and an empty name.
/// Children are linked through [`DirNode::first_child`] /
/// [`DirNode::next_sibling`]; use [`CatalogSnapshot::dir_children`] for a
/// convenient iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirNode {
    /// Index into [`CatalogSnapshot::repos`] for the owning repository.
    pub repo_idx: u32,
    /// Parent directory, or `None` for a repository root.
    pub parent: Option<u32>,
    /// First child directory, if any.
    pub first_child: Option<u32>,
    /// Next sibling directory under the same parent, if any.
    pub next_sibling: Option<u32>,
    /// Number of path components below the repository root (root is `0`).
    pub depth: u32,
    /// Number of files whose immediate parent is this directory.
    pub direct_file_count: u32,
    /// Number of files in this directory and all descendant directories.
    pub subtree_file_count: u32,
    /// Number of immediate child directories.
    pub child_count: u32,
    /// Number of directory nodes that can be collapsed into this node.
    ///
    /// The value includes this node. It is `1` when this node cannot start a
    /// compression chain. A value `n > 1` means this node plus the next
    /// `n - 1` single-child, file-free directories can be rendered as one
    /// compound branch. Single-child chains stop at a directory that has more
    /// than one child or that directly contains files.
    pub chain_len: u32,
    /// Byte offset of the directory name inside the catalog name arena.
    pub name_start: u32,
    /// Byte length of the directory name inside the catalog name arena.
    pub name_len: u32,
}

impl DirNode {
    /// True when this node starts a compressible single-child chain.
    pub fn is_compressible(&self) -> bool {
        self.chain_len > 1
    }

    /// True when this node is a repository root directory.
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }
}

/// Immutable catalog snapshot built from one `WorkspaceCatalog`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CatalogSnapshot {
    /// Contiguous arena of repository-relative file paths, in `files` order.
    pub path_arena: String,
    /// Flat file records sorted by `(repo_idx, rel_path)`.
    pub files: Vec<FileMeta>,
    /// Directory trie nodes. Repository roots are stored first, in repo order.
    pub dirs: Vec<DirNode>,
    /// Repositories sorted by `repos.id`.
    pub repos: Vec<RepoEntry>,
    /// `PRAGMA data_version` observed with the source workspace catalog.
    pub data_version: i64,
    /// Contiguous arena of directory names (empty for root nodes).
    name_arena: String,
    /// Contiguous arena of file extensions.
    ext_arena: String,
    /// Ranges into `ext_arena`, indexed by [`FileMeta::ext_id`].
    exts: Vec<StringRange>,
}

impl CatalogSnapshot {
    /// Creates an empty snapshot.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a snapshot from a database workspace catalog.
    pub fn build(catalog: &WorkspaceCatalog) -> Self {
        Self::from_workspace_catalog(catalog)
    }

    /// Builds a snapshot from a database workspace catalog.
    pub fn from_workspace_catalog(catalog: &WorkspaceCatalog) -> Self {
        let mut repo_records: Vec<&RepoRecord> = catalog.repos.iter().collect();
        repo_records.sort_by_key(|repo| repo.id);

        let mut repos = Vec::with_capacity(repo_records.len());
        let mut dirs: Vec<DirNode> = Vec::with_capacity(repo_records.len());
        let mut repo_index_by_id = HashMap::with_capacity(repo_records.len());

        for (index, record) in repo_records.iter().enumerate() {
            let repo_idx = usize_to_u32(index, "repository count");
            let root_dir = usize_to_u32(dirs.len(), "directory count");
            dirs.push(DirNode {
                repo_idx,
                parent: None,
                first_child: None,
                next_sibling: None,
                depth: 0,
                direct_file_count: 0,
                subtree_file_count: 0,
                child_count: 0,
                chain_len: 1,
                name_start: 0,
                name_len: 0,
            });
            repos.push(RepoEntry {
                repo_id: record.id,
                name: record.name.clone(),
                root_path: record.root_path.to_string_lossy().into_owned(),
                root_dev: record.root_dev,
                root_ino: record.root_ino,
                root_dir,
            });
            repo_index_by_id.insert(record.id, repo_idx);
        }

        struct PendingFile<'a> {
            repo_idx: u32,
            meta: &'a DbFileMeta,
        }

        let mut pending = Vec::new();
        for (repo_id, files) in &catalog.files_by_repo {
            let Some(&repo_idx) = repo_index_by_id.get(repo_id) else {
                // Orphan rows cannot be placed in a repository-owned trie.
                continue;
            };
            for meta in files {
                pending.push(PendingFile { repo_idx, meta });
            }
        }
        pending.sort_by(|left, right| {
            left.repo_idx
                .cmp(&right.repo_idx)
                .then_with(|| left.meta.rel_path.cmp(&right.meta.rel_path))
        });

        let path_capacity: usize = pending.iter().map(|file| file.meta.rel_path.len()).sum();
        let mut path_arena = String::with_capacity(path_capacity);
        let mut name_arena = String::new();
        let mut ext_arena = String::new();
        let mut exts: Vec<StringRange> = Vec::new();
        let mut files = Vec::with_capacity(pending.len());
        let mut last_child: Vec<Option<u32>> = vec![None; dirs.len()];
        // `stack[0]` is the active repository root; deeper entries are the
        // current directory path. The stack is reused across sorted files.
        let mut stack: Vec<u32> = Vec::new();
        let mut active_repo: Option<u32> = None;

        for pending_file in &pending {
            let repo_idx = pending_file.repo_idx;
            if active_repo != Some(repo_idx) {
                let root_dir = repos[repo_idx as usize].root_dir;
                stack.clear();
                stack.push(root_dir);
                active_repo = Some(repo_idx);
            }

            let rel_path = pending_file.meta.rel_path.as_str();
            let parent_path = match rel_path.rsplit_once('/') {
                Some((parent, _)) => parent,
                None => "",
            };

            let mut matched_components = 0usize;
            for component in parent_path.split('/').filter(|part| !part.is_empty()) {
                let child_slot = matched_components + 1;
                if stack.len() > child_slot {
                    let candidate = stack[child_slot];
                    let node = &dirs[candidate as usize];
                    if node.name_len as usize == component.len()
                        && node.name_start as usize + node.name_len as usize <= name_arena.len()
                        && &name_arena[node.name_start as usize..][..node.name_len as usize]
                            == component
                    {
                        matched_components += 1;
                        continue;
                    }
                }

                stack.truncate(matched_components + 1);
                let parent_dir = *stack.last().expect("root directory on stack");
                let new_dir = usize_to_u32(dirs.len(), "directory count");
                let name = push_range(&mut name_arena, component);
                dirs.push(DirNode {
                    repo_idx,
                    parent: Some(parent_dir),
                    first_child: None,
                    next_sibling: None,
                    depth: (matched_components + 1) as u32,
                    direct_file_count: 0,
                    subtree_file_count: 0,
                    child_count: 0,
                    chain_len: 1,
                    name_start: name.start,
                    name_len: name.len,
                });
                last_child.push(None);

                match last_child[parent_dir as usize] {
                    Some(previous) => {
                        dirs[previous as usize].next_sibling = Some(new_dir);
                    }
                    None => {
                        dirs[parent_dir as usize].first_child = Some(new_dir);
                    }
                }
                last_child[parent_dir as usize] = Some(new_dir);
                dirs[parent_dir as usize].child_count += 1;

                stack.push(new_dir);
                matched_components += 1;
            }
            stack.truncate(matched_components + 1);
            let dir_idx = *stack.last().expect("containing directory on stack");

            let path_start = push_range(&mut path_arena, rel_path).start;
            let ext = if pending_file.meta.ext.is_empty() {
                rel_path
                    .rsplit_once('.')
                    .map(|(_, extension)| extension)
                    .unwrap_or("")
            } else {
                pending_file.meta.ext.as_str()
            };
            let ext_id = intern_ext(&mut ext_arena, &mut exts, ext);
            files.push(FileMeta {
                file_id: pending_file.meta.file_id,
                repo_idx,
                dir_idx,
                path_start,
                path_len: usize_to_u32(rel_path.len(), "file path length"),
                ext_id,
                size_bytes: pending_file.meta.size_bytes,
                mtime_ns: pending_file.meta.mtime_ns,
            });
            dirs[dir_idx as usize].direct_file_count += 1;
        }

        // Children were created after their parents, so reverse order is a
        // valid bottom-up pass for subtree counts and chain markers.
        for index in (0..dirs.len()).rev() {
            let mut subtree_files = dirs[index].direct_file_count;
            let mut child = dirs[index].first_child;
            while let Some(child_idx) = child {
                subtree_files =
                    subtree_files.saturating_add(dirs[child_idx as usize].subtree_file_count);
                child = dirs[child_idx as usize].next_sibling;
            }
            dirs[index].subtree_file_count = subtree_files;

            dirs[index].chain_len = match (dirs[index].child_count, dirs[index].direct_file_count) {
                (1, 0) => {
                    let only_child = dirs[index]
                        .first_child
                        .expect("one child implies a first-child link");
                    1u32.saturating_add(dirs[only_child as usize].chain_len)
                }
                _ => 1,
            };
        }

        path_arena.shrink_to_fit();
        name_arena.shrink_to_fit();
        ext_arena.shrink_to_fit();
        exts.shrink_to_fit();
        files.shrink_to_fit();
        dirs.shrink_to_fit();
        repos.shrink_to_fit();

        Self {
            path_arena,
            files,
            dirs,
            repos,
            data_version: catalog.data_version,
            name_arena,
            ext_arena,
            exts,
        }
    }

    /// Number of indexed files in the snapshot.
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Number of directory nodes, including one root per repository.
    pub fn dir_count(&self) -> usize {
        self.dirs.len()
    }

    /// Number of repositories in the snapshot.
    pub fn repo_count(&self) -> usize {
        self.repos.len()
    }

    /// Returns a repository entry by repository index.
    pub fn repo(&self, repo_idx: u32) -> &RepoEntry {
        &self.repos[repo_idx as usize]
    }

    /// Returns a file record by file index.
    pub fn file(&self, file_idx: u32) -> &FileMeta {
        &self.files[file_idx as usize]
    }

    /// Returns a directory node by directory index.
    pub fn dir(&self, dir_idx: u32) -> &DirNode {
        &self.dirs[dir_idx as usize]
    }

    /// Returns the repository root directory index for `repo_idx`.
    pub fn repo_root_dir(&self, repo_idx: u32) -> Option<u32> {
        self.repos.get(repo_idx as usize).map(|repo| repo.root_dir)
    }

    /// Resolves a repository id to its snapshot index.
    pub fn repo_idx_by_id(&self, repo_id: i64) -> Option<u32> {
        self.repos
            .binary_search_by_key(&repo_id, |repo| repo.repo_id)
            .ok()
            .map(|index| index as u32)
    }

    /// Resolves `(repo_idx, rel_path)` to its flat file index.
    ///
    /// Uses a binary search over the snapshot's `(repo_idx, rel_path)` order;
    /// no allocation or linear scan is performed.
    pub fn file_idx_by_key(&self, repo_idx: u32, rel_path: &str) -> Option<usize> {
        self.files
            .binary_search_by(|file| {
                file.repo_idx
                    .cmp(&repo_idx)
                    .then_with(|| self.file_path(file).cmp(rel_path))
            })
            .ok()
    }

    /// Returns a file's relative path from the contiguous path arena.
    pub fn file_path(&self, file: &FileMeta) -> &str {
        let start = file.path_start as usize;
        let end = start + file.path_len as usize;
        &self.path_arena[start..end]
    }

    /// Returns a file's relative path by file index.
    pub fn file_path_at(&self, file_idx: u32) -> &str {
        self.file_path(&self.files[file_idx as usize])
    }

    /// Returns a file's indexed lowercase extension.
    pub fn file_ext(&self, file: &FileMeta) -> &str {
        self.exts[file.ext_id as usize].as_str(&self.ext_arena)
    }

    /// Returns a file's indexed lowercase extension by file index.
    pub fn file_ext_at(&self, file_idx: u32) -> &str {
        self.file_ext(&self.files[file_idx as usize])
    }

    /// Returns a directory node's name (empty for repository roots).
    pub fn dir_name(&self, dir: &DirNode) -> &str {
        let start = dir.name_start as usize;
        let end = start + dir.name_len as usize;
        &self.name_arena[start..end]
    }

    /// Returns a directory name by directory index.
    pub fn dir_name_at(&self, dir_idx: u32) -> &str {
        self.dir_name(&self.dirs[dir_idx as usize])
    }

    /// Iterates the immediate child directories of `dir_idx`.
    pub fn dir_children(&self, dir_idx: u32) -> DirChildren<'_> {
        DirChildren {
            snapshot: self,
            next: self.dirs[dir_idx as usize].first_child,
        }
    }

    /// Estimated bytes of heap owned by this snapshot.
    ///
    /// The stack-resident `CatalogSnapshot` struct itself is excluded. Vector
    /// capacities and string capacities are included so the measurement is a
    /// conservative upper bound rather than a sum of logical lengths.
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.path_arena.capacity()
            + self.name_arena.capacity()
            + self.ext_arena.capacity()
            + self.files.capacity() * size_of::<FileMeta>()
            + self.dirs.capacity() * size_of::<DirNode>()
            + self.repos.capacity() * size_of::<RepoEntry>()
            + self.exts.capacity() * size_of::<StringRange>();
        for repo in &self.repos {
            total += repo.name.capacity();
            total += repo.root_path.capacity();
        }
        total
    }

    /// Alias for [`CatalogSnapshot::estimated_heap_bytes`].
    pub fn heap_size_bytes(&self) -> usize {
        self.estimated_heap_bytes()
    }
}

/// Iterator over a directory's immediate children.
pub struct DirChildren<'a> {
    snapshot: &'a CatalogSnapshot,
    next: Option<u32>,
}

impl Iterator for DirChildren<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.next?;
        self.next = self.snapshot.dirs[current as usize].next_sibling;
        Some(current)
    }
}

fn push_range(arena: &mut String, value: &str) -> StringRange {
    let start = usize_to_u32(arena.len(), "string arena offset");
    arena.push_str(value);
    StringRange {
        start,
        len: usize_to_u32(value.len(), "string arena value length"),
    }
}

fn intern_ext(arena: &mut String, ranges: &mut Vec<StringRange>, ext: &str) -> u32 {
    for (index, range) in ranges.iter().enumerate() {
        if range.as_str(arena) == ext {
            return index as u32;
        }
    }
    let range = push_range(arena, ext);
    ranges.push(range);
    usize_to_u32(ranges.len() - 1, "extension count")
}

fn usize_to_u32(value: usize, what: &str) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| panic!("catalog {what} exceeds u32::MAX (got {value})"))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use super::*;

    fn repo_record(id: i64, name: &str) -> RepoRecord {
        RepoRecord {
            id,
            name: name.to_owned(),
            root_path: PathBuf::from(format!("/repos/{name}")),
            root_dev: 100 + id,
            root_ino: 200 + id,
            created_at: 1,
            last_indexed_at: Some(2),
            last_index_status: "ok".to_owned(),
            file_count: 0,
            chunk_count: 0,
        }
    }

    fn db_file(id: i64, rel_path: &str, ext: &str) -> DbFileMeta {
        DbFileMeta {
            file_id: id,
            rel_path: rel_path.to_owned(),
            ext: ext.to_owned(),
            size_bytes: id as u64 * 10,
            mtime_ns: id * 100,
        }
    }

    fn workspace(repos: Vec<(RepoRecord, Vec<DbFileMeta>)>, data_version: i64) -> WorkspaceCatalog {
        let mut files_by_repo = HashMap::new();
        let mut records = Vec::new();
        for (repo, files) in repos {
            records.push(repo.clone());
            files_by_repo.insert(repo.id, files);
        }
        WorkspaceCatalog {
            repos: records,
            files_by_repo,
            data_version,
        }
    }

    fn find_dir(snapshot: &CatalogSnapshot, repo_idx: u32, rel_path: &str) -> u32 {
        let mut current = snapshot.repo_root_dir(repo_idx).expect("repo root");
        for component in rel_path.split('/').filter(|part| !part.is_empty()) {
            let mut child = snapshot.dirs[current as usize].first_child;
            let mut found = None;
            while let Some(child_idx) = child {
                if snapshot.dir_name_at(child_idx) == component {
                    found = Some(child_idx);
                    break;
                }
                child = snapshot.dirs[child_idx as usize].next_sibling;
            }
            current = found.unwrap_or_else(|| panic!("missing directory component {component:?}"));
        }
        current
    }

    fn child_indices(snapshot: &CatalogSnapshot, dir_idx: u32) -> Vec<u32> {
        snapshot.dir_children(dir_idx).collect()
    }

    fn synthetic_workspace(repo_count: usize, file_count: usize) -> WorkspaceCatalog {
        let mut repos = Vec::with_capacity(repo_count);
        let mut next_file_id = 1i64;
        for repo_index in 0..repo_count {
            let id = repo_index as i64 + 1;
            let repo = repo_record(id, &format!("repo{repo_index}"));
            let files_in_repo = if repo_index + 1 == repo_count {
                file_count - (file_count / repo_count) * (repo_count - 1)
            } else {
                file_count / repo_count
            };
            let mut files = Vec::with_capacity(files_in_repo);
            for file_index in 0..files_in_repo {
                let dir = file_index % 100;
                let rel_path = format!("src/module{dir:03}/file{file_index:05}.rs");
                files.push(db_file(next_file_id, &rel_path, "rs"));
                next_file_id += 1;
            }
            repos.push((repo, files));
        }
        workspace(repos, 7)
    }

    #[test]
    fn build_sorts_files_and_keeps_path_arena_contiguous() {
        let catalog = workspace(
            vec![
                (
                    repo_record(9, "beta"),
                    vec![db_file(5, "z/last.rs", "rs"), db_file(4, "a.rs", "rs")],
                ),
                (
                    repo_record(2, "alpha"),
                    vec![db_file(2, "b.rs", "rs"), db_file(1, "a.rs", "rs")],
                ),
            ],
            42,
        );

        let snapshot = CatalogSnapshot::build(&catalog);
        assert_eq!(snapshot.data_version, 42);
        assert_eq!(snapshot.repo_count(), 2);
        assert_eq!(snapshot.repos[0].name, "alpha");
        assert_eq!(snapshot.repos[1].name, "beta");

        let keys: Vec<(u32, &str)> = snapshot
            .files
            .iter()
            .map(|file| (file.repo_idx, snapshot.file_path(file)))
            .collect();
        assert_eq!(
            keys,
            vec![(0, "a.rs"), (0, "b.rs"), (1, "a.rs"), (1, "z/last.rs")]
        );

        let mut rebuilt_arena = String::new();
        for file in &snapshot.files {
            rebuilt_arena.push_str(snapshot.file_path(file));
        }
        assert_eq!(snapshot.path_arena, rebuilt_arena);
        assert_eq!(snapshot.file_ext_at(0), "rs");
    }

    #[test]
    fn build_is_deterministic_for_equal_inputs() {
        let catalog = synthetic_workspace(8, 10_000);
        let first = CatalogSnapshot::build(&catalog);
        let second = CatalogSnapshot::build(&catalog);
        assert_eq!(first, second);
    }

    #[test]
    fn build_is_independent_of_repo_and_file_insertion_order() {
        let first = workspace(
            vec![
                (
                    repo_record(2, "beta"),
                    vec![db_file(4, "z/last.rs", "rs"), db_file(3, "a.rs", "rs")],
                ),
                (
                    repo_record(1, "alpha"),
                    vec![db_file(2, "b.rs", "rs"), db_file(1, "a.rs", "rs")],
                ),
            ],
            9,
        );
        let second = workspace(
            vec![
                (
                    repo_record(1, "alpha"),
                    vec![db_file(1, "a.rs", "rs"), db_file(2, "b.rs", "rs")],
                ),
                (
                    repo_record(2, "beta"),
                    vec![db_file(4, "z/last.rs", "rs"), db_file(3, "a.rs", "rs")],
                ),
            ],
            9,
        );

        assert_eq!(
            CatalogSnapshot::build(&first),
            CatalogSnapshot::build(&second)
        );
    }

    #[test]
    fn repo_and_file_lookups_use_binary_search_keys() {
        let catalog = workspace(
            vec![(
                repo_record(7, "repo"),
                vec![
                    db_file(10, "a/one.rs", "rs"),
                    db_file(11, "a/two.ts", "ts"),
                    db_file(12, "b/three.rs", "rs"),
                ],
            )],
            3,
        );
        let snapshot = CatalogSnapshot::build(&catalog);

        assert_eq!(snapshot.repo_idx_by_id(7), Some(0));
        assert_eq!(snapshot.repo_idx_by_id(5), None);
        assert_eq!(snapshot.file_idx_by_key(0, "a/one.rs"), Some(0));
        assert_eq!(snapshot.file_idx_by_key(0, "b/three.rs"), Some(2));
        assert_eq!(snapshot.file_idx_by_key(0, "missing.rs"), None);
        assert_eq!(snapshot.file_idx_by_key(1, "a/one.rs"), None);
        assert_eq!(snapshot.file_ext_at(1), "ts");
        assert_eq!(snapshot.files[0].file_id, 10);
        assert_eq!(snapshot.files[0].size_bytes, 100);
        assert_eq!(snapshot.files[0].mtime_ns, 1_000);
    }

    #[test]
    fn directory_trie_tracks_direct_and_subtree_counts() {
        let catalog = workspace(
            vec![(
                repo_record(1, "repo"),
                vec![
                    db_file(1, "README.md", "md"),
                    db_file(2, "src/lib.rs", "rs"),
                    db_file(3, "src/a/mod.rs", "rs"),
                    db_file(4, "src/b.rs", "rs"),
                ],
            )],
            0,
        );
        let snapshot = CatalogSnapshot::build(&catalog);
        let root = snapshot.repo_root_dir(0).expect("root");
        let src = find_dir(&snapshot, 0, "src");
        let src_a = find_dir(&snapshot, 0, "src/a");

        assert!(snapshot.dirs[root as usize].is_root());
        assert_eq!(snapshot.dirs[root as usize].direct_file_count, 1);
        assert_eq!(snapshot.dirs[root as usize].subtree_file_count, 4);
        assert_eq!(snapshot.dirs[src as usize].direct_file_count, 2);
        assert_eq!(snapshot.dirs[src as usize].subtree_file_count, 3);
        assert_eq!(snapshot.dirs[src_a as usize].direct_file_count, 1);
        assert_eq!(snapshot.dirs[src_a as usize].subtree_file_count, 1);
        assert_eq!(snapshot.dirs[src_a as usize].depth, 2);
        assert_eq!(snapshot.dir_name_at(src), "src");
        assert_eq!(snapshot.dir_name_at(src_a), "a");

        let root_children = child_indices(&snapshot, root);
        assert_eq!(root_children.len(), 1);
        assert_eq!(snapshot.dir_name_at(root_children[0]), "src");
        let src_children = child_indices(&snapshot, src);
        assert_eq!(src_children.len(), 1);
        assert_eq!(snapshot.dir_name_at(src_children[0]), "a");
        assert_eq!(
            snapshot.dirs[src as usize].child_count as usize,
            src_children.len()
        );
    }

    #[test]
    fn single_child_chain_markers_stop_at_files_and_branches() {
        let catalog = workspace(
            vec![(
                repo_record(1, "repo"),
                vec![db_file(1, "a/b/c/deep.rs", "rs")],
            )],
            0,
        );
        let snapshot = CatalogSnapshot::build(&catalog);
        let root = snapshot.repo_root_dir(0).expect("root");
        let a = find_dir(&snapshot, 0, "a");
        let b = find_dir(&snapshot, 0, "a/b");
        let c = find_dir(&snapshot, 0, "a/b/c");

        assert_eq!(snapshot.dirs[root as usize].chain_len, 4);
        assert_eq!(snapshot.dirs[a as usize].chain_len, 3);
        assert_eq!(snapshot.dirs[b as usize].chain_len, 2);
        assert_eq!(snapshot.dirs[c as usize].chain_len, 1);
        assert!(snapshot.dirs[root as usize].is_compressible());
        assert!(snapshot.dirs[b as usize].is_compressible());
        assert!(!snapshot.dirs[c as usize].is_compressible());

        // A direct file at `a` stops the chain at `a`; a second branch does
        // the same for the branch directory.
        let stopped = workspace(
            vec![(
                repo_record(2, "stopped"),
                vec![
                    db_file(2, "a/local.rs", "rs"),
                    db_file(3, "a/b/c/branch.rs", "rs"),
                ],
            )],
            0,
        );
        let snapshot = CatalogSnapshot::build(&stopped);
        let root = snapshot.repo_root_dir(0).expect("root");
        let a = find_dir(&snapshot, 0, "a");
        assert_eq!(snapshot.dirs[a as usize].chain_len, 1);
        assert_eq!(snapshot.dirs[root as usize].chain_len, 2);

        let branched = workspace(
            vec![(
                repo_record(3, "branched"),
                vec![
                    db_file(4, "a/one/x.rs", "rs"),
                    db_file(5, "a/two/y.rs", "rs"),
                ],
            )],
            0,
        );
        let snapshot = CatalogSnapshot::build(&branched);
        let a = find_dir(&snapshot, 0, "a");
        assert_eq!(snapshot.dirs[a as usize].chain_len, 1);
        assert_eq!(child_indices(&snapshot, a).len(), 2);
    }

    #[test]
    fn empty_repositories_still_have_root_nodes() {
        let catalog = workspace(vec![(repo_record(1, "empty"), Vec::new())], 1);
        let snapshot = CatalogSnapshot::build(&catalog);
        assert_eq!(snapshot.file_count(), 0);
        assert_eq!(snapshot.dir_count(), 1);
        assert_eq!(snapshot.repo_count(), 1);
        let root = snapshot.repo_root_dir(0).expect("root");
        assert!(snapshot.dirs[root as usize].is_root());
        assert_eq!(snapshot.dirs[root as usize].subtree_file_count, 0);
        assert_eq!(snapshot.dirs[root as usize].chain_len, 1);
    }

    #[test]
    fn empty_snapshot_is_default_and_has_zero_heap() {
        let snapshot = CatalogSnapshot::empty();
        assert_eq!(snapshot, CatalogSnapshot::default());
        assert_eq!(snapshot.file_count(), 0);
        assert_eq!(snapshot.dir_count(), 0);
        assert_eq!(snapshot.repo_count(), 0);
        assert_eq!(snapshot.estimated_heap_bytes(), 0);
        assert_eq!(snapshot.heap_size_bytes(), 0);
    }

    #[test]
    fn w1_catalog_heap_stays_under_two_mib() {
        let catalog = synthetic_workspace(8, 10_000);
        let snapshot = CatalogSnapshot::build(&catalog);
        assert_eq!(snapshot.file_count(), 10_000);
        let heap = snapshot.estimated_heap_bytes();
        assert!(
            heap <= 2 * 1024 * 1024,
            "W1 catalog heap {heap} exceeds 2 MiB"
        );
    }

    #[test]
    fn w3_catalog_heap_stays_under_sixteen_mib() {
        let catalog = synthetic_workspace(8, 100_000);
        let snapshot = CatalogSnapshot::build(&catalog);
        assert_eq!(snapshot.file_count(), 100_000);
        let heap = snapshot.estimated_heap_bytes();
        assert!(
            heap <= 16 * 1024 * 1024,
            "W3-CATALOG heap {heap} exceeds 16 MiB"
        );
    }
}
