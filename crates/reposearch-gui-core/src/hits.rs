//! Generation-stamped hit aggregation over a [`CatalogSnapshot`] (SPEC S-03).
//!
//! Search returns at most [`reposearch::search::MAX_LIMIT`] hit coordinates.
//! [`HitOverlay`] turns those coordinates into sparse file and directory
//! counts without walking the catalog: each hit is resolved with one binary
//! search over the snapshot's sorted file table, then its count is propagated
//! up the parent directory chain.
//!
//! Counts are stamped with the overlay's current generation. Resetting the
//! overlay for a new query only bumps that generation and clears the small
//! touched-index lists; stale map entries become logically zero immediately
//! and no catalog node is scanned or cleared. Occasional pruning of stale map
//! entries is amortized across later applications, keeping the sparse maps
//! bounded without making reset O(catalog size).

use std::collections::HashMap;

use reposearch::search::SearchHit;

use crate::catalog::CatalogSnapshot;

/// Physical-map size above which a later [`HitOverlay::apply_hits`] prunes
/// entries from older generations. Small enough to keep the overlay sparse,
/// large enough that pruning is rare relative to normal 500-hit applications.
const PRUNE_THRESHOLD: usize = 8 * 1024;
/// Retained touched-index entries above which [`HitOverlay::apply_hits`]
/// drains entries from older generations. Reset itself never pays this cost.
const TOUCHED_COMPACT_THRESHOLD: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StampedCount {
    generation: u64,
    count: u32,
}

/// Statistics from one [`HitOverlay::apply_hits`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyStats {
    /// Hits supplied by the caller.
    pub hits: usize,
    /// Hits resolved to a catalog file.
    pub matched_hits: usize,
    /// Hits whose repository/path was absent from this catalog snapshot.
    pub unmatched_hits: usize,
    /// Distinct files touched by the matched hits.
    pub files_touched: usize,
    /// Distinct directories touched by the matched hits (ancestors included).
    pub dirs_touched: usize,
}

/// Sparse, generation-stamped hit counts for one catalog snapshot.
///
/// The overlay never owns or visits every catalog node. Reading an untouched
/// file or directory returns `0`; reading an entry written in an older
/// generation also returns `0` without mutating the map.
#[derive(Debug, Clone, Default)]
pub struct HitOverlay {
    generation: u64,
    file_counts: HashMap<u32, StampedCount>,
    dir_counts: HashMap<u32, StampedCount>,
    touched_files: Vec<u32>,
    touched_dirs: Vec<u32>,
    touched_files_start: usize,
    touched_dirs_start: usize,
    total_hits: u32,
}

impl HitOverlay {
    /// Creates an empty overlay at generation `0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current generation. A new generation logically zeroes all counts.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of hits matched by the current generation.
    pub fn total_hits(&self) -> u32 {
        self.total_hits
    }

    /// True when the current generation has no matched hits.
    pub fn is_empty(&self) -> bool {
        self.total_hits == 0
    }

    /// Logically clears all counts in O(1) by moving to a new generation.
    ///
    /// The sparse maps are intentionally not cleared here. Their stale entries
    /// are invisible to every getter and are pruned lazily by a later
    /// [`HitOverlay::apply_hits`] when the maps exceed their soft bound.
    pub fn reset(&mut self) -> u64 {
        self.bump_generation()
    }

    /// Alias for [`HitOverlay::reset`].
    pub fn clear(&mut self) -> u64 {
        self.reset()
    }

    /// Advances to the next generation, zeroing all logical counts.
    pub fn bump_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        // Old touched entries stay physically resident but are outside the
        // current generation's window. This keeps reset to a generation bump
        // plus two integer moves; compaction is deferred to apply.
        self.touched_files_start = self.touched_files.len();
        self.touched_dirs_start = self.touched_dirs.len();
        self.total_hits = 0;
        self.generation
    }

    /// Replaces all counts with the supplied query's hits.
    ///
    /// The overlay moves to a new generation first, then binary-searches each
    /// hit's `(repo_id, rel_path)` in the snapshot and propagates one count up
    /// the file's parent-directory chain. Repeated hits in the same file or
    /// directory increment existing stamps; each node is touched at most once.
    pub fn apply_hits(&mut self, catalog: &CatalogSnapshot, hits: &[SearchHit]) -> ApplyStats {
        self.bump_generation();

        let mut stats = ApplyStats {
            hits: hits.len(),
            ..ApplyStats::default()
        };

        for hit in hits {
            let Some(repo_idx) = catalog.repo_idx_by_id(hit.repo_id) else {
                stats.unmatched_hits += 1;
                continue;
            };
            let Some(file_idx) = catalog.file_idx_by_key(repo_idx, &hit.rel_path) else {
                stats.unmatched_hits += 1;
                continue;
            };

            stats.matched_hits += 1;
            self.total_hits = self.total_hits.saturating_add(1);
            self.increment_file(file_idx as u32);

            let mut dir_idx = Some(catalog.files[file_idx].dir_idx);
            while let Some(current) = dir_idx {
                self.increment_dir(current);
                dir_idx = catalog.dirs[current as usize].parent;
            }
        }

        stats.files_touched = self.touched_files().len();
        stats.dirs_touched = self.touched_dirs().len();
        self.maybe_prune();
        self.maybe_compact_touched();
        stats
    }

    /// Current-generation hit count for a file index.
    pub fn file_count(&self, file_idx: u32) -> u32 {
        stamped_count(&self.file_counts, file_idx, self.generation)
    }

    /// Current-generation hit count for a directory index.
    pub fn dir_count(&self, dir_idx: u32) -> u32 {
        stamped_count(&self.dir_counts, dir_idx, self.generation)
    }

    /// Current-generation hit count for a repository (its root directory).
    pub fn repo_count(&self, catalog: &CatalogSnapshot, repo_idx: u32) -> u32 {
        catalog
            .repo_root_dir(repo_idx)
            .map_or(0, |root| self.dir_count(root))
    }

    /// Current-generation hit count for a file index, taking `usize`.
    pub fn file_count_at(&self, file_idx: usize) -> u32 {
        u32::try_from(file_idx)
            .ok()
            .map_or(0, |index| self.file_count(index))
    }

    /// Current-generation hit count for a directory index, taking `usize`.
    pub fn dir_count_at(&self, dir_idx: usize) -> u32 {
        u32::try_from(dir_idx)
            .ok()
            .map_or(0, |index| self.dir_count(index))
    }

    /// Current-generation hit count for a repository index, taking `usize`.
    pub fn repo_count_at(&self, catalog: &CatalogSnapshot, repo_idx: usize) -> u32 {
        u32::try_from(repo_idx)
            .ok()
            .map_or(0, |index| self.repo_count(catalog, index))
    }

    /// File indices touched in the current generation, in first-touch order.
    pub fn touched_files(&self) -> &[u32] {
        &self.touched_files[self.touched_files_start..]
    }

    /// Directory indices touched in the current generation, in first-touch
    /// order (a file's immediate directory before its ancestors).
    pub fn touched_dirs(&self) -> &[u32] {
        &self.touched_dirs[self.touched_dirs_start..]
    }

    /// Number of physically retained sparse-map entries, including entries
    /// from older generations that are logically zero. Diagnostic only.
    pub fn resident_entry_count(&self) -> usize {
        self.file_counts.len() + self.dir_counts.len()
    }

    fn increment_file(&mut self, file_idx: u32) {
        let generation = self.generation;
        if let Some(entry) = self.file_counts.get_mut(&file_idx) {
            if entry.generation == generation {
                entry.count = entry.count.saturating_add(1);
                return;
            }
        }
        self.file_counts.insert(
            file_idx,
            StampedCount {
                generation,
                count: 1,
            },
        );
        self.touched_files.push(file_idx);
    }

    fn increment_dir(&mut self, dir_idx: u32) {
        let generation = self.generation;
        if let Some(entry) = self.dir_counts.get_mut(&dir_idx) {
            if entry.generation == generation {
                entry.count = entry.count.saturating_add(1);
                return;
            }
        }
        self.dir_counts.insert(
            dir_idx,
            StampedCount {
                generation,
                count: 1,
            },
        );
        self.touched_dirs.push(dir_idx);
    }

    fn maybe_prune(&mut self) {
        if self.file_counts.len() + self.dir_counts.len() <= PRUNE_THRESHOLD {
            return;
        }
        let generation = self.generation;
        self.file_counts
            .retain(|_, entry| entry.generation == generation);
        self.dir_counts
            .retain(|_, entry| entry.generation == generation);
    }

    fn maybe_compact_touched(&mut self) {
        if self.touched_files_start > TOUCHED_COMPACT_THRESHOLD {
            self.touched_files.drain(..self.touched_files_start);
            self.touched_files_start = 0;
        }
        if self.touched_dirs_start > TOUCHED_COMPACT_THRESHOLD {
            self.touched_dirs.drain(..self.touched_dirs_start);
            self.touched_dirs_start = 0;
        }
    }
}

fn stamped_count(counts: &HashMap<u32, StampedCount>, index: u32, generation: u64) -> u32 {
    counts
        .get(&index)
        .filter(|entry| entry.generation == generation)
        .map_or(0, |entry| entry.count)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use reposearch::{
        db::{FileMeta as DbFileMeta, WorkspaceCatalog},
        repo::RepoRecord,
        search::SearchHit,
    };

    use super::*;
    use crate::catalog::{CatalogSnapshot, FileMeta};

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

    fn db_file(id: i64, rel_path: &str) -> DbFileMeta {
        DbFileMeta {
            file_id: id,
            rel_path: rel_path.to_owned(),
            ext: "rs".to_owned(),
            size_bytes: 1_000 + id as u64,
            mtime_ns: id * 10,
        }
    }

    fn workspace(repos: Vec<(RepoRecord, Vec<DbFileMeta>)>) -> WorkspaceCatalog {
        let mut files_by_repo = HashMap::new();
        let mut records = Vec::new();
        for (repo, files) in repos {
            records.push(repo.clone());
            files_by_repo.insert(repo.id, files);
        }
        WorkspaceCatalog {
            repos: records,
            files_by_repo,
            data_version: 1,
        }
    }

    fn example_catalog() -> CatalogSnapshot {
        CatalogSnapshot::build(&workspace(vec![
            (
                repo_record(10, "alpha"),
                vec![
                    db_file(1, "a/one.rs"),
                    db_file(2, "a/two.rs"),
                    db_file(3, "a/b/three.rs"),
                    db_file(4, "top.rs"),
                ],
            ),
            (repo_record(20, "beta"), vec![db_file(5, "only.rs")]),
        ]))
    }

    fn hit(repo_id: i64, file_id: i64, rel_path: &str) -> SearchHit {
        SearchHit {
            repo_id,
            repo_name: String::new(),
            file_id,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: rel_path.to_owned(),
            ext: "rs".to_owned(),
            line: 1,
            end_line: 1,
            column: 1,
            byte_offset: 0,
            local_byte_offset: 0,
            match_byte_len: 1,
            score: 0.0,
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

    fn file_index(snapshot: &CatalogSnapshot, repo_idx: u32, rel_path: &str) -> u32 {
        snapshot
            .file_idx_by_key(repo_idx, rel_path)
            .unwrap_or_else(|| panic!("missing file {rel_path:?}")) as u32
    }

    #[test]
    fn apply_hits_propagates_counts_up_the_directory_chain() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let repo = 0u32;
        let root = catalog.repo_root_dir(repo).expect("root");
        let dir_a = find_dir(&catalog, repo, "a");
        let dir_ab = find_dir(&catalog, repo, "a/b");
        let file_one = file_index(&catalog, repo, "a/one.rs");
        let file_three = file_index(&catalog, repo, "a/b/three.rs");
        let file_two = file_index(&catalog, repo, "a/two.rs");

        let stats = overlay.apply_hits(
            &catalog,
            &[
                hit(10, 1, "a/one.rs"),
                hit(10, 3, "a/b/three.rs"),
                hit(10, 1, "a/one.rs"),
            ],
        );

        assert_eq!(
            stats,
            ApplyStats {
                hits: 3,
                matched_hits: 3,
                unmatched_hits: 0,
                files_touched: 2,
                dirs_touched: 3,
            }
        );
        assert_eq!(overlay.generation(), 1);
        assert_eq!(overlay.total_hits(), 3);
        assert_eq!(overlay.file_count(file_one), 2);
        assert_eq!(overlay.file_count(file_three), 1);
        assert_eq!(overlay.file_count(file_two), 0);
        assert_eq!(overlay.dir_count(root), 3);
        assert_eq!(overlay.dir_count(dir_a), 3);
        assert_eq!(overlay.dir_count(dir_ab), 1);
        assert_eq!(overlay.repo_count(&catalog, repo), 3);
        assert_eq!(overlay.repo_count(&catalog, 1), 0);
        assert_eq!(overlay.touched_files(), &[file_one, file_three]);
        assert_eq!(overlay.touched_dirs().len(), 3);
    }

    #[test]
    fn reset_is_a_generation_bump_and_leaves_unrelated_nodes_at_zero() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let repo = 0u32;
        let root = catalog.repo_root_dir(repo).expect("root");
        let dir_a = find_dir(&catalog, repo, "a");
        let file_one = file_index(&catalog, repo, "a/one.rs");
        let file_four = file_index(&catalog, repo, "top.rs");
        let resident_before = overlay.resident_entry_count();

        overlay.apply_hits(&catalog, &[hit(10, 1, "a/one.rs")]);
        let resident_after_apply = overlay.resident_entry_count();
        assert!(resident_after_apply > resident_before);
        assert_eq!(overlay.file_count(file_one), 1);
        let old_generation = overlay.generation();

        let new_generation = overlay.reset();
        assert_eq!(new_generation, old_generation + 1);
        assert_eq!(overlay.generation(), new_generation);
        assert!(overlay.is_empty());
        assert_eq!(overlay.total_hits(), 0);
        assert!(overlay.touched_files().is_empty());
        assert!(overlay.touched_dirs().is_empty());

        // No catalog traversal and no map mutation is needed for these reads.
        assert_eq!(overlay.file_count(file_one), 0);
        assert_eq!(overlay.file_count(file_four), 0);
        assert_eq!(overlay.dir_count(dir_a), 0);
        assert_eq!(overlay.dir_count(root), 0);
        assert_eq!(overlay.repo_count(&catalog, repo), 0);
        assert_eq!(overlay.resident_entry_count(), resident_after_apply);
    }

    #[test]
    fn a_second_application_replaces_the_previous_generation() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let repo = 0u32;
        let root = catalog.repo_root_dir(repo).expect("root");
        let dir_a = find_dir(&catalog, repo, "a");
        let file_one = file_index(&catalog, repo, "a/one.rs");
        let file_four = file_index(&catalog, repo, "top.rs");

        overlay.apply_hits(&catalog, &[hit(10, 1, "a/one.rs")]);
        assert_eq!(overlay.file_count(file_one), 1);

        let stats = overlay.apply_hits(&catalog, &[hit(10, 4, "top.rs")]);
        assert_eq!(stats.matched_hits, 1);
        assert_eq!(overlay.generation(), 2);
        assert_eq!(overlay.file_count(file_one), 0, "old file must be zero");
        assert_eq!(overlay.dir_count(dir_a), 0, "old directory must be zero");
        assert_eq!(overlay.file_count(file_four), 1);
        assert_eq!(overlay.dir_count(root), 1);
        assert_eq!(overlay.total_hits(), 1);
    }

    #[test]
    fn unmatched_hits_are_counted_and_do_not_touch_nodes() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let repo = 0u32;
        let root = catalog.repo_root_dir(repo).expect("root");

        let stats = overlay.apply_hits(
            &catalog,
            &[
                hit(999, 1, "a/one.rs"),
                hit(10, 999, "not/present.rs"),
                hit(10, 1, "a/one.rs"),
            ],
        );

        assert_eq!(stats.hits, 3);
        assert_eq!(stats.matched_hits, 1);
        assert_eq!(stats.unmatched_hits, 2);
        assert_eq!(stats.files_touched, 1);
        assert_eq!(overlay.total_hits(), 1);
        assert_eq!(overlay.dir_count(root), 1);
    }

    #[test]
    fn empty_hits_produce_a_new_empty_generation() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let file_one = file_index(&catalog, 0, "a/one.rs");
        overlay.apply_hits(&catalog, &[hit(10, 1, "a/one.rs")]);
        assert_eq!(overlay.file_count(file_one), 1);

        let stats = overlay.apply_hits(&catalog, &[]);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.matched_hits, 0);
        assert_eq!(overlay.generation(), 2);
        assert!(overlay.is_empty());
        assert_eq!(overlay.file_count(file_one), 0);
        assert_eq!(overlay.repo_count(&catalog, 0), 0);
    }

    #[test]
    fn repeated_hits_touch_one_file_and_one_chain() {
        let catalog = example_catalog();
        let mut overlay = HitOverlay::new();
        let file_one = file_index(&catalog, 0, "a/one.rs");
        let hits: Vec<SearchHit> = (0..500).map(|_| hit(10, 1, "a/one.rs")).collect();

        let stats = overlay.apply_hits(&catalog, &hits);
        assert_eq!(stats.hits, 500);
        assert_eq!(stats.matched_hits, 500);
        assert_eq!(stats.files_touched, 1);
        assert_eq!(stats.dirs_touched, 2);
        assert_eq!(overlay.file_count(file_one), 500);
        assert_eq!(overlay.dir_count(find_dir(&catalog, 0, "a")), 500);
        assert_eq!(overlay.total_hits(), 500);
    }

    #[test]
    fn five_hundred_hits_only_touch_matched_files_and_ancestors() {
        let mut repos = Vec::new();
        for repo_index in 0..8i64 {
            let mut files = Vec::new();
            for file_index in 0..1_250i64 {
                let dir = file_index % 100;
                files.push(db_file(
                    repo_index * 1_250 + file_index + 1,
                    &format!("src/module{dir:03}/file{file_index:05}.rs"),
                ));
            }
            repos.push((
                repo_record(repo_index + 1, &format!("repo{repo_index}")),
                files,
            ));
        }
        let catalog = CatalogSnapshot::build(&workspace(repos));
        assert_eq!(catalog.file_count(), 10_000);

        let hits: Vec<SearchHit> = (0..500usize)
            .map(|index| {
                let file = &catalog.files[index * 17 % catalog.files.len()];
                let repo_id = catalog.repos[file.repo_idx as usize].repo_id;
                hit(repo_id, file.file_id, catalog.file_path(file))
            })
            .collect();

        let mut overlay = HitOverlay::new();
        let stats = overlay.apply_hits(&catalog, &hits);
        assert_eq!(stats.matched_hits, 500);
        assert!(stats.files_touched <= 500);
        assert!(stats.dirs_touched <= 500 * 4);

        let touched: std::collections::HashSet<u32> =
            overlay.touched_files().iter().copied().collect();
        assert_eq!(touched.len(), stats.files_touched);
        for (file_idx, file) in catalog.files.iter().enumerate() {
            if !touched.contains(&(file_idx as u32)) {
                assert_eq!(
                    overlay.file_count(file_idx as u32),
                    0,
                    "unmatched file {} must stay zero",
                    catalog.file_path(file)
                );
            }
        }

        let repo_total: u32 = (0..catalog.repo_count() as u32)
            .map(|repo_idx| overlay.repo_count(&catalog, repo_idx))
            .sum();
        assert_eq!(repo_total, 500);
        assert_eq!(overlay.total_hits(), 500);
    }

    #[test]
    fn file_meta_type_is_publicly_reachable() {
        // Keeps the catalog record import in this test module honest and
        // documents the public type used by callers.
        let file = FileMeta {
            file_id: 1,
            repo_idx: 0,
            dir_idx: 0,
            path_start: 0,
            path_len: 0,
            ext_id: 0,
            size_bytes: 0,
            mtime_ns: 0,
        };
        assert_eq!(file.file_id, 1);
    }
}
