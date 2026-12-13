#![forbid(unsafe_code)]

//! Transactional publication and pruning for the indexer (S-07, D-04, D-06).
//!
//! The writer is the single database-writing stage of the indexing pipeline.
//! Changed files are queued and committed in `BEGIN IMMEDIATE` batches bounded
//! by [`MAX_BATCH_FILES`] files and [`MAX_BATCH_BYTES`] payload bytes. For every
//! republished file the old `chunks` rows and the old `files` row are deleted
//! inside the same transaction as the new rows, so the FTS delete/insert
//! triggers observe a complete version switch (D-06). Pruning of unseen or
//! newly excluded files is a separate final transaction that the caller only
//! runs after a complete, error-free walk (D-06).

use std::collections::{HashMap, HashSet};

use rusqlite::{params, Connection, TransactionBehavior};

use super::{chunker::Chunk, ExistingFile, IndexError};

/// Maximum number of files committed in one writer transaction.
pub(crate) const MAX_BATCH_FILES: usize = 250;

/// Maximum chunk-content payload bytes committed in one writer transaction.
pub(crate) const MAX_BATCH_BYTES: usize = 4 * 1024 * 1024;

/// One fully read, decoded, scanned, and chunked file ready for publication.
#[derive(Debug, Clone)]
pub(crate) struct FilePayload {
    pub rel_path: String,
    pub ext: String,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
    pub size_bytes: i64,
    pub sha256: [u8; 32],
    pub line_count: i64,
    pub chunks: Vec<Chunk>,
    /// `files.id` of the previous version, when this path was indexed before.
    pub existing_file_id: Option<i64>,
}

impl FilePayload {
    /// Bytes this payload contributes to the writer's batch budget.
    pub(crate) fn payload_bytes(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.content.len()).sum()
    }
}

/// Counters describing what the writer committed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WriterStats {
    pub files_changed: u64,
    pub files_pruned: u64,
    pub batches_committed: u64,
}

/// Single-writer publication stage over one open database connection.
pub(crate) struct Writer<'conn> {
    conn: &'conn mut Connection,
    repo_id: i64,
    pending: Vec<FilePayload>,
    pending_bytes: usize,
    retained: HashSet<String>,
    stats: WriterStats,
}

impl<'conn> Writer<'conn> {
    pub(crate) fn new(conn: &'conn mut Connection, repo_id: i64) -> Self {
        Self {
            conn,
            repo_id,
            pending: Vec::new(),
            pending_bytes: 0,
            retained: HashSet::new(),
            stats: WriterStats::default(),
        }
    }

    /// Queue a changed file, flushing when either batch cap would be exceeded.
    pub(crate) fn publish(&mut self, payload: FilePayload) -> Result<(), IndexError> {
        let payload_bytes = payload.payload_bytes();

        // Start a fresh transaction instead of letting a multi-file batch
        // exceed the byte cap. A single payload larger than the cap is still
        // committed alone: it cannot be split without breaking per-file
        // atomic publication.
        if !self.pending.is_empty()
            && self.pending_bytes.saturating_add(payload_bytes) > MAX_BATCH_BYTES
        {
            self.flush()?;
        }

        self.retained.insert(payload.rel_path.clone());
        self.pending_bytes = self.pending_bytes.saturating_add(payload_bytes);
        self.pending.push(payload);

        if self.pending.len() >= MAX_BATCH_FILES || self.pending_bytes >= MAX_BATCH_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    /// Mark a previously indexed path as still current without republishing it.
    pub(crate) fn retain(&mut self, rel_path: impl Into<String>) {
        self.retained.insert(rel_path.into());
    }

    /// Commit every queued file in one bounded transaction.
    pub(crate) fn flush(&mut self) -> Result<(), IndexError> {
        if self.pending.is_empty() {
            return Ok(());
        }

        let batch_files = self.pending.len();
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        {
            let mut delete_chunks = tx.prepare_cached("DELETE FROM chunks WHERE file_id = ?1")?;
            let mut delete_file = tx.prepare_cached("DELETE FROM files WHERE id = ?1")?;
            let mut insert_file = tx.prepare_cached(
                "INSERT INTO files(repo_id, rel_path, ext, mtime_ns, ctime_ns, size_bytes, sha256, line_count) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )?;
            let mut insert_chunk = tx.prepare_cached(
                "INSERT INTO chunks(file_id, repo_id, ext, rel_path, chunk_seq, start_line, \
                 primary_end_line, end_line, start_byte, primary_byte_len, content) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            )?;

            for payload in &self.pending {
                // D-04: explicit child-first deletes, never FK cascades.
                if let Some(old_file_id) = payload.existing_file_id {
                    delete_chunks.execute([old_file_id])?;
                    delete_file.execute([old_file_id])?;
                }

                insert_file.execute(params![
                    self.repo_id,
                    payload.rel_path,
                    payload.ext,
                    payload.mtime_ns,
                    payload.ctime_ns,
                    payload.size_bytes,
                    &payload.sha256[..],
                    payload.line_count,
                ])?;
                let file_id = tx.last_insert_rowid();

                for chunk in &payload.chunks {
                    insert_chunk.execute(params![
                        file_id,
                        self.repo_id,
                        payload.ext,
                        payload.rel_path,
                        chunk.chunk_seq as i64,
                        chunk.start_line as i64,
                        chunk.primary_end_line as i64,
                        chunk.end_line as i64,
                        chunk.start_byte as i64,
                        chunk.primary_byte_len as i64,
                        chunk.content,
                    ])?;
                }
            }
        }

        tx.commit()?;
        self.pending.clear();
        self.pending_bytes = 0;
        self.stats.files_changed = self.stats.files_changed.saturating_add(batch_files as u64);
        self.stats.batches_committed = self.stats.batches_committed.saturating_add(1);
        Ok(())
    }

    /// Delete every previously indexed file that was not retained.
    ///
    /// This is the final separate transaction of a clean walk (D-06). Callers
    /// must flush first (this method does so defensively).
    pub(crate) fn prune(
        &mut self,
        existing: &HashMap<String, ExistingFile>,
    ) -> Result<usize, IndexError> {
        self.flush()?;

        let targets: Vec<i64> = existing
            .iter()
            .filter(|(rel_path, _)| !self.retained.contains(*rel_path))
            .map(|(_, file)| file.id)
            .collect();
        if targets.is_empty() {
            return Ok(0);
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut delete_chunks = tx.prepare_cached("DELETE FROM chunks WHERE file_id = ?1")?;
            let mut delete_file = tx.prepare_cached("DELETE FROM files WHERE id = ?1")?;
            for file_id in &targets {
                delete_chunks.execute([file_id])?;
                delete_file.execute([file_id])?;
            }
        }
        tx.commit()?;

        self.stats.files_pruned = self.stats.files_pruned.saturating_add(targets.len() as u64);
        Ok(targets.len())
    }

    pub(crate) fn stats(&self) -> WriterStats {
        self.stats
    }

    /// Borrow the connection for in-module assertions without dropping the
    /// writer (tests only).
    #[cfg(test)]
    fn connection(&self) -> &Connection {
        self.conn
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::fs;

    use rusqlite::params;

    use super::*;
    use crate::{
        config::Config,
        db::{test_support::TestDir, Db},
        indexer::chunker::chunk_text,
        repo::add_repo,
    };

    fn setup() -> (TestDir, Db, i64) {
        let dir = TestDir::new();
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("create repo");
        let mut db = Db::initialize(&dir.path().join("data")).expect("initialize db");
        let repo = add_repo(db.conn_mut(), &root, None).expect("register repo");
        (dir, db, repo.id)
    }

    fn payload(rel_path: &str, text: &str, existing_file_id: Option<i64>) -> FilePayload {
        let chunks = chunk_text(text, &Config::default());
        FilePayload {
            rel_path: rel_path.to_owned(),
            ext: "rs".to_owned(),
            mtime_ns: 1,
            ctime_ns: 2,
            size_bytes: text.len() as i64,
            sha256: crate::hash::sha256_bytes(text.as_bytes()),
            line_count: crate::indexer::chunker::line_count(text) as i64,
            chunks,
            existing_file_id,
        }
    }

    #[test]
    fn publishes_files_and_chunks_and_flushes_on_the_file_cap() {
        let (_dir, mut db, repo_id) = setup();
        let mut writer = Writer::new(db.conn_mut(), repo_id);

        for index in 0..MAX_BATCH_FILES {
            writer
                .publish(payload(
                    &format!("src/file_{index:03}.rs"),
                    "needle\n",
                    None,
                ))
                .expect("queue file");
        }
        let file_count: i64 = writer
            .connection()
            .query_row("SELECT count(*) FROM files", [], |row| row.get(0))
            .expect("count files after cap flush");
        assert_eq!(file_count, MAX_BATCH_FILES as i64);

        writer
            .publish(payload("src/last.rs", "tail_marker\n", None))
            .expect("queue final file");
        writer.flush().expect("flush final batch");

        let file_count: i64 = writer
            .connection()
            .query_row("SELECT count(*) FROM files", [], |row| row.get(0))
            .expect("count files");
        let chunk_count: i64 = writer
            .connection()
            .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
            .expect("count chunks");
        assert_eq!(file_count, MAX_BATCH_FILES as i64 + 1);
        assert_eq!(chunk_count, MAX_BATCH_FILES as i64 + 1);
        let stats = writer.stats();
        assert_eq!(stats.files_changed, MAX_BATCH_FILES as u64 + 1);
        assert_eq!(stats.batches_committed, 2);
        drop(writer);
        db.verify_fts_integrity().expect("fts integrity");
    }

    #[test]
    fn republishing_replaces_the_old_version_atomically() {
        let (_dir, mut db, repo_id) = setup();
        let mut writer = Writer::new(db.conn_mut(), repo_id);
        writer
            .publish(payload("src/lib.rs", "old_unique\n", None))
            .expect("publish old version");
        writer.flush().expect("flush old version");

        let old_id: i64 = writer
            .connection()
            .query_row(
                "SELECT id FROM files WHERE rel_path = 'src/lib.rs'",
                [],
                |row| row.get(0),
            )
            .expect("old file id");
        let old_hits: i64 = writer
            .connection()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'old_unique'",
                [],
                |row| row.get(0),
            )
            .expect("old fts hits");
        assert_eq!(old_hits, 1);

        writer
            .publish(payload("src/lib.rs", "new_unique\n", Some(old_id)))
            .expect("publish new version");
        writer.flush().expect("flush new version");

        let rows: i64 = writer
            .connection()
            .query_row("SELECT count(*) FROM files", [], |row| row.get(0))
            .expect("file count");
        assert_eq!(rows, 1);
        let old_hits: i64 = writer
            .connection()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'old_unique'",
                [],
                |row| row.get(0),
            )
            .expect("old fts hits");
        let new_hits: i64 = writer
            .connection()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'new_unique'",
                [],
                |row| row.get(0),
            )
            .expect("new fts hits");
        assert_eq!(old_hits, 0);
        assert_eq!(new_hits, 1);
        drop(writer);
        db.verify_fts_integrity().expect("fts integrity");
    }

    #[test]
    fn prune_deletes_only_unretained_paths_and_their_fts_rows() {
        let (_dir, mut db, repo_id) = setup();
        {
            let mut publisher = Writer::new(db.conn_mut(), repo_id);
            publisher
                .publish(payload("keep.rs", "keep_unique\n", None))
                .expect("publish keep");
            publisher
                .publish(payload("drop.rs", "drop_unique\n", None))
                .expect("publish drop");
            publisher.flush().expect("flush");
        }

        let mut existing = HashMap::new();
        let mut stmt = db
            .conn()
            .prepare("SELECT id, rel_path, mtime_ns, ctime_ns, size_bytes, sha256 FROM files")
            .expect("prepare existing query");
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(1)?,
                    ExistingFile {
                        id: row.get(0)?,
                        mtime_ns: row.get(2)?,
                        ctime_ns: row.get(3)?,
                        size_bytes: row.get(4)?,
                        sha256: row.get(5)?,
                    },
                ))
            })
            .expect("query existing");
        for row in rows {
            let (path, file) = row.expect("read existing row");
            existing.insert(path, file);
        }
        drop(stmt);

        let mut pruner = Writer::new(db.conn_mut(), repo_id);
        pruner.retain("keep.rs");
        let pruned = pruner.prune(&existing).expect("prune");
        assert_eq!(pruned, 1);

        let keep_hits: i64 = pruner
            .connection()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'keep_unique'",
                [],
                |row| row.get(0),
            )
            .expect("keep fts");
        let drop_hits: i64 = pruner
            .connection()
            .query_row(
                "SELECT count(*) FROM fts_unicode WHERE fts_unicode MATCH 'drop_unique'",
                [],
                |row| row.get(0),
            )
            .expect("drop fts");
        assert_eq!(keep_hits, 1);
        assert_eq!(drop_hits, 0);
        assert_eq!(pruner.stats().files_pruned, 1);

        let drop_files: i64 = pruner
            .connection()
            .query_row(
                "SELECT count(*) FROM files WHERE rel_path = 'drop.rs'",
                [],
                |row| row.get(0),
            )
            .expect("drop file count");
        assert_eq!(drop_files, 0);
        drop(pruner);
        db.verify_fts_integrity().expect("fts integrity");
    }

    #[test]
    fn sha256_is_stored_as_a_32_byte_blob() {
        let (_dir, mut db, repo_id) = setup();
        let mut writer = Writer::new(db.conn_mut(), repo_id);
        let payload = payload("src/hash.rs", "fn hash() {}\n", None);
        let expected = payload.sha256;
        writer.publish(payload).expect("publish");
        writer.flush().expect("flush");

        let stored: Vec<u8> = writer
            .connection()
            .query_row(
                "SELECT sha256 FROM files WHERE rel_path = ?1",
                params!["src/hash.rs"],
                |row| row.get(0),
            )
            .expect("read sha");
        assert_eq!(stored, expected);
    }
}
