# reposearch

`reposearch` is an ultra-fast, 100% offline local multi-repository code search
suite for macOS and Linux — shipping a **5.1 MiB** single-binary CLI + read-only
MCP stdio server (`reposearch`) alongside a **10.3 MiB** native Rust GPU
desktop browser (`reposearch-gui`) built with `eframe`/`glow` (zero Electron,
zero WebView, zero network calls).

## Screenshots

### Split View (`⌘1`) — Multi-Repo Treemap Heatmap, Match Stream & Live Preview
Instant multi-repository search with an interactive squarified heatmap + folder
tree, virtualized match list (`↑`/`↓`/`j`/`k`), and off-UI-thread
syntax-highlighted code preview with minimap ticks and **Open in Editor**.

![Split View in Obsidian dark theme showing multi-repo treemap heatmap, match stream, and syntax-highlighted preview](docs/screenshots/split-view.png)

### Branching Tree Canvas (`⌘2`) — Glowing Branches, Symbols, Reference Arcs & Radar Minimap
Infinite dot-grid GPU pan/zoom canvas with frustum culling, lazy symbol
expansion, a viewport-clamped Quick-Preview popover, glowing dashed cyan
same-name reference arcs, and a 1:1 draggable bottom-left **Radar Minimap**.

![Branching Tree Canvas showing glowing amber branches, expanded symbols, cyan reference arcs, quick preview popover, and radar minimap](docs/screenshots/tree-canvas.png)

### Full Map Heatmap (`⌘M`) & Light Theme + Regex Mode
Explore hit density across every registered repository in full-screen **Map
View** (exact literal punctuation match `#![forbid(unsafe_code)]`), or switch
to **Light** mode with Rust-syntax **Regex** search (`fn\s+zoom_\w+`).

| Full Map Heatmap (`⌘M` · Literal Mode) | Light Theme (`⌘1` · Regex Mode) |
| :---: | :---: |
| ![Full-screen squarified multi-repo treemap heatmap](docs/screenshots/map-view.png) | ![Light theme Split View running regex search with symbol badge and minimap](docs/screenshots/split-light.png) |

## Speed & Footprint (Measured on Apple Silicon, 10k-File / 40 MiB Corpus)

| Benchmark | Measured | Notes |
| --- | ---: | --- |
| Warm FTS5 search (`reposearch`) | **0.08 ms** p50 · **0.37 ms** p95 | 10,000 files / 40 MiB across 8 repos |
| Literal / sound-literal regex search | **0.36 ms** / **0.48 ms** p50 | Trigram prefiltered, zero full scans |
| Full GUI keystroke pipeline (`PS-01`) | **1.7–2.0 ms** p50 · **2.1–2.5 ms** p95 | Search + 500-hit overlay + treemap + tree |
| 100,000-file catalog (`PS-03`) | **19.7 ms** build · **7.2 MiB** heap | 500-hit overlay p95 **0.16 ms** |
| Tree frustum cull proxy (`PS-08`) | **0.21 ms** p95 · max **88** primitives | 300 pan/zoom frames |
| Live GPU cold startup (`--exit-after-first-frame`) | **108–133 ms** | Warm dyld cache, macOS Apple Silicon |
| Concurrent reader during live indexing | **0.21 ms** p95 · **0** `SQLITE_BUSY` | SQLite WAL read-only GUI profile |
| Stripped release binaries | **5.1 MiB** CLI · **10.3 MiB** GUI | Bundled SQLite + native GPU UI |

*(All automated headless CI gates `PS-01`–`PS-09` and `PS-14` are reproducible via `scripts/check_gui_budgets.sh`; see [Automated headless CI gates](#automated-headless-ci-gates) and [Manual / hardware-gated checks](#manual--hardware-gated-checks-not-ci-enforced) below.)*

## Key Features

- **Local and offline** — no network calls, no telemetry, no cloud indexing
  (enforced by `scripts/check_no_network_deps.sh`).
- **Safe Rust** — every authored crate root is `#![forbid(unsafe_code)]`;
  bundled SQLite means zero system database dependencies.
- **Multi-repo** — register independent repositories and query across all of
  them, with per-repo, extension, and path-glob filters.
- **Three search modes** — FTS5 keyword/phrase/prefix/boolean, exact literal
  substring, and Rust-syntax regex.
- **Native GPU GUI + interactive tour** — Split, Branching Tree, and Map views,
  Obsidian/Light/System themes, drag-and-drop folder intake, and a built-in
  `reposearch-gui --tour` walkthrough.
- **Read-only MCP** — `list_repos`, `index_status`, `search_code`, and
  `get_file_snippet` over newline-delimited JSON-RPC 2.0.
- **Jailed file access** — symlinks and path traversal are rejected at every
  component, with atomic `O_NOFOLLOW` opens and zero UI-thread filesystem I/O.
- **Secret-aware** — secret filenames/directories are excluded, and
  high-confidence credential patterns are filtered from both indexing and live
  reads.

## Requirements

- macOS or Linux (Windows is not supported in v1).
- A stable Rust toolchain to build from source (or download prebuilt macOS Apple
  Silicon binaries from [Releases](https://github.com/atom-e1/reposearch/releases)).
- No system SQLite, FTS5, or trigram extension is required; `rusqlite` uses the
  bundled SQLite build.

## Install

From a fresh clone:

```sh
git clone https://github.com/atom-e1/reposearch.git
cd reposearch
cargo install --path . --locked
cargo install --path crates/reposearch-gui --locked
```

This installs `reposearch` (plus `reposearch_bench`) and `reposearch-gui` into
`~/.cargo/bin`. Make sure that directory is on your `PATH`.

Verify both binaries:

```sh
reposearch --help
reposearch-gui --help
```

## Quick start

```sh
# 1. Create the data directory, config.toml, and index.db.
reposearch init

# 2. Register one or more repository roots.
reposearch add ~/code/project-a --name project-a
reposearch add ~/code/project-b
reposearch add ~/code/notes --name notes

# 3. Build or update the index.
reposearch index

# 4. Launch the native GPU GUI (or add --tour for an interactive walkthrough).
reposearch-gui
reposearch-gui --tour

# 5. Or inspect and search from the terminal.
reposearch status
reposearch status --json

# 5. Search across every registered repository.
reposearch search "authenticate"
reposearch search '"exact phrase"' --mode fts
reposearch search "foo_bar" --mode literal --ext rs --limit 10
reposearch search 'fn\s+\w+_test\(' --mode regex --limit 5

# 6. Keep the index fresh while you work, in a separate terminal.
reposearch watch

# 7. Start the MCP server (normally a client does this for you).
reposearch mcp
```

The default data directory is `~/.local/share/reposearch`. Override it for any
command with the global `--data-dir` flag or the `REPOSEARCH_DATA_DIR`
environment variable:

```sh
reposearch --data-dir /path/to/data init
REPOSEARCH_DATA_DIR=/path/to/data reposearch status
reposearch mcp --data-dir /path/to/data
```

`--data-dir` takes precedence over `REPOSEARCH_DATA_DIR`, which takes precedence
over the default.

## Commands

### `init`

```sh
reposearch init
```

Creates the data directory, writes `config.toml` with validated defaults if it
does not exist, and applies the database schema. Re-running `init` is a no-op.

### `add`

```sh
reposearch add <dir> [--name <alias>]
```

Canonicalizes the directory, verifies it contains no symlink components, records
its filesystem identity (`st_dev`, `st_ino`), and registers it.

- The default name is the canonical directory basename.
- Names must be non-empty, must not contain `/` or NUL, and must not be `.` or
  `..`.
- A name must be unique among currently registered repositories.
- Duplicate roots and nested/overlapping roots are rejected in either
  direction. You cannot register both `~/code` and `~/code/project`.
- A repository root that is itself reached through a symlink is rejected.

### `remove`

```sh
reposearch remove <registered-name-or-directory>
```

Deletes the repository's chunks, files, index runs, and repository row in one
explicit child-first transaction, keeping the FTS tables in sync. Removing a
value that is not registered prints a message and exits `0`.

### `index`

```sh
reposearch index [--verify-hashes]
```

Walks every registered repository, applies `.gitignore` and the mandatory
security policy, reads stable file snapshots, hashes and chunks changed files,
and commits updates in bounded transactions. Unchanged files are skipped using
the metadata fast path; deletions and renames are pruned in a final transaction
only when the walk completed without traversal errors.

Use `--verify-hashes` to force a full re-read and re-hash of every file,
bypassing the metadata fast path entirely (for example, as a nightly integrity
pass).

### `watch`

```sh
reposearch watch
```

Watches every registered repository and incrementally updates the index.
Changes are batched with a ~50 ms quiet window and a ~150 ms maximum flush
delay. `watch` handles:

- edits (always re-read, re-hashed, and republished),
- deletes and renames (old rows and descendants are removed; a rename is
  delete-old + add-new),
- newly created files and recursively created directories,
- exclusion transitions (a file that becomes ignored, secret, binary,
  non-UTF-8, oversized, or content-secret has its rows pruned), and
- watcher overflow (a full rescan of every registered repository) and
  `.gitignore` changes (an incremental reconcile of that repository).

`SIGINT`/`SIGTERM` drains the current batch, checkpoints the WAL, and releases
the writer lock cleanly.

### `status`

```sh
reposearch status [--json]
```

Reports database and WAL sizes, schema version, and per-repository file/chunk
counts, last index time, and last index status. The `--json` form is the stable
machine-readable schema used by the MCP `index_status` tool.

### `search`

```sh
reposearch search <query> [options]
```

| Option | Default | Description |
| --- | --- | --- |
| `--mode fts\|literal\|regex` | `fts` | Search mode. |
| `--repo <name-or-path>` | all | Restrict to one registered repository. |
| `--path <glob>` | all | Restrict repository-relative paths (for example `src/**`). |
| `--ext <ext>` | all | Restrict by extension, without the leading dot (`rs`, `json`). |
| `--limit <1..=500>` | `20` | Maximum match occurrences. |
| `--context <0..=20>` | `0` | Context lines before and after each hit. |
| `-i`, `--ignore-case` | off | Fold case for literal/regex modes. |
| `--case-sensitive` | on | Force case-sensitive literal/regex matching. |
| `--json` | off | Emit the stable JSON result schema. |
| `--allow-broad` | off | Raise the bounded fallback scan budget 8x for this query. |

Exit codes:

- `0` — success, including zero hits.
- `2` — invalid query or arguments (bad regex, bad glob, out-of-range limit or
  context, inverted snippet range).
- `1` — runtime, I/O, jail, or database error.

#### Search modes

**`fts` (default)** uses SQLite FTS5 over chunk content. Keywords, quoted
phrases, prefixes (`foo*`), and boolean expressions (`alpha AND beta`,
`alpha NOT beta`) follow FTS5 syntax. Token matching is case-insensitive and
diacritic-sensitive (`unicode61 remove_diacritics 0`).

**`literal`** is an exact substring search. It is case-sensitive by default;
`-i`/`--ignore-case` folds case. Literals of three or more Unicode scalars use
the trigram index as a candidate filter and are verified exactly in Rust.
Short literals (1–2 characters) and other broad cases use a bounded scan.

**`regex`** uses Rust `regex` syntax and is case-sensitive by default;
`-i`/`--ignore-case` folds case. The search uses a provably required literal
extracted from the regex to prefilter candidates when possible. Regexes without
a sound required literal use the bounded scan path. Regex size and DFA limits
are 10 MiB each; malformed or oversized patterns return a structured error
rather than panicking.

#### Broad queries and truncation

Short literals and literal-free regexes can be expensive to answer exactly.
They use a bounded fallback scan instead:

- Default budget: `max_fallback_scan_bytes` (128 MiB).
- `--allow-broad` multiplies the budget by 8 (1 GiB by default) for one query.
- If the budget is exhausted before the filtered corpus is fully scanned, the
  result is marked `"truncated": true` and a human-readable warning is emitted.
  A truncated result is never presented as complete.

The same `truncated` flag governs the lossless per-file reassembly used for
queries or regex matches that can span more than the chunk overlap window
(8 lines or 4,096 bytes).

#### Chunk boundaries

Files are split into overlapping chunks of at most 100 primary lines / 32 KiB
plus an 8-line / 4 KiB overlap tail. Matches are mapped back to exact global
byte offsets and deduplicated so each occurrence is returned once. A match that
crosses a chunk boundary within the overlap window is found directly; longer
matches use lossless primary-byte reassembly of each candidate file.

#### Output

Human output is a table by default, or numbered blocks with `--context`. JSON
output has this shape:

```json
{
  "query": "needle",
  "mode": "fts",
  "hits": [
    {
      "repo": "project-a",
      "path": "src/lib.rs",
      "ext": "rs",
      "line": 42,
      "end_line": 42,
      "column": 9,
      "byte_offset": 1234,
      "match_bytes": 6,
      "score": -1.2345,
      "snippet": "context line before\nneedle\ncontext line after",
      "snippet_start_line": 40,
      "snippet_truncated": false
    }
  ],
  "truncated": false,
  "warning": "optional warning"
}
```

`line` and `column` are 1-based; `byte_offset` is a 0-based global file offset;
`score` is the FTS5 `bm25()` score (lower is better) and `0.0` for
literal/regex. If a live snippet cannot be produced, the hit still appears with
a stable `snippet_error` code (for example `secret_excluded`,
`file_too_large`, or `non_utf8`).

## Configuration

`init` writes `~/.local/share/reposearch/config.toml`. Every field is optional
when editing by hand because the defaults below apply, but unknown fields are
rejected so typos fail fast.

```toml
# Maximum file size accepted by indexing and snippet reads.
max_file_size_bytes = 1048576

# Chunk shape: primary stride and overlap tail.
chunk_lines = 100
chunk_max_bytes = 32768
chunk_overlap_lines = 8
chunk_overlap_bytes = 4096

# Bounded fallback scan budget for short literals / literal-free regexes.
max_fallback_scan_bytes = 134217728

# Snippet clamps.
max_snippet_lines = 200
max_snippet_bytes = 65536

# Additive user policy. These can only exclude more, never re-include a
# mandatory secret path.
extra_ignore_globs = []
extra_secret_globs = []

# Indexer parallelism.
indexer_threads = 1
```

Zero values are invalid. `chunk_overlap_lines` must be less than `chunk_lines`,
and `chunk_overlap_bytes` must not exceed `chunk_max_bytes`.

## Security model

### Path jail and symlinks

All indexing reads and all live snippet reads go through the same jailed
filesystem layer:

- Repository roots are reopened from `/` with atomic no-follow traversal and
  verified against the `(st_dev, st_ino)` identity captured at `add` time.
- Relative paths are rejected up front if they are empty, absolute, contain NUL
  bytes, or contain `.`/`..` components.
- Every intermediate directory component and the final file component are
  opened with `O_NOFOLLOW` (`openat2` with `RESOLVE_NO_SYMLINKS` on Linux where
  available).
- The opened descriptor is `fstat`'d; anything that is not a regular file
  (FIFO, socket, device, directory) is closed without reading.
- A registered root or ancestor replaced by a symlink or a different directory
  is rejected with a root-replacement error; previously verified descriptors
  remain pinned to the original inode.

If a file grows past `max_file_size_bytes` during a read, it is rejected rather
than partially returned.

### Excluded paths

The following directories are always excluded, case-insensitively, regardless
of `.gitignore`:

```text
.git  target  node_modules  vendor  .venv  dist  build
```

The following secret/sensitive basenames are always excluded,
case-insensitively, even if a `.gitignore` negation tries to re-include them:

```text
.env  .env.*  *.pem  *.key  id_rsa*  id_ed25519*  id_ecdsa*
auth.json  credentials*  .netrc  .npmrc  .pgpass
*.p12  *.pfx  *.jks  *.ppk  kubeconfig*
```

`extra_secret_globs` and `extra_ignore_globs` are additive. `.gitignore` files
are honored in nested directories even when the parent directory is not a Git
repository.

### Content secret patterns (best effort)

In addition to path exclusions, the **entire decoded UTF-8 file** is scanned
before indexing and again before any live snippet is returned. A match excludes
the whole file (and prunes any previously indexed rows).

High-confidence patterns include:

- AWS access key IDs: `AKIA...`, `ASIA...`
- PEM private-key headers: `-----BEGIN ... PRIVATE KEY-----`
- GitHub tokens: `ghp_...`, `gho_...`, `ghu_...`, `ghs_...`, `ghr_...`,
  `github_pat_...`
- OpenAI/Anthropic keys: `sk-...`, `sk-proj-...`, `sk-ant-...`
- Google API keys: `AIza...`
- Slack tokens: `xoxb-...`, `xoxa-...`, `xoxp-...`, `xoxr-...`, `xoxs-...`
- Stripe live keys: `sk_live_...`
- Quoted or unquoted assignments of at least 16 characters to
  `api_key`, `access_token`, `auth_token`, `client_secret`, `secret_key`,
  `secret`, `token`, `password`, or `passwd`
  (placeholders containing `example`, `changeme`, or `xxxx` are ignored)

This is a deliberately high-confidence, best-effort v1 scope. Arbitrarily
obfuscated, base64-encoded, split, or custom-format credentials are **not**
guaranteed to be detected; use a dedicated DLP/entropy scanner if you need
that guarantee. Files excluded by the content scan return zero bytes through
MCP; the error code is `secret_excluded`.

### Live snippet semantics

`get_file_snippet` (and the snippet attached to CLI search hits) always reads
the **current on-disk file**, not the indexed snapshot:

- The live file is opened through the jail and read with a hard size cap.
- Both the path policy and the whole-file content-secret scan are re-applied
  before any bytes are returned. A credential added seconds ago is rejected
  even before the next `index` or `watch` pass.
- The response reports `requested_mtime_ns` (the indexed mtime, if any) and
  `current_mtime_ns` (freshly observed), with `stale: true` when they differ.
- Out-of-bounds line ranges are clamped to the file with a truncation note;
  inverted ranges and line `0` are argument errors.
- `max_snippet_lines` and `max_snippet_bytes` truncate with a note rather than
  failing.

Because snippets are live, snippet text can differ from what a search matched
until the next index/watch pass; the `stale` flag makes that explicit.

## Hashing and freshness

`reposearch index` uses a metadata fast path and skips a file only when **all**
of these match the last indexed record:

- `mtime_ns` (modification time),
- `ctime_ns` (metadata-change time), and
- `size_bytes`.

`ctime` is maintained by the kernel and is advanced by writes even when a tool
deliberately backdates `mtime`, so an ordinary edit-and-backdate-mtime workflow
is detected without a full rehash. The residual gap is narrow but real: a file
edited while both `mtime` and the system clock were rolled back so the kernel
also recorded an old `ctime` is only caught by `reposearch index
--verify-hashes`. Run that periodically if you need a stronger guarantee.

`reposearch watch` is different: it is told exactly which paths changed by the
OS, so it **always** re-stats, re-reads, and re-hashes notified files. It never
uses the metadata fast path and therefore has no corresponding staleness gap.

## Writer locking and concurrency

Writers are serialized across processes with an advisory lock at
`<data-dir>/index.lock`:

- `init`, `add`, `remove`, and `index` acquire the lock at process startup and
  hold it until exit.
- `watch` acquires the lock **once at startup and holds it for its entire
  lifetime**; it is not released and reacquired between debounce bursts.
- A second writer (`index`, `add`, `remove`, or another `watch`) started while a
  writer is active fails immediately with a clear "another reposearch write is
  in progress" error.
- `search` and `mcp` never acquire the writer lock. They open SQLite read-only
  with `PRAGMA query_only=ON` and rely on WAL snapshot isolation, so readers
  continue during writes.
- `SIGKILL` cannot corrupt the database; SQLite WAL recovery and the OS flock
  release let the next writer proceed without manual cleanup.

## MCP server

`reposearch mcp` speaks newline-delimited JSON-RPC 2.0 over stdin/stdout:

- One JSON object per input line, one response per output line.
- stdout carries protocol frames only; all diagnostics go to stderr.
- Maximum inbound frame: 1 MiB. Oversized frames receive a structured error and
  the server keeps serving.
- Supported MCP protocol revisions: `2024-11-05`, `2025-03-26`, and
  `2025-06-18` (the server falls back to `2025-06-18` for unknown requests).
- Implements `initialize`, `notifications/initialized` (no response), `ping`,
  `tools/list`, and `tools/call`.

Each request opens a fresh read-only database connection. If the database is
deleted or replaced mid-session, subsequent tool calls return a structured
error instead of crashing the server.

### Tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `list_repos` | none | `{ "repos": [...] }` with name, canonical root, counts, last index time/status. |
| `index_status` | none | DB path/size, WAL size, schema version, per-repo status and counts. |
| `search_code` | `query` (required), `mode`, `repo`, `path`, `ext`, `limit`, `context`, `ignore_case`, `allow_broad` | Same stable JSON schema as `reposearch search --json`, including live snippets. |
| `get_file_snippet` | `repo`, `path`, `start_line`, `end_line` (all required) | Live file range, line numbers, `stale`, `truncated`, `note`, and mtime fields. |

Tool-level failures are returned as `isError: true` results whose text is JSON:

```json
{"error":{"code":"secret_excluded","message":"..."}}
```

They are not protocol errors, raw filesystem errors, or panics. Unknown tools
and invalid `tools/call` envelopes are JSON-RPC errors.

### Client configuration

Use an absolute path for the binary if the client does not inherit your shell
`PATH` (common with GUI apps), for example
`/Users/you/.cargo/bin/reposearch`. If you use a non-default data directory, keep
the `--data-dir` argument in the snippets below.

#### OpenCode

Project or global `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "reposearch": {
      "type": "local",
      "command": ["reposearch", "mcp"],
      "enabled": true
    }
  }
}
```

With a custom data directory:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "reposearch": {
      "type": "local",
      "command": [
        "reposearch",
        "mcp",
        "--data-dir",
        "/Users/you/.local/share/reposearch"
      ],
      "enabled": true
    }
  }
}
```

#### Claude Code

Add it from the CLI:

```sh
claude mcp add --transport stdio reposearch -- reposearch mcp
```

Or add a project `.mcp.json`:

```json
{
  "mcpServers": {
    "reposearch": {
      "type": "stdio",
      "command": "reposearch",
      "args": ["mcp"]
    }
  }
}
```

#### Codex

`~/.codex/config.toml`:

```toml
[mcp_servers.reposearch]
command = "reposearch"
args = ["mcp"]
```

With a custom data directory:

```toml
[mcp_servers.reposearch]
command = "reposearch"
args = ["mcp", "--data-dir", "/Users/you/.local/share/reposearch"]
```

#### Antigravity

Use the MCP settings UI, or the MCP config file for your Antigravity version
(commonly `~/.gemini/antigravity/mcp_config.json`):

```json
{
  "mcpServers": {
    "reposearch": {
      "command": "reposearch",
      "args": ["mcp"]
    }
  }
}
```

### Handshake smoke test

The following scripted session verifies that stdout contains only JSON-RPC:

```sh
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke-test","version":"1.0"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| reposearch mcp
```

Expected stdout is exactly two JSON lines: the `initialize` result and the
`tools/list` result. The `notifications/initialized` line produces no response.
To validate every line as JSON:

```sh
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke-test","version":"1.0"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
| reposearch mcp | jq -c .
```

## End-to-end example

This walkthrough uses a temporary data directory and two small repositories.

```sh
export REPOSEARCH_DATA_DIR="$(mktemp -d)/reposearch-data"
WORK="$(mktemp -d)"
mkdir -p "$WORK/alpha/src" "$WORK/beta/docs"

printf 'fn alpha_needle() {}\n' > "$WORK/alpha/src/lib.rs"
printf 'The beta needle is documented here.\n' > "$WORK/beta/docs/guide.md"
printf 'NOT_INDEXED=1\n' > "$WORK/alpha/.env"
printf 'target/\n' > "$WORK/alpha/.gitignore"

reposearch init
reposearch add "$WORK/alpha" --name alpha
reposearch add "$WORK/beta" --name beta
reposearch index
reposearch status --json

reposearch search "needle"
reposearch search "needle" --mode literal --repo beta
reposearch search 'alpha_\w+' --mode regex --ext rs --json
```

Expected behavior:

- `status --json` reports two repositories with non-zero file and chunk counts.
- The FTS and literal searches find both files; the repo filter finds only
  `beta`.
- The regex search finds `alpha_needle` in `alpha/src/lib.rs`.
- `.env` is absent from every result, and `target/` is ignored.

Then start the MCP server against the same data directory and run the handshake
above with `--data-dir "$REPOSEARCH_DATA_DIR"`.

## Performance

The benchmark harness generates its own deterministic seeded corpus and checks
both timing and correctness (golden hit counts, zero secret-sentinel leakage,
and `PRAGMA integrity_check`).

```sh
# Full CI gate (W1 corpus).
cargo run --release --bin reposearch_bench -- --verify-budgets

# A single scenario.
cargo run --release --bin reposearch_bench -- --scenario search-fts --corpus w1
cargo run --release --bin reposearch_bench -- --scenario cold-index --corpus w1
cargo run --release --bin reposearch_bench -- --scenario storage --corpus w1
```

Budgets enforced by the harness include:

| Scenario | Budget |
| --- | --- |
| Cold indexing (W1) | p50 >= 1,500 files/s, p95 >= 1,000 files/s, peak RSS <= 256 MiB |
| RSS at 10x corpus (W3) | peak RSS <= 256 MiB |
| Incremental `index` | p50 <= 100 ms, p95 <= 250 ms, p99 <= 500 ms |
| `watch` edit-to-searchable | p50 <= 150 ms, p95 <= 250 ms, p99 <= 750 ms |
| FTS search | p50 <= 3 ms warm / <= 6 ms cold CLI, p95 <= 15 ms, p99 <= 30 ms |
| Literal search | p50 <= 5 ms, p95 <= 15 ms, p99 <= 40 ms |
| Sound-literal regex | p95 <= 20 ms |
| Storage overhead | `index.db` <= 3.0x indexed UTF-8 source bytes, idle WAL <= 4 MiB |
| Concurrent reader/writer | reader p95 <= 25 ms, zero `SQLITE_BUSY` |
| WAL soak | peak WAL <= 16 MiB, <= 4 MiB after passive checkpoint |

Each measurement runs three times and CI fails only when at least two runs
exceed a budget.

## GUI (`reposearch-gui`)

`reposearch-gui` is a native desktop browser for the same offline index. It is
a thin owned `eframe`/`egui` shell over the headless `reposearch-gui-core`
crate; the GUI shell never opens a network socket or reads repository content
directly. User-initiated Add/Remove/Reindex actions reuse the CLI's
writer-lock-protected library path rather than writing the index themselves.
The CLI remains fully usable alongside it (including an external
`reposearch watch`).

### Build and launch

```sh
# Build the native shell (release profile).
cargo build --release --locked -p reposearch-gui

# Launch against an existing data directory.
target/release/reposearch-gui --data-dir ~/.local/share/reposearch

# Launch with the built-in interactive guided walkthrough.
target/release/reposearch-gui --tour

# Machine-readable cold-start diagnostic (PS-12): print startup-to-first-frame
# milliseconds and exit after one frame.
target/release/reposearch-gui --exit-after-first-frame \
    --data-dir ~/.local/share/reposearch
```

`--data-dir` defaults exactly like the CLI: the flag, then
`REPOSEARCH_DATA_DIR`, then the platform data directory. An initialized data
directory is required for search; an uninitialized or missing index renders an
actionable "run `reposearch init`" banner instead of crashing.

### Views, shortcuts, and themes

| Surface | What it shows |
| --- | --- |
| **Split** | Treemap heatmap, virtualized match list, and live verified code preview with minimap. |
| **Tree** | Pan/zoom branching-tree canvas (`Workspace -> Repo -> Dir -> File -> Symbols`) with a radar minimap and best-effort reference arcs. |
| **Map** | Full treemap heatmap for repository/directory/file weight exploration. |

Shortcuts use the platform command modifier (`⌘` on macOS, `Ctrl` on Linux):

| Shortcut | Action |
| --- | --- |
| `⌘K` / `Ctrl-K` | Focus the query field. |
| `⌘1` / `Ctrl-1` | Split view. |
| `⌘2` / `Ctrl-2` | Tree canvas view. |
| `⌘M` / `Ctrl-M` | Map (treemap) view. |

Only modified shortcuts are intercepted, so ordinary typing in a text field is
never stolen. Treemap tiles, tree nodes, and the match list are keyboard and
pointer navigable; the preview scrolls to the match and shows the enclosing
lexical symbol when one is available.

Themes are **Obsidian** (default dark), **Light**, and **System** (follow the
OS). The theme toggle cycles them. Preferences persist in `<data-dir>/gui.toml`;
that schema deliberately has no field for query text, snippets, source content,
or absolute paths, and is validated at load time. A malformed `gui.toml` is
preserved as `gui.toml.bak` before defaults are used.

### Offline, read-only, and jailed security architecture

- **No network, telemetry, crash reporting, or auto-updater.** The dependency
  graph is audited by `scripts/check_no_network_deps.sh`; the GUI is also
  proven absent from the CLI's graph.
- **Read-only SQLite profile.** The GUI opens the index with
  `Db::open_ro_gui` (`query_only=ON`, `mmap_size=0`, 8 MiB cache, 50 ms busy
  timeout), so browsing stays far inside the idle-RSS target and never takes
  the writer lock.
- **Zero filesystem I/O on the UI/render thread.** Every preview, match-row
  snippet, symbol, highlight, minimap, and reference-arc endpoint is hydrated
  by the dedicated background `LiveFileWorker` through `LiveFileService`.
  Results return as `Arc<HydratedFile>` values into a bounded UI
  `HydrationMap` (128 entries / 8 MiB default), with zero-byte jailed
  revalidation on cache hits. A static CI audit
  (`scripts/check_no_raw_fs_reads.sh`) rejects unallowlisted raw file reads in
  GUI crate sources.
- **Identity-pinned jail.** Repository roots are reopened from `/` and checked
  against the persisted `(st_dev, st_ino)`; every intermediate component and
  the target are opened `O_NOFOLLOW`. Symlink swaps, ancestor replacement,
  FIFOs, devices, traversal, and root replacement are rejected without reading
  bytes.
- **Secret-aware live reads.** The whole live file is re-scanned for
  high-confidence credential patterns before any byte is displayed, and the
  full resident buffer is additionally NUL-scanned (not just a bounded prefix),
  so a binary rewrite after the sniff window is still rejected. A blocked file
  evicts every cached text/symbol/highlight/minimap artifact for that
  `file_id` and renders a structured blocked state with zero leaked content.
- **Configuration revocation.** Editing `config.toml` bumps a configuration
  generation; the freshness monitor purges the worker caches and the UI map,
  and `extra_ignore_globs` / `extra_secret_globs` / `max_file_size_bytes`
  changes apply on the next hydration without a restart.
- **Writer actions never block browsing.** Add/Remove/Reindex use the existing
  non-blocking `WriterLock::try_acquire`; contention surfaces a dismissible
  toast while read-only search continues.
- **Editor handoff is argv-only.** `Open in Editor` re-validates the jailed
  target and whole-file content immediately before spawning, rejects control
  characters and leading `-`/`+` basenames, and never uses a shell. `$EDITOR`
  is accepted only as a single bare executable token.

### Automated headless CI gates

Run the complete GUI gate with:

```sh
scripts/check_gui_budgets.sh
```

That script runs the three static audits (`check_no_network_deps.sh`,
`check_unsafe_forbid.sh`, `check_no_raw_fs_reads.sh`), the headless benchmark
harness, and the PS-09 CLI gate. Timing scenarios use three trials and fail
only when at least two trials exceed budget; any correctness or security
violation fails immediately.

| Gate | Automated headless check |
| --- | --- |
| PS-01 | Keystroke end-to-end: FTS/literal/sound-regex search + 500-hit aggregation + treemap + branching tree, including exact 500-hit / 501-hit boundaries and a 0-hit negative control. |
| PS-02 | Pure treemap + branching-tree layout on W1-GUI and W1-FLAT, plus 10,000-query point hit-testing. |
| PS-03 | W3-CATALOG (100,000 rows): catalog build time, heap bound, and 500-hit overlay independence from corpus size. |
| PS-04 | Typing latency: reducer p95, stale generation/epoch rejection, bounded(1) latest-wins invariant, and final-generation execution. |
| PS-05 | Live preview: 50 KiB verified loads, symbols/highlights/minimap, jailed zero-byte cache hits, 25-row async hydration, worker-thread assertion, and negative-control counters for secret scan, full-buffer NUL scan, and `O_NOFOLLOW` traversal. |
| PS-06 | Bounded reference arcs with a hard ≤ 32-arc assertion. |
| PS-07 | Freshness polling: unchanged probe p95, concurrent writer with zero `SQLITE_BUSY`, zero probe interrupts, and observed `PRAGMA data_version` refresh. |
| PS-08 | Headless frustum-culling proxy: 300-frame pan/zoom with matched-only ON and OFF, ≤ 800 primitives/frame, p95 cull CPU ≤ 0.5 ms. |
| PS-09 | Existing `reposearch_bench --verify-budgets` gates, `SearchResponse`/CLI compatibility tests, and stripped `target/release/reposearch` ≤ 6,291,456 bytes. |
| PS-14 | UI `HydrationMap` growth: 5,000+ distinct `file_id`s stay under entry/byte caps with zero monotonic growth trend. |

The harness itself can be run directly:

```sh
cargo run --release --locked -p reposearch-gui-core \
    --bin reposearch_gui_bench -- --scenario all --verify-budgets
cargo run --release --locked -p reposearch-gui-core \
    --bin reposearch_gui_bench -- --scenario live-preview --verify-budgets
```

Every run emits PS-13 metadata (OS, architecture, `glow` renderer, Rust
version, release/debug profile, corpus hash, and warm/cold cache state) so a
regression can be attributed to the environment rather than guessed at.

### Manual / hardware-gated checks (not CI-enforced)

The following targets require a real GPU window and a real desktop session.
They are **documented manual checks and are explicitly not claimed as
CI-enforced** by this repository's headless harness:

| Gate | Target | Why it is manual |
| --- | --- | --- |
| PS-10 | Real GPU frame time: p95 ≤ 8.33 ms (120 Hz) / ≤ 16.67 ms (60 Hz) during 5 s of continuous pan/zoom/hover on macOS (Apple Silicon + `glow`/OpenGL) and Linux (X11 and Wayland). | Requires a real display, GPU driver, and compositor. PS-08 is only a CPU-side proxy and does not substitute for a frame-time measurement. |
| PS-11 | Idle full-process RSS ≤ 96 MiB (target 40–64 MiB) after loading W1-GUI and idling 30 s. | Requires the real `glow`/windowing process; measure with `ri_phys_footprint` on macOS or `/proc/self/status VmRSS` on Linux. The headless core footprint is a partial proxy only. |
| PS-12 | Cold startup to first interactive frame ≤ 250 ms against a warm indexed data directory. | Requires real GPU/windowing initialization. Use `--exit-after-first-frame` for the in-process timestamp and an external wall-clock wrapper such as `hyperfine` for exec-to-main time. |

Do not report PS-10/PS-11/PS-12 as green based on the headless suite; record
the machine, display mode, driver, and measured values when running them
manually.

### Editor-launch TOCTOU asymmetry (Linux vs macOS)

Inside `reposearch-gui`, every preview/symbol/minimap/reference-arc byte is
read from the verified `O_NOFOLLOW` descriptor path, so there is no
pathname-reopen TOCTOU. The user-initiated **Open in Editor** handoff is
different: external editors (`code`, `cursor`, `zed`, `$EDITOR`) need a real
on-disk pathname for saves, language detection, and forwarding to an existing
editor daemon, and POSIX provides no portable way to hand an `O_NOFOLLOW`
descriptor to an unmodified editor.

`EditorLauncher` therefore enforces the same strongest-possible **pre-spawn**
contract on both Linux and macOS: pinned root identity, jailed target
resolution, path/extra-ignore policy, whole-file secret scan, full-buffer
NUL/binary check, control-character/colon/leading-`-`/`+` rejection, and a
final `(dev, ino)` re-check immediately before argv-only `Command::spawn`. If
the target is swapped, renamed, unlinked, or an ancestor becomes a symlink
before that final check, launch aborts and spawns zero processes (FT-56). A
concurrent same-UID process that mutates the pathname **after** `spawn()` but
before the external editor performs its own `open()` syscall is outside any
user-space launcher's OS trust boundary on both platforms. That residual risk
is accepted for v1 rather than falsely
claimed closed; the Linux `/proc/self/fd/{fd}` substitution is explicitly
rejected because it breaks across `O_CLOEXEC`, child PID resolution, parent fd
drop, and editor-daemon IPC.

## Troubleshooting

**"run `reposearch init` first" when searching or starting MCP**

The read-only commands require an existing `index.db`. Run `reposearch init`,
then `reposearch add` and `reposearch index`.

**"another reposearch write is in progress"**

A writer already holds `<data-dir>/index.lock`. Most often `reposearch watch` is
running. Stop it, or use `search`/`mcp` (which are read-only and do not take the
lock). A killed writer releases the OS flock automatically.

**No results after editing a file**

Run `reposearch index` or keep `reposearch watch` running. `index` detects
ordinary backdated-mtime edits via `ctime`; if you suspect the narrow
clock-rollback case, run `reposearch index --verify-hashes`.

**A search result has `snippet_error`**

The match was found in the index, but the live snippet could not be returned.
Common codes are `secret_excluded` (the file now contains a credential pattern
or is a secret path), `file_too_large`, `non_utf8`, or `jail` (the file or root
was replaced or is no longer safely reachable).

**A short literal or literal-free regex reports `truncated: true`**

The bounded scan budget was exhausted. Narrow the query with `--repo`,
`--ext`, or `--path`, or opt in to a larger one-query budget with
`--allow-broad`.

**An MCP client cannot find `reposearch`**

Use an absolute binary path in the client configuration, and pass an absolute
`--data-dir` if the client runs with a different `HOME`.

## Non-goals and limitations

- No semantic, vector, or embedding search.
- No remote repositories, cloud sync, or network calls.
- No write operations through MCP.
- No Windows support in v1.
- No AST, symbol, LSP, or language-aware parsing.
- No symlink following anywhere.
- No cross-rename history tracking: renames are delete + add.
- No multi-machine or network-shared SQLite.
- Content-secret detection is the high-confidence pattern set above, not
  exhaustive entropy/obfuscation scanning.

## Development

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --workspace --locked
scripts/check_no_network_deps.sh
scripts/check_unsafe_forbid.sh
scripts/check_no_raw_fs_reads.sh
scripts/check_budgets.sh
scripts/check_gui_budgets.sh
```

The offline dependency boundary is checked by `scripts/check_no_network_deps.sh`
against `Cargo.lock`; the test suite includes scripted MCP handshakes, crash
safety, jail/race tests, functional search fixtures, and the end-to-end GUI
security audit. `scripts/check_gui_budgets.sh` is the single GUI regression
gate: static audits, PS-01..PS-09, and PS-14. The real-GPU/hardware checks
(PS-10..PS-12) must be run and recorded manually as described above.

## License

MIT.
