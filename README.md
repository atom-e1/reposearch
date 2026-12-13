# reposearch

**Sub-millisecond, 100% offline code search across every repository on your machine.**

`reposearch` combines a **5.1 MiB** Rust CLI + read-only MCP stdio server (`reposearch`) with a **10.3 MiB** native GPU desktop browser (`reposearch-gui`) built on `eframe`/`glow` — zero Electron, zero WebView, zero cloud, zero network dependencies.

![Split View in Obsidian dark theme showing multi-repo treemap heatmap, virtualized match stream, and syntax-highlighted preview](docs/screenshots/split-view.png)

## Built for Speed & Tiny Footprint

Measured in `--release` on Apple Silicon against a deterministic **10,000-file / 40 MiB** multi-repo corpus (all automated gates verified via `scripts/check_gui_budgets.sh`):

| Metric | Measured | Why it matters |
| --- | ---: | --- |
| **Warm FTS5 search** | **0.08 ms** p50 · **0.37 ms** p95 | Instant results as fast as you type |
| **Literal / regex search** | **0.36 ms** / **0.48 ms** p50 | Trigram-prefiltered, zero full scans |
| **Full GUI keystroke pipeline** | **1.7–2.0 ms** p50 · **2.1–2.5 ms** p95 | Search + 500-hit overlay + treemap + tree layout |
| **100,000-file workspace catalog** | **19.7 ms** build · **7.2 MiB** heap | 500-hit overlay stays **0.16 ms** p95 |
| **Tree canvas frustum culling** | **0.21 ms** p95 · max **88** primitives | Smooth pan/zoom over 300-frame trajectories |
| **Cold GPU startup** (`--exit-after-first-frame`) | **108–133 ms** | Native binary startup (warm dyld cache) |
| **Concurrent search during indexing** | **0.21 ms** p95 · **0** `SQLITE_BUSY` | SQLite WAL read-only GUI profile |
| **Stripped native binaries** | **5.1 MiB** CLI · **10.3 MiB** GUI | Bundled SQLite + native GPU UI, zero runtime deps |

<sub>Headless CI gates (`PS-01`–`PS-09`, `PS-14`) are automated in `scripts/check_gui_budgets.sh`. Display-dependent targets (60–120 FPS real GPU frame time, idle process RSS, cold startup) are manual hardware checks — see [docs/REFERENCE.md](docs/REFERENCE.md#manual--hardware-gated-checks-not-ci-enforced).</sub>

## Visual Code Navigation (`reposearch-gui`)

### Branching Tree Canvas (`⌘2`)
Infinite dot-grid GPU pan/zoom canvas with glowing amber cubic Bezier hit paths, lazy symbol expansion, a viewport-clamped **Quick-Preview Popover**, glowing cyan same-name **Reference Arcs**, and a 1:1 draggable bottom-left **Radar Minimap**.

![Branching Tree Canvas showing glowing amber branches, expanded symbols, cyan reference arcs, quick preview popover, and radar minimap](docs/screenshots/tree-canvas.png)

### Full Map Heatmap (`⌘M`) & Light Theme + Regex Mode
Spot hit clusters across every repo in full-screen **Map View** (exact literal punctuation match `#![forbid(unsafe_code)]`), or switch to **Light** mode with Rust **Regex** search (`fn\s+zoom_\w+`).

| Full Map Heatmap (`⌘M` · Literal) | Light Theme (`⌘1` · Regex) |
| :---: | :---: |
| ![Full-screen squarified multi-repo treemap heatmap](docs/screenshots/map-view.png) | ![Light theme Split View running regex search with symbol badge and minimap](docs/screenshots/split-light.png) |

## What Sets It Apart

- **Three real search engines in one local DB:** SQLite FTS5 (`keyword`, `"phrase"`, `prefix*`, boolean), exact **Literal** substring, and **Regex** (Rust syntax) with per-repo, extension, and path-glob filters.
- **Native GPU UI, zero idle burn:** Built on `eframe`/`glow` with reactive on-demand repaints (0 idle repaints), Obsidian/Light/System themes, drag-and-drop folder intake, and an in-app **interactive guided tour** (`reposearch-gui --tour`).
- **AI-agent ready out of the box (`reposearch mcp`):** Read-only MCP stdio server (`list_repos`, `index_status`, `search_code`, `get_file_snippet`) for Claude Code, Codex, OpenCode, and Antigravity.
- **Zero `unsafe`, zero network:** `#![forbid(unsafe_code)]` across every authored crate root, bundled SQLite, and automated CI audits proving zero networking or telemetry crates in the dependency graph.
- **Security-first local file access:** Identity-pinned `O_NOFOLLOW` filesystem jail, whole-file credential/secret filtering on both index and live preview, full-buffer binary NUL rejection, zero UI-thread filesystem reads, and argv-only `$EDITOR` launching (never `sh -c`).

## Quick Start

### Install (macOS & Linux)

Download prebuilt macOS Apple Silicon binaries from **[Releases](https://github.com/atom-e1/reposearch/releases)**, or build from source with Rust:

```sh
git clone https://github.com/atom-e1/reposearch.git
cd reposearch
cargo install --path . --locked
cargo install --path crates/reposearch-gui --locked
```

### Index & Launch

```sh
reposearch init
reposearch add ~/projects/my-app
reposearch add ~/projects/another-repo
reposearch index

# Launch the native GPU GUI (or try the built-in interactive walkthrough!)
reposearch-gui
reposearch-gui --tour

# Or search directly from the terminal
reposearch search "open_repo_root"
reposearch search 'fn\s+zoom_\w+' --mode regex
```

### Connect to Coding Agents (MCP)

```sh
# Claude Code
claude mcp add --transport stdio reposearch -- reposearch mcp
```

Or point any MCP client (OpenCode, Codex, Antigravity) at `["reposearch", "mcp"]`. See [docs/REFERENCE.md](docs/REFERENCE.md#mcp-server) for exact client configs.

## GUI Shortcuts

| Shortcut | Action |
| --- | --- |
| `⌘K` / `Ctrl-K` | Focus search bar |
| `⌘1` / `Ctrl-1` | Split view (treemap + matches + live preview) |
| `⌘2` / `Ctrl-2` | Branching Tree canvas (pan/zoom + radar minimap + reference arcs) |
| `⌘M` / `Ctrl-M` | Full-screen Map heatmap |
| `↑` / `↓` or `j` / `k` | Navigate matches |

## Documentation & Verification

- **Full technical reference** (all CLI flags, `config.toml`/`gui.toml`, MCP tool schemas, security invariants, performance gates, troubleshooting): **[docs/REFERENCE.md](docs/REFERENCE.md)**
- **Verify locally** (551 workspace tests + static security audits + full benchmark suite):
  ```sh
  cargo test --workspace --locked
  scripts/check_gui_budgets.sh
  ```

## License

[MIT](LICENSE)
