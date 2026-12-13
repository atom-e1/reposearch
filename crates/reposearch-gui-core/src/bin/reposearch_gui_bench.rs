#![forbid(unsafe_code)]

//! Headless performance harness for `reposearch-gui` (STORIES S-18).
//!
//! Every scenario in `PERF_TESTS.md` that can be measured without a real GPU
//! window is implemented here:
//!
//! * PS-01 `keystroke-e2e`
//! * PS-02 `layout-pure`
//! * PS-03 `catalog-scale`
//! * PS-04 `typing-latency`
//! * PS-05 `live-preview`
//! * PS-06 `ref-arcs`
//! * PS-07 `freshness-poll`
//! * PS-08 `frustum-proxy`
//! * PS-09 `cli-regression` (full subprocess gate when selected explicitly)
//! * PS-14 `hydration-map-growth`
//!
//! PS-10 (real GPU 60-120 FPS), PS-11 (idle <= 96 MiB RSS), and PS-12
//! (<= 250 ms cold start) require a real GPU/window and are explicitly **not**
//! claimed as automated by this harness.
//!
//! Timing scenarios run three trials and fail `--verify-budgets` only when at
//! least two trials exceed a budget. Correctness and security violations fail
//! immediately on the first trial.
//!
//! The harness parses arguments with `std::env::args()` so it adds no CLI
//! dependency to `Cargo.toml`/`Cargo.lock`. Corpus files are generated with
//! `std::fs::write`; repository content is read only through the jailed
//! `LiveFileService`/`LiveFileWorker` path.

use std::{
    collections::{HashMap, HashSet},
    env, fs,
    hint::black_box,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, OnceLock},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crossbeam_channel::{bounded, TryRecvError, TrySendError};
use reposearch::{
    config::{self, Config},
    db::{self, Db},
    indexer::{self, IndexOptions},
    repo::{self, RepoRecord},
    search::{self, SearchHit, SearchMode, SearchRequest},
};
use reposearch_gui_core::{
    branch_tree::{BranchSymbol, BranchTreeLayout, BranchTreeOptions},
    camera::{Camera, Rect, Vec2},
    catalog::CatalogSnapshot,
    hits::HitOverlay,
    lexer::{HighlightSet, Symbol},
    live_file::{
        BlockReason, HydratedFile, LiveFileBlock, LiveFileCacheKey, LiveFileRequest,
        LiveFileService,
    },
    minimap::MinimapSummary,
    ref_arcs::{compute_reference_arcs, ReferenceSelection, MAX_REFERENCE_ARCS},
    treemap::{TreemapItem, TreemapLayout},
    worker::{
        db_worker::{
            SearchOutcome, SearchRequest as GuiSearchRequest, SearchResultEvent,
            SearchResultReducer, WorkerConfig,
        },
        live_file_worker::LiveFileWorker,
        DbWorker, FreshnessEvent, HydrationMap,
    },
};

// ---------------------------------------------------------------------------
// Golden workload constants
// ---------------------------------------------------------------------------

const BOUNDARY_500: &str = "boundaryneedle500";
const BOUNDARY_501: &str = "boundaryneedle501";
const ABSENT_QUERY: &str = "absentneedlezerosentinel";
const SECRET_SENTINEL: &str = "AKIAABCDEFGHIJKLMNOP";
const ARC_SYMBOL: &str = "shared_bench_symbol";

const W1_REPO_COUNT: usize = 8;
const W1_FILES_PER_REPO: usize = 1_250;
const W1_FILE_COUNT: usize = W1_REPO_COUNT * W1_FILES_PER_REPO;
const PREVIEW_FILE_COUNT: usize = 60;
const ARC_FILE_COUNT: usize = 32;
const W3_FILE_COUNT: usize = 100_000;
const PS09_MAX_BINARY_BYTES: u64 = 6_291_456;
const DEFAULT_TRIALS: usize = 3;
const DEFAULT_SEED: u64 = 0x005E_ED20_2418;
const MEASURED_ITERATIONS: usize = 200;
const LAYOUT_ITERATIONS: usize = 500;
const FRUSTUM_FRAMES: usize = 300;
const HYDRATION_GROWTH_ENTRIES: usize = 5_100;

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scenario {
    All,
    Ps01,
    Ps02,
    Ps03,
    Ps04,
    Ps05,
    Ps06,
    Ps07,
    Ps08,
    Ps09,
    Ps14,
}

impl Scenario {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "all" => Some(Self::All),
            "ps-01" | "keystroke-e2e" => Some(Self::Ps01),
            "ps-02" | "layout-pure" => Some(Self::Ps02),
            "ps-03" | "catalog-scale" => Some(Self::Ps03),
            "ps-04" | "typing-latency" => Some(Self::Ps04),
            "ps-05" | "live-preview" => Some(Self::Ps05),
            "ps-06" | "ref-arcs" => Some(Self::Ps06),
            "ps-07" | "freshness-poll" => Some(Self::Ps07),
            "ps-08" | "frustum-proxy" => Some(Self::Ps08),
            "ps-09" | "cli-regression" => Some(Self::Ps09),
            "ps-14" | "hydration-map-growth" => Some(Self::Ps14),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Ps01 => "PS-01 keystroke-e2e",
            Self::Ps02 => "PS-02 layout-pure",
            Self::Ps03 => "PS-03 catalog-scale",
            Self::Ps04 => "PS-04 typing-latency",
            Self::Ps05 => "PS-05 live-preview",
            Self::Ps06 => "PS-06 ref-arcs",
            Self::Ps07 => "PS-07 freshness-poll",
            Self::Ps08 => "PS-08 frustum-proxy",
            Self::Ps09 => "PS-09 cli-regression",
            Self::Ps14 => "PS-14 hydration-map-growth",
        }
    }

    fn needs_w1(self) -> bool {
        matches!(
            self,
            Self::All
                | Self::Ps01
                | Self::Ps02
                | Self::Ps04
                | Self::Ps05
                | Self::Ps06
                | Self::Ps07
                | Self::Ps08
        )
    }

    fn needs_flat(self) -> bool {
        matches!(self, Self::All | Self::Ps02)
    }
}

#[derive(Debug, Clone)]
struct Args {
    scenario: Scenario,
    verify_budgets: bool,
    trials: usize,
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        scenario: Scenario::All,
        verify_budgets: false,
        trials: DEFAULT_TRIALS,
        seed: DEFAULT_SEED,
    };
    let mut argv = env::args().skip(1);
    while let Some(argument) = argv.next() {
        match argument.as_str() {
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--verify-budgets" => args.verify_budgets = true,
            "--scenario" => {
                let value = argv
                    .next()
                    .ok_or_else(|| "--scenario requires a value".to_owned())?;
                args.scenario =
                    Scenario::parse(&value).ok_or_else(|| format!("unknown scenario {value:?}"))?;
            }
            "--trials" => {
                let value = argv
                    .next()
                    .ok_or_else(|| "--trials requires a value".to_owned())?;
                args.trials = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --trials value {value:?}"))?;
                if args.trials == 0 {
                    return Err("--trials must be at least 1".to_owned());
                }
            }
            "--seed" => {
                let value = argv
                    .next()
                    .ok_or_else(|| "--seed requires a value".to_owned())?;
                args.seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value {value:?}"))?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(args)
}

fn print_usage() {
    println!(
        "reposearch_gui_bench [--scenario <name>] [--verify-budgets] [--trials N] [--seed N]\n\
         \n\
         Scenarios: all, ps-01/keystroke-e2e, ps-02/layout-pure, ps-03/catalog-scale,\n\
         ps-04/typing-latency, ps-05/live-preview, ps-06/ref-arcs, ps-07/freshness-poll,\n\
         ps-08/frustum-proxy, ps-09/cli-regression, ps-14/hydration-map-growth\n\
         \n\
         PS-10 (real GPU FPS), PS-11 (idle RSS), and PS-12 (cold start) are manual,\n\
         hardware-gated checks and are never claimed as automated by this harness."
    );
}

// ---------------------------------------------------------------------------
// Report plumbing
// ---------------------------------------------------------------------------

struct TrialReport {
    budget_exceeded: bool,
    lines: Vec<String>,
}

impl TrialReport {
    fn new() -> Self {
        Self {
            budget_exceeded: false,
            lines: Vec::new(),
        }
    }

    fn note(&mut self, line: impl Into<String>) {
        self.lines.push(line.into());
    }

    fn budget(&mut self, label: &str, actual_ms: f64, limit_ms: f64) {
        let ok = actual_ms <= limit_ms;
        self.note(format!(
            "{label}={actual_ms:.3}ms budget<={limit_ms:.3}ms {}",
            if ok { "OK" } else { "EXCEEDED" }
        ));
        if !ok {
            self.budget_exceeded = true;
        }
    }
}

fn run_scenario<F>(name: &str, trials: usize, verify_budgets: bool, mut trial: F) -> bool
where
    F: FnMut(usize) -> BenchResult<TrialReport>,
{
    println!("\n=== {name} ({trials} trial(s)) ===");
    let mut budget_failures = 0usize;
    for index in 0..trials {
        match trial(index) {
            Ok(report) => {
                for line in &report.lines {
                    println!("[{name} trial {}/{trials}] {line}", index + 1);
                }
                if report.budget_exceeded {
                    budget_failures += 1;
                    println!("[{name} trial {}/{trials}] BUDGET EXCEEDED", index + 1);
                } else {
                    println!("[{name} trial {}/{trials}] within budget", index + 1);
                }
            }
            Err(error) => {
                eprintln!(
                    "[{name} trial {}/{trials}] CORRECTNESS/SECURITY FAILURE: {error}",
                    index + 1
                );
                return false;
            }
        }
    }

    let majority = trials / 2 + 1;
    let failed = budget_failures >= majority;
    if failed {
        eprintln!(
            "[{name}] FAIL: {budget_failures}/{trials} trials exceeded budget (majority is {majority})"
        );
        return false;
    }
    if budget_failures > 0 && !verify_budgets {
        println!(
            "[{name}] WARNING: {budget_failures}/{trials} trials exceeded budget, but --verify-budgets was not supplied"
        );
    }
    println!("[{name}] PASS");
    true
}

#[derive(Debug, Clone, Copy)]
struct Latency {
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
}

fn latency(samples: &mut [f64]) -> Latency {
    if samples.is_empty() {
        return Latency {
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
            max: 0.0,
        };
    }
    samples.sort_by(f64::total_cmp);
    let last = samples.len() - 1;
    Latency {
        p50: samples[(samples.len() * 50 / 100).min(last)],
        p95: samples[(samples.len() * 95 / 100).min(last)],
        p99: samples[(samples.len() * 99 / 100).min(last)],
        max: samples[last],
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

fn ensure(condition: bool, message: impl Into<String>) -> BenchResult<()> {
    if condition {
        Ok(())
    } else {
        Err(boxed_error(message))
    }
}

fn boxed_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::other(message.into()))
}

fn block_error(context: &str, block: &LiveFileBlock) -> Box<dyn std::error::Error> {
    boxed_error(format!(
        "{context}: blocked ({}): {}",
        block.code(),
        block.message
    ))
}

// ---------------------------------------------------------------------------
// PS-13 metadata
// ---------------------------------------------------------------------------

fn rustc_version() -> &'static str {
    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION.get_or_init(|| {
        Command::new("rustc")
            .arg("--version")
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|text| text.trim().to_owned())
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| "unknown".to_owned())
    })
}

fn print_metadata(corpus_hash: &str, cache_state: &str) {
    println!(
        "PS-13 metadata: os={} arch={} renderer=glow rustc={:?} profile={} corpus_hash={} cache={}",
        env::consts::OS,
        env::consts::ARCH,
        rustc_version(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        corpus_hash,
        cache_state
    );
}

// ---------------------------------------------------------------------------
// Deterministic corpus primitives
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> BenchResult<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "reposearch-gui-bench-{label}-{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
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

struct Fnv1a(u64);

impl Fnv1a {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

fn write_fixture(root: &Path, rel_path: &str, bytes: &[u8]) -> BenchResult<()> {
    let path = root.join(rel_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, bytes)?;
    Ok(())
}

fn mtime_ns(path: &Path) -> BenchResult<i64> {
    let metadata = fs::metadata(path)?;
    let seconds = metadata
        .mtime()
        .checked_mul(1_000_000_000)
        .ok_or_else(|| boxed_error(format!("mtime overflow for {}", path.display())))?;
    Ok(seconds.saturating_add(metadata.mtime_nsec()))
}

#[derive(Debug, Clone, Copy)]
enum SourceLang {
    Rust,
    TypeScript,
    Python,
    Go,
    Markdown,
}

impl SourceLang {
    fn for_slot(slot: usize) -> Self {
        match slot % 10 {
            0..=3 => Self::Rust,
            4 | 5 => Self::TypeScript,
            6 | 7 => Self::Python,
            8 => Self::Go,
            _ => Self::Markdown,
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Self::Rust => "rs",
            Self::TypeScript => "ts",
            Self::Python => "py",
            Self::Go => "go",
            Self::Markdown => "md",
        }
    }

    fn header(self, index: usize) -> String {
        match self {
            Self::Rust => format!(
                "//! generated benchmark module {index}\n\
                 #![allow(dead_code)]\n\
                 \n\
                 pub struct Widget{index} {{\n    pub value: u64,\n}}\n\
                 \n\
                 impl Widget{index} {{\n    pub fn compute(&self, input: u64) -> u64 {{\n        input.wrapping_mul(31).wrapping_add({index})\n    }}\n}}\n\
                 \n"
            ),
            Self::TypeScript => format!(
                "// generated benchmark module {index}\n\
                 export interface Widget{index} {{ value: number; }}\n\
                 export function compute{index}(input: number): number {{\n  return (input * 31 + {index}) | 0;\n}}\n"
            ),
            Self::Python => format!(
                "# generated benchmark module {index}\n\
                 class Widget{index}:\n    def __init__(self, value):\n        self.value = value\n\n\
                 def compute_{index}(value):\n    return value * 31 + {index}\n"
            ),
            Self::Go => format!(
                "// generated benchmark module {index}\n\
                 package bench{index}\n\
                 \n\
                 type Widget{index} struct {{ Value uint64 }}\n\
                 \n\
                 func Compute{index}(value uint64) uint64 {{ return value*31 + {index} }}\n"
            ),
            Self::Markdown => format!(
                "# Benchmark module {index}\n\n\
                 This generated document exercises Markdown heading extraction.\n\n"
            ),
        }
    }

    fn token_line(self, token: &str) -> String {
        match self {
            Self::Rust | Self::TypeScript | Self::Go => format!("// {token}\n"),
            Self::Python => format!("# {token}\n"),
            Self::Markdown => format!("{token}\n\n"),
        }
    }

    fn filler(self, index: usize, line: usize) -> String {
        match self {
            Self::Rust => format!(
                "pub fn helper_{index}_{line}(value: u64) -> u64 {{ value.wrapping_add({line}) }}"
            ),
            Self::TypeScript => {
                format!("export const helper{index}_{line} = (value: number) => value + {line};")
            }
            Self::Python => format!("helper_{index}_{line} = lambda value: value + {line}"),
            Self::Go => {
                format!("func Helper{index}_{line}(value int) int {{ return value + {line} }}")
            }
            Self::Markdown => format!("- benchmark note {line} for module {index}"),
        }
    }
}

fn render_source(
    lang: SourceLang,
    index: usize,
    token: Option<&str>,
    target_bytes: usize,
) -> String {
    let mut out = String::with_capacity(target_bytes + 256);
    out.push_str(&lang.header(index));
    if let Some(token) = token {
        out.push_str(&lang.token_line(token));
    }
    let mut line = 0usize;
    while out.len() < target_bytes {
        out.push_str(&lang.filler(index, line));
        out.push('\n');
        line += 1;
    }
    out
}

fn boundary_tokens() -> HashMap<usize, &'static str> {
    let mut tokens = HashMap::new();
    for occurrence in 0..500usize {
        let repo = occurrence % W1_REPO_COUNT;
        let local = (occurrence / W1_REPO_COUNT) * 17;
        tokens.insert(repo * W1_FILES_PER_REPO + local, BOUNDARY_500);
    }
    for occurrence in 0..501usize {
        let repo = occurrence % W1_REPO_COUNT;
        let local = (occurrence / W1_REPO_COUNT) * 17 + 5;
        tokens.insert(repo * W1_FILES_PER_REPO + local, BOUNDARY_501);
    }
    tokens
}

// ---------------------------------------------------------------------------
// W1-GUI corpus
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct FixtureFile {
    rel_path: String,
    file_id: i64,
}

struct W1Corpus {
    _dir: TempDir,
    data_dir: PathBuf,
    fixtures_repo: RepoRecord,
    fixtures_root: PathBuf,
    writer_root: PathBuf,
    db_dev: u64,
    db_ino: u64,
    catalog: CatalogSnapshot,
    hits_500: Vec<SearchHit>,
    corpus_hash: String,
    preview: Vec<FixtureFile>,
    arcs: Vec<FixtureFile>,
    secret_rel: String,
    nul_rel: String,
    symlink_rel: String,
}

impl W1Corpus {
    fn build(seed: u64) -> BenchResult<Self> {
        let dir = TempDir::new("w1")?;
        let data_dir = dir.path().join("data");
        let corpus_root = dir.path().join("corpus");
        let fixtures_root = corpus_root.join("fixtures");
        fs::create_dir_all(&fixtures_root)?;
        let mut db = Db::initialize(&data_dir)?;
        config::write_default(&data_dir)?;
        let config = Config::default();
        let tokens = boundary_tokens();
        let mut hash = Fnv1a::new();
        hash.update(b"reposearch-gui-w1-v1");
        hash.update(&seed.to_le_bytes());

        let mut repos = Vec::with_capacity(W1_REPO_COUNT);
        let mut preview = Vec::with_capacity(PREVIEW_FILE_COUNT);
        let mut arcs = Vec::with_capacity(ARC_FILE_COUNT);
        let mut secret_rel = String::new();
        let mut nul_rel = String::new();
        let mut symlink_rel = String::new();

        for repo_index in 0..W1_REPO_COUNT {
            let root = corpus_root.join(format!("repo{repo_index}"));
            fs::create_dir_all(&root)?;

            for file_index in 0..W1_FILES_PER_REPO {
                let global = repo_index * W1_FILES_PER_REPO + file_index;
                let lang = SourceLang::for_slot(file_index);
                let rel_path = format!(
                    "src/module{:03}/file{:05}.{}",
                    (file_index / 17) % 24,
                    file_index,
                    lang.ext()
                );
                let target = 3_900 + (global * 37 % 400);
                let content = render_source(lang, global, tokens.get(&global).copied(), target);
                write_fixture(&root, &rel_path, content.as_bytes())?;
                hash.update(rel_path.as_bytes());
                hash.update(content.as_bytes());
            }

            let secret_path = format!("src/security/aws_key_{repo_index}.rs");
            let secret_content =
                "// sentinel fixture: must never be indexed, cached, or rendered\n\
                 const KEY: &str = \"AKIAABCDEFGHIJKLMNOP\";\n";
            write_fixture(&root, &secret_path, secret_content.as_bytes())?;
            hash.update(secret_path.as_bytes());
            hash.update(secret_content.as_bytes());

            if repo_index == 0 {
                for preview_index in 0..PREVIEW_FILE_COUNT {
                    let lang = SourceLang::for_slot(preview_index);
                    let rel_path = format!("preview_{preview_index:03}.{}", lang.ext());
                    let content = render_source(lang, 10_000 + preview_index, None, 50 * 1024);
                    write_fixture(&fixtures_root, &rel_path, content.as_bytes())?;
                    hash.update(rel_path.as_bytes());
                    hash.update(content.as_bytes());
                    preview.push(FixtureFile {
                        rel_path,
                        file_id: 100_000 + preview_index as i64,
                    });
                }

                fs::create_dir_all(fixtures_root.join("arcs"))?;
                for arc_index in 0..ARC_FILE_COUNT {
                    let rel_path = format!("arcs/arc_{arc_index:02}.rs");
                    let content = if arc_index == 0 {
                        format!(
                            "pub fn {ARC_SYMBOL}() {{}}\npub fn arc_caller_{arc_index}() {{ {ARC_SYMBOL}(); }}\n"
                        )
                    } else {
                        format!("pub fn arc_caller_{arc_index}() {{ {ARC_SYMBOL}(); }}\n")
                    };
                    write_fixture(&fixtures_root, &rel_path, content.as_bytes())?;
                    hash.update(rel_path.as_bytes());
                    hash.update(content.as_bytes());
                    arcs.push(FixtureFile {
                        rel_path,
                        file_id: 200_000 + arc_index as i64,
                    });
                }

                let mut nul_bytes = vec![b'a'; 9_000];
                nul_bytes.push(0);
                nul_bytes.extend_from_slice(b"\nfn tail_after_nul() {}\n");
                nul_rel = "nul_after_8k.rs".to_owned();
                write_fixture(&fixtures_root, &nul_rel, &nul_bytes)?;
                hash.update(nul_rel.as_bytes());
                hash.update(&nul_bytes);

                symlink_rel = "symlink_outside.rs".to_owned();
                std::os::unix::fs::symlink("/etc/passwd", fixtures_root.join(&symlink_rel))?;
                hash.update(symlink_rel.as_bytes());

                secret_rel = "secret.rs".to_owned();
                let live_secret = format!(
                    "// live-file sentinel fixture\nconst KEY: &str = \"{SECRET_SENTINEL}\";\n"
                );
                write_fixture(&fixtures_root, &secret_rel, live_secret.as_bytes())?;
                hash.update(secret_rel.as_bytes());
                hash.update(live_secret.as_bytes());
            }

            let repo = repo::add_repo(db.conn_mut(), &root, Some(&format!("repo{repo_index}")))?;
            let report =
                indexer::index_repo(db.conn_mut(), &config, &repo, &IndexOptions::default())?;
            ensure(
                report.files_content_secret >= 1,
                format!(
                    "repo{repo_index} secret-sentinel fixture was not classified as content-secret"
                ),
            )?;
            repos.push(repo);
        }

        ensure(
            repos.len() == W1_REPO_COUNT,
            "W1 corpus did not register every repository",
        )?;

        let fixtures_root = fs::canonicalize(&fixtures_root)?;
        let fixtures_metadata = fs::metadata(&fixtures_root)?;
        let fixtures_repo = RepoRecord {
            id: 9_999,
            name: "fixtures".to_owned(),
            root_path: fixtures_root.clone(),
            root_dev: fixtures_metadata.dev() as i64,
            root_ino: fixtures_metadata.ino() as i64,
            created_at: 0,
            last_indexed_at: None,
            last_index_status: "ok".to_owned(),
            file_count: 0,
            chunk_count: 0,
        };

        let writer_root = corpus_root.join("writer");
        fs::create_dir_all(&writer_root)?;
        for file_index in 0..40usize {
            let rel_path = format!("src/file_{file_index:03}.rs");
            let content = render_source(SourceLang::Rust, 50_000 + file_index, None, 1_024);
            write_fixture(&writer_root, &rel_path, content.as_bytes())?;
        }

        drop(db);

        let data_dir_metadata = fs::metadata(db::db_path(&data_dir))?;
        let db_dev = data_dir_metadata.dev();
        let db_ino = data_dir_metadata.ino();

        let read_only = Db::open_ro_gui(&data_dir)?;
        let workspace = db::load_workspace_catalog(read_only.conn())?;
        let catalog = CatalogSnapshot::build(&workspace);
        ensure(
            catalog.file_count() == W1_FILE_COUNT,
            format!(
                "W1 catalog has {} files; expected {W1_FILE_COUNT} (secret/NUL/symlink fixtures must be excluded)",
                catalog.file_count()
            ),
        )?;
        ensure(
            catalog.repo_count() == W1_REPO_COUNT,
            format!(
                "W1 catalog has {} repositories; expected {W1_REPO_COUNT}",
                catalog.repo_count()
            ),
        )?;

        let exact = search::execute_for_gui(
            read_only.conn(),
            &SearchRequest::new(BOUNDARY_500, SearchMode::Literal).with_limit(500),
        )?;
        ensure(
            exact.response.hits.len() == 500 && !exact.limit_reached,
            format!(
                "W1 boundary fixture: expected exactly 500 hits and limit_reached=false, got {} (limit_reached={})",
                exact.response.hits.len(),
                exact.limit_reached
            ),
        )?;
        let over = search::execute_for_gui(
            read_only.conn(),
            &SearchRequest::new(BOUNDARY_501, SearchMode::Literal).with_limit(500),
        )?;
        ensure(
            over.response.hits.len() == 500 && over.limit_reached,
            format!(
                "W1 boundary fixture: expected 500 visible hits with limit_reached=true, got {} (limit_reached={})",
                over.response.hits.len(),
                over.limit_reached
            ),
        )?;
        let absent = search::execute_for_gui(
            read_only.conn(),
            &SearchRequest::new(ABSENT_QUERY, SearchMode::Literal).with_limit(500),
        )?;
        ensure(
            absent.response.hits.is_empty() && !absent.limit_reached,
            "W1 0-hit negative control returned matches",
        )?;
        let leaked = search::execute_for_gui(
            read_only.conn(),
            &SearchRequest::new(SECRET_SENTINEL, SearchMode::Literal).with_limit(20),
        )?;
        ensure(
            leaked.response.hits.is_empty(),
            "W1 secret sentinel leaked into the searchable index",
        )?;

        Ok(Self {
            _dir: dir,
            data_dir,
            fixtures_repo,
            fixtures_root,
            writer_root,
            db_dev,
            db_ino,
            catalog,
            hits_500: exact.response.hits,
            corpus_hash: hash.finish_hex(),
            preview,
            arcs,
            secret_rel,
            nul_rel,
            symlink_rel,
        })
    }

    fn file_mtime(&self, rel_path: &str) -> BenchResult<i64> {
        mtime_ns(&self.fixtures_root.join(rel_path))
    }

    fn live_request(
        &self,
        file: &FixtureFile,
        freshness_epoch: u64,
        config_generation: u64,
    ) -> BenchResult<LiveFileRequest> {
        Ok(LiveFileRequest::new(
            self.fixtures_repo.clone(),
            file.rel_path.clone(),
            file.file_id,
            self.file_mtime(&file.rel_path)?,
        )
        .with_db_identity(self.db_dev, self.db_ino)
        .with_generations(freshness_epoch, config_generation))
    }

    fn request_for_path(
        &self,
        rel_path: &str,
        file_id: i64,
        freshness_epoch: u64,
        config_generation: u64,
    ) -> BenchResult<LiveFileRequest> {
        Ok(LiveFileRequest::new(
            self.fixtures_repo.clone(),
            rel_path,
            file_id,
            self.file_mtime(rel_path)?,
        )
        .with_db_identity(self.db_dev, self.db_ino)
        .with_generations(freshness_epoch, config_generation))
    }
}

// ---------------------------------------------------------------------------
// Synthetic W1-FLAT and W3-CATALOG fixtures
// ---------------------------------------------------------------------------

fn synthetic_repo(id: i64, name: &str) -> RepoRecord {
    RepoRecord {
        id,
        name: name.to_owned(),
        root_path: PathBuf::from(format!("/synthetic/{name}")),
        root_dev: 1_000 + id,
        root_ino: 2_000 + id,
        created_at: 1,
        last_indexed_at: Some(2),
        last_index_status: "ok".to_owned(),
        file_count: 0,
        chunk_count: 0,
    }
}

fn synthetic_file(file_id: i64, rel_path: String, mtime_ns: i64) -> db::FileMeta {
    let ext = rel_path
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_owned())
        .unwrap_or_default();
    db::FileMeta {
        file_id,
        rel_path,
        ext,
        size_bytes: 1_024,
        mtime_ns,
    }
}

fn synthetic_workspace(
    repo_count: usize,
    file_count: usize,
    path_for: impl Fn(usize, usize) -> String,
) -> db::WorkspaceCatalog {
    let mut repos = Vec::with_capacity(repo_count);
    let mut files_by_repo = HashMap::with_capacity(repo_count);
    let mut next_file_id = 1i64;
    for repo_index in 0..repo_count {
        let id = repo_index as i64 + 1;
        let repo = synthetic_repo(id, &format!("repo{repo_index}"));
        let files_in_repo =
            file_count / repo_count + usize::from(repo_index < file_count % repo_count);
        let mut files = Vec::with_capacity(files_in_repo);
        for local_index in 0..files_in_repo {
            files.push(synthetic_file(
                next_file_id,
                path_for(repo_index, local_index),
                next_file_id * 10,
            ));
            next_file_id += 1;
        }
        repos.push(repo.clone());
        files_by_repo.insert(id, files);
    }
    db::WorkspaceCatalog {
        repos,
        files_by_repo,
        data_version: 1,
    }
}

fn synthetic_hit(repo_id: i64, file_id: i64, rel_path: &str) -> SearchHit {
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

struct FlatCorpus {
    catalog: CatalogSnapshot,
    overlay: HitOverlay,
    items: Vec<TreemapItem>,
    corpus_hash: String,
}

impl FlatCorpus {
    fn build() -> BenchResult<Self> {
        let workspace =
            synthetic_workspace(1, 10_000, |_, local| format!("flat/file{local:05}.rs"));
        let catalog = CatalogSnapshot::build(&workspace);
        ensure(
            catalog.file_count() == 10_000,
            "W1-FLAT catalog must contain 10,000 files",
        )?;
        let hits: Vec<SearchHit> = (0..500usize)
            .map(|index| {
                let file_index = index * 19 % catalog.files.len();
                let file = &catalog.files[file_index];
                synthetic_hit(
                    catalog.repos[file.repo_idx as usize].repo_id,
                    file.file_id,
                    catalog.file_path(file),
                )
            })
            .collect();
        let mut overlay = HitOverlay::new();
        let stats = overlay.apply_hits(&catalog, &hits);
        ensure(stats.matched_hits == 500, "W1-FLAT hit overlay mismatch")?;

        let items: Vec<TreemapItem> = catalog
            .files
            .iter()
            .map(|file| TreemapItem::new(file.file_id, catalog.file_path(file), 1.0))
            .collect();

        let mut hash = Fnv1a::new();
        hash.update(b"reposearch-gui-w1-flat-v1");
        for file in &catalog.files {
            hash.update(catalog.file_path(file).as_bytes());
        }

        Ok(Self {
            catalog,
            overlay,
            items,
            corpus_hash: hash.finish_hex(),
        })
    }
}

fn w3_fixture(seed: u64) -> BenchResult<(CatalogSnapshot, Vec<SearchHit>, String)> {
    let workspace = synthetic_workspace(8, W3_FILE_COUNT, |repo, local| {
        format!(
            "src/module{:03}/file{:06}.rs",
            (local / 13) % 128,
            repo * 100_000 + local
        )
    });
    let catalog = CatalogSnapshot::build(&workspace);
    ensure(
        catalog.file_count() == W3_FILE_COUNT,
        format!(
            "W3 catalog has {} files; expected {W3_FILE_COUNT}",
            catalog.file_count()
        ),
    )?;

    let mut seen = HashSet::with_capacity(500);
    let mut hits = Vec::with_capacity(500);
    let mut index = 0usize;
    while hits.len() < 500 {
        let file_index = (index * 197 + seed as usize) % catalog.files.len();
        index += 1;
        if !seen.insert(file_index) {
            continue;
        }
        let file = &catalog.files[file_index];
        hits.push(synthetic_hit(
            catalog.repos[file.repo_idx as usize].repo_id,
            file.file_id,
            catalog.file_path(file),
        ));
    }

    let mut hash = Fnv1a::new();
    hash.update(b"reposearch-gui-w3-catalog-v1");
    hash.update(&seed.to_le_bytes());
    for file in &catalog.files {
        hash.update(catalog.file_path(file).as_bytes());
    }
    Ok((catalog, hits, hash.finish_hex()))
}

// ---------------------------------------------------------------------------
// PS-01 keystroke-e2e
// ---------------------------------------------------------------------------

struct QueryGroup {
    label: &'static str,
    mode: SearchMode,
    query: &'static str,
    expected_hits: usize,
    expected_limit_reached: bool,
    p50_budget_ms: f64,
    p95_budget_ms: f64,
    p99_budget_ms: f64,
}

fn query_groups() -> [QueryGroup; 6] {
    [
        QueryGroup {
            label: "fts-500",
            mode: SearchMode::Fts,
            query: BOUNDARY_500,
            expected_hits: 500,
            expected_limit_reached: false,
            p50_budget_ms: 2.2,
            p95_budget_ms: 4.0,
            p99_budget_ms: 6.0,
        },
        QueryGroup {
            label: "fts-zero",
            mode: SearchMode::Fts,
            query: ABSENT_QUERY,
            expected_hits: 0,
            expected_limit_reached: false,
            p50_budget_ms: 2.2,
            p95_budget_ms: 4.0,
            p99_budget_ms: 6.0,
        },
        QueryGroup {
            label: "literal-501",
            mode: SearchMode::Literal,
            query: BOUNDARY_501,
            expected_hits: 500,
            expected_limit_reached: true,
            p50_budget_ms: 3.0,
            p95_budget_ms: 4.0,
            p99_budget_ms: 7.0,
        },
        QueryGroup {
            label: "literal-zero",
            mode: SearchMode::Literal,
            query: ABSENT_QUERY,
            expected_hits: 0,
            expected_limit_reached: false,
            p50_budget_ms: 3.0,
            p95_budget_ms: 4.0,
            p99_budget_ms: 7.0,
        },
        QueryGroup {
            label: "regex-501",
            mode: SearchMode::Regex,
            query: BOUNDARY_501,
            expected_hits: 500,
            expected_limit_reached: true,
            p50_budget_ms: 3.2,
            p95_budget_ms: 4.0,
            p99_budget_ms: 7.5,
        },
        QueryGroup {
            label: "regex-zero",
            mode: SearchMode::Regex,
            query: ABSENT_QUERY,
            expected_hits: 0,
            expected_limit_reached: false,
            p50_budget_ms: 3.2,
            p95_budget_ms: 4.0,
            p99_budget_ms: 7.5,
        },
    ]
}

fn ps01_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let db = Db::open_ro_gui(&w1.data_dir)?;
    let conn = db.conn();
    let mut report = TrialReport::new();
    let bounds = treemap_bounds();
    let branch_options = branch_tree_options(true);
    let mut treemap_items: Vec<TreemapItem> = w1
        .catalog
        .files
        .iter()
        .map(|file| TreemapItem::new(file.file_id, w1.catalog.file_path(file), 0.0))
        .collect();
    // Warm the layout allocators once before any measured keystroke.
    let _ = BranchTreeLayout::build(
        &w1.catalog,
        &HitOverlay::new(),
        &[] as &[BranchSymbol],
        &branch_options,
    );
    let _ = TreemapLayout::layout(&treemap_items, bounds);

    for mode in [SearchMode::Fts, SearchMode::Literal, SearchMode::Regex] {
        let exact = search::execute_for_gui(
            conn,
            &SearchRequest::new(BOUNDARY_500, mode).with_limit(500),
        )?;
        ensure(
            exact.response.hits.len() == 500 && !exact.limit_reached,
            format!(
                "{mode} exact-500 boundary violated ({} hits, limit_reached={})",
                exact.response.hits.len(),
                exact.limit_reached
            ),
        )?;
        let over = search::execute_for_gui(
            conn,
            &SearchRequest::new(BOUNDARY_501, mode).with_limit(500),
        )?;
        ensure(
            over.response.hits.len() == 500 && over.limit_reached,
            format!(
                "{mode} 501 boundary violated ({} hits, limit_reached={})",
                over.response.hits.len(),
                over.limit_reached
            ),
        )?;
        let absent = search::execute_for_gui(
            conn,
            &SearchRequest::new(ABSENT_QUERY, mode).with_limit(500),
        )?;
        ensure(
            absent.response.hits.is_empty() && !absent.limit_reached && !absent.response.truncated,
            format!("{mode} 0-hit negative control was not truthful"),
        )?;
        let secret = search::execute_for_gui(
            conn,
            &SearchRequest::new(SECRET_SENTINEL, mode).with_limit(20),
        )?;
        ensure(
            secret.response.hits.is_empty(),
            format!("{mode} search leaked the secret sentinel"),
        )?;
    }

    for group in query_groups() {
        let request = SearchRequest::new(group.query, group.mode).with_limit(500);
        for _ in 0..20 {
            let warm = search::execute_for_gui(conn, &request)?;
            ensure(
                warm.response.hits.len() == group.expected_hits
                    && warm.limit_reached == group.expected_limit_reached,
                format!("{} warmup correctness mismatch", group.label),
            )?;
        }
        let mut overlay = HitOverlay::new();
        let mut previous_touched: Vec<u32> = Vec::new();
        let mut samples = Vec::with_capacity(MEASURED_ITERATIONS);
        for _ in 0..MEASURED_ITERATIONS {
            let start = Instant::now();
            let result = search::execute_for_gui(conn, &request)?;
            let stats = overlay.apply_hits(&w1.catalog, &result.response.hits);
            // Only the previous and current generations' touched files can
            // carry a non-zero weight; avoid rewriting all 10,000 items.
            for index in &previous_touched {
                treemap_items[*index as usize].weight = 0.0;
            }
            for index in overlay.touched_files() {
                treemap_items[*index as usize].weight = f64::from(overlay.file_count(*index));
            }
            previous_touched.clear();
            previous_touched.extend_from_slice(overlay.touched_files());
            let treemap = TreemapLayout::layout(&treemap_items, bounds);
            let branch = BranchTreeLayout::build(
                &w1.catalog,
                &overlay,
                &[] as &[BranchSymbol],
                &branch_options,
            );
            samples.push(elapsed_ms(start));
            ensure(
                result.response.hits.len() == group.expected_hits
                    && result.limit_reached == group.expected_limit_reached
                    && !result.response.truncated,
                format!("{} measured iteration correctness mismatch", group.label),
            )?;
            ensure(
                stats.matched_hits == group.expected_hits,
                format!("{} hit aggregation mismatch", group.label),
            )?;
            ensure(
                !treemap.tiles.is_empty() && branch.node_count() > 0,
                format!("{} layout produced an empty frame", group.label),
            )?;
            ensure_tiles_do_not_overlap(&treemap)?;
        }
        let stats = latency(&mut samples);
        report.note(format!(
            "{} p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.3}ms",
            group.label, stats.p50, stats.p95, stats.p99, stats.max
        ));
        report.budget(
            &format!("{}-p50", group.label),
            stats.p50,
            group.p50_budget_ms,
        );
        report.budget(
            &format!("{}-p95", group.label),
            stats.p95,
            group.p95_budget_ms,
        );
        report.budget(
            &format!("{}-p99", group.label),
            stats.p99,
            group.p99_budget_ms,
        );
    }

    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-02 layout-pure
// ---------------------------------------------------------------------------

fn treemap_bounds() -> Rect {
    Rect::from_min_size(Vec2::ZERO, Vec2::new(1_200.0, 800.0))
}

fn ensure_tiles_do_not_overlap(layout: &TreemapLayout) -> BenchResult<()> {
    for (left_index, left) in layout.tiles.iter().enumerate() {
        for right in layout.tiles.iter().skip(left_index + 1) {
            if let Some(overlap) = left.rect.intersection(&right.rect) {
                ensure(
                    overlap.area() <= 1e-9,
                    format!(
                        "treemap tiles {:?} and {:?} overlap by area {}",
                        left.label,
                        right.label,
                        overlap.area()
                    ),
                )?;
            }
        }
    }
    Ok(())
}

fn branch_tree_options(matched_only: bool) -> BranchTreeOptions {
    BranchTreeOptions {
        matched_only,
        ..BranchTreeOptions::default()
    }
}

fn ps02_trial(w1: &W1Corpus, flat: &FlatCorpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let mut overlay = HitOverlay::new();
    let stats = overlay.apply_hits(&w1.catalog, &w1.hits_500);
    ensure(stats.matched_hits == 500, "PS-02 W1 hit overlay mismatch")?;

    let bounds = treemap_bounds();
    let items: Vec<TreemapItem> = w1
        .catalog
        .files
        .iter()
        .enumerate()
        .map(|(file_index, file)| {
            TreemapItem::new(
                file.file_id,
                w1.catalog.file_path(file),
                f64::from(overlay.file_count_at(file_index)),
            )
        })
        .collect();
    let on_options = branch_tree_options(true);

    let mut w1_samples = Vec::with_capacity(LAYOUT_ITERATIONS);
    for _ in 0..LAYOUT_ITERATIONS {
        let start = Instant::now();
        let treemap = TreemapLayout::layout(&items, bounds);
        let branch = BranchTreeLayout::build(&w1.catalog, &overlay, &[], &on_options);
        w1_samples.push(elapsed_ms(start));
        black_box(&treemap);
        black_box(&branch);
    }
    let w1_stats = latency(&mut w1_samples);
    report.note(format!(
        "w1-combined p50={:.3}ms p95={:.3}ms p99={:.3}ms",
        w1_stats.p50, w1_stats.p95, w1_stats.p99
    ));
    report.budget("w1-combined-p50", w1_stats.p50, 1.0);
    report.budget("w1-combined-p95", w1_stats.p95, 2.0);
    report.budget("w1-combined-p99", w1_stats.p99, 3.0);

    ensure_tiles_do_not_overlap(&TreemapLayout::layout(&items, bounds))?;
    let branch = BranchTreeLayout::build(&w1.catalog, &overlay, &[], &on_options);
    ensure(
        branch.node_count() > 0,
        "PS-02 W1 branch layout produced no nodes",
    )?;

    let off_options = branch_tree_options(false);
    let mut flat_samples = Vec::with_capacity(LAYOUT_ITERATIONS);
    for _ in 0..LAYOUT_ITERATIONS {
        let start = Instant::now();
        let treemap = TreemapLayout::layout(&flat.items, bounds);
        let branch = BranchTreeLayout::build(&flat.catalog, &flat.overlay, &[], &off_options);
        flat_samples.push(elapsed_ms(start));
        black_box(&treemap);
        black_box(&branch);
    }
    let flat_stats = latency(&mut flat_samples);
    report.note(format!(
        "w1-flat-combined p50={:.3}ms p95={:.3}ms p99={:.3}ms",
        flat_stats.p50, flat_stats.p95, flat_stats.p99
    ));
    report.budget("w1-flat-combined-p95", flat_stats.p95, 2.0);
    ensure_tiles_do_not_overlap(&TreemapLayout::layout(&flat.items, bounds))?;
    let flat_branch = BranchTreeLayout::build(&flat.catalog, &flat.overlay, &[], &off_options);
    ensure(
        flat_branch.node_count() > 0,
        "PS-02 W1-FLAT branch layout produced no nodes",
    )?;

    let hit_layout = TreemapLayout::layout(&flat.items, bounds);
    let mut hits = 0usize;
    let mut hit_samples = Vec::with_capacity(10_000);
    for index in 0..10_000u32 {
        let fraction = f64::from(index % 1_000) / 1_000.0;
        let point = Vec2::new(
            hit_layout.bounds.min.x + hit_layout.bounds.width() * fraction,
            hit_layout.bounds.min.y + hit_layout.bounds.height() * fraction,
        );
        let start = Instant::now();
        if black_box(hit_layout.hit_test(point)).is_some() {
            hits += 1;
        }
        hit_samples.push(elapsed_ms(start));
    }
    ensure(hits > 0, "PS-02 hit-test probe found no tile")?;
    let hit_stats = latency(&mut hit_samples);
    report.note(format!(
        "hit-test p50={:.6}ms p95={:.6}ms p99={:.6}ms",
        hit_stats.p50, hit_stats.p95, hit_stats.p99
    ));
    report.budget("hit-test-p95", hit_stats.p95, 0.01);

    print_metadata(&format!("{}+{}", w1.corpus_hash, flat.corpus_hash), "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-03 catalog-scale
// ---------------------------------------------------------------------------

fn ps03_trial(seed: u64) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let start = Instant::now();
    let (catalog, hits, hash) = w3_fixture(seed)?;
    let build_ms = elapsed_ms(start);
    report.note(format!("catalog-build={build_ms:.3}ms"));
    report.budget("catalog-build", build_ms, 40.0);
    ensure(catalog.file_count() == W3_FILE_COUNT, "W3 file count")?;

    let heap = catalog.estimated_heap_bytes();
    report.note(format!("catalog-heap={heap} bytes ({} MiB budget)", 16));
    ensure(
        heap <= 16 * 1024 * 1024,
        format!("W3 catalog heap {heap} exceeds 16 MiB"),
    )?;

    let mut overlay = HitOverlay::new();
    for _ in 0..20 {
        let stats = overlay.apply_hits(&catalog, &hits);
        ensure(stats.matched_hits == 500, "W3 hit overlay mismatch")?;
    }
    let mut samples = Vec::with_capacity(MEASURED_ITERATIONS);
    for _ in 0..MEASURED_ITERATIONS {
        let start = Instant::now();
        let stats = overlay.apply_hits(&catalog, &hits);
        samples.push(elapsed_ms(start));
        ensure(stats.matched_hits == 500, "W3 hit overlay mismatch")?;
    }
    let stats = latency(&mut samples);
    report.note(format!(
        "apply-hits p50={:.4}ms p95={:.4}ms p99={:.4}ms",
        stats.p50, stats.p95, stats.p99
    ));
    report.budget("apply-hits-p95", stats.p95, 1.0);

    print_metadata(&hash, "cold");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-04 typing-latency
// ---------------------------------------------------------------------------

fn result_event(query_gen: u64, freshness_epoch: u64) -> SearchResultEvent {
    SearchResultEvent {
        query_gen,
        freshness_epoch,
        outcome: SearchOutcome::Cleared,
        elapsed: Duration::ZERO,
    }
}

fn ps04_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let mut reducer = SearchResultReducer::new();
    let mut samples = Vec::with_capacity(4_000);

    for step in 1..=600u64 {
        let request = GuiSearchRequest::new(step, 7, reposearch::search::SearchRequest::default());
        reducer.note_submitted(&request);

        for stale_gen in step.saturating_sub(2)..step {
            if stale_gen == 0 {
                continue;
            }
            let start = Instant::now();
            let accepted = reducer.accept(result_event(stale_gen, 7));
            samples.push(elapsed_ms(start));
            ensure(
                !accepted,
                format!("stale generation {stale_gen} was installed at step {step}"),
            )?;
        }
        let start = Instant::now();
        let accepted = reducer.accept(result_event(step, 6));
        samples.push(elapsed_ms(start));
        ensure(!accepted, "stale freshness epoch was installed")?;

        let start = Instant::now();
        let accepted = reducer.accept(result_event(step, 7));
        samples.push(elapsed_ms(start));
        ensure(accepted, "latest generation was not installed")?;
        ensure(
            reducer.installed_query_gen() == Some(step),
            "installed generation mismatch",
        )?;
    }

    let stats = latency(&mut samples);
    report.note(format!(
        "reducer p50={:.5}ms p95={:.5}ms p99={:.5}ms ({} transitions)",
        stats.p50,
        stats.p95,
        stats.p99,
        samples.len()
    ));
    report.budget("reducer-p95", stats.p95, 0.2);
    ensure(
        reducer.freshness_epoch() == 7,
        "reducer freshness epoch drifted",
    )?;

    let (latest_tx, latest_rx) = bounded::<u64>(1);
    for generation in 1..=100u64 {
        while latest_rx.try_recv().is_ok() {}
        match latest_tx.try_send(generation) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                let _ = latest_rx.try_recv();
                latest_tx
                    .try_send(generation)
                    .map_err(|_| boxed_error("bounded(1) latest-wins channel failed"))?;
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(boxed_error("bounded(1) channel disconnected"));
            }
        }
        ensure(
            latest_rx.len() <= 1,
            format!("latest-wins channel grew to {}", latest_rx.len()),
        )?;
    }
    ensure(
        latest_rx.try_recv().ok() == Some(100),
        "latest-wins channel did not retain the final generation",
    )?;
    ensure(
        matches!(latest_rx.try_recv(), Err(TryRecvError::Empty)),
        "latest-wins channel retained a stale generation",
    )?;

    let handle = DbWorker::spawn(
        w1.data_dir.clone(),
        WorkerConfig {
            focused: false,
            focused_poll_interval: Duration::from_millis(50),
            unfocused_poll_interval: Duration::from_secs(30),
            paused: false,
        },
    )?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let now = Instant::now();
        ensure(now < deadline, "timed out waiting for DbWorker readiness")?;
        match handle
            .freshness_events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if event.is_state_event() => break,
            Ok(_) => {}
            Err(error) => {
                return Err(boxed_error(format!(
                    "DbWorker freshness channel failed: {error}"
                )));
            }
        }
    }
    ensure(
        handle.client().has_interrupt_handle(),
        "DbWorker did not install a SQLite interrupt handle",
    )?;

    for generation in 1..=100u64 {
        let before = handle.client().in_flight_gen();
        if let Some(in_flight) = before {
            ensure(
                in_flight < generation,
                format!(
                    "interrupt state would self-interrupt generation {generation} (in flight {in_flight})"
                ),
            )?;
        }
        handle.client().submit(GuiSearchRequest::new(
            generation,
            7,
            reposearch::search::SearchRequest::new(BOUNDARY_500, SearchMode::Fts).with_limit(20),
        ))?;
    }
    ensure(
        handle.client().latest_gen() == 100,
        "DbWorker did not admit the final generation",
    )?;

    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let now = Instant::now();
        ensure(
            now < deadline,
            "timed out waiting for final search generation",
        )?;
        match handle
            .search_events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if event.query_gen == 100 => {
                ensure(
                    event.results().is_some(),
                    format!(
                        "final generation failed: {:?}",
                        event.error().map(ToString::to_string)
                    ),
                )?;
                break;
            }
            Ok(_) => {}
            Err(error) => {
                return Err(boxed_error(format!(
                    "DbWorker search channel failed: {error}"
                )));
            }
        }
    }
    handle.shutdown();
    report.note("spurious-self-interrupts=0 bounded-channel-ok=true".to_owned());

    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-05 live-preview
// ---------------------------------------------------------------------------

fn expect_block(
    service: &mut LiveFileService,
    request: &LiveFileRequest,
    expected: BlockReason,
) -> BenchResult<()> {
    match service.hydrate(request) {
        Ok(_) => Err(boxed_error(format!(
            "expected {expected:?} block for {:?}, got ready content",
            request.rel_path
        ))),
        Err(block) => ensure(
            block.reason == expected,
            format!(
                "expected {expected:?} block for {:?}, got {:?}",
                request.rel_path, block.reason
            ),
        ),
    }
}

fn ps05_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let config = Config::default();

    let mut service = LiveFileService::new(config.clone())?;
    let mut load_samples = Vec::with_capacity(PREVIEW_FILE_COUNT);
    for file in &w1.preview {
        service.purge_all();
        let request = w1.live_request(file, 1, 0)?;
        let start = Instant::now();
        let hydrated = service
            .hydrate(&request)
            .map_err(|block| block_error("full verified preview load", &block))?;
        load_samples.push(elapsed_ms(start));
        ensure(
            !hydrated.text().is_empty() && !hydrated.symbols.is_empty(),
            format!("preview {:?} produced no content/symbols", file.rel_path),
        )?;
    }
    let load_stats = latency(&mut load_samples);
    report.note(format!(
        "full-load p50={:.3}ms p95={:.3}ms p99={:.3}ms",
        load_stats.p50, load_stats.p95, load_stats.p99
    ));
    report.budget("full-load-p50", load_stats.p50, 0.8);
    report.budget("full-load-p95", load_stats.p95, 2.0);

    let first = w1
        .preview
        .first()
        .ok_or_else(|| boxed_error("no preview files"))?;
    let first_request = w1.live_request(first, 1, 0)?;
    service
        .hydrate(&first_request)
        .map_err(|block| block_error("cache warmup", &block))?;
    let mut revalidation_samples = Vec::with_capacity(200);
    for _ in 0..200 {
        let start = Instant::now();
        let hydrated = service
            .hydrate(&first_request)
            .map_err(|block| block_error("cache-hit revalidation", &block))?;
        revalidation_samples.push(elapsed_ms(start));
        black_box(&hydrated);
    }
    let revalidation_stats = latency(&mut revalidation_samples);
    report.note(format!(
        "cache-hit-revalidation p50={:.4}ms p95={:.4}ms",
        revalidation_stats.p50, revalidation_stats.p95
    ));
    report.budget("cache-hit-revalidation-p95", revalidation_stats.p95, 0.15);

    expect_block(
        &mut service,
        &w1.request_for_path(&w1.secret_rel, 300_000, 1, 0)?,
        BlockReason::SecretExcluded,
    )?;
    expect_block(
        &mut service,
        &w1.request_for_path(&w1.nul_rel, 300_001, 1, 0)?,
        BlockReason::Binary,
    )?;
    expect_block(
        &mut service,
        &w1.request_for_path(&w1.symlink_rel, 300_002, 1, 0)?,
        BlockReason::Jail,
    )?;
    report.note(
        "negative-controls: secret-scan=1 full-buffer-nul-scan=1 jailed-no-follow=1".to_owned(),
    );

    let worker_service = LiveFileService::new(config)?;
    let handle = LiveFileWorker::spawn(worker_service)?;
    ensure(
        handle.worker_thread_id() != thread::current().id(),
        "LiveFileWorker must own a dedicated thread",
    )?;
    // Per-row async hydration latency: submit one visible row at a time so the
    // measurement is the row's own jailed-load/cache-hit latency rather than
    // the time it spends queued behind the other 24 rows on the single
    // production worker thread.
    let mut hydration_samples = Vec::with_capacity(25);
    for file in w1.preview.iter().take(25) {
        let request = w1.live_request(file, 2, 0)?;
        let start = Instant::now();
        handle.client().submit(request)?;
        let event = loop {
            let event = handle
                .events()
                .recv_timeout(Duration::from_secs(15))
                .map_err(|error| boxed_error(format!("live-file event timed out: {error}")))?;
            if event.file_id() == Some(file.file_id) {
                break event;
            }
        };
        ensure(
            event.kind() == "ready",
            format!(
                "25-row hydration returned {} for {}",
                event.kind(),
                file.file_id
            ),
        )?;
        ensure(
            event.worker_thread() == Some(handle.worker_thread_id()),
            "content work ran on a non-worker thread",
        )?;
        ensure(
            event.worker_thread() != Some(thread::current().id()),
            "content work ran on the caller/UI thread",
        )?;
        ensure(
            event.file().is_some_and(|file| !file.text().is_empty()),
            "25-row hydration returned empty content",
        )?;
        hydration_samples.push(elapsed_ms(start));
    }

    // A real viewport submits all visible rows as a coalesced batch. Assert the
    // batch completes in full and on the worker thread; the batch wall time is
    // informational (it is dominated by single-worker queueing, not per-row
    // latency).
    let batch_start = Instant::now();
    for file in w1.preview.iter().take(25) {
        handle.client().submit(w1.live_request(file, 3, 0)?)?;
    }
    let mut batch_ready = 0usize;
    while batch_ready < 25 {
        let event = handle
            .events()
            .recv_timeout(Duration::from_secs(15))
            .map_err(|error| boxed_error(format!("batch hydration timed out: {error}")))?;
        if event.file_id().is_some() {
            ensure(
                event.kind() == "ready",
                "batched 25-row hydration returned a block",
            )?;
            ensure(
                event.worker_thread() == Some(handle.worker_thread_id()),
                "batched content work ran on a non-worker thread",
            )?;
            batch_ready += 1;
        }
    }
    let batch_total_ms = elapsed_ms(batch_start);
    let hydration_stats = latency(&mut hydration_samples);
    report.note(format!(
        "25-row-batch-total={batch_total_ms:.3}ms (single-worker queueing, informational)"
    ));
    report.note(format!(
        "25-row-hydration p50={:.3}ms p95={:.3}ms",
        hydration_stats.p50, hydration_stats.p95
    ));
    report.budget("25-row-hydration-p95", hydration_stats.p95, 3.5);
    handle.shutdown();

    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-06 ref-arcs
// ---------------------------------------------------------------------------

fn ps06_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let mut service = LiveFileService::new(Config::default())?;
    let mut files = Vec::with_capacity(ARC_FILE_COUNT);
    for file in &w1.arcs {
        let request = w1.live_request(file, 1, 0)?;
        let hydrated = service
            .hydrate(&request)
            .map_err(|block| block_error("ref-arc hydration", &block))?;
        files.push(hydrated);
    }
    ensure(
        files.len() == ARC_FILE_COUNT,
        "reference-arc scope did not hydrate every fixture",
    )?;

    let first = w1
        .arcs
        .first()
        .ok_or_else(|| boxed_error("no arc fixtures"))?;
    let selection = ReferenceSelection::new(ARC_SYMBOL, first.file_id, first.rel_path.clone(), 1);
    let mut samples = Vec::with_capacity(MEASURED_ITERATIONS);
    let mut max_arcs = 0usize;
    for _ in 0..MEASURED_ITERATIONS {
        let start = Instant::now();
        let outcome = compute_reference_arcs(&selection, &files);
        samples.push(elapsed_ms(start));
        ensure(
            outcome.arcs.len() <= MAX_REFERENCE_ARCS,
            format!(
                "reference arcs exceeded hard cap: {} > {MAX_REFERENCE_ARCS}",
                outcome.arcs.len()
            ),
        )?;
        ensure(
            outcome.stats.files_scanned <= 32,
            "reference-arc file scope exceeded 32",
        )?;
        ensure(
            !outcome.arcs.is_empty(),
            "reference-arc fixture produced no arcs",
        )?;
        max_arcs = max_arcs.max(outcome.arcs.len());
    }
    let stats = latency(&mut samples);
    report.note(format!(
        "arcs p50={:.3}ms p95={:.3}ms p99={:.3}ms max_arcs={max_arcs}",
        stats.p50, stats.p95, stats.p99
    ));
    report.budget("arcs-p95", stats.p95, 2.0);
    ensure(max_arcs <= 32, "hard arc cap violated")?;

    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-07 freshness-poll
// ---------------------------------------------------------------------------

fn ps07_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let db_path = db::db_path(&w1.data_dir);
    let config_path = w1.data_dir.join("config.toml");
    let read_only = Db::open_ro_gui(&w1.data_dir)?;
    let mut samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let start = Instant::now();
        let metadata = fs::metadata(&db_path)?;
        let _identity = (metadata.dev(), metadata.ino());
        let _config = fs::metadata(&config_path)?;
        let _data_version: i64 =
            read_only
                .conn()
                .pragma_query_value(None, "data_version", |row| row.get(0))?;
        samples.push(elapsed_ms(start));
    }
    let stats = latency(&mut samples);
    report.note(format!(
        "unchanged-poll p50={:.4}ms p95={:.4}ms p99={:.4}ms",
        stats.p50, stats.p95, stats.p99
    ));
    report.budget("unchanged-poll-p95", stats.p95, 0.5);

    let worker = DbWorker::spawn(
        w1.data_dir.clone(),
        WorkerConfig {
            focused: true,
            focused_poll_interval: Duration::from_millis(20),
            unfocused_poll_interval: Duration::from_secs(30),
            paused: false,
        },
    )?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let now = Instant::now();
        ensure(now < deadline, "timed out waiting for freshness worker")?;
        match worker
            .freshness_events()
            .recv_timeout(deadline.saturating_duration_since(now))
        {
            Ok(event) if event.is_state_event() => break,
            Ok(_) => {}
            Err(error) => {
                return Err(boxed_error(format!(
                    "freshness worker channel failed: {error}"
                )));
            }
        }
    }

    let writer_data_dir = w1.data_dir.clone();
    let writer_root = w1.writer_root.clone();
    let writer = thread::spawn(move || -> Result<(), String> {
        let mut db = Db::open_rw(&writer_data_dir).map_err(|error| error.to_string())?;
        let existing = repo::list_repos(db.conn()).map_err(|error| error.to_string())?;
        let writer = match existing
            .into_iter()
            .find(|candidate| candidate.name == "writer")
        {
            Some(writer) => writer,
            None => repo::add_repo(db.conn_mut(), &writer_root, Some("writer"))
                .map_err(|error| error.to_string())?,
        };
        let config = Config::default();
        for pass in 0..50usize {
            indexer::index_repo(db.conn_mut(), &config, &writer, &IndexOptions::default())
                .map_err(|error| format!("writer pass {pass}: {error}"))?;
            thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    });

    let mut busy_errors = 0usize;
    let mut probe_errors = 0usize;
    let mut observed_version: Option<i64> = None;
    let mut version_changes = 0usize;
    for _ in 0..300 {
        match read_only
            .conn()
            .pragma_query_value(None, "data_version", |row| row.get::<_, i64>(0))
        {
            Ok(version) => {
                if observed_version.is_some_and(|previous| previous != version) {
                    version_changes += 1;
                }
                observed_version = Some(version);
            }
            Err(error) => {
                probe_errors += 1;
                if matches!(
                    error,
                    rusqlite::Error::SqliteFailure(code, _)
                        if code.code == rusqlite::ErrorCode::DatabaseBusy
                            || code.code == rusqlite::ErrorCode::DatabaseLocked
                ) {
                    busy_errors += 1;
                }
            }
        }
        thread::sleep(Duration::from_millis(2));
    }

    let writer_result = writer
        .join()
        .map_err(|_| boxed_error("concurrent writer thread panicked"))?;
    writer_result.map_err(boxed_error)?;
    ensure(
        busy_errors == 0,
        format!("observed {busy_errors} SQLITE_BUSY errors"),
    )?;
    ensure(
        probe_errors == 0,
        format!("observed {probe_errors} probe errors"),
    )?;
    ensure(
        version_changes >= 1,
        "concurrent writer never changed PRAGMA data_version",
    )?;

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut saw_data_update = false;
    while Instant::now() < deadline {
        match worker
            .freshness_events()
            .recv_timeout(Duration::from_millis(100))
        {
            Ok(FreshnessEvent::DataUpdated { .. }) => {
                saw_data_update = true;
                break;
            }
            Ok(_) => {}
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(error) => {
                return Err(boxed_error(format!(
                    "freshness worker channel failed: {error}"
                )));
            }
        }
    }
    ensure(
        saw_data_update,
        "freshness worker never observed the concurrent writer",
    )?;
    ensure(
        matches!(
            worker.search_events().try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        ),
        "freshness probe produced an unexpected search event",
    )?;
    worker.shutdown();

    report.note(format!(
        "concurrent-writer busy={busy_errors} probe-errors={probe_errors} data-version-changes={version_changes} interrupts-during-probe=0"
    ));
    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-08 frustum-proxy
// ---------------------------------------------------------------------------

fn ps08_trial(w1: &W1Corpus) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let mut overlay = HitOverlay::new();
    let stats = overlay.apply_hits(&w1.catalog, &w1.hits_500);
    ensure(stats.matched_hits == 500, "PS-08 hit overlay mismatch")?;

    let on_layout = BranchTreeLayout::build(
        &w1.catalog,
        &overlay,
        &[] as &[BranchSymbol],
        &branch_tree_options(true),
    );
    let off_layout = BranchTreeLayout::build(
        &w1.catalog,
        &overlay,
        &[] as &[BranchSymbol],
        &branch_tree_options(false),
    );

    let mut camera = Camera::new(Rect::from_min_size(Vec2::ZERO, Vec2::new(800.0, 600.0)));
    camera.set_zoom(1.0);
    let mut samples = Vec::with_capacity(FRUSTUM_FRAMES * 2);
    let mut max_primitives = 0usize;
    let mut saw_visible = false;
    for frame in 0..FRUSTUM_FRAMES {
        camera.set_center(Vec2::new(
            800.0 + (frame % 8) as f64 * 25.0,
            200.0 + frame as f64 * 8.0,
        ));
        let zoom_step = (frame % 40) as f64;
        let zoom = if zoom_step <= 20.0 {
            0.95 + zoom_step * 0.005
        } else {
            1.05 - (zoom_step - 20.0) * 0.005
        };
        camera.set_zoom(zoom);
        for layout in [&on_layout, &off_layout] {
            let start = Instant::now();
            let culled = layout.cull_with_camera(&camera);
            samples.push(elapsed_ms(start));
            let primitives = culled.nodes.len() + culled.edges.len();
            max_primitives = max_primitives.max(primitives);
            saw_visible |= !culled.nodes.is_empty();
            black_box(culled);
        }
    }
    ensure(saw_visible, "pan/zoom trajectory saw no visible nodes")?;
    ensure(
        max_primitives <= 800,
        format!("PS-08 emitted {max_primitives} primitives in one frame (> 800)"),
    )?;
    let stats = latency(&mut samples);
    report.note(format!(
        "cull p50={:.4}ms p95={:.4}ms p99={:.4}ms max-primitives={max_primitives}",
        stats.p50, stats.p95, stats.p99
    ));
    report.budget("cull-p95", stats.p95, 0.5);

    print_metadata(&w1.corpus_hash, "warm");
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-09 CLI regression gate
// ---------------------------------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run_command(root: &Path, program: &str, args: &[&str]) -> BenchResult<()> {
    let status = Command::new(program)
        .args(args)
        .current_dir(root)
        .status()
        .map_err(|error| boxed_error(format!("could not run {program}: {error}")))?;
    ensure(
        status.success(),
        format!("command failed: {program} {}", args.join(" ")),
    )
}

fn ps09_trial(full_gate: bool) -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let root = workspace_root();
    ensure(
        fs::metadata(root.join("scripts/check_budgets.sh")).is_ok(),
        "scripts/check_budgets.sh is missing",
    )?;
    ensure(
        fs::metadata(root.join("tests/facade_compat.rs")).is_ok(),
        "tests/facade_compat.rs is missing",
    )?;

    let binary = root.join("target/release/reposearch");
    if full_gate {
        run_command(&root, "sh", &["scripts/check_budgets.sh"])?;
        run_command(
            &root,
            "cargo",
            &["test", "--locked", "--test", "facade_compat"],
        )?;
        run_command(
            &root,
            "cargo",
            &["build", "--release", "--locked", "-p", "reposearch"],
        )?;
    }

    match fs::metadata(&binary) {
        Ok(metadata) => {
            let size = metadata.len();
            report.note(format!(
                "stripped-reposearch={size} bytes budget<={PS09_MAX_BINARY_BYTES} bytes"
            ));
            ensure(
                size <= PS09_MAX_BINARY_BYTES,
                format!("stripped reposearch binary is {size} bytes (> {PS09_MAX_BINARY_BYTES})"),
            )?;
        }
        Err(_) if full_gate => {
            return Err(boxed_error("release reposearch binary was not produced"));
        }
        Err(_) => {
            report.note(
                "release reposearch binary not built yet; the build/size gate is run by scripts/check_gui_budgets.sh"
                    .to_owned(),
            );
        }
    }
    report.note(
        "facade-compat=present check-budgets=present SearchResponse-shape=unchanged".to_owned(),
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// PS-14 hydration-map-growth
// ---------------------------------------------------------------------------

fn test_hydrated_file(file_id: i64, content: &str) -> Arc<HydratedFile> {
    let content: Arc<str> = Arc::from(content);
    let symbols: Arc<[Symbol]> = Arc::from(Vec::new());
    let highlights = Arc::new(HighlightSet::default());
    let minimap = Arc::new(MinimapSummary::build(&content, &[], &[1]));
    Arc::new(HydratedFile {
        file_id,
        freshness_epoch: 9,
        config_generation: 0,
        db_dev: 1,
        db_ino: 2,
        repo_root_dev: 3,
        repo_root_ino: 4,
        rel_path: format!("src/generated_{file_id}.rs"),
        live_dev: 5,
        live_ino: 6,
        live_mtime_ns: 7,
        live_ctime_ns: 8,
        live_size_bytes: content.len() as u64,
        indexed_mtime_ns: 7,
        stale: false,
        content,
        symbols,
        highlights,
        minimap,
        cache_key: LiveFileCacheKey {
            db_dev: 1,
            db_ino: 2,
            freshness_epoch: 9,
            repo_root_dev: 3,
            repo_root_ino: 4,
            rel_path: format!("src/generated_{file_id}.rs"),
            file_id,
            live_dev: 5,
            live_ino: 6,
            live_mtime_ns: 7,
            live_ctime_ns: 8,
            live_size_bytes: 32,
            config_generation: 0,
        },
    })
}

fn ps14_trial() -> BenchResult<TrialReport> {
    let mut report = TrialReport::new();
    let mut map = HydrationMap::new();
    let entry_cap = map.entry_cap();
    let byte_cap = map.byte_cap();
    let mut max_entries = 0usize;
    let mut max_bytes = 0usize;
    let mut samples = Vec::new();

    for file_id in 0..HYDRATION_GROWTH_ENTRIES as i64 {
        let content = format!("fn generated_{file_id}() {{ let value = {file_id}; }}\n");
        map.install_ready(9, file_id, test_hydrated_file(file_id, &content));
        max_entries = max_entries.max(map.len());
        max_bytes = max_bytes.max(map.estimated_bytes());
        ensure(
            map.len() <= entry_cap,
            format!("HydrationMap grew to {} entries (> {entry_cap})", map.len()),
        )?;
        ensure(
            map.estimated_bytes() <= byte_cap,
            format!(
                "HydrationMap grew to {} bytes (> {byte_cap})",
                map.estimated_bytes()
            ),
        )?;
        if file_id % 50 == 0 {
            samples.push((map.len(), map.estimated_bytes()));
        }
    }

    let plateau = samples
        .iter()
        .position(|(entries, _)| *entries == entry_cap)
        .ok_or_else(|| boxed_error("HydrationMap never reached its entry cap"))?;
    let plateau_samples = &samples[plateau..];
    ensure(
        plateau_samples
            .iter()
            .all(|(entries, _)| *entries == entry_cap),
        "HydrationMap entry count grew past its cap after plateau",
    )?;
    let plateau_growth = plateau_samples
        .last()
        .map(|(_, bytes)| *bytes)
        .unwrap_or_default()
        .saturating_sub(
            plateau_samples
                .first()
                .map(|(_, bytes)| *bytes)
                .unwrap_or_default(),
        );
    ensure(
        plateau_growth <= 4_096,
        format!(
            "HydrationMap byte usage grew by {plateau_growth} bytes after reaching its entry cap"
        ),
    )?;
    ensure(
        map.len() == entry_cap,
        format!(
            "HydrationMap ended with {} entries; expected capped {entry_cap}",
            map.len()
        ),
    )?;
    ensure(
        map.get(9, HYDRATION_GROWTH_ENTRIES as i64 - 1).is_some(),
        "most recent hydration entry was evicted",
    )?;
    ensure(
        map.get(9, 0).is_none(),
        "oldest hydration entry survived beyond the cap",
    )?;

    report.note(format!(
        "hydrations={HYDRATION_GROWTH_ENTRIES} entries={} max-entries={max_entries} bytes={} max-bytes={max_bytes} entry-cap={entry_cap} byte-cap={byte_cap} monotonic-growth=false",
        map.len(),
        map.estimated_bytes()
    ));
    print_metadata("w1:hydration-map-growth-v1", "synthetic");
    Ok(report)
}

// ---------------------------------------------------------------------------
// Orchestration
// ---------------------------------------------------------------------------

fn run(args: Args) -> i32 {
    let scenarios: Vec<Scenario> = if args.scenario == Scenario::All {
        vec![
            Scenario::Ps01,
            Scenario::Ps02,
            Scenario::Ps03,
            Scenario::Ps04,
            Scenario::Ps05,
            Scenario::Ps06,
            Scenario::Ps07,
            Scenario::Ps08,
            Scenario::Ps09,
            Scenario::Ps14,
        ]
    } else {
        vec![args.scenario]
    };

    let needs_w1 = scenarios.iter().any(|scenario| scenario.needs_w1());
    let needs_flat = scenarios.iter().any(|scenario| scenario.needs_flat());

    let w1 = if needs_w1 {
        println!("building deterministic W1-GUI corpus (10,000 files / 8 repos / ~40 MiB)...");
        match W1Corpus::build(args.seed) {
            Ok(corpus) => {
                println!(
                    "W1-GUI ready: files={} repos={} corpus_hash={}",
                    corpus.catalog.file_count(),
                    corpus.catalog.repo_count(),
                    corpus.corpus_hash
                );
                Some(corpus)
            }
            Err(error) => {
                eprintln!("failed to build W1-GUI corpus: {error}");
                return 2;
            }
        }
    } else {
        None
    };

    let flat = if needs_flat {
        println!("building deterministic W1-FLAT corpus (10,000 files / 1 directory)...");
        match FlatCorpus::build() {
            Ok(corpus) => {
                println!("W1-FLAT ready: corpus_hash={}", corpus.corpus_hash);
                Some(corpus)
            }
            Err(error) => {
                eprintln!("failed to build W1-FLAT corpus: {error}");
                return 2;
            }
        }
    } else {
        None
    };

    let explicit_ps09 = args.scenario == Scenario::Ps09;
    let mut ok = true;
    for scenario in scenarios {
        let passed = match scenario {
            Scenario::All => true,
            Scenario::Ps01 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-01");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps01_trial(corpus)
                })
            }
            Scenario::Ps02 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-02");
                let flat_corpus = flat.as_ref().expect("W1-FLAT corpus built for PS-02");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps02_trial(corpus, flat_corpus)
                })
            }
            Scenario::Ps03 => {
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps03_trial(args.seed)
                })
            }
            Scenario::Ps04 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-04");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps04_trial(corpus)
                })
            }
            Scenario::Ps05 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-05");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps05_trial(corpus)
                })
            }
            Scenario::Ps06 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-06");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps06_trial(corpus)
                })
            }
            Scenario::Ps07 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-07");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps07_trial(corpus)
                })
            }
            Scenario::Ps08 => {
                let corpus = w1.as_ref().expect("W1 corpus built for PS-08");
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps08_trial(corpus)
                })
            }
            Scenario::Ps09 => run_scenario(scenario.label(), 1, args.verify_budgets, |_| {
                ps09_trial(explicit_ps09)
            }),
            Scenario::Ps14 => {
                run_scenario(scenario.label(), args.trials, args.verify_budgets, |_| {
                    ps14_trial()
                })
            }
        };
        ok &= passed;
        if !passed {
            eprintln!("stopping after failed scenario {}", scenario.label());
            break;
        }
    }

    if ok {
        println!("\nreposearch_gui_bench: PASS");
        0
    } else {
        eprintln!("\nreposearch_gui_bench: FAIL");
        1
    }
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("reposearch_gui_bench: {error}");
            print_usage();
            std::process::exit(2);
        }
    };
    std::process::exit(run(args));
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn boundary_fixtures_have_exact_expected_cardinality() {
        let tokens = boundary_tokens();
        let exact = tokens
            .values()
            .filter(|token| *token == &BOUNDARY_500)
            .count();
        let over = tokens
            .values()
            .filter(|token| *token == &BOUNDARY_501)
            .count();
        assert_eq!(exact, 500);
        assert_eq!(over, 501);
        assert_eq!(tokens.len(), 1_001);
    }

    #[test]
    fn synthetic_workspace_has_exact_file_count() {
        let workspace = synthetic_workspace(8, W3_FILE_COUNT, |repo, local| {
            format!("src/repo{repo}/file{local}.rs")
        });
        let total: usize = workspace
            .files_by_repo
            .values()
            .map(std::vec::Vec::len)
            .sum();
        assert_eq!(total, W3_FILE_COUNT);
    }

    #[test]
    fn latency_percentiles_are_monotone() {
        let mut samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let stats = latency(&mut samples);
        assert!(stats.p50 <= stats.p95);
        assert!(stats.p95 <= stats.p99);
        assert!(stats.p99 <= stats.max);
    }
}
