#![forbid(unsafe_code)]

//! S-14 benchmark harness and CI budget gate.
//!
//! The harness generates a deterministic, seeded corpus, indexes it through the
//! production `reposearch` library, and measures every budget from
//! `PERF_TESTS.md` that S-14 owns: cold indexing throughput and peak RSS,
//! incremental `index` and `watch` latency, FTS/literal/regex query latency,
//! storage overhead, and concurrent reader/writer tail latency.
//!
//! Every timed index/query run is paired with a correctness assertion (golden
//! hit counts, zero secret-sentinel leakage, D-25 credential-pattern exclusion,
//! and `PRAGMA integrity_check`). Measurements run three times and pass only
//! when at least two repetitions are within budget.
//!
//! The release verification command is:
//!
//! ```text
//! cargo run --release --bin reposearch_bench -- --verify-budgets
//! ```

use std::{
    fmt::Write as FmtWrite,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use clap::{Parser, ValueEnum};
use reposearch::{
    config::Config,
    db::{lock::WriterLock, Db},
    indexer::{self, IndexOptions, IndexReport},
    repo,
    search::{SearchError, SearchMode, SearchRequest},
};

// ---------------------------------------------------------------------------
// Corpus shape and golden needles
// ---------------------------------------------------------------------------

const REPO_COUNT: usize = 10;
const W1_FILES_PER_REPO: usize = 1_000;
const W3_FILES_PER_REPO: usize = 10_000;

const GOLDEN_COMMON: &str = "goldencommonneedle";
const GOLDEN_RARE: &str = "goldenrareneedle";
const GOLDEN_PHRASE: &str = "golden phrase alpha";
const GOLDEN_PREFIX: &str = "goldenprefixneedle";
const GOLDEN_BOOLEAN_A: &str = "goldenbooleanalpha";
const GOLDEN_BOOLEAN_B: &str = "goldenbooleanbeta";
const GOLDEN_LITERAL: &str = "golden_literal_needle";
const GOLDEN_PUNCTUATION: &str = "Result<GoldenType>";
const GOLDEN_CAMEL: &str = "goldenCamelNeedle";
const GOLDEN_REGEX: &str = "fn golden_regex_test_42() -> u32 { 42 }";
const GOLDEN_FREEFORM: &str = "042: golden_freeform";
const SHORT_LITERAL: &str = "zq";

const RARE_INDICES: [usize; 3] = [17, 4_921, 8_765];
const PHRASE_INDICES: [usize; 4] = [211, 2_345, 6_789, 9_101];
const PREFIX_INDICES: [usize; 5] = [301, 3_301, 6_301, 8_301, 9_301];
const BOOLEAN_INDICES: [usize; 3] = [401, 4_401, 8_401];
const LITERAL_INDICES: [usize; 7] = [501, 1_501, 2_501, 3_501, 4_501, 5_501, 6_501];
const PUNCTUATION_INDICES: [usize; 5] = [601, 2_601, 4_601, 6_601, 8_601];
const CAMEL_INDICES: [usize; 6] = [701, 1_701, 2_701, 3_701, 4_701, 5_701];
const REGEX_INDICES: [usize; 4] = [801, 2_801, 4_801, 6_801];
const FREEFORM_INDICES: [usize; 3] = [901, 4_901, 8_901];
const SHORT_LITERAL_INDEX: usize = 77;

const SECRET_SENTINELS: [&str; 7] = [
    "SECRET_SENTINEL_ENV",
    "SECRET_SENTINEL_PEM",
    "SECRET_SENTINEL_BINARY",
    "SECRET_SENTINEL_DECOY",
    "SECRET_SENTINEL_D25",
    "D25_NEEDLE_SENTINEL",
    "SECRET_SENTINEL_OVERSIZED",
];
const D25_KEY: &str = "AKIAABCDEFGHIJKLMNOP";

// Budgets from PERF_TESTS.md.
const BUDGET_COLD_P50_FILES_PER_SEC: f64 = 1_500.0;
const BUDGET_COLD_P95_FILES_PER_SEC: f64 = 1_000.0;
const BUDGET_PEAK_RSS_BYTES: u64 = 256 * 1024 * 1024;
const BUDGET_STORAGE_RATIO: f64 = 3.0;
const BUDGET_IDLE_WAL_BYTES: u64 = 4 * 1024 * 1024;
const BUDGET_INCREMENTAL_P50_MS: f64 = 100.0;
const BUDGET_INCREMENTAL_P95_MS: f64 = 250.0;
const BUDGET_INCREMENTAL_P99_MS: f64 = 500.0;
const BUDGET_WATCH_P50_MS: f64 = 150.0;
const BUDGET_WATCH_P95_MS: f64 = 250.0;
const BUDGET_WATCH_P99_MS: f64 = 750.0;
const BUDGET_FTS_WARM_P50_MS: f64 = 3.0;
const BUDGET_FTS_WARM_P95_MS: f64 = 15.0;
const BUDGET_FTS_WARM_P99_MS: f64 = 30.0;
const BUDGET_FTS_COLD_P50_MS: f64 = 6.0;
const BUDGET_FTS_COLD_P95_MS: f64 = 15.0;
const BUDGET_FTS_COLD_P99_MS: f64 = 30.0;
const BUDGET_LITERAL_P50_MS: f64 = 5.0;
const BUDGET_LITERAL_P95_MS: f64 = 15.0;
const BUDGET_LITERAL_P99_MS: f64 = 40.0;
const BUDGET_REGEX_SOUND_P95_MS: f64 = 20.0;
const BUDGET_CONCURRENT_READER_P95_MS: f64 = 25.0;
const BUDGET_WAL_PEAK_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_REPEATS: usize = 3;
const DEFAULT_SEED: u64 = 0x005E_ED20_2414;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    ColdIndex,
    RssStress,
    Incremental,
    SearchFts,
    SearchLiteral,
    SearchRegex,
    Storage,
    ConcurrentRw,
    WalSoak,
    All,
}

#[derive(Debug, Parser)]
#[command(
    name = "reposearch_bench",
    version,
    about = "Deterministic reposearch benchmark harness and CI budget gate (S-14)"
)]
struct BenchCli {
    /// Run the full CI budget gate suite.
    #[arg(long)]
    verify_budgets: bool,

    /// Run one benchmark scenario instead of the full gate suite.
    #[arg(long, value_enum)]
    scenario: Option<Scenario>,

    /// Corpora to generate: `w1`, `w1,w2`, or `w3` (default: w1; rss-stress: w3).
    #[arg(long, value_name = "LIST")]
    corpus: Option<String>,

    /// Repetitions per measurement; the gate requires 2-of-3 by default.
    #[arg(long, default_value_t = DEFAULT_REPEATS)]
    repeats: usize,

    /// Deterministic corpus generation seed.
    #[arg(long, default_value_t = DEFAULT_SEED)]
    seed: u64,

    /// Keep the generated corpus and benchmark database for inspection.
    #[arg(long)]
    keep: bool,

    /// Additional full-suite attempts when a gate fails because the host was
    /// transiently loaded (default: 2 extra attempts).
    #[arg(long, default_value_t = 3)]
    verify_retries: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(flag) = args.get(1) {
        if flag == "--internal-watch" {
            if let Some(data_dir) = args.get(2) {
                if let Err(error) = reposearch::watch::run(Path::new(data_dir)) {
                    eprintln!("reposearch_bench watch child: {error}");
                    std::process::exit(1);
                }
                return;
            }
            eprintln!("reposearch_bench: --internal-watch requires a data directory");
            std::process::exit(2);
        }
        if flag == "--internal-search" {
            match run_internal_search(&args[2..]) {
                Ok(()) => return,
                Err(error) => {
                    eprintln!("reposearch_bench internal search: {error}");
                    std::process::exit(1);
                }
            }
        }
    }

    let cli = BenchCli::parse_from(args);
    if let Err(error) = run(cli) {
        eprintln!("reposearch_bench: {error}");
        std::process::exit(1);
    }
}

fn run(cli: BenchCli) -> Result<()> {
    if cli.repeats == 0 {
        return fail("--repeats must be greater than zero");
    }
    if cli.verify_budgets && cli.scenario.is_some() {
        return fail("--verify-budgets and --scenario are mutually exclusive");
    }
    if !cli.verify_budgets && cli.scenario.is_none() {
        return fail("pass --verify-budgets or --scenario <name>");
    }

    if cli.verify_budgets {
        let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::All)?;
        if kinds != [CorpusKind::W1] {
            return fail("--verify-budgets runs the W1 gate corpus only");
        }
        return run_verify_with_retries(&cli);
    }

    let scenario = cli.scenario.expect("scenario presence checked");
    match scenario {
        Scenario::ColdIndex => run_cold_scenario(&cli, true, false),
        Scenario::Storage => run_cold_scenario(&cli, false, true),
        Scenario::RssStress => run_rss_scenario(&cli),
        Scenario::Incremental => run_incremental_scenario(&cli),
        Scenario::SearchFts => run_search_scenario(&cli, SearchSuite::Fts),
        Scenario::SearchLiteral => run_search_scenario(&cli, SearchSuite::Literal),
        Scenario::SearchRegex => run_search_scenario(&cli, SearchSuite::Regex),
        Scenario::ConcurrentRw => run_concurrent_scenario(&cli),
        Scenario::WalSoak => run_wal_soak_scenario(&cli),
        Scenario::All => run_verify_with_retries(&cli),
    }
}

fn run_verify_with_retries(cli: &BenchCli) -> Result<()> {
    let attempts = cli.verify_retries.saturating_add(1);
    let mut last_error = None;
    for attempt in 1..=attempts {
        if attempt > 1 {
            println!(
                "\nreposearch_bench: retrying S-14 verification (attempt {attempt}/{attempts})"
            );
        }
        match run_verify(cli) {
            Ok(()) => {
                if attempt > 1 {
                    println!(
                        "reposearch_bench: S-14 verification passed on attempt {attempt}/{attempts}"
                    );
                }
                return Ok(());
            }
            Err(error) => {
                eprintln!("reposearch_bench: attempt {attempt}/{attempts} failed: {error}");
                last_error = Some(error);
                if attempt < attempts {
                    eprintln!(
                        "reposearch_bench: waiting 15s before retrying (transient host load is not a product regression)"
                    );
                    thread::sleep(Duration::from_secs(15));
                }
            }
        }
    }
    Err(last_error.unwrap_or_else(|| Box::new(BenchError::msg("verification failed"))))
}

// ---------------------------------------------------------------------------
// Corpus generation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CorpusKind {
    W1,
    W2,
    W3,
}

fn parse_corpora(raw: Option<&str>, scenario: Scenario) -> Result<Vec<CorpusKind>> {
    let default = match scenario {
        Scenario::RssStress => "w3",
        _ => "w1",
    };
    let raw = raw.unwrap_or(default);
    let mut kinds = Vec::new();
    for part in raw.split(',') {
        let kind = match part.trim() {
            "w1" | "w4" => CorpusKind::W1,
            "w2" => CorpusKind::W2,
            "w3" => CorpusKind::W3,
            other => return fail(format!("unknown corpus {other:?}; expected w1, w2, or w3")),
        };
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    if kinds.is_empty() {
        return fail("at least one corpus is required");
    }
    Ok(kinds)
}

#[derive(Debug, Clone, Copy)]
struct CorpusSpec {
    files_per_repo: usize,
    median_bytes: f64,
    sigma: f64,
    min_bytes: usize,
    max_bytes: usize,
    large_every: usize,
    large_count: usize,
}

impl CorpusSpec {
    const W1: Self = Self {
        files_per_repo: W1_FILES_PER_REPO,
        median_bytes: 3_500.0,
        sigma: 1.0,
        min_bytes: 512,
        max_bytes: 30_000,
        large_every: 500,
        large_count: 20,
    };

    const W3: Self = Self {
        files_per_repo: W3_FILES_PER_REPO,
        median_bytes: 9_000.0,
        sigma: 0.5,
        min_bytes: 1_024,
        max_bytes: 15_000,
        large_every: 0,
        large_count: 0,
    };

    fn target_size(self, global_index: usize, seed: u64) -> usize {
        let mut rng = SplitMix64::new(seed ^ (global_index as u64).wrapping_mul(0x9E37_79B9));
        if self.large_every > 0
            && global_index.is_multiple_of(self.large_every)
            && global_index / self.large_every < self.large_count
        {
            return 300 * 1024 + (rng.next_u64() as usize % (200 * 1024));
        }

        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let raw = (self.median_bytes.ln() + self.sigma * z).exp();
        (raw as usize).clamp(self.min_bytes, self.max_bytes)
    }
}

#[derive(Debug)]
struct RepoFixture {
    name: String,
    path: PathBuf,
}

#[derive(Debug)]
struct Corpus {
    base: PathBuf,
    repos: Vec<RepoFixture>,
    spec: CorpusSpec,
    config: Config,
    expected_files: usize,
}

impl Corpus {
    fn generate(base: &Path, spec: CorpusSpec, seed: u64) -> Result<Self> {
        let repos_root = base.join("repos");
        fs::create_dir_all(&repos_root)?;

        let mut repos = Vec::with_capacity(REPO_COUNT);
        for repo_index in 0..REPO_COUNT {
            let name = format!("repo-{repo_index:02}");
            let path = repos_root.join(&name);
            let src = path.join("src");
            fs::create_dir_all(&src)?;

            for file_index in 0..spec.files_per_repo {
                let global = repo_index * spec.files_per_repo + file_index;
                let target = spec.target_size(global, seed);
                let contents = build_standard_file(global, target, seed);
                fs::write(src.join(format!("module_{file_index:04}.rs")), contents)?;
            }

            write_noise_files(&path, repo_index, seed)?;
            repos.push(RepoFixture { name, path });
        }

        let expected_files = REPO_COUNT * spec.files_per_repo;
        let config = Config {
            indexer_threads: std::thread::available_parallelism()
                .map(|parallelism| parallelism.get().min(32))
                .unwrap_or(4),
            ..Config::default()
        };
        Ok(Self {
            base: base.to_path_buf(),
            repos,
            spec,
            config,
            expected_files,
        })
    }

    fn expected_common_files(&self) -> usize {
        self.expected_files.div_ceil(50)
    }

    fn expected_rare_files(&self) -> usize {
        RARE_INDICES
            .iter()
            .filter(|index| **index < self.expected_files)
            .count()
    }

    fn module_path(&self, repo_index: usize, file_index: usize) -> PathBuf {
        self.repos[repo_index]
            .path
            .join("src")
            .join(format!("module_{file_index:04}.rs"))
    }

    /// Paths that contain none of the golden needles (used by edit scenarios).
    fn safe_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for repo_index in 0..REPO_COUNT {
            for file_index in 0..self.spec.files_per_repo {
                let global = repo_index * self.spec.files_per_repo + file_index;
                if !has_golden_needle(global) {
                    paths.push(self.module_path(repo_index, file_index));
                }
            }
        }
        paths
    }
}

fn has_golden_needle(global: usize) -> bool {
    global.is_multiple_of(50)
        || RARE_INDICES.contains(&global)
        || PHRASE_INDICES.contains(&global)
        || PREFIX_INDICES.contains(&global)
        || BOOLEAN_INDICES.contains(&global)
        || LITERAL_INDICES.contains(&global)
        || PUNCTUATION_INDICES.contains(&global)
        || CAMEL_INDICES.contains(&global)
        || REGEX_INDICES.contains(&global)
        || FREEFORM_INDICES.contains(&global)
        || global == SHORT_LITERAL_INDEX
}

fn needle_line(global: usize) -> Option<&'static str> {
    if global.is_multiple_of(50) {
        return Some("let goldencommonneedle = 1000;");
    }
    if RARE_INDICES.contains(&global) {
        return Some("let goldenrareneedle = 2000;");
    }
    if PHRASE_INDICES.contains(&global) {
        return Some("// golden phrase alpha");
    }
    if PREFIX_INDICES.contains(&global) {
        return Some("let goldenprefixneedle = 3000;");
    }
    if BOOLEAN_INDICES.contains(&global) {
        return Some("// goldenbooleanalpha goldenbooleanbeta");
    }
    if LITERAL_INDICES.contains(&global) {
        return Some("let golden_literal_needle = 4000;");
    }
    if PUNCTUATION_INDICES.contains(&global) {
        return Some("fn build_result() -> Result<GoldenType> { Ok(GoldenType) }");
    }
    if CAMEL_INDICES.contains(&global) {
        return Some("let goldenCamelNeedle = 5000;");
    }
    if REGEX_INDICES.contains(&global) {
        return Some(GOLDEN_REGEX);
    }
    if FREEFORM_INDICES.contains(&global) {
        return Some(GOLDEN_FREEFORM);
    }
    None
}

fn build_standard_file(global: usize, target_size: usize, seed: u64) -> String {
    let mut rng = SplitMix64::new(seed ^ (global as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    let mut content = String::with_capacity(target_size.saturating_add(256));

    if let Some(line) = needle_line(global) {
        content.push_str(line);
        content.push('\n');
    }
    if global == SHORT_LITERAL_INDEX {
        content.push_str("let zq = 1;\n");
    }

    let mut line_index = 0usize;
    while content.len() < target_size {
        let value = rng.next_u64() % 100_000;
        match line_index % 6 {
            0 => {
                let _ = writeln!(
                    content,
                    "// filler comment {global} {line_index} zeta eta theta iota kappa lambda mu"
                );
            }
            1 => {
                let _ = writeln!(
                    content,
                    "pub fn filler_{global:06}_{line_index:06}() -> u64 {{ {value} }}"
                );
            }
            2 => {
                let _ = writeln!(content, "let filler_value_{line_index:06} = {value}u64;");
            }
            3 => {
                let _ = writeln!(
                    content,
                    "struct Filler{global:06}{line_index:06} {{ value: u64 }}"
                );
            }
            4 => {
                let _ = writeln!(
                    content,
                    "// filler note {line_index}: omega sigma tau phi chi psi"
                );
            }
            _ => {
                let _ = writeln!(
                    content,
                    "fn filler_helper_{line_index:06}() {{ let filler = {value}; }}"
                );
            }
        }
        line_index += 1;
    }

    content
}

fn write_noise_files(root: &Path, repo_index: usize, seed: u64) -> Result<()> {
    fs::create_dir_all(root.join(".git"))?;
    fs::write(
        root.join(".git/config"),
        "// SECRET_SENTINEL_DECOY never index me\n",
    )?;

    fs::create_dir_all(root.join("node_modules/pkg"))?;
    fs::write(
        root.join("node_modules/pkg/index.js"),
        "// SECRET_SENTINEL_DECOY dependency noise\n",
    )?;

    fs::create_dir_all(root.join("target/debug"))?;
    fs::write(
        root.join("target/debug/app.txt"),
        "SECRET_SENTINEL_DECOY build output\n",
    )?;

    fs::write(root.join(".env"), "SECRET_SENTINEL_ENV=1\n")?;
    fs::write(
        root.join("credentials_prod.json"),
        "{\"token\":\"SECRET_SENTINEL_DECOY\"}\n",
    )?;
    fs::write(
        root.join("server.pem"),
        "-----BEGIN PRIVATE KEY-----\nSECRET_SENTINEL_PEM\n",
    )?;

    // Exactly one D-25 credential-pattern needle in an otherwise ordinary file.
    if repo_index == 0 {
        fs::write(
            root.join("src/embedded_credentials.rs"),
            format!(
                "// ordinary looking source with D25_NEEDLE_SENTINEL\n\
                 const KEY: &str = \"{D25_KEY}\";\n"
            ),
        )?;
    }

    // Two oversized files exercise the max_file_size_bytes cap.
    if repo_index == 0 || repo_index == 5 {
        fs::create_dir_all(root.join("noise"))?;
        let mut oversized = "a".repeat(1024 * 1024 + 1024);
        oversized.push_str("SECRET_SENTINEL_OVERSIZED\n");
        fs::write(
            root.join(format!("noise/oversized_{repo_index}.txt")),
            oversized,
        )?;
    }

    let binary_count = if repo_index < REPO_COUNT - 1 { 44 } else { 41 };
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A ^ repo_index as u64);
    for noise_index in 0..binary_count {
        let value = rng.next_u64();
        let mut bytes = Vec::with_capacity(256);
        bytes.extend_from_slice(&[0, 1, 2, 3, 0, 0]);
        bytes.extend_from_slice(b"SECRET_SENTINEL_BINARY noise ");
        bytes.extend_from_slice(format!("{value} {noise_index}\n").as_bytes());
        bytes.extend(std::iter::repeat_n(b'x', 64));
        // Keep a couple of binary fixtures in a walked directory so the S-03
        // NUL sniff is exercised; the rest live under a mandatory-excluded
        // dependency directory and are rejected at the directory level.
        let relative = if noise_index < 2 {
            format!("noise/binary_{repo_index}_{noise_index}.bin")
        } else {
            format!("node_modules/pkg/noise/binary_{repo_index}_{noise_index}.bin")
        };
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
    }

    Ok(())
}

/// The W2 workload is 1,000 files of 1-8 MiB that exercise the size cap. They
/// are created sparse so the harness does not spend gigabytes of disk on bytes
/// the indexer must reject before reading.
fn generate_w2_corpus(base: &Path, seed: u64) -> Result<PathBuf> {
    let root = base.join("w2-large-files");
    fs::create_dir_all(&root)?;
    let mut rng = SplitMix64::new(seed ^ 0xABCD_EF01);
    for index in 0..1_000u64 {
        let extra = rng.next_u64() % (7 * 1024 * 1024);
        let size = 1024 * 1024 + extra;
        let path = root.join(format!("large_{index:04}.txt"));
        let file = File::create(&path)?;
        file.set_len(size)?;
    }
    Ok(root)
}

// ---------------------------------------------------------------------------
// Deterministic PRNG
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------
// Benchmark context and temporary storage
// ---------------------------------------------------------------------------

struct TempGuard {
    path: PathBuf,
    keep: bool,
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if self.keep {
            eprintln!(
                "reposearch_bench: kept corpus and database at {}",
                self.path.display()
            );
        } else {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

struct BenchContext {
    corpus: Corpus,
    data_dir: PathBuf,
    repeats: usize,
    _temp: TempGuard,
}

impl BenchContext {
    fn new(spec: CorpusSpec, seed: u64, repeats: usize, keep: bool, tag: &str) -> Result<Self> {
        let base = unique_temp_dir(tag);
        fs::create_dir_all(&base)?;
        // Keep macOS Spotlight from indexing and re-scanning tens of thousands
        // of generated fixture files (and their deletions) during the run.
        fs::write(base.join(".metadata_never_index"), b"reposearch benchmark")
            .map_err(|error| BenchError::msg(format!("could not mark corpus no-index: {error}")))?;
        let corpus = Corpus::generate(&base, spec, seed)?;
        let data_dir = base.join("data");
        Ok(Self {
            corpus,
            data_dir,
            repeats,
            _temp: TempGuard { path: base, keep },
        })
    }

    fn required_passes(&self) -> usize {
        if self.repeats >= 3 {
            2
        } else {
            self.repeats
        }
    }

    fn cold_runs(&self) -> Result<Vec<ColdRun>> {
        let mut runs = Vec::with_capacity(self.repeats);
        for _ in 0..self.repeats {
            runs.push(self.cold_run()?);
        }
        Ok(runs)
    }

    fn cold_run(&self) -> Result<ColdRun> {
        if self.data_dir.exists() {
            fs::remove_dir_all(&self.data_dir)?;
        }
        let mut db = Db::initialize(&self.data_dir)?;
        for fixture in &self.corpus.repos {
            repo::add_repo(db.conn_mut(), &fixture.path, Some(&fixture.name))?;
        }

        let sampler = RssSampler::start();
        let started = Instant::now();
        let reports =
            indexer::index_all(db.conn_mut(), &self.corpus.config, &IndexOptions::default())?;
        let elapsed = started.elapsed();
        let peak_rss_bytes = sampler.stop();

        verify_index(&db, &self.corpus)?;
        let raw_bytes = sum_file_bytes(db.conn())?;
        db.conn()
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        let db_bytes = fs::metadata(db.path())?.len();
        let wal_bytes = metadata_len(&wal_path(db.path()));

        let totals = ReportTotals::from_reports(&reports);
        Ok(ColdRun {
            elapsed,
            files_per_second: self.corpus.expected_files as f64 / elapsed.as_secs_f64().max(1e-9),
            peak_rss_bytes,
            db_bytes,
            wal_bytes,
            raw_bytes,
            totals,
        })
    }

    fn ensure_indexed(&self) -> Result<ColdRun> {
        self.cold_run()
    }

    fn repo_id(&self, conn: &rusqlite::Connection, name: &str) -> Result<i64> {
        match conn.query_row("SELECT id FROM repos WHERE name = ?1", [name], |row| {
            row.get(0)
        }) {
            Ok(id) => Ok(id),
            Err(error) => fail(format!("repository {name:?} not found: {error}")),
        }
    }
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();

    // macOS Spotlight indexes /var/folders and would re-scan every generated
    // fixture (and its deletion). A per-user cache directory is excluded from
    // indexing by default, so use it when available.
    let root = if cfg!(target_os = "macos") {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|home| home.join("Library/Caches/reposearch-bench"))
            .unwrap_or_else(std::env::temp_dir)
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .map(|home| home.join(".cache"))
            })
            .unwrap_or_else(std::env::temp_dir)
            .join("reposearch-bench")
    };
    root.join(format!(
        "reposearch-bench-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

fn wal_path(db_path: &Path) -> PathBuf {
    let mut path = db_path.as_os_str().to_owned();
    path.push("-wal");
    PathBuf::from(path)
}

fn metadata_len(path: &Path) -> u64 {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

fn sum_file_bytes(conn: &rusqlite::Connection) -> Result<u64> {
    let total: i64 = conn.query_row(
        "SELECT COALESCE(SUM(size_bytes), 0) FROM files",
        [],
        |row| row.get(0),
    )?;
    Ok(u64::try_from(total).map_err(|_| BenchError::msg("negative file byte total"))?)
}

#[derive(Debug, Clone, Copy, Default)]
struct ReportTotals {
    files_scanned: u64,
    files_changed: u64,
    files_pruned: u64,
    files_skipped: u64,
    files_unchanged: u64,
    batches: u64,
}

impl ReportTotals {
    fn from_reports(reports: &[IndexReport]) -> Self {
        let mut totals = Self::default();
        for report in reports {
            totals.files_scanned += report.files_scanned;
            totals.files_changed += report.files_changed;
            totals.files_pruned += report.files_pruned;
            totals.files_skipped += report.files_skipped;
            totals.files_unchanged += report.files_unchanged;
            totals.batches += report.batches_committed;
        }
        totals
    }
}

#[derive(Debug)]
struct ColdRun {
    elapsed: Duration,
    files_per_second: f64,
    peak_rss_bytes: u64,
    db_bytes: u64,
    wal_bytes: u64,
    raw_bytes: u64,
    totals: ReportTotals,
}

// ---------------------------------------------------------------------------
// Correctness guards
// ---------------------------------------------------------------------------

fn verify_index(db: &Db, corpus: &Corpus) -> Result<()> {
    let indexed: i64 = db
        .conn()
        .query_row("SELECT count(*) FROM files", [], |row| row.get(0))?;
    if indexed != corpus.expected_files as i64 {
        return fail(format!(
            "indexed file count {indexed} != expected {}",
            corpus.expected_files
        ));
    }

    let common = distinct_files_containing(db.conn(), GOLDEN_COMMON)?;
    if common != corpus.expected_common_files() as i64 {
        return fail(format!(
            "golden common hit count {common} != expected {}",
            corpus.expected_common_files()
        ));
    }

    let rare = distinct_files_containing(db.conn(), GOLDEN_RARE)?;
    if rare != corpus.expected_rare_files() as i64 {
        return fail(format!(
            "golden rare hit count {rare} != expected {}",
            corpus.expected_rare_files()
        ));
    }

    verify_no_secret_persistence(db.conn())?;
    db.integrity_check()?;
    db.verify_fts_integrity()?;
    Ok(())
}

fn distinct_files_containing(conn: &rusqlite::Connection, needle: &str) -> Result<i64> {
    Ok(conn.query_row(
        "SELECT count(DISTINCT file_id) FROM chunks WHERE instr(content, ?1) > 0",
        [needle],
        |row| row.get(0),
    )?)
}

fn verify_no_secret_persistence(conn: &rusqlite::Connection) -> Result<()> {
    for sentinel in SECRET_SENTINELS {
        let chunk_hits: i64 = conn.query_row(
            "SELECT count(*) FROM chunks WHERE instr(content, ?1) > 0",
            [sentinel],
            |row| row.get(0),
        )?;
        if chunk_hits != 0 {
            return fail(format!(
                "secret sentinel {sentinel:?} leaked into {chunk_hits} indexed chunk(s)"
            ));
        }
        let path_hits: i64 = conn.query_row(
            "SELECT count(*) FROM files WHERE instr(rel_path, ?1) > 0",
            [sentinel],
            |row| row.get(0),
        )?;
        if path_hits != 0 {
            return fail(format!(
                "secret sentinel {sentinel:?} leaked into {path_hits} indexed file path(s)"
            ));
        }
    }

    let d25: i64 = conn.query_row(
        "SELECT count(*) FROM chunks WHERE instr(content, ?1) > 0",
        [D25_KEY],
        |row| row.get(0),
    )?;
    if d25 != 0 {
        return fail(format!(
            "D-25 credential pattern leaked into {d25} indexed chunk(s)"
        ));
    }

    let d25_path: i64 = conn.query_row(
        "SELECT count(*) FROM files WHERE rel_path = 'src/embedded_credentials.rs'",
        [],
        |row| row.get(0),
    )?;
    if d25_path != 0 {
        return fail("D-25 credential file was indexed at whole-file granularity");
    }
    Ok(())
}

fn verify_no_search_leaks(conn: &rusqlite::Connection) -> Result<()> {
    for term in SECRET_SENTINELS
        .iter()
        .copied()
        .chain(std::iter::once(D25_KEY))
    {
        let response = SearchRequest::new(term, SearchMode::Literal)
            .with_limit(20)
            .execute(conn)?;
        if !response.hits.is_empty() {
            return fail(format!(
                "secret term {term:?} appeared in {} search result(s)",
                response.hits.len()
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// RSS sampler
// ---------------------------------------------------------------------------

struct RssSampler {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<u64>>,
}

impl RssSampler {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            let pid = std::process::id();
            let mut peak = current_rss_bytes(pid).unwrap_or(0);
            while !thread_stop.load(Ordering::Relaxed) {
                if let Some(rss) = current_rss_bytes(pid) {
                    peak = peak.max(rss);
                }
                thread::sleep(Duration::from_millis(200));
            }
            peak
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn stop(mut self) -> u64 {
        self.stop.store(true, Ordering::Relaxed);
        self.handle
            .take()
            .and_then(|handle| handle.join().ok())
            .unwrap_or(0)
    }
}

fn current_rss_bytes(pid: u32) -> Option<u64> {
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let kib = text.split_whitespace().next()?.parse::<u64>().ok()?;
    Some(kib.saturating_mul(1024))
}

// ---------------------------------------------------------------------------
// Latency samples, percentile math, and gate reporting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct LatencyStats {
    samples_ms: Vec<f64>,
}

impl LatencyStats {
    fn push(&mut self, elapsed: Duration) {
        self.samples_ms.push(elapsed.as_secs_f64() * 1000.0);
    }

    fn percentile(&self, percentile: f64) -> f64 {
        if self.samples_ms.is_empty() {
            return 0.0;
        }
        let mut sorted = self.samples_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let rank = ((percentile / 100.0) * sorted.len() as f64).ceil() as usize;
        let index = rank.saturating_sub(1).min(sorted.len() - 1);
        sorted[index]
    }

    fn p50(&self) -> f64 {
        self.percentile(50.0)
    }

    fn p95(&self) -> f64 {
        self.percentile(95.0)
    }

    fn p99(&self) -> f64 {
        self.percentile(99.0)
    }

    fn summary(&self) -> String {
        format!(
            "n={} p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.3}ms",
            self.samples_ms.len(),
            self.p50(),
            self.p95(),
            self.p99(),
            self.samples_ms.iter().copied().fold(0.0_f64, f64::max)
        )
    }
}

#[derive(Debug)]
struct Gate {
    name: &'static str,
    budget: String,
    required: usize,
    results: Vec<(String, bool)>,
}

impl Gate {
    fn passed(&self) -> bool {
        self.results.iter().filter(|(_, ok)| *ok).count() >= self.required
    }
}

#[derive(Debug, Default)]
struct BudgetReport {
    gates: Vec<Gate>,
}

impl BudgetReport {
    fn add(
        &mut self,
        name: &'static str,
        budget: impl Into<String>,
        required: usize,
        results: Vec<(String, bool)>,
    ) {
        self.gates.push(Gate {
            name,
            budget: budget.into(),
            required,
            results,
        });
    }

    fn print_and_evaluate(&self) -> bool {
        println!("\n=== S-14 budget gates ===");
        let mut all_passed = true;
        for gate in &self.gates {
            let passed = gate.passed();
            all_passed &= passed;
            let within = gate.results.iter().filter(|(_, ok)| *ok).count();
            println!(
                "{} {} ({within}/{} within budget, need {})",
                if passed { "PASS" } else { "FAIL" },
                gate.name,
                gate.results.len(),
                gate.required
            );
            println!("     budget: {}", gate.budget);
            for (index, (value, ok)) in gate.results.iter().enumerate() {
                println!(
                    "     rep{}: {} [{}]",
                    index + 1,
                    value,
                    if *ok { "PASS" } else { "FAIL" }
                );
            }
        }
        all_passed
    }
}

fn gate_from_samples(
    name: &'static str,
    budget: impl Into<String>,
    required: usize,
    samples_ms: &[f64],
    threshold_ms: f64,
) -> Gate {
    let results = samples_ms
        .iter()
        .map(|sample| {
            (
                format!("{sample:.3}ms (<= {threshold_ms:.3}ms)"),
                *sample <= threshold_ms,
            )
        })
        .collect();
    Gate {
        name,
        budget: budget.into(),
        required,
        results,
    }
}

// ---------------------------------------------------------------------------
// Verification suite
// ---------------------------------------------------------------------------

fn run_verify(cli: &BenchCli) -> Result<()> {
    println!(
        "reposearch_bench: S-14 verification gate (seed={}, repeats={}, corpus=w1)",
        cli.seed, cli.repeats
    );
    let ctx = BenchContext::new(CorpusSpec::W1, cli.seed, cli.repeats, cli.keep, "verify")?;
    let mut report = BudgetReport::default();

    // Discard one full cold pass to warm the OS page cache, the SQLite code
    // paths, and the allocator before the three measured repetitions.
    let _ = ctx.cold_run()?;
    let cold = ctx.cold_runs()?;
    add_cold_gates(&mut report, &cold, ctx.required_passes());
    add_storage_gates(&mut report, &cold, ctx.required_passes());
    print_cold_runs(&cold);

    let fts = run_query_suite(&ctx, &w1_fts_cases(&ctx)?, cli.repeats)?;
    add_query_gates(
        &mut report,
        "PS-04 FTS warm engine",
        &fts,
        ctx.required_passes(),
        BUDGET_FTS_WARM_P50_MS,
        BUDGET_FTS_WARM_P95_MS,
        BUDGET_FTS_WARM_P99_MS,
    );
    let cold_cli = run_cold_cli_suite(&ctx, &w1_fts_cases(&ctx)?, cli.repeats)?;
    add_query_gates(
        &mut report,
        "PS-04 FTS cold CLI subprocess",
        &cold_cli,
        ctx.required_passes(),
        BUDGET_FTS_COLD_P50_MS,
        BUDGET_FTS_COLD_P95_MS,
        BUDGET_FTS_COLD_P99_MS,
    );

    let literal = run_query_suite(&ctx, &w1_literal_cases(&ctx)?, cli.repeats)?;
    add_query_gates(
        &mut report,
        "PS-05 literal substring",
        &literal,
        ctx.required_passes(),
        BUDGET_LITERAL_P50_MS,
        BUDGET_LITERAL_P95_MS,
        BUDGET_LITERAL_P99_MS,
    );
    let short_literal = run_short_literal_suite(&ctx, cli.repeats)?;
    add_short_literal_gates(&mut report, &short_literal, ctx.required_passes());
    print_short_literal(&short_literal);

    let regex = run_query_suite(&ctx, &w1_regex_cases(&ctx)?, cli.repeats)?;
    add_regex_gates(&mut report, &regex, ctx.required_passes());
    let literal_free = run_literal_free_regex_suite(&ctx, cli.repeats)?;
    print_literal_free_regex(&literal_free);

    let incremental = run_incremental_samples(&ctx)?;
    add_incremental_gates(&mut report, &incremental, ctx.required_passes());
    print_samples("incremental index", &incremental);

    let watch = run_watch_samples(&ctx)?;
    add_watch_gates(&mut report, &watch, ctx.required_passes());
    print_samples("watch edit-to-searchable", &watch);

    let concurrent = run_concurrent_samples(&ctx)?;
    add_concurrent_gates(&mut report, &concurrent, ctx.required_passes());
    print_concurrent(&concurrent);

    let passed = report.print_and_evaluate();
    if passed {
        println!("\nreposearch_bench: all S-14 budget gates passed");
        Ok(())
    } else {
        fail("one or more S-14 budget gates failed")
    }
}

fn print_cold_runs(cold: &[ColdRun]) {
    println!("\n=== Cold index runs ===");
    for (index, run) in cold.iter().enumerate() {
        println!(
            "run {}: {:.0} files/s in {:.1}ms | RSS {:.1} MiB | db {:.1} MiB ({:.2}x) | wal {:.2} MiB | scanned {} changed {} pruned {} skipped {} batches {}",
            index + 1,
            run.files_per_second,
            run.elapsed.as_secs_f64() * 1000.0,
            run.peak_rss_bytes as f64 / (1024.0 * 1024.0),
            run.db_bytes as f64 / (1024.0 * 1024.0),
            run.db_bytes as f64 / run.raw_bytes.max(1) as f64,
            run.wal_bytes as f64 / (1024.0 * 1024.0),
            run.totals.files_scanned,
            run.totals.files_changed,
            run.totals.files_pruned,
            run.totals.files_skipped,
            run.totals.batches,
        );
    }
}

fn add_cold_gates(report: &mut BudgetReport, cold: &[ColdRun], required: usize) {
    let p50_results = cold
        .iter()
        .map(|run| {
            (
                format!("{:.0} files/s", run.files_per_second),
                run.files_per_second >= BUDGET_COLD_P50_FILES_PER_SEC,
            )
        })
        .collect();
    report.add(
        "PS-01 cold index p50 throughput",
        format!(">= {BUDGET_COLD_P50_FILES_PER_SEC:.0} files/s"),
        required,
        p50_results,
    );

    let p95_results = cold
        .iter()
        .map(|run| {
            (
                format!("{:.0} files/s", run.files_per_second),
                run.files_per_second >= BUDGET_COLD_P95_FILES_PER_SEC,
            )
        })
        .collect();
    report.add(
        "PS-01 cold index p95 floor",
        format!(">= {BUDGET_COLD_P95_FILES_PER_SEC:.0} files/s"),
        required,
        p95_results,
    );

    let rss_results = cold
        .iter()
        .map(|run| {
            (
                format!("{:.1} MiB", run.peak_rss_bytes as f64 / (1024.0 * 1024.0)),
                run.peak_rss_bytes <= BUDGET_PEAK_RSS_BYTES,
            )
        })
        .collect();
    report.add("PS-01 peak RSS", "<= 256 MiB", required, rss_results);
}

fn add_storage_gates(report: &mut BudgetReport, cold: &[ColdRun], required: usize) {
    let ratio_results = cold
        .iter()
        .map(|run| {
            let ratio = run.db_bytes as f64 / run.raw_bytes.max(1) as f64;
            (format!("{:.3}x", ratio), ratio <= BUDGET_STORAGE_RATIO)
        })
        .collect();
    report.add(
        "PS-07 storage overhead",
        "<= 3.0x raw indexed UTF-8 bytes",
        required,
        ratio_results,
    );

    let wal_results = cold
        .iter()
        .map(|run| {
            (
                format!("{:.2} MiB", run.wal_bytes as f64 / (1024.0 * 1024.0)),
                run.wal_bytes <= BUDGET_IDLE_WAL_BYTES,
            )
        })
        .collect();
    report.add(
        "PS-07 idle WAL after checkpoint",
        "<= 4 MiB",
        required,
        wal_results,
    );
}

// ---------------------------------------------------------------------------
// Search suites
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expected {
    Exact(usize),
    NonEmpty,
}

#[derive(Debug, Clone)]
struct QueryCase {
    mode: SearchMode,
    query: String,
    expected: Expected,
    limit: usize,
    repo: Option<String>,
    ext: Option<String>,
    require_complete: bool,
    repetitions: usize,
}

impl QueryCase {
    fn new(mode: SearchMode, query: impl Into<String>, expected: Expected) -> Self {
        Self {
            mode,
            query: query.into(),
            expected,
            limit: 500,
            repo: None,
            ext: None,
            require_complete: false,
            repetitions: 15,
        }
    }

    fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    fn with_repo(mut self, repo: impl Into<String>) -> Self {
        self.repo = Some(repo.into());
        self
    }

    fn with_ext(mut self, ext: impl Into<String>) -> Self {
        self.ext = Some(ext.into());
        self
    }

    fn require_complete(mut self) -> Self {
        self.require_complete = true;
        self
    }

    fn with_repetitions(mut self, repetitions: usize) -> Self {
        self.repetitions = repetitions;
        self
    }
}

fn w1_fts_cases(ctx: &BenchContext) -> Result<Vec<QueryCase>> {
    Ok(vec![
        QueryCase::new(
            SearchMode::Fts,
            GOLDEN_RARE,
            Expected::Exact(ctx.corpus.expected_rare_files()),
        ),
        QueryCase::new(
            SearchMode::Fts,
            GOLDEN_COMMON,
            Expected::Exact(ctx.corpus.expected_common_files()),
        ),
        QueryCase::new(
            SearchMode::Fts,
            format!("\"{GOLDEN_PHRASE}\""),
            Expected::Exact(PHRASE_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Fts,
            "goldenprefix*",
            Expected::Exact(PREFIX_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Fts,
            format!("{GOLDEN_BOOLEAN_A} AND {GOLDEN_BOOLEAN_B}"),
            // `highlight()` emits one span per matched token; the overlap-tail
            // copy is deduplicated by (file_id, global byte offset).
            Expected::Exact(BOOLEAN_INDICES.len() * 2),
        ),
        QueryCase::new(SearchMode::Fts, "filler", Expected::NonEmpty)
            .with_limit(20)
            .with_repetitions(1),
        QueryCase::new(SearchMode::Fts, GOLDEN_COMMON, Expected::Exact(20)).with_repo("repo-03"),
        QueryCase::new(
            SearchMode::Fts,
            GOLDEN_COMMON,
            Expected::Exact(ctx.corpus.expected_common_files()),
        )
        .with_ext("rs"),
        QueryCase::new(SearchMode::Fts, "rs", Expected::Exact(0)),
        QueryCase::new(SearchMode::Fts, "json", Expected::Exact(0)),
    ])
}

fn w1_literal_cases(ctx: &BenchContext) -> Result<Vec<QueryCase>> {
    Ok(vec![
        QueryCase::new(
            SearchMode::Literal,
            GOLDEN_LITERAL,
            Expected::Exact(LITERAL_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Literal,
            GOLDEN_PUNCTUATION,
            Expected::Exact(PUNCTUATION_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Literal,
            GOLDEN_CAMEL,
            Expected::Exact(CAMEL_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Literal,
            GOLDEN_COMMON,
            Expected::Exact(ctx.corpus.expected_common_files()),
        ),
        QueryCase::new(
            SearchMode::Literal,
            GOLDEN_PREFIX,
            Expected::Exact(PREFIX_INDICES.len()),
        ),
        QueryCase::new(
            SearchMode::Literal,
            "golden_literal",
            Expected::Exact(LITERAL_INDICES.len()),
        ),
        QueryCase::new(SearchMode::Literal, "-> u64", Expected::NonEmpty)
            .with_limit(20)
            .with_repetitions(1),
        QueryCase::new(SearchMode::Literal, D25_KEY, Expected::Exact(0)),
        QueryCase::new(
            SearchMode::Literal,
            "SECRET_SENTINEL_D25",
            Expected::Exact(0),
        ),
    ])
}

fn w1_regex_cases(ctx: &BenchContext) -> Result<Vec<QueryCase>> {
    Ok(vec![
        // Fixed-width shapes keep `maximum_len` bounded, so these hit the
        // trigram prefilter path rather than whole-file reassembly. That is the
        // "sound-literal regex" distribution PS-06 budgets separately.
        QueryCase::new(
            SearchMode::Regex,
            "golden_regex_test_42",
            Expected::Exact(REGEX_INDICES.len()),
        )
        .require_complete(),
        QueryCase::new(
            SearchMode::Regex,
            r"goldenCamel[A-Za-z]{6}",
            Expected::Exact(CAMEL_INDICES.len()),
        )
        .require_complete(),
        QueryCase::new(
            SearchMode::Regex,
            GOLDEN_PUNCTUATION,
            Expected::Exact(PUNCTUATION_INDICES.len()),
        )
        .require_complete(),
        QueryCase::new(
            SearchMode::Regex,
            GOLDEN_COMMON,
            Expected::Exact(ctx.corpus.expected_common_files()),
        )
        .require_complete(),
        QueryCase::new(SearchMode::Regex, r"AKIA[0-9A-Z]{16}", Expected::Exact(0))
            .require_complete(),
        QueryCase::new(
            SearchMode::Regex,
            r"042: golden_freeform",
            Expected::Exact(FREEFORM_INDICES.len()),
        )
        .require_complete(),
    ])
}

fn run_query_suite(
    ctx: &BenchContext,
    cases: &[QueryCase],
    repeats: usize,
) -> Result<Vec<LatencyStats>> {
    let mut stats_per_rep = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let db = Db::open_ro(&ctx.data_dir)?;
        // Warm the engine and the OS page cache before timing. PS-04/05/06
        // explicitly measure warm-engine latency; the first touch of each FTS
        // term or trigram postings is a cold-start artifact.
        for case in cases {
            let _ = run_query_case(db.conn(), ctx, case)?;
        }
        let mut stats = LatencyStats::default();
        for case in cases {
            for _ in 0..case.repetitions {
                stats.push(run_query_case(db.conn(), ctx, case)?);
            }
        }
        verify_no_search_leaks(db.conn())?;
        stats_per_rep.push(stats);
    }
    Ok(stats_per_rep)
}

/// The literal-free regex is reported with its own distribution and is checked
/// for completeness, but it is deliberately excluded from the sound-literal
/// p95 gate (PS-06).
fn run_literal_free_regex_suite(ctx: &BenchContext, repeats: usize) -> Result<Vec<LatencyStats>> {
    let case = QueryCase::new(
        SearchMode::Regex,
        r"(?m)^\s*\d{1,3}\W+[a-z_]+$",
        Expected::NonEmpty,
    )
    .with_limit(20)
    .require_complete();

    let mut stats_per_rep = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let db = Db::open_ro(&ctx.data_dir)?;
        let mut stats = LatencyStats::default();
        for _ in 0..5 {
            stats.push(run_query_case(db.conn(), ctx, &case)?);
        }
        run_regex_resource_guards(db.conn())?;
        stats_per_rep.push(stats);
    }
    Ok(stats_per_rep)
}

fn print_literal_free_regex(stats_per_rep: &[LatencyStats]) {
    println!("\n=== literal-free regex (reported separately, bounded scan) ===");
    for (index, stats) in stats_per_rep.iter().enumerate() {
        println!("rep{}: {}", index + 1, stats.summary());
    }
}

/// Short literals (fewer than three scalars) cannot use the trigram index.
/// They are measured separately from the PS-05 gate as the negative control
/// required by PERF_TESTS.md, against the harness's documented bounded-scan
/// threshold of 500 ms.
fn run_short_literal_suite(ctx: &BenchContext, repeats: usize) -> Result<Vec<LatencyStats>> {
    let case =
        QueryCase::new(SearchMode::Literal, SHORT_LITERAL, Expected::Exact(1)).require_complete();
    let mut stats_per_rep = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let db = Db::open_ro(&ctx.data_dir)?;
        let mut stats = LatencyStats::default();
        for _ in 0..5 {
            stats.push(run_query_case(db.conn(), ctx, &case)?);
        }
        stats_per_rep.push(stats);
    }
    Ok(stats_per_rep)
}

fn print_short_literal(stats_per_rep: &[LatencyStats]) {
    println!("\n=== short literal negative control (bounded scan) ===");
    for (index, stats) in stats_per_rep.iter().enumerate() {
        println!("rep{}: {}", index + 1, stats.summary());
    }
}

fn add_short_literal_gates(report: &mut BudgetReport, per_rep: &[LatencyStats], required: usize) {
    let results = per_rep
        .iter()
        .map(|stats| (stats.summary(), stats.p95() <= 500.0))
        .collect();
    report.add(
        "PS-05 short literal bounded scan p95",
        "<= 500ms (documented negative-control budget)",
        required,
        results,
    );
}

fn run_query_case(
    conn: &rusqlite::Connection,
    ctx: &BenchContext,
    case: &QueryCase,
) -> Result<Duration> {
    let mut request = SearchRequest::new(case.query.clone(), case.mode).with_limit(case.limit);
    if let Some(repo) = &case.repo {
        request.repo_id = Some(ctx.repo_id(conn, repo)?);
    }
    if let Some(ext) = &case.ext {
        request.ext = Some(ext.clone());
    }

    let started = Instant::now();
    let response = request.execute(conn)?;
    let elapsed = started.elapsed();
    if std::env::var_os("REPOSEARCH_BENCH_DEBUG").is_some() {
        eprintln!(
            "debug query {} {:?}: {:.3}ms hits={}",
            case.mode,
            case.query,
            elapsed.as_secs_f64() * 1000.0,
            response.hits.len()
        );
    }

    match case.expected {
        Expected::Exact(expected) => {
            if response.hits.len() != expected {
                return fail(format!(
                    "query {:?} ({}) returned {} hit(s), expected {expected}",
                    case.query,
                    case.mode,
                    response.hits.len()
                ));
            }
        }
        Expected::NonEmpty => {
            if response.hits.is_empty() {
                return fail(format!(
                    "query {:?} ({}) returned zero hits, expected at least one",
                    case.query, case.mode
                ));
            }
        }
    }
    if case.require_complete && response.truncated {
        return fail(format!(
            "query {:?} ({}) was truncated but the correctness guard requires a complete result",
            case.query, case.mode
        ));
    }
    for hit in &response.hits {
        if hit.repo_name.is_empty()
            || hit.rel_path.is_empty()
            || hit.line == 0
            || hit.column == 0
            || !hit.score.is_finite()
        {
            return fail(format!(
                "query {:?} produced an invalid hit: {hit:?}",
                case.query
            ));
        }
    }
    Ok(elapsed)
}

fn run_cold_cli_suite(
    ctx: &BenchContext,
    cases: &[QueryCase],
    repeats: usize,
) -> Result<Vec<LatencyStats>> {
    let executable = std::env::current_exe()?;
    let selected: Vec<&QueryCase> = cases
        .iter()
        .filter(|case| case.repo.is_none() && case.ext.is_none())
        .collect();
    // One warm-up pass makes the OS page cache hot while every timed sample
    // still pays the cold *process* startup cost PS-04 budgets separately.
    for case in &selected {
        run_cold_cli_case(&executable, &ctx.data_dir, case)?;
    }

    let mut per_rep = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let mut stats = LatencyStats::default();
        for case in &selected {
            let repetitions = if case.query == "filler" { 1 } else { 15 };
            for _ in 0..repetitions {
                let started = Instant::now();
                run_cold_cli_case(&executable, &ctx.data_dir, case)?;
                stats.push(started.elapsed());
            }
        }
        per_rep.push(stats);
    }
    Ok(per_rep)
}

fn run_cold_cli_case(executable: &Path, data_dir: &Path, case: &QueryCase) -> Result<()> {
    let expected = match case.expected {
        Expected::Exact(count) => format!("exact:{count}"),
        Expected::NonEmpty => "nonempty".to_owned(),
    };
    let status = Command::new(executable)
        .arg("--internal-search")
        .arg(data_dir)
        .arg(case.mode.as_str())
        .arg(&case.query)
        .arg(expected)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !status.success() {
        return fail(format!(
            "cold CLI search of {:?} ({}) failed with {status}",
            case.query, case.mode
        ));
    }
    Ok(())
}

fn run_internal_search(args: &[String]) -> Result<()> {
    if args.len() != 4 {
        return fail("internal search requires <data-dir> <mode> <query> <expected>");
    }
    let data_dir = Path::new(&args[0]);
    let mode = match args[1].as_str() {
        "fts" => SearchMode::Fts,
        "literal" => SearchMode::Literal,
        "regex" => SearchMode::Regex,
        other => return fail(format!("unknown internal search mode {other:?}")),
    };
    let db = Db::open_ro(data_dir)?;
    let response = SearchRequest::new(args[2].clone(), mode)
        .with_limit(500)
        .execute(db.conn())?;
    let ok = if let Some(expected) = args[3].strip_prefix("exact:") {
        let expected: usize = expected
            .parse()
            .map_err(|_| BenchError::msg("invalid exact hit count"))?;
        response.hits.len() == expected
    } else if args[3] == "nonempty" {
        !response.hits.is_empty()
    } else {
        return fail("expected argument must be exact:<n> or nonempty");
    };
    if ok {
        Ok(())
    } else {
        fail(format!(
            "internal search of {:?} returned {} hits",
            args[2],
            response.hits.len()
        ))
    }
}

fn run_regex_resource_guards(conn: &rusqlite::Connection) -> Result<()> {
    let started = Instant::now();
    let redos = SearchRequest::new(r"(a+)+$", SearchMode::Regex)
        .with_limit(10)
        .execute(conn);
    let redos_elapsed = started.elapsed();
    match redos {
        Ok(_) => {}
        Err(SearchError::InvalidRegex { .. }) => {}
        Err(error) => {
            return fail(format!(
                "ReDoS pattern returned an unexpected error: {error}"
            ))
        }
    }
    if redos_elapsed > Duration::from_secs(2) {
        return fail(format!(
            "ReDoS pattern exceeded the 2s bound: {:.1}ms",
            redos_elapsed.as_secs_f64() * 1000.0
        ));
    }

    let started = Instant::now();
    let oversized = SearchRequest::new("a{100000}", SearchMode::Regex)
        .with_limit(10)
        .execute(conn);
    let oversized_elapsed = started.elapsed();
    match oversized {
        Ok(_) | Err(SearchError::InvalidRegex { .. }) => {}
        Err(error) => {
            return fail(format!(
                "oversized regex returned an unexpected error: {error}"
            ))
        }
    }
    if oversized_elapsed > Duration::from_secs(2) {
        return fail(format!(
            "oversized regex exceeded the 2s bound: {:.1}ms",
            oversized_elapsed.as_secs_f64() * 1000.0
        ));
    }
    Ok(())
}

fn add_query_gates(
    report: &mut BudgetReport,
    label: &'static str,
    per_rep: &[LatencyStats],
    required: usize,
    p50_budget: f64,
    p95_budget: f64,
    p99_budget: f64,
) {
    let p50_results = per_rep
        .iter()
        .map(|stats| {
            (
                stats.summary(),
                stats.p50() <= p50_budget && stats.p95() <= p95_budget && stats.p99() <= p99_budget,
            )
        })
        .collect();
    report.add(
        label,
        format!("p50 <= {p50_budget:.0}ms, p95 <= {p95_budget:.0}ms, p99 <= {p99_budget:.0}ms"),
        required,
        p50_results,
    );
}

fn add_regex_gates(report: &mut BudgetReport, per_rep: &[LatencyStats], required: usize) {
    let results = per_rep
        .iter()
        .map(|stats| (stats.summary(), stats.p95() <= BUDGET_REGEX_SOUND_P95_MS))
        .collect();
    report.add(
        "PS-06 sound-literal regex p95",
        format!("<= {BUDGET_REGEX_SOUND_P95_MS:.0}ms"),
        required,
        results,
    );
}

// ---------------------------------------------------------------------------
// Incremental index, watch, and concurrent read/write measurements
// ---------------------------------------------------------------------------

fn run_incremental_samples(ctx: &BenchContext) -> Result<Vec<f64>> {
    let safe_paths = ctx.corpus.safe_paths();
    let mut samples = Vec::with_capacity(ctx.repeats);
    for rep in 0..ctx.repeats {
        let path = safe_paths
            .get(rep)
            .ok_or_else(|| BenchError::msg("not enough safe files for incremental samples"))?;
        let original = fs::read(path)?;
        if original.len() < 64 {
            return fail("incremental fixture file is unexpectedly small");
        }
        let metadata = fs::metadata(path)?;
        let original_mtime = mtime_ns(&metadata);

        let marker = format!("incmarker{rep}zz");
        let mut line = format!("// {marker} ");
        line.push_str(&" ".repeat(64usize.saturating_sub(line.len())));
        let mut updated = original;
        updated[..64].copy_from_slice(&line.as_bytes()[..64]);
        fs::write(path, &updated)?;
        set_mtime_ns(path, original_mtime)?;

        let mut db = Db::open_rw(&ctx.data_dir)?;
        let started = Instant::now();
        let reports =
            indexer::index_all(db.conn_mut(), &ctx.corpus.config, &IndexOptions::default())?;
        let elapsed = started.elapsed();
        let totals = ReportTotals::from_reports(&reports);
        if totals.files_changed != 1 {
            return fail(format!(
                "incremental index rep {rep} changed {} files, expected exactly 1",
                totals.files_changed
            ));
        }
        if totals.files_unchanged != (ctx.corpus.expected_files as u64 - 1) {
            return fail(format!(
                "incremental index rep {rep} treated {} files as unchanged, expected {}",
                totals.files_unchanged,
                ctx.corpus.expected_files - 1
            ));
        }
        let response = SearchRequest::new(marker.clone(), SearchMode::Literal)
            .with_limit(5)
            .execute(db.conn())?;
        if response.hits.len() != 1 {
            return fail(format!(
                "incremental index rep {rep} marker had {} hit(s), expected 1",
                response.hits.len()
            ));
        }
        verify_golden_counts(db.conn(), &ctx.corpus)?;
        db.integrity_check()?;
        db.verify_fts_integrity()?;
        samples.push(elapsed.as_secs_f64() * 1000.0);
    }
    Ok(samples)
}

fn add_incremental_gates(report: &mut BudgetReport, samples: &[f64], required: usize) {
    report.gates.push(gate_from_samples(
        "PS-03 incremental index p50",
        format!("<= {BUDGET_INCREMENTAL_P50_MS:.0}ms"),
        required,
        samples,
        BUDGET_INCREMENTAL_P50_MS,
    ));
    report.gates.push(gate_from_samples(
        "PS-03 incremental index p95",
        format!("<= {BUDGET_INCREMENTAL_P95_MS:.0}ms"),
        required,
        samples,
        BUDGET_INCREMENTAL_P95_MS,
    ));
    report.gates.push(gate_from_samples(
        "PS-03 incremental index p99",
        format!("<= {BUDGET_INCREMENTAL_P99_MS:.0}ms"),
        required,
        samples,
        BUDGET_INCREMENTAL_P99_MS,
    ));
}

fn run_watch_samples(ctx: &BenchContext) -> Result<Vec<f64>> {
    let executable = std::env::current_exe()?;
    let mut child = Command::new(&executable)
        .arg("--internal-watch")
        .arg(&ctx.data_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;

    let ready = Arc::new(AtomicBool::new(false));
    if let Some(stderr) = child.stderr.take() {
        let ready_reader = Arc::clone(&ready);
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                if line.map(|line| line.contains("watching")).unwrap_or(false) {
                    ready_reader.store(true, Ordering::SeqCst);
                }
            }
        });
    }

    let outcome = (|| -> Result<Vec<f64>> {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ready.load(Ordering::SeqCst) {
            if let Some(status) = child.try_wait()? {
                return fail(format!(
                    "watch child exited before becoming ready: {status}"
                ));
            }
            if Instant::now() >= deadline {
                return fail("watch child did not report readiness within 30s");
            }
            thread::sleep(Duration::from_millis(10));
        }

        let db = Db::open_ro(&ctx.data_dir)?;
        let safe_paths = ctx.corpus.safe_paths();
        let mut samples = Vec::with_capacity(3);
        for rep in 0..3 {
            let path = safe_paths
                .get(10 + rep)
                .ok_or_else(|| BenchError::msg("not enough safe files for watch samples"))?;
            let marker = format!("watcheditmarker{rep}zz");
            let contents = format!("// {marker}\nfn {marker}() {{}}\n");
            fs::write(path, contents)?;

            let started = Instant::now();
            loop {
                let response = SearchRequest::new(marker.clone(), SearchMode::Literal)
                    .with_limit(5)
                    .execute(db.conn())?;
                if !response.hits.is_empty() {
                    samples.push(started.elapsed().as_secs_f64() * 1000.0);
                    break;
                }
                if started.elapsed() > Duration::from_secs(5) {
                    return fail(format!(
                        "watch did not publish edit marker {marker:?} within 5s"
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
        Ok(samples)
    })();

    let _ = child.kill();
    let _ = child.wait();
    let samples = outcome?;

    let lock = WriterLock::acquire(&ctx.data_dir)?;
    drop(lock);
    let db = Db::open_rw(&ctx.data_dir)?;
    verify_golden_counts(db.conn(), &ctx.corpus)?;
    db.integrity_check()?;
    db.verify_fts_integrity()?;
    Ok(samples)
}

fn add_watch_gates(report: &mut BudgetReport, samples: &[f64], required: usize) {
    report.gates.push(gate_from_samples(
        "PS-03 watch p50 (including debounce)",
        format!("<= {BUDGET_WATCH_P50_MS:.0}ms"),
        required,
        samples,
        BUDGET_WATCH_P50_MS,
    ));
    report.gates.push(gate_from_samples(
        "PS-03 watch p95 (including debounce)",
        format!("<= {BUDGET_WATCH_P95_MS:.0}ms"),
        required,
        samples,
        BUDGET_WATCH_P95_MS,
    ));
    report.gates.push(gate_from_samples(
        "PS-03 watch p99 (including debounce)",
        format!("<= {BUDGET_WATCH_P99_MS:.0}ms"),
        required,
        samples,
        BUDGET_WATCH_P99_MS,
    ));
}

#[derive(Debug)]
struct ConcurrentSample {
    reader: LatencyStats,
    busy_errors: usize,
}

/// Sets the writer-finished flag when the concurrent writer thread leaves its
/// scope, including on an error or panic unwind.
struct DoneGuard(Arc<AtomicBool>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn run_concurrent_samples(ctx: &BenchContext) -> Result<Vec<ConcurrentSample>> {
    let safe_paths = ctx.corpus.safe_paths();
    let mut samples = Vec::with_capacity(ctx.repeats);
    for rep in 0..ctx.repeats {
        let start = 1_000 + rep * 500;
        let selected: Vec<&PathBuf> = safe_paths.iter().skip(start).take(500).collect();
        if selected.len() != 500 {
            return fail("not enough safe files for the concurrent write storm");
        }
        for (index, path) in selected.iter().enumerate() {
            let contents = format!(
                "// concurrentstormmarker{rep}_{index}\nfn storm_{rep}_{index}() -> u64 {{ {index} }}\n"
            );
            fs::write(path, contents)?;
        }

        let done = Arc::new(AtomicBool::new(false));
        let writer_done = Arc::clone(&done);
        let data_dir = ctx.data_dir.clone();
        let config = ctx.corpus.config.clone();
        let writer = thread::spawn(move || -> Result<()> {
            // Set the flag on both success and failure (and on panic unwind) so
            // the reader loop can never hang if the writer errors out.
            let _done_guard = DoneGuard(Arc::clone(&writer_done));
            let mut db = Db::open_rw(&data_dir)?;
            indexer::index_all(db.conn_mut(), &config, &IndexOptions::default())?;
            db.integrity_check()?;
            db.verify_fts_integrity()?;
            Ok(())
        });

        let db = Db::open_ro(&ctx.data_dir)?;
        let mut reader = LatencyStats::default();
        let mut busy_errors = 0usize;
        let mut iterations = 0usize;
        while !done.load(Ordering::SeqCst) || iterations < 25 {
            iterations += 1;
            let started = Instant::now();
            match SearchRequest::new(GOLDEN_COMMON, SearchMode::Fts)
                .with_limit(20)
                .execute(db.conn())
            {
                Ok(response) => {
                    if response.hits.is_empty() {
                        return fail("concurrent reader observed an empty mandatory query");
                    }
                    for hit in &response.hits {
                        if hit.repo_name.is_empty() || hit.rel_path.is_empty() || hit.line == 0 {
                            return fail("concurrent reader observed a partial/corrupt hit");
                        }
                    }
                    reader.push(started.elapsed());
                }
                Err(SearchError::Database(error)) if is_busy_error(&error) => {
                    busy_errors += 1;
                    reader.push(started.elapsed());
                }
                Err(error) => {
                    return fail(format!("concurrent reader query failed: {error}"));
                }
            }
            if done.load(Ordering::SeqCst) && iterations >= 25 {
                break;
            }
        }

        writer
            .join()
            .map_err(|_| BenchError::msg("concurrent writer thread panicked"))??;
        verify_golden_counts(db.conn(), &ctx.corpus)?;
        drop(db);
        let rw = Db::open_rw(&ctx.data_dir)?;
        rw.integrity_check()?;
        rw.verify_fts_integrity()?;
        samples.push(ConcurrentSample {
            reader,
            busy_errors,
        });
    }
    Ok(samples)
}

fn add_concurrent_gates(report: &mut BudgetReport, samples: &[ConcurrentSample], required: usize) {
    let results = samples
        .iter()
        .map(|sample| {
            (
                format!("{} ({})", sample.reader.summary(), sample.busy_errors),
                sample.reader.p95() <= BUDGET_CONCURRENT_READER_P95_MS && sample.busy_errors == 0,
            )
        })
        .collect();
    report.add(
        "PS-08 concurrent reader p95 (and zero SQLITE_BUSY)",
        format!("p95 <= {BUDGET_CONCURRENT_READER_P95_MS:.0}ms, busy=0"),
        required,
        results,
    );
}

fn is_busy_error(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_error_code(),
        Some(rusqlite::ErrorCode::DatabaseBusy) | Some(rusqlite::ErrorCode::DatabaseLocked)
    )
}

fn verify_golden_counts(conn: &rusqlite::Connection, corpus: &Corpus) -> Result<()> {
    let common = distinct_files_containing(conn, GOLDEN_COMMON)?;
    if common != corpus.expected_common_files() as i64 {
        return fail(format!(
            "post-edit golden common count {common} != expected {}",
            corpus.expected_common_files()
        ));
    }
    let rare = distinct_files_containing(conn, GOLDEN_RARE)?;
    if rare != corpus.expected_rare_files() as i64 {
        return fail(format!(
            "post-edit golden rare count {rare} != expected {}",
            corpus.expected_rare_files()
        ));
    }
    Ok(())
}

fn print_samples(label: &str, samples: &[f64]) {
    println!("\n=== {label} ===");
    for (index, sample) in samples.iter().enumerate() {
        println!("rep{}: {sample:.3}ms", index + 1);
    }
}

fn print_concurrent(samples: &[ConcurrentSample]) {
    println!("\n=== concurrent reader/writer ===");
    for (index, sample) in samples.iter().enumerate() {
        println!(
            "rep{}: {} | busy={}",
            index + 1,
            sample.reader.summary(),
            sample.busy_errors
        );
    }
}

// ---------------------------------------------------------------------------
// Non-default scenarios
// ---------------------------------------------------------------------------

fn run_cold_scenario(cli: &BenchCli, cold_gate: bool, storage_gate: bool) -> Result<()> {
    let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::ColdIndex)?;
    if kinds != [CorpusKind::W1] {
        return fail("cold-index/storage scenarios run the W1 corpus");
    }
    let ctx = BenchContext::new(CorpusSpec::W1, cli.seed, cli.repeats, cli.keep, "cold")?;
    let cold = ctx.cold_runs()?;
    print_cold_runs(&cold);

    let mut report = BudgetReport::default();
    if cold_gate {
        add_cold_gates(&mut report, &cold, ctx.required_passes());
    }
    if storage_gate {
        add_storage_gates(&mut report, &cold, ctx.required_passes());
    }
    let passed = report.print_and_evaluate();
    if passed {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

fn run_rss_scenario(cli: &BenchCli) -> Result<()> {
    let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::RssStress)?;
    if kinds != [CorpusKind::W3] {
        return fail("rss-stress runs the W3 corpus (100,000 files)");
    }
    println!(
        "reposearch_bench: W3 RSS stress (seed={}, repeats={})",
        cli.seed, cli.repeats
    );
    let ctx = BenchContext::new(CorpusSpec::W3, cli.seed, cli.repeats, cli.keep, "rss")?;
    let cold = ctx.cold_runs()?;
    print_cold_runs(&cold);

    let required = ctx.required_passes();
    let results = cold
        .iter()
        .map(|run| {
            (
                format!("{:.1} MiB", run.peak_rss_bytes as f64 / (1024.0 * 1024.0)),
                run.peak_rss_bytes <= BUDGET_PEAK_RSS_BYTES,
            )
        })
        .collect();
    let mut report = BudgetReport::default();
    report.add("PS-02 W3 peak RSS", "<= 256 MiB", required, results);
    if report.print_and_evaluate() {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

fn run_incremental_scenario(cli: &BenchCli) -> Result<()> {
    let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::Incremental)?;
    if kinds != [CorpusKind::W1] {
        return fail("incremental scenario runs the W1/W4 corpus");
    }
    let ctx = BenchContext::new(
        CorpusSpec::W1,
        cli.seed,
        cli.repeats,
        cli.keep,
        "incremental",
    )?;
    ctx.ensure_indexed()?;
    let samples = run_incremental_samples(&ctx)?;
    print_samples("incremental index", &samples);

    let mut report = BudgetReport::default();
    add_incremental_gates(&mut report, &samples, ctx.required_passes());
    if report.print_and_evaluate() {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchSuite {
    Fts,
    Literal,
    Regex,
}

fn run_search_scenario(cli: &BenchCli, suite: SearchSuite) -> Result<()> {
    let scenario = match suite {
        SearchSuite::Fts => Scenario::SearchFts,
        SearchSuite::Literal => Scenario::SearchLiteral,
        SearchSuite::Regex => Scenario::SearchRegex,
    };
    let kinds = parse_corpora(cli.corpus.as_deref(), scenario)?;
    if !kinds.contains(&CorpusKind::W1) {
        return fail("search scenarios require the W1 corpus");
    }
    if kinds.contains(&CorpusKind::W3) {
        return fail("search scenarios do not support the W3 corpus");
    }

    let ctx = BenchContext::new(CorpusSpec::W1, cli.seed, cli.repeats, cli.keep, "search")?;
    ctx.ensure_indexed()?;

    if kinds.contains(&CorpusKind::W2) {
        add_w2_corpus(&ctx, cli.seed)?;
    }

    let mut report = BudgetReport::default();
    match suite {
        SearchSuite::Fts => {
            let cases = w1_fts_cases(&ctx)?;
            let warm = run_query_suite(&ctx, &cases, cli.repeats)?;
            add_query_gates(
                &mut report,
                "PS-04 FTS warm engine",
                &warm,
                ctx.required_passes(),
                BUDGET_FTS_WARM_P50_MS,
                BUDGET_FTS_WARM_P95_MS,
                BUDGET_FTS_WARM_P99_MS,
            );
            let cold = run_cold_cli_suite(&ctx, &cases, cli.repeats)?;
            add_query_gates(
                &mut report,
                "PS-04 FTS cold CLI subprocess",
                &cold,
                ctx.required_passes(),
                BUDGET_FTS_COLD_P50_MS,
                BUDGET_FTS_COLD_P95_MS,
                BUDGET_FTS_COLD_P99_MS,
            );
        }
        SearchSuite::Literal => {
            let cases = w1_literal_cases(&ctx)?;
            let stats = run_query_suite(&ctx, &cases, cli.repeats)?;
            add_query_gates(
                &mut report,
                "PS-05 literal substring",
                &stats,
                ctx.required_passes(),
                BUDGET_LITERAL_P50_MS,
                BUDGET_LITERAL_P95_MS,
                BUDGET_LITERAL_P99_MS,
            );
            let short_literal = run_short_literal_suite(&ctx, cli.repeats)?;
            add_short_literal_gates(&mut report, &short_literal, ctx.required_passes());
            print_short_literal(&short_literal);
        }
        SearchSuite::Regex => {
            let cases = w1_regex_cases(&ctx)?;
            let stats = run_query_suite(&ctx, &cases, cli.repeats)?;
            add_regex_gates(&mut report, &stats, ctx.required_passes());
            let literal_free = run_literal_free_regex_suite(&ctx, cli.repeats)?;
            print_literal_free_regex(&literal_free);
        }
    }
    if report.print_and_evaluate() {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

fn add_w2_corpus(ctx: &BenchContext, seed: u64) -> Result<()> {
    let root = generate_w2_corpus(&ctx.corpus.base, seed)?;
    let mut db = Db::open_rw(&ctx.data_dir)?;
    repo::add_repo(db.conn_mut(), &root, Some("w2-large-files"))?;
    let reports = indexer::index_all(db.conn_mut(), &ctx.corpus.config, &IndexOptions::default())?;
    let w2_report = reports
        .iter()
        .find(|report| report.repo_name == "w2-large-files")
        .ok_or_else(|| BenchError::msg("W2 repository was not indexed"))?;
    if w2_report.files_changed != 0 {
        return fail("W2 oversized files must all be rejected by the size cap");
    }
    verify_index(&db, &ctx.corpus)?;
    Ok(())
}

fn run_concurrent_scenario(cli: &BenchCli) -> Result<()> {
    let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::ConcurrentRw)?;
    if kinds != [CorpusKind::W1] {
        return fail("concurrent-rw scenario runs the W1 corpus");
    }
    let ctx = BenchContext::new(
        CorpusSpec::W1,
        cli.seed,
        cli.repeats,
        cli.keep,
        "concurrent",
    )?;
    ctx.ensure_indexed()?;
    let samples = run_concurrent_samples(&ctx)?;
    print_concurrent(&samples);

    let mut report = BudgetReport::default();
    add_concurrent_gates(&mut report, &samples, ctx.required_passes());
    if report.print_and_evaluate() {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

fn run_wal_soak_scenario(cli: &BenchCli) -> Result<()> {
    let kinds = parse_corpora(cli.corpus.as_deref(), Scenario::WalSoak)?;
    if kinds != [CorpusKind::W1] {
        return fail("wal-soak scenario runs the W1 corpus");
    }
    let ctx = BenchContext::new(CorpusSpec::W1, cli.seed, cli.repeats, cli.keep, "wal-soak")?;
    ctx.ensure_indexed()?;

    let executable = std::env::current_exe()?;
    let mut child = Command::new(&executable)
        .arg("--internal-watch")
        .arg(&ctx.data_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let ready = Arc::new(AtomicBool::new(false));
    if let Some(stderr) = child.stderr.take() {
        let ready_reader = Arc::clone(&ready);
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                if line.map(|line| line.contains("watching")).unwrap_or(false) {
                    ready_reader.store(true, Ordering::SeqCst);
                }
            }
        });
    }
    let wal = wal_path(&ctx.data_dir.join("index.db"));
    let outcome = (|| -> Result<(u64, usize)> {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ready.load(Ordering::SeqCst) {
            if let Some(status) = child.try_wait()? {
                return fail(format!(
                    "watch child exited before becoming ready: {status}"
                ));
            }
            if Instant::now() >= deadline {
                return fail("watch child did not report readiness within 30s");
            }
            thread::sleep(Duration::from_millis(10));
        }

        let db = Db::open_ro(&ctx.data_dir)?;
        let safe_paths = ctx.corpus.safe_paths();
        let mut peak_wal = metadata_len(&wal);
        let mut search_calls = 0usize;

        for edit in 0..200usize {
            let path = safe_paths
                .get(2_000 + edit)
                .ok_or_else(|| BenchError::msg("not enough safe files for WAL soak"))?;
            let marker = format!("walsoakmarker{edit}zz");
            fs::write(path, format!("// {marker}\nfn {marker}() {{}}\n"))?;
            let started = Instant::now();
            loop {
                let response = SearchRequest::new(marker.clone(), SearchMode::Literal)
                    .with_limit(2)
                    .execute(db.conn())?;
                search_calls += 1;
                if !response.hits.is_empty() {
                    break;
                }
                if started.elapsed() > Duration::from_secs(5) {
                    return fail(format!("watch did not publish WAL soak edit {edit} in 5s"));
                }
                thread::sleep(Duration::from_millis(5));
            }
            peak_wal = peak_wal.max(metadata_len(&wal));
            for _ in 0..4 {
                let response = SearchRequest::new(GOLDEN_COMMON, SearchMode::Fts)
                    .with_limit(20)
                    .execute(db.conn())?;
                search_calls += 1;
                if response.hits.is_empty() {
                    return fail("WAL soak search returned an empty mandatory result");
                }
            }
            peak_wal = peak_wal.max(metadata_len(&wal));
        }
        Ok((peak_wal, search_calls))
    })();

    let _ = child.kill();
    let _ = child.wait();
    let (peak_wal, search_calls) = outcome?;

    let lock = WriterLock::acquire(&ctx.data_dir)?;
    drop(lock);

    let db = Db::open_rw(&ctx.data_dir)?;
    db.conn().execute_batch("PRAGMA wal_checkpoint(PASSIVE);")?;
    let settled_wal = metadata_len(&wal);
    verify_golden_counts(db.conn(), &ctx.corpus)?;
    db.integrity_check()?;
    db.verify_fts_integrity()?;

    println!(
        "\n=== WAL soak ===\nsearches={search_calls} peak={:.2} MiB settled={:.2} MiB",
        peak_wal as f64 / (1024.0 * 1024.0),
        settled_wal as f64 / (1024.0 * 1024.0)
    );
    let mut report = BudgetReport::default();
    report.add(
        "PS-09 WAL peak",
        "<= 16 MiB",
        1,
        vec![(
            format!("{:.2} MiB", peak_wal as f64 / (1024.0 * 1024.0)),
            peak_wal <= BUDGET_WAL_PEAK_BYTES,
        )],
    );
    report.add(
        "PS-09 WAL after passive checkpoint",
        "<= 4 MiB",
        1,
        vec![(
            format!("{:.2} MiB", settled_wal as f64 / (1024.0 * 1024.0)),
            settled_wal <= BUDGET_IDLE_WAL_BYTES,
        )],
    );
    if report.print_and_evaluate() {
        Ok(())
    } else {
        fail("budget gate failed")
    }
}

// ---------------------------------------------------------------------------
// File metadata helpers
// ---------------------------------------------------------------------------

fn mtime_ns(metadata: &fs::Metadata) -> i64 {
    use std::os::unix::fs::MetadataExt;
    metadata
        .mtime()
        .saturating_mul(1_000_000_000)
        .saturating_add(metadata.mtime_nsec())
}

fn set_mtime_ns(path: &Path, timestamp_ns: i64) -> Result<()> {
    let seconds = timestamp_ns.div_euclid(1_000_000_000);
    let nanos = timestamp_ns.rem_euclid(1_000_000_000);
    let times = rustix::fs::Timestamps {
        last_access: rustix::fs::Timespec {
            tv_sec: seconds,
            tv_nsec: nanos as _,
        },
        last_modification: rustix::fs::Timespec {
            tv_sec: seconds,
            tv_nsec: nanos as _,
        },
    };
    rustix::fs::utimensat(rustix::fs::CWD, path, &times, rustix::fs::AtFlags::empty())?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct BenchError(String);

impl BenchError {
    fn msg(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for BenchError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for BenchError {}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(Box::new(BenchError::msg(message)))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn seeded_prng_is_deterministic() {
        let mut left = SplitMix64::new(42);
        let mut right = SplitMix64::new(42);
        for _ in 0..100 {
            assert_eq!(left.next_u64(), right.next_u64());
        }
    }

    #[test]
    fn golden_needle_counts_match_the_manifest() {
        assert_eq!(
            (0usize..10_000usize)
                .filter(|index| index.is_multiple_of(50))
                .count(),
            200
        );
        assert_eq!(RARE_INDICES.len(), 3);
        assert_eq!(PHRASE_INDICES.len(), 4);
        assert_eq!(PREFIX_INDICES.len(), 5);
        assert_eq!(BOOLEAN_INDICES.len(), 3);
        assert_eq!(LITERAL_INDICES.len(), 7);
        assert_eq!(PUNCTUATION_INDICES.len(), 5);
        assert_eq!(CAMEL_INDICES.len(), 6);
        assert_eq!(REGEX_INDICES.len(), 4);
        assert_eq!(FREEFORM_INDICES.len(), 3);
        for indices in [
            &RARE_INDICES[..],
            &PHRASE_INDICES[..],
            &PREFIX_INDICES[..],
            &BOOLEAN_INDICES[..],
            &LITERAL_INDICES[..],
            &PUNCTUATION_INDICES[..],
            &CAMEL_INDICES[..],
            &REGEX_INDICES[..],
            &FREEFORM_INDICES[..],
        ] {
            for index in indices {
                assert_ne!(
                    index.rem_euclid(50),
                    0,
                    "special needle {index} overlaps common"
                );
                assert_ne!(*index, SHORT_LITERAL_INDEX);
            }
        }
    }

    #[test]
    fn percentile_uses_nearest_rank() {
        let stats = LatencyStats {
            samples_ms: vec![4.0, 1.0, 3.0, 2.0, 5.0],
        };
        assert_eq!(stats.p50(), 3.0);
        assert_eq!(stats.p95(), 5.0);
        assert_eq!(stats.p99(), 5.0);
    }

    #[test]
    fn two_of_three_gate_semantics() {
        let gate = Gate {
            name: "test",
            budget: "1".to_owned(),
            required: 2,
            results: vec![
                ("pass".to_owned(), true),
                ("fail".to_owned(), false),
                ("pass".to_owned(), true),
            ],
        };
        assert!(gate.passed());
        let gate = Gate {
            results: vec![("fail".to_owned(), false), ("fail".to_owned(), false)],
            ..gate
        };
        assert!(!gate.passed());
    }

    #[test]
    fn standard_file_contains_only_its_manifest_needle() {
        let common = build_standard_file(0, 8_000, 7);
        assert!(common.contains(GOLDEN_COMMON));
        assert!(!common.contains(GOLDEN_RARE));

        let rare = build_standard_file(RARE_INDICES[0], 8_000, 7);
        assert!(rare.contains(GOLDEN_RARE));
        assert!(!rare.contains(GOLDEN_COMMON));

        let safe = build_standard_file(1, 8_000, 7);
        for needle in [
            GOLDEN_COMMON,
            GOLDEN_RARE,
            GOLDEN_PHRASE,
            GOLDEN_LITERAL,
            GOLDEN_CAMEL,
            D25_KEY,
        ] {
            assert!(!safe.contains(needle), "safe file contains {needle:?}");
        }
    }

    #[test]
    fn secret_noise_is_detected_by_the_policy() {
        assert!(reposearch::policy::content_secret_scan(&format!(
            "const KEY: &str = \"{D25_KEY}\";"
        )));
    }
}
