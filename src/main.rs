#![forbid(unsafe_code)]

use clap::Parser;
use reposearch::{
    cli::{self, Cli, Command},
    config,
    db::lock::WriterLock,
    error::Result,
    mcp,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("reposearch: {error}");
        std::process::exit(error.exit_code());
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let data_dir = config::resolve_data_dir(cli.data_dir.as_deref())?;

    // D-17: every short-lived writer acquires the advisory writer lock exactly
    // once and holds it for the full process lifetime. `watch` acquires and
    // holds the same lock inside `watch::run`, because its guard must outlive
    // every debounce burst (see the dispatch arm below).
    let _writer_lock = if is_writer_command(&cli.command) {
        Some(WriterLock::acquire(&data_dir)?)
    } else {
        None
    };

    if matches!(cli.command, Command::Init) {
        return cli::init::run(&data_dir);
    }

    // Load and validate configuration once for every command.
    let config = config::load(&data_dir)?;
    if !matches!(cli.command, Command::Search(_)) || std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .try_init()
            .ok();
    }

    match cli.command {
        Command::Init => unreachable!("init handled above"),
        Command::Add(args) => cli::repo_cmd::add(&data_dir, &args)?,
        Command::Remove(args) => cli::repo_cmd::remove(&data_dir, &args)?,
        Command::Index(args) => cli::index::run(&data_dir, &args)?,
        // `watch` acquires and holds its own writer lock inside `watch::run`
        // for the entire event-loop lifetime (D-17). Acquiring it here too
        // would make the process contend with itself.
        Command::Watch => cli::watch::run(&data_dir)?,
        Command::Status(args) => cli::status::run(&data_dir, &args)?,
        Command::Search(args) => cli::search::run_with_config(&data_dir, &config, &args)?,
        Command::Mcp => {
            let dispatcher = mcp::tools::ReposearchTools::new(data_dir.clone());
            mcp::run_stdio(&dispatcher)?;
        }
    }
    Ok(())
}

fn is_writer_command(command: &Command) -> bool {
    matches!(
        command,
        Command::Init | Command::Add(_) | Command::Remove(_) | Command::Index(_)
    )
}
