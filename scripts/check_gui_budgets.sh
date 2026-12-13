#!/bin/sh
set -eu

# S-18 full GUI CI regression gate.
#
# This is the single command CI (and reviewers) should run for the GUI work:
#
#   1. static security/dependency audits
#   2. all automated headless PERF_TESTS.md gates (PS-01..PS-08, PS-14)
#   3. PS-09 CLI zero-regression + stripped binary-size gate
#
# PS-10 (real GPU 60-120 FPS), PS-11 (idle <= 96 MiB RSS), and PS-12
# (<= 250 ms cold start) require real GPU/window hardware and are documented
# README checks only; they are deliberately NOT claimed as CI-enforced here.

cd "$(dirname "$0")/.."

max_binary_bytes=6291456

echo "==> static audit: dependency boundary"
sh scripts/check_no_network_deps.sh

echo "==> static audit: unsafe-code forbid"
sh scripts/check_unsafe_forbid.sh

echo "==> static audit: no raw GUI filesystem reads"
sh scripts/check_no_raw_fs_reads.sh

echo "==> automated headless performance budgets (PS-01..PS-08, PS-14)"
cargo run --release --locked -p reposearch-gui-core --bin reposearch_gui_bench -- \
    --scenario all --verify-budgets

echo "==> PS-09: existing CLI benchmark gates"
sh scripts/check_budgets.sh

echo "==> PS-09: SearchResponse/CLI compatibility"
cargo test --locked --test facade_compat

echo "==> PS-09: stripped reposearch binary size"
cargo build --release --locked -p reposearch
binary=target/release/reposearch
if [ ! -f "$binary" ]; then
    echo "missing release binary: $binary" >&2
    exit 1
fi
binary_bytes="$(wc -c < "$binary" | tr -d ' ')"
echo "stripped $binary = ${binary_bytes} bytes (budget <= ${max_binary_bytes})"
if [ "$binary_bytes" -gt "$max_binary_bytes" ]; then
    echo "PS-09 FAIL: stripped reposearch binary exceeds ${max_binary_bytes} bytes" >&2
    exit 1
fi

echo "check_gui_budgets PASS: PS-01..PS-09 and PS-14 gates are green"
