#!/bin/sh
set -eu

# S-14 CI budget gate.
#
# The harness generates its own deterministic seeded corpus, so this script is
# safe to run on a clean checkout. It exits non-zero on any budget violation or
# correctness failure inside the benchmark.

cd "$(dirname "$0")/.."
exec cargo run --release --locked --bin reposearch_bench -- --verify-budgets "$@"
