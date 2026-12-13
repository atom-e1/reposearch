#!/bin/sh
set -eu

# Three-tier dependency audit for the offline-only boundary (SPEC D-10).
#
# 1. Lockfile ban: no networking/portal package may be reachable for the
#    current host (target-conditional resolution artifacts are reported).
# 2. Native compiled graph ban: the graph actually compiled for this host must
#    not contain networking crates or wasm-only crates. Target-conditional
#    dependencies visible only to a plain lockfile grep are filtered with
#    `--target <host-triple>`.
# 3. GUI-in-CLI ban: the `reposearch` CLI graph must never pull a GUI crate.
#
# Keep these lists in sync with SPEC D-10. Package names are matched exactly
# (the closing quote anchors the match), so e.g. `tokio-util` is not mistaken
# for `tokio`.

cd "$(dirname "$0")/.."

if [ ! -f Cargo.lock ]; then
    echo "Cargo.lock is missing; run cargo generate-lockfile first" >&2
    exit 1
fi

host="$(rustc -vV | sed -n 's/^host: //p')"
if [ -z "$host" ]; then
    echo "could not determine the host triple from rustc -vV" >&2
    exit 1
fi

lock_banned='^(curl|curl-sys|isahc|attohttpc|reqwest|ureq|hyper|hyper-util|tokio|async-std|smol|surf|quinn|rustls|native-tls|openssl|openssl-sys|socket2|zbus|async-io)$'
native_banned='^(curl|curl-sys|isahc|attohttpc|reqwest|ureq|hyper|hyper-util|tokio|async-std|smol|surf|quinn|rustls|native-tls|openssl|openssl-sys|socket2|zbus|async-io|web-sys|wasm-bindgen)$'
gui_banned='^(egui|eframe|winit|glow|wgpu)$'

# Tier 1: lockfile ban, with host-target reachability filtering.
#
# `eframe`/`winit` declare wasm-only edges that cause Cargo to resolve
# `wasm-bindgen-futures -> tokio` into Cargo.lock. Tokio is a conditional
# Emscripten-only dependency of wasm-bindgen-futures and is not reachable for
# any native target; for wasm32, eframe does not depend on winit at all. Such
# entries are target-conditional resolution artifacts, not native
# dependencies. Tier 1 therefore fails for any banned package that is
# reachable in the current host's resolved graph (all dependency kinds), and
# reports lockfile-only target-conditional entries explicitly. Tier 2 below
# independently verifies the actual native graph. This keeps the ban sound
# for code that can run on this platform without producing a false positive
# for wasm-only resolution.
lock_names="$(sed -n 's/^name = "\(.*\)"$/\1/p' Cargo.lock | sort -u)"
lock_banned_names="$(printf '%s\n' "$lock_names" | grep -E "$lock_banned" || true)"
if [ -n "$lock_banned_names" ]; then
    host_tree="$(cargo tree --locked --workspace --edges all --target "$host" --prefix none)"
    host_names="$(printf '%s\n' "$host_tree" | awk '{print $1}' | sort -u)"

    lock_violations=""
    lock_conditional=""
    for name in $lock_banned_names; do
        if printf '%s\n' "$host_names" | grep -Fxq "$name"; then
            lock_violations="${lock_violations}${name}
"
        else
            lock_conditional="${lock_conditional}${name}
"
        fi
    done

    if [ -n "$lock_violations" ]; then
        echo "tier 1 FAIL: networking dependency reachable for $host:" >&2
        printf '%s' "$lock_violations" | sed 's/^/  - /' >&2
        exit 1
    fi
    if [ -n "$lock_conditional" ]; then
        echo "tier 1 NOTE: target-conditional lockfile entries not buildable for $host:" >&2
        printf '%s' "$lock_conditional" | sed 's/^/  - /' >&2
    fi
fi
echo "tier 1 PASS: no networking crates reachable in Cargo.lock for $host"

native_tree="$(cargo tree --locked -p reposearch -p reposearch-gui-core -p reposearch-gui \
    --edges normal --target "$host" --prefix none)"
native_names="$(printf '%s\n' "$native_tree" | awk '{print $1}' | sort -u)"
if offenders="$(printf '%s\n' "$native_names" | grep -E "$native_banned")"; then
    echo "tier 2 FAIL: banned dependency in native graph for $host:" >&2
    printf '%s\n' "$offenders" | sed 's/^/  - /' >&2
    exit 1
fi
echo "tier 2 PASS: no networking or wasm-only crates in native graph for $host"

cli_tree="$(cargo tree --locked -p reposearch --edges normal --target "$host" --prefix none)"
cli_names="$(printf '%s\n' "$cli_tree" | awk '{print $1}' | sort -u)"
if offenders="$(printf '%s\n' "$cli_names" | grep -E "$gui_banned")"; then
    echo "tier 3 FAIL: GUI crate leaked into the CLI graph:" >&2
    printf '%s\n' "$offenders" | sed 's/^/  - /' >&2
    exit 1
fi
echo "tier 3 PASS: reposearch CLI graph is free of GUI crates"
