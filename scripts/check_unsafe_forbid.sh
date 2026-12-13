#!/bin/sh
set -eu

# Unsafe-code audit (SPEC D-01, STORIES S-01).
#
# 1. Every authored crate root must opt out of unsafe code with
#    `#![forbid(unsafe_code)]`.
# 2. No authored Rust source may contain an unsafe block, unsafe fn/impl/
#    trait/extern, or an unsafe attribute. Comments and string literals are
#    stripped before matching so documentation and fixtures do not produce
#    false positives.

cd "$(dirname "$0")/.."

required_roots="src/lib.rs src/main.rs crates/reposearch-gui-core/src/lib.rs crates/reposearch-gui/src/main.rs"

for root in $required_roots; do
    if [ ! -f "$root" ]; then
        echo "missing crate root: $root" >&2
        exit 1
    fi
    if ! grep -Eq '^[[:space:]]*#!\[forbid\(unsafe_code\)\]' "$root"; then
        echo "$root is missing #![forbid(unsafe_code)]" >&2
        exit 1
    fi
done
echo "crate roots PASS: #![forbid(unsafe_code)] present in all authored roots"

# Strip // line comments, /* ... */ block comments (including nested blocks),
# and "..." string literals before looking for unsafe syntax. Rust raw strings
# and char literals are intentionally not special-cased: they cannot form any
# of the matched unsafe constructs without also being caught here.
violations="$(
    find . -path ./.git -prune -o -path ./target -prune -o -name '*.rs' -type f \
        -exec awk '
            FNR == 1 { in_block = 0 }
            {
                line = $0
                out = ""
                i = 1
                n = length(line)
                in_string = 0
                while (i <= n) {
                    c = substr(line, i, 1)
                    d = substr(line, i + 1, 1)
                    if (in_block) {
                        if (c == "/" && d == "*") {
                            in_block++
                            i += 2
                        } else if (c == "*" && d == "/") {
                            in_block--
                            i += 2
                        } else {
                            i++
                        }
                        continue
                    }
                    if (in_string) {
                        if (c == "\\") {
                            i += 2
                        } else {
                            if (c == "\"") {
                                in_string = 0
                            }
                            i++
                        }
                        continue
                    }
                    if (c == "/" && d == "/") {
                        break
                    }
                    if (c == "/" && d == "*") {
                        in_block = 1
                        i += 2
                        continue
                    }
                    if (c == "\"") {
                        in_string = 1
                        i++
                        continue
                    }
                    out = out c
                    i++
                }
                if (out ~ /(^|[^[:alnum:]_])unsafe[[:space:]]*(\{|impl|trait|fn|extern)/ ||
                    out ~ /#\[[[:space:]]*unsafe[[:space:](]/) {
                    print FILENAME ":" FNR ":" $0
                }
            }
        ' {} +
)"

if [ -n "$violations" ]; then
    echo "unsafe syntax found in authored sources:" >&2
    printf '%s\n' "$violations" | sed 's/^/  /' >&2
    exit 1
fi

echo "sources PASS: no unsafe blocks/fns/impls/traits in authored Rust files"
