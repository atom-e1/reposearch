#!/bin/sh
set -eu

# Raw filesystem-read audit for the GUI crates (SPEC D-04, STORIES S-01).
#
# Every rendered byte must come from the secured `LiveFileService` path, not
# from a direct filesystem read on the UI/render thread. Files that are
# explicitly allowed to touch the filesystem at this boundary:
#
#   - crates/reposearch-gui-core/src/live_file.rs
#       Future `LiveFileService`: the single allowlisted content-read path.
#   - crates/reposearch-gui-core/src/config.rs
#       Future `gui.toml` config I/O (preferences only, never source content).
#   - crates/reposearch-gui-core/src/editor.rs
#       Future `EditorLauncher` fd-identity-check path (SPEC D-11); it uses
#       the secure helpers, but is allowlisted explicitly so the boundary is
#       documented rather than silently widened.
#
# S-01 ships only crate stubs, so this script is the standing guard for later
# stories: it must keep passing as those modules are added.

cd "$(dirname "$0")/.."

allowlisted() {
    case "$1" in
        crates/reposearch-gui-core/src/live_file.rs) return 0 ;;
        crates/reposearch-gui-core/src/config.rs) return 0 ;;
        crates/reposearch-gui-core/src/editor.rs) return 0 ;;
        *) return 1 ;;
    esac
}

forbidden_pattern='(std::fs::read|std::fs::read_to_string|File::open)'
violations=""

for root in crates/reposearch-gui/src crates/reposearch-gui-core/src; do
    [ -d "$root" ] || continue
    files="$(find "$root" -type f -name '*.rs' | sort)"
    for file in $files; do
        if allowlisted "$file"; then
            continue
        fi
        matches="$(grep -nE "$forbidden_pattern" "$file" || true)"
        if [ -n "$matches" ]; then
            violations="${violations}${file}:
${matches}
"
        fi
    done
done

if [ -n "$violations" ]; then
    echo "raw filesystem reads found outside the allowlisted GUI modules:" >&2
    printf '%s' "$violations" >&2
    exit 1
fi

echo "raw-fs PASS: no unallowlisted std::fs::read/read_to_string/File::open in GUI crates"
