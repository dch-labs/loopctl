#!/usr/bin/env bash
# Plan the `make ci` legs a change touches, and run just those.
#
# `make ci` is the gate and stays the gate; this is the convenience that
# keeps a docs change from paying for the whole pipeline while a branch is
# in flight. The plan is the union of the legs each changed path maps to,
# emitted in `make ci` order, and one path that maps to the full gate
# makes the whole plan the full gate — a leg list that quietly skipped a
# leg would be worse than no list at all. `Cargo.toml` and the `Makefile`
# map to the full gate for the same reason: a feature, a dependency, or a
# leg definition can reach any of them.
#
# Usage:
#   scripts/affected.sh [--base REF] [--print] [--stdin]
#       --base REF  the ref the branch diverges from (default: origin/master)
#       --print     print the plan, one leg per line, and exit 0
#       --stdin     read the changed paths from stdin rather than git —
#                   how the planner's own pins drive it
#
# Without --print the plan is echoed to stderr and handed to make from the
# repository root; the exit status is make's. An empty diff plans nothing
# and exits 0. The plan goes to stdout, one leg per line; where it came
# from — the base, how many paths, and which paths had no narrower leg than
# the full gate — goes to stderr, so a surprising plan explains itself.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
usage: scripts/affected.sh [--base REF] [--print] [--stdin]
  --base REF  the ref the branch diverges from (default: origin/master)
  --print     print the plan, one leg per line, and exit 0
  --stdin     read the changed paths from stdin rather than git
EOF
}

base="origin/master"
mode="run"
from_stdin=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --base)
            [ "$#" -ge 2 ] || { printf 'affected: --base needs a ref\n' >&2; exit 2; }
            base="$2"
            shift 2
            ;;
        --print) mode="print"; shift ;;
        --stdin) from_stdin=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'affected: unknown argument %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

legs_for() {
    case "$1" in
        crates/derive/*) printf '%s\n' derive-check derive-consumer ;;
        tests/golden/fs/*) printf '%s\n' fs-golden ;;
        tests/golden/*) printf '%s\n' golden ;;
        src/provider/*|tests/provider_*|tests/wire_tap.rs)
            printf '%s\n' providers check-features conformance provider-tests
            ;;
        *.md) printf '%s\n' package-check docs ;;
        *) printf '%s\n' ci ;;
    esac
}

if [ "$from_stdin" -eq 1 ]; then
    changed="$(cat)"
    origin="stdin"
else
    if ! git -C "$root" rev-parse --verify --quiet "$base" >/dev/null; then
        printf 'affected: base ref %s is unknown here — fetch it, or pass BASE=<ref>\n' "$base" >&2
        exit 2
    fi
    merge_base="$(git -C "$root" merge-base "$base" HEAD)"
    changed="$(git -C "$root" diff --name-only --no-renames "$base...HEAD")"
    origin="$base at $(git -C "$root" rev-parse --short "$merge_base"), HEAD $(git -C "$root" rev-parse --short HEAD)"
fi

order=(
    fmt package-check check check-default check-no-default check-features
    providers conformance provider-tests golden fs-golden clippy test docs examples
    redaction-minimal search_tools-minimal digest-canonical derive-check
    derive-consumer darwin-clippy windows-check vector-check client-check
)

selected="$(
    printf '%s\n' "$changed" | while IFS= read -r path; do
        [ -n "$path" ] || continue
        legs_for "$path"
    done | sort -u
)"

plan=()
if printf '%s\n' "$selected" | grep -qx 'ci'; then
    plan=(ci)
else
    for leg in "${order[@]}"; do
        if printf '%s\n' "$selected" | grep -qx "$leg"; then
            plan+=("$leg")
        fi
    done
fi

if [ "${#plan[@]}" -eq 0 ]; then
    printf 'affected: nothing changed since %s\n' "$origin" >&2
    exit 0
fi

# Where the plan came from: the base, the path count, and — when the full
# gate is planned — the paths that had no narrower leg, since a plan that
# reads as "everything" is only useful next to the reason.
explain() {
    local count shown path
    count="$(printf '%s\n' "$changed" | grep -c . || true)"
    printf 'affected: %s changed path(s) since %s\n' "$count" "$origin"
    [ "${plan[0]}" = "ci" ] || return 0
    printf 'affected: full gate — no narrower leg covers:\n'
    # Bounded by a counter, not `head`: under pipefail a head that closes
    # the pipe early would fail the pipeline and abort the script.
    shown=0
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        [ "$(legs_for "$path")" = "ci" ] || continue
        shown=$((shown + 1))
        if [ "$shown" -le 5 ]; then
            printf '  %s\n' "$path"
        fi
    done <<<"$changed"
    if [ "$shown" -gt 5 ]; then
        printf '  … and %s more\n' "$((shown - 5))"
    fi
    if [ "$from_stdin" -eq 0 ]; then
        printf 'affected: if that base looks behind, fetch it (git fetch) or pass BASE=<ref>\n'
    fi
}

if [ "$mode" = "print" ]; then
    printf '%s\n' "${plan[@]}"
    explain >&2
    exit 0
fi

explain >&2
printf 'affected: make %s\n' "${plan[*]}" >&2
cd "$root"
exec make "${plan[@]}"
