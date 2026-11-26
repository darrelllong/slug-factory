#!/bin/sh
# Check formatting, lints, documentation, whitespace, and tests.
# Scope formatting to this package; sibling path dependencies are separate.
# Usage: scripts/check.sh [--quick] (quick omits tests).

set -eu

cd "$(dirname "$0")/.."

quick=0
[ "${1:-}" = "--quick" ] && quick=1

announce() {
	printf '\n=== %s\n' "$1"
}

announce 'rustfmt (this package only)'
cargo fmt -p factoring -- --check

announce 'clippy, warnings denied'
cargo clippy --all-targets -- -D warnings

announce 'rustdoc, warnings denied'
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps

# Compare with HEAD so staged and unstaged changes are both checked.
announce 'whitespace in pending changes'
git diff --check HEAD

if [ "$quick" -eq 1 ]; then
	announce 'tests skipped (--quick)'
else
	announce 'tests'
	cargo test --all-targets
	# --all-targets excludes doctests.
	announce 'doctests'
	cargo test --doc
fi

announce 'all gates passed'
