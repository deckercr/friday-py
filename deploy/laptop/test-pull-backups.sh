#!/usr/bin/env bash
# Tests for pull-backups.sh. Run: bash deploy/laptop/test-pull-backups.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/pull-backups.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

make_dumps() { # dir count
  local i
  mkdir -p "$1"
  for ((i = 1; i <= $2; i++)); do
    printf 'x' > "$1/$(printf 'friday-202612%02d-033000.dump' "$i")"
  done
}

count() { find "$1" -name 'friday-*.dump' | wc -l; }

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1: expected $2, got $3"; failures=$((failures + 1)); fi
}

test_pull_keeps_newest_14() {
  local d="$TMP/t1"; make_dumps "$d/remote" 20; mkdir -p "$d/local"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "pull_keeps_newest_14 count" 14 "$(count "$d/local")"
  check "pull_keeps_newest_14 oldest" friday-20261207-033000.dump "$(ls "$d/local" | head -1)"
  check "pull_keeps_newest_14 newest" friday-20261220-033000.dump "$(ls "$d/local" | tail -1)"
}

test_pull_does_not_delete_when_remote_empty() {
  local d="$TMP/t2"; make_dumps "$d/local" 5; mkdir -p "$d/remote"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "remote_empty count" 5 "$(count "$d/local")"
}

test_failed_rsync_does_not_prune() {
  local d="$TMP/t3"; make_dumps "$d/local" 20
  local status=0
  REMOTE="$d/missing/" LOCAL="$d/local/" bash "$SCRIPT" 2>/dev/null || status=$?
  check "failed_rsync count" 20 "$(count "$d/local")"
  check "failed_rsync exits non-zero" 1 "$status"
}

test_partial_dump_is_not_copied() {
  local d="$TMP/t4"; make_dumps "$d/remote" 2; mkdir -p "$d/local"
  printf 'x' > "$d/remote/friday-20261230-033000.dump.partial"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "partial not copied" 0 "$(find "$d/local" -name '*.partial' | wc -l)"
  check "partial others copied" 2 "$(count "$d/local")"
}

test_pull_keeps_newest_14
test_pull_does_not_delete_when_remote_empty
test_failed_rsync_does_not_prune
test_partial_dump_is_not_copied
exit $((failures > 0))
