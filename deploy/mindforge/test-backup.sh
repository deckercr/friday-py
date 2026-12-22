#!/usr/bin/env bash
# Tests for backup.sh with pg_dump replaced by a stub. Run: bash deploy/mindforge/test-backup.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/backup.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1: expected [$2], got [$3]"; failures=$((failures + 1)); fi
}

setup() { # dir count
  local d="$1" n="$2" i
  mkdir -p "$d/bin" "$d/dumps"
  for ((i = 1; i <= n; i++)); do printf 'x' > "$d/dumps/$(printf 'friday-202601%02d-010101.dump' "$i")"; done
  cat > "$d/bin/pg_dump" <<'EOF2'
#!/usr/bin/env bash
[[ "${FAIL_DUMP:-0}" == 1 ]] && exit 1
echo dump
EOF2
  chmod +x "$d/bin/pg_dump"
}

run() { # dir [VAR=value ...]; prints the exit status
  local d="$1"; shift
  local status=0
  env BACKUP_DIR="$d/dumps" PATH="$d/bin:$PATH" "$@" bash "$SCRIPT" > "$d/out" 2>&1 || status=$?
  echo "$status"
}

count() { find "$1/dumps" -maxdepth 1 -type f -name 'friday-*.dump' | wc -l; }

test_keep_from_env() {
  local d="$TMP/keep3"; setup "$d" 10
  check "keep3 exit" 0 "$(run "$d" KEEP=3)"
  check "keep3 count" 3 "$(count "$d")"
  check "keep3 newest kept" 1 "$(find "$d/dumps" -name 'friday-20260110-*' | wc -l)"
}

test_bad_keep_keeps_14() {
  local v
  for v in abc 2 "" -5 99999999999999999999; do
    local d="$TMP/badkeep-$RANDOM"; setup "$d" 20
    check "badkeep [$v] exit" 0 "$(run "$d" KEEP="$v")"
    check "badkeep [$v] count" 14 "$(count "$d")"
  done
  local d="$TMP/nokeep"; setup "$d" 20
  check "nokeep count" 14 "$(env -u KEEP BACKUP_DIR="$d/dumps" PATH="$d/bin:$PATH" bash "$SCRIPT" >/dev/null 2>&1; count "$d")"
}

test_safety_backup_never_prunes() {
  local d="$TMP/safety"; setup "$d" 20
  check "safety exit" 0 "$(run "$d" KEEP=3 BACKUP_LABEL=before-restore)"
  check "safety count" 21 "$(count "$d")"
  check "safety name" 1 "$(find "$d/dumps" -name 'friday-*-before-restore.dump' | wc -l)"
}

test_plain_backup_prunes_only_plain_dumps() {
  local d="$TMP/plainprune"; setup "$d" 10
  printf 'x' > "$d/dumps/friday-20250101-000000-before-restore.dump"
  check "plainprune exit" 0 "$(run "$d" KEEP=3)"
  check "plainprune labelled kept" 1 "$(find "$d/dumps" -name '*-before-restore.dump' | wc -l)"
  check "plainprune plain count" 3 "$(find "$d/dumps" -regex '.*/friday-[0-9]*-[0-9]*\.dump' | wc -l)"
}

test_bad_label_is_refused() {
  local d="$TMP/label"; setup "$d" 1
  check "label exit" 2 "$(run "$d" 'BACKUP_LABEL=../x')"
  check "label count" 1 "$(count "$d")"
}

test_failed_dump_leaves_nothing() {
  local d="$TMP/fail"; setup "$d" 5
  check "fail exit" 1 "$(run "$d" FAIL_DUMP=1)"
  check "fail count" 5 "$(count "$d")"
  check "fail partial" 0 "$(find "$d/dumps" -name '*.partial' | wc -l)"
}

test_keep_from_env
test_bad_keep_keeps_14
test_safety_backup_never_prunes
test_plain_backup_prunes_only_plain_dumps
test_bad_label_is_refused
test_failed_dump_leaves_nothing
exit $((failures > 0))
