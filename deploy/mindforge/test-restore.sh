#!/usr/bin/env bash
# Tests for restore.sh, with systemctl, pg_restore and uv replaced by stubs that log
# what they were asked to do. Run: bash deploy/mindforge/test-restore.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/restore.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1: expected [$2], got [$3]"; failures=$((failures + 1)); fi
}

# Each stub appends one line to $LOG; FAIL_<STEP>=1 makes that step fail.
setup() { # dir
  local d="$1"
  mkdir -p "$d/bin" "$d/home/.local/bin"
  : > "$d/log"
  printf 'x' > "$d/friday.dump"
  cat > "$d/bin/systemctl" <<'EOF'
#!/usr/bin/env bash
echo "systemctl $*" >> "$LOG"
EOF
  cat > "$d/bin/pg_restore" <<'EOF'
#!/usr/bin/env bash
if [[ "$1" == "-l" ]]; then
  echo "pg_restore -l" >> "$LOG"
  [[ "${FAIL_LIST:-0}" == 1 ]] && exit 1
  exit 0
fi
echo "pg_restore $*" >> "$LOG"
[[ "${FAIL_RESTORE:-0}" == 1 ]] && exit 1
exit 0
EOF
  cat > "$d/home/.local/bin/uv" <<'EOF'
#!/usr/bin/env bash
module="$4"  # uv run python -m <module> [args]
shift 4
if [[ "$module" == "app.memory.migrate" ]]; then
  echo "migrate" >> "$LOG"; [[ "${FAIL_MIGRATE:-0}" == 1 ]] && exit 1; exit 0
fi
case "${1:-}" in
  --export) echo "export" >> "$LOG"; [[ "${FAIL_EXPORT:-0}" == 1 ]] && exit 1; echo "messages,7,2026-12-16T00:00:00+00:00" > "$2" ;;
  --import) echo "import" >> "$LOG"; [[ "${FAIL_IMPORT:-0}" == 1 ]] && exit 1 ;;
  "") echo "replay" >> "$LOG" ;;
esac
exit 0
EOF
  chmod +x "$d/bin/"* "$d/home/.local/bin/uv"
}

run() { # dir [args...]; prints the exit status
  local d="$1"; shift
  local status=0
  LOG="$d/log" HOME="$d/home" XDG_STATE_HOME="$d/state" PATH="$d/bin:$PATH" \
    bash "$SCRIPT" "$@" > "$d/out" 2>&1 || status=$?
  echo "$status"
}

steps() { paste -sd'|' "$1/log"; }
snapshots() { find "$1/state" -name 'forget-log-snapshot.*' 2>/dev/null | wc -l; }

test_successful_restore_runs_steps_in_order() {
  local d="$TMP/ok"; setup "$d"
  check "ok exit" 0 "$(run "$d" "$d/friday.dump")"
  check "ok order" \
    "pg_restore -l|systemctl --user stop friday-backend|export|pg_restore --clean --if-exists --exit-on-error --single-transaction -d friday $d/friday.dump|migrate|import|replay|systemctl --user start friday-backend" \
    "$(steps "$d")"
  check "ok snapshot deleted" 0 "$(snapshots "$d")"
}

test_unreadable_dump_changes_nothing() {
  local d="$TMP/unreadable"; setup "$d"
  check "unreadable exit" 1 "$(FAIL_LIST=1 run "$d" "$d/friday.dump")"
  check "unreadable steps" "pg_restore -l" "$(steps "$d")"
}

test_failed_restore_keeps_backend_stopped_and_snapshot() {
  local d="$TMP/restore-fails"; setup "$d"
  check "restore_fails exit" 1 "$(FAIL_RESTORE=1 run "$d" "$d/friday.dump")"
  check "restore_fails no start" 0 "$(grep -c 'start friday-backend' "$d/log" || true)"
  check "restore_fails snapshot kept" 1 "$(snapshots "$d")"
  check "restore_fails says stopped" 1 "$(grep -c 'friday-backend is STOPPED' "$d/out" || true)"
  check "restore_fails names snapshot" 1 "$(grep -c "snapshot kept at: $d/state/friday/forget-log-snapshot" "$d/out" || true)"
  check "restore_fails says retry" 1 "$(grep -c "restore.sh $d/friday.dump" "$d/out" || true)"
}

test_failed_import_after_restore_says_finish_by_hand() {
  local d="$TMP/import-fails"; setup "$d"
  check "import_fails exit" 1 "$(FAIL_IMPORT=1 run "$d" "$d/friday.dump")"
  check "import_fails no start" 0 "$(grep -c 'start friday-backend' "$d/log" || true)"
  check "import_fails snapshot kept" 1 "$(snapshots "$d")"
  check "import_fails says do not re-run" 1 "$(grep -c 'Do NOT re-run' "$d/out" || true)"
  check "import_fails gives import command" 1 "$(grep -c -- "--import $d/state/friday/forget-log-snapshot" "$d/out" || true)"
}

test_failed_migrate_after_restore_says_finish_by_hand() {
  local d="$TMP/migrate-fails"; setup "$d"
  check "migrate_fails exit" 1 "$(FAIL_MIGRATE=1 run "$d" "$d/friday.dump")"
  check "migrate_fails steps" \
    "pg_restore -l|systemctl --user stop friday-backend|export|pg_restore --clean --if-exists --exit-on-error --single-transaction -d friday $d/friday.dump|migrate" \
    "$(steps "$d")"
  check "migrate_fails no start" 0 "$(grep -c 'start friday-backend' "$d/log" || true)"
  check "migrate_fails snapshot kept" 1 "$(snapshots "$d")"
  check "migrate_fails gives migrate command" 1 "$(grep -c -- 'python -m app.memory.migrate' "$d/out" || true)"
}

test_unreadable_live_log_refuses_without_flag() {
  local d="$TMP/no-log"; setup "$d"
  check "no_log exit" 1 "$(FAIL_EXPORT=1 run "$d" "$d/friday.dump")"
  check "no_log steps" "pg_restore -l|systemctl --user stop friday-backend|export" "$(steps "$d")"
  check "no_log says stopped" 1 "$(grep -c 'friday-backend is STOPPED' "$d/out" || true)"
}

test_unreadable_live_log_with_flag_restores_without_import() {
  local d="$TMP/no-log-flag"; setup "$d"
  check "no_log_flag exit" 0 "$(FAIL_EXPORT=1 run "$d" --no-live-log "$d/friday.dump")"
  check "no_log_flag steps" \
    "pg_restore -l|systemctl --user stop friday-backend|export|pg_restore --clean --if-exists --exit-on-error --single-transaction -d friday $d/friday.dump|migrate|replay|systemctl --user start friday-backend" \
    "$(steps "$d")"
}

test_status_file_goes_running_then_ok() {
  local d="$TMP/status-ok"; setup "$d"
  # pg_restore stub checks the status file while the restore is in flight.
  cat > "$d/bin/pg_restore" <<'EOF2'
#!/usr/bin/env bash
if [[ "$1" != "-l" ]]; then cp "$FRIDAY_RESTORE_STATUS" "$STATUS_COPY"; fi
exit 0
EOF2
  chmod +x "$d/bin/pg_restore"
  local status=0
  LOG="$d/log" HOME="$d/home" XDG_STATE_HOME="$d/state" PATH="$d/bin:$PATH" \
    FRIDAY_RESTORE_STATUS="$d/st/restore-status.json" STATUS_COPY="$d/during.json" \
    bash "$SCRIPT" "$d/friday.dump" > "$d/out" 2>&1 || status=$?
  check "status_ok exit" 0 "$status"
  check "status_ok during" running "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["state"])' "$d/during.json")"
  check "status_ok after" "ok|friday.dump" "$(python3 -c 'import json,sys;j=json.load(open(sys.argv[1]));print(j["state"]+"|"+j["dump"])' "$d/st/restore-status.json")"
}

test_status_file_says_failed_with_the_message() {
  local d="$TMP/status-fail"; setup "$d"
  local status=0
  LOG="$d/log" HOME="$d/home" XDG_STATE_HOME="$d/state" PATH="$d/bin:$PATH" FAIL_RESTORE=1 \
    FRIDAY_RESTORE_STATUS="$d/st/restore-status.json" bash "$SCRIPT" "$d/friday.dump" > "$d/out" 2>&1 || status=$?
  check "status_fail exit" 1 "$status"
  check "status_fail state" failed "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["state"])' "$d/st/restore-status.json")"
  check "status_fail message" 1 "$(python3 -c 'import json,sys;m=json.load(open(sys.argv[1]))["message"];print(int("not been changed" in m or "not changed" in m) and "friday-backend is stopped" in m)' "$d/st/restore-status.json" | sed 's/True/1/;s/False/0/')"
}

test_successful_restore_runs_steps_in_order
test_status_file_goes_running_then_ok
test_status_file_says_failed_with_the_message
test_unreadable_dump_changes_nothing
test_failed_restore_keeps_backend_stopped_and_snapshot
test_failed_import_after_restore_says_finish_by_hand
test_failed_migrate_after_restore_says_finish_by_hand
test_unreadable_live_log_refuses_without_flag
test_unreadable_live_log_with_flag_restores_without_import
exit $((failures > 0))
