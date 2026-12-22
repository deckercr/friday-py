#!/usr/bin/env bash
# Restore a Friday dump, then make sure text forgotten since the dump stays forgotten.
# Usage: restore.sh [--no-live-log] <dump-file>
#
# The forget log lives in the same database the restore replaces, so the dump only
# knows about forgets made before it was taken. To cover later ones, this script:
#   1. checks the dump is readable (nothing is touched if it is not);
#   2. stops friday-backend, so no new forget can land after the next step;
#   3. saves the live forget log (row ids and timestamps, never text) to a snapshot file;
#   4. restores the dump in a single transaction (a failed restore changes nothing);
#   5. runs the database migrations (the dump may predate the current schema, and the
#      replay below needs it);
#   6. puts the saved entries back (this also moves the message and fact id sequences
#      past every forgotten id, so new rows never reuse one) and replays the log,
#      which blanks forgotten messages and deletes forgotten facts;
#   7. starts friday-backend and deletes the snapshot.
# If any step fails, friday-backend is left stopped, the snapshot is kept, and the
# script prints what to run to finish by hand.
#
# If the live database cannot be read (lost or broken), only the dump's own forget log
# can be replayed, and anything forgotten after the dump comes back. The script
# refuses to continue in that case unless --no-live-log is given.
set -euo pipefail

allow_no_log=0
if [[ "${1:-}" == "--no-live-log" ]]; then allow_no_log=1; shift; fi
if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: $0 [--no-live-log] <dump-file>" >&2
  exit 2
fi
dump="$(realpath "$1")"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export FRIDAY_DATABASE_URL="${FRIDAY_DATABASE_URL:-postgresql:///friday}"
uv="$HOME/.local/bin/uv"
migrate() { (cd "$repo/backend" && "$uv" run python -m app.memory.migrate); }
forget() { (cd "$repo/backend" && "$uv" run python -m app.memory.forget_log "$@"); }

# The window's Settings page reads this; unset (a hand run) means no status is written.
status_file="${FRIDAY_RESTORE_STATUS:-}"
write_status() { # state message
  [[ -n "$status_file" ]] || return 0
  local state="$1" message="$2" tmp
  mkdir -p "$(dirname "$status_file")" 2>/dev/null || return 0
  tmp="$status_file.tmp.$$"
  STATE="$state" MESSAGE="$message" DUMP="$dump" python3 -c '
import json, os
from datetime import datetime
print(json.dumps({"state": os.environ["STATE"], "dump": os.path.basename(os.environ["DUMP"]),
                  "message": os.environ["MESSAGE"], "at": datetime.now().astimezone().isoformat()}))
' > "$tmp" 2>/dev/null && mv -f "$tmp" "$status_file" || rm -f "$tmp"
  return 0
}
write_status running "restoring"

if ! pg_restore -l "$dump" >/dev/null; then
  echo "restore.sh: $dump is not a readable dump; nothing was changed." >&2
  write_status failed "That backup could not be read. Nothing was changed."
  exit 1
fi

# Kept outside /tmp so it survives a reboot if the restore fails part-way.
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/friday"
mkdir -p "$state_dir"
snapshot=""
backend_stopped=0
restored=0
finished=0

on_exit() {
  if [[ $finished -eq 1 ]]; then
    write_status ok "Restored. Friday is starting again."
    if [[ -n "$snapshot" ]]; then rm -f "$snapshot"; fi
    return 0
  fi
  if [[ $backend_stopped -ne 1 ]]; then
    write_status failed "The restore stopped before changing anything."
    return 0
  fi
  if [[ $restored -eq 0 ]]; then
    write_status failed "The restore failed. The database was not changed, but friday-backend is stopped."
  else
    write_status failed "The dump was restored but the forget log was not fully re-applied. friday-backend is stopped."
  fi
  local fl="cd $repo/backend && FRIDAY_DATABASE_URL=$FRIDAY_DATABASE_URL $uv run python -m app.memory.forget_log"
  {
    echo
    echo "restore.sh FAILED. friday-backend is STOPPED."
    if [[ -n "$snapshot" ]]; then echo "Live forget log snapshot kept at: $snapshot"; fi
    if [[ $restored -eq 0 ]]; then
      echo "The database was not changed (the restore runs in one transaction). To retry:"
      echo "  $0 $([[ $allow_no_log -eq 1 ]] && echo '--no-live-log ')$dump"
      echo "or to give up and keep the current database:"
      echo "  systemctl --user start friday-backend"
    else
      echo "The dump WAS restored, but the forget log was not fully re-applied."
      echo "Do NOT re-run restore.sh (the live log is now the dump's). Finish by hand:"
      echo "  (cd $repo/backend && FRIDAY_DATABASE_URL=$FRIDAY_DATABASE_URL $uv run python -m app.memory.migrate)"
      if [[ -n "$snapshot" ]]; then echo "  ($fl --import $snapshot)"; fi
      echo "  ($fl)"
      echo "  systemctl --user start friday-backend"
      if [[ -n "$snapshot" ]]; then echo "  rm $snapshot"; fi
    fi
  } >&2
}
trap on_exit EXIT

systemctl --user stop friday-backend
backend_stopped=1

snapshot="$(mktemp -p "$state_dir" forget-log-snapshot.XXXXXX.csv)"
if ! forget --export "$snapshot"; then
  rm -f "$snapshot"
  snapshot=""
  echo "WARNING: cannot read the live forget log. Only forgets made before this dump" >&2
  echo "was taken can be replayed; text forgotten since will come back." >&2
  if [[ $allow_no_log -ne 1 ]]; then
    echo "Aborting. Re-run with --no-live-log to accept that." >&2
    exit 1
  fi
fi

pg_restore --clean --if-exists --exit-on-error --single-transaction -d friday "$dump"
restored=1
migrate
if [[ -n "$snapshot" ]]; then forget --import "$snapshot"; fi
forget
systemctl --user start friday-backend
finished=1
