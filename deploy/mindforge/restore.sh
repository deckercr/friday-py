#!/usr/bin/env bash
# Restore a Friday dump, then make sure text forgotten since the dump stays forgotten.
# Usage: restore.sh [--no-live-log] <dump-file>
#
# The forget log lives in the same database the restore replaces, so the dump only
# knows about forgets made before it was taken. To cover later ones, this script first
# saves the live forget log (row ids and timestamps, never text), restores the dump,
# puts the saved entries back, and replays the log.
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

snapshot="$(mktemp)"
trap 'rm -f "$snapshot"' EXIT
forget() { (cd "$repo/backend" && "$uv" run python -m app.memory.forget_log "$@"); }

have_snapshot=1
if ! forget --export "$snapshot"; then
  have_snapshot=0
  echo "WARNING: cannot read the live forget log. Only forgets made before this dump" >&2
  echo "was taken can be replayed; text forgotten since will come back." >&2
  if [[ $allow_no_log -ne 1 ]]; then
    echo "Aborting. Re-run with --no-live-log to accept that." >&2
    exit 1
  fi
fi

systemctl --user stop friday-backend
pg_restore --clean --if-exists --exit-on-error -d friday "$dump"
if [[ $have_snapshot -eq 1 ]]; then forget --import "$snapshot"; fi
forget
systemctl --user start friday-backend
