#!/usr/bin/env bash
# Restore a Friday dump, then replay the forget log so forgotten text stays gone.
# Usage: restore.sh <dump-file>
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: $0 <dump-file>" >&2
  exit 2
fi
dump="$(realpath "$1")"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

systemctl --user stop friday-backend
pg_restore --clean --if-exists --exit-on-error -d friday "$dump"
(cd "$repo/backend" && FRIDAY_DATABASE_URL="${FRIDAY_DATABASE_URL:-postgresql:///friday}" \
  "$HOME/.local/bin/uv" run python -m app.memory.forget_log)
systemctl --user start friday-backend
