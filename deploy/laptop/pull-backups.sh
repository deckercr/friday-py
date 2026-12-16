#!/usr/bin/env bash
# Copy Friday's database dumps from Mindforge, then keep the newest 14 locally.
# A dump is never deleted unless the copy succeeded, so an unreachable Mindforge
# leaves the existing copies alone; the next run catches up.
set -euo pipefail

REMOTE="${REMOTE:-mindforge:backups/friday/}"
LOCAL="${LOCAL:-$HOME/backups/friday-mindforge/}"
KEEP=14

mkdir -p "$LOCAL"

if ! rsync -a "$REMOTE" "$LOCAL"; then
  echo "friday-pull-backups: could not copy from $REMOTE; will retry next run" >&2
  exit 0
fi

# Names carry the timestamp (friday-YYYYmmdd-HHMMSS.dump), so name order is age order.
find "$LOCAL" -maxdepth 1 -type f -name 'friday-*.dump' -printf '%f\n' \
  | sort | head -n -"$KEEP" \
  | while IFS= read -r name; do rm -f -- "$LOCAL/$name"; done
