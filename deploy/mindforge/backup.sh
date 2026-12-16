#!/usr/bin/env bash
# Dump Friday's memory database and keep the newest 14 dumps.
# pgvector's extension is left out (only the postgres superuser may create or
# drop it); restore into a database that already has it.
set -euo pipefail

DIR="${BACKUP_DIR:-$HOME/backups/friday}"
KEEP=14
name="friday-$(date +%Y%m%d-%H%M%S).dump"

mkdir -p "$DIR"
# Write under a .partial name so a half-written dump is never counted or pruned against.
pg_dump -Fc --exclude-extension=vector friday > "$DIR/$name.partial"
mv "$DIR/$name.partial" "$DIR/$name"

# Names carry the timestamp, so name order is age order.
find "$DIR" -maxdepth 1 -type f -name 'friday-*.dump' -printf '%f\n' \
  | sort | head -n -"$KEEP" \
  | while IFS= read -r old; do rm -f -- "$DIR/$old"; done
