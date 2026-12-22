#!/usr/bin/env bash
# Dump Friday's memory database and keep the newest KEEP dumps (14 unless
# KEEP is an integer of 3 or more in the environment).
# BACKUP_LABEL (lowercase letters and dashes) is added to the name and the dump is
# never pruned against, so a safety backup before a restore cannot remove anything.
# pgvector's extension is left out (only the postgres superuser may create or
# drop it); restore into a database that already has it.
set -euo pipefail

DIR="${BACKUP_DIR:-$HOME/backups/friday}"
# KEEP comes from ~/.config/friday/backup.env (see friday-backup.service).
if [[ "${KEEP:-}" =~ ^[0-9]{1,3}$ && "$KEEP" -ge 3 ]]; then KEEP=$((10#$KEEP)); else KEEP=14; fi
label="${BACKUP_LABEL:-}"
if [[ -n "$label" && ! "$label" =~ ^[a-z-]+$ ]]; then
  echo "backup.sh: BACKUP_LABEL must be lowercase letters and dashes" >&2
  exit 2
fi
name="friday-$(date +%Y%m%d-%H%M%S)${label:+-$label}.dump"

mkdir -p "$DIR"
# Write under a .partial name so a half-written dump is never counted or pruned against,
# and remove it if pg_dump fails so failed runs do not pile up half-written files.
partial="$DIR/$name.partial"
trap 'rm -f "$partial"' EXIT
pg_dump -Fc --exclude-extension=vector friday > "$partial"
mv "$partial" "$DIR/$name"

if [[ -n "$label" ]]; then exit 0; fi

# Names carry the timestamp, so name order is age order. Only plain dumps are pruned;
# labelled ones (before-restore) stay until deleted by hand.
find "$DIR" -maxdepth 1 -type f -regextype posix-extended -regex '.*/friday-[0-9]{8}-[0-9]{6}\.dump' -printf '%f\n' \
  | sort | head -n -"$KEEP" \
  | while IFS= read -r old; do rm -f -- "$DIR/$old"; done
