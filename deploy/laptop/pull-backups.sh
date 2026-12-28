#!/usr/bin/env bash
# Copy Friday's database dumps from Mindforge, then keep the newest 14 locally.
# A dump is never deleted unless the copy succeeded, so an unreachable Mindforge
# leaves the existing copies alone; the run exits non-zero so systemd shows the
# failure, and the next run catches up.
set -euo pipefail

REMOTE="${REMOTE:-mindforge:backups/friday/}"
LOCAL="${LOCAL:-$HOME/backups/friday-mindforge/}"
KEEP=14

mkdir -p "$LOCAL"

# At home the ssh alias finds Mindforge; elsewhere Tailscale does. A short login
# first: over Tailscale SSH may wait for approval in the browser, and must not
# hang here. (Friday's tray app asks for that approval.)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
if [[ "$REMOTE" == *:* ]]; then
  host="${REMOTE%%:*}"
  if ! timeout 20 $SSH "$host" true </dev/null 2>/dev/null; then
    address="$(timeout 10 tailscale ip -4 "$host" 2>/dev/null | head -1)" || true
    if [[ -z "$address" ]] || ! timeout 20 $SSH -o "HostName=$address" "$host" true </dev/null >/dev/null 2>&1; then
      echo "friday-pull-backups: $host isn't reachable at home or over Tailscale (or SSH needs approving); will retry next run" >&2
      exit 1
    fi
    SSH="$SSH -o HostName=$address"
  fi
fi

# BatchMode: fail instead of waiting at a password prompt nobody will answer.
# A dump still being written on Mindforge is named *.partial; never copy one.
if ! rsync -a --exclude='*.partial' -e "$SSH" "$REMOTE" "$LOCAL"; then
  echo "friday-pull-backups: could not copy from $REMOTE; nothing pruned, will retry next run" >&2
  exit 1
fi

# Names carry the timestamp (friday-YYYYmmdd-HHMMSS.dump), so name order is age order.
find "$LOCAL" -maxdepth 1 -type f -name 'friday-*.dump' -printf '%f\n' \
  | sort | head -n -"$KEEP" \
  | while IFS= read -r name; do rm -f -- "$LOCAL/$name"; done
