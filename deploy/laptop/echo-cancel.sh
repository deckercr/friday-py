#!/usr/bin/env bash
# Switch whole-laptop echo cancellation on or off.
#   echo-cancel.sh on      use the current default mic and speakers, route all
#                          laptop audio through the canceller, make it default
#   echo-cancel.sh off     remove the canceller and restore the saved defaults
#   echo-cancel.sh status  show the current default mic and speakers
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE="$HERE/pipewire/echo-cancel.conf.in"
CONF_DIR="${FRIDAY_PIPEWIRE_CONF_DIR:-$HOME/.config/pipewire/pipewire.conf.d}"
CONF="$CONF_DIR/friday-echo-cancel.conf"
STATE="${FRIDAY_EC_STATE:-$HOME/.config/friday/echo-cancel.devices}"
WAIT_SECONDS="${FRIDAY_EC_WAIT_SECONDS:-10}"
SOURCE_NODE=friday-ec-source
SINK_NODE=friday-ec-sink

default_name() { # @DEFAULT_AUDIO_SINK@ | @DEFAULT_AUDIO_SOURCE@
  # Right after a restart WirePlumber may not have picked defaults yet; retry.
  local i name
  for ((i = 0; i < WAIT_SECONDS * 2; i++)); do
    name="$(wpctl inspect "$1" 2>/dev/null | sed -n 's/^[ *]*node\.name = "\(.*\)"$/\1/p' | head -1)"
    if [[ -n "$name" ]]; then echo "$name"; return 0; fi
    sleep 0.5
  done
}

node_id() { # node.name -> id (empty if absent)
  pw-dump 2>/dev/null | python3 -c '
import json, sys
name = sys.argv[1]
for o in json.load(sys.stdin):
    if o.get("type") == "PipeWire:Interface:Node" and o.get("info", {}).get("props", {}).get("node.name") == name:
        print(o["id"]); break
' "$1"
}

wait_for_node() { # node.name -> id
  local i id
  for ((i = 0; i < WAIT_SECONDS * 2; i++)); do
    id="$(node_id "$1")"
    if [[ -n "$id" ]]; then echo "$id"; return 0; fi
    sleep 0.5
  done
  echo "echo-cancel: $1 did not appear after ${WAIT_SECONDS}s" >&2
  return 1
}

restart_pipewire() { systemctl --user restart pipewire pipewire-pulse wireplumber; }

cmd_on() {
  local speakers mic
  if [[ -f "$CONF" ]]; then echo "echo-cancel: already on"; return 0; fi
  speakers="$(default_name @DEFAULT_AUDIO_SINK@)"
  mic="$(default_name @DEFAULT_AUDIO_SOURCE@)"
  if [[ -z "$speakers" || -z "$mic" ]]; then echo "echo-cancel: no default mic or speakers" >&2; return 1; fi
  if [[ "$speakers" == "$SINK_NODE" || "$mic" == "$SOURCE_NODE" ]]; then
    echo "echo-cancel: defaults already point at the canceller; run 'off' first" >&2; return 1
  fi
  mkdir -p "$CONF_DIR" "$(dirname "$STATE")"
  printf 'speakers=%s\nmic=%s\n' "$speakers" "$mic" > "$STATE"
  sed -e "s|@SPEAKERS@|$speakers|" -e "s|@MIC@|$mic|" "$TEMPLATE" > "$CONF"
  restart_pipewire
  local sink_id source_id
  if ! sink_id="$(wait_for_node "$SINK_NODE")" || ! source_id="$(wait_for_node "$SOURCE_NODE")"; then
    echo "echo-cancel: canceller did not start; removing it" >&2
    rm -f "$CONF" "$STATE"
    restart_pipewire
    return 1
  fi
  wpctl set-default "$sink_id"
  wpctl set-default "$source_id"
  echo "echo-cancel: on (mic $mic, speakers $speakers)"
}

cmd_off() {
  local speakers="" mic=""
  rm -f "$CONF"
  if [[ -f "$STATE" ]]; then
    speakers="$(sed -n 's/^speakers=//p' "$STATE")"
    mic="$(sed -n 's/^mic=//p' "$STATE")"
  fi
  restart_pipewire
  local id
  if [[ -n "$speakers" ]] && id="$(wait_for_node "$speakers")"; then wpctl set-default "$id"; fi
  if [[ -n "$mic" ]] && id="$(wait_for_node "$mic")"; then wpctl set-default "$id"; fi
  rm -f "$STATE"
  echo "echo-cancel: off"
}

cmd_status() {
  echo "speakers: $(default_name @DEFAULT_AUDIO_SINK@)"
  echo "mic:      $(default_name @DEFAULT_AUDIO_SOURCE@)"
  if [[ -f "$CONF" ]]; then echo "canceller: installed"; else echo "canceller: not installed"; fi
}

case "${1:-}" in
  on) cmd_on ;;
  off) cmd_off ;;
  status) cmd_status ;;
  *) echo "usage: $0 on|off|status" >&2; exit 2 ;;
esac
