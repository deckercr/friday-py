#!/usr/bin/env bash
# Switch whole-laptop echo cancellation on or off.
#   echo-cancel.sh on      use the current default mic and speakers, route all
#                          laptop audio through the canceller, make it default
#   echo-cancel.sh off     remove the canceller and restore the saved defaults
#   echo-cancel.sh status  show the current default mic and speakers
# While the canceller is on:
#   echo-cancel.sh mics               one "name<TAB>description" line per input,
#                                     then "current<TAB><mic in use>" and
#                                     "canceller<TAB>yes|no" (its mic node exists)
#   echo-cancel.sh speakers           the same for outputs
#   echo-cancel.sh set-mic <name>     make the canceller use this input, and set
#                                     that input's volume to its 0 dB level
#   echo-cancel.sh set-speakers <name>  make the canceller use this output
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

sed_escape() { printf '%s' "$1" | sed -e 's/[\\|&]/\\&/g'; }

write_conf() { # speakers mic
  sed -e "s|@SPEAKERS@|$(sed_escape "$1")|" -e "s|@MIC@|$(sed_escape "$2")|" "$TEMPLATE" > "$CONF"
}

state_value() { # mic|speakers -> the device saved in the state file
  [[ -f "$STATE" ]] && sed -n "s/^$1=//p" "$STATE" | head -1
  return 0
}

require_on() {
  if [[ ! -f "$CONF" ]]; then echo "echo-cancel: the canceller is off; run 'on' first" >&2; return 1; fi
}

list_devices() { # sources|sinks canceller-node -> "name<TAB>description" lines, then "canceller<TAB>yes|no"
  pactl -f json list "$1" | python3 -c '
import json, sys
node = sys.argv[1]
seen = False
for d in json.load(sys.stdin):
    name = str(d.get("name") or "")
    if name == node:
        seen = True
    if not name or name.endswith(".monitor") or name.startswith("friday-ec-"):
        continue
    label = " ".join(str(d.get("description") or name).split())
    print(name + "\t" + label)
print("canceller\t" + ("yes" if seen else "no"))
' "$2"
}

reset_mic_volume() { # name: set the input's volume to its base_volume (0 dB); leave it if unknown
  local percent
  percent="$(pactl -f json list sources 2>/dev/null | python3 -c '
import json, sys
name = sys.argv[1]
try:
    for d in json.load(sys.stdin):
        if d.get("name") == name:
            value = int(str((d.get("base_volume") or {}).get("value_percent", "")).rstrip("%"))
            if value > 0:
                print(value)
            break
except Exception:
    pass
' "$1")" || true
  if [[ -n "$percent" ]]; then
    pactl set-source-volume "$1" "${percent}%" || echo "echo-cancel: could not set the volume of $1" >&2
  fi
  return 0
}

kind_of() { # mic|speakers -> pactl list kind and canceller node
  if [[ "$1" == mic ]]; then echo "sources $SOURCE_NODE"; else echo "sinks $SINK_NODE"; fi
}

cmd_list() { # mic|speakers
  require_on || return 1
  local kind node out
  read -r kind node <<< "$(kind_of "$1")"
  out="$(list_devices "$kind" "$node")" || { echo "echo-cancel: could not list $kind" >&2; return 1; }
  grep -v '^canceller'$'\t' <<< "$out" || true
  printf 'current\t%s\n' "$(state_value "$1")"
  grep '^canceller'$'\t' <<< "$out"
}

wait_and_set_defaults() {
  local sink_id source_id
  sink_id="$(wait_for_node "$SINK_NODE")" && source_id="$(wait_for_node "$SOURCE_NODE")" || return 1
  wpctl set-default "$sink_id"
  wpctl set-default "$source_id"
}

cmd_set() { # mic|speakers name
  local key="$1" name="${2:-}" kind node speakers mic backup
  require_on || return 1
  if [[ -z "$name" ]]; then echo "usage: $0 set-$key <name>" >&2; return 1; fi
  read -r kind node <<< "$(kind_of "$key")"
  if ! list_devices "$kind" "$node" | grep -v '^canceller'$'\t' | cut -f1 | grep -qxF -- "$name"; then
    echo "echo-cancel: no such $key: $name" >&2; return 1
  fi
  speakers="$(state_value speakers)"
  mic="$(state_value mic)"
  if [[ -z "$speakers" || -z "$mic" ]]; then echo "echo-cancel: $STATE is missing a device; run 'off' then 'on'" >&2; return 1; fi
  if [[ "$key" == mic ]]; then mic="$name"; else speakers="$name"; fi
  backup="$(mktemp -d)"
  cp "$CONF" "$backup/conf"
  cp "$STATE" "$backup/state"
  printf 'speakers=%s\nmic=%s\n' "$speakers" "$mic" > "$STATE"
  write_conf "$speakers" "$mic"
  restart_pipewire
  if ! wait_and_set_defaults; then
    echo "echo-cancel: canceller did not start with $key $name; putting the old one back" >&2
    cp "$backup/conf" "$CONF"
    cp "$backup/state" "$STATE"
    rm -rf "$backup"
    restart_pipewire
    wait_and_set_defaults || echo "echo-cancel: canceller did not come back either" >&2
    return 1
  fi
  rm -rf "$backup"
  if [[ "$key" == mic ]]; then reset_mic_volume "$name"; fi
  echo "echo-cancel: $key set to $name"
}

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
  write_conf "$speakers" "$mic"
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
  mics) cmd_list mic ;;
  speakers) cmd_list speakers ;;
  set-mic) cmd_set mic "${2:-}" ;;
  set-speakers) cmd_set speakers "${2:-}" ;;
  *) echo "usage: $0 on|off|status|mics|speakers|set-mic <name>|set-speakers <name>" >&2; exit 2 ;;
esac
