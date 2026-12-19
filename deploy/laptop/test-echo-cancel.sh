#!/usr/bin/env bash
# Tests for echo-cancel.sh with fake wpctl/systemctl/pw-dump on PATH.
# Run: bash deploy/laptop/test-echo-cancel.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/echo-cancel.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1: expected [$2], got [$3]"; failures=$((failures + 1)); fi
}

# Fake tools. State: $FAKE/default_sink, $FAKE/default_source, $FAKE/nodes
# (lines "id name"), $FAKE/log (every call).
setup() {
  FAKE="$TMP/$1"; mkdir -p "$FAKE/bin"
  printf 'speakers-real\n' > "$FAKE/default_sink"
  printf 'yeti-real\n' > "$FAKE/default_source"
  printf '10 speakers-real\n11 yeti-real\n' > "$FAKE/nodes"
  cat > "$FAKE/bin/wpctl" <<'W'
#!/usr/bin/env bash
echo "wpctl $*" >> "$FAKE/log"
case "$1" in
  inspect)
    f=default_sink; [[ "$2" == "@DEFAULT_AUDIO_SOURCE@" ]] && f=default_source
    printf '  * node.name = "%s"\n' "$(cat "$FAKE/$f")" ;;
  set-default)
    name="$(awk -v id="$2" '$1 == id {print $2}' "$FAKE/nodes")"
    case "$name" in *source*|yeti*) echo "$name" > "$FAKE/default_source" ;; *) echo "$name" > "$FAKE/default_sink" ;; esac ;;
esac
W
  cat > "$FAKE/bin/systemctl" <<'S'
#!/usr/bin/env bash
echo "systemctl $*" >> "$FAKE/log"
# A restart loads the canceller nodes when its conf is installed.
if [[ -f "$CONF_DIR/friday-echo-cancel.conf" ]]; then
  grep -q friday-ec-sink "$FAKE/nodes" || printf '20 friday-ec-sink\n21 friday-ec-source\n' >> "$FAKE/nodes"
else
  sed -i '/friday-ec-/d' "$FAKE/nodes"
fi
S
  cat > "$FAKE/bin/pw-dump" <<'P'
#!/usr/bin/env bash
awk 'BEGIN{printf "["} {if (NR>1) printf ","; printf "{\"id\":%s,\"type\":\"PipeWire:Interface:Node\",\"info\":{\"props\":{\"node.name\":\"%s\"}}}", $1, $2} END{print "]"}' "$FAKE/nodes"
P
  chmod +x "$FAKE/bin/"*
  export FAKE PATH="$FAKE/bin:$ORIG_PATH"
  export CONF_DIR="$FAKE/conf.d"
  export FRIDAY_PIPEWIRE_CONF_DIR="$CONF_DIR" FRIDAY_EC_STATE="$FAKE/state" FRIDAY_EC_WAIT_SECONDS=1
}
ORIG_PATH="$PATH"

test_on_installs_conf_and_sets_defaults() {
  setup t1
  bash "$SCRIPT" on > /dev/null
  check "on: conf installed" yes "$([[ -f $CONF_DIR/friday-echo-cancel.conf ]] && echo yes || echo no)"
  check "on: mic filled in" 1 "$(grep -c 'target.object = "yeti-real"' "$CONF_DIR/friday-echo-cancel.conf")"
  check "on: speakers filled in" 1 "$(grep -c 'target.object = "speakers-real"' "$CONF_DIR/friday-echo-cancel.conf")"
  check "on: default sink" friday-ec-sink "$(cat "$FAKE/default_sink")"
  check "on: default source" friday-ec-source "$(cat "$FAKE/default_source")"
  check "on: pipewire restarted" 1 "$(grep -c 'systemctl --user restart pipewire' "$FAKE/log")"
}

test_off_restores_saved_defaults() {
  setup t2
  bash "$SCRIPT" on > /dev/null
  bash "$SCRIPT" off > /dev/null
  check "off: conf removed" no "$([[ -f $CONF_DIR/friday-echo-cancel.conf ]] && echo yes || echo no)"
  check "off: default sink" speakers-real "$(cat "$FAKE/default_sink")"
  check "off: default source" yeti-real "$(cat "$FAKE/default_source")"
  check "off: state removed" no "$([[ -f $FAKE/state ]] && echo yes || echo no)"
}

test_on_twice_keeps_original_devices() {
  setup t3
  bash "$SCRIPT" on > /dev/null
  bash "$SCRIPT" on > /dev/null
  check "on twice: state keeps real mic" "mic=yeti-real" "$(grep '^mic=' "$FAKE/state")"
  check "on twice: one restart" 1 "$(grep -c 'systemctl --user restart' "$FAKE/log")"
}

test_on_refuses_when_defaults_are_canceller() {
  setup t4
  printf '20 friday-ec-sink\n21 friday-ec-source\n' >> "$FAKE/nodes"
  echo friday-ec-sink > "$FAKE/default_sink"
  local rc=0; bash "$SCRIPT" on > /dev/null 2>&1 || rc=$?
  check "refuses canceller defaults: exit" 1 "$rc"
  check "refuses canceller defaults: no conf" no "$([[ -f $CONF_DIR/friday-echo-cancel.conf ]] && echo yes || echo no)"
}

test_on_fails_if_node_never_appears() {
  setup t5
  # systemctl that never creates the nodes
  printf '#!/usr/bin/env bash\necho "systemctl $*" >> "$FAKE/log"\n' > "$FAKE/bin/systemctl"
  local rc=0; bash "$SCRIPT" on > /dev/null 2>&1 || rc=$?
  check "node never appears: nonzero exit" 1 "$([[ $rc -ne 0 ]] && echo 1 || echo 0)"
  check "node never appears: defaults untouched" speakers-real "$(cat "$FAKE/default_sink")"
  check "node never appears: conf removed" no "$([[ -f $CONF_DIR/friday-echo-cancel.conf ]] && echo yes || echo no)"
}

test_status_prints_defaults() {
  setup t6
  check "status" "speakers: speakers-real" "$(bash "$SCRIPT" status | head -1)"
}

test_on_installs_conf_and_sets_defaults
test_off_restores_saved_defaults
test_on_twice_keeps_original_devices
test_on_refuses_when_defaults_are_canceller
test_on_fails_if_node_never_appears
test_status_prints_defaults

if ((failures)); then echo "$failures failure(s)"; exit 1; fi
echo "all passed"
