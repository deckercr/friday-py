#!/usr/bin/env bash
# Tests for echo-cancel.sh with fake wpctl/systemctl/pw-dump/pactl on PATH.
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
# (lines "id name"), $FAKE/sources and $FAKE/sinks (lines "name<TAB>description",
# what pactl lists), $FAKE/log (every call).
setup() {
  FAKE="$TMP/$1"; mkdir -p "$FAKE/bin"
  printf 'speakers-real\n' > "$FAKE/default_sink"
  printf 'yeti-real\n' > "$FAKE/default_source"
  printf '10 speakers-real\n11 yeti-real\n' > "$FAKE/nodes"
  printf 'yeti-real\tBlue Microphones Analog Stereo\nspeakers-real.monitor\tMonitor of Speakers\nheadset-mic\tHeadset Mic\nfriday-ec-source\tEcho-cancelled mic\n' > "$FAKE/sources"
  printf 'speakers-real\tArctis Nova Pro\nheadset-out\tHeadset\nfriday-ec-sink\tEcho-cancelled speakers\n' > "$FAKE/sinks"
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
  cat > "$FAKE/bin/pactl" <<'A'
#!/usr/bin/env bash
echo "pactl $*" >> "$FAKE/log"
if [[ "$1" == set-source-volume ]]; then exit 0; fi
[[ "$1 $2 $3" == "-f json list" ]] || exit 1
python3 -c '
import json, os, sys
rows = [line.rstrip("\n").split("\t", 1) for line in open(sys.argv[1]) if line.strip()]
out = []
for i, (n, d) in enumerate(rows):
    entry = {"index": i, "name": n, "description": d}
    base = os.path.join(os.environ["FAKE"], "base-" + n)
    if os.path.exists(base):
        entry["base_volume"] = {"value": 6554, "value_percent": open(base).read().strip() + "%", "db": "-60.00 dB"}
    out.append(entry)
print(json.dumps(out))
' "$FAKE/$4"
A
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

test_mics_lists_inputs_without_monitors_or_canceller() {
  setup t7
  bash "$SCRIPT" on > /dev/null
  local out; out="$(bash "$SCRIPT" mics)"
  check "mics: inputs" "$(printf 'yeti-real\tBlue Microphones Analog Stereo\nheadset-mic\tHeadset Mic')" "$(grep -v -e '^current' -e '^canceller' <<< "$out")"
  check "mics: current" "$(printf 'current\tyeti-real')" "$(grep '^current' <<< "$out")"
  check "mics: canceller running" "$(printf 'canceller\tyes')" "$(grep '^canceller' <<< "$out")"
}

test_mics_reports_a_missing_canceller_node() {
  setup t8
  bash "$SCRIPT" on > /dev/null
  sed -i '/friday-ec-source/d' "$FAKE/sources"
  check "mics: canceller missing" "$(printf 'canceller\tno')" "$(bash "$SCRIPT" mics | grep '^canceller')"
}

test_speakers_lists_outputs_without_canceller() {
  setup t9
  bash "$SCRIPT" on > /dev/null
  local out; out="$(bash "$SCRIPT" speakers)"
  check "speakers: outputs" "$(printf 'speakers-real\tArctis Nova Pro\nheadset-out\tHeadset')" "$(grep -v -e '^current' -e '^canceller' <<< "$out")"
  check "speakers: current" "$(printf 'current\tspeakers-real')" "$(grep '^current' <<< "$out")"
}

test_lists_and_set_need_the_canceller_on() {
  setup t10
  local rc
  for cmd in mics speakers "set-mic headset-mic" "set-speakers headset-out"; do
    rc=0; bash "$SCRIPT" $cmd > /dev/null 2>&1 || rc=$?
    check "$cmd while off: refused" 1 "$rc"
  done
  check "set while off: no restart" 0 "$(cat "$FAKE/log" 2>/dev/null | grep -c systemctl || true)"
}

test_set_mic_rewrites_config_and_state() {
  setup t11
  bash "$SCRIPT" on > /dev/null
  bash "$SCRIPT" set-mic headset-mic > /dev/null
  local conf="$CONF_DIR/friday-echo-cancel.conf"
  check "set-mic: config mic" 1 "$(grep -c 'target.object = "headset-mic"' "$conf")"
  check "set-mic: config keeps speakers" 1 "$(grep -c 'target.object = "speakers-real"' "$conf")"
  check "set-mic: state" "$(printf 'speakers=speakers-real\nmic=headset-mic')" "$(cat "$FAKE/state")"
  check "set-mic: pipewire restarted" 2 "$(grep -c 'systemctl --user restart pipewire' "$FAKE/log")"
  check "set-mic: default source" friday-ec-source "$(cat "$FAKE/default_source")"
  check "set-mic: default sink" friday-ec-sink "$(cat "$FAKE/default_sink")"
}

test_set_speakers_rewrites_config_and_state() {
  setup t12
  bash "$SCRIPT" on > /dev/null
  bash "$SCRIPT" set-speakers headset-out > /dev/null
  local conf="$CONF_DIR/friday-echo-cancel.conf"
  check "set-speakers: config speakers" 1 "$(grep -c 'target.object = "headset-out"' "$conf")"
  check "set-speakers: config keeps mic" 1 "$(grep -c 'target.object = "yeti-real"' "$conf")"
  check "set-speakers: state" "$(printf 'speakers=headset-out\nmic=yeti-real')" "$(cat "$FAKE/state")"
}

test_set_refuses_unknown_names() {
  setup t13
  bash "$SCRIPT" on > /dev/null
  local before rc
  before="$(cat "$CONF_DIR/friday-echo-cancel.conf")"
  for cmd in "set-mic no-such-mic" "set-mic speakers-real.monitor" "set-mic friday-ec-source" \
             "set-speakers no-such-out" "set-speakers friday-ec-sink" "set-speakers yeti-real" "set-mic"; do
    rc=0; bash "$SCRIPT" $cmd > /dev/null 2>&1 || rc=$?
    check "$cmd: refused" 1 "$([[ $rc -ne 0 ]] && echo 1 || echo 0)"
  done
  check "unknown names: config unchanged" "$before" "$(cat "$CONF_DIR/friday-echo-cancel.conf")"
  check "unknown names: state unchanged" "$(printf 'speakers=speakers-real\nmic=yeti-real')" "$(cat "$FAKE/state")"
  check "unknown names: one restart only" 1 "$(grep -c 'systemctl --user restart' "$FAKE/log")"
}

test_set_mic_puts_the_old_mic_back_when_the_canceller_fails() {
  setup t14
  bash "$SCRIPT" on > /dev/null
  # The canceller will not start with headset-mic.
  cat > "$FAKE/bin/systemctl" <<'S'
#!/usr/bin/env bash
echo "systemctl $*" >> "$FAKE/log"
sed -i '/friday-ec-/d' "$FAKE/nodes"
if ! grep -q 'target.object = "headset-mic"' "$CONF_DIR/friday-echo-cancel.conf"; then
  printf '20 friday-ec-sink\n21 friday-ec-source\n' >> "$FAKE/nodes"
fi
S
  local rc=0; bash "$SCRIPT" set-mic headset-mic > /dev/null 2>&1 || rc=$?
  check "failed set-mic: nonzero exit" 1 "$([[ $rc -ne 0 ]] && echo 1 || echo 0)"
  check "failed set-mic: old mic in config" 1 "$(grep -c 'target.object = "yeti-real"' "$CONF_DIR/friday-echo-cancel.conf")"
  check "failed set-mic: old state" "$(printf 'speakers=speakers-real\nmic=yeti-real')" "$(cat "$FAKE/state")"
  check "failed set-mic: restarted again" 3 "$(grep -c 'systemctl --user restart' "$FAKE/log")"
  check "failed set-mic: canceller default again" friday-ec-source "$(cat "$FAKE/default_source")"
}

test_set_mic_sets_the_mic_to_its_base_volume() {
  setup t15
  bash "$SCRIPT" on > /dev/null
  echo 10 > "$FAKE/base-headset-mic"
  bash "$SCRIPT" set-mic headset-mic > /dev/null
  check "set-mic: volume set to base" "pactl set-source-volume headset-mic 10%" "$(grep 'set-source-volume' "$FAKE/log")"
  bash "$SCRIPT" set-speakers headset-out > /dev/null
  check "set-speakers: no volume change" 1 "$(grep -c 'set-source-volume' "$FAKE/log")"
}

test_set_mic_leaves_the_volume_when_base_is_missing_or_zero() {
  setup t16
  bash "$SCRIPT" on > /dev/null
  bash "$SCRIPT" set-mic headset-mic > /dev/null
  check "set-mic: no base, volume untouched" 0 "$(grep -c 'set-source-volume' "$FAKE/log" || true)"
  echo 0 > "$FAKE/base-yeti-real"
  bash "$SCRIPT" set-mic yeti-real > /dev/null
  check "set-mic: zero base, volume untouched" 0 "$(grep -c 'set-source-volume' "$FAKE/log" || true)"
}

test_on_installs_conf_and_sets_defaults
test_off_restores_saved_defaults
test_on_twice_keeps_original_devices
test_on_refuses_when_defaults_are_canceller
test_on_fails_if_node_never_appears
test_status_prints_defaults
test_mics_lists_inputs_without_monitors_or_canceller
test_mics_reports_a_missing_canceller_node
test_speakers_lists_outputs_without_canceller
test_lists_and_set_need_the_canceller_on
test_set_mic_rewrites_config_and_state
test_set_speakers_rewrites_config_and_state
test_set_refuses_unknown_names
test_set_mic_puts_the_old_mic_back_when_the_canceller_fails
test_set_mic_sets_the_mic_to_its_base_volume
test_set_mic_leaves_the_volume_when_base_is_missing_or_zero

if ((failures)); then echo "$failures failure(s)"; exit 1; fi
echo "all passed"
