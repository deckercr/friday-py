#!/usr/bin/env bash
# Tests for pull-backups.sh. Run: bash deploy/laptop/test-pull-backups.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/pull-backups.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

make_dumps() { # dir count
  local i
  mkdir -p "$1"
  for ((i = 1; i <= $2; i++)); do
    printf 'x' > "$1/$(printf 'friday-202612%02d-033000.dump' "$i")"
  done
}

count() { find "$1" -name 'friday-*.dump' | wc -l; }

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1: expected $2, got $3"; failures=$((failures + 1)); fi
}

test_pull_keeps_newest_14() {
  local d="$TMP/t1"; make_dumps "$d/remote" 20; mkdir -p "$d/local"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "pull_keeps_newest_14 count" 14 "$(count "$d/local")"
  check "pull_keeps_newest_14 oldest" friday-20261207-033000.dump "$(ls "$d/local" | head -1)"
  check "pull_keeps_newest_14 newest" friday-20261220-033000.dump "$(ls "$d/local" | tail -1)"
}

test_pull_does_not_delete_when_remote_empty() {
  local d="$TMP/t2"; make_dumps "$d/local" 5; mkdir -p "$d/remote"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "remote_empty count" 5 "$(count "$d/local")"
}

test_failed_rsync_does_not_prune() {
  local d="$TMP/t3"; make_dumps "$d/local" 20
  local status=0
  REMOTE="$d/missing/" LOCAL="$d/local/" bash "$SCRIPT" 2>/dev/null || status=$?
  check "failed_rsync count" 20 "$(count "$d/local")"
  check "failed_rsync exits non-zero" 1 "$status"
}

test_partial_dump_is_not_copied() {
  local d="$TMP/t4"; make_dumps "$d/remote" 2; mkdir -p "$d/local"
  printf 'x' > "$d/remote/friday-20261230-033000.dump.partial"
  REMOTE="$d/remote/" LOCAL="$d/local/" bash "$SCRIPT"
  check "partial not copied" 0 "$(find "$d/local" -name '*.partial' | wc -l)"
  check "partial others copied" 2 "$(count "$d/local")"
}

fake_programs() { # dir home|tailscale|neither
  mkdir -p "$1/bin"
  cat > "$1/bin/ssh" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "$1/ssh.log"
case "$2 \$*" in "home "*) exit 0 ;; "tailscale "*HostName=100.64.0.9*) exit 0 ;;
  "approval "*HostName=*) echo "# visit: https://login.tailscale.com/a/secret" >&2 ;; "neither "*HostName=*) echo "Host key verification failed." >&2 ;; esac
exit 255
EOF
  printf '#!/usr/bin/env bash\necho 100.64.0.9\n' > "$1/bin/tailscale"
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "%s/rsync.log"\n' "$1" > "$1/bin/rsync"
  chmod +x "$1"/bin/*
}

test_which_way_to_mindforge() {
  local d status way
  for way in home tailscale neither approval; do
    d="$TMP/way-$way"; fake_programs "$d" "$way"; make_dumps "$d/local" 20; status=0
    PATH="$d/bin:$PATH" REMOTE="mindforge:backups/friday/" LOCAL="$d/local/" bash "$SCRIPT" 2>"$d/said" || status=$?
    case "$way" in
      home|tailscale) check "$way: succeeds, newest 14 kept" "0 14" "$status $(count "$d/local")" ;;&
      home) check "home: plain ssh" "ssh -o BatchMode=yes -o ConnectTimeout=10" "$(grep ^ssh "$d/rsync.log")" ;;
      tailscale) check "away: over tailscale" "ssh -o BatchMode=yes -o ConnectTimeout=10 -o HostName=100.64.0.9" "$(grep ^ssh "$d/rsync.log")" ;;
      neither) check "neither: fails" 1 "$status"; check "neither: nothing copied or pruned" "20 no" "$(count "$d/local") $([[ -e $d/rsync.log ]] && echo yes || echo no)"
        check "neither: says why" 1 "$(grep -c "Host key verification failed" "$d/said")" ;;
      approval) check "approval due: says so, without the link" "1 0 1" "$status $(grep -c login.tailscale "$d/said") $(grep -c "needs approving" "$d/said")" ;;
    esac
  done
}

test_a_copy_that_hangs_is_ended() {
  local d="$TMP/hang" status=0; fake_programs "$d" home; make_dumps "$d/local" 20
  printf '#!/usr/bin/env bash\nsleep 30\n' > "$d/bin/rsync"
  COPY_SECONDS=1 PATH="$d/bin:$PATH" REMOTE="mindforge:backups/friday/" LOCAL="$d/local/" timeout 10 bash "$SCRIPT" 2>/dev/null || status=$?
  check "hanging copy: ends, nothing pruned" "1 20" "$status $(count "$d/local")"
}

test_which_way_to_mindforge
test_a_copy_that_hangs_is_ended
test_pull_keeps_newest_14
test_pull_does_not_delete_when_remote_empty
test_failed_rsync_does_not_prune
test_partial_dump_is_not_copied
exit $((failures > 0))
