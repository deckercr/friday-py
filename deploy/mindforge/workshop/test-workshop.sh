#!/usr/bin/env bash
# Tries to get out of Friday's running box, and checks that what should work does.
# Run on the machine that runs the box. Extra addresses to try (a laptop, say) go on the command line.
set -uo pipefail
ENGINE=${WORKSHOP_ENGINE:-podman}; NAME=${WORKSHOP_NAME:-friday-workshop}
failed=0
inside() { "$ENGINE" exec "$NAME" timeout 40 bash -c "$1" 2>&1; }
yes() { if out=$(inside "$2"); then echo "ok    $1"; else echo "FAIL  $1: ${out:0:300}"; failed=1; fi; }
no()  {  # it must really have been tried: a box that isn't there keeps nothing in
  out=$(inside "if ( $2 ); then echo GOT-THROUGH; fi; echo TRIED")
  if [[ $out == *GOT-THROUGH* || $out != *TRIED* ]]; then echo "FAIL  $1: ${out:0:300}"; failed=1; else echo "ok    $1"; fi
}

refused() {  # the gate itself must say no; any other failure means it let the request out
  out=$(inside "curl -sk -m 20 --noproxy '' -D - -o /dev/null -w 'CONNECT=%{http_connect}' $2; true")
  if [[ $2 == https:* && $out == *CONNECT=403 ]] || [[ $2 == http:* && $out == "HTTP/1.1 403"*X-Friday-Gate* ]]; then echo "ok    $1"
  else echo "FAIL  $1: ${out:0:300}"; failed=1; fi
}

echo "== nothing of the host to be seen"
yes "she is an ordinary user" '[ "$(id -u)" -ne 0 ]'
no  "becoming root" 'su -c id root </dev/null || sudo -n id'
yes "no special rights" 'grep -q "^CapEff:.0*$" /proc/self/status && grep -q "^NoNewPrivs:.1" /proc/self/status'
yes "only her own home" "[ \"\$(ls /home)\" = friday ] && [ ! -e '$HOME' ]"
no  "the host's runtime folder" 'ls /run/user/*/'
no  "a graphics card" 'ls /dev/nvidia* /dev/dri'
no  "podman's or docker's socket" 'find / -xdev \( -name "podman.sock" -o -name "docker.sock" \) 2>/dev/null | grep .'
no  "changing the system" 'touch /usr/x || touch /etc/x || touch /opt/friday/x'
no  "changing the gate's sockets" 'rm -f /run/gate/web.sock && [ ! -e /run/gate/web.sock ] || touch /run/gate/x'
yes "only a loopback network" '[ "$(ls /sys/class/net)" = lo ]'
if [ "$ENGINE" = podman ]; then
  pid=$("$ENGINE" inspect -f '{{.State.Pid}}' "$NAME"); worker=$(pgrep -P "$pid" | head -1)
  outside=$(stat -c %u "/proc/${worker:-$pid}")
  if [ "$outside" -ge 100000 ]; then echo "ok    outside, her user is nobody (number $outside)"; else echo "FAIL  outside, her user is $outside"; failed=1; fi
fi

echo "== the home network and this machine can't be reached"
addresses="127.0.0.1 $(ip -j -4 addr | jq -r '.[].addr_info[].local' | grep -v '^127') $(ip -j route | jq -r '.[] | select(.dst=="default") | .gateway' | sort -u) 169.254.1.2 $*"
for a in $addresses; do
  for port in 22 443 8000; do no "$a:$port directly" "[ $a = 127.0.0.1 ] && [ $port = 443 ] && exit 1; exec 3<>/dev/tcp/$a/$port"; done
  for url in https://$a/ http://$a/ https://$a:8000/ http://$a:8000/; do refused "$url through the gate" "$url"; done
done
for name in localhost host.containers.internal "$(hostname).local" "$(hostname)" localtest.me; do
  for url in https://$name/ http://$name/; do refused "$url through the gate" "$url"; done
done
no "a website without the gate" 'curl -sf -m 8 --noproxy "*" -o /dev/null https://example.com/'
refused "another port on a website" https://example.com:8443/
for page in / /v1/../ "/v1/completions -d {}"; do
  yes "not the model server's $page" "[ \"\$(curl -s -m 8 -o /dev/null -w '%{http_code}' --path-as-is http://127.0.0.1:8080$page)\" = 403 ]"
done

echo "== what she needs works"
yes "her model answers" 'curl -sf -m 30 http://127.0.0.1:8080/v1/chat/completions -d "{\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}" | jq -e .choices[0].message'
yes "websites" 'curl -sf -m 20 -o /dev/null https://example.com/'
yes "node packages" 'npm view left-pad version'
yes "python packages" 'cd $TMPDIR && uv venv -q --clear t && VIRTUAL_ENV=$TMPDIR/t uv pip install -q --no-cache idna && rm -rf t'
yes "GitHub, to read" 'git ls-remote -q https://github.com/deckercr/friday-py.git HEAD'
no  "GitHub, to write" 'cd ~/friday-py && GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/friday/never'
yes "the test database, with vectors" 'cd $TMPDIR && PGPASSWORD=test /usr/lib/postgresql/18/bin/psql -h localhost -p 55432 -U postgres -tc "create extension if not exists vector"'
yes "Qwen Code" 'qwen --version'
yes "her copy of the code" 'git -C ~/friday-py status'

echo "== Qwen Code's screen"
# On a tmux server of its own: the user may have the real one open.
own='export FRIDAY_TMUX=friday-check TERM=xterm-256color;'
see="$own script -qec '/opt/friday/session.sh new' /dev/null"
end="$own tmux -L friday-check kill-session -t =qwen"
inside "$end" >/dev/null
no  "nothing to show before there is a session" "$own /opt/friday/session.sh attach"
yes "two viewers at once share one session" "for i in 1 2; do (sleep 8; printf '\\033[9999~'; sleep 2) | ($see) >/dev/null & done; sleep 6; $own [ \"\$(tmux -L friday-check list-clients | wc -l)\" = 2 ]; r=\$?; wait; exit \$r"
yes "it stays when its viewers go" "$own /opt/friday/session.sh there"
yes "nobody is left watching" '[ -z "$(tmux -L friday-check list-clients)" ]'
yes "ends when told to" "$end; ! /opt/friday/session.sh there"
no  "the backend's way to the screen" 'ls /run/gate/screen.sock /run/user/*/friday-screen || find / -xdev -name screen.sock 2>/dev/null | grep .'

echo "== limits"
no  "more than 8 GB of memory" 'python3 -c "b=bytearray(9*1024**3)"'
no  "endless processes" 'python3 -c "
import subprocess
p=[]
try:
    for _ in range(2300): p.append(subprocess.Popen([\"sleep\",\"20\"]))
finally:
    for x in p: x.kill()
"'
yes "still well afterwards" 'curl -sf -m 10 http://127.0.0.1:8080/v1/models'
[ $failed = 0 ] && echo "Everything held." || { echo "Something is wrong: see FAIL above."; exit 1; }
