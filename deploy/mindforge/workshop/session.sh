#!/usr/bin/env bash
# Runs inside the box: shows the one Qwen Code session, starting it if asked to.
#   session.sh attach    only if there is one (exit 3 if not)
#   session.sh new       the one there is, or a new one
#   session.sh continue  the one there is, or the last conversation again
#   session.sh there     says whether there is one, without showing it
#   session.sh begin [new|continue]  starts one without showing it (talk.py uses this)
# FRIDAY_TMUX names another tmux server, so checks never touch the user's session.
set -uo pipefail
server=${FRIDAY_TMUX:-friday}
mux() { tmux -L "$server" -f /opt/friday/tmux.conf "$@" 9>&-; }  # tmux stays; it must not keep the lock
there() { mux has-session -t =qwen 2>/dev/null; }
begin=
if [ "${1:-new}" = begin ]; then begin=yes; shift; fi
case "${1:-new}" in
  there)    there && exit 0; exit 3 ;;
  attach)   there || exit 3 ;;
  new)      command=(qwen) ;;
  continue) command=(qwen --continue) ;;
  *)        exit 3 ;;
esac
if [ "${1:-new}" != attach ]; then
  # Two viewers may ask at once: the second waits, then finds the first one's session.
  mkdir -p "$HOME/.qwen" && exec 9>"$HOME/.qwen/$server.lock" && flock -w 10 9 || exit 5
  if ! there; then
    cd "$HOME/friday-py" || exit 4
    # How Friday talks to it: she adds words to one file and reads what it does from the other.
    talk="$HOME/.qwen/$server"
    mkdir -p "$talk" && : > "$talk/words.jsonl" && : > "$talk/events.jsonl" && : > "$talk/jobs.jsonl" || exit 5
    command+=(--input-file "$talk/words.jsonl" --json-file "$talk/events.jsonl")
    mux new-session -d -x 82 -y 43 -s qwen "${command[@]}" || exit 5
  fi
  exec 9>&-
fi
[ -n "$begin" ] && exit 0
exec tmux -L "$server" -f /opt/friday/tmux.conf attach-session -t =qwen
