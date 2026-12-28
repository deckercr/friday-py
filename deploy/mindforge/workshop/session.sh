#!/usr/bin/env bash
# Runs inside the box: shows the one Qwen Code session, starting it if asked to.
#   session.sh attach    only if there is one (exit 3 if not)
#   session.sh new       the one there is, or a new one
#   session.sh continue  the one there is, or the last conversation again
#   session.sh there     says whether there is one, without showing it
#   session.sh begin [new|continue]  starts one without showing it (talk.py uses this)
set -uo pipefail
mux() { tmux -L friday -f /opt/friday/tmux.conf "$@"; }
if mux has-session -t =qwen 2>/dev/null; then
  case "${1:-new}" in there|begin) exit 0 ;; esac
  exec tmux -L friday -f /opt/friday/tmux.conf attach-session -t =qwen
fi
cd "$HOME/friday-py" || exit 4
show=()
if [ "${1:-new}" = begin ]; then show=(-d -x 82 -y 43); shift; fi
case "${1:-new}" in
  new)      command=(qwen) ;;
  continue) command=(qwen --continue) ;;
  *)        exit 3 ;;
esac
# How Friday talks to it: she adds words to one file and reads what it does from the other.
talk="$HOME/.qwen/friday"
mkdir -p "$talk" && : > "$talk/words.jsonl" && : > "$talk/events.jsonl"
command+=(--input-file "$talk/words.jsonl" --json-file "$talk/events.jsonl")
exec tmux -L friday -f /opt/friday/tmux.conf new-session "${show[@]}" -s qwen "${command[@]}"
