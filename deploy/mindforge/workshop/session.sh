#!/usr/bin/env bash
# Runs inside the box: shows the one Qwen Code session, starting it if asked to.
#   session.sh attach    only if there is one (exit 3 if not)
#   session.sh new       the one there is, or a new one
#   session.sh continue  the one there is, or the last conversation again
#   session.sh there     says whether there is one, without showing it
set -uo pipefail
mux() { tmux -L friday -f /opt/friday/tmux.conf "$@"; }
if mux has-session -t =qwen 2>/dev/null; then
  [ "${1:-new}" = there ] && exit 0
  exec tmux -L friday -f /opt/friday/tmux.conf attach-session -t =qwen
fi
cd "$HOME/friday-py" || exit 4
case "${1:-new}" in
  new)      command=(qwen) ;;
  continue) command=(qwen --continue) ;;
  *)        exit 3 ;;
esac
exec tmux -L friday -f /opt/friday/tmux.conf new-session -s qwen "${command[@]}"
