#!/usr/bin/env bash
# Runs inside the box: opens its two ways out, the test database, and her copy of the code.
set -uo pipefail
mkdir -p "$TMPDIR" "$HOME/.cache" "$HOME/.local/bin"

socat TCP-LISTEN:8080,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/run/gate/model.sock &
socat TCP-LISTEN:3128,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/run/gate/web.sock &

# The database is only for tests, so it starts empty every time.
PG=/usr/lib/postgresql/18/bin; DATA=$HOME/.test-database
rm -rf "$DATA"
"$PG/initdb" -D "$DATA" -U postgres --auth=scram-sha-256 --pwfile=<(echo test) --no-sync >/dev/null \
  && "$PG/postgres" -D "$DATA" -p 55432 -c listen_addresses=127.0.0.1 -c unix_socket_directories= -c fsync=off &

# A screen nobody sees, for the tests of her window and tray.
mkdir -p -m 1777 /tmp/.X11-unix; Xvfb "$DISPLAY" -screen 0 1280x800x24 >/dev/null 2>&1 &

git config --global user.name >/dev/null || git config --global user.name "Friday"
git config --global user.email >/dev/null || git config --global user.email "friday@localhost"
# Fetched beside its place and moved there when complete, so half a copy never counts.
NEW=$HOME/.friday-py.new
until [ -e "$HOME/friday-py" ]; do
  rm -rf "$NEW"
  { git clone -q --branch "${FRIDAY_BRANCH:-mindforge/remote-backend}" https://github.com/deckercr/friday-py.git "$NEW" \
      && mv -T "$NEW" "$HOME/friday-py"; } \
    || { echo "couldn't fetch the code yet; trying again in 15 seconds"; sleep 15; }
done
echo "the box is ready"
wait
