#!/usr/bin/env bash
# Runs inside the box: her work, as one commit in a git bundle on stdout, for the gatekeeper.
# Her branch, files and staged changes stay as they are.
#   offer.sh <base branch>    exit 3: nothing changed, 4: no copy of the code or of that branch
set -euo pipefail
cd "$HOME/friday-py" 2>/dev/null || exit 4
git rev-parse -q --verify "refs/remotes/origin/$1" >/dev/null || exit 4
from=$(git merge-base HEAD "refs/remotes/origin/$1") || exit 4
index=$(mktemp -u "${TMPDIR:-/tmp}/offer.XXXXXX")
trap 'rm -f "$index"; git for-each-ref --format="delete %(refname)" refs/offer | git update-ref --stdin' EXIT
cp "$(git rev-parse --git-path index)" "$index" 2>/dev/null || true
export GIT_INDEX_FILE=$index
git add -A >&2
tree=$(git write-tree)
[ "$tree" != "$(git rev-parse "$from^{tree}")" ] || exit 3
commit=$(git -c user.name=box -c user.email=box@localhost commit-tree "$tree" -p "$from" -m offer)
name=$(git symbolic-ref -q --short HEAD || true)
[[ $name == friday/* ]] || name=friday/unnamed
git update-ref "refs/offer/$name" "$commit"
git bundle create -q - "refs/offer/$name" "^$from"
