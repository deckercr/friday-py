# Lists what a reset would lose. Runs in a box of its own that can only read Friday's.
cd /home/friday || exit 1
export GIT_OPTIONAL_LOCKS=0
short() { awk -v most="$1" 'NR<=most {print} END {if (NR>most) print "  ... and " NR-most " more"}'; }
tools='-name node_modules -o -name .venv -o -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache'
# Kept by programs, not work: caches, installed packages, the test database, scratch files.
kept='-path ./.cache -o -path ./.local -o -path ./.npm -o -path ./.npm-global -o -path ./.qwen -o -path ./.test-database -o -path ./.tmp -o -path ./.friday-py.new'
skip=()
while IFS= read -r -d '' git; do
  repo=${git%/.git}; skip+=(-o -path "$repo")
  { git -C "$repo" log HEAD --branches --not --remotes --oneline --decorate 2>/dev/null | sed 's/^/  commit  /'
    git -C "$repo" stash list 2>/dev/null | sed 's/^/  stashed /'
    git -C "$repo" status --short --ignored 2>/dev/null | grep -vE '(node_modules|\.venv|__pycache__|\.pytest_cache|\.ruff_cache|\.egg-info)/$' | sed 's/^/  changed /'
  } | short 40 | sed "1i ${repo#./}:"
done < <(find . \( $tools -o $kept \) -prune -o -name .git -print0 -prune)
find . \( $tools -o $kept "${skip[@]}" \) -prune -o \( -type f -o -type l \) ! -path './.gitconfig' ! -path './.bash_history' ! -path './.bash_logout' ! -path './.bashrc' ! -path './.profile' -printf '  file    %P\n' | sort | short 40
[ ! -d .qwen ] || echo "  also    Qwen Code's own notes and past sessions (.qwen)"
exit 0
