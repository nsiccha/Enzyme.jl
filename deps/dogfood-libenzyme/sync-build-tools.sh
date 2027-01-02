#!/bin/bash
# Refresh the Linux build host's entry points from one published Enzyme.jl
# commit. The native source checkout and the build/install trees are unrelated.
set -euo pipefail
umask 077
state=$HOME/.local/state/kb-agents
dest=$state/libenzyme-dogfood
mirror=$state/git-mirrors/Enzyme.jl.git
ref=refs/kb-fetched/local/dogfood
tools=(build.sh lit.sh relink.py)

mkdir -p "$dest"
exec 9<"$dest"
flock 9
stage=$(mktemp -d "$dest/.tools.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

line_git() { git --no-replace-objects --git-dir="$mirror" "$@"; }
tip() { line_git rev-parse --verify "$ref^{commit}"; }
while true; do
  commit=$(tip)
  # Stage the whole set before replacing anything. In particular a missing
  # helper or a symlink in the tree must not leave a half-updated install.
  for name in "${tools[@]}"; do
    path=deps/dogfood-libenzyme/$name
    entry=$(line_git ls-tree "$commit" -- "$path")
    if [[ $entry != "100755 blob "* ]]; then
      echo "Expected an executable file at $commit:$path" >&2
      exit 1
    fi
    line_git cat-file blob "$commit:$path" > "$stage/$name"
    if [[ ! -s $stage/$name || -L $dest/$name || ( -e $dest/$name && ! -f $dest/$name ) ]]; then
      echo "Cannot install $commit:$path over $dest/$name" >&2
      exit 1
    fi
    chmod 700 "$stage/$name"
  done
  for name in "${tools[@]}"; do
    if cmp -s "$stage/$name" "$dest/$name" && [[ $(stat -c %a "$dest/$name") == 700 ]]; then
      continue
    fi
    # A running shell keeps its open file, even across a new publication.
    mv -fT -- "$stage/$name" "$dest/$name"
    echo "Installed $name from $commit"
  done
  # Path notifications can coalesce while the service is running.
  latest=$(tip)
  [[ $latest != "$commit" ]] || break
done
