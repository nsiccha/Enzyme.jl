#!/bin/bash
# Run named lit tests against a finished lit compile tree that build.sh left, writing only to OUT.
#
# usage: lit.sh TREE OUT [TEST...]
#   TREE  a lit compile tree, <root>/build/<commit>-lit<M> (<root> is the build root D, D/full-debug
#         or a lane's KB_DOGFOOD_ROOT). Only read: its plugin, helpers and tools are the ones tested.
#   OUT   a new or empty scratch directory. Refused inside the shared build root D, inside TREE's
#         <root>, or inside the source checkout the tree was configured from.
#   TEST  a test file or directory, relative to the test suite (Enzyme/ReverseMode/blas/x.ll), or as
#         git names it (enzyme/test/Enzyme/...) or lit names it ("Enzyme :: Enzyme/..."). With no
#         TEST, the whole suite runs, as build.sh's broad run does.
#   KB_DOGFOOD_JOBS  lit jobs (default 1)
#
# The tests are <commit>'s own: OUT/src/enzyme/test is extracted from the first repository that has
# the commit (the tree's source checkout, <root>/src, D/src, D/Enzyme.git), because the checkout a
# tree was configured from often holds another commit by the time it is read, and its test files
# then pass or fail for that commit, not this one. OUT/test/lit.site.cfg.py is TREE's, with that
# source replaced by OUT/src/enzyme and the execution root moved to OUT/test, so lit's Output/ files
# land there and a sealed tree is never written. lit runs from OUT with -v (one line per test, and
# the output of each failure) and -o OUT/results.json (every test's name, code and output); the
# console is copied to OUT/lit.log, provenance to OUT/LIT_INFO.
# exit status: lit's (0 when every test passed or failed as expected, 1 otherwise); 2 for a refusal.
set -o pipefail
refuse() { echo "refusing: $*"; exit 2; }
[ $# -ge 2 ] || refuse "usage: lit.sh TREE OUT [TEST...]"
tree_arg=$1; out_arg=$2; shift 2
published=$(realpath -m "$HOME/.local/state/kb-agents/libenzyme-dogfood")
J=${KB_DOGFOOD_JOBS:-1}

[ -d "$tree_arg" ] || refuse "$tree_arg is not a directory"
TREE=$(realpath "$tree_arg")
name=${TREE##*/}
[[ $name =~ ^([0-9a-f]{40})-lit([0-9]+)$ ]] || refuse "$tree_arg is not a lit compile tree <root>/build/<commit>-lit<M>"
commit=${BASH_REMATCH[1]}; M=${BASH_REMATCH[2]}
root=$(dirname "$(dirname "$TREE")")
[ "${TREE%/*}" = "$root/build" ] || refuse "$tree_arg is not under a build root's build/ directory"
site=$TREE/test/lit.site.cfg.py
[ -f "$site" ] && [ -f "$TREE/Enzyme/LLVMEnzyme-$M.so" ] || refuse "$tree_arg has no test/lit.site.cfg.py or Enzyme/LLVMEnzyme-$M.so; is its lit$M build finished?"
cache() { sed -n "s/^$1:[A-Z]*=//p" "$TREE/CMakeCache.txt" 2> /dev/null | head -1; }
source_dir=$(cache CMAKE_HOME_DIRECTORY)   # the enzyme/ directory the tree was configured from
lit_dir=$(cache LLVM_EXTERNAL_LIT)
[ -n "$source_dir" ] || refuse "$TREE/CMakeCache.txt names no CMAKE_HOME_DIRECTORY"
[ -f "$lit_dir/lit.py" ] || refuse "$TREE/CMakeCache.txt names no LLVM_EXTERNAL_LIT with a lit.py (${lit_dir:-none})"
grep -Fq "\"$source_dir/test/lit.cfg.py\"" "$site" || refuse "$site does not load $source_dir/test/lit.cfg.py"
checkout=$(dirname "$source_dir")

OUT=$(realpath -m "$out_arg")
inside() { case "$1/" in "$2"/*) return 0;; esac; return 1; }
inside "$OUT" "$published" && refuse "$out_arg resolves to $OUT, inside the shared build root $published; choose a scratch directory"
inside "$OUT" "$root" && refuse "$out_arg resolves to $OUT, inside the tree's build root $root; choose a scratch directory"
inside "$OUT" "$(realpath -m "$checkout")" && refuse "$out_arg resolves to $OUT, inside the source checkout $checkout; choose a scratch directory"
[ ! -e "$OUT" ] || { [ -d "$OUT" ] && [ -z "$(ls -A "$OUT")" ]; } || refuse "$out_arg is not empty; choose a new directory"

repo=
for r in "$checkout" "$root/src" "$published/src" "$published/Enzyme.git"; do
  git -C "$r" cat-file -e "$commit^{commit}" 2> /dev/null && { repo=$r; break; }
done
[ -n "$repo" ] || refuse "no repository has $commit (tried $checkout, $root/src, $published/src, $published/Enzyme.git)"
paths=(enzyme/test)
git -C "$repo" cat-file -e "$commit:enzyme/bclib" 2> /dev/null && paths+=(enzyme/bclib)   # %BClibdir

tests=()
for t in "$@"; do
  rel=${t#Enzyme :: }; rel=${rel#enzyme/test/}; rel=${rel#test/}; rel=${rel%/}
  case "/$rel/" in *"/../"*|*"/./"*|//) refuse "$t is not a path inside the test suite";; esac
  [ "${rel:0:1}" != / ] || refuse "$t is not a path inside the test suite"
  git -C "$repo" cat-file -e "$commit:enzyme/test/$rel" 2> /dev/null || refuse "$commit has no test or directory enzyme/test/$rel"
  tests+=("test/$rel")
done
[ ${#tests[@]} -gt 0 ] || tests=(test)

mkdir -p "$OUT/src" "$OUT/test" || exit 2
git -C "$repo" archive "$commit" "${paths[@]}" | tar -x -C "$OUT/src" || { echo "could not extract ${paths[*]} at $commit from $repo"; exit 2; }
python3 -I - "$site" "$OUT/test/lit.site.cfg.py" "$source_dir" "$OUT/src/enzyme" "$OUT/test" <<'SITE' || exit 2
import re, sys
site, dest, old, new, exec_root = sys.argv[1:]
with open(site) as f:
    text = f.read()
# Only whole path components: a sibling such as <old>-build keeps its name.
text = re.sub(re.escape(old) + r'(?=[/"])', lambda m: new, text)
text += f'\n# lit.sh: tests from {new}, outputs under {exec_root}; the tree is only read.\nconfig.test_exec_root = {exec_root!r}\n'
with open(dest, 'w') as f:
    f.write(text)
SITE
{
  echo "tree: $TREE"
  echo "commit: $commit"
  echo "tests: ${paths[*]} at $commit from $repo"
  echo "lit: $lit_dir/lit.py"
  echo "run: ${tests[*]}"
  echo "tool: $(realpath "$0") sha256 $(sha256sum < "$0" | cut -c1-64)"
  echo "host: ${KB_HOST:-$(hostname)} $(date -u +%FT%TZ)"
} > "$OUT/LIT_INFO"
echo "lit$M tree ${commit:0:8}, tests from $repo, output $OUT"
(cd "$OUT" && python3 "$lit_dir/lit.py" -v -j "$J" \
  -o "$OUT/results.json" "${tests[@]}") 2>&1 | tee "$OUT/lit.log"
exit "${PIPESTATUS[0]}"
