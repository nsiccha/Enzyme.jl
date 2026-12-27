#!/bin/bash
# Build the dogfood libEnzyme line (deps/dogfood_libenzyme.toml) on a Linux x86_64 build host and
# install it beside its provenance:
#   <O>/<sha>/llvm15/  libEnzyme-15.so + libEnzymeBCLoad-15.so against LLVM_full_jll 15.0.7 (Julia 1.10)
#   <O>/<sha>/llvm18/  libEnzyme-18.so + libEnzymeBCLoad-18.so against LLVM_full_jll 18.1.7 (Julia 1.12)
#   <O>/<sha>/llvm20/  libEnzyme-20.so + libEnzymeBCLoad-20.so against LLVM_full_jll 20.1.8+2 (Julia 1.13;
#                      the build Julia 1.13.1's own libLLVM_jll 20.1.8+2 comes from)
# and run the libEnzyme lit tests on an LLVM 16 opt plugin (upstream's lit CI configuration):
#   <O>/<sha>/lit16-summary.txt           the combined gate for test/Enzyme, test/TypeAnalysis and
#                                         test/ActivityAnalysis. A repair needs 0 failed.
#   <O>/<sha>/lit16-broad-summary.txt     the whole test tree, informational: about 303 tests fail on
#                                         a host without the MLIR, clang and Fortran tools.
#   <O>/<sha>/lit16-broad-failed.txt      the broad run's failed and unresolved tests, sorted
#   <O>/<sha>/lit16-broad-new-failures.txt  those that the nearest built ancestor's list lacks
#   <O>/<sha>/lit16-results.txt           every gate test's result, "<code> <name>" sorted by name
#   <O>/<sha>/lit16-broad-results.txt     the same for the broad run
#   <O>/<sha>/lit16-changed-tests.txt     the files under enzyme/test the commit adds (A) or modifies (M)
#                                         since that ancestor (its parent without one), each as
#                                         "<A|M> <code> <name>": the gate's code, else the broad run's,
#                                         else NOT RUN (no test of that name ran: a helper, or a test
#                                         neither run reached). Files in Inputs/, which lit never runs,
#                                         are left out.
#   lit's own JSON (each test's code, time and output) stays beside the logs below:
#   <sha>-lit16.lit.json and <sha>-lit16.lit-broad.json.
# lit20 runs test/Enzyme on an LLVM 20 plugin (the LLVM a Julia 1.13 consumer loads), informational.
# Both lit targets also build the helper programs their tests run (H below), where the source
# defines them: the default "all" target leaves them out, and a test whose helper is missing fails.
#
# usage: build.sh [targets...]   (default: lib15 lib18 lib20 lit16)
#   KB_DOGFOOD_ROOT  build root <D> (default ~/.local/state/kb-agents/libenzyme-dogfood): compile
#                    trees go to <D>/build/<sha>-<target>, with their logs beside them
#                    (<sha>-lit16.lit.log is the gate's log, <sha>-lit16.lit-broad.log the broad run's)
#   KB_DOGFOOD_SRC   source checkout (default <D>/src; must be a clean tree, enzyme/ inside)
#   KB_DOGFOOD_OUT   install root <O> (default <D>; a staging root installs nothing the resolver reads)
#                    Set a staging root to collect rebuilt libraries for an already published target.
#   KB_DOGFOOD_JOBS  compiler and lit jobs (default 16)
#   KB_DOGFOOD_DEBUG lines (default) keeps file and line numbers in backtraces. The files are named
#                    enzyme/..., build/... and llvm/..., without the folders of the build host, because
#                    these libraries are published. For the same reason lib15, lib18 and lib20 carry no
#                    RUNPATH: Julia has loaded its own libLLVM before it loads libEnzyme.
#                    For local variables and types, run KB_DOGFOOD_DEBUG=full build.sh lib15
#                    (or another target), which keeps the real source paths. Full-debug trees and
#                    installs go under <D>/full-debug;
#                    KB_DOGFOOD_OUT still overrides the install root.
# exit status: 0 after BUILD_OK, which needs every requested target built and installed and the
# lit16 gate passed; 1 after BUILD_FAIL; 2 for a missing/dirty source or invalid debug mode.
# The build host runs an installed copy of this file as <D>/build.sh; this file is its source.
#
# Compile trees under the shared root (~/.local/state/kb-agents/libenzyme-dogfood, full-debug
# included) are left read-only once their target's build and lit runs finish, and made writable
# again before cmake reconfigures them. A stray compile into a finished tree then fails with
# "Permission denied" instead of leaving an object that a later build of the same tree, or a
# diagnostic relink, links without notice (snag shared-libenzyme-773561d8). A lane-private
# KB_DOGFOOD_ROOT keeps writable trees. To delete a shared tree by hand, chmod -R u+w it first
# (the fleet sweep does). To try a changed source against a finished tree, use relink.py beside
# this file; to run named lit tests against a finished lit tree, lit.sh. Both read the tree and
# write only to a scratch directory.
set -o pipefail
published_root=$HOME/.local/state/kb-agents/libenzyme-dogfood
D=${KB_DOGFOOD_ROOT:-$published_root}
S=${KB_DOGFOOD_SRC:-$D/src}
SRC=$S/enzyme
SHA=$(git -C $S rev-parse HEAD) || { echo "refusing: $S is not a git checkout"; exit 2; }
DIRTY=$(git -C $S status --porcelain --untracked-files=no | wc -l)
[ "$DIRTY" -eq 0 ] || { echo "refusing: $S has $DIRTY modified tracked files"; exit 2; }
A=$HOME/.julia/artifacts
LLVM15=$A/bc00f0454c7a931d3b569ad1fec7ede3b8ff9788
LLVM16=$A/e4dcdbd63ddce19e5bc4d33cea396ae0a53344d1
LLVM18=$A/4b10dbd3635fbac231d39dcaf88b394ccf5ebd9c
LLVM20=$A/0f9628f1ffef5adbbde95d9a1e7006b3fc7433d0   # LLVM_full_jll 20.1.8+2, x86_64-linux-gnu-cxx11
J=${KB_DOGFOOD_JOBS:-16}
WHAT=${*:-"lib15 lib18 lib20 lit16"}
debug=${KB_DOGFOOD_DEBUG:-lines}
case "$debug" in
  lines)
    build_root=$D
    cmake_flags=(-DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS=${CXXFLAGS:+$CXXFLAGS }-g1")
    ;;
  full)
    build_root=$D/full-debug
    cmake_flags=(-DCMAKE_BUILD_TYPE=RelWithDebInfo)
    ;;
  *) echo "unknown KB_DOGFOOD_DEBUG: $debug (expected lines or full)"; exit 2;;
esac
O=${KB_DOGFOOD_OUT:-$build_root}
OUT=$O/$SHA; mkdir -p "$OUT" "$build_root/build"
echo "host=${KB_HOST:-?} branch=$(git -C $S rev-parse --abbrev-ref HEAD) sha=$SHA src=$S targets=[$WHAT] debug=$debug script=$(sha256sum < "$0" | cut -c1-12) $(date -u +%FT%TZ)" | tee -a $OUT/BUILD_INFO

# Pkg.gc follows registered Artifacts.toml files. Root the whole toolchain before
# downloading anything, but only restore trees needed by the requested targets.
need=()
for w in $WHAT; do
  case $w in
    lib15|lit16|lib18|lib20|lit20) need+=("llvm${w:3}");;
  esac
done
if ! JULIA_DEPOT_PATH="$HOME/.julia:" flock "$D/Artifacts.toml.lock" julia --startup-file=no -e '
  using Pkg.Artifacts, TOML
  toml = ARGS[1]
  needed = Set(split(ARGS[2]))
  names = Set{String}()
  for binding in ARGS[3:end]
    name, hash = split(binding, "=")
    push!(names, name)
    bind_artifact!(toml, String(name), Base.SHA1(hash); force=true)
  end
  for stale in setdiff(keys(TOML.parsefile(toml)), names)
    unbind_artifact!(toml, stale)
  end
  for name in needed
    ensure_artifact_installed(String(name), toml)
  end' "$D/Artifacts.toml" "${need[*]}" \
      "llvm15=${LLVM15##*/}" "llvm16=${LLVM16##*/}" "llvm18=${LLVM18##*/}" "llvm20=${LLVM20##*/}"; then
  echo "failed to prepare the LLVM artifacts in $D/Artifacts.toml"
  echo BUILD_FAIL
  exit 1
fi

# lit's closing report: the failed test names, when there are any, and the counts. A log without
# one (lit was killed, or never started) gives its last lines instead.
lit_report() {
  awk '/^[A-Z][A-Za-z ]* Tests \([0-9]+\):$/ || /^Testing Time:/ { p = 1 } p' "$1" | grep . || tail -15 "$1"
}
lit_counts() {
  awk '/^Testing Time:/ { p = 1 } p' "$1" | grep . || tail -15 "$1"
}
# Every test lit lists by name in its closing report (failed, unresolved, timed out), sorted.
lit_failed() {
  grep -E '^  Enzyme :: ' "$1" | sed 's/^  //' | LC_ALL=C sort
}
# Every test in lit's -o JSON as "<code> <name>", sorted by name; nothing, and a note on stderr,
# when lit wrote no JSON (it was killed, or never started).
lit_results() {
  python3 -I -c '
import json, sys
try:
    tests = json.load(open(sys.argv[1]))["tests"]
except (OSError, ValueError, KeyError) as e:
    sys.exit("no per-test results: %s" % e)
for t in sorted(tests, key=lambda t: t["name"]):
    print(t["code"], t["name"])' "$1"
}
# The files under enzyme/test that HEAD adds or modifies since commit $1, as "<A|M> <code> <name>":
# the code from the first of the JSON files $2... that names the test, else NOT RUN.
lit_changed() {
  local since=$1; shift
  git -C $S diff -z --no-renames --diff-filter=AM --name-status "$since" HEAD -- enzyme/test | python3 -I -c '
import json, sys
codes = {}
for path in reversed(sys.argv[1:]):  # the first file named wins
    try:
        codes.update((t["name"], t["code"]) for t in json.load(open(path))["tests"])
    except (OSError, ValueError, KeyError):
        pass
fields = sys.stdin.buffer.read().decode().split("\0")
for status, path in sorted(zip(fields[0::2], fields[1::2]), key=lambda f: f[1]):
    rel = path[len("enzyme/test/"):]
    if "Inputs" not in rel.split("/")[:-1]:  # lit.cfg.py excludes Inputs directories
        name = "Enzyme :: " + rel
        print(status, codes.get(name, "NOT RUN"), name)' "$@"
}

# Seal finished trees in the shared root (see the header); `sealing` names the tree this run is
# building, sealed when the next target starts or after the last one, whichever path it left by.
case "$(realpath -m "$build_root")/" in
  "$(realpath -m "$published_root")"/*) seal=1;;
  *) seal=0;;
esac
seal_tree() {
  [ "$seal" = 1 ] && [ -n "$1" ] && [ -d "$1" ] || return 0
  chmod -R a-w "$1/" || { echo "seal FAILED: $1 is still writable"; fail=1; }
}

fail=0
sealing=
for w in $WHAT; do
  seal_tree "$sealing"; sealing=
  B=$build_root/build/$SHA-$w
  case $w in
    lib15) LL=$LLVM15; FLAGS="-DENZYME_EXTERNAL_SHARED_LIB=ON -DCMAKE_SKIP_RPATH=ON"; T="Enzyme-15 EnzymeBCLoad-15"; V=15; H=;;
    lib18) LL=$LLVM18; FLAGS="-DENZYME_EXTERNAL_SHARED_LIB=ON -DCMAKE_SKIP_RPATH=ON"; T="Enzyme-18 EnzymeBCLoad-18"; V=18; H=;;
    lib20) LL=$LLVM20; FLAGS="-DENZYME_EXTERNAL_SHARED_LIB=ON -DCMAKE_SKIP_RPATH=ON"; T="Enzyme-20 EnzymeBCLoad-20"; V=20; H=;;
    # H: test helpers. test/Enzyme loads the call handler plugin (%loadTestCallHandler);
    # test/ActivityAnalysis runs the re-evaluation program; test/TypeAnalysis runs the type-tree program.
    lit16) LL=$LLVM16; FLAGS="-DENZYME_CLANG=OFF -DENZYME_EXTERNAL_SHARED_LIB=OFF -DLLVM_EXTERNAL_LIT=$LLVM16/tools/lit"; T="LLVMEnzyme-16"; V=16; H="EnzymeTestCallHandler-16 EnzymeActivityReEvaluationTest EnzymeTypeTreeInsertionTest";;
    lit20) LL=$LLVM20; FLAGS="-DENZYME_CLANG=OFF -DENZYME_EXTERNAL_SHARED_LIB=OFF -DLLVM_EXTERNAL_LIT=$LLVM20/tools/lit"; T="LLVMEnzyme-20"; V=20; H="EnzymeTestCallHandler-20";;
    *) echo "unknown target $w"; fail=1; continue;;
  esac
  [ -d $LL/lib/cmake/llvm ] || { echo "missing LLVM cmake directory for $w: $LL/lib/cmake/llvm"; fail=1; continue; }
  if [ -d "$B" ]; then
    chmod -R u+w "$B/" || { echo "cannot make $B writable for $w"; fail=1; continue; }
  fi
  sealing=$B
  echo "== $w ($T) $(date +%T)"
  target_flags=("${cmake_flags[@]}")
  if [ "$debug" = lines ]; then  # these libraries are published: name no folder of this host in them
    target_flags[1]+=" -ffile-prefix-map=$B=build -ffile-prefix-map=$SRC=enzyme -ffile-prefix-map=$LL=llvm"
  fi
  cmake -DLLVM_DIR=$LL/lib/cmake/llvm "${target_flags[@]}" -DENZYME_ENABLE_BENCHMARKS=OFF $FLAGS -B$B -S$SRC > $B.cmake.log 2>&1 || { echo "cmake FAILED $w"; tail -20 $B.cmake.log; fail=1; continue; }
  if [ -n "$H" ]; then  # a source older than a helper's tests does not define that helper
    defined=$(cmake --build $B --target help 2>/dev/null)
    for h in $H; do
      case "$defined" in *" $h"*) T="$T $h";; esac
    done
  fi
  cmake --build $B --parallel $J -t $T > $B.build.log 2>&1 || { echo "build FAILED $w"; grep -m5 -B2 -A5 'error' $B.build.log; fail=1; continue; }
  echo "built $w ($T) $(date +%T)"
  LIT="python3 $LL/tools/lit/lit.py -s -j $J --no-progress-bar"
  case $w in
    lit16)
      gate=(test/Enzyme test/TypeAnalysis test/ActivityAnalysis)
      rm -f $B.lit.json $B.lit-broad.json
      json=$(realpath -m $B.lit.json)   # lit runs inside the tree
      (cd "$B" && timeout 3600 $LIT -o "$json" "${gate[@]}") > $B.lit.log 2>&1; rc=$?
      { echo "lit16 gate: ${gate[*]} on the LLVM 16 plugin, commit $SHA, lit exit $rc"; lit_report $B.lit.log; } | tee $OUT/lit16-summary.txt
      [ $rc -eq 0 ] || { echo "lit16 gate FAILED (lit exit $rc), log $B.lit.log"; fail=1; }
      lit_results $B.lit.json > $OUT/lit16-results.txt
      # The whole tree also exercises BCLoader, MLIR, clang Integration and Fortran.
      # Missing tools can cause failures here; the broad run is informational.
      timeout 3600 $LIT -o $B.lit-broad.json $B/test > $B.lit-broad.log 2>&1; rc=$?
      { echo "lit16 broad suite: the whole test tree, informational, commit $SHA, lit exit $rc"; lit_counts $B.lit-broad.log; } | tee $OUT/lit16-broad-summary.txt
      lit_failed $B.lit-broad.log > $OUT/lit16-broad-failed.txt
      lit_results $B.lit-broad.json > $OUT/lit16-broad-results.txt
      # Compare with the nearest ancestor that has a list, in this install root or the default one.
      rm -f $OUT/lit16-broad-new-failures.txt
      base=
      for a in $(git -C $S rev-list --first-parent -n 50 HEAD^ 2>/dev/null); do
        for r in $O $D; do
          [ -f $r/$a/lit16-broad-failed.txt ] && { base=$r/$a/lit16-broad-failed.txt; break 2; }
        done
      done
      since=$(git -C $S rev-parse -q --verify HEAD^)
      if [ -n "$base" ]; then
        echo "broad suite, failing here but not on ${a:0:8}:"
        LC_ALL=C comm -13 $base $OUT/lit16-broad-failed.txt | tee $OUT/lit16-broad-new-failures.txt
        since=$a
      fi
      rm -f $OUT/lit16-changed-tests.txt
      if [ -n "$since" ]; then
        echo "tests added (A) or modified (M) since ${since:0:8}:"
        lit_changed $since $B.lit.json $B.lit-broad.json | tee $OUT/lit16-changed-tests.txt
      fi
      ;;
    lit20)   # test/Enzyme on LLVM 20, informational: the tests' CHECK lines are written for LLVM 15/16
             # output, so tag v0.0.301 itself fails 708 of 1099 here (value names, i8* vs ptr, the removed
             # -opaque-pointers flag). Compare $OUT/lit20-failed.txt with the v0.0.301 baseline list
             # <D>/lit20-baseline-v0.0.301-failed.txt: a test failing here and passing there is a regression.
      timeout 3600 $LIT $B/test/Enzyme > $B.lit.log 2>&1; echo "lit rc=$?"
      tail -6 $B.lit.log | tee $OUT/lit20-summary.txt
      lit_failed $B.lit.log > $OUT/lit20-failed.txt
      [ -f $D/lit20-baseline-v0.0.301-failed.txt ] && { echo "failing here but passing on v0.0.301:"; LC_ALL=C comm -13 $D/lit20-baseline-v0.0.301-failed.txt $OUT/lit20-failed.txt | tee $OUT/lit20-new-failures.txt; }
      ;;
    *)
      if [[ $OUT -ef $published_root/$SHA ]]; then
        if [[ -f $OUT/llvm$V/SHA256SUMS ]]; then
          echo "Keeping published llvm$V libraries for $SHA"
          (cd "$OUT/llvm$V" && sha256sum -c SHA256SUMS) || fail=1
          continue
        elif [[ -f $OUT/llvm$V.tar.zst ]]; then
          echo "Keeping archived llvm$V libraries for $SHA"
          continue
        fi
      fi
      mkdir -p $OUT/llvm$V &&
        cp $B/Enzyme/libEnzyme-$V.so $B/BCLoad/libEnzymeBCLoad-$V.so $OUT/llvm$V/ &&
        cp $B.build.log $OUT/llvm$V/build.log &&
        (cd $OUT/llvm$V && sha256sum *.so | tee SHA256SUMS) || { echo "install FAILED $w"; fail=1; }
      ;;
  esac
done
seal_tree "$sealing"
[ $fail -eq 0 ] && echo BUILD_OK || echo BUILD_FAIL
exit $fail
