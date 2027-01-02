#!/bin/bash
# Check build tool installation, build.sh's control flow, exit status, lit reports and read-only trees,
# relink.py's selection, outputs and refusals, and lit.sh's test sources, site config and refusals, without LLVM
# and without compiling anything: stub julia, cmake, lit and a stub compiler inside a throwaway HOME.
# usage: selftest.sh [path/to/build.sh] [path/to/relink.py] [path/to/lit.sh]
#        (default: the files beside this one)
# Prints one line per failed check and ends with SELFTEST_OK or SELFTEST_FAIL; exit status 0 or 1.
set -u
here=$(cd "$(dirname "$0")" && pwd)
script=${1:-$here/build.sh}
relink=${2:-$here/relink.py}
litsh=${3:-$here/lit.sh}
[ -f "$script" ] || { echo "no such script: $script"; exit 2; }
[ -f "$relink" ] || { echo "no such script: $relink"; exit 2; }
[ -f "$litsh" ] || { echo "no such script: $litsh"; exit 2; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/dogfood-build-selftest.XXXXXX")
trap 'chmod -R u+w "$tmp" 2> /dev/null; rm -rf "$tmp"' EXIT

home=$tmp/home
D=$home/.local/state/kb-agents/libenzyme-dogfood
mkdir -p "$D" "$tmp/bin"
git_() { GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -c user.name=selftest -c user.email=selftest@example.invalid "$@"; }

# A source checkout with two commits, so the second has a built ancestor to compare with. The second
# adds a gated test, a test only the broad run reaches, a file no run names and an Inputs helper,
# and modifies a test of the first.
git_ init -q "$D/src"
mkdir -p "$D/src/enzyme/test/Enzyme/ReverseMode" "$D/src/enzyme/test/BCLoader" "$D/src/enzyme/test/Integration/ReverseMode/Inputs"
echo "project(Enzyme)" > "$D/src/enzyme/CMakeLists.txt"
echo "; RUN: true" > "$D/src/enzyme/test/Enzyme/ReverseMode/old_rule.ll"
git_ -C "$D/src" add enzyme && git_ -C "$D/src" commit -q -m first
c1=$(git_ -C "$D/src" rev-parse HEAD)
echo "# second" >> "$D/src/enzyme/CMakeLists.txt"
echo "; CHECK: changed" >> "$D/src/enzyme/test/Enzyme/ReverseMode/old_rule.ll"
for f in Enzyme/ReverseMode/new_rule.ll BCLoader/new_bc.ll Integration/ReverseMode/not_run.c Integration/ReverseMode/Inputs/helper.h; do
  echo "// $f" > "$D/src/enzyme/test/$f"
done
git_ -C "$D/src" add enzyme && git_ -C "$D/src" commit -q -m second
c2=$(git_ -C "$D/src" rev-parse HEAD)

# The LLVM_full_jll artifact directories the script names, each with a stub lit.
cat > "$tmp/lit.py" <<'STUB_LIT'
import argparse, os, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("-s", action="store_true")
parser.add_argument("-j", type=int)
parser.add_argument("--no-progress-bar", action="store_true")
parser.add_argument("-o", dest="output", type=Path)
parser.add_argument("roots", nargs="+", type=Path)
args = parser.parse_args()
roots = [root.resolve() for root in args.roots]
broad = len(roots) == 1 and roots[0].name == "test"
test_dir = roots[0] if broad else roots[0].parent
suites = [root.name for root in roots]
suite_passes = {"Enzyme": 1195, "TypeAnalysis": 96, "ActivityAnalysis": 37}
passes = 1402 if broad else sum(suite_passes[suite] for suite in suites)
helpers_defined = os.environ.get("STUB_HELPERS", "1") == "1"
handler_built = any(f.startswith("EnzymeTestCallHandler-") for f in os.listdir(test_dir))
reeval_built = os.path.exists(os.path.join(test_dir, "ActivityAnalysis", "EnzymeActivityReEvaluationTest"))
tree_built = os.path.exists(os.path.join(test_dir, "TypeAnalysis", "EnzymeTypeTreeInsertionTest"))
if os.environ.get("STUB_LIT_NO_REPORT") == "1":
    print("stub lit: killed before its report")
    sys.exit(2)
regressions = []
if helpers_defined and not handler_built:
    regressions.append("Enzyme/ReverseMode/cache_for_reverse_arg.ll")
if helpers_defined and not reeval_built:
    regressions.append("ActivityAnalysis/reevaluation.cpp")
if helpers_defined and not tree_built:
    regressions.append("TypeAnalysis/tree_insertion.cpp")
if os.environ.get("STUB_REGRESSION"):
    regressions.append(os.environ["STUB_REGRESSION"])
if broad and os.environ.get("STUB_BROAD_REGRESSION"):  # a test that fails only in the broad run
    regressions.append(os.environ["STUB_BROAD_REGRESSION"])
failed = ["Enzyme :: " + test for test in regressions if broad or test.split("/")[0] in suites]
passes -= len(failed)
unresolved = []
if broad:
    failed += ["Enzyme :: MLIR/ReverseMode/square.mlir", "Enzyme :: Integration/ReverseMode/sum.c",
               "Enzyme :: Fortran/ForwardMode/square.f90"]
    unresolved = ["Enzyme :: test_find_package/main.c"]
# Per-test results (-o): the failures, and as passing the tests STUB_LIT_PASS names that this run reaches.
named = os.environ.get("STUB_LIT_PASS", "Enzyme/ReverseMode/new_rule.ll Enzyme/ReverseMode/old_rule.ll BCLoader/new_bc.ll").split()
results = [("PASS", "Enzyme :: " + t) for t in named if (broad or t.split("/")[0] in suites) and t not in regressions]
results += [("FAIL", t) for t in failed] + [("UNRESOLVED", t) for t in unresolved]
if args.output:
    import json
    args.output.write_text(json.dumps({"__version__": [16, 0, 6], "elapsed": 0.01, "tests": [
        {"name": name, "code": code, "elapsed": 0.01, "output": ""} for code, name in reversed(results)]}))
for t in failed:
    print("FAIL: %s (1 of 1)" % t)
for name, tests in (("Unresolved", unresolved), ("Failed", sorted(failed))):
    if tests:
        print("********************\n%s Tests (%d):" % (name, len(tests)))
        print("".join("  %s\n" % t for t in tests))
print("\nTesting Time: 0.01s")
if broad:
    print("  Unsupported      :   23")
print("  Passed           : %4d" % passes)
print("  Expectedly Failed: %4d" % (17 if broad else 10))
if unresolved:
    print("  Unresolved       : %4d" % len(unresolved))
if failed:
    print("  Failed           : %4d" % len(failed))
sys.exit(1 if failed or unresolved else 0)
STUB_LIT
for a in $(grep -oE '\$A/[0-9a-f]{40}' "$script" | sed 's/^\$A\///'); do
  mkdir -p "$home/.julia/artifacts/$a/lib/cmake/llvm" "$home/.julia/artifacts/$a/tools/lit"
  cp "$tmp/lit.py" "$home/.julia/artifacts/$a/tools/lit/lit.py"
done

# Skip Julia's -e program and record the artifact file, needed names and bindings.
cat > "$tmp/bin/julia" <<'STUB_JULIA'
#!/bin/bash
[ "$1" = --startup-file=no ] && [ "$2" = -e ] || exit 1
shift 3
printf '%s\n' "$@" >> "$STUB_ARTIFACTS"
exit "${STUB_ARTIFACT_RC:-0}"
STUB_JULIA
chmod +x "$tmp/bin/julia"
export STUB_ARTIFACTS=$tmp/artifact-args

# The stub cmake: logs its arguments, lists targets, and "builds" by creating the files a real
# build leaves where the script looks for them.
cat > "$tmp/bin/cmake" <<'STUB_CMAKE'
#!/bin/bash
echo "cmake $*" >> "$STUB_LOG"
if [ "$1" != --build ]; then
  for a in "$@"; do case $a in -B*) mkdir -p "${a#-B}";; esac; done
  exit 0
fi
B=$2; name=${B##*-}; V=${name#???}
case " $* " in
  *" --target help "*)
    echo "The following are some of the valid targets for this Makefile:"
    echo "... all (the default if no target is provided)"
    [ "${STUB_HELPERS:-1}" = 1 ] && echo "... EnzymeActivityReEvaluationTest" && echo "... EnzymeTestCallHandler-$V" && echo "... EnzymeTypeTreeInsertionTest"
    echo "... LLVMEnzyme-$V"
    exit 0;;
esac
[ "$name" = "${STUB_FAIL_BUILD:-}" ] && { echo "stub.cpp:1:1: error: stub compile failure"; exit 1; }
# A write the tree refuses fails the build, as a real compile into a read-only tree does.
case $name in
  lib*) { mkdir -p $B/Enzyme $B/BCLoad && echo "enzyme $V" > $B/Enzyme/libEnzyme-$V.so &&
          echo "bcload $V" > $B/BCLoad/libEnzymeBCLoad-$V.so; } || exit 1;;
  lit*) mkdir -p $B/test/{Enzyme,TypeAnalysis,ActivityAnalysis} && : > $B/test/plugin-$V.so || exit 1
        case " $* " in *" EnzymeTestCallHandler-$V "*) : > $B/test/EnzymeTestCallHandler-$V.so;; esac
        case " $* " in *" EnzymeActivityReEvaluationTest "*) : > $B/test/ActivityAnalysis/EnzymeActivityReEvaluationTest;; esac
        case " $* " in *" EnzymeTypeTreeInsertionTest "*) : > $B/test/TypeAnalysis/EnzymeTypeTreeInsertionTest;; esac;;
esac
exit 0
STUB_CMAKE
chmod +x "$tmp/bin/cmake"
export STUB_LOG=$tmp/cmake.log

# run <stub settings...> -- <build.sh arguments...>: sets $rc and $out, starts a fresh cmake log.
run() {
  local settings=()
  while [ "$1" != -- ]; do settings+=("$1"); shift; done
  shift
  : > "$STUB_LOG"
  : > "$STUB_ARTIFACTS"
  out=$(env -u BASH_ENV -u KB_DOGFOOD_ROOT -u KB_DOGFOOD_SRC -u KB_DOGFOOD_OUT -u KB_DOGFOOD_DEBUG -u CXXFLAGS -u STUB_HELPERS \
        -u STUB_REGRESSION -u STUB_BROAD_REGRESSION -u STUB_FAIL_BUILD -u STUB_LIT_NO_REPORT -u STUB_LIT_PASS -u STUB_ARTIFACT_RC \
        HOME="$home" PATH="$tmp/bin:$PATH" \
        KB_DOGFOOD_JOBS=2 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 "${settings[@]}" bash "$D/build.sh" "$@" 2>&1)
  rc=$?
}
checks=0; bad=0
ok() {  # ok <description> <command...>
  local what=$1; shift
  checks=$((checks + 1))
  "$@" > /dev/null 2>&1 || { bad=$((bad + 1)); echo "FAILED: $what"; }
}
# The counts a reader of a summary takes: the first "Passed" line, and "Failed" or 0 without one.
passed() { grep -m1 -E '^\s*Passed\s*:\s*[0-9]+' "$1" 2> /dev/null | grep -oE '[0-9]+$'; }
failed() { local f; f=$(grep -m1 -E '^\s*Failed\s*:\s*[0-9]+' "$1" 2> /dev/null | grep -oE '[0-9]+$'); echo "${f:-0}"; }
built_with() { grep -qE -- "--build $D/build/$1-$2 .* -t $3\$" "$STUB_LOG"; }
last_line_is() { [ "$(printf '%s\n' "$out" | tail -1)" = "$1" ]; }
# sealed: no entry has a write bit. writable: every entry has the owner's.
sealed() { [ -d "$1" ] && [ -z "$(find "$1" -perm /222 -print -quit)" ]; }
writable() { [ -d "$1" ] && [ -z "$(find "$1" ! -perm -u+w -print -quit)" ]; }
refuses_write() { ! (: > "$1/stray.o") 2> /dev/null && [ ! -e "$1/stray.o" ]; }

# Publish into a private mirror just as the build host receives the line.
# Run the rest of the checks against the resulting installed copies.
mirror=$home/.local/state/kb-agents/git-mirrors/Enzyme.jl.git
line=$tmp/line
tools=$line/deps/dogfood-libenzyme
ref=refs/kb-fetched/local/dogfood
mkdir -p "${mirror%/*}"
git_ init -q --separate-git-dir="$mirror" "$line"
mkdir -p "$tools"
install -m 700 "$script" "$tools/build.sh"
install -m 700 "$litsh" "$tools/lit.sh"
install -m 700 "$relink" "$tools/relink.py"
git_ -C "$line" add deps && git_ -C "$line" commit -qm tools
git_ -C "$line" update-ref "$ref" HEAD
sync_tools() { HOME="$home" bash "$here/sync-build-tools.sh"; }
echo old > "$D/build.sh"
exec 8<"$D/build.sh"
ok "install from the published ref" sync_tools
ok "a running builder still sees the previous file" grep -qx old <&8
exec 8<&-
ok "a new builder sees the published script" cmp "$script" "$D/build.sh"
ok "install lit.sh" cmp "$litsh" "$D/lit.sh"
ok "install relink.py" cmp "$relink" "$D/relink.py"
for name in build.sh lit.sh relink.py; do
  ok "$name is executable" test -x "$D/$name"
done
ln "$D/lit.sh" "$tmp/unchanged"
echo changed > "$tools/build.sh"
git_ -C "$line" commit -qam unpublished
ok "unpublished changes do not affect the install" sync_tools
ok "use the published commit even when HEAD differs" cmp "$script" "$D/build.sh"
ok "leave unchanged scripts in place" test "$tmp/unchanged" -ef "$D/lit.sh"
git_ -C "$line" update-ref "$ref" HEAD
ok "refresh on the next publication" sync_tools
ok "the new builder is installed" cmp "$tools/build.sh" "$D/build.sh"
ok "a builder change leaves the test runner in place" test "$tmp/unchanged" -ef "$D/lit.sh"
install -m 700 "$script" "$tools/build.sh"
git_ -C "$line" add deps
git_ -C "$line" rm -q deps/dogfood-libenzyme/relink.py && git_ -C "$line" commit -qm incomplete
git_ -C "$line" update-ref "$ref" HEAD
sync_tools > "$tmp/sync.log" 2>&1
ok "a missing tool fails the refresh" test "$?" -ne 0
ok "name the missing tool" grep -q relink.py "$tmp/sync.log"
ok "a missing tool leaves the previous builder intact" grep -qx changed "$D/build.sh"
git_ -C "$line" update-ref "$ref" HEAD~2
ok "restore the complete release" sync_tools

# 1. Every default target on the first commit.
git_ -C "$D/src" checkout -q --detach "$c1"
run --
O=$D/$c1
ok "default targets: exit status 0" [ $rc -eq 0 ]
ok "default targets: ends with BUILD_OK" last_line_is BUILD_OK
ok "all four default targets use line tables" [ "$(grep -c -- '-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-g1 ' "$STUB_LOG")" -eq 4 ]
for t in lib15 lib18 lib20 lit16; do
  toolchain=$(sed -En "s|^LLVM${t#???}=.*/([0-9a-f]{40}).*|\\1|p" "$script")
  ok "$t names no folder of the build host" grep -Eq -- "-g1 -ffile-prefix-map=$D/build/$c1-$t=build -ffile-prefix-map=$D/src/enzyme=enzyme -ffile-prefix-map=[^ ]*/$toolchain=llvm " "$STUB_LOG"
done
ok "only the three Julia libraries leave out RUNPATH" [ "$(grep -c -- '-DCMAKE_SKIP_RPATH=ON' "$STUB_LOG")" -eq 3 ]
ok "the lit16 plugin keeps its RUNPATH" bash -c "! grep -- '-B$D/build/$c1-lit16 ' '$STUB_LOG' | grep -q SKIP_RPATH"
ok "artifact root in the build directory" grep -Fxq "$D/Artifacts.toml" "$STUB_ARTIFACTS"
ok "default targets need all four trees" grep -Fxq "llvm15 llvm18 llvm20 llvm16" "$STUB_ARTIFACTS"
for v in 15 16 18 20; do
  hash=$(sed -En "s|^LLVM$v=.*/([0-9a-f]{40}).*|\\1|p" "$script")
  ok "rooted llvm$v matches its toolchain" grep -Fxq "llvm$v=$hash" "$STUB_ARTIFACTS"
done
ok "lit16 builds the three test helpers beside the plugin" built_with $c1 lit16 "LLVMEnzyme-16 EnzymeTestCallHandler-16 EnzymeActivityReEvaluationTest EnzymeTypeTreeInsertionTest"
ok "lit16-summary.txt opens by naming all gated directories" grep -Fxq "lit16 gate: test/Enzyme test/TypeAnalysis test/ActivityAnalysis on the LLVM 16 plugin, commit $c1, lit exit 0" <(head -1 $O/lit16-summary.txt)
ok "lit16-summary.txt reports the gate's combined passes" [ "$(passed $O/lit16-summary.txt)" = 1328 ]
ok "lit16-summary.txt reports no failure" [ "$(failed $O/lit16-summary.txt)" = 0 ]
ok "lit16-broad-summary.txt reports the broad passes" [ "$(passed $O/lit16-broad-summary.txt)" = 1402 ]
ok "lit16-broad-summary.txt reports the broad failures" [ "$(failed $O/lit16-broad-summary.txt)" = 3 ]
ok "lit16-broad-failed.txt lists the failed and unresolved tests" [ "$(cat $O/lit16-broad-failed.txt 2> /dev/null | wc -l)" -eq 4 ]
ok "lit16-broad-failed.txt is sorted" env LC_ALL=C sort -c $O/lit16-broad-failed.txt
ok "no helper-dependent test is among the broad failures" bash -c "[ -f $O/lit16-broad-failed.txt ] && ! grep -q -e cache_for_reverse_arg -e reevaluation -e tree_insertion $O/lit16-broad-failed.txt"
ok "no comparison without a built ancestor" [ ! -e $O/lit16-broad-new-failures.txt ]
ok "lit16-results.txt has every gate result lit's JSON lists, sorted by name" [ "$(cat $O/lit16-results.txt 2> /dev/null)" = "$(printf 'PASS Enzyme :: Enzyme/ReverseMode/%s\n' new_rule.ll old_rule.ll)" ]
ok "lit16-broad-results.txt has the broad run's results, failures included" bash -c "grep -Fxq 'FAIL Enzyme :: MLIR/ReverseMode/square.mlir' $O/lit16-broad-results.txt && grep -Fxq 'UNRESOLVED Enzyme :: test_find_package/main.c' $O/lit16-broad-results.txt"
ok "lit16-broad-results.txt is sorted by name" bash -c "[ -s $O/lit16-broad-results.txt ] && cut -d' ' -f2- $O/lit16-broad-results.txt | LC_ALL=C sort -c"
ok "lit's JSON stays beside the logs" bash -c "[ -f $D/build/$c1-lit16.lit.json ] && [ -f $D/build/$c1-lit16.lit-broad.json ] && ! ls $O | grep -q json"
ok "the gate summary names no passing test" bash -c "[ -s $O/lit16-summary.txt ] && ! grep -q old_rule $O/lit16-summary.txt"
ok "a root commit has no changed-tests list" [ ! -e $O/lit16-changed-tests.txt ]
for v in 15 18 20; do
  ok "llvm$v libraries installed with matching SHA256SUMS" bash -c "cd $O/llvm$v && sha256sum -c SHA256SUMS"
done
ok "BUILD_INFO records the commit" grep -q "sha=$c1" $O/BUILD_INFO
ok "BUILD_INFO records line tables" grep -q ' debug=lines ' $O/BUILD_INFO
for t in lib15 lib18 lib20 lit16; do
  ok "the finished $t tree in the shared root is read-only" sealed "$D/build/$c1-$t"
done
ok "a stray write into a finished tree is refused" refuses_write "$D/build/$c1-lib20/Enzyme"

run KB_DOGFOOD_DEBUG=full -- lib15
ok "full debug: exit status 0" [ $rc -eq 0 ]
ok "the full-debug tree is read-only too" sealed "$D/full-debug/build/$c1-lib15"
ok "full debug uses the native RelWithDebInfo flags" grep -q -- '-DCMAKE_BUILD_TYPE=RelWithDebInfo -DENZYME_ENABLE_BENCHMARKS=' "$STUB_LOG"
ok "full debug keeps the real source paths" bash -c "! grep -q -- -ffile-prefix-map '$STUB_LOG'"
ok "full debug uses its own build tree" grep -Fq -- "--build $D/full-debug/build/$c1-lib15 " "$STUB_LOG"
ok "full debug has a separate install with matching checksums" bash -c "cd $D/full-debug/$c1/llvm15 && sha256sum -c SHA256SUMS"
ok "full-debug BUILD_INFO records the mode" grep -q ' debug=full ' "$D/full-debug/$c1/BUILD_INFO"
ok "default install still has only its original build record" [ "$(wc -l < "$O/BUILD_INFO")" -eq 1 ]

echo 'previously published with full debug info' > "$O/llvm15/libEnzyme-15.so"
(cd "$O/llvm15" && sha256sum *.so > SHA256SUMS)
cp "$O/llvm15/SHA256SUMS" "$tmp/published-sums"
run 'CXXFLAGS=-fPIC -pipe' -- lib15
ok "line tables preserve caller CXXFLAGS" grep -Fq -- '-DCMAKE_CXX_FLAGS=-fPIC -pipe -g1 ' "$STUB_LOG"
ok "rebuilding a published target succeeds" [ $rc -eq 0 ]
ok "the rebuild wrote into its read-only tree" grep -Fxq 'enzyme 15' "$D/build/$c1-lib15/Enzyme/libEnzyme-15.so"
ok "the rebuilt tree is read-only again" sealed "$D/build/$c1-lib15"
ok "published manifest is preserved" cmp "$O/llvm15/SHA256SUMS" "$tmp/published-sums"
ok "published libraries match their original checksums" bash -c "cd $O/llvm15 && sha256sum -c '$tmp/published-sums'"
run KB_DOGFOOD_OUT="$tmp/staging" -- lib15
ok "staging receives the newly built library" grep -Fxq 'enzyme 15' "$tmp/staging/$c1/llvm15/libEnzyme-15.so"
echo 'bad library' >> "$O/llvm15/libEnzyme-15.so"
run -- lib15
ok "a corrupt published library fails verification" [ $rc -eq 1 ]
mv "$O/llvm15" "$tmp/old-llvm15"
echo 'archived target' > "$O/llvm15.tar.zst"
run -- lib15
ok "an archived target stays archived" [ ! -e "$O/llvm15" ]
ok "the original archive is preserved" grep -Fxq 'archived target' "$O/llvm15.tar.zst"

# 2. The next commit adds a failure in a directory outside the gate.
git_ -C "$D/src" checkout -q --detach "$c2"
run STUB_REGRESSION=BCLoader/stub_new.ll -- lit16
O=$D/$c2
ok "lit16 needs only llvm16" grep -Fxq "llvm16" "$STUB_ARTIFACTS"
ok "new broad failure: exit status stays 0" [ $rc -eq 0 ]
ok "new broad failure: listed against the built ancestor" [ "$(cat $O/lit16-broad-new-failures.txt 2> /dev/null)" = "Enzyme :: BCLoader/stub_new.ll" ]
ok "new broad failure: the output names the ancestor" grep -q "failing here but not on ${c1:0:8}:" <<< "$out"
ok "new broad failure: the gate summary is unchanged" [ "$(passed $O/lit16-summary.txt)/$(failed $O/lit16-summary.txt)" = 1328/0 ]
changed_c2="A PASS Enzyme :: BCLoader/new_bc.ll
A PASS Enzyme :: Enzyme/ReverseMode/new_rule.ll
M PASS Enzyme :: Enzyme/ReverseMode/old_rule.ll
A NOT RUN Enzyme :: Integration/ReverseMode/not_run.c"
ok "changed tests: each added or modified test with its result, the broad run's for a test outside the gate" [ "$(cat $O/lit16-changed-tests.txt 2> /dev/null)" = "$changed_c2" ]
ok "changed tests: the output names the ancestor they are taken since" grep -q "^tests added (A) or modified (M) since ${c1:0:8}:" <<< "$out"

# 3. A single failure in any gated directory fails the build.
for test in Enzyme/ReverseMode/stub_regression.ll TypeAnalysis/stub_regression.ll ActivityAnalysis/reevaluation.cpp; do
  run STUB_REGRESSION="$test" -- lit16
  ok "$test: exit status 1" [ $rc -eq 1 ]
  ok "$test: ends with BUILD_FAIL" last_line_is BUILD_FAIL
  ok "$test: the summary counts the failure" [ "$(passed $O/lit16-summary.txt)/$(failed $O/lit16-summary.txt)" = 1327/1 ]
  ok "$test: the summary names the test" grep -Fxq "  Enzyme :: $test" $O/lit16-summary.txt
  ok "$test: the summary records lit's exit status" grep -q 'lit exit 1$' <(head -1 $O/lit16-summary.txt)
  ok "$test: lit16-results.txt has the failure" grep -Fxq "FAIL Enzyme :: $test" $O/lit16-results.txt
done
run STUB_REGRESSION=Enzyme/ReverseMode/new_rule.ll -- lit16
ok "a changed test that fails: listed with its failure" grep -Fxq "A FAIL Enzyme :: Enzyme/ReverseMode/new_rule.ll" $O/lit16-changed-tests.txt
run STUB_BROAD_REGRESSION=Enzyme/ReverseMode/new_rule.ll -- lit16
ok "a changed gate test: the gate's result, not the broad run's" bash -c "grep -Fxq 'FAIL Enzyme :: Enzyme/ReverseMode/new_rule.ll' $O/lit16-broad-results.txt && grep -Fxq 'A PASS Enzyme :: Enzyme/ReverseMode/new_rule.ll' $O/lit16-changed-tests.txt"

# 4. lit dies before its report.
run STUB_LIT_NO_REPORT=1 -- lit16
ok "lit without a report: exit status 1" [ $rc -eq 1 ]
ok "lit without a report: the summary has no pass count" [ -z "$(passed $O/lit16-summary.txt)" ]
ok "lit without a report: the summary keeps the log's last lines" grep -q 'killed before its report' $O/lit16-summary.txt
ok "lit without a report: lit16-results.txt is empty" bash -c "[ -f $O/lit16-results.txt ] && [ ! -s $O/lit16-results.txt ]"
ok "lit without a report: the output says there are no per-test results" grep -q '^no per-test results' <<< "$out"
ok "lit without a report: the changed tests read NOT RUN" [ "$(grep -c ' NOT RUN ' $O/lit16-changed-tests.txt 2> /dev/null)" = 4 ]
ok "lit without a report: no stale JSON is left from the run before" [ ! -e $D/build/$c2-lit16.lit.json ]

# 5. A source that defines no test helper (older than the tests that use them).
run STUB_HELPERS=0 -- lit16
ok "no helper targets: only the plugin is built" built_with $c2 lit16 "LLVMEnzyme-16"
ok "no helper targets: exit status 0" [ $rc -eq 0 ]

# 6. A compile failure in one target: the others still build, the status says so.
run STUB_FAIL_BUILD=lib18 -- lib15 lib18 lit16
ok "compile failure: exit status 1" [ $rc -eq 1 ]
ok "compile failure: ends with BUILD_FAIL" last_line_is BUILD_FAIL
ok "compile failure: the failed target installs nothing" [ ! -e $O/llvm18 ]
ok "compile failure: the other library is installed" [ -f $O/llvm15/SHA256SUMS ]
ok "compile failure: the gate still ran" [ "$(passed $O/lit16-summary.txt)" = 1328 ]
ok "compile failure: the failed target's tree is read-only too" sealed "$D/build/$c2-lib18"
ok "compile failure: a later target's tree is read-only" sealed "$D/build/$c2-lit16"

# 6b. A lane-private build root keeps writable trees (the sweep compresses lane scratch in place).
run KB_DOGFOOD_ROOT="$tmp/lane" KB_DOGFOOD_SRC="$D/src" -- lib15
ok "lane root: exit status 0" [ $rc -eq 0 ]
ok "lane root: its tree stays writable" writable "$tmp/lane/build/$c2-lib15"
ok "lane root: the shared tree of the same commit is untouched" sealed "$D/build/$c2-lib18"

# 7. lit20 builds the helper test/Enzyme needs, and stays informational.
run STUB_REGRESSION=Enzyme/ReverseMode/stub_regression.ll -- lit20
ok "lit20 needs only llvm20" grep -Fxq "llvm20" "$STUB_ARTIFACTS"
ok "lit20 builds the test call handler and no other helper" built_with $c2 lit20 "LLVMEnzyme-20 EnzymeTestCallHandler-20"
ok "lit20: a failing test does not change the exit status" [ $rc -eq 0 ]
ok "lit20-failed.txt lists the failing test" grep -q stub_regression $O/lit20-failed.txt
ok "lit20 still runs test/Enzyme alone" [ "$(passed $O/lit20-summary.txt)" = 1194 ]

# 7b. The changed tests reach back to the nearest built ancestor past an unbuilt parent, and to the
# parent when no ancestor is built.
echo "; RUN: true" > "$D/src/enzyme/test/Enzyme/ReverseMode/third.ll"
git_ -C "$D/src" add enzyme && git_ -C "$D/src" commit -q -m third
c3=$(git_ -C "$D/src" rev-parse HEAD)
git_ -C "$D/src" checkout -q --detach "$c1"
run KB_DOGFOOD_ROOT="$tmp/lane3" KB_DOGFOOD_SRC="$D/src" -- lit16
git_ -C "$D/src" checkout -q --detach "$c3"
run KB_DOGFOOD_ROOT="$tmp/lane3" KB_DOGFOOD_SRC="$D/src" STUB_LIT_PASS="Enzyme/ReverseMode/third.ll" -- lit16
ok "past an unbuilt parent: taken since the built ancestor" grep -q "^tests added (A) or modified (M) since ${c1:0:8}:" <<< "$out"
ok "past an unbuilt parent: the parent's and this commit's tests" [ "$(cut -d' ' -f1 "$tmp/lane3/$c3/lit16-changed-tests.txt" 2> /dev/null | tr -d '\n')" = AAMAA ]
ok "past an unbuilt parent: this commit's test has its result" grep -Fxq "A PASS Enzyme :: Enzyme/ReverseMode/third.ll" "$tmp/lane3/$c3/lit16-changed-tests.txt"
run KB_DOGFOOD_ROOT="$tmp/lane4" KB_DOGFOOD_SRC="$D/src" STUB_LIT_PASS="Enzyme/ReverseMode/third.ll" -- lit16
ok "no built ancestor: taken since the parent" grep -q "^tests added (A) or modified (M) since ${c2:0:8}:" <<< "$out"
ok "no built ancestor: only this commit's test" [ "$(cat "$tmp/lane4/$c3/lit16-changed-tests.txt" 2> /dev/null)" = "A PASS Enzyme :: Enzyme/ReverseMode/third.ll" ]
git_ -C "$D/src" checkout -q --detach "$c2"

# 8. Refusals.
run KB_DOGFOOD_DEBUG=typo -- lib15
ok "unknown debug mode: exit status 2" [ $rc -eq 2 ]
ok "unknown debug mode: nothing is configured" [ ! -s "$STUB_LOG" ]
run STUB_ARTIFACT_RC=1 -- lib15
ok "artifact failure: exit status 1" [ $rc -eq 1 ]
ok "artifact failure: ends with BUILD_FAIL" last_line_is BUILD_FAIL
ok "artifact failure: nothing is configured" [ ! -s "$STUB_LOG" ]
run -- nosuch
ok "unknown target: exit status 1" [ $rc -eq 1 ]
echo "// edited" >> "$D/src/enzyme/CMakeLists.txt"
run -- lit16
ok "dirty source: exit status 2" [ $rc -eq 2 ]
ok "dirty source: nothing is configured" [ ! -s "$STUB_LOG" ]

# 9. relink.py against a finished, read-only tree in the shared root, built with a stub compiler.
# The stub compiler writes its -D flags, the source and the headers beside it that the source
# names, the way a quoted #include resolves; as a linker it concatenates its objects.
cat > "$tmp/bin/stubcc" <<'STUB_CC'
#!/bin/bash
out= src= dep= defs= objs=()
while [ $# -gt 0 ]; do
  case $1 in
    -o) out=$2; shift;;
    -c) src=$2; shift;;
    -D*) defs="$defs $1";;
    -Wl,--dependency-file=*) dep=${1#-Wl,--dependency-file=};;
    *.o) objs+=("$1");;
  esac
  shift
done
if [ -n "$src" ]; then
  grep -q '#error' "$src" && { echo "$src:1:1: error: stub"; exit 1; }
  { echo "obj$defs"; cat "$src"
    for h in $(grep -o '#include "[^"]*"' "$src" | cut -d'"' -f2); do cat "$(dirname "$src")/$h"; done; } > "$out" || exit 1
else
  cat "${objs[@]}" > "$out" || exit 1
  [ -z "$dep" ] || : > "$dep" || exit 1
fi
STUB_CC
chmod +x "$tmp/bin/stubcc"
# The fake build: compile_commands.json with the plugin's entries for the same sources (other
# flags), the libEnzyme-20 objects with their dependency files, its link line and library.
cat > "$tmp/mktree.py" <<'MKTREE'
import json, os, re, subprocess, sys
tree, src, cc = sys.argv[1:4]
E = os.path.join(tree, 'Enzyme')
sources = ['A.cpp', 'B.cpp', 'TypeAnalysis/T.cpp']
entries = []
for target, define in (('LLVMEnzyme-20', '-DENZYME_RUNPASS'), ('Enzyme-20', '-DEnzyme_20_EXPORTS')):
    for s in sources:
        obj = f'CMakeFiles/{target}.dir/{s}.o'
        os.makedirs(os.path.join(E, os.path.dirname(obj)), exist_ok=True)
        f = os.path.join(src, 'Enzyme', s)
        entries.append(dict(directory=E, command=f'{cc} {define} -O2 -fPIC -o {obj} -c {f}', file=f, output=f'Enzyme/{obj}'))
f = os.path.join(src, 'BCLoad', 'L.cpp')
os.makedirs(os.path.join(tree, 'BCLoad'), exist_ok=True)
entries.append(dict(directory=os.path.join(tree, 'BCLoad'), command=f'{cc} -o CMakeFiles/EnzymeBCLoad-20.dir/L.cpp.o -c {f}',
                    file=f, output='BCLoad/CMakeFiles/EnzymeBCLoad-20.dir/L.cpp.o'))
with open(os.path.join(tree, 'compile_commands.json'), 'w') as fh:
    json.dump(entries, fh, indent=1)
with open(os.path.join(tree, 'CMakeCache.txt'), 'w') as fh:
    fh.write(f'CMAKE_HOME_DIRECTORY:INTERNAL={src}\nCMAKE_GENERATOR:INTERNAL=Unix Makefiles\n')
for e in entries:
    if '/Enzyme-20.dir/' not in e['output']:
        continue
    subprocess.run(e['command'].split(), cwd=E, check=True)
    with open(e['file']) as fh:
        heads = re.findall(r'#include "([^"]*)"', fh.read())
    deps = [e['file']] + [os.path.normpath(os.path.join(os.path.dirname(e['file']), h)) for h in heads] + ['/usr/include/stub.h']
    with open(os.path.join(tree, e['output']) + '.d', 'w') as fh:
        fh.write(e['output'] + ': \\\n ' + ' \\\n '.join(deps) + '\n')
link = (f'{cc} -shared -Wl,--dependency-file=CMakeFiles/Enzyme-20.dir/link.d -Wl,-soname,libEnzyme-20.so '
        f'-o libEnzyme-20.so ' + ' '.join(f'"CMakeFiles/Enzyme-20.dir/{s}.o"' for s in sources))
with open(os.path.join(E, 'CMakeFiles/Enzyme-20.dir/link.txt'), 'w') as fh:
    fh.write(link + '\n')
subprocess.run(['bash', '-c', link], cwd=E, check=True)
with open(os.path.join(tree, 'BCLoad', 'libEnzymeBCLoad-20.so'), 'w') as fh:
    fh.write('bcload 20\n')
MKTREE
nat=$tmp/native
mkdir -p "$nat/enzyme/Enzyme/TypeAnalysis" "$nat/enzyme/BCLoad" "$nat/enzyme/test"
echo 'project(Enzyme)' > "$nat/enzyme/CMakeLists.txt"
printf '#include "A.h"\nint a() { return A; }\n' > "$nat/enzyme/Enzyme/A.cpp"
printf '#define A 1\n' > "$nat/enzyme/Enzyme/A.h"
printf '#include "A.h"\nint b() { return A + 1; }\n' > "$nat/enzyme/Enzyme/B.cpp"
printf 'int t() { return 2; }\n' > "$nat/enzyme/Enzyme/TypeAnalysis/T.cpp"
printf 'def X;\n' > "$nat/enzyme/Enzyme/Defs.td"
printf 'int l() { return 3; }\n' > "$nat/enzyme/BCLoad/L.cpp"
printf '; RUN: true\n' > "$nat/enzyme/test/x.ll"
git_ init -q "$nat" && git_ -C "$nat" add enzyme && git_ -C "$nat" commit -q -m native
nc=$(git_ -C "$nat" rev-parse HEAD)
T=$D/build/$nc-lib20
mkdir -p "$T"
PATH="$tmp/bin:$PATH" python3 -I "$tmp/mktree.py" "$T" "$nat/enzyme" "$tmp/bin/stubcc"
mkdir -p "$D/$nc/llvm20"
cp "$T/Enzyme/libEnzyme-20.so" "$T/BCLoad/libEnzymeBCLoad-20.so" "$D/$nc/llvm20/"
(cd "$D/$nc/llvm20" && sha256sum *.so > SHA256SUMS)
chmod -R a-w "$T/"
fingerprint() { (cd "$1" && find . -printf '%p %m %s %T@\n' | LC_ALL=C sort && find . -type f -exec sha256sum {} + | LC_ALL=C sort) | sha256sum; }
tree_print=$(fingerprint "$T")
# lane <name>: a clone of the native source at its commit, for one change.
lane() { git_ clone -q "$nat" "$tmp/$1"; echo "$tmp/$1"; }
rl() { out=$(env -u BASH_ENV HOME="$home" PATH="$tmp/bin:$PATH" GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 python3 -I "$D/relink.py" "$@" 2>&1); rc=$?; }
objd=$T/Enzyme/CMakeFiles/Enzyme-20.dir
rc_is() { [ "$rc" -eq "$1" ]; }
says() { grep -q -- "$1" <<< "$out"; }

# A changed .cpp, the list taken from git.
src=$(lane a); echo '// lane change' >> "$src/enzyme/Enzyme/A.cpp"; echo '; new test' >> "$src/enzyme/test/x.ll"
rl "$T" "$src" "$tmp/out-a"
L=$tmp/out-a/$nc/llvm20
ok "relink: exit status 0" [ $rc -eq 0 ]
ok "relink: ends with RELINK_OK" last_line_is RELINK_OK
ok "relink: only the changed source's object is recompiled" says 'recompiling 1 of 3 objects with -j 1: A.cpp.o$'
ok "relink: a changed test file is ignored and named" says '^ignored, not part of libEnzyme-20: test/x.ll$'
ok "relink: the object has the change" grep -Fxq '// lane change' "$tmp/out-a/obj/llvm20/A.cpp.o"
ok "relink: libEnzyme-20's compile command, not the plugin's" grep -Fxq 'obj -DEnzyme_20_EXPORTS' <(head -1 "$tmp/out-a/obj/llvm20/A.cpp.o")
ok "relink: the library links the new object and the tree's others" bash -c "cat '$tmp/out-a/obj/llvm20/A.cpp.o' '$objd/B.cpp.o' '$objd/TypeAnalysis/T.cpp.o' | cmp -s - '$L/libEnzyme-20.so'"
ok "relink: libEnzymeBCLoad-20 is the tree's" cmp -s "$T/BCLoad/libEnzymeBCLoad-20.so" "$L/libEnzymeBCLoad-20.so"
ok "relink: SHA256SUMS verifies" bash -c "cd '$L' && sha256sum -c SHA256SUMS"
ok "relink: the tree check ran against the installed build" says "^tree check: the unchanged objects reproduce $D/$nc/llvm20/SHA256SUMS"
ok "relink: RELINK_INFO names the changed file" grep -q '  Enzyme/A.cpp$' "$L/RELINK_INFO"
ok "relink: the tree is unchanged and still read-only" bash -c "[ '$(fingerprint "$T")' = '$tree_print' ]"

# A header: every object whose dependency file names it.
src=$(lane h); echo '#define H 2' >> "$src/enzyme/Enzyme/A.h"
rl "$T" "$src" "$tmp/out-h"
ok "relink header: exit status 0" [ $rc -eq 0 ]
ok "relink header: recompiles both objects that include it, not the third" says 'recompiling 2 of 3 objects with -j 1: A.cpp.o, B.cpp.o$'
ok "relink header: the objects read the changed header" grep -Fxq '#define H 2' "$tmp/out-h/obj/llvm20/B.cpp.o"

# Named files, --as, -j.
src=$(lane n); echo '// n' >> "$src/enzyme/Enzyme/TypeAnalysis/T.cpp"
rl -j 2 --as "$c1" "$T" "$src" "$tmp/out-n" enzyme/Enzyme/TypeAnalysis/T.cpp
ok "relink --as: exit status 0" [ $rc -eq 0 ]
ok "relink --as: installed under the named commit" [ -f "$tmp/out-n/$c1/llvm20/SHA256SUMS" ]
ok "relink --as: nothing under the tree's commit" [ ! -e "$tmp/out-n/$nc" ]
ok "relink: a subdirectory's object" grep -Fxq '// n' "$tmp/out-n/obj/llvm20/TypeAnalysis/T.cpp.o"

# Refusals, each leaving no install behind.
refused() { rc_is 2 && says "^refusing: .*$1" && [ ! -e "$2/$nc" ]; }
src=$(lane two); echo '// 1' >> "$src/enzyme/Enzyme/A.cpp"; echo '// 2' >> "$src/enzyme/Enzyme/B.cpp"
rl "$T" "$src" "$tmp/out-r1" Enzyme/A.cpp
ok "refusal: a changed libEnzyme file left off the list" refused 'also differs .* in Enzyme/B.cpp' "$tmp/out-r1"
rl "$T" "$src" "$D/diag"
ok "refusal: an output inside the shared build root" refused 'inside the shared build root' "$D/diag"
ok "refusal: nothing is written there" [ ! -e "$D/diag" ]
rl "$T" "$src" "$src/out"
ok "refusal: an output inside the source checkout" refused 'inside the source checkout' "$src/out"
src=$(lane td); echo 'def Y;' >> "$src/enzyme/Enzyme/Defs.td"
rl "$T" "$src" "$tmp/out-r2"
ok "refusal: a TableGen change" refused 'Enzyme/Defs.td is a build input' "$tmp/out-r2"
src=$(lane cm); echo '// c' >> "$src/enzyme/Enzyme/A.cpp"; echo '# flags' >> "$src/enzyme/CMakeLists.txt"
rl "$T" "$src" "$tmp/out-r7" Enzyme/A.cpp
ok "refusal: a changed CMake file left off the list" refused 'also differs .* in CMakeLists.txt' "$tmp/out-r7"
src=$(lane bc); echo '// bc' >> "$src/enzyme/BCLoad/L.cpp"
rl "$T" "$src" "$tmp/out-r3"
ok "refusal: a libEnzymeBCLoad source" refused 'libEnzymeBCLoad-20' "$tmp/out-r3"
src=$(lane none)
rl "$T" "$src" "$tmp/out-r4" test/x.ll
ok "refusal: a named file nothing in libEnzyme depends on" refused 'no libEnzyme-20 object depends on test/x.ll' "$tmp/out-r4"
rl "$T" "$src" "$tmp/out-r5"
ok "refusal: a source with no change" refused 'does not differ' "$tmp/out-r5"
cp -r "$nat/enzyme" "$tmp/plain-enzyme"; echo '// p' >> "$tmp/plain-enzyme/Enzyme/A.cpp"
rl "$T" "$tmp/plain-enzyme" "$tmp/out-r6"
ok "refusal: a source outside git with no list" refused 'not a git checkout' "$tmp/out-r6"
rl "$T" "$tmp/plain-enzyme" "$tmp/out-p" Enzyme/A.cpp
ok "a source outside git with a list: relinked" rc_is 0
ok "a source outside git with a list: provenance flagged" says '^warning: unverified'
rl "$T" "$src"
ok "refusal: missing arguments" [ $rc -eq 2 ]

# A lane-private copy of the tree: a stray object fails the tree check; no manifest, no check.
P=$tmp/lroot/build/$nc-lib20
mkdir -p "$tmp/lroot/build" "$tmp/lroot/$nc"; cp -a "$T" "$P"; chmod -R u+w "$P"; cp -a "$D/$nc/llvm20" "$tmp/lroot/$nc/"
sed -i "s|$T|$P|g" "$P/compile_commands.json"
echo stray > "$P/Enzyme/CMakeFiles/Enzyme-20.dir/B.cpp.o"
src=$(lane drift); echo '// d' >> "$src/enzyme/Enzyme/A.cpp"
rl "$P" "$src" "$tmp/out-d"
ok "tree check: a stray object fails the relink" rc_is 1
ok "tree check: says the tree no longer reproduces the install" says 'no longer reproduces'
ok "tree check: ends with RELINK_FAIL" last_line_is RELINK_FAIL
ok "tree check: nothing is installed" [ ! -e "$tmp/out-d/$nc" ]
rm -r "$tmp/lroot/$nc/llvm20"
rl "$P" "$src" "$tmp/out-d2"
ok "tree check: without a manifest the relink goes ahead" rc_is 0
ok "tree check: reported as not run without a manifest" says '^tree check: not run'
python3 -I - "$P/compile_commands.json" <<'DUP'
import json, sys
p = sys.argv[1]; cc = json.load(open(p))
cc.append(next(e for e in cc if e['output'] == 'Enzyme/CMakeFiles/Enzyme-20.dir/A.cpp.o'))
json.dump(cc, open(p, 'w'))
DUP
rl "$P" "$src" "$tmp/out-d3"
ok "refusal: two compile commands for one object" refused 'more than one entry' "$tmp/out-d3"
src=$(lane err); echo '#error broken' >> "$src/enzyme/Enzyme/A.cpp"
rl "$T" "$src" "$tmp/out-e"
ok "relink compile failure: exit status 1" rc_is 1
ok "relink compile failure: ends with RELINK_FAIL" last_line_is RELINK_FAIL
ok "relink compile failure: nothing installed" [ ! -e "$tmp/out-e/$nc" ]
ok "relink compile failure: the compiler's message is shown" says 'error: stub'
ok "after every relink the shared tree is unchanged" bash -c "[ '$(fingerprint "$T")' = '$tree_print' ]"

# 10. lit.sh against a finished, read-only lit tree configured from a lane checkout that has since
# moved to a commit with another version of the test. The stub lit prints its directory, its
# arguments and the test file it would read, and writes -o.
mkdir -p "$tmp/litsh"
cat > "$tmp/litsh/lit.py" <<'STUB_LITSH'
import json, os, sys
args = sys.argv[1:]
print("cwd=" + os.getcwd())
print("args=" + " ".join(args))
out = args[args.index("-o") + 1]
inputs = [a for a in args if a.startswith("test")]
for t in inputs:
    src = os.path.join(os.getcwd(), "src/enzyme", t)
    print("reads %s: %s" % (t, open(src).read().strip() if os.path.isfile(src) else "-"))
json.dump({"tests": [{"name": "Enzyme :: " + t[5:], "code": "PASS"} for t in inputs]}, open(out, "w"))
sys.exit(int(os.environ.get("STUB_LITSH_RC", "0")))
STUB_LITSH
ls=$(lane litsrc)
TL=$D/build/$nc-lit16
mkdir -p "$TL/test" "$TL/Enzyme"
: > "$TL/Enzyme/LLVMEnzyme-16.so"
printf 'CMAKE_HOME_DIRECTORY:INTERNAL=%s\nLLVM_EXTERNAL_LIT:FILEPATH=%s\n' "$ls/enzyme" "$tmp/litsh" > "$TL/CMakeCache.txt"
cat > "$TL/test/lit.site.cfg.py" <<SITE
config.enzyme_obj_root = "$TL"
config.substitutions.append(('%BClibdir', '$ls/enzyme/bclib/'))
config.substitutions.append(('%sibling', '$ls/enzyme-build/x'))
cfgfile = "$ls/enzyme/test/lit.cfg.py"
if len("$ls/enzyme") == 0:
  cfgfile = "lit.cfg.py"
lit_config.load_config(config, cfgfile)
SITE
chmod -R a-w "$TL/"
echo '; moved' > "$ls/enzyme/test/x.ll"; git_ -C "$ls" commit -q -a -m moved
lit_print=$(fingerprint "$TL")
lt() {
  local settings=()
  while [ "$1" != -- ]; do settings+=("$1"); shift; done
  shift
  out=$(env -u BASH_ENV -u KB_DOGFOOD_JOBS -u STUB_LITSH_RC HOME="$home" PATH="$tmp/bin:$PATH" GIT_CONFIG_GLOBAL=/dev/null \
        GIT_CONFIG_NOSYSTEM=1 "${settings[@]}" bash "$D/lit.sh" "$@" 2>&1)
  rc=$?
}
lt -- "$TL" "$tmp/lit-a" x.ll enzyme/test/x.ll 'Enzyme :: x.ll'
LO=$(realpath "$tmp/lit-a")
ok "lit.sh: exit status 0" rc_is 0
ok "lit.sh: lit runs from OUT" says "^cwd=$LO\$"
ok "lit.sh: every spelling of a test name becomes the same suite path" says "^args=-v -j 1 -o $LO/results.json test/x.ll test/x.ll test/x.ll\$"
ok "lit.sh: the test is the tree commit's, not the moved checkout's" says '^reads test/x.ll: ; RUN: true$'
ok "lit.sh: results.json is written" [ -s "$LO/results.json" ]
ok "lit.sh: the console is kept in lit.log" grep -q '^cwd=' "$LO/lit.log"
site=$LO/test/lit.site.cfg.py
ok "lit.sh: the site config loads the extracted lit.cfg.py" grep -Fxq "cfgfile = \"$LO/src/enzyme/test/lit.cfg.py\"" "$site"
ok "lit.sh: every source path points into OUT" bash -c "! grep -Fq '$ls/enzyme/' '$site' && ! grep -Fq '\"$ls/enzyme\"' '$site'"
ok "lit.sh: a sibling path of the source keeps its name" grep -Fq "'$ls/enzyme-build/x'" "$site"
ok "lit.sh: the execution root moves to OUT/test" bash -c "[ \"\$(tail -1 '$site')\" = \"config.test_exec_root = '$LO/test'\" ]"
ok "lit.sh: LIT_INFO names the commit and where its tests came from" bash -c "grep -Fxq 'commit: $nc' '$LO/LIT_INFO' && grep -Fxq 'tests: enzyme/test at $nc from $ls' '$LO/LIT_INFO'"
lt -- "$TL" "$tmp/lit-all"
ok "lit.sh: no test name runs the whole suite" says "^args=-v -j 1 -o $(realpath "$tmp/lit-all")/results.json test\$"
lt STUB_LITSH_RC=1 KB_DOGFOOD_JOBS=3 -- "$TL" "$tmp/lit-f" x.ll
ok "lit.sh: lit's failure is the exit status" rc_is 1
ok "lit.sh: KB_DOGFOOD_JOBS sets lit's jobs" says '^args=-v -j 3 '
ok "lit.sh: the tree is unchanged and still read-only" bash -c "[ '$(fingerprint "$TL")' = '$lit_print' ]"

# lit.sh refusals, each writing nothing to OUT.
lrefused() { rc_is 2 && says "^refusing: .*$1" && { [ ! -e "$2" ] || [ -z "$(ls -A "$2")" ]; }; }
lt -- "$TL" "$D/lit-out" x.ll
ok "lit.sh refusal: an output inside the shared build root" lrefused 'inside the shared build root' "$D/lit-out"
lt -- "$TL" "$ls/out" x.ll
ok "lit.sh refusal: an output inside the source checkout" lrefused 'inside the source checkout' "$ls/out"
mkdir -p "$tmp/lit-full"; : > "$tmp/lit-full/keep"
lt -- "$TL" "$tmp/lit-full" x.ll
ok "lit.sh refusal: an output that is not empty" bash -c "[ $rc -eq 2 ] && [ \"\$(ls -A '$tmp/lit-full')\" = keep ]"
lt -- "$TL" "$tmp/lit-r1" Enzyme/nosuch.ll
ok "lit.sh refusal: a test the commit does not have" lrefused "$nc has no test or directory enzyme/test/Enzyme/nosuch.ll" "$tmp/lit-r1"
lt -- "$TL" "$tmp/lit-r2" ../CMakeLists.txt
ok "lit.sh refusal: a path out of the suite" lrefused 'not a path inside the test suite' "$tmp/lit-r2"
lt -- "$T" "$tmp/lit-r3"
ok "lit.sh refusal: a library tree" lrefused 'not a lit compile tree' "$tmp/lit-r3"
lt -- "$TL"
ok "lit.sh refusal: missing arguments" rc_is 2
PL=$tmp/litroot/build/$nc-lit16
mkdir -p "$tmp/litroot/build"; cp -a "$TL" "$PL"
lt -- "$PL" "$tmp/litroot/out" x.ll
ok "lit.sh refusal: an output inside a lane tree's build root" lrefused 'inside the tree.s build root' "$tmp/litroot/out"
chmod -R u+w "$ls"; rm -rf "$ls"
lt -- "$TL" "$tmp/lit-r4" x.ll
ok "lit.sh refusal: no repository has the commit" lrefused "no repository has $nc" "$tmp/lit-r4"
git_ clone -q --bare "$nat" "$D/Enzyme.git"
lt -- "$TL" "$tmp/lit-b" x.ll
ok "lit.sh: the line's serving repository supplies a vanished checkout's tests" bash -c "[ $rc -eq 0 ] && grep -Fxq 'tests: enzyme/test at $nc from $D/Enzyme.git' '$tmp/lit-b/LIT_INFO'"

echo "$checks checks, $bad failed ($script, $relink, $litsh)"
[ $bad -eq 0 ] && echo SELFTEST_OK || echo SELFTEST_FAIL
[ $bad -eq 0 ]
