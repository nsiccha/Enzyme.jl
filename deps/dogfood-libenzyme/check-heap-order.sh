#!/usr/bin/env bash
# Checks that the Enzyme pass writes the same module whatever the heap layout:
# runs each input under four layouts (heap_order.c: two scrambled, two without
# address reuse) and reports the inputs whose outputs differ.
#
# usage: check-heap-order.sh <opt> <LLVMEnzyme plugin> <input.ll | dir>... [-- <opt args>]
#   <opt args> default to: -passes=enzyme -enzyme-preopt=false
# Prints one line per input that differs ("DIFF <layouts> <file>") or fails
# ("FAIL <file>"), then a summary. Exit status: 0 when no input differs.
# A difference only in "enzyme_sret" attribute values is counted separately
# (SRET): those attributes hold an in-process type address.
set -uo pipefail
opt=$1; plugin=$2; shift 2
inputs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do inputs+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
args=("$@"); [ ${#args[@]} -eq 0 ] && args=(-passes=enzyme -enzyme-preopt=false)
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
cc -shared -fPIC -O2 "$here/heap_order.c" -o "$t/heap_order.so" -ldl || exit 2
same=0 differ=0 sret=0 fail=0
while read -r f; do
  ok=1; k=0
  for layout in "SCRAMBLE_SEED=1" "SCRAMBLE_SEED=2" "SCRAMBLE_SEED=3 NOREUSE=1" "SCRAMBLE_SEED=4 NOREUSE=1"; do
    k=$((k + 1))
    env $layout LD_PRELOAD="$t/heap_order.so" timeout 120 "$opt" -load-pass-plugin="$plugin" "${args[@]}" -S "$f" -o "$t/o$k.ll" 2>/dev/null || { ok=0; break; }
  done
  if [ $ok = 0 ]; then echo "FAIL $f"; fail=$((fail + 1)); continue; fi
  raw=$(sha256sum "$t"/o*.ll | cut -d' ' -f1 | sort -u | wc -l)
  masked=$(for i in 1 2 3 4; do sed -E 's/"enzyme_sret(_v)?"="[0-9]+"/S/g' "$t/o$i.ll" | sha256sum; done | sort -u | wc -l)
  if [ "$raw" = 1 ]; then same=$((same + 1))
  elif [ "$masked" = 1 ]; then echo "SRET $raw $f"; sret=$((sret + 1))
  else echo "DIFF $raw $f"; differ=$((differ + 1)); fi
done < <(for i in "${inputs[@]}"; do if [ -d "$i" ]; then find "$i" -name '*.ll' | sort; else echo "$i"; fi; done)
echo "same $same, differ $differ, differ only in enzyme_sret $sret, fail $fail"
[ $differ = 0 ] && [ $sret = 0 ]
