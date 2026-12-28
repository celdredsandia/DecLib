#!/usr/bin/env bash
# Section 5 of the local bounds study (FINDINGS.md): the bounds of the TRiSK edge
# values and the cost of every limiter side by side. Writes results/trisk-*.txt and
# results/all-cost-*.txt. Usage: run_conclusions.sh <build dir>
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release) with the Python module, on one rank;
# the costs need a machine that runs nothing else.
set -euo pipefail
build=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
python "$here/trisk_bounds.py" shapes 100 > "$out/trisk-rotation.txt" 2>/dev/null
# Each cost four times, every second round in the opposite order: the tables take the smallest, because the place
# of the vectors in memory changes a time by up to a half.
rm -f "$out"/trisk-cost.txt "$out"/all-cost-*.txt
# A fixed epsilon: the exact Jacobian of a domain-mean one is dense.
z=weno:5:z:eps=1e-40
v=$z/vol
f=$z/fct
all=$z,$z/pos,$v/global/01,$v/axis,$v/star,$v/cube,$v/star/smooth,$v/cube/smooth,$f,$f/smooth,$f/classic,$f/pass2
zero=$z/zero,$z/zero/mono,$z/zero/peaks
reversed() { tr , '\n' <<< "$1" | tac | paste -sd ,; }
for _ in 1 2 3 4; do
  python "$here/trisk_bounds.py" cost 256 >> "$out/trisk-cost.txt" 2>/dev/null
  "$study" cost $all 256 2 >> "$out/all-cost-2d.txt" 2>/dev/null
  "$study" cost $all 48 3 >> "$out/all-cost-3d.txt" 2>/dev/null
  "$study" cost $zero 256 2 >> "$out/all-cost-zero-2d.txt" 2>/dev/null
  "$study" cost $zero 48 3 >> "$out/all-cost-zero-3d.txt" 2>/dev/null
  all=$(reversed "$all") zero=$(reversed "$zero")
done
