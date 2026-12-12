#!/usr/bin/env bash
# Section 6 of the well-balanced study (exact Jacobians and one kernel pass): implicit midpoint steps of the
# transport over a stored reference with Newton (exact Jacobian) and Picard iterations, without and with the
# reference, and the cost of an offset reference as two interior products and in one pass. Writes
# results/jacobians/*.txt.
# Usage: run_jacobians.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each. The cost runs go last, one at a
# time, so that they do not share the machine with other runs.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/jacobians
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
ispecs=weno:5:jiang_shu:eps=1e-6,weno:5:z:eps=1e-6,teno:6:smooth:eps=1e-6,weno5
cspecs=centered,upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6,limited:mc,mp5,ppm
{
  for shape in smooth hat; do
    for delta in 0.1 0.001; do
      for cfl in 1 4 16; do
        echo "$study implicit 1 200 $ispecs $delta $cfl 1 $shape > $out/implicit-$shape-delta$delta-cfl$cfl.txt 2>/dev/null"
      done
    done
  done
} | xargs -P "$jobs" -I{} bash -c '{}'
$study cost 1 400 $cspecs > "$out/cost-1d.txt" 2>/dev/null
$study cost 2 64 $cspecs > "$out/cost-2d.txt" 2>/dev/null
