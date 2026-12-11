#!/usr/bin/env bash
# Section 4 of the well-balanced study (limiters with a reference): the near-dry shore (shallow water around a
# dry island, FaceBound::Positive with the reference -b) and the bounded ratio (a ratio reference with bounds of
# the ratio on a near-vacuum carrier). Writes results/limiters/*.txt.
# Usage: run_limiters.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/limiters
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
specs=upwind,weno3,weno5,weno:5:z:eps=1e-40
{
  for N in 50 100; do echo "$study shore 1 $N $specs 0.4 > $out/shore-$N.txt 2>/dev/null"; done
  for N in 100 200 400; do echo "$study bounded-ratio 1 $N $specs > $out/bounded-ratio-$N.txt 2>/dev/null"; done
} | xargs -P "$jobs" -I{} bash -c '{}'
