#!/usr/bin/env bash
# Section 5 of the well-balanced study (mapped grids): uniform states and transport with and without the
# geometric carrier on a perturbed, a degree-1 ("jittered") and a terrain-following grid, and the atmosphere
# at rest over a mountain on the terrain-following grid (the uniform mode uses CFL 0.2, its default: MP5 and
# TENO6 amplify round-off on exactly uniform data at 0.4). Writes results/mapped/*.txt.
# Usage: run_mapped.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/mapped
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
uspecs=upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6,limited:mc,mp5,ppm
mspecs=centered,upwind,weno5,weno:5:z:eps=1e-40
{
  for N in 32 64; do echo "$study uniform 2 $N $uspecs > $out/uniform-$N.txt 2>/dev/null"; done
  for N in 16 32 64; do echo "$study mountain 2 $N $mspecs > $out/mountain-$N.txt 2>/dev/null"; done
} | xargs -P "$jobs" -I{} bash -c '{}'
