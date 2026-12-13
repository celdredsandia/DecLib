#!/usr/bin/env bash
# Section 2 of the well-balanced study (ratio references and supplied faces on
# thermal shallow water and hydrostatic columns): writes results/ratio/*.txt.
# Usage: run_ratio.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/ratio
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
specs=centered,upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6
{
  # Rest residuals in GEMINA-DEC's collocated Lie-Poisson form (2D lakes) and of hydrostatic columns.
  for N in 16 32 64; do echo "$study thermal-lp 2 $N $specs > $out/thermal-lp-$N.txt 2>/dev/null"; done
  for N in 50 100 200; do echo "$study column 1 $N $specs > $out/column-$N.txt 2>/dev/null"; done
  # Thermal lakes at rest in the 1D velocity form, and a smooth surface pulse.
  for lake in a b c; do
    for N in 50 100 200; do echo "$study thermal 1 $N $specs $lake 0.5 > $out/thermal-$lake-$N.txt 2>/dev/null"; done
  done
  for lake in a c; do
    for N in 100 200 400; do
      echo "$study thermal-pulse 1 $N upwind,weno3,weno5,teno:6 $lake 1e-3 4 > $out/thermal-pulse-$lake-$N.txt 2>/dev/null"
    done
  done
  echo "$study ratio-cost 2 64 $specs > $out/ratio-cost-2d.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
