#!/usr/bin/env bash
# Baseline of the reconstruction study (benchmarks J.1-J.3) for the schemes
# the library has: writes results/*.txt. Usage: run_baseline.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
specs=upwind,centered,weno3,weno5,weno:3:jiang_shu,weno:5:jiang_shu,weno3@0.1,weno5@0.1
{
  # J.1: order on smooth data, 1D-3D, k = 0..n, both mappings, every grid kind.
  for grid in periodic primal dual shifted_dual shifted_both; do
    for m in straight twisted; do
      echo "$conv 123 $m 0 centered,weno3,weno5 1 $grid > $out/convergence-$grid-$m.txt 2>/dev/null"
    done
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral $specs 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
