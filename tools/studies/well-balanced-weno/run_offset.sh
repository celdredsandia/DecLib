#!/usr/bin/env bash
# Section 1 of the well-balanced study (offset references on shallow water):
# writes results/offset/*.txt. Usage: run_offset.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/offset
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
specs=centered,upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6
pulse=upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6
{
  # Lakes at rest: centre values (a discrete equilibrium) against the de Rham map.
  for b in bump step rough; do
    for N in 50 100 200; do echo "$study lake 1 $N $specs $b 0.5 > $out/lake-1d-$b-$N.txt 2>/dev/null"; done
    echo "$study lake 2 25 $specs $b 0.25 > $out/lake-2d-$b-25.txt 2>/dev/null"
  done
  # Perturbed lakes: smooth pulse (convergence) and LeVeque's top hat, small and large.
  for b in bump step rough; do
    for N in 50 100 200; do echo "$study pulse 1 $N $pulse $b 1e-3 smooth 8 > $out/pulse-1d-$b-smooth-$N.txt 2>/dev/null"; done
    echo "$study pulse 1 100 $pulse $b 1e-3 hat 8 > $out/pulse-1d-$b-hat-small.txt 2>/dev/null"
    echo "$study pulse 1 100 $pulse $b 0.2 hat 8 > $out/pulse-1d-$b-hat-large.txt 2>/dev/null"
  done
  echo "$study pulse 2 25 upwind,weno5,teno:6 bump 1e-3 smooth 4 > $out/pulse-2d-bump-smooth-25.txt 2>/dev/null"
  echo "$study pulse 2 25 upwind,weno5,teno:6 step 1e-3 smooth 4 > $out/pulse-2d-step-smooth-25.txt 2>/dev/null"
  echo "$study cost 1 400 $specs > $out/cost-1d.txt 2>/dev/null"
  echo "$study cost 2 64 $specs > $out/cost-2d.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
