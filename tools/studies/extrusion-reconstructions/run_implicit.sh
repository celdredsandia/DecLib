#!/usr/bin/env bash
# Section 8 of the reconstruction study (step 8, exact Jacobians): implicit
# midpoint transport of the Jiang-Shu combination and of a sine with Picard
# and Newton iterations (benchmark J.6); writes results/implicit/*.txt.
# Usage: run_implicit.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
# Step 9 removed the mapped weights (FINDINGS.md section 9.2); their rows in the
# recorded results came from earlier runs of this script.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/implicit
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
# Differentiable rules (fixed epsilon), and references without an exact Jacobian.
smooth=weno:5:jiang_shu:eps=1e-6,weno:5:z:eps=1e-6,weno:5:z:eps=1e-40,teno:6:smooth:eps=1e-6,ao:weno_ao:eps=1e-6,weno:7:z:eps=1e-40
specs=upwind,weno5,mp5,$smooth
{
  for cfl in 0.5 1 2 4 8 16; do
    echo "$study implicit $specs 200 $cfl 1 jiangshu > $out/jiangshu-cfl$cfl.txt 2>/dev/null"
  done
  for cfl in 1 4 16; do
    echo "$study implicit $specs 200 $cfl 1 sine > $out/sine-cfl$cfl.txt 2>/dev/null"
  done
} | xargs -P "$jobs" -I{} bash -c '{}'
