#!/usr/bin/env bash
# Baseline of the stencil DSL plan: a ComposedOperator against the single
# fused kernel of the same expression, and the same graph with generated
# kernels. Writes results-<name>.txt (name: $RESULTS, default baseline).
# Usage: [RESULTS=name] run_baseline.sh <DecLib++ build dir> [N3d] [N2d]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release).
set -euo pipefail
build=$(cd "$1" && pwd)
n3=${2:-128}
n2=${3:-1024}
here=$(cd "$(dirname "$0")" && pwd)
work=${TMPDIR:-/tmp}/declib-stencil-dsl-study
cmake -S "$here" -B "$work" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx "-DDecLib_DIR=$build" >/dev/null
cmake --build "$work" >/dev/null
export OMP_PROC_BIND=false
{
  for threads in 1 4; do
    OMP_NUM_THREADS=$threads "$work/fusion_baseline" -dim 3 -N "$n3"
    echo
    OMP_NUM_THREADS=$threads "$work/fusion_baseline" -dim 2 -N "$n2"
    echo
  done
} | tee "$here/results-${RESULTS:-baseline}.txt"
