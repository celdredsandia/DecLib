#!/usr/bin/env bash
# Section 7b of the reconstruction study (step 7b, F.2): the Z weights and
# the TENO cutoff on the block stencils (multi-resolution blocks,
# Dumbser-Kaeser directional candidates, sector candidates) against the
# Jiang-Shu block rules and the pencils, in the 2D rotation and swirling
# deformation of a density (overshoot at the corners of the slotted
# cylinder, accuracy, mixing diagnostics). Writes results/block-weights/*.txt.
# Usage: run_block_weights.sh <build dir> [jobs] [N]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-4}
N=${3:-100}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/block-weights
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
pencil=weno5,weno:5:z:eps=1e-40,teno:5:eps=1e-40,teno:6:eps=1e-40
rules=weno5,weno:5:z:eps=1e-40,teno:5:eps=1e-40,weno:5:z,teno:5
{
  for c in rotation deform; do
    echo "$study transport2d $c density $pencil $N 0.4 > $out/$c-pencil.txt 2>/dev/null"
    for st in block directional sector; do
      specs=$(echo "$rules" | sed "s#\([^,]*\)#\1/$st#g")
      echo "$study transport2d $c density $specs $N 0.4 > $out/$c-$st.txt 2>/dev/null"
    done
  done
} | xargs -P "$jobs" -I{} bash -c '{}'
