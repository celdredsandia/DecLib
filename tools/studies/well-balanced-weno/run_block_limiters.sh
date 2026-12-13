#!/usr/bin/env bash
# Section 7 of the well-balanced study (limiters with a reference on block stencils): 2D transport of a depth
# over a dry island with the offset reference -b (blocks-dry) and of a bounded ratio over a ratio reference on
# a near-vacuum carrier (blocks-ratio), pencils against Block, Directional and Sector, at CFL 0.1 per axis
# (the ratio bounds' condition (1 + c) kappa dt sum u+ |f| <= |c| with c = 1, kappa = 2). Writes
# results/block-limiters/*.txt.
# Usage: run_block_limiters.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-4}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/block-limiters
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
specs=(upwind upwind/block weno5 weno5/block weno5/directional weno5/sector weno:5:z:eps=1e-40
       weno:5:z:eps=1e-40/block limited:mc limited:barth_jespersen/block)
{
  for N in 32 64; do
    for s in "${specs[@]}"; do
      tag=${s//[:\/=]/_}
      echo "$study blocks-dry 2 $N $s 0.1 > $out/dry-$N-$tag.txt 2>/dev/null"
      [ "$s" = upwind ] || [ "$s" = upwind/block ] ||
        echo "$study blocks-ratio 2 $N $s 0.1 > $out/ratio-$N-$tag.txt 2>/dev/null"
    done
  done
} | xargs -P "$jobs" -I{} bash -c '{}'
