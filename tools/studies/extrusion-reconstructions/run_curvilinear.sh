#!/usr/bin/env bash
# Section 7 of the reconstruction study (step 7a, benchmark J.7): transport
# of a twisted 2-form on mapped grids (the polar annulus, a wavy degree-2
# map, a jittered vertex grid, and the Cartesian square for comparison)
# with every stencil and both indicator spaces, and the uniform-state test;
# also face bounds and mixing ratios on blocks (F.4) in the 2D benchmarks.
# Writes results/curvilinear/*.txt. Usage:
# run_curvilinear.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/curvilinear
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
base=upwind,limited:mc,mp5,ppm,weno5,weno:5:z:eps=1e-40,teno:6:eps=1e-40,weno5/block,weno5/directional
both=$(echo "$base" | sed 's#\([^,]*\)#\1/ref,\1/phys#g')
uni=centered,$base
unib=$(echo "$uni" | sed 's#\([^,]*\)#\1/ref,\1/phys#g')
blk=weno5/block,weno5/directional,weno3/block,weno5
pos=$(echo "$blk" | sed 's#\([^,]*\)#\1/pos#g')
posmr=$(echo "$blk" | sed 's#\([^,]*\)#\1/pos/mr#g')
sw=$(echo "weno5/block,weno5/directional,weno5" | sed 's#\([^,]*\)#\1/u4#g')
{
  for g in annulus wavy jitter cartesian; do
    N=64
    [ "$g" = annulus ] && N=128
    echo "$study curvilinear $g density $both $N 0.4 > $out/$g-density.txt 2>/dev/null"
    echo "$study curvilinear $g uniform $unib $N 0.4 > $out/$g-uniform.txt 2>/dev/null"
  done
  echo "$study transport2d rotation density $blk,$pos 100 0.4 > $out/rotation-blocks-pos.txt 2>/dev/null"
  echo "$study transport2d rotation ratio $pos,$posmr 100 0.4 > $out/rotation-blocks-ratio.txt 2>/dev/null"
  echo "$study transport2d deform ratio $pos,$posmr 100 0.4 > $out/deform-blocks-ratio.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
