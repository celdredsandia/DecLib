#!/usr/bin/env bash
# Sections 1 and 2 of the local bounds study (FINDINGS.md): the neighbourhoods,
# and bounds that keep smooth extrema. Writes results/*.txt. Usage: run_extrema.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each,
# about five minutes on three cores. The files results/candidates-*.txt come from
# kernels that were not kept and are not written here.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
v=weno5/vol/star
all=weno5,$v,$v/relaxed,$v/smooth
shapes=$all,weno5/vol/axis,weno5/vol/cube,weno5/vol/smooth/axis,weno5/vol/smooth/cube,$v/01,$v/global/01,$v/relaxed/01,$v/smooth/01
{
  echo "$study smooth $all 20 1 5 > $out/smooth-1d.txt 2>/dev/null"
  echo "$study smooth $all 20 2 3 > $out/smooth-2d.txt 2>/dev/null"
  echo "$study smooth $v/smooth/r=0.25,$v/smooth/r=0.34,$v/smooth/r=1 40 1 4 > $out/smooth-relaxation.txt 2>/dev/null"
  echo "$study jiangshu $all 200 1 0.4 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $all 200 10 0.4 > $out/jiangshu-p10.txt 2>/dev/null"
  echo "$study transport2d rotation density $shapes 100 0.4 > $out/rotation-density.txt 2>/dev/null"
  echo "$study transport2d deform density $shapes 100 0.4 > $out/deform-density.txt 2>/dev/null"
  echo "$study transport2d rotation ratio weno5/pos/mr/axis,weno5/pos/mr/star,weno5/pos/mr/star/smooth 100 0.25 > $out/rotation-ratio.txt 2>/dev/null"
  echo "$study transport2d deform density weno5/block,weno5/block/vol/cube,weno5/block/vol/cube/smooth 64 0.4 > $out/deform-blocks.txt 2>/dev/null"
  echo "$study transport3d $all,$v/relaxed/01,$v/smooth/01 32 0.3 > $out/deform-3d.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# A fixed epsilon: the exact Jacobian of a domain-mean one is dense.
z=weno:5:z:eps=1e-40
c=$z,$z/vol/axis,$z/vol/star,$z/vol/star/relaxed,$z/vol/star/smooth,$z/vol/cube/smooth
"$study" cost $c 256 2 > "$out/cost-2d.txt" 2>/dev/null
"$study" cost $z,$z/vol/star,$z/vol/star/smooth 48 3 > "$out/cost-3d.txt" 2>/dev/null
