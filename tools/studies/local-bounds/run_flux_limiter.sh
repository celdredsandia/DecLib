#!/usr/bin/env bash
# Section 4 of the local bounds study (FINDINGS.md): the flux limiter that takes
# the time step. Writes results/fct-*.txt. Usage: run_flux_limiter.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each,
# about half an hour on three cores.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
v=weno5/vol/star
f=weno5/fct
c=$f/classic
shapes=weno5,$v,$v/smooth,$f,$f/cube,$f/smooth,$c,$f/pass2,$f/pass3,$f/pre,$f/pre/pass2,$f/smooth/pass2,$f/smooth/01
wider=$c/pass2,$c/smooth,$c/cube,$c/smooth/01
line=weno5,$v,$f,$f/smooth,$c,$f/pass2,$f/pre,$c/pass2,$c/smooth
{
  # CFL numbers in terms of the largest velocity: 0.5, 0.8 and 1 of the volume of a cell leave it in a step.
  for cfl in 0.36 0.57 0.71; do
    echo "$study transport2d rotation density $shapes 100 $cfl > $out/fct-rotation-$cfl.txt 2>/dev/null"
  done
  for cfl in 0.4 0.6 0.77; do
    echo "$study transport2d deform density $shapes 100 $cfl > $out/fct-deform-$cfl.txt 2>/dev/null"
  done
  echo "$study transport2d rotation density $wider 100 0.71 > $out/fct-rotation-wider.txt 2>/dev/null"
  echo "$study transport2d deform density $wider 100 0.77 > $out/fct-deform-wider.txt 2>/dev/null"
  for cfl in 0.4 0.5 0.8 1.0; do
    echo "$study jiangshu $line 200 1 $cfl > $out/fct-jiangshu-$cfl.txt 2>/dev/null"
  done
  echo "$study smooth weno5,$f,$f/smooth,$f/relaxed,$c,$f/pass2,$f/smooth/pass2,$c/smooth 20 1 5 > $out/fct-smooth-1d.txt 2>/dev/null"
  echo "$study smooth weno5,$f,$f/smooth,$f/pass2 20 2 3 > $out/fct-smooth-2d.txt 2>/dev/null"
  echo "$study transport3d weno5,$v,$f,$f/smooth,$c 32 0.3 > $out/fct-deform-3d.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# A fixed epsilon: the exact Jacobian of a domain-mean one is dense.
z=weno:5:z:eps=1e-40
"$study" cost $z,$z/vol/star,$z/fct,$z/fct/smooth,$z/fct/classic,$z/fct/pass2,$z/fct/pre 256 2 > "$out/fct-cost-2d.txt" 2>/dev/null
"$study" cost $z,$z/vol/star,$z/fct,$z/fct/smooth 48 3 > "$out/fct-cost-3d.txt" 2>/dev/null
