#!/usr/bin/env bash
# Section 3 of the local bounds study (FINDINGS.md): the bounds of 0-forms.
# Writes results/zero-*.txt. Usage: run_zero_forms.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
z=weno5/zero
zero=$z,$z/mono,$z/peaks
rate=$z/fct,$z/fct/cube,$z/fct/smooth
f=weno5,weno5/mono,weno5/peaks
r=weno5/fct,weno5/fct/cube,weno5/fct/smooth,weno5/fct/cube/smooth
b=weno5/block,weno5/block/mono,weno5/block/peaks
{
  echo "$study smooth $zero 20 1 5 > $out/zero-smooth-1d.txt 2>/dev/null"
  echo "$study smooth $zero 20 2 3 > $out/zero-smooth-2d.txt 2>/dev/null"
  echo "$study smooth $z/peaks/r=0.2,$z/peaks/r=0.26,$z/peaks/r=1 40 1 4 > $out/zero-smooth-relaxation.txt 2>/dev/null"
  echo "$study jiangshu $zero 200 1 0.4 > $out/zero-jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $zero 200 10 0.4 > $out/zero-jiangshu-p10.txt 2>/dev/null"
  echo "$study transport2d rotation scalar $f 100 0.3 > $out/zero-rotation.txt 2>/dev/null"
  echo "$study transport2d deform scalar $f 100 0.3 > $out/zero-deform.txt 2>/dev/null"
  echo "$study transport2d deform scalar $b 64 0.3 > $out/zero-deform-blocks.txt 2>/dev/null"
  echo "$study smooth $rate 20 1 5 > $out/zero-rate-smooth-1d.txt 2>/dev/null"
  echo "$study smooth $rate 20 2 3 > $out/zero-rate-smooth-2d.txt 2>/dev/null"
  echo "$study jiangshu $rate 200 1 0.4 > $out/zero-rate-jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $rate 200 10 0.4 > $out/zero-rate-jiangshu-p10.txt 2>/dev/null"
  echo "$study transport2d rotation scalar $r 100 0.3 > $out/zero-rate-rotation.txt 2>/dev/null"
  echo "$study transport2d deform scalar $r 100 0.3 > $out/zero-rate-deform.txt 2>/dev/null"
  echo "$study transport2d rotation scalar $r 100 0.95 > $out/zero-rate-rotation-cfl.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# A fixed epsilon: the exact Jacobian of a domain-mean one is dense.
c=weno:5:z:eps=1e-40/zero
"$study" cost $c,$c/mono,$c/peaks 256 2 > "$out/zero-cost-2d.txt" 2>/dev/null
"$study" cost $c,$c/mono,$c/peaks 48 3 > "$out/zero-cost-3d.txt" 2>/dev/null
"$study" cost $c,$c/mono,$c/peaks,$c/fct,$c/fct/cube,$c/fct/smooth 256 2 > "$out/zero-rate-cost-2d.txt" 2>/dev/null
"$study" cost $c,$c/mono,$c/peaks,$c/fct,$c/fct/cube,$c/fct/smooth 48 3 > "$out/zero-rate-cost-3d.txt" 2>/dev/null
