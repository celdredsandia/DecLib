#!/usr/bin/env bash
# Section 4 of the reconstruction study (step 4, adaptive order and
# multi-resolution on pencils, order 7): writes results/ao/*.txt. Usage:
# run_ao.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/ao
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
ao=ao:weno_ao,ao:cweno_z,ao:weno_zq,ao:multi_resolution
w7=weno:7:jiang_shu,weno:7:mapped,weno:7:z,weno:7:z_plus,teno:7
fixed=ao:weno_ao:eps=1e-40,ao:cweno_z:eps=1e-40,ao:weno_zq:eps=1e-40,ao:multi_resolution:eps=1e-40,weno:7:z:eps=1e-40,teno:7:eps=1e-40
# A tiny epsilon scaled by the domain mean (scale invariant where the rule is).
tiny=ao:weno_ao@1e-30,ao:cweno_z@1e-30,teno:7@1e-30
ref=weno5,weno:5:z:eps=1e-40,teno:6:eps=1e-40,teno:8:eps=1e-40
specs=$ao,$w7,$fixed,$tiny,$ref
order=$ao,weno:7:z,teno:7,weno5
{
  for g in "periodic straight" "periodic twisted" "primal straight"; do
    set -- $g
    echo "$conv 123 $2 0 $order 1 $1 > $out/convergence-$1-$2.txt 2>/dev/null"
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral $ao,$w7,ao:weno_ao:eps=1e-40,teno:7:eps=1e-40,weno:5:z:eps=1e-40 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# Figures.
plot="${PYTHON:-python3} $here/plot_study.py $out"
$plot $ao,weno:5:z:eps=1e-40 -ao
$plot ao:weno_ao:eps=1e-40,ao:cweno_z:eps=1e-40,ao:weno_zq:eps=1e-40,ao:multi_resolution:eps=1e-40,weno:5:z:eps=1e-40 -ao-fixed
$plot $w7,teno:6:eps=1e-40 -order7
$plot weno:7:z:eps=1e-40,teno:7:eps=1e-40,teno:6:eps=1e-40,teno:8:eps=1e-40,weno:5:z:eps=1e-40 -best
python3 "$here/summarize_convergence.py" "$out" > "$out/convergence-summary.txt"
