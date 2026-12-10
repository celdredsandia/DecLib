#!/usr/bin/env bash
# Section 3 of the reconstruction study (step 3, TENO, WENO-CU6 and the
# sixth-order product correction): writes results/teno/*.txt. Usage:
# run_teno.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/teno
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
teno=teno:5,teno:5:smooth,teno:5:adaptive,teno:6,teno:6:smooth,teno:6:adaptive,teno:8,teno:8:smooth,teno:8:adaptive
cu6=weno:6:central_upwind
fixed=teno:5:eps=1e-40,teno:6:eps=1e-40,teno:8:eps=1e-40,weno:6:central_upwind:eps=1e-40
steep=teno:5:smooth:s=2,teno:5:smooth:s=8,teno:6:smooth:s=2,teno:6:smooth:s=8
# A tiny epsilon scaled by the domain mean: scale invariant, and as good as the fixed one.
tiny=teno:5@1e-30,teno:6@1e-30,teno:8@1e-30,weno:6:central_upwind@1e-30,teno:8:smooth@1e-30
ref=weno5,weno:5:z:eps=1e-40
specs=$teno,$cu6,$fixed,$steep,$tiny,$ref
order=teno:5,teno:6,teno:8,$cu6,teno:6:smooth,weno5
{
  # Order on smooth data: periodic (both mappings) and the uniform-primal open box. Velocity
  # orders 2, 4 and 6: the sixth-order product correction shows for k >= 2 at order 6.
  for g in "periodic straight" "periodic twisted" "primal straight"; do
    set -- $g
    echo "$conv 123 $2 0 $order 1 $1 > $out/convergence-$1-$2.txt 2>/dev/null"
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral teno:5,teno:6,teno:8,$cu6,teno:5:adaptive,teno:6:adaptive,teno:8:adaptive,weno:5:z:eps=1e-40 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# Figures.
plot="${PYTHON:-python3} $here/plot_study.py $out"
$plot teno:5,teno:6,teno:8,$cu6,weno:5:z:eps=1e-40 -teno
$plot teno:5@1e-30,teno:6@1e-30,teno:8@1e-30,weno:6:central_upwind@1e-30,weno:5:z:eps=1e-40 -tiny
$plot teno:5,teno:5:adaptive,teno:6:adaptive,teno:8:adaptive,weno:5:z:eps=1e-40 -adaptive
$plot teno:5,teno:5:smooth:s=2,teno:5:smooth,teno:5:smooth:s=8 -cutoff
python3 "$here/summarize_convergence.py" "$out" > "$out/convergence-summary.txt"
