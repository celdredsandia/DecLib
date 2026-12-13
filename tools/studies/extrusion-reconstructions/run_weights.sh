#!/usr/bin/env bash
# Section 2 of the reconstruction study (step 2, WENO weight rules): writes
# results/weights/*.txt. Usage: run_weights.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
# Step 9 removed the mapped weights (FINDINGS.md section 9.2); their rows in the
# recorded results came from earlier runs of this script.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/weights
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
w5=weno5,weno:5:z,weno:5:z_plus
w3=weno3,weno:3:z,weno:3:z_plus
fixed=weno:5:jiang_shu:eps=1e-6,weno:5:z:eps=1e-40,weno:5:z_plus:eps=1e-40,weno:3:z:eps=1e-40
tenth=weno5@0.1,weno:5:z@0.1,weno:5:z_plus@0.1,weno3@0.1,weno:3:z@0.1
specs=$w5,$w3,$fixed,$tenth
{
  # Order on smooth data: periodic (both mappings) and the uniform-primal open box.
  for g in "periodic straight" "periodic twisted" "primal straight"; do
    set -- $g
    echo "$conv 123 $2 0 $w5,$w3,weno:5:z:eps=1e-40 1 $1 > $out/convergence-$1-$2.txt 2>/dev/null"
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral $w5,$w3,weno:5:z:eps=1e-40,weno:5:z_plus:eps=1e-40 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# Figures.
plot="python3 $here/plot_study.py $out"
$plot weno5,weno:5:z,weno:5:z_plus -weno5
$plot weno3,weno:3:z,weno:3:z_plus -weno3
$plot weno5,weno:5:z,weno:5:z:eps=1e-40,weno:5:z_plus:eps=1e-40 -epsilon
python3 "$here/summarize_convergence.py" "$out" > "$out/convergence-summary.txt"
