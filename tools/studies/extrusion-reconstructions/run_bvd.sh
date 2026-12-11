#!/usr/bin/env bash
# Section 6 of the reconstruction study (step 6, THINC-BVD after the best
# polynomial schemes of steps 2-5; the 2D transport benchmarks J.4): writes
# results/bvd/*.txt. Usage: run_bvd.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/bvd
mkdir -p "$out/profiles2d"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
base=weno:3:z,weno:5:z:eps=1e-40,weno:6:central_upwind:eps=1e-40,teno:6:eps=1e-40,ao:weno_ao,limited:mc,limited:superbee,mp5,ppm
bvd=$(echo "$base" | sed 's#\([^,]*\)#\1:bvd#g')
beta2=weno:5:z:eps=1e-40:bvd:beta=2,teno:6:eps=1e-40:bvd:beta=2,limited:mc:bvd:beta=2,mp5:bvd:beta=2
specs=$base,$bvd,$beta2,weno:7:z@1e-30
order=$bvd
scan=""
for b in weno:5:z:eps=1e-40 teno:6:eps=1e-40 limited:mc mp5; do
  for beta in 1.2 1.4 1.8 2 2.2 2.5 3; do scan="$scan,$b:bvd:beta=$beta"; done
  scan="$scan,$b:bvd"
done
scan=${scan#,}
sub=weno:5:z:eps=1e-40,weno:5:z:eps=1e-40:bvd,teno:6:eps=1e-40,teno:6:eps=1e-40:bvd,limited:mc,limited:mc:bvd,mp5,mp5:bvd,ppm,ppm:bvd
pos=$(echo "$sub" | sed 's#\([^,]*\)#\1/pos#g')
posmr=$(echo "$sub" | sed 's#\([^,]*\)#\1/pos/mr#g')
{
  for g in "periodic straight" "periodic twisted" "primal straight" "dual straight"; do
    set -- $g
    echo "$conv 123 $2 0 $order 1 $1 > $out/convergence-$1-$2.txt 2>/dev/null"
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral $sub,upwind 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
  echo "$study jiangshu $scan 200 1 0.4 > $out/beta-p1.txt 2>/dev/null"
  echo "$study jiangshu $scan 200 10 0.4 > $out/beta-p10.txt 2>/dev/null"
  echo "$study transport2d rotation density $specs 100 0.4 $out/profiles2d/rotation > $out/rotation-density.txt 2>/dev/null"
  echo "$study transport2d deform density $specs 100 0.4 $out/profiles2d/deform > $out/deform-density.txt 2>/dev/null"
  echo "$study transport2d rotation ratio $pos,$posmr 100 0.4 > $out/rotation-ratio.txt 2>/dev/null"
  echo "$study transport2d deform ratio $pos,$posmr 100 0.4 > $out/deform-ratio.txt 2>/dev/null"
  echo "$study transport2d rotation scalar $sub,upwind 100 0.4 > $out/rotation-scalar.txt 2>/dev/null"
  echo "$study transport2d rotation oneform $sub,upwind 100 0.4 > $out/rotation-oneform.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# Figures.
plot="${PYTHON:-python3} $here/plot_study.py $out"
$plot weno:5:z:eps=1e-40,weno:5:z:eps=1e-40:bvd,teno:6:eps=1e-40:bvd,limited:mc:bvd,mp5:bvd,ppm:bvd -bvd
${PYTHON:-python3} "$here/plot_transport2d.py" "$out" rotation weno:5:z:eps=1e-40,weno:5:z:eps=1e-40:bvd,teno:6:eps=1e-40:bvd,limited:mc:bvd,mp5:bvd,ppm:bvd
${PYTHON:-python3} "$here/plot_transport2d.py" "$out" deform weno:5:z:eps=1e-40,weno:5:z:eps=1e-40:bvd,teno:6:eps=1e-40:bvd,limited:mc:bvd,mp5:bvd,ppm:bvd
python3 "$here/summarize_convergence.py" "$out" > "$out/convergence-summary.txt"
