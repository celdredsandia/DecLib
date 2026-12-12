#!/usr/bin/env bash
# Section 5 of the reconstruction study (step 5, limiters: TVD limited
# linear, MP5, PPM, the MP clip after the families; the 2D transport
# benchmarks J.4): writes results/limiters/*.txt. Usage:
# run_limiters.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
# Step 9 removed the minmod and van Leer limiters (FINDINGS.md section 9.2); their rows in the
# recorded results came from earlier runs of this script.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/limiters
mkdir -p "$out/profiles2d"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
conv=$build/tests/declib_interior_convergence
study=$build/tests/declib_extrusion_study
lim=limited:mc,limited:koren,limited:superbee
new=mp5,ppm,weno:5:z:mp,weno:5:z:eps=1e-40:mp,teno:6:mp,ao:weno_ao:mp
ref=upwind,weno5,weno:5:z:eps=1e-40,teno:6:eps=1e-40,weno:7:z@1e-30
specs=$lim,$new,$ref
order=$lim,mp5,ppm,weno:5:z:mp,teno:6:mp,weno5
sub=weno5,weno:5:z:eps=1e-40,limited:mc,limited:superbee,mp5,ppm,weno:5:z:mp,teno:6:mp,weno:7:z@1e-30
pos=$(echo "$sub" | sed 's#\([^,]*\)#\1/pos#g')
posmr=$(echo "$sub" | sed 's#\([^,]*\)#\1/pos/mr#g')
blocks=upwind/block,weno3/block,weno5/block,weno5/directional,weno3,weno5,limited:mc,mp5
{
  for g in "periodic straight" "periodic twisted" "primal straight" "primal twisted" "dual straight"; do
    set -- $g
    echo "$conv 123 $2 0 $order 1 $1 > $out/convergence-$1-$2.txt 2>/dev/null"
  done
  echo "$study critical $specs 10 > $out/critical.txt 2>/dev/null"
  echo "$study spectral $lim,mp5,ppm,weno:5:z:mp,weno:5:z:eps=1e-40,upwind 64 > $out/spectral.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 1 0.4 $out/profile-p1 > $out/jiangshu-p1.txt 2>/dev/null"
  echo "$study jiangshu $specs 200 10 0.4 $out/profile-p10 > $out/jiangshu-p10.txt 2>/dev/null"
  echo "$study transport2d rotation density $specs 100 0.4 $out/profiles2d/rotation > $out/rotation-density.txt 2>/dev/null"
  echo "$study transport2d deform density $specs 100 0.4 $out/profiles2d/deform > $out/deform-density.txt 2>/dev/null"
  echo "$study transport2d rotation density $pos 100 0.4 > $out/rotation-density-pos.txt 2>/dev/null"
  echo "$study transport2d rotation ratio $pos,$posmr 100 0.4 > $out/rotation-ratio.txt 2>/dev/null"
  echo "$study transport2d deform ratio $pos,$posmr 100 0.4 > $out/deform-ratio.txt 2>/dev/null"
  echo "$study transport2d rotation scalar $sub,upwind 100 0.4 > $out/rotation-scalar.txt 2>/dev/null"
  echo "$study transport2d rotation oneform $sub,upwind 100 0.4 > $out/rotation-oneform.txt 2>/dev/null"
  echo "$study transport2d deform density $blocks 100 0.4 > $out/deform-blocks.txt 2>/dev/null"
} | xargs -P "$jobs" -I{} bash -c '{}'
# Figures.
plot="${PYTHON:-python3} $here/plot_study.py $out"
$plot $lim,weno:5:z:eps=1e-40 -tvd
$plot mp5,ppm,weno:5:z:mp,teno:6:mp,ao:weno_ao:mp,weno:5:z:eps=1e-40 -mp
${PYTHON:-python3} "$here/plot_transport2d.py" "$out" rotation limited:mc,mp5,ppm,weno:5:z:mp,weno5,weno:7:z@1e-30
${PYTHON:-python3} "$here/plot_transport2d.py" "$out" deform limited:mc,mp5,ppm,weno:5:z:mp,weno5,weno:7:z@1e-30
python3 "$here/summarize_convergence.py" "$out" > "$out/convergence-summary.txt"
