#!/usr/bin/env bash
# Section 7c of the reconstruction study (step 7c, F.3 and J.5): the limited
# linear block reconstructions (Barth-Jespersen, Venkatakrishnan, MLP)
# against the TVD pencils, MP5 and the WENO blocks with and without face
# bounds, in the 2D rotation and swirling deformation of a density, and the
# 3D swirling deformation (J.5) at coarse resolution (directional and
# sector candidates only with DIRECTIONAL3D=1, they are slow);
# also Venkatakrishnan's K and the jittered and wavy grids of section 7.
# Writes results/limited-blocks/*.txt. Usage:
# run_limited_blocks.sh <build dir> [jobs] [N2d] [N3d]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-4}
N2=${3:-100}
N3=${4:-32}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/limited-blocks
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
lim=limited:barth_jespersen/block,limited:venkatakrishnan/block,limited:mlp/block
pencils=upwind,limited:mc,limited:superbee,mp5
{
  for c in rotation deform; do
    echo "$study transport2d $c density $lim $N2 0.4 > $out/$c-limited-blocks.txt 2>/dev/null"
    echo "$study transport2d $c density $pencils $N2 0.4 > $out/$c-pencils.txt 2>/dev/null"
    echo "$study transport2d $c ratio $(echo "$lim" | sed 's#\([^,]*\)#\1/pos/mr#g'),limited:mc/pos/mr $N2 0.4 > $out/$c-ratio.txt 2>/dev/null"
  done
  echo "$study transport2d rotation density limited:venkatakrishnan:k=5/block,limited:venkatakrishnan:k=20/block $N2 0.4 > $out/rotation-venkatakrishnan-k.txt 2>/dev/null"
  for g in jitter wavy; do
    echo "$study curvilinear $g density upwind,limited:mc,limited:superbee,$lim,weno5/block/pos 64 0.4 > $out/$g-density.txt 2>/dev/null"
  done
  echo "$study transport3d upwind,limited:mc,mp5,weno5,weno:5:z:eps=1e-40 $N3 0.4 > $out/deform3d-pencils.txt 2>/dev/null"
  echo "$study transport3d $lim $N3 0.4 > $out/deform3d-limited-blocks.txt 2>/dev/null"
  echo "$study transport3d weno5/block,weno5/block/pos,weno3/block $N3 0.4 > $out/deform3d-weno-blocks.txt 2>/dev/null"
  # Directional and sector candidates in 3D: WENO5 directional alone ran
  # for more than 57 minutes at 32^3 without finishing (WENO5 block: 12
  # minutes), so these run only with DIRECTIONAL3D=1.
  if [ "${DIRECTIONAL3D:-0}" = 1 ]; then
    echo "$study transport3d weno5/directional,teno:5:eps=1e-40/sector $N3 0.4 > $out/deform3d-directional.txt 2>/dev/null"
  fi
} | xargs -P "$jobs" -I{} bash -c '{}'
