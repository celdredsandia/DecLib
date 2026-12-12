#!/usr/bin/env bash
# Benchmark J.8 of the reconstruction study (step 9): the time of one
# application of L_X and of the assembly of its Picard and exact Jacobians,
# for every reconstruction, relative to the WENO5 preset (Jiang-Shu), on the
# 2D periodic square (N2^2 cells) and the 3D cube (N3^3 cells; without the
# directional and sector stencils, which take minutes per assembly there).
# Runs one job at a time on one OpenMP thread, so that the timings do not
# compete. Writes results/cost/cost-{2d,3d}.txt. Usage:
# run_cost.sh <build dir> [N2d] [N3d]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release). The recorded results
# also time the schemes step 9 removed (FINDINGS.md sections 9.1, 9.2).
set -euo pipefail
build=$(cd "$1" && pwd)
N2=${2:-256}
N3=${3:-48}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/cost
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
f=eps=1e-40
pencils="weno5,upwind,centered,centered4,centered6,weno3"
pencils+=",weno:3:z,weno:5:z:$f,weno:5:z_plus:$f,weno:7:z:$f,weno:6:central_upwind:$f"
pencils+=",teno:5:$f,teno:6:$f,teno:6:smooth:$f,teno:8:$f"
pencils+=",ao:weno_ao:$f,ao:cweno_z:$f"
pencils+=",limited:mc,limited:koren,limited:superbee,mp5,ppm"
pencils+=",weno:5:z:mp,weno:5:z:$f:bvd,mp5:bvd"
pencils+=",weno5/pos,weno5/u6,weno:5:z:$f/u6"
blocks="weno5/block,weno:5:z:$f/block,teno:5:$f/block"
blocks+=",limited:barth_jespersen/block"
slow="weno5/directional,weno:5:z:$f/directional,weno:5:z:$f/sector,teno:5:$f/sector"
"$study" cost "$pencils,$blocks,$slow" "$N2" 2 > "$out/cost-2d.txt" 2>/dev/null
"$study" cost "$pencils,$blocks" "$N3" 3 > "$out/cost-3d.txt" 2>/dev/null
