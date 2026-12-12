#!/usr/bin/env bash
# Section 8b of the reconstruction study (step 8, exact Jacobians on block
# stencils): implicit midpoint solid-body rotation of the cosine bells and of
# LeVeque's shapes on 24^2 cells with Picard and Newton iterations
# (benchmark J.6 on blocks); writes results/implicit/blocks-*.txt.
# Usage: run_implicit_blocks.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/implicit
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_extrusion_study
# The differentiable block rules (fixed epsilon), a pencil reference, and the
# Barth-Jespersen blocks (Picard only).
specs=weno:5:z:eps=1e-6,weno:5:z:eps=1e-6/block,weno:3:jiang_shu:eps=1e-6/block,teno:5:smooth:eps=1e-6/block
specs=$specs,weno:5:jiang_shu:eps=1e-6/directional,weno:5:z:eps=1e-6/directional,weno:5:z:eps=1e-6/sector
specs=$specs,limited:barth_jespersen/block
{
  for cfl in 1 4; do
    for profile in bells leveque; do
      for s in ${specs//,/ }; do
        tag=$(echo "$s" | tr '/:=' '-__')
        p=$out/blocks-$profile-cfl$cfl-$tag.part
        # Finished parts are kept, so an interrupted run resumes.
        [ -f "$p" ] || echo "$study implicit2d $s 24 $cfl $profile > $p.tmp 2>/dev/null && mv $p.tmp $p"
      done
    done
  done
} | xargs -P "$jobs" -I{} bash -c '{}'
# One table per profile and CFL number, in the order of the specs.
for cfl in 1 4; do
  for profile in bells leveque; do
    f=$out/blocks-$profile-cfl$cfl.txt
    : > "$f"
    first=1
    for s in ${specs//,/ }; do
      tag=$(echo "$s" | tr '/:=' '-__')
      p=$out/blocks-$profile-cfl$cfl-$tag.part
      if [ $first = 1 ]; then cat "$p" >> "$f"; first=0; else tail -n +3 "$p" >> "$f"; fi
      rm -f "$p"
    done
  done
done
