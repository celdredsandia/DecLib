#!/usr/bin/env bash
# Section 3 of the well-balanced study (centered reference faces of order 2, 4 and 6): linear transport of a
# smooth density over a stored smooth reference, against the exact solution. Writes results/faces/*.txt.
# Usage: run_faces.sh <build dir> [jobs]
# Use an optimized build (-DCMAKE_BUILD_TYPE=Release); runs on one rank each.
set -euo pipefail
build=$(cd "$1" && pwd)
jobs=${2:-3}
here=$(cd "$(dirname "$0")" && pwd)
out=$here/results/faces
mkdir -p "$out"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
study=$build/tests/declib_well_balanced_study
specs=centered,centered4,centered6,upwind,weno3,weno5,weno:5:z:eps=1e-40,teno:6,weno:7:z:eps=1e-40
{
  for N in 32 64 128 256; do echo "$study transport 1 $N $specs 0.1 0.25 > $out/transport-$N.txt 2>/dev/null"; done
} | xargs -P "$jobs" -I{} bash -c '{}'
