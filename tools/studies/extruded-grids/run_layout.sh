#!/usr/bin/env bash
# Runs the layout prototype (extruded_stag.c) over base dimensions, ranks,
# boundaries of the base and of the column, ghost layers and dof patterns.
#
#   export PKG_CONFIG_PATH=$PETSC_PREFIX/lib/pkgconfig
#   mpicc -O1 -o extruded_stag extruded_stag.c $(pkg-config --cflags --libs petsc) -lm
#   ./run_layout.sh ./extruded_stag > results-layout.txt
set -u
exe=${1:-./extruded_stag}
fail=0; runs=0
for m in 1 2 3; do
  # dof[p][q] as p0q0,p0q1,p1q0,...: every tensor stratum; only the cells in
  # levels with p = m (the horizontal faces of 2+1 D); the whole m-forms; uneven counts
  case $m in
    1) dofs="1,1,1,1 0,0,1,0 0,1,1,0 2,0,0,3" ;;
    2) dofs="1,1,1,1,1,1 0,0,0,0,1,0 0,0,0,1,1,0 2,1,0,3,1,0" ;;
    3) dofs="1,1,1,1,1,1,1,1 0,0,0,0,0,0,1,0 0,0,0,0,0,1,1,0 1,0,0,2,3,0,0,1" ;;
  esac
  for np in 1 2 4; do
    ok=0; n=0
    for bper in 1,1,1 0,0,0 1,0,1; do
      for vper in 0 1; do
        for dof in $dofs; do
          for sv in 1 3; do
            out=$(mpiexec --oversubscribe -n $np $exe -m $m -n 8 -layers 4 -bper $bper -vper $vper -sw 2 -sv $sv -dof $dof 2>&1 | tail -1)
            runs=$((runs+1)); n=$((n+1))
            case "$out" in
              *" ok") ok=$((ok+1)) ;;
              *) fail=$((fail+1)); echo "FAIL m=$m np=$np bper=$bper vper=$vper dof=$dof sv=$sv: $out" ;;
            esac
          done
        done
      done
    done
    echo "$m+1 D, $np ranks: $ok of $n configurations ok (3 base boundaries x 2 column boundaries x 4 dof patterns x 2 ghost widths)"
  done
done
echo "$runs runs, $fail failed"
