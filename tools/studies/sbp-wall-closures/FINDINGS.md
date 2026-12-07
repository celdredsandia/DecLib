# SBP-style symmetric wall closures for the high-order Hodge stars: 1D study

Offline study (2026-12-07), NumPy only, not part of the build or tests. Run from this directory:

- `python3 sbp1d.py`: moment analysis and pointwise (row-wise exact) symmetric closures.
- `python3 quad1d.py`: quadrature (weak) symmetric closures and a 1D Dirichlet Poisson solve, L = -Sv Dd Sp D.

1. Pointwise p/2 accuracy with a symmetric star is impossible. Row-wise exactness for linears near the wall
   conflicts with the interior stencil's second moment through a telescoping identity; the least-squares
   residual is nonzero for every block size b.
2. Weak (quadrature) accuracy, blocks closest to the current truncation, wall cells kept decoupled so essential
   BCs stay consistent:
   - Q=1 reproduces the current truncation exactly.
   - Q=2-3, b=2: worse (N=128 max error 1.4e-4 vs 1.2e-5 truncated, rate ~1.86).
   - Q=2-3, b>=3: Poisson rate collapses to ~0.
   - Q>=4: indefinite (negative eigenvalues).
   Dual-uniform layout behaves the same (truncated 1.2e-4, rate 1.95; closures worse).
3. Baseline 1D Poisson (order 4 star, N=128): diagonal 4.5e-5 (rate 2), truncated 1.2e-5 (rate 2.02).

Conclusion: within fixed geometry (fixed cell measures), symmetric SBP-style blocks do not beat symmetric truncation.
Real SBP operators get boundary accuracy by also choosing their own boundary norm weights; here the norm is fixed
by the primal/dual measures, which removes that freedom. A future redesign would need modified wall measures or a
different dual-cell definition near walls.
