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

## Moved near-wall vertices (geom1d.py, diag_order6.py)

Follow-up (2026-12-07): let the first dual (and/or primal) vertices next to each wall move, keep the
interior uniform, keep the wall vertex cell decoupled, and solve for symmetric blocks whose rows are
exact to degree p/2 - 1.

Why geometry matters: for a symmetric factor S whose rows are exact for constants,
sum_i |I_i| (S U)_i = integral of u. So if the wall rows are exact to degree q - 1, the quadrature with
nodes = target points and weights = source interval lengths must be exact to degree q - 1 near the wall
(no Euler-Maclaurin end term). Both families use the same geometry: dual cell lengths must integrate
well on primal vertices, primal cell lengths on dual points. Uniform layouts fail this at degree 1
(trapezoid / midpoint end terms), which is the obstruction of the first study. More generally
mu^k . S mu^m = mu^m . S mu^k gives one geometric condition per pair k < m < q per family:
2 conditions at q = 2, 6 at q = 3.

Results (primal-uniform base, offsets in units of h):

| order (interior/wall) | moved vertices | star max rate wall rows | min eig (h S) | Poisson Dirichlet, N=256 | Poisson Neumann |
|---|---|---|---|---|---|
| 4 truncated | none | 1 | | 3.0e-6, rate 2 | 8.8e-6, rate 2 |
| 4/2 | y_0 -0.211325, y_1 +0.169658 (primal grid uniform) | 2 (4 interior) | 0.70 | 3.0e-7, rate 3 | 2.9e-6, rate 2 |
| 4/2 | y_0 -0.211325, x_1 -0.140060 | 2 | 0.85 | 1.1e-7, rate 3 | 2.9e-6, rate 2 |
| 6/2 | same geometries as 4/2 | 2 (6 interior) | 0.71 / 0.85 | 3.0e-7 / 1.7e-7, rate 3 | 3.0e-6, rate 2 |
| 6/3 | up to 12 moved vertices | not reached | | | |

- y_0 = h/(2 sqrt 3) in every solution: the first dual vertex moves towards the wall.
- 4/2 and 6/2 need exactly the same geometry (only the degree-1 conditions); one dual move alone has
  no solution.
- Exception: the decoupled wall vertex row (primal vertex on the wall with its half dual cell) stays
  first order; it cannot be exact for linears since its point is the end of its interval. Dirichlet
  problems do not see it (Poisson 3rd order, ~10x smaller error). Neumann problems do: Poisson stays
  2nd order (~3x smaller error than truncation). Coupling the wall vertex into the block makes even
  4/2 infeasible.
- 6/3: the smallest residual (wall units) falls slowly with more moved vertices (1e-3 at 4 moves,
  2e-4 at 6-8, 3e-5 at 12) and never reaches zero, so no finite closure of this kind was found.
- All blocks found are symmetric positive definite.

Library integration would need: per-axis near-wall vertex positions in RectilinearGeometry/AxisGrid
(a new bounded-axis layout), the closure tables in src/stag/hodge_high_order, and the extrusion moment
weights (src/stag/moments.hpp) generalized to those positions. In 2D/3D the tensor product of the 1D
factors keeps symmetry and positivity.

## Step 1: closed forms, tables, 2D Poisson (generate_hodge_closures.py, poisson2d.py)

Closed forms (wall units h = 1), from the two degree-1 local quadrature conditions
(midpoint end term 1/24 for the primal family, trapezoid end term 1/12 plus the cut wall cell for
the vertex family):

- ShiftedDual: c_0 = sqrt(3)/6 = 0.288675, c_1 = 47/24 - sqrt(3)/6 = 1.669658.
- ShiftedBoth: c_0 = sqrt(3)/6, x_1 = 25 (9 + sqrt(3)) / 312 = 0.859940.

`tools/generate_hodge_closures.py` builds the closures for both layouts, orders 4 and 6, and all four
star factors (primal/vertex family x dec/con), banded at the interior radius (3 block rows at order
4, 4 at order 6). All 16 are symmetric positive definite, exact to degree 1 in the wall rows and
uniform-exact inside. Order 4 blocks are unique; order 6 blocks have 2 free entries each.

2D Dirichlet Poisson, u = sin(pi x + 0.5) sin(pi y + 0.3), max error at N = 128 (poisson2d-results.txt;
every combination of sparse directions gives the same numbers to about 5%):

| problem | order | diagonal | truncation | ShiftedDual | ShiftedBoth |
|---|---|---|---|---|---|
| primal-hosted | 4 | 4.5e-5 (2) | 1.2e-5 (2) | 2.5e-6 (2.96) | 9.3e-7 (2.95) |
| primal-hosted | 6 | | 1.4e-5 (2) | 2.7e-6 (2.97) | 9.8e-7 (2.97) |
| dual-hosted | 4 | 5.4e-5 (2) | 3.6e-5 (2) | 1.3e-5 (2.1) | 1.2e-5 (2.03) |
| dual-hosted | 6 | | 3.6e-5 (2) | 1.3e-5 (2.1) | 1.2e-5 (2.03) |

- Dual-hosted Dirichlet stays second order: its dual d at the wall reads the boundary dual vertex,
  and the star back to primal uses the decoupled wall vertex row (first order), the same limit as
  primal-hosted Neumann.
- Selection rule (order 6): `trunc` and `error` differ by under 10% and neither wins every case;
  `error` converges closer to 3, so it is the default. Largest smallest eigenvalue is not usable:
  the smallest eigenvalue saturates at the interior stencil's, and the search runs to huge entries.
